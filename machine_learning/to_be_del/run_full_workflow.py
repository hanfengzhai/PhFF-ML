from __future__ import annotations
import argparse, sys
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np, torch
from sklearn.metrics import r2_score
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import plotting_params  # noqa: E402
# Import from 1_gen_cond_diff - can't use standard import due to numeric prefix
import importlib.util
_ml_dir = PROJECT_ROOT / "machine_learning"
_conditional_superres_path = _ml_dir / "1_gen_cond_diff" / "conditional_superres_diffusion.py"
_conditional_superres_spec = importlib.util.spec_from_file_location("conditional_superres_diffusion", str(_conditional_superres_path))
conditional_superres_diffusion = importlib.util.module_from_spec(_conditional_superres_spec)
_conditional_superres_spec.loader.exec_module(conditional_superres_diffusion)
ConditionalSuperResDiffusion = conditional_superres_diffusion.ConditionalSuperResDiffusion

_data_utils_path = _ml_dir / "1_gen_cond_diff" / "data_utils.py"
_data_utils_spec = importlib.util.spec_from_file_location("data_utils", str(_data_utils_path))
data_utils = importlib.util.module_from_spec(_data_utils_spec)
_data_utils_spec.loader.exec_module(data_utils)
mean_field_upsample_sparse_measurements = data_utils.mean_field_upsample_sparse_measurements

from machine_learning.2_phase_time_evo.train_phase_field_evolution import PhaseFieldGRUModel  # noqa: E402
plt.rcParams.update(plotting_params)

class InverseInferenceWorkflow:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device)
        self.output_dir = self._ensure(args.output_dir.resolve())
        self.superres_dir = self._ensure(self.output_dir / "superres_inference")
        self.evolution_dir = self._ensure(self.output_dir / "evolution")
        self.eval_dir = self._ensure(self.output_dir / "evaluation")

    @staticmethod
    def _ensure(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def parse_sparse_measurements(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        if not path.exists(): raise FileNotFoundError(f"sparse measurement file not found: {path}")
        image_size = None
        if path.suffix == ".npz":
            data = np.load(path, allow_pickle=True)
            required = {"rows", "cols", "values"}
            if not required.issubset(set(data.files)): raise ValueError(f".npz must include {sorted(required)}")
            rows, cols, values = np.asarray(data["rows"]), np.asarray(data["cols"]), np.asarray(data["values"])
            if "image_size" in data: image_size = int(data["image_size"])
        elif path.suffix == ".npy":
            arr = np.load(path, allow_pickle=True)
            if isinstance(arr, np.ndarray) and arr.dtype == object:
                rows, cols, values = [], [], []
                for idx, item in enumerate(arr):
                    if not isinstance(item, dict): raise ValueError(f"entry {idx} is not dict")
                    for key in ("rows", "cols", "values"):
                        if key not in item: raise ValueError(f"entry {idx} missing '{key}'")
                    rows.append(np.asarray(item["rows"])); cols.append(np.asarray(item["cols"])); values.append(np.asarray(item["values"]))
                rows, cols, values = np.stack(rows, axis=0), np.stack(cols, axis=0), np.stack(values, axis=0)
                if "image_size" in arr[0]: image_size = int(arr[0]["image_size"])
            else:
                raise ValueError("unsupported .npy format; use .npz with rows/cols/values")
        else:
            raise ValueError("sparse measurement file must be .npz or .npy")
        if rows.ndim == 1: rows = rows[None, ...]
        if cols.ndim == 1: cols = cols[None, ...]
        if values.ndim == 1: values = values[None, ...]
        if rows.shape != cols.shape or rows.shape != values.shape: raise ValueError(f"shape mismatch rows{rows.shape}, cols{cols.shape}, values{values.shape}")
        if not np.issubdtype(rows.dtype, np.integer): rows = rows.astype(np.int32)
        if not np.issubdtype(cols.dtype, np.integer): cols = cols.astype(np.int32)
        return rows, cols, values.astype(np.float32), image_size

    @staticmethod
    def load_boundary_sequence(path: Path) -> np.ndarray:
        if not path.exists(): raise FileNotFoundError(f"boundary displacement file not found: {path}")
        boundary = np.asarray(np.load(path, allow_pickle=True), dtype=np.float32)
        if boundary.ndim != 3 or boundary.shape[1:] != (4, 2): raise ValueError(f"boundary array must have shape (T,4,2); got {boundary.shape}")
        return boundary

    @staticmethod
    def load_ground_truth(path: Optional[Path], steps: int) -> Optional[np.ndarray]:
        if path is None: return None
        if not path.exists(): raise FileNotFoundError(f"ground truth path not found: {path}")
        if path.is_dir():
            files = sorted(f for f in path.iterdir() if f.suffix == ".npy")
            if not files: raise ValueError(f"no .npy files in {path}")
            gt = np.stack([np.load(fp) for fp in files[:steps]], axis=0)
        elif path.suffix in {".npy", ".npz"}:
            data = np.load(path, allow_pickle=True)
            if isinstance(data, np.lib.npyio.NpzFile):
                if "phi" not in data: raise ValueError(f"npz must contain 'phi'; keys: {data.files}")
                gt = np.asarray(data["phi"])
            else:
                gt = np.asarray(data)
        else:
            raise ValueError("ground truth must be directory, .npy, or .npz")
        if gt.ndim == 4 and gt.shape[1] == 1: gt = gt[:, 0]
        if gt.ndim != 3: raise ValueError(f"ground truth must have shape (T,H,W); got {gt.shape}")
        return gt[:steps].astype(np.float32)

    def load_superres_model(self) -> ConditionalSuperResDiffusion:
        m = ConditionalSuperResDiffusion(image_size=self.args.image_size, base_channels=self.args.base_channels, num_timesteps=self.args.num_timesteps, beta_schedule=self.args.beta_schedule, use_aux_conditioning=self.args.use_aux_conditioning).to(self.device)
        ckpt = torch.load(self.args.superres_model, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            m.load_state_dict(ckpt["model_state_dict"])
            if "betas" in ckpt: m.betas = ckpt["betas"].to(self.device)
        else:
            m.load_state_dict(ckpt)
        for name in ("betas", "alphas", "alphas_cumprod", "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod"):
            tensor = getattr(m, name, None)
            if tensor is not None: setattr(m, name, tensor.to(self.device))
        m.eval()
        return m

    def reconstruct_superres(self, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> np.ndarray:
        steps, pts = values.shape
        print(f"[SuperRes] reconstructing {steps} timesteps from {pts} points")
        out = []
        porosity = []
        model = self.load_superres_model()
        for t in tqdm(range(steps), desc="super-res"):
            up = mean_field_upsample_sparse_measurements(values[t], rows[t], cols[t], (self.args.image_size, self.args.image_size), method="bilinear")
            tensor = torch.from_numpy(up).float().unsqueeze(0).unsqueeze(0).to(self.device)
            aux = torch.full_like(tensor, float(up.mean()), device=self.device) if self.args.use_aux_conditioning else None
            with torch.no_grad(): frame = model.sample(tensor, device=self.device, aux_cond=aux)[0, 0].cpu().numpy().astype(np.float32)
            out.append(frame)
            porosity.append(float(up.mean()))
            np.save(self.superres_dir / f"phi_superres_{t:04d}.npy", frame)
        seq = np.stack(out, axis=0)
        np.save(self.superres_dir / "superres_sequence.npy", seq)
        np.save(self.superres_dir / "porosity.npy", np.array(porosity, dtype=np.float32))
        plt.figure(figsize=(5, 5)); plt.imshow(seq[0], cmap="seismic", vmin=0, vmax=1); plt.axis("off"); plt.title("Super-res reconstruction t=0", fontsize=15); plt.tight_layout(); plt.savefig(self.superres_dir / "preview_t0.png", dpi=200, bbox_inches="tight"); plt.close()
        return seq

    def load_phase_model(self) -> PhaseFieldGRUModel:
        model = PhaseFieldGRUModel(image_size=self.args.image_size, C_hid=self.args.phase_hidden, use_fft=not self.args.no_fft)
        model.load_state_dict(torch.load(self.args.phase_model, map_location=self.device))
        model = model.to(self.device)
        model.eval()
        return model

    def predict_evolution(self, boundary: np.ndarray, seed_sequence: np.ndarray) -> np.ndarray:
        seq_len = self.args.seq_len
        if seed_sequence.shape[0] < seq_len: raise ValueError(f"need at least {seq_len} reconstructed frames; got {seed_sequence.shape[0]}")
        if boundary.shape[0] <= seq_len: raise ValueError(f"boundary length must exceed seq_len={seq_len}; got {boundary.shape[0]}")
        model = self.load_phase_model()
        total = boundary.shape[0]
        h, w = seed_sequence.shape[1], seed_sequence.shape[2]
        pred = np.zeros((total, h, w), dtype=np.float32)
        pred[:seq_len] = seed_sequence[:seq_len]
        history = list(seed_sequence[:seq_len])
        with torch.no_grad():
            for t in tqdm(range(seq_len, total), desc="evolution"):
                phi_window = torch.from_numpy(np.stack(history[-seq_len:])).float().unsqueeze(0).to(self.device)
                bc_window = torch.from_numpy(boundary[t - seq_len:t]).float().unsqueeze(0).to(self.device)
                pred_seq, _ = model(phi_window, bc_window)
                frame = pred_seq[0, -1].cpu().numpy().astype(np.float32)
                pred[t] = frame
                history.append(frame)
        np.save(self.evolution_dir / "predicted_sequence.npy", pred)
        return pred

    @staticmethod
    def metrics(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float]:
        flat_pred, flat_gt = pred.flatten(), gt.flatten()
        rmse = float(np.sqrt(np.mean((flat_gt - flat_pred) ** 2)))
        mae = float(np.mean(np.abs(flat_gt - flat_pred)))
        r2 = float(r2_score(flat_gt, flat_pred))
        return rmse, mae, r2

    def render_outputs(self, pred: np.ndarray, gt: Optional[np.ndarray], eval_steps: List[int]) -> None:
        steps = [s for s in eval_steps if 0 <= s < pred.shape[0]]
        if not steps: steps = sorted({0, max(0, min(pred.shape[0] - 1, pred.shape[0] // 2)), pred.shape[0] - 1})
        for step in steps:
            cols = 3 if gt is not None else 1
            fig, axes = plt.subplots(1, cols, figsize=(12, 4) if cols == 3 else (5, 4))
            axes = np.array(axes).reshape(-1)
            idx = 0
            if gt is not None:
                im = axes[idx].imshow(gt[step], cmap="seismic", vmin=0, vmax=1); axes[idx].set_title(f"Ground truth t={step}", fontsize=15); axes[idx].axis("off"); cbar = plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04); cbar.ax.tick_params(labelsize=15); idx += 1
            im = axes[idx].imshow(pred[step], cmap="seismic", vmin=0, vmax=1); axes[idx].set_title(f"Prediction t={step}", fontsize=15); axes[idx].axis("off"); cbar = plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04); cbar.ax.tick_params(labelsize=15); idx += 1
            if gt is not None:
                err = np.abs(gt[step] - pred[step])
                im = axes[idx].imshow(err, cmap="seismic", vmin=0, vmax=1); axes[idx].set_title(f"|Error| t={step}", fontsize=15); axes[idx].axis("off"); cbar = plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04); cbar.ax.tick_params(labelsize=15)
            plt.tight_layout()
            plt.savefig(self.eval_dir / f"comparison_t{step:04d}.png", dpi=200, bbox_inches="tight")
            plt.close()
        if gt is not None:
            rmse, mae, r2 = self.metrics(pred, gt)
            plt.figure(figsize=(5.5, 5.5)); plt.scatter(gt.flatten(), pred.flatten(), s=5, alpha=0.4, c="darkblue"); plt.plot([0, 1], [0, 1], "r--", lw=2); plt.xlabel("Ground truth", fontsize=15); plt.ylabel("Prediction", fontsize=15); plt.title(f"Parity plot (R²={r2:.4f})", fontsize=15); plt.tick_params(labelsize=15); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(self.eval_dir / "parity_plot.png", dpi=200, bbox_inches="tight"); plt.close()
            with open(self.eval_dir / "metrics.txt", "w", encoding="utf-8") as f:
                f.write("Phase-field evolution metrics\n")
                f.write(f"Timesteps: {pred.shape[0]}\n")
                f.write(f"RMSE: {rmse:.6f}\n")
                f.write(f"MAE: {mae:.6f}\n")
                f.write(f"R2: {r2:.6f}\n")
        try:
            import imageio.v2 as imageio  # type: ignore
        except ImportError:
            print("imageio not available; skipping animation")
            return
        frame_dir = self._ensure(self.eval_dir / "frames")
        max_frames = min(self.args.video_max_frames, pred.shape[0])
        print(f"[Video] rendering {max_frames} frames ({self.args.video_format})")
        for t in tqdm(range(max_frames), desc="frames"):
            cols = 3 if gt is not None else 1
            fig, axes = plt.subplots(1, cols, figsize=(10, 4) if cols == 3 else (5, 4))
            axes = np.array(axes).reshape(-1)
            idx = 0
            if gt is not None:
                axes[idx].imshow(gt[t], cmap="seismic", vmin=0, vmax=1); axes[idx].set_title(f"GT t={t}", fontsize=15); axes[idx].axis("off"); idx += 1
            axes[idx].imshow(pred[t], cmap="seismic", vmin=0, vmax=1); axes[idx].set_title(f"Pred t={t}", fontsize=15); axes[idx].axis("off"); idx += 1
            if gt is not None:
                axes[idx].imshow(np.abs(gt[t] - pred[t]), cmap="seismic", vmin=0, vmax=1); axes[idx].set_title("|Error|", fontsize=15); axes[idx].axis("off")
            plt.tight_layout()
            frame_path = frame_dir / f"frame_{t:04d}.png"
            plt.savefig(frame_path, dpi=180, bbox_inches="tight")
            plt.close()
        frames = [imageio.imread(frame_dir / f"frame_{t:04d}.png") for t in range(max_frames)]
        video_path = self.eval_dir / f"evolution_comparison.{self.args.video_format}"
        if self.args.video_format == "gif": imageio.mimsave(video_path, frames, duration=0.08, loop=0)
        else: imageio.mimsave(video_path, frames, fps=12)
        print(f"[Video] saved {video_path}")

    def run(self) -> None:
        rows, cols, values, detected = self.parse_sparse_measurements(self.args.sparse_measurements.resolve())
        if detected is not None: self.args.image_size = detected
        boundary = self.load_boundary_sequence(self.args.boundary_path.resolve())
        ground_truth = self.load_ground_truth(self.args.ground_truth.resolve() if self.args.ground_truth else None, boundary.shape[0])
        print(f"Using device: {self.device}")
        recon = self.reconstruct_superres(rows, cols, values)
        predictions = self.predict_evolution(boundary, recon)
        eval_steps = self.args.eval_steps if self.args.eval_steps is not None else []
        self.render_outputs(predictions, ground_truth, eval_steps)
        print("Workflow complete")
        print(f"Super-resolution outputs: {self.superres_dir}")
        print(f"Evolution predictions: {self.evolution_dir}")
        print(f"Evaluation artifacts: {self.eval_dir}")

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(description="Super-resolution reconstruction + evolution inference")
        p.add_argument("--sparse-measurements", type=Path, required=True, help="Sparse measurement file (.npz/.npy)")
        p.add_argument("--boundary-path", type=Path, required=True, help="Boundary displacement (.npy, shape Tx4x2)")
        p.add_argument("--ground-truth", type=Path, default=None, help="Optional ground truth directory/.npy/.npz")
        p.add_argument("--output-dir", type=Path, default=Path("workflow_outputs"), help="Output directory")
        p.add_argument("--superres-model", type=Path, required=True, help="Conditional super-resolution model")
        p.add_argument("--phase-model", type=Path, required=True, help="CNN-GRU evolution model")
        p.add_argument("--image-size", type=int, default=128, help="Phase-field resolution")
        p.add_argument("--base-channels", type=int, default=64, help="Super-res base channels")
        p.add_argument("--num-timesteps", type=int, default=1000, help="Diffusion timesteps")
        p.add_argument("--beta-schedule", type=str, default="linear", choices=["linear", "cosine"], help="Diffusion beta schedule")
        p.add_argument("--use-aux-conditioning", action="store_true", help="Use porosity auxiliary conditioning")
        p.add_argument("--seq-len", type=int, default=10, help="GRU sequence length")
        p.add_argument("--phase-hidden", type=int, default=64, help="GRU hidden channels")
        p.add_argument("--no-fft", action="store_true", help="Disable FFT preprocessing")
        p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device for inference")
        p.add_argument("--eval-steps", type=int, nargs="*", default=None, help="Timesteps for detailed plots")
        p.add_argument("--video-format", type=str, default="gif", choices=["gif", "mp4"], help="Animation format")
        p.add_argument("--video-max-frames", type=int, default=120, help="Max animation frames")
        return p


if __name__ == "__main__":
    args = InverseInferenceWorkflow.build_parser().parse_args()
    InverseInferenceWorkflow(args).run()
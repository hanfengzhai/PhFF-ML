"""Evaluate a trained CNN2D-ConvGRU crack propagation model on a single simulation (config)."""
import os, sys, json, argparse
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.cnn2d_convgru import CNN2D_ConvGRU

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from examples.gen_random_cracks import RandomCrackGenerator
except Exception:
    RandomCrackGenerator = None

try:
    import imageio
except ImportError:
    imageio = None


class CrackEvaluator:
    """Run a trained CNN2D-ConvGRU on one simulation: figures, summary, video, metrics."""

    def __init__(self, model_path, data_root, config_id, output_dir,
                 seq_len=5, max_propagation_steps=10, device="cuda", fps=5,
                 predict_delta=None, fracture_step_only=None):
        self.model_path = model_path
        self.data_root = data_root
        self.config_id = config_id
        self.output_dir = output_dir
        self.seq_len = seq_len
        self.max_propagation_steps = max_propagation_steps
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.fps = fps
        train_cfg = self.load_train_config(model_path)
        self.predict_delta = predict_delta if predict_delta is not None else (
            bool(train_cfg.get("predict_delta", False)) if train_cfg else False)
        self.fracture_step_only = fracture_step_only if fracture_step_only is not None else (
            bool(train_cfg.get("fracture_step_only", False)) if train_cfg else False)
        os.makedirs(output_dir, exist_ok=True)

    @staticmethod
    def resolve_config_dir(data_root, config_id):
        if isinstance(config_id, int):
            return os.path.join(data_root, f"config_{config_id:03d}")
        s = str(config_id).strip()
        if s.isdigit():
            return os.path.join(data_root, f"config_{int(s):03d}")
        if s.startswith("config_"):
            return os.path.join(data_root, s)
        return os.path.join(data_root, f"config_{int(s):03d}" if s.isdigit() else f"config_{s}")

    @staticmethod
    def load_train_config(model_path):
        run_dir = os.path.dirname(os.path.dirname(model_path))
        path = os.path.join(run_dir, "train_config.json")
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception:
                pass
        return None

    def load_propagation_array(self, cfg_dir):
        npz_path = os.path.join(cfg_dir, "phase_evolution_propagation.npz")
        if not os.path.isfile(npz_path) and RandomCrackGenerator is not None:
            arr = RandomCrackGenerator._load_phase_array(cfg_dir)
            if arr is not None and arr.ndim == 3:
                RandomCrackGenerator.extract_propagation_frames(
                    cfg_dir, arr, max_steps=self.max_propagation_steps)
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"No phase_evolution_propagation.npz in {cfg_dir}")
        with np.load(npz_path) as z:
            if "phase_field" not in z:
                raise KeyError(f"phase_field not in {npz_path}")
            return np.asarray(z["phase_field"], dtype=np.float32)

    def build_windows(self, arr):
        T = arr.shape[0]
        if self.fracture_step_only:
            delta = np.array([np.sum(np.abs(arr[t] - arr[t - 1])) for t in range(1, T)])
            fracture_idx = int(1 + np.argmax(delta))
            if fracture_idx < self.seq_len:
                raise ValueError(f"Fracture step index {fracture_idx} < seq_len {self.seq_len}")
            return [0], [fracture_idx]
        starts = list(range(0, T - self.seq_len))
        return starts, [s + self.seq_len for s in starts]

    def predict(self, model, arr, starts, target_indices):
        preds = []
        with torch.no_grad():
            for start, _ in zip(starts, target_indices):
                inp = arr[start:start + self.seq_len]
                inp_t = torch.from_numpy(inp[None, :, None, :, :]).float().to(self.device)
                out, _ = model(inp_t)
                raw = out[0, 0].cpu().numpy()
                if self.predict_delta:
                    last = arr[start + self.seq_len - 1]
                    raw = np.clip(last.astype(np.float64) + raw, 0.0, 1.0).astype(np.float32)
                preds.append(raw)
        return np.array(preds)

    @staticmethod
    def _three_panel(ax_t, ax_p, ax_e, true_, pred_, vmin, vmax,
                     titles=("True", "Pred", "|Error|")):
        ax_t.imshow(true_, cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        ax_t.set_title(titles[0]); ax_t.set_axis_off()
        ax_p.imshow(pred_, cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        ax_p.set_title(titles[1]); ax_p.set_axis_off()
        im = ax_e.imshow(np.abs(pred_ - true_), cmap="hot", origin="lower", aspect="equal")
        ax_e.set_title(titles[2]); ax_e.set_axis_off()
        return im

    def save_step_figures(self, targets, preds, target_indices, vmin, vmax, figures_dir):
        os.makedirs(figures_dir, exist_ok=True)
        n_steps = len(preds)
        print(f"Saving {n_steps} figure panels...")
        for i in tqdm(range(n_steps), desc="Figures"):
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            im = self._three_panel(axes[0], axes[1], axes[2], targets[i], preds[i], vmin, vmax,
                                   titles=(rf"True $\phi$ (step {target_indices[i]})",
                                           r"Predicted $\phi$", "|Error|"))
            plt.colorbar(im, ax=axes[2], shrink=0.6)
            plt.tight_layout()
            plt.savefig(os.path.join(figures_dir, f"step_{i:03d}.png"), dpi=150, bbox_inches="tight")
            plt.close()

    def save_summary(self, targets, preds, target_indices, vmin, vmax,
                     summary_path, model_path, config_name):
        n_steps = len(preds)
        n_show = min(5, n_steps)
        idx_show = np.linspace(0, n_steps - 1, n_show, dtype=int)
        fig, axes = plt.subplots(n_show, 3, figsize=(9, 3 * n_show))
        if n_show == 1:
            axes = axes[None, :]
        for row, i in enumerate(idx_show):
            self._three_panel(axes[row, 0], axes[row, 1], axes[row, 2],
                              targets[i], preds[i], vmin, vmax,
                              titles=("True", "Pred", "|Err|"))
            axes[row, 0].set_ylabel(f"Step {target_indices[i]}", fontsize=10)
        plt.suptitle(f"Eval: {config_name} (model={os.path.basename(model_path)})", fontsize=12)
        plt.tight_layout()
        plt.savefig(summary_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Summary figure: {summary_path}")

    def save_video(self, targets, preds, vmin, vmax, video_path):
        if imageio is None:
            print("  imageio not available; skipping video.")
            return
        print("Writing video...")
        frames = []
        for i in range(len(preds)):
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            self._three_panel(axes[0], axes[1], axes[2], targets[i], preds[i], vmin, vmax)
            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            frames.append(buf.reshape(fig.canvas.get_width_height()[::-1] + (3,)))
            plt.close(fig)
        with imageio.get_writer(video_path, fps=self.fps) as writer:
            for f in frames:
                writer.append_data(f)
        print(f"  Video saved: {video_path}")

    @staticmethod
    def report_metrics(preds, targets):
        mse = np.mean((preds - targets) ** 2)
        rmse = np.sqrt(mse)
        ss_res = np.sum((preds - targets) ** 2)
        ss_tot = np.sum((targets - np.mean(targets)) ** 2) + 1e-12
        r2 = 1 - ss_res / ss_tot
        print(f"  MSE = {mse:.4e}, RMSE = {rmse:.4e}, R\u00b2 = {r2:.4f}")

    def run(self):
        cfg_dir = self.resolve_config_dir(self.data_root, self.config_id)
        if not os.path.isdir(cfg_dir):
            raise FileNotFoundError(f"Config directory not found: {cfg_dir}")
        arr = self.load_propagation_array(cfg_dir)
        T, H, W = arr.shape
        if T < self.seq_len + 1:
            raise ValueError(f"Need at least {self.seq_len + 1} frames, got {T}")

        model = CNN2D_ConvGRU(image_size=H, C_hid=64, use_skip=False, use_stress=False,
                              stress_dim=0, in_channels=1, out_channels=1).to(self.device)
        model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        model.eval()

        if self.predict_delta:
            print("  Using predict_delta: phi_next = phi_last + model(output), clamped [0,1]")
        if self.fracture_step_only:
            print(f"  Eval mode: one prediction \u2014 input first {self.seq_len} steps -> fracture step only")

        starts, target_indices = self.build_windows(arr)
        preds = self.predict(model, arr, starts, target_indices)
        targets = np.array([arr[i] for i in target_indices])

        config_name = os.path.basename(cfg_dir)
        figures_dir = os.path.join(self.output_dir, "figures")
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmax <= vmin:
            vmax = vmin + 1.0

        self.save_step_figures(targets, preds, target_indices, vmin, vmax, figures_dir)
        self.save_summary(targets, preds, target_indices, vmin, vmax,
                          os.path.join(self.output_dir, f"eval_{config_name}_summary.png"),
                          self.model_path, config_name)
        self.save_video(targets, preds, vmin, vmax,
                        os.path.join(self.output_dir, f"eval_{config_name}.mp4"))
        self.report_metrics(preds, targets)
        return self.output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate crack GRU model on one simulation (config).")
    parser.add_argument("--model", type=str, required=True, help="Path to model .pth.")
    parser.add_argument("--data_root", type=str, default="../examples/ResultsDir_random_cracks", help="Root containing config_XXX dirs.")
    parser.add_argument("--config_id", type=str, required=True, help="Simulation ID: integer (e.g. 1) or config name (e.g. config_001).")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (default: eval_output/<config_name>).")
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--max_propagation_steps", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fps", type=int, default=5, help="FPS for output video.")
    parser.add_argument("--predict_delta", action="store_true", help="Force delta mode; otherwise auto-detect from train_config.json.")
    args = parser.parse_args()

    predict_delta_arg = args.predict_delta if args.predict_delta else None
    data_root = os.path.abspath(args.data_root)
    if args.output_dir is None:
        config_name = os.path.basename(CrackEvaluator.resolve_config_dir(data_root, args.config_id))
        args.output_dir = os.path.join("eval_output", config_name)
    args.output_dir = os.path.abspath(args.output_dir)

    train_cfg = CrackEvaluator.load_train_config(args.model)
    seq_len = int(train_cfg["seq_len"]) if (train_cfg and "seq_len" in train_cfg) else args.seq_len

    evaluator = CrackEvaluator(
        model_path=args.model, data_root=data_root, config_id=args.config_id,
        output_dir=args.output_dir, seq_len=seq_len,
        max_propagation_steps=args.max_propagation_steps,
        device=args.device, fps=args.fps, predict_delta=predict_delta_arg)
    evaluator.run()

"""
Evaluate a trained CNN2D-ConvGRU crack propagation model on a single simulation (config).
Loads user-specified model and config ID, runs step-by-step predictions, saves figures and video.
"""
import os
import sys
import glob
import re
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

try:
    from models.cnn2d_convgru import CNN2D_ConvGRU
except ImportError:
    from models.cnn2d_convgru import CNN2D_ConvGRU  # type: ignore

try:
    from examples.gen_random_cracks import RandomCrackGenerator
except Exception:
    RandomCrackGenerator = None

try:
    import imageio
except ImportError:
    imageio = None


def _resolve_config_dir(data_root, config_id):
    """Resolve config_id (int or str like 1, '001', 'config_001') to full path."""
    if isinstance(config_id, int):
        return os.path.join(data_root, f"config_{config_id:03d}")
    s = str(config_id).strip()
    if s.isdigit():
        return os.path.join(data_root, f"config_{int(s):03d}")
    if s.startswith("config_"):
        return os.path.join(data_root, s)
    return os.path.join(data_root, f"config_{int(s):03d}" if s.isdigit() else f"config_{s}")


def _load_propagation_array(cfg_dir, max_propagation_steps=10):
    """Load phase_evolution_propagation.npz; build from VTU if missing."""
    npz_path = os.path.join(cfg_dir, "phase_evolution_propagation.npz")
    if not os.path.isfile(npz_path) and RandomCrackGenerator is not None:
        arr = RandomCrackGenerator._load_phase_array(cfg_dir)
        if arr is not None and arr.ndim == 3:
            RandomCrackGenerator.extract_propagation_frames(cfg_dir, arr, max_steps=max_propagation_steps)
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"No phase_evolution_propagation.npz in {cfg_dir}")
    with np.load(npz_path) as z:
        if "phase_field" not in z:
            raise KeyError(f"phase_field not in {npz_path}")
        return np.asarray(z["phase_field"], dtype=np.float32)


def _plot_frame(phi, path, title="Phase field", vmin=0.0, vmax=1.0):
    """Save a single 2D phase field as PNG."""
    plt.figure(figsize=(5, 4))
    plt.imshow(phi, cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
    plt.colorbar(label=r"$\phi$")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _load_train_config(model_path):
    """Load train_config.json from the run dir (parent of dir containing model). Returns dict or None."""
    run_dir = os.path.dirname(os.path.dirname(model_path))
    config_path = os.path.join(run_dir, "train_config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path) as f:
                return json.load(f)
        except Exception:
            pass
    return None


def _load_predict_delta_from_run(model_path):
    """If model was trained with --predict_delta, train_config.json may exist next to models/."""
    cfg = _load_train_config(model_path)
    return bool(cfg.get("predict_delta", False)) if cfg else False


def run_eval(
    model_path,
    data_root,
    config_id,
    output_dir,
    seq_len=5,
    max_propagation_steps=10,
    device="cuda",
    fps=5,
    predict_delta=None,
    fracture_step_only=None,
):
    """
    Evaluate model on one config: run predictions, save figures and video.
    If fracture_step_only (from train config): one prediction — input first seq_len steps, target = fracture step only.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
    cfg_dir = _resolve_config_dir(data_root, config_id)
    if not os.path.isdir(cfg_dir):
        raise FileNotFoundError(f"Config directory not found: {cfg_dir}")

    arr = _load_propagation_array(cfg_dir, max_propagation_steps=max_propagation_steps)
    T, H, W = arr.shape
    if T < seq_len + 1:
        raise ValueError(f"Need at least {seq_len + 1} frames, got {T}")

    # Load train config for predict_delta / fracture_step_only if not provided
    train_cfg = _load_train_config(model_path)
    if predict_delta is None:
        predict_delta = bool(train_cfg.get("predict_delta", False)) if train_cfg else False
    if fracture_step_only is None and train_cfg is not None:
        fracture_step_only = bool(train_cfg.get("fracture_step_only", False))

    # Load model
    model = CNN2D_ConvGRU(
        image_size=H,
        C_hid=64,
        use_skip=False,
        use_stress=False,
        stress_dim=0,
        in_channels=1,
        out_channels=1,
    ).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    if predict_delta:
        print("  Using predict_delta: phi_next = phi_last + model(output), clamped [0,1]")
    if fracture_step_only:
        print("  Eval mode: one prediction — input first {} steps -> fracture step only".format(seq_len))

    # Build prediction windows and targets
    if fracture_step_only:
        # One sample: first seq_len steps -> fracture step (same as training)
        delta = np.array([np.sum(np.abs(arr[t] - arr[t - 1])) for t in range(1, T)])
        fracture_idx = int(1 + np.argmax(delta))
        if fracture_idx < seq_len:
            raise ValueError(f"Fracture step index {fracture_idx} < seq_len {seq_len}")
        starts = [0]
        target_indices = [fracture_idx]
    else:
        starts = list(range(0, T - seq_len))
        target_indices = [start + seq_len for start in starts]

    preds = []
    with torch.no_grad():
        for start, tgt_idx in zip(starts, target_indices):
            inp = arr[start : start + seq_len]  # (seq_len, H, W)
            inp_t = torch.from_numpy(inp[None, :, None, :, :]).float().to(device)  # (1, seq_len, 1, H, W)
            out, _ = model(inp_t)
            raw = out[0, 0].cpu().numpy()  # (H, W)
            if predict_delta:
                last = arr[start + seq_len - 1]
                raw = np.clip(last.astype(np.float64) + raw, 0.0, 1.0).astype(np.float32)
            preds.append(raw)
    preds = np.array(preds)  # (n_steps, H, W)
    targets = np.array([arr[i] for i in target_indices])  # (n_steps, H, W)
    n_steps = len(preds)

    config_name = os.path.basename(cfg_dir)
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    vmin, vmax = float(arr.min()), float(arr.max())
    if vmax <= vmin:
        vmax = vmin + 1.0

    # Per-step figures: True | Pred | Error
    print(f"Saving {n_steps} figure panels...")
    for i in tqdm(range(n_steps), desc="Figures"):
        true_ = targets[i]
        pred_ = preds[i]
        err = np.abs(pred_ - true_)
        step_label = target_indices[i]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(true_, cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        axes[0].set_title(r"True $\phi$ (step {})".format(step_label))
        axes[0].set_axis_off()
        axes[1].imshow(pred_, cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        axes[1].set_title(r"Predicted $\phi$")
        axes[1].set_axis_off()
        im = axes[2].imshow(err, cmap="hot", origin="lower", aspect="equal")
        axes[2].set_title("|Error|")
        axes[2].set_axis_off()
        plt.colorbar(im, ax=axes[2], shrink=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, f"step_{i:03d}.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # Summary figure: one row per step (small thumbnails) or selected steps
    summary_path = os.path.join(output_dir, f"eval_{config_name}_summary.png")
    n_show = min(5, n_steps)
    idx_show = np.linspace(0, n_steps - 1, n_show, dtype=int)
    fig, axes = plt.subplots(n_show, 3, figsize=(9, 3 * n_show))
    if n_show == 1:
        axes = axes[None, :]
    for row, i in enumerate(idx_show):
        axes[row, 0].imshow(targets[i], cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        axes[row, 0].set_ylabel(f"Step {target_indices[i]}", fontsize=10)
        axes[row, 0].set_title("True")
        axes[row, 0].set_axis_off()
        axes[row, 1].imshow(preds[i], cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        axes[row, 1].set_title("Pred")
        axes[row, 1].set_axis_off()
        axes[row, 2].imshow(np.abs(preds[i] - targets[i]), cmap="hot", origin="lower", aspect="equal")
        axes[row, 2].set_title("|Err|")
        axes[row, 2].set_axis_off()
    plt.suptitle(f"Eval: {config_name} (model={os.path.basename(model_path)})", fontsize=12)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Summary figure: {summary_path}")

    # Video: frame = True | Pred | Error side by side
    video_path = os.path.join(output_dir, f"eval_{config_name}.mp4")
    if imageio is not None:
        print("Writing video...")
        frames_for_video = []
        for i in range(n_steps):
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(targets[i], cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
            axes[0].set_title("True")
            axes[0].set_axis_off()
            axes[1].imshow(preds[i], cmap="seismic", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
            axes[1].set_title("Pred")
            axes[1].set_axis_off()
            axes[2].imshow(np.abs(preds[i] - targets[i]), cmap="hot", origin="lower", aspect="equal")
            axes[2].set_title("|Error|")
            axes[2].set_axis_off()
            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            frames_for_video.append(buf)
            plt.close(fig)
        with imageio.get_writer(video_path, fps=fps) as writer:
            for f in frames_for_video:
                writer.append_data(f)
        print(f"  Video saved: {video_path}")
    else:
        print("  imageio not available; skipping video.")

    # Print metrics
    mse = np.mean((preds - targets) ** 2)
    rmse = np.sqrt(mse)
    ss_res = np.sum((preds - targets) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2) + 1e-12
    r2 = 1 - (ss_res / ss_tot)
    print(f"  MSE = {mse:.4e}, RMSE = {rmse:.4e}, R² = {r2:.4f}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate crack GRU model on one simulation (config).")
    parser.add_argument("--model", type=str, required=True, help="Path to model .pth (e.g. results_crack_gru/models/best_crack_gru.pth)")
    parser.add_argument("--data_root", type=str, default="../examples/ResultsDir_random_cracks",
                        help="Root containing config_XXX dirs")
    parser.add_argument("--config_id", type=str, required=True,
                        help="Simulation ID: integer (e.g. 1) or config name (e.g. config_001)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: eval_output/<config_name>)")
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--max_propagation_steps", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fps", type=int, default=5, help="FPS for output video")
    parser.add_argument("--predict_delta", action="store_true",
                        help="Force delta mode: phi_next = phi_last + pred. If not set, auto-detect from train_config.json beside model.")
    args = parser.parse_args()
    # None = auto-detect from train_config.json
    predict_delta_arg = args.predict_delta if args.predict_delta else None

    data_root = os.path.abspath(args.data_root)
    if args.output_dir is None:
        config_name = os.path.basename(_resolve_config_dir(data_root, args.config_id))
        args.output_dir = os.path.join("eval_output", config_name)
    args.output_dir = os.path.abspath(args.output_dir)

    # Prefer seq_len from train_config (e.g. 9 for fracture_step_only models)
    train_cfg = _load_train_config(args.model)
    seq_len = int(train_cfg["seq_len"]) if (train_cfg and "seq_len" in train_cfg) else args.seq_len

    run_eval(
        model_path=args.model,
        data_root=data_root,
        config_id=args.config_id,
        output_dir=args.output_dir,
        seq_len=seq_len,
        max_propagation_steps=args.max_propagation_steps,
        device=args.device,
        fps=args.fps,
        predict_delta=predict_delta_arg,
    )

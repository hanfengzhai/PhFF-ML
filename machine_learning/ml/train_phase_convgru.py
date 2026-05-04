import argparse
import json
import os
import re
import sys
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.cnn2d_convgru import CNN2D_ConvGRU

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.data_processing import plotting_params, ensure_plot_style  # noqa: E402


def _config_id(path):
    match = re.search(r"config_(\d+)$", os.path.basename(path))
    return int(match.group(1)) if match else None


def _blur_displacement(displacement, sensor_n):
    """Downsample/upsample ux, uy through a sensor_n x sensor_n grid."""
    x = torch.from_numpy(displacement.astype(np.float32))
    small = F.interpolate(x, size=(sensor_n, sensor_n), mode="bilinear", align_corners=False)
    blurred = F.interpolate(small, size=displacement.shape[-2:], mode="bilinear", align_corners=False)
    return blurred.numpy().astype(np.float32)


class PhaseDynamicsDataset(Dataset):
    """
    Samples from completed random-crack simulations.

    For target step k:
      - input steps k-10 ... k-1 contain [blurred ux, blurred uy, shifted phi]
      - final input step k contains [blurred ux_k, blurred uy_k, 0]
      - target is shifted phi_k, where phi in [0, 1] is trained as phi + 1 in [1, 2]
    """

    def __init__(self, data_root, first_config=1, last_config=50, seq_len=10, sensor_n=32,
                 cache_size=64, disp_scale=None):
        self.data_root = data_root
        self.first_config = first_config
        self.last_config = last_config
        self.seq_len = seq_len
        self.sensor_n = sensor_n
        self.cache_size = max(1, cache_size)
        self.cache = OrderedDict()

        all_dirs = []
        for name in sorted(os.listdir(data_root)):
            path = os.path.join(data_root, name)
            cid = _config_id(path)
            if cid is None or cid < first_config or cid > last_config or not os.path.isdir(path):
                continue
            if os.path.isfile(os.path.join(path, "phase_evolution.npz")) and os.path.isfile(os.path.join(path, "step_data.npz")):
                all_dirs.append(path)

        if not all_dirs:
            raise ValueError(f"No completed config directories found in {data_root} for IDs {first_config}..{last_config}")

        self.config_dirs = all_dirs
        self.config_ids = [_config_id(path) for path in self.config_dirs]
        self.samples = []
        self.disp_scale = float(disp_scale) if disp_scale is not None else self._compute_displacement_scale()
        self.H = None
        self.W = None

        for cfg_idx, cfg_dir in enumerate(tqdm(self.config_dirs, desc="Indexing configs")):
            phase, _disp = self._load_config(cfg_dir)
            if self.H is None:
                self.H, self.W = int(phase.shape[-2]), int(phase.shape[-1])
            T = phase.shape[0]
            for k in range(seq_len, T):
                self.samples.append((cfg_idx, k))

        if not self.samples:
            raise ValueError("No training samples created; check sequence length and completed simulations.")

        print(f"Using configs: {len(self.config_dirs)} completed configs in ID range {first_config}..{last_config}")
        print(f"Samples: {len(self.samples)} with seq_len={seq_len}")
        print(f"Displacement scale: {self.disp_scale:.6e}")

    def _compute_displacement_scale(self):
        max_abs = 0.0
        for cfg_dir in tqdm(self.config_dirs, desc="Computing displacement scale"):
            with np.load(os.path.join(cfg_dir, "step_data.npz")) as z:
                displacement = np.asarray(z["displacement"], dtype=np.float32)
            blurred = _blur_displacement(displacement, self.sensor_n)
            max_abs = max(max_abs, float(np.nanmax(np.abs(blurred))))
        return max(max_abs, 1e-12)

    def _load_config(self, cfg_dir):
        if cfg_dir in self.cache:
            self.cache.move_to_end(cfg_dir)
            return self.cache[cfg_dir]

        with np.load(os.path.join(cfg_dir, "step_data.npz")) as z:
            phase = np.asarray(z["phase_field"], dtype=np.float32)
            displacement = np.asarray(z["displacement"], dtype=np.float32)

        T = min(phase.shape[0], displacement.shape[0])
        phase = np.clip(phase[:T], 0.0, 1.0) + 1.0
        displacement = _blur_displacement(displacement[:T], self.sensor_n) / self.disp_scale
        displacement = np.nan_to_num(displacement, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        value = (phase.astype(np.float32), displacement)
        self.cache[cfg_dir] = value
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return value

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cfg_idx, k = self.samples[idx]
        phase, displacement = self._load_config(self.config_dirs[cfg_idx])

        x = np.zeros((self.seq_len + 1, 3, phase.shape[-2], phase.shape[-1]), dtype=np.float32)
        prev = slice(k - self.seq_len, k)
        x[:self.seq_len, 0:2] = displacement[prev]
        x[:self.seq_len, 2] = phase[prev]
        x[self.seq_len, 0:2] = displacement[k]

        y = phase[k][None, :, :]
        return torch.from_numpy(x), torch.from_numpy(y)


def _plot_losses(train_losses, test_losses, path):
    ensure_plot_style()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    epochs = np.arange(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, color="blue", label="Train")
    if test_losses:
        ax.plot(epochs, test_losses, color="tab:red", label="Test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Loss $\mathcal{L}(\phi')$")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_parity(targets, predictions, path):
    ensure_plot_style()
    target = targets[:, 0].reshape(-1)
    pred = predictions[:, 0].reshape(-1)
    if target.size > 250000:
        rng = np.random.default_rng(123)
        idx = rng.choice(target.size, size=250000, replace=False)
        target = target[idx]
        pred = pred[idx]
    mn = min(float(target.min()), float(pred.min()))
    mx = max(float(target.max()), float(pred.max()))
    pad = 0.02 * (mx - mn) if mx > mn else 0.01
    lo, hi = mn - pad, mx + pad
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    ss_res = float(np.sum((target - pred) ** 2))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(target, pred, s=6, alpha=0.35, color="darkblue", rasterized=True,
               label=rf"$R^2={r2:.2f}$")
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, label="Perfect")
    ax.set_xlabel(r"Ground truth $\phi'$ [-]", fontsize=15)
    ax.set_ylabel(r"Predicted $\phi'$ [-]", fontsize=15)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(axis="both", labelsize=15)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_field_comparison(truths, preds, path):
    """2-row by N-col phi (in [0, 1]) comparison: row 0 ground truth, row 1 prediction.

    truths, preds: arrays of shape (N, H, W).
    """
    ensure_plot_style()
    truths = np.asarray(truths)
    preds = np.asarray(preds)
    assert truths.shape == preds.shape, "truths and preds must have identical shapes"
    n_cols = truths.shape[0]
    H, W = truths.shape[-2], truths.shape[-1]
    vmin, vmax = 0.0, 1.0

    fig, axes = plt.subplots(
        2, n_cols,
        figsize=(2.2 * n_cols + 1.6, 4.6),
    )
    fig.subplots_adjust(left=0.11, right=0.86, top=0.92, bottom=0.11,
                        wspace=0.05, hspace=0.04)
    if n_cols == 1:
        axes = axes.reshape(2, 1)

    ims_top, ims_bot = [], []
    for j in range(n_cols):
        ax_t, ax_p = axes[0, j], axes[1, j]
        im_t = ax_t.imshow(truths[j], cmap="seismic", origin="lower",
                           vmin=vmin, vmax=vmax, aspect="equal", extent=(0, W, 0, H))
        im_p = ax_p.imshow(preds[j], cmap="seismic", origin="lower",
                           vmin=vmin, vmax=vmax, aspect="equal", extent=(0, W, 0, H))
        ims_top.append(im_t)
        ims_bot.append(im_p)

    for j in range(n_cols):
        ax_t, ax_p = axes[0, j], axes[1, j]
        ax_t.set_xticks([0, W])
        ax_p.set_xticks([0, W])
        ax_t.set_yticks([0, H])
        ax_p.set_yticks([0, H])
        ax_t.xaxis.tick_top()
        ax_t.xaxis.set_label_position("top")
        ax_t.tick_params(axis="x", which="both", top=True, bottom=False,
                         labeltop=True, labelbottom=False, labelsize=15)
        ax_p.tick_params(axis="x", which="both", top=False, bottom=True,
                         labeltop=False, labelbottom=False, labelsize=15)
        ax_t.tick_params(axis="y", labelleft=False)
        ax_p.tick_params(axis="y", labelleft=False)
        if j == 0:
            ax_t.set_ylabel(r"$\mathbb{N}_y$", fontsize=15)
            ax_p.set_ylabel(r"$\mathbb{N}_y$", fontsize=15)
        ax_p.set_xlabel(r"$\mathbb{N}_x$", fontsize=15)

    axes[0, 0].text(-0.32, 0.5, r"Ground truth $\phi$", transform=axes[0, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=15)
    axes[1, 0].text(-0.32, 0.5, r"Predicted $\phi$", transform=axes[1, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=15)

    def _add_row_colorbar(ax_row, im, shrink=0.75):
        pos = ax_row.get_position()
        h = pos.height * shrink
        y0 = pos.y0 + (pos.height - h) / 2.0
        cax = fig.add_axes([pos.x1 + 0.012, y0, 0.014, h])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label(r"$\phi$ [-]", fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        return cbar

    _add_row_colorbar(axes[0, -1], ims_top[-1])
    _add_row_colorbar(axes[1, -1], ims_bot[-1])

    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_only(args):
    """Regenerate loss_plot.png and parity_plot.png from saved artifacts in args.output_dir."""
    out_dir = args.output_dir
    losses_path = os.path.join(out_dir, "train_losses.json")
    config_path = os.path.join(out_dir, "train_config.json")
    model_path = os.path.join(out_dir, "models", "best_phase_convgru.pth")
    for p in (losses_path, config_path, model_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required artifact not found: {p}")

    with open(losses_path, "r") as f:
        losses = json.load(f)
    train_losses = losses.get("train_losses", [])
    test_losses = losses.get("test_losses", [])
    loss_png = os.path.join(out_dir, "loss_plot.png")
    _plot_losses(train_losses, test_losses, loss_png)
    print(f"Saved {loss_png}")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Building test dataset ({cfg['test_first_config']}..{cfg['test_last_config']}) for parity plot")

    data_root = cfg["data_root"]
    if not os.path.isabs(data_root):
        data_root = os.path.abspath(os.path.join(out_dir, "..", data_root))

    test_ds = PhaseDynamicsDataset(
        data_root=data_root,
        first_config=cfg["test_first_config"],
        last_config=cfg["test_last_config"],
        seq_len=cfg["seq_len"],
        sensor_n=cfg["sensor_n"],
        cache_size=cfg.get("cache_size", 64),
        disp_scale=cfg["disp_scale"],
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.get("batch_size", 2),
        shuffle=False,
        num_workers=cfg.get("num_workers", 0),
        pin_memory=(device == "cuda"),
    )

    model = CNN2D_ConvGRU(
        image_size=test_ds.H,
        C_hid=cfg["hidden_channels"],
        use_skip=False,
        use_stress=False,
        stress_dim=0,
        in_channels=3,
        out_channels=1,
    ).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state)
    model.eval()

    all_targets, all_predictions = [], []
    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="Collecting test predictions for parity"):
            x = x.to(device, non_blocking=True)
            pred, _ = model(x)
            pred = pred.clamp(1.0, 2.0)
            all_predictions.append(pred.cpu().numpy())
            all_targets.append(y.numpy())
    parity_png = os.path.join(out_dir, "parity_plot.png")
    _plot_parity(
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_predictions, axis=0),
        parity_png,
    )
    print(f"Saved {parity_png}")

    test_config_ids = test_ds.config_ids
    desired_id = args.eval_config_id if args.eval_config_id is not None else test_config_ids[0]
    if desired_id not in test_config_ids:
        raise ValueError(f"--eval_config_id {desired_id} is not in the test set {test_config_ids}.")
    target_cfg_idx = test_config_ids.index(desired_id)
    candidate_ks = sorted({k for (ci, k) in test_ds.samples if ci == target_cfg_idx})
    if not candidate_ks:
        raise ValueError(f"No samples available for config_id {desired_id}.")
    if args.eval_step is not None:
        print(f"--eval_step ignored: field comparison now plots {min(3, len(candidate_ks))} uniformly-sampled steps.")

    n_panels = min(3, len(candidate_ks))
    if len(candidate_ks) <= n_panels:
        chosen_ks = list(candidate_ks)
    else:
        idx = np.linspace(0, len(candidate_ks) - 1, n_panels).round().astype(int)
        chosen_ks = [int(candidate_ks[i]) for i in idx]

    truths_list, preds_list = [], []
    for k in chosen_ks:
        sample_idx = test_ds.samples.index((target_cfg_idx, k))
        x, y = test_ds[sample_idx]
        with torch.no_grad():
            pred, _ = model(x.unsqueeze(0).to(device, non_blocking=True))
            pred = pred.clamp(1.0, 2.0)
        truths_list.append(y.numpy()[0] - 1.0)
        preds_list.append(pred.cpu().numpy()[0, 0] - 1.0)
    truths = np.stack(truths_list, axis=0)
    preds = np.stack(preds_list, axis=0)
    field_png = os.path.join(out_dir, f"field_comparison_config_{desired_id:03d}.png")
    _plot_field_comparison(truths, preds, field_png)
    print(f"Saved {field_png} (config_id={desired_id}, steps={chosen_ks})")


def train(args):
    if not args.data_root:
        raise ValueError("--data_root is required for training (omit only with --plot_only).")
    os.makedirs(args.output_dir, exist_ok=True)
    models_dir = os.path.join(args.output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Data root: {args.data_root}")
    print(f"Training configs: {args.train_first_config}..{args.train_last_config}")
    print(f"Testing configs: {args.test_first_config}..{args.test_last_config}")
    print("Input: previous 10 [blurred ux, blurred uy, shifted phi] + current blurred displacement at k")
    print("Target: shifted phase phi_k in [1, 2]")

    train_ds = PhaseDynamicsDataset(
        data_root=args.data_root,
        first_config=args.train_first_config,
        last_config=args.train_last_config,
        seq_len=args.seq_len,
        sensor_n=args.sensor_n,
        cache_size=args.cache_size,
    )
    test_ds = PhaseDynamicsDataset(
        data_root=args.data_root,
        first_config=args.test_first_config,
        last_config=args.test_last_config,
        seq_len=args.seq_len,
        sensor_n=args.sensor_n,
        cache_size=args.cache_size,
        disp_scale=train_ds.disp_scale,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    model = CNN2D_ConvGRU(
        image_size=train_ds.H,
        C_hid=args.hidden_channels,
        use_skip=False,
        use_stress=False,
        stress_dim=0,
        in_channels=3,
        out_channels=1,
    ).to(device)
    print(f"Spatial size: {train_ds.H}x{train_ds.W}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_loss = float("inf")
    train_losses = []
    test_losses = []

    for epoch in range(1, args.n_epochs + 1):
        model.train()
        running = 0.0
        n_batches = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.n_epochs} train"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred, _ = model(x)
            loss = criterion(pred, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            n_batches += 1
        train_loss = running / max(n_batches, 1)
        train_losses.append(train_loss)

        model.eval()
        running = 0.0
        n_batches = 0
        with torch.no_grad():
            for x, y in tqdm(test_loader, desc=f"Epoch {epoch}/{args.n_epochs} test"):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                pred, _ = model(x)
                loss = criterion(pred, y)
                running += float(loss.item())
                n_batches += 1
        test_loss = running / max(n_batches, 1)
        test_losses.append(test_loss)
        monitor_loss = test_loss
        print(f"Epoch {epoch}/{args.n_epochs}: train_loss={train_loss:.6e}, test_loss={test_loss:.6e}")

        if monitor_loss < best_loss:
            best_loss = monitor_loss
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "train_config": vars(args),
                "train_config_ids": train_ds.config_ids,
                "test_config_ids": test_ds.config_ids,
                "disp_scale": train_ds.disp_scale,
                "in_channels": 3,
                "out_channels": 1,
                "hidden_channels": args.hidden_channels,
                "phase_shift": 1.0,
            }
            torch.save(checkpoint, os.path.join(models_dir, "best_phase_convgru.pth"))

    with open(os.path.join(args.output_dir, "train_losses.json"), "w") as f:
        json.dump({"train_losses": train_losses, "test_losses": test_losses, "best_test_loss": best_loss}, f, indent=2)
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump({
            **vars(args),
            "train_config_ids": train_ds.config_ids,
            "test_config_ids": test_ds.config_ids,
            "disp_scale": train_ds.disp_scale,
            "phase_shift": 1.0,
        }, f, indent=2)
    _plot_losses(train_losses, test_losses, os.path.join(args.output_dir, "loss_plot.png"))

    model.load_state_dict(torch.load(os.path.join(models_dir, "best_phase_convgru.pth"), map_location=device)["model_state_dict"])
    model.eval()
    all_targets = []
    all_predictions = []
    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="Collecting test predictions for parity"):
            x = x.to(device, non_blocking=True)
            pred, _ = model(x)
            all_predictions.append(pred.cpu().numpy())
            all_targets.append(y.numpy())
    _plot_parity(
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_predictions, axis=0),
        os.path.join(args.output_dir, "parity_plot.png"),
    )
    print(f"Training complete. Best monitored loss: {best_loss:.6e}")
    print(f"Best model: {os.path.join(models_dir, 'best_phase_convgru.pth')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN2D-ConvGRU phase dynamics model from random-crack simulations.")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Required for training. Ignored when --plot_only (read from train_config.json).")
    parser.add_argument("--output_dir", type=str, default="./results_phase_convgru")
    parser.add_argument("--train_first_config", type=int, default=1)
    parser.add_argument("--train_last_config", type=int, default=50)
    parser.add_argument("--test_first_config", type=int, default=51)
    parser.add_argument("--test_last_config", type=int, default=55)
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--sensor_n", type=int, default=32)
    parser.add_argument("--hidden_channels", type=int, default=32)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--cache_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--plot_only", action="store_true",
                        help="Skip training; regenerate loss_plot.png and parity_plot.png from saved artifacts in --output_dir.")
    parser.add_argument("--eval_config_id", type=int, default=None,
                        help="Test simulation config_id used for the field comparison plot. "
                             "Defaults to the first test config in train_config.json.")
    parser.add_argument("--eval_step", type=int, default=None,
                        help="Step index to evaluate for the field comparison. Defaults to a random valid step.")
    parser.add_argument("--eval_seed", type=int, default=0,
                        help="Seed used to randomly pick the field-comparison step when --eval_step is omitted.")
    parsed = parser.parse_args()
    if parsed.plot_only:
        plot_only(parsed)
    else:
        train(parsed)

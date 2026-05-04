import os
import sys
import glob
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
examples_dir = os.path.join(repo_root, "examples")

if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

try:
    from models.cnn2d_convgru import CNN2D_ConvGRU
except ImportError:
    # Fallback: assume mlnye is available on PYTHONPATH when running on cluster
    from models.cnn2d_convgru import CNN2D_ConvGRU  # type: ignore

try:
    from examples.gen_random_cracks import RandomCrackGenerator
except Exception:
    RandomCrackGenerator = None  # type: ignore


class CrackPropagationDataset(Dataset):
    """
    Dataset for crack propagation prediction on 2D phase fields.

    For each config directory (e.g. config_001) under data_root, we:
      - Ensure a 10-step propagation NPZ exists (phase_evolution_propagation.npz),
        building it from VTU/full simulation via RandomCrackGenerator if needed.
      - Load phase_field of shape (T, H, W), typically T <= 10.
      - Build sequences of length seq_len to predict the next step:
          [t, ..., t+seq_len-1] -> t+seq_len, with consecutive indices.
    """

    def __init__(self, data_root, seq_len=5, split="train", train_fraction=0.8, max_propagation_steps=10,
                 fracture_step_weight=None, fracture_step_only=False):
        super().__init__()
        assert split in ("train", "test")
        self.data_root = data_root
        self.seq_len = seq_len
        self.split = split
        self.max_propagation_steps = max_propagation_steps
        self.fracture_step_weight = fracture_step_weight  # if set (and not fracture_step_only), return weight per sample
        self.fracture_step_only = fracture_step_only  # if True: one sample per config = (first seq_len steps -> fracture step only)

        if RandomCrackGenerator is None:
            raise RuntimeError("RandomCrackGenerator could not be imported from examples.gen_random_cracks")

        all_configs = sorted(
            d for d in glob.glob(os.path.join(data_root, "config_*"))
            if os.path.isdir(d)
        )
        if not all_configs:
            raise ValueError(f"No config_* directories found under {data_root}")

        n_total = len(all_configs)
        n_train = int(round(train_fraction * n_total))
        n_train = min(max(n_train, 1), n_total - 1)

        if split == "train":
            self.config_dirs = all_configs[:n_train]
        else:
            self.config_dirs = all_configs[n_train:]

        if not self.config_dirs:
            raise ValueError(f"No config dirs selected for split='{split}' under {data_root}")

        print(f"{split.capitalize()} configs: {len(self.config_dirs)} / {n_total} (root={data_root})")

        self.samples = []  # list of (config_dir, input_indices, target_idx, is_fracture_step)

        if fracture_step_only:
            # One sample per config: input = first seq_len steps, target = ONLY the fracture step (sudden propagation)
            for cfg in tqdm(self.config_dirs, desc=f"Preparing {split} data"):
                arr = self._ensure_propagation_array(cfg)
                if arr is None or arr.ndim != 3 or arr.shape[0] < self.seq_len + 1:
                    continue
                T = arr.shape[0]
                delta = np.array([np.sum(np.abs(arr[t] - arr[t - 1])) for t in range(1, T)])
                fracture_target_idx = int(1 + np.argmax(delta))
                if fracture_target_idx < self.seq_len:
                    continue  # need at least seq_len steps before fracture step
                input_indices = list(range(0, self.seq_len))
                self.samples.append((cfg, input_indices, fracture_target_idx, True))
            if not self.samples:
                raise ValueError(f"No configs with fracture step >= {self.seq_len} for split='{split}'")
            print(f"{split.capitalize()} samples: {len(self.samples)} (one per config: first {self.seq_len} steps -> fracture step only)")
        else:
            for cfg in tqdm(self.config_dirs, desc=f"Preparing {split} data"):
                arr = self._ensure_propagation_array(cfg)
                if arr is None or arr.ndim != 3 or arr.shape[0] < self.seq_len + 1:
                    continue
                T = arr.shape[0]
                delta = np.array([np.sum(np.abs(arr[t] - arr[t - 1])) for t in range(1, T)])
                fracture_target_idx = int(1 + np.argmax(delta))
                for start in range(0, T - self.seq_len):
                    input_indices = list(range(start, start + self.seq_len))
                    target_idx = start + self.seq_len
                    is_fracture = target_idx == fracture_target_idx
                    self.samples.append((cfg, input_indices, target_idx, is_fracture))
            if not self.samples:
                raise ValueError(f"No sequences created for split='{split}' (check data_root={data_root})")
            n_fracture = sum(1 for s in self.samples if s[3])
            print(f"{split.capitalize()} sequences: {len(self.samples)} (seq_len={self.seq_len}), fracture-step samples: {n_fracture}")

        # Infer spatial size from first sample
        first_arr = self._ensure_propagation_array(self.samples[0][0])
        self.H, self.W = int(first_arr.shape[1]), int(first_arr.shape[2])

    def _ensure_propagation_array(self, cfg_dir):
        """
        Ensure phase_evolution_propagation.npz exists for this config, using
        the same logic as in RandomCrackGenerator (10-step propagation window).
        """
        npz_path = os.path.join(cfg_dir, "phase_evolution_propagation.npz")
        if not os.path.isfile(npz_path):
            # Build from VTU/full sim via RandomCrackGenerator logic
            try:
                arr = RandomCrackGenerator._load_phase_array(cfg_dir)  # type: ignore[attr-defined]
            except AttributeError:
                raise RuntimeError(
                    "RandomCrackGenerator._load_phase_array not found. "
                    "Please ensure examples/gen_random_cracks.py has the crack-propagation utilities."
                )
            if arr is None or arr.ndim != 3:
                return None
            RandomCrackGenerator.extract_propagation_frames(cfg_dir, arr, max_steps=self.max_propagation_steps)  # type: ignore[attr-defined]
        # Load propagation npz
        with np.load(npz_path) as z:
            if "phase_field" not in z:
                return None
            return np.asarray(z["phase_field"], dtype=np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cfg_dir, input_indices, target_idx, is_fracture_step = self.samples[idx]
        arr = self._ensure_propagation_array(cfg_dir)
        # arr: (T, H, W)
        input_seq = np.stack([arr[i] for i in input_indices], axis=0)  # (seq_len, H, W)
        target = arr[target_idx]  # (H, W)

        # Add channel dimension: (seq_len, 1, H, W), (1, H, W)
        input_seq = torch.from_numpy(input_seq[:, None, :, :]).float()
        target = torch.from_numpy(target[None, :, :]).float()
        if not self.fracture_step_only and self.fracture_step_weight is not None:
            w = float(self.fracture_step_weight) if is_fracture_step else 1.0
            return input_seq, target, w
        return input_seq, target


class CrackWeightedMSELoss(nn.Module):
    """MSE that upweights error at the crack (high phi) so sudden propagation is learned better."""
    def __init__(self, phi_thr=0.1, topk_frac=0.02, w_fg=20.0, w_bg=1.0, eps=1e-8):
        super().__init__()
        self.phi_thr = phi_thr
        self.topk_frac = topk_frac
        self.w_fg = w_fg
        self.w_bg = w_bg
        self.eps = eps

    def forward(self, pred, target):
        B, C, H, W = target.shape
        phi = target[:, 0:1]  # (B, 1, H, W)
        if self.topk_frac is not None and self.topk_frac < 1.0:
            flat = phi.view(B, -1)
            k = max(1, int(flat.shape[1] * self.topk_frac))
            _, idx = torch.topk(flat, k, dim=1)
            mask = torch.zeros_like(flat, device=target.device)
            mask.scatter_(1, idx, 1.0)
            mask = mask.view(B, 1, H, W)
        else:
            mask = (phi > self.phi_thr).float()
        weight = self.w_fg * mask + self.w_bg * (1 - mask)
        se = (pred - target) ** 2
        return (weight * se).sum() / (weight.sum() + self.eps)


def _plot_loss_evolution(train_losses, test_losses, save_path):
    """Plot train and test loss vs epoch."""
    plt.figure(figsize=(7, 5))
    epochs = np.arange(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label="Train loss", linewidth=2)
    plt.plot(epochs, test_losses, label="Test loss", linewidth=2)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss (MSE)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Loss plot saved: {save_path}")


def _plot_parity_phi(targets, predictions, save_path):
    """Parity plot: predicted phase field phi vs actual (single channel)."""
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    # (N, 1, H, W) -> flatten to 1D
    t_flat = targets[:, 0].flatten()
    p_flat = predictions[:, 0].flatten()
    plt.figure(figsize=(6, 5))
    mn = min(t_flat.min(), p_flat.min())
    mx = max(t_flat.max(), p_flat.max())
    ss_res = np.sum((t_flat - p_flat) ** 2)
    ss_tot = np.sum((t_flat - np.mean(t_flat)) ** 2) + 1e-12
    r2 = 1 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean((t_flat - p_flat) ** 2))
    plt.scatter(t_flat, p_flat, color="darkblue", alpha=0.3, s=1, rasterized=True,
                label=rf"$\phi$ ($R^2 = {r2:.3f}$, RMSE = {rmse:.3e})")
    plt.plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Perfect")
    plt.xlabel(r"Actual $\phi$", fontsize=12)
    plt.ylabel(r"Predicted $\phi$", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Parity plot saved: {save_path} (R² = {r2:.4f}, RMSE = {rmse:.4e})")


def train_crack_gru(
    data_root,
    output_dir,
    seq_len=5,
    max_propagation_steps=10,
    n_epochs=50,
    batch_size=8,
    learning_rate=1e-3,
    device="cuda",
    loss_type="fracture_step_weighted",
    loss_w_fg=20.0,
    fracture_step_weight=50.0,
    predict_delta=False,
    grad_weight=0.0,
    fracture_step_only=False,
):
    os.makedirs(output_dir, exist_ok=True)
    device = device if torch.cuda.is_available() and device == "cuda" else "cpu"

    print(f"Using device: {device}")
    print(f"Data root: {data_root}")
    print(f"Output dir: {output_dir}")
    if predict_delta:
        print("Mode: predict delta (phi_next = phi_last + delta); no clamp in loss so large deltas get full gradient")
    if grad_weight > 0:
        print(f"Gradient-matching loss: weight {grad_weight} (encourage sharp crack fronts)")
    if fracture_step_only:
        print("Strategy: one sample per config — input = first 9 steps, target = ONLY the fracture step (sudden propagation)")

    use_fracture_step_weights = (loss_type == "fracture_step_weighted") and not fracture_step_only
    if fracture_step_only:
        seq_len = 9
    train_ds = CrackPropagationDataset(
        data_root=data_root,
        seq_len=seq_len,
        split="train",
        train_fraction=0.8,
        max_propagation_steps=max_propagation_steps,
        fracture_step_weight=fracture_step_weight if use_fracture_step_weights else None,
        fracture_step_only=fracture_step_only,
    )
    test_ds = CrackPropagationDataset(
        data_root=data_root,
        seq_len=seq_len,
        split="test",
        train_fraction=0.8,
        max_propagation_steps=max_propagation_steps,
        fracture_step_weight=fracture_step_weight if use_fracture_step_weights else None,
        fracture_step_only=fracture_step_only,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    H, W = train_ds.H, train_ds.W
    print(f"Spatial size: H={H}, W={W}")

    # Phase field phi: 1 channel in, 1 channel out (no alpha_11/alpha_12)
    model = CNN2D_ConvGRU(
        image_size=H,
        C_hid=64,
        use_skip=False,
        use_stress=False,
        stress_dim=0,
        in_channels=1,
        out_channels=1,
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    if loss_type == "mse":
        criterion = nn.MSELoss()
        print("Loss: MSE (uniform)")
    elif loss_type == "crack_weighted":
        criterion = CrackWeightedMSELoss(phi_thr=0.1, topk_frac=0.02, w_fg=loss_w_fg, w_bg=1.0)
        print(f"Loss: crack-weighted MSE (w_fg={loss_w_fg}, focus on high-phi)")
    elif loss_type == "fracture_step_weighted":
        criterion = nn.MSELoss(reduction="none")
        print(f"Loss: MSE with weight {fracture_step_weight}x only on the one identified fracture step per config")
    else:
        criterion = nn.MSELoss()
        print("Loss: MSE")
    if fracture_step_only:
        # fracture_step_only uses (input, target) only — no per-sample weights; need scalar loss
        criterion = nn.MSELoss()
        print("  (fracture-step-only: using scalar MSE)")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_test_loss = float("inf")
    models_dir = os.path.join(output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    train_losses = []
    test_losses = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            if use_fracture_step_weights and len(batch) == 3:
                inputs, targets, weights = batch
                weights = weights.to(device)  # (B,)
            else:
                inputs, targets = batch[0], batch[1]
                weights = None
            inputs = inputs.to(device)  # (B, seq_len, 1, H, W)
            targets = targets.to(device)  # (B, 1, H, W)
            last_input = inputs[:, -1]  # (B, 1, H, W)
            raw_pred, _ = model(inputs)  # (B, 1, H, W)
            if predict_delta:
                # No clamp in loss so gradient can push large deltas for catastrophic step
                preds = last_input + raw_pred
            else:
                preds = raw_pred
            if loss_type == "fracture_step_weighted" and weights is not None:
                se = criterion(preds, targets)  # (B, 1, H, W)
                mse_per_sample = se.mean(dim=(1, 2, 3))  # (B,)
                loss = (weights * mse_per_sample).sum() / (weights.sum() + 1e-8)
            elif loss_type == "activity_weighted":
                activity = (targets - last_input).abs().sum(dim=(1, 2, 3))  # (B,)
                activity = activity / (activity.mean() + 1e-8)
                mse_per_sample = ((preds - targets) ** 2).mean(dim=(1, 2, 3))  # (B,)
                loss = (activity * mse_per_sample).sum() / (activity.sum() + 1e-8)
            else:
                loss = criterion(preds, targets)
            if grad_weight > 0:
                # Match spatial gradients so predictions have sharp fronts like targets
                px = preds[:, :, :, 1:] - preds[:, :, :, :-1]
                py = preds[:, :, 1:, :] - preds[:, :, :-1, :]
                tx = targets[:, :, :, 1:] - targets[:, :, :, :-1]
                ty = targets[:, :, 1:, :] - targets[:, :, :-1, :]
                loss = loss + grad_weight * (F.mse_loss(px, tx) + F.mse_loss(py, ty))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= max(n_batches, 1)
        train_losses.append(train_loss)

        # Evaluate
        model.eval()
        test_loss = 0.0
        n_test_batches = 0
        with torch.no_grad():
            for batch in test_loader:
                if use_fracture_step_weights and len(batch) == 3:
                    inputs, targets, weights = batch
                    weights = weights.to(device)
                else:
                    inputs, targets = batch[0], batch[1]
                    weights = None
                inputs = inputs.to(device)
                targets = targets.to(device)
                last_input = inputs[:, -1]
                raw_pred, _ = model(inputs)
                if predict_delta:
                    preds = last_input + raw_pred
                else:
                    preds = raw_pred
                if loss_type == "fracture_step_weighted" and weights is not None:
                    se = criterion(preds, targets)
                    mse_per_sample = se.mean(dim=(1, 2, 3))
                    loss = (weights * mse_per_sample).sum() / (weights.sum() + 1e-8)
                elif loss_type == "activity_weighted":
                    activity = (targets - last_input).abs().sum(dim=(1, 2, 3))
                    activity = activity / (activity.mean() + 1e-8)
                    mse_per_sample = ((preds - targets) ** 2).mean(dim=(1, 2, 3))
                    loss = (activity * mse_per_sample).sum() / (activity.sum() + 1e-8)
                else:
                    loss = criterion(preds, targets)
                if grad_weight > 0:
                    px = preds[:, :, :, 1:] - preds[:, :, :, :-1]
                    py = preds[:, :, 1:, :] - preds[:, :, :-1, :]
                    tx = targets[:, :, :, 1:] - targets[:, :, :, :-1]
                    ty = targets[:, :, 1:, :] - targets[:, :, :-1, :]
                    loss = loss + grad_weight * (F.mse_loss(px, tx) + F.mse_loss(py, ty))
                test_loss += loss.item()
                n_test_batches += 1
        test_loss /= max(n_test_batches, 1)
        test_losses.append(test_loss)

        print(f"Epoch {epoch}/{n_epochs}: train_loss={train_loss:.4e}, test_loss={test_loss:.4e}")

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            torch.save(model.state_dict(), os.path.join(models_dir, "best_crack_gru.pth"))

    print(f"Training complete. Best test loss: {best_test_loss:.4e}")

    # Save loss history and run config (for eval: predict_delta)
    loss_history_path = os.path.join(output_dir, "train_losses.json")
    with open(loss_history_path, "w") as f:
        json.dump({"train_losses": train_losses, "test_losses": test_losses}, f, indent=2)
    print(f"  Loss history saved: {loss_history_path}")
    run_config_path = os.path.join(output_dir, "train_config.json")
    with open(run_config_path, "w") as f:
        json.dump({"predict_delta": predict_delta, "seq_len": seq_len, "grad_weight": grad_weight, "fracture_step_only": fracture_step_only}, f, indent=2)
    print(f"  Run config saved: {run_config_path}")

    # Loss evolution plot
    _plot_loss_evolution(train_losses, test_losses, os.path.join(output_dir, "loss_plot.png"))

    # Parity plot on test set (using best model)
    model.load_state_dict(torch.load(os.path.join(models_dir, "best_crack_gru.pth"), map_location=device))
    model.eval()
    all_targets = []
    all_preds = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Collecting test preds for parity"):
            inputs = batch[0].to(device)
            targets = batch[1]
            raw_pred, _ = model(inputs)
            if predict_delta:
                preds = (inputs[:, -1] + raw_pred).clamp(0.0, 1.0)
            else:
                preds = raw_pred
            all_preds.append(preds.cpu())
            all_targets.append(targets)
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    _plot_parity_phi(all_targets, all_preds, os.path.join(output_dir, "parity_plot.png"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train CNN2D-ConvGRU on crack propagation (5-step -> next-step).")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory with config_*/phase_evolution_propagation.(npz|vtu) (e.g. ../examples/ResultsDir_random_cracks)")
    parser.add_argument("--output_dir", type=str, default="./results_crack_gru")
    parser.add_argument("--seq_len", type=int, default=5, help="Number of previous steps to use as input (default: 5)")
    parser.add_argument("--max_propagation_steps", type=int, default=10,
                        help="Max number of propagation steps to extract per simulation (default: 10)")
    parser.add_argument("--n_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--loss", type=str, default="fracture_step_weighted",
                        choices=["mse", "crack_weighted", "activity_weighted", "fracture_step_weighted"],
                        help="mse=uniform; crack_weighted=emphasize crack pixels; activity_weighted=emphasize high-activity steps; fracture_step_weighted=weight only the one identified fracture step per config")
    parser.add_argument("--loss_w_fg", type=float, default=20.0,
                        help="Foreground weight for crack_weighted loss (default 20)")
    parser.add_argument("--fracture_step_weight", type=float, default=50.0,
                        help="Weight applied only to the single fracture step per config when --loss fracture_step_weighted (default 50)")
    parser.add_argument("--predict_delta", action="store_true",
                        help="Predict change (delta); phi_next = phi_last + delta. No clamp in loss so large deltas get full gradient.")
    parser.add_argument("--grad_weight", type=float, default=0.15,
                        help="Weight for gradient-matching loss (default 0.15, 0 to disable)")
    parser.add_argument("--fracture_step_only", action="store_true",
                        help="One sample per config: input = first 9 steps, target = ONLY the fracture step (sudden propagation)")

    args = parser.parse_args()
    train_crack_gru(
        data_root=args.data_root,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        max_propagation_steps=args.max_propagation_steps,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
        loss_type=args.loss,
        loss_w_fg=args.loss_w_fg,
        fracture_step_weight=args.fracture_step_weight,
        predict_delta=args.predict_delta,
        grad_weight=args.grad_weight,
        fracture_step_only=args.fracture_step_only,
    )


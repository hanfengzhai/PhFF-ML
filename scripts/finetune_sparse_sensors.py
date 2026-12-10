"""Sparse-sensor fine-tuning of CNN2D-ConvGRU using solid and crack-interface mask weights."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.surrogate import (
    MaskLossSpec,
    PathManifest,
    SensorSpec,
    SparseSensorDataset,
    default_fracture_state_spec,
    eval_sequential_rollout_suite,
    eval_single_step_suite,
    load_surrogate_model,
    masked_vector_loss,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_kwargs):
        return iterable


def evaluate_epoch_loss(model, loader, mask_spec, device):
    """Evaluate total phase-field plus masked displacement loss across a data loader."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    with torch.no_grad():
        for x_phi, x_disp, y in loader:
            x_phi, x_disp, y = x_phi.to(device), x_disp.to(device), y.to(device)
            out, _ = model(x_phi, x_disp)
            loss = F.mse_loss(out[:, 0], y[:, 0]) + masked_vector_loss(out[:, 1:], y[:, 1:], y[:, 0], mask_spec)
            total_loss += float(loss.item()) * x_phi.size(0)
            n_samples += x_phi.size(0)
    return total_loss / max(n_samples, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune CNN2D-ConvGRU under sparse sensor inputs.")
    parser.add_argument("--config", default=None, help="Path to JSON path manifest")
    parser.add_argument("--ml-root", default=None, help="Override ML source directory")
    parser.add_argument("--results-dir", default=None, help="Override pretrained results directory")
    parser.add_argument("--data-root", default=None, help="Override trajectory dataset root")
    parser.add_argument("--sensor-kind", choices=["grid", "boundary", "scattered"], required=True)
    parser.add_argument("--sensor-param", type=int, required=True)
    parser.add_argument("--use-sensor-scale", action="store_true", default=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    manifest = PathManifest.from_json(args.config) if args.config else PathManifest.from_env()
    ml_root = manifest.resolve("ml_root", args.ml_root)
    results_dir = Path(args.results_dir) if args.results_dir else (Path(manifest.results_dir) if manifest.results_dir else None)
    data_root = manifest.resolve("random_cracks_dir", args.data_root)

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_spec = default_fracture_state_spec()
    sensor_spec = SensorSpec(kind=args.sensor_kind, param=args.sensor_param, use_sensor_scale=args.use_sensor_scale)
    print(f"[finetune] sensor={sensor_spec.kind}:{sensor_spec.param}, sensor_scale={sensor_spec.use_sensor_scale}, device={device}", flush=True)

    model, train_cfg, u_mag_scale = load_surrogate_model(ml_root, results_dir=results_dir, device=device)
    mask_spec = MaskLossSpec.from_train_config(train_cfg)

    # Disjoint split: train 1..65, val 66..75 (selection only), locked report set 76..100
    train_ds = SparseSensorDataset(data_root, list(range(1, 66)), u_mag_scale, sensor_spec, state_spec=state_spec, stride=4, show_progress=True)
    val_ds = SparseSensorDataset(data_root, list(range(66, 76)), u_mag_scale, sensor_spec, state_spec=state_spec, stride=8)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_ckpt = out_dir / "best_sparse.pth"
    history = []

    for ep in tqdm(range(1, args.epochs + 1), desc="Fine-tuning epochs"):
        model.train()
        train_loss = 0.0
        n_train = 0
        for x_phi, x_disp, y in train_loader:
            x_phi, x_disp, y = x_phi.to(device), x_disp.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out, _ = model(x_phi, x_disp)
            loss_phi = F.mse_loss(out[:, 0], y[:, 0])
            loss_u = masked_vector_loss(out[:, 1:], y[:, 1:], y[:, 0], mask_spec)
            loss = loss_phi + loss_u
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += float(loss.item()) * x_phi.size(0)
            n_train += x_phi.size(0)
        sched.step()

        train_loss /= max(n_train, 1)
        val_loss = evaluate_epoch_loss(model, val_loader, mask_spec, device)
        history.append({"epoch": ep, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_ckpt)
        print(f"  ep {ep:02d}/{args.epochs} | train={train_loss:.3e} val={val_loss:.3e} ({time.time() - t0:.1f}s)", flush=True)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.eval()
    test_single = eval_single_step_suite(
        model, data_root, list(range(76, 101)), device, u_mag_scale,
        sensor_spec=sensor_spec, state_spec=state_spec, max_steps_per_cfg=24, show_progress=True,
    )
    test_rollout = eval_sequential_rollout_suite(
        model, data_root, [76, 77, 80, 82, 92], device, u_mag_scale,
        sensor_spec=sensor_spec, state_spec=state_spec, show_progress=True,
    )
    summary = {
        "sensor_kind": sensor_spec.kind,
        "sensor_param": sensor_spec.param,
        "use_sensor_scale": sensor_spec.use_sensor_scale,
        "mask_loss_spec": vars(mask_spec),
        "best_val_loss": best_val,
        "history": history,
        "locked_test_single_step": test_single,
        "locked_test_rollout": test_rollout,
    }
    out_json = out_dir / "sparse_finetune_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Saved {out_json}", flush=True)

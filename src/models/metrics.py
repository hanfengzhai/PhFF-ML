"""Evaluation metrics for benchmark rollouts (R², MAPE)."""

import numpy as np

from .dataset_phase_disp import PHASE_SHIFT
from .plot_diagnostics import M_TO_MM, PlotDiagnostics


def compute_r2(target, pred):
    return PlotDiagnostics._compute_r2(target, pred)


def compute_mape(target, pred, eps=1e-8):
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    denom = np.maximum(np.abs(target), eps)
    return float(np.mean(np.abs(pred - target) / denom) * 100.0)


def _denormalise_with_step_scale(u_norm, u_step_scale):
    from .dataset_phase_disp import U_NORM_HALF_RANGE, U_NORM_MIDPOINT
    return ((u_norm - U_NORM_MIDPOINT) / U_NORM_HALF_RANGE) * float(u_step_scale)


def score_config_samples(model, device, test_ds, config_id, bounds):
    """Per-channel R² and MAPE for all one-step samples of one config."""
    import torch

    cfg_ids = list(test_ds.config_ids)
    if config_id not in cfg_ids:
        raise ValueError(f"config_id {config_id} not in test set {cfg_ids}")

    buckets = {"phi": ([], []), "ux": ([], []), "uy": ([], [])}
    with torch.no_grad():
        for i in range(len(test_ds)):
            cfg_idx, _ = test_ds.samples[i]
            cid = test_ds.config_ids[cfg_idx]
            if cid != config_id:
                continue
            x_phi, x_disp, y, u_step_scale = test_ds[i]
            pred, _ = model(
                x_phi.unsqueeze(0).to(device),
                x_disp.unsqueeze(0).to(device),
            )
            pred = pred[0].cpu().numpy()
            y = y.numpy()
            u_step_scale = float(u_step_scale.item())
            for c, (lo, hi) in enumerate(bounds):
                np.clip(pred[c], lo, hi, out=pred[c])
            buckets["phi"][0].append((y[0] - PHASE_SHIFT).reshape(-1))
            buckets["phi"][1].append((pred[0] - PHASE_SHIFT).reshape(-1))
            ux_t = _denormalise_with_step_scale(y[1], u_step_scale) * M_TO_MM
            ux_p = _denormalise_with_step_scale(pred[1], u_step_scale) * M_TO_MM
            buckets["ux"][0].append(np.asarray(ux_t, dtype=np.float64).reshape(-1))
            buckets["ux"][1].append(np.asarray(ux_p, dtype=np.float64).reshape(-1))
            uy_t = _denormalise_with_step_scale(y[2], u_step_scale) * M_TO_MM
            uy_p = _denormalise_with_step_scale(pred[2], u_step_scale) * M_TO_MM
            buckets["uy"][0].append(np.asarray(uy_t, dtype=np.float64).reshape(-1))
            buckets["uy"][1].append(np.asarray(uy_p, dtype=np.float64).reshape(-1))

    out = {}
    for ch in ("phi", "ux", "uy"):
        t = np.concatenate(buckets[ch][0])
        p = np.concatenate(buckets[ch][1])
        out[ch] = {"r2": compute_r2(t, p), "mape": compute_mape(t, p)}
    return out


def score_all_configs(model, device, test_ds, bounds):
    from tqdm import tqdm

    per_config = {}
    for cid in tqdm(test_ds.config_ids, desc="Benchmark metrics per config"):
        per_config[str(int(cid))] = score_config_samples(model, device, test_ds, int(cid), bounds)
    return per_config


def aggregate_metrics(per_config):
    keys = ("phi", "ux", "uy")
    agg = {}
    for ch in keys:
        r2_vals = [per_config[c][ch]["r2"] for c in per_config]
        mape_vals = [per_config[c][ch]["mape"] for c in per_config]
        agg[f"{ch}_r2_mean"] = float(np.mean(r2_vals))
        agg[f"{ch}_mape_mean"] = float(np.mean(mape_vals))
    agg["mean_r2"] = float(np.mean([agg[f"{k}_r2_mean"] for k in keys]))
    agg["mean_mape"] = float(np.mean([agg[f"{k}_mape_mean"] for k in keys]))
    return agg

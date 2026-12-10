#!/usr/bin/env python3
"""Benchmark FEM vs surrogate rollout wall time and plot per-config speedup.

Uses the same ten configurations as the damage-ratio evolution figures:
  - 256x256: test-set configs from damage_ratio_evolution.npz
  - 512x512: training-ensemble configs 1--10 from damage_ratio_evolution_512.npz

FEM reference wall time is recovered from archival generation artifacts:
  - 256: elapsed time between initial and final phase-field PNG timestamps
  - 512: sum of inter-VTU write intervals during the FEniCS solve loop

Surrogate wall time is measured on CPU with teacher-forced one-step rollouts
(matching the damage-ratio evaluation protocol in train_convgru.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ML_ROOT = os.path.join(_REPO_ROOT, "machine_learning")
_ML_PKG = os.path.join(_ML_ROOT, "ml")
for path in (_ML_PKG, _ML_ROOT, _REPO_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from dataset_phase_disp import PHASE_SHIFT, PhaseDispDataset  # noqa: E402
from src.plot_style import ensure_plot_style, FONT_SIZE  # noqa: E402
from src.surrogate.evaluator import load_surrogate_model  # noqa: E402

CASES = {
    "256": {
        "data_root": os.path.join(_REPO_ROOT, "examples", "ResultsDir_random_cracks"),
        "config_ids": [76, 77, 80, 81, 84, 86, 87, 94, 98, 100],
        "sensor_n": 32,
        "seq_len": 10,
        "title": r"Speedup vs.\ FEM ($256\times256$ test-set rollouts)",
        "plot_name": "rollout_speedup_256.png",
    },
    "512": {
        "data_root": os.path.join(
            _REPO_ROOT, "examples", "ResultsDir_random_cracks_512_dense10_24cracks"),
        "config_ids": list(range(1, 11)),
        "sensor_n": 64,
        "seq_len": 10,
        "title": r"Speedup vs.\ FEM ($512\times512$ training-ensemble rollouts)",
        "plot_name": "rollout_speedup_512.png",
    },
}

_FONT_SIZE = FONT_SIZE


def _config_dir(data_root, config_id):
    return os.path.join(data_root, f"config_{int(config_id):03d}")


def fem_wall_seconds_256(config_dir):
    """Wall-clock span of the reference FEniCS run (initial -> final phase PNG)."""
    inits = sorted(glob.glob(os.path.join(config_dir, "initial_phase_field*.png")))
    finals = sorted(glob.glob(os.path.join(config_dir, "final_phase_field*.png")))
    if not inits or not finals:
        raise FileNotFoundError(f"Missing initial/final phase PNG under {config_dir}")
    return float(os.path.getmtime(finals[0]) - os.path.getmtime(inits[0]))


def fem_wall_seconds_512(config_dir):
    """Wall-clock span from consecutive displacement VTU writes during the FEM solve."""
    vtus = sorted(glob.glob(os.path.join(config_dir, "displacement*.vtu")))
    if len(vtus) < 2:
        raise FileNotFoundError(f"Need >=2 displacement VTUs under {config_dir}")
    deltas = [
        os.path.getmtime(vtus[i + 1]) - os.path.getmtime(vtus[i])
        for i in range(len(vtus) - 1)
    ]
    return float(sum(deltas))


def fem_wall_seconds(case_key, config_dir):
    if case_key == "256":
        return fem_wall_seconds_256(config_dir)
    return fem_wall_seconds_512(config_dir)


@torch.no_grad()
def surrogate_rollout_wall_seconds(model, dataset, config_id, device, bounds, seq_len):
    """CPU wall time for teacher-forced one-step predictions (steps seq_len .. T-1)."""
    lo0, hi0 = bounds
    cfg_idx = dataset.config_ids.index(int(config_id))
    phase, _, _, _, _ = dataset._load_config(dataset.config_dirs[cfg_idx])
    T = int(phase.shape[0])
    if T <= seq_len:
        return 0.0, T

    # Warm-up one forward pass so JIT / thread pools are settled.
    x_phi, x_disp, _, _ = dataset.build_sample(cfg_idx, seq_len)
    model(x_phi.unsqueeze(0).to(device), x_disp.unsqueeze(0).to(device))

    t0 = time.perf_counter()
    for k in range(seq_len, T):
        x_phi, x_disp, _, _ = dataset.build_sample(cfg_idx, k)
        pred, _ = model(
            x_phi.unsqueeze(0).to(device, non_blocking=False),
            x_disp.unsqueeze(0).to(device, non_blocking=False),
        )
        pred_phi = pred[0, 0].cpu().numpy()
        np.clip(pred_phi, lo0, hi0, out=pred_phi)
    elapsed = time.perf_counter() - t0
    n_pred_steps = T - seq_len
    return float(elapsed), int(T)


def _format_speedup_label(speedup):
    if speedup >= 100:
        return f"{speedup:.0f}x"
    if speedup >= 10:
        return f"{speedup:.1f}x"
    return f"{speedup:.2f}x"


def plot_speedup_bars(case_key, rows, out_path):
    ensure_plot_style()
    labels = [f"{int(r['config_id']):03d}" for r in rows]
    speedups = [float(r["speedup"]) for r in rows]
    bar_labels = [_format_speedup_label(s) for s in speedups]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    x = np.arange(len(labels))
    colors = plt.get_cmap("coolwarm")(np.linspace(0.05, 0.95, len(labels)))
    ax.bar(x, speedups, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Configuration ID", fontsize=_FONT_SIZE)
    ax.set_ylabel("Speedup (FEM / surrogate)", fontsize=_FONT_SIZE)
    ax.set_title(CASES[case_key]["title"], fontsize=_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=_FONT_SIZE)
    ax.grid(True, axis="y", alpha=0.3)

    ymax = max(speedups) if speedups else 1.0
    pad = ymax * 0.02
    for xi, val, txt in zip(x, speedups, bar_labels):
        ax.text(xi, val + pad, txt, ha="center", va="bottom", fontsize=_FONT_SIZE)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def load_model_and_bounds(results_dir, grid_size, device):
    model, cfg, u_mag_scale = load_surrogate_model(
        _ML_PKG,
        results_dir=results_dir,
        grid_size=grid_size,
        device=device,
    )
    bounds = (PHASE_SHIFT, PHASE_SHIFT + 1.0)
    return model, bounds, cfg, u_mag_scale


def benchmark_case(case_key, results_dir, out_dir, device, repeats, data_root_override=None, config_ids_override=None):
    spec = CASES[case_key]
    data_root = data_root_override or spec["data_root"]
    config_ids = list(config_ids_override) if config_ids_override else list(spec["config_ids"])
    seq_len = spec["seq_len"]

    grid_size = 256 if case_key == "256" else 512
    model, bounds, _, u_mag_scale = load_model_and_bounds(results_dir, grid_size, device)

    dataset = PhaseDispDataset(
        data_root,
        first_config=min(config_ids),
        last_config=max(config_ids),
        seq_len=seq_len,
        sensor_n=spec["sensor_n"],
        config_ids=config_ids,
        u_mag_scale=u_mag_scale,
        cache_size=max(len(config_ids), 8),
    )

    rows = []
    for cid in config_ids:
        cfg_dir = _config_dir(data_root, cid)
        fem_s = fem_wall_seconds(case_key, cfg_dir)

        sur_times = []
        n_steps = 0
        for _ in range(repeats):
            sur_s, n_steps = surrogate_rollout_wall_seconds(
                model, dataset, cid, device, bounds, seq_len)
            sur_times.append(sur_s)
        sur_s = float(np.median(sur_times))
        speedup = fem_s / max(sur_s, 1e-9)

        rows.append({
            "config_id": int(cid),
            "n_steps": int(n_steps),
            "n_prediction_steps": int(max(n_steps - seq_len, 0)),
            "fem_wall_seconds": fem_s,
            "surrogate_wall_seconds": sur_s,
            "surrogate_repeats": repeats,
            "surrogate_repeat_seconds": sur_times,
            "speedup": speedup,
        })
        print(
            f"[{case_key}] config {cid:03d}: "
            f"FEM {fem_s:.1f}s, surrogate {sur_s:.3f}s -> {speedup:.1f}x"
        )

    json_path = os.path.join(out_dir, f"rollout_speedup_{case_key}.json")
    with open(json_path, "w") as f:
        json.dump({
            "case": case_key,
            "grid_size": grid_size,
            "data_root": data_root,
            "config_ids": config_ids,
            "device": device,
            "seq_len": seq_len,
            "sensor_n": spec["sensor_n"],
            "results": rows,
        }, f, indent=2)

    plot_path = os.path.join(out_dir, spec["plot_name"])
    plot_speedup_bars(case_key, rows, plot_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {plot_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results_dir",
        default=os.path.join(_ML_ROOT, "results_convgru"),
        help="Directory with train_config.json, norm_cache.json, models/best_convgru.pth",
    )
    parser.add_argument(
        "--out_dir",
        default=os.path.join(os.path.dirname(__file__), "results", "rollout_speedup"),
    )
    parser.add_argument(
        "--cases", nargs="+", choices=sorted(CASES), default=sorted(CASES),
        help="Which resolution cases to benchmark (default: both).",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--repeats", type=int, default=1,
        help="Repeat surrogate timing and take the median (default: 1).",
    )
    parser.add_argument("--data_root", default=None, help="Optional dataset root override.")
    parser.add_argument("--config_ids", default="", help="Optional comma-separated config IDs.")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU.")
        device = "cpu"

    override_ids = [int(tok.strip()) for tok in args.config_ids.split(",") if tok.strip()] or None
    os.makedirs(args.out_dir, exist_ok=True)
    for case_key in args.cases:
        benchmark_case(
            case_key,
            args.results_dir,
            args.out_dir,
            device,
            args.repeats,
            data_root_override=args.data_root,
            config_ids_override=override_ids,
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ad hoc 256 damage-ratio evolution plot (test-set configs from damage_ratio_evolution.npz).

Aligned with the original ``damage_ratio_evolution.png`` pipeline:
  - data: ResultsDir_random_cracks (test configs 76--100)
  - sensor_n=32, seq_len=10, teacher-forced one-step phi predictions

Examples:
  python3 ml/adhoc_plot_damage_ratio_256.py
  python3 ml/adhoc_plot_damage_ratio_256.py --recompute --device cuda
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from adhoc_plot_damage_ratio_512 import (
    build_model,
    compute_series_from_phi_trajectory,
    load_series_from_npz,
    plot_soft_eta,
    plot_soft_eta_calibrated,
    resolve_paths,
    series_to_npz_dict,
    summarize_series,
)
from dataset_phase_disp import PhaseDispDataset

# Same ten test configs as machine_learning/results_convgru/damage_ratio_evolution.npz
DATA_ROOT = "../examples/ResultsDir_random_cracks"
RESULTS_DIR = "./results_convgru"
CONFIG_IDS = [76, 77, 80, 81, 84, 86, 87, 94, 98, 100]
SENSOR_N = 32
SEQ_LEN = 10
DEFAULT_NPZ = os.path.join(RESULTS_DIR, "damage_ratio_evolution_256_soft.npz")
DEFAULT_OUTPUT_SOFT = os.path.join(RESULTS_DIR, "damage_ratio_evolution_soft.png")
DEFAULT_OUTPUT_SOFT_CAL = os.path.join(
    RESULTS_DIR, "damage_ratio_evolution_soft_calibrated.png")


def main():
    parser = argparse.ArgumentParser(
        description="Ad hoc 256 damage-ratio evolution plot (test-set configs).")
    parser.add_argument(
        "--recompute", action="store_true",
        help="Re-run model inference and refresh the soft-series NPZ cache.")
    parser.add_argument("--npz", type=str, default=DEFAULT_NPZ)
    parser.add_argument("--output-soft", type=str, default=DEFAULT_OUTPUT_SOFT)
    parser.add_argument(
        "--output-soft-calibrated", type=str, default=DEFAULT_OUTPUT_SOFT_CAL)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir, data_root = resolve_paths(script_dir, RESULTS_DIR, DATA_ROOT)
    npz_path = args.npz if os.path.isabs(args.npz) else os.path.join(
        results_dir, os.path.basename(args.npz))

    if args.recompute or not os.path.isfile(npz_path):
        config_path = os.path.join(results_dir, "train_config.json")
        norm_path = os.path.join(results_dir, "norm_cache.json")
        ckpt_path = os.path.join(results_dir, "models", "best_convgru.pth")
        for p in (config_path, norm_path, ckpt_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Required artifact not found: {p}")

        with open(config_path) as f:
            cfg = json.load(f)
        with open(norm_path) as f:
            norm = json.load(f)

        device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
        print(f"Recomputing 256 damage-ratio series on device: {device}")
        print(f"  data_root: {data_root}")
        print(f"  configs:   {CONFIG_IDS}")
        print(f"  sensor_n:  {SENSOR_N}")

        u_mag_scale = norm.get(
            "u_mag_scale",
            max(float(norm.get("u_x_max", 1e-12)), float(norm.get("u_y_max", 1e-12))))
        dataset = PhaseDispDataset(
            data_root=data_root,
            first_config=min(CONFIG_IDS),
            last_config=max(CONFIG_IDS),
            seq_len=cfg.get("seq_len", SEQ_LEN),
            sensor_n=SENSOR_N,
            cache_size=cfg.get("cache_size", 64),
            config_ids=CONFIG_IDS,
            u_mag_scale=u_mag_scale,
        )
        model = build_model(ckpt_path, cfg, norm, dataset.H, device)
        series = compute_series_from_phi_trajectory(
            model, dataset, CONFIG_IDS, device, seq_len=dataset.seq_len)
        np.savez_compressed(npz_path, **series_to_npz_dict(series))
        print(f"Saved series cache: {npz_path}")
    else:
        print(f"Loading cached series: {npz_path}")
        series = load_series_from_npz(npz_path)
        if not all("gt_soft" in s and "pred_soft" in s for s in series):
            raise ValueError(
                "Cached NPZ has no soft eta rows. Re-run with --recompute.")

    summarize_series(series, seq_len=SEQ_LEN)

    soft_path = args.output_soft if os.path.isabs(args.output_soft) else os.path.join(
        results_dir, os.path.basename(args.output_soft))
    plot_soft_eta(series, soft_path, seq_len=SEQ_LEN)
    print(f"Saved soft-eta plot: {soft_path}")

    cal_path = args.output_soft_calibrated if os.path.isabs(args.output_soft_calibrated) \
        else os.path.join(results_dir, os.path.basename(args.output_soft_calibrated))
    plot_soft_eta_calibrated(series, cal_path, seq_len=SEQ_LEN)
    print(f"Saved calibrated soft-eta plot: {cal_path}")


if __name__ == "__main__":
    main()

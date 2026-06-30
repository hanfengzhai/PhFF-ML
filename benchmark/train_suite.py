#!/usr/bin/env python3
"""Run spatial or temporal architecture benchmark suites."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ML_DIR = os.path.join(_REPO_ROOT, "machine_learning")
_DEFAULT_DATA = os.path.join(_REPO_ROOT, "examples", "ResultsDir_random_cracks")
_RESULTS_ROOT = os.path.join(_REPO_ROOT, "benchmark", "results")


def _load_suite(path):
    with open(path) as f:
        return json.load(f)


_PRODUCTION_BASELINE_FLAGS = [
    "--use_fno_refiner",
    "--fno_refiner_scale", "0.1",
    "--fno_width", "48",
    "--fno_modes_x", "16",
    "--fno_modes_y", "16",
    "--mask_softness", "0.05",
    "--interface_band", "0.05",
]


def _benchmark_train_args(backbone, suite, output_dir, data_root, extra):
    cmd = [
        sys.executable, "ml/train_convgru.py",
        "--data_root", data_root,
        "--output_dir", output_dir,
        "--train_first_config", "1",
        "--train_last_config", "50",
        "--seq_len", "10",
        "--sensor_n", "32",
        "--hidden_channels", "32",
        "--schedule_mode", "phi_then_disp",
        "--phi_stage_epochs", "30",
        "--disp_stage_epochs", "60",
        "--finetune_epochs", "10",
        "--mask_type", "sigmoid",
        "--mask_threshold", "1.5",
        "--interface_weight", "3.0",
        "--fracture_zero_weight", "0.1",
        "--lambda_phys", "1e-6",
        "--n_epochs", str(extra.get("n_epochs", 100)),
        "--batch_size", str(extra.get("batch_size", 1)),
        "--learning_rate", "1e-3",
        "--seq2one_backbone", backbone,
        "--benchmark_suite", suite,
        "--match_param_budget",
        "--export_benchmark_metrics",
        "--device", extra.get("device", "cuda"),
    ]
    if backbone == "cnn2d_convgru":
        # Match production training (submit/common/train_model_run.sh): FNO refiner + val 51–55.
        cmd.extend(_PRODUCTION_BASELINE_FLAGS)
        cmd.extend([
            "--test_first_config", "51",
            "--test_last_config", "55",
            "--benchmark_eval_first_config", "51",
            "--benchmark_eval_last_config", "100",
        ])
    else:
        cmd.extend([
            "--test_first_config", "51",
            "--test_last_config", "100",
        ])
    return cmd + extra.get("pass_through", [])


def run_suite(suite_name, config_path, data_root, results_root, dry_run=False, extra=None):
    extra = extra or {}
    spec = _load_suite(config_path)
    suite = spec.get("suite", suite_name)
    backbones = spec["backbones"]
    for backbone in backbones:
        out_dir = os.path.join(results_root, suite, backbone)
        os.makedirs(out_dir, exist_ok=True)
        cmd = _benchmark_train_args(backbone, suite, out_dir, data_root, extra)
        print("=" * 72)
        print(f"Benchmark: suite={suite} backbone={backbone}")
        print(f"Output: {out_dir}")
        print(" ".join(cmd))
        if dry_run:
            continue
        subprocess.run(cmd, cwd=_ML_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(description="Train architecture benchmark suites.")
    parser.add_argument("--suite", choices=("spatial", "temporal", "both"), default="both")
    parser.add_argument("--data_root", default=_DEFAULT_DATA)
    parser.add_argument("--results_root", default=_RESULTS_ROOT)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    configs = {
        "spatial": os.path.join(os.path.dirname(__file__), "configs", "spatial_suite.json"),
        "temporal": os.path.join(os.path.dirname(__file__), "configs", "temporal_suite.json"),
    }
    suites = ("spatial", "temporal") if args.suite == "both" else (args.suite,)
    extra = {
        "n_epochs": args.n_epochs,
        "batch_size": args.batch_size,
        "device": args.device,
    }
    for name in suites:
        run_suite(name, configs[name], args.data_root, args.results_root, args.dry_run, extra)


if __name__ == "__main__":
    main()

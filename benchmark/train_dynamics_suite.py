#!/usr/bin/env python3
"""Training-dynamics benchmark: epoch-length and optimizer sweeps for cnn2d_convgru."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ML_DIR = os.path.join(_REPO_ROOT, "machine_learning")
_DEFAULT_DATA = os.path.join(_REPO_ROOT, "examples", "ResultsDir_random_cracks")
_RESULTS_ROOT = os.path.join(_REPO_ROOT, "benchmark", "results", "training_dynamics")
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "training_dynamics_suite.json")

_PRODUCTION_BASELINE_FLAGS = [
    "--use_fno_refiner",
    "--fno_refiner_scale", "0.1",
    "--fno_width", "48",
    "--fno_modes_x", "16",
    "--fno_modes_y", "16",
    "--mask_softness", "0.05",
    "--interface_band", "0.05",
]


def _load_spec(path):
    with open(path) as f:
        return json.load(f)


def _scaled_stages(n_epochs, ref_epochs, ref_stages):
    scale = float(n_epochs) / float(ref_epochs)
    phi = max(1, int(round(ref_stages["phi_stage_epochs"] * scale)))
    disp = max(1, int(round(ref_stages["disp_stage_epochs"] * scale)))
    finetune = max(1, int(round(ref_stages["finetune_epochs"] * scale)))
    total = phi + disp + finetune
    if total != n_epochs:
        finetune = max(1, n_epochs - phi - disp)
    return phi, disp, finetune


def _build_train_cmd(output_dir, data_root, extra):
    spec = extra["spec"]
    n_epochs = int(extra["n_epochs"])
    optimizer = extra.get("optimizer", "adam")
    ref_epochs = int(spec.get("reference_epochs", 100))
    ref_stages = spec.get("reference_stages", {
        "phi_stage_epochs": 30,
        "disp_stage_epochs": 60,
        "finetune_epochs": 10,
    })
    if extra.get("scale_stages", True):
        phi_ep, disp_ep, fin_ep = _scaled_stages(n_epochs, ref_epochs, ref_stages)
    else:
        phi_ep = int(ref_stages["phi_stage_epochs"])
        disp_ep = int(ref_stages["disp_stage_epochs"])
        fin_ep = int(ref_stages["finetune_epochs"])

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
        "--phi_stage_epochs", str(phi_ep),
        "--disp_stage_epochs", str(disp_ep),
        "--finetune_epochs", str(fin_ep),
        "--mask_type", "sigmoid",
        "--mask_threshold", "1.5",
        "--interface_weight", "3.0",
        "--fracture_zero_weight", "0.1",
        "--lambda_phys", "1e-6",
        "--n_epochs", str(n_epochs),
        "--batch_size", str(extra.get("batch_size", 1)),
        "--learning_rate", str(extra.get("learning_rate", 1e-3)),
        "--optimizer", optimizer,
        "--seq2one_backbone", spec.get("backbone", "cnn2d_convgru"),
        "--benchmark_suite", "training_dynamics",
        "--match_param_budget",
        "--export_benchmark_metrics",
        "--save_checkpoints",
        "--checkpoint_schedule", "auto",
        "--checkpoint_interval", str(extra.get("checkpoint_interval", 25)),
        "--device", extra.get("device", "cuda"),
        "--test_first_config", "51",
        "--test_last_config", "60",
        "--benchmark_eval_first_config", "61",
        "--benchmark_eval_last_config", "100",
    ]
    cmd.extend(_PRODUCTION_BASELINE_FLAGS)
    return cmd


def _run(cmd, dry_run):
    print("=" * 72)
    print(" ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=_ML_DIR, check=True)


def run_epoch_sweep(spec, data_root, results_root, dry_run, extra):
    ref_epochs = int(spec.get("reference_epochs", 100))
    for n_epochs in spec.get("epoch_sweep", [100, 500, 1000]):
        out_dir = os.path.join(results_root, "epochs", f"ep{n_epochs}")
        os.makedirs(out_dir, exist_ok=True)
        cmd = _build_train_cmd(out_dir, data_root, {
            **extra,
            "spec": spec,
            "n_epochs": n_epochs,
            "optimizer": "adam",
            "scale_stages": n_epochs != ref_epochs,
        })
        print(f"Epoch sweep: n_epochs={n_epochs} (adam, scaled stages={n_epochs != ref_epochs})")
        _run(cmd, dry_run)


def run_optimizer_sweep(spec, data_root, results_root, dry_run, extra):
    n_epochs = int(extra.get("optimizer_epochs") or spec.get("reference_epochs", 100))
    optimizers = extra.get("optimizers") or spec.get("optimizer_sweep", ["adam"])
    for optimizer in optimizers:
        out_dir = os.path.join(results_root, "optimizers", f"{optimizer}_ep{n_epochs}")
        os.makedirs(out_dir, exist_ok=True)
        cmd = _build_train_cmd(out_dir, data_root, {
            **extra,
            "spec": spec,
            "n_epochs": n_epochs,
            "optimizer": optimizer,
            "scale_stages": False,
        })
        print(f"Optimizer sweep: optimizer={optimizer}, n_epochs={n_epochs}")
        _run(cmd, dry_run)


def main():
    parser = argparse.ArgumentParser(
        description="Training-dynamics study for the CNN2D-ConvGRU baseline.")
    parser.add_argument("--study", choices=("epochs", "optimizers", "both"), default="optimizers")
    parser.add_argument("--optimizers", type=str, default="",
                        help="Comma-separated optimizers (default: from config, e.g. adam,sgd,muon).")
    parser.add_argument("--config", default=_CONFIG_PATH)
    parser.add_argument("--data_root", default=_DEFAULT_DATA)
    parser.add_argument("--results_root", default=_RESULTS_ROOT)
    parser.add_argument("--optimizer_epochs", type=int, default=None,
                        help="Epoch count for optimizer sweep (default: reference_epochs from config).")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--checkpoint_interval", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    spec = _load_spec(args.config)
    optimizers = [tok.strip() for tok in args.optimizers.split(",") if tok.strip()] or None
    extra = {
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "checkpoint_interval": args.checkpoint_interval,
        "device": args.device,
        "optimizer_epochs": args.optimizer_epochs,
        "optimizers": optimizers,
    }
    if args.study in ("epochs", "both"):
        run_epoch_sweep(spec, args.data_root, args.results_root, args.dry_run, extra)
    if args.study in ("optimizers", "both"):
        run_optimizer_sweep(spec, args.data_root, args.results_root, args.dry_run, extra)


if __name__ == "__main__":
    main()

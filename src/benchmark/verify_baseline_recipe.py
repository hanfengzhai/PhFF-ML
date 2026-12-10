#!/usr/bin/env python3
"""Verify benchmark cnn2d_convgru baseline matches production training recipe."""

from __future__ import annotations

import os
import subprocess
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _baseline_cmd():
    from src.benchmark.train_suite import _benchmark_train_args

    out = os.path.join(_REPO_ROOT, "outputs", "benchmarks", "spatial", "cnn2d_convgru")
    data = os.path.join(_REPO_ROOT, "data", "random_cracks_256")
    return _benchmark_train_args("cnn2d_convgru", "spatial", out, data, {})


def verify_model_structure():
    from src.models.param_budget import reference_budget
    from src.models.train_convgru import PhiConvGRUDispModel

    model = PhiConvGRUDispModel(
        image_size=256, C_hid=32, use_fno_refiner=False,
    )
    checks = [
        ("phi head", hasattr(model, "phi")),
        ("ux head", hasattr(model, "ux")),
        ("uy head", hasattr(model, "uy")),
        ("fno off", not getattr(model, "use_fno_refiner", False)),
        ("phi/ux distinct", model.phi is not model.ux),
        ("ux/uy distinct", model.ux is not model.uy),
    ]
    n_params = sum(p.numel() for p in model.parameters())
    target = reference_budget(256, 32, use_fno_refiner=False)
    checks.append(("param budget", n_params == target))

    failed = [msg for msg, ok in checks if not ok]
    return failed, n_params, target


def verify_cli_flags():
    cmd = _baseline_cmd()
    joined = " ".join(cmd)
    required = [
        "--train_last_config 75",
        "--test_first_config 76",
        "--test_last_config 100",
        "--batch_size 2",
        "--lambda_phys 0.0",
        "--seq2one_backbone cnn2d_convgru",
        "--export_benchmark_metrics",
    ]
    failed = [f"missing: {tok}" for tok in required if tok not in joined]
    if "--use_fno_refiner" in joined:
        failed.append("must not pass --use_fno_refiner (production baseline has FNO off)")
    return failed, cmd


def verify_train_convgru_accepts_args():
    cmd = _baseline_cmd()
    script_path = os.path.join(_REPO_ROOT, "scripts", "train_convgru.py")
    idx = cmd.index(script_path)
    argv = cmd[idx + 1 :]
    env = dict(os.environ)
    env.setdefault("MKL_THREADING_LAYER", "GNU")
    proc = subprocess.run(
        [sys.executable, script_path, *argv, "--help"],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return [proc.stderr.strip() or "train_convgru.py --help failed"]
    return []


def main():
    print("=" * 72)
    print("Benchmark baseline recipe verification")
    print("=" * 72)

    cli_failed, cmd = verify_cli_flags()
    if cli_failed:
        print("CLI FAILED:", *cli_failed, sep="\n  ")
        return 1
    print("CLI OK")

    help_failed = verify_train_convgru_accepts_args()
    if help_failed:
        print("argparse FAILED:", help_failed[0])
        return 1
    print("argparse OK")

    model_failed, n_params, target = verify_model_structure()
    if model_failed:
        print("Model FAILED:", *model_failed, sep="\n  ")
        return 1
    print(f"Model OK: 3 heads, FNO off, {n_params:,} params (budget {target:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

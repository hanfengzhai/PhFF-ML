"""Unified CLI for spatial/temporal architecture suites, optimizer sweeps, rollout timing, and aggregation."""

import argparse
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TASK_MODULES = {
    "suites": "src.benchmark.train_suite",
    "dynamics": "src.benchmark.train_dynamics_suite",
    "speedup": "src.benchmark.rollout_speedup",
    "aggregate-suites": "src.benchmark.aggregate_metrics",
    "aggregate-dynamics": "src.benchmark.aggregate_training_dynamics",
    "verify": "src.benchmark.verify_baseline_recipe",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run PhFF-ML benchmark suites, optimizer sweeps, timing, or aggregation."
    )
    parser.add_argument(
        "--task",
        choices=tuple(TASK_MODULES.keys()),
        required=True,
        help="Benchmark task to execute (extra flags are forwarded to the target module).",
    )
    known, forwarded = parser.parse_known_args()
    module_name = TASK_MODULES[known.task]
    cmd = [sys.executable, "-m", module_name, *forwarded]
    raise SystemExit(subprocess.run(cmd, cwd=str(REPO_ROOT)).returncode)

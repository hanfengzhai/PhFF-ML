#!/bin/sh
#SBATCH --job-name=BenchSpatial
#SBATCH --output=../benchmark/bash_logs/marlowe/BenchSpatial_%j.out
#SBATCH --error=../benchmark/bash_logs/marlowe/BenchSpatial_%j.err
# Marlowe has H100 GPUs only (no L40S). Use MC3 or Sherlock for comparable wall-time.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=100:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000233
#
# Usage: sbatch benchmark/submit/marlowe/run_spatial_benchmark.sh
# Override: sbatch -A <account> -p <partition> benchmark/submit/marlowe/run_spatial_benchmark.sh

SUBMIT_MACHINE=marlowe
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/benchmark/submit/common/source_common.sh" ]; then
    . "${SLURM_SUBMIT_DIR}/benchmark/submit/common/source_common.sh"
elif [ -f "${SLURM_SUBMIT_DIR:-}/../benchmark/submit/common/source_common.sh" ]; then
    . "${SLURM_SUBMIT_DIR}/../benchmark/submit/common/source_common.sh"
else
    . "$(dirname "$0")/../common/source_common.sh"
fi
bench_submit_resolve_paths || exit 1
if [ -f "${ML_DIR}/submit/marlowe/_defaults.sh" ]; then
    # shellcheck disable=SC1090
    . "${ML_DIR}/submit/marlowe/_defaults.sh"
fi
bench_submit_bootstrap_env || exit 1
. "${REPO_ROOT}/benchmark/submit/common/run_spatial_benchmark_run.sh"

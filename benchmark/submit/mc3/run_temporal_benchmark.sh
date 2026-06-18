#!/bin/sh
#SBATCH --job-name=BenchTemporal
#SBATCH --output=../benchmark/bash_logs/BenchTemporal_%j.out
#SBATCH --error=../benchmark/bash_logs/BenchTemporal_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00
#
# Usage (from repo root): sbatch benchmark/submit/mc3/run_temporal_benchmark.sh
# Usage (from machine_learning): sbatch ../benchmark/submit/mc3/run_temporal_benchmark.sh

SUBMIT_MACHINE=mc3
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/benchmark/submit/common/source_common.sh" ]; then
    . "${SLURM_SUBMIT_DIR}/benchmark/submit/common/source_common.sh"
elif [ -f "${SLURM_SUBMIT_DIR:-}/../benchmark/submit/common/source_common.sh" ]; then
    . "${SLURM_SUBMIT_DIR}/../benchmark/submit/common/source_common.sh"
else
    . "$(dirname "$0")/../common/source_common.sh"
fi
bench_submit_resolve_paths || exit 1
bench_submit_bootstrap_env || exit 1
. "${REPO_ROOT}/benchmark/submit/common/run_temporal_benchmark_run.sh"

#!/bin/sh
#SBATCH --job-name=BenchTemporal
#SBATCH --output=../benchmark/bash_logs/sherlock/BenchTemporal_%j.out
#SBATCH --error=../benchmark/bash_logs/sherlock/BenchTemporal_%j.err
#SBATCH --partition=gpu
#SBATCH --constraint=GPU_SKU:L40S
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=100:00:00
#
# Usage: sbatch benchmark/submit/sherlock/run_temporal_benchmark.sh

SUBMIT_MACHINE=sherlock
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

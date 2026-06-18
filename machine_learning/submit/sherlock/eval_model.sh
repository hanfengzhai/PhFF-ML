#!/bin/sh
#SBATCH --job-name=EvalPhaseDispGRU
#SBATCH --output=bash_logs/sherlock/EvalPhaseDispGRU_%j.out
#SBATCH --error=bash_logs/sherlock/EvalPhaseDispGRU_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#
# Usage: cd machine_learning && sbatch submit/sherlock/eval_model.sh

SUBMIT_MACHINE=sherlock
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    . "${SLURM_SUBMIT_DIR}/submit/common/source_common.sh"
else
    . "$(dirname "$0")/../common/source_common.sh"
fi
submit_resolve_paths || exit 1
submit_bootstrap_env || exit 1
submit_python_exe
. "${ML_DIR}/submit/common/eval_model_run.sh"

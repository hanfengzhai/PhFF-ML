#!/bin/sh
#SBATCH --job-name=TrainPhaseDispGRU
#SBATCH --output=bash_logs/marlowe/TrainPhaseDispGRU_%j.out
#SBATCH --error=bash_logs/marlowe/TrainPhaseDispGRU_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000233
#
# Usage: cd machine_learning && sbatch submit/marlowe/train_model.sh
# Override: sbatch -A <account> -p <partition> submit/marlowe/train_model.sh

SUBMIT_MACHINE=marlowe
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    . "${SLURM_SUBMIT_DIR}/submit/common/source_common.sh"
    . "${SLURM_SUBMIT_DIR}/submit/marlowe/_defaults.sh"
else
    . "$(dirname "$0")/../common/source_common.sh"
    . "$(dirname "$0")/_defaults.sh"
fi
submit_resolve_paths || exit 1
submit_bootstrap_env || exit 1
submit_python_exe
. "${ML_DIR}/submit/common/train_model_run.sh"

#!/bin/sh
# Back-compat entry (MC3 defaults). Prefer cluster-specific scripts:
#   sbatch submit/mc3/train_model.sh
#   sbatch submit/sherlock/train_model.sh
#   sbatch submit/marlowe/train_model.sh
#
#SBATCH --job-name=TrainPhaseDispGRU
#SBATCH --output=bash_logs/TrainPhaseDispGRU_%j.out
#SBATCH --error=bash_logs/TrainPhaseDispGRU_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00

SUBMIT_MACHINE="${PHFF_CLUSTER:-mc3}"
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    . "${SLURM_SUBMIT_DIR}/submit/common/source_common.sh"
    [ "${SUBMIT_MACHINE}" = "marlowe" ] && . "${SLURM_SUBMIT_DIR}/submit/marlowe/_defaults.sh"
else
    . "$(dirname "$0")/common/source_common.sh"
    [ "${SUBMIT_MACHINE}" = "marlowe" ] && . "$(dirname "$0")/marlowe/_defaults.sh"
fi
submit_resolve_paths || exit 1
submit_bootstrap_env || exit 1
submit_python_exe
. "${ML_DIR}/submit/common/train_model_run.sh"

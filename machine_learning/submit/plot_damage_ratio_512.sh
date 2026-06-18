#!/bin/sh
# Back-compat (MC3). Prefer: sbatch submit/<cluster>/plot_damage_ratio_512.sh
#
#SBATCH --job-name=PlotDamageRatio512
#SBATCH --output=bash_logs/PlotDamageRatio512_%j.out
#SBATCH --error=bash_logs/PlotDamageRatio512_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00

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
. "${ML_DIR}/submit/common/plot_damage_ratio_512_run.sh"

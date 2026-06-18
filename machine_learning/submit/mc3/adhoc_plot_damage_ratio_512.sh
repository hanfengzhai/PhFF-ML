#!/bin/sh
#SBATCH --job-name=AdhocDR512
#SBATCH --output=bash_logs/AdhocDR512_%j.out
#SBATCH --error=bash_logs/AdhocDR512_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#
# Usage: cd machine_learning && sbatch submit/mc3/adhoc_plot_damage_ratio_512.sh
# Full recompute: ADHOC_RECOMPUTE=1 sbatch submit/mc3/adhoc_plot_damage_ratio_512.sh

SUBMIT_MACHINE=mc3
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    . "${SLURM_SUBMIT_DIR}/submit/common/source_common.sh"
else
    . "$(dirname "$0")/../common/source_common.sh"
fi
submit_resolve_paths || exit 1
submit_bootstrap_env || exit 1
submit_python_exe
. "${ML_DIR}/submit/common/adhoc_plot_damage_ratio_512_run.sh"

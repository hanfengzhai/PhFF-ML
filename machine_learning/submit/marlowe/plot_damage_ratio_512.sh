#!/bin/sh
#SBATCH --job-name=PlotDamageRatio512
#SBATCH --output=bash_logs/marlowe/PlotDamageRatio512_%j.out
#SBATCH --error=bash_logs/marlowe/PlotDamageRatio512_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=preempt
#SBATCH --account=marlowe-m000233
#
# Usage: cd machine_learning && sbatch submit/marlowe/plot_damage_ratio_512.sh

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
. "${ML_DIR}/submit/common/plot_damage_ratio_512_run.sh"

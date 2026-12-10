#!/bin/sh
#SBATCH --job-name=TrainDyn
#SBATCH --output=benchmark/bash_logs/TrainDyn_%j.out
#SBATCH --error=benchmark/bash_logs/TrainDyn_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-L40S
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00
#
# Usage: sbatch benchmark/submit/mc3/run_training_dynamics.sh
#   TRAINING_DYNAMICS_STUDY=epochs|optimizers|both  (default: both)
#   TRAINING_DYNAMICS_OPTIMIZER_EPOCHS=100          (optimizer sweep length)
#   CHECKPOINT_INTERVAL=25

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
. "${REPO_ROOT}/benchmark/submit/common/run_training_dynamics_run.sh"

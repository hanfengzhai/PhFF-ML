#!/bin/sh
# Fast local replot of parity_plot_overall.png (no SBATCH required).
# Cluster job: sbatch submit/<cluster>/plot_only_256_parity.sh
#
# Run from machine_learning/:
#   bash submit/plot_only_256_parity.sh
#   bash submit/plot_only_256_parity.sh --rebuild_parity_cache

SUBMIT_MACHINE="${PHFF_CLUSTER:-mc3}"
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    . "${SLURM_SUBMIT_DIR}/submit/common/source_common.sh"
else
    . "$(dirname "$0")/common/source_common.sh"
fi
submit_resolve_paths || exit 1
submit_bootstrap_env || exit 1
submit_python_exe
. "${ML_DIR}/submit/common/plot_only_256_parity_run.sh" "$@"

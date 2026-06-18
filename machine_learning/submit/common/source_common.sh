#!/bin/sh
# Slurm-safe bootstrap: source submit/common/_common.sh.
# Set SUBMIT_MACHINE (marlowe|sherlock|mc3) before submit_resolve_paths.

if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/submit/common/_common.sh" ]; then
    . "${SLURM_SUBMIT_DIR}/submit/common/_common.sh"
elif [ -f "$(dirname "$0")/_common.sh" ]; then
    . "$(dirname "$0")/_common.sh"
else
    echo "ERROR: submit/common/_common.sh not found (run sbatch from machine_learning/?)" >&2
    exit 1
fi

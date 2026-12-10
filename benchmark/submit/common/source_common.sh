#!/bin/sh
# Slurm-safe bootstrap for benchmark submit scripts.

_common=""
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    if [ -f "${SLURM_SUBMIT_DIR}/benchmark/submit/common/_common.sh" ]; then
        _common="${SLURM_SUBMIT_DIR}/benchmark/submit/common/_common.sh"
    elif [ -f "${SLURM_SUBMIT_DIR}/../benchmark/submit/common/_common.sh" ]; then
        _common="${SLURM_SUBMIT_DIR}/../benchmark/submit/common/_common.sh"
    fi
fi
if [ -z "${_common}" ] && [ -f "$(dirname "$0")/_common.sh" ]; then
    _common="$(dirname "$0")/_common.sh"
fi
if [ -z "${_common}" ]; then
    echo "ERROR: benchmark/submit/common/_common.sh not found" >&2
    exit 1
fi
# shellcheck disable=SC1090
. "${_common}"

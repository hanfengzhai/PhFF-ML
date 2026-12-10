#!/bin/sh
# Sherlock environment bootstrap (conda or Lmod).
#
# sbatch:
#   CONDA_ENV=<your_torch_env> sbatch submit/sherlock/train_model.sh

_submit_module_load() {
    _name="$1"
    [ -n "${_name}" ] || return 0
    if module load "${_name}" 2>/dev/null || module --ignore_cache load "${_name}" 2>/dev/null; then
        echo "[load_modules:sherlock] loaded ${_name}"
        return 0
    fi
    echo "[load_modules:sherlock] skip: ${_name}" >&2
    return 0
}

if command -v module >/dev/null 2>&1; then
    : "${CONDA_MODULE:=}"
    : "${PYTHON_MODULE:=python/3.9.0}"
    : "${PYTORCH_MODULE:=pytorch/2.0.1}"
    : "${CUDA_MODULE:=cudatoolkit/11.7.1}"

    if [ -n "${SLURM_JOB_ID:-}" ] || [ "${LOAD_MODULES_PURGE:-1}" = "1" ]; then
        module purge >/dev/null 2>&1 || true
    fi
    _submit_module_load "${CONDA_MODULE}"
    _submit_module_load "${PYTHON_MODULE}"
    _submit_module_load "${PYTORCH_MODULE}"
    _submit_module_load "${CUDA_MODULE}"
fi

if [ -n "${CONDA_ENV:-}" ] && command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    . "$(conda info --base)/etc/profile.d/conda.sh" || return 1
    conda activate "${CONDA_ENV}" || return 1
    echo "[load_modules:sherlock] activated conda env: ${CONDA_ENV}"
fi

if [ -z "${PYTHON_EXE:-}" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python3" ]; then
        PYTHON_EXE="${CONDA_PREFIX}/bin/python3"
    else
        PYTHON_EXE="$(command -v python3 2>/dev/null || echo python3)"
    fi
    export PYTHON_EXE
fi

if [ "${LOAD_MODULES_CHECK_IMPORTS:-1}" = "1" ]; then
    "${PYTHON_EXE}" -c "import torch" 2>/dev/null || {
        echo "[load_modules:sherlock] ERROR: torch not importable" >&2
        return 1
    }
fi

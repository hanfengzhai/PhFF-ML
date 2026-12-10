#!/bin/sh
# Sherlock / Marlowe environment bootstrap (conda-first).
#
# sbatch:
#   CONDA_ENV=torch_env sbatch submit/marlowe/train_model.sh
# interactive:
#   source submit/marlowe/load_modules.sh

_submit_module_load() {
    _name="$1"
    [ -n "${_name}" ] || return 0
    if module --ignore_cache load "${_name}" 2>/dev/null; then
        echo "[load_modules] module load ${_name}"
        return 0
    fi
    echo "[load_modules] skip (not available): ${_name}" >&2
    return 0
}

_submit_find_conda_env() {
    _name="$1"
    _base="$2"
    for _root in \
        "${CONDA_ENV_PATH:-}" \
        "${_base}/envs/${_name}" \
        "${HOME}/.conda/envs/${_name}" \
        "${HOME}/miniconda3/envs/${_name}" \
        "${HOME}/mambaforge/envs/${_name}"
    do
        [ -n "${_root}" ] && [ -x "${_root}/bin/python" ] && echo "${_root}" && return 0
    done
    return 1
}

_submit_activate_conda() {
    _name="$1"
    if [ -n "${PYTHON_EXE:-}" ] && [ -x "${PYTHON_EXE}" ]; then
        echo "[load_modules] Using PYTHON_EXE=${PYTHON_EXE}"
        return 0
    fi
    if ! command -v conda >/dev/null 2>&1; then
        echo "[load_modules] ERROR: conda not on PATH" >&2
        return 1
    fi
    _base="$(conda info --base 2>/dev/null)" || return 1
    # shellcheck disable=SC1091
    . "${_base}/etc/profile.d/conda.sh" || return 1

    _root="$(_submit_find_conda_env "${_name}" "${_base}")" || _root=""
    if [ -n "${_root}" ]; then
        export CONDA_PREFIX="${_root}"
        export CONDA_DEFAULT_ENV="${_name}"
        export PATH="${_root}/bin:${PATH}"
        unset PYTHONHOME
        echo "[load_modules] Activated ${_name} via PATH (${_root})"
        return 0
    fi

    if [ -n "${BASH_VERSION:-}" ]; then
        conda activate "${_name}" || return 1
        echo "[load_modules] Activated conda env: ${_name}"
        return 0
    fi

    echo "[load_modules] ERROR: env ${_name} not found" >&2
    return 1
}

if command -v module >/dev/null 2>&1; then
    : "${CONDA_MODULE:=conda}"
    : "${PYTHON_MODULE:=${MARLOWE_PYTHON_MODULE:-}}"
    : "${CUDA_MODULE:=}"

    if [ -n "${SLURM_JOB_ID:-}" ] || [ "${LOAD_MODULES_PURGE:-1}" = "1" ]; then
        module --ignore_cache purge >/dev/null 2>&1 || true
    fi
    _submit_module_load "${CONDA_MODULE}"
    _submit_module_load "${PYTHON_MODULE}"
    _submit_module_load "${CUDA_MODULE}"
fi

_env="${CONDA_ENV:-${CONDA_DEFAULT_ENV:-torch_env}}"
_submit_activate_conda "${_env}" || return 1

if [ -z "${PYTHON_EXE:-}" ]; then
    if [ -x "${CONDA_PREFIX:-}/bin/python3" ]; then
        PYTHON_EXE="${CONDA_PREFIX}/bin/python3"
    elif [ -x "${CONDA_PREFIX:-}/bin/python" ]; then
        PYTHON_EXE="${CONDA_PREFIX}/bin/python"
    else
        PYTHON_EXE="$(command -v python3 2>/dev/null || echo python3)"
    fi
    export PYTHON_EXE
fi

if [ "${LOAD_MODULES_CHECK_IMPORTS:-1}" = "1" ]; then
    if ! "${PYTHON_EXE}" -c "import torch" 2>/dev/null; then
        echo "[load_modules] ERROR: torch not importable in ${PYTHON_EXE}" >&2
        return 1
    fi
    echo "[load_modules] OK: ${PYTHON_EXE} (torch available)"
fi

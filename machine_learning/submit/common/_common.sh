# Shared helpers for machine_learning/submit/*/*.sh (POSIX sh).
# Source via submit/common/source_common.sh. Set SUBMIT_MACHINE before submit_resolve_paths.
# Run sbatch from machine_learning/.

submit_resolve_paths() {
    if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "${SLURM_SUBMIT_DIR}/ml" ]; then
        ML_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
        if [ -n "${SUBMIT_MACHINE:-}" ] && [ -d "${ML_DIR}/submit/${SUBMIT_MACHINE}" ]; then
            SUBMIT_DIR="${ML_DIR}/submit/${SUBMIT_MACHINE}"
        else
            SUBMIT_DIR="${ML_DIR}/submit"
        fi
    else
        SUBMIT_DIR="$(cd "$(dirname "$0")" && pwd)"
        case "$(basename "${SUBMIT_DIR}")" in
            mc3|sherlock|marlowe)
                ML_DIR="$(cd "${SUBMIT_DIR}/../.." && pwd)"
                ;;
            common)
                ML_DIR="$(cd "${SUBMIT_DIR}/../.." && pwd)"
                SUBMIT_DIR="${ML_DIR}/submit"
                ;;
            submit)
                ML_DIR="$(cd "${SUBMIT_DIR}/.." && pwd)"
                ;;
            *)
                ML_DIR="$(cd "${SUBMIT_DIR}/.." && pwd)"
                ;;
        esac
    fi

    REPO_ROOT="$(cd "${ML_DIR}/.." && pwd)"
    cd "${ML_DIR}" || return 1

    export ML_DIR REPO_ROOT SUBMIT_DIR
    export PYTHONPATH="${ML_DIR}:${PYTHONPATH:-}"
    export PYTHONUNBUFFERED=1

    mkdir -p bash_logs
    if [ -n "${SUBMIT_MACHINE:-}" ]; then
        mkdir -p "bash_logs/${SUBMIT_MACHINE}"
    fi
    return 0
}

submit_python_exe() {
    if [ -z "${PYTHON_EXE:-}" ]; then
        if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
            PYTHON_EXE="${CONDA_PREFIX}/bin/python"
        elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python3" ]; then
            PYTHON_EXE="${CONDA_PREFIX}/bin/python3"
        elif command -v python3 >/dev/null 2>&1; then
            PYTHON_EXE="$(command -v python3)"
        else
            PYTHON_EXE="python3"
        fi
    fi
    [ -x "${PYTHON_EXE}" ] || PYTHON_EXE="$(command -v python3 2>/dev/null || echo python3)"
    export PYTHON_EXE
}

submit_default_paths() {
  : "${DATA_ROOT:=../examples/ResultsDir_random_cracks}"
  : "${OUTPUT_DIR:=./results_convgru}"
  : "${DEVICE:=cuda}"
  : "${EVAL_512_DATA_ROOT:=../examples/ResultsDir_random_cracks_512_dense10_24cracks}"
  export DATA_ROOT OUTPUT_DIR DEVICE EVAL_512_DATA_ROOT
}

submit_log_header() {
    title="$1"
    echo "===================================================================="
    echo "${title}"
    echo "===================================================================="
    echo "Machine     : ${SUBMIT_MACHINE:-unknown}"
    echo "ML dir      : ${ML_DIR}"
    echo "Repo root   : ${REPO_ROOT}"
    echo "Python      : ${PYTHON_EXE}"
    echo "Data root   : ${DATA_ROOT}"
    echo "Output dir  : ${OUTPUT_DIR}"
    echo "Device      : ${DEVICE}"
    echo "===================================================================="
}

submit_bootstrap_env() {
    MACHINE="${SUBMIT_MACHINE:-}"
    if [ -z "${MACHINE}" ]; then
        hn="$(hostname 2>/dev/null || echo unknown)"
        case "${hn}" in
            *sherlock*|sh*) MACHINE="sherlock" ;;
            *marlowe*)      MACHINE="marlowe" ;;
            *mc3*|*scg*|*gpu*) MACHINE="mc3" ;;
            *)              MACHINE="unknown" ;;
        esac
    fi

    _env_file="${ML_DIR}/submit/env/${MACHINE}.sh"
    if [ -f "${_env_file}" ]; then
        # shellcheck disable=SC1090
        . "${_env_file}" || return 1
    fi

    case "${MACHINE}" in
        sherlock|marlowe)
            _load="${ML_DIR}/submit/${MACHINE}/load_modules.sh"
            if [ -f "${_load}" ]; then
                # shellcheck disable=SC1090
                . "${_load}" || return 1
            elif [ -n "${CONDA_ENV:-}" ] && command -v conda >/dev/null 2>&1; then
                # shellcheck disable=SC1091
                . "$(conda info --base)/etc/profile.d/conda.sh" || return 1
                conda activate "${CONDA_ENV}" || return 1
                echo "[submit] Activated conda env: ${CONDA_ENV}"
            else
                echo "[submit] WARNING: missing ${_load}; set CONDA_ENV or PYTHON_EXE." >&2
            fi
            ;;
        mc3|unknown|*)
            ;;
    esac
    return 0
}

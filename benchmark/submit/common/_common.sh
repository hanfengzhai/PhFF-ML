# Shared helpers for benchmark/submit/*/*.sh (POSIX sh).
# Source via benchmark/submit/common/source_common.sh.
# sbatch from repo root OR from machine_learning/ (see resolve logic below).

bench_submit_resolve_paths() {
    if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
        if [ -d "${SLURM_SUBMIT_DIR}/ml" ]; then
            ML_DIR="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
            REPO_ROOT="$(cd "${ML_DIR}/.." && pwd)"
        elif [ -d "${SLURM_SUBMIT_DIR}/machine_learning/ml" ]; then
            REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
            ML_DIR="${REPO_ROOT}/machine_learning"
        elif [ -f "${SLURM_SUBMIT_DIR}/benchmark/train_suite.py" ]; then
            REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
            ML_DIR="${REPO_ROOT}/machine_learning"
        else
            REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
            ML_DIR="${REPO_ROOT}/machine_learning"
        fi
        if [ -n "${SUBMIT_MACHINE:-}" ] && [ -d "${REPO_ROOT}/benchmark/submit/${SUBMIT_MACHINE}" ]; then
            BENCH_SUBMIT_DIR="${REPO_ROOT}/benchmark/submit/${SUBMIT_MACHINE}"
        else
            BENCH_SUBMIT_DIR="${REPO_ROOT}/benchmark/submit"
        fi
    else
        BENCH_SUBMIT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
        case "$(basename "${BENCH_SUBMIT_DIR}")" in
            mc3|sherlock|marlowe)
                REPO_ROOT="$(cd "${BENCH_SUBMIT_DIR}/../.." && pwd)"
                ;;
            common)
                REPO_ROOT="$(cd "${BENCH_SUBMIT_DIR}/../.." && pwd)"
                BENCH_SUBMIT_DIR="${REPO_ROOT}/benchmark/submit"
                ;;
            submit)
                REPO_ROOT="$(cd "${BENCH_SUBMIT_DIR}/.." && pwd)"
                ;;
            *)
                REPO_ROOT="$(cd "${BENCH_SUBMIT_DIR}/.." && pwd)"
                ;;
        esac
        ML_DIR="${REPO_ROOT}/machine_learning"
    fi

    BENCH_DIR="${REPO_ROOT}/benchmark"
    cd "${ML_DIR}" || return 1

    export REPO_ROOT ML_DIR BENCH_DIR BENCH_SUBMIT_DIR
    export PYTHONPATH="${ML_DIR}:${PYTHONPATH:-}"
    export PYTHONUNBUFFERED=1

    mkdir -p "${BENCH_DIR}/bash_logs"
    if [ -n "${SUBMIT_MACHINE:-}" ]; then
        mkdir -p "${BENCH_DIR}/bash_logs/${SUBMIT_MACHINE}"
    fi
    return 0
}

bench_submit_default_paths() {
    if [ -z "${DATA_ROOT:-}" ] && [ -n "${MARLOWE_DATA_ROOT:-}" ]; then
        DATA_ROOT="${MARLOWE_DATA_ROOT}"
    fi
    : "${DATA_ROOT:=../examples/ResultsDir_random_cracks}"
    if [ -z "${BENCHMARK_RESULTS_ROOT:-}" ] && [ -n "${MARLOWE_BENCHMARK_RESULTS_ROOT:-}" ]; then
        BENCHMARK_RESULTS_ROOT="${MARLOWE_BENCHMARK_RESULTS_ROOT}"
    fi
    : "${BENCHMARK_RESULTS_ROOT:=${BENCH_DIR}/results}"
    : "${BENCHMARK_SUITE:=both}"
    : "${DEVICE:=cuda}"
    : "${N_EPOCHS:=100}"
    : "${BATCH_SIZE:=2}"
    export DATA_ROOT BENCHMARK_RESULTS_ROOT BENCHMARK_SUITE DEVICE N_EPOCHS BATCH_SIZE
}

bench_submit_bootstrap_env() {
    if [ ! -f "${ML_DIR}/submit/common/_common.sh" ]; then
        echo "ERROR: machine_learning submit helpers not found under ${ML_DIR}" >&2
        return 1
    fi
    # shellcheck disable=SC1090
    . "${ML_DIR}/submit/common/_common.sh"
    submit_bootstrap_env || return 1
    submit_python_exe
    return 0
}

bench_submit_gpu_name() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1
    fi
}

bench_submit_log_gpu() {
    gpu_name="$(bench_submit_gpu_name)"
    if [ -n "${gpu_name}" ]; then
        echo "GPU         : ${gpu_name}"
        case "${gpu_name}" in
            *[Ll]40[Ss]*) ;;
            *)
                echo "WARNING: benchmark comparisons assume NVIDIA L40S; got: ${gpu_name}" >&2
                ;;
        esac
    else
        echo "GPU         : (nvidia-smi unavailable)"
    fi
}

bench_log_header() {
    title="$1"
    echo "===================================================================="
    echo "${title}"
    echo "===================================================================="
    echo "Machine     : ${SUBMIT_MACHINE:-unknown}"
    echo "Repo root   : ${REPO_ROOT}"
    echo "ML dir      : ${ML_DIR}"
    echo "Benchmark   : ${BENCH_DIR}"
    echo "Python      : ${PYTHON_EXE}"
    echo "Data root   : ${DATA_ROOT}"
    echo "Results     : ${BENCHMARK_RESULTS_ROOT}"
    echo "Suite       : ${BENCHMARK_SUITE}"
    echo "Device      : ${DEVICE}"
    bench_submit_log_gpu
    echo "===================================================================="
}

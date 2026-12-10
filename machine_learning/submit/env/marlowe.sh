# Marlowe cluster environment (sourced by submit_bootstrap_env after load_modules.sh).
# Override at sbatch time:
#   CONDA_ENV=torch_env sbatch -A marlowe-m000233 -p preempt submit/marlowe/train_model.sh
#   DATA_ROOT=/scratch/.../ResultsDir_random_cracks sbatch ...

: "${CONDA_ENV:=torch_env}"
: "${NUM_WORKERS:=8}"
: "${DEVICE:=cuda}"

: "${MARLOWE_DATA_ROOT:=}"
if [ -z "${DATA_ROOT:-}" ] && [ -n "${MARLOWE_DATA_ROOT}" ]; then
    DATA_ROOT="${MARLOWE_DATA_ROOT}"
fi

: "${MARLOWE_OUTPUT_DIR:=}"
if [ -z "${OUTPUT_DIR:-}" ] && [ -n "${MARLOWE_OUTPUT_DIR}" ]; then
    OUTPUT_DIR="${MARLOWE_OUTPUT_DIR}"
fi

export CONDA_ENV NUM_WORKERS DEVICE DATA_ROOT OUTPUT_DIR

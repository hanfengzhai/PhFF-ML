# MC3 cluster environment (sourced by submit_bootstrap_env).
# MC3 typically provides python3 + torch in the base image; optionally:
#   CONDA_ENV=<env> sbatch submit/mc3/train_model.sh

if [ -n "${CONDA_ENV:-}" ] && command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    . "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}" && echo "[env/mc3] activated conda env: ${CONDA_ENV}"
fi

: "${NUM_WORKERS:=0}"
: "${DEVICE:=cuda}"
export NUM_WORKERS DEVICE

# Sherlock cluster environment (sourced by submit_bootstrap_env).
# Set before sbatch:
#   CONDA_ENV=<your_torch_env> sbatch submit/sherlock/train_model.sh
# Optional Lmod overrides: PYTHON_MODULE, PYTORCH_MODULE, CUDA_MODULE, CONDA_MODULE

: "${CONDA_ENV:=}"
: "${NUM_WORKERS:=4}"
: "${DEVICE:=cuda}"
export CONDA_ENV NUM_WORKERS DEVICE

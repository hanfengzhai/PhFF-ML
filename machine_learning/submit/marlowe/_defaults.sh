#!/bin/sh
# Marlowe cluster defaults for PhFF-GeoMat submit scripts.
# Sourced by submit/marlowe/*.sh after source_common.sh.
#
# Override at sbatch time:
#   DATA_ROOT=/scratch/.../ResultsDir_random_cracks sbatch -A marlowe-m000233 ...
#   CONDA_ENV=other_env sbatch ...
#   RUN_POST_TRAIN_512_EVAL=0 sbatch ...   # skip 512 post-train plots

: "${CONDA_ENV:=torch_env}"
export CONDA_ENV

: "${MARLOWE_PYTHON_MODULE:=python/3.12.7}"
export MARLOWE_PYTHON_MODULE

# Optional scratch paths (unset = use repo-relative defaults from env/marlowe.sh)
: "${MARLOWE_DATA_ROOT:=}"
: "${MARLOWE_OUTPUT_DIR:=}"

: "${MARLOWE_SBATCH_ACCOUNT:=marlowe-m000233}"
: "${MARLOWE_SBATCH_PARTITION:=preempt}"
export MARLOWE_SBATCH_ACCOUNT MARLOWE_SBATCH_PARTITION

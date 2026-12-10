#!/bin/bash
#SBATCH --job-name=DemoSlitCrack
#SBATCH --output=DemoSlitCrack_%j.out
#SBATCH --error=DemoSlitCrack_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu
#SBATCH --time=10-00:00:00
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "${SLURM_SUBMIT_DIR}" || exit 1
else
  cd "${EXAMPLES_DIR}" || exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMPI_MCA_btl="^openib"
export OMPI_MCA_btl_base_warn_component_unused=0
export DOLFIN_NOPLOT=1

echo "[info] Running SENT slit-crack demo"
python3 "${EXAMPLES_DIR}/run/demo_slit_crack.py" \
  --output_dir "${EXAMPLES_DIR}/demo_slit_crack"

echo "[info] SENT slit-crack demo finished"

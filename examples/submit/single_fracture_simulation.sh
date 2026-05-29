#!/bin/bash
#SBATCH --job-name=SingleFractureSimulation
#SBATCH --output=SingleFractureSimulation_%j.out
#SBATCH --error=SingleFractureSimulation_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu
#SBATCH --time=10-00:00:00
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLES_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EXAMPLES_DIR}/.." && pwd)"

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
export OMPI_MCA_mtl="^psm,^psm2"
export OMPI_MCA_pml="^cm"
export OMPI_MCA_osc="^pt2pt"
export OMPI_COMM_WORLD_SIZE=1
export OMPI_COMM_WORLD_RANK=0
export DOLFIN_NOPLOT=1

OUTPUT_DIR="${EXAMPLES_DIR}/single_fracture_output"
DATA_SRC_DIR="${REPO_ROOT}/data_geomat/data_sources"
mkdir -p "${OUTPUT_DIR}"

echo "[info] Running single fracture simulation"
python3 "${EXAMPLES_DIR}/run/demo_fracture_sim.py" \
  --output-dir "${OUTPUT_DIR}" \
  --data-src-dir "${DATA_SRC_DIR}"

echo "[info] Single fracture simulation finished"

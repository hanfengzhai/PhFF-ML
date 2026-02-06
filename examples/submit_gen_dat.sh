#!/bin/bash
#SBATCH --job-name=FracMech
#SBATCH --output=FracMech_%j.out
#SBATCH --error=FracMech_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00


# Base output directory containing pre-generated initial configurations
BASE_OUTPUT_DIR="ResultsDir_random_cracks"

echo "===================================================================="
echo "FracMech random crack simulations"
echo "Base output directory: ${BASE_OUTPUT_DIR}"
echo "This job will only run simulations for configs WITHOUT any phi*.vtu files."
echo "===================================================================="

if [ ! -d "${BASE_OUTPUT_DIR}" ]; then
  echo "ERROR: Base output directory '${BASE_OUTPUT_DIR}' does not exist."
  echo "Please generate initial configurations first with:"
  echo "  python3 gen_random_cracks.py --num_configs 100 --output_dir ${BASE_OUTPUT_DIR} --plot_only"
  exit 1
fi

PENDING_COUNT=0
TOTAL_COUNT=0

for config_dir in "${BASE_OUTPUT_DIR}"/config_*; do
  [ -d "${config_dir}" ] || continue
  TOTAL_COUNT=$((TOTAL_COUNT + 1))
  config_name=$(basename "${config_dir}")

  # Check if any VTU files already exist for this configuration
  if compgen -G "${config_dir}"/phi*.vtu > /dev/null; then
    echo "[${config_name}] VTU files found -> assuming simulation already run. Skipping."
    continue
  fi

  echo "[${config_name}] No VTU files found -> running simulation with gen_random_cracks.py ..."
  PENDING_COUNT=$((PENDING_COUNT + 1))

  # Run a single-configuration simulation into this config directory.
  # We avoid regenerating many configs; this call will:
  #   - (Re)generate cracks in this folder
  #   - Run the phase-field simulation
  #   - Produce VTU, PNG frames, MP4, and NPZ/PTH as defined in gen_random_cracks.py
  python3 gen_random_cracks.py \
    --num_configs 1 \
    --output_dir "${config_dir}" \
    --plot_initial \
    --plot_final

  echo "--------------------------------------------------------------------"
done

echo "===================================================================="
echo "FracMech random crack simulations finished."
echo "Total configuration folders inspected: ${TOTAL_COUNT}"
echo "Configurations simulated in this job   : ${PENDING_COUNT}"
echo "You can safely re-submit this script; existing VTU configs are skipped."
echo "===================================================================="

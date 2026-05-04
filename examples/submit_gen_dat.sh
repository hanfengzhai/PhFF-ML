#!/bin/bash
#SBATCH --job-name=FracMech
#SBATCH --output=FracMech_%j.out
#SBATCH --error=FracMech_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00

set -e

# When running under SLURM, job cwd can be the spool dir; use submit dir so paths resolve.
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$SCRIPT_DIR" || exit 1

# If ResultsDir_random_cracks is not here, try examples/ (e.g. when submitting from repo root)
# Initial config profile (reproducible crack params) is saved at: ${BASE_OUTPUT_DIR}/initial_config_profile.npz
BASE_OUTPUT_DIR="ResultsDir_random_cracks"
NUM_CONFIGS=2
if [ ! -d "${BASE_OUTPUT_DIR}" ] && [ -d "examples/${BASE_OUTPUT_DIR}" ]; then
  cd examples || exit 1
fi

# Avoid Open MPI / OpenFabrics warning when no InfiniBand is used (single-node FEniCS)
export OMPI_MCA_btl=^openib
export OMPI_MCA_btl_base_warn_component_unused=0

echo "===================================================================="
echo "FracMech random crack simulations (full data generation)"
echo "Working directory: $(pwd)"
echo "Base output directory: ${BASE_OUTPUT_DIR}"
echo "===================================================================="

# Step 1: If base dir does not exist, create it and generate all initial configs (plot_only)
if [ ! -d "${BASE_OUTPUT_DIR}" ]; then
  # If we have an examples/ subdir (e.g. submit from repo root), run from there so data lives in examples/
  if [ -d "examples" ] && [ ! -d "examples/${BASE_OUTPUT_DIR}" ]; then
    cd examples || exit 1
    echo "Working directory: $(pwd)"
  fi
  echo "Base directory '${BASE_OUTPUT_DIR}' not found. Generating ${NUM_CONFIGS} initial configurations (plot_only)..."
  python3 gen_random_cracks.py \
    --num_configs "${NUM_CONFIGS}" \
    --output_dir "${BASE_OUTPUT_DIR}" \
    --plot_only
  echo "Initial configurations created. Profile saved to: $(pwd)/${BASE_OUTPUT_DIR}/initial_config_profile.npz"
  echo "Proceeding to run simulations."
else
  echo "Base directory exists."
  # If profile exists but no config dirs (e.g. configs deleted), restore from profile without regenerating
  if [ -f "${BASE_OUTPUT_DIR}/initial_config_profile.npz" ] && ! compgen -G "${BASE_OUTPUT_DIR}"/config_* > /dev/null; then
    echo "Profile found and no config_* dirs. Restoring initial configurations from profile (reproducible)..."
    python3 gen_random_cracks.py \
      --load_profile \
      --output_dir "${BASE_OUTPUT_DIR}" \
      --plot_only
    echo "Configurations restored from profile. Proceeding to run simulations."
  elif [ -f "${BASE_OUTPUT_DIR}/initial_config_profile.npz" ]; then
    echo "Using existing profile; initial configurations will not be regenerated."
  fi
  echo "Running simulations only for configs without phase_evolution.npz."
fi

PENDING_COUNT=0
TOTAL_COUNT=0

for config_dir in "${BASE_OUTPUT_DIR}"/config_*; do
  [ -d "${config_dir}" ] || continue
  TOTAL_COUNT=$((TOTAL_COUNT + 1))
  config_name=$(basename "${config_dir}")

  # Skip if npz/pth already generated (simulation and conversion done; VTU may have been removed)
  if [ -f "${config_dir}/phase_evolution.npz" ]; then
    echo "[${config_name}] phase_evolution.npz found -> skipping."
    continue
  fi

  echo "[${config_name}] Running simulation with gen_random_cracks.py (from profile, no regeneration) ..."
  PENDING_COUNT=$((PENDING_COUNT + 1))

  # Run simulation for this config only (from profile). By default the solver computes and writes
  # phase field, displacement, strain, stress (linear elasticity on full domain; fractured region
  # masked as NaN in step_data/videos). convert_vtu_to_data + generate_step_field_frames_and_videos
  # run after the simulation to produce step_data.npz/.pth and disp/strain/stress evolution videos.
  config_num=$(echo "${config_name}" | sed 's/config_0*//')
  python3 gen_random_cracks.py \
    --output_dir "${BASE_OUTPUT_DIR}" \
    --load_profile \
    --config_id "${config_num}" \
    --plot_initial \
    --plot_final

  # After npz/pth are generated, remove VTU/PVD to save space (npz/pth are used for plotting and training)
  if [ -f "${config_dir}/phase_evolution.npz" ]; then
    echo "[${config_name}] Removing VTU and PVD files (keeping npz/pth)."
    rm -f "${config_dir}"/*.vtu "${config_dir}"/*.pvd
  fi

  echo "--------------------------------------------------------------------"
done

echo "===================================================================="
echo "FracMech random crack simulations finished."
echo "Total configuration folders inspected: ${TOTAL_COUNT}"
echo "Configurations simulated in this job   : ${PENDING_COUNT}"
echo "You can safely re-submit this script; configs with phase_evolution.npz are skipped."
echo "===================================================================="

#!/bin/bash
#SBATCH --job-name=FracMech
#SBATCH --output=bash_logs/FracMech_%j.out
#SBATCH --error=bash_logs/FracMech_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00
#
# Submit (recommended):
#   cd examples && sbatch submit/submit_gen_dat.sh
#   cd examples && sbatch submit/submit_gen_dat.sh 57   # start at config_057
# From repo root:
#   sbatch examples/submit/submit_gen_dat.sh
#
# Optional environment (same line as sbatch or export before):
#   NUM_CONFIGS=100            — number of random-crack configurations (default 100). Set before first run; must match profile if base dir already exists.
#   BASE_OUTPUT_DIR=ResultsDir_random_cracks_512x512_dense10  — output base directory for config_* folders (default ResultsDir_random_cracks)
#   TARGET_SIZE=256            — VTU->npz grid size (H=W) for phase/displacement/strain/stress arrays (default 256)
#   SENSOR_FIELD_N=32          — displacement sensor blurry field size (default: 64 when TARGET_SIZE=512, else 32)
#   SENSOR_OVERLAY_N=33        — displacement sensor overlay dots size (default: SENSOR_FIELD_N+1)
#   NUM_CRACKS=12              — fixed number of cracks per config (default unset => random 5-10)
#   MIN_CRACK_LENGTH=0.2       — minimum crack length (default from gen_random_cracks.py)
#   MAX_CRACK_LENGTH=0.4       — maximum crack length (default from gen_random_cracks.py)
#   CRACK_WIDTH=0.0083333333   — absolute crack width; if TARGET_SIZE=512 and unset, script uses half of 256-case default width
#   MESH_CELLS=300             — mesh cells per side in FEniCS simulation (default from gen_random_cracks.py)
#   START_CONFIG_ID=57         — skip configs before this one, useful when a config is known to hang (default 1)
#   SKIP_CONFIG_IDS=56         — comma-separated config IDs to skip even if missing phase_evolution.npz (default 56)
#   REGENERATE_VIDEOS_FORCE=1  — rebuild all MP4s from npz (phase, disp, strain, stress, propagation, sensor |u| blur: 33×33 dots, 32×32 field)
#   SIM_MAX_ATTEMPTS=8         — max simulation retries per config after failure (default 5)
#   KEEP_VTU=1                 — do NOT delete *.vtu/*.pvd after npz/pth conversion (default 0: delete to save disk)

set -e
mkdir -p bash_logs

# SLURM runs a *copy* of this script under /var/spool/slurmd/jobID/, so BASH_SOURCE points there — not
# your repo. Use SLURM_SUBMIT_DIR (directory where you ran sbatch) for a sane cwd; fall back to this
# script's path only when not under SLURM (local testing).
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "${SLURM_SUBMIT_DIR}" || exit 1
else
  cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
fi

# Resolve cwd to examples/ (run/gen_random_cracks.py lives there)
if [ -f "run/gen_random_cracks.py" ]; then
  :
elif [ -f "examples/run/gen_random_cracks.py" ]; then
  cd "examples" || exit 1
elif [ -f "../run/gen_random_cracks.py" ]; then
  cd ".." || exit 1
else
  echo "ERROR: run/gen_random_cracks.py not found in $(pwd). Run sbatch from repo root, examples/, or examples/submit/."
  exit 1
fi

SCRIPT_DIR="$(pwd)"

# Initial config profile (reproducible crack params): ${SCRIPT_DIR}/${BASE_OUTPUT_DIR}/initial_config_profile.npz
# Clean rerun: from examples/ use  rm -rf ResultsDir_random_cracks
#            from repo root use  rm -rf examples/ResultsDir_random_cracks
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-ResultsDir_random_cracks}"
# Number of configs (config_001 … config_NNN). Override: NUM_CONFIGS=50 sbatch submit_gen_dat.sh
NUM_CONFIGS="${NUM_CONFIGS:-100}"
TARGET_SIZE="${TARGET_SIZE:-256}"
SENSOR_FIELD_N="${SENSOR_FIELD_N:-}"
SENSOR_OVERLAY_N="${SENSOR_OVERLAY_N:-}"
NUM_CRACKS="${NUM_CRACKS:-}"
MIN_CRACK_LENGTH="${MIN_CRACK_LENGTH:-}"
MAX_CRACK_LENGTH="${MAX_CRACK_LENGTH:-}"
CRACK_WIDTH="${CRACK_WIDTH:-}"
MESH_CELLS="${MESH_CELLS:-}"
if ! [[ "${NUM_CONFIGS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_CONFIGS must be a positive integer, got: ${NUM_CONFIGS}"
  exit 1
fi
if ! [[ "${TARGET_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: TARGET_SIZE must be a positive integer, got: ${TARGET_SIZE}"
  exit 1
fi
if [ -z "${SENSOR_FIELD_N}" ]; then
  if [ "${TARGET_SIZE}" = "512" ]; then
    SENSOR_FIELD_N="64"
  else
    SENSOR_FIELD_N="32"
  fi
fi
if ! [[ "${SENSOR_FIELD_N}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SENSOR_FIELD_N must be a positive integer, got: ${SENSOR_FIELD_N}"
  exit 1
fi
if [ -z "${SENSOR_OVERLAY_N}" ]; then
  SENSOR_OVERLAY_N="$((SENSOR_FIELD_N + 1))"
fi
if ! [[ "${SENSOR_OVERLAY_N}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SENSOR_OVERLAY_N must be a positive integer, got: ${SENSOR_OVERLAY_N}"
  exit 1
fi
# For 512-grid datasets, default to half crack length/width vs the 256-grid default case.
if [ "${TARGET_SIZE}" = "512" ]; then
  if [ -z "${MIN_CRACK_LENGTH}" ]; then
    MIN_CRACK_LENGTH="0.1"
  fi
  if [ -z "${MAX_CRACK_LENGTH}" ]; then
    MAX_CRACK_LENGTH="0.2"
  fi
  if [ -z "${CRACK_WIDTH}" ]; then
    BASE_MESH_CELLS="${MESH_CELLS:-300}"
    CRACK_WIDTH="$(python3 - "${BASE_MESH_CELLS}" <<'PY'
import sys
mesh_cells = float(sys.argv[1])
domain_size = 1.0
default_256_width = 2.5 * (domain_size / mesh_cells)
print("{:.10f}".format(0.5 * default_256_width))
PY
)"
  fi
fi
# If a fracture run exits badly or never writes phase_evolution.npz, delete that config, draw new random cracks, and retry.
SIM_MAX_ATTEMPTS="${SIM_MAX_ATTEMPTS:-5}"
START_CONFIG_ID="${START_CONFIG_ID:-${1:-1}}"
if ! [[ "${START_CONFIG_ID}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: START_CONFIG_ID must be a positive integer, got: ${START_CONFIG_ID}"
  exit 1
fi
SKIP_CONFIG_IDS="${SKIP_CONFIG_IDS:-56}"
if [ -n "${SKIP_CONFIG_IDS}" ] && ! [[ "${SKIP_CONFIG_IDS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "ERROR: SKIP_CONFIG_IDS must be a comma-separated list of integers, got: ${SKIP_CONFIG_IDS}"
  exit 1
fi

# Avoid Open MPI / OpenFabrics warning when no InfiniBand is used (single-node FEniCS)
export OMPI_MCA_btl=^openib
export OMPI_MCA_btl_base_warn_component_unused=0

# MP4 muxing: prefer ffmpeg on PATH (valid duration / faststart). Try common cluster module if missing.
if [ -z "$(command -v ffmpeg 2>/dev/null)" ] && type module >/dev/null 2>&1; then
  module load ffmpeg 2>/dev/null || true
fi

echo "===================================================================="
echo "FracMech random crack simulations (full data generation)"
echo "Working directory: $(pwd)"
echo "Base output directory: ${BASE_OUTPUT_DIR}"
echo "Number of configurations: ${NUM_CONFIGS}"
echo "Target data grid size (H=W): ${TARGET_SIZE}"
echo "Sensor blur/overlay: ${SENSOR_FIELD_N} / ${SENSOR_OVERLAY_N}"
echo "Fixed crack count: ${NUM_CRACKS:-random 5-10}"
echo "Crack length range: ${MIN_CRACK_LENGTH:-default} .. ${MAX_CRACK_LENGTH:-default}"
echo "Crack width: ${CRACK_WIDTH:-default}"
echo "Mesh cells/side: ${MESH_CELLS:-default}"
echo "Start config ID: ${START_CONFIG_ID}"
echo "Skip config IDs: ${SKIP_CONFIG_IDS:-none}"
echo "===================================================================="

GEN_EXTRA_ARGS=(--target_size "${TARGET_SIZE}" --sensor_field_n "${SENSOR_FIELD_N}" --sensor_overlay_n "${SENSOR_OVERLAY_N}")
if [ -n "${NUM_CRACKS}" ]; then
  GEN_EXTRA_ARGS+=(--num_cracks "${NUM_CRACKS}")
fi
if [ -n "${MIN_CRACK_LENGTH}" ]; then
  GEN_EXTRA_ARGS+=(--min_crack_length "${MIN_CRACK_LENGTH}")
fi
if [ -n "${MAX_CRACK_LENGTH}" ]; then
  GEN_EXTRA_ARGS+=(--max_crack_length "${MAX_CRACK_LENGTH}")
fi
if [ -n "${CRACK_WIDTH}" ]; then
  GEN_EXTRA_ARGS+=(--crack_width "${CRACK_WIDTH}")
fi
if [ -n "${MESH_CELLS}" ]; then
  GEN_EXTRA_ARGS+=(--mesh_cells "${MESH_CELLS}")
fi

# Step 1: If base dir does not exist, create it and generate all initial configs (plot_only)
if [ ! -d "${BASE_OUTPUT_DIR}" ]; then
  echo "Base directory '${BASE_OUTPUT_DIR}' not found. Generating ${NUM_CONFIGS} initial configurations (plot_only)..."
  python3 run/gen_random_cracks.py \
    --num_configs "${NUM_CONFIGS}" \
    --output_dir "${BASE_OUTPUT_DIR}" \
    "${GEN_EXTRA_ARGS[@]}" \
    --plot_only
  echo "Initial configurations created. Profile saved to: $(pwd)/${BASE_OUTPUT_DIR}/initial_config_profile.npz"
  echo "Proceeding to run simulations."
else
  echo "Base directory exists."
  # If profile exists but no config dirs (e.g. configs deleted), restore from profile without regenerating
  if [ -f "${BASE_OUTPUT_DIR}/initial_config_profile.npz" ] && ! compgen -G "${BASE_OUTPUT_DIR}"/config_* > /dev/null; then
    echo "Profile found and no config_* dirs. Restoring initial configurations from profile (reproducible)..."
    python3 run/gen_random_cracks.py \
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
  config_num=$(echo "${config_name}" | sed 's/config_0*//')

  if [ "${config_num}" -lt "${START_CONFIG_ID}" ]; then
    echo "[${config_name}] before START_CONFIG_ID=${START_CONFIG_ID} -> skipping."
    continue
  fi

  if [ -n "${SKIP_CONFIG_IDS}" ]; then
    case ",${SKIP_CONFIG_IDS}," in
      *",${config_num},"*)
        echo "[${config_name}] listed in SKIP_CONFIG_IDS=${SKIP_CONFIG_IDS} -> skipping."
        continue
        ;;
    esac
  fi

  # Skip if npz/pth already generated (simulation and conversion done; VTU may have been removed)
  if [ -f "${config_dir}/phase_evolution.npz" ]; then
    echo "[${config_name}] phase_evolution.npz found -> skipping."
    continue
  fi

  echo "[${config_name}] Running simulation with gen_random_cracks.py (from profile, no regeneration) ..."
  PENDING_COUNT=$((PENDING_COUNT + 1))

  # Run simulation for this config only (from profile). Solver writes phase, displacement, strain, stress;
  # post-process writes step_data.npz/.pth, evolution MP4s, and displacement_sensor33x33_32field_* (blurry |u|: 32×32 field, 33×33 dot overlay).

  attempt=0
  sim_ok=0
  while [ "${attempt}" -lt "${SIM_MAX_ATTEMPTS}" ]; do
    attempt=$((attempt + 1))
    echo "[${config_name}] Simulation attempt ${attempt}/${SIM_MAX_ATTEMPTS} ..."

    set +e
    python3 run/gen_random_cracks.py \
      --output_dir "${BASE_OUTPUT_DIR}" \
      --load_profile \
      --config_id "${config_num}" \
      "${GEN_EXTRA_ARGS[@]}" \
      --plot_initial \
      --plot_final
    pyrc=$?
    set -e

    if [ "${pyrc}" -eq 0 ] && [ -f "${config_dir}/phase_evolution.npz" ]; then
      sim_ok=1
      echo "[${config_name}] Simulation completed (phase_evolution.npz present, python exit 0)."
      break
    fi

    echo "[${config_name}] Incomplete or failed (python exit ${pyrc}, phase_evolution.npz: $([ -f "${config_dir}/phase_evolution.npz" ] && echo yes || echo no))."
    if [ "${attempt}" -ge "${SIM_MAX_ATTEMPTS}" ]; then
      echo "ERROR: [${config_name}] Giving up after ${SIM_MAX_ATTEMPTS} attempt(s). Fix the solver or raise SIM_MAX_ATTEMPTS."
      exit 1
    fi
    echo "[${config_name}] Deleting failed config output and inserting a new random crack pattern for config_id ${config_num} ..."
    python3 run/gen_random_cracks.py \
      --output_dir "${BASE_OUTPUT_DIR}" \
      --replace_failed_config \
      --config_id "${config_num}" \
      "${GEN_EXTRA_ARGS[@]}" \
      --plot_dpi 200 \
      || { echo "ERROR: --replace_failed_config failed."; exit 1; }
  done

  if [ "${sim_ok}" -ne 1 ]; then
    echo "ERROR: [${config_name}] Simulation did not succeed (unexpected)."
    exit 1
  fi

  # After npz/pth are generated, remove VTU/PVD to save space (npz/pth are used for plotting and training).
  # Override with KEEP_VTU=1 to retain VTUs (useful when the VTU->grid sampler may need re-running later).
  if [ -f "${config_dir}/phase_evolution.npz" ]; then
    if [ "${KEEP_VTU:-0}" = "1" ]; then
      echo "[${config_name}] KEEP_VTU=1 -> keeping VTU/PVD files alongside npz/pth."
    else
      echo "[${config_name}] Removing VTU and PVD files (keeping npz/pth). Set KEEP_VTU=1 to retain."
      rm -f "${config_dir}"/*.vtu "${config_dir}"/*.pvd
    fi
  fi

  echo "--------------------------------------------------------------------"
done

# Ensure fracture (phase) and displacement evolution MP4s exist whenever npz data is present.
# This fixes configs skipped above (already had phase_evolution.npz), failed imageio/ffmpeg runs,
# or manual deletion of videos while keeping npz after VTU cleanup.
echo "--------------------------------------------------------------------"
echo "Verifying / regenerating evolution videos from saved npz (phase, displacement, strain, stress, propagation, sensor blur)..."
REGEN_EXTRA=()
if [ "${REGENERATE_VIDEOS_FORCE:-0}" = "1" ]; then
  REGEN_EXTRA=(--regenerate_videos_force)
fi
python3 run/gen_random_cracks.py \
  --output_dir "${BASE_OUTPUT_DIR}" \
  --regenerate_videos \
  "${GEN_EXTRA_ARGS[@]}" \
  "${REGEN_EXTRA[@]}" \
  || { echo "ERROR: Video verification/regeneration failed (install ffmpeg, imageio, imageio-ffmpeg)."; exit 1; }

echo "===================================================================="
echo "FracMech random crack simulations finished."
echo "Total configuration folders inspected: ${TOTAL_COUNT}"
echo "Configurations simulated in this job   : ${PENDING_COUNT}"
echo "Per-config outputs under ${BASE_OUTPUT_DIR}/config_NNN/: phase_evolution.npz, step_data.npz, *.mp4"
echo "  (phase, displacement, strain, stress, propagation, displacement_sensor33x33_32field_evolution, frames_*)."
echo "Re-submit is safe: existing phase_evolution.npz skips FEniCS; final step refreshes MP4s from npz."
echo "Failed runs: up to SIM_MAX_ATTEMPTS=${SIM_MAX_ATTEMPTS} retries with a new random crack pattern."
echo "Full re-sim: delete that config's phase_evolution.npz (and VTUs). Rebuild all videos only: REGENERATE_VIDEOS_FORCE=1 sbatch ..."
echo "===================================================================="

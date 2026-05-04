#!/bin/bash
#SBATCH --job-name=GenData
#SBATCH --output=GenData_%j.out
#SBATCH --error=GenData_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00
#SBATCH --mem=32G

# Generate missing simulation data for training.
# Phase field time series are replaced with uniform linear interpolation (initial -> final)
# so the fracture damage field grows smoothly at every timestep when visualized.
# A phase_evolution_interp.mp4 video is generated per simulation (frames_interp/ + mp4). Requires: imageio.
#
# GEN_INTERP_VIDEO_ONLY=1: do NOT run any simulations; only from existing data (VTU or phase_evolution)
#   build 100 interpolated frames (initial -> final) and video for each existing sim.
# Use GEN_NO_INTERPOLATE=1 to keep raw solver timesteps; GEN_NO_VIDEO=1 to skip video.
set -e

# When running under SLURM, job cwd can be the spool dir; use submit dir so paths resolve
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$SCRIPT_DIR" || exit 1

DATASET_ROOT="../examples/dataset_geomaterial_crops"
TRAIN_SIMS_FILE="2_phase_time_evo/train_sims.txt"
TEST_SIMS_FILE="2_phase_time_evo/test_sims.txt"

EXAMPLES_DIR="$SCRIPT_DIR/../examples"

echo "===================================================================="
echo "GENERATE MISSING SIMULATION DATA"
echo "===================================================================="

# Load simulation lists, or infer from dataset / default
if [ -f "$TRAIN_SIMS_FILE" ] && [ -f "$TEST_SIMS_FILE" ]; then
    TRAIN_SIMS=($(cat "$TRAIN_SIMS_FILE" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
    TEST_SIMS=($(cat "$TEST_SIMS_FILE" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
    ALL_SIMS=("${TRAIN_SIMS[@]}" "${TEST_SIMS[@]}")
    MAX_SIM_ID=0
    for sim in "${ALL_SIMS[@]}"; do
        sim_num=$(echo "$sim" | sed 's/sim_//' | sed 's/^0*//')
        [ -z "$sim_num" ] && sim_num=0
        [ $sim_num -gt $MAX_SIM_ID ] && MAX_SIM_ID=$sim_num
    done
    NUM_SIMS=$((MAX_SIM_ID + 1))
    echo "Using sim lists: $TRAIN_SIMS_FILE, $TEST_SIMS_FILE (max ID: $MAX_SIM_ID, $NUM_SIMS sims)"
else
    # Fallback: no list files — use NUM_SIMS from env or scan dataset for max existing ID
    if [ -n "${NUM_SIMS:-}" ]; then
        NUM_SIMS=$NUM_SIMS
        echo "Using NUM_SIMS from environment: $NUM_SIMS"
    else
        mkdir -p "$DATASET_ROOT"
        MAX_SIM_ID=-1
        for d in "$DATASET_ROOT"/sim_[0-9]*; do
            [ -d "$d" ] || continue
            base=$(basename "$d")
            sim_num=$(echo "$base" | sed 's/sim_//' | sed 's/^0*//')
            [ -z "$sim_num" ] && sim_num=0
            [ $sim_num -gt $MAX_SIM_ID ] && MAX_SIM_ID=$sim_num
        done
        NUM_SIMS=$((MAX_SIM_ID + 1))
        [ $NUM_SIMS -lt 1 ] && NUM_SIMS=10
        echo "No sim list files found; inferred NUM_SIMS=$NUM_SIMS from dataset (max existing ID: $MAX_SIM_ID)"
    fi
    ALL_SIMS=()
    for i in $(seq 0 $((NUM_SIMS - 1))); do
        ALL_SIMS+=("sim_$(printf '%03d' $i)")
    done
fi
echo "Will generate: sim_000 to sim_$(printf "%03d" $((NUM_SIMS - 1))) ($NUM_SIMS total)"
echo ""

# Interp+video only: no simulations; only create 100-frame interp + video from existing data
if [ -n "${GEN_INTERP_VIDEO_ONLY:-}" ]; then
    echo "[INFO] GEN_INTERP_VIDEO_ONLY=1: only interp + video from existing data (no simulations)"
    cd "$EXAMPLES_DIR"
    if [ ! -f "generate_geomat_dataset.py" ]; then
        echo "ERROR: generate_geomat_dataset.py not found in $EXAMPLES_DIR"
        exit 1
    fi
    if [[ "$DATASET_ROOT" == ../* ]]; then
        OUTPUT_DIR_ABS="$EXAMPLES_DIR/${DATASET_ROOT#../examples/}"
    else
        OUTPUT_DIR_ABS="$DATASET_ROOT"
    fi
    EXTRA_ARGS=""
    [ -n "${GEN_NO_INTERPOLATE:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --no-interpolate"
    [ -n "${GEN_NO_VIDEO:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --no-video"
    python3 generate_geomat_dataset.py \
        --output-dir "$OUTPUT_DIR_ABS" \
        --interp-video-only \
        --num-steps 100 \
        $EXTRA_ARGS
    exit $?
fi

# Check for missing simulations or missing interp/video (need full run or backfill)
MISSING_COUNT=0
mkdir -p "$DATASET_ROOT"
for sim in "${ALL_SIMS[@]}"; do
    sim_dir="$DATASET_ROOT/$sim"
    if [ ! -d "$sim_dir" ]; then
        MISSING_COUNT=$((MISSING_COUNT + 1))
    else
        n_vtu_xdmf=$(find "$sim_dir" -name "*.vtu" -o -name "*.xdmf" 2>/dev/null | wc -l)
        if [ "$n_vtu_xdmf" -eq 0 ]; then
            MISSING_COUNT=$((MISSING_COUNT + 1))
        elif [ ! -f "$sim_dir/phase_evolution_interp.npz" ]; then
            # Has VTU/xdmf but no interpolated data — need backfill
            MISSING_COUNT=$((MISSING_COUNT + 1))
        fi
    fi
done

if [ $MISSING_COUNT -eq 0 ]; then
    echo "[OK] All simulations exist and have phase_evolution_interp.npz. No work needed."
    exit 0
fi

echo "[INFO] Found $MISSING_COUNT sims to process (generate or backfill interp+video)"
echo "Running generator (will backfill interp/video for existing VTU)..."
echo ""

# Generate data
cd "$EXAMPLES_DIR"
if [ ! -f "generate_geomat_dataset.py" ]; then
    echo "ERROR: generate_geomat_dataset.py not found in $EXAMPLES_DIR"
    exit 1
fi

# Resolve output directory path
if [[ "$DATASET_ROOT" == ../* ]]; then
    OUTPUT_DIR_ABS="$EXAMPLES_DIR/${DATASET_ROOT#../examples/}"
else
    OUTPUT_DIR_ABS="$DATASET_ROOT"
fi

EXTRA_ARGS=""
[ -n "${GEN_NO_INTERPOLATE:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --no-interpolate"
[ -n "${GEN_NO_VIDEO:-}" ] && EXTRA_ARGS="$EXTRA_ARGS --no-video"

python3 generate_geomat_dataset.py \
    --num-sims $NUM_SIMS \
    --start-sim-id 0 \
    --output-dir "$OUTPUT_DIR_ABS" \
    $EXTRA_ARGS

if [ $? -ne 0 ]; then
    echo "ERROR: Data generation failed!"
    exit 1
fi

echo ""
echo "===================================================================="
echo "Data generation complete!"
echo "===================================================================="
echo "All simulations generated in: $OUTPUT_DIR_ABS"
echo "You can now run: ./2_train_phase_evo.sh"

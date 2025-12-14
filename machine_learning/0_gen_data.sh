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

# Generate missing simulation data for training
set -e

DATASET_ROOT="../examples/dataset_geomaterial_crops"
TRAIN_SIMS_FILE="2_phase_time_evo/train_sims.txt"
TEST_SIMS_FILE="2_phase_time_evo/test_sims.txt"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLES_DIR="$SCRIPT_DIR/../examples"

echo "===================================================================="
echo "GENERATE MISSING SIMULATION DATA"
echo "===================================================================="

# Load simulation lists
if [ ! -f "$TRAIN_SIMS_FILE" ] || [ ! -f "$TEST_SIMS_FILE" ]; then
    echo "ERROR: Simulation list files not found"
    exit 1
fi

TRAIN_SIMS=($(cat "$TRAIN_SIMS_FILE" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
TEST_SIMS=($(cat "$TEST_SIMS_FILE" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
ALL_SIMS=("${TRAIN_SIMS[@]}" "${TEST_SIMS[@]}")

# Find max simulation ID
MAX_SIM_ID=0
for sim in "${ALL_SIMS[@]}"; do
    sim_num=$(echo "$sim" | sed 's/sim_//' | sed 's/^0*//')
    [ -z "$sim_num" ] && sim_num=0
    [ $sim_num -gt $MAX_SIM_ID ] && MAX_SIM_ID=$sim_num
done

NUM_SIMS=$((MAX_SIM_ID + 1))
echo "Required simulations: ${#ALL_SIMS[@]} (max ID: $MAX_SIM_ID)"
echo "Will generate: sim_000 to sim_$(printf "%03d" $MAX_SIM_ID) ($NUM_SIMS total)"
echo ""

# Check for missing simulations
MISSING_COUNT=0
mkdir -p "$DATASET_ROOT"
for sim in "${ALL_SIMS[@]}"; do
    sim_dir="$DATASET_ROOT/$sim"
    if [ ! -d "$sim_dir" ] || [ $(find "$sim_dir" -name "*.vtu" -o -name "*.xdmf" 2>/dev/null | wc -l) -eq 0 ]; then
        MISSING_COUNT=$((MISSING_COUNT + 1))
    fi
done

if [ $MISSING_COUNT -eq 0 ]; then
    echo "[OK] All simulations already exist. No generation needed."
    exit 0
fi

echo "[WARNING] Found $MISSING_COUNT missing/incomplete simulations"
echo "Generating $NUM_SIMS simulations..."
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

python3 generate_geomat_dataset.py \
    --num-sims $NUM_SIMS \
    --start-sim-id 0 \
    --output-dir "$OUTPUT_DIR_ABS"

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

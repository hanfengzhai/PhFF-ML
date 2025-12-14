#!/bin/bash
#SBATCH --job-name=PhaseEvol
#SBATCH --output=PhaseEvol_%j.out
#SBATCH --error=PhaseEvol_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=100-00:00:00
#SBATCH --mem=32G

set -e

DATASET_ROOT="../examples/dataset_geomaterial_crops"
PHASE_DIR="dataset_phase_images"
BOUNDARY_DIR="dataset_boundary_conditions"
OUTPUT_DIR="results_phase_evolution"
TRAIN_SIMS_FILE="2_phase_time_evo/train_sims.txt"
TEST_SIMS_FILE="2_phase_time_evo/test_sims.txt"
IMG_SIZE=128
SEQ_LEN=10
EPOCHS=500
BATCH_SIZE=8
USE_FFT=true
DEVICE="cuda"
SKIP_TRAIN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-train) SKIP_TRAIN=true; shift ;;
        *) echo "Usage: $0 [--skip-train]"; exit 1 ;;
    esac
done

# Get script directory - use SLURM_SUBMIT_DIR if available (when running under SLURM)
if [ -n "$SLURM_SUBMIT_DIR" ]; then
    SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$SCRIPT_DIR"

TRAIN_SIMS_FILE_ABS="$SCRIPT_DIR/$TRAIN_SIMS_FILE"
TEST_SIMS_FILE_ABS="$SCRIPT_DIR/$TEST_SIMS_FILE"

echo "===================================================================="
echo "PHASE FIELD EVOLUTION TRAINING"
echo "===================================================================="

[ ! -f "$TRAIN_SIMS_FILE_ABS" ] || [ ! -f "$TEST_SIMS_FILE_ABS" ] && { echo "ERROR: Simulation list files not found: $TRAIN_SIMS_FILE_ABS or $TEST_SIMS_FILE_ABS"; exit 1; }
TRAIN_SIMS=($(cat "$TRAIN_SIMS_FILE_ABS" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
TEST_SIMS=($(cat "$TEST_SIMS_FILE_ABS" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
ALL_SIMS=("${TRAIN_SIMS[@]}" "${TEST_SIMS[@]}")
echo "Train: ${#TRAIN_SIMS[@]}, Test: ${#TEST_SIMS[@]}, Total: ${#ALL_SIMS[@]}"

[ ! -d "$DATASET_ROOT" ] && { echo "ERROR: Dataset not found. Run: ./0_gen_data.sh"; exit 1; }
MISSING_SIMS=()
for sim in "${ALL_SIMS[@]}"; do
    [ ! -d "$DATASET_ROOT/$sim" ] || [ $(find "$DATASET_ROOT/$sim" -name "*.vtu" -o -name "*.xdmf" 2>/dev/null | wc -l) -eq 0 ] && MISSING_SIMS+=("$sim")
done
[ ${#MISSING_SIMS[@]} -gt 0 ] && { echo "ERROR: Missing: ${MISSING_SIMS[*]}. Run: ./0_gen_data.sh"; exit 1; }
echo "[OK] All simulations found"

echo "[1/2] Preprocessing..."
SKIP_PREPROCESS=false
if [ -d "$PHASE_DIR" ] && [ -d "$BOUNDARY_DIR" ]; then
    ALL_PRESENT=true
    for sim in "${ALL_SIMS[@]}"; do
        if [ ! -d "$PHASE_DIR/$sim" ] || [ ! -d "$BOUNDARY_DIR/$sim" ] || \
           [ $(find "$PHASE_DIR/$sim" -name "*.npy" 2>/dev/null | wc -l) -eq 0 ] || \
           [ $(find "$BOUNDARY_DIR/$sim" -name "*.npy" 2>/dev/null | wc -l) -eq 0 ]; then
            ALL_PRESENT=false
            break
        fi
    done
    [ "$ALL_PRESENT" = true ] && SKIP_PREPROCESS=true
fi

if [ "$SKIP_PREPROCESS" = false ]; then
    python3 "$SCRIPT_DIR/0_data_process/preprocess_vtu_to_phase_images.py" --dataset-root "$DATASET_ROOT" --output-phase-dir "$PHASE_DIR" --output-boundary-dir "$BOUNDARY_DIR" --image-size $IMG_SIZE --sims ${ALL_SIMS[*]} || { echo "ERROR: Preprocessing failed!"; exit 1; }
    echo "[OK] Preprocessing complete"
else
    echo "[OK] Using existing data"
fi

echo "[2/2] Training..."
[ "$USE_FFT" = false ] && FFT_FLAG="--no-fft" || FFT_FLAG=""
[ "$SKIP_TRAIN" = true ] && SKIP_TRAIN_FLAG="--skip-train" || SKIP_TRAIN_FLAG=""
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH" python3 "$SCRIPT_DIR/2_phase_time_evo/train_phase_field_evolution.py" \
    --phase-dir "$PHASE_DIR" \
    --boundary-dir "$BOUNDARY_DIR" \
    --train-sims ${TRAIN_SIMS[*]} \
    --test-sims ${TEST_SIMS[*]} \
    --seq-len $SEQ_LEN \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --output-dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    $FFT_FLAG \
    $SKIP_TRAIN_FLAG || { echo "ERROR: Training failed!"; exit 1; }

echo ""
echo "===================================================================="
echo "TRAINING COMPLETE! Results: $OUTPUT_DIR/"
echo "===================================================================="

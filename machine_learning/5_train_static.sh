#!/bin/bash
#SBATCH --job-name=PhaseStaticFNO
#SBATCH --output=PhaseStaticFNO_%j.out
#SBATCH --error=PhaseStaticFNO_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mem=32G

set -e

# Get script directory
if [ -n "$SLURM_SUBMIT_DIR" ]; then
    SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$SCRIPT_DIR"

# Configuration
PTH_DATA_ROOT="../examples/ResultsDir_random_cracks"
OUTPUT_DIR="results_static_fno"

EPOCHS=200
BATCH_SIZE=8
IMG_SIZE=256
MODES1=16
MODES2=16
WIDTH=64
DEVICE="cuda"
LOG_EVERY=10
CRACK_THRESH=1.5
DAMAGE_WEIGHT=10.0
FRONT_WEIGHT=1.0
L1_WEIGHT=1.0
BCE_WEIGHT=1.0
FOCAL_GAMMA=2.0
FOCAL_ALPHA=0.25
AUX_FRAMES=0
AUX_WEIGHT=0.3
OVERFIT_N=0

if [ ! -d "$PTH_DATA_ROOT" ]; then
    echo "ERROR: PTH data root not found: $PTH_DATA_ROOT"
    exit 1
fi

echo "===================================================================="
echo "STATIC PHASE FIELD TRAINING - FNO2d (initial -> final)"
echo "===================================================================="
echo "NOTE: Static mapping - no time-dependent predictions"
echo "      Uses exactly 80 simulations for training, rest for testing"
echo ""
echo "PTH data root: $PTH_DATA_ROOT"
echo "Output dir   : $OUTPUT_DIR"
echo "Image size   : ${IMG_SIZE}x${IMG_SIZE}"
echo "FNO modes    : ($MODES1, $MODES2), width=$WIDTH"
echo "Epochs       : $EPOCHS"
echo "Batch size   : $BATCH_SIZE"
echo "Device       : $DEVICE"
echo "===================================================================="

PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH" python3 "$SCRIPT_DIR/2_phase_time_evo/train_static_phase_fno.py" \
    --pth-data-root "$PTH_DATA_ROOT" \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --image-size $IMG_SIZE \
    --modes1 $MODES1 \
    --modes2 $MODES2 \
    --width $WIDTH \
    --output-dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --log-every $LOG_EVERY || { echo "ERROR: Static FNO training failed!"; exit 1; }

echo ""
echo "===================================================================="
echo "STATIC FNO TRAINING COMPLETE!"
echo "Results saved to: $OUTPUT_DIR"
echo "===================================================================="


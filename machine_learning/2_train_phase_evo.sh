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

PTH_DATA_ROOT="../examples/ResultsDir_random_cracks"
OUTPUT_DIR="results_phase_evolution"

# Model architecture
IMG_SIZE=256  # PTH files are 256x256
C_HID=64
BOUNDARY_CH=64
N_DOWN=3  # Number of downsampling layers (256 -> 32x32 latent)

# Training parameters
SEQ_LEN=10
EPOCHS=500
BATCH_SIZE=8

# Other parameters
USE_FFT=false  # FFT preprocessing (disabled by default)
DEVICE="cuda"
LOG_EVERY=10  # Log metrics every N epochs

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

echo "===================================================================="
echo "PHASE FIELD EVOLUTION TRAINING - ConvGRU with PTH Data"
echo "===================================================================="
echo "Using PTH files from: $PTH_DATA_ROOT"
echo "100 configurations will be split into 80 train / 20 test"
echo ""
echo "MODEL ARCHITECTURE:"
echo "  - CNN2D-ConvGRU (spatial recurrent, not flattened GRU)"
echo "  - Image size: ${IMG_SIZE}x${IMG_SIZE}"
echo "  - Latent resolution: $((IMG_SIZE / (2 ** N_DOWN)))x$((IMG_SIZE / (2 ** N_DOWN)))"
echo "  - Hidden channels: $C_HID"
echo "  - Downsampling layers: $N_DOWN"
echo ""
echo "LOSS: Simple MSE loss"
echo "===================================================================="

[ ! -d "$PTH_DATA_ROOT" ] && { echo "ERROR: PTH data directory not found: $PTH_DATA_ROOT"; exit 1; }
CONFIG_COUNT=$(find "$PTH_DATA_ROOT" -maxdepth 1 -type d -name "config_*" | wc -l)
echo "Found $CONFIG_COUNT configuration directories"
if [ $CONFIG_COUNT -lt 100 ]; then
    echo "WARNING: Expected 100 configurations, found $CONFIG_COUNT"
fi

echo "[1/1] Training..."
[ "$USE_FFT" = true ] && FFT_FLAG="--use-fft" || FFT_FLAG=""
[ "$SKIP_TRAIN" = true ] && SKIP_TRAIN_FLAG="--skip-train" || SKIP_TRAIN_FLAG=""

PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH" python3 "$SCRIPT_DIR/2_phase_time_evo/train_phase_field_evolution.py" \
    --pth-data-root "$PTH_DATA_ROOT" \
    --seq-len $SEQ_LEN \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --output-dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --image-size $IMG_SIZE \
    --C-hid $C_HID \
    --boundary-ch $BOUNDARY_CH \
    --n-down $N_DOWN \
    --log-every $LOG_EVERY \
    $FFT_FLAG \
    $SKIP_TRAIN_FLAG || { echo "ERROR: Training failed!"; exit 1; }

echo ""
echo "===================================================================="
echo "TRAINING COMPLETE! Results: $OUTPUT_DIR/"
echo "===================================================================="

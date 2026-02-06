#!/bin/bash
#SBATCH --job-name=PhaseEvolEval
#SBATCH --output=PhaseEvolEval_%j.out
#SBATCH --error=PhaseEvolEval_%j.err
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
MODEL_PATH="results_phase_evolution/best_model.pth"
PTH_DATA_ROOT="../examples/ResultsDir_random_cracks"
OUTPUT_DIR="evaluation_results"
EVAL_SCRIPT="2_phase_time_evo/evaluate_phase_evol.py"
SEQ_LEN=10
MAX_STEPS=90  # PTH files have 100 steps, use 90 for autoregressive predictions
FPS=10
DEVICE="cuda"
IMG_SIZE=256  # PTH files are 256x256
C_HID=64
BOUNDARY_CH=64
N_DOWN=3
USE_FFT=false  # FFT preprocessing (disabled by default)

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    echo "Please train the model first using: ./2_train_phase_evo.sh"
    exit 1
fi

# Check if evaluation script exists
if [ ! -f "$EVAL_SCRIPT" ]; then
    echo "ERROR: Evaluation script not found at $EVAL_SCRIPT"
    exit 1
fi

# Check if PTH data exists
if [ ! -d "$PTH_DATA_ROOT" ]; then
    echo "ERROR: PTH data directory not found: $PTH_DATA_ROOT"
    exit 1
fi

# Show available configurations
echo "===================================================================="
echo "PHASE FIELD EVOLUTION EVALUATION (PTH Mode)"
echo "===================================================================="
echo ""
echo "This script will:"
echo "  1. Generate a video with 3 subplots (prediction, ground truth, errors)"
echo "  2. Save contour comparison figures (with error contours)"
echo "  3. Plot the parity plot"
echo ""
echo "NOTE: Uses ConvGRU model with PTH data (256x256)"
echo "      Model trained on 80 configs, tested on 20 configs"
echo ""

# List available configurations
CONFIG_DIRS=($(find "$PTH_DATA_ROOT" -maxdepth 1 -type d -name "config_*" | sort))
echo "Available Configurations (${#CONFIG_DIRS[@]}):"
for i in "${!CONFIG_DIRS[@]}"; do
    config_name=$(basename "${CONFIG_DIRS[$i]}")
    pth_file="${CONFIG_DIRS[$i]}/phase_evolution.pth"
    if [ -f "$pth_file" ]; then
        printf "  %3d. %s (PTH found)\n" $((i+1)) "$config_name"
    else
        printf "  %3d. %s (PTH missing)\n" $((i+1)) "$config_name"
    fi
done | head -20
if [ ${#CONFIG_DIRS[@]} -gt 20 ]; then
    echo "  ... and $((${#CONFIG_DIRS[@]} - 20)) more"
fi

echo ""
echo "===================================================================="

# Get config from user (or command line argument)
if [ $# -eq 0 ]; then
    if [ -t 0 ]; then
        echo ""
        echo "Please enter the config to evaluate (e.g., config_001):"
        read -r SELECTED_CONFIG
    else
        echo ""
        echo "ERROR: No config provided and not running in interactive mode."
        echo "Usage: $0 <config_name>"
        echo "   Example: $0 config_001"
        exit 1
    fi
else
    SELECTED_CONFIG="$1"
fi

# Validate config
SELECTED_CONFIG=$(echo "$SELECTED_CONFIG" | tr -d '[:space:]')

if [ -z "$SELECTED_CONFIG" ]; then
    echo "ERROR: No config provided"
    exit 1
fi

# Check if PTH file exists
PTH_FILE="$PTH_DATA_ROOT/$SELECTED_CONFIG/phase_evolution.pth"
if [ ! -f "$PTH_FILE" ]; then
    echo "ERROR: PTH file not found: $PTH_FILE"
    exit 1
fi

echo ""
echo "Selected config: $SELECTED_CONFIG"
echo "PTH file: $PTH_FILE"
echo "Model: $MODEL_PATH"
echo "Output directory: $OUTPUT_DIR"
echo "===================================================================="
echo ""

# Run evaluation
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
[ "$USE_FFT" = true ] && FFT_FLAG="--use-fft" || FFT_FLAG=""
PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH" python3 "$EVAL_SCRIPT" \
    --model-path "$MODEL_PATH" \
    --pth-data-root "$PTH_DATA_ROOT" \
    --config "$SELECTED_CONFIG" \
    --max-steps $MAX_STEPS \
    --seq-len $SEQ_LEN \
    --output-dir "$OUTPUT_DIR" \
    --fps $FPS \
    --device "$DEVICE" \
    --image-size $IMG_SIZE \
    --C-hid $C_HID \
    --boundary-ch $BOUNDARY_CH \
    --n-down $N_DOWN \
    $FFT_FLAG || { echo "ERROR: Evaluation failed!"; exit 1; }

echo ""
echo "===================================================================="
echo "EVALUATION COMPLETE!"
echo "===================================================================="
echo "Results saved to: $OUTPUT_DIR/"
echo "  - Video: $OUTPUT_DIR/${SELECTED_CONFIG}_comparison_with_errors.mp4"
echo "  - Contour plots: $OUTPUT_DIR/${SELECTED_CONFIG}_contour_step*.png"
echo "  - Parity plot: $OUTPUT_DIR/${SELECTED_CONFIG}_parity_plot.png"
echo "===================================================================="

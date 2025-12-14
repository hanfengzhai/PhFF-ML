#!/bin/bash
#SBATCH --job-name=FullWorkflow
#SBATCH --output=FullWorkflow_%j.out
#SBATCH --error=FullWorkflow_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-ampere
#SBATCH --time=10-00:00:00
#SBATCH --mem=32G

set -euo pipefail

usage() {
    cat <<'EOF'
submit_full_workflow.sh --sparse-file SPARSE.npz --boundary-file BOUNDARY.npy [options]

Mandatory arguments:
  --sparse-file PATH      Sparse phase-field measurements (.npz with rows/cols/values)
  --boundary-file PATH    Boundary displacement sequence (.npy, shape (T,4,2))

Optional arguments:
  --ground-truth PATH     Ground-truth phase fields (dir, .npy, or .npz) for comparison
  --output-dir PATH       Directory for workflow outputs (default: ./workflow_outputs)
  --superres-model PATH   Super-resolution diffusion checkpoint (.pth)
  --phase-model PATH      CNN-GRU evolution checkpoint (.pth)
  --image-size INT        Phase-field resolution (default: 128)
  --base-channels INT     Super-res base channels (default: 64)
  --num-timesteps INT     Diffusion timesteps (default: 1000)
  --beta-schedule STR     Diffusion beta schedule [linear|cosine]
  --use-aux-conditioning  Enable porosity auxiliary conditioning
  --seq-len INT           Sequence length for evolution model (default: 10)
  --phase-hidden INT      Hidden channels for evolution model (default: 64)
  --no-fft                Disable FFT preprocessing in evolution model
  --device STR            Inference device (default: cuda if available)
  --eval-steps LIST       Comma-separated timesteps for comparison plots (e.g. 0,25,50,99)
  --video-format STR      Output animation format [gif|mp4] (default: gif)
  --video-max-frames INT  Max frames for animation (default: 120)
  -h, --help              Show this message

The script orchestrates the full workflow by invoking run_full_workflow.py with
the provided arguments. Ensure the pretrained checkpoints exist before running.
EOF
}

# Resolve directories
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$SCRIPT_DIR"

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    SUBMIT_DIR="$SLURM_SUBMIT_DIR"
    if [[ -d "$SUBMIT_DIR/machine_learning" ]]; then
        ML_DIR="$SUBMIT_DIR/machine_learning"
    elif [[ -d "$SUBMIT_DIR/dataset_phase_images" && -d "$SUBMIT_DIR/dataset_boundary_conditions" ]]; then
        ML_DIR="$SUBMIT_DIR"
    fi
fi

PROJECT_ROOT="$(cd "$ML_DIR/.." && pwd)"
DEFAULT_SUPERRES_MODEL="$ML_DIR/gen_cond_diffpy/results_superres/superres_model_final.pth"
DEFAULT_PHASE_MODEL="$ML_DIR/results_phase_evolution/best_model.pth"
DEFAULT_OUTPUT_DIR="$ML_DIR/workflow_outputs"

# Defaults
SPARSE_FILE=""
BOUNDARY_FILE=""
GROUND_TRUTH=""
OUTPUT_DIR="$DEFAULT_OUTPUT_DIR"
SUPERRES_MODEL="${SUPERRES_MODEL:-$DEFAULT_SUPERRES_MODEL}"
PHASE_MODEL="${PHASE_MODEL:-$DEFAULT_PHASE_MODEL}"
IMAGE_SIZE=128
BASE_CHANNELS=64
NUM_TIMESTEPS=1000
BETA_SCHEDULE="linear"
USE_AUX="false"
SEQ_LEN=10
PHASE_HIDDEN=64
NO_FFT="false"
DEVICE="${DEVICE:-cuda}"
EVAL_STEPS=()
VIDEO_FORMAT="gif"
VIDEO_MAX_FRAMES=120

while [[ $# -gt 0 ]]; do
    case "$1" in
        --sparse-file)
            SPARSE_FILE="$(realpath "$2")"
            shift 2
            ;;
        --boundary-file)
            BOUNDARY_FILE="$(realpath "$2")"
            shift 2
            ;;
        --ground-truth)
            GROUND_TRUTH="$(realpath "$2")"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$(realpath -m "$2")"
            shift 2
            ;;
        --superres-model)
            SUPERRES_MODEL="$(realpath "$2")"
            shift 2
            ;;
        --phase-model)
            PHASE_MODEL="$(realpath "$2")"
            shift 2
            ;;
        --image-size)
            IMAGE_SIZE="$2"
            shift 2
            ;;
        --base-channels)
            BASE_CHANNELS="$2"
            shift 2
            ;;
        --num-timesteps)
            NUM_TIMESTEPS="$2"
            shift 2
            ;;
        --beta-schedule)
            BETA_SCHEDULE="$2"
            shift 2
            ;;
        --use-aux-conditioning)
            USE_AUX="true"
            shift 1
            ;;
        --seq-len)
            SEQ_LEN="$2"
            shift 2
            ;;
        --phase-hidden)
            PHASE_HIDDEN="$2"
            shift 2
            ;;
        --no-fft)
            NO_FFT="true"
            shift 1
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --eval-steps)
            IFS=',' read -r -a EVAL_STEPS <<< "$2"
            shift 2
            ;;
        --video-format)
            VIDEO_FORMAT="$2"
            shift 2
            ;;
        --video-max-frames)
            VIDEO_MAX_FRAMES="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

if [[ -z "$SPARSE_FILE" || -z "$BOUNDARY_FILE" ]]; then
    echo "Error: --sparse-file and --boundary-file are required." >&2
    usage
    exit 1
fi

if [[ ! -f "$SUPERRES_MODEL" ]]; then
    echo "Error: super-resolution model not found at $SUPERRES_MODEL" >&2
    exit 1
fi

if [[ ! -f "$PHASE_MODEL" ]]; then
    echo "Error: phase evolution model not found at $PHASE_MODEL" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

echo "=========================================="
echo "Full Workflow Submission"
echo "=========================================="
echo "Project root        : $PROJECT_ROOT"
echo "Sparse measurements : $SPARSE_FILE"
echo "Boundary sequence   : $BOUNDARY_FILE"
[[ -n "$GROUND_TRUTH" ]] && echo "Ground truth        : $GROUND_TRUTH"
echo "SuperRes checkpoint : $SUPERRES_MODEL"
echo "Phase model         : $PHASE_MODEL"
echo "Output directory    : $OUTPUT_DIR"
echo "Device              : $DEVICE"
echo "Sequence length     : $SEQ_LEN"
echo "=========================================="

CMD=(python3 "$SCRIPT_DIR/run_full_workflow.py"
    --sparse-measurements "$SPARSE_FILE"
    --boundary-path "$BOUNDARY_FILE"
    --output-dir "$OUTPUT_DIR"
    --superres-model "$SUPERRES_MODEL"
    --phase-model "$PHASE_MODEL"
    --image-size "$IMAGE_SIZE"
    --base-channels "$BASE_CHANNELS"
    --num-timesteps "$NUM_TIMESTEPS"
    --beta-schedule "$BETA_SCHEDULE"
    --seq-len "$SEQ_LEN"
    --phase-hidden "$PHASE_HIDDEN"
    --device "$DEVICE"
    --video-format "$VIDEO_FORMAT"
    --video-max-frames "$VIDEO_MAX_FRAMES"
)

if [[ "$USE_AUX" == "true" ]]; then
    CMD+=(--use-aux-conditioning)
fi

if [[ "$NO_FFT" == "true" ]]; then
    CMD+=(--no-fft)
fi

if [[ -n "$GROUND_TRUTH" ]]; then
    CMD+=(--ground-truth "$GROUND_TRUTH")
fi

if [[ ${#EVAL_STEPS[@]} -gt 0 ]]; then
    CMD+=(--eval-steps)
    for step in "${EVAL_STEPS[@]}"; do
        CMD+=("$step")
    done
fi

echo "Executing workflow..."
"${CMD[@]}"
STATUS=$?
if [[ $STATUS -ne 0 ]]; then
    echo "Workflow execution failed (exit code $STATUS)" >&2
    exit $STATUS
fi

echo "=========================================="
echo "Workflow finished successfully!"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="


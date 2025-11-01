#!/bin/bash
#SBATCH --job-name=GenCondDiff
#SBATCH --output=GenCondDiff_%j.out
#SBATCH --error=GenCondDiff_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=100-00:00:00
#SBATCH --mem=32G

set -e  # Exit on error

echo "=========================================="
echo "Generative Conditional Diffusion Training"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "=========================================="
echo ""

# Get absolute path of script directory (machine_learning/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$SCRIPT_DIR"

# If we're in SLURM and SUBMIT_DIR is different, try to use it
if [ -n "$SLURM_SUBMIT_DIR" ]; then
    SUBMIT_DIR="$SLURM_SUBMIT_DIR"
    # Check if submit dir contains the datasets (user submitted from machine_learning/)
    if [ -d "$SUBMIT_DIR/dataset_phase_images" ] && [ -d "$SUBMIT_DIR/dataset_boundary_conditions" ]; then
        ML_DIR="$SUBMIT_DIR"
    # Check if submit dir contains machine_learning/ (user submitted from project root)
    elif [ -d "$SUBMIT_DIR/machine_learning/dataset_phase_images" ] && [ -d "$SUBMIT_DIR/machine_learning/dataset_boundary_conditions" ]; then
        ML_DIR="$SUBMIT_DIR/machine_learning"
    fi
fi

echo "Debug info:"
echo "  Script directory: $SCRIPT_DIR"
echo "  Submit directory: $SLURM_SUBMIT_DIR"
echo "  Using ML directory: $ML_DIR"
echo "  Checking: $ML_DIR/dataset_phase_images"
if [ -d "$ML_DIR/dataset_phase_images" ]; then
    echo "  ✓ Phase directory found"
else
    echo "  ✗ Phase directory NOT found"
fi
if [ -d "$ML_DIR/dataset_boundary_conditions" ]; then
    echo "  ✓ Boundary directory found"
else
    echo "  ✗ Boundary directory NOT found"
fi
echo ""

# Global skip flag
SKIP_ALL="${SKIP_ALL:-false}"
echo "Global skip flag: $SKIP_ALL"
echo ""

# Default parameters (use absolute paths)
PHASE_DIR="${PHASE_DIR:-$ML_DIR/dataset_phase_images}"
BOUNDARY_DIR="${BOUNDARY_DIR:-$ML_DIR/dataset_boundary_conditions}"
SIM_NAMES="${SIM_NAMES:-sim_001 sim_002 sim_003 sim_004 sim_005}"
IMAGE_SIZE="${IMAGE_SIZE:-128}"
SEQ_LEN="${SEQ_LEN:-10}"
DEVICE="${DEVICE:-cuda}"

# Forward model parameters
FORWARD_OUTPUT_DIR="${FORWARD_OUTPUT_DIR:-results_forward}"
FORWARD_CHANNELS="${FORWARD_CHANNELS:-32}"
FORWARD_MODES="${FORWARD_MODES:-16}"
FORWARD_BATCH_SIZE="${FORWARD_BATCH_SIZE:-8}"
FORWARD_EPOCHS="${FORWARD_EPOCHS:-100}"
FORWARD_LR="${FORWARD_LR:-1e-3}"

# Diffusion prior parameters
DIFFUSION_OUTPUT_DIR="${DIFFUSION_OUTPUT_DIR:-results_diffusion_prior}"
DIFFUSION_CHANNELS="${DIFFUSION_CHANNELS:-64}"
DIFFUSION_TIMESTEPS="${DIFFUSION_TIMESTEPS:-1000}"
DIFFUSION_BETA_SCHEDULE="${DIFFUSION_BETA_SCHEDULE:-linear}"
DIFFUSION_BATCH_SIZE="${DIFFUSION_BATCH_SIZE:-8}"
DIFFUSION_EPOCHS="${DIFFUSION_EPOCHS:-100}"
DIFFUSION_LR="${DIFFUSION_LR:-1e-4}"

# Inference parameters
INFERENCE_OUTPUT_DIR="${INFERENCE_OUTPUT_DIR:-results_inference}"
INFERENCE_TEST_SIM="${INFERENCE_TEST_SIM:-sim_001}"
INFERENCE_TEST_TIMESTEP="${INFERENCE_TEST_TIMESTEP:-0}"
INFERENCE_GUIDANCE_SCALE="${INFERENCE_GUIDANCE_SCALE:-1.0}"
INFERENCE_NUM_STEPS="${INFERENCE_NUM_STEPS:-50}"
INFERENCE_POROSITY_WEIGHT="${INFERENCE_POROSITY_WEIGHT:-1.0}"
INFERENCE_SMOOTHNESS_WEIGHT="${INFERENCE_SMOOTHNESS_WEIGHT:-0.1}"
INFERENCE_SPARSE_WEIGHT="${INFERENCE_SPARSE_WEIGHT:-5.0}"
INFERENCE_NUM_SPARSE="${INFERENCE_NUM_SPARSE:-100}"
RUN_INFERENCE="${RUN_INFERENCE:-true}"
SKIP_INFERENCE="${SKIP_INFERENCE:-$SKIP_ALL}"

# Check if data directories exist
echo "Checking data directories..."
if [ ! -d "$PHASE_DIR" ]; then
    echo "ERROR: Phase directory not found: $PHASE_DIR"
    exit 1
fi
if [ ! -d "$BOUNDARY_DIR" ]; then
    echo "ERROR: Boundary directory not found: $BOUNDARY_DIR"
    exit 1
fi
echo "✓ Data directories found"
echo ""

# Change to gen_cond_diffpy directory for Python scripts
GEN_COND_DIFFPY_DIR="$ML_DIR/gen_cond_diffpy"
if [ ! -d "$GEN_COND_DIFFPY_DIR" ]; then
    echo "ERROR: gen_cond_diffpy directory not found: $GEN_COND_DIFFPY_DIR"
    exit 1
fi
cd "$GEN_COND_DIFFPY_DIR"
echo "Changed to: $GEN_COND_DIFFPY_DIR"
echo ""

# Step 1: Train Forward Surrogate
echo "=========================================="
echo "Step 1: Training Forward Surrogate Model"
echo "=========================================="
echo "Phase directory: $PHASE_DIR"
echo "Boundary directory: $BOUNDARY_DIR"
echo "Simulations: $SIM_NAMES"
echo "Output directory: $FORWARD_OUTPUT_DIR"
echo "Epochs: $FORWARD_EPOCHS"
echo "Batch size: $FORWARD_BATCH_SIZE"
echo "Learning rate: $FORWARD_LR"
SKIP_FORWARD="${SKIP_FORWARD:-$SKIP_ALL}"
echo "Skip training: $SKIP_FORWARD"
echo ""

SKIP_FLAG=""
if [ "$SKIP_FORWARD" = "true" ]; then
    SKIP_FLAG="--skip-train"
fi

python3 train_forward.py \
    --phase-dir "$PHASE_DIR" \
    --boundary-dir "$BOUNDARY_DIR" \
    --sim-names $SIM_NAMES \
    --output-dir "$FORWARD_OUTPUT_DIR" \
    --image-size "$IMAGE_SIZE" \
    --seq-len "$SEQ_LEN" \
    --channels "$FORWARD_CHANNELS" \
    --modes "$FORWARD_MODES" \
    --batch-size "$FORWARD_BATCH_SIZE" \
    --epochs "$FORWARD_EPOCHS" \
    --lr "$FORWARD_LR" \
    --save-every 10 \
    --device "$DEVICE" \
    $SKIP_FLAG

if [ $? -ne 0 ]; then
    echo "ERROR: Forward model training failed"
    exit 1
fi
echo ""

# Step 2: Train Diffusion Prior
echo "=========================================="
echo "Step 2: Training Diffusion Prior Model"
echo "=========================================="
echo "Phase directory: $PHASE_DIR"
echo "Boundary directory: $BOUNDARY_DIR"
echo "Simulations: $SIM_NAMES"
echo "Output directory: $DIFFUSION_OUTPUT_DIR"
echo "Epochs: $DIFFUSION_EPOCHS"
echo "Batch size: $DIFFUSION_BATCH_SIZE"
echo "Learning rate: $DIFFUSION_LR"
SKIP_DIFFUSION="${SKIP_DIFFUSION:-$SKIP_ALL}"
echo "Skip training: $SKIP_DIFFUSION"
echo ""

SKIP_FLAG=""
if [ "$SKIP_DIFFUSION" = "true" ]; then
    SKIP_FLAG="--skip-train"
fi

python3 train_prior.py \
    --phase-dir "$PHASE_DIR" \
    --boundary-dir "$BOUNDARY_DIR" \
    --sim-names $SIM_NAMES \
    --output-dir "$DIFFUSION_OUTPUT_DIR" \
    --image-size "$IMAGE_SIZE" \
    --base-channels "$DIFFUSION_CHANNELS" \
    --num-timesteps "$DIFFUSION_TIMESTEPS" \
    --beta-schedule "$DIFFUSION_BETA_SCHEDULE" \
    --batch-size "$DIFFUSION_BATCH_SIZE" \
    --epochs "$DIFFUSION_EPOCHS" \
    --lr "$DIFFUSION_LR" \
    --save-every 10 \
    --device "$DEVICE" \
    $SKIP_FLAG

if [ $? -ne 0 ]; then
    echo "ERROR: Diffusion prior training failed"
    exit 1
fi
echo ""

# Step 3: Run Inference (if enabled)
if [ "$RUN_INFERENCE" = "true" ]; then
    echo "=========================================="
    echo "Step 3: Running Posterior Inference"
    echo "=========================================="
    echo "Test simulation: $INFERENCE_TEST_SIM"
    echo "Test timestep: $INFERENCE_TEST_TIMESTEP"
    echo "Guidance scale: $INFERENCE_GUIDANCE_SCALE"
    echo "Porosity weight: $INFERENCE_POROSITY_WEIGHT"
    echo "Smoothness weight: $INFERENCE_SMOOTHNESS_WEIGHT"
    echo "Sparse weight: $INFERENCE_SPARSE_WEIGHT"
    echo "Num sparse measurements: $INFERENCE_NUM_SPARSE"
    echo "Inference steps: $INFERENCE_NUM_STEPS"
    echo "Output directory: $INFERENCE_OUTPUT_DIR"
    echo "Skip inference: $SKIP_INFERENCE"
    echo ""

    SKIP_FLAG=""
    if [ "$SKIP_INFERENCE" = "true" ]; then
        SKIP_FLAG="--skip-inference"
    fi

    python3 infer_posterior.py \
        --forward-model-path "$FORWARD_OUTPUT_DIR/forward_model_final.pth" \
        --diffusion-model-path "$DIFFUSION_OUTPUT_DIR/diffusion_prior_final.pth" \
        --phase-dir "$PHASE_DIR" \
        --boundary-dir "$BOUNDARY_DIR" \
        --output-dir "$INFERENCE_OUTPUT_DIR" \
        --image-size "$IMAGE_SIZE" \
        --seq-len "$SEQ_LEN" \
        --forward-channels "$FORWARD_CHANNELS" \
        --forward-modes "$FORWARD_MODES" \
        --diffusion-channels "$DIFFUSION_CHANNELS" \
        --num-timesteps "$DIFFUSION_TIMESTEPS" \
        --beta-schedule "$DIFFUSION_BETA_SCHEDULE" \
        --guidance-scale "$INFERENCE_GUIDANCE_SCALE" \
        --num-inference-steps "$INFERENCE_NUM_STEPS" \
        --porosity-weight "$INFERENCE_POROSITY_WEIGHT" \
        --smoothness-weight "$INFERENCE_SMOOTHNESS_WEIGHT" \
        --sparse-weight "$INFERENCE_SPARSE_WEIGHT" \
        --num-sparse-measurements "$INFERENCE_NUM_SPARSE" \
        --test-sim "$INFERENCE_TEST_SIM" \
        --test-timestep "$INFERENCE_TEST_TIMESTEP" \
        --device "$DEVICE" \
        $SKIP_FLAG

    if [ $? -ne 0 ]; then
        echo "ERROR: Posterior inference failed"
        exit 1
    fi
    echo ""
fi

# Summary
echo "=========================================="
echo "Pipeline Complete!"
echo "=========================================="
echo "Forward model: $FORWARD_OUTPUT_DIR/forward_model_final.pth"
echo "Diffusion prior: $DIFFUSION_OUTPUT_DIR/diffusion_prior_final.pth"
if [ "$RUN_INFERENCE" = "true" ]; then
    echo "Inference results: $INFERENCE_OUTPUT_DIR/"
    echo "  - inferred_phase_field.png (side-by-side comparison)"
    echo "  - parity_plot.png (with R² and RMSE)"
    echo "  - guidance_loss_curve.png"
    echo "  - inferred_phi.npy (raw data)"
fi
echo "=========================================="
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
# Clean up old results directories (both numbered and unnumbered)
rm -rf 1_gen_cond_diff/[0-9]_results_* 1_gen_cond_diff/results_* 2>/dev/null || true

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
TRAIN_SIMS_FILE_REL="${TRAIN_SIMS_FILE:-2_phase_time_evo/train_sims.txt}"
TEST_SIMS_FILE_REL="${TEST_SIMS_FILE:-2_phase_time_evo/test_sims.txt}"
TRAIN_SIMS_FILE_ABS="$ML_DIR/$TRAIN_SIMS_FILE_REL"
TEST_SIMS_FILE_ABS="$ML_DIR/$TEST_SIMS_FILE_REL"
IMAGE_SIZE="${IMAGE_SIZE:-128}"
SEQ_LEN="${SEQ_LEN:-10}"
DEVICE="${DEVICE:-cuda}"

# Forward model parameters
FORWARD_OUTPUT_DIR="${FORWARD_OUTPUT_DIR:-1_results_forward}"
FORWARD_CHANNELS="${FORWARD_CHANNELS:-32}"
FORWARD_MODES="${FORWARD_MODES:-16}"
FORWARD_BATCH_SIZE="${FORWARD_BATCH_SIZE:-8}"
FORWARD_EPOCHS="${FORWARD_EPOCHS:-100}"
FORWARD_LR="${FORWARD_LR:-1e-3}"

# Diffusion prior parameters (old approach)
DIFFUSION_OUTPUT_DIR="${DIFFUSION_OUTPUT_DIR:-2_results_diffusion_prior}"
DIFFUSION_CHANNELS="${DIFFUSION_CHANNELS:-64}"
DIFFUSION_TIMESTEPS="${DIFFUSION_TIMESTEPS:-1000}"
DIFFUSION_BETA_SCHEDULE="${DIFFUSION_BETA_SCHEDULE:-linear}"
DIFFUSION_BATCH_SIZE="${DIFFUSION_BATCH_SIZE:-8}"
DIFFUSION_EPOCHS="${DIFFUSION_EPOCHS:-100}"
DIFFUSION_LR="${DIFFUSION_LR:-1e-4}"

# Super-resolution diffusion parameters (new approach)
SUPERRES_OUTPUT_DIR="${SUPERRES_OUTPUT_DIR:-3_results_superres}"
SUPERRES_CHANNELS="${SUPERRES_CHANNELS:-64}"
SUPERRES_TIMESTEPS="${SUPERRES_TIMESTEPS:-1000}"
SUPERRES_BETA_SCHEDULE="${SUPERRES_BETA_SCHEDULE:-linear}"
SUPERRES_BATCH_SIZE="${SUPERRES_BATCH_SIZE:-8}"
SUPERRES_EPOCHS="${SUPERRES_EPOCHS:-100}"
SUPERRES_LR="${SUPERRES_LR:-1e-4}"
SUPERRES_NUM_SPARSE="${SUPERRES_NUM_SPARSE:-100}"
SUPERRES_SPARSE_METHOD="${SUPERRES_SPARSE_METHOD:-grid}"
SUPERRES_USE_AUX="${SUPERRES_USE_AUX:-true}"
RUN_SUPERRES="${RUN_SUPERRES:-true}"
SKIP_SUPERRES="${SKIP_SUPERRES:-$SKIP_ALL}"

# Inference parameters (super-resolution)
INFERENCE_OUTPUT_DIR="${INFERENCE_OUTPUT_DIR:-4_results_inference}"
INFERENCE_TEST_SIM="${INFERENCE_TEST_SIM:-sim_001}"
INFERENCE_TEST_TIMESTEP="${INFERENCE_TEST_TIMESTEP:-0}"
INFERENCE_NUM_SPARSE="${INFERENCE_NUM_SPARSE:-100}"
INFERENCE_SPARSE_METHOD="${INFERENCE_SPARSE_METHOD:-grid}"
RUN_INFERENCE="${RUN_INFERENCE:-true}"
SKIP_INFERENCE="${SKIP_INFERENCE:-$SKIP_ALL}"

# Load simulation lists from files (if SIM_NAMES not explicitly set)
if [ -z "$SIM_NAMES" ]; then
    if [ -f "$TRAIN_SIMS_FILE_ABS" ] && [ -f "$TEST_SIMS_FILE_ABS" ]; then
        TRAIN_SIMS=($(cat "$TRAIN_SIMS_FILE_ABS" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
        TEST_SIMS=($(cat "$TEST_SIMS_FILE_ABS" | grep -v '^#' | grep -v '^$' | tr '\n' ' '))
        ALL_SIMS=("${TRAIN_SIMS[@]}" "${TEST_SIMS[@]}")
        SIM_NAMES="${ALL_SIMS[*]}"
        echo "Loaded ${#TRAIN_SIMS[@]} train + ${#TEST_SIMS[@]} test = ${#ALL_SIMS[@]} total simulations"
    else
        echo "WARNING: Simulation list files not found: $TRAIN_SIMS_FILE_ABS or $TEST_SIMS_FILE_ABS"
        echo "Using default 5 simulations"
        SIM_NAMES="sim_001 sim_002 sim_003 sim_004 sim_005"
    fi
else
    echo "Using explicitly provided SIM_NAMES: $SIM_NAMES"
fi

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

# Change to 1_gen_cond_diff directory for Python scripts
GEN_COND_DIFF_DIR="$ML_DIR/1_gen_cond_diff"
if [ ! -d "$GEN_COND_DIFF_DIR" ]; then
    echo "ERROR: 1_gen_cond_diff directory not found: $GEN_COND_DIFF_DIR"
    exit 1
fi
cd "$GEN_COND_DIFF_DIR"
echo "Changed to: $GEN_COND_DIFF_DIR"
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

# Step 3: Train Super-Resolution Diffusion (if enabled)
if [ "$RUN_SUPERRES" = "true" ]; then
    echo "=========================================="
    echo "Step 3: Training Super-Resolution Diffusion"
    echo "=========================================="
    echo "Phase directory: $PHASE_DIR"
    echo "Boundary directory: $BOUNDARY_DIR"
    echo "Simulations: $SIM_NAMES"
    echo "Output directory: $SUPERRES_OUTPUT_DIR"
    echo "Epochs: $SUPERRES_EPOCHS"
    echo "Batch size: $SUPERRES_BATCH_SIZE"
    echo "Learning rate: $SUPERRES_LR"
    echo "Num sparse: $SUPERRES_NUM_SPARSE"
    echo "Sparse method: $SUPERRES_SPARSE_METHOD"
    echo "Use aux conditioning: $SUPERRES_USE_AUX"
    echo "Skip training: $SKIP_SUPERRES"
    echo ""

    SKIP_FLAG=""
    if [ "$SKIP_SUPERRES" = "true" ]; then
        SKIP_FLAG="--skip-train"
    fi
    
    AUX_FLAG=""
    if [ "$SUPERRES_USE_AUX" = "true" ]; then
        AUX_FLAG="--use-aux-conditioning"
    fi
    
    python3 train_superres.py \
        --phase-dir "$PHASE_DIR" \
        --boundary-dir "$BOUNDARY_DIR" \
        --sim-names $SIM_NAMES \
        --output-dir "$SUPERRES_OUTPUT_DIR" \
        --image-size "$IMAGE_SIZE" \
        --base-channels "$SUPERRES_CHANNELS" \
        --num-timesteps "$SUPERRES_TIMESTEPS" \
        --beta-schedule "$SUPERRES_BETA_SCHEDULE" \
        --batch-size "$SUPERRES_BATCH_SIZE" \
        --epochs "$SUPERRES_EPOCHS" \
        --lr "$SUPERRES_LR" \
        --save-every 10 \
        --num-sparse "$SUPERRES_NUM_SPARSE" \
        --sparse-method "$SUPERRES_SPARSE_METHOD" \
        --device "$DEVICE" \
        $SKIP_FLAG \
        $AUX_FLAG

    if [ $? -ne 0 ]; then
        echo "ERROR: Super-resolution training failed"
        exit 1
    fi
    echo ""
fi

# Step 4: Run Super-Resolution Inference (if enabled)
if [ "$RUN_INFERENCE" = "true" ]; then
    echo "=========================================="
    echo "Step 4: Running Super-Resolution Inference"
    echo "=========================================="
    echo "Test simulation: $INFERENCE_TEST_SIM"
    echo "Test timestep: $INFERENCE_TEST_TIMESTEP"
    echo "Num sparse measurements: $INFERENCE_NUM_SPARSE"
    echo "Sparse method: $INFERENCE_SPARSE_METHOD"
    echo "Output directory: $INFERENCE_OUTPUT_DIR"
    echo "Skip inference: $SKIP_INFERENCE"
    echo ""

    SKIP_FLAG=""
    if [ "$SKIP_INFERENCE" = "true" ]; then
        SKIP_FLAG="--skip-inference"
    fi
    
    AUX_FLAG=""
    if [ "$SUPERRES_USE_AUX" = "true" ]; then
        AUX_FLAG="--use-aux-conditioning"
    fi

    python3 infer_posterior.py \
        --superres-model-path "$SUPERRES_OUTPUT_DIR/superres_model_final.pth" \
        --phase-dir "$PHASE_DIR" \
        --boundary-dir "$BOUNDARY_DIR" \
        --output-dir "$INFERENCE_OUTPUT_DIR" \
        --image-size "$IMAGE_SIZE" \
        --base-channels "$SUPERRES_CHANNELS" \
        --num-timesteps "$SUPERRES_TIMESTEPS" \
        --beta-schedule "$SUPERRES_BETA_SCHEDULE" \
        --num-sparse-measurements "$INFERENCE_NUM_SPARSE" \
        --sparse-method "$INFERENCE_SPARSE_METHOD" \
        --test-sim "$INFERENCE_TEST_SIM" \
        --test-timestep "$INFERENCE_TEST_TIMESTEP" \
        --device "$DEVICE" \
        $SKIP_FLAG \
        $AUX_FLAG

    if [ $? -ne 0 ]; then
        echo "ERROR: Super-resolution inference failed"
        exit 1
    fi
    echo ""
fi

# Summary
echo "=========================================="
echo "Pipeline Complete!"
echo "=========================================="
if [ "$RUN_SUPERRES" = "true" ]; then
    echo "Super-resolution model: $SUPERRES_OUTPUT_DIR/superres_model_final.pth"
fi
if [ "$RUN_INFERENCE" = "true" ]; then
    echo "Inference results: $INFERENCE_OUTPUT_DIR/"
    echo "  - inferred_phase_field.png (side-by-side comparison)"
    echo "  - parity_plot.png (with R² and RMSE)"
    echo "  - sparse_measurements.png (sparse measurement visualization)"
    echo "  - fft_filtered_comparison.png (FFT filtered comparison)"
    echo "  - inferred_phi.npy (raw data)"
fi
echo "=========================================="
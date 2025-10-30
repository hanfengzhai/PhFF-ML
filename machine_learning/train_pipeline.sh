#!/bin/bash
#SBATCH --job-name=DispEvol
#SBATCH --output=DispEvol_%j.out
#SBATCH --error=DispEvol_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=100-00:00:00
set -e

# ============================================================================
# Configuration
# ============================================================================
# Displacement field evolution training
DATASET_ROOT="../examples/dataset_geomaterial_crops"  # Dataset with VTU files
DISP_IMAGE_DIR="dataset_displacement_images"
OUTPUT_DIR="results_displacement"

# Preprocessing params
IMG_SIZE="128 128"
SIMS="sim_001 sim_002 sim_003 sim_004 sim_005"  # Manually selected simulations

# Training params
EPOCHS=100
HIST_LEN=5
LR=0.001
WEIGHT_DECAY=1e-5
CLIP_GRAD=1.0
TEST_RATIO=0.3

# ============================================================================
# Parse arguments
# ============================================================================
MODE="full"
if [ $# -gt 0 ]; then
    case $1 in
        --preprocess-only) MODE="preprocess" ;;
        --train-only) MODE="train" ;;
        --full) MODE="full" ;;
        --help)
            echo "Usage: $0 [--preprocess-only|--train-only|--full]"
            echo ""
            echo "Options:"
            echo "  --preprocess-only  Only run VTU preprocessing"
            echo "  --train-only       Only run training (skip preprocessing)"
            echo "  --full             Run full pipeline (default)"
            echo "  --help             Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
fi

# ============================================================================
# Validation
# ============================================================================
echo "========================================================================"
echo "Validating dataset..."
echo "========================================================================"

if [ ! -d "$DATASET_ROOT" ]; then
    echo "❌ ERROR: Dataset directory not found: $DATASET_ROOT"
    echo ""
    echo "Solution: Generate dataset with:"
    echo "  cd ../examples"
    echo "  ./generate_dataset.sh --num-sims 5"
    echo ""
    exit 1
fi

VTU_CHECK=$(find $DATASET_ROOT -name "phi*.vtu" 2>/dev/null | head -1)
if [ -z "$VTU_CHECK" ]; then
    echo "❌ ERROR: No VTU files found in $DATASET_ROOT"
    echo ""
    echo "Solution: Generate dataset with:"
    echo "  cd ../examples"
    echo "  ./generate_dataset.sh --num-sims 5"
    echo ""
    exit 1
fi

echo "✓ Dataset found: $DATASET_ROOT"
echo "✓ VTU files detected"
echo "✓ Training on: $SIMS"
echo ""

# ============================================================================
# Step 1: Preprocess VTU to Displacement Images
# ============================================================================
if [ "$MODE" = "full" ] || [ "$MODE" = "preprocess" ]; then
    echo "========================================================================"
    echo "STEP 1: Preprocessing VTU to Displacement Images"
    echo "========================================================================"
    
    # Check if processed images already exist
    SKIP_PREPROCESS=false
    if [ "$MODE" = "full" ] && [ -d "$DISP_IMAGE_DIR" ]; then
        # Check if any of the target simulations have processed data
        NPY_COUNT=0
        for sim in $SIMS; do
            if [ -d "$DISP_IMAGE_DIR/$sim" ]; then
                NPY_FILES=$(find "$DISP_IMAGE_DIR/$sim" -name "*.npy" 2>/dev/null | wc -l)
                NPY_COUNT=$((NPY_COUNT + NPY_FILES))
            fi
        done
        
        if [ $NPY_COUNT -gt 0 ]; then
            echo "✓ Found existing processed images ($NPY_COUNT files)"
            echo "  Directory: $DISP_IMAGE_DIR/"
            echo "  Skipping preprocessing..."
            echo ""
            SKIP_PREPROCESS=true
        fi
    fi
    
    if [ "$SKIP_PREPROCESS" = false ]; then
        echo "Dataset: $DATASET_ROOT"
        echo "Output: $DISP_IMAGE_DIR"
        echo "Image size: $IMG_SIZE"
        echo "Simulations: $SIMS"
        echo ""
        
        CMD="python3 preprocess_vtu_to_displacement_images.py \
            --dataset-root $DATASET_ROOT \
            --output-dir $DISP_IMAGE_DIR \
            --img-size $IMG_SIZE \
            --sims $SIMS"
        
        echo "Running: $CMD"
        echo ""
        eval $CMD
        PREPROCESS_EXIT=$?
        
        if [ $PREPROCESS_EXIT -ne 0 ]; then
            echo ""
            echo "❌ Preprocessing FAILED with exit code $PREPROCESS_EXIT"
            echo "   Please fix the errors above before training."
            exit $PREPROCESS_EXIT
        fi
        
        echo ""
        echo "✓ Preprocessing complete"
        echo "  Output: $DISP_IMAGE_DIR/"
        echo ""
    fi
    
    if [ "$MODE" = "preprocess" ]; then
        echo "Preprocessing-only mode complete."
        exit 0
    fi
fi

# ============================================================================
# Step 2: Train Displacement Evolution Model
# ============================================================================
if [ "$MODE" = "full" ] || [ "$MODE" = "train" ]; then
    echo "========================================================================"
    echo "STEP 2: Training Displacement Evolution Model"
    echo "========================================================================"
    echo "Dataset: $DISP_IMAGE_DIR"
    echo "Training on: $SIMS"
    echo "Epochs: $EPOCHS"
    echo "History length: $HIST_LEN"
    echo "Output: $OUTPUT_DIR"
    echo ""
    
    CMD="python3 train_displacement_evolution.py \
        --dataset-root $DISP_IMAGE_DIR \
        --sims $SIMS \
        --epochs $EPOCHS \
        --hist-len $HIST_LEN \
        --lr $LR \
        --weight-decay $WEIGHT_DECAY \
        --clip-grad $CLIP_GRAD \
        --test-ratio $TEST_RATIO \
        --img-size $IMG_SIZE \
        --output-dir $OUTPUT_DIR"
    
    echo "Running: $CMD"
    echo ""
    eval $CMD
    
    echo ""
    echo "✓ Training complete"
    echo "  Best model: $OUTPUT_DIR/ckpt_best.pth"
    echo "  Loss curve: $OUTPUT_DIR/loss_curve.png"
    echo ""
fi

# ============================================================================
# Summary
# ============================================================================
echo "========================================================================"
echo "Pipeline Complete!"
echo "========================================================================"
echo ""
echo "Results:"
if [ "$MODE" = "full" ] || [ "$MODE" = "preprocess" ]; then
    echo "  Displacement images: $DISP_IMAGE_DIR/"
fi
if [ "$MODE" = "full" ] || [ "$MODE" = "train" ]; then
    echo "  Trained model: $OUTPUT_DIR/ckpt_best.pth"
    echo "  Visualizations: $OUTPUT_DIR/loss_curve.png, parity_plot.png, contour_comparison.png"
fi
echo ""
echo "Next steps:"
echo "  1. Visualize results: ls $OUTPUT_DIR/"
echo "  2. Check parity plot: display $OUTPUT_DIR/parity_plot.png"
echo "  3. Check contour comparison: display $OUTPUT_DIR/contour_comparison.png"
echo ""
echo "Note: To force reprocessing, delete $DISP_IMAGE_DIR/ or use --preprocess-only"
echo ""
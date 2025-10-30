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

# ============================================================================
# PHASE FIELD EVOLUTION TRAINING - COMPLETE PIPELINE
# ============================================================================
# 
# WHAT THIS DOES:
#   Trains CNN-GRU model: phi(t) + boundary_conditions → phi(t+1)
#   Auto-skips preprocessing if data already exists
#
# USAGE:
#   sbatch train_phase_evolution.sh              # Submit to SLURM (GPU)
#   ./train_phase_evolution.sh                   # Run interactively
#   ./train_phase_evolution.sh --skip-train      # Evaluate pretrained model only
#
# FEATURES:
#   - FFT preprocessing for spectral learning
#   - Boundary condition encoding (learned Green's function)
#   - Autoregressive prediction (step-by-step)
#   - Sequence length: 10 (literature-based)
#
# OUTPUT:
#   results_phase_evolution/
#   ├── best_model.pth              # Trained model
#   ├── loss_curve.png              # Training progress
#   ├── sequence_comparison.png     # Visual predictions
#   └── parity_plot.png            # R² score (target: >0.95)
#
# TIME: ~3 hours (5 sims, GPU) | ~30 hours (CPU)
#
# ============================================================================

set -e  # Exit on error

# ============================================================================
# CONFIGURATION - EDIT THESE AS NEEDED
# ============================================================================

# Dataset paths
DATASET_ROOT="../examples/dataset_geomaterial_crops"  # VTU files location
PHASE_DIR="dataset_phase_images"                      # Output: phase images
BOUNDARY_DIR="dataset_boundary_conditions"            # Output: boundary data
OUTPUT_DIR="results_phase_evolution"                  # Training results

# Preprocessing
IMG_SIZE=128                                          # Image resolution
SIMS="sim_001 sim_002 sim_003 sim_004 sim_005"      # Which simulations to use

# Training hyperparameters
SEQ_LEN=10          # Sequence length (5-15 recommended, 10=balanced)
EPOCHS=500          # Training epochs (increase if loss still decreasing)
BATCH_SIZE=8        # Batch size (reduce to 4 if GPU memory issues)
USE_FFT=true        # Enable FFT preprocessing (recommended: keep true)

# Device (auto-detect GPU, fallback to CPU)
DEVICE="cuda"

# ============================================================================
# PARSE COMMAND LINE ARGUMENTS
# ============================================================================
SKIP_TRAIN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-train)
            SKIP_TRAIN=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--skip-train]"
            exit 1
            ;;
    esac
done

# ============================================================================
# SCRIPT START - NO NEED TO EDIT BELOW THIS LINE
# ============================================================================

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║        PHASE FIELD EVOLUTION TRAINING - COMPLETE PIPELINE      ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "Configuration:"
echo "  Dataset:        $DATASET_ROOT"
echo "  Simulations:    $SIMS"
echo "  Sequence len:   $SEQ_LEN"
echo "  Epochs:         $EPOCHS"
echo "  Batch size:     $BATCH_SIZE"
echo "  FFT preproc:    $USE_FFT"
echo "  Image size:     ${IMG_SIZE}x${IMG_SIZE}"
echo "  Device:         $DEVICE"
echo "════════════════════════════════════════════════════════════════"

# ============================================================================
# STEP 0: Verify dataset exists
# ============================================================================
echo ""
echo "[0/2] Checking dataset..."

if [ ! -d "$DATASET_ROOT" ]; then
    echo "❌ ERROR: Dataset not found: $DATASET_ROOT"
    echo ""
    echo "   Please generate data first:"
    echo "   cd ../examples && ./generate_dataset.sh --num-sims 5"
    exit 1
fi

VTU_COUNT=$(find "$DATASET_ROOT" -name "phi*.vtu" 2>/dev/null | wc -l)
if [ $VTU_COUNT -eq 0 ]; then
    echo "❌ ERROR: No VTU files found in $DATASET_ROOT"
    echo ""
    echo "   Please generate data first:"
    echo "   cd ../examples && ./generate_dataset.sh --num-sims 5"
    exit 1
fi

echo "✓ Found $VTU_COUNT VTU files"

# ============================================================================
# STEP 1: Preprocessing (auto-skip if already done)
# ============================================================================
echo ""
echo "[1/2] Preprocessing VTU → Phase Images + Boundary Conditions"
echo "────────────────────────────────────────────────────────────────"

SKIP_PREPROCESS=false

# Check if preprocessing already done
if [ -d "$PHASE_DIR" ] && [ -d "$BOUNDARY_DIR" ]; then
    PHASE_COUNT=$(find "$PHASE_DIR" -name "*.npy" 2>/dev/null | wc -l)
    BOUNDARY_COUNT=$(find "$BOUNDARY_DIR" -name "*.npy" 2>/dev/null | wc -l)
    
    if [ $PHASE_COUNT -gt 0 ] && [ $BOUNDARY_COUNT -gt 0 ]; then
        echo "✓ Found existing preprocessed data:"
        echo "    Phase images:        $PHASE_COUNT files"
        echo "    Boundary conditions: $BOUNDARY_COUNT files"
        echo "    → Skipping preprocessing..."
        SKIP_PREPROCESS=true
    fi
fi

if [ "$SKIP_PREPROCESS" = false ]; then
    echo "⚙ Converting VTU files to phase images and boundary conditions..."
    
    python3 preprocess_vtu_to_phase_images.py \
        --dataset-root "$DATASET_ROOT" \
        --output-phase-dir "$PHASE_DIR" \
        --output-boundary-dir "$BOUNDARY_DIR" \
        --image-size $IMG_SIZE \
        --sims $SIMS
    
    if [ $? -ne 0 ]; then
        echo "❌ ERROR: Preprocessing failed!"
        exit 1
    fi
    
    PHASE_COUNT=$(find "$PHASE_DIR" -name "*.npy" 2>/dev/null | wc -l)
    BOUNDARY_COUNT=$(find "$BOUNDARY_DIR" -name "*.npy" 2>/dev/null | wc -l)
    
    echo "✓ Preprocessing complete!"
    echo "    Phase images:        $PHASE_COUNT files"
    echo "    Boundary conditions: $BOUNDARY_COUNT files"
fi

# Verify preprocessed data
if [ ! -d "$PHASE_DIR" ] || [ ! -d "$BOUNDARY_DIR" ]; then
    echo "❌ ERROR: Preprocessed data not found!"
    exit 1
fi

PHASE_COUNT=$(find "$PHASE_DIR" -name "*.npy" 2>/dev/null | wc -l)
BOUNDARY_COUNT=$(find "$BOUNDARY_DIR" -name "*.npy" 2>/dev/null | wc -l)

if [ $PHASE_COUNT -eq 0 ] || [ $BOUNDARY_COUNT -eq 0 ]; then
    echo "❌ ERROR: No preprocessed data found!"
    echo "    Phase: $PHASE_COUNT, Boundary: $BOUNDARY_COUNT"
    exit 1
fi

# ============================================================================
# STEP 2: Training
# ============================================================================
echo ""
echo "[2/2] Training Phase Field Evolution Model"
echo "────────────────────────────────────────────────────────────────"
echo "⚙ Training CNN-GRU model with FFT preprocessing..."
echo ""

# Build flags
FFT_FLAG=""
if [ "$USE_FFT" = false ]; then
    FFT_FLAG="--no-fft"
fi

SKIP_TRAIN_FLAG=""
if [ "$SKIP_TRAIN" = true ]; then
    SKIP_TRAIN_FLAG="--skip-train"
fi

# Run training (or evaluation if --skip-train)
python3 train_phase_field_evolution.py \
    --phase-dir "$PHASE_DIR" \
    --boundary-dir "$BOUNDARY_DIR" \
    --sims $SIMS \
    --seq-len $SEQ_LEN \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --output-dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    $FFT_FLAG \
    $SKIP_TRAIN_FLAG

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ ERROR: Training failed!"
    exit 1
fi

# ============================================================================
# SUCCESS SUMMARY
# ============================================================================
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "✓ TRAINING COMPLETE!"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "📊 Results saved to: $OUTPUT_DIR/"
echo ""
echo "   Files generated:"
echo "   ├── best_model.pth              Trained model checkpoint"
echo "   ├── loss_curve.png              Training progress (log scale)"
echo "   ├── sequence_comparison.png     Visual predictions (GT vs Pred)"
echo "   └── parity_plot.png            R² score (target: >0.95)"
echo ""
echo "📈 Check your results:"
echo "   display $OUTPUT_DIR/loss_curve.png"
echo "   display $OUTPUT_DIR/sequence_comparison.png"
echo "   display $OUTPUT_DIR/parity_plot.png"
echo ""
echo "🎯 Model performance:"
echo "   - R² > 0.95  → Excellent! 🎉"
echo "   - R² 0.90-0.95  → Good, consider tuning"
echo "   - R² < 0.90  → Needs improvement (see troubleshooting below)"
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "💡 TROUBLESHOOTING"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "If R² is low (< 0.90):"
echo "  1. Train longer:     Set EPOCHS=200 or 300 in this script"
echo "  2. More context:     Set SEQ_LEN=15 (more temporal context)"
echo "  3. More data:        Generate more simulations (10+ recommended)"
echo "  4. Check loss curve: Should decrease smoothly (not plateau)"
echo ""
echo "If GPU memory issues (OOM):"
echo "  1. Reduce batch:     Set BATCH_SIZE=4 (or 2) in this script"
echo "  2. Shorter sequence: Set SEQ_LEN=5"
echo "  3. Smaller images:   Set IMG_SIZE=64"
echo "  4. Use CPU:          Set DEVICE='cpu' (much slower)"
echo ""
echo "If training too slow:"
echo "  1. Check GPU:        nvidia-smi (should see process)"
echo "  2. Reduce data:      Use fewer SIMS (but hurts accuracy)"
echo "  3. Fewer epochs:     Set EPOCHS=50 for quick test"
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "📚 UNDERSTANDING THE MODEL"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "Input:  φ(t) [phase field] + Boundary Displacements [u_x, u_y on 4 edges]"
echo "Output: φ(t+1) [next phase field]"
echo ""
echo "Autoregressive prediction:"
echo "  t=0: φ₀ + BC₀ → φ₁ (predicted)"
echo "  t=1: φ₁ + BC₁ → φ₂ (predicted)"
echo "  t=2: φ₂ + BC₂ → φ₃ (predicted)"
echo "  ..."
echo ""
echo "Key features:"
echo "  - FFT preprocessing: Learns spectral features of phase field PDEs"
echo "  - Boundary encoder:  Learns Green's function-like response"
echo "  - Sequence len=10:   Based on literature (Xingjian 2015, Pathak 2018)"
echo "  - CNN-GRU:           Spatiotemporal learning with temporal memory"
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "🎓 NEXT STEPS"
echo "════════════════════════════════════════════════════════════════"
echo ""
echo "1. Check R² score in parity_plot.png (target: >0.95)"
echo "2. Visually inspect sequence_comparison.png (predictions should match GT)"
echo "3. Monitor loss_curve.png (should decrease smoothly, no huge train/test gap)"
echo ""
echo "If results are good:"
echo "  ✓ Model is ready for inference!"
echo "  ✓ Load model: torch.load('$OUTPUT_DIR/best_model.pth')"
echo "  ✓ Use for predictions with new boundary conditions"
echo ""
echo "If results need improvement:"
echo "  → Adjust hyperparameters (see CONFIGURATION section at top of script)"
echo "  → Generate more training data (more simulations)"
echo "  → Train longer (more epochs)"
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "Done! 🚀"
echo "════════════════════════════════════════════════════════════════"


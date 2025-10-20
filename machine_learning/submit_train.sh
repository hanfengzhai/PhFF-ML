#!/bin/bash
#SBATCH --job-name=TrainPhaseField
#SBATCH --output=TrainPhaseField_%j.out
#SBATCH --error=TrainPhaseField_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=4
#SBATCH --time=100-00:00:00

EPOCHS=1000
TEST_RATIO=0.3
HIST_LEN=5
OUTPUT_DIR="results"

echo "===== TRAINING PHASE ====="
python3 train_phase_evolution.py \
    --epochs $EPOCHS \
    --test-ratio $TEST_RATIO \
    --hist-len $HIST_LEN \
    --output-dir $OUTPUT_DIR

echo ""
echo "===== EVALUATION PHASE ====="
python3 evaluate_model.py \
    --checkpoint $OUTPUT_DIR/ckpt_best_test.pth \
    --test-ratio $TEST_RATIO \
    --hist-len $HIST_LEN \
    --mode sampled \
    --samples-per-set 10

echo ""
echo "===== COMPLETE ====="
echo "Checkpoints: $OUTPUT_DIR/ckpt_best_test.pth, $OUTPUT_DIR/ckpt_last.pth"
echo "Training plots: $OUTPUT_DIR/loss_curve.png, $OUTPUT_DIR/parity.png"
echo "Evaluation plots: evaluation_results/train/, evaluation_results/test/"
#!/bin/bash
#SBATCH --job-name=TrainCrackGRU
#SBATCH --output=bash_logs/TrainCrackGRU_%j.out
#SBATCH --error=bash_logs/TrainCrackGRU_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00
# Train CNN2D-ConvGRU phase dynamics model on random-crack simulations.
# Submit from machine_learning/ (sbatch submit/train_model.sh).
# Data root: ../examples/ResultsDir_random_cracks
# Training data: completed config_001 ... config_050.
# Testing data: completed config_051 ... config_055.
# For target step k, input previous 10 steps of blurred displacement + shifted phase
# plus the blurred displacement at step k; target is shifted phase at step k.

set -e

# Always run from the machine_learning/ directory (parent of submit/), so that
# all relative paths below behave the same whether launched via sbatch or directly.
ML_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ML_DIR" || exit 1
mkdir -p bash_logs

DATA_ROOT="../examples/ResultsDir_random_cracks"
OUTPUT_DIR="./results_phase_convgru"

echo "===================================================================="
echo "TRAIN CNN2D-CONVGRU PHASE DYNAMICS MODEL"
echo "===================================================================="
echo "Data root   : $DATA_ROOT"
echo "Output dir  : $OUTPUT_DIR"
echo "Train       : config_001 ... config_050"
echo "Test        : config_051 ... config_055"
echo "Input       : previous 10 [blurred ux, blurred uy, shifted phi] + current blurred displacement"
echo "Target      : shifted phase field phi_k in [1, 2]"
echo "Outputs     : loss_plot.png, parity_plot.png, train_losses.json, train_config.json, models/best_phase_convgru.pth"
echo "===================================================================="

python3 ml/train_phase_convgru.py \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --train_first_config 1 \
    --train_last_config 50 \
    --test_first_config 51 \
    --test_last_config 55 \
    --seq_len 10 \
    --sensor_n 32 \
    --hidden_channels 32 \
    --n_epochs 100 \
    --batch_size 2 \
    --learning_rate 1e-3 \
    --cache_size 64 \
    --device cuda


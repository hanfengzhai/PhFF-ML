#!/bin/bash
#SBATCH --job-name=TrainPhaseDispGRU
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=100-00:00:00
# Train triple-ConvGRU model on random-crack simulations.
# Can be submitted from repo root or machine_learning/ with:
#   sbatch machine_learning/submit/train_model.sh
mkdir -p bash_logs
set -euo pipefail

# Under sbatch, BASH_SOURCE can point to a spool copy. Prefer submit dir.
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -n "${ML_DIR:-}" ]]; then
  ML_DIR="$ML_DIR"
elif [[ -d "$SUBMIT_DIR/machine_learning/ml" ]]; then
  ML_DIR="$SUBMIT_DIR/machine_learning"
elif [[ -d "$SUBMIT_DIR/ml" ]]; then
  ML_DIR="$SUBMIT_DIR"
else
  ML_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$ML_DIR" || exit 1
mkdir -p "bash_logs"

DATA_ROOT="${DATA_ROOT:-$ML_DIR/../examples/ResultsDir_random_cracks}"
OUTPUT_DIR="${OUTPUT_DIR:-$ML_DIR/results_convgru}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: DATA_ROOT does not exist: $DATA_ROOT"
  exit 1
fi

echo "===================================================================="
echo "TRAIN TRIPLE CONVGRU: PHI + U_X + U_Y"
echo "===================================================================="
echo "Working dir : $ML_DIR"
echo "Data root   : $DATA_ROOT"
echo "Output dir  : $OUTPUT_DIR"
echo "Train       : config_001 ... config_050"
echo "Test        : config_051 ... config_055"
echo "Input       : phi net sees [|u|_sparse, phi']; ux/uy nets see [u_x, u_y, phi] history"
echo "              + current sparse [u_x, u_y] at step k"
echo "Target      : phi'_k + per-step max(|u|)-normalized u_x/u_y"
echo "Models      : three independent CNN2D-ConvGRU networks (phi, ux, uy)"
echo "Outputs     : loss_plot.png, parity_plot_*.png, field_comparison_*.png,"
echo "              train_losses.json, train_config.json, norm_cache.json,"
echo "              norm_cache_per_step.npz,"
echo "              models/best_convgru.pth"
echo "===================================================================="

"$PYTHON_BIN" ml/train_convgru.py \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --train_first_config 1 \
    --train_last_config 50 \
    --test_first_config 51 \
    --test_last_config 55 \
    --seq_len 10 \
    --sensor_n 32 \
    --hidden_channels 32 \
    --mask_threshold 1.5 \
    --mask_type sigmoid \
    --mask_softness 0.05 \
    --interface_band 0.05 \
    --interface_weight 3.0 \
    --fracture_zero_weight 0.1 \
    --schedule_mode phi_then_disp \
    --phi_stage_epochs 30 \
    --disp_stage_epochs 60 \
    --finetune_epochs 10 \
    --fno_width 48 \
    --fno_modes_x 16 \
    --fno_modes_y 16 \
    --n_epochs 100 \
    --batch_size 2 \
    --learning_rate 1e-3 \
    --num_workers 4 \
    --cache_size 64 \
    --device cuda

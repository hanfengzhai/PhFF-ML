#!/bin/bash
#SBATCH --job-name=TrainPhaseDispGRU
#SBATCH --output=bash_logs/marlowe/TrainPhaseDispGRU_%j.out
#SBATCH --error=bash_logs/marlowe/TrainPhaseDispGRU_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
# Optional Marlowe settings (uncomment and set as needed):
##SBATCH --partition=<marlowe_gpu_partition>
##SBATCH --account=<your_marlowe_allocation>

set -e

# Resolve to machine_learning/ regardless of submit location.
ML_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ML_DIR" || exit 1
mkdir -p bash_logs/marlowe

DATA_ROOT="${DATA_ROOT:-../examples/ResultsDir_random_cracks}"
OUTPUT_DIR="${OUTPUT_DIR:-./results_convgru}"
DEVICE="${DEVICE:-cuda}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "===================================================================="
echo "MARLOWE TRAIN: CNN2D-CONVGRU JOINT PHASE + DISPLACEMENT"
echo "===================================================================="
echo "Working dir : $ML_DIR"
echo "Data root   : $DATA_ROOT"
echo "Output dir  : $OUTPUT_DIR"
echo "Device      : $DEVICE"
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
    --n_epochs 100 \
    --batch_size 2 \
    --learning_rate 1e-3 \
    --phase_weight 1.0 \
    --disp_weight 1e-4 \
    --cache_size 64 \
    --device "$DEVICE"

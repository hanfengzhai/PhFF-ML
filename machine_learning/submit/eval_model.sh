#!/bin/bash
#SBATCH --job-name=EvalPhaseDispGRU
#SBATCH --output=bash_logs/EvalPhaseDispGRU_%j.out
#SBATCH --error=bash_logs/EvalPhaseDispGRU_%j.err
#SBATCH --nodes=1
#SBATCH --partition=gpu-ampere
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
# Regenerate ConvGRU evaluation visualizations from saved artifacts.
# Submit from machine_learning/ with:
#   sbatch submit/eval_model.sh

set -e

ML_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ML_DIR" || exit 1
mkdir -p bash_logs

OUTPUT_DIR="${OUTPUT_DIR:-./results_convgru}"
EVAL_CONFIG_ID="${EVAL_CONFIG_ID:-51}"
DEVICE="${DEVICE:-cuda}"

echo "===================================================================="
echo "EVALUATE CNN2D-CONVGRU (PLOT-ONLY)"
echo "===================================================================="
echo "Output dir   : $OUTPUT_DIR"
echo "Eval config  : $EVAL_CONFIG_ID"
echo "Device       : $DEVICE"
echo "Regenerates  : loss_plot.png, parity_plot_*.png, field_comparison_*.png"
echo "===================================================================="

python3 ml/train_convgru.py --plot_only --output_dir "$OUTPUT_DIR" --eval_config_id "$EVAL_CONFIG_ID" --device "$DEVICE"

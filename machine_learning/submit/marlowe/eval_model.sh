#!/bin/bash
#SBATCH --job-name=EvalPhaseDispGRU
#SBATCH --output=bash_logs/marlowe/EvalPhaseDispGRU_%j.out
#SBATCH --error=bash_logs/marlowe/EvalPhaseDispGRU_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Optional Marlowe settings (uncomment and set as needed):
##SBATCH --partition=<marlowe_gpu_partition>
##SBATCH --account=<your_marlowe_allocation>

set -e

# Resolve to machine_learning/ regardless of submit location.
ML_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ML_DIR" || exit 1
mkdir -p bash_logs/marlowe

OUTPUT_DIR="${OUTPUT_DIR:-./results_convgru}"
EVAL_CONFIG_ID="${EVAL_CONFIG_ID:-51}"
DEVICE="${DEVICE:-cuda}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "===================================================================="
echo "MARLOWE EVAL: REGENERATE CONVGRU VISUALIZATIONS"
echo "===================================================================="
echo "Working dir : $ML_DIR"
echo "Output dir  : $OUTPUT_DIR"
echo "Eval config : $EVAL_CONFIG_ID"
echo "Device      : $DEVICE"
echo "===================================================================="

"$PYTHON_BIN" ml/train_convgru.py --plot_only --output_dir "$OUTPUT_DIR" --eval_config_id "$EVAL_CONFIG_ID" --device "$DEVICE"

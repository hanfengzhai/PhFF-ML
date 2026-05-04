#!/bin/bash
# Evaluate a trained crack GRU model on a single simulation (config).
# Usage:
#   ./eval_model.sh <model_path> <config_id> [output_dir]
#   CONFIG_ID can be an integer (e.g. 1) or config name (e.g. config_001).
#   Output: figures (True/Pred/Error per step), summary PNG, and video.
#
# Optional env vars:
#   DATA_ROOT  - root containing config_XXX dirs (default: ../examples/ResultsDir_random_cracks)
#   EVAL_OUTPUT_DIR - override output directory
set -e

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$SCRIPT_DIR" || exit 1

DATA_ROOT="${DATA_ROOT:-../examples/ResultsDir_random_cracks}"
MODEL_PATH="${1:?Usage: $0 <model_path> <config_id> [output_dir]}"
CONFIG_ID="${2:?Usage: $0 <model_path> <config_id> [output_dir]}"
OUTPUT_DIR="${3:-}"

if [ -n "${EVAL_OUTPUT_DIR:-}" ]; then
    OUTPUT_DIR="${EVAL_OUTPUT_DIR}"
fi

# Resolve paths when run under SLURM (cwd may be spool dir)
if [[ "$DATA_ROOT" == ../* ]]; then
    DATA_ROOT_ABS="$SCRIPT_DIR/$DATA_ROOT"
else
    DATA_ROOT_ABS="$DATA_ROOT"
fi
DATA_ROOT_ABS="$(cd "$DATA_ROOT_ABS" 2>/dev/null && pwd || echo "$DATA_ROOT_ABS")"

if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found: $MODEL_PATH"
    exit 1
fi

echo "======================================================================"
echo "EVALUATE CRACK GRU MODEL"
echo "======================================================================"
echo "Model      : $MODEL_PATH"
echo "Data root : $DATA_ROOT_ABS"
echo "Config ID  : $CONFIG_ID"
echo "Output     : figures/ (per-step), summary PNG, video .mp4"
echo "======================================================================"

EXTRA=""
[ -n "$OUTPUT_DIR" ] && EXTRA="--output_dir $OUTPUT_DIR"

python3 ml/eval_crack_gru.py \
    --model "$MODEL_PATH" \
    --data_root "$DATA_ROOT_ABS" \
    --config_id "$CONFIG_ID" \
    $EXTRA

echo ""
echo "Done. Check output directory for figures and video."

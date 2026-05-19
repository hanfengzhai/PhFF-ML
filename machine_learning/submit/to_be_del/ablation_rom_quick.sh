#!/bin/bash
set -euo pipefail

# Quick 5-run ablation protocol (small-budget local/interactive execution).
# Writes each run into machine_learning/results_ablation/<run_name>.

ML_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ML_DIR" || exit 1

DATA_ROOT="${DATA_ROOT:-$ML_DIR/../examples/ResultsDir_random_cracks}"
OUT_ROOT="${OUT_ROOT:-$ML_DIR/results_ablation}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_FIRST="${TRAIN_FIRST:-1}"
TRAIN_LAST="${TRAIN_LAST:-50}"
TEST_FIRST="${TEST_FIRST:-51}"
TEST_LAST="${TEST_LAST:-55}"
N_EPOCHS="${N_EPOCHS:-100}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "$OUT_ROOT"

COMMON_ARGS=(
  --data_root "$DATA_ROOT"
  --seq_len 10
  --sensor_n 32
  --hidden_channels 32
  --batch_size 2
  --learning_rate 1e-3
  --cache_size 64
  --device "$DEVICE"
  --train_first_config "$TRAIN_FIRST"
  --train_last_config "$TRAIN_LAST"
  --test_first_config "$TEST_FIRST"
  --test_last_config "$TEST_LAST"
  --n_epochs "$N_EPOCHS"
)

run_one() {
  local name="$1"; shift
  local out_dir="$OUT_ROOT/$name"
  echo "==== Running $name ===="
  "$PYTHON_BIN" ml/train_convgru.py \
    --output_dir "$out_dir" \
    "${COMMON_ARGS[@]}" \
    "$@"
}

# Run A: reference
run_one runA_reference \
  --disp_model pod_rom2d \
  --pod_rank 32 \
  --pod_hidden_channels 64 \
  --pod_max_snapshots 512 \
  --mask_threshold 1.5 \
  --mask_type hard \
  --interface_band 0.05 \
  --interface_weight 2.0 \
  --fracture_zero_weight 0.1 \
  --lambda_coeff 0.0

# Run B: soft mask only
run_one runB_softmask \
  --disp_model pod_rom2d \
  --pod_rank 32 \
  --pod_hidden_channels 64 \
  --pod_max_snapshots 512 \
  --mask_threshold 1.5 \
  --mask_type sigmoid \
  --mask_softness 0.05 \
  --interface_band 0.05 \
  --interface_weight 2.0 \
  --fracture_zero_weight 0.1 \
  --lambda_coeff 0.0

# Run C: + coefficient normalization regularization
run_one runC_coeffreg \
  --disp_model pod_rom2d \
  --pod_rank 64 \
  --pod_hidden_channels 64 \
  --pod_max_snapshots 1024 \
  --mask_threshold 1.5 \
  --mask_type sigmoid \
  --mask_softness 0.05 \
  --interface_band 0.05 \
  --interface_weight 2.0 \
  --fracture_zero_weight 0.1 \
  --lambda_coeff 1e-4

# Run D: + staged schedule
run_one runD_staged \
  --disp_model pod_rom2d \
  --pod_rank 64 \
  --pod_hidden_channels 64 \
  --pod_max_snapshots 1024 \
  --mask_threshold 1.5 \
  --mask_type sigmoid \
  --mask_softness 0.05 \
  --interface_band 0.05 \
  --interface_weight 3.0 \
  --fracture_zero_weight 0.1 \
  --lambda_coeff 1e-4 \
  --schedule_mode phi_then_disp \
  --phi_stage_epochs 30 \
  --disp_stage_epochs 60 \
  --finetune_epochs 10

# Run E: + residual correction head
run_one runE_residual \
  --disp_model pod_rom2d \
  --pod_rank 64 \
  --pod_hidden_channels 64 \
  --pod_max_snapshots 1024 \
  --mask_threshold 1.5 \
  --mask_type sigmoid \
  --mask_softness 0.05 \
  --interface_band 0.05 \
  --interface_weight 3.0 \
  --fracture_zero_weight 0.1 \
  --lambda_coeff 1e-4 \
  --schedule_mode phi_then_disp \
  --phi_stage_epochs 30 \
  --disp_stage_epochs 60 \
  --finetune_epochs 10 \
  --use_disp_residual \
  --residual_hidden_channels 32 \
  --residual_scale 0.08

echo "==== Summarizing best_selection_metric across runs ===="
"$PYTHON_BIN" - <<'PY'
import json, os, glob
root = os.path.abspath("results_ablation")
rows = []
for path in sorted(glob.glob(os.path.join(root, "run*", "train_losses.json"))):
    with open(path) as f:
        data = json.load(f)
    run = os.path.basename(os.path.dirname(path))
    rows.append((run, float(data.get("best_selection_metric", float("inf")))))
rows.sort(key=lambda x: x[1])
for run, metric in rows:
    print(f"{run}: {metric:.6e}")
if rows:
    print(f"BEST: {rows[0][0]} ({rows[0][1]:.6e})")
PY

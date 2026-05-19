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
SPLIT_SEED="${SPLIT_SEED:-77}"
N_TRAIN="${N_TRAIN:-50}"
N_TEST="${N_TEST:-20}"
LAMBDA_PHYS="${LAMBDA_PHYS:-1e-6}"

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
echo "Split seed  : $SPLIT_SEED"
echo "Train/Test  : random $N_TRAIN / $N_TEST completed configs"
echo "Input       : phi net sees [|u|_sparse, phi']; ux/uy nets see [u_x, u_y, phi] history"
echo "              + current sparse [u_x, u_y] at step k"
echo "Target      : phi'_k + per-step max(|u|)-normalized u_x/u_y"
echo "Models      : three independent CNN2D-ConvGRU networks (phi, ux, uy)"
echo "              + FNO2D residual refiner + physics-informed displacement loss"
echo "Outputs     : loss_plot.png, parity_plot_*.png, field_comparison_*.png,"
echo "              train_losses.json, train_config.json, norm_cache.json,"
echo "              norm_cache_per_step.npz,"
echo "              models/best_convgru.pth"
echo "===================================================================="

# Reproducible random split over completed configs (those with required npz files).
SPLIT_OUTPUT="$("$PYTHON_BIN" - "$DATA_ROOT" "$SPLIT_SEED" "$N_TRAIN" "$N_TEST" <<'PY'
import os
import random
import sys

data_root = sys.argv[1]
seed = int(sys.argv[2])
n_train = int(sys.argv[3])
n_test = int(sys.argv[4])

ids = []
for name in os.listdir(data_root):
    if not name.startswith("config_"):
        continue
    path = os.path.join(data_root, name)
    if not os.path.isdir(path):
        continue
    if not (
        os.path.isfile(os.path.join(path, "phase_evolution.npz"))
        and os.path.isfile(os.path.join(path, "step_data.npz"))
    ):
        continue
    try:
        cid = int(name.split("_", 1)[1])
    except Exception:
        continue
    ids.append(cid)

ids = sorted(set(ids))
need = n_train + n_test
if len(ids) < need:
    raise SystemExit(
        f"ERROR: need at least {need} completed configs, found {len(ids)} in {data_root}"
    )

rng = random.Random(seed)
sel = ids[:]
rng.shuffle(sel)
chosen = sorted(sel[:need])
chosen_shuffled = chosen[:]
rng.shuffle(chosen_shuffled)
train_ids = sorted(chosen_shuffled[:n_train])
test_ids = sorted(chosen_shuffled[n_train:n_train + n_test])
eval_id = test_ids[0]

def fmt(arr):
    return ",".join(str(x) for x in arr)

print(fmt(train_ids))
print(fmt(test_ids))
print(str(eval_id))
PY
)"

TRAIN_CONFIG_IDS="$(printf '%s\n' "$SPLIT_OUTPUT" | sed -n '1p')"
TEST_CONFIG_IDS="$(printf '%s\n' "$SPLIT_OUTPUT" | sed -n '2p')"
EVAL_CONFIG_ID="$(printf '%s\n' "$SPLIT_OUTPUT" | sed -n '3p')"

echo "Train IDs   : $TRAIN_CONFIG_IDS"
echo "Test IDs    : $TEST_CONFIG_IDS"
echo "Eval ID     : $EVAL_CONFIG_ID"
echo "Physics wt  : $LAMBDA_PHYS"
echo "===================================================================="

"$PYTHON_BIN" ml/train_convgru.py \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --train_first_config 1 \
    --train_last_config 100 \
    --test_first_config 1 \
    --test_last_config 100 \
    --train_config_ids "$TRAIN_CONFIG_IDS" \
    --test_config_ids "$TEST_CONFIG_IDS" \
    --seq_len 10 \
    --sensor_n 32 \
    --hidden_channels 32 \
    --use_fno_refiner \
    --fno_refiner_scale 0.1 \
    --lambda_phys "$LAMBDA_PHYS" \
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
    --batch_size 1 \
    --learning_rate 1e-3 \
    --num_workers 0 \
    --cache_size 64 \
    --eval_config_id "$EVAL_CONFIG_ID" \
    --device cuda

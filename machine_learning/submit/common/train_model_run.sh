# Shared CNN2D--ConvGRU training body. Source after submit_resolve_paths + submit_bootstrap_env.

submit_default_paths

submit_log_header "TRAIN: CNN2D-CONVGRU PHASE + DISPLACEMENT"

# Production defaults match machine_learning/results_convgru (train 1–75, batch 2, FNO off).
_FNO_ARGS=()
if [ "${USE_FNO_REFINER:-0}" = "1" ]; then
  _FNO_ARGS=(
    --use_fno_refiner
    --fno_refiner_scale "${FNO_REFINER_SCALE:-0.1}"
    --fno_width "${FNO_WIDTH:-48}"
    --fno_modes_x "${FNO_MODES_X:-16}"
    --fno_modes_y "${FNO_MODES_Y:-16}"
  )
fi

"${PYTHON_EXE}" ml/train_convgru.py \
  --data_root "${DATA_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --train_first_config "${TRAIN_FIRST_CONFIG:-1}" \
  --train_last_config "${TRAIN_LAST_CONFIG:-75}" \
  --test_first_config "${TEST_FIRST_CONFIG:-76}" \
  --test_last_config "${TEST_LAST_CONFIG:-100}" \
  --seq_len "${SEQ_LEN:-10}" \
  --sensor_n "${SENSOR_N:-32}" \
  --hidden_channels "${HIDDEN_CHANNELS:-32}" \
  --lambda_phys "${LAMBDA_PHYS:-0.0}" \
  --mask_threshold "${MASK_THRESHOLD:-1.5}" \
  --mask_type "${MASK_TYPE:-sigmoid}" \
  --mask_softness "${MASK_SOFTNESS:-0.05}" \
  --interface_band "${INTERFACE_BAND:-0.05}" \
  --interface_weight "${INTERFACE_WEIGHT:-3.0}" \
  --fracture_zero_weight "${FRACTURE_ZERO_WEIGHT:-0.1}" \
  --schedule_mode "${SCHEDULE_MODE:-phi_then_disp}" \
  --phi_stage_epochs "${PHI_STAGE_EPOCHS:-30}" \
  --disp_stage_epochs "${DISP_STAGE_EPOCHS:-60}" \
  --finetune_epochs "${FINETUNE_EPOCHS:-10}" \
  --n_epochs "${N_EPOCHS:-100}" \
  --batch_size "${BATCH_SIZE:-2}" \
  --learning_rate "${LEARNING_RATE:-1e-3}" \
  --num_workers "${NUM_WORKERS:-0}" \
  --cache_size "${CACHE_SIZE:-64}" \
  --eval_config_id "${EVAL_CONFIG_ID:-77}" \
  --device "${DEVICE}" \
  "${_FNO_ARGS[@]}" \
  "$@"

if [ "${RUN_POST_TRAIN_512_EVAL:-1}" = "1" ] && [ -d "${EVAL_512_DATA_ROOT}" ]; then
  echo "=== Post-train 512 eval (field comparison) ==="
  "${PYTHON_EXE}" ml/train_convgru.py \
    --plot_only \
    --output_dir "${OUTPUT_DIR}" \
    --data_root "${EVAL_512_DATA_ROOT}" \
    --pick_best_eval_config \
    --device "${DEVICE}"

  echo "=== Post-train 512 damage-ratio evolution ==="
  "${PYTHON_EXE}" ml/train_convgru.py \
    --plot_only \
    --damage_ratio_only \
    --output_dir "${OUTPUT_DIR}" \
    --data_root "${EVAL_512_DATA_ROOT}" \
    --test_first_config 1 \
    --test_last_config 10 \
    --damage_ratio_n_configs 10 \
    --damage_ratio_tag 512 \
    --plot_sensor_n 64 \
    --device "${DEVICE}"

  echo "=== Post-train 512 phase evolution videos ==="
  "${PYTHON_EXE}" ml/train_convgru.py \
    --plot_only \
    --evolution_video_only \
    --output_dir "${OUTPUT_DIR}" \
    --data_root "${EVAL_512_DATA_ROOT}" \
    --test_first_config 1 \
    --test_last_config 10 \
    --plot_sensor_n 64 \
    --evolution_video_tag 512 \
    --device "${DEVICE}"
elif [ "${RUN_POST_TRAIN_512_EVAL:-1}" = "1" ]; then
  echo "Skipping 512 post-train eval: missing ${EVAL_512_DATA_ROOT}"
fi

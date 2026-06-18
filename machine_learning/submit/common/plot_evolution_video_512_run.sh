# 512 phase-field evolution videos.

submit_default_paths

if [ ! -d "${EVAL_512_DATA_ROOT}" ]; then
  echo "ERROR: 512 data root not found: ${EVAL_512_DATA_ROOT}" >&2
  exit 1
fi

submit_log_header "PLOT: 512 PHASE EVOLUTION VIDEOS"

"${PYTHON_EXE}" ml/train_convgru.py \
  --plot_only \
  --evolution_video_only \
  --output_dir "${OUTPUT_DIR}" \
  --data_root "${EVAL_512_DATA_ROOT}" \
  --test_first_config 1 \
  --test_last_config 10 \
  --plot_sensor_n 64 \
  --evolution_video_tag 512 \
  --device "${DEVICE}" \
  "$@"

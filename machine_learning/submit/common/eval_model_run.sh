# Shared plot-only eval body.

submit_default_paths

submit_log_header "EVAL: REGENERATE CONVGRU VISUALIZATIONS"

"${PYTHON_EXE}" ml/train_convgru.py \
  --plot_only \
  --output_dir "${OUTPUT_DIR}" \
  --eval_config_id "${EVAL_CONFIG_ID:-51}" \
  --device "${DEVICE}" \
  "$@"

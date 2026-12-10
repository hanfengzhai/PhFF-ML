# Fast replot of parity_plot_overall.png from cache.

submit_default_paths
submit_log_header "PLOT: 256 PARITY OVERALL"

"${PYTHON_EXE}" ml/train_convgru.py \
  --plot_only \
  --parity_overall_256_only \
  --output_dir "${OUTPUT_DIR}" \
  --device "${DEVICE}" \
  "$@"

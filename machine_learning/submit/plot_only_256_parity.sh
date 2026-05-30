#!/bin/bash
# Fast replot of parity_plot_overall.png from parity_overall_256_cache.npz (train 1–75, test 76–100).
# Run from machine_learning/:  bash submit/plot_only_256_parity.sh
# Add --rebuild_parity_cache to refresh the NPZ (slow).

cd "$(dirname "$0")/.." || exit 1
mkdir -p bash_logs

python3 ml/train_convgru.py \
  --plot_only \
  --parity_overall_256_only \
  --output_dir ./results_convgru \
  --device cuda \
  "$@"

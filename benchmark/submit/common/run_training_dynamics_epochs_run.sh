# Epoch-length sweep (100 / 500 / 1000), Adam, scaled staged schedule.

bench_submit_default_paths
: "${CHECKPOINT_INTERVAL:=25}"

bench_log_header "TRAINING DYNAMICS: epoch sweep"

"${PYTHON_EXE}" "${BENCH_DIR}/verify_baseline_recipe.py" || exit 1

"${PYTHON_EXE}" "${BENCH_DIR}/train_dynamics_suite.py" \
  --study epochs \
  --data_root "${DATA_ROOT}" \
  --results_root "${BENCHMARK_RESULTS_ROOT}/training_dynamics" \
  --checkpoint_interval "${CHECKPOINT_INTERVAL}" \
  --device "${DEVICE}" \
  --batch_size "${BATCH_SIZE}"

"${PYTHON_EXE}" "${BENCH_DIR}/aggregate_training_dynamics.py" \
  --results_root "${BENCHMARK_RESULTS_ROOT}/training_dynamics" \
  --out_dir "${BENCHMARK_RESULTS_ROOT}/training_dynamics/aggregate"

# Shared benchmark job body. Source after bench_submit_resolve_paths + bench_submit_bootstrap_env.

bench_submit_default_paths

bench_log_header "BENCHMARK: ${BENCHMARK_SUITE} suite(s)"

"${PYTHON_EXE}" "${BENCH_DIR}/verify_baseline_recipe.py" || exit 1

"${PYTHON_EXE}" "${BENCH_DIR}/train_suite.py" \
  --suite "${BENCHMARK_SUITE}" \
  --data_root "${DATA_ROOT}" \
  --results_root "${BENCHMARK_RESULTS_ROOT}" \
  --device "${DEVICE}" \
  --n_epochs "${N_EPOCHS}" \
  --batch_size "${BATCH_SIZE}"

"${PYTHON_EXE}" "${BENCH_DIR}/aggregate_metrics.py" \
  --results_root "${BENCHMARK_RESULTS_ROOT}" \
  --out_dir "${BENCHMARK_RESULTS_ROOT}/aggregate"

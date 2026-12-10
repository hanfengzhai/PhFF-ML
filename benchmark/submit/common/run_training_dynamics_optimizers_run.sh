# Optimizer comparison (Adam / SGD / Muon), 100 epochs, fixed staged schedule.
# Optional: TRAINING_DYNAMICS_OPTIMIZERS=muon  (comma-separated; default from config)

bench_submit_default_paths
: "${TRAINING_DYNAMICS_OPTIMIZER_EPOCHS:=100}"
: "${CHECKPOINT_INTERVAL:=25}"

bench_log_header "TRAINING DYNAMICS: optimizer comparison"

"${PYTHON_EXE}" "${BENCH_DIR}/verify_baseline_recipe.py" || exit 1

_OPT_ARGS=()
if [ -n "${TRAINING_DYNAMICS_OPTIMIZERS:-}" ]; then
  _OPT_ARGS=(--optimizers "${TRAINING_DYNAMICS_OPTIMIZERS}")
  echo "Optimizers override: ${TRAINING_DYNAMICS_OPTIMIZERS}"
fi

"${PYTHON_EXE}" "${BENCH_DIR}/train_dynamics_suite.py" \
  --study optimizers \
  --data_root "${DATA_ROOT}" \
  --results_root "${BENCHMARK_RESULTS_ROOT}/training_dynamics" \
  --optimizer_epochs "${TRAINING_DYNAMICS_OPTIMIZER_EPOCHS}" \
  --checkpoint_interval "${CHECKPOINT_INTERVAL}" \
  --device "${DEVICE}" \
  --batch_size "${BATCH_SIZE}" \
  "${_OPT_ARGS[@]}"

"${PYTHON_EXE}" "${BENCH_DIR}/aggregate_training_dynamics.py" \
  --results_root "${BENCHMARK_RESULTS_ROOT}/training_dynamics" \
  --out_dir "${BENCHMARK_RESULTS_ROOT}/training_dynamics/aggregate"

# Shared training-dynamics job body.

bench_submit_default_paths
: "${TRAINING_DYNAMICS_STUDY:=optimizers}"
: "${TRAINING_DYNAMICS_OPTIMIZER_EPOCHS:=100}"
: "${CHECKPOINT_INTERVAL:=25}"

bench_log_header "TRAINING DYNAMICS: ${TRAINING_DYNAMICS_STUDY}"

"${PYTHON_EXE}" "${BENCH_DIR}/verify_baseline_recipe.py" || exit 1

"${PYTHON_EXE}" "${BENCH_DIR}/train_dynamics_suite.py" \
  --study "${TRAINING_DYNAMICS_STUDY}" \
  --data_root "${DATA_ROOT}" \
  --results_root "${BENCHMARK_RESULTS_ROOT}/training_dynamics" \
  --optimizer_epochs "${TRAINING_DYNAMICS_OPTIMIZER_EPOCHS}" \
  --checkpoint_interval "${CHECKPOINT_INTERVAL}" \
  --device "${DEVICE}" \
  --batch_size "${BATCH_SIZE}"

"${PYTHON_EXE}" "${BENCH_DIR}/aggregate_training_dynamics.py" \
  --results_root "${BENCHMARK_RESULTS_ROOT}/training_dynamics" \
  --out_dir "${BENCHMARK_RESULTS_ROOT}/training_dynamics/aggregate"

# Marlowe — quick reference

Full workflows are in the topic guides:

- **Train CNN2D–ConvGRU:** [train_convgru.md](train_convgru.md) (Marlowe sections)
- **Architecture benchmark:** [benchmark.md](benchmark.md) (Marlowe section)

```bash
# Training
cd ~/codes/PhFF-GeoMat.git/machine_learning
sbatch -A marlowe-m000233 -p preempt submit/marlowe/train_model.sh

# Benchmark
cd ~/codes/PhFF-GeoMat.git
sbatch -A marlowe-m000233 -p preempt benchmark/submit/marlowe/run_benchmark.sh
```

Scratch overrides: `MARLOWE_DATA_ROOT`, `MARLOWE_BENCHMARK_RESULTS_ROOT` (see guides).

Logs: `machine_learning/bash_logs/marlowe/`, `benchmark/bash_logs/marlowe/`.  
Marlowe has H100 only — use MC3/Sherlock benchmark scripts for L40S wall-time comparison.  
Default conda env: `torch_env` (`machine_learning/submit/env/marlowe.sh`).

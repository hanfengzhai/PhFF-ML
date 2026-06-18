# Sherlock — quick reference

Full workflows are in the topic guides:

- **Train CNN2D–ConvGRU:** [train_convgru.md](train_convgru.md) (Sherlock sections)
- **Architecture benchmark:** [benchmark.md](benchmark.md) (Sherlock section)

```bash
# Training
cd ~/codes/PhFF-GeoMat.git/machine_learning
export CONDA_ENV=<your_env>
sbatch submit/sherlock/train_model.sh

# Benchmark
cd ~/codes/PhFF-GeoMat.git
export CONDA_ENV=<your_env>
sbatch benchmark/submit/sherlock/run_benchmark.sh
```

Logs: `machine_learning/bash_logs/sherlock/`, `benchmark/bash_logs/sherlock/`.  
Benchmark partition: `gpu` with `--constraint=GPU_SKU:L40S`.  
Modules: see `machine_learning/submit/sherlock/load_modules.sh`.

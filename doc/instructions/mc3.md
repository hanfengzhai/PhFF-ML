# MC3 — quick reference

Full workflows are in the topic guides:

- **Train CNN2D–ConvGRU:** [train_convgru.md](train_convgru.md) (MC3 sections in Steps 1–2)
- **Architecture benchmark:** [benchmark.md](benchmark.md) (MC3 section in Step 1)

```bash
# Training (from machine_learning/)
cd ~/codes/PhFF-GeoMat.git/machine_learning
sbatch submit/mc3/train_model.sh

# Benchmark (from repo root)
cd ~/codes/PhFF-GeoMat.git
sbatch benchmark/submit/mc3/run_benchmark.sh
```

Logs: `machine_learning/bash_logs/` (training), `benchmark/bash_logs/` (benchmark).  
Partition: `gpu-ampere`.

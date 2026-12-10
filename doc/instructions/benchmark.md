# Architecture benchmark evaluations (all clusters)

Step-by-step guide for comparing **spatial** and **temporal** learning backbones
while holding the other component fixed. Uses the same training algorithm and
256×256 data as production training.

| Item | Value |
|------|--------|
| Train configs | **1–50** |
| Val configs (during training) | **51–55** for `cnn2d_convgru` baseline (matches production) |
| Benchmark eval configs | **51–100** (metrics export; all non-baseline models use 51–100 for val too) |
| Parameter budget | Matched to `cnn2d_convgru` baseline (±5%) |
| Metrics | Per-config R² & MAPE (φ, u_x, u_y), loss history, train wall time |
| Comparison GPU | **NVIDIA L40S** (MC3 `gpu-L40S`; Sherlock `GPU_SKU:L40S`) |

Submit wrappers: `benchmark/submit/{mc3,sherlock,marlowe}/`  
Shared job bodies: `benchmark/submit/common/*_run.sh`

**Submit from repo root** (recommended):

```bash
cd ~/codes/PhFF-GeoMat.git
sbatch benchmark/submit/<cluster>/run_benchmark.sh
```

---

## Suites

| Suite | Models compared | Fixed component |
|-------|-----------------|-----------------|
| **spatial** | CNN2D, FNO2D, DeepONet, PointNet | ConvGRU temporal |
| **temporal** | ConvGRU, GRU, LSTM, RNN, neural ODE | CNN2D spatial |

Run one suite or both:

| Script | Runs |
|--------|------|
| `run_benchmark.sh` | spatial + temporal (all backbones) |
| `run_spatial_benchmark.sh` | spatial suite only |
| `run_temporal_benchmark.sh` | temporal suite only |

Configs: `benchmark/configs/spatial_suite.json`, `temporal_suite.json`

**Note:** `cnn2d_ode` needs `pip install torchdiffeq`.

---

## Step 0 — Prerequisites

```bash
cd ~/codes/PhFF-GeoMat.git
ls examples/ResultsDir_random_cracks/config_*/step_data.npz | wc -l
# Expect 100 configs (001–100) for full benchmark eval
```

PyTorch available on the target cluster (same env as ConvGRU training — see
[train_convgru.md](train_convgru.md) Step 1).

---

## Step 1 — Submit benchmark (per cluster)

### MC3

```bash
cd ~/codes/PhFF-GeoMat.git
sbatch benchmark/submit/mc3/run_benchmark.sh
# or one suite:
sbatch benchmark/submit/mc3/run_spatial_benchmark.sh
sbatch benchmark/submit/mc3/run_temporal_benchmark.sh
```

Logs: `benchmark/bash_logs/BenchAll_<jobid>.out`  
Partition: `gpu-L40S`, time limit 100 days.

### Sherlock

```bash
cd ~/codes/PhFF-GeoMat.git
export CONDA_ENV=<your_env>
sbatch benchmark/submit/sherlock/run_benchmark.sh
```

Logs: `benchmark/bash_logs/sherlock/BenchAll_<jobid>.out`  
Partition: `gpu` with `--constraint=GPU_SKU:L40S`, 32G RAM, 1 GPU, 100 h default.

Longer jobs: `sbatch --time=200:00:00 benchmark/submit/sherlock/run_benchmark.sh`

### Marlowe

```bash
cd ~/codes/PhFF-GeoMat.git
sbatch -A marlowe-m000233 -p preempt benchmark/submit/marlowe/run_benchmark.sh
```

With scratch data:

```bash
MARLOWE_DATA_ROOT=/scratch/<account>/phff/ResultsDir_random_cracks \
MARLOWE_BENCHMARK_RESULTS_ROOT=/scratch/<account>/phff/benchmark_results \
sbatch -A marlowe-m000233 -p preempt benchmark/submit/marlowe/run_benchmark.sh
```

Logs: `benchmark/bash_logs/marlowe/BenchAll_<jobid>.out`

Marlowe provides **H100** GPUs only (no L40S). Use MC3 or Sherlock submit scripts when
comparing `train_wall_seconds` across backbones; Marlowe is fine for accuracy-only runs.

---

## Step 2 — Monitor

```bash
squeue -u $USER

# Log paths are relative to where you ran sbatch (repo root recommended)
sacct -j <jobid> --format=JobID,JobName,State,Stdout,Stderr

tail -f benchmark/bash_logs/BenchSpatial_<jobid>.out
tail -f benchmark/bash_logs/BenchTemporal_<jobid>.out
```

Each backbone trains sequentially inside one job (spatial suite: 4 models;
temporal: 5 models; `run_benchmark.sh`: both suites, 9 models total).

---

## Step 3 — Outputs

Per backbone under `benchmark/results/{suite}/{backbone}/`:

| File | Contents |
|------|----------|
| `metrics.json` | Per-config R²/MAPE, aggregates, `train_wall_seconds`, `gpu_name`, loss history |
| `train_losses.json` | Epoch-wise losses (same keys as production trainer) |
| `models/best_convgru.pth` | Best checkpoint |
| `loss_plot.png`, parity plots | Standard training diagnostics |

After the job finishes, aggregate comparison plots are written to:

`benchmark/results/aggregate/{spatial,temporal}_{r2,mape,train_time}.png`

Regenerate plots from existing metrics:

```bash
cd ~/codes/PhFF-GeoMat.git
python3 benchmark/aggregate_metrics.py --results_root benchmark/results
```

---

## Step 4 — Single backbone (manual)

Without the full suite launcher:

```bash
cd ~/codes/PhFF-GeoMat.git/machine_learning
python3 ../benchmark/train_suite.py --suite spatial --device cuda --dry_run

python3 ml/train_convgru.py \
  --data_root ../examples/ResultsDir_random_cracks \
  --output_dir ../benchmark/results/spatial/fno2d_convgru \
  --train_first_config 1 --train_last_config 50 \
  --test_first_config 51 --test_last_config 100 \
  --seq2one_backbone fno2d_convgru \
  --match_param_budget --export_benchmark_metrics \
  --benchmark_suite spatial \
  --schedule_mode phi_then_disp --mask_type sigmoid \
  --batch_size 1 --n_epochs 100 --device cuda
```

---

## Step 5 — Smoke test (optional)

```bash
cd ~/codes/PhFF-GeoMat.git
python3 benchmark/train_suite.py \
  --suite spatial --device cuda \
  --data_root examples/ResultsDir_random_cracks \
  --results_root benchmark/results_smoke \
  --n_epochs 1 --batch_size 1
```

Edit `train_suite.py` or pass env `N_EPOCHS=1` via a one-line wrapper for SLURM smoke jobs.

---

## Environment variables (benchmark)

| Variable | Default | Purpose |
|----------|---------|---------|
| `DATA_ROOT` | `examples/ResultsDir_random_cracks` | Training data |
| `BENCHMARK_RESULTS_ROOT` | `benchmark/results` | All suite outputs |
| `N_EPOCHS` | `100` | Epochs per backbone |
| `BATCH_SIZE` | `1` | Batch size |
| `CONDA_ENV` | — | Sherlock/Marlowe |
| `MARLOWE_DATA_ROOT` | — | Marlowe scratch data |
| `MARLOWE_BENCHMARK_RESULTS_ROOT` | — | Marlowe scratch results |
| `PHFF_CLUSTER` | `mc3` | On `benchmark/submit/run_*.sh` back-compat wrappers only |

More detail: [`benchmark/README.md`](../../benchmark/README.md),
[`benchmark/submit/README.md`](../../benchmark/submit/README.md).

# Architecture benchmark (spatial / temporal)

Compare phase-field surrogate backbones on **256×256** data with identical training
hyperparameters. Train configs **1–50**; evaluate configs **51–100**.

## Suites

| Suite | Varies | Fixed |
|-------|--------|-------|
| **spatial** | CNN2D, FNO2D, DeepONet, PointNet spatial encoders/decoders | ConvGRU temporal core |
| **temporal** | ConvGRU, GRU, LSTM, RNN, neural ODE | CNN2D encoder/decoder |

Parameter counts are matched to the production `cnn2d_convgru` baseline (±5%) via
`--match_param_budget`, including the optional **FNO displacement refiner** on the baseline.

The `cnn2d_convgru` baseline uses the same training recipe as
`machine_learning/submit/common/train_model_run.sh` (FNO refiner, validation configs 51–55).
Held-out benchmark metrics are scored on configs 51–100.

**Hardware:** Architecture comparisons (especially `train_wall_seconds`) assume a
single **NVIDIA L40S** GPU. MC3 jobs use partition `gpu-L40S`; Sherlock jobs add
`--constraint=GPU_SKU:L40S`. Marlowe has H100 only — use MC3 or Sherlock for timing.

## Prerequisites

- `examples/ResultsDir_random_cracks/config_001` … `config_100` with `step_data.npz`
  and `phase_evolution.npz`
- PyTorch
- `torchdiffeq` (only for `cnn2d_ode` temporal runs)

## Verify baseline recipe

Before submitting (or after pulling changes):

```bash
python3 benchmark/verify_baseline_recipe.py
```

SLURM jobs run this automatically. After `cnn2d_convgru` finishes, check
`train_config.json`: `"use_fno_refiner": true` and `"param_budget_target": 4982261`
(three ConvGRU heads + FNO refiner). Values near **252k** mean the old broken recipe.

## Run locally

```bash
# Full benchmark (both suites, 100 epochs each)
python3 benchmark/train_suite.py --device cuda

# One suite, dry-run commands
python3 benchmark/train_suite.py --suite spatial --dry_run

# Single backbone via production trainer (backward-compatible defaults unchanged)
cd machine_learning
python3 ml/train_convgru.py \
  --data_root ../examples/ResultsDir_random_cracks \
  --output_dir ../benchmark/results/spatial/fno2d_convgru \
  --train_first_config 1 --train_last_config 50 \
  --test_first_config 51 --test_last_config 100 \
  --seq2one_backbone fno2d_convgru \
  --match_param_budget --export_benchmark_metrics \
  --schedule_mode phi_then_disp --mask_type sigmoid \
  --batch_size 1 --n_epochs 100
```

## Outputs

Per run under `benchmark/results/{suite}/{backbone}/`:

- `metrics.json` — per-config R² & MAPE (φ, u_x, u_y), aggregates, loss history, train wall time, `gpu_name`
- `train_losses.json`, `models/best_convgru.pth`, `loss_plot.png` (parity/field plots skipped in benchmark mode to save GPU RAM)

Aggregate comparison plots:

```bash
python3 benchmark/aggregate_metrics.py
```

Writes `benchmark/results/aggregate/{spatial,temporal}_{r2,mape,train_time}.png`.

## SLURM

Submit from **repo root** (see [`benchmark/submit/README.md`](submit/README.md)):

```bash
# Both suites
sbatch benchmark/submit/mc3/run_benchmark.sh
CONDA_ENV=torch_env sbatch benchmark/submit/sherlock/run_benchmark.sh
sbatch -A marlowe-m000233 -p preempt benchmark/submit/marlowe/run_benchmark.sh

# One suite
sbatch benchmark/submit/mc3/run_spatial_benchmark.sh
sbatch benchmark/submit/sherlock/run_temporal_benchmark.sh

# Back-compat (PHFF_CLUSTER=mc3|sherlock|marlowe)
PHFF_CLUSTER=sherlock sbatch benchmark/submit/run_benchmark.sh
```

Cluster guides: [`doc/instructions/benchmark.md`](../doc/instructions/benchmark.md),
[`doc/instructions/train_convgru.md`](../doc/instructions/train_convgru.md).

## Backward compatibility

Default `train_convgru.py` behaviour is unchanged (`--seq2one_backbone cnn2d_convgru`,
test configs 51–55). Benchmark flags are opt-in only.

## Training dynamics

Two separate jobs:

```bash
# Job 1: epoch sweep (100 / 500 / 1000, Adam)
sbatch benchmark/submit/mc3/run_training_dynamics_epochs.sh

# Job 2: optimizer comparison (Adam / SGD / Muon, 100 epochs)
sbatch benchmark/submit/mc3/run_training_dynamics_optimizers.sh
```

Muon requires `pip install git+https://github.com/KellerJordan/Muon.git` in the training env.

Plots: `benchmark/results/training_dynamics/aggregate/{epoch_sweep_loss,optimizer_sweep_loss}.png`

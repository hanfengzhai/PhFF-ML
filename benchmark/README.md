# Architecture benchmark (spatial / temporal)

Compare phase-field surrogate backbones on **256×256** data with the **production**
CNN2D--ConvGRU recipe (`machine_learning/results_convgru`). Train configs **1–75**;
report on configs **76–100**. Batch size **2**, FNO displacement refiner **off**,
`λ_phys = 0`.

## Suites

| Suite | Varies | Fixed |
|-------|--------|-------|
| **spatial** | CNN2D, FNO2D, DeepONet, PointNet spatial encoders/decoders | ConvGRU temporal core |
| **temporal** | ConvGRU, GRU, LSTM, RNN, neural ODE | CNN2D encoder/decoder |

Parameter counts are matched to the production `cnn2d_convgru` baseline (±5%) via
`--match_param_budget` (**without** the FNO refiner; budget ≈ 251 619).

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
`train_config.json`: `"use_fno_refiner": false`, `"batch_size": 2`,
`"train_last_config": 75`, and `"param_budget_target": 251619`.

## Run locally

```bash
# Full benchmark (both suites, 100 epochs each)
python3 benchmark/train_suite.py --device cuda

# One suite, dry-run commands
python3 benchmark/train_suite.py --suite spatial --dry_run

# Single backbone via production trainer
cd machine_learning
python3 ml/train_convgru.py \
  --data_root ../examples/ResultsDir_random_cracks \
  --output_dir ../benchmark/results/spatial/fno2d_convgru \
  --train_first_config 1 --train_last_config 75 \
  --test_first_config 76 --test_last_config 100 \
  --seq2one_backbone fno2d_convgru \
  --match_param_budget --export_benchmark_metrics \
  --schedule_mode phi_then_disp --mask_type sigmoid \
  --lambda_phys 0.0 --batch_size 2 --n_epochs 100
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

From repo root on MC3:

```bash
sbatch benchmark/submit/mc3/run_spatial_benchmark.sh
sbatch benchmark/submit/mc3/run_temporal_benchmark.sh
sbatch benchmark/submit/mc3/run_training_dynamics_optimizers.sh
```

# Architecture, Optimizer, and Rollout Benchmarks

This directory runs controlled backbone comparisons, optimizer sweeps, and wall-time speedup measurements on the 256x256 fracture dataset using the exact production split (configs 1-75 for training, configs 76-100 for reporting), batch size 2, $\lambda_{\mathrm{phys}} = 0$, and the optional FNO displacement refiner turned off.

## Benchmark suites

| Suite | Varied component | Fixed component | Config file |
| --- | --- | --- | --- |
| `spatial` | CNN2D, FNO2D, DeepONet, PointNet | ConvGRU temporal core | `configs/spatial_suite.json` |
| `temporal` | ConvGRU, GRU, LSTM, RNN, Neural ODE | CNN2D encoder and decoder | `configs/temporal_suite.json` |
| `training_dynamics` | Adam, Muon, SGD optimizers (100 epochs, 30/60/10 schedule) | CNN2D-ConvGRU baseline | `configs/training_dynamics_suite.json` |

All spatial and temporal backbones are capacity-matched within $\pm 5\%$ of the 251,619-parameter `CNN2D-ConvGRU` baseline via `--match_param_budget`.
Running `cnn2d_ode` additionally requires `torchdiffeq`.

## Commands

```bash
# Verify parameter budget and production baseline recipe
python3 benchmark/verify_baseline_recipe.py

# Run spatial and temporal suites (single GPU, 100 epochs each)
python3 benchmark/train_suite.py --suite spatial --device cuda
python3 benchmark/train_suite.py --suite temporal --device cuda
python3 benchmark/aggregate_metrics.py

# Run optimizer comparison (Adam, Muon, SGD)
python3 benchmark/train_dynamics_suite.py --study optimizers --optimizers adam,muon,sgd --device cuda
python3 benchmark/aggregate_training_dynamics.py

# Measure marginal rollout timing on CPU and GPU across the 10 report cases
python3 benchmark/rollout_speedup.py --cases 256 --device cpu --out_dir benchmark/results/rollout_speedup
python3 benchmark/rollout_speedup.py --cases 256 --device cuda --out_dir benchmark/results/rollout_speedup_gpu
```

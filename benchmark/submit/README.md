# Benchmark SLURM submit scripts

Mirrors [`machine_learning/submit/`](../../machine_learning/submit/): shared job bodies in `common/`, thin cluster wrappers under `mc3/`, `sherlock/`, `marlowe/`.

**Submit from repo root** (recommended):

```bash
sbatch benchmark/submit/mc3/run_benchmark.sh
sbatch benchmark/submit/sherlock/run_spatial_benchmark.sh
sbatch -A marlowe-m000233 -p preempt benchmark/submit/marlowe/run_temporal_benchmark.sh
```

Also works from `machine_learning/` via `sbatch ../benchmark/submit/<cluster>/...`.

## Layout

```
benchmark/submit/
  README.md
  common/              # _common.sh, source_common.sh, *_run.sh
  mc3/
  sherlock/
  marlowe/
  run_benchmark.sh     # back-compat (PHFF_CLUSTER selects cluster script)
  run_spatial_benchmark.sh
  run_temporal_benchmark.sh
```

## Jobs

| Script | Suite |
|--------|-------|
| `run_benchmark.sh` | spatial + temporal |
| `run_spatial_benchmark.sh` | spatial only |
| `run_temporal_benchmark.sh` | temporal only |

## Cluster defaults

| Cluster | Partition | GPU | Time | Logs |
|---------|-----------|-----|------|------|
| MC3 | `gpu-L40S` | L40S | 100 days | `benchmark/bash_logs/` |
| Sherlock | `gpu` + `GPU_SKU:L40S` | L40S | 100 h | `benchmark/bash_logs/sherlock/` |
| Marlowe | `preempt` | H100 only (not for wall-time comparison) | 100 h | `benchmark/bash_logs/marlowe/` |

## Environment variables

| Variable | Purpose |
|----------|---------|
| `PHFF_CLUSTER` | On root wrappers: `mc3` / `sherlock` / `marlowe` (default `mc3`) |
| `DATA_ROOT` | Training data (default `examples/ResultsDir_random_cracks`) |
| `BENCHMARK_RESULTS_ROOT` | Output root (default `benchmark/results`) |
| `N_EPOCHS` | Epochs per backbone (default `100`) |
| `BATCH_SIZE` | Batch size (default `1`) |
| `CONDA_ENV` | Sherlock/Marlowe conda env |
| `MARLOWE_DATA_ROOT` | Marlowe scratch data override |

See also [`doc/instructions/benchmark.md`](../../doc/instructions/benchmark.md) and [`train_convgru.md`](../../doc/instructions/train_convgru.md).

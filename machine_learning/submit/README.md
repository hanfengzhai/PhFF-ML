# SLURM submit scripts (PhFF-GeoMat ConvGRU)

Copy-paste cluster guides: [`doc/instructions/train_convgru.md`](../../doc/instructions/train_convgru.md) (training),
[`doc/instructions/benchmark.md`](../../doc/instructions/benchmark.md) (benchmark eval).

**Always `cd machine_learning` before `sbatch`.** Slurm copies the job script to a spool path, so shared helpers are sourced via `SLURM_SUBMIT_DIR` — not `dirname "$0"`.

Cluster entry points live under `submit/mc3/`, `submit/sherlock/`, and `submit/marlowe/`. Each script sets `SUBMIT_MACHINE` and sources `submit/common/source_common.sh`, which loads `submit/common/_common.sh` (paths, python, env bootstrap).

Job bodies live in `submit/common/*_run.sh` and are identical across clusters; only SBATCH headers and environment differ.

## Layout

```
submit/
  README.md
  common/           # _common.sh, source_common.sh, *_run.sh
  env/              # mc3.sh, sherlock.sh, marlowe.sh
  mc3/              # thin SBATCH wrappers
  sherlock/
  marlowe/          # + _defaults.sh, load_modules.sh
  train_model.sh    # back-compat (MC3 SBATCH; PHFF_CLUSTER overrides env)
  ...
```

## Cluster defaults

| Cluster  | Wrapper dir | CPUs | Mem  | GPU | Partition      | Time (train)   | Env                         |
|----------|-------------|------|------|-----|----------------|----------------|-----------------------------|
| MC3      | `mc3/`      | 4    | —    | —   | `gpu-ampere`   | `100-00:00:00` | optional `CONDA_ENV`        |
| Sherlock | `sherlock/` | 4    | 32G  | 1   | `gpu`          | `48:00:00`     | conda or Lmod (`load_modules.sh`) |
| Marlowe  | `marlowe/`  | 8    | 64G  | 1   | `preempt`      | `48:00:00`     | conda (`torch_env` default) |

Logs: `machine_learning/bash_logs/` (MC3) or `bash_logs/<cluster>/` (Sherlock/Marlowe).

## Examples

```bash
cd machine_learning

# Train (+ optional 512 post-train plots if data exists)
sbatch submit/mc3/train_model.sh
CONDA_ENV=torch_env sbatch submit/sherlock/train_model.sh
sbatch -A marlowe-m000233 -p preempt submit/marlowe/train_model.sh

# Eval / diagnostics
sbatch submit/mc3/eval_model.sh
sbatch submit/sherlock/plot_damage_ratio_512.sh
sbatch submit/marlowe/plot_evolution_video_512.sh

# Local parity replot (no sbatch)
bash submit/plot_only_256_parity.sh

# Ad hoc soft/calibrated 512 damage ratio
sbatch submit/mc3/adhoc_plot_damage_ratio_512.sh
ADHOC_RECOMPUTE=1 sbatch submit/marlowe/adhoc_plot_damage_ratio_512.sh
```

## Environment variables

| Variable | Purpose |
|----------|---------|
| `PHFF_CLUSTER` | On legacy `submit/*.sh` wrappers: `mc3` / `sherlock` / `marlowe` (default `mc3`) |
| `CONDA_ENV` | Conda env on Sherlock/Marlowe |
| `PYTHON_EXE` | Explicit Python interpreter |
| `DATA_ROOT` | Training data (`../examples/ResultsDir_random_cracks`) |
| `OUTPUT_DIR` | Results dir (`./results_convgru`) |
| `EVAL_512_DATA_ROOT` | 512 eval data root |
| `RUN_POST_TRAIN_512_EVAL` | `1` (default) run 512 plots after training; `0` to skip |
| `ADHOC_RECOMPUTE` | `1` to recompute 512 adhoc damage-ratio series |

Marlowe scratch overrides: set `MARLOWE_DATA_ROOT` / `MARLOWE_OUTPUT_DIR` in `submit/env/marlowe.sh` or export before `sbatch`.

## Back-compat

Root-level `submit/train_model.sh` etc. still work on MC3 (`sbatch submit/train_model.sh`). For other clusters use `submit/<cluster>/...` directly, or:

```bash
PHFF_CLUSTER=marlowe sbatch submit/train_model.sh
```

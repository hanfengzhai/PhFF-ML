# Cluster instructions (PhFF-GeoMat)

Two guides cover HPC workflows on **MC3**, **Sherlock**, and **Marlowe**:

| Guide | Purpose |
|-------|---------|
| [**train_convgru.md**](train_convgru.md) | Train the proposed **CNN2D–ConvGRU** surrogate (production model) |
| [**benchmark.md**](benchmark.md) | Run **architecture benchmark** evaluations (spatial / temporal suites) |

### Quick links

| Task | Submit from | Wrapper example |
|------|-------------|-----------------|
| Train ConvGRU | `machine_learning/` | `sbatch submit/mc3/train_model.sh` |
| Benchmark suites | repo root | `sbatch benchmark/submit/mc3/run_benchmark.sh` |

### Cluster wrappers

| Cluster | ConvGRU training | Benchmark eval |
|---------|------------------|----------------|
| MC3 | `machine_learning/submit/mc3/` | `benchmark/submit/mc3/` |
| Sherlock | `machine_learning/submit/sherlock/` | `benchmark/submit/sherlock/` |
| Marlowe | `machine_learning/submit/marlowe/` | `benchmark/submit/marlowe/` |

Shared job logic: `machine_learning/submit/common/` and `benchmark/submit/common/`.

### Legacy per-cluster pages

These redirect to the guides above:

- [mc3.md](mc3.md) — MC3 notes
- [sherlock.md](sherlock.md) — Sherlock notes
- [marlowe.md](marlowe.md) — Marlowe notes

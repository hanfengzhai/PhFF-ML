# Cluster instructions (PhFF-GeoMat)

Copy-paste guides for running the **CNN2D–ConvGRU** surrogate on Stanford HPC clusters.

| Cluster  | Guide | Submit wrappers |
|----------|-------|-----------------|
| MC3      | [mc3.md](mc3.md) | `machine_learning/submit/mc3/` |
| Sherlock | [sherlock.md](sherlock.md) | `machine_learning/submit/sherlock/` |
| Marlowe  | [marlowe.md](marlowe.md) | `machine_learning/submit/marlowe/` |

**Always `cd machine_learning` before `sbatch`.** Job logic is shared in `machine_learning/submit/common/`; cluster scripts differ only in SBATCH headers and environment bootstrap.

More detail on submit layout: [`machine_learning/submit/README.md`](../../machine_learning/submit/README.md).

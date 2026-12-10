# `src/` — shared Python library

Reusable logic used by `examples/`, `machine_learning/`, and `evaluations/`. Bash launchers live under each subproject’s `submit/`, not here.

| Module | Role |
|--------|------|
| `plot_style.py` | Matplotlib `plotting_params` and `ensure_plot_style()` |
| `data_processing.py` | Re-exports `plot_style` (legacy import path) |
| `frac_mech_utils.py` | FEniCS 2D phase-field fracture (`PhaseFieldFracture2D`) |
| `fem_visualize_utils.py` | Mesh/field plotting helpers for FEniCS demos |
| `crack_geometry_utils.py` | Phase subdomains and mesh markers (2D/3D) |
| `solid_mech_utils.py` | Linear elasticity (2D/3D) for evaluation scripts |
| `fluid_mech_utils.py` | Darcy flow (2D/3D) for evaluation scripts |

Active ConvGRU training code lives under `machine_learning/ml/`, not in `src/`.

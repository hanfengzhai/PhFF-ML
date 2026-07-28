# AGENTS.md

## Cursor Cloud specific instructions

This repo has two largely independent subsystems. The **PyTorch ML subsystem is the
one provisioned and runnable in this cloud environment**; the FEniCS FEM subsystem is
conda-only and is intentionally NOT installed by the automatic update script (see below).

### Subsystem 1 — PyTorch machine learning (pip, runnable here)

- Code: `machine_learning/**` and shared modules `src/machine_learning*.py`,
  `src/data_processing.py`.
- Dependencies are pip-only (CPU `torch`, `numpy`, `scipy`, `matplotlib`,
  `scikit-learn`, `meshio`, `tqdm`, `imageio`) and are installed by the update script.
- The primary end-to-end pipeline is `machine_learning/1_gen_cond_diff/` (conditional
  super-resolution diffusion that infers a phase field from sparse measurements). The
  canonical wrapper is `machine_learning/1_train_gen_diff.sh`, but it is a SLURM/GPU
  script that defaults to `--device cuda`; to run locally pass `--device cpu` to the
  individual `python3` scripts instead. Run the scripts from inside
  `machine_learning/1_gen_cond_diff/` (they add the repo root to `sys.path` via `../../`
  so `from src.data_processing import ...` resolves).
- Stages, in order: `train_forward.py` (FNO φ→boundary) → `train_prior.py` (DDPM prior)
  → `train_superres.py` (conditional super-res) → `infer_posterior.py` (inference).
- No GPU is present in this environment (`torch.cuda.is_available()` is False); always
  use `--device cpu`.

#### Data: not committed — must be generated

- The ML scripts read `machine_learning/dataset_phase_images/sim_XXX/phi_*.npy` (2D
  `(H,W)` phase field in `[0,1]`) and `machine_learning/dataset_boundary_conditions/sim_XXX/phi_*.npy`
  (`(4,2)` boundary displacements). Filenames must match across the two dirs.
- These directories are gitignored and empty on a fresh checkout. Real data comes from
  the FEM subsystem (`examples/*` → `machine_learning/0_data_process/preprocess_vtu_to_phase_images.py`).
  Since FEM is not installed here, generate a small synthetic dataset in that exact
  format to exercise the pipeline end-to-end.
- Because generated data/models/plots are gitignored (`*.npy`, `*.pth`, `*.png`, and the
  `dataset_*` dirs), running the pipeline leaves the git working tree clean.

#### Non-obvious gotchas

- Matplotlib prints `findfont: Generic family 'serif' not found ... Libertinus Serif`
  because `src/data_processing.py` sets a serif font that isn't installed. This is
  harmless — plots still render with the fallback font.
- The conditional U-Net downsamples 4× plus a bottleneck, so `--image-size` must be
  divisible by 16 (e.g. 32, 64, 128). Diffusion sampling loops over every timestep, so
  keep `--num-timesteps` small (e.g. 50) for quick CPU runs.

### Subsystem 2 — FEniCS FEM fracture simulation (conda-only, NOT auto-installed)

- Code: `src/frac_mech_utils.py`, `src/crack_geometry_utils.py`,
  `src/solid_mech_utils.py`, `src/fluid_mech_utils.py`, `src/fem_visualize_utils.py`,
  everything under `examples/` and `evaluations/`, and `tests/test_elastic_mod.py`.
- These import legacy FEniCS (`from dolfin import *`, `from mshr import ...`, plus
  `atomman`), which is FEniCS 2019.x. It is not pip-installable and is not available for
  this base image's Python 3.12; it requires a separate conda env, e.g.
  `conda create -n fenics -c conda-forge python=3.10 fenics=2019 mshr && conda activate fenics && pip install atomman meshio`.
- It is deliberately excluded from the update script to keep startup reliable. If you
  need to run FEM sims, homogenization evaluations, or `tests/test_elastic_mod.py`, set
  up that conda env first.

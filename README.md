# PhFF-ML: Phase-Field Fracture Inference with CNN2D-ConvGRU

This repository provides the full finite-element data generator, convolutional recurrent surrogate (`CNN2D-ConvGRU`), architecture and optimizer benchmarks, zero-shot sensitivity suite, and figure/table reproduction scripts for measurement-conditioned phase-field fracture inference.

For a complete standalone technical guide with architecture flowchart, logic code blocks, step-by-step manuscript reproduction commands, and automated test diagnostics, see **[docs/code_report.pdf](docs/code_report.pdf)** ([Markdown summary](docs/code_report.md)).

## Physical problem and surrogate model

Brittle fracture is modeled on the unit square $\Omega = [-0.5, 0.5]^2$ with a continuous damage variable $\phi(\mathbf{x}, t) \in [0, 1]$ and displacement $\mathbf{u} = (u_x, u_y)^{\top}$.
Reference trajectories minimize the Ambrosio-Tortorelli (AT2) energy functional with quadratic degradation $g(\phi) = (1 - \phi)^2$ and a volumetric-deviatoric tension-compression split solved in FEniCS on a $300 \times 300$ CG1 mesh.

At each load step $k$, three independent `CNN2D-ConvGRU` branches reconstruct $(\hat{\phi}_k, \hat{u}_{x,k}, \hat{u}_{y,k})$ from a 10-step field history $\mathcal{T} = (X_{k-10}, \ldots, X_{k-1})$ and coarse current-step displacement observations $\mathbf{u}_k^{\mathrm{c}}$ on a $32 \times 32$ grid (with current-step $\phi_k$ withheld).
The $\phi$ branch minimizes normalized MSE on $\phi' = \phi + 1$, while the $u_x$ and $u_y$ branches minimize a solid- and crack-interface weighted MSE using smooth sigmoid and exponential masks ($\tau = 1.5$, $\beta = 0.05$, $b = 0.05$, $\gamma_{\mathrm{int}} = 3.0$).
Global damage progress is quantified through the integral damage ratio $\eta(t) = \sum_i \phi_i(t) / \sum_i (1 - \phi_i(t))$.

## Repository layout

| Path | Role |
| --- | --- |
| `config/figures.example.json` | Default repo-relative path manifest for datasets, checkpoints, benchmarks, and outputs |
| `examples/` | FEniCS phase-field fracture simulations (`run/demo_slit_crack.py`, `run/gen_random_cracks.py`, `fracture_gen/`) |
| `machine_learning/ml/` | Production `CNN2D-ConvGRU` trainer (`train_convgru.py`), dataset loader, optimizers, parameter budget, and backbones |
| `benchmark/` | Controlled spatial/temporal backbone suites (`train_suite.py`), optimizer sweep (`train_dynamics_suite.py`), rollout timing (`rollout_speedup.py`), and aggregators |
| `src/surrogate/` | Shared schemas (`schema.py`), sensor operators and masked loss (`operators.py`), metrics (`metrics.py`), and evaluation suites (`evaluator.py`) |
| `src/visualization/` | Publication figure renderers (15 pt Computer Modern locked-width export and native `lmodern` TikZ schematic) |
| `scripts/` | CLI entry points for damage-ratio caches, sensitivity sweeps, sparse fine-tuning, table export, figure rendering, layout checks, and color-coded tests |
| `tests/` | Automated unit, equation-parity, model-budget, benchmark-table, layout, and code-hygiene tests |

## Environment setup

Create a Conda environment with PyTorch, SciPy, Matplotlib, PyMuPDF, Pillow, tqdm, and PyVista (plus FEniCS if generating new finite-element trajectories from scratch):

```bash
conda create -n phff-ml python=3.11 numpy scipy matplotlib pillow tqdm pyvista pymupdf -y
conda activate phff-ml
pip install torch
```

Clone the repository and verify the installation with the color-coded test runner:

```bash
git clone https://github.com/hanfengzhai/PhFF-ML.git
cd PhFF-ML
python3 scripts/run_tests.py
```

## Reproducing manuscript results

### 1. Phase-field finite-element datasets (Table A.1, Fig. 1)

```bash
# Single-edge-notched tension (SENT) benchmark for Fig. 1
python3 examples/run/demo_slit_crack.py --output_dir examples/demo_slit_crack

# 100 multi-crack 256x256 trajectories (75 training: 1-75, 25 report: 76-100)
python3 examples/run/gen_random_cracks.py \
  --output_dir examples/ResultsDir_random_cracks \
  --num_configs 100 --target_size 256 --mesh_cells 300

# 10 dense-crack 512x512 trajectories (10-24 cracks) for empirical transfer (Fig. 6)
python3 examples/run/gen_random_cracks.py \
  --output_dir examples/ResultsDir_random_cracks_512_dense10_24cracks \
  --num_configs 10 --target_size 512 --mesh_cells 300 --sensor_field_n 64
```

### 2. Production CNN2D-ConvGRU training and caches (Tables B.1-B.2, Figs. 4-6)

```bash
# Train the 251,619-parameter 3-branch CNN2D-ConvGRU baseline (defaults match Table B.2)
python3 machine_learning/ml/train_convgru.py \
  --data_root examples/ResultsDir_random_cracks \
  --output_dir machine_learning/results_convgru \
  --device cuda

# Build full-dataset physical-unit parity cache (Fig. 4d-f)
python3 machine_learning/ml/train_convgru.py \
  --plot_only --parity_overall_256_only --rebuild_parity_cache \
  --data_root examples/ResultsDir_random_cracks \
  --output_dir machine_learning/results_convgru --device cuda

# Build 6-row integral damage-ratio caches for 256x256 (Fig. 5d) and 512x512 (Fig. 6d)
python3 scripts/compute_damage_ratio.py --config config/figures.example.json --case 256 --device cuda
python3 scripts/compute_damage_ratio.py --config config/figures.example.json --case 512 --device cuda
```

### 3. Controlled benchmarks and timing (Tables 1-2, Tables C.1-C.3, Fig. C.1)

```bash
# Verify parameter budget (251,619 params) and baseline CLI alignment
python3 benchmark/verify_baseline_recipe.py

# Spatial and temporal matched-budget backbone suites (Table 1 and Table C.2)
python3 benchmark/train_suite.py --suite spatial --device cuda
python3 benchmark/train_suite.py --suite temporal --device cuda
python3 benchmark/aggregate_metrics.py

# Optimizer sweep comparing Adam, Muon, and SGD (Table C.1 and Fig. C.1)
python3 benchmark/train_dynamics_suite.py --study optimizers --optimizers adam,muon,sgd --device cuda
python3 benchmark/aggregate_training_dynamics.py

# Marginal CPU and GPU rollout timing vs archival FEM (Table 2)
python3 benchmark/rollout_speedup.py --cases 256 --device cpu --out_dir benchmark/results/rollout_speedup
python3 benchmark/rollout_speedup.py --cases 256 --device cuda --out_dir benchmark/results/rollout_speedup_gpu
```

### 4. Zero-shot sensitivity sweeps (Fig. 7, Section 3.4, Section 4)

```bash
python3 scripts/run_sensitivity.py --config config/figures.example.json --block sparse_single --out-json outputs/sensitivity/sensor_sparsity_single.json --device cpu
python3 scripts/run_sensitivity.py --config config/figures.example.json --block history_and_grid --out-json outputs/sensitivity/history_and_grid.json --device cpu
python3 scripts/run_sensitivity.py --config config/figures.example.json --block physical_scale --out-json outputs/sensitivity/physical_scale_transfer.json --device cpu
python3 scripts/run_sensitivity.py --config config/figures.example.json --block rollout_grids --out-json outputs/sensitivity/rollout_grids.json --device cpu
```

### 5. Export all tables and publication figures

```bash
# Export Tables 1, 2, C.1, C.2, and all inline quantitative diagnostics
python3 scripts/export_tables.py --config config/figures.example.json --out-dir outputs/tables

# Render all publication figures (Figs. 1, 2, 4, 5, 6, 7, and C.1)
python3 scripts/render_figures.py --config config/figures.example.json --figure all --out-dir outputs/figures

# Compile Fig. 3 (native 8.5 pt Latin Modern TikZ schematic)
pdflatex -output-directory outputs/figures src/visualization/schematics/cnn2d_convgru_schematic.tex

# Verify uniform figure fonts and zero text overlaps
python3 scripts/check_figure_layout.py --figures-dir outputs/figures
```

## Contact

Hanfeng Zhai, Department of Mechanical Engineering, Stanford University (`hzhai@stanford.edu`).

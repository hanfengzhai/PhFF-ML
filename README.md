# PhFF-ML: Phase-Field Fracture Inference with CNN2D-ConvGRU

This repository provides the finite-element fracture solver, three-branch convolutional recurrent model (`CNN2D-ConvGRU`), controlled architecture and optimizer benchmarks, zero-shot sensitivity suite, and figure/table reproduction scripts for measurement-conditioned phase-field fracture inference.

For a complete standalone technical guide with the architecture flowchart, core logic code blocks, step-by-step manuscript reproduction commands, and automated test diagnostics, read **[docs/code_report.pdf](docs/code_report.pdf)** ([Markdown summary](docs/code_report.md)).

## Physical problem and surrogate model

Brittle fracture is modeled on the unit square Ω = [-0.5, 0.5]² with a continuous damage variable φ(x, t) ∈ [0, 1] and displacement u = (u<sub>x</sub>, u<sub>y</sub>)<sup>T</sup>.
Reference trajectories minimize the Ambrosio-Tortorelli (AT2) energy functional with quadratic degradation g(φ) = (1 - φ)² and a volumetric-deviatoric tension-compression split solved in FEniCS on a 300 × 300 CG1 mesh.

At each load step k, three independent `CNN2D-ConvGRU` branches predict (φ<sub>k</sub>, u<sub>x,k</sub>, u<sub>y,k</sub>) from a 10-step field history (X<sub>k-10</sub>, …, X<sub>k-1</sub>) and coarse current-step displacement observations u<sub>k</sub><sup>c</sup> on a 32 × 32 grid (with current-step φ<sub>k</sub> withheld).
The φ branch minimizes normalized MSE on φ′ = φ + 1, while the u<sub>x</sub> and u<sub>y</sub> branches minimize a solid- and crack-interface weighted MSE using smooth sigmoid and exponential masks (τ = 1.5, β = 0.05, b = 0.05, γ<sub>int</sub> = 3.0).
Global damage progress is quantified through the integral damage ratio η(t) = ∑<sub>i</sub> φ<sub>i</sub>(t) / ∑<sub>i</sub> (1 - φ<sub>i</sub>(t)).

## Repository structure

The repository uses five top-level folders:

| Folder | Role |
| --- | --- |
| `configs/` | Shared JSON path manifest (`paths.json`) and benchmark suite configs (`spatial_suite.json`, `temporal_suite.json`, `training_dynamics_suite.json`) |
| `docs/` | Technical code report (`code_report.pdf`, `code_report.tex`, `code_report.md`) and vector architecture flowchart |
| `scripts/` | Runnable CLI entry points for FEniCS simulation, training, benchmarks, sensitivity sweeps, damage ratio, tables, figures, layout checks, and tests |
| `src/` | Reusable Python packages: `fem/` (FEniCS AT2 solver), `models/` (`CNN2D-ConvGRU` and backbones), `surrogate/` (schemas, operators, metrics, evaluator), `benchmark/` (suite runners and aggregators), and `visualization/` (publication renderers and TikZ schematics) |
| `tests/` | Automated unit, equation-parity, parameter-budget, table-export, overlap, and code-hygiene tests |

## Environment setup

Create a Conda environment with PyTorch, SciPy, Matplotlib, PyMuPDF, Pillow, tqdm, and PyVista (plus FEniCS if generating new finite-element trajectories from scratch):

```bash
conda create -n phff-ml python=3.11 numpy scipy matplotlib pillow tqdm pyvista pymupdf -y
conda activate phff-ml
pip install torch
```

Clone the repository and run the color-coded verification suite:

```bash
git clone https://github.com/hanfengzhai/PhFF-ML.git
cd PhFF-ML
python3 scripts/run_tests.py
```

## Reproducing manuscript results

### 1. Phase-field finite-element datasets (Table A.1, Fig. 1)

```bash
# Single-edge-notched tension (SENT) benchmark for Fig. 1
python3 scripts/simulate_slit.py --output_dir data/slit_crack

# 100 multi-crack 256x256 trajectories (75 training: 1-75, 25 report: 76-100)
python3 scripts/generate_cracks.py \
  --output_dir data/random_cracks_256 \
  --num_configs 100 --target_size 256 --mesh_cells 300

# 10 dense-crack 512x512 trajectories (10-24 cracks) for empirical transfer (Fig. 6)
python3 scripts/generate_cracks.py \
  --output_dir data/random_cracks_512_dense \
  --num_configs 10 --target_size 512 --mesh_cells 300 --sensor_field_n 64
```

### 2. Production CNN2D-ConvGRU training and caches (Tables B.1-B.2, Figs. 4-6)

```bash
# Train the 251,619-parameter 3-branch CNN2D-ConvGRU baseline (defaults match Table B.2)
python3 scripts/train_convgru.py \
  --data_root data/random_cracks_256 \
  --output_dir outputs/convgru \
  --device cuda

# Build full-dataset physical-unit parity cache (Fig. 4d-f)
python3 scripts/train_convgru.py \
  --plot_only --parity_overall_256_only --rebuild_parity_cache \
  --data_root data/random_cracks_256 \
  --output_dir outputs/convgru --device cuda

# Build 6-row integral damage-ratio caches for 256x256 (Fig. 5d) and 512x512 (Fig. 6d)
python3 scripts/compute_damage_ratio.py --config configs/paths.json --case 256 --device cuda
python3 scripts/compute_damage_ratio.py --config configs/paths.json --case 512 --device cuda
```

### 3. Controlled benchmarks and timing (Tables 1-2, Tables C.1-C.3, Fig. C.1)

```bash
# Verify parameter budget (251,619 params) and baseline CLI alignment
python3 scripts/run_benchmarks.py --task verify

# Spatial and temporal matched-budget backbone suites (Table 1 and Table C.2)
python3 scripts/run_benchmarks.py --task suites --suite spatial --device cuda
python3 scripts/run_benchmarks.py --task suites --suite temporal --device cuda
python3 scripts/run_benchmarks.py --task aggregate-suites

# Optimizer sweep comparing Adam, Muon, and SGD (Table C.1 and Fig. C.1)
python3 scripts/run_benchmarks.py --task dynamics --study optimizers --optimizers adam,muon,sgd --device cuda
python3 scripts/run_benchmarks.py --task aggregate-dynamics

# Marginal CPU and GPU rollout timing vs archival FEM (Table 2)
python3 scripts/run_benchmarks.py --task speedup --cases 256 --device cpu --out_dir outputs/benchmarks/rollout_speedup
python3 scripts/run_benchmarks.py --task speedup --cases 256 --device cuda --out_dir outputs/benchmarks/rollout_speedup_gpu
```

### 4. Zero-shot sensitivity sweeps (Fig. 7, Section 3.4, Section 4)

```bash
python3 scripts/run_sensitivity.py --config configs/paths.json --block sparse_single --out-json outputs/sensitivity/sensor_sparsity_single.json --device cpu
python3 scripts/run_sensitivity.py --config configs/paths.json --block history_and_grid --out-json outputs/sensitivity/history_and_grid.json --device cpu
python3 scripts/run_sensitivity.py --config configs/paths.json --block physical_scale --out-json outputs/sensitivity/physical_scale_transfer.json --device cpu
python3 scripts/run_sensitivity.py --config configs/paths.json --block rollout_grids --out-json outputs/sensitivity/rollout_grids.json --device cpu
```

### 5. Export all tables and publication figures

```bash
# Export Tables 1, 2, C.1, C.2, and all inline quantitative diagnostics
python3 scripts/export_tables.py --config configs/paths.json --out-dir outputs/tables

# Render all publication figures (Figs. 1, 2, 4, 5, 6, 7, and C.1)
python3 scripts/render_figures.py --config configs/paths.json --figure all --out-dir outputs/figures

# Compile Fig. 3 (native 8.5 pt Latin Modern TikZ schematic)
pdflatex -output-directory outputs/figures src/visualization/schematics/cnn2d_convgru_schematic.tex

# Verify uniform figure fonts and zero text overlaps
python3 scripts/check_figure_layout.py --figures-dir outputs/figures
```

## Contact

Hanfeng Zhai, Department of Mechanical Engineering, Stanford University (`hzhai@stanford.edu`).

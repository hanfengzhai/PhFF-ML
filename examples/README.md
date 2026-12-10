# Dataset Generation

Generate phase field fracture datasets with stress/strain/displacement data.

## Layout

| Path | Role |
|------|------|
| [`fracture_gen/`](fracture_gen/) | Python library: random cracks, VTU→npz, videos (plot style via [`src/plot_style.py`](../src/plot_style.py)) |
| [`run/`](run/) | Runnable CLI entry points (`gen_random_cracks.py`, `demo_fracture_sim.py`, `1/2/3_fracture_*_2D.py`, …) |
| [`src/`](src/) | Example-local library: `_bootstrap.py` (sys.path setup), `fracture_sim.py` (`FractureSimRunner`) |
| [`submit/`](submit/) | Bash: SLURM (`submit_gen_dat.sh`), demos, video regen |
| [`to_be_del/`](to_be_del/) | Archived 3D / legacy scripts |

No loose `.py`/`.sh` live in `examples/` root: Python is under `run/`, `src/`, or `fracture_gen/`; bash is under `submit/`.

---

## 🚀 Quick Start

### Interactive Mode (Recommended)

```bash
# Quick test (3 simulations)
./generate_dataset.sh --num-sims 3

# Default (10 simulations)
./generate_dataset.sh

# Production (50 simulations)
./generate_dataset.sh --num-sims 50
```

### Background Mode

```bash
nohup ./generate_dataset.sh --num-sims 20 > gen.log 2>&1 &
tail -f gen.log
```

### SLURM (if your cluster supports it)

```bash
sbatch generate_dataset.sh --num-sims 20
```

---

## 📊 Output

Each simulation generates VTU files with:
- **Phase field** (`phi`) - Crack indicator (0=intact, 1=fractured)
- **Stress tensor** (6 components) - σ_xx, σ_yy, σ_zz, σ_xy, σ_xz, σ_yz
- **Strain tensor** (6 components) - ε_xx, ε_yy, ε_zz, ε_xy, ε_xz, ε_yz
- **Displacement** (2 components) - u_x, u_y

**Output directory**: `dataset_geomaterial_crops/`

---

## ⚙️ Configuration Options

```bash
./generate_dataset.sh \
    --num-sims 20 \              # Number of simulations
    --output-dir my_dataset \    # Output directory
    --num-steps 100 \            # Timesteps per simulation
    --mesh-cells 40 \            # Mesh resolution
    --crop-size 100 \            # Crop size (pixels)
    --max-hours 2.0              # Timeout per simulation
```

### All Available Options

Run with `--help` to see all options:
```bash
python3 generate_geomat_dataset.py --help
```

Key parameters:
- `--gc`: Fracture energy (default: 0.001)
- `--lam`: Lamé parameter λ (default: 121.15)
- `--mu`: Lamé parameter μ (default: 80.77)
- `--min-dr`, `--max-dr`: Displacement rate range
- `--vtu-cap`: Max VTU files per simulation (default: 100)

---

## 🔍 Verification

Check generated dataset:

```bash
# List simulations
ls dataset_geomaterial_crops/

# Count VTU files
ls dataset_geomaterial_crops/sim_000/*.vtu | wc -l

# Verify stress data present
python3 << 'EOF'
import meshio
m = meshio.read('dataset_geomaterial_crops/sim_000/phi000000.vtu')
fields = list(m.point_data.keys())
print(f"Fields: {fields}")
assert 'sigma_xx' in fields, "Missing stress data!"
print("✓ Dataset has stress data!")
EOF
```

---

## 📁 Files

- **`submit/submit_gen_dat.sh`** - SLURM random-crack dataset generation
- **`run/gen_random_cracks.py`** - CLI for `fracture_gen/`
- **`submit/demo_frac_sim.sh`** - Run 2D fracture demos
- **`run/demo_slit_crack.py`** - SENT slit-crack phase-field demo (64-equivalent): F-u curve, phase/u_x/u_y snapshots, loading schematic (`submit/demo_slit_crack.sh`)
- **`run/data_gen_workflow.py`** - Geomaterial crop visualization

---

## 🐛 Troubleshooting

### MPI Errors on SLURM

If you get MPI initialization errors with `sbatch`, use **interactive mode** instead:

```bash
# Option 1: Run directly
./generate_dataset.sh --num-sims 3

# Option 2: Interactive SLURM session
srun --nodes=1 --ntasks=1 --cpus-per-task=4 --time=4:00:00 --pty bash
./generate_dataset.sh --num-sims 10
```

The script automatically disables MPI to avoid OpenMPI/SLURM conflicts.

### Long Running Jobs

Use `screen` or `tmux` for jobs that take hours:

```bash
screen -S dataset
./generate_dataset.sh --num-sims 50
# Detach: Ctrl+A, then D
# Reattach: screen -r dataset
```

### Check Progress

```bash
# Watch output
tail -f gen.log

# Count completed simulations
ls dataset_geomaterial_crops/ | grep sim_ | wc -l

# Check latest VTU files
ls -lht dataset_geomaterial_crops/sim_000/*.vtu | head
```

---

## 📈 Performance

- **Time per simulation**: ~30-60 seconds
- **Parallel**: Uses Python multiprocessing (all CPU cores)
- **Disk usage**: ~50-100 MB per simulation

**Example**: 20 simulations ≈ 10-20 minutes with 4 CPUs

---

## 🔗 Next Steps

After generating dataset:

```bash
cd ../machine_learning
./train_pipeline.sh
```

This will:
1. Preprocess VTU → stress images
2. Train GRU model on stress evolution
3. Save trained model

---

**For more details, see**:
- `../SLURM_USAGE.md` - SLURM-specific guide
- `../TROUBLESHOOTING.md` - Common issues
- `../README.md` - Project overview


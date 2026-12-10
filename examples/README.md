# Phase-Field Fracture Simulations (FEniCS)

This directory contains the variational AT2 phase-field finite-element simulation scripts used to generate the canonical single-edge-notched tension (SENT) benchmark and the randomized multi-crack datasets.

## Directory layout

| Path | Role |
| --- | --- |
| `fracture_gen/` | Random precrack generator, staggered FEniCS solver loop, and compact `.npz` field exporter |
| `run/demo_slit_crack.py` | Canonical SENT benchmark ($L = 1\,\mathrm{m}$, $a_0 = 0.5\,\mathrm{m}$) used in Fig. 1 |
| `run/gen_random_cracks.py` | CLI generating multi-crack trajectories (`step_data.npz` and `phase_evolution.npz`) |
| `run/1_fracture_slit_crack_2D.py` | Standalone 2D slit-crack demo |
| `run/2_fracture_sphere_hole_2D.py` | Standalone 2D circular-hole fracture demo |
| `run/3_fracture_geomat_pore_2D.py` | Standalone 2D geomaterial pore fracture demo |
| `src/fracture_sim.py` | Shared `FractureSimRunner` helper wrapping `src/frac_mech_utils.py` |

## Commands

```bash
# Canonical SENT benchmark (Fig. 1)
python3 examples/run/demo_slit_crack.py --output_dir examples/demo_slit_crack

# 100 multi-crack 256x256 trajectories (5-10 initial cracks, 300x300 CG1 mesh)
python3 examples/run/gen_random_cracks.py \
  --output_dir examples/ResultsDir_random_cracks \
  --num_configs 100 --target_size 256 --mesh_cells 300

# 10 dense-crack 512x512 trajectories (10-24 initial cracks, 300x300 CG1 mesh)
python3 examples/run/gen_random_cracks.py \
  --output_dir examples/ResultsDir_random_cracks_512_dense10_24cracks \
  --num_configs 10 --target_size 512 --mesh_cells 300 --sensor_field_n 64
```

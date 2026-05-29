# Phase-Field Fracture Modeling using Machine Learning

A FEniCS-based phase-field fracture solver for geomaterials, paired with a
ConvGRU surrogate that learns crack evolution from sparse displacement
measurements.

Phase-field formulation follows
[Hirshikesh et al.](https://doi.org/10.1016/j.compositesb.2019.04.003).

## Key question

Given a final fractured porous medium and boundary-displacement measurements,
can we recover the loading path and fracture history?

## Repository layout

| Folder | Purpose |
|--------|---------|
| `src/` | Shared library: plot style, FEniCS fracture solver, geometry/FEM helpers — see [`src/README.md`](src/README.md) |
| `examples/` | Demo simulations (slit cracks, holes, random pre-cracks, digital rocks) |
| `data_geomat/` | Digital-rock microstructure pre-processing |
| `machine_learning/` | CNN2D-ConvGRU surrogate for phase-field evolution — see [`machine_learning/README.md`](machine_learning/README.md) |
| `evaluations/` | Post-hoc analysis and figures |

## Quick start

```bash
# 1. Install (conda + FEniCS toolchain)
conda install -c conda-forge fenics mshr numpy matplotlib

# 2. Run a demo phase-field simulation
python3 examples/run/demo_fracture_sim.py

# 3. Generate a random-crack training set
python3 examples/run/gen_random_cracks.py

# 4. Train the ConvGRU surrogate (submit from machine_learning/)
cd machine_learning && sbatch submit/train_model.sh
```

## TODO

1. Multi-material 2D phase-field for geomaterials
2. Extend the fracture solver to 3D
3. Linear elasticity for homogenised shear / bulk moduli
4. Gassmann fluid-saturation case on digital rocks
5. Permeability estimation on digital rocks
6. Vp / Vs anisotropy case
7. Mesh-size and element-order convergence study

## Contact

**Hanfeng Zhai** — Department of Mechanical Engineering, Stanford University
— `hzhai@stanford.edu`

## References

- FEniCS Project: <https://fenicsproject.org/>
- Martínez-Pañeda, E., et al.
  [Phase-field fracture implementation in FEniCS](https://www.empaneda.com/codes/#:~:text=PHASE%20FIELD%20FRACTURE%20IMPLEMENTATION,(.zip%20file))

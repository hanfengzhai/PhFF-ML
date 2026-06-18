# Phase-Field Fracture Modeling using Machine Learning

A FEniCS-based phase-field fracture solver for geomaterials, paired with a
CNN2D–ConvGRU surrogate that learns crack evolution from sparse displacement
measurements.

Phase-field formulation follows
[Hirshikesh et al.](https://doi.org/10.1016/j.compositesb.2019.04.003).

## Physical problem

Brittle fracture in a porous or pre-cracked solid is modeled with a **phase-field**
damage variable $\phi(\mathbf{x},t)\in[0,1]$: $\phi=0$ is intact material and
$\phi\to1$ a fully developed crack. On a square domain $\Omega$ under increasing
boundary displacement, cracks nucleate, propagate, branch, and coalesce. The
reference physics minimizes an Ambrosio–Tortorelli (AT2) energy with elastic
degradation $g(\phi)=(1-\phi)^2$:

$$\Psi(\mathbf{u},\phi) = \int_{\Omega} (1-\phi)^2\,\psi(\mathbf{u})\,\mathrm{d}\Omega + G_c \int_{\Omega} \left( \frac{1}{2\ell}\,\phi^2 + \frac{\ell}{2}\,|\nabla\phi|^2 \right) \mathrm{d}\Omega$$

where $G_c$ is the critical fracture energy, $\ell$ the regularization length, and
$\psi(\mathbf{u})$ a tension-type elastic energy density (no damage under
compression). Irreversibility is enforced by a history field

$$H(\mathbf{x},t) = \max_{\tau \le t} \psi\big(\mathbf{u}(\mathbf{x},\tau)\big)$$

which prevents crack healing. At each quasi-static load step, a **staggered FEM
solve** alternates the displacement and phase-field weak forms until convergence,
then exports rasterized $\phi$, $u_x$, and $u_y$ on a uniform grid—these
trajectories form the training data.

## Machine-learning surrogate

Full FEM rollouts are accurate but expensive to repeat for many crack layouts or
load paths. We learn a one-step map

$$\big(\hat{\phi}_{k+1},\,\hat{u}_{x,k+1},\,\hat{u}_{y,k+1}\big) = f_\theta\!\left(\mathcal{T}_k,\;\mathbf{u}^{\mathrm{sparse}}_k\right)$$

where $\mathcal{T}_k$ is a **10-step history** of past fields and
$\mathbf{u}^{\mathrm{sparse}}_k$ is the present displacement downsampled to a
$32\times32$ sensor grid (then upsampled), mimicking sparse DIC or strain-gauge
data. The current $\phi_k$ is **masked out** at inference.

Three independent **CNN2D–ConvGRU** networks (one each for $\phi$, $u_x$, $u_y$)
encode each frame, propagate features through a convolutional GRU, and decode the
next full-resolution field. Fields are shifted/normalized to $[1,2]$ via
$\phi'=\phi+1$ and per-step displacement scaling. Training minimizes

$$\mathcal{L}_\phi = \big\lVert \hat{\phi}' - \phi' \big\rVert_2^2, \qquad \mathcal{L}_u = w_s\,\lVert\hat{\mathbf{u}}-\mathbf{u}\rVert^2 + \gamma_{\mathrm{frac}}\,\langle f(\phi')\,(\hat{\mathbf{u}}-\bar{u})^2\rangle$$

with soft masks derived from $\phi'$ so open cracks carry no spurious
displacement. At deployment, predictions are rolled out **autoregressively**:
each $(\hat{\phi}_{k+1},\hat{\mathbf{u}}_{k+1})$ feeds $\mathcal{T}_{k+1}$ for
the next load step without calling the variational solver. Global fracture
progress is tracked by the damage ratio

$$\eta(t)=\frac{\sum_{\mathbf{x}\in\Omega}\phi(\mathbf{x},t)}{\sum_{\mathbf{x}\in\Omega}\bigl(1-\phi(\mathbf{x},t)\bigr)}$$

The networks are fully convolutional (same weights at $256\times256$ and
$512\times512$) and trained in stages on FEniCS ensembles
(`examples/ResultsDir_*`): phase field, then displacement, then joint
fine-tuning.

Details: [`machine_learning/README.md`](machine_learning/README.md). Paper:
[`doc/paper/main.tex`](doc/paper/main.tex).

## Key question

Given a fractured porous medium and boundary-displacement measurements, can we
recover the loading path and fracture history without re-running the full
phase-field FEM at every step?

## Repository layout

| Folder | Purpose |
|--------|---------|
| `src/` | Shared library: plot style, FEniCS fracture solver, geometry/FEM helpers — [`src/README.md`](src/README.md) |
| `examples/` | Demo simulations (slit cracks, holes, random pre-cracks, digital rocks) |
| `data_geomat/` | Digital-rock microstructure pre-processing |
| `machine_learning/` | CNN2D–ConvGRU surrogate — [`machine_learning/README.md`](machine_learning/README.md) |
| `doc/` | Paper (`doc/paper/`), coding principles, cluster run guides (`doc/instructions/`) |
| `evaluations/` | Post-hoc homogenization and effective-property analysis |

## Quick start

```bash
# 1. Install (conda + FEniCS toolchain)
conda install -c conda-forge fenics mshr numpy matplotlib

# 2. Run a demo phase-field simulation
python3 examples/run/demo_fracture_sim.py

# 3. Generate a random-crack training set
python3 examples/run/gen_random_cracks.py

# 4. Train the ConvGRU surrogate (from machine_learning/)
cd machine_learning && sbatch submit/mc3/train_model.sh
```

Cluster-specific steps: [`doc/instructions/mc3.md`](doc/instructions/mc3.md),
[`doc/instructions/sherlock.md`](doc/instructions/sherlock.md),
[`doc/instructions/marlowe.md`](doc/instructions/marlowe.md).

## Contact

**Hanfeng Zhai** — Department of Mechanical Engineering, Stanford University —
`hzhai@stanford.edu`

## References

- FEniCS Project: <https://fenicsproject.org/>
- Martínez-Pañeda, E., et al.
  [Phase-field fracture implementation in FEniCS](https://www.empaneda.com/codes/)

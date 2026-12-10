# Code Refactor Report

## Goal and scope

During the recent paper edits, the active surrogate and plotting scripts in `PhFF-ML` grew quickly and picked up a few structural problems.
Every CLI script held hard-coded account paths, so running the same workflow in another directory broke unless we edited the files by hand.
Two evaluation scripts also copied the same model loader, sensor code, and metric loops, which let small math errors slip away from the paper equations.
To fix these problems in Round 1, we moved all shared math into a new `src/surrogate/` package and deleted the duplicate scripts.
We then matched every loss and metric formula to the paper and added an automated test and figure check suite.
All edits stay inside `PhFF-ML`, so the saved checkpoints and finite-element archives remain untouched until you review this round.

## Key changes

Before touching individual scripts, we split the code into clear layers so each file has one job.
The table below links each problem we found to the updated file and states why we made the change.

| Problem found | Updated files | Why we changed it |
| --- | --- | --- |
| Account paths hard-coded in CLI scripts | `config/figures.example.json`, `src/surrogate/schema.py` | Reads paths from a JSON config file or environment variables on any machine |
| Fixed field keys and silent scale fallback | `src/surrogate/schema.py`, `src/surrogate/evaluator.py` | Loads fields from a config schema and raises an error if saved scale metadata is missing |
| Fine-tuning loss used squared Gaussian decay | `src/surrogate/operators.py`, `scripts/finetune_sparse_sensors.py` | Matches paper Eqs. (10) and (11) with Laplace interface decay and weighted sum division |
| Rollout damage ratio used mean φ | `src/surrogate/metrics.py`, `src/surrogate/evaluator.py` | Matches paper Eq. (12) using η = Σφ / Σ(1 − φ) |
| Duplicate eval scripts and cross-script imports | `scripts/run_sensitivity.py`, `src/surrogate/` | Removes two extra scripts and stops fine-tuning from importing CLI files |
| Weird manuscript or reviewer labels in code | `src/visualization/sensitivity_summary.py`, `scripts/render_figures.py`, `src/surrogate/evaluator.py` | Renames `paper/*`, `fig1_*`, `c1`/`c3`/`c4`/`stage2`, and shorthand names to intuitive domain terms |
| Top-level `pyvista` import broke headless plots | `src/visualization/domain_overview.py` | Loads `pyvista` only when reading VTU files so plotting tools import anywhere |
| Missing overlap, table, and Appendix checks | `src/visualization/style.py`, `scripts/check_figure_layout.py` | Saves opaque 8-bit RGB PNGs and checks figure fonts, text overlaps, table size, and Appendix labels |
| `def main()` wrappers hid variables in scripts | `scripts/*.py` | Runs scripts directly under `if __name__ == "__main__":` for interactive `python -i` debugging |

## Core code logic

Each updated module keeps its main logic short and easy to follow.
The four code blocks below trace how trajectories enter the code, run through sensor and loss operators, compute shared metrics, and pass through figure export checks.

### Field and path configs

Baking array keys like `"phase_field"` or local paths into loops locks the code to one dataset and one account.
To remove that lock-in, `StateSpec` loads any scalar and vector fields from metadata, while `PathManifest` reads external folders from a JSON file or environment variables.

```python
# src/surrogate/schema.py
@dataclass(frozen=True)
class StateSpec:
    fields: Tuple[FieldSpec, ...]
    scalar_field_name: str = "phi"
    vector_field_names: Tuple[str, ...] = ("ux", "uy")

    def load_trajectory(self, npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
        scalar_spec = self.scalar_spec()
        with np.load(npz_path) as archive:
            scalar = np.nan_to_num(np.asarray(archive[scalar_spec.npz_key], dtype=np.float32))
            if scalar_spec.clip_bounds is not None:
                scalar = np.clip(scalar, *scalar_spec.clip_bounds)
            vecs = []
            for vspec in self.vector_specs():
                arr = np.asarray(archive[vspec.npz_key], dtype=np.float32)
                if vspec.component_index is not None:
                    arr = arr[:, vspec.component_index]
                vecs.append(np.nan_to_num(arr))
        vector = np.stack(vecs, axis=1)
        t_len = min(scalar.shape[0], vector.shape[0])
        return scalar[:t_len], vector[:t_len]
```

This design lets our unit suite test the loader on a separate temperature and 3D velocity file, showing that no fracture names live inside the core data path.
Once loaded, those trajectory arrays pass straight into the shared sensor and loss operators.

### Sensors and masked loss

Evaluation and fine-tuning both rely on the same sparse sensor operator and the same masked displacement loss.
Before this refactor, `scripts/finetune_sparse_sensors.py` imported helper functions from another CLI script and used a squared Gaussian weight with an unweighted mean.
In `src/surrogate/operators.py`, one sensor function solves the thin-plate-spline RBF weights once per trajectory, and one loss function matches paper Eqs. (10) and (11) directly.

```python
# src/surrogate/operators.py
def compute_mask_weights(phi_shift: torch.Tensor, mask_spec: MaskLossSpec):
    """Solid mask w_s and Laplace crack-interface weight w_int (paper Eq. 10)."""
    w_s = torch.sigmoid((mask_spec.tau - phi_shift) / max(mask_spec.beta, 1e-6))
    w_int = torch.exp(-torch.abs(phi_shift - mask_spec.tau) / max(mask_spec.b, 1e-6))
    return w_s, w_int

def masked_vector_loss(pred_u: torch.Tensor, true_u: torch.Tensor,
                       phi_shift: torch.Tensor, mask_spec: MaskLossSpec):
    """Weighted normalized displacement MSE (paper Eq. 11)."""
    w_s, w_int = compute_mask_weights(phi_shift, mask_spec)
    weight = (w_s + mask_spec.gamma_int * w_int).unsqueeze(1).expand_as(pred_u)
    return torch.sum(weight * (pred_u - true_u) ** 2) / torch.clamp(torch.sum(weight), min=mask_spec.eps)
```

Because `MaskLossSpec.from_train_config(cfg)` reads `τ`, `β`, `b`, and `γ_int` from `train_config.json`, training and fine-tuning now use the exact same weights.
Every model output then moves into one shared metrics file so plots and tables stay consistent.

### Shared evaluation metrics

Earlier files kept two copies of `R²`, and the sequential rollout code estimated the integral damage ratio from the plain spatial mean of `φ`.
Paper Eq. (12) defines that ratio as total damaged area divided by total intact area, which pulls away from the plain mean as cracks grow wide.
Putting all score functions in `src/surrogate/metrics.py` gives `src/surrogate/evaluator.py` and `src/visualization/training_diagnostics.py` one shared source of truth.

```python
# src/surrogate/metrics.py
def compute_integral_damage_ratio(phi: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute integral damage ratio eta(t) = sum(phi) / sum(1 - phi) (paper Eq. 12)."""
    arr = np.clip(np.asarray(phi, dtype=np.float64), 0.0, 1.0)
    spatial_axes = (-2, -1) if arr.ndim >= 2 else None
    damaged = np.sum(arr, axis=spatial_axes)
    intact = np.sum(1.0 - arr, axis=spatial_axes)
    return damaged / np.maximum(intact, eps)
```

Each trajectory summary also records the three worst cases along with mean, median, and spread, so hard failure regimes stay visible.
After evaluation finishes, the figure utilities turn those outputs into print-ready plots and check them automatically.

### Figure export and checks

Paper figures must share one Computer Modern font size (`8.50 ± 0.15 pt`), show zero text overlaps, and save opaque 8-bit RGB PNGs for fast TeX builds.
To keep those rules automatic, `save_locked_width` locks the canvas width and strips alpha channels from PNGs, while `scripts/check_figure_layout.py` checks vector fonts, text ink boxes, table sizes, and Appendix counters together.

```python
# scripts/check_figure_layout.py
def _line_ink_bbox(line):
    """Clamp wide Computer Modern math symbol descenders to true glyph ink height."""
    raw_spans = [sp for sp in line.get("spans", []) if sp["text"].strip()]
    spans = [
        sp for sp in raw_spans
        if not sp["font"].split("+")[-1].startswith(("Cmex", "LMMathExtension"))
    ] or raw_spans
    horiz = abs(line.get("dir", (1.0, 0.0))[0]) >= abs(line.get("dir", (1.0, 0.0))[1])
    xs0, ys0, xs1, ys1 = [], [], [], []
    for sp in spans:
        x0, y0, x1, y1 = sp["bbox"]
        if sp["font"].split("+")[-1].startswith(("Cmsy", "CMSY", "Cmex", "LMMathExtension")):
            cap = 1.05 * sp["size"]
            y1 = min(y1, y0 + cap) if horiz else y1
            x1 = x1 if horiz else min(x1, x0 + cap)
        xs0.append(x0)
        ys0.append(y0)
        xs1.append(x1)
        ys1.append(y1)
    return min(xs0), min(ys0), max(xs1), max(ys1)
```

Every standalone script in `scripts/` also puts its top-level run block directly inside `if __name__ == "__main__":`, so `python -i` keeps loaded models, paths, and results open for live inspection.
That direct layout also made it quick to spot and fix a sibling `src/` package clash when loading the saved ConvGRU checkpoint during cluster testing.

## Cluster tests

We synced the updated repo to the Slurm compute cluster and ran five tests on a compute node with Python 3.11.7 so no code ran on the local laptop.
All five stages passed on the live paper files and pretrained checkpoint, showing that both new math checks and existing workflows hold up.

| Test stage | Target checked | Result | Verdict |
| --- | --- | --- | --- |
| Bytecode compile | `py_compile` across `src/`, `scripts/`, `tests/` | Zero syntax errors | Pass |
| Unit and naming suite | `pytest -v tests/test_surrogate_pipeline.py` | 11/11 tests passed (paths, math, RGB, overlap, naming) | Pass |
| Live paper gate | `scripts/check_figure_layout.py` on `main_revise.tex` and `.pdf` | 8/8 figures (`8.48–8.50 pt`), 8/8 tables (`9.96 pt`), 0 Appendix issues | Pass |
| Live figure render | `scripts/render_figures.py --figure sensitivity_summary` | Locked width `825.88 pt`, opaque RGB PNG (`3441 × 2827`), visually clean | Pass |
| Live checkpoint run | `eval_single_step_suite` on unseen case 77 (3 steps, 4 CPUs) | `R²(φ) = 0.9999`, `R²(u_x) = 0.9990`, `R²(u_y) = 0.9997`, `IoU = 0.9969` (`11.1 s`) | Pass |

Running those live tests also caught three real bugs that we fixed right away.
We made `pyvista` load on demand in `domain_overview.py`, bridged the sibling `src/` path in `load_surrogate_model`, and fixed a space-dropping bug in the PDF table caption matcher.

## Open items

Nothing is committed or pushed to `PhFF-ML` yet so you can inspect the refactored layout and this report first.
The older FEniCS and legacy ML folders (`src/*_utils.py`, `evaluations/`, `machine_learning/`) stayed untouched in Round 1 and can be cleaned up in Round 2 if you want them brought into the same layout.
Once you give the go-ahead, I can print the ready-to-paste `git add`, `git commit`, and `git push` commands (or run the commit and push if you ask).

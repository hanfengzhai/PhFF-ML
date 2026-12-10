# PhFF-ML Coding Report

## Overview

The `PhFF-ML` codebase predicts coupled phase-field fracture fields (`φ`, `u_x`, `u_y`) from a short state history and sparse current-step displacement sensors.
To keep experiments easy to run and extend, the repository separates reusable math from command-line scripts and external file paths.
Core schemas, sensor operators, loss functions, metrics, and evaluators live inside `src/surrogate/`, while publication plotting lives in `src/visualization/`.
Thin scripts in `scripts/` connect those libraries to JSON path manifests in `config/` and automated tests in `tests/`.

| File or package | Role in codebase |
| --- | --- |
| `config/figures.example.json` | Template JSON manifest for dataset, checkpoint, sensitivity, and output paths |
| `src/surrogate/schema.py` | Declarative `FieldSpec`, `StateSpec`, `MaskLossSpec`, `SensorSpec`, and `PathManifest` |
| `src/surrogate/operators.py` | Step scaling, sensor sampling and TPS-RBF interpolation, window packing, and masked loss |
| `src/surrogate/metrics.py` | Shared `R²`, RMSE, crack-band IoU and Dice, integral damage ratio `η`, and tail summary |
| `src/surrogate/evaluator.py` | Checkpoint loader, `SparseSensorDataset`, single-step, rollout, and scale-transfer suites |
| `src/visualization/style.py` | Uniform 15 pt Computer Modern styling, locked PDF width export, and opaque RGB PNG saver |
| `src/visualization/*.py` | Modular renderers for domain overview, workflow, training parity, sensitivity, and field results |
| `scripts/run_sensitivity.py` | Interactive CLI running sensor sparsity, noise, history-window, rollout, and resolution suites |
| `scripts/finetune_sparse_sensors.py` | Interactive CLI for sparse-sensor fine-tuning with solid and crack-interface mask weights |
| `scripts/render_figures.py` | Unified figure CLI driven by JSON manifests and optional CLI path overrides |
| `scripts/check_figure_layout.py` | PyMuPDF gate checking figure fonts, text overlaps, table sizes, and Appendix float counters |
| `tests/test_surrogate_pipeline.py` | Automated unit, equation-parity, RGB export, overlap-detection, and code-naming suite |

## Data flow

Every evaluation, fine-tuning, and plotting run follows four stages:

1. **Load state:** `PathManifest` resolves external folders and `StateSpec` loads clean scalar and vector trajectory arrays from `.npz` archives.
2. **Sense and pack:** `apply_sensor_operator` subsamples displacements, adds optional Gaussian noise, reconstructs coarse inputs (grid bilinear or TPS-RBF), and packs conditioning windows with current-step `φ` withheld.
3. **Surrogate:** The three-branch CNN2D-ConvGRU predicts full fields trained with MSE on `φ'` and masked displacement loss on `(u_x, u_y)`.
4. **Score and plot:** Shared metric functions compute field scores, tail bounds, and `η(t)`, while `src/visualization/` exports locked-width PDFs and opaque RGB PNGs verified by `scripts/check_figure_layout.py`.

## Core code logic

### Field and path configs

`StateSpec` describes every physical field via `FieldSpec` metadata and loads trajectories dynamically, so no dataset keys or user paths live inside core loops.

```python
# src/surrogate/schema.py
@dataclass(frozen=True)
class StateSpec:
    fields: Tuple[FieldSpec, ...]
    scalar_field_name: str = "phi"
    vector_field_names: Tuple[str, ...] = ("ux", "uy")

    def load_trajectory(self, npz_path):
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

### Sensor operators and packing

For boundary and scattered point layouts, `apply_sensor_operator` solves the thin-plate-spline RBF basis matrix once against an identity matrix and applies it to all `T` timesteps in one tensor contraction.

```python
# src/surrogate/operators.py
rbf = RBFInterpolator(pts_norm, np.eye(len(coords)), kernel="thin_plate_spline", degree=1, smoothing=1e-4)
basis = rbf(query).astype(np.float32)  # (H * W, N_s)
sampled = vector_field[:, :, iy, ix].copy()  # (T, C, N_s)
if sensor_spec.noise_std > 0.0:
    sampled += rng.normal(0.0, sensor_spec.noise_std, size=sampled.shape).astype(np.float32)
s_k_sensor = np.maximum(np.max(np.linalg.norm(sampled, axis=1), axis=-1), 1e-12).astype(np.float32)
recon = np.einsum("tcn,mn->tcm", sampled, basis).reshape(t_len, n_comp, h, w).astype(np.float32)
```

### Masked displacement loss

`compute_mask_weights` combines a smooth sigmoid solid mask `w_s` with a Laplace exponential crack-interface weight `w_int`, and `masked_vector_loss` computes their normalized weighted mean-squared error.

```python
# src/surrogate/operators.py
def compute_mask_weights(phi_shift, mask_spec):
    w_s = torch.sigmoid((mask_spec.tau - phi_shift) / max(mask_spec.beta, 1e-6))
    w_int = torch.exp(-torch.abs(phi_shift - mask_spec.tau) / max(mask_spec.b, 1e-6))
    return w_s, w_int

def masked_vector_loss(pred_u, true_u, phi_shift, mask_spec):
    w_s, w_int = compute_mask_weights(phi_shift, mask_spec)
    weight = (w_s + mask_spec.gamma_int * w_int).unsqueeze(1).expand_as(pred_u)
    numerator = torch.sum(weight * (pred_u - true_u) ** 2)
    denominator = torch.clamp(torch.sum(weight), min=mask_spec.eps)
    return numerator / denominator
```

### Evaluation and metrics

`src/surrogate/metrics.py` holds the single source of truth for `R²`, RMSE, crack-band IoU/Dice, worst-case tail aggregation, and the integral damage ratio `η(t) = Σφ_i(t) / Σ(1 − φ_i(t))`.

```python
# src/surrogate/metrics.py
def compute_integral_damage_ratio(phi, eps=1e-12):
    arr = np.clip(np.asarray(phi, dtype=np.float64), 0.0, 1.0)
    spatial_axes = (-2, -1) if arr.ndim >= 2 else None
    damaged = np.sum(arr, axis=spatial_axes)
    intact = np.sum(1.0 - arr, axis=spatial_axes)
    return damaged / np.maximum(intact, eps)
```

### Figure export and checks

`save_locked_width` locks each figure canvas width so 15 pt Computer Modern renders at 8.50 pt in LaTeX and strips PNG alpha channels to opaque 8-bit RGB, while `scripts/check_figure_layout.py` checks vector fonts, text ink boxes, table sizes, and Appendix counters.

## Usage and tests

Standalone scripts run directly under `if __name__ == "__main__":` (no `def main()`), keeping variables open for interactive `python -i` inspection.
See [coding_report.pdf](coding_report.pdf) for the formatted PDF version of this report.

| Check stage | Target checked | Measured result | Status |
| --- | --- | --- | --- |
| Bytecode compile | `py_compile` on `src/`, `scripts/`, `tests/` | Zero syntax errors | Pass |
| Unit and naming suite | `pytest -v tests/test_surrogate_pipeline.py` | 11/11 tests passed in 3.64 s | Pass |
| Live layout check | `check_figure_layout.py` on `main_revise.tex` and `.pdf` | 8/8 figures (8.48–8.50 pt), 8/8 tables (9.96 pt), 0 Appendix issues | Pass |
| Live figure render | `render_figures.py --figure sensitivity_summary` | Locked width 825.88 pt, opaque RGB PNG (3441 × 2827) | Pass |
| Live checkpoint run | `eval_single_step_suite` on unseen case 77 (3 steps, 4 CPUs) | `R²(φ)=0.9999`, `R²(u_x)=0.9990`, `R²(u_y)=0.9997`, `IoU=0.9969` (7.5 s) | Pass |

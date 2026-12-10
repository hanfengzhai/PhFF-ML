# CNN2D-ConvGRU Fracture Surrogate

This package trains and evaluates the three-branch convolutional recurrent surrogate (`PhiConvGRUDispModel`) predicting shifted phase-field damage $\phi' = \phi + 1$ and normalized displacements $(\widetilde{u}_x, \widetilde{u}_y)$ on $[1, 2]$ from a 10-step history window and coarse current-step displacement observations.

## Module layout

| File | Role |
| --- | --- |
| `ml/train_convgru.py` | Three-branch `PhiConvGRUDispModel`, staged 30/60/10 training loop, checkpointing, and parity cache generation |
| `ml/dataset_phase_disp.py` | `PhaseDispDataset` loader, bilinear coarse sensing, and per-step displacement scaling |
| `ml/models/cnn2d_convgru.py` | Fully convolutional 2D encoder, $3 \times 3$ ConvGRU cell ($C_h = 32$), and transposed-convolution decoder |
| `ml/models/seq2one_factory.py` | Backbone factory registering all spatial and temporal benchmark models |
| `ml/optimizer_factory.py` | Optimizer factory supporting Adam, Muon, SGD, and other standard optimizers |
| `ml/param_budget.py` | Automated hidden-width solver matching backbone capacity within $\pm 5\%$ of 251,619 parameters |
| `ml/metrics.py` | Per-trajectory $R^2$ and MAPE metrics exported to `metrics.json` |
| `ml/plot_diagnostics.py` | Training-time diagnostic plotting helpers |

## Training and cache generation

Default CLI flags in `ml/train_convgru.py` match the reported production configuration (configs 1-75 training, configs 76-100 reporting, Adam at $10^{-3}$, batch size 2, 30/60/10 staged schedule, sigmoid solid mask with $\tau = 1.5$, $\beta = 0.05$, $b = 0.05$, $\gamma_{\mathrm{int}} = 3.0$, and $\lambda_{\mathrm{phys}} = 0$):

```bash
python3 machine_learning/ml/train_convgru.py \
  --data_root examples/ResultsDir_random_cracks \
  --output_dir machine_learning/results_convgru \
  --device cuda
```

To rebuild the full physical-unit parity cache (`parity_overall_256_cache.npz`) from a trained checkpoint:

```bash
python3 machine_learning/ml/train_convgru.py \
  --plot_only --parity_overall_256_only --rebuild_parity_cache \
  --data_root examples/ResultsDir_random_cracks \
  --output_dir machine_learning/results_convgru \
  --device cuda
```

# CNN2D-ConvGRU Fracture Surrogate

This package trains and evaluates the three-branch convolutional recurrent surrogate (`PhiConvGRUDispModel`) predicting shifted phase-field damage φ′ = φ + 1 and normalized displacements (u<sub>x</sub>, u<sub>y</sub>) scaled to [1, 2] from a 10-step history window and coarse current-step displacement observations.

## Module layout

| File | Role |
| --- | --- |
| `ml/train_convgru.py` | Three-branch `PhiConvGRUDispModel`, staged 30/60/10 training loop, checkpointing, and parity cache generation |
| `ml/dataset_phase_disp.py` | `PhaseDispDataset` loader, bilinear coarse sensing, and per-step displacement scaling |
| `ml/models/cnn2d_convgru.py` | Fully convolutional 2D encoder, 3 × 3 ConvGRU cell (C<sub>h</sub> = 32), and transposed-convolution decoder |
| `ml/models/seq2one_factory.py` | Backbone factory registering all spatial and temporal benchmark models |
| `ml/optimizer_factory.py` | Optimizer factory supporting Adam, Muon, SGD, and other standard optimizers |
| `ml/param_budget.py` | Automated hidden-width solver matching backbone capacity within ±5% of 251,619 parameters |
| `ml/metrics.py` | Per-trajectory R² and MAPE metrics exported to `metrics.json` |
| `ml/plot_diagnostics.py` | Training-time diagnostic plotting helpers |

## Training and cache generation

Default CLI flags in `ml/train_convgru.py` match the reported production configuration (configs 1-75 training, configs 76-100 reporting, Adam at 10<sup>-3</sup>, batch size 2, 30/60/10 staged schedule, sigmoid solid mask with τ = 1.5, β = 0.05, b = 0.05, γ<sub>int</sub> = 3.0, and λ<sub>phys</sub> = 0):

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

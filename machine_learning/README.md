# Learning Phase-Field Crack Evolution with CNN2D-ConvGRU

Train a small spatiotemporal neural network to jointly predict the next-step
phase field `φ(x, y, t) ∈ [0, 1]` **and** the next-step displacement
components `(u_x, u_y)` from a short history of (sparse) measured displacement
plus past phase fields.

The setup mirrors what a Digital Image Correlation (DIC) experiment provides:
the network sees only the surface displacement on a coarse sensor grid plus
the recent history of the crack pattern, and is asked to forecast the
high-resolution next snapshot — both the crack itself and the displacement
field that drives it.

## Current model (2026 update)

The active displacement pipeline in `ml/train_convgru.py` is now:

- Three independent `CNN2D_ConvGRU` networks run in parallel:
  - `phi` network predicts `phi'`.
  - `ux` network predicts normalized `u_x`.
  - `uy` network predicts normalized `u_y`.
- The `phi` prediction branch is kept unchanged from the previous setup.
- The displacement networks now ingest full `[u_x, u_y, phi]` history, plus
  sparse current-step displacement measurement.
- Mask-aware enforcement keeps fractured-region displacement near zero physical value
  (which corresponds to normalized midpoint `1.5`).
- Per-step displacement normalization factors are saved to `norm_cache_per_step.npz`.

Recommended launcher:

```bash
cd machine_learning && sbatch submit/mc3/train_model.sh
```

The active training path uses three independent `CNN2D_ConvGRU` heads (φ, u_x, u_y).
See [`doc/instructions/train_convgru.md`](../doc/instructions/train_convgru.md) for Sherlock/Marlowe.

## What the model learns

For a target time step `k` in a single simulation:

- **`phi` network input** (`x_phi`, length `seq_len + 1`):
  - Previous `seq_len` steps: `[|u|_sparse, φ']`
  - Current step `k`: `[|u|_sparse_k, 0]`
- **`ux`/`uy` network input** (`x_disp`, length `seq_len + 1`):
  - Previous `seq_len` steps: `[u_x_norm, u_y_norm, φ']`
  - Current step `k`: `[u_x_sparse_norm, u_y_sparse_norm, 0]`
- **Targets** (three channels at full resolution):
  - `φ'_k ∈ [1, 2]`
  - `u_x_k_norm ∈ [1, 2]`
  - `u_y_k_norm ∈ [1, 2]`

Here `φ' = φ + 1`. Displacement normalisation is done per-step with
`u_k_max = max_ij sqrt(u_x^2 + u_y^2)`:

- `u_x_norm = clip(u_x/u_k_max, -1, 1) * 0.5 + 1.5`
- `u_y_norm = clip(u_y/u_k_max, -1, 1) * 0.5 + 1.5`

At evaluation time predictions are clamped to valid ranges and displacement is
de-normalized using the saved per-step factors from `norm_cache_per_step.npz`.

## Pipeline at a glance

```
random_cracks simulator                CNN2D-ConvGRU trainer / evaluator
(examples/run/gen_random_cracks.py)     (machine_learning/ml/...)
        │                                          │
        ▼                                          │
examples/ResultsDir_random_cracks/                 │
└── config_XXX/                                    │
    ├── step_data.npz       (phase_field, displacement, ...)
    ├── phase_evolution.npz                        │
    ├── *.mp4 (visualisations)                     │
    │                                              ▼
    └─── PhaseDispDataset → CNN2D_ConvGRU → results_convgru/
                                            ├── models/best_convgru.pth
                                            ├── loss_plot.png
                                            ├── parity_plot_{phi,ux,uy}.png
                                            ├── field_comparison_{phi,ux,uy}_config_*.png
                                            ├── train_losses.json
                                            ├── train_config.json
                                            └── norm_cache.json
```

## Directory layout

```
machine_learning/
├── README.md
├── submit/                   # Bash entrypoints (run from machine_learning/)
│   ├── mc3/ sherlock/ marlowe/   # cluster SBATCH wrappers
│   ├── common/                   # shared job bodies
│   └── plot_only_256_parity.sh   # fast cached parity replot (local bash)
├── ml/                       # Python (PYTHONPATH=ml or python3 ml/...)
│   ├── train_convgru.py      # Training loop, plot_only orchestration
│   ├── dataset_phase_disp.py # PhaseDispDataset + displacement normalisation
│   ├── plot_diagnostics.py   # Loss/parity/field comparison (uses ``src.plot_style``)
│   ├── models/
│   │   └── cnn2d_convgru.py
│   └── to_be_del/            # archived legacy trainers
├── data_process/             # VTU / preprocessing helpers
├── results_convgru/          # Training outputs (created on first run)
└── bash_logs/
```

All shell scripts are written so that you submit / launch them **from the
`machine_learning/` directory**:

```bash
cd machine_learning
sbatch submit/mc3/train_model.sh
```

The script auto-resolves `machine_learning/` regardless of where it was
launched, so all relative paths (`ml/`, `../examples/...`, `results_convgru/`,
`bash_logs/`) work uniformly.

## Quick start

### 1. Generate (or symlink) the simulation dataset

The trainer expects a directory of completed random-crack simulations under
`examples/ResultsDir_random_cracks/config_XXX/`, each containing at least
`step_data.npz` and `phase_evolution.npz`. See `examples/run/gen_random_cracks.py`
and `examples/submit/submit_gen_dat.sh` for the generator.

By default the trainer uses configs `001..050` for training and `051..055` for
testing — adjust via the CLI flags below if you generated a different range.

### 2. Train

```bash
cd machine_learning
sbatch submit/mc3/train_model.sh
```

This wraps the following invocation (defaults shown):

```bash
python3 ml/train_convgru.py \
    --data_root ../examples/ResultsDir_random_cracks \
    --output_dir ./results_convgru \
    --train_first_config 1   --train_last_config 50 \
    --test_first_config  51  --test_last_config  55 \
    --seq_len 10 --sensor_n 32 --hidden_channels 32 \
    --n_epochs 100 --batch_size 2 --learning_rate 1e-3 \
    --schedule_mode phi_then_disp \
    --phi_stage_epochs 30 --disp_stage_epochs 60 --finetune_epochs 10 \
    --cache_size 64 --device cuda
```

During training the script writes per-epoch logs to stdout and continually
updates:

- `results_convgru/models/best_convgru.pth` — best test-loss checkpoint
  (model state + train-time config + normalization metadata).
- `results_convgru/train_losses.json`, `train_config.json`, `norm_cache.json`.
- `results_convgru/loss_plot.png`, `parity_plot_{phi,ux,uy}.png`,
  `field_comparison_{phi,ux,uy}_config_*.png`.

### 3. Regenerate evaluation plots only

If a checkpoint and `train_config.json` already exist, you can skip training
and recompute the diagnostic plots:

```bash
python3 ml/train_convgru.py \
    --output_dir ./results_convgru \
    --plot_only \
    --eval_config_id 51
```

To regenerate only the all-256-simulation overall parity figure from cache
(train configs 1–50, test 51–55; uses `parity_overall_256_cache.npz`):

```bash
bash submit/plot_only_256_parity.sh
# or: python3 ml/train_convgru.py --plot_only --parity_overall_256_only --output_dir ./results_convgru
```

Predictions are clamped to their valid output ranges before plotting. Each
field comparison shows ground-truth vs. predicted `φ` / `u_x` / `u_y` at three
uniformly-sampled steps from the chosen test config.

## Model architecture

`ml/train_convgru.py :: PhiConvGRUDispModel` now builds three independent
`ml/models/cnn2d_convgru.py :: CNN2D_ConvGRU` models:

- `phi`: input channels `2`, output channels `1`
- `ux`: input channels `3`, output channels `1`
- `uy`: input channels `3`, output channels `1`

The final prediction is the channel-concatenation:
`[phi'_k, u_x_k_norm, u_y_k_norm]`.

Each branch uses the same encoder/ConvGRU/decoder backbone and is fully
convolutional, so spatial resolution `H × W` is inferred from data and can be
varied during training via `--train_image_sizes`.

Training still follows the staged schedule (`joint` or `phi_then_disp`):

- `phi` branch optimised via MSE on `phi'`
- `ux/uy` branches optimised via mask-aware displacement loss terms
- fracture-region displacement is softly enforced toward normalized midpoint `1.5`

## Key CLI flags

- `--data_root`: root containing simulation folders `config_XXX/`
- `--output_dir`: output directory for checkpoints, plots, and JSON metadata
- `--train_first_config` / `--train_last_config`: inclusive train config ID range
- `--test_first_config` / `--test_last_config`: inclusive test config ID range
- `--seq_len`: history length (number of previous steps)
- `--sensor_n`: sparse measurement grid size used to blur displacement
- `--hidden_channels`: ConvGRU hidden channel count for each of the 3 networks
- `--schedule_mode`: `joint` or `phi_then_disp`
- `--phi_stage_epochs`, `--disp_stage_epochs`, `--finetune_epochs`: stage lengths
- `--mask_threshold`, `--mask_type`, `--mask_softness`, `--interface_band`,
  `--interface_weight`, `--fracture_zero_weight`: displacement masking/loss controls
- `--train_image_sizes`: optional multi-scale training list (e.g. `128,256,512`)
- `--plot_only`: skip training and regenerate diagnostic plots from saved artifacts

## Outputs

- **`loss_plot.png`** — left: per-epoch weighted train/test loss (log-y);
  right: per-channel test MSE for `φ'`, `u_x`, `u_y`.
- **`parity_plot_{phi,ux,uy}.png`** — predicted vs. ground-truth scatter for
  each output channel over the entire test set, with `R²` annotation.
  `u_x` / `u_y` are plotted in their normalised `[0, 100]` units (`ũ_x`, `ũ_y`).
- **`field_comparison_{phi,ux,uy}_config_XXX.png`** — 2-row × 3-column grid
  per channel: top row ground truth, bottom row prediction, at three
  uniformly-sampled time steps from the chosen test config. `u_x` / `u_y` are
  shown in physical units (de-normalised back to `[−u_max, u_max]`).
- **`train_losses.json`** — per-epoch `train_phi/test_phi`,
  `train_ux/test_ux`, `train_uy/test_uy`,
  mask-aware displacement objective components, and `best_selection_metric`.
- **`train_config.json`** — full CLI args + `train_config_ids`,
  `test_config_ids`, normalization constants, and model input layout metadata.
- **`norm_cache.json`** — standalone normalisation recipe so that downstream
  scripts (or other models) can apply the exact same transforms.
- **`models/best_convgru.pth`** — best-test-loss checkpoint, with the same
  metadata embedded.

## Troubleshooting

- **"No completed configs in ... for IDs ..."** — verify `--data_root`
  points at `examples/ResultsDir_random_cracks` (or wherever your simulator
  output is) and that each `config_XXX/` contains both `step_data.npz` and
  `phase_evolution.npz`.
- **"--eval_config_id N is not in the test set ..."** — the requested config
  id was not part of `--test_first_config..--test_last_config` at training
  time; pick one from `train_config.json :: test_config_ids`.
- **"CUDA out of memory"** — drop `--batch_size` to 1, lower `--hidden_channels`
  (e.g. 16), or reduce `--cache_size`. With `--train_image_sizes` enabled,
  also consider trimming the largest sizes from the list.
- **SLURM logs missing** — `bash_logs/` must exist under `machine_learning/`
  before `sbatch` is invoked (the script also creates it for the next run).

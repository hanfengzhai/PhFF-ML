# Learning Phase-Field Crack Evolution with CNN2D-ConvGRU

Train a small spatiotemporal neural network to predict the evolution of the
phase field `φ(x, y, t) ∈ [0, 1]` in 2D phase-field fracture simulations from
the (sparse) measured displacement field `u(x, y, t) = (u_x, u_y)`.

The setup mirrors what a Digital Image Correlation (DIC) experiment provides:
the network sees only the surface displacement on a coarse sensor grid plus the
recent history of the crack pattern, and is asked to predict the next phase-field
snapshot.

## What the model learns

For a target time step `k` in a single simulation:

- **Input** (length `seq_len + 1 = 11`):
  - For each of the previous `seq_len = 10` steps `k - seq_len ... k - 1`:
    `[u_x, u_y, φ']` — sensor-blurred displacement and shifted phase field
    `φ' = φ + 1 ∈ [1, 2]`.
  - At the current step `k`: `[u_x_k, u_y_k, 0]` — the new displacement is
    revealed but the unknown phase is masked with zero.
- **Target**: the shifted phase field `φ'_k ∈ [1, 2]` at the same step.

Shifting `φ → φ + 1` keeps the output strictly positive so that the network
never has to push values across zero, which empirically stabilises training.
At evaluation time predictions are clamped to `[1, 2]` and shifted back to
`[0, 1]` for plotting.

The displacement is not used at full resolution: it is first downsampled to a
`sensor_n × sensor_n` grid (default `32 × 32`) and bilinearly upsampled back to
`H × W`, mimicking a coarse DIC subset density. Displacement components are
normalised by their global maximum absolute value over the training set.

## Pipeline at a glance

```
random_cracks simulator                CNN2D-ConvGRU trainer / evaluator
(examples/gen_random_cracks.py)         (machine_learning/ml/...)
        │                                          │
        ▼                                          │
examples/ResultsDir_random_cracks/                 │
└── config_XXX/                                    │
    ├── step_data.npz       (phase_field, displacement, ...)
    ├── phase_evolution.npz                        │
    ├── *.mp4 (visualisations)                     │
    │                                              ▼
    └─── PhaseDynamicsDataset → CNN2D_ConvGRU → results_phase_convgru/
                                                ├── models/best_phase_convgru.pth
                                                ├── loss_plot.png
                                                ├── parity_plot.png
                                                ├── field_comparison_config_*.png
                                                ├── train_losses.json
                                                └── train_config.json
```

## Directory layout

```
machine_learning/
├── README.md
├── submit/
│   ├── train_model.sh           # SLURM-ready trainer entrypoint
│   └── eval_model.sh            # Per-config evaluation entrypoint
├── ml/
│   ├── train_phase_convgru.py   # Dataset, training loop, plot_only mode
│   ├── eval_crack_gru.py        # Roll-out evaluation on a single config
│   ├── models/
│   │   └── cnn2d_convgru.py     # CNN encoder → ConvGRU → CNN decoder
│   └── to_be_del/               # Legacy scripts (not part of the active pipeline)
├── results_phase_convgru/       # Training outputs (created on first run)
│   ├── models/best_phase_convgru.pth
│   ├── loss_plot.png
│   ├── parity_plot.png
│   ├── field_comparison_config_*.png
│   ├── train_losses.json
│   └── train_config.json
└── bash_logs/                   # SLURM stdout/stderr (created on first run)
```

All shell scripts are written so that you submit / launch them **from the
`machine_learning/` directory**:

```bash
cd machine_learning
sbatch submit/train_model.sh           # SLURM
# or, for an interactive run:
bash   submit/train_model.sh
```

The script auto-resolves `machine_learning/` regardless of where it was
launched, so all relative paths (`ml/`, `../examples/...`, `results_phase_convgru/`,
`bash_logs/`) work uniformly.

## Quick start

### 1. Generate (or symlink) the simulation dataset

The trainer expects a directory of completed random-crack simulations under
`examples/ResultsDir_random_cracks/config_XXX/`, each containing at least
`step_data.npz` and `phase_evolution.npz`. See `examples/gen_random_cracks.py`
and `examples/submit_gen_dat.sh` for the generator.

By default the trainer uses configs `001..050` for training and `051..055` for
testing — adjust via the CLI flags below if you generated a different range.

### 2. Train

```bash
cd machine_learning
sbatch submit/train_model.sh
```

This wraps the following invocation (defaults shown):

```bash
python3 ml/train_phase_convgru.py \
    --data_root ../examples/ResultsDir_random_cracks \
    --output_dir ./results_phase_convgru \
    --train_first_config 1   --train_last_config 50 \
    --test_first_config  51  --test_last_config  55 \
    --seq_len 10 --sensor_n 32 --hidden_channels 32 \
    --n_epochs 100 --batch_size 2 --learning_rate 1e-3 \
    --cache_size 64 --device cuda
```

During training the script writes per-epoch logs to stdout and continually
updates:

- `results_phase_convgru/models/best_phase_convgru.pth` — best test-loss
  checkpoint (model state + train-time config + displacement scale).
- `results_phase_convgru/train_losses.json` and `train_config.json`.
- `results_phase_convgru/loss_plot.png`, `parity_plot.png`.

### 3. Regenerate evaluation plots only

If a checkpoint and `train_config.json` already exist, you can skip training
and recompute the diagnostic plots (loss, parity, and 2×3 field comparison):

```bash
python3 ml/train_phase_convgru.py \
    --output_dir ./results_phase_convgru \
    --plot_only \
    --eval_config_id 51
```

Predictions are clamped to `[1, 2]` before plotting. The field comparison shows
ground-truth vs. predicted `φ` at three uniformly-sampled steps from the chosen
test config.

### 4. Roll-out evaluation on a single simulation

```bash
cd machine_learning
bash submit/eval_model.sh \
    results_phase_convgru/models/best_phase_convgru.pth \
    51                                   # config id (or "config_051")
```

This calls `ml/eval_crack_gru.py` to predict step-by-step, then writes per-step
True/Pred/|Error| figures, a multi-row summary PNG, and an `.mp4` animation
into `eval_output/config_051/` (override with the third positional arg or
`EVAL_OUTPUT_DIR=...`). Final MSE / RMSE / R² are printed at the end.

## Model architecture

`ml/models/cnn2d_convgru.py :: CNN2D_ConvGRU` — a compact encoder/ConvGRU/
decoder stack that operates fully convolutionally and is therefore agnostic
to the spatial resolution `H × W` (set automatically from the dataset).

```
input  (B, T+1, 3, H,   W)        # 3 channels: u_x, u_y, φ'
        │
        ▼  Conv 3×3 → GN → ReLU → Conv 3×3 stride 2 → GN → ReLU → Conv 3×3 → GN → ReLU
encoder (B, T+1, C_hid, H/2, W/2)  # default C_hid = 32
        │
        ▼  ConvGRUCell (kernel 3×3) unrolled over T+1 steps
GRU h_T (B, C_hid, H/2, W/2)
        │
        ▼  ConvT 2×2 stride 2 → GN → ReLU → Conv 3×3 → GN → ReLU → Conv 3×3
output (B, 1, H, W)                # predicted shifted phase φ'_k
```

Training uses MSE on `φ'` with the Adam optimiser. Optional FiLM stress
conditioning is implemented in the model but disabled here (`use_stress=False`).

## Key CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--data_root` | _required_ | Root containing `config_XXX/` simulation folders |
| `--output_dir` | `./results_phase_convgru` | Where checkpoints, plots, and JSON logs go |
| `--train_first_config` / `--train_last_config` | `1` / `50` | Inclusive range of training configs |
| `--test_first_config`  / `--test_last_config`  | `51` / `55` | Inclusive range of test configs |
| `--seq_len` | `10` | Number of past steps fed to the ConvGRU |
| `--sensor_n` | `32` | Sensor grid resolution used to blur the displacement input |
| `--hidden_channels` | `32` | ConvGRU/encoder hidden channel count `C_hid` |
| `--n_epochs` | `100` | Training epochs |
| `--batch_size` | `2` | Batch size (each item is a full `H × W` snapshot) |
| `--learning_rate` | `1e-3` | Adam learning rate |
| `--weight_decay` | `0.0` | Adam weight decay |
| `--cache_size` | `64` | Per-config in-memory cache for faster epoch iteration |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--plot_only` | off | Skip training; regenerate plots from saved artifacts |
| `--eval_config_id` | first test cfg | Config used for the field-comparison plot |

## Outputs

- **`loss_plot.png`** — per-epoch train / test MSE on `φ'`, log-y.
- **`parity_plot.png`** — predicted vs. ground-truth `φ'` over the entire test
  set with `R²` annotation.
- **`field_comparison_config_XXX.png`** — 2-row × 3-column grid: top row
  ground-truth `φ`, bottom row prediction, at three uniformly-sampled time
  steps from the chosen test config.
- **`train_losses.json`** — `{train_losses: [...], test_losses: [...], best_test_loss}`.
- **`train_config.json`** — full CLI args + `train_config_ids`, `test_config_ids`,
  `disp_scale`, and `phase_shift = 1.0` so evaluation can faithfully reproduce
  the training pre-processing.
- **`models/best_phase_convgru.pth`** — best-test-loss checkpoint, with the
  same metadata embedded.

## Troubleshooting

- **"No completed config directories found in ..."** — verify `--data_root`
  points at `examples/ResultsDir_random_cracks` (or wherever your simulator
  output is) and that each `config_XXX/` contains both `step_data.npz` and
  `phase_evolution.npz`.
- **"--eval_config_id N is not in the test set ..."** — the requested config
  id was not part of `--test_first_config..--test_last_config` at training
  time; pick one from `train_config.json :: test_config_ids`.
- **"CUDA out of memory"** — drop `--batch_size` to 1, lower `--hidden_channels`
  (e.g. 16), or reduce `--cache_size`.
- **SLURM logs missing** — `bash_logs/` must exist under `machine_learning/`
  before `sbatch` is invoked (the script also creates it for the next run).

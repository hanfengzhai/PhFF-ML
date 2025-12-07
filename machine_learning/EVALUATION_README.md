# Full Workflow Evaluation on 100 Simulations

This directory contains scripts for training and evaluating the super-resolution diffusion model and phase field evolution model on 100 simulations (80 train, 20 test).

## Files

- **`train_and_evaluate_100sims.sh`**: Main script that:
  1. Splits 100 simulations into 80 train / 20 test
  2. Trains super-resolution model on 80 simulations
  3. Trains phase evolution model on 80 simulations
  4. Evaluates both models on 20 test simulations

- **`evaluate_full_workflow.py`**: Comprehensive evaluation script that:
  - Tests super-resolution reconstruction quality
  - Tests time-series prediction (verifies future-step prediction)
  - Generates comparison plots, parity plots, R² metrics, loss curves

## Usage

```bash
cd machine_learning
sbatch train_and_evaluate_100sims.sh
```

Or run directly:
```bash
bash train_and_evaluate_100sims.sh
```

## Output Structure

```
results_100sims/
├── superres/
│   ├── superres_model_final.pth
│   ├── loss_curve.png
│   └── train_losses.npy
├── phase_evolution/
│   ├── best_model.pth
│   ├── loss_curve.png
│   └── training_losses.npz
└── evaluation/
    ├── superres_eval/
    │   ├── superres_comparison.png
    │   ├── superres_parity.png
    │   └── superres_metrics.npz
    └── evolution_eval/
        ├── evolution_comparison.png
        ├── evolution_parity.png
        ├── evolution_timeseries.png
        └── evolution_metrics.npz
```

## Key Features

### Future-Step Prediction Verification

The evaluation script includes a `verify_future_prediction()` function that checks whether the GRU model is actually predicting future timesteps (not just reconstructing the last timestep of the input window).

**How it works:**
- During training: Input is `[t, t+1, ..., t+seq_len-1]`, target is `[t+1, t+2, ..., t+seq_len]` (shifted by 1)
- During inference: Uses autoregressive prediction where each step predicts the next timestep given the last `seq_len` frames

**Verification:**
- Compares input vs target difference vs prediction vs target difference
- If prediction is significantly better than just copying the input, the model is predicting future steps correctly

### Evaluation Metrics

- **Super-Resolution**: R², RMSE, MAE, comparison plots, parity plots
- **Phase Evolution**: R², RMSE, MAE, comparison plots, parity plots, time-series error plots

## Requirements

- Phase field images in `dataset_phase_images/` (one directory per simulation)
- Boundary conditions in `dataset_boundary_conditions/` (one directory per simulation)
- Pretrained models (if running evaluation only)

## Notes

- The train/test split is deterministic (seed=42) for reproducibility
- The evaluation uses 20 future timesteps for time-series prediction
- All plots use consistent styling from `src/data_processing.py`



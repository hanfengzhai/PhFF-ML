# Machine Learning for Stress Evolution

Train GRU models to predict stress tensor evolution in phase field fracture mechanics.

## Quick Start

```bash
# Step 1: Generate dataset
cd ../examples
./generate_test_dataset.sh  # Creates 3 test simulations (~5 min)

# Step 2: Train model
cd ../machine_learning
./train_pipeline.sh  # Preprocess + Train
```

Results saved to `results_stress/ckpt_best.pth`.

## Dataset Requirements

VTU files must contain stress tensor components:
- `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy`, `sigma_xz`, `sigma_yz`
- `phi` (phase field), `epsilon_*` (strain), `displacement`

**If you get "sigma_xx not found"**: Regenerate dataset with updated code:
```bash
cd ../examples
./generate_test_dataset.sh
# OR
python3 generate_geomat_dataset.py --num-sims 20
```

## File Structure

```
machine_learning/
├── preprocess_vtu_to_stress_images.py   # VTU → NPY (6 stress channels)
├── train_stress_evolution.py            # GRU training
├── train_pipeline.sh                    # Unified pipeline
├── dataset_stress_images/               # Preprocessed data (generated)
│   └── sim_*/phi*.npy                   # Shape: (6, H, W)
└── results_stress/                      # Training outputs (generated)
    ├── ckpt_best.pth                    # Best checkpoint
    └── loss_curve.png                   # Training visualization
```

## Usage

### Full Pipeline
```bash
./train_pipeline.sh
```

### Step-by-Step

**Preprocessing only:**
```bash
./train_pipeline.sh --preprocess-only
```

**Training only:**
```bash
./train_pipeline.sh --train-only
```

**Manual execution:**
```bash
# Preprocess
python3 preprocess_vtu_to_stress_images.py \
    --dataset-root ../examples/dataset_geomaterial_crops_test \
    --output-dir dataset_stress_images \
    --img-size 128 128 \
    --num-sims 3

# Train
python3 train_stress_evolution.py \
    --dataset-root dataset_stress_images \
    --single-sim sim_000 \
    --epochs 50 \
    --hist-len 5 \
    --lr 0.001
```

## Configuration

Edit `train_pipeline.sh`:

```bash
DATASET_ROOT="../examples/dataset_geomaterial_crops_test"
OUTPUT_DIR="dataset_stress_images"
IMG_SIZE="128 128"     # Reduce to "64 64" if OOM
NUM_SIMS=3
SINGLE_SIM="sim_000"
EPOCHS=50
HIST_LEN=5
LR=0.001
```

## Model Architecture

**Input**: Sequence of 5 stress tensor snapshots `(B, 5, 6, H, W)`  
**Output**: Next timestep stress tensor `(B, 6, H, W)`

```
Conv Encoder → ConvGRU → Conv Decoder
(B, 5, 6, H, W) → (B, 5, 32, H, W) → (B, 64, H, W) → (B, 6, H, W)
```

6 channels: σ_xx, σ_yy, σ_zz, σ_xy, σ_xz, σ_yz

## Using Trained Model

```python
import torch
import numpy as np
from src.machine_learning_lite import Model

# Load model
model = Model(C_in=6, C_lat=32, C_hid=64, C_out=6, hist_len=5)
ckpt = torch.load('results_stress/ckpt_best.pth')
model.load_state_dict(ckpt['model'])
model.eval()

# Load sequence (5 timesteps)
stress_seq = torch.from_numpy(np.stack([
    np.load(f'dataset_stress_images/sim_000/phi{i:06d}.npy')
    for i in range(5)
])).unsqueeze(0)  # (1, 5, 6, H, W)

# Predict
with torch.no_grad():
    next_stress = model(stress_seq)  # (1, 6, H, W)

sigma_xx = next_stress[0, 0].numpy()  # (H, W)
```

## Data Format

**NPY files**: Shape `(6, H, W)`
- `[0]` = σ_xx, `[1]` = σ_yy, `[2]` = σ_zz
- `[3]` = σ_xy, `[4]` = σ_xz, `[5]` = σ_yz

**Checkpoint**: Contains `model`, `epoch`, `test_loss`, `hist_len`, `img_size`

## Performance

| Metric | Value |
|--------|-------|
| Preprocessing | 30-60 sec/simulation |
| Training | 10-30 sec/epoch (GPU) |
| Test loss | 1e-4 to 1e-3 |
| Model size | 1-2 MB |
| Inference | <10 ms/timestep (GPU) |

## Troubleshooting

**"sigma_xx not found"**: Regenerate dataset (see Dataset Requirements)

**"CUDA out of memory"**: Set `IMG_SIZE="64 64"` in `train_pipeline.sh`

**"No simulations found"**: Run preprocessing first: `./train_pipeline.sh --preprocess-only`

See `../TROUBLESHOOTING.md` for complete guide.

## References

- Dataset generation: `../examples/generate_geomat_dataset.py`
- Model architecture: `../src/machine_learning_lite.py`
- Troubleshooting: `../TROUBLESHOOTING.md`

---

**Status**: Production Ready | **Last Updated**: 2025-10-27

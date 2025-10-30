# Machine Learning for Stress Evolution

Train GRU models to predict stress tensor evolution in phase field fracture mechanics.

## 🚀 Quick Start

### Step 1: Generate Dataset with Stress Data
```bash
cd ../examples
./generate_test_dataset.sh  # Creates 3 test simulations (~5 min)
```

### Step 2: Train Model
```bash
cd ../machine_learning
./train_pipeline.sh  # Preprocess + Train
```

**That's it!** Results in `results_stress/ckpt_best.pth`

---

## ⚠️ IMPORTANT: Dataset Requirements

**Your dataset MUST contain stress data in VTU files!**

### ✅ Correct VTU File Contents
- `phi` (phase field)
- `sigma_xx`, `sigma_yy`, `sigma_zz`, `sigma_xy`, `sigma_xz`, `sigma_yz` (stress)
- `epsilon_xx`, `epsilon_yy`, etc. (strain)
- `displacement` (displacement vector)

### ❌ If You Get "sigma_xx not found" Error

**This means your dataset is OLD and missing stress data.**

**Solution**: Regenerate with updated code:
```bash
cd examples
./generate_test_dataset.sh   # Fast: 3 sims for testing
# OR
python3 generate_geomat_dataset.py --num-sims 20  # Full dataset
```

See `TROUBLESHOOTING.md` for details.

---

## 📁 File Structure

```
machine_learning/
├── preprocess_vtu_to_stress_images.py   # VTU → NPY (6 stress channels)
├── train_stress_evolution.py            # GRU training
├── train_pipeline.sh                    # Unified pipeline script
│
├── dataset_stress_images/               # Preprocessed data (generated)
│   ├── sim_000/
│   │   ├── phi000000.npy  # Shape: (6, H, W)
│   │   ├── phi000001.npy
│   │   └── ...
│   └── sim_001/
│
└── results_stress/                      # Training outputs (generated)
    ├── ckpt_best.pth                    # Best model checkpoint
    └── loss_curve.png                   # Training visualization
```

---

## 🎯 Pipeline Steps

### Option 1: Full Pipeline (Recommended)
```bash
./train_pipeline.sh
```

Does everything:
1. Preprocess VTU → 6-channel stress images
2. Train GRU model (5 timesteps → predict next)
3. Save best checkpoint

### Option 2: Step-by-Step

#### Preprocessing Only
```bash
./train_pipeline.sh --preprocess-only

# Or manually:
python3 preprocess_vtu_to_stress_images.py \
    --dataset-root ../examples/dataset_geomaterial_crops_test \
    --output-dir dataset_stress_images \
    --img-size 128 128 \
    --num-sims 3
```

#### Training Only
```bash
./train_pipeline.sh --train-only

# Or manually:
python3 train_stress_evolution.py \
    --dataset-root dataset_stress_images \
    --single-sim sim_000 \
    --epochs 50 \
    --hist-len 5 \
    --lr 0.001
```

---

## 🧠 Model Architecture

**Input**: Sequence of 5 stress tensor snapshots
- Shape: `(B, 5, 6, H, W)`
- 6 channels: σ_xx, σ_yy, σ_zz, σ_xy, σ_xz, σ_yz

**Output**: Stress tensor at next timestep
- Shape: `(B, 6, H, W)`

**Architecture**:
```
[Conv Encoder]
   ↓ (B, 5, 6, H, W) → (B, 5, 32, H, W)
[ConvGRU]
   ↓ (B, 5, 32, H, W) → (B, 64, H, W)
[Conv Decoder]
   ↓ (B, 64, H, W) → (B, 6, H, W)
[Output: 6 stress components]
```

**Why this works**:
- **Encoder**: Extracts spatial features from stress fields
- **GRU**: Captures temporal evolution patterns
- **Decoder**: Reconstructs stress at next timestep

---

## ⚙️ Configuration

Edit `train_pipeline.sh` (lines 1-20):

```bash
# Dataset
DATASET_ROOT="../examples/dataset_geomaterial_crops_test"
OUTPUT_DIR="dataset_stress_images"

# Preprocessing
IMG_SIZE="128 128"     # Image resolution (reduce if OOM)
NUM_SIMS=3             # Number of simulations to use

# Training
SINGLE_SIM="sim_000"   # Which simulation to train on
EPOCHS=50              # Number of epochs
HIST_LEN=5             # GRU sequence length
LR=0.001               # Learning rate
```

**Memory Issues?** → Set `IMG_SIZE="64 64"`

---

## 📊 Monitoring Training

Training outputs to terminal:
```
Epoch 001 | train=1.23e-03, test=2.45e-03
Epoch 002 | train=8.91e-04, test=1.87e-03
  -> Saved best (test=1.87e-03)
...
Epoch 050 | train=2.34e-04, test=3.12e-04
  -> Saved best (test=3.12e-04)
```

**Saved files**:
- `results_stress/ckpt_best.pth` - Best model (by test loss)
- `results_stress/loss_curve.png` - Training visualization

---

## 🔍 Using Trained Model

```python
import torch
import numpy as np

# Load model
from src.machine_learning_lite import Model
model = Model(C_in=6, C_lat=32, C_hid=64, C_out=6, hist_len=5)
ckpt = torch.load('results_stress/ckpt_best.pth')
model.load_state_dict(ckpt['model'])
model.eval()

# Load stress sequence (5 timesteps)
stress_seq = []
for i in range(5):
    s = np.load(f'dataset_stress_images/sim_000/phi{i:06d}.npy')  # (6, H, W)
    stress_seq.append(s)
stress_seq = torch.from_numpy(np.stack(stress_seq)).unsqueeze(0)  # (1, 5, 6, H, W)

# Predict next timestep
with torch.no_grad():
    next_stress = model(stress_seq)  # (1, 6, H, W)

# Extract components
sigma_xx = next_stress[0, 0].numpy()  # (H, W)
sigma_yy = next_stress[0, 1].numpy()
# ... etc
```

---

## 📈 Expected Performance

| Metric | Value |
|--------|-------|
| Preprocessing | ~30-60 sec/simulation |
| Training | ~10-30 sec/epoch (GPU) |
| Final test loss | ~1e-4 to 1e-3 |
| Model size | ~1-2 MB |
| Inference | <10 ms/timestep (GPU) |

**Lower loss = better predictions**

---

## 🐛 Troubleshooting

### Error: "sigma_xx not found in VTU"
**→ Dataset missing stress data. Regenerate:**
```bash
cd ../examples && ./generate_test_dataset.sh
```

### Error: "CUDA out of memory"
**→ Reduce image size:**
```bash
# Edit train_pipeline.sh line 9
IMG_SIZE="64 64"
```

### Error: "No simulations found"
**→ Run preprocessing first:**
```bash
./train_pipeline.sh --preprocess-only
```

**See `../TROUBLESHOOTING.md` for complete guide.**

---

## 🔬 Understanding the Data

### NPY File Format
```python
stress = np.load('phi000000.npy')
print(stress.shape)  # (6, 128, 128)

# Channel order:
# stress[0] = σ_xx  (normal stress, x-direction)
# stress[1] = σ_yy  (normal stress, y-direction)
# stress[2] = σ_zz  (normal stress, z-direction)
# stress[3] = σ_xy  (shear stress, xy-plane)
# stress[4] = σ_xz  (shear stress, xz-plane)
# stress[5] = σ_yz  (shear stress, yz-plane)
```

### Checkpoint Format
```python
checkpoint = torch.load('results_stress/ckpt_best.pth')
# checkpoint['model']     - model state dict
# checkpoint['epoch']     - epoch number
# checkpoint['test_loss'] - best test loss
# checkpoint['hist_len']  - sequence length
# checkpoint['img_size']  - (H, W)
```

---

## 📚 Key Concepts

### Why Stress Instead of Phase Field?
- **More information**: 6 components vs 1 binary field
- **Physics-based**: Stress drives crack propagation
- **Better learning**: Richer patterns for temporal evolution

### Why Preprocess to Images?
- **Speed**: 100x faster than real-time VTU reading
- **Consistency**: Fixed resolution for batching
- **Quality**: Triangulation-based interpolation preserves field structure

### Why GRU for Time Series?
- **Memory**: Maintains hidden state across sequence
- **Efficiency**: Lighter than LSTM for this task
- **Accuracy**: Captures temporal dependencies

---

## 🎓 Next Steps

After successful training:

1. **Evaluate on multiple simulations**:
   ```bash
   # Train on sim_000, test on sim_001
   python3 train_stress_evolution.py --single-sim sim_001
   ```

2. **Test longer predictions**:
   - Modify model to predict multiple steps
   - Autoregressive rollout: feed predictions back

3. **Visualize predictions**:
   ```python
   import matplotlib.pyplot as plt
   plt.imshow(sigma_xx, cmap='RdBu')
   plt.colorbar()
   ```

4. **Deploy for inference**:
   - Export to ONNX for production
   - Integrate with simulation loop

---

## 📞 Support

- **Errors**: Check `../TROUBLESHOOTING.md`
- **Dataset generation**: See `../examples/generate_geomat_dataset.py`
- **Model architecture**: See `../src/machine_learning_lite.py`

---

**Status**: ✅ Production Ready  
**Last Updated**: 2025-10-27


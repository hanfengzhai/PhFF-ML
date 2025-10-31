# Generative Conditional Diffusion for Phase Field Inference

This codebase implements a PyTorch-based system for inferring 2D phase fields φ from boundary displacement histories using:
1. **Forward Surrogate**: Maps phase field φ → boundary displacement history (FNO-based neural operator)
2. **Unconditional Diffusion Prior**: Learns the distribution of phase fields φ (DDPM-style)
3. **Posterior Sampling**: Infers φ from observed boundary data using data-consistency guidance (DPS/PIE style)

## Architecture

### Forward Surrogate (G_ψ)
- **Fourier Neural Operator (FNO)** architecture
- Maps phase field φ(x,y) → boundary displacement history u(t, position, component)
- Trained to achieve high predictive accuracy on boundary responses

### Unconditional Diffusion Prior
- **U-Net denoiser** for diffusion process
- Learns unconditional distribution p(φ)
- Generates realistic phase fields matching training statistics

### Posterior Sampling
- **Data-consistency guidance** (DPS/PIE style)
- Combines diffusion prior with forward model
- Samples from p(φ | observed_boundary) via iterative denoising with guidance

## Installation

Requirements:
```bash
pip install torch numpy matplotlib tqdm
# Optional: scipy (for better image resizing)
pip install scipy
```

## Usage

### 1. Train Forward Surrogate

```bash
python train_forward.py \
    --phase-dir ../dataset_phase_images \
    --boundary-dir ../dataset_boundary_conditions \
    --sim-names sim_001 sim_002 sim_003 \
    --output-dir results_forward \
    --epochs 100 \
    --batch-size 8 \
    --lr 1e-3
```

This trains the forward surrogate to predict boundary displacement histories from phase fields.

### 2. Train Diffusion Prior

```bash
python train_prior.py \
    --phase-dir ../dataset_phase_images \
    --boundary-dir ../dataset_boundary_conditions \
    --sim-names sim_001 sim_002 sim_003 \
    --output-dir results_diffusion_prior \
    --epochs 100 \
    --batch-size 8 \
    --lr 1e-4 \
    --num-timesteps 1000
```

This trains the unconditional diffusion model on phase field distributions.

### 3. Infer Posterior

```bash
python infer_posterior.py \
    --forward-model-path results_forward/forward_model_final.pth \
    --diffusion-model-path results_diffusion_prior/diffusion_prior_final.pth \
    --output-dir results_inference \
    --test-sim sim_001 \
    --test-timestep 0 \
    --guidance-scale 1.0 \
    --num-inference-steps 50
```

This performs posterior sampling to infer phase field from observed boundary displacement history.

## Data Format

- **Phase fields**: `dataset_phase_images/sim_XXX/phi_*.npy` - 2D arrays (H, W) or (1, H, W)
- **Boundary conditions**: `dataset_boundary_conditions/sim_XXX/phi_*.npy` - Arrays of shape (4, 2)
  - First dimension: boundaries (Top, Bottom, Left, Right)
  - Second dimension: displacement components (u_x, u_y)

## Outputs

### Forward Training
- `forward_model_final.pth`: Trained forward surrogate
- `loss_curve.png`: Training loss curve
- `train_losses.npy`: Training losses

### Diffusion Prior Training
- `diffusion_prior_final.pth`: Trained diffusion model
- `loss_curve.png`: Training loss curve
- `samples_epoch_N.png`: Generated samples during training
- `train_losses.npy`: Training losses

### Inference
- `inferred_phi.npy`: Inferred phase field
- `inferred_phase_field.png`: Visualization
- `guidance_loss_curve.png`: Data-consistency guidance loss during sampling

## Key Parameters

### Forward Model
- `--channels`: FNO feature channels (default: 32)
- `--modes`: FNO Fourier modes (default: 16)
- `--seq-len`: Boundary history sequence length (default: 10)

### Diffusion Prior
- `--base-channels`: U-Net base channels (default: 64)
- `--num-timesteps`: Diffusion timesteps (default: 1000)
- `--beta-schedule`: Noise schedule ('linear' or 'cosine')

### Inference
- `--guidance-scale`: DPS guidance strength (default: 1.0)
- `--num-inference-steps`: Denoising steps (default: 50)

## Code Structure

```
gen_cond_diffpy/
├── __init__.py
├── README.md
├── data_utils.py              # Dataset classes
├── forward_surrogate.py       # Forward model (FNO)
├── diffusion_prior.py         # Diffusion model (DDPM)
├── posterior_sampling.py      # DPS-style posterior sampling
├── train_forward.py           # Forward model training
├── train_prior.py             # Diffusion prior training
└── infer_posterior.py         # Posterior inference
```

## References

- **Neural Operators**: Learning mappings in function spaces (Li et al., NeurIPS 2020)
- **DDPM**: Denoising Diffusion Probabilistic Models (Ho et al., NeurIPS 2020)
- **DPS**: Diffusion Posterior Sampling (Chung et al., NeurIPS 2022)
- **Palette**: Image-to-Image Diffusion Models (Saharia et al., CVPR 2022)

## Notes

- All outputs are saved to disk (no plots displayed)
- Works with standard PyTorch, NumPy, Matplotlib, tqdm
- No external dependencies or sudo permissions required
- Modular design for easy extension


"""Posterior sampling with data-consistency guidance (DPS/PIE style)."""
import torch, torch.nn.functional as F
import numpy as np

class PosteriorSampler:
    """Posterior sampler using DPS-style guidance with additional constraints."""
    def __init__(self, diffusion_model, forward_model, guidance_scale=1.0, num_inference_steps=50,
                 porosity_weight=0.0, smoothness_weight=0.0, true_porosity=None,
                 sparse_weight=0.0, sparse_indices=None, sparse_values=None):
        self.diffusion_model = diffusion_model
        self.forward_model = forward_model
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps
        self.porosity_weight = porosity_weight
        self.smoothness_weight = smoothness_weight
        self.true_porosity = true_porosity
        self.sparse_weight = sparse_weight
        self.sparse_indices = sparse_indices  # Tuple of (row_indices, col_indices)
        self.sparse_values = sparse_values    # Tensor of measured phi values

        # Setup inference schedule (DDIM-like)
        self.timesteps = np.linspace(0, diffusion_model.num_timesteps - 1, num_inference_steps).astype(int)
        self.timesteps = list(reversed(self.timesteps.tolist()))

    def compute_guidance_gradient(self, phi_t, observed_boundary_history):
        """Compute gradient of forward model loss w.r.t. φ_t for guidance."""
        total_loss = 0.0
        gradients = []

        # Forward model prediction
        pred_boundary = self.forward_model(phi_t)  # (B, seq_len, 4, 2)
        boundary_loss = F.mse_loss(pred_boundary, observed_boundary_history)
        total_loss += boundary_loss.item()

        # Compute boundary gradient
        grad_boundary = torch.autograd.grad(boundary_loss, phi_t, create_graph=True, retain_graph=True)[0]
        grad = grad_boundary

        # Porosity constraint: ||mean(φ) - porosity||²
        if self.porosity_weight > 0 and self.true_porosity is not None:
            current_porosity = phi_t.mean()
            porosity_loss = self.porosity_weight * F.mse_loss(current_porosity, torch.tensor(self.true_porosity, device=phi_t.device))
            total_loss += porosity_loss.item()
            grad_porosity = torch.autograd.grad(porosity_loss, phi_t, create_graph=False, retain_graph=True)[0]
            grad = grad + grad_porosity

        # Smoothness constraint: Total Variation penalty
        if self.smoothness_weight > 0:
            tv_h = torch.abs(phi_t[:, :, 1:, :] - phi_t[:, :, :-1, :]).sum()
            tv_w = torch.abs(phi_t[:, :, :, 1:] - phi_t[:, :, :, :-1]).sum()
            tv_loss = self.smoothness_weight * (tv_h + tv_w) / (phi_t.shape[2] * phi_t.shape[3])
            total_loss += tv_loss.item()
            grad_tv = torch.autograd.grad(tv_loss, phi_t, create_graph=False, retain_graph=True)[0]
            grad = grad + grad_tv
        
        # Sparse measurement constraint: ||φ[indices] - measured_values||²
        if self.sparse_weight > 0 and self.sparse_indices is not None and self.sparse_values is not None:
            row_idx, col_idx = self.sparse_indices
            predicted_values = phi_t[0, 0, row_idx, col_idx]  # (num_measurements,)
            sparse_loss = self.sparse_weight * F.mse_loss(predicted_values, self.sparse_values)
            total_loss += sparse_loss.item()
            grad_sparse = torch.autograd.grad(sparse_loss, phi_t, create_graph=False, retain_graph=True)[0]
            grad = grad + grad_sparse
        
        return grad, total_loss

    def guided_p_sample(self, x, t, observed_boundary_history):
        """Single guided denoising step."""
        # Diffusion prediction
        noise_pred = self.diffusion_model.net(x, t)

        # Get denoised prediction
        alpha_t = self.diffusion_model.alphas[t].reshape(-1, 1, 1, 1).to(x.device)
        alpha_cumprod_t = self.diffusion_model.alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x.device)
        sqrt_one_minus_alpha_cumprod_t = self.diffusion_model.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x.device)

        pred_x0 = (x - sqrt_one_minus_alpha_cumprod_t * noise_pred) / torch.sqrt(alpha_cumprod_t)
        pred_x0 = torch.clamp(pred_x0, 0, 1)
        # Guidance gradient
        grad, guidance_loss = self.compute_guidance_gradient(pred_x0, observed_boundary_history)
        # Apply guidance
        pred_x0_guided = pred_x0 - self.guidance_scale * grad
        # Re-project to [0, 1]
        pred_x0_guided = torch.clamp(pred_x0_guided, 0, 1)
        # Predict next step
        if t[0] == 0: return pred_x0_guided, guidance_loss
        # Compute x_{t-1}
        noise_pred_guided = (x - torch.sqrt(alpha_cumprod_t) * pred_x0_guided) / sqrt_one_minus_alpha_cumprod_t
        posterior_variance = self.diffusion_model.betas[t].reshape(-1, 1, 1, 1).to(x.device)
        noise = torch.randn_like(x)
        x_prev = torch.sqrt(alpha_t) * pred_x0_guided + torch.sqrt(posterior_variance) * noise
        return x_prev, guidance_loss

    def sample(self, observed_boundary_history, batch_size=1, device='cuda'):
        """Sample from posterior p(φ | boundary_history)."""
        # Initialize from noise (requires grad for guidance)
        x = torch.randn(batch_size, 1, self.diffusion_model.image_size, 
                       self.diffusion_model.image_size, device=device, requires_grad=True)
        guidance_losses = []

        # DDIM-like sampling with guidance
        for i, t_val in enumerate(self.timesteps):
            t = torch.full((batch_size,), t_val, device=device, dtype=torch.long)
            x_new, guidance_loss = self.guided_p_sample(x, t, observed_boundary_history)
            # Detach to prevent gradient accumulation, then re-enable gradients
            x = x_new.detach().requires_grad_(True)
            guidance_losses.append(guidance_loss)
            if (i + 1) % 10 == 0:
                print(f"Step {i+1}/{len(self.timesteps)}, t={t_val}, guidance_loss={guidance_loss:.4e}")
        return x.detach(), guidance_losses
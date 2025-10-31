"""Posterior sampling with data-consistency guidance (DPS/PIE style)."""
import torch, torch.nn.functional as F
import numpy as np

class PosteriorSampler:
    """Posterior sampler using DPS-style guidance."""
    def __init__(self, diffusion_model, forward_model, guidance_scale=1.0, num_inference_steps=50):
        self.diffusion_model = diffusion_model
        self.forward_model = forward_model
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps

        # Setup inference schedule (DDIM-like)
        self.timesteps = np.linspace(0, diffusion_model.num_timesteps - 1, num_inference_steps).astype(int)
        self.timesteps = list(reversed(self.timesteps.tolist()))

    def compute_guidance_gradient(self, phi_t, observed_boundary_history):
        """Compute gradient of forward model loss w.r.t. φ_t for guidance."""
        # Forward model prediction
        pred_boundary = self.forward_model(phi_t)  # (B, seq_len, 4, 2)
        # Compute loss with observed boundary
        loss = F.mse_loss(pred_boundary, observed_boundary_history)
        # Gradient w.r.t. phi_t
        grad = torch.autograd.grad(loss, phi_t, create_graph=False)[0]
        return grad, loss.item()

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
"""Unconditional diffusion prior for phase field φ."""
import torch, torch.nn as nn, numpy as np
import torch.nn.functional as F

class SinusoidalPositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding for time steps."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return embeddings

class ResidualBlock(nn.Module):
    """Residual block for U-Net."""
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        # Adaptive group norm: use min(8, channels) groups to avoid divisibility issues
        # For single channel, skip normalization
        if in_channels == 1:
            norm1 = nn.Identity()
        else:
            groups1 = min(8, in_channels) if in_channels >= 8 else 1
            norm1 = nn.GroupNorm(groups1, in_channels)
        groups2 = min(8, out_channels) if out_channels >= 8 else 1
        norm2 = nn.GroupNorm(groups2, out_channels)
        self.block1 = nn.Sequential(
            norm1,
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.block2 = nn.Sequential(
            norm2,
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        h = self.block2(h)
        return h + self.res_conv(x)

class UNet(nn.Module):
    """U-Net for diffusion denoising."""
    def __init__(self, image_size=128, base_channels=64, time_emb_dim=128):
        super().__init__()
        self.image_size = image_size
        self.time_emb_dim = time_emb_dim

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim))
        self.enc1 = ResidualBlock(1, base_channels, time_emb_dim)
        self.enc2 = ResidualBlock(base_channels, base_channels * 2, time_emb_dim)
        self.enc3 = ResidualBlock(base_channels * 2, base_channels * 4, time_emb_dim)
        self.enc4 = ResidualBlock(base_channels * 4, base_channels * 8, time_emb_dim)
        self.down = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ResidualBlock(base_channels * 8, base_channels * 8, time_emb_dim)
        # Decoder (input channels doubled due to concatenation with skip connections)
        self.up1 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec1 = ResidualBlock(base_channels * 4 + base_channels * 8, base_channels * 4, time_emb_dim)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = ResidualBlock(base_channels * 2 + base_channels * 4, base_channels * 2, time_emb_dim)

        self.up3 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec3 = ResidualBlock(base_channels + base_channels * 2, base_channels, time_emb_dim)

        self.up4 = nn.ConvTranspose2d(base_channels, base_channels, 2, stride=2)
        self.dec4 = ResidualBlock(base_channels * 2, base_channels, time_emb_dim)

        # Output
        out_groups = min(8, base_channels) if base_channels >= 8 else 1
        self.out = nn.Sequential(
            nn.GroupNorm(out_groups, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, 3, padding=1))

    def forward(self, x, t):
        """
        Args:
            x: (B, 1, H, W) noisy phase field
            t: (B,) diffusion time steps
        Returns:
            noise_pred: (B, 1, H, W) predicted noise
        """
        t_emb = self.time_embed(t)
        # Encoder
        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.down(e1), t_emb)
        e3 = self.enc3(self.down(e2), t_emb)
        e4 = self.enc4(self.down(e3), t_emb)
        # Bottleneck
        b = self.bottleneck(self.down(e4), t_emb)
        # Decoder
        d1 = self.dec1(torch.cat([self.up1(b), e4], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(d1), e3], dim=1), t_emb)
        d3 = self.dec3(torch.cat([self.up3(d2), e2], dim=1), t_emb)
        d4 = self.dec4(torch.cat([self.up4(d3), e1], dim=1), t_emb)
        # Output
        return self.out(d4)

class DiffusionPrior(nn.Module):
    """Unconditional diffusion model for phase field φ."""
    def __init__(self, image_size=128, base_channels=64, num_timesteps=1000, beta_schedule='linear'):
        super().__init__()
        self.image_size = image_size
        self.num_timesteps = num_timesteps
        self.net = UNet(image_size, base_channels)

        # Noise schedule
        if beta_schedule == 'linear':
            self.betas = torch.linspace(0.0001, 0.02, num_timesteps)
        else:  # cosine
            s = 0.008
            self.betas = torch.tensor([min(1 - (np.cos((i + 1) / num_timesteps + s) / (1 + s) * np.pi / 2) ** 2,
                                          (i + 1) / num_timesteps * (0.02 - 0.0001) + 0.0001)
                                     for i in range(num_timesteps)])
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        """Sample from q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x_start.device)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x_start.device)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_sample(self, x, t, return_pred_x0=False):
        """Sample from p(x_{t-1} | x_t)."""
        noise_pred = self.net(x, t)
        alpha_t = self.alphas[t].reshape(-1, 1, 1, 1).to(x.device)
        alpha_cumprod_t = self.alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x.device)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x.device)
        pred_x0 = (x - sqrt_one_minus_alpha_cumprod_t * noise_pred) / torch.sqrt(alpha_cumprod_t)
        pred_x0 = torch.clamp(pred_x0, 0, 1)
        if t[0] == 0:
            return pred_x0
        else:
            posterior_variance = self.betas[t].reshape(-1, 1, 1, 1).to(x.device)
            noise = torch.randn_like(x)
            pred_prev = torch.sqrt(alpha_t) * pred_x0 + torch.sqrt(posterior_variance) * noise
            if return_pred_x0:
                return pred_prev, pred_x0
            return pred_prev

    def sample(self, batch_size=1, device='cuda'):
        """Unconditional sampling."""
        x = torch.randn(batch_size, 1, self.image_size, self.image_size, device=device)
        for i in reversed(range(self.num_timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t)
        return x

    def compute_loss(self, x_start):
        """Compute diffusion loss."""
        batch_size = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=x_start.device)
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        noise_pred = self.net(x_noisy, t)
        return F.mse_loss(noise_pred, noise)
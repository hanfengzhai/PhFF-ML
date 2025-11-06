"""Conditional super-resolution diffusion: sparse measurements → dense phase field."""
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


class ConditionalResidualBlock(nn.Module):
    """Residual block with conditional inputs (sparse measurements + auxiliary info)."""
    def __init__(self, in_channels, out_channels, time_emb_dim, cond_channels=0):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.cond_channels = cond_channels
        
        # Calculate total input channels (in_channels + cond_channels)
        # Note: cond_channels already includes sparse_map (1) + aux_cond (1 if used)
        total_in_channels = in_channels + cond_channels
        
        if total_in_channels == 1:
            norm1 = nn.Identity()
        else:
            # Calculate groups based on total input channels
            groups1 = min(8, total_in_channels) if total_in_channels >= 8 else 1
            # Ensure num_groups divides total_in_channels
            while total_in_channels % groups1 != 0 and groups1 > 1:
                groups1 -= 1
            norm1 = nn.GroupNorm(groups1, total_in_channels)
        groups2 = min(8, out_channels) if out_channels >= 8 else 1
        # Ensure num_groups divides out_channels
        while out_channels % groups2 != 0 and groups2 > 1:
            groups2 -= 1
        norm2 = nn.GroupNorm(groups2, out_channels)
        
        self.block1 = nn.Sequential(
            norm1,
            nn.SiLU(),
            nn.Conv2d(total_in_channels, out_channels, 3, padding=1))
        self.block2 = nn.Sequential(
            norm2,
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.res_conv = nn.Conv2d(total_in_channels, out_channels, 1) if total_in_channels != out_channels else nn.Identity()

    def forward(self, x, sparse_map, time_emb, aux_cond=None):
        """
        Args:
            x: (B, in_channels, H, W) noisy dense field
            sparse_map: (B, 1, H, W) Gaussian-upsampled sparse measurements
            time_emb: (B, time_emb_dim) time embedding
            aux_cond: (B, cond_channels, H, W) auxiliary conditioning (e.g., porosity map)
        """
        # Concatenate sparse measurements with noisy field
        if self.cond_channels > 0 and aux_cond is not None:
            # Broadcast aux_cond if needed
            if aux_cond.shape[2:] != x.shape[2:]:
                aux_cond = F.interpolate(aux_cond, size=x.shape[2:], mode='bilinear', align_corners=False)
            x_concat = torch.cat([x, sparse_map, aux_cond], dim=1)
        else:
            x_concat = torch.cat([x, sparse_map], dim=1)
        
        h = self.block1(x_concat)
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        h = self.block2(h)
        return h + self.res_conv(x_concat)


class ConditionalUNet(nn.Module):
    """Conditional U-Net for super-resolution diffusion."""
    def __init__(self, image_size=128, base_channels=64, time_emb_dim=128, 
                 use_aux_conditioning=False, aux_channels=1):
        super().__init__()
        self.image_size = image_size
        self.time_emb_dim = time_emb_dim
        self.use_aux = use_aux_conditioning
        aux_cond_channels = aux_channels if use_aux_conditioning else 0

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim))
        
        # Encoder: processes noisy dense + sparse measurements
        self.enc1 = ConditionalResidualBlock(1, base_channels, time_emb_dim, cond_channels=1+aux_cond_channels)
        self.enc2 = ConditionalResidualBlock(base_channels, base_channels * 2, time_emb_dim, cond_channels=1+aux_cond_channels)
        self.enc3 = ConditionalResidualBlock(base_channels * 2, base_channels * 4, time_emb_dim, cond_channels=1+aux_cond_channels)
        self.enc4 = ConditionalResidualBlock(base_channels * 4, base_channels * 8, time_emb_dim, cond_channels=1+aux_cond_channels)
        self.down = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConditionalResidualBlock(base_channels * 8, base_channels * 8, time_emb_dim, cond_channels=1+aux_cond_channels)
        
        # Decoder
        self.up1 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec1 = ConditionalResidualBlock(base_channels * 4 + base_channels * 8, base_channels * 4, time_emb_dim, cond_channels=1+aux_cond_channels)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = ConditionalResidualBlock(base_channels * 2 + base_channels * 4, base_channels * 2, time_emb_dim, cond_channels=1+aux_cond_channels)

        self.up3 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec3 = ConditionalResidualBlock(base_channels + base_channels * 2, base_channels, time_emb_dim, cond_channels=1+aux_cond_channels)

        self.up4 = nn.ConvTranspose2d(base_channels, base_channels, 2, stride=2)
        self.dec4 = ConditionalResidualBlock(base_channels * 2, base_channels, time_emb_dim, cond_channels=1+aux_cond_channels)

        # Output
        out_groups = min(8, base_channels) if base_channels >= 8 else 1
        self.out = nn.Sequential(
            nn.GroupNorm(out_groups, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, 3, padding=1))

    def forward(self, x, sparse_map, t, aux_cond=None):
        """
        Args:
            x: (B, 1, H, W) noisy dense field
            sparse_map: (B, 1, H, W) Gaussian-upsampled sparse measurements
            t: (B,) diffusion time steps
            aux_cond: (B, 1, H, W) or (B,) auxiliary conditioning (porosity/boundary)
        Returns:
            noise_pred: (B, 1, H, W) predicted noise
        """
        t_emb = self.time_embed(t)
        
        # Handle auxiliary conditioning
        if aux_cond is not None and self.use_aux:
            if aux_cond.ndim == 2:  # (B,): global scalar (e.g., porosity)
                # Broadcast to spatial dimensions
                B = aux_cond.shape[0]
                aux_cond = aux_cond.view(B, 1, 1, 1).expand(B, 1, x.shape[2], x.shape[3])
            elif aux_cond.ndim == 3:  # (B, H, W): spatially-varying
                aux_cond = aux_cond.unsqueeze(1)
        
        # Encoder
        e1 = self.enc1(x, sparse_map, t_emb, aux_cond)
        e2 = self.enc2(self.down(e1), F.avg_pool2d(sparse_map, 2), t_emb, 
                       F.avg_pool2d(aux_cond, 2) if aux_cond is not None and self.use_aux else None)
        e3 = self.enc3(self.down(e2), F.avg_pool2d(sparse_map, 4), t_emb, 
                       F.avg_pool2d(aux_cond, 4) if aux_cond is not None and self.use_aux else None)
        e4 = self.enc4(self.down(e3), F.avg_pool2d(sparse_map, 8), t_emb, 
                       F.avg_pool2d(aux_cond, 8) if aux_cond is not None and self.use_aux else None)
        
        # Bottleneck
        b = self.bottleneck(self.down(e4), F.avg_pool2d(sparse_map, 16), t_emb, 
                           F.avg_pool2d(aux_cond, 16) if aux_cond is not None and self.use_aux else None)
        
        # Decoder
        d1 = self.dec1(torch.cat([self.up1(b), e4], dim=1), F.avg_pool2d(sparse_map, 8), t_emb, 
                       F.avg_pool2d(aux_cond, 8) if aux_cond is not None and self.use_aux else None)
        d2 = self.dec2(torch.cat([self.up2(d1), e3], dim=1), F.avg_pool2d(sparse_map, 4), t_emb, 
                       F.avg_pool2d(aux_cond, 4) if aux_cond is not None and self.use_aux else None)
        d3 = self.dec3(torch.cat([self.up3(d2), e2], dim=1), F.avg_pool2d(sparse_map, 2), t_emb, 
                       F.avg_pool2d(aux_cond, 2) if aux_cond is not None and self.use_aux else None)
        d4 = self.dec4(torch.cat([self.up4(d3), e1], dim=1), sparse_map, t_emb, aux_cond)
        
        return self.out(d4)


class ConditionalSuperResDiffusion(nn.Module):
    """Conditional super-resolution diffusion model."""
    def __init__(self, image_size=128, base_channels=64, num_timesteps=1000, 
                 beta_schedule='linear', use_aux_conditioning=False):
        super().__init__()
        self.image_size = image_size
        self.num_timesteps = num_timesteps
        self.net = ConditionalUNet(image_size, base_channels, use_aux_conditioning=use_aux_conditioning)

        # Noise schedule
        if beta_schedule == 'linear':
            self.betas = torch.linspace(0.0001, 0.02, num_timesteps)
        else:  # cosine
            s = 0.008
            self.betas = torch.tensor([min(1 - (np.cos((i + 1) / num_timesteps + s) / (1 + s) * np.pi / 2) ** 2,
                                           (i + 1) * (0.02 / num_timesteps))
                                       for i in range(num_timesteps)], dtype=torch.float32)

        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion: corrupt dense field with noise."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_sample(self, x, sparse_map, t, aux_cond=None):
        """Single denoising step."""
        with torch.no_grad():
            noise_pred = self.net(x, sparse_map, t, aux_cond)
            alpha_t = self.alphas[t].reshape(-1, 1, 1, 1).to(x.device)
            alpha_cumprod_t = self.alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x.device)
            sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x.device)
            pred_x0 = (x - sqrt_one_minus_alpha_cumprod_t * noise_pred) / torch.sqrt(alpha_cumprod_t)
            pred_x0 = torch.clamp(pred_x0, 0, 1)
            if t[0] == 0:
                return pred_x0
            posterior_variance = self.betas[t].reshape(-1, 1, 1, 1).to(x.device)
            noise = torch.randn_like(x)
            x_prev = torch.sqrt(alpha_t) * pred_x0 + torch.sqrt(posterior_variance) * noise
            return torch.clamp(x_prev, 0, 1)

    def sample(self, sparse_map, device, aux_cond=None, num_samples=1):
        """Generate sample via full reverse diffusion process.
        
        Args:
            sparse_map: (B, 1, H, W) or (1, 1, H, W) Gaussian-upsampled sparse measurements
            device: torch device
            aux_cond: (B, 1, H, W) or (1, 1, H, W) optional auxiliary conditioning, 
                     or (B,) or scalar for porosity (will be broadcast to spatial map)
            num_samples: number of samples to generate
        
        Returns:
            (B, 1, H, W) generated phase field
        """
        if sparse_map.dim() == 3:
            sparse_map = sparse_map.unsqueeze(0)
        B = sparse_map.shape[0]
        H, W = sparse_map.shape[2], sparse_map.shape[3]
        
        # Handle aux_cond shape - broadcast scalar to spatial map if needed
        if aux_cond is not None:
            if aux_cond.dim() == 0:  # scalar
                aux_cond = aux_cond.unsqueeze(0).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
            elif aux_cond.dim() == 1:  # (B,)
                aux_cond = aux_cond[:, None, None, None].expand(B, 1, H, W)
            elif aux_cond.dim() == 2:  # (B, 1)
                aux_cond = aux_cond[:, :, None, None].expand(B, 1, H, W)
            elif aux_cond.shape[2:] != (H, W):  # (B, 1, H', W') with different spatial size
                aux_cond = F.interpolate(aux_cond, size=(H, W), mode='bilinear', align_corners=False)
        
        # Start from pure noise
        x = torch.randn(B, 1, H, W, device=device)
        
        # Reverse diffusion: sample from T down to 0
        for t in range(self.num_timesteps - 1, -1, -1):
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
            x = self.p_sample(x, sparse_map, t_tensor, aux_cond)
        
        return x

    def compute_loss(self, x_start, sparse_map, aux_cond=None):
        """Compute training loss."""
        batch_size = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=x_start.device, dtype=torch.long)
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        noise_pred = self.net(x_noisy, sparse_map, t, aux_cond)
        return torch.nn.functional.mse_loss(noise_pred, noise)


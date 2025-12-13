"""Forward surrogate model: maps phase field φ to boundary displacement history."""
import torch, torch.nn as nn, torch.nn.functional as F

class SpectralConv2d(nn.Module):
    """Spectral convolution layer for FNO."""
    def __init__(self, in_channels, out_channels, modes1=16, modes2=16):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class FNOBlock(nn.Module):
    """FNO block with spectral convolution and MLP."""
    def __init__(self, channels, modes1=16, modes2=16):
        super().__init__()
        self.spectral_conv = SpectralConv2d(channels, channels, modes1, modes2)
        self.conv = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return F.gelu(self.spectral_conv(x) + self.conv(x))

class ForwardSurrogate(nn.Module):
    """Forward surrogate: φ → boundary displacement history."""
    def __init__(self, image_size=128, channels=32, modes=16, seq_len=10, boundary_size=4):
        super().__init__()
        self.image_size = image_size
        self.seq_len = seq_len
        self.boundary_size = boundary_size  # 4 boundaries (top, bottom, left, right)

        # Encoder: phase field to feature space
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            FNOBlock(channels, modes, modes),
            FNOBlock(channels, modes, modes),
            FNOBlock(channels, modes, modes))

        # Boundary extractor: extract boundary features
        self.boundary_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # Global pooling
            nn.Flatten(),
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels))

        # Temporal decoder: map boundary features to displacement history
        self.temporal_decoder = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, seq_len * boundary_size * 2)  # (seq_len, 4, 2)
        )

    def forward(self, phi):
        """
        Args:
            phi: (B, 1, H, W) phase field
        Returns:
            boundary_history: (B, seq_len, boundary_size, 2) displacement history
        """
        # Encode phase field
        features = self.encoder(phi)  # (B, channels, H, W)
        # Extract boundary features
        boundary_features = self.boundary_extractor(features)  # (B, channels)
        # Decode to boundary displacement history
        boundary_flat = self.temporal_decoder(boundary_features)  # (B, seq_len * 4 * 2)
        boundary_history = boundary_flat.view(boundary_flat.shape[0], self.seq_len, self.boundary_size, 2)
        return boundary_history
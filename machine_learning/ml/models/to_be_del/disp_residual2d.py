import torch
import torch.nn as nn


class DispResidual2D(nn.Module):
    """Lightweight residual corrector for displacement fields."""

    def __init__(self, in_channels=3, hidden_channels=32, out_channels=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        # Bound residual magnitude in normalized space.
        return torch.tanh(self.net(x))

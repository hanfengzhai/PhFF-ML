"""2D spectral convolution for FNO-style spatial encoders."""

import torch
import torch.nn as nn


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes_x, modes_y):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = int(modes_x)
        self.modes_y = int(modes_y)
        scale = 1.0 / max(1, in_channels * out_channels)
        self.weights_pos = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, self.modes_x, self.modes_y, dtype=torch.cfloat)
        )
        self.weights_neg = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, self.modes_x, self.modes_y, dtype=torch.cfloat)
        )

    @staticmethod
    def _compl_mul2d(x_ft, w):
        return torch.einsum("bixy,ioxy->boxy", x_ft, w)

    def forward(self, x):
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            b, self.out_channels, h, w // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        mx = min(self.modes_x, h)
        my = min(self.modes_y, w // 2 + 1)
        out_ft[:, :, :mx, :my] = self._compl_mul2d(
            x_ft[:, :, :mx, :my], self.weights_pos[:, :, :mx, :my]
        )
        out_ft[:, :, -mx:, :my] = self._compl_mul2d(
            x_ft[:, :, -mx:, :my], self.weights_neg[:, :, :mx, :my]
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")

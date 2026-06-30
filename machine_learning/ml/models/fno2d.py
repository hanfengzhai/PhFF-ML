"""FNO2D residual refiner for production CNN2D-ConvGRU displacement heads."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Fourier layer: low-frequency mode mixing + inverse FFT."""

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


class FNO2D(nn.Module):
    """2D Fourier Neural Operator residual on [u_x, u_y, phi']."""

    def __init__(self, in_channels=3, out_channels=2, width=48, modes_x=16, modes_y=16):
        super().__init__()
        self.fc0 = nn.Conv2d(in_channels, width, kernel_size=1)
        self.conv0 = SpectralConv2d(width, width, modes_x, modes_y)
        self.conv1 = SpectralConv2d(width, width, modes_x, modes_y)
        self.conv2 = SpectralConv2d(width, width, modes_x, modes_y)
        self.conv3 = SpectralConv2d(width, width, modes_x, modes_y)
        self.w0 = nn.Conv2d(width, width, kernel_size=1)
        self.w1 = nn.Conv2d(width, width, kernel_size=1)
        self.w2 = nn.Conv2d(width, width, kernel_size=1)
        self.w3 = nn.Conv2d(width, width, kernel_size=1)
        self.fc1 = nn.Conv2d(width, width, kernel_size=1)
        self.fc2 = nn.Conv2d(width, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.fc0(x)
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = F.gelu(self.conv2(x) + self.w2(x))
        x = F.gelu(self.conv3(x) + self.w3(x))
        x = F.gelu(self.fc1(x))
        return self.fc2(x)

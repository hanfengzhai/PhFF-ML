"""Ultra-lite model for very limited GPU memory (still better than original)."""
import torch, os, glob, re, numpy as np
import torch.nn as nn
import torch.nn.functional as F

class ConvGRUCell(nn.Module):
    def __init__(self, C_in, C_hidden, k=3):
        super().__init__(); p=k//2
        self.conv_xz = nn.Conv2d(C_in,    C_hidden, k, padding=p)
        self.conv_hz = nn.Conv2d(C_hidden,C_hidden, k, padding=p, bias=False)
        self.conv_xr = nn.Conv2d(C_in,    C_hidden, k, padding=p)
        self.conv_hr = nn.Conv2d(C_hidden,C_hidden, k, padding=p, bias=False)
        self.conv_xn = nn.Conv2d(C_in,    C_hidden, k, padding=p)
        self.conv_hn = nn.Conv2d(C_hidden,C_hidden, k, padding=p, bias=False)

    def forward(self, x, h):
        z = torch.sigmoid(self.conv_xz(x) + self.conv_hz(h))
        r = torch.sigmoid(self.conv_xr(x) + self.conv_hr(h))
        n = torch.tanh(   self.conv_xn(x) + self.conv_hn(r*h))
        return (1 - z)*n + z*h


class ConvGRU(nn.Module):
    def __init__(self, C_in, C_hidden, k=3):
        super().__init__(); self.cell = ConvGRUCell(C_in, C_hidden, k)

    def forward(self, x_list):
        B,C,H,W = x_list[0].shape
        h = torch.zeros(B, self.cell.conv_xz.out_channels,
                        H, W, device=x_list[0].device, dtype=x_list[0].dtype)
        for xt in x_list: h = self.cell(xt, h)
        return h


class Model(nn.Module):
    """Ultra-lite model: 2x larger than original, with weighted loss improvements."""
    def __init__(self, C_in=1, C_lat=24, C_hid=48):
        super().__init__()
        # Encoder with BatchNorm + LeakyReLU
        self.enc = nn.Sequential(
            nn.Conv2d(C_in, C_lat, 3, padding=1),
            nn.BatchNorm2d(C_lat),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(C_lat, C_lat, 3, padding=1),
            nn.BatchNorm2d(C_lat),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Temporal GRU
        self.tem = ConvGRU(C_lat, C_hid, k=3)
        # Decoder
        self.dec = nn.Sequential(
            nn.Conv2d(C_hid, C_lat, 3, padding=1),
            nn.BatchNorm2d(C_lat),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(C_lat, C_lat, 3, padding=1),
            nn.BatchNorm2d(C_lat),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(C_lat, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_hist):  # x_hist: (B,T,1,H,W)
        B,T,C,H,W = x_hist.shape
        enc_list = []
        for t in range(T):
            e = self.enc(x_hist[:,t])
            enc_list.append(e)
        h = self.tem(enc_list)
        return self.dec(h)


class WeightedMSELoss(nn.Module):
    """MSE loss that emphasizes non-zero phase field regions."""
    def __init__(self, zero_weight=1.0, nonzero_weight=10.0, threshold=0.01):
        super().__init__()
        self.zero_weight = zero_weight
        self.nonzero_weight = nonzero_weight
        self.threshold = threshold

    def forward(self, pred, target):
        weights = torch.where(target > self.threshold,
                             torch.full_like(target, self.nonzero_weight),
                             torch.full_like(target, self.zero_weight))
        se = (pred - target) ** 2
        return (se * weights).mean()


class FocalMSELoss(nn.Module):
    """Focal loss variant for MSE that focuses on hard examples."""
    def __init__(self, gamma=2.0, threshold=0.01):
        super().__init__()
        self.gamma = gamma
        self.threshold = threshold

    def forward(self, pred, target):
        se = (pred - target) ** 2
        pt = torch.exp(-se)
        focal_weight = (1 - pt) ** self.gamma
        nonzero_mask = (target > self.threshold).float() * 5.0 + 1.0
        return (focal_weight * se * nonzero_mask).mean()


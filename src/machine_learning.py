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
        self.sigmoid = nn.Sigmoid(); self.tanh = nn.Tanh()

    def forward(self, x, h):
        z = self.sigmoid(self.conv_xz(x) + self.conv_hz(h))
        r = self.sigmoid(self.conv_xr(x) + self.conv_hr(h))
        n = self.tanh(   self.conv_xn(x) + self.conv_hn(r*h))
        return (1 - z)*n + z*h


class ConvGRU(nn.Module):
    def __init__(self, C_in, C_hidden, k=3):
        super().__init__(); self.cell = ConvGRUCell(C_in, C_hidden, k)

    def forward(self, x_list):
        # x_list: list of (B,C,H,W)
        B,C,H,W = x_list[0].shape
        h = torch.zeros(B, self.cell.conv_xz.out_channels,
                        H, W, device=x_list[0].device, dtype=x_list[0].dtype)
        for xt in x_list: h = self.cell(xt, h)
        return h


class Model(nn.Module):
    def __init__(self, C_in=1, C_lat=16, C_hid=32):  # small widths to be memory‑friendly
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(C_in, C_lat, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(C_lat, C_lat, 3, padding=1), nn.ReLU(inplace=True),)
        self.tem = ConvGRU(C_lat, C_hid, k=3)
        self.dec = nn.Sequential(
            nn.Conv2d(C_hid, C_lat, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(C_lat, 1, 3, padding=1),
            nn.Sigmoid(),  # fields ∈ [0,1]; remove if you want raw
        )

    def forward(self, x_hist):  # x_hist: (B,T,1,H,W) with B=1 here
        B,T,C,H,W = x_hist.shape
        enc_list = [ self.enc(x_hist[:,t]) for t in range(T) ] # list of (B,C_lat,H,W)
        h = self.tem(enc_list) # (B,C_hid,H,W)
        return self.dec(h) # (B,1,H,W)
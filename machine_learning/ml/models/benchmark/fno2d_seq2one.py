"""FNO2D spatial encoder + ConvGRU temporal core + CNN2D decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cnn2d_convgru import ConvGRUCell
from .cnn2d_blocks import build_cnn2d_decoder
from .seq2one_base import align_hidden, validate_seq_input
from .spectral_conv2d import SpectralConv2d


class _FNOSpatialEncoder(nn.Module):
    def __init__(self, in_channels, c_hid, width, modes_x, modes_y):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, c_hid, 3, 2, 1), nn.GroupNorm(8, c_hid), nn.ReLU(inplace=True),
        )
        self.lift = nn.Conv2d(c_hid, width, 1)
        self.conv0 = SpectralConv2d(width, width, modes_x, modes_y)
        self.w0 = nn.Conv2d(width, width, 1)
        self.project = nn.Conv2d(width, c_hid, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.lift(x)
        x = F.gelu(self.conv0(x) + self.w0(x))
        return self.project(x)


class FNO2D_ConvGRU_Seq2One(nn.Module):
    def __init__(self, image_size=None, C_hid=32, in_channels=2, out_channels=None,
                 fno_width=32, fno_modes_x=12, fno_modes_y=12):
        super().__init__()
        self.C_hid = C_hid
        self.C_in = in_channels
        self.C_out = out_channels if out_channels is not None else in_channels
        if image_size is not None:
            assert image_size % 2 == 0, f"image_size hint must be even, got {image_size}"
        self.encoder = _FNOSpatialEncoder(
            in_channels, C_hid, fno_width, fno_modes_x, fno_modes_y
        )
        self.convgru_cell = ConvGRUCell(C_hid, C_hid, 3, 1)
        self.decoder = build_cnn2d_decoder(C_hid, self.C_out)

    def forward(self, x_seq, hidden=None):
        B, T, H, W = validate_seq_input(x_seq, self.C_in)
        for t in range(T):
            x_enc = self.encoder(x_seq[:, t])
            hidden = align_hidden(hidden, x_enc)
            hidden = self.convgru_cell(x_enc, hidden)
        out = self.decoder(hidden)
        assert out.shape[2] == H and out.shape[3] == W
        return out, hidden

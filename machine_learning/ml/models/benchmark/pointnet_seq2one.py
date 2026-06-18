"""PointNet-style spatial encoder + ConvGRU temporal core + CNN2D decoder."""

import torch
import torch.nn as nn

from models.cnn2d_convgru import ConvGRUCell
from .cnn2d_blocks import build_cnn2d_decoder
from .seq2one_base import align_hidden, validate_seq_input


class _PointNetEncoder(nn.Module):
    def __init__(self, in_channels, c_hid, mlp_width=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, c_hid, 3, 2, 1), nn.GroupNorm(8, c_hid), nn.ReLU(inplace=True),
        )
        feat_in = c_hid + 2
        self.mlp1 = nn.Sequential(nn.Linear(feat_in, mlp_width), nn.ReLU(inplace=True))
        self.mlp2 = nn.Sequential(nn.Linear(mlp_width, mlp_width), nn.ReLU(inplace=True))
        self.mlp3 = nn.Linear(mlp_width * 2, c_hid)

    def forward(self, x):
        feat = self.stem(x)
        b, c, h, w = feat.shape
        ys = torch.linspace(-0.5, 0.5, h, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-0.5, 0.5, w, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([xx, yy], dim=0).reshape(2, -1).T
        pts = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        coords = coords.unsqueeze(0).expand(b, -1, -1)
        z = torch.cat([pts, coords], dim=-1)
        z = self.mlp1(z)
        z = self.mlp2(z)
        global_feat, _ = torch.max(z, dim=1, keepdim=True)
        z = torch.cat([z, global_feat.expand(-1, z.shape[1], -1)], dim=-1)
        z = self.mlp3(z)
        z = z.reshape(b, h, w, -1).permute(0, 3, 1, 2)
        return z


class PointNet_ConvGRU_Seq2One(nn.Module):
    def __init__(self, image_size=None, C_hid=32, in_channels=2, out_channels=None,
                 mlp_width=64):
        super().__init__()
        self.C_hid = C_hid
        self.C_in = in_channels
        self.C_out = out_channels if out_channels is not None else in_channels
        if image_size is not None:
            assert image_size % 2 == 0, f"image_size hint must be even, got {image_size}"
        self.encoder = _PointNetEncoder(in_channels, C_hid, mlp_width=mlp_width)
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

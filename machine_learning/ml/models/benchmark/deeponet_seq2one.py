"""DeepONet-style spatial decoder + ConvGRU temporal core."""

import torch
import torch.nn as nn

from models.cnn2d_convgru import ConvGRUCell
from .cnn2d_blocks import build_cnn2d_encoder
from .seq2one_base import align_hidden, validate_seq_input


class _DeepONetDecoder(nn.Module):
    def __init__(self, branch_dim, trunk_dim, out_channels, n_points):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(branch_dim, trunk_dim),
            nn.ReLU(inplace=True),
            nn.Linear(trunk_dim, trunk_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, trunk_dim),
            nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim),
        )
        self.out = nn.Linear(trunk_dim, out_channels)
        ys = torch.linspace(-0.5, 0.5, int(n_points ** 0.5))
        xs = torch.linspace(-0.5, 0.5, int(n_points ** 0.5))
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("_coords", torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1))

    def forward(self, branch_feat):
        b_coef = self.branch(branch_feat)
        t_coef = self.trunk(self._coords)
        fused = b_coef.unsqueeze(1) * t_coef.unsqueeze(0)
        return self.out(fused)


class DeepONet_ConvGRU_Seq2One(nn.Module):
    """CNN stem + ConvGRU temporal; DeepONet maps latent branch to full field."""

    def __init__(self, image_size=None, C_hid=32, in_channels=2, out_channels=None,
                 trunk_dim=64):
        super().__init__()
        self.C_hid = C_hid
        self.C_in = in_channels
        self.C_out = out_channels if out_channels is not None else in_channels
        self.trunk_dim = int(trunk_dim)
        if image_size is None:
            image_size = 256
        assert image_size % 2 == 0, f"image_size hint must be even, got {image_size}"
        self._hw = (image_size, image_size)
        self.encoder = build_cnn2d_encoder(in_channels, C_hid)
        self.convgru_cell = ConvGRUCell(C_hid, C_hid, 3, 1)
        self.branch_pool = nn.AdaptiveAvgPool2d(1)
        self.deeponet = _DeepONetDecoder(
            C_hid, self.trunk_dim, self.C_out, image_size * image_size
        )

    def forward(self, x_seq, hidden=None):
        B, T, H, W = validate_seq_input(x_seq, self.C_in)
        for t in range(T):
            x_enc = self.encoder(x_seq[:, t])
            hidden = align_hidden(hidden, x_enc)
            hidden = self.convgru_cell(x_enc, hidden)
        branch = self.branch_pool(hidden).flatten(1)
        out_flat = self.deeponet(branch)
        out = out_flat.reshape(B, H, W, self.C_out).permute(0, 3, 1, 2)
        return out, hidden

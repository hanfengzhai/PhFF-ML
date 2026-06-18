"""CNN2D encoder + neural ODE on latent trajectory + CNN2D decoder."""

import torch
import torch.nn as nn

from .cnn2d_blocks import build_cnn2d_decoder, build_cnn2d_encoder
from .seq2one_base import validate_seq_input

try:
    from torchdiffeq import odeint
except ImportError:
    odeint = None


class _ODEFunc(nn.Module):
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, t, z):
        return self.net(z)


class CNN2D_ODE_Seq2One(nn.Module):
    """Pooled frame latents integrated by a neural ODE, then decoded spatially."""

    def __init__(self, image_size=None, C_hid=32, in_channels=2, out_channels=None,
                 latent_dim=None, ode_hidden=128):
        super().__init__()
        if odeint is None:
            raise ImportError(
                "torchdiffeq is required for cnn2d_ode backbone. Install with: pip install torchdiffeq"
            )
        self.C_hid = C_hid
        self.C_in = in_channels
        self.C_out = out_channels if out_channels is not None else in_channels
        if image_size is None:
            image_size = 256
        assert image_size % 2 == 0, f"image_size hint must be even, got {image_size}"
        self._feat_hw = (image_size // 2, image_size // 2)
        self.latent_dim = int(latent_dim) if latent_dim is not None else max(32, C_hid)
        self.encoder = build_cnn2d_encoder(in_channels, C_hid)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.to_latent = nn.Linear(C_hid, self.latent_dim)
        self.to_channels = nn.Linear(self.latent_dim, C_hid)
        self.decoder = build_cnn2d_decoder(C_hid, self.C_out)
        self.ode_func = _ODEFunc(self.latent_dim, ode_hidden)

    def forward(self, x_seq, hidden=None):
        B, T, H, W = validate_seq_input(x_seq, self.C_in)
        latents = []
        for t in range(T):
            enc = self.encoder(x_seq[:, t])
            pooled = self.pool(enc).flatten(1)
            latents.append(self.to_latent(pooled))
        z0 = torch.stack(latents, dim=1)
        t_span = torch.linspace(0.0, 1.0, T, device=x_seq.device, dtype=x_seq.dtype)
        z_traj = odeint(self.ode_func, z0[:, 0], t_span, method="rk4")
        z_final = z_traj[-1]
        channels = self.to_channels(z_final)
        h2, w2 = self._feat_hw
        enc_map = channels[:, :, None, None].expand(B, self.C_hid, h2, w2)
        pred = self.decoder(enc_map)
        assert pred.shape[2] == H and pred.shape[3] == W
        return pred, enc_map

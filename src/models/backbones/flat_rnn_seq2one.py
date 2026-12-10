"""CNN2D encoder + flat RNN/GRU/LSTM temporal core + CNN2D decoder."""

import torch
import torch.nn as nn

from .cnn2d_blocks import build_cnn2d_decoder, build_cnn2d_encoder
from .seq2one_base import validate_seq_input


class CNN2D_FlatRNN_Seq2One(nn.Module):
    """Seq2One with CNN2D spatial blocks and a compact sequence model on pooled frame features."""

    def __init__(self, image_size=None, C_hid=32, in_channels=2, out_channels=None,
                 rnn_type="gru", rnn_hidden=None, frame_dim=None):
        super().__init__()
        self.C_hid = C_hid
        self.C_in = in_channels
        self.C_out = out_channels if out_channels is not None else in_channels
        self.rnn_type = str(rnn_type).lower()
        if image_size is None:
            image_size = 256
        assert image_size % 2 == 0, f"image_size hint must be even, got {image_size}"
        self._feat_hw = (image_size // 2, image_size // 2)
        self.encoder = build_cnn2d_encoder(in_channels, C_hid)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.frame_dim = int(frame_dim) if frame_dim is not None else max(C_hid, 32)
        self._rnn_hidden = int(rnn_hidden) if rnn_hidden is not None else self.frame_dim
        self.frame_proj = nn.Linear(C_hid, self.frame_dim)
        cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[self.rnn_type]
        self.rnn = cls(
            input_size=self.frame_dim,
            hidden_size=self._rnn_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.to_channels = nn.Linear(self._rnn_hidden, C_hid)
        self.decoder = build_cnn2d_decoder(C_hid, self.C_out)

    def _frame_latent(self, x):
        enc = self.encoder(x)
        pooled = self.pool(enc).flatten(1)
        return self.frame_proj(pooled), enc.shape[-2:]

    def forward(self, x_seq, hidden=None):
        B, T, H, W = validate_seq_input(x_seq, self.C_in)
        latents = []
        for t in range(T):
            z, hw = self._frame_latent(x_seq[:, t])
            latents.append(z)
        seq = torch.stack(latents, dim=1)
        out, _ = self.rnn(seq)
        channels = self.to_channels(out[:, -1])
        h2, w2 = hw
        enc_map = channels[:, :, None, None].expand(B, self.C_hid, h2, w2)
        pred = self.decoder(enc_map)
        assert pred.shape[2] == H and pred.shape[3] == W
        return pred, enc_map

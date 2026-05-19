import torch, torch.nn as nn


class ConvGRUCell(nn.Module):
    """Convolutional GRU cell on spatial feature maps."""

    def __init__(self, input_dim, hidden_dim, kernel_size=3, padding=1):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        self.conv_gates = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim,
                                    kernel_size=kernel_size, padding=padding)
        self.conv_candidate = nn.Conv2d(input_dim + hidden_dim, hidden_dim,
                                        kernel_size=kernel_size, padding=padding)

    def forward(self, x, h):
        if h is None:
            B, _, H, W = x.shape
            h = torch.zeros(B, self.hidden_dim, H, W, device=x.device, dtype=x.dtype)
        z, r = torch.split(self.conv_gates(torch.cat([x, h], dim=1)), self.hidden_dim, dim=1)
        z, r = torch.sigmoid(z), torch.sigmoid(r)
        h_tilde = torch.tanh(self.conv_candidate(torch.cat([x, r * h], dim=1)))
        return (1 - z) * h + z * h_tilde


class CNN2D_ConvGRU(nn.Module):
    """Fully convolutional, scale-agnostic encoder/ConvGRU/decoder for next-step prediction.

    Accepts (B, T, C_in, H, W) with even H, W and returns (B, C_out, H, W); the same
    weights run at any resolution.
    """

    def __init__(self, image_size=None, C_hid=64, in_channels=2, out_channels=None):
        super().__init__()
        self.C_hid = C_hid
        self.C_in = in_channels
        self.C_out = out_channels if out_channels is not None else in_channels
        if image_size is not None:
            assert image_size % 2 == 0, f"image_size hint must be even, got {image_size}"
        self.encoder = nn.Sequential(
            nn.Conv2d(self.C_in, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, C_hid, 3, 2, 1), nn.GroupNorm(8, C_hid), nn.ReLU(inplace=True),
            nn.Conv2d(C_hid, C_hid, 3, 1, 1), nn.GroupNorm(8, C_hid), nn.ReLU(inplace=True))
        self.convgru_cell = ConvGRUCell(C_hid, C_hid, 3, 1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(C_hid, 32, 2, 2), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, 3, padding=1), nn.GroupNorm(8, 16), nn.ReLU(inplace=True),
            nn.Conv2d(16, self.C_out, 3, padding=1))

    @staticmethod
    def _align_hidden(hidden, x_enc):
        if hidden is None:
            return torch.zeros_like(x_enc)
        if hidden.shape != x_enc.shape:
            raise ValueError(
                f"Hidden state shape {tuple(hidden.shape)} does not match encoder "
                f"output shape {tuple(x_enc.shape)}; pass hidden=None to auto-initialise.")
        return hidden

    def forward(self, x_seq, hidden=None):
        B, T, C, H, W = x_seq.shape
        assert C == self.C_in, f"Input must have {self.C_in} channel(s), got {C}"
        assert H % 2 == 0 and W % 2 == 0, (
            f"Spatial dims must be even (got H={H}, W={W}); the encoder uses a stride-2 conv.")
        for t in range(T):
            x_enc = self.encoder(x_seq[:, t])
            hidden = self._align_hidden(hidden, x_enc)
            hidden = self.convgru_cell(x_enc, hidden)
        out = self.decoder(hidden)
        assert out.shape[2] == H and out.shape[3] == W, (
            f"Decoder output must match input size {H}x{W}, got {out.shape[2]}x{out.shape[3]}")
        return out, hidden

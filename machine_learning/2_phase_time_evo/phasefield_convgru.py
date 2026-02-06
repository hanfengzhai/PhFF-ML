import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGRUCell(nn.Module):
    """Convolutional GRU cell operating on spatial feature maps."""
    def __init__(self, C_in, C_hidden, kernel_size=3):
        super().__init__()
        p = kernel_size // 2
        # Update gate
        self.conv_xz = nn.Conv2d(C_in, C_hidden, kernel_size, padding=p)
        self.conv_hz = nn.Conv2d(C_hidden, C_hidden, kernel_size, padding=p, bias=False)
        # Reset gate
        self.conv_xr = nn.Conv2d(C_in, C_hidden, kernel_size, padding=p)
        self.conv_hr = nn.Conv2d(C_hidden, C_hidden, kernel_size, padding=p, bias=False)
        # Candidate
        self.conv_xn = nn.Conv2d(C_in, C_hidden, kernel_size, padding=p)
        self.conv_hn = nn.Conv2d(C_hidden, C_hidden, kernel_size, padding=p, bias=False)

    def forward(self, x, h):
        """x: (B, C_in, H, W), h: (B, C_hidden, H, W)"""
        z = torch.sigmoid(self.conv_xz(x) + self.conv_hz(h))
        r = torch.sigmoid(self.conv_xr(x) + self.conv_hr(h))
        n = torch.tanh(self.conv_xn(x) + self.conv_hn(r * h))
        return (1 - z) * n + z * h


class BoundaryEncoder(nn.Module):
    """Encode boundary displacement conditions as spatial features."""
    def __init__(self, image_size=128, boundary_feat_channels=64):
        super().__init__()
        self.image_size = image_size
        self.boundary_feat_channels = boundary_feat_channels
        self.encoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, boundary_feat_channels),
            nn.ReLU()
        )

    def forward(self, boundary_disp, batch_size):
        """
        boundary_disp: (B, 4, 2) - [top, bottom, left, right] x [u_x, u_y]
        Returns: (B, boundary_feat_channels, H, W) - spatially tiled boundary features
        """
        B = boundary_disp.shape[0]
        boundary_flat = boundary_disp.reshape(B, -1)  # (B, 8)
        features = self.encoder(boundary_flat)  # (B, boundary_feat_channels)
        features_spatial = features.view(B, self.boundary_feat_channels, 1, 1).expand(
            B, self.boundary_feat_channels, self.image_size, self.image_size)
        return features_spatial


class PhaseFieldConvGRUModel(nn.Module):
    """
    CNN2D-ConvGRU model for phase field evolution.
    Uses spatial recurrent processing (ConvGRU) instead of flattened GRU.
    """
    def __init__(self, image_size=128, C_hid=64, boundary_feat_channels=64, 
                 n_down=3, num_layers=1, use_fft=False):
        super().__init__()
        self.image_size = image_size
        self.C_hid = C_hid
        self.n_down = n_down
        self.use_fft = use_fft

        # Compute latent resolution
        latent_size = image_size // (2 ** n_down)

        # Boundary encoder
        self.boundary_encoder = BoundaryEncoder(image_size, boundary_feat_channels)

        # Input channels: 1 (phi) + boundary_feat_channels
        C_in = 1 + boundary_feat_channels

        # Encoder: stride-2 conv for downsampling (no MaxPool)
        encoder_layers = []
        C_curr = C_in
        for i in range(n_down):
            C_out = C_hid if i == n_down - 1 else C_hid // (2 ** (n_down - 1 - i))
            encoder_layers.extend([
                nn.Conv2d(C_curr, C_out, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, C_out) if C_out >= 8 else nn.GroupNorm(1, C_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(C_out, C_out, kernel_size=3, padding=1),
                nn.GroupNorm(8, C_out) if C_out >= 8 else nn.GroupNorm(1, C_out),
                nn.ReLU(inplace=True)])
            C_curr = C_out
        self.encoder = nn.Sequential(*encoder_layers)
        # ConvGRU core
        self.convgru_layers = nn.ModuleList([
            ConvGRUCell(C_hid, C_hid, kernel_size=3) for _ in range(num_layers)])

        # Decoder: transposed conv upsampling
        decoder_layers = []
        C_curr = C_hid
        for i in range(n_down):
            # Channel progression: C_hid -> C_hid/2 -> ... -> 32
            if i == n_down - 1:
                C_out = 32
            else:
                C_out = C_hid // (2 ** (n_down - 1 - i))
            decoder_layers.extend([
                nn.ConvTranspose2d(C_curr, C_out, kernel_size=2, stride=2),
                nn.GroupNorm(8, C_out) if C_out >= 8 else nn.GroupNorm(1, C_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(C_out, C_out, kernel_size=3, padding=1),
                nn.GroupNorm(8, C_out) if C_out >= 8 else nn.GroupNorm(1, C_out),
                nn.ReLU(inplace=True)])
            C_curr = C_out
        
        # Final output head (no sigmoid - outputs logits)
        decoder_layers.extend([
            nn.Conv2d(C_curr, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1)])
        self.decoder = nn.Sequential(*decoder_layers)
        # FFT preprocessor (optional)
        if use_fft:
            self.fft_preprocessor = self._fft_forward

    def _fft_forward(self, x):
        """Apply FFT and iFFT for spectral preprocessing."""
        x_fft = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        x_recon = torch.fft.irfft2(x_fft, s=x.shape[-2:], dim=(-2, -1), norm='ortho')
        return x_recon

    def forward(self, phi_seq, boundary_seq, hidden=None):
        """
        phi_seq: (B, T, 1, H, W) - phase field sequence
        boundary_seq: (B, T, 4, 2) - boundary displacement sequence
        hidden: list of hidden states for each ConvGRU layer (optional)
        Returns:
            output: (B, 1, H, W) - predicted next phase field (logits)
            hidden: list of final hidden states
        """
        B, T, _, H, W = phi_seq.shape

        # Process sequence through ConvGRU
        if hidden is None:
            # Initialize hidden states
            latent_h, latent_w = H // (2 ** self.n_down), W // (2 ** self.n_down)
            hidden = [torch.zeros(B, self.C_hid, latent_h, latent_w, 
                                 device=phi_seq.device, dtype=phi_seq.dtype) 
                     for _ in range(len(self.convgru_layers))]

        for t in range(T):
            phi_t = phi_seq[:, t]  # (B, 1, H, W)
            boundary_t = boundary_seq[:, t]  # (B, 4, 2)

            # FFT preprocessing (optional)
            if self.use_fft:
                phi_t = self.fft_preprocessor(phi_t)
            # Encode boundary conditions
            boundary_feat = self.boundary_encoder(boundary_t, B)  # (B, boundary_feat_channels, H, W)
            # Concatenate phase field and boundary features
            x = torch.cat([phi_t, boundary_feat], dim=1)  # (B, 1+boundary_feat_channels, H, W)
            # Spatial encoding
            x_encoded = self.encoder(x)  # (B, C_hid, latent_h, latent_w)

            # ConvGRU processing
            for i, convgru in enumerate(self.convgru_layers):
                hidden[i] = convgru(x_encoded, hidden[i])
        # Use final hidden state for decoding
        x_decoded = hidden[-1]  # (B, C_hid, latent_h, latent_w)

        # Decode to full resolution - outputs raw delta logits
        raw_delta = self.decoder(x_decoded)  # (B, 1, H, W) - raw delta logits
        
        # Get current phi (last frame of input sequence)
        phi_curr = phi_seq[:, -1]  # (B, 1, H, W)
        
        # Compute delta_phi >= 0 via softplus (ensures irreversibility)
        delta_phi = F.softplus(raw_delta)  # (B, 1, H, W), always >= 0
        
        # Update phi: phi_next = clamp(phi_curr + delta_phi, 0, 1)
        phi_next = torch.clamp(phi_curr + delta_phi, 0.0, 1.0)  # (B, 1, H, W)
        
        return phi_next, hidden
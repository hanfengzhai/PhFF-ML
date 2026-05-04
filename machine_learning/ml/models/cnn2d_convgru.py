import torch
import torch.nn as nn
import torch.nn.functional as F


class StressConditioner(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) conditioner for applied stress.
    Takes a single stress scalar (σ13/σxz) and produces scale and shift parameters
    for modulating feature maps.
    
    Only σ13 is used since it's the only non-zero stress component in the simulations.
    """
    def __init__(self, stress_dim=1, hidden_dim=32, feature_dim=64):
        super().__init__()
        self.stress_dim = stress_dim
        self.feature_dim = feature_dim
        
        # MLP to process stress scalar into conditioning parameters
        self.mlp = nn.Sequential(
            nn.Linear(stress_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        
        # Output heads for scale (gamma) and shift (beta) parameters
        self.gamma_head = nn.Linear(hidden_dim, feature_dim)
        self.beta_head = nn.Linear(hidden_dim, feature_dim)
        
        # Initialize gamma to 1 and beta to 0 (identity modulation at start)
        nn.init.ones_(self.gamma_head.weight.data * 0 + 1)
        nn.init.zeros_(self.gamma_head.bias.data)
        nn.init.zeros_(self.beta_head.weight.data)
        nn.init.zeros_(self.beta_head.bias.data)
    
    def forward(self, stress):
        """
        Args:
            stress: (B, 1) - applied stress scalar σ13 (normalized)
        Returns:
            gamma: (B, feature_dim, 1, 1) - scale parameters for FiLM
            beta: (B, feature_dim, 1, 1) - shift parameters for FiLM
        """
        h = self.mlp(stress)
        gamma = self.gamma_head(h).unsqueeze(-1).unsqueeze(-1)  # (B, feature_dim, 1, 1)
        beta = self.beta_head(h).unsqueeze(-1).unsqueeze(-1)    # (B, feature_dim, 1, 1)
        return gamma, beta


class ConvGRUCell(nn.Module):
    """Convolutional GRU cell operating on spatial feature maps."""
    def __init__(self, input_dim, hidden_dim, kernel_size=3, padding=1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = padding
        
        # Gates: z (update), r (reset)
        # Input: [x, h] concatenated along channel dimension
        self.conv_gates = nn.Conv2d(
            input_dim + hidden_dim,
            2 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding)
        
        # Candidate hidden state
        self.conv_candidate = nn.Conv2d(
            input_dim + hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=padding)
    
    def forward(self, x, h):
        """
        Args:
            x: (B, input_dim, H, W) - input feature map
            h: (B, hidden_dim, H, W) - previous hidden state
        Returns:
            h_new: (B, hidden_dim, H, W) - new hidden state
        """
        if h is None:
            B, _, H, W = x.shape
            h = torch.zeros(B, self.hidden_dim, H, W, device=x.device, dtype=x.dtype)
        
        # Concatenate input and hidden state
        combined = torch.cat([x, h], dim=1)  # (B, input_dim + hidden_dim, H, W)
        
        # Compute gates
        gates = self.conv_gates(combined)  # (B, 2*hidden_dim, H, W)
        z, r = torch.split(gates, self.hidden_dim, dim=1)
        z = torch.sigmoid(z)  # update gate
        r = torch.sigmoid(r)  # reset gate
        
        # Compute candidate hidden state
        combined_candidate = torch.cat([x, r * h], dim=1)  # (B, input_dim + hidden_dim, H, W)
        h_tilde = torch.tanh(self.conv_candidate(combined_candidate))  # (B, hidden_dim, H, W)
        
        # Update hidden state
        h_new = (1 - z) * h + z * h_tilde  # (B, hidden_dim, H, W)
        
        return h_new

class CNN2D_ConvGRU(nn.Module):
    """
    CNN2D-ConvGRU model for 2D sequence-to-next-step prediction.
    Uses spatial ConvGRU to preserve translation invariance.
    Supports optional stress conditioning via FiLM (Feature-wise Linear Modulation).

    - Nye tensor: in_channels=2 (alpha_11, alpha_12), out_channels=2.
    - Phase field (crack): in_channels=1 (phi), out_channels=1.
    """
    def __init__(self, image_size=32, C_hid=64, use_skip=False, use_stress=False, stress_dim=1,
                 in_channels=2, out_channels=None):
        super().__init__()
        self.image_size = image_size
        self.C_hid = C_hid
        self.use_stress = use_stress
        self.stress_dim = stress_dim
        self.C_in = in_channels
        self.C_out = out_channels if out_channels is not None else in_channels

        # Verify image_size is divisible by 2
        assert image_size % 2 == 0, f"image_size must be divisible by 2, got {image_size}"
        self.latent_size = image_size // 2  # 16x16 for image_size=32

        # Encoder: HxW -> H/2 x W/2 (one downsampling using stride-2 conv)
        # Use GroupNorm instead of BatchNorm for small batch sizes
        self.encoder = nn.Sequential(
            # First conv block: preserve spatial size
            nn.Conv2d(self.C_in, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            # Downsample to 16x16 using stride-2 conv
            nn.Conv2d(32, C_hid, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, C_hid),
            nn.ReLU(inplace=True),
            # Optional refinement at 16x16
            nn.Conv2d(C_hid, C_hid, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, C_hid),
            nn.ReLU(inplace=True))
        
        # Stress conditioner (FiLM) - modulates encoder output before GRU
        # Uses only σ13 (the only non-zero stress component)
        if use_stress:
            self.stress_conditioner = StressConditioner(
                stress_dim=stress_dim, hidden_dim=32, feature_dim=C_hid)
        
        # ConvGRU cell operating at 16x16 spatial resolution
        self.convgru_cell = ConvGRUCell(input_dim=C_hid, hidden_dim=C_hid, kernel_size=3, padding=1)
        
        # Decoder: 16x16 -> 32x32 (one upsampling)
        self.decoder = nn.Sequential(
            # Upsample to 32x32
            nn.ConvTranspose2d(C_hid, 32, kernel_size=2, stride=2),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            # Refinement at full resolution
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.GroupNorm(8, 16),
            nn.ReLU(inplace=True),
            # Final output: C_out channels (alpha_11/alpha_12 or phi) - no activation
            nn.Conv2d(16, self.C_out, kernel_size=3, padding=1))
        
        # use_skip is accepted for compatibility but not implemented
        self.use_skip = False

    def forward(self, x_seq, hidden=None, stress=None):
        """
        Forward pass: Predicts the NEXT timestep after the input sequence.
        
        Args:
            x_seq: (B, T, 2, H, W) - alpha_11 and alpha_12 sequence of T consecutive timesteps
                   If T=seq_len, this represents steps [t-seq_len+1, ..., t]
                   Channel 0: alpha_11, Channel 1: alpha_12
            hidden: ConvGRU hidden state (optional), shape (B, C_hid, H//2, W//2)
            stress: (B, 6) - applied stress tensor [σ11, σ22, σ33, σ23, σ13, σ12]
                    Required if use_stress=True, optional otherwise
        
        Returns:
            output: (B, 2, H, W) - predicted alpha_11 and alpha_12 at step t+1 (the immediate next step)
                    Channel 0: alpha_11, Channel 1: alpha_12
            hidden: final ConvGRU hidden state (B, C_hid, H//2, W//2)
        """
        B, T, C, H, W = x_seq.shape
        
        # Assert input channels
        assert C == self.C_in, f"Input must have {self.C_in} channel(s), got {C}"
        
        # Get stress conditioning parameters if enabled
        if self.use_stress:
            if stress is None:
                raise ValueError("stress input required when use_stress=True")
            gamma, beta = self.stress_conditioner(stress)  # (B, C_hid, 1, 1)
        
        # Initialize hidden state if None
        if hidden is None:
            hidden = torch.zeros(B, self.C_hid, self.latent_size, self.latent_size,
                                device=x_seq.device, dtype=x_seq.dtype)
        else:
            # Assert hidden spatial size
            assert hidden.shape[2] == self.latent_size and hidden.shape[3] == self.latent_size, \
                f"Hidden state spatial size must be {self.latent_size}x{self.latent_size}, got {hidden.shape[2]}x{hidden.shape[3]}"
        
        # Temporal unrolling: iterate over sequence
        for t in range(T):
            x_t = x_seq[:, t]  # (B, C_in, H, W)
            
            # Encode to latent space
            x_enc = self.encoder(x_t)  # (B, C_hid, H//2, W//2)
            
            # Apply FiLM conditioning if stress is provided
            if self.use_stress:
                x_enc = gamma * x_enc + beta  # FiLM: scale and shift
            
            # Assert encoder output spatial size
            assert x_enc.shape[2] == self.latent_size and x_enc.shape[3] == self.latent_size, \
                f"Encoder output must be {self.latent_size}x{self.latent_size}, got {x_enc.shape[2]}x{x_enc.shape[3]}"
            
            # Update hidden state via ConvGRU
            hidden = self.convgru_cell(x_enc, hidden)  # (B, C_hid, H//2, W//2)
        
        # Decode from final hidden state to predict next timestep
        alpha_next = self.decoder(hidden)  # (B, 2, H, W)
        
        # Assert output spatial size matches input
        assert alpha_next.shape[2] == H and alpha_next.shape[3] == W, \
            f"Decoder output must match input size {H}x{W}, got {alpha_next.shape[2]}x{alpha_next.shape[3]}"
        
        return alpha_next, hidden


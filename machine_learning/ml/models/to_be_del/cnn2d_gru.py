import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN2D_GRU(nn.Module):
    """
    CNN2D-GRU model for 2D Nye tensor evolution (alpha_11 and alpha_12 components, single z-slice).
    Reduced downsampling version: encoder stops at 8x8 (instead of 4x4), uses AvgPool to reduce aliasing.
    
    Input: alpha_11(t), alpha_12(t) [2 channels] sequence
    Output: alpha_11(t+1), alpha_12(t+1) [2 channels]
    """
    def __init__(self, image_size=32, C_hid=64, use_skip=False):
        super().__init__()
        self.use_skip = False  # Force skip connections off for this experiment
        self.image_size = image_size
        self.C_hid = C_hid
        C_in = 2  # alpha_11 and alpha_12 components
        
        # Spatial encoder: 32x32 -> 16x16 -> 8x8 (stops at 8x8, not 4x4)
        # Uses AvgPool instead of MaxPool to reduce aliasing
        self.encoder = nn.Sequential(
            # Stage 1: 32x32 -> 16x16
            nn.Conv2d(C_in, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            # Stage 2: 16x16 -> 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            # Stage 3: 8x8 (no downsampling, just conv to C_hid channels)
            nn.Conv2d(64, C_hid, kernel_size=3, padding=1),
            nn.BatchNorm2d(C_hid),
            nn.ReLU(inplace=True))
        
        # Skip connections disabled for this experiment
        if use_skip:
            self.skip1 = nn.Sequential(
                nn.Conv2d(32, 16, kernel_size=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True))
            self.skip2 = nn.Sequential(
                nn.Conv2d(64, 32, kernel_size=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True))
        
        # Compact GRU for temporal processing (8x8 spatial)
        # input_size = C_hid * 8 * 8
        # Reduced capacity: hidden_size=128, num_layers=1
        self.gru = nn.GRU(
            input_size=C_hid * 8 * 8,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            dropout=0.0)
        
        # Project GRU output back to spatial
        self.gru_to_spatial = nn.Linear(128, C_hid * 8 * 8)
        
        # Decoder with upsampling: 8x8 -> 16x16 -> 32x32 (2 upsamplings)
        self.decoder = nn.Sequential(
            # 8x8 -> 16x16
            nn.ConvTranspose2d(C_hid, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 16x16 -> 32x32
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # Final refinement at full resolution
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=3, padding=1),  # Output: 2 channels (alpha_11, alpha_12) - continuous values (no activation)
        )

    def forward(self, x_seq, hidden=None):
        """
        Forward pass: Predicts the NEXT timestep after the input sequence.
        
        Args:
            x_seq: (B, T, 2, H, W) - alpha_11 and alpha_12 sequence of T consecutive timesteps
                   If T=seq_len, this represents steps [t-seq_len+1, ..., t]
                   Channel 0: alpha_11, Channel 1: alpha_12
            hidden: GRU hidden state (optional)
        
        Returns:
            output: (B, 2, H, W) - predicted alpha_11 and alpha_12 at step t+1 (the immediate next step)
                    Channel 0: alpha_11, Channel 1: alpha_12
            hidden: final GRU hidden state
        """
        B, T, C, H, W = x_seq.shape
        encoded_sequence = []
        
        # Encode each timestep
        for t in range(T):
            x_t = x_seq[:, t]  # (B, 2, H, W) - alpha_11 and alpha_12
            x_encoded = self.encoder(x_t)  # (B, C_hid, 8, 8)
            
            # Assert encoded spatial size is 8x8
            assert x_encoded.shape[2] == 8 and x_encoded.shape[3] == 8, \
                f"Encoder output must be 8x8, got {x_encoded.shape[2]}x{x_encoded.shape[3]}"
            
            # Flatten for GRU
            x_flat = x_encoded.view(B, 1, -1)  # (B, 1, C_hid*8*8)
            encoded_sequence.append(x_flat)
        
        # Stack encoded sequence
        encoded_sequence = torch.cat(encoded_sequence, dim=1)  # (B, T, C_hid*8*8)
        
        # Temporal processing with GRU
        x_temporal, hidden = self.gru(encoded_sequence, hidden)  # (B, T, 128)
        
        # Use last timestep output for prediction
        x_last = x_temporal[:, -1, :]  # (B, 128)
        
        # Project back to spatial dimensions
        x_projected = self.gru_to_spatial(x_last)  # (B, C_hid*8*8)
        
        # Reshape to spatial
        x_spatial = x_projected.view(B, self.C_hid, 8, 8)  # (B, C_hid, 8, 8)
        
        # Assert spatial size is 8x8
        assert x_spatial.shape[2] == 8 and x_spatial.shape[3] == 8, \
            f"Spatial projection must be 8x8, got {x_spatial.shape[2]}x{x_spatial.shape[3]}"
        
        # Decode to alpha_11 and alpha_12 (2D slice)
        alpha_next = self.decoder(x_spatial)  # (B, 2, H, W) - alpha_11 and alpha_12
        
        # Assert output spatial size matches input
        assert alpha_next.shape[2] == H and alpha_next.shape[3] == W, \
            f"Decoder output must match input size {H}x{W}, got {alpha_next.shape[2]}x{alpha_next.shape[3]}"
        
        return alpha_next, hidden


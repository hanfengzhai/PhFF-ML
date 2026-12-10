import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class CNNEncoder(nn.Module):
    def __init__(self, spatial_size=16, in_channels=9, hidden_channels=[16, 32, 64], feature_dim=128):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, hidden_channels[0], 3, 1, 1)
        self.bn1 = nn.BatchNorm3d(hidden_channels[0])
        self.pool1 = nn.MaxPool3d(2)
        self.conv2 = nn.Conv3d(hidden_channels[0], hidden_channels[1], 3, 1, 1)
        self.bn2 = nn.BatchNorm3d(hidden_channels[1])
        self.pool2 = nn.MaxPool3d(2)
        self.conv3 = nn.Conv3d(hidden_channels[1], hidden_channels[2], 3, 1, 1)
        self.bn3 = nn.BatchNorm3d(hidden_channels[2])
        self.fc = nn.Linear(hidden_channels[2] * (spatial_size // 4)**3, feature_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, return_intermediates=False):
        feat1 = F.relu(self.bn1(self.conv1(x)))
        feat2 = F.relu(self.bn2(self.conv2(self.pool1(feat1))))
        feat3 = F.relu(self.bn3(self.conv3(self.pool2(feat2))))
        out = self.fc(feat3.reshape(feat3.size(0), -1))
        return (out, [feat1, feat2, feat3]) if return_intermediates else out


class CNNDecoder(nn.Module):
    def __init__(self, spatial_size=16, out_channels=9, hidden_channels=[64, 32, 16], feature_dim=128):
        super().__init__()
        self.spatial_size = spatial_size
        self.hidden_channels = hidden_channels        
        self.fc = nn.Linear(feature_dim, hidden_channels[0] * (spatial_size // 4)**3)        
        self.upconv1 = nn.ConvTranspose3d(hidden_channels[0], hidden_channels[1], 
                                          kernel_size=2, stride=2)
        self.bn1 = nn.BatchNorm3d(hidden_channels[1])
        self.conv1 = nn.Conv3d(hidden_channels[1], hidden_channels[1], 3, 1, 1)
        self.bn1_conv = nn.BatchNorm3d(hidden_channels[1])
        self.upconv2 = nn.ConvTranspose3d(hidden_channels[1], hidden_channels[2], 
                                          kernel_size=2, stride=2)
        self.bn2 = nn.BatchNorm3d(hidden_channels[2])
        self.conv2 = nn.Conv3d(hidden_channels[2], hidden_channels[2], 3, 1, 1)
        self.bn2_conv = nn.BatchNorm3d(hidden_channels[2])        
        self.conv_out = nn.Conv3d(hidden_channels[2], out_channels, 3, 1, 1)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.fc(x)
        x = x.reshape(x.size(0), self.hidden_channels[0], 
                      self.spatial_size // 4, 
                      self.spatial_size // 4, 
                      self.spatial_size // 4)        
        x = F.relu(self.bn1(self.upconv1(x)))
        x = F.relu(self.bn1_conv(self.conv1(x)))        
        x = F.relu(self.bn2(self.upconv2(x)))
        x = F.relu(self.bn2_conv(self.conv2(x)))        
        x = self.conv_out(x)
        return x


class TemporalAttention(nn.Module):
    def __init__(self, feature_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.feature_dim = feature_dim
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        self.head_dim = feature_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(feature_dim, feature_dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(feature_dim, feature_dim)
        self.proj_drop = nn.Dropout(dropout)
        
    def forward(self, x):
        # x: B x T x feature_dim
        B, T, C = x.shape
        
        # Multi-head attention across time
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3 x B x num_heads x T x head_dim
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # B x num_heads x T x T
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention
        out = attn @ v  # B x num_heads x T x head_dim
        out = out.transpose(1, 2).reshape(B, T, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        
        return out


class SpatialAttention(nn.Module):
    def __init__(self, feature_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.feature_dim = feature_dim
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        self.head_dim = feature_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(feature_dim, feature_dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(feature_dim, feature_dim)
        self.proj_drop = nn.Dropout(dropout)
        
    def forward(self, x):
        # x: B x S x feature_dim (S = sequence of spatial tokens or features)
        B, S, C = x.shape
        
        # Multi-head attention across spatial dimension
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3 x B x num_heads x S x head_dim
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # B x num_heads x S x S
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention
        out = attn @ v  # B x num_heads x S x head_dim
        out = out.transpose(1, 2).reshape(B, S, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        
        return out


class SpatialTemporalTransformerBlock(nn.Module):
    def __init__(self, feature_dim, num_heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        
        # Temporal attention
        self.norm1 = nn.LayerNorm(feature_dim)
        self.temporal_attn = TemporalAttention(feature_dim, num_heads, dropout)
        
        # Spatial attention
        self.norm2 = nn.LayerNorm(feature_dim)
        self.spatial_attn = SpatialAttention(feature_dim, num_heads, dropout)
        
        # MLP
        self.norm3 = nn.LayerNorm(feature_dim)
        mlp_hidden = int(feature_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, feature_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # x: B x T x S x feature_dim
        B, T, S, C = x.shape
        
        # Temporal attention: attend across time for each spatial location
        x_temp = x.permute(0, 2, 1, 3).reshape(B * S, T, C)  # (B*S) x T x C
        x_temp = x_temp + self.temporal_attn(self.norm1(x_temp))
        x = x_temp.reshape(B, S, T, C).permute(0, 2, 1, 3)  # B x T x S x C
        
        # Spatial attention: attend across spatial locations for each timestep
        x_spat = x.permute(0, 1, 2, 3).reshape(B * T, S, C)  # (B*T) x S x C
        x_spat = x_spat + self.spatial_attn(self.norm2(x_spat))
        x = x_spat.reshape(B, T, S, C)
        
        # MLP
        x_mlp = x.reshape(B * T * S, C)
        x_mlp = x_mlp + self.mlp(self.norm3(x_mlp))
        x = x_mlp.reshape(B, T, S, C)
        
        return x


class EncoderDecoderSpatialTemporalModel(nn.Module):
    def __init__(self, 
                 spatial_size=64,
                 in_channels=9,
                 out_channels=9,
                 num_timesteps=3,
                 encoder_hidden_channels=[16, 32, 64],
                 decoder_hidden_channels=[64, 32, 16],
                 feature_dim=1024,
                 num_transformer_blocks=4,
                 num_heads=8,
                 mlp_ratio=4,
                 dropout=0.1,
                 use_checkpoint=False):
        super().__init__()
        
        self.spatial_size = spatial_size
        self.in_channels = in_channels
        self.num_timesteps = num_timesteps
        self.feature_dim = feature_dim
        self.use_checkpoint = use_checkpoint
        
        # Encoder - processes each timestep independently
        self.encoder = CNNEncoder(
            spatial_size=spatial_size,
            in_channels=in_channels,
            hidden_channels=encoder_hidden_channels,
            feature_dim=feature_dim
        )
        
        # Spatial-Temporal Transformer
        # We'll use 1 as the spatial sequence length since encoder outputs a single vector
        self.transformer_blocks = nn.ModuleList([
            SpatialTemporalTransformerBlock(feature_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_transformer_blocks)
        ])
        
        # Decoder - reconstructs the output
        self.decoder = CNNDecoder(
            spatial_size=spatial_size,
            out_channels=out_channels,
            hidden_channels=decoder_hidden_channels,
            feature_dim=feature_dim
        )
        
    def forward(self, x):
        # Input: B x (C*T) x N x N x N
        B, CT, N1, N2, N3 = x.shape
        C = self.in_channels
        T = self.num_timesteps
        
        assert CT == C * T, f"Expected {C * T} channels, got {CT}"
        assert N1 == N2 == N3 == self.spatial_size, \
            f"Expected spatial size {self.spatial_size}, got {N1}x{N2}x{N3}"
        
        # Reshape to process each timestep
        x = x.reshape(B, T, C, N1, N2, N3)
        
        # Encode each timestep independently
        encoded_features = []
        for t in range(T):
            x_t = x[:, t]  # B x C x N x N x N
            feat_t = self.encoder(x_t)  # B x feature_dim
            encoded_features.append(feat_t)
        
        # Stack encoded features: B x T x feature_dim
        encoded = torch.stack(encoded_features, dim=1)
        
        # Add spatial dimension (S=1 for global features)
        # B x T x S x feature_dim where S=1
        encoded = encoded.unsqueeze(2)  # B x T x 1 x feature_dim
        
        # Apply spatial-temporal transformer blocks
        for block in self.transformer_blocks:
            if self.use_checkpoint and self.training:
                encoded = checkpoint(block, encoded, use_reentrant=False)
            else:
                encoded = block(encoded)
        
        # Take the last timestep's features
        output_features = encoded[:, -1, 0, :]  # B x feature_dim
        
        # Decode to get output volume
        output = self.decoder(output_features)  # B x C x N x N x N
        
        return output


# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class TemporalAttention(nn.Module):
#     def __init__(self, channels, num_heads=8):
#         super().__init__()
#         self.num_heads = num_heads
#         self.channels = channels
        
#         assert channels % num_heads == 0, "channels must be divisible by num_heads"
        
#         self.head_dim = channels // num_heads
#         self.scale = self.head_dim ** -0.5
        
#         self.qkv = nn.Linear(channels, channels * 3)
#         self.proj = nn.Linear(channels, channels)
        
#     def forward(self, x):
#         # x: B x T x C x N x N x N
#         B, T, C, N1, N2, N3 = x.shape
        
#         # Reshape to treat spatial dimensions as batch
#         x_flat = x.permute(0, 3, 4, 5, 1, 2).reshape(B * N1 * N2 * N3, T, C)
        
#         # Multi-head attention across time
#         qkv = self.qkv(x_flat).reshape(B * N1 * N2 * N3, T, 3, self.num_heads, self.head_dim)
#         qkv = qkv.permute(2, 0, 3, 1, 4)  # 3 x (B*N*N*N) x num_heads x T x head_dim
#         q, k, v = qkv[0], qkv[1], qkv[2]
        
#         # Attention
#         attn = (q @ k.transpose(-2, -1)) * self.scale  # (B*N*N*N) x num_heads x T x T
#         attn = F.softmax(attn, dim=-1)
        
#         # Apply attention
#         out = attn @ v  # (B*N*N*N) x num_heads x T x head_dim
#         out = out.transpose(1, 2).reshape(B * N1 * N2 * N3, T, C)
#         out = self.proj(out)
        
#         # Reshape back
#         out = out.reshape(B, N1, N2, N3, T, C).permute(0, 4, 5, 1, 2, 3)
        
#         return out


# class SpatialAttention(nn.Module):
#     def __init__(self, channels, num_heads=8, spatial_reduction=1):
#         super().__init__()
#         self.num_heads = num_heads
#         self.channels = channels
#         self.spatial_reduction = spatial_reduction
        
#         assert channels % num_heads == 0, "channels must be divisible by num_heads"
        
#         self.head_dim = channels // num_heads
#         self.scale = self.head_dim ** -0.5
        
#         self.qkv = nn.Linear(channels, channels * 3)
#         self.proj = nn.Linear(channels, channels)
        
#         # Optional: downsample for computational efficiency
#         if spatial_reduction > 1:
#             self.sr = nn.Conv3d(channels, channels, kernel_size=spatial_reduction, 
#                                stride=spatial_reduction)
#             self.norm = nn.LayerNorm(channels)
        
#     def forward(self, x):
#         # x: B x T x C x N x N x N
#         B, T, C, N1, N2, N3 = x.shape
        
#         # Process each timestep separately
#         x_flat = x.permute(0, 1, 3, 4, 5, 2).reshape(B * T, N1 * N2 * N3, C)
        
#         # Query from all spatial locations
#         q = self.qkv(x_flat)[:, :, :C].reshape(B * T, N1 * N2 * N3, self.num_heads, self.head_dim)
#         q = q.permute(0, 2, 1, 3)  # (B*T) x num_heads x (N*N*N) x head_dim
        
#         # Key and Value (potentially downsampled)
#         if hasattr(self, 'sr'):
#             x_sr = x.reshape(B * T, C, N1, N2, N3)
#             x_sr = self.sr(x_sr)  # Downsample spatially
#             _, _, N1_r, N2_r, N3_r = x_sr.shape
#             x_sr = x_sr.reshape(B * T, C, N1_r * N2_r * N3_r).permute(0, 2, 1)
#             x_sr = self.norm(x_sr)
#             kv = self.qkv(x_sr)[:, :, C:].reshape(B * T, N1_r * N2_r * N3_r, 2, self.num_heads, self.head_dim)
#         else:
#             kv = self.qkv(x_flat)[:, :, C:].reshape(B * T, N1 * N2 * N3, 2, self.num_heads, self.head_dim)
        
#         kv = kv.permute(2, 0, 3, 1, 4)  # 2 x (B*T) x num_heads x (N*N*N) x head_dim
#         k, v = kv[0], kv[1]
        
#         # Attention
#         attn = (q @ k.transpose(-2, -1)) * self.scale
#         attn = F.softmax(attn, dim=-1)
        
#         # Apply attention
#         out = attn @ v  # (B*T) x num_heads x (N*N*N) x head_dim
#         out = out.transpose(1, 2).reshape(B * T, N1 * N2 * N3, C)
#         out = self.proj(out)
        
#         # Reshape back
#         out = out.reshape(B, T, N1, N2, N3, C).permute(0, 1, 5, 2, 3, 4)
        
#         return out


# class SpatialTemporalBlock(nn.Module):
#     def __init__(self, channels, num_heads=8, mlp_ratio=4, spatial_reduction=1):
#         super().__init__()
        
#         self.norm1 = nn.LayerNorm(channels)
#         self.temporal_attn = TemporalAttention(channels, num_heads)
        
#         self.norm2 = nn.LayerNorm(channels)
#         self.spatial_attn = SpatialAttention(channels, num_heads, spatial_reduction)
        
#         self.norm3 = nn.LayerNorm(channels)
#         mlp_hidden = int(channels * mlp_ratio)
#         self.mlp = nn.Sequential(
#             nn.Linear(channels, mlp_hidden),
#             nn.GELU(),
#             nn.Linear(mlp_hidden, channels)
#         )
        
#     def forward(self, x):
#         # x: B x T x C x N x N x N
#         B, T, C, N1, N2, N3 = x.shape
        
#         # Temporal attention
#         x_norm = x.permute(0, 1, 3, 4, 5, 2)  # B x T x N x N x N x C
#         x_norm = self.norm1(x_norm).permute(0, 1, 5, 2, 3, 4)  # Back to B x T x C x N x N x N
#         x = x + self.temporal_attn(x_norm)
        
#         # Spatial attention
#         x_norm = x.permute(0, 1, 3, 4, 5, 2)
#         x_norm = self.norm2(x_norm).permute(0, 1, 5, 2, 3, 4)
#         x = x + self.spatial_attn(x_norm)
        
#         # MLP
#         x_norm = x.permute(0, 1, 3, 4, 5, 2)
#         x_norm = self.norm3(x_norm)
#         x_mlp = self.mlp(x_norm).permute(0, 1, 5, 2, 3, 4)
#         x = x + x_mlp
        
#         return x


# class SpatialTemporalModel(nn.Module):
#     def __init__(self, in_channels, out_channels, num_timesteps, 
#                  hidden_channels=64, num_blocks=4, num_heads=8, 
#                  mlp_ratio=4, spatial_reduction=1):
#         super().__init__()
        
#         self.num_timesteps = num_timesteps
#         self.in_channels = in_channels
#         self.hidden_channels = hidden_channels
        
#         # Input projection: B x (C*T) x N x N x N -> B x T x hidden_channels x N x N x N
#         # We'll do this with a simple Conv3d without groups
#         self.input_proj = nn.Conv3d(in_channels * num_timesteps, 
#                                     hidden_channels * num_timesteps, 
#                                     kernel_size=1)
        
#         # Spatial-Temporal blocks
#         self.blocks = nn.ModuleList([
#             SpatialTemporalBlock(hidden_channels, num_heads, mlp_ratio, spatial_reduction)
#             for _ in range(num_blocks)
#         ])
        
#         # Output projection
#         self.norm = nn.LayerNorm(hidden_channels)
#         self.output_proj = nn.Conv3d(hidden_channels, out_channels, kernel_size=1)
        
#     def forward(self, x):
#         # Input: B x (C*T) x N x N x N
#         B, CT, N1, N2, N3 = x.shape
#         C = self.in_channels
#         T = self.num_timesteps
        
#         assert CT == C * T, f"Expected {C * T} channels, got {CT}"
        
#         # Project
#         x = self.input_proj(x)  # B x (hidden*T) x N x N x N
        
#         # Reshape to B x T x hidden x N x N x N
#         x = x.reshape(B, self.hidden_channels, T, N1, N2, N3)
#         x = x.permute(0, 2, 1, 3, 4, 5)  # B x T x hidden x N x N x N
        
#         # Apply spatial-temporal blocks
#         for block in self.blocks:
#             x = block(x)
        
#         # Take last timestep and project to output
#         x_out = x[:, -1]  # B x hidden x N x N x N
#         x_out = x_out.permute(0, 2, 3, 4, 1)  # B x N x N x N x hidden
#         x_out = self.norm(x_out)
#         x_out = x_out.permute(0, 4, 1, 2, 3)  # B x hidden x N x N x N
#         x_out = self.output_proj(x_out)  # B x C x N x N x N
        
#         return x_out

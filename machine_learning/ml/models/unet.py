import torch, torch.nn as nn
import torch.nn.functional as F


class SpatioTemporalUNet(nn.Module):
    def __init__(self, in_channels=18, out_channels=9, hidden_channels=32):
        super(SpatioTemporalUNet, self).__init__()
        
        # Encoder
        self.enc1 = nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.enc2 = nn.Conv3d(hidden_channels, hidden_channels * 2, kernel_size=3, padding=1)
        
        # Decoder
        self.dec1 = nn.Conv3d(hidden_channels * 2, hidden_channels, kernel_size=3, padding=1)
        self.dec2 = nn.Conv3d(hidden_channels, out_channels, kernel_size=3, padding=1)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x shape: [2, 4, 18, 16, 16, 16]
        batch, time, channels, d, h, w = x.shape
        
        # Reshape to process all timesteps together
        x = x.reshape(batch * time, channels, d, h, w)  # [8, 18, 16, 16, 16]
        
        # Encoder
        x1 = self.relu(self.enc1(x))  # [8, 32, 16, 16, 16]
        x2 = self.relu(self.enc2(x1))  # [8, 64, 16, 16, 16]
        
        # Decoder
        x = self.relu(self.dec1(x2))  # [8, 32, 16, 16, 16]
        x = self.dec2(x)  # [8, 9, 16, 16, 16]
        
        # Reshape back
        x = x.reshape(batch, time, -1, d, h, w)  # [2, 4, 9, 16, 16, 16]
        
        return x


class UNet3D(nn.Module):
    def __init__(self, spatial_size=16, in_channels=9, out_channels=9, hidden_channels=[16, 32, 64]):
        super().__init__()
        self.spatial_size = spatial_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Encoder (downsampling path)
        # Note: input will be in_channels * 2 due to concatenation
        self.encoder_blocks = nn.ModuleList()
        self.pool = nn.MaxPool3d(2, 2)
        
        channels = [in_channels * 2] + hidden_channels  # *2 for concatenated input
        for i in range(len(hidden_channels)):
            self.encoder_blocks.append(
                self._double_conv(channels[i], channels[i+1])
            )
        
        # Bottleneck
        self.bottleneck = self._double_conv(hidden_channels[-1], hidden_channels[-1] * 2)
        
        # Decoder (upsampling path)
        self.decoder_blocks = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        
        decoder_channels = [hidden_channels[-1] * 2] + hidden_channels[::-1]
        for i in range(len(hidden_channels)):
            self.upconvs.append(
                nn.ConvTranspose3d(decoder_channels[i], decoder_channels[i+1], 
                                   kernel_size=2, stride=2)
            )
            # *2 because of skip connection concatenation
            self.decoder_blocks.append(
                self._double_conv(decoder_channels[i], decoder_channels[i+1])
            )
        
        # Final output layer
        self.final_conv = nn.Conv3d(hidden_channels[0], out_channels, kernel_size=1)
    
    def _double_conv(self, in_channels, out_channels):
        """Double convolution block: Conv3D -> BN -> ReLU -> Conv3D -> BN -> ReLU"""
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, y, return_features=False):
        """
        Args:
            x: tensor of shape (B, 9, N, N, N)
            y: tensor of shape (B, 9, N, N, N)
            return_features: whether to return intermediate features
        
        Returns:
            output: tensor of shape (B, 9, N, N, N)
            skip_connections (optional): list of feature maps
        """
        # Concatenate inputs along channel dimension
        x = torch.cat([x, y], dim=1)  # B x 18 x N x N x N
        
        # Encoder path with skip connections
        skip_connections = []
        
        for encoder_block in self.encoder_blocks:
            x = encoder_block(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder path
        skip_connections = skip_connections[::-1]  # Reverse for upsampling
        
        for i, (upconv, decoder_block) in enumerate(zip(self.upconvs, self.decoder_blocks)):
            x = upconv(x)
            skip = skip_connections[i]
            
            # Handle size mismatch due to odd spatial dimensions
            if x.shape != skip.shape:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=True)
            
            # Concatenate skip connection
            x = torch.cat([skip, x], dim=1)
            x = decoder_block(x)
        
        # Final output
        output = self.final_conv(x)  # B x 9 x N x N x N
        
        if return_features:
            return output, skip_connections
        return output
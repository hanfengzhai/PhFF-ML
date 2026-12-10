import torch, torch.nn as nn
import torch.nn.functional as F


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


class CNNAutoencoder(nn.Module):
    def __init__(self, spatial_size=16, channels=9, hidden_channels=[16, 32, 64], feature_dim=128):
        super().__init__()
        self.encoder = CNNEncoder(
            spatial_size=spatial_size,
            in_channels=channels,
            hidden_channels=hidden_channels,
            feature_dim=feature_dim
        )
        self.decoder = CNNDecoder(
            spatial_size=spatial_size,
            out_channels=channels,
            hidden_channels=hidden_channels[::-1],  # Reverse the channel list
            feature_dim=feature_dim
        )
    
    def forward(self, x, return_latent=False):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        if return_latent:
            return reconstruction, latent
        return reconstruction
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
import torch
import torch.nn as nn
import torch.nn.functional as F


class ComponentEncoder(nn.Module):
    """
    CNN Encoder for a single component
    Input size: (B x N x N x N) - single component
    Output size: (B x feature_dim)
    """
    def __init__(self, spatial_size=16, hidden_channels=[16, 32, 64], feature_dim=128):
        super().__init__()
        self.conv1 = nn.Conv3d(1, hidden_channels[0], 3, 1, 1)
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
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (B, N, N, N) -> (B, 1, N, N, N)
        x = x.unsqueeze(1)
        feat1 = F.relu(self.bn1(self.conv1(x)))
        feat2 = F.relu(self.bn2(self.conv2(self.pool1(feat1))))
        feat3 = F.relu(self.bn3(self.conv3(self.pool2(feat2))))
        out = self.fc(feat3.reshape(feat3.size(0), -1))
        return out


class ComponentDecoder(nn.Module):
    """
    CNN Decoder for a single component
    Input size: (B x feature_dim)
    Output size: (B x N x N x N)
    """
    def __init__(self, spatial_size=16, feature_dim=128, hidden_channels=[64, 32, 16]):
        super().__init__()
        self.initial_spatial = spatial_size // 4
        self.initial_channels = hidden_channels[0]
        self.fc = nn.Linear(feature_dim, hidden_channels[0] * self.initial_spatial**3)
        self.deconv1 = nn.ConvTranspose3d(hidden_channels[0], hidden_channels[1], 4, 2, 1)
        self.bn1 = nn.BatchNorm3d(hidden_channels[1])
        self.deconv2 = nn.ConvTranspose3d(hidden_channels[1], hidden_channels[2], 4, 2, 1)
        self.bn2 = nn.BatchNorm3d(hidden_channels[2])
        self.conv_final = nn.Conv3d(hidden_channels[2], 1, 3, 1, 1)
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.ConvTranspose3d, nn.Conv3d)):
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
        x = self.fc(x).reshape(x.size(0), self.initial_channels, 
                               self.initial_spatial, self.initial_spatial, self.initial_spatial)
        x = F.relu(self.bn1(self.deconv1(x)))
        x = F.relu(self.bn2(self.deconv2(x)))
        x = self.conv_final(x)
        # (B, 1, N, N, N) -> (B, N, N, N)
        return x.squeeze(1)


class ComponentNet(nn.Module):
    """
    Single component network: CNN Encoder -> GRU/LSTM -> CNN Decoder
    Input: (B x T x N x N x N) - single component time series
    Output: (B x N x N x N) - predicted next step
    """
    def __init__(self, spatial_size=16, hidden_channels=[16, 32, 64], 
                 feature_dim=128, rnn_hidden_dim=256, rnn_num_layers=2, 
                 dropout=0.2, use_lstm=False):
        super().__init__()
        self.spatial_size = spatial_size
        self.feature_dim = feature_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        
        self.encoder = ComponentEncoder(spatial_size, hidden_channels, feature_dim)
        
        if use_lstm:
            self.rnn = nn.LSTM(feature_dim, rnn_hidden_dim, rnn_num_layers, 
                              batch_first=True, dropout=dropout if rnn_num_layers > 1 else 0)
        else:
            self.rnn = nn.GRU(feature_dim, rnn_hidden_dim, rnn_num_layers, 
                             batch_first=True, dropout=dropout if rnn_num_layers > 1 else 0)
        
        self.rnn_to_feature = nn.Linear(rnn_hidden_dim, feature_dim)
        self.decoder = ComponentDecoder(spatial_size, feature_dim, 
                                        list(reversed(hidden_channels)))
    
    def forward(self, x):
        """
        x: (B, T, N, N, N) - time series of single component
        Returns: (B, N, N, N) - predicted next step
        """
        batch_size, seq_len = x.size(0), x.size(1)
        
        # Encode each timestep
        encoded_sequence = []
        for t in range(seq_len):
            encoded = self.encoder(x[:, t])  # (B, feature_dim)
            encoded_sequence.append(encoded)
        encoded_sequence = torch.stack(encoded_sequence, dim=1)  # (B, T, feature_dim)
        
        # Process through RNN
        rnn_output, _ = self.rnn(encoded_sequence)
        
        # Take last output and decode to next step
        last_output = rnn_output[:, -1]  # (B, rnn_hidden_dim)
        feature = self.rnn_to_feature(last_output)  # (B, feature_dim)
        predicted = self.decoder(feature)  # (B, N, N, N)
        
        return predicted


class MultiComponentGRU(nn.Module):
    """
    Model with 9 separate sub-networks for each Nye tensor component
    Input size: (B x T x 9 x N x N x N)
    Output size: (B x 9 x N x N x N) - predicted next step
    """
    def __init__(self, spatial_size=16, hidden_channels=[16, 32, 64], 
                 feature_dim=128, rnn_hidden_dim=256, rnn_num_layers=2, 
                 dropout=0.2, use_lstm=False):
        super().__init__()
        self.spatial_size = spatial_size
        
        # Create 9 separate networks for each component
        self.networks = nn.ModuleList([
            ComponentNet(spatial_size, hidden_channels, feature_dim, 
                        rnn_hidden_dim, rnn_num_layers, dropout, use_lstm)
            for _ in range(9)
        ])
    
    def forward(self, x):
        """
        x: (B, T, 9, N, N, N)
        Returns: (B, 9, N, N, N) - predicted next step
        """
        batch_size, seq_len = x.size(0), x.size(1)
        predictions = []
        
        # Process each component separately
        for comp_idx in range(9):
            # Extract component: (B, T, N, N, N)
            comp_sequence = x[:, :, comp_idx]
            # Predict next step: (B, N, N, N)
            comp_pred = self.networks[comp_idx](comp_sequence)
            predictions.append(comp_pred)
        
        # Stack predictions: (B, 9, N, N, N)
        return torch.stack(predictions, dim=1)


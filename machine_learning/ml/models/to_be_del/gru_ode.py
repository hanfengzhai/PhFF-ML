import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint


class ODEFunc(nn.Module):
    """Neural ODE function: dζ/dt = H(ζ)"""
    def __init__(self, latent_dim, hidden_dim=256, num_layers=2):
        super().__init__()
        layers = []
        in_dim = latent_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, t, z):
        return self.net(z)


class SpatialEncoder(nn.Module):
    """CNN Encoder for spatial field: (B, C, N, N, N) -> (B, feature_dim)"""
    def __init__(self, spatial_size=16, in_channels=18, hidden_channels=[16, 32, 64], feature_dim=128):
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
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (B, C, N, N, N)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.reshape(x.size(0), -1)
        return self.fc(x)


class SpatialDecoder(nn.Module):
    """CNN Decoder for spatial field: (B, feature_dim) -> (B, C, N, N, N)"""
    def __init__(self, spatial_size=16, out_channels=9, feature_dim=128, hidden_channels=[64, 32, 16]):
        super().__init__()
        self.initial_spatial = spatial_size // 4
        self.initial_channels = hidden_channels[0]
        self.fc = nn.Linear(feature_dim, hidden_channels[0] * self.initial_spatial**3)
        self.deconv1 = nn.ConvTranspose3d(hidden_channels[0], hidden_channels[1], 4, 2, 1)
        self.bn1 = nn.BatchNorm3d(hidden_channels[1])
        self.deconv2 = nn.ConvTranspose3d(hidden_channels[1], hidden_channels[2], 4, 2, 1)
        self.bn2 = nn.BatchNorm3d(hidden_channels[2])
        self.conv_final = nn.Conv3d(hidden_channels[2], out_channels, 3, 1, 1)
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
        # x: (B, feature_dim)
        x = self.fc(x).reshape(x.size(0), self.initial_channels,
                               self.initial_spatial, self.initial_spatial, self.initial_spatial)
        x = F.relu(self.bn1(self.deconv1(x)))
        x = F.relu(self.bn2(self.deconv2(x)))
        x = self.conv_final(x)
        return x


class GRUODE(nn.Module):
    """
    GRU + Neural ODE model for predicting Nye tensor evolution
    Input: (B, T, 18, N, N, N) - past 5-step nye tensor (9) + stress field (9)
    Output: (B, 9, N, N, N) - predicted future 1-step nye tensor
    """
    def __init__(self, spatial_size=16, in_channels=18, out_channels=9,
                 hidden_channels=[16, 32, 64], feature_dim=128,
                 rnn_hidden_dim=256, rnn_num_layers=2, rnn_dropout=0.2,
                 latent_dim=128, ode_hidden_dim=256, ode_num_layers=2,
                 use_lstm=False):
        super().__init__()
        self.spatial_size = spatial_size
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim

        # Spatial encoder: (B, 18, N, N, N) -> (B, feature_dim)
        self.spatial_encoder = SpatialEncoder(spatial_size, in_channels, hidden_channels, feature_dim)

        # GRU Encoder: processes sequence of features
        if use_lstm:
            self.gru_encoder = nn.LSTM(feature_dim, rnn_hidden_dim, rnn_num_layers,
                                       batch_first=True, dropout=rnn_dropout if rnn_num_layers > 1 else 0)
        else:
            self.gru_encoder = nn.GRU(feature_dim, rnn_hidden_dim, rnn_num_layers,
                                     batch_first=True, dropout=rnn_dropout if rnn_num_layers > 1 else 0)

        # MLP to map GRU output to latent state
        self.gru_to_latent = nn.Linear(rnn_hidden_dim, latent_dim)

        # Neural ODE function
        self.ode_func = ODEFunc(latent_dim, ode_hidden_dim, ode_num_layers)

        # MLP to map latent state back to features
        self.latent_to_feature = nn.Linear(latent_dim, feature_dim)

        # GRU Decoder: processes features
        if use_lstm:
            self.gru_decoder = nn.LSTM(feature_dim, rnn_hidden_dim, rnn_num_layers,
                                       batch_first=True, dropout=rnn_dropout if rnn_num_layers > 1 else 0)
        else:
            self.gru_decoder = nn.GRU(feature_dim, rnn_hidden_dim, rnn_num_layers,
                                     batch_first=True, dropout=rnn_dropout if rnn_num_layers > 1 else 0)

        # Map GRU decoder output to features
        self.gru_decoder_to_feature = nn.Linear(rnn_hidden_dim, feature_dim)

        # Spatial decoder: (B, feature_dim) -> (B, 9, N, N, N)
        self.spatial_decoder = SpatialDecoder(spatial_size, out_channels, feature_dim,
                                              list(reversed(hidden_channels)))

    def forward(self, x, t_span=None):
        """
        x: (B, T, 18, N, N, N) - input sequence (5 timesteps of nye+stress)
        t_span: time span for ODE integration (default: [0, 1])
        Returns: (B, 9, N, N, N) - predicted nye tensor
        """
        batch_size, seq_len = x.size(0), x.size(1)

        # Encode spatial fields at each timestep
        encoded_sequence = []
        for t in range(seq_len):
            # x[:, t]: (B, 18, N, N, N) -> (B, feature_dim)
            encoded = self.spatial_encoder(x[:, t])
            encoded_sequence.append(encoded)
        encoded_sequence = torch.stack(encoded_sequence, dim=1)  # (B, T, feature_dim)

        # GRU Encoder: process sequence
        gru_enc_out, _ = self.gru_encoder(encoded_sequence)  # (B, T, rnn_hidden_dim)
        last_enc_output = gru_enc_out[:, -1]  # (B, rnn_hidden_dim)

        # Map to latent state: h(φ)
        z0 = self.gru_to_latent(last_enc_output)  # (B, latent_dim)

        # Neural ODE: evolve latent state ζ = ∫₀ᵀ H(ζ) dt
        if t_span is None:
            t_span = torch.tensor([0.0, 1.0], device=z0.device, dtype=z0.dtype)
        z_T = odeint(self.ode_func, z0, t_span)[-1]  # (B, latent_dim)

        # Map latent state back to features
        feature = self.latent_to_feature(z_T)  # (B, feature_dim)

        # GRU Decoder: process features (single timestep)
        feature_seq = feature.unsqueeze(1)  # (B, 1, feature_dim)
        gru_dec_out, _ = self.gru_decoder(feature_seq)  # (B, 1, rnn_hidden_dim)
        decoded_feature = self.gru_decoder_to_feature(gru_dec_out[:, 0])  # (B, feature_dim)

        # Spatial decoder: decode to output field
        output = self.spatial_decoder(decoded_feature)  # (B, 9, N, N, N)

        return output



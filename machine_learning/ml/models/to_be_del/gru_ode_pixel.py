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


class GRUODEPixel(nn.Module):
    """
    GRU + Neural ODE model for per-pixel prediction
    Input: (B, T=10, 18) - past 10 timesteps of 18-dim features (9 nye + 9 stress) at each pixel
    Output: (B, 9) - predicted future 1-step nye tensor components (t+1)
    """
    def __init__(self, input_dim=18, output_dim=9, seq_len=10,
                 feature_dim=128, rnn_hidden_dim=256, rnn_num_layers=2, rnn_dropout=0.2,
                 latent_dim=128, ode_hidden_dim=256, ode_num_layers=2,
                 use_lstm=False):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim

        # Input projection: (18) -> (feature_dim)
        self.input_proj = nn.Linear(input_dim, feature_dim)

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

        # Map GRU decoder output to output features
        self.gru_decoder_to_feature = nn.Linear(rnn_hidden_dim, feature_dim)

        # Output projection: (feature_dim) -> (9)
        self.output_proj = nn.Linear(feature_dim, output_dim)

    def forward(self, x, t_span=None):
        """
        x: (B, T=10, 18) - input sequence (past 10 timesteps of nye+stress at each pixel)
        t_span: time span for ODE integration (default: [0, 1])
        Returns: (B, 9) - predicted nye tensor components at t+1
        """
        batch_size = x.size(0)

        # Project input features
        # x: (B, T, 18) -> (B, T, feature_dim)
        x_proj = self.input_proj(x)  # (B, T, feature_dim)

        # GRU Encoder: process sequence
        gru_enc_out, _ = self.gru_encoder(x_proj)  # (B, T, rnn_hidden_dim)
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

        # Output projection: decode to nye tensor components
        output = self.output_proj(decoded_feature)  # (B, 9)

        return output


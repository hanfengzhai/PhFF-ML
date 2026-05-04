import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding3D(nn.Module):
    def __init__(self, d_model, max_size=64):
        super().__init__()
        # Learnable positional embeddings
        self.pe = nn.Parameter(torch.randn(1, max_size, max_size, max_size, d_model) * 0.02)
    
    def forward(self, x):
        # x: (B, N, N, N, d_model)
        B, N1, N2, N3, C = x.shape
        return x + self.pe[:, :N1, :N2, :N3, :]


class TransformerEncoder(nn.Module):
    """
    Input size: (B x C x N x N x N)
    Output size: (B x feature_dim)
    """
    def __init__(self, spatial_size=16, in_channels=9, d_model=128, nhead=8, 
                 num_layers=4, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.spatial_size = spatial_size
        self.d_model = d_model
        
        # Project input channels to d_model
        self.input_proj = nn.Linear(in_channels, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding3D(d_model, spatial_size)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Linear(d_model, d_model)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # x: (B, C, N, N, N)
        B, C, N1, N2, N3 = x.shape
        
        # Reshape to (B, N*N*N, C)
        x = x.permute(0, 2, 3, 4, 1).reshape(B, N1*N2*N3, C)
        
        # Project to d_model
        x = self.input_proj(x)  # (B, N*N*N, d_model)
        
        # Add positional encoding
        x_with_pos = x.reshape(B, N1, N2, N3, self.d_model)
        x_with_pos = self.pos_encoding(x_with_pos)
        x = x_with_pos.reshape(B, N1*N2*N3, self.d_model)
        
        # Transformer encoding
        x = self.transformer_encoder(x)  # (B, N*N*N, d_model)
        
        # Global average pooling
        x = x.mean(dim=1)  # (B, d_model)
        
        # Output projection
        x = self.output_proj(x)  # (B, feature_dim)
        
        return x


class TransformerDecoder(nn.Module):
    """
    Input size: (B x feature_dim)
    Output size: (B x C x N x N x N)
    """
    def __init__(self, spatial_size=16, out_channels=9, d_model=128, nhead=8,
                 num_layers=4, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.spatial_size = spatial_size
        self.d_model = d_model
        self.num_points = spatial_size ** 3
        
        # Input projection
        self.input_proj = nn.Linear(d_model, d_model)
        
        # Learnable queries for each spatial position
        self.queries = nn.Parameter(torch.randn(1, self.num_points, d_model))
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding3D(d_model, spatial_size)
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Linear(d_model, out_channels)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # x: (B, feature_dim)
        B = x.size(0)
        N = self.spatial_size
        
        # Project and expand to sequence
        memory = self.input_proj(x).unsqueeze(1)  # (B, 1, d_model)
        
        # Expand queries for batch
        queries = self.queries.expand(B, -1, -1)  # (B, N*N*N, d_model)
        
        # Add positional encoding to queries
        queries_with_pos = queries.reshape(B, N, N, N, self.d_model)
        queries_with_pos = self.pos_encoding(queries_with_pos)
        queries = queries_with_pos.reshape(B, self.num_points, self.d_model)
        
        # Transformer decoding
        output = self.transformer_decoder(queries, memory)  # (B, N*N*N, d_model)
        
        # Project to output channels
        output = self.output_proj(output)  # (B, N*N*N, out_channels)
        
        # Reshape to 3D
        output = output.reshape(B, N, N, N, -1).permute(0, 4, 1, 2, 3)  # (B, C, N, N, N)
        
        return output


class Transformer_GRU(nn.Module):
    """ 
    Input size: (B x T x C x N x N x N)
    Output size: (B x T_seq x C x N x N x N)
    """
    def __init__(self, spatial_size=16, in_channels=9, d_model=128, 
                 nhead=8, num_encoder_layers=4, num_decoder_layers=4,
                 dim_feedforward=512, transformer_dropout=0.1,
                 gru_hidden_dim=256, gru_num_layers=2, gru_dropout=0.2):
        super().__init__()
        self.spatial_size = spatial_size
        self.d_model = d_model
        self.gru_hidden_dim = gru_hidden_dim
        self.gru_num_layers = gru_num_layers

        self.encoder = TransformerEncoder(
            spatial_size, in_channels, d_model, nhead, 
            num_encoder_layers, dim_feedforward, transformer_dropout
        )
        self.decoder = TransformerDecoder(
            spatial_size, in_channels, d_model, nhead,
            num_decoder_layers, dim_feedforward, transformer_dropout
        )
        self.gru = nn.GRU(
            d_model, gru_hidden_dim, gru_num_layers, 
            batch_first=True, 
            dropout=gru_dropout if gru_num_layers > 1 else 0
        )
        self.feature_to_gru = nn.Linear(d_model, gru_hidden_dim)
        self.gru_to_feature = nn.Linear(gru_hidden_dim, d_model)
        
    def forward(self, x, seq_length=1):
        batch_size, input_seq_len = x.size(0), x.size(1)
        
        # Encode each timestep
        encoded_sequence = []
        for t in range(input_seq_len):
            encoded = self.encoder(x[:, t])
            encoded_sequence.append(encoded)
        encoded_sequence = torch.stack(encoded_sequence, dim=1)  # (B, T, d_model)
        
        # GRU processing
        gru_output, hidden = self.gru(encoded_sequence)  # (B, T, gru_hidden_dim)
        features = self.gru_to_feature(gru_output)  # (B, T, d_model)

        # Decode predictions
        predictions = []
        for t in range(seq_length):
            if t < input_seq_len:
                decoded = self.decoder(features[:, t])
            else:
                # Autoregressive prediction
                last_feature = features[:, -1:, :]
                gru_output_future, hidden = self.gru(last_feature, hidden)
                feature_future = self.gru_to_feature(gru_output_future[:, 0])
                decoded = self.decoder(feature_future)
            predictions.append(decoded)
        
        return torch.stack(predictions, dim=1), hidden

    def predict_next(self, x, n_steps=1):
        batch_size, input_seq_len = x.size(0), x.size(1)
        
        # Encode sequence
        encoded_sequence = []
        for t in range(input_seq_len):
            encoded = self.encoder(x[:, t])
            encoded_sequence.append(encoded)
        encoded_sequence = torch.stack(encoded_sequence, dim=1)
        
        # Get hidden state
        _, hidden = self.gru(encoded_sequence)
        
        # Autoregressive prediction
        predictions = []
        current_input = encoded_sequence[:, -1:, :]
        for _ in range(n_steps):
            gru_output, hidden = self.gru(current_input, hidden)
            feature = self.gru_to_feature(gru_output[:, 0])
            decoded = self.decoder(feature)
            predictions.append(decoded)
            current_input = feature.unsqueeze(1)
        
        return torch.stack(predictions, dim=1)
import torch, torch.nn as nn
import torch.nn.functional as F


class PatchEmbed3D(nn.Module):
    def __init__(self, spatial_size=16, patch_size=4, in_channels=18, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (spatial_size // patch_size) ** 3
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        # B, C, H, W, D -> B, embed_dim, H', W', D'
        x = self.proj(x)
        # B, embed_dim, H', W', D' -> B, num_patches, embed_dim
        x = x.flatten(2).transpose(1, 2)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Self-attention
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        # MLP
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformer3D(nn.Module):
    def __init__(self, spatial_size=16, in_channels=9, out_channels=9, 
                 patch_size=4, embed_dim=256, depth=6, num_heads=8):
        super().__init__()
        self.spatial_size = spatial_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.num_patches = (spatial_size // patch_size) ** 3
        
        # Patch embedding
        self.patch_embed = PatchEmbed3D(spatial_size, patch_size, in_channels * 2, embed_dim)
        
        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Decoder head
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, out_channels * (patch_size ** 3))
        )
        
    def forward(self, x, y):
        B = x.shape[0]
        x = torch.cat([x, y], dim=1)  # B x 18 x N x N x N
        
        # Patch embedding
        x = self.patch_embed(x)  # B x num_patches x embed_dim
        x = x + self.pos_embed
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        # Decode
        x = self.decoder(x)  # B x num_patches x (out_channels * patch_size^3)
        
        # Reshape to volume
        x = x.view(B, self.num_patches, self.out_channels, 
                   self.patch_size, self.patch_size, self.patch_size)
        
        # Rearrange patches back to volume
        patches_per_dim = self.spatial_size // self.patch_size
        x = x.view(B, patches_per_dim, patches_per_dim, patches_per_dim,
                   self.out_channels, self.patch_size, self.patch_size, self.patch_size)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        x = x.view(B, self.out_channels, self.spatial_size, self.spatial_size, self.spatial_size)

        return x


class SparseToGraph:
    def __init__(self, threshold=1e-6, k_neighbors=6):
        self.threshold = threshold
        self.k_neighbors = k_neighbors
    
    def __call__(self, x):
        """Convert sparse 3D field to graph"""
        B, C, H, W, D = x.shape
        
        # Find non-zero points
        mask = x.abs().sum(dim=1) > self.threshold  # B x H x W x D
        
        graphs = []
        for b in range(B):
            # Get coordinates and features of non-zero points
            coords = torch.nonzero(mask[b])  # N x 3
            features = x[b, :, mask[b]].T  # N x C
            
            # Build k-NN graph
            from torch_geometric.nn import knn_graph
            edge_index = knn_graph(coords.float(), k=self.k_neighbors)
            
            from torch_geometric.data import Data
            graphs.append(Data(x=features, pos=coords.float(), edge_index=edge_index))
        
        from torch_geometric.data import Batch
        return Batch.from_data_list(graphs)

class GraphNeuralNetwork3D(nn.Module):
    def __init__(self, in_channels=18, out_channels=9, hidden_dim=128, num_layers=4):
        import torch_geometric.nn as gnn
        super().__init__()
        
        self.encoder = nn.Linear(in_channels, hidden_dim)
        
        self.gnn_layers = nn.ModuleList([
            gnn.GATConv(hidden_dim, hidden_dim, heads=4, concat=False)
            for _ in range(num_layers)
        ])
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_channels)
        )
        
        self.sparse_to_graph = SparseToGraph()
    
    def forward(self, x, y):
        x_cat = torch.cat([x, y], dim=1)
        
        # Convert to graph
        graph = self.sparse_to_graph(x_cat)
        
        # Encode
        h = self.encoder(graph.x)
        
        # GNN layers
        for gnn_layer in self.gnn_layers:
            h = gnn_layer(h, graph.edge_index)
            h = F.relu(h)
        
        # Decode
        out = self.decoder(h)
        
        # Convert back to dense (reconstruction step needed)
        return self._reconstruct_dense(out, graph, x.shape)
    
    def _reconstruct_dense(self, features, graph, target_shape):
        # Reconstruct dense volume from graph
        B, C, H, W, D = target_shape
        output = torch.zeros(B, C, H, W, D, device=features.device)
        
        # Fill in predicted values at non-zero positions
        # (Implementation depends on your specific needs)
        return output


class CNN_GRU(nn.Module):
    def __init__(self, spatial_size=16, in_channels=9, cnn_hidden=[16, 32, 64], 
                 feature_dim=128, gru_hidden_dim=256, gru_num_layers=2, dropout=0.2, use_skip=True):
        super().__init__()
        self.spatial_size, self.feature_dim = spatial_size, feature_dim
        self.gru_hidden_dim, self.gru_num_layers, self.use_skip = gru_hidden_dim, gru_num_layers, use_skip
        
        self.encoder = CNNEncoder(spatial_size, in_channels, cnn_hidden, feature_dim)
        self.gru = nn.GRU(feature_dim, gru_hidden_dim, gru_num_layers, batch_first=True, dropout=dropout if gru_num_layers > 1 else 0)
        self.gru_to_feature = nn.Linear(gru_hidden_dim, feature_dim)
        self.decoder = CNNDecoder(spatial_size, feature_dim, [64, 32, 16], in_channels, use_skip)
        
    def forward(self, x, seq_length=1):
        batch_size, input_seq_len = x.size(0), x.size(1)
        encoded_sequence, skip_features_list = [], []
        for t in range(input_seq_len):
            if self.use_skip:
                encoded, skip_feats = self.encoder(x[:, t], return_intermediates=True)
                skip_features_list.append(skip_feats)
            else:
                encoded = self.encoder(x[:, t])
            encoded_sequence.append(encoded)
        encoded_sequence = torch.stack(encoded_sequence, dim=1)
        gru_output, hidden = self.gru(encoded_sequence)
        features = self.gru_to_feature(gru_output)
        
        predictions = []
        for t in range(seq_length):
            if t < input_seq_len:
                decoded = self.decoder(features[:, t], skip_features_list[t] if self.use_skip else None)
            else:
                last_feature = features[:, -1:, :]
                gru_output_future, hidden = self.gru(last_feature, hidden)
                feature_future = self.gru_to_feature(gru_output_future[:, 0])
                decoded = self.decoder(feature_future, skip_features_list[-1] if self.use_skip and skip_features_list else None)
            predictions.append(decoded)
        return torch.stack(predictions, dim=1), hidden
    
    def predict_next(self, x, n_steps=1):
        batch_size, input_seq_len = x.size(0), x.size(1)
        encoded_sequence, skip_features = [], None
        for t in range(input_seq_len):
            if self.use_skip:
                encoded, skip_feats = self.encoder(x[:, t], return_intermediates=True)
                skip_features = skip_feats
            else:
                encoded = self.encoder(x[:, t])
            encoded_sequence.append(encoded)
        encoded_sequence = torch.stack(encoded_sequence, dim=1)
        _, hidden = self.gru(encoded_sequence)

        predictions, current_input = [], encoded_sequence[:, -1:, :]
        for _ in range(n_steps):
            gru_output, hidden = self.gru(current_input, hidden)
            feature = self.gru_to_feature(gru_output[:, 0])
            decoded = self.decoder(feature, skip_features if self.use_skip else None)
            predictions.append(decoded)
            current_input = feature.unsqueeze(1)
        return torch.stack(predictions, dim=1)
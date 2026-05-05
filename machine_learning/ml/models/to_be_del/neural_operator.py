import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes to multiply
        self.modes2 = modes2
        self.modes3 = modes3
        self.mode_weights = nn.Parameter(torch.ones(modes1, modes2, modes3))

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))

    def compl_mul3d(self, input, weights):
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfftn(x, dim=[-3,-2,-1])

        out_ft = torch.zeros(batchsize, self.out_channels, 
                             x.size(-3), x.size(-2), x.size(-1)//2 + 1, 
                             dtype=torch.cfloat, device=x.device)

        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)), dim=[-3,-2,-1])


        # batchsize = x.shape[0]
        # x_ft = torch.fft.rfftn(x, dim=[-3,-2,-1])

        # out_ft = torch.zeros(batchsize, self.out_channels, 
        #                     x.size(-3), x.size(-2), x.size(-1)//2 + 1, 
        #                     dtype=torch.cfloat, device=x.device)
        
        # # Apply learnable mode weights to all four quadrants
        # mode_weight = torch.sigmoid(self.mode_weights).unsqueeze(0).unsqueeze(0)
        
        # out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
        #     self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1) * mode_weight
        
        # out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
        #     self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2) * mode_weight
        
        # out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
        #     self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3) * mode_weight
        
        # out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
        #     self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4) * mode_weight

        # x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)), dim=[-3,-2,-1])

        return x


class FNO3D(nn.Module):
    def __init__(self, modes_1, modes_2, modes_3, width=20, in_channels=9, out_channels=9, enforce_symmetry=False):
        super(FNO3D, self).__init__()
        self.modes_1 = modes_1
        self.modes_2 = modes_2
        self.modes_3 = modes_3
        self.width = width
        
        self.fc0 = nn.Linear(in_channels, self.width)  # input channel to hidden

        self.conv0 = SpectralConv3d(self.width, self.width, self.modes_1, self.modes_2, self.modes_3)
        self.conv1 = SpectralConv3d(self.width, self.width, self.modes_1, self.modes_2, self.modes_3)
        self.conv2 = SpectralConv3d(self.width, self.width, self.modes_1, self.modes_2, self.modes_3)
        self.conv3 = SpectralConv3d(self.width, self.width, self.modes_1, self.modes_2, self.modes_3)

        self.w0 = nn.Conv3d(self.width, self.width, 1)
        self.w1 = nn.Conv3d(self.width, self.width, 1)
        self.w2 = nn.Conv3d(self.width, self.width, 1)
        self.w3 = nn.Conv3d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, out_channels)

        self.enforce_symmetry = enforce_symmetry

    def forward(self, x):
        # x: (batch, channels, x, y, z)
        x = x.permute(0, 2, 3, 4, 1)  # (batch, x, y, z, channels)
        x = self.fc0(x)
        x = x.permute(0, 4, 1, 2, 3)  # (batch, width, x, y, z)

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        x = x.permute(0, 2, 3, 4, 1)  # (batch, x, y, z, width)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = x.permute(0, 4, 1, 2, 3)  # (batch, out_channels, x, y, z)

        # Optional: Enforce symmetry in the stress tensor predictions
        if self.enforce_symmetry:
            x = (x + x[:, [0, 3, 6, 1, 4, 7, 2, 5, 8], ...]) / 2.0
        
        return x


# class SpectralConv3d(nn.Module):
#     def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
#         super(SpectralConv3d, self).__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.modes1 = modes1
#         self.modes2 = modes2
#         self.modes3 = modes3

#         self.scale = (1 / (in_channels * out_channels))
#         self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, 2))
#         self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, 2))
#         self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, 2))
#         self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, 2))

#     def compl_mul3d(self, input, weights):
#         return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

#     def forward(self, x):
#         batchsize = x.shape[0]
#         size1, size2, size3 = x.shape[-3], x.shape[-2], x.shape[-1]

#         x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])
#         out_ft = torch.zeros(batchsize, self.out_channels, size1, size2, size3//2 + 1, dtype=torch.cfloat, device=x.device)

#         # Ensure we don't exceed the available modes
#         m1 = min(self.modes1, size1//2+1)
#         m2 = min(self.modes2, size2//2+1)
#         m3 = min(self.modes3, size3//2+1)

#         out_ft[:, :, :m1, :m2, :m3] = \
#             self.compl_mul3d(x_ft[:, :, :m1, :m2, :m3], 
#                              torch.view_as_complex(self.weights1[:, :, :m1, :m2, :m3]))
#         out_ft[:, :, -m1:, :m2, :m3] = \
#             self.compl_mul3d(x_ft[:, :, -m1:, :m2, :m3], 
#                              torch.view_as_complex(self.weights2[:, :, :m1, :m2, :m3]))
#         out_ft[:, :, :m1, -m2:, :m3] = \
#             self.compl_mul3d(x_ft[:, :, :m1, -m2:, :m3], 
#                              torch.view_as_complex(self.weights3[:, :, :m1, :m2, :m3]))
#         out_ft[:, :, -m1:, -m2:, :m3] = \
#             self.compl_mul3d(x_ft[:, :, -m1:, -m2:, :m3], 
#                              torch.view_as_complex(self.weights4[:, :, :m1, :m2, :m3]))

#         x = torch.fft.irfftn(out_ft, s=(size1, size2, size3))
#         return x

# class FNO3D(nn.Module):
#     def __init__(self, in_channels=18, out_channels=9, hidden_channels=32, crop_size=16, target_size=8, modes1=8, modes2=8):
#         super(FNO3D, self).__init__()
#         self.crop_size = crop_size
#         self.target_size = target_size
        
#         # Calculate modes3 based on crop_size
#         self.modes3 = min(modes1, crop_size // 2 + 1)

#         self.conv0 = nn.Conv3d(in_channels, hidden_channels, 1)
        
#         self.conv1 = SpectralConv3d(hidden_channels, hidden_channels, modes1, modes2, self.modes3)
#         self.conv2 = SpectralConv3d(hidden_channels, hidden_channels, modes1, modes2, self.modes3)
#         self.conv3 = SpectralConv3d(hidden_channels, hidden_channels, modes1, modes2, self.modes3)
#         self.conv4 = SpectralConv3d(hidden_channels, hidden_channels, modes1, modes2, self.modes3)
        
#         self.w1 = nn.Conv3d(hidden_channels, hidden_channels, 1)
#         self.w2 = nn.Conv3d(hidden_channels, hidden_channels, 1)
#         self.w3 = nn.Conv3d(hidden_channels, hidden_channels, 1)
#         self.w4 = nn.Conv3d(hidden_channels, hidden_channels, 1)
        
#         self.bn0 = nn.BatchNorm3d(hidden_channels)
#         self.bn1 = nn.BatchNorm3d(hidden_channels)
#         self.bn2 = nn.BatchNorm3d(hidden_channels)
#         self.bn3 = nn.BatchNorm3d(hidden_channels)
#         self.bn4 = nn.BatchNorm3d(hidden_channels)
        
#         self.fc1 = nn.Linear(hidden_channels, 128)
#         self.fc2 = nn.Linear(128, out_channels)

#     def forward(self, x):
#         # x shape: [2, 4, 18, crop_size, crop_size, crop_size]
#         batch, time, channels, d, h, w = x.shape
        
#         # Reshape to process all timesteps together
#         x = x.reshape(batch * time, channels, d, h, w)
        
#         x = self.conv0(x)
#         x = self.bn0(x)
#         x = F.gelu(x)
        
#         x1 = self.conv1(x)
#         x2 = self.w1(x)
#         x = x1 + x2
#         x = self.bn1(x)
#         x = F.gelu(x)
        
#         x1 = self.conv2(x)
#         x2 = self.w2(x)
#         x = x1 + x2
#         x = self.bn2(x)
#         x = F.gelu(x)
        
#         x1 = self.conv3(x)
#         x2 = self.w3(x)
#         x = x1 + x2
#         x = self.bn3(x)
#         x = F.gelu(x)
        
#         x1 = self.conv4(x)
#         x2 = self.w4(x)
#         x = x1 + x2
#         x = self.bn4(x)
#         x = F.gelu(x)
        
#         # Ensure output size is exactly target_size
#         x = F.adaptive_avg_pool3d(x, (self.target_size, self.target_size, self.target_size))
        
#         x = x.permute(0, 2, 3, 4, 1)
#         x = self.fc1(x)
#         x = F.gelu(x)
#         x = self.fc2(x)
#         x = x.permute(0, 4, 1, 2, 3)
        
#         # Reshape back
#         x = x.reshape(batch, time, -1, self.target_size, self.target_size, self.target_size)
        
#         return x
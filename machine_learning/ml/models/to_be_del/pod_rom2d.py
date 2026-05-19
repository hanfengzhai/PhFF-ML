import torch
import torch.nn as nn


class PODROM2D(nn.Module):
    """Predict POD coefficients from a 2D field and reconstruct displacement."""

    def __init__(self, pod_mean, pod_modes, in_channels=1, hidden_channels=64,
                 coeff_mean=None, coeff_std=None):
        super().__init__()
        if pod_mean.ndim != 3 or pod_mean.shape[0] != 2:
            raise ValueError("pod_mean must have shape (2, H, W).")
        if pod_modes.ndim != 4 or pod_modes.shape[1] != 2:
            raise ValueError("pod_modes must have shape (R, 2, H, W).")
        if pod_modes.shape[-2:] != pod_mean.shape[-2:]:
            raise ValueError("pod_modes and pod_mean must have matching spatial size.")

        self.rank = int(pod_modes.shape[0])
        self.H = int(pod_mean.shape[-2])
        self.W = int(pod_mean.shape[-1])
        feat_dim = 2 * self.H * self.W

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.coeff_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, self.rank),
        )

        pod_mean = torch.as_tensor(pod_mean, dtype=torch.float32).reshape(1, feat_dim)
        pod_modes = torch.as_tensor(pod_modes, dtype=torch.float32).reshape(self.rank, feat_dim)
        self.register_buffer("pod_mean_flat", pod_mean)
        self.register_buffer("pod_modes_flat", pod_modes)

        if coeff_mean is None:
            coeff_mean = torch.zeros(self.rank, dtype=torch.float32)
        if coeff_std is None:
            coeff_std = torch.ones(self.rank, dtype=torch.float32)
        coeff_mean = torch.as_tensor(coeff_mean, dtype=torch.float32).reshape(1, self.rank)
        coeff_std = torch.as_tensor(coeff_std, dtype=torch.float32).reshape(1, self.rank)
        coeff_std = torch.clamp(coeff_std, min=1e-6)
        self.register_buffer("coeff_mean", coeff_mean)
        self.register_buffer("coeff_std", coeff_std)

    def predict_coefficients(self, x):
        return self.coeff_head(self.encoder(x))

    def denormalise_coefficients(self, coeffs_norm):
        return coeffs_norm * self.coeff_std + self.coeff_mean

    def reconstruct_from_coefficients(self, coeffs):
        # coeffs: (B, R), pod_modes_flat: (R, 2*H*W)
        flat = coeffs @ self.pod_modes_flat + self.pod_mean_flat
        return flat.view(coeffs.shape[0], 2, self.H, self.W)

    def forward(self, x):
        coeffs_norm = self.predict_coefficients(x)
        coeffs = self.denormalise_coefficients(coeffs_norm)
        recon = self.reconstruct_from_coefficients(coeffs)
        return recon, coeffs, coeffs_norm

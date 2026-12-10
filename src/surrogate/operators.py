"""Field normalization, sparse sensor operators, window packing, and paper-aligned masked loss."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import RBFInterpolator
import torch
import torch.nn.functional as F

from .schema import MaskLossSpec, SensorSpec


def compute_step_scale(vector_field: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute per-step peak Euclidean vector magnitude s_k over spatial grid (T, C, H, W) -> (T,)."""
    mag = np.linalg.norm(vector_field, axis=1)
    s_k = np.max(mag, axis=(-2, -1))
    return np.maximum(s_k, eps).astype(np.float32)


def normalize_vector_field(
    u: np.ndarray,
    s_k: np.ndarray | float,
    *,
    midpoint: float = 1.5,
    half_range: float = 0.5,
) -> np.ndarray:
    """Map physical vector field u onto [midpoint - half_range, midpoint + half_range] via s_k."""
    scale = np.asarray(s_k, dtype=np.float32)
    while scale.ndim < u.ndim:
        scale = scale[..., None]
    return (np.clip(u / scale, -1.0, 1.0) * half_range + midpoint).astype(np.float32)


def denormalize_vector_field(
    u_norm: np.ndarray,
    s_k: np.ndarray | float,
    *,
    midpoint: float = 1.5,
    half_range: float = 0.5,
) -> np.ndarray:
    """Recover physical vector field from normalized u_norm using step scale s_k."""
    scale = np.asarray(s_k, dtype=np.float32)
    while scale.ndim < u_norm.ndim:
        scale = scale[..., None]
    return (((u_norm - midpoint) / half_range) * scale).astype(np.float32)


def make_boundary_coords(N_s: int, h: int, w: int) -> np.ndarray:
    """Place N_s sensors evenly along the perimeter of [0, h-1] x [0, w-1], including all corners."""
    per_side = max(1, N_s // 4)
    pts: List[Tuple[float, float]] = []
    xs = np.linspace(0, w - 1, per_side + 1)[:-1]
    ys = np.linspace(0, h - 1, per_side + 1)[:-1]
    for x in xs:
        pts.append((0.0, float(x)))
    for y in ys:
        pts.append((float(y), float(w - 1)))
    for x in xs[::-1]:
        pts.append((float(h - 1), float(w - 1 - x)))
    for y in ys[::-1]:
        pts.append((float(h - 1 - y), 0.0))
    return np.unique(np.round(np.array(pts, dtype=np.float64)), axis=0)


def make_scattered_coords(N_s: int, h: int, w: int, seed: int = 42) -> np.ndarray:
    """Place N_s sensors quasi-uniformly across the interior via a stratified jittered grid."""
    rng = np.random.default_rng(seed)
    grid_side = int(np.ceil(np.sqrt(N_s)))
    ys = np.linspace(0.08 * (h - 1), 0.92 * (h - 1), grid_side)
    xs = np.linspace(0.08 * (w - 1), 0.92 * (w - 1), grid_side)
    pts = [(float(y), float(x)) for y in ys for x in xs]
    rng.shuffle(pts)
    arr = np.array(pts[:N_s], dtype=np.float64)
    jitter_y = rng.uniform(-0.03 * h, 0.03 * h, size=len(arr))
    jitter_x = rng.uniform(-0.03 * w, 0.03 * w, size=len(arr))
    arr[:, 0] = np.clip(arr[:, 0] + jitter_y, 0, h - 1)
    arr[:, 1] = np.clip(arr[:, 1] + jitter_x, 0, w - 1)
    return np.round(arr)


def apply_sensor_operator(
    vector_field: np.ndarray,
    sensor_spec: SensorSpec,
    *,
    seed_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample vector_field (T, C, H, W) under sensor_spec and return (reconstructed, s_k_sensor)."""
    t_len, n_comp, h, w = vector_field.shape
    seed = sensor_spec.seed + seed_offset
    rng = np.random.default_rng(seed)

    if sensor_spec.kind == "grid":
        x = torch.from_numpy(vector_field.astype(np.float32))
        coarse = F.interpolate(
            x, size=(sensor_spec.param, sensor_spec.param), mode="bilinear", align_corners=False
        )
        if sensor_spec.noise_std > 0.0:
            noise = rng.normal(0.0, sensor_spec.noise_std, size=coarse.shape).astype(np.float32)
            coarse = coarse + torch.from_numpy(noise)
        coarse_np = coarse.numpy()
        s_k_sensor = compute_step_scale(coarse_np)
        recon = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False).numpy()
        return recon.astype(np.float32), s_k_sensor

    if sensor_spec.kind in ("boundary", "scattered"):
        if sensor_spec.kind == "boundary":
            coords = make_boundary_coords(sensor_spec.param, h, w)
        else:
            coords = make_scattered_coords(sensor_spec.param, h, w, seed=seed)
        iy = coords[:, 0].astype(int)
        ix = coords[:, 1].astype(int)

        # Solve thin-plate-spline RBF weights once against the identity basis, then reuse for all T steps.
        pts_norm = np.stack([coords[:, 0] / max(h - 1, 1), coords[:, 1] / max(w - 1, 1)], axis=1)
        gy, gx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
        query = np.stack([gy.ravel(), gx.ravel()], axis=1)
        rbf = RBFInterpolator(
            pts_norm, np.eye(len(coords), dtype=np.float64), kernel="thin_plate_spline", degree=1, smoothing=1e-4
        )
        basis = rbf(query).astype(np.float32)  # (H * W, N_s)

        sampled = vector_field[:, :, iy, ix].copy()  # (T, C, N_s)
        if sensor_spec.noise_std > 0.0:
            sampled = sampled + rng.normal(0.0, sensor_spec.noise_std, size=sampled.shape).astype(np.float32)
        s_k_sensor = np.maximum(np.max(np.linalg.norm(sampled, axis=1), axis=-1), 1e-12).astype(np.float32)
        recon = np.einsum("tcn,mn->tcm", sampled, basis).reshape(t_len, n_comp, h, w).astype(np.float32)
        return recon, s_k_sensor

    raise ValueError(f"Unknown sensor kind '{sensor_spec.kind}'.")


def compute_mask_weights(
    phi_shift: torch.Tensor,
    mask_spec: MaskLossSpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute solid mask w_s and exponential crack-interface weight w_int (paper Eq. 10)."""
    beta = max(mask_spec.beta, 1e-6)
    band = max(mask_spec.b, 1e-6)
    w_s = torch.sigmoid((mask_spec.tau - phi_shift) / beta)
    w_int = torch.exp(-torch.abs(phi_shift - mask_spec.tau) / band)
    return w_s, w_int


def masked_vector_loss(
    pred_u: torch.Tensor,
    true_u: torch.Tensor,
    phi_shift: torch.Tensor,
    mask_spec: MaskLossSpec,
) -> torch.Tensor:
    """Compute solid- and interface-weighted normalized displacement MSE (paper Eq. 11)."""
    w_s, w_int = compute_mask_weights(phi_shift, mask_spec)
    weight = w_s + mask_spec.gamma_int * w_int
    if pred_u.ndim == weight.ndim + 1:
        weight = weight.unsqueeze(1).expand_as(pred_u)
    numerator = torch.sum(weight * (pred_u - true_u) ** 2)
    denominator = torch.clamp(torch.sum(weight), min=mask_spec.eps)
    return numerator / denominator


def build_window_tensors(
    phi_shift: np.ndarray,
    sparse_mag: np.ndarray,
    u_norm_hist: np.ndarray,
    sparse_u_norm: np.ndarray,
    step_idx: int,
    *,
    seq_len: int,
    control_mode: Optional[str] = None,
    disp_midpoint: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack one (seq_len + 1)-frame conditioning window with withheld current-step scalar channel."""
    n_comp = u_norm_hist.shape[1]
    h, w = phi_shift.shape[-2], phi_shift.shape[-1]
    x_phi = np.zeros((seq_len + 1, 2, h, w), dtype=np.float32)
    x_disp = np.zeros((seq_len + 1, n_comp + 1, h, w), dtype=np.float32)

    prev = slice(step_idx - seq_len, step_idx)
    x_phi[:seq_len, 0] = sparse_mag[prev]
    x_phi[:seq_len, 1] = phi_shift[prev]
    x_disp[:seq_len, :n_comp] = u_norm_hist[prev]
    x_disp[:seq_len, n_comp] = phi_shift[prev]

    if control_mode == "zero_curr":
        x_phi[seq_len, 0] = 0.0
        x_disp[seq_len, :n_comp] = disp_midpoint
    elif control_mode == "persistence":
        x_phi[seq_len, 0] = sparse_mag[step_idx - 1]
        x_disp[seq_len, :n_comp] = sparse_u_norm[step_idx - 1]
    else:
        x_phi[seq_len, 0] = sparse_mag[step_idx]
        x_disp[seq_len, :n_comp] = sparse_u_norm[step_idx]
    # Current-step scalar slot stays zero (withheld target channel).
    return x_phi, x_disp

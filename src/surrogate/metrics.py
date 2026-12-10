"""Single-source quantitative evaluation metrics shared across evaluation and plotting."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the coefficient of determination R^2 over flattened arrays."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-15)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute root-mean-square error over flattened arrays."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_band_metrics(
    phi_true: np.ndarray,
    phi_pred: np.ndarray,
    thr: float = 0.5,
) -> Tuple[float, float, float]:
    """Compute crack-band IoU, Dice score, and active-band RMSE above threshold thr."""
    m_true = np.asarray(phi_true) > thr
    m_pred = np.asarray(phi_pred) > thr
    inter = float(np.sum(m_true & m_pred))
    union = float(np.sum(m_true | m_pred))
    iou = inter / max(union, 1.0)
    dice = (2.0 * inter) / max(float(np.sum(m_true) + np.sum(m_pred)), 1.0)
    band_rmse = compute_rmse(phi_true[m_true], phi_pred[m_true]) if np.any(m_true) else 0.0
    return iou, dice, band_rmse


def compute_integral_damage_ratio(phi: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute integral damage ratio eta(t) = sum(phi) / sum(1 - phi) (paper Eq. 12)."""
    arr = np.clip(np.asarray(phi, dtype=np.float64), 0.0, 1.0)
    spatial_axes = (-2, -1) if arr.ndim >= 2 else None
    damaged = np.sum(arr, axis=spatial_axes)
    intact = np.sum(1.0 - arr, axis=spatial_axes)
    return damaged / np.maximum(intact, eps)


def aggregate_trajectory_metrics(
    per_config: List[Dict[str, object]],
    worst_keys: Sequence[str] = ("r2_phi", "r2_ux"),
) -> Dict[str, object]:
    """Summarize trajectory metrics with mean, spread, quantiles, and worst-case tails."""
    agg: Dict[str, object] = {"n_configs": len(per_config)}
    if per_config:
        for key in per_config[0]:
            if key == "config_id":
                continue
            vals = np.array([float(row[key]) for row in per_config], dtype=np.float64)
            agg[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "median": float(np.median(vals)),
                "q25": float(np.percentile(vals, 25)),
                "q75": float(np.percentile(vals, 75)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        for wkey in worst_keys:
            if wkey in per_config[0]:
                agg[f"worst_{wkey}"] = sorted(per_config, key=lambda row: float(row[wkey]))[:3]
    agg["per_config"] = per_config
    return agg

"""Reusable surrogate modeling, sensor operators, metrics, and evaluation library for PhFF-ML."""

from .evaluator import (
    SparseSensorDataset,
    eval_physical_scale_transfer,
    eval_sequential_rollout_suite,
    eval_single_step_suite,
    load_surrogate_model,
)
from .metrics import (
    aggregate_trajectory_metrics,
    compute_band_metrics,
    compute_integral_damage_ratio,
    compute_r2,
    compute_rmse,
)
from .operators import (
    apply_sensor_operator,
    build_window_tensors,
    compute_mask_weights,
    compute_step_scale,
    denormalize_vector_field,
    make_boundary_coords,
    make_scattered_coords,
    masked_vector_loss,
    normalize_vector_field,
)
from .schema import (
    FieldSpec,
    MaskLossSpec,
    PathManifest,
    SensorSpec,
    StateSpec,
    default_fracture_state_spec,
)

__all__ = [
    "FieldSpec",
    "MaskLossSpec",
    "PathManifest",
    "SensorSpec",
    "SparseSensorDataset",
    "StateSpec",
    "aggregate_trajectory_metrics",
    "apply_sensor_operator",
    "build_window_tensors",
    "compute_band_metrics",
    "compute_integral_damage_ratio",
    "compute_mask_weights",
    "compute_r2",
    "compute_rmse",
    "compute_step_scale",
    "default_fracture_state_spec",
    "denormalize_vector_field",
    "eval_physical_scale_transfer",
    "eval_sequential_rollout_suite",
    "eval_single_step_suite",
    "load_surrogate_model",
    "make_boundary_coords",
    "make_scattered_coords",
    "masked_vector_loss",
    "normalize_vector_field",
]

"""Declarative field schemas, sensor specs, loss parameters, and path manifests."""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class FieldSpec:
    """Metadata describing one physical field stored in simulation archives."""

    name: str
    npz_key: str
    component_index: Optional[int] = None
    unit_scale: float = 1.0
    unit_label: str = ""
    norm_mode: str = "shift"  # "shift" or "step_scale"
    shift: float = 1.0
    half_range: float = 0.5
    clip_bounds: Optional[Tuple[float, float]] = None
    cmap: str = "Greys"
    symmetric: bool = False


@dataclass(frozen=True)
class StateSpec:
    """Ordered collection of coupled scalar and vector fields for surrogate workflows."""

    fields: Tuple[FieldSpec, ...]
    scalar_field_name: str = "phi"
    vector_field_names: Tuple[str, ...] = ("ux", "uy")
    mag_input_scale: float = 50.0
    seq_len: int = 10
    canonical_grid: int = 256
    top_bc_rate_mm: float = 5.0

    def field(self, name: str) -> FieldSpec:
        for spec in self.fields:
            if spec.name == name:
                return spec
        raise KeyError(f"Unknown field '{name}' in StateSpec.")

    def scalar_spec(self) -> FieldSpec:
        return self.field(self.scalar_field_name)

    def vector_specs(self) -> Tuple[FieldSpec, ...]:
        return tuple(self.field(name) for name in self.vector_field_names)

    def load_trajectory(self, npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load and sanitize (scalar_field, vector_field) from a trajectory .npz file."""
        scalar_spec = self.scalar_spec()
        vec_specs = self.vector_specs()
        with np.load(npz_path) as archive:
            scalar = np.asarray(archive[scalar_spec.npz_key], dtype=np.float32)
            if scalar_spec.component_index is not None:
                scalar = scalar[:, scalar_spec.component_index]
            scalar = np.nan_to_num(scalar, nan=0.0, posinf=0.0, neginf=0.0)
            if scalar_spec.clip_bounds is not None:
                scalar = np.clip(scalar, scalar_spec.clip_bounds[0], scalar_spec.clip_bounds[1])

            vec_components = []
            for vspec in vec_specs:
                arr = np.asarray(archive[vspec.npz_key], dtype=np.float32)
                if vspec.component_index is not None:
                    arr = arr[:, vspec.component_index]
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                if vspec.clip_bounds is not None:
                    arr = np.clip(arr, vspec.clip_bounds[0], vspec.clip_bounds[1])
                vec_components.append(arr)
            vector = np.stack(vec_components, axis=1)

        t_len = min(scalar.shape[0], vector.shape[0])
        return scalar[:t_len], vector[:t_len]


@dataclass(frozen=True)
class MaskLossSpec:
    """Parameters for the solid and crack-interface masks (paper Eqs. 10 and 11)."""

    tau: float = 1.5
    beta: float = 0.05
    b: float = 0.05
    gamma_int: float = 3.0
    eps: float = 1e-12

    @classmethod
    def from_train_config(cls, cfg: Dict[str, object]) -> "MaskLossSpec":
        """Build mask loss specification from a saved training config dictionary."""
        return cls(
            tau=float(cfg.get("mask_threshold", 1.5)),
            beta=float(cfg.get("mask_softness", 0.05)),
            b=float(cfg.get("interface_band", 0.05)),
            gamma_int=float(cfg.get("interface_weight", 3.0)),
        )


@dataclass(frozen=True)
class SensorSpec:
    """Declarative sensor sampling, reconstruction, noise, and scaling specification."""

    kind: str = "grid"  # "grid", "boundary", or "scattered"
    param: int = 32  # grid side length for "grid", total N_s for "boundary"/"scattered"
    noise_std: float = 0.0  # Gaussian noise std sigma_n in native data units
    use_sensor_scale: bool = False  # estimate step scale s_k from sensors only
    control_mode: Optional[str] = None  # None, "zero_curr", or "persistence"
    seed: int = 123

    @property
    def n_sensors(self) -> int:
        return int(self.param * self.param) if self.kind == "grid" else int(self.param)


@dataclass(frozen=True)
class PathManifest:
    """External data, checkpoint, benchmark, and output paths loaded from JSON or env vars."""

    slit_demo_dir: str = "examples/demo_slit_crack"
    random_cracks_dir: str = "examples/ResultsDir_random_cracks"
    dense_512_dir: str = "examples/ResultsDir_random_cracks_512_dense10_24cracks"
    ml_root: str = "machine_learning/ml"
    results_dir: str = "machine_learning/results_convgru"
    benchmark_root: str = "benchmark/results"
    sensitivity_dir: str = "outputs/sensitivity"
    optimizer_root: str = "benchmark/results/training_dynamics/optimizers"
    out_dir: str = "outputs/figures"

    @classmethod
    def from_json(cls, path: str | Path) -> "PathManifest":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: str(v) for k, v in raw.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_env(cls) -> "PathManifest":
        return cls(
            slit_demo_dir=os.environ.get("PHFF_SLIT_DEMO_DIR", cls.slit_demo_dir),
            random_cracks_dir=os.environ.get("PHFF_DATA_ROOT", cls.random_cracks_dir),
            dense_512_dir=os.environ.get("PHFF_DENSE_512_DIR", cls.dense_512_dir),
            ml_root=os.environ.get("PHFF_ML_ROOT", cls.ml_root),
            results_dir=os.environ.get("PHFF_RESULTS_DIR", cls.results_dir),
            benchmark_root=os.environ.get("PHFF_BENCHMARK_ROOT", cls.benchmark_root),
            sensitivity_dir=os.environ.get("PHFF_SENSITIVITY_DIR", cls.sensitivity_dir),
            optimizer_root=os.environ.get("PHFF_OPT_ROOT", cls.optimizer_root),
            out_dir=os.environ.get("PHFF_OUT_DIR", cls.out_dir),
        )

    def resolve(self, field_name: str, cli_override: Optional[str] = None) -> Path:
        value = cli_override if cli_override else getattr(self, field_name)
        if not value:
            raise ValueError(
                f"Missing required path '{field_name}'. Provide it via --config JSON, CLI flag, or environment variable."
            )
        return Path(value)


def default_fracture_state_spec() -> StateSpec:
    """Return the standard 2D phase-field fracture state schema (phi, u_x, u_y)."""
    return StateSpec(
        fields=(
            FieldSpec(
                name="phi",
                npz_key="phase_field",
                component_index=None,
                unit_scale=1.0,
                unit_label="",
                norm_mode="shift",
                shift=1.0,
                clip_bounds=(0.0, 1.0),
                cmap="Greys",
                symmetric=False,
            ),
            FieldSpec(
                name="ux",
                npz_key="displacement",
                component_index=0,
                unit_scale=1000.0,
                unit_label="mm",
                norm_mode="step_scale",
                shift=1.5,
                half_range=0.5,
                clip_bounds=None,
                cmap="RdBu_r",
                symmetric=True,
            ),
            FieldSpec(
                name="uy",
                npz_key="displacement",
                component_index=1,
                unit_scale=1000.0,
                unit_label="mm",
                norm_mode="step_scale",
                shift=1.5,
                half_range=0.5,
                clip_bounds=None,
                cmap="Purples",
                symmetric=False,
            ),
        ),
        scalar_field_name="phi",
        vector_field_names=("ux", "uy"),
        mag_input_scale=50.0,
        seq_len=10,
        canonical_grid=256,
        top_bc_rate_mm=5.0,
    )

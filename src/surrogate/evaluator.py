"""Model loader, sparse training dataset, and evaluation suites for PhFF-ML surrogates."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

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
    compute_step_scale,
    denormalize_vector_field,
    normalize_vector_field,
)
from .schema import SensorSpec, StateSpec, default_fracture_state_spec

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_kwargs):
        return iterable


def _resize_fields(
    phi: np.ndarray,
    disp: np.ndarray,
    target_size: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    if target_size is None or phi.shape[-1] == target_size:
        return phi, disp
    phi_t = F.interpolate(
        torch.from_numpy(phi)[:, None], size=(target_size, target_size), mode="bilinear", align_corners=False
    )[:, 0].numpy()
    disp_t = F.interpolate(
        torch.from_numpy(disp), size=(target_size, target_size), mode="bilinear", align_corners=False
    ).numpy()
    return phi_t, disp_t


def _prepare_normalized_inputs(
    phi_raw: np.ndarray,
    disp_raw: np.ndarray,
    u_mag_scale: float,
    state_spec: StateSpec,
    sensor_spec: SensorSpec,
    seed_offset: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize scalar/vector trajectory fields and build sparse conditioning arrays."""
    scalar_spec = state_spec.scalar_spec()
    vec_spec = state_spec.vector_specs()[0]

    phi_shift = (phi_raw + scalar_spec.shift).astype(np.float32)
    s_k_oracle = compute_step_scale(disp_raw)
    sparse_disp, s_k_sensor = apply_sensor_operator(disp_raw, sensor_spec, seed_offset=seed_offset)
    s_k = s_k_sensor if sensor_spec.use_sensor_scale else s_k_oracle

    sparse_mag = (
        (np.linalg.norm(sparse_disp, axis=1) / u_mag_scale) * state_spec.mag_input_scale
    ).astype(np.float32)
    u_norm = normalize_vector_field(disp_raw, s_k, midpoint=vec_spec.shift, half_range=vec_spec.half_range)
    sparse_u_norm = normalize_vector_field(
        sparse_disp, s_k, midpoint=vec_spec.shift, half_range=vec_spec.half_range
    )
    return phi_shift, sparse_mag, u_norm, sparse_u_norm, s_k


def load_surrogate_model(
    ml_root: str | Path,
    *,
    results_dir: Optional[str | Path] = None,
    checkpoint_name: str = "best_convgru.pth",
    grid_size: int = 256,
    device: str | torch.device = "cpu",
) -> Tuple[torch.nn.Module, Dict[str, object], float]:
    """Load trained CNN2D-ConvGRU checkpoint and strictly read u_mag_scale from saved metadata."""
    ml_path = Path(ml_root).resolve()
    if str(ml_path) not in sys.path:
        sys.path.insert(0, str(ml_path))
    sibling_src = ml_path.parent.parent / "src"
    if sibling_src.is_dir():
        import src as _src_pkg
        if str(sibling_src) not in _src_pkg.__path__:
            _src_pkg.__path__.append(str(sibling_src))
    from train_convgru import PhiConvGRUDispModel

    res_path = Path(results_dir).resolve() if results_dir is not None else ml_path.parent / "results_convgru"
    cfg_path = res_path / "train_config.json"
    ckpt_path = res_path / "models" / checkpoint_name
    if not cfg_path.exists():
        raise FileNotFoundError(f"Training config not found: {cfg_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    torch_device = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    u_mag_scale_raw = ckpt.get("u_mag_scale") if isinstance(ckpt, dict) else None
    if u_mag_scale_raw is None:
        u_mag_scale_raw = cfg.get("u_mag_scale")
    if u_mag_scale_raw is None:
        norm_path = res_path / "norm_cache.json"
        if norm_path.exists():
            u_mag_scale_raw = json.loads(norm_path.read_text(encoding="utf-8")).get("u_mag_scale")
    if u_mag_scale_raw is None:
        raise KeyError(
            f"Missing 'u_mag_scale' in both {ckpt_path} and {cfg_path}; refusing to use a silent fallback."
        )
    u_mag_scale = float(u_mag_scale_raw)

    model = PhiConvGRUDispModel(
        image_size=int(grid_size),
        C_hid=int(cfg.get("hidden_channels", 32)),
        phi_in_channels=int(cfg.get("phi_in_channels", 2)),
        disp_in_channels=int(cfg.get("disp_in_channels", 3)),
        mask_threshold=float(cfg.get("mask_threshold", 1.5)),
        mask_type=str(cfg.get("mask_type", "sigmoid")),
        mask_softness=float(cfg.get("mask_softness", 0.05)),
        interface_band=float(cfg.get("interface_band", 0.05)),
        use_fno_refiner=bool(cfg.get("use_fno_refiner", False)),
        fno_width=int(cfg.get("fno_width", 48)),
        fno_modes_x=int(cfg.get("fno_modes_x", 16)),
        fno_modes_y=int(cfg.get("fno_modes_y", 16)),
        fno_refiner_scale=float(cfg.get("fno_refiner_scale", 0.1)),
        seq2one_backbone=str(cfg.get("seq2one_backbone", "cnn2d_convgru")),
    ).to(torch_device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, cfg, u_mag_scale


class SparseSensorDataset(Dataset):
    """In-memory sparse-sensor dataset driven by StateSpec and SensorSpec."""

    def __init__(
        self,
        data_root: str | Path,
        config_ids: Sequence[int],
        u_mag_scale: float,
        sensor_spec: SensorSpec,
        *,
        state_spec: Optional[StateSpec] = None,
        stride: int = 4,
        show_progress: bool = False,
    ) -> None:
        self.state_spec = state_spec or default_fracture_state_spec()
        self.sensor_spec = sensor_spec
        self.seq_len = self.state_spec.seq_len
        self.disp_midpoint = self.state_spec.vector_specs()[0].shift
        self.trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.samples: List[Tuple[int, int]] = []

        iterator = tqdm(config_ids, desc="Loading sparse trajectories", disable=not show_progress)
        for cid in iterator:
            npz_path = Path(data_root) / f"config_{cid:03d}" / "step_data.npz"
            if not npz_path.exists():
                continue
            phi_raw, disp_raw = self.state_spec.load_trajectory(npz_path)
            phi_shift, sparse_mag, u_norm, sparse_u_norm, _ = _prepare_normalized_inputs(
                phi_raw, disp_raw, u_mag_scale, self.state_spec, sensor_spec, seed_offset=cid
            )
            traj_idx = len(self.trajectories)
            self.trajectories.append((phi_shift, sparse_mag, u_norm, sparse_u_norm))
            for k in range(self.seq_len, phi_raw.shape[0], stride):
                self.samples.append((traj_idx, k))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int):
        traj_idx, k = self.samples[item]
        phi_shift, sparse_mag, u_norm, sparse_u_norm = self.trajectories[traj_idx]
        x_phi, x_disp = build_window_tensors(
            phi_shift,
            sparse_mag,
            u_norm,
            sparse_u_norm,
            k,
            seq_len=self.seq_len,
            control_mode=self.sensor_spec.control_mode,
            disp_midpoint=self.disp_midpoint,
        )
        target_channels = [phi_shift[k]] + [u_norm[k, c] for c in range(u_norm.shape[1])]
        y = np.stack(target_channels, axis=0).astype(np.float32)
        return torch.from_numpy(x_phi), torch.from_numpy(x_disp), torch.from_numpy(y)


@torch.no_grad()
def eval_single_step_suite(
    model: torch.nn.Module,
    data_root: str | Path,
    config_ids: Sequence[int],
    device: torch.device,
    u_mag_scale: float,
    *,
    sensor_spec: Optional[SensorSpec] = None,
    state_spec: Optional[StateSpec] = None,
    seq_len: Optional[int] = None,
    target_size: Optional[int] = None,
    max_steps_per_cfg: int = 24,
    show_progress: bool = False,
) -> Dict[str, object]:
    """Run teacher-forced single-step evaluation across trajectories under sensor_spec."""
    spec = state_spec or default_fracture_state_spec()
    sensor_cfg = sensor_spec or SensorSpec()
    history_len = seq_len if seq_len is not None else spec.seq_len
    scalar_spec = spec.scalar_spec()
    vec_specs = spec.vector_specs()
    disp_mid = vec_specs[0].shift
    disp_half = vec_specs[0].half_range

    per_cfg: List[Dict[str, object]] = []
    iterator = tqdm(config_ids, desc=f"Single-step ({sensor_cfg.kind}:{sensor_cfg.param})", disable=not show_progress)
    for cid in iterator:
        npz_path = Path(data_root) / f"config_{cid:03d}" / "step_data.npz"
        if not npz_path.exists():
            continue
        phi_raw, disp_raw = spec.load_trajectory(npz_path)
        phi_raw, disp_raw = _resize_fields(phi_raw, disp_raw, target_size)
        t_len, h = phi_raw.shape[0], phi_raw.shape[-2]

        phi_shift, sparse_mag, u_norm, sparse_u_norm, s_k = _prepare_normalized_inputs(
            phi_raw, disp_raw, u_mag_scale, spec, sensor_cfg, seed_offset=cid
        )
        start_k = max(spec.seq_len, history_len)
        step_indices = list(range(start_k, t_len))
        if max_steps_per_cfg > 0 and len(step_indices) > max_steps_per_cfg:
            sel = np.linspace(0, len(step_indices) - 1, max_steps_per_cfg).round().astype(int)
            step_indices = [step_indices[i] for i in sel]

        phi_true_list, phi_pred_list = [], []
        vec_true_lists = {v.name: [] for v in vec_specs}
        vec_pred_lists = {v.name: [] for v in vec_specs}
        batch_size = 1 if (target_size or h) >= 512 else 4

        for b0 in range(0, len(step_indices), batch_size):
            ks = step_indices[b0 : b0 + batch_size]
            packed = [
                build_window_tensors(
                    phi_shift,
                    sparse_mag,
                    u_norm,
                    sparse_u_norm,
                    k,
                    seq_len=history_len,
                    control_mode=sensor_cfg.control_mode,
                    disp_midpoint=disp_mid,
                )
                for k in ks
            ]
            x_phi_b = np.stack([p[0] for p in packed], axis=0)
            x_disp_b = np.stack([p[1] for p in packed], axis=0)
            out, _ = model(torch.from_numpy(x_phi_b).to(device), torch.from_numpy(x_disp_b).to(device))
            out_np = out.cpu().numpy()

            for bi, k in enumerate(ks):
                phi_pred_step = out_np[bi, 0] - scalar_spec.shift
                if scalar_spec.clip_bounds is not None:
                    phi_pred_step = np.clip(phi_pred_step, scalar_spec.clip_bounds[0], scalar_spec.clip_bounds[1])
                phi_true_list.append(phi_raw[k])
                phi_pred_list.append(phi_pred_step)
                for c_idx, vspec in enumerate(vec_specs):
                    u_pred_phys = (
                        denormalize_vector_field(
                            out_np[bi, 1 + c_idx], s_k[k], midpoint=disp_mid, half_range=disp_half
                        )
                        * vspec.unit_scale
                    )
                    vec_true_lists[vspec.name].append(disp_raw[k, c_idx] * vspec.unit_scale)
                    vec_pred_lists[vspec.name].append(u_pred_phys)

        phi_true = np.stack(phi_true_list)
        phi_pred = np.stack(phi_pred_list)
        iou_05, dice_05, band_rmse_05 = compute_band_metrics(phi_true, phi_pred, thr=0.5)
        iou_01, dice_01, band_rmse_01 = compute_band_metrics(phi_true, phi_pred, thr=0.1)
        row: Dict[str, object] = {
            "config_id": cid,
            "r2_phi": compute_r2(phi_true, phi_pred),
            "rmse_phi": compute_rmse(phi_true, phi_pred),
            "iou_0p5": iou_05,
            "dice_0p5": dice_05,
            "band_rmse_phi_0p5": band_rmse_05,
            "iou_0p1": iou_01,
            "dice_0p1": dice_01,
            "band_rmse_phi_0p1": band_rmse_01,
        }
        for vspec in vec_specs:
            vec_true = np.stack(vec_true_lists[vspec.name])
            vec_pred = np.stack(vec_pred_lists[vspec.name])
            unit_suffix = f"_{vspec.unit_label}" if vspec.unit_label else ""
            row[f"r2_{vspec.name}"] = compute_r2(vec_true, vec_pred)
            row[f"rmse_{vspec.name}{unit_suffix}"] = compute_rmse(vec_true, vec_pred)
        per_cfg.append(row)

    return aggregate_trajectory_metrics(per_cfg)


@torch.no_grad()
def eval_sequential_rollout_suite(
    model: torch.nn.Module,
    data_root: str | Path,
    config_ids: Sequence[int],
    device: torch.device,
    u_mag_scale: float,
    *,
    sensor_spec: Optional[SensorSpec] = None,
    state_spec: Optional[StateSpec] = None,
    show_progress: bool = False,
) -> Dict[str, object]:
    """Run closed-loop sequential deployment feeding predicted states back into history."""
    spec = state_spec or default_fracture_state_spec()
    s_spec = sensor_spec or SensorSpec()
    seq_len = spec.seq_len
    scalar_spec = spec.scalar_spec()
    vec_specs = spec.vector_specs()
    disp_mid = vec_specs[0].shift
    disp_half = vec_specs[0].half_range
    n_comp = len(vec_specs)

    per_cfg: List[Dict[str, object]] = []
    iterator = tqdm(config_ids, desc=f"Rollout ({s_spec.kind}:{s_spec.param})", disable=not show_progress)
    for cid in iterator:
        npz_path = Path(data_root) / f"config_{cid:03d}" / "step_data.npz"
        if not npz_path.exists():
            continue
        phi_raw, disp_raw = spec.load_trajectory(npz_path)
        t_len, h, w = phi_raw.shape
        phi_shift, sparse_mag, u_norm_gt, sparse_u_norm, s_k = _prepare_normalized_inputs(
            phi_raw, disp_raw, u_mag_scale, spec, s_spec, seed_offset=cid
        )

        # Seed initial seq_len frames from ground truth, then roll out closed-loop.
        phi_buf = np.zeros((t_len, h, w), dtype=np.float32)
        u_norm_buf = np.zeros((t_len, n_comp, h, w), dtype=np.float32)
        phi_buf[:seq_len] = phi_shift[:seq_len]
        u_norm_buf[:seq_len] = u_norm_gt[:seq_len]

        pred_phi = np.zeros((t_len - seq_len, h, w), dtype=np.float32)
        pred_vec_phys = np.zeros((t_len - seq_len, n_comp, h, w), dtype=np.float32)

        for k in range(seq_len, t_len):
            x_phi, x_disp = build_window_tensors(
                phi_buf,
                sparse_mag,
                u_norm_buf,
                sparse_u_norm,
                k,
                seq_len=seq_len,
                control_mode=s_spec.control_mode,
                disp_midpoint=disp_mid,
            )
            out, _ = model(
                torch.from_numpy(x_phi[None]).to(device), torch.from_numpy(x_disp[None]).to(device)
            )
            out_np = out[0].cpu().numpy()
            phi_buf[k] = np.clip(out_np[0], scalar_spec.shift, scalar_spec.shift + 1.0)
            u_norm_buf[k] = np.clip(out_np[1 : 1 + n_comp], disp_mid - disp_half, disp_mid + disp_half)

            idx = k - seq_len
            pred_phi[idx] = phi_buf[k] - scalar_spec.shift
            for c_idx, vspec in enumerate(vec_specs):
                pred_vec_phys[idx, c_idx] = (
                    denormalize_vector_field(
                        u_norm_buf[k, c_idx], s_k[k], midpoint=disp_mid, half_range=disp_half
                    )
                    * vspec.unit_scale
                )

        gt_phi = phi_raw[seq_len:]
        # Integral damage ratio eta(t) = sum(phi) / sum(1 - phi) matching paper Eq. (12).
        eta_true_pct = compute_integral_damage_ratio(gt_phi) * 100.0
        eta_pred_pct = compute_integral_damage_ratio(pred_phi) * 100.0
        iou_05, dice_05, band_rmse_05 = compute_band_metrics(gt_phi, pred_phi, thr=0.5)
        iou_01, dice_01, band_rmse_01 = compute_band_metrics(gt_phi, pred_phi, thr=0.1)

        row: Dict[str, object] = {
            "config_id": cid,
            "r2_phi": compute_r2(gt_phi, pred_phi),
            "rmse_phi": compute_rmse(gt_phi, pred_phi),
            "iou_0p5": iou_05,
            "dice_0p5": dice_05,
            "band_rmse_phi_0p5": band_rmse_05,
            "iou_0p1": iou_01,
            "dice_0p1": dice_01,
            "eta_mae_pct": float(np.mean(np.abs(eta_pred_pct - eta_true_pct))),
            "eta_bias_pct": float(np.mean(eta_pred_pct - eta_true_pct)),
        }
        for c_idx, vspec in enumerate(vec_specs):
            vec_true = disp_raw[seq_len:, c_idx] * vspec.unit_scale
            vec_pred = pred_vec_phys[:, c_idx]
            unit_suffix = f"_{vspec.unit_label}" if vspec.unit_label else ""
            row[f"r2_{vspec.name}"] = compute_r2(vec_true, vec_pred)
            row[f"rmse_{vspec.name}{unit_suffix}"] = compute_rmse(vec_true, vec_pred)
        per_cfg.append(row)

    return aggregate_trajectory_metrics(per_cfg)


@torch.no_grad()
def eval_physical_scale_transfer(
    model: torch.nn.Module,
    data_root: str | Path,
    config_ids: Sequence[int],
    device: torch.device,
    u_mag_scale: float,
    *,
    target_size: int,
    sensor_n: int,
    state_spec: Optional[StateSpec] = None,
    max_steps_per_cfg: int = 6,
    show_progress: bool = False,
) -> Dict[str, object]:
    """Project target raster N x N onto canonical grid, run surrogate, and lift back to N x N."""
    spec = state_spec or default_fracture_state_spec()
    seq_len = spec.seq_len
    canon = spec.canonical_grid
    scalar_spec = spec.scalar_spec()
    vec_specs = spec.vector_specs()
    disp_mid = vec_specs[0].shift
    disp_half = vec_specs[0].half_range
    sensor_spec = SensorSpec(kind="grid", param=sensor_n)

    per_cfg: List[Dict[str, object]] = []
    iterator = tqdm(config_ids, desc=f"Scale transfer N={target_size}", disable=not show_progress)
    for cid in iterator:
        npz_path = Path(data_root) / f"config_{cid:03d}" / "step_data.npz"
        if not npz_path.exists():
            continue
        phi_raw, disp_raw = spec.load_trajectory(npz_path)
        t_len = phi_raw.shape[0]
        ks = np.linspace(seq_len, t_len - 1, max_steps_per_cfg).round().astype(int)
        needed = sorted({int(t) for k in ks for t in range(int(k) - seq_len, int(k) + 1)})
        idx_map = {t: i for i, t in enumerate(needed)}

        phi_tgt, disp_tgt = _resize_fields(phi_raw[needed], disp_raw[needed], target_size)
        sparse_tgt, _ = apply_sensor_operator(disp_tgt, sensor_spec, seed_offset=cid)

        if target_size != canon:
            phi_c, disp_c = _resize_fields(phi_tgt, disp_tgt, canon)
            sparse_c = F.interpolate(
                torch.from_numpy(sparse_tgt), size=(canon, canon), mode="bilinear", align_corners=False
            ).numpy()
        else:
            phi_c, disp_c, sparse_c = phi_tgt, disp_tgt, sparse_tgt

        s_k = compute_step_scale(disp_c)
        phi_shift = (phi_c + scalar_spec.shift).astype(np.float32)
        sparse_mag = ((np.linalg.norm(sparse_c, axis=1) / u_mag_scale) * spec.mag_input_scale).astype(np.float32)
        u_norm = normalize_vector_field(disp_c, s_k, midpoint=disp_mid, half_range=disp_half)
        sparse_u_norm = normalize_vector_field(sparse_c, s_k, midpoint=disp_mid, half_range=disp_half)

        n_comp = len(vec_specs)
        x_phi_b = np.zeros((len(ks), seq_len + 1, 2, canon, canon), dtype=np.float32)
        x_disp_b = np.zeros((len(ks), seq_len + 1, n_comp + 1, canon, canon), dtype=np.float32)
        k_loc = [idx_map[int(k)] for k in ks]
        for bi, k in enumerate(ks):
            hist_i = [idx_map[t] for t in range(int(k) - seq_len, int(k))]
            ci = idx_map[int(k)]
            x_phi_b[bi, :seq_len, 0] = sparse_mag[hist_i]
            x_phi_b[bi, :seq_len, 1] = phi_shift[hist_i]
            x_phi_b[bi, seq_len, 0] = sparse_mag[ci]
            x_disp_b[bi, :seq_len, :n_comp] = u_norm[hist_i]
            x_disp_b[bi, :seq_len, n_comp] = phi_shift[hist_i]
            x_disp_b[bi, seq_len, :n_comp] = sparse_u_norm[ci]

        out, _ = model(torch.from_numpy(x_phi_b).to(device), torch.from_numpy(x_disp_b).to(device))
        if target_size != canon:
            out = F.interpolate(out, size=(target_size, target_size), mode="bilinear", align_corners=False)
        out_np = out.cpu().numpy()

        phi_pred = np.clip(out_np[:, 0] - scalar_spec.shift, 0.0, 1.0)
        phi_true = phi_tgt[k_loc]
        iou_05, dice_05, band_rmse_05 = compute_band_metrics(phi_true, phi_pred, thr=0.5)
        iou_01, dice_01, band_rmse_01 = compute_band_metrics(phi_true, phi_pred, thr=0.1)
        row: Dict[str, object] = {
            "config_id": cid,
            "r2_phi": compute_r2(phi_true, phi_pred),
            "rmse_phi": compute_rmse(phi_true, phi_pred),
            "iou_0p5": iou_05,
            "dice_0p5": dice_05,
            "band_rmse_phi_0p5": band_rmse_05,
            "iou_0p1": iou_01,
            "dice_0p1": dice_01,
            "band_rmse_phi_0p1": band_rmse_01,
        }
        for c_idx, vspec in enumerate(vec_specs):
            vec_true = disp_tgt[k_loc, c_idx] * vspec.unit_scale
            vec_pred = (
                denormalize_vector_field(
                    out_np[:, 1 + c_idx], s_k[k_loc], midpoint=disp_mid, half_range=disp_half
                )
                * vspec.unit_scale
            )
            unit_suffix = f"_{vspec.unit_label}" if vspec.unit_label else ""
            row[f"r2_{vspec.name}"] = compute_r2(vec_true, vec_pred)
            row[f"rmse_{vspec.name}{unit_suffix}"] = compute_rmse(vec_true, vec_pred)
        per_cfg.append(row)

    return aggregate_trajectory_metrics(per_cfg)


def _hard_damage_ratio(phi: np.ndarray, threshold: float = 0.5) -> float:
    """Ratio of damaged (phi >= threshold) to intact (phi < threshold) pixels."""
    arr = np.asarray(phi)
    damaged = int(np.count_nonzero(arr >= threshold))
    intact = int(np.count_nonzero(arr < threshold))
    return float(damaged / max(intact, 1))


@torch.no_grad()
def compute_damage_ratio_series(
    model: torch.nn.Module,
    ml_root: str | Path,
    data_root: str | Path,
    config_ids: Sequence[int],
    u_mag_scale: float,
    *,
    sensor_n: int = 32,
    seq_len: int = 10,
    device: str | torch.device = "cpu",
    threshold: float = 0.5,
    show_progress: bool = False,
) -> List[Dict[str, object]]:
    """Compute teacher-forced one-step hard and integral damage ratios eta(t) across configs."""
    ml_path = Path(ml_root).resolve()
    if str(ml_path) not in sys.path:
        sys.path.insert(0, str(ml_path))
    from dataset_phase_disp import PHASE_SHIFT, PhaseDispDataset

    torch_device = torch.device(device)
    dataset = PhaseDispDataset(
        data_root=str(data_root),
        first_config=min(config_ids),
        last_config=max(config_ids),
        seq_len=seq_len,
        sensor_n=sensor_n,
        cache_size=max(len(config_ids), 8),
        config_ids=list(config_ids),
        u_mag_scale=u_mag_scale,
    )
    lo0, hi0 = PHASE_SHIFT, PHASE_SHIFT + 1.0
    series: List[Dict[str, object]] = []
    for cid in tqdm(config_ids, desc=f"Damage ratio (N_s={sensor_n}^2)", disable=not show_progress):
        cfg_idx = dataset.config_ids.index(int(cid))
        phase, _, _, _, _ = dataset._load_config(dataset.config_dirs[cfg_idx])
        t_len = int(phase.shape[0])
        if t_len <= 0:
            continue

        steps, gt_hard, pred_hard, field_mae, gt_soft, pred_soft = [], [], [], [], [], []
        for k in range(t_len):
            gt_phi = phase[k] - PHASE_SHIFT
            if k < seq_len:
                pred_phi = gt_phi.copy()
            else:
                x_phi, x_disp, _, _ = dataset.build_sample(cfg_idx, k)
                pred, _ = model(
                    x_phi.unsqueeze(0).to(torch_device),
                    x_disp.unsqueeze(0).to(torch_device),
                )
                pred_phi = np.clip(pred[0, 0].cpu().numpy(), lo0, hi0) - PHASE_SHIFT

            steps.append(int(k))
            gt_hard.append(_hard_damage_ratio(gt_phi, threshold=threshold))
            pred_hard.append(_hard_damage_ratio(pred_phi, threshold=threshold))
            field_mae.append(100.0 * float(np.mean(np.abs(pred_phi - gt_phi))))
            gt_soft.append(float(compute_integral_damage_ratio(gt_phi)))
            pred_soft.append(float(compute_integral_damage_ratio(pred_phi)))

        series.append(
            {
                "config_id": int(cid),
                "steps": np.asarray(steps, dtype=np.float32),
                "gt_ratio": np.asarray(gt_hard, dtype=np.float32),
                "pred_ratio": np.asarray(pred_hard, dtype=np.float32),
                "field_mae_pct": np.asarray(field_mae, dtype=np.float32),
                "gt_soft": np.asarray(gt_soft, dtype=np.float32),
                "pred_soft": np.asarray(pred_soft, dtype=np.float32),
            }
        )
    return series


def save_damage_ratio_npz(series: Sequence[Dict[str, object]], npz_path: str | Path) -> Path:
    """Save 6-row damage-ratio series archive [steps, gt_hard, pred_hard, mae%, gt_soft, pred_soft]."""
    out_path = Path(npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for entry in series:
        rows = [
            entry["steps"],
            entry["gt_ratio"],
            entry["pred_ratio"],
            entry["field_mae_pct"],
            entry["gt_soft"],
            entry["pred_soft"],
        ]
        payload[f"config_{int(entry['config_id']):03d}"] = np.asarray(rows, dtype=np.float32)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_damage_ratio_npz(npz_path: str | Path) -> List[Dict[str, object]]:
    """Load 6-row damage-ratio series archive saved by save_damage_ratio_npz."""
    series: List[Dict[str, object]] = []
    with np.load(npz_path) as data:
        for key in sorted(data.files):
            arr = np.asarray(data[key], dtype=np.float32)
            entry: Dict[str, object] = {
                "config_id": int(key.split("_")[1]),
                "steps": arr[0],
                "gt_ratio": arr[1],
                "pred_ratio": arr[2],
            }
            if arr.shape[0] >= 4:
                entry["field_mae_pct"] = arr[3]
            if arr.shape[0] >= 6:
                entry["gt_soft"] = arr[4]
                entry["pred_soft"] = arr[5]
            series.append(entry)
    return series


def summarize_damage_ratio_series(
    series: Sequence[Dict[str, object]],
    *,
    seq_len: int = 10,
) -> Dict[str, object]:
    """Compute unshifted 100*eta bias, MAE, RMSE, and worst-case MAE over predicted steps k >= seq_len."""
    biases, maes, rmses, per_config = [], [], [], []
    for entry in series:
        gt_soft = np.asarray(entry["gt_soft"], dtype=np.float64)[seq_len:]
        pred_soft = np.asarray(entry["pred_soft"], dtype=np.float64)[seq_len:]
        diff = 100.0 * (pred_soft - gt_soft)
        bias = float(np.mean(diff))
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        biases.append(bias)
        maes.append(mae)
        rmses.append(rmse)
        per_config.append(
            {
                "config_id": int(entry["config_id"]),
                "bias_pct": bias,
                "mae_pct": mae,
                "rmse_pct": rmse,
            }
        )
    worst_idx = int(np.argmax(maes)) if maes else 0
    return {
        "n_configs": len(series),
        "mean_bias_pct": float(np.mean(biases)) if biases else 0.0,
        "mean_mae_pct": float(np.mean(maes)) if maes else 0.0,
        "mean_rmse_pct": float(np.mean(rmses)) if rmses else 0.0,
        "worst_mae_pct": float(maes[worst_idx]) if maes else 0.0,
        "worst_config_id": int(per_config[worst_idx]["config_id"]) if per_config else -1,
        "per_config": per_config,
    }

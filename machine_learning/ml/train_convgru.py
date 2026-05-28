"""Phase-field + displacement next-step predictor with three ConvGRU networks.

Inputs at target step k:
  - phi-network input:
      past seq_len steps:  [|u| (sparse), phi']     phi' = phi + 1 in [1, 2]
      current step k:      [|u|_k (sparse), 0]      (phase masked at k)
  - ux/uy-network input:
      past seq_len steps:  [u_x_full_norm, u_y_full_norm, phi']
      current step k:      [u_x_sparse_norm, u_y_sparse_norm, 0]

Targets at step k (high resolution):
  - phi'_k                          in [1, 2]
  - u_x_k normalised by max(|u|_k)  in [1, 2]
  - u_y_k normalised by max(|u|_k)  in [1, 2]

Displacement normalisation (saved to norm_cache.json) is per-step:
  u_k_max       = max_ij sqrt(u_x(i,j,k)^2 + u_y(i,j,k)^2)
  u_x_norm(k)   = clip(u_x(k) / u_k_max, -1, 1) * 0.5 + 1.5
  u_y_norm(k)   = clip(u_y(k) / u_k_max, -1, 1) * 0.5 + 1.5
  u_x (inverse) = ((u_x_norm - 1.5) / 0.5) * u_k_max
  u_y (inverse) = ((u_y_norm - 1.5) / 0.5) * u_k_max
"""
import os, re, sys, json, argparse
from collections import OrderedDict
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.cnn2d_convgru import CNN2D_ConvGRU
try:
    from models.fno2d import FNO2D
except ModuleNotFoundError:
    FNO2D = None

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.data_processing import plotting_params, ensure_plot_style  # noqa: E402

PHASE_SHIFT = 1.0
U_NORM_HALF_RANGE = 0.5
U_NORM_MIDPOINT = 1.5
U_MAG_INPUT_SCALE = 50.0
M_TO_MM = 1e3
PARITY_OVERALL_256_CACHE_NPZ = "parity_overall_256_cache.npz"
PARITY_OVERALL_256_CACHE_META = "parity_overall_256_cache_meta.json"
PARITY_OVERALL_256_CACHE_VERSION = 2


def normalise_disp(u, u_max):
    return np.clip(u / u_max, -1.0, 1.0) * U_NORM_HALF_RANGE + U_NORM_MIDPOINT


class PhiConvGRUDispModel(nn.Module):
    """Three independent ConvGRU predictors for phi', u_x, and u_y."""

    def __init__(self, image_size=None, C_hid=64, phi_in_channels=2, disp_in_channels=3,
                 mask_threshold=1.5, mask_type="hard", mask_softness=0.05, interface_band=0.05,
                 use_disp_residual=False, residual_hidden_channels=32, residual_scale=0.1,
                 use_fno_refiner=False, fno_width=48, fno_modes_x=16, fno_modes_y=16, fno_refiner_scale=0.1):
        super().__init__()
        self.mask_threshold = float(mask_threshold)
        self.mask_type = str(mask_type)
        self.mask_softness = float(mask_softness)
        self.interface_band = float(interface_band)
        self.phi = CNN2D_ConvGRU(
            image_size=image_size, C_hid=C_hid, in_channels=phi_in_channels, out_channels=1
        )
        self.ux = CNN2D_ConvGRU(
            image_size=image_size, C_hid=C_hid, in_channels=disp_in_channels, out_channels=1
        )
        self.uy = CNN2D_ConvGRU(
            image_size=image_size, C_hid=C_hid, in_channels=disp_in_channels, out_channels=1
        )
        self.use_fno_refiner = bool(use_fno_refiner)
        self.fno_refiner_scale = float(fno_refiner_scale)
        if self.use_fno_refiner:
            if FNO2D is None:
                raise ModuleNotFoundError(
                    "models.fno2d is required when use_fno_refiner=True."
                )
            self.fno_refiner = FNO2D(
                in_channels=3, out_channels=2, width=int(fno_width),
                modes_x=int(fno_modes_x), modes_y=int(fno_modes_y))

    def _solid_mask(self, phi_pred):
        if self.mask_type == "hard":
            return (phi_pred < self.mask_threshold).to(phi_pred.dtype)
        if self.mask_type == "sigmoid":
            scale = max(self.mask_softness, 1e-6)
            return torch.sigmoid((self.mask_threshold - phi_pred) / scale)
        if self.mask_type == "bandlinear":
            band = max(self.interface_band, 1e-6)
            return torch.clamp((self.mask_threshold + band - phi_pred) / (2.0 * band), 0.0, 1.0)
        raise ValueError(f"Unknown mask_type '{self.mask_type}'.")

    def _apply_fracture_enforcement(self, disp_pred, phi_pred):
        solid_mask = self._solid_mask(phi_pred).to(disp_pred.dtype)
        disp_pred = disp_pred * solid_mask + U_NORM_MIDPOINT * (1.0 - solid_mask)
        return disp_pred, solid_mask

    def _predict_disp(self, x_disp_seq, phi_pred=None, ux_hidden=None, uy_hidden=None):
        ux_pred, ux_hidden = self.ux(x_disp_seq, hidden=ux_hidden)
        uy_pred, uy_hidden = self.uy(x_disp_seq, hidden=uy_hidden)
        disp = torch.cat([ux_pred, uy_pred], dim=1)
        if self.use_fno_refiner:
            if phi_pred is None:
                raise ValueError("phi_pred is required when use_fno_refiner=True.")
            fno_in = torch.cat([disp, phi_pred], dim=1)
            disp = disp + self.fno_refiner_scale * self.fno_refiner(fno_in)
        return disp, ux_hidden, uy_hidden

    def forward(self, x_phi_seq, x_disp_seq, phi_hidden=None, ux_hidden=None, uy_hidden=None):
        out_phi, phi_hidden = self.phi(x_phi_seq, hidden=phi_hidden)
        out_disp, ux_hidden, uy_hidden = self._predict_disp(
            x_disp_seq, phi_pred=out_phi, ux_hidden=ux_hidden, uy_hidden=uy_hidden
        )
        out_disp, _ = self._apply_fracture_enforcement(out_disp, out_phi)
        return torch.cat([out_phi, out_disp], dim=1), (phi_hidden, ux_hidden, uy_hidden)


class PhaseDispDataset(Dataset):
    """Dataset for joint phi + displacement next-step prediction.

    x_phi  : (seq_len + 1, 2, H, W)  channel 0 sparse |u|, channel 1 shifted phi'
                                       (the last/current step has channel 1 zeroed).
    x_disp : (seq_len + 1, 3, H, W)  channels [u_x_norm, u_y_norm, shifted phi']
                                       where current-step phi channel is zeroed and
                                       u channels use sparse sensor-blurred displacement.
    y : (3, H, W)               y[0] = phi'_k, y[1] = u_x_k_norm, y[2] = u_y_k_norm.
    """

    def __init__(self, data_root, first_config=1, last_config=50, seq_len=10,
                 sensor_n=32, cache_size=64, u_mag_scale=None, config_ids=None):
        self.data_root, self.first_config, self.last_config = data_root, first_config, last_config
        self.seq_len, self.sensor_n = seq_len, sensor_n
        self.cache_size = max(1, cache_size)
        self.cache = OrderedDict()
        self.requested_config_ids = None if config_ids is None else [int(c) for c in config_ids]
        self.config_dirs = self._collect_dirs(
            data_root, first_config, last_config, config_ids=self.requested_config_ids
        )
        self.config_ids = [self._config_id(p) for p in self.config_dirs]
        if u_mag_scale is not None:
            self.u_mag_scale = float(u_mag_scale)
        else:
            self.u_mag_scale = self._compute_u_mag_scale()
        self.samples, self.H, self.W = [], None, None
        for cfg_idx, cfg_dir in enumerate(tqdm(self.config_dirs, desc="Indexing configs")):
            phase, _, _, _, _ = self._load_config(cfg_dir)
            if self.H is None:
                self.H, self.W = int(phase.shape[-2]), int(phase.shape[-1])
            for k in range(seq_len, phase.shape[0]):
                self.samples.append((cfg_idx, k))
        if not self.samples:
            raise ValueError("No samples created; check sequence length and completed simulations.")
        if self.requested_config_ids is None:
            print(f"Configs: {len(self.config_dirs)} in IDs {first_config}..{last_config}, "
                  f"samples: {len(self.samples)} (seq_len={seq_len}, sensor_n={sensor_n})")
        else:
            ids_str = ",".join(f"{cid:03d}" for cid in self.config_ids)
            print(f"Configs: {len(self.config_dirs)} in explicit IDs [{ids_str}], "
                  f"samples: {len(self.samples)} (seq_len={seq_len}, sensor_n={sensor_n})")
        print(f"u_mag_scale: {self.u_mag_scale:.6e}")

    @staticmethod
    def _config_id(path):
        m = re.search(r"config_(\d+)$", os.path.basename(path))
        return int(m.group(1)) if m else None

    @classmethod
    def _collect_dirs(cls, data_root, first, last, config_ids=None):
        id_filter = None
        if config_ids is not None:
            id_filter = {int(c) for c in config_ids}
            if not id_filter:
                raise ValueError("config_ids was provided but empty.")
        dirs = []
        for name in sorted(os.listdir(data_root)):
            path = os.path.join(data_root, name)
            cid = cls._config_id(path)
            if cid is None or not os.path.isdir(path):
                continue
            if id_filter is None:
                if cid < first or cid > last:
                    continue
            elif cid not in id_filter:
                continue
            if (os.path.isfile(os.path.join(path, "phase_evolution.npz"))
                    and os.path.isfile(os.path.join(path, "step_data.npz"))):
                dirs.append(path)
        if not dirs:
            if id_filter is None:
                raise ValueError(f"No completed configs in {data_root} for IDs {first}..{last}")
            raise ValueError(
                f"No completed configs in {data_root} matching explicit IDs: {sorted(id_filter)}"
            )
        if id_filter is not None:
            found_ids = {cls._config_id(p) for p in dirs}
            missing = sorted(id_filter - found_ids)
            if missing:
                missing_str = ",".join(f"{cid:03d}" for cid in missing)
                raise ValueError(f"Requested config IDs not found/completed: [{missing_str}]")
        return dirs

    @staticmethod
    def _blur_displacement(displacement, sensor_n):
        x = torch.from_numpy(displacement.astype(np.float32))
        small = F.interpolate(x, size=(sensor_n, sensor_n), mode="bilinear", align_corners=False)
        blurred = F.interpolate(small, size=displacement.shape[-2:], mode="bilinear", align_corners=False)
        return blurred.numpy().astype(np.float32)

    def _compute_u_mag_scale(self):
        u_mag_scale = 0.0
        for cfg_dir in tqdm(self.config_dirs, desc="Computing global |u| scale"):
            with np.load(os.path.join(cfg_dir, "step_data.npz")) as z:
                disp = np.asarray(z["displacement"], dtype=np.float32)
            disp = np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)
            mag = np.sqrt(disp[:, 0] ** 2 + disp[:, 1] ** 2)
            u_mag_scale = max(u_mag_scale, float(np.max(mag)))
        return max(u_mag_scale, 1e-12)

    def _load_config(self, cfg_dir):
        if cfg_dir in self.cache:
            self.cache.move_to_end(cfg_dir)
            return self.cache[cfg_dir]
        with np.load(os.path.join(cfg_dir, "step_data.npz")) as z:
            phase = np.asarray(z["phase_field"], dtype=np.float32)
            disp = np.asarray(z["displacement"], dtype=np.float32)
        T = min(phase.shape[0], disp.shape[0])
        phase = np.clip(phase[:T], 0.0, 1.0) + PHASE_SHIFT
        disp = np.nan_to_num(disp[:T], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        sparse_disp = self._blur_displacement(disp, self.sensor_n)
        sparse_mag = np.sqrt(sparse_disp[:, 0] ** 2 + sparse_disp[:, 1] ** 2)
        sparse_mag = (sparse_mag / self.u_mag_scale) * U_MAG_INPUT_SCALE
        u_step_max = np.max(np.sqrt(disp[:, 0] ** 2 + disp[:, 1] ** 2), axis=(-2, -1))
        u_step_max = np.maximum(u_step_max, 1e-12).astype(np.float32)
        u_norm = np.empty_like(disp)
        u_norm[:, 0] = normalise_disp(disp[:, 0], u_step_max[:, None, None])
        u_norm[:, 1] = normalise_disp(disp[:, 1], u_step_max[:, None, None])
        sparse_u_norm = np.empty_like(sparse_disp)
        sparse_u_norm[:, 0] = normalise_disp(sparse_disp[:, 0], u_step_max[:, None, None])
        sparse_u_norm[:, 1] = normalise_disp(sparse_disp[:, 1], u_step_max[:, None, None])
        value = (
            phase.astype(np.float32),
            sparse_mag.astype(np.float32),
            u_norm.astype(np.float32),
            sparse_u_norm.astype(np.float32),
            u_step_max.astype(np.float32),
        )
        self.cache[cfg_dir] = value
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return value

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cfg_idx, k = self.samples[idx]
        phase, sparse_mag, u_norm, sparse_u_norm, u_step_max = self._load_config(self.config_dirs[cfg_idx])
        H, W = phase.shape[-2], phase.shape[-1]
        x_phi = np.zeros((self.seq_len + 1, 2, H, W), dtype=np.float32)
        x_disp = np.zeros((self.seq_len + 1, 3, H, W), dtype=np.float32)
        prev = slice(k - self.seq_len, k)
        x_phi[: self.seq_len, 0] = sparse_mag[prev]
        x_phi[: self.seq_len, 1] = phase[prev]
        x_phi[self.seq_len, 0] = sparse_mag[k]
        x_disp[: self.seq_len, 0] = u_norm[prev, 0]
        x_disp[: self.seq_len, 1] = u_norm[prev, 1]
        x_disp[: self.seq_len, 2] = phase[prev]
        x_disp[self.seq_len, 0] = sparse_u_norm[k, 0]
        x_disp[self.seq_len, 1] = sparse_u_norm[k, 1]
        y = np.empty((3, H, W), dtype=np.float32)
        y[0] = phase[k]
        y[1] = u_norm[k, 0]
        y[2] = u_norm[k, 1]
        return (
            torch.from_numpy(x_phi),
            torch.from_numpy(x_disp),
            torch.from_numpy(y),
            torch.tensor(u_step_max[k], dtype=torch.float32),
        )

    def export_step_norm_factors(self):
        """Return per-config per-step max(|u|) used for displacement normalisation."""
        factors = {}
        for cfg_idx, cfg_dir in enumerate(self.config_dirs):
            _, _, _, _, u_step_max = self._load_config(cfg_dir)
            factors[int(self.config_ids[cfg_idx])] = u_step_max.astype(np.float32).copy()
        return factors

    @staticmethod
    def _soft_mask_np(phi_prime, threshold, mask_type="hard", mask_softness=0.05, interface_band=0.05):
        if mask_type == "hard":
            return (phi_prime < threshold).astype(np.float32)
        if mask_type == "sigmoid":
            scale = max(float(mask_softness), 1e-6)
            return 1.0 / (1.0 + np.exp((phi_prime - threshold) / scale))
        if mask_type == "bandlinear":
            band = max(float(interface_band), 1e-6)
            return np.clip((threshold + band - phi_prime) / (2.0 * band), 0.0, 1.0).astype(np.float32)
        raise ValueError(f"Unknown mask_type '{mask_type}'.")

    def export_pod_snapshots(self, mask_threshold=1.5, first_k=0, mask_type="hard",
                             mask_softness=0.05, interface_band=0.05):
        """Return masked, normalised displacement snapshots for POD basis fitting."""
        snapshots = []
        for cfg_idx, cfg_dir in enumerate(self.config_dirs):
            phase, _, u_norm, _, _ = self._load_config(cfg_dir)
            start_k = max(int(first_k), 0)
            solid_mask = self._soft_mask_np(
                phase[start_k:], threshold=float(mask_threshold), mask_type=mask_type,
                mask_softness=mask_softness, interface_band=interface_band)[:, None]
            # Fracture region should be zero physical displacement -> midpoint in normalized space.
            disp = u_norm[start_k:] * solid_mask + U_NORM_MIDPOINT * (1.0 - solid_mask)
            snapshots.append(disp.astype(np.float32))
        if not snapshots:
            return np.empty((0, 2, self.H, self.W), dtype=np.float32)
        return np.concatenate(snapshots, axis=0)


class PhaseDispTrainer:
    """Train and evaluate ConvGRU(phi) + POD-ROM/FNO(displacement) predictors."""

    HISTORY_KEYS = ("train_phi", "test_phi",
                    "train_ux", "train_uy", "train_u_total",
                    "test_ux", "test_uy", "test_u_total",
                    "train_disp_objective", "test_disp_objective",
                    "train_disp_solid", "test_disp_solid",
                    "train_disp_interface", "test_disp_interface",
                    "train_disp_fracture", "test_disp_fracture",
                    "train_disp_coeff_reg", "test_disp_coeff_reg",
                    "train_disp_physics", "test_disp_physics")

    def __init__(self, args):
        self.args = args
        self.device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
        os.makedirs(args.output_dir, exist_ok=True)
        self.models_dir = os.path.join(args.output_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        self.ckpt_path = os.path.join(self.models_dir, "best_convgru.pth")

    @staticmethod
    def _parse_size_list(spec):
        if spec is None or spec == "":
            return None
        sizes = []
        for tok in str(spec).split(","):
            tok = tok.strip()
            if not tok:
                continue
            s = int(tok)
            if s % 2 != 0 or s < 4:
                raise ValueError(f"Training size must be an even integer >= 4 (got {s}).")
            sizes.append(s)
        return sizes or None

    @staticmethod
    def _parse_config_id_list(spec):
        if spec is None:
            return None
        s = str(spec).strip()
        if not s:
            return None
        ids = []
        for tok in s.split(","):
            tok = tok.strip()
            if not tok:
                continue
            cid = int(tok)
            if cid <= 0:
                raise ValueError(f"Config IDs must be positive integers (got {cid}).")
            ids.append(cid)
        if not ids:
            return None
        out = sorted(set(ids))
        return out

    @staticmethod
    def _resolve_plot_only_loader_args(args, cfg):
        batch_size = int(args.batch_size)
        if batch_size <= 0:
            batch_size = int(cfg.get("batch_size", 2))
        num_workers = int(args.num_workers)
        if num_workers < 0:
            num_workers = int(cfg.get("num_workers", 0))
        return batch_size, num_workers

    @staticmethod
    def _limit_plot_only_samples_per_config(test_ds, max_samples_per_config, seed):
        limit = int(max_samples_per_config)
        if limit <= 0:
            return
        rng = np.random.default_rng(int(seed))
        limited_samples = []
        for cfg_idx in range(len(test_ds.config_ids)):
            cfg_samples = [s for s in test_ds.samples if s[0] == cfg_idx]
            if not cfg_samples:
                continue
            if len(cfg_samples) <= limit:
                limited_samples.extend(cfg_samples)
                continue
            picked = rng.choice(len(cfg_samples), size=limit, replace=False)
            limited_samples.extend(cfg_samples[i] for i in sorted(picked.tolist()))
        test_ds.samples = limited_samples
        print(f"Limited to {limit} samples per config for parity/eval plots: {len(test_ds.samples)} total samples.")

    @staticmethod
    def _resize_batch(x_phi, x_disp, y, target):
        B, T, C_phi, H, W = x_phi.shape
        _, _, C_disp, _, _ = x_disp.shape
        if (H, W) == (target, target):
            return x_phi, x_disp, y
        x_phi_r = F.interpolate(
            x_phi.reshape(B * T, C_phi, H, W), size=(target, target),
            mode="bilinear", align_corners=False).reshape(B, T, C_phi, target, target)
        x_disp_r = F.interpolate(
            x_disp.reshape(B * T, C_disp, H, W), size=(target, target),
            mode="bilinear", align_corners=False).reshape(B, T, C_disp, target, target)
        y_r = F.interpolate(y, size=(target, target), mode="bilinear", align_corners=False)
        return x_phi_r, x_disp_r, y_r

    @staticmethod
    def _channelwise_mse(pred, target):
        return ((pred - target) ** 2).mean(dim=(0, 2, 3))

    @staticmethod
    def _sym_range(*arrs, eps=1e-12):
        m = max(float(np.max(np.abs(np.asarray(a)))) for a in arrs)
        m = max(m, eps)
        return -m, m

    @staticmethod
    def _weighted_total(channel_mse, weights):
        return (channel_mse * weights).sum()

    def _build_model(self, image_size):
        return PhiConvGRUDispModel(
            image_size=image_size,
            C_hid=self.args.hidden_channels,
            phi_in_channels=2,
            disp_in_channels=3,
            mask_threshold=self.args.mask_threshold,
            mask_type=self.args.mask_type,
            mask_softness=self.args.mask_softness,
            interface_band=self.args.interface_band,
            use_disp_residual=False,
            residual_hidden_channels=0,
            residual_scale=0.0,
            use_fno_refiner=self.args.use_fno_refiner,
            fno_width=self.args.fno_width,
            fno_modes_x=self.args.fno_modes_x,
            fno_modes_y=self.args.fno_modes_y,
            fno_refiner_scale=self.args.fno_refiner_scale,
        ).to(self.device)

    def _fit_pod_basis(self, train_ds):
        snaps = train_ds.export_pod_snapshots(
            mask_threshold=self.args.mask_threshold,
            first_k=train_ds.seq_len,
            mask_type=self.args.mask_type,
            mask_softness=self.args.mask_softness,
            interface_band=self.args.interface_band,
        )
        if snaps.shape[0] == 0:
            raise ValueError("No POD snapshots available from training data.")
        if snaps.shape[0] > self.args.pod_max_snapshots:
            rng = np.random.default_rng(self.args.seed)
            idx = rng.choice(snaps.shape[0], size=self.args.pod_max_snapshots, replace=False)
            snaps = snaps[idx]
        X = snaps.reshape(snaps.shape[0], -1).astype(np.float32)
        mean = X.mean(axis=0, keepdims=True)
        Xc = X - mean
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        rank = min(int(self.args.pod_rank), vt.shape[0])
        modes = vt[:rank]
        coeffs = Xc @ modes.T
        coeff_mean = coeffs.mean(axis=0, keepdims=True)
        coeff_std = coeffs.std(axis=0, keepdims=True)
        coeff_std = np.clip(coeff_std, 1e-6, None)
        mean = mean.reshape(2, train_ds.H, train_ds.W).astype(np.float32)
        modes = modes.reshape(rank, 2, train_ds.H, train_ds.W).astype(np.float32)
        coeff_mean = coeff_mean.astype(np.float32).reshape(-1)
        coeff_std = coeff_std.astype(np.float32).reshape(-1)
        return mean, modes, coeff_mean, coeff_std

    @staticmethod
    def _save_pod_basis(path, mean, modes, coeff_mean, coeff_std):
        np.savez_compressed(
            path,
            pod_mean=mean.astype(np.float32),
            pod_modes=modes.astype(np.float32),
            coeff_mean=np.asarray(coeff_mean, dtype=np.float32),
            coeff_std=np.asarray(coeff_std, dtype=np.float32),
        )

    @staticmethod
    def _load_pod_basis(path):
        with np.load(path) as z:
            pod_mean = np.asarray(z["pod_mean"], dtype=np.float32)
            pod_modes = np.asarray(z["pod_modes"], dtype=np.float32)
            coeff_mean = np.asarray(z["coeff_mean"], dtype=np.float32) if "coeff_mean" in z else None
            coeff_std = np.asarray(z["coeff_std"], dtype=np.float32) if "coeff_std" in z else None
            return pod_mean, pod_modes, coeff_mean, coeff_std

    def _save_norm_cache(self, path, u_mag_scale, train_config_ids):
        a = self.args
        payload = {
            "u_mag_scale": float(u_mag_scale),
            "u_norm_midpoint": float(U_NORM_MIDPOINT),
            "u_norm_half_range": float(U_NORM_HALF_RANGE),
            "u_mag_input_scale": float(U_MAG_INPUT_SCALE),
            "u_step_norm_cache_file": "norm_cache_per_step.npz",
            "phase_shift": float(PHASE_SHIFT),
            "mask_threshold": float(a.mask_threshold),
            "mask_type": str(a.mask_type),
            "mask_softness": float(a.mask_softness),
            "sensor_n": int(a.sensor_n), "seq_len": int(a.seq_len),
            "schedule_mode": str(a.schedule_mode),
            "phi_stage_epochs": int(a.phi_stage_epochs),
            "disp_stage_epochs": int(a.disp_stage_epochs),
            "finetune_epochs": int(a.finetune_epochs),
            "train_config_ids": list(train_config_ids),
            "input_layout_phi": "x_phi[:seq_len] = [|u|_sparse, phi']; x_phi[seq_len] = [|u|_sparse_k, 0]",
            "input_layout_disp": "x_disp[:seq_len] = [u_x_norm, u_y_norm, phi']; x_disp[seq_len] = [u_x_sparse_norm, u_y_sparse_norm, 0]",
            "output_layout": "y = [phi'_k, u_x_k_norm, u_y_k_norm]",
            "disp_model_type": "convgru3nn",
            "disp_input": "full_history_plus_current_sparse_u",
            "use_fno_refiner": bool(a.use_fno_refiner),
            "fno_refiner_scale": float(a.fno_refiner_scale),
            "fno_width": int(a.fno_width),
            "fno_modes_x": int(a.fno_modes_x),
            "fno_modes_y": int(a.fno_modes_y),
            "lambda_phys": float(a.lambda_phys),
            "phys_mask_from": str(a.phys_mask_from),
            "lambda_param": float(a.lambda_param),
            "mu_param": float(a.mu_param),
            "domain_length_x": float(a.domain_length_x),
            "domain_length_y": float(a.domain_length_y),
            "transforms": {
                "phi": "phi_train = phi + phase_shift in [1, 2]",
                "u_x": "u_x_train(k) = clip(u_x(k)/max(|u|(k)), -1, 1) * u_norm_half_range + u_norm_midpoint",
                "u_y": "u_y_train(k) = clip(u_y(k)/max(|u|(k)), -1, 1) * u_norm_half_range + u_norm_midpoint",
                "u_mag_input": "|u|_train = (|u|_sparse / u_mag_scale) * u_mag_input_scale"}}
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @staticmethod
    def _save_step_norm_cache(path, train_ds, test_ds):
        payload = {}
        for split, ds in (("train", train_ds), ("test", test_ds)):
            factors = ds.export_step_norm_factors()
            for cfg_id, arr in factors.items():
                payload[f"{split}_config_{cfg_id:03d}"] = np.asarray(arr, dtype=np.float32)
        np.savez_compressed(path, **payload)

    @staticmethod
    def _denormalise_with_step_scale(u_norm, u_step_scale):
        centred = (u_norm - U_NORM_MIDPOINT) / U_NORM_HALF_RANGE
        return centred * u_step_scale

    @staticmethod
    def _fd_dx(field, dx):
        out = torch.zeros_like(field)
        out[..., 1:-1] = (field[..., 2:] - field[..., :-2]) / (2.0 * dx)
        out[..., 0] = (field[..., 1] - field[..., 0]) / dx
        out[..., -1] = (field[..., -1] - field[..., -2]) / dx
        return out

    @staticmethod
    def _fd_dy(field, dy):
        out = torch.zeros_like(field)
        out[:, :, 1:-1, :] = (field[:, :, 2:, :] - field[:, :, :-2, :]) / (2.0 * dy)
        out[:, :, 0, :] = (field[:, :, 1, :] - field[:, :, 0, :]) / dy
        out[:, :, -1, :] = (field[:, :, -1, :] - field[:, :, -2, :]) / dy
        return out

    def _physics_intact_mask(self, phi_prime_target, phi_prime_pred):
        source = str(self.args.phys_mask_from)
        if source == "target_phi":
            return self._soft_solid_mask(phi_prime_target)
        if source == "pred_phi":
            return self._soft_solid_mask(phi_prime_pred)
        raise ValueError(f"Unknown phys_mask_from '{source}'.")

    def _navier_lame_residual_loss(self, pred_disp_norm, u_step_scale, phi_prime_target, phi_prime_pred):
        if self.args.lambda_phys <= 0.0:
            return torch.tensor(0.0, device=pred_disp_norm.device, dtype=pred_disp_norm.dtype)
        scale = u_step_scale[:, None, None, None]
        u_phys = self._denormalise_with_step_scale(pred_disp_norm, scale)
        ux = u_phys[:, :1]
        uy = u_phys[:, 1:2]
        _, _, H, W = ux.shape
        dx = float(self.args.domain_length_x) / max(W - 1, 1)
        dy = float(self.args.domain_length_y) / max(H - 1, 1)

        dux_dx = self._fd_dx(ux, dx)
        dux_dy = self._fd_dy(ux, dy)
        duy_dx = self._fd_dx(uy, dx)
        duy_dy = self._fd_dy(uy, dy)

        exx = dux_dx
        eyy = duy_dy
        exy = 0.5 * (dux_dy + duy_dx)
        trace_e = exx + eyy
        lmbda = float(self.args.lambda_param)
        mu = float(self.args.mu_param)
        sigma_xx = 2.0 * mu * exx + lmbda * trace_e
        sigma_yy = 2.0 * mu * eyy + lmbda * trace_e
        sigma_xy = 2.0 * mu * exy

        div_sigma_x = self._fd_dx(sigma_xx, dx) + self._fd_dy(sigma_xy, dy)
        div_sigma_y = self._fd_dx(sigma_xy, dx) + self._fd_dy(sigma_yy, dy)
        residual_sq = div_sigma_x.pow(2) + div_sigma_y.pow(2)

        intact = self._physics_intact_mask(phi_prime_target, phi_prime_pred).to(residual_sq.dtype)
        denom = torch.clamp(intact.sum(), min=1.0)
        return (residual_sq * intact).sum() / denom

    def _build_masks_from_phi(self, phi_prime):
        solid = self._soft_solid_mask(phi_prime)
        fracture = 1.0 - solid
        band = max(float(self.args.interface_band), 1e-6)
        interface = torch.exp(-torch.abs(phi_prime - self.args.mask_threshold) / band)
        return solid, fracture, interface

    def _soft_solid_mask(self, phi_prime):
        threshold = float(self.args.mask_threshold)
        if self.args.mask_type == "hard":
            return (phi_prime < threshold).to(phi_prime.dtype)
        if self.args.mask_type == "sigmoid":
            softness = max(float(self.args.mask_softness), 1e-6)
            return torch.sigmoid((threshold - phi_prime) / softness)
        if self.args.mask_type == "bandlinear":
            band = max(float(self.args.interface_band), 1e-6)
            return torch.clamp((threshold + band - phi_prime) / (2.0 * band), 0.0, 1.0)
        raise ValueError(f"Unknown mask_type '{self.args.mask_type}'.")

    def _disp_losses(self, pred_disp, target_disp, phi_prime_for_mask, u_step_scale, phi_prime_pred):
        solid, fracture, interface = self._build_masks_from_phi(phi_prime_for_mask)
        weights = solid + self.args.interface_weight * interface
        denom = torch.clamp(weights.sum(), min=1.0)
        mse = (pred_disp - target_disp) ** 2
        solid_term = (mse * solid).sum() / (2.0 * torch.clamp(solid.sum(), min=1.0))
        interface_term = (mse * interface).sum() / (2.0 * torch.clamp(interface.sum(), min=1.0))
        weighted_mse = (mse * weights).sum() / (2.0 * denom)
        fracture_penalty = (((pred_disp - U_NORM_MIDPOINT) * fracture) ** 2).mean()
        coeff_reg = torch.tensor(0.0, device=pred_disp.device, dtype=pred_disp.dtype)
        physics_term = self._navier_lame_residual_loss(
            pred_disp_norm=pred_disp,
            u_step_scale=u_step_scale,
            phi_prime_target=phi_prime_for_mask,
            phi_prime_pred=phi_prime_pred,
        )
        total = weighted_mse + self.args.fracture_zero_weight * fracture_penalty + self.args.lambda_phys * physics_term
        ux_mse = mse[:, :1].mean()
        uy_mse = mse[:, 1:2].mean()
        components = {
            "solid": solid_term.detach(),
            "interface": interface_term.detach(),
            "fracture": fracture_penalty.detach(),
            "physics": physics_term.detach(),
            "coeff_reg": coeff_reg.detach(),
            "objective": total.detach(),
        }
        return total, ux_mse, uy_mse, components

    def _training_stage(self, epoch):
        if self.args.schedule_mode == "joint":
            return True, True
        p1 = int(self.args.phi_stage_epochs)
        p2 = p1 + int(self.args.disp_stage_epochs)
        p3 = p2 + int(self.args.finetune_epochs)
        if epoch <= p1:
            return True, False
        if epoch <= p2:
            return False, True
        if epoch <= p3:
            return True, True
        return True, True

    @staticmethod
    def _channel_bounds(targets):
        """Per-channel (lo, hi) data range computed from test ground truth."""
        return [(float(targets[:, c].min()), float(targets[:, c].max()))
                for c in range(targets.shape[1])]

    @staticmethod
    def _clip_to_bounds(predictions, bounds):
        """Clamp each prediction channel to the corresponding test-data bound."""
        out = predictions.copy()
        for c, (lo, hi) in enumerate(bounds):
            np.clip(out[:, c], lo, hi, out=out[:, c])
        return out

    @staticmethod
    def _gather_field_predictions(model, dataset, target_cfg_idx, chosen_ks, device, bounds):
        truths = {c: [] for c in ("phi", "ux", "uy")}
        preds = {c: [] for c in ("phi", "ux", "uy")}
        for k in chosen_ks:
            sample_idx = dataset.samples.index((target_cfg_idx, k))
            x_phi, x_disp, y, u_step_scale = dataset[sample_idx]
            with torch.no_grad():
                pred, _ = model(
                    x_phi.unsqueeze(0).to(device, non_blocking=True),
                    x_disp.unsqueeze(0).to(device, non_blocking=True),
                )
            pred = pred[0].cpu().numpy()
            y = y.numpy()
            u_step_scale = float(u_step_scale.item())
            for c, (lo, hi) in enumerate(bounds):
                np.clip(pred[c], lo, hi, out=pred[c])
            truths["phi"].append(y[0] - PHASE_SHIFT)
            preds["phi"].append(pred[0] - PHASE_SHIFT)
            truths["ux"].append(PhaseDispTrainer._denormalise_with_step_scale(y[1], u_step_scale))
            preds["ux"].append(PhaseDispTrainer._denormalise_with_step_scale(pred[1], u_step_scale))
            truths["uy"].append(PhaseDispTrainer._denormalise_with_step_scale(y[2], u_step_scale))
            preds["uy"].append(PhaseDispTrainer._denormalise_with_step_scale(pred[2], u_step_scale))
        return ({c: np.stack(v, axis=0) for c, v in truths.items()},
                {c: np.stack(v, axis=0) for c, v in preds.items()})

    def _collect_predictions(self, model, loader, desc="Collecting predictions for parity"):
        all_targets, all_predictions, all_u_scales = [], [], []
        with torch.no_grad():
            for x_phi, x_disp, y, u_step_scale in tqdm(loader, desc=desc):
                x_phi = x_phi.to(self.device, non_blocking=True)
                x_disp = x_disp.to(self.device, non_blocking=True)
                pred, _ = model(x_phi, x_disp)
                all_predictions.append(pred.cpu().numpy())
                all_targets.append(y.numpy())
                all_u_scales.append(u_step_scale.numpy())
        return (np.concatenate(all_targets, axis=0),
                np.concatenate(all_predictions, axis=0),
                np.concatenate(all_u_scales, axis=0))

    def _collect_test_predictions(self, model, test_loader):
        return self._collect_predictions(
            model, test_loader, desc="Collecting test predictions for parity")

    def _save_parity_plots(self, targets, predictions, u_step_scales, out_dir):
        targets_plot = targets.copy()
        predictions_plot = predictions.copy()
        s = u_step_scales.reshape(-1, 1, 1).astype(np.float32)
        targets_plot[:, 1] = self._denormalise_with_step_scale(targets[:, 1], s) * M_TO_MM
        predictions_plot[:, 1] = self._denormalise_with_step_scale(predictions[:, 1], s) * M_TO_MM
        targets_plot[:, 2] = self._denormalise_with_step_scale(targets[:, 2], s) * M_TO_MM
        predictions_plot[:, 2] = self._denormalise_with_step_scale(predictions[:, 2], s) * M_TO_MM
        self.plot_parity(targets, predictions, channel=0, label=r"$\phi'$",
                         path=os.path.join(out_dir, "parity_plot_phi.png"))
        self.plot_parity(targets, predictions, channel=1, label=r"$u_x'$ [-]",
                         path=os.path.join(out_dir, "parity_plot_ux_norm.png"))
        self.plot_parity(targets, predictions, channel=2, label=r"$u_y'$ [-]",
                         path=os.path.join(out_dir, "parity_plot_uy_norm.png"))
        self.plot_parity(targets_plot, predictions_plot, channel=1, label=r"$u_x$ [mm]",
                         path=os.path.join(out_dir, "parity_plot_ux.png"))
        self.plot_parity(targets_plot, predictions_plot, channel=2, label=r"$u_y$ [mm]",
                         path=os.path.join(out_dir, "parity_plot_uy.png"))

    def _parity_flat_channels(self, targets, predictions, u_step_scales):
        """Flatten phi in [0, 1], u_x/u_y in mm for parity scatter plots."""
        targets_plot = targets.copy()
        predictions_plot = predictions.copy()
        s = u_step_scales.reshape(-1, 1, 1).astype(np.float32)
        targets_plot[:, 1] = self._denormalise_with_step_scale(targets[:, 1], s) * M_TO_MM
        predictions_plot[:, 1] = self._denormalise_with_step_scale(predictions[:, 1], s) * M_TO_MM
        targets_plot[:, 2] = self._denormalise_with_step_scale(targets[:, 2], s) * M_TO_MM
        predictions_plot[:, 2] = self._denormalise_with_step_scale(predictions[:, 2], s) * M_TO_MM
        phi_t = (targets[:, 0] - PHASE_SHIFT).reshape(-1)
        phi_p = (predictions[:, 0] - PHASE_SHIFT).reshape(-1)
        return {
            "phi": (phi_t, phi_p),
            "ux": (targets_plot[:, 1].reshape(-1), predictions_plot[:, 1].reshape(-1)),
            "uy": (targets_plot[:, 2].reshape(-1), predictions_plot[:, 2].reshape(-1)),
        }

    @staticmethod
    def _data_root_from_cfg(cfg, out_dir):
        root = cfg["data_root"]
        if not os.path.isabs(root):
            root = os.path.abspath(os.path.join(out_dir, "..", root))
        return root

    def _save_overall_parity_plot(self, train_targets, train_predictions, train_u_scales,
                                 test_targets, test_predictions, test_u_scales, out_dir):
        train_splits = self._parity_flat_channels(train_targets, train_predictions, train_u_scales)
        test_splits = self._parity_flat_channels(test_targets, test_predictions, test_u_scales)
        self._save_overall_parity_plot_from_splits(train_splits, test_splits, out_dir)

    def _save_overall_parity_plot_from_splits(self, train_splits, test_splits, out_dir):
        self.plot_parity_overall(
            train_splits, test_splits,
            os.path.join(out_dir, "parity_plot_overall.png"))

    @staticmethod
    def _parity_overall_256_cache_paths(out_dir):
        return (
            os.path.join(out_dir, PARITY_OVERALL_256_CACHE_NPZ),
            os.path.join(out_dir, PARITY_OVERALL_256_CACHE_META),
        )

    def _parity_overall_256_cache_meta(self, cfg, norm, out_dir, max_samples_per_config, seed):
        ckpt_stat = os.stat(self.ckpt_path)
        u_mag_scale = norm.get(
            "u_mag_scale",
            max(float(norm.get("u_x_max", 1e-12)), float(norm.get("u_y_max", 1e-12))))
        train_ids = cfg.get("train_config_ids")
        test_ids = cfg.get("test_config_ids")
        return {
            "version": PARITY_OVERALL_256_CACHE_VERSION,
            "data_root": self._data_root_from_cfg(cfg, out_dir),
            "train_first_config": int(cfg["train_first_config"]),
            "train_last_config": int(cfg["train_last_config"]),
            "test_first_config": int(cfg["test_first_config"]),
            "test_last_config": int(cfg["test_last_config"]),
            "train_config_ids": sorted(int(x) for x in train_ids) if train_ids else None,
            "test_config_ids": sorted(int(x) for x in test_ids) if test_ids else None,
            "seq_len": int(cfg["seq_len"]),
            "sensor_n": int(cfg["sensor_n"]),
            "u_mag_scale": float(u_mag_scale),
            "max_samples_per_config": int(max_samples_per_config),
            "seed": int(seed),
            "ckpt_mtime": float(ckpt_stat.st_mtime),
            "ckpt_size": int(ckpt_stat.st_size),
        }

    @staticmethod
    def _parity_splits_to_npz(train_splits, test_splits):
        out = {}
        for prefix, splits in (("train", train_splits), ("test", test_splits)):
            for key in ("phi", "ux", "uy"):
                t, p = splits[key]
                out[f"{prefix}_{key}_t"] = np.asarray(t, dtype=np.float32)
                out[f"{prefix}_{key}_p"] = np.asarray(p, dtype=np.float32)
        return out

    @staticmethod
    def _parity_splits_from_npz(data):
        splits = {}
        for split_name in ("train", "test"):
            splits[split_name] = {
                key: (data[f"{split_name}_{key}_t"], data[f"{split_name}_{key}_p"])
                for key in ("phi", "ux", "uy")
            }
        return splits["train"], splits["test"]

    def _save_parity_overall_256_cache(self, out_dir, meta, train_splits, test_splits):
        cache_npz, cache_meta = self._parity_overall_256_cache_paths(out_dir)
        np.savez_compressed(cache_npz, **self._parity_splits_to_npz(train_splits, test_splits))
        with open(cache_meta, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved overall parity cache: {cache_npz}")

    def _migrate_parity_cache_v1_to_v2(self, train_splits, test_splits):
        for splits in (train_splits, test_splits):
            t, p = splits["phi"]
            splits["phi"] = (np.asarray(t, dtype=np.float32) - PHASE_SHIFT,
                             np.asarray(p, dtype=np.float32) - PHASE_SHIFT)
        return train_splits, test_splits

    def _load_parity_overall_256_cache(self, out_dir, meta_expected):
        cache_npz, cache_meta = self._parity_overall_256_cache_paths(out_dir)
        if not (os.path.isfile(cache_npz) and os.path.isfile(cache_meta)):
            return None
        with open(cache_meta) as f:
            meta_saved = json.load(f)
        if meta_saved != meta_expected:
            meta_v1 = dict(meta_expected)
            meta_v1["version"] = 1
            if meta_saved != meta_v1:
                return None
        with np.load(cache_npz) as data:
            train_splits, test_splits = self._parity_splits_from_npz(data)
        if meta_saved.get("version", 1) < PARITY_OVERALL_256_CACHE_VERSION:
            train_splits, test_splits = self._migrate_parity_cache_v1_to_v2(
                train_splits, test_splits)
            self._save_parity_overall_256_cache(
                out_dir, meta_expected, train_splits, test_splits)
        return train_splits, test_splits

    def _save_overall_parity_256(self, model, cfg, norm, out_dir, batch_size, num_workers,
                                 max_samples_per_config, seed, rebuild_cache=False):
        """Overall parity for all 256-resolution sims (train 1–75 + test 76–100), never CLI data_root."""
        meta = self._parity_overall_256_cache_meta(cfg, norm, out_dir, max_samples_per_config, seed)
        if not rebuild_cache:
            cached = self._load_parity_overall_256_cache(out_dir, meta)
            if cached is not None:
                print("Using cached overall parity data (256)")
                train_splits, test_splits = cached
                self._save_overall_parity_plot_from_splits(train_splits, test_splits, out_dir)
                return
        if model is None:
            raise RuntimeError(
                "Overall parity cache missing or stale; rerun with --rebuild_parity_cache "
                "to collect predictions.")
        data_root = meta["data_root"]
        u_mag_scale = meta["u_mag_scale"]
        train_config_ids = cfg.get("train_config_ids", None)
        test_config_ids = cfg.get("test_config_ids", None)
        train_ds = PhaseDispDataset(
            data_root=data_root, first_config=cfg["train_first_config"],
            last_config=cfg["train_last_config"], seq_len=cfg["seq_len"],
            sensor_n=cfg["sensor_n"], cache_size=cfg.get("cache_size", 64),
            config_ids=train_config_ids, u_mag_scale=u_mag_scale)
        test_ds = PhaseDispDataset(
            data_root=data_root, first_config=cfg["test_first_config"],
            last_config=cfg["test_last_config"], seq_len=cfg["seq_len"],
            sensor_n=cfg["sensor_n"], cache_size=cfg.get("cache_size", 64),
            config_ids=test_config_ids, u_mag_scale=u_mag_scale)
        self._limit_plot_only_samples_per_config(train_ds, max_samples_per_config, seed)
        self._limit_plot_only_samples_per_config(test_ds, max_samples_per_config, seed)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers,
                                  pin_memory=(self.device == "cuda"))
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 num_workers=num_workers,
                                 pin_memory=(self.device == "cuda"))
        print(f"Overall parity (256 only): {data_root}")
        train_targets, train_predictions, train_u_scales = self._collect_predictions(
            model, train_loader, desc="Overall parity: train configs (256)")
        test_targets, test_predictions, test_u_scales = self._collect_predictions(
            model, test_loader, desc="Overall parity: test configs (256)")
        bounds = self._channel_bounds(test_targets)
        train_predictions = self._clip_to_bounds(train_predictions, bounds)
        test_predictions = self._clip_to_bounds(test_predictions, bounds)
        train_splits = self._parity_flat_channels(
            train_targets, train_predictions, train_u_scales)
        test_splits = self._parity_flat_channels(
            test_targets, test_predictions, test_u_scales)
        self._save_parity_overall_256_cache(out_dir, meta, train_splits, test_splits)
        self._save_overall_parity_plot_from_splits(train_splits, test_splits, out_dir)

    def _score_configs_r2(self, model, test_ds, bounds):
        """Per-config R² on all test samples (phi', u_x mm, u_y mm); same channels as parity plots."""
        cfg_ids = list(test_ds.config_ids)
        buckets = {cid: {"phi": ([], []), "ux": ([], []), "uy": ([], [])} for cid in cfg_ids}
        with torch.no_grad():
            for i in tqdm(range(len(test_ds)), desc="Scoring R2 per config"):
                cfg_idx, _ = test_ds.samples[i]
                cid = test_ds.config_ids[cfg_idx]
                x_phi, x_disp, y, u_step_scale = test_ds[i]
                pred, _ = model(
                    x_phi.unsqueeze(0).to(self.device, non_blocking=True),
                    x_disp.unsqueeze(0).to(self.device, non_blocking=True),
                )
                pred = pred[0].cpu().numpy()
                y = y.numpy()
                u_step_scale = float(u_step_scale.item())
                for c, (lo, hi) in enumerate(bounds):
                    np.clip(pred[c], lo, hi, out=pred[c])
                buckets[cid]["phi"][0].append((y[0] - PHASE_SHIFT).reshape(-1))
                buckets[cid]["phi"][1].append((pred[0] - PHASE_SHIFT).reshape(-1))
                ux_t = self._denormalise_with_step_scale(y[1], u_step_scale) * M_TO_MM
                ux_p = self._denormalise_with_step_scale(pred[1], u_step_scale) * M_TO_MM
                buckets[cid]["ux"][0].append(np.asarray(ux_t, dtype=np.float64).reshape(-1))
                buckets[cid]["ux"][1].append(np.asarray(ux_p, dtype=np.float64).reshape(-1))
                uy_t = self._denormalise_with_step_scale(y[2], u_step_scale) * M_TO_MM
                uy_p = self._denormalise_with_step_scale(pred[2], u_step_scale) * M_TO_MM
                buckets[cid]["uy"][0].append(np.asarray(uy_t, dtype=np.float64).reshape(-1))
                buckets[cid]["uy"][1].append(np.asarray(uy_p, dtype=np.float64).reshape(-1))

        scores = {}
        for cid in cfg_ids:
            phi_r2 = self._compute_r2(np.concatenate(buckets[cid]["phi"][0]),
                                      np.concatenate(buckets[cid]["phi"][1]))
            ux_r2 = self._compute_r2(np.concatenate(buckets[cid]["ux"][0]),
                                      np.concatenate(buckets[cid]["ux"][1]))
            uy_r2 = self._compute_r2(np.concatenate(buckets[cid]["uy"][0]),
                                      np.concatenate(buckets[cid]["uy"][1]))
            mean_r2 = (phi_r2 + ux_r2 + uy_r2) / 3.0
            scores[cid] = {"phi": phi_r2, "ux": ux_r2, "uy": uy_r2, "mean": mean_r2}
        return scores

    @staticmethod
    def _pick_best_config_id(scores):
        return max(scores.keys(), key=lambda cid: scores[cid]["mean"])

    def _save_field_comparisons(self, model, test_ds, desired_id, out_dir, bounds):
        ids = test_ds.config_ids
        if desired_id not in ids:
            raise ValueError(f"--eval_config_id {desired_id} is not in the test set {ids}.")
        cfg_idx = ids.index(desired_id)
        ks = sorted({k for (ci, k) in test_ds.samples if ci == cfg_idx})
        n = min(3, len(ks))
        if len(ks) <= n:
            chosen = list(ks)
        else:
            chosen = [int(ks[i]) for i in np.linspace(0, len(ks) - 1, n).round().astype(int)]
        truths, preds = self._gather_field_predictions(model, test_ds, cfg_idx, chosen, self.device, bounds)
        truths["ux"] *= M_TO_MM
        preds["ux"] *= M_TO_MM
        truths["uy"] *= M_TO_MM
        preds["uy"] *= M_TO_MM
        grid_n = int(truths["ux"].shape[-1])
        nodal_suffix = "_513" if grid_n == 512 else ""
        self.plot_field_comparison(truths["phi"], preds["phi"], r"$\phi$", r"$\phi$ [-]",
                                   os.path.join(out_dir, f"field_comparison_phi_config_{desired_id:03d}.png"),
                                   vmin=0.0, vmax=1.0)
        ux_path = os.path.join(out_dir, f"field_comparison_ux_config_{desired_id:03d}{nodal_suffix}.png")
        self.plot_field_comparison(
            truths["ux"], preds["ux"], r"$u_x$", r"$u_x$ [mm]", ux_path,
            row1_color="sym_truth", row2_color="sym_pred",
            remove_white_speckles=True)
        self.plot_field_comparison(
            truths["uy"], preds["uy"], r"$u_y$", r"$u_y$ [mm]",
            os.path.join(out_dir, f"field_comparison_uy_config_{desired_id:03d}{nodal_suffix}.png"),
            row1_color="sym_truth", row2_color="sym_pred",
            remove_white_speckles=True)
        print(f"Saved field comparisons for config_id={desired_id}, steps={chosen}")

    def fit(self):
        a = self.args
        if not a.data_root:
            raise ValueError("--data_root is required for training (omit only with --plot_only).")
        train_config_ids = self._parse_config_id_list(a.train_config_ids)
        test_config_ids = self._parse_config_id_list(a.test_config_ids)
        if train_config_ids is not None and test_config_ids is not None:
            overlap = sorted(set(train_config_ids) & set(test_config_ids))
            if overlap:
                overlap_str = ",".join(f"{cid:03d}" for cid in overlap)
                raise ValueError(f"Train/test config IDs overlap: [{overlap_str}]")
        print(f"Using device: {self.device}")
        print(f"Data root: {a.data_root}")
        if train_config_ids is None:
            print(f"Train configs: {a.train_first_config}..{a.train_last_config}")
        else:
            print(f"Train configs (explicit IDs): {train_config_ids}")
        if test_config_ids is None:
            print(f"Test  configs: {a.test_first_config}..{a.test_last_config}")
        else:
            print(f"Test  configs (explicit IDs): {test_config_ids}")

        train_ds = PhaseDispDataset(
            data_root=a.data_root, first_config=a.train_first_config,
            last_config=a.train_last_config, seq_len=a.seq_len,
            sensor_n=a.sensor_n, cache_size=a.cache_size,
            config_ids=train_config_ids)
        test_ds = PhaseDispDataset(
            data_root=a.data_root, first_config=a.test_first_config,
            last_config=a.test_last_config, seq_len=a.seq_len,
            sensor_n=a.sensor_n, cache_size=a.cache_size,
            u_mag_scale=train_ds.u_mag_scale,
            config_ids=test_config_ids)

        step_norm_path = os.path.join(a.output_dir, "norm_cache_per_step.npz")
        self._save_step_norm_cache(step_norm_path, train_ds, test_ds)
        print(f"Saved per-step normalisation factors: {step_norm_path}")

        norm_path = os.path.join(a.output_dir, "norm_cache.json")
        self._save_norm_cache(norm_path, train_ds.u_mag_scale, train_ds.config_ids)
        print(f"Saved normalisation cache: {norm_path}")

        train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True,
                                  num_workers=a.num_workers, pin_memory=(self.device == "cuda"))
        test_loader = DataLoader(test_ds, batch_size=a.batch_size, shuffle=False,
                                 num_workers=a.num_workers, pin_memory=(self.device == "cuda"))

        train_image_sizes = self._parse_size_list(a.train_image_sizes)
        rng_sizes = np.random.default_rng(a.seed) if train_image_sizes else None
        if train_image_sizes:
            print(f"Multi-scale training enabled; per-batch resize sampled from {train_image_sizes}.")
        print(f"Native data resolution: {train_ds.H}x{train_ds.W} (model is fully scale-agnostic)")

        model = self._build_model(train_ds.H)
        print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        optimizer_phi = torch.optim.Adam(
            model.phi.parameters(), lr=a.learning_rate, weight_decay=a.weight_decay
        )
        disp_params = list(model.ux.parameters()) + list(model.uy.parameters())
        if getattr(model, "use_fno_refiner", False):
            disp_params += list(model.fno_refiner.parameters())
        optimizer_disp = torch.optim.Adam(
            disp_params, lr=a.learning_rate, weight_decay=a.weight_decay
        )

        history = {k: [] for k in self.HISTORY_KEYS}
        best_metric = float("inf")

        for epoch in range(1, a.n_epochs + 1):
            model.train()
            agg_disp, n_batches, running_phi = torch.zeros(2, device=self.device), 0, 0.0
            disp_obj_sum = disp_solid_sum = disp_interface_sum = 0.0
            disp_fracture_sum = disp_coeff_reg_sum = disp_physics_sum = 0.0
            update_phi, update_disp = self._training_stage(epoch)
            for x_phi, x_disp, y, u_step_scale in tqdm(train_loader, desc=f"Epoch {epoch}/{a.n_epochs} train"):
                x_phi = x_phi.to(self.device, non_blocking=True)
                x_disp = x_disp.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                u_step_scale = u_step_scale.to(self.device, non_blocking=True)
                if train_image_sizes:
                    target = int(rng_sizes.choice(train_image_sizes))
                    x_phi, x_disp, y = self._resize_batch(x_phi, x_disp, y, target)

                if update_phi:
                    optimizer_phi.zero_grad(set_to_none=True)
                    pred_phi, _ = model.phi(x_phi, hidden=None)
                    phi_loss = ((pred_phi - y[:, :1]) ** 2).mean()
                    phi_loss.backward()
                    optimizer_phi.step()
                else:
                    with torch.no_grad():
                        pred_phi, _ = model.phi(x_phi, hidden=None)
                    phi_loss = ((pred_phi - y[:, :1]) ** 2).mean()

                if update_disp:
                    optimizer_disp.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        phi_for_disp, _ = model.phi(x_phi, hidden=None)
                    pred_disp, _, _ = model._predict_disp(x_disp, phi_pred=phi_for_disp)
                    pred_disp, _ = model._apply_fracture_enforcement(pred_disp, phi_for_disp)
                    disp_loss, ux_loss, uy_loss, comps = self._disp_losses(
                        pred_disp=pred_disp, target_disp=y[:, 1:3], phi_prime_for_mask=y[:, :1],
                        u_step_scale=u_step_scale, phi_prime_pred=phi_for_disp)
                    disp_loss.backward()
                    optimizer_disp.step()
                else:
                    with torch.no_grad():
                        phi_for_disp, _ = model.phi(x_phi, hidden=None)
                        pred_disp, _, _ = model._predict_disp(x_disp, phi_pred=phi_for_disp)
                        pred_disp, _ = model._apply_fracture_enforcement(pred_disp, phi_for_disp)
                        disp_loss, ux_loss, uy_loss, comps = self._disp_losses(
                            pred_disp=pred_disp, target_disp=y[:, 1:3], phi_prime_for_mask=y[:, :1],
                            u_step_scale=u_step_scale, phi_prime_pred=phi_for_disp)

                running_phi += float(phi_loss.item())
                agg_disp[0] += ux_loss.detach()
                agg_disp[1] += uy_loss.detach()
                disp_obj_sum += float(comps["objective"].item())
                disp_solid_sum += float(comps["solid"].item())
                disp_interface_sum += float(comps["interface"].item())
                disp_fracture_sum += float(comps["fracture"].item())
                disp_physics_sum += float(comps["physics"].item())
                disp_coeff_reg_sum += float(comps["coeff_reg"].item())
                n_batches += 1
            agg_disp /= max(n_batches, 1)
            history["train_phi"].append(running_phi / max(n_batches, 1))
            history["train_ux"].append(float(agg_disp[0]))
            history["train_uy"].append(float(agg_disp[1]))
            history["train_u_total"].append(float(agg_disp.mean()))
            history["train_disp_objective"].append(disp_obj_sum / max(n_batches, 1))
            history["train_disp_solid"].append(disp_solid_sum / max(n_batches, 1))
            history["train_disp_interface"].append(disp_interface_sum / max(n_batches, 1))
            history["train_disp_fracture"].append(disp_fracture_sum / max(n_batches, 1))
            history["train_disp_physics"].append(disp_physics_sum / max(n_batches, 1))
            history["train_disp_coeff_reg"].append(disp_coeff_reg_sum / max(n_batches, 1))

            model.eval()
            agg_disp, n_batches, running_phi = torch.zeros(2, device=self.device), 0, 0.0
            disp_obj_sum = disp_solid_sum = disp_interface_sum = 0.0
            disp_fracture_sum = disp_coeff_reg_sum = disp_physics_sum = 0.0
            with torch.no_grad():
                for x_phi, x_disp, y, u_step_scale in tqdm(test_loader, desc=f"Epoch {epoch}/{a.n_epochs} test"):
                    x_phi = x_phi.to(self.device, non_blocking=True)
                    x_disp = x_disp.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)
                    u_step_scale = u_step_scale.to(self.device, non_blocking=True)
                    pred_phi, _ = model.phi(x_phi, hidden=None)
                    pred_disp, _, _ = model._predict_disp(x_disp, phi_pred=pred_phi)
                    pred_disp, _ = model._apply_fracture_enforcement(pred_disp, pred_phi)
                    running_phi += float(((pred_phi - y[:, :1]) ** 2).mean().item())
                    _, ux_mse, uy_mse, comps = self._disp_losses(
                        pred_disp=pred_disp, target_disp=y[:, 1:3], phi_prime_for_mask=y[:, :1],
                        u_step_scale=u_step_scale, phi_prime_pred=pred_phi)
                    agg_disp[0] += ux_mse
                    agg_disp[1] += uy_mse
                    disp_obj_sum += float(comps["objective"].item())
                    disp_solid_sum += float(comps["solid"].item())
                    disp_interface_sum += float(comps["interface"].item())
                    disp_fracture_sum += float(comps["fracture"].item())
                    disp_physics_sum += float(comps["physics"].item())
                    disp_coeff_reg_sum += float(comps["coeff_reg"].item())
                    n_batches += 1
            agg_disp /= max(n_batches, 1)
            test_phi = running_phi / max(n_batches, 1)
            test_ux, test_uy = float(agg_disp[0]), float(agg_disp[1])
            test_u_total = float(agg_disp.mean())
            history["test_phi"].append(test_phi)
            history["test_ux"].append(test_ux)
            history["test_uy"].append(test_uy)
            history["test_u_total"].append(test_u_total)
            history["test_disp_objective"].append(disp_obj_sum / max(n_batches, 1))
            history["test_disp_solid"].append(disp_solid_sum / max(n_batches, 1))
            history["test_disp_interface"].append(disp_interface_sum / max(n_batches, 1))
            history["test_disp_fracture"].append(disp_fracture_sum / max(n_batches, 1))
            history["test_disp_physics"].append(disp_physics_sum / max(n_batches, 1))
            history["test_disp_coeff_reg"].append(disp_coeff_reg_sum / max(n_batches, 1))

            print(f"Epoch {epoch}/{a.n_epochs}: "
                  f"train_phi={history['train_phi'][-1]:.4e}, "
                  f"test_phi={history['test_phi'][-1]:.4e}, "
                  f"train_ux={history['train_ux'][-1]:.4e}, "
                  f"train_uy={history['train_uy'][-1]:.4e}, "
                  f"test_ux={history['test_ux'][-1]:.4e}, "
                  f"test_uy={history['test_uy'][-1]:.4e}, "
                  f"test_disp_obj={history['test_disp_objective'][-1]:.4e}")

            selection_metric = test_phi + test_u_total
            if selection_metric < best_metric:
                best_metric = selection_metric
                torch.save({
                    "model_state_dict": model.state_dict(), "train_config": vars(a),
                    "train_config_ids": train_ds.config_ids, "test_config_ids": test_ds.config_ids,
                    "u_mag_scale": train_ds.u_mag_scale,
                    "u_norm_midpoint": U_NORM_MIDPOINT, "u_norm_half_range": U_NORM_HALF_RANGE,
                    "u_mag_input_scale": U_MAG_INPUT_SCALE, "phase_shift": PHASE_SHIFT,
                    "disp_input": "full_history_plus_current_sparse_u",
                    "disp_model_type": "convgru3nn",
                    "model_type": "phi_convgru_ux_uy_model",
                    "phi_in_channels": 2, "disp_in_channels": 3, "out_channels": 3,
                    "hidden_channels": a.hidden_channels,
                    "use_fno_refiner": a.use_fno_refiner,
                    "fno_refiner_scale": a.fno_refiner_scale,
                    "fno_width": a.fno_width,
                    "fno_modes_x": a.fno_modes_x,
                    "fno_modes_y": a.fno_modes_y,
                    "schedule_mode": a.schedule_mode,
                    "phi_stage_epochs": a.phi_stage_epochs,
                    "disp_stage_epochs": a.disp_stage_epochs,
                    "finetune_epochs": a.finetune_epochs,
                    "mask_threshold": a.mask_threshold,
                    "mask_type": a.mask_type,
                    "mask_softness": a.mask_softness,
                    "interface_band": a.interface_band,
                    "interface_weight": a.interface_weight,
                    "fracture_zero_weight": a.fracture_zero_weight,
                    "lambda_phys": a.lambda_phys,
                    "phys_mask_from": a.phys_mask_from,
                    "lambda_param": a.lambda_param,
                    "mu_param": a.mu_param,
                    "domain_length_x": a.domain_length_x,
                    "domain_length_y": a.domain_length_y,
                    }, self.ckpt_path)

        with open(os.path.join(a.output_dir, "train_losses.json"), "w") as f:
            json.dump({**history, "best_selection_metric": best_metric}, f, indent=2)
        with open(os.path.join(a.output_dir, "train_config.json"), "w") as f:
            json.dump({**vars(a), "train_config_ids": train_ds.config_ids,
                       "test_config_ids": test_ds.config_ids,
                       "u_mag_scale": train_ds.u_mag_scale,
                       "u_norm_midpoint": U_NORM_MIDPOINT, "u_norm_half_range": U_NORM_HALF_RANGE,
                       "u_mag_input_scale": U_MAG_INPUT_SCALE, "phase_shift": PHASE_SHIFT,
                       "disp_input": "full_history_plus_current_sparse_u",
                       "disp_model_type": "convgru3nn",
                       "use_fno_refiner": a.use_fno_refiner,
                       "fno_refiner_scale": a.fno_refiner_scale,
                       "fno_width": a.fno_width,
                       "fno_modes_x": a.fno_modes_x,
                       "fno_modes_y": a.fno_modes_y,
                       "mask_threshold": a.mask_threshold,
                       "mask_type": a.mask_type,
                       "mask_softness": a.mask_softness,
                       "interface_band": a.interface_band,
                       "interface_weight": a.interface_weight,
                       "fracture_zero_weight": a.fracture_zero_weight,
                       "lambda_phys": a.lambda_phys,
                       "phys_mask_from": a.phys_mask_from,
                       "lambda_param": a.lambda_param,
                       "mu_param": a.mu_param,
                       "domain_length_x": a.domain_length_x,
                       "domain_length_y": a.domain_length_y,
                       "schedule_mode": a.schedule_mode,
                       "phi_stage_epochs": a.phi_stage_epochs,
                       "disp_stage_epochs": a.disp_stage_epochs,
                       "finetune_epochs": a.finetune_epochs,
                       "phi_in_channels": 2, "disp_in_channels": 3}, f, indent=2)
        self.plot_losses(history, os.path.join(a.output_dir, "loss_plot.png"))

        model.load_state_dict(torch.load(self.ckpt_path, map_location=self.device)["model_state_dict"])
        model.eval()
        targets, predictions, u_step_scales = self._collect_test_predictions(model, test_loader)
        bounds = self._channel_bounds(targets)
        predictions = self._clip_to_bounds(predictions, bounds)
        self._save_parity_plots(targets, predictions, u_step_scales, a.output_dir)
        train_targets, train_predictions, train_u_scales = self._collect_predictions(
            model, train_loader, desc="Collecting train predictions for parity")
        train_predictions = self._clip_to_bounds(train_predictions, bounds)
        with open(os.path.join(a.output_dir, "train_config.json")) as f:
            cfg_saved = json.load(f)
        with open(os.path.join(a.output_dir, "norm_cache.json")) as f:
            norm_saved = json.load(f)
        train_splits = self._parity_flat_channels(
            train_targets, train_predictions, train_u_scales)
        test_splits = self._parity_flat_channels(
            targets, predictions, u_step_scales)
        parity_meta = self._parity_overall_256_cache_meta(
            cfg_saved, norm_saved, a.output_dir, a.max_samples_per_config, a.seed)
        self._save_parity_overall_256_cache(
            a.output_dir, parity_meta, train_splits, test_splits)
        self._save_overall_parity_plot_from_splits(
            train_splits, test_splits, a.output_dir)
        desired = a.eval_config_id if a.eval_config_id is not None else test_ds.config_ids[0]
        self._save_field_comparisons(model, test_ds, desired, a.output_dir, bounds)

        print(f"Training complete. Best selection metric (test_phi + test_u_total): {best_metric:.4e}")
        print(f"Best model: {self.ckpt_path}")

    def plot_only(self):
        a = self.args
        out_dir = a.output_dir
        losses_path = os.path.join(out_dir, "train_losses.json")
        config_path = os.path.join(out_dir, "train_config.json")
        norm_path = os.path.join(out_dir, "norm_cache.json")
        for p in (losses_path, config_path, norm_path, self.ckpt_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Required artifact not found: {p}")

        with open(losses_path) as f:
            history = json.load(f)
        self.plot_losses(history, os.path.join(out_dir, "loss_plot.png"))

        with open(config_path) as f:
            cfg = json.load(f)
        with open(norm_path) as f:
            norm = json.load(f)

        print(f"Using device: {self.device}")
        if a.parity_overall_256_only:
            batch_size, num_workers = self._resolve_plot_only_loader_args(a, cfg)
            model = None
            if a.rebuild_parity_cache:
                data_root_256 = self._data_root_from_cfg(cfg, out_dir)
                u_mag_scale = norm.get(
                    "u_mag_scale",
                    max(float(norm.get("u_x_max", 1e-12)), float(norm.get("u_y_max", 1e-12))))
                probe_ds = PhaseDispDataset(
                    data_root=data_root_256, first_config=1, last_config=1,
                    seq_len=cfg["seq_len"], sensor_n=cfg["sensor_n"],
                    cache_size=cfg.get("cache_size", 64), u_mag_scale=u_mag_scale)
                model = self._build_model(probe_ds.H)
                model.load_state_dict(
                    torch.load(self.ckpt_path, map_location=self.device)["model_state_dict"])
                model.eval()
            self._save_overall_parity_256(
                model, cfg, norm, out_dir, batch_size, num_workers,
                a.max_samples_per_config, a.seed, rebuild_cache=a.rebuild_parity_cache)
            return

        data_root = a.data_root if a.data_root else cfg["data_root"]
        if not os.path.isabs(data_root):
            data_root = os.path.abspath(os.path.join(out_dir, "..", data_root))

        # Allow overriding the test subset in plot-only mode via CLI.
        u_mag_scale = norm.get(
            "u_mag_scale",
            max(float(norm.get("u_x_max", 1e-12)), float(norm.get("u_y_max", 1e-12))))
        test_config_ids = self._parse_config_id_list(a.test_config_ids)
        if test_config_ids is None:
            test_config_ids = cfg.get("test_config_ids", None)
        if a.pick_best_eval_config:
            # Use every completed config under data_root (skip IDs not yet generated).
            test_config_ids = None
            test_first, test_last = 1, 10
        else:
            test_first = cfg["test_first_config"]
            test_last = cfg["test_last_config"]
        test_ds = PhaseDispDataset(
            data_root=data_root, first_config=test_first,
            last_config=test_last, seq_len=cfg["seq_len"],
            sensor_n=cfg["sensor_n"], cache_size=cfg.get("cache_size", 64),
            config_ids=test_config_ids, u_mag_scale=u_mag_scale)
        self._limit_plot_only_samples_per_config(test_ds, a.max_samples_per_config, a.seed)
        batch_size, num_workers = self._resolve_plot_only_loader_args(a, cfg)
        train_loader = None
        if not a.pick_best_eval_config:
            train_config_ids = self._parse_config_id_list(a.train_config_ids)
            if train_config_ids is None:
                train_config_ids = cfg.get("train_config_ids", None)
            train_ds = PhaseDispDataset(
                data_root=data_root, first_config=cfg["train_first_config"],
                last_config=cfg["train_last_config"], seq_len=cfg["seq_len"],
                sensor_n=cfg["sensor_n"], cache_size=cfg.get("cache_size", 64),
                config_ids=train_config_ids, u_mag_scale=u_mag_scale)
            self._limit_plot_only_samples_per_config(train_ds, a.max_samples_per_config, a.seed)
            train_loader = DataLoader(train_ds, batch_size=batch_size,
                                      shuffle=False, num_workers=num_workers,
                                      pin_memory=(self.device == "cuda"))
        test_loader = DataLoader(test_ds, batch_size=batch_size,
                                 shuffle=False, num_workers=num_workers,
                                 pin_memory=(self.device == "cuda"))

        self.args.mask_threshold = float(cfg.get("mask_threshold", norm.get("mask_threshold", self.args.mask_threshold)))
        self.args.mask_type = str(cfg.get("mask_type", norm.get("mask_type", self.args.mask_type)))
        self.args.mask_softness = float(cfg.get("mask_softness", norm.get("mask_softness", self.args.mask_softness)))
        self.args.interface_band = float(cfg.get("interface_band", self.args.interface_band))
        self.args.use_fno_refiner = bool(cfg.get("use_fno_refiner", norm.get("use_fno_refiner", self.args.use_fno_refiner)))
        self.args.fno_refiner_scale = float(cfg.get("fno_refiner_scale", norm.get("fno_refiner_scale", self.args.fno_refiner_scale)))
        self.args.fno_width = int(cfg.get("fno_width", norm.get("fno_width", self.args.fno_width)))
        self.args.fno_modes_x = int(cfg.get("fno_modes_x", norm.get("fno_modes_x", self.args.fno_modes_x)))
        self.args.fno_modes_y = int(cfg.get("fno_modes_y", norm.get("fno_modes_y", self.args.fno_modes_y)))
        self.args.lambda_phys = float(cfg.get("lambda_phys", norm.get("lambda_phys", self.args.lambda_phys)))
        self.args.phys_mask_from = str(cfg.get("phys_mask_from", norm.get("phys_mask_from", self.args.phys_mask_from)))
        self.args.lambda_param = float(cfg.get("lambda_param", norm.get("lambda_param", self.args.lambda_param)))
        self.args.mu_param = float(cfg.get("mu_param", norm.get("mu_param", self.args.mu_param)))
        self.args.domain_length_x = float(cfg.get("domain_length_x", norm.get("domain_length_x", self.args.domain_length_x)))
        self.args.domain_length_y = float(cfg.get("domain_length_y", norm.get("domain_length_y", self.args.domain_length_y)))
        model = self._build_model(test_ds.H)
        model.load_state_dict(torch.load(self.ckpt_path, map_location=self.device)["model_state_dict"])
        model.eval()

        targets, predictions, u_step_scales = self._collect_test_predictions(model, test_loader)
        bounds = self._channel_bounds(targets)
        predictions = self._clip_to_bounds(predictions, bounds)
        if not a.pick_best_eval_config:
            train_targets, train_predictions, train_u_scales = self._collect_predictions(
                model, train_loader, desc="Collecting train predictions for parity")
            train_predictions = self._clip_to_bounds(train_predictions, bounds)
            self._save_parity_plots(targets, predictions, u_step_scales, out_dir)
        if a.pick_best_eval_config:
            config_scores = self._score_configs_r2(model, test_ds, bounds)
            for cid in sorted(config_scores):
                s = config_scores[cid]
                print(f"config {cid:03d}: R2 phi={s['phi']:.4f} ux={s['ux']:.4f} "
                      f"uy={s['uy']:.4f} mean={s['mean']:.4f}")
            desired = self._pick_best_config_id(config_scores)
            print(f"Best config for field comparison (mean R2): {desired:03d}")
            scores_json = {
                "best_config_id": int(desired),
                "scores": {
                    str(cid): {k: float(v) for k, v in config_scores[cid].items()}
                    for cid in config_scores
                },
            }
            with open(os.path.join(out_dir, "best_512_config_r2.json"), "w") as f:
                json.dump(scores_json, f, indent=2)
        else:
            desired = a.eval_config_id if a.eval_config_id is not None else test_ds.config_ids[0]
        if not a.parity_overall_256_only:
            self._save_field_comparisons(model, test_ds, desired, out_dir, bounds)
        self._save_overall_parity_256(
            model, cfg, norm, out_dir, batch_size, num_workers,
            a.max_samples_per_config, a.seed, rebuild_cache=a.rebuild_parity_cache)

    @staticmethod
    def plot_losses(history, path):
        ensure_plot_style()
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        axes = np.asarray(axes)
        if "train_phi" in history and "train_u_total" in history:
            epochs = np.arange(1, len(history["train_phi"]) + 1)
            axes[0].plot(epochs, history["train_phi"], color="darkblue", label="Training set")
            if history.get("test_phi"):
                axes[0].plot(epochs, history["test_phi"], color="tab:red", linestyle="--", label="Testing set")
            axes[0].set_xlabel("Epoch", fontsize=15)
            axes[0].set_ylabel(r"$\mathcal{L}(\phi')$", fontsize=15)
            axes[0].set_yscale("log")
            axes[0].tick_params(axis="both", labelsize=15)
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(fontsize=15)

            for key, color, label, ls in (
                    ("train_ux", "darkblue", r"Train $u_x$", "-"),
                    ("test_ux", "tab:red", r"Test $u_x$", "--")):
                if key in history and history[key]:
                    axes[1].plot(epochs, history[key], color=color, linestyle=ls, label=label)
            axes[1].set_xlabel("Epoch", fontsize=15)
            axes[1].set_ylabel(r"$\mathcal{L}(u_x')$", fontsize=15)
            axes[1].set_yscale("log")
            axes[1].tick_params(axis="both", labelsize=15)
            axes[1].grid(True, alpha=0.3)

            for key, color, label, ls in (
                    ("train_uy", "darkblue", r"Train $u_y$", "-"),
                    ("test_uy", "tab:red", r"Test $u_y$", "--")):
                if key in history and history[key]:
                    axes[2].plot(epochs, history[key], color=color, linestyle=ls, label=label)
            axes[2].set_xlabel("Epoch", fontsize=15)
            axes[2].set_ylabel(r"$\mathcal{L}(u_y')$", fontsize=15)
            axes[2].set_yscale("log")
            axes[2].tick_params(axis="both", labelsize=15)
            axes[2].grid(True, alpha=0.3)
        else:
            # Backward-compatible plotting for legacy train_losses.json files.
            epochs = np.arange(1, len(history["train_total"]) + 1)
            axes[0].plot(epochs, history["train_total"], color="darkblue", label="Train")
            if history.get("test_total"):
                axes[0].plot(epochs, history["test_total"], color="tab:red", linestyle="--", label="Test")
            axes[0].set_xlabel("Epoch", fontsize=15)
            axes[0].set_ylabel(r"$\mathcal{L}(\phi')$", fontsize=15)
            axes[0].set_yscale("log")
            axes[0].tick_params(axis="both", labelsize=15)
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(fontsize=15)

            if "train_ux" in history and history["train_ux"]:
                axes[1].plot(epochs, history["train_ux"], color="darkblue", label=r"Train $u_x$")
            if "test_ux" in history and history["test_ux"]:
                axes[1].plot(epochs, history["test_ux"], color="tab:red", linestyle="--", label=r"Test $u_x$")
            axes[1].set_xlabel("Epoch", fontsize=15)
            axes[1].set_ylabel(r"$\mathcal{L}(u_x')$", fontsize=15)
            axes[1].set_yscale("log")
            axes[1].tick_params(axis="both", labelsize=15)
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(fontsize=15)

            if "train_uy" in history and history["train_uy"]:
                axes[2].plot(epochs, history["train_uy"], color="darkblue", label=r"Train $u_y$")
            if "test_uy" in history and history["test_uy"]:
                axes[2].plot(epochs, history["test_uy"], color="tab:red", linestyle="--", label=r"Test $u_y$")
            axes[2].set_xlabel("Epoch", fontsize=15)
            axes[2].set_ylabel(r"$\mathcal{L}(u_y')$", fontsize=15)
            axes[2].set_yscale("log")
            axes[2].tick_params(axis="both", labelsize=15)
            axes[2].grid(True, alpha=0.3)
            axes[2].legend(fontsize=15)

            # Keep compatibility with files that only store test channels.
            for key, color, label in (("test_phi", "tab:red", r"Test $\phi'$"),
                                      ("test_ux", "tab:red", r"Test $u_x$"),
                                      ("test_uy", "tab:red", r"Test $u_y$")):
                if key in history and history[key]:
                    if key == "test_phi":
                        axes[0].plot(epochs, history[key], color=color, linestyle="--", label=label)
                        axes[0].legend(fontsize=15)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)

    @staticmethod
    def _compute_r2(target, pred):
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        pred = np.asarray(pred, dtype=np.float64).reshape(-1)
        ss_res = float(np.sum((target - pred) ** 2))
        ss_tot = float(np.sum((target - np.mean(target)) ** 2)) + 1e-12
        return 1.0 - ss_res / ss_tot

    @staticmethod
    def _subsample_parity_xy(target, pred, max_points=250000, seed=123):
        target = np.asarray(target).reshape(-1)
        pred = np.asarray(pred).reshape(-1)
        if target.size <= max_points:
            return target, pred
        rng = np.random.default_rng(seed)
        idx = rng.choice(target.size, size=max_points, replace=False)
        return target[idx], pred[idx]

    @staticmethod
    def plot_parity(targets, predictions, channel, label, path):
        ensure_plot_style()
        target = targets[:, channel].reshape(-1)
        pred = predictions[:, channel].reshape(-1)
        r2 = PhaseDispTrainer._compute_r2(target, pred)
        target, pred = PhaseDispTrainer._subsample_parity_xy(target, pred)
        mn, mx = float(min(target.min(), pred.min())), float(max(target.max(), pred.max()))
        pad = 0.02 * (mx - mn) if mx > mn else 0.01
        lo, hi = mn - pad, mx + pad
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(target, pred, s=6, alpha=0.1, color="darkblue", rasterized=True,
                   label=rf"$R^2={r2:.2f}$")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, label="Perfect")
        ax.set_xlabel(rf"Ground truth {label}", fontsize=15)
        ax.set_ylabel(rf"Predicted {label}", fontsize=15)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="both", labelsize=15)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=15)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)

    @staticmethod
    def plot_parity_overall(train_splits, test_splits, path, max_points=250000):
        """One figure with phi, u_x, u_y parity panels; train and test with R² in legend."""
        ensure_plot_style()
        panels = (
            ("phi", r"$\phi$"),
            ("ux", r"$u_x$ [mm]"),
            ("uy", r"$u_y$ [mm]"),
        )
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5))
        for ax, (key, label) in zip(axes, panels):
            t_tr, p_tr = train_splits[key]
            t_te, p_te = test_splits[key]
            r2_tr = PhaseDispTrainer._compute_r2(t_tr, p_tr)
            r2_te = PhaseDispTrainer._compute_r2(t_te, p_te)
            t_tr_p, p_tr_p = PhaseDispTrainer._subsample_parity_xy(t_tr, p_tr, max_points)
            t_te_p, p_te_p = PhaseDispTrainer._subsample_parity_xy(t_te, p_te, max_points)
            mn = float(min(t_tr_p.min(), p_tr_p.min(), t_te_p.min(), p_te_p.min()))
            mx = float(max(t_tr_p.max(), p_tr_p.max(), t_te_p.max(), p_te_p.max()))
            pad = 0.02 * (mx - mn) if mx > mn else 0.01
            lo, hi = mn - pad, mx + pad
            ax.scatter(t_tr_p, p_tr_p, s=6, alpha=0.1, color="darkblue", rasterized=True,
                       label=rf"Train $R^2={r2_tr:.2f}$")
            ax.scatter(t_te_p, p_te_p, s=6, alpha=0.1, color="tab:red", rasterized=True,
                       label=rf"Test $R^2={r2_te:.2f}$")
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=2, label="Perfect")
            ax.set_xlabel(rf"Ground truth {label}", fontsize=15)
            ax.set_ylabel(rf"Predicted {label}", fontsize=15)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(axis="both", labelsize=15)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=15)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)

    @staticmethod
    def _despeckle_zero_crossing_artifacts(field, max_component_size=10, n_passes=3,
                                           sigma_factor=3.0, abs_floor_rel=0.01):
        """Remove isolated impulse-like speckles while preserving crack lines."""
        arr = np.asarray(field, dtype=np.float32).copy()
        if not np.isfinite(arr).all():
            finite = np.isfinite(arr)
            fill = float(np.nanmedian(arr[finite])) if finite.any() else 0.0
            arr[~finite] = fill
        span = float(arr.max() - arr.min())
        if span <= 0.0:
            return arr
        abs_floor = max(float(abs_floor_rel) * span, 1e-12)

        def _small_components(mask, max_size):
            H, W = mask.shape
            visited = np.zeros_like(mask, dtype=bool)
            out = np.zeros_like(mask, dtype=bool)
            for i in range(1, H - 1):
                for j in range(1, W - 1):
                    if not mask[i, j] or visited[i, j]:
                        continue
                    stack = [(i, j)]
                    comp = []
                    visited[i, j] = True
                    while stack:
                        y, x = stack.pop()
                        comp.append((y, x))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy == 0 and dx == 0:
                                    continue
                                ny, nx = y + dy, x + dx
                                if not (1 <= ny < H - 1 and 1 <= nx < W - 1):
                                    continue
                                if mask[ny, nx] and not visited[ny, nx]:
                                    visited[ny, nx] = True
                                    stack.append((ny, nx))
                    if len(comp) <= max_size:
                        for y, x in comp:
                            out[y, x] = True
            return out

        passes = max(int(n_passes), 1)
        for _ in range(passes):
            p = np.pad(arr, 1, mode="edge")
            neighbors = np.stack([
                p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                p[1:-1, :-2],             p[1:-1, 2:],
                p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
            ], axis=0)
            neigh_median = np.median(neighbors, axis=0)
            neigh_mad = np.median(np.abs(neighbors - neigh_median[None]), axis=0)
            robust_sigma = 1.4826 * neigh_mad
            candidate = np.abs(arr - neigh_median) >= (float(sigma_factor) * robust_sigma + abs_floor)
            candidate[[0, -1], :] = False
            candidate[:, [0, -1]] = False
            mask = _small_components(candidate, max_size=max(int(max_component_size), 1))
            if not np.any(mask):
                break
            arr[mask] = neigh_median[mask]
        return arr

    @staticmethod
    def _row_color_limits(truths, preds, row1_color, row2_color):
        """Per-row symmetric color limits for field-comparison plots.

        Each row uses ``±max(|values|)`` from its own data so both rows get equal
        blue–white–red richness. Pair with ``TwoSlopeNorm`` in
        :meth:`plot_field_comparison` to keep zero at white.

        Modes:
          - ``sym_truth``: row 1 from ground-truth magnitudes.
          - ``sym_pred``: row 2 from predicted magnitudes.
        """
        truths = np.asarray(truths)
        preds = np.asarray(preds)
        if row1_color == "sym_truth":
            vmin_top, vmax_top = PhaseDispTrainer._sym_range(truths)
        else:
            raise ValueError(f"Unknown row1_color={row1_color!r}")

        if row2_color == "sym_pred":
            vmin_bot, vmax_bot = PhaseDispTrainer._sym_range(preds)
        else:
            raise ValueError(f"Unknown row2_color={row2_color!r}")
        return vmin_top, vmax_top, vmin_bot, vmax_bot

    @staticmethod
    def plot_field_comparison(truths, preds, label, cbar_label, path,
                              vmin=None, vmax=None, cmap="seismic",
                              remove_white_speckles=False,
                              row1_color=None, row2_color=None,
                              row2_value_offset=0.0,
                              row2_limits=None, row2_vcenter=None):
        ensure_plot_style()
        truths, preds = np.asarray(truths), np.asarray(preds)
        assert truths.shape == preds.shape, "truths and preds must have identical shapes"
        if remove_white_speckles:
            # For displacement display, clean both rows so no isolated white speckles remain.
            truths = np.stack(
                [PhaseDispTrainer._despeckle_zero_crossing_artifacts(t) for t in truths], axis=0)
            preds = np.stack(
                [PhaseDispTrainer._despeckle_zero_crossing_artifacts(p) for p in preds], axis=0)
            interpolation = "bilinear"
        else:
            interpolation = "nearest"
        n_cols = truths.shape[0]
        H, W = truths.shape[-2], truths.shape[-1]
        per_row = row1_color is not None and row2_color is not None
        if per_row:
            vmin_top, vmax_top, vmin_bot, vmax_bot = PhaseDispTrainer._row_color_limits(
                truths, preds, row1_color, row2_color)
            if row2_limits is not None:
                vmin_bot, vmax_bot = float(row2_limits[0]), float(row2_limits[1])
        else:
            if vmin is None:
                vmin = float(min(truths.min(), preds.min()))
            if vmax is None:
                vmax = float(max(truths.max(), preds.max()))
                if vmax <= vmin:
                    vmax = vmin + 1.0
            vmin_top = vmin_bot = vmin
            vmax_top = vmax_bot = vmax

        def _norm_for(vmin_, vmax_, vcenter=None):
            vc = 0.0 if vcenter is None else float(vcenter)
            if vmin_ < vc < vmax_:
                return mcolors.TwoSlopeNorm(vmin=vmin_, vcenter=vc, vmax=vmax_)
            return mcolors.Normalize(vmin=vmin_, vmax=vmax_)

        norm_top = _norm_for(vmin_top, vmax_top) if per_row else None
        norm_bot = (_norm_for(vmin_bot, vmax_bot, row2_vcenter) if per_row else None)
        row2_offset = float(row2_value_offset)
        fig, axes = plt.subplots(2, n_cols, figsize=(2.2 * n_cols + 1.6, 4.6))
        fig.subplots_adjust(left=0.11, right=0.86, top=0.92, bottom=0.11,
                            wspace=0.05, hspace=0.04)
        if n_cols == 1:
            axes = axes.reshape(2, 1)
        ims_top, ims_bot = [], []
        for j in range(n_cols):
            ax_t, ax_p = axes[0, j], axes[1, j]
            if per_row:
                ims_top.append(ax_t.imshow(truths[j], cmap=cmap, origin="lower",
                                           norm=norm_top, aspect="equal",
                                           extent=(0, W, 0, H), interpolation=interpolation))
                pred_row = preds[j] + row2_offset if row2_offset else preds[j]
                ims_bot.append(ax_p.imshow(pred_row, cmap=cmap, origin="lower",
                                           norm=norm_bot, aspect="equal",
                                           extent=(0, W, 0, H), interpolation=interpolation))
            else:
                ims_top.append(ax_t.imshow(truths[j], cmap=cmap, origin="lower",
                                           vmin=vmin_top, vmax=vmax_top, aspect="equal",
                                           extent=(0, W, 0, H), interpolation=interpolation))
                ims_bot.append(ax_p.imshow(preds[j], cmap=cmap, origin="lower",
                                           vmin=vmin_bot, vmax=vmax_bot, aspect="equal",
                                           extent=(0, W, 0, H), interpolation=interpolation))
        for j in range(n_cols):
            ax_t, ax_p = axes[0, j], axes[1, j]
            ax_t.set_xticks([0, W]); ax_p.set_xticks([0, W])
            ax_t.set_yticks([0, H]); ax_p.set_yticks([0, H])
            ax_t.xaxis.tick_top(); ax_t.xaxis.set_label_position("top")
            ax_t.tick_params(axis="x", which="both", top=True, bottom=False,
                             labeltop=True, labelbottom=False, labelsize=15)
            ax_p.tick_params(axis="x", which="both", top=False, bottom=True,
                             labeltop=False, labelbottom=False, labelsize=15)
            ax_t.tick_params(axis="y", labelleft=False)
            ax_p.tick_params(axis="y", labelleft=False)
            if j == 0:
                ax_t.set_ylabel(r"$\mathbb{N}_y$", fontsize=15)
                ax_p.set_ylabel(r"$\mathbb{N}_y$", fontsize=15)
            ax_p.set_xlabel(r"$\mathbb{N}_x$", fontsize=15)
        axes[0, 0].text(-0.32, 0.5, rf"Ground truth {label}", transform=axes[0, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=15)
        axes[1, 0].text(-0.32, 0.5, rf"Predicted {label}", transform=axes[1, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=15)

        def add_cbar(ax_row, im, shrink=0.75):
            pos = ax_row.get_position()
            h = pos.height * shrink
            y0 = pos.y0 + (pos.height - h) / 2.0
            cax = fig.add_axes([pos.x1 + 0.012, y0, 0.014, h])
            cbar = fig.colorbar(im, cax=cax)
            cbar.set_label(cbar_label, fontsize=15)
            cbar.ax.tick_params(labelsize=15)

        add_cbar(axes[0, -1], ims_top[-1])
        add_cbar(axes[1, -1], ims_bot[-1])
        fig.savefig(path, dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train three ConvGRU networks for phi, ux, and uy prediction."
    )
    parser.add_argument("--data_root", type=str, default=None, help="Required for training. In --plot_only, overrides train_config.json data_root when provided.")
    parser.add_argument("--output_dir", type=str, default="./results_convgru")
    parser.add_argument("--train_first_config", type=int, default=1)
    parser.add_argument("--train_last_config", type=int, default=50)
    parser.add_argument("--test_first_config", type=int, default=51)
    parser.add_argument("--test_last_config", type=int, default=55)
    parser.add_argument("--train_config_ids", type=str, default="",
                        help="Optional comma-separated explicit train config IDs. Overrides train_first/last.")
    parser.add_argument("--test_config_ids", type=str, default="",
                        help="Optional comma-separated explicit test config IDs. Overrides test_first/last.")
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--sensor_n", type=int, default=32)
    parser.add_argument("--hidden_channels", type=int, default=32)
    parser.add_argument("--disp_model", type=str, default="convgru3nn", help="Legacy flag; displacement uses ConvGRU ux/uy backbone.")
    parser.add_argument("--use_fno_refiner", action="store_true", help="Enable optional FNO2D residual refiner on [ux,uy,phi].")
    parser.add_argument("--fno_refiner_scale", type=float, default=0.1, help="Residual scale for optional FNO refiner.")
    parser.add_argument("--fno_width", type=int, default=48, help="Hidden width for optional FNO refiner.")
    parser.add_argument("--fno_modes_x", type=int, default=16, help="Fourier modes in x for optional FNO refiner.")
    parser.add_argument("--fno_modes_y", type=int, default=16, help="Fourier modes in y for optional FNO refiner.")
    parser.add_argument("--pod_rank", type=int, default=32, help="Legacy flag (ignored).")
    parser.add_argument("--pod_hidden_channels", type=int, default=64, help="Legacy flag (ignored).")
    parser.add_argument("--pod_max_snapshots", type=int, default=512, help="Legacy flag (ignored).")
    parser.add_argument("--lambda_coeff", type=float, default=0.0, help="Legacy flag (ignored).")
    parser.add_argument("--use_disp_residual", action="store_true", help="Legacy flag (ignored).")
    parser.add_argument("--residual_hidden_channels", type=int, default=32, help="Legacy flag (ignored).")
    parser.add_argument("--residual_scale", type=float, default=0.1, help="Legacy flag (ignored).")
    parser.add_argument("--lambda_phys", type=float, default=0.0, help="Weight for Navier-Lame residual physics loss on displacement.")
    parser.add_argument("--phys_mask_from", type=str, default="target_phi", choices=("target_phi", "pred_phi"),
                        help="Source phase field used to mask intact region for physics loss.")
    parser.add_argument("--lambda_param", type=float, default=1.0e6, help="Lamé lambda used in physics loss.")
    parser.add_argument("--mu_param", type=float, default=1.0e6, help="Lamé mu used in physics loss.")
    parser.add_argument("--domain_length_x", type=float, default=1.0, help="Physical domain length in x for FD derivatives.")
    parser.add_argument("--domain_length_y", type=float, default=1.0, help="Physical domain length in y for FD derivatives.")
    parser.add_argument("--mask_threshold", type=float, default=1.5)
    parser.add_argument("--mask_type", type=str, default="hard", choices=("hard", "sigmoid", "bandlinear"))
    parser.add_argument("--mask_softness", type=float, default=0.05)
    parser.add_argument("--interface_band", type=float, default=0.05)
    parser.add_argument("--interface_weight", type=float, default=2.0)
    parser.add_argument("--fracture_zero_weight", type=float, default=0.1)
    parser.add_argument("--schedule_mode", type=str, default="joint", choices=("joint", "phi_then_disp"))
    parser.add_argument("--phi_stage_epochs", type=int, default=30)
    parser.add_argument("--disp_stage_epochs", type=int, default=60)
    parser.add_argument("--finetune_epochs", type=int, default=10)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--cache_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--phase_weight", type=float, default=1.0, help="Legacy flag (unused): phi NN is optimised separately.")
    parser.add_argument("--disp_weight", type=float, default=1e-4, help="Legacy flag (unused): displacement NN is optimised separately.")
    parser.add_argument("--train_image_sizes", type=str, default="", help="Comma-separated even resolutions for multi-scale training, e.g. '128,256,512'.")
    parser.add_argument("--plot_only", action="store_true", help="Skip training; regenerate diagnostic plots from saved artifacts.")
    parser.add_argument("--eval_config_id", type=int, default=None, help="Test simulation config_id used for the field-comparison plots.")
    parser.add_argument("--pick_best_eval_config", action="store_true",
                        help="Score every config in the test set by mean R2 (phi, ux, uy) and plot the best.")
    parser.add_argument("--parity_overall_256_only", action="store_true",
                        help="In plot_only, regenerate only parity_plot_overall.png from saved 256 data_root.")
    parser.add_argument("--rebuild_parity_cache", action="store_true",
                        help="Re-run inference and refresh parity_overall_256_cache.npz (slow; default uses cache).")
    parser.add_argument("--max_samples_per_config", type=int, default=0,
                        help="Optional cap on number of test samples per config in plot_only mode (0 means use all).")
    args = parser.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    trainer = PhaseDispTrainer(args)
    if args.plot_only:
        trainer.plot_only()
    else:
        trainer.fit()

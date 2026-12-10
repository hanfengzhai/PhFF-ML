"""Phase-field + displacement dataset for ConvGRU training."""
import os
import re
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm

PHASE_SHIFT = 1.0
U_NORM_HALF_RANGE = 0.5
U_NORM_MIDPOINT = 1.5
U_MAG_INPUT_SCALE = 50.0


def normalise_disp(u, u_max):
    return np.clip(u / u_max, -1.0, 1.0) * U_NORM_HALF_RANGE + U_NORM_MIDPOINT


class PhaseDispDataset(Dataset):
    """Dataset for joint phi + displacement next-step prediction.

    x_phi  : (seq_len + 1, 2, H, W)  channel 0 sparse |u|, channel 1 shifted phi'
                                       (the last/current step has channel 1 zeroed).
    x_disp : (seq_len + 1, 3, H, W)  channels [u_x_norm, u_y_norm, shifted phi']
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
            data_root, first_config, last_config, config_ids=self.requested_config_ids)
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

    def config_num_steps(self, cfg_idx):
        """Number of available simulation steps T for a given config index."""
        phase, _, _, _, _ = self._load_config(self.config_dirs[cfg_idx])
        return int(phase.shape[0])

    def __getitem__(self, idx):
        cfg_idx, k = self.samples[idx]
        return self.build_sample(cfg_idx, k)

    def build_sample(self, cfg_idx, k):
        """Build a single (x_phi, x_disp, y, u_step_scale) sample for an arbitrary (cfg_idx, k).

        Mirrors the layout produced by ``__getitem__`` but does not require the
        (cfg_idx, k) pair to be present in ``self.samples`` (used to roll the full
        time series for evolution diagnostics even when samples are subsampled).
        """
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
            disp = u_norm[start_k:] * solid_mask + U_NORM_MIDPOINT * (1.0 - solid_mask)
            snapshots.append(disp.astype(np.float32))
        if not snapshots:
            return np.empty((0, 2, self.H, self.W), dtype=np.float32)
        return np.concatenate(snapshots, axis=0)

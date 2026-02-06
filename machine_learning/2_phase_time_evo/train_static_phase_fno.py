import os, sys, argparse, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
try:
    from src.data_processing import plotting_params
    plt.rcParams.update(plotting_params)
except ImportError:
    pass

# Phase field convention: raw [0,1] (0=intact, 1=cracked) -> inverted phi = 2.0 - phi_raw.
# So phi in [1,2]: intact=2, crack/damaged=1. Crack mask: (phi < crack_thresh).
DELTA_EPS = 1e-3  # default grow mask threshold


def _tv_loss(x: torch.Tensor) -> torch.Tensor:
    """Total variation loss for smoothness (optional). x: (B,1,H,W)"""
    dx = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
    dy = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
    return dx + dy


def _front_map_from_phi(phi_final, eps=1e-8, front_clip=5.0):
    """
    Crack-front indicator: |∇phi_final| via finite differences, normalize per-sample, clamp.
    phi_final: (B,1,H,W)
    """
    gx = phi_final[:, :, 1:, :] - phi_final[:, :, :-1, :]
    gy = phi_final[:, :, :, 1:] - phi_final[:, :, :, :-1]
    gx = F.pad(gx, (0, 0, 0, 1), mode="replicate")
    gy = F.pad(gy, (0, 1, 0, 0), mode="replicate")
    grad_mag = torch.sqrt(gx ** 2 + gy ** 2 + eps)
    denom = grad_mag.mean(dim=(2, 3), keepdim=True) + eps
    front_map = grad_mag / denom
    front_map = torch.clamp(front_map, 0.0, front_clip)
    return front_map


def composite_fracture_loss(
    delta_logits,
    delta_pred,
    delta_gt,
    phi_final,
    phi_init,
    w_grow=200.0,
    w_front=5.0,
    lambda_neg=0.0,
    cls_weight=1.0,
    delta_eps=1e-3,
    eps=1e-8,
    front_clip=5.0,
    # new controls
    use_focus_reg=True,
    focus_front_thresh=0.2,
    focus_bg_factor=0.1,
    posw_clip=(1.0, 1000.0),
):
    """
    Growth-dominated composite loss:
    - grow_mask = (delta_gt > delta_eps)
    - front_map from |∇phi_final|
    - loss_reg: weighted |delta_pred - delta_gt| with optional focus downweighting on far background
    - loss_neg: mean(delta_pred on non_grow) to suppress FP (schedule recommended)
    - loss_cls: BCEWithLogits(delta_logits, grow_mask) with per-batch pos_weight for class imbalance
    """
    grow_mask = (delta_gt > delta_eps).float()
    non_grow = 1.0 - grow_mask
    front_map = _front_map_from_phi(phi_final, eps=eps, front_clip=front_clip)

    # --- Regression term (L1) ---
    w_reg = 1.0 + w_grow * grow_mask + w_front * front_map

    if use_focus_reg:
        # focus on (growth) + (front band); downweight vast background
        focus = torch.clamp(grow_mask + (front_map > focus_front_thresh).float(), 0.0, 1.0)
        w_reg = w_reg * (focus_bg_factor + (1.0 - focus_bg_factor) * focus)

    loss_reg = (w_reg * torch.abs(delta_pred - delta_gt)).sum() / (w_reg.sum() + eps)

    # --- Negative penalty (FP suppression) ---
    loss_neg = (non_grow * delta_pred).sum() / (non_grow.sum() + eps)

    # --- Classification term with pos_weight to avoid "all background" collapse ---
    y = grow_mask
    pos = y.sum()
    neg = y.numel() - pos
    pos_weight = (neg / (pos + eps)).clamp(posw_clip[0], posw_clip[1])

    bce = F.binary_cross_entropy_with_logits(
        delta_logits,
        y,
        reduction="none",
        pos_weight=pos_weight
    )
    w_cls = 1.0 + w_front * front_map
    loss_cls = (w_cls * bce).sum() / (w_cls.sum() + eps)

    loss_total = loss_reg + lambda_neg * loss_neg + cls_weight * loss_cls

    return loss_total, {
        "loss_reg": float(loss_reg.detach().cpu()),
        "loss_neg": float(loss_neg.detach().cpu()),
        "loss_cls": float(loss_cls.detach().cpu()),
        "pos_weight": float(pos_weight.detach().cpu()),
        "delta_gt_mass": float(delta_gt.mean().detach().cpu()),
        "delta_pred_mass": float(delta_pred.mean().detach().cpu()),
        "pos_frac": float(grow_mask.mean().detach().cpu()),
    }


def grow_mask_iou_dice_mae_fp(delta_pred, delta_gt, delta_eps=1e-3, pred_thresh=0.3, eps=1e-8):
    """IoU/Dice on grow_mask; MAE on delta restricted to grow_mask; FP rate on non-grow.
    grow_gt = (delta_gt > delta_eps); grow_pred = (delta_pred > pred_thresh)."""
    grow_gt = (delta_gt > delta_eps).float()
    grow_pred = (delta_pred > pred_thresh).float()
    non_grow = 1.0 - grow_gt
    inter = (grow_pred * grow_gt).sum()
    union = grow_pred.sum() + grow_gt.sum() - inter
    iou = (inter / (union + eps)).item()
    dice = (2 * inter / (grow_pred.sum() + grow_gt.sum() + eps)).item()
    if grow_gt.sum() > 0:
        mae_grow = (grow_gt * torch.abs(delta_pred - delta_gt)).sum() / (grow_gt.sum() + eps)
        mae_grow = mae_grow.item()
    else:
        mae_grow = 0.0
    if non_grow.sum() > 0:
        fp_rate = (non_grow * grow_pred).sum() / (non_grow.sum() + eps)
        fp_rate = fp_rate.item()
    else:
        fp_rate = 0.0
    return iou, dice, mae_grow, fp_rate


def crack_iou_dice(phi_pred, phi_final, crack_thresh=1.5, eps=1e-8):
    """Crack mask: phi < crack_thresh (crack/damaged = low phi in [1,2])."""
    pred_mask = (phi_pred < crack_thresh).float()
    gt_mask = (phi_final < crack_thresh).float()
    inter = (pred_mask * gt_mask).sum()
    union = pred_mask.sum() + gt_mask.sum() - inter
    iou = (inter / (union + eps)).item()
    dice = (2 * inter / (pred_mask.sum() + gt_mask.sum() + eps)).item()
    return iou, dice


def _collate_static(batch):
    """Collate (phi_init, phi_final, aux_list) with optional aux frames."""
    phi_inits = torch.stack([b[0] for b in batch])
    phi_finals = torch.stack([b[1] for b in batch])
    aux_list = [b[2] for b in batch]
    if all(a is None for a in aux_list):
        return phi_inits, phi_finals, None
    aux_batch = torch.stack([torch.stack(s) for s in aux_list])  # (B, K, 1, H, W)
    return phi_inits, phi_finals, aux_batch


class _SmokeTestDataset(Dataset):
    """Fake static dataset for smoke test: phi in [1,2], no pth files."""

    def __init__(self, num_samples=16, image_size=64):
        self.num_samples = num_samples
        self.image_size = image_size
        rng = np.random.default_rng(42)

        self.phi_inits = torch.from_numpy(
            rng.uniform(1.2, 2.0, (num_samples, 1, image_size, image_size)).astype(np.float32)
        )
        # Create sparse "growth" by subtracting random localized blobs
        delta = rng.uniform(0.0, 0.5, (num_samples, 1, image_size, image_size)).astype(np.float32)
        delta = torch.from_numpy(delta)
        self.phi_finals = torch.clamp(self.phi_inits - delta, min=1.0, max=2.0)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, i):
        return self.phi_inits[i], self.phi_finals[i], None


class StaticPhaseFieldPTHDataset(Dataset):
    """
    Static dataset: maps initial phase field to final phase field.
    Each sample is (phi_init, phi_final) or (phi_init, phi_final, phi_aux_list).
    Phase fields are scaled to [1, 2] via inversion: phi = 2.0 - phi_raw.
    """
    def __init__(self, data_root, config_names, image_size=256, aux_frames=0):
        self.data_root = data_root
        self.config_names = config_names
        self.image_size = image_size
        self.aux_frames = aux_frames
        self.samples = []

        print(f"Building static dataset from {len(config_names)} configurations (aux_frames={aux_frames})...")
        skipped = []

        for cfg in tqdm(config_names, desc="Configs"):
            pth_path = os.path.join(data_root, cfg, "phase_evolution.pth")
            if not os.path.exists(pth_path):
                skipped.append((cfg, "missing phase_evolution.pth"))
                continue
            try:
                # Robust load across PyTorch versions
                phase_data = torch.load(pth_path, map_location="cpu")
                if isinstance(phase_data, torch.Tensor) and phase_data.ndim == 3:
                    T, H, W = phase_data.shape
                else:
                    skipped.append((cfg, f"unexpected type/shape: {type(phase_data)}"))
                    continue

                phi_init_raw = phase_data[0].float().clamp(0.0, 1.0)
                phi_final_raw = phase_data[-1].float().clamp(0.0, 1.0)

                if H != image_size or W != image_size:
                    phi_stack = torch.stack([phi_init_raw, phi_final_raw], dim=0).unsqueeze(1)
                    phi_resized = F.interpolate(
                        phi_stack,
                        size=(image_size, image_size),
                        mode="bilinear",
                        align_corners=False
                    ).squeeze(1)
                    phi_init_raw, phi_final_raw = phi_resized[0], phi_resized[1]

                # Invert and scale: phi = 2.0 - phi_raw (intact=2, crack=1)
                phi_init = (2.0 - phi_init_raw).unsqueeze(0)   # (1,H,W)
                phi_final = (2.0 - phi_final_raw).unsqueeze(0)

                if aux_frames > 0 and T >= aux_frames + 2:
                    indices = np.linspace(1, T - 2, aux_frames, dtype=int)
                    phi_aux_list = []
                    for ii in indices:
                        aux_raw = phase_data[ii].float().clamp(0.0, 1.0)
                        if aux_raw.shape[0] != image_size or aux_raw.shape[1] != image_size:
                            aux_raw = F.interpolate(
                                aux_raw.unsqueeze(0).unsqueeze(0),
                                size=(image_size, image_size),
                                mode="bilinear",
                                align_corners=False
                            ).squeeze(0).squeeze(0)
                        phi_aux_list.append((2.0 - aux_raw).unsqueeze(0))
                    self.samples.append((phi_init, phi_final, phi_aux_list))
                else:
                    self.samples.append((phi_init, phi_final, None))

            except Exception as e:
                skipped.append((cfg, f"error loading PTH: {e}"))

        print(f"✓ Static samples: {len(self.samples)} (phi in [1,2])")
        if skipped:
            print(f"⚠ Skipped {len(skipped)} configs:")
            for cfg, reason in skipped[:10]:
                print(f"   - {cfg}: {reason}")
            if len(skipped) > 10:
                print(f"   ... and {len(skipped) - 10} more")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class SpectralConv2d(nn.Module):
    """
    2D Fourier layer. FFT -> multiply low modes -> iFFT.
    """
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1 / (in_channels * out_channels)
        self.weight_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weight_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))

    def compl_mul2d(self, input, weight_real, weight_imag):
        B, in_c, H, Wc = input.shape
        out_c = weight_real.shape[1]
        modes1 = min(self.modes1, H)
        modes2 = min(self.modes2, Wc)
        out = torch.zeros(B, out_c, H, Wc, dtype=input.dtype, device=input.device)

        input_low = input[:, :, :modes1, :modes2]
        wr = weight_real[:, :, :modes1, :modes2]
        wi = weight_imag[:, :, :modes1, :modes2]
        out_low = torch.einsum("bixy,ioxy->boxy", input_low, wr + 1j * wi)
        out[:, :, :modes1, :modes2] = out_low
        return out

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))
        out_ft = self.compl_mul2d(x_ft, self.weight_real, self.weight_imag)
        x_out = torch.fft.irfft2(out_ft, s=(H, W), dim=(-2, -1))
        return x_out


class FNO2d(nn.Module):
    """
    2D FNO: (phi_init, x, y) -> delta_logits (B,1,H,W).
    Trainer: delta_pred = sigmoid(delta_logits), phi_pred = clamp(phi_init - delta_pred, 1, 2).
    """
    def __init__(self, modes1=16, modes2=16, width=64, in_channels=3, out_channels=1, n_layers=4):
        super().__init__()
        self.fc_in = nn.Linear(in_channels, width)
        self.spectral_convs = nn.ModuleList([SpectralConv2d(width, width, modes1, modes2) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.fc_out1 = nn.Linear(width, width)
        self.fc_out2 = nn.Linear(width, out_channels)
        self.activation = nn.GELU()

    def forward(self, x):
        # x: (B,H,W,C)
        x = self.fc_in(x)           # (B,H,W,width)
        x = x.permute(0, 3, 1, 2)   # (B,width,H,W)
        for spec, w in zip(self.spectral_convs, self.ws):
            x = self.activation(spec(x) + w(x))
        x = x.permute(0, 2, 3, 1)   # (B,H,W,width)
        x = self.activation(self.fc_out1(x))
        x = self.fc_out2(x)         # (B,H,W,1)
        x = x.permute(0, 3, 1, 2)   # (B,1,H,W)
        return x


class StaticFNOTrainer:
    def __init__(
        self,
        model,
        train_loader,
        test_loader,
        output_dir,
        device="cuda",
        log_every=10,
        w_grow=200.0,
        w_front=5.0,
        lambda_neg=0.5,
        cls_weight=1.0,
        crack_thresh=1.5,
        delta_eps=1e-3,
        delta_pred_thresh=0.3,
        aux_weight=0.3,
        tv_weight=0.0,
        # NEW: lambda_neg schedule to avoid early collapse
        lambda_neg_warmup=30,
        lambda_neg_ramp=70,
        # NEW: focus regression (downweight far background)
        use_focus_reg=True,
        focus_front_thresh=0.2,
        focus_bg_factor=0.1,
        # NEW: pos_weight clamp for BCE imbalance handling
        posw_clip=(1.0, 1000.0),
        lr=1e-3,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.output_dir = output_dir
        self.device = device
        self.log_every = log_every

        self.w_grow = w_grow
        self.w_front = w_front

        self.lambda_neg_target = float(lambda_neg)
        self.lambda_neg = 0.0  # will be scheduled during training
        self.lambda_neg_warmup = int(lambda_neg_warmup)
        self.lambda_neg_ramp = int(lambda_neg_ramp)

        self.cls_weight = cls_weight
        self.crack_thresh = crack_thresh
        self.delta_eps = delta_eps
        self.delta_pred_thresh = delta_pred_thresh
        self.aux_weight = aux_weight
        self.tv_weight = tv_weight

        self.use_focus_reg = bool(use_focus_reg)
        self.focus_front_thresh = float(focus_front_thresh)
        self.focus_bg_factor = float(focus_bg_factor)
        self.posw_clip = tuple(posw_clip)

        os.makedirs(output_dir, exist_ok=True)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=10
        )

        self.train_losses = []
        self.test_losses = []
        self.train_grow_ious = []
        self.test_grow_ious = []
        self.train_crack_dices = []
        self.test_crack_dices = []
        self.train_delta_pred_mass = []
        self.test_delta_pred_mass = []
        self.train_pos_frac = []
        self.val_pos_frac = []
        self.train_pos_weight = []
        self.val_pos_weight = []

    def _lambda_neg_schedule(self, epoch: int) -> float:
        # 0 for warmup, then linear ramp to target
        if epoch < self.lambda_neg_warmup:
            return 0.0
        if self.lambda_neg_ramp <= 0:
            return self.lambda_neg_target
        t = (epoch - self.lambda_neg_warmup) / max(self.lambda_neg_ramp, 1)
        t = float(np.clip(t, 0.0, 1.0))
        return self.lambda_neg_target * t

    def _make_grid(self, B, H, W, device):
        x = torch.linspace(0, 1, H, device=device)
        y = torch.linspace(0, 1, W, device=device)
        gridx, gridy = torch.meshgrid(x, y, indexing="ij")
        grid = torch.stack((gridx, gridy), dim=-1)  # (H,W,2)
        return grid.unsqueeze(0).expand(B, H, W, 2)

    def _prepare_input(self, phi_init):
        # phi_init: (B,1,H,W) -> (B,H,W,3)
        B, _, H, W = phi_init.shape
        coords = self._make_grid(B, H, W, phi_init.device)
        phi_chan = phi_init.permute(0, 2, 3, 1)
        return torch.cat([phi_chan, coords], dim=-1)

    def train_epoch(self):
        self.model.train()
        epoch = {
            "loss": 0.0, "loss_reg": 0.0, "loss_neg": 0.0, "loss_cls": 0.0,
            "grow_iou": 0.0, "grow_dice": 0.0,
            "crack_iou": 0.0, "crack_dice": 0.0,
            "delta_pred_mass": 0.0, "delta_gt_mass": 0.0,
            "pos_frac": 0.0, "pos_weight": 0.0,
            "loss_tv": 0.0,
        }
        num_batches = 0

        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in pbar:
            phi_init = batch[0].to(self.device)
            phi_final = batch[1].to(self.device)
            phi_aux = batch[2]
            if phi_aux is not None:
                phi_aux = phi_aux.to(self.device)

            # sanity: must be in [1,2]
            if not (phi_init.min() >= 1.0 and phi_init.max() <= 2.0):
                raise ValueError("phi_init must be in [1,2]")
            if not (phi_final.min() >= 1.0 and phi_final.max() <= 2.0):
                raise ValueError("phi_final must be in [1,2]")

            self.optimizer.zero_grad()

            x = self._prepare_input(phi_init)
            delta_gt = torch.clamp(phi_init - phi_final, min=0.0)

            delta_logits = self.model(x)
            delta_pred = torch.sigmoid(delta_logits)
            phi_pred = torch.clamp(phi_init - delta_pred, min=1.0, max=2.0)

            loss, comp = composite_fracture_loss(
                delta_logits, delta_pred, delta_gt, phi_final, phi_init,
                w_grow=self.w_grow, w_front=self.w_front,
                lambda_neg=self.lambda_neg, cls_weight=self.cls_weight,
                delta_eps=self.delta_eps,
                use_focus_reg=self.use_focus_reg,
                focus_front_thresh=self.focus_front_thresh,
                focus_bg_factor=self.focus_bg_factor,
                posw_clip=self.posw_clip,
            )

            # Auxiliary intermediate frames (optional)
            if phi_aux is not None and self.aux_weight > 0:
                K = phi_aux.shape[1]
                # fractions in (0,1)
                s_frac = torch.linspace(0.0, 1.0, K + 2, device=phi_aux.device)[1:-1]
                aux_loss_accum = 0.0
                for k in range(K):
                    # linear interpolation in delta space
                    delta_pred_k = s_frac[k].item() * delta_pred
                    phi_pred_k = torch.clamp(phi_init - delta_pred_k, min=1.0, max=2.0)

                    phi_gt_k = phi_aux[:, k]
                    delta_gt_k = torch.clamp(phi_init - phi_gt_k, min=0.0)

                    # logits consistent with delta_pred_k
                    delta_logits_k = torch.logit(delta_pred_k.clamp(1e-7, 1.0 - 1e-7))
                    l_aux, _ = composite_fracture_loss(
                        delta_logits_k, delta_pred_k, delta_gt_k, phi_gt_k, phi_init,
                        w_grow=self.w_grow, w_front=self.w_front,
                        lambda_neg=self.lambda_neg, cls_weight=self.cls_weight,
                        delta_eps=self.delta_eps,
                        use_focus_reg=self.use_focus_reg,
                        focus_front_thresh=self.focus_front_thresh,
                        focus_bg_factor=self.focus_bg_factor,
                        posw_clip=self.posw_clip,
                    )
                    aux_loss_accum = aux_loss_accum + l_aux
                loss = loss + self.aux_weight * (aux_loss_accum / max(K, 1))

            if self.tv_weight > 0:
                l_tv = _tv_loss(delta_pred)
                loss = loss + self.tv_weight * l_tv
                epoch["loss_tv"] += float(l_tv.detach().cpu())

            if torch.isnan(loss).any() or torch.isinf(loss).any():
                raise RuntimeError("NaN/Inf in loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            grow_iou, grow_dice, _, _ = grow_mask_iou_dice_mae_fp(
                delta_pred.detach(), delta_gt.detach(),
                delta_eps=self.delta_eps, pred_thresh=self.delta_pred_thresh
            )
            crack_iou, crack_dice = crack_iou_dice(
                phi_pred.detach(), phi_final, crack_thresh=self.crack_thresh
            )

            epoch["loss"] += float(loss.detach().cpu())
            epoch["loss_reg"] += comp["loss_reg"]
            epoch["loss_neg"] += comp["loss_neg"]
            epoch["loss_cls"] += comp["loss_cls"]
            epoch["grow_iou"] += grow_iou
            epoch["grow_dice"] += grow_dice
            epoch["crack_iou"] += crack_iou
            epoch["crack_dice"] += crack_dice
            epoch["delta_pred_mass"] += comp["delta_pred_mass"]
            epoch["delta_gt_mass"] += comp["delta_gt_mass"]
            epoch["pos_frac"] += comp["pos_frac"]
            epoch["pos_weight"] += comp["pos_weight"]

            num_batches += 1
            pbar.set_postfix({
                "loss": f"{float(loss.detach().cpu()):.4f}",
                "grow_IoU": f"{grow_iou:.3f}",
                "d_pred": f"{comp['delta_pred_mass']:.3f}",
                "pos%": f"{100.0*comp['pos_frac']:.2f}",
                "pw": f"{comp['pos_weight']:.1f}",
                "lamN": f"{self.lambda_neg:.2f}",
            })

        n = max(num_batches, 1)
        for k in list(epoch.keys()):
            epoch[k] /= n
        # keep compatibility aliases
        epoch["iou"] = epoch["crack_iou"]
        epoch["dice"] = epoch["crack_dice"]
        return epoch

    def validate(self):
        self.model.eval()
        val = {
            "loss": 0.0, "loss_reg": 0.0, "loss_neg": 0.0, "loss_cls": 0.0,
            "grow_iou": 0.0, "grow_dice": 0.0,
            "crack_iou": 0.0, "crack_dice": 0.0,
            "delta_pred_mass": 0.0, "delta_gt_mass": 0.0,
            "pos_frac": 0.0, "pos_weight": 0.0,
        }
        num_batches = 0
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc="Validating", leave=False)
            for batch in pbar:
                phi_init = batch[0].to(self.device)
                phi_final = batch[1].to(self.device)

                x = self._prepare_input(phi_init)
                delta_gt = torch.clamp(phi_init - phi_final, min=0.0)

                delta_logits = self.model(x)
                delta_pred = torch.sigmoid(delta_logits)
                phi_pred = torch.clamp(phi_init - delta_pred, min=1.0, max=2.0)

                loss, comp = composite_fracture_loss(
                    delta_logits, delta_pred, delta_gt, phi_final, phi_init,
                    w_grow=self.w_grow, w_front=self.w_front,
                    lambda_neg=self.lambda_neg, cls_weight=self.cls_weight,
                    delta_eps=self.delta_eps,
                    use_focus_reg=self.use_focus_reg,
                    focus_front_thresh=self.focus_front_thresh,
                    focus_bg_factor=self.focus_bg_factor,
                    posw_clip=self.posw_clip,
                )

                grow_iou, grow_dice, _, _ = grow_mask_iou_dice_mae_fp(
                    delta_pred, delta_gt, delta_eps=self.delta_eps, pred_thresh=self.delta_pred_thresh
                )
                crack_iou, crack_dice = crack_iou_dice(
                    phi_pred, phi_final, crack_thresh=self.crack_thresh
                )

                val["loss"] += float(loss.detach().cpu())
                val["loss_reg"] += comp["loss_reg"]
                val["loss_neg"] += comp["loss_neg"]
                val["loss_cls"] += comp["loss_cls"]
                val["grow_iou"] += grow_iou
                val["grow_dice"] += grow_dice
                val["crack_iou"] += crack_iou
                val["crack_dice"] += crack_dice
                val["delta_pred_mass"] += comp["delta_pred_mass"]
                val["delta_gt_mass"] += comp["delta_gt_mass"]
                val["pos_frac"] += comp["pos_frac"]
                val["pos_weight"] += comp["pos_weight"]

                num_batches += 1
                pbar.set_postfix({
                    "val_loss": f"{float(loss.detach().cpu()):.4f}",
                    "d_pred": f"{comp['delta_pred_mass']:.4f}",
                    "d_gt": f"{comp['delta_gt_mass']:.4f}",
                    "pos%": f"{100.0*comp['pos_frac']:.2f}",
                    "pw": f"{comp['pos_weight']:.1f}",
                })

        n = max(num_batches, 1)
        for k in list(val.keys()):
            val[k] /= n
        val["iou"] = val["crack_iou"]
        val["dice"] = val["crack_dice"]
        return val

    def train(self, epochs=200):
        print(f"Training FNO2d for {epochs} epochs on device {self.device}")
        print("Key anti-collapse changes:")
        print("  (1) BCEWithLogits on grow_mask uses per-batch pos_weight (neg/pos).")
        print("  (2) lambda_neg is scheduled: warmup->ramp to target to avoid early 'all zero' collapse.")
        print(f"Crack mask uses phi < crack_thresh (phi in [1,2]), crack_thresh={self.crack_thresh}")
        print(f"delta_eps={self.delta_eps}, delta_pred_thresh(metric)={self.delta_pred_thresh}")
        print(f"w_grow={self.w_grow}, w_front={self.w_front}, cls_weight={self.cls_weight}")
        print(f"lambda_neg target={self.lambda_neg_target}, warmup={self.lambda_neg_warmup}, ramp={self.lambda_neg_ramp}")
        print(f"focus_reg={self.use_focus_reg} (front_thr={self.focus_front_thresh}, bg_factor={self.focus_bg_factor})")
        print(f"pos_weight clamp={self.posw_clip}")
        print(f"tv_weight={self.tv_weight}, aux_weight={self.aux_weight}")

        best_val = float("inf")
        pbar_epochs = tqdm(range(epochs), desc="Epochs", unit="epoch")

        for epoch in pbar_epochs:
            self.lambda_neg = self._lambda_neg_schedule(epoch)

            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            self.train_losses.append(train_metrics["loss"])
            self.test_losses.append(val_metrics["loss"])
            self.train_grow_ious.append(train_metrics["grow_iou"])
            self.test_grow_ious.append(val_metrics["grow_iou"])
            self.train_crack_dices.append(train_metrics["dice"])
            self.test_crack_dices.append(val_metrics["dice"])
            self.train_delta_pred_mass.append(train_metrics["delta_pred_mass"])
            self.test_delta_pred_mass.append(val_metrics["delta_pred_mass"])
            self.train_pos_frac.append(train_metrics["pos_frac"])
            self.val_pos_frac.append(val_metrics["pos_frac"])
            self.train_pos_weight.append(train_metrics["pos_weight"])
            self.val_pos_weight.append(val_metrics["pos_weight"])

            self.scheduler.step(val_metrics["loss"])

            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                tv_str = f", tv={train_metrics['loss_tv']:.6f}" if self.tv_weight > 0 else ""
                print(
                    f"\nEpoch {epoch+1}/{epochs} (lambda_neg={self.lambda_neg:.3f}):\n"
                    f"  Train loss={train_metrics['loss']:.6f} (reg={train_metrics['loss_reg']:.6f}, "
                    f"neg={train_metrics['loss_neg']:.6f}, cls={train_metrics['loss_cls']:.6f}{tv_str})\n"
                    f"        grow_IoU={train_metrics['grow_iou']:.4f}  "
                    f"d_pred={train_metrics['delta_pred_mass']:.4f}  d_gt={train_metrics['delta_gt_mass']:.4f}  "
                    f"pos%={100.0*train_metrics['pos_frac']:.2f}  pos_w={train_metrics['pos_weight']:.1f}\n"
                    f"  Val   loss={val_metrics['loss']:.6f} (reg={val_metrics['loss_reg']:.6f}, "
                    f"neg={val_metrics['loss_neg']:.6f}, cls={val_metrics['loss_cls']:.6f})\n"
                    f"        grow_IoU={val_metrics['grow_iou']:.4f}  "
                    f"d_pred={val_metrics['delta_pred_mass']:.4f}  d_gt={val_metrics['delta_gt_mass']:.4f}  "
                    f"pos%={100.0*val_metrics['pos_frac']:.2f}  pos_w={val_metrics['pos_weight']:.1f}"
                )

            pbar_epochs.set_postfix({
                "loss": f"{train_metrics['loss']:.4f}",
                "val": f"{val_metrics['loss']:.4f}",
                "growIoU": f"{val_metrics['grow_iou']:.3f}",
                "pos%": f"{100.0*val_metrics['pos_frac']:.2f}",
                "lamN": f"{self.lambda_neg:.2f}",
            })

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                torch.save(self.model.state_dict(), os.path.join(self.output_dir, "best_model.pth"))

        torch.save(self.model.state_dict(), os.path.join(self.output_dir, "last_model.pth"))

        print("\nTraining complete!")
        loss_path = os.path.join(self.output_dir, "training_losses.npz")
        np.savez(
            loss_path,
            train_losses=np.array(self.train_losses),
            test_losses=np.array(self.test_losses),
            train_grow_ious=np.array(self.train_grow_ious),
            test_grow_ious=np.array(self.test_grow_ious),
            train_crack_dices=np.array(self.train_crack_dices),
            test_crack_dices=np.array(self.test_crack_dices),
            train_delta_pred_mass=np.array(self.train_delta_pred_mass),
            test_delta_pred_mass=np.array(self.test_delta_pred_mass),
            train_pos_frac=np.array(self.train_pos_frac),
            val_pos_frac=np.array(self.val_pos_frac),
            train_pos_weight=np.array(self.train_pos_weight),
            val_pos_weight=np.array(self.val_pos_weight),
        )
        print(f"✓ Training history saved to {loss_path}")

        metrics = {
            "final_train_loss": float(self.train_losses[-1]),
            "final_val_loss": float(self.test_losses[-1]),
            "best_val_loss": float(best_val),
            "final_train_grow_iou": float(self.train_grow_ious[-1]),
            "final_val_grow_iou": float(self.test_grow_ious[-1]),
            "final_train_delta_pred_mass": float(self.train_delta_pred_mass[-1]),
            "final_val_delta_pred_mass": float(self.test_delta_pred_mass[-1]),
            "final_train_pos_frac": float(self.train_pos_frac[-1]),
            "final_val_pos_frac": float(self.val_pos_frac[-1]),
        }
        json_path = os.path.join(self.output_dir, "metrics.json")
        with open(json_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"✓ Metrics saved to {json_path}")

        self.plot_losses()

    def plot_losses(self):
        if not self.train_losses:
            return
        fig, axes = plt.subplots(1, 4, figsize=(18, 5))

        axes[0].plot(self.train_losses, label="Train", linewidth=2)
        axes[0].plot(self.test_losses, label="Val", linewidth=2)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Composite Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale("log")

        axes[1].plot(self.train_grow_ious, label="Train Grow IoU", linewidth=2)
        axes[1].plot(self.test_grow_ious, label="Val Grow IoU", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Grow IoU")
        axes[1].set_title("Growth Mask IoU")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(self.train_delta_pred_mass, label="Train d_pred mean", linewidth=2)
        axes[2].plot(self.test_delta_pred_mass, label="Val d_pred mean", linewidth=2)
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("delta_pred mean")
        axes[2].set_title("Predicted Delta Mass")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        axes[3].plot(self.train_pos_frac, label="Train pos_frac", linewidth=2)
        axes[3].plot(self.val_pos_frac, label="Val pos_frac", linewidth=2)
        axes[3].set_xlabel("Epoch")
        axes[3].set_ylabel("pos_frac (delta_gt>eps)")
        axes[3].set_title("GT Positive Fraction")
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, "loss_curve.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Loss curve saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train static FNO2d for phase field mapping (Δφ)")
    parser.add_argument("--pth-data-root", type=str, default=None,
                        help="Root directory containing config_*/phase_evolution.pth (not needed for --smoke-test)")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--modes1", type=int, default=16)
    parser.add_argument("--modes2", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--output-dir", type=str, default="results_static_fno")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=10)

    parser.add_argument("--crack-thresh", type=float, default=1.5,
                        help="Crack mask: phi < crack_thresh; phi in [1,2]")
    parser.add_argument("--delta-eps", type=float, default=1e-3,
                        help="Grow mask threshold (delta_gt > delta_eps)")
    parser.add_argument("--delta-pred-thresh", type=float, default=0.3,
                        help="Threshold for predicted delta_pred when computing growth IoU/Dice metrics.")

    parser.add_argument("--w-grow", type=float, default=200.0,
                        help="Weight for growth pixels in regression weights")
    parser.add_argument("--w-front", type=float, default=5.0,
                        help="Weight for crack-front band in regression and cls weights")

    parser.add_argument("--lambda-neg", type=float, default=0.5,
                        help="Target weight for FP suppression loss_neg (scheduled)")
    parser.add_argument("--lambda-neg-warmup", type=int, default=30,
                        help="Epochs with lambda_neg=0 to avoid early collapse")
    parser.add_argument("--lambda-neg-ramp", type=int, default=70,
                        help="Epochs to ramp lambda_neg from 0 to target")

    parser.add_argument("--cls-weight", type=float, default=1.0,
                        help="Weight for classification loss on grow_mask (BCE with pos_weight)")

    parser.add_argument("--aux-frames", type=int, default=0,
                        help="Number of intermediate frames for auxiliary supervision (0=off)")
    parser.add_argument("--aux-weight", type=float, default=0.3,
                        help="Weight for auxiliary frame loss when aux-frames > 0")

    parser.add_argument("--overfit-n", type=int, default=0,
                        help="If >0, use only first N configs for both train and val (overfit test)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Use fake in-memory data for 1-epoch smoke test (no pth files)")

    parser.add_argument("--tv-weight", type=float, default=0.0,
                        help="Optional TV regularization on delta_pred (default 0 = off)")

    # focus regression controls
    parser.add_argument("--no-focus-reg", action="store_true",
                        help="Disable focus regression downweighting on far background")
    parser.add_argument("--focus-front-thresh", type=float, default=0.2,
                        help="front_map threshold to include pixels in regression focus band")
    parser.add_argument("--focus-bg-factor", type=float, default=0.1,
                        help="background multiplier for regression weights outside focus band")

    # pos_weight clamp
    parser.add_argument("--posw-min", type=float, default=1.0,
                        help="Min clamp for BCE pos_weight")
    parser.add_argument("--posw-max", type=float, default=1000.0,
                        help="Max clamp for BCE pos_weight")

    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")

    args = parser.parse_args()

    if args.smoke_test:
        image_size = 64
        train_dataset = _SmokeTestDataset(num_samples=24, image_size=image_size)
        test_dataset = _SmokeTestDataset(num_samples=8, image_size=image_size)
        args.image_size = image_size
        print("SMOKE TEST: using fake data (no pth files)")
    else:
        if not args.pth_data_root:
            print("ERROR: --pth-data-root is required when not using --smoke-test")
            sys.exit(1)

        import glob
        pattern = os.path.join(args.pth_data_root, "config_*")
        all_configs = sorted([os.path.basename(d) for d in glob.glob(pattern) if os.path.isdir(d)])
        if not all_configs:
            print(f"ERROR: no config_* directories under {args.pth_data_root}")
            sys.exit(1)

        np.random.seed(42)
        np.random.shuffle(all_configs)

        if args.overfit_n > 0:
            train_cfgs = all_configs[: args.overfit_n]
            test_cfgs = all_configs[: args.overfit_n]
            print(f"Overfit mode: using first {args.overfit_n} configs for both train and val")
        else:
            num_train = min(80, len(all_configs))
            train_cfgs = all_configs[:num_train]
            test_cfgs = all_configs[num_train:]

        train_dataset = StaticPhaseFieldPTHDataset(
            args.pth_data_root, train_cfgs,
            image_size=args.image_size, aux_frames=args.aux_frames
        )
        test_dataset = StaticPhaseFieldPTHDataset(
            args.pth_data_root, test_cfgs,
            image_size=args.image_size, aux_frames=0
        )

    print("=" * 60)
    print("Static FNO2d Training (Δφ prediction, phi in [1,2])")
    print("=" * 60)
    if not args.smoke_test:
        print(f"PTH data root: {args.pth_data_root}")
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    print(f"Image size: {args.image_size}, FNO modes: ({args.modes1}, {args.modes2}), width: {args.width}")
    print(f"crack_thresh={args.crack_thresh} (mask is phi < thresh)")
    print(f"delta_eps={args.delta_eps}, delta_pred_thresh(metric)={args.delta_pred_thresh}")
    print(f"w_grow={args.w_grow}, w_front={args.w_front}, cls_weight={args.cls_weight}")
    print(f"lambda_neg target={args.lambda_neg} (warmup={args.lambda_neg_warmup}, ramp={args.lambda_neg_ramp})")
    print(f"focus_reg={not args.no_focus_reg} (front_thr={args.focus_front_thresh}, bg_factor={args.focus_bg_factor})")
    print(f"pos_weight clamp=({args.posw_min}, {args.posw_max})")
    print(f"aux_frames={args.aux_frames}, aux_weight={args.aux_weight}")
    print(f"tv_weight={args.tv_weight}, lr={args.lr}")
    print(f"Output dir: {args.output_dir}, Device: {args.device}")
    print("=" * 60)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=4, collate_fn=_collate_static
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=4, collate_fn=_collate_static
    )

    model = FNO2d(
        modes1=args.modes1, modes2=args.modes2,
        width=args.width, in_channels=3, out_channels=1
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"FNO2d parameters: {num_params:,}")
    print("=" * 60)

    trainer = StaticFNOTrainer(
        model, train_loader, test_loader, args.output_dir,
        device=args.device, log_every=args.log_every,
        w_grow=args.w_grow, w_front=args.w_front,
        lambda_neg=args.lambda_neg,
        cls_weight=args.cls_weight,
        crack_thresh=args.crack_thresh, delta_eps=args.delta_eps,
        delta_pred_thresh=args.delta_pred_thresh,
        aux_weight=args.aux_weight, tv_weight=args.tv_weight,
        lambda_neg_warmup=args.lambda_neg_warmup,
        lambda_neg_ramp=args.lambda_neg_ramp,
        use_focus_reg=(not args.no_focus_reg),
        focus_front_thresh=args.focus_front_thresh,
        focus_bg_factor=args.focus_bg_factor,
        posw_clip=(args.posw_min, args.posw_max),
        lr=args.lr,
    )
    trainer.train(epochs=args.epochs)

    print("=" * 60)
    print("Static FNO2d training complete!")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 60)

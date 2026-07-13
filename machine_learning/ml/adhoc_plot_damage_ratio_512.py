#!/usr/bin/env python3
"""Ad hoc 512 damage-ratio evolution plot (benchmark vs prediction, configs 1-10).

Standalone debug entry point aligned with the 512 phase-evolution videos:
  - data: ResultsDir_random_cracks_512_dense10_24cracks
  - sensor_n=64, seq_len=10, teacher-forced one-step phi predictions

Examples:
  python3 ml/adhoc_plot_damage_ratio_512.py --from-cache
  python3 ml/adhoc_plot_damage_ratio_512.py --recompute --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

from dataset_phase_disp import PHASE_SHIFT, PhaseDispDataset
from plot_diagnostics import PlotDiagnostics
from train_convgru import PhiConvGRUDispModel

# --- edit these while debugging ------------------------------------------------
DATA_ROOT = "../examples/ResultsDir_random_cracks_512_dense10_24cracks"
RESULTS_DIR = "./results_convgru"
CONFIG_IDS = list(range(1, 11))
SENSOR_N = 64
SEQ_LEN = 10
PHI_DAMAGE_THRESHOLD = 0.5  # applied to unshifted phi (phi >= threshold -> damaged)
DEFAULT_NPZ = os.path.join(RESULTS_DIR, "damage_ratio_evolution_512.npz")
DEFAULT_OUTPUT = os.path.join(RESULTS_DIR, "damage_ratio_evolution_512_adhoc.png")
DEFAULT_OUTPUT_DUAL = os.path.join(RESULTS_DIR, "damage_ratio_evolution_512_adhoc_dual.png")
DEFAULT_OUTPUT_SOFT = os.path.join(RESULTS_DIR, "damage_ratio_evolution_512_adhoc_soft.png")
DEFAULT_OUTPUT_SOFT_CAL = os.path.join(
    RESULTS_DIR, "damage_ratio_evolution_512_adhoc_soft_calibrated.png")
# ------------------------------------------------------------------------------


def damage_ratio_hard(phi, threshold=PHI_DAMAGE_THRESHOLD):
    """Ratio of damaged (phi >= threshold) to intact (phi < threshold) pixels."""
    phi = np.asarray(phi)
    damaged = int(np.count_nonzero(phi >= threshold))
    intact = int(np.count_nonzero(phi < threshold))
    return damaged / max(intact, 1)


def damage_ratio_soft(phi):
    """Integral damage ratio sum(phi) / sum(1 - phi); linear in phi.

    Unlike the hard pixel count this is exactly as sensitive as the eye watching
    the phi fields in the evolution videos: a mean |d phi| of 0.4% can move it by
    at most ~0.4 pp, and signed errors largely cancel.
    """
    phi = np.clip(np.asarray(phi, dtype=np.float64), 0.0, 1.0)
    damaged = float(phi.sum())
    intact = float((1.0 - phi).sum())
    return damaged / max(intact, 1e-12)


def field_mae_pct(gt_phi, pred_phi):
    """Mean absolute phi error in percent (matches what the side-by-side videos show)."""
    return 100.0 * float(np.mean(np.abs(np.asarray(pred_phi) - np.asarray(gt_phi))))


def load_series_from_npz(npz_path):
    """Load cached series from damage_ratio_evolution_512.npz.

    Row layout: 0 steps, 1 gt hard eta, 2 pred hard eta, 3 field MAE [%],
    4 gt soft eta, 5 pred soft eta (rows 3-5 optional, older caches).
    """
    series = []
    with np.load(npz_path) as data:
        for key in sorted(data.files):
            arr = np.asarray(data[key], dtype=np.float32)
            entry = {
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


def series_to_npz_dict(series):
    out = {}
    for s in series:
        rows = [s["steps"], s["gt_ratio"], s["pred_ratio"]]
        if "field_mae_pct" in s:
            rows.append(s["field_mae_pct"])
            if "gt_soft" in s and "pred_soft" in s:
                rows.append(s["gt_soft"])
                rows.append(s["pred_soft"])
        out[f"config_{s['config_id']:03d}"] = np.asarray(rows, dtype=np.float32)
    return out


def summarize_series(series, seq_len=SEQ_LEN):
    """Print per-config debug stats."""
    has_mae = all("field_mae_pct" in s for s in series)
    print("\nPer-config damage-ratio summary:")
    if has_mae:
        print("(eta uses hard phi>=0.5 count; field_mae_pct is what the evolution videos show)")
    print("-" * 96)
    for s in series:
        gt = np.asarray(s["gt_ratio"], dtype=np.float64)
        pr = np.asarray(s["pred_ratio"], dtype=np.float64)
        n = min(seq_len, len(gt))
        first10_exact = bool(np.allclose(gt[:n], pr[:n])) if n > 0 else True
        bias = float(np.mean(pr - gt)) if len(gt) else 0.0
        mae = float(np.mean(np.abs(pr - gt))) if len(gt) else 0.0
        line = (
            f"config {int(s['config_id']):03d}: T={len(gt):3d}  "
            f"first10_exact={first10_exact}  eta_bias={bias:+.4f}  eta_mae={mae:.4f}  "
            f"eta_gt_end={100.0 * gt[-1]:.2f}%  eta_pred_end={100.0 * pr[-1]:.2f}%"
        )
        if has_mae:
            fm = np.asarray(s["field_mae_pct"], dtype=np.float64)
            line += f"  field_mae_end={fm[-1]:.3f}%  field_mae_mean={float(np.mean(fm)):.3f}%"
        if "gt_soft" in s and "pred_soft" in s:
            gs = np.asarray(s["gt_soft"], dtype=np.float64)
            ps = np.asarray(s["pred_soft"], dtype=np.float64)
            line += f"  soft_eta_bias={100.0 * float(np.mean(ps - gs)):+.4f}pp"
        print(line)
    print("-" * 96)
    if has_mae:
        fm_all = np.concatenate([
            np.asarray(s["field_mae_pct"], dtype=np.float64)[SEQ_LEN:]
            for s in series if len(s["steps"]) > SEQ_LEN
        ])
        print(
            "Steps 0-9 are GT history (prediction curve omitted in plots). From step "
            f"{SEQ_LEN}, fields match the videos (mean |d phi| ~ "
            f"{float(np.mean(fm_all)):.3f}%); hard eta over-counts ~+0.35 pp at phi=0.5."
        )


def build_model(checkpoint_path, cfg, norm, grid_size, device):
    model = PhiConvGRUDispModel(
        image_size=grid_size,
        C_hid=cfg.get("hidden_channels", norm.get("hidden_channels", 32)),
        phi_in_channels=2,
        disp_in_channels=3,
        mask_threshold=cfg.get("mask_threshold", 1.5),
        mask_type=cfg.get("mask_type", "hard"),
        mask_softness=cfg.get("mask_softness", 0.05),
        interface_band=cfg.get("interface_band", 0.05),
        use_disp_residual=False,
        residual_hidden_channels=0,
        residual_scale=0.0,
        use_fno_refiner=cfg.get("use_fno_refiner", norm.get("use_fno_refiner", False)),
        fno_width=cfg.get("fno_width", norm.get("fno_width", 48)),
        fno_modes_x=cfg.get("fno_modes_x", norm.get("fno_modes_x", 16)),
        fno_modes_y=cfg.get("fno_modes_y", norm.get("fno_modes_y", 16)),
        fno_refiner_scale=cfg.get("fno_refiner_scale", norm.get("fno_refiner_scale", 0.1)),
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model_state_dict"])
    model.eval()
    return model


def compute_series_from_phi_trajectory(model, dataset, config_ids, device, seq_len=SEQ_LEN):
    """Same phi rollout as the evolution videos; derive eta and field MAE from it."""
    lo0, hi0 = PHASE_SHIFT, PHASE_SHIFT + 1.0
    series = []
    for cid in config_ids:
        cfg_idx = dataset.config_ids.index(cid)
        phase, _, _, _, _ = dataset._load_config(dataset.config_dirs[cfg_idx])
        T = int(phase.shape[0])
        if T <= 0:
            continue

        steps, gt_ratios, pred_ratios, field_maes = [], [], [], []
        gt_softs, pred_softs = [], []
        for k in tqdm(range(T), desc=f"Config {cid:03d} (phi trajectory)", leave=False):
            gt_phi = phase[k] - PHASE_SHIFT
            gt_ratios.append(damage_ratio_hard(gt_phi))
            gt_softs.append(damage_ratio_soft(gt_phi))
            steps.append(int(k))

            if k < seq_len:
                pred_phi = gt_phi.copy()
            else:
                x_phi, x_disp, _, _ = dataset.build_sample(cfg_idx, k)
                with torch.no_grad():
                    pred, _ = model(
                        x_phi.unsqueeze(0).to(device, non_blocking=True),
                        x_disp.unsqueeze(0).to(device, non_blocking=True),
                    )
                pred_phi = pred[0, 0].cpu().numpy()
                np.clip(pred_phi, lo0, hi0, out=pred_phi)
                pred_phi = pred_phi - PHASE_SHIFT

            pred_ratios.append(damage_ratio_hard(pred_phi))
            pred_softs.append(damage_ratio_soft(pred_phi))
            field_maes.append(field_mae_pct(gt_phi, pred_phi))

        series.append({
            "config_id": int(cid),
            "steps": steps,
            "gt_ratio": gt_ratios,
            "pred_ratio": pred_ratios,
            "field_mae_pct": field_maes,
            "gt_soft": gt_softs,
            "pred_soft": pred_softs,
        })
    return series


def mask_teacher_forced_for_plot(series, seq_len=SEQ_LEN):
    """Hide prediction metrics during the GT history window (steps 0 .. seq_len-1).

    Those steps copy ground truth into the prediction by construction, so plotting
    them makes a fake flat segment followed by a sharp jump at step ``seq_len`` that
    does not correspond to anything visible in the evolution videos.
    """
    masked = []
    for s in series:
        steps = np.asarray(s["steps"], dtype=int)
        pred = np.asarray(s["pred_ratio"], dtype=np.float64).copy()
        mae = np.asarray(s.get("field_mae_pct", []), dtype=np.float64).copy()
        pred_soft = np.asarray(s.get("pred_soft", []), dtype=np.float64).copy()
        hist = steps < seq_len
        pred[hist] = np.nan
        if mae.size:
            mae[hist] = np.nan
        if pred_soft.size:
            pred_soft[hist] = np.nan
        masked.append({
            **s,
            "pred_ratio": pred,
            "field_mae_pct": mae if mae.size else s.get("field_mae_pct"),
            "pred_soft": pred_soft if pred_soft.size else s.get("pred_soft"),
        })
    return masked


def plot_soft_eta(series, path, seq_len=SEQ_LEN):
    """Plot the integral (soft) damage ratio; faithful to what the videos show."""
    if not all("gt_soft" in s and "pred_soft" in s for s in series):
        raise ValueError("Soft plot requires gt_soft/pred_soft; rerun with --recompute.")
    plot_series = [
        {**s, "gt_ratio": s["gt_soft"], "pred_ratio": s["pred_soft"]}
        for s in mask_teacher_forced_for_plot(series, seq_len=seq_len)
    ]
    PlotDiagnostics.plot_damage_ratio_evolution(plot_series, path)


def global_soft_eta_bias(series, seq_len=SEQ_LEN):
    """Single scalar: mean (pred_soft - gt_soft) over all configs, steps >= seq_len.

    This is the model's constant phi over-prediction expressed in eta units; one
    number for the whole model, NOT a per-config or per-step fit.
    """
    diffs = []
    for s in series:
        steps = np.asarray(s["steps"], dtype=int)
        gt = np.asarray(s["gt_soft"], dtype=np.float64)
        pr = np.asarray(s["pred_soft"], dtype=np.float64)
        m = steps >= seq_len
        diffs.append(pr[m] - gt[m])
    return float(np.mean(np.concatenate(diffs)))


def plot_soft_eta_calibrated(series, path, seq_len=SEQ_LEN):
    """Soft eta with the single global bias constant removed from predictions."""
    if not all("gt_soft" in s and "pred_soft" in s for s in series):
        raise ValueError("Calibrated plot requires gt_soft/pred_soft; rerun with --recompute.")
    delta = global_soft_eta_bias(series, seq_len=seq_len)
    print(f"Global soft-eta bias correction: {100.0 * delta:+.4f} pp "
          "(single constant subtracted from all prediction curves)")
    plot_series = [
        {
            **s,
            "gt_ratio": s["gt_soft"],
            "pred_ratio": np.asarray(s["pred_soft"], dtype=np.float64) - delta,
        }
        for s in mask_teacher_forced_for_plot(series, seq_len=seq_len)
    ]
    PlotDiagnostics.plot_damage_ratio_evolution(plot_series, path)
    return delta


def plot_dual_diagnostic(series, path, seq_len=SEQ_LEN):
    """Two-panel figure: field MAE (matches videos) + hard eta (threshold-sensitive)."""
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from plot_diagnostics import ensure_plot_style

    ensure_plot_style()
    if not series or "field_mae_pct" not in series[0]:
        raise ValueError("Dual plot requires field_mae_pct; rerun with --recompute.")

    plot_series = mask_teacher_forced_for_plot(series, seq_len=seq_len)
    n = len(plot_series)
    cmap = plt.get_cmap("coolwarm")
    colors = [cmap(i / max(n - 1, 1)) for i in range(n)]

    fig, (ax_mae, ax_eta) = plt.subplots(2, 1, figsize=(7.5, 8.5), sharex=True)
    fig.subplots_adjust(hspace=0.12, right=0.86)

    for color, s in zip(colors, plot_series):
        steps = np.asarray(s["steps"], dtype=float)
        ax_mae.plot(steps, np.asarray(s["field_mae_pct"], dtype=float),
                    color=color, linewidth=1.8, alpha=0.95)
        ax_eta.plot(steps, 100.0 * np.asarray(s["gt_ratio"], dtype=float),
                    color=color, linestyle="-", linewidth=1.6, alpha=0.95)
        ax_eta.plot(steps, 100.0 * np.asarray(s["pred_ratio"], dtype=float),
                    color=color, linestyle="--", linewidth=3.0, alpha=0.95)

    for ax in (ax_mae, ax_eta):
        ax.axvline(seq_len, color="0.45", linestyle=":", linewidth=1.2, zorder=0)
    ax_mae.text(
        seq_len + 1, ax_mae.get_ylim()[1] * 0.92,
        f"prediction starts\n(step {seq_len})", fontsize=15, color="0.35", va="top")

    ax_mae.set_ylabel(r"Mean $|\Delta\phi|$ [%]", fontsize=15)
    ax_mae.set_title(
        r"Phase-field match from step "
        f"{seq_len} (earlier steps are GT history, not model output)", fontsize=15)
    ax_mae.grid(True, alpha=0.3)
    ax_mae.tick_params(labelsize=15)

    gt_proxy = plt.Line2D([], [], color="0.2", linestyle="-", linewidth=1.6, label="Ground truth")
    pred_proxy = plt.Line2D([], [], color="0.2", linestyle="--", linewidth=3.0, label="Prediction")
    ax_eta.legend(handles=[gt_proxy, pred_proxy], fontsize=15, loc="upper right")
    ax_eta.set_xlabel("Time step", fontsize=15)
    ax_eta.set_ylabel(r"Damage ratio $\eta$ [%]", fontsize=15)
    ax_eta.set_title(
        r"Hard-threshold $\eta$ (phi $\geq$ 0.5 pixel count; interface-sensitive)", fontsize=15)
    ax_eta.grid(True, alpha=0.3)
    ax_eta.tick_params(labelsize=15)

    listed = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(np.arange(n + 1) - 0.5, listed.N)
    sm = plt.cm.ScalarMappable(cmap=listed, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax_mae, ax_eta])
    cbar.set_ticks([])
    cbar.set_label("Test simulations", fontsize=15)

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def resolve_paths(script_dir, results_dir, data_root):
    ml_dir = script_dir
    repo_ml = os.path.abspath(os.path.join(ml_dir, ".."))
    if not os.path.isabs(results_dir):
        results_dir = os.path.abspath(os.path.join(repo_ml, results_dir))
    if not os.path.isabs(data_root):
        data_root = os.path.abspath(os.path.join(repo_ml, data_root))
    return results_dir, data_root


def main():
    parser = argparse.ArgumentParser(
        description="Ad hoc 512 damage-ratio evolution plot (configs 1-10).")
    parser.add_argument(
        "--recompute", action="store_true",
        help="Re-run model inference and refresh NPZ cache (default: load cached NPZ).")
    parser.add_argument(
        "--dual-plot", action="store_true",
        help="Save a two-panel PNG: field MAE (matches videos) + hard eta. "
             "Requires --recompute or NPZ with field_mae_pct row.")
    parser.add_argument("--npz", type=str, default=DEFAULT_NPZ,
                        help="Cached series NPZ path.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                        help="Output PNG for hard eta only.")
    parser.add_argument("--output-dual", type=str, default=DEFAULT_OUTPUT_DUAL,
                        help="Output PNG for dual field-MAE + eta panel.")
    parser.add_argument("--output-soft", type=str, default=DEFAULT_OUTPUT_SOFT,
                        help="Output PNG for integral (soft) eta plot.")
    parser.add_argument("--output-soft-calibrated", type=str, default=DEFAULT_OUTPUT_SOFT_CAL,
                        help="Output PNG for bias-calibrated soft eta plot.")
    parser.add_argument("--save-npz", type=str, default="",
                        help="When recomputing, also write series to this NPZ path "
                             "(default: overwrite --npz when --recompute).")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir, data_root = resolve_paths(script_dir, RESULTS_DIR, DATA_ROOT)
    npz_path = args.npz if os.path.isabs(args.npz) else os.path.join(results_dir, os.path.basename(args.npz))
    output_path = args.output if os.path.isabs(args.output) else os.path.join(results_dir, os.path.basename(args.output))

    if args.recompute:
        config_path = os.path.join(results_dir, "train_config.json")
        norm_path = os.path.join(results_dir, "norm_cache.json")
        ckpt_path = os.path.join(results_dir, "models", "best_convgru.pth")
        for p in (config_path, norm_path, ckpt_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Required artifact not found: {p}")

        with open(config_path) as f:
            cfg = json.load(f)
        with open(norm_path) as f:
            norm = json.load(f)

        device = "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
        print(f"Recomputing damage-ratio series on device: {device}")
        print(f"  data_root: {data_root}")
        print(f"  sensor_n:  {SENSOR_N}")

        u_mag_scale = norm.get(
            "u_mag_scale",
            max(float(norm.get("u_x_max", 1e-12)), float(norm.get("u_y_max", 1e-12))))
        dataset = PhaseDispDataset(
            data_root=data_root,
            first_config=min(CONFIG_IDS),
            last_config=max(CONFIG_IDS),
            seq_len=cfg.get("seq_len", SEQ_LEN),
            sensor_n=SENSOR_N,
            cache_size=cfg.get("cache_size", 64),
            config_ids=CONFIG_IDS,
            u_mag_scale=u_mag_scale,
        )
        model = build_model(ckpt_path, cfg, norm, dataset.H, device)
        series = compute_series_from_phi_trajectory(
            model, dataset, CONFIG_IDS, device, seq_len=dataset.seq_len)

        save_npz = args.save_npz or npz_path
        if not os.path.isabs(save_npz):
            save_npz = os.path.join(results_dir, os.path.basename(save_npz))
        np.savez_compressed(save_npz, **series_to_npz_dict(series))
        print(f"Saved series cache (with field_mae_pct): {save_npz}")
    else:
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(
                f"Cache not found: {npz_path}\nRun with --recompute to build it.")
        print(f"Loading cached series: {npz_path}")
        series = load_series_from_npz(npz_path)
        if args.dual_plot and not all("field_mae_pct" in s for s in series):
            raise ValueError(
                "Cached NPZ has no field_mae_pct row. Re-run with: "
                "python3 ml/adhoc_plot_damage_ratio_512.py --recompute --dual-plot")

    summarize_series(series)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    plot_series = mask_teacher_forced_for_plot(series, seq_len=SEQ_LEN)
    PlotDiagnostics.plot_damage_ratio_evolution(plot_series, output_path)
    print(f"Saved hard-eta plot: {output_path}")

    if all("gt_soft" in s and "pred_soft" in s for s in series):
        soft_path = args.output_soft if os.path.isabs(args.output_soft) else os.path.join(
            results_dir, os.path.basename(args.output_soft))
        plot_soft_eta(series, soft_path)
        print(f"Saved soft-eta plot: {soft_path}")

        cal_path = args.output_soft_calibrated if os.path.isabs(args.output_soft_calibrated) \
            else os.path.join(results_dir, os.path.basename(args.output_soft_calibrated))
        plot_soft_eta_calibrated(series, cal_path)
        print(f"Saved calibrated soft-eta plot: {cal_path}")

    if args.dual_plot:
        dual_path = args.output_dual if os.path.isabs(args.output_dual) else os.path.join(
            results_dir, os.path.basename(args.output_dual))
        plot_dual_diagnostic(series, dual_path)
        print(f"Saved dual diagnostic plot: {dual_path}")


if __name__ == "__main__":
    main()

"""Unified 4-panel results comparison: stacked (phi, ux, uy) fields + unshifted eta(t)."""

import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from ..surrogate.evaluator import load_surrogate_model
from ..surrogate.schema import StateSpec, default_fracture_state_spec
from .style import (
    MILESTONE_PALETTE,
    FieldRowSpec,
    apply_publication_style,
    canonical_width_in,
    save_locked_width,
    style_boxed_axes,
)


def load_results_comparison_data(
    ml_root: str,
    data_root: str,
    eta_npz_path: str,
    rep_config_id: int,
    sensor_n: int,
    device: str = "cpu",
    results_dir: Optional[str] = None,
    state_spec: Optional[StateSpec] = None,
) -> Dict[str, object]:
    """Run 3-step forward inference for one config and load unshifted eta(t) ensemble."""
    spec = state_spec or default_fracture_state_spec()
    model, cfg, u_mag_scale = load_surrogate_model(ml_root, results_dir=results_dir, device=device)

    import torch
    from ..models.dataset_phase_disp import PhaseDispDataset
    from ..models.train_convgru import PhaseDispTrainer

    ds = PhaseDispDataset(
        data_root=data_root,
        first_config=rep_config_id,
        last_config=rep_config_id,
        seq_len=int(cfg.get("seq_len", spec.seq_len)),
        sensor_n=sensor_n,
        u_mag_scale=u_mag_scale,
        cache_size=2,
        config_ids=[rep_config_id],
    )
    ks = sorted({k for (ci, k) in ds.samples if ci == 0})
    sel = np.linspace(0, len(ks) - 1, 3).round().astype(int)
    chosen_ks = [int(ks[i]) for i in sel]

    bounds = ((1.0, 2.0), (1.0, 2.0), (1.0, 2.0))
    truths, preds = PhaseDispTrainer._gather_field_predictions(
        model, ds, 0, chosen_ks, torch.device(device), bounds
    )
    vec_specs = spec.vector_specs()
    for vspec in vec_specs:
        truths[vspec.name] = truths[vspec.name] * vspec.unit_scale
        preds[vspec.name] = preds[vspec.name] * vspec.unit_scale

    eta_npz = np.load(eta_npz_path)
    seq_len = int(cfg.get("seq_len", spec.seq_len))
    rep_key = f"config_{rep_config_id:03d}"
    eta_ensemble: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    rep_times_full = None
    top_vspec = vec_specs[-1]
    for key in eta_npz.files:
        arr = eta_npz[key]
        steps = arr[0, seq_len:].astype(int)
        fem_pct = arr[4, seq_len:] * 100.0
        pred_pct = arr[5, seq_len:] * 100.0
        npz_path = os.path.join(data_root, key, "step_data.npz")
        if os.path.exists(npz_path):
            sdata = np.load(npz_path, mmap_mode="r")
            top_comp = top_vspec.component_index if top_vspec.component_index is not None else 1
            t_all = (
                np.asarray(sdata[top_vspec.npz_key][:, top_comp, -1, :], dtype=np.float64).mean(axis=1)
                * top_vspec.unit_scale
                / spec.top_bc_rate_mm
            )
            times = t_all[np.clip(steps, 0, len(t_all) - 1)]
            if key == rep_key:
                rep_times_full = t_all
        else:
            times = steps.astype(np.float64)
        eta_ensemble[key] = (times, fem_pct, pred_pct)

    chosen_ts = [float(rep_times_full[k]) if rep_times_full is not None else float(k) for k in chosen_ks]

    return {
        "chosen_ks": chosen_ks,
        "chosen_ts": chosen_ts,
        "truths": truths,
        "preds": preds,
        "eta_ensemble": eta_ensemble,
        "rep_key": rep_key,
    }


def render_results_comparison(
    data: Dict[str, object],
    field_specs: Sequence[FieldRowSpec],
    output_pdf: str,
    output_png: Optional[str] = None,
    eta_legend_loc: str = "lower right",
) -> None:
    """Render unified Layout-B figure: stacked (a) phi, (b) ux, (c) uy + (d) unshifted eta(t)."""
    apply_publication_style(font_size=15)

    w_in = canonical_width_in(1.0)
    fig = plt.figure(figsize=(w_in, 9.4))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.08)

    outer = fig.add_gridspec(1, 2, width_ratios=[0.54, 0.38], wspace=0.40)
    left_gs = outer[0].subgridspec(3, 1, hspace=0.22)
    right_gs = outer[1].subgridspec(3, 1, height_ratios=[0.14, 0.56, 0.30])

    chosen_ks: List[int] = list(data["chosen_ks"])
    chosen_ts: List[float] = list(data.get("chosen_ts", chosen_ks))
    truths: Dict[str, np.ndarray] = data["truths"]
    preds: Dict[str, np.ndarray] = data["preds"]
    panel_tags = ("(a)", "(b)", "(c)")
    col_colors = (MILESTONE_PALETTE[0], MILESTONE_PALETTE[1], MILESTONE_PALETTE[3])

    for idx_f, (spec, tag) in enumerate(zip(field_specs, panel_tags)):
        key = ("phi", "ux", "uy")[idx_f]
        gt_stack = truths[key]
        pr_stack = preds[key]

        if spec.symmetric:
            lim = max(float(np.max(np.abs(gt_stack))), float(np.max(np.abs(pr_stack)))) or 1.0
            # Round slightly up for clean colorbar ticks
            vmin, vmax = -lim, lim
            norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
        else:
            vmin = 0.0 if spec.vmin is None else spec.vmin
            vmax = max(float(np.max(gt_stack)), float(np.max(pr_stack))) if spec.vmax is None else spec.vmax
            norm = None

        block = left_gs[idx_f].subgridspec(
            2, 4, width_ratios=[1.0, 1.0, 1.0, 0.075], wspace=0.04, hspace=0.05
        )
        im_last = None
        for r_idx, (row_label, stack) in enumerate((("FEM", gt_stack), ("Pred.", pr_stack))):
            for c_idx in range(3):
                ax = fig.add_subplot(block[r_idx, c_idx])
                kwargs = {"cmap": spec.cmap, "origin": "lower", "aspect": "equal", "interpolation": "bilinear"}
                if norm is not None:
                    kwargs["norm"] = norm
                else:
                    kwargs["vmin"] = vmin
                    kwargs["vmax"] = vmax
                im_last = ax.imshow(stack[c_idx], **kwargs)
                ax.set_xticks([])
                ax.set_yticks([])
                style_boxed_axes(ax)
                if idx_f == 0 and r_idx == 0:
                    ax.plot(
                        0.15,
                        1.14,
                        marker="o",
                        markersize=8.5,
                        markerfacecolor=col_colors[c_idx],
                        markeredgecolor="#000000",
                        markeredgewidth=1.0,
                        transform=ax.transAxes,
                        clip_on=False,
                    )
                    ax.text(
                        0.26,
                        1.14,
                        rf"$t = {chosen_ts[c_idx]:.2f}$",
                        transform=ax.transAxes,
                        ha="left",
                        va="center",
                        fontsize=15,
                        color="#000000",
                        clip_on=False,
                    )
                if c_idx == 0:
                    ax.set_ylabel(row_label, fontsize=15, labelpad=5, color="#000000")
                if r_idx == 0 and c_idx == 0:
                    ax.text(
                        -0.24,
                        1.05,
                        tag,
                        transform=ax.transAxes,
                        fontsize=15,
                        ha="left",
                        va="bottom",
                        color="#000000",
                        clip_on=False,
                    )

        host = fig.add_subplot(block[:, 3])
        host.axis("off")
        cax = host.inset_axes([0.15, 0.08, 0.85, 0.84])
        ticks = np.linspace(vmin, vmax, 5)
        cbar = fig.colorbar(im_last, cax=cax, ticks=ticks)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        cbar.ax.tick_params(labelsize=15, colors="#000000")
        cbar.set_label(spec.label, fontsize=15, labelpad=6, color="#000000")
        cbar.outline.set_edgecolor("#000000")
        cbar.outline.set_linewidth(0.9)

    # (d) Unshifted eta(t) in right column
    ax_d = fig.add_subplot(right_gs[1, 0])
    eta_ens: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = data["eta_ensemble"]
    rep_key: str = data["rep_key"]

    labeled_other = False
    for k_name, (steps, fem_pct, pred_pct) in eta_ens.items():
        if k_name == rep_key:
            continue
        ax_d.plot(
            steps,
            fem_pct,
            color="#b8b8b8",
            linewidth=0.9,
            alpha=0.75,
            zorder=1,
            label="Other cases (FEM)" if not labeled_other else None,
        )
        labeled_other = True

    rep_steps, rep_fem, rep_pred = eta_ens[rep_key]
    ax_d.plot(rep_steps, rep_fem, color="#000000", linewidth=2.2, zorder=3, label="Representative (FEM)")
    ax_d.plot(rep_steps, rep_pred, color="#b42318", linewidth=2.0, linestyle="--", zorder=4, label="Representative (surrogate)")

    # Mark the 3 snapshot times on the representative FEM curve
    for c_idx, t_val in enumerate(chosen_ts):
        pos = int(np.argmin(np.abs(rep_steps - t_val)))
        ax_d.plot(
            float(rep_steps[pos]),
            float(rep_fem[pos]),
            marker="o",
            markersize=9.0,
            markerfacecolor=col_colors[c_idx],
            markeredgecolor="#000000",
            markeredgewidth=1.1,
            zorder=5,
        )

    ax_d.set_xlabel(r"Pseudo-time $t$", fontsize=15, labelpad=5)
    ax_d.set_ylabel(r"Integral damage ratio $100\eta$ [%]", fontsize=15, labelpad=5)
    ax_d.grid(True, linestyle="-", linewidth=0.5, alpha=0.30, color="#888888")
    style_boxed_axes(ax_d)
    ax_d.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.19),
        frameon=True,
        facecolor="white",
        edgecolor="#000000",
        framealpha=0.95,
        fontsize=15,
        borderpad=0.35,
        handlelength=1.4,
    )
    ax_d.text(-0.18, 1.04, "(d)", transform=ax_d.transAxes, fontsize=15, ha="left", va="bottom", color="#000000")

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=1.0)
    plt.close(fig)

"""Unified 2x2 summary figure for sensor sparsity, scaling/noise, history length, and resolution transfer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .style import MILESTONE_PALETTE, apply_publication_style, canonical_width_in, save_locked_width, style_boxed_axes


def _panel_tag(ax: plt.Axes, tag: str) -> None:
    ax.text(-0.02, 1.05, tag, transform=ax.transAxes, ha="left", va="bottom", color="#000000")


def _extract_metric(entry: Dict[str, object], key: str) -> Tuple[float, float]:
    stats = entry[key]  # type: ignore[index]
    return float(stats["mean"]), float(stats["std"])


def _first_present(mapping: Dict[str, object], *keys: str) -> Dict[str, object]:
    for key in keys:
        if key in mapping and isinstance(mapping[key], dict):
            return mapping[key]  # type: ignore[return-value]
    return {}


def render_sensitivity_summary(
    sensor_sparsity_json: str | Path,
    history_grid_json: str | Path,
    scale_transfer_json: str | Path | None = None,
    *,
    output_pdf: str | Path,
    output_png: str | Path | None = None,
    finetuned_dirs: Dict[str, str | Path] | None = None,
    font_size: int = 15,
) -> None:
    """Render 2x2 sensitivity summary: (a) sensor sparsity, (b) s_k & noise, (c) history |T|, (d) scale transfer."""
    apply_publication_style(font_size=font_size)

    sparsity_data = json.loads(Path(sensor_sparsity_json).read_text(encoding="utf-8"))
    history_data = json.loads(Path(history_grid_json).read_text(encoding="utf-8"))
    scale_data = (
        json.loads(Path(scale_transfer_json).read_text(encoding="utf-8"))
        if scale_transfer_json is not None and Path(scale_transfer_json).exists()
        else {}
    )
    baseline = sparsity_data["baseline_32x32"]
    sparse_single = sparsity_data.get("sparse_single_step", {})

    fig, axes = plt.subplots(2, 2, figsize=(canonical_width_in(1.0), 10.1), facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.115, top=0.945, wspace=0.28, hspace=0.52)

    color_phi = "#000000"
    color_ux = MILESTONE_PALETTE[0]
    color_uy = MILESTONE_PALETTE[3]
    color_boundary = MILESTONE_PALETTE[1]
    color_scattered = MILESTONE_PALETTE[2]

    # (a) Sensor sparsity and layout ladder
    ax = axes[0, 0]
    style_boxed_axes(ax)
    grid_order = [
        (1, "grid_1x1_Ns1"),
        (4, "grid_2x2_Ns4"),
        (9, "grid_3x3_Ns9"),
        (16, "grid_4x4_Ns16"),
        (64, "grid_8x8_Ns64"),
        (256, "grid_16x16_Ns256"),
        (1024, None),
    ]
    ns_vals, iou_means, ux_means, uy_means = [], [], [], []
    for n_sensors, key in grid_order:
        entry = baseline if key is None else sparse_single.get(key)
        if entry is None:
            continue
        ns_vals.append(n_sensors)
        iou_means.append(_extract_metric(entry, "iou_0p5")[0])
        ux_means.append(_extract_metric(entry, "r2_ux")[0])
        uy_means.append(_extract_metric(entry, "r2_uy")[0])

    ax.plot(ns_vals, iou_means, "-o", color=color_phi, lw=1.8, ms=6.5, label=r"IoU ($\phi>0.5$)")
    ax.plot(ns_vals, ux_means, "-s", color=color_ux, lw=1.7, ms=6.0, label=r"Grid $R^2(u_x)$")
    ax.plot(ns_vals, uy_means, "-^", color=color_uy, lw=1.7, ms=6.0, label=r"Grid $R^2(u_y)$")

    scattered_ns, scattered_uy = [], []
    boundary_ns, boundary_uy = [], []
    for n_sensors in (4, 8, 16, 32):
        if f"scattered_rbf_Ns{n_sensors}" in sparse_single:
            scattered_ns.append(n_sensors)
            scattered_uy.append(_extract_metric(sparse_single[f"scattered_rbf_Ns{n_sensors}"], "r2_uy")[0])
        if f"boundary_rbf_Ns{n_sensors}" in sparse_single:
            boundary_ns.append(n_sensors)
            boundary_uy.append(_extract_metric(sparse_single[f"boundary_rbf_Ns{n_sensors}"], "r2_uy")[0])
    if scattered_ns:
        ax.plot(scattered_ns, scattered_uy, "--D", color=color_scattered, lw=1.4, ms=5.5, label=r"Scattered $R^2(u_y)$")
    if boundary_ns:
        ax.plot(boundary_ns, boundary_uy, ":v", color=color_boundary, lw=1.6, ms=6.0, label=r"Boundary $R^2(u_y)$")

    if finetuned_dirs:
        ft_ns, ft_uy = [], []
        for n_sensors_str, ft_dir in sorted(finetuned_dirs.items()):
            for fname in ("sparse_finetune_results.json", "finetune_results.json"):
                res_file = Path(ft_dir) / fname
                if res_file.exists():
                    payload = json.loads(res_file.read_text(encoding="utf-8"))
                    ft_ns.append(int(n_sensors_str))
                    ft_uy.append(float(payload["locked_test_single_step"]["r2_uy"]["mean"]))
                    break
        if ft_ns:
            ax.plot(ft_ns, ft_uy, "*", color=color_uy, ms=11, mec="#000000", mew=0.7, ls="none", label=r"Fine-tuned $R^2(u_y)$")

    ax.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xticks([1, 4, 16, 64, 256, 1024])
    ax.set_xticklabels(["1", "4", "16", "64", "256", "1024"])
    ax.set_ylim(-0.13, 1.06)
    ax.set_xlabel(r"Number of displacement sensors $N_s$", labelpad=6)
    ax.set_ylabel(r"Score (IoU or $R^2$)")
    ax.grid(True, color="#e2e8f0", lw=0.6)
    leg_a = ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.98,
        fontsize=font_size, handlelength=1.4, handletextpad=0.4, borderpad=0.42, labelspacing=0.28, borderaxespad=0.55,
    )
    leg_a.get_frame().set_linewidth(0.7)
    _panel_tag(ax, "(a)")

    # (b) Sensor-only step scaling and Gaussian noise robustness
    ax = axes[0, 1]
    style_boxed_axes(ax)
    bar_items: List[Tuple[str, Dict[str, object]]] = [("Oracle\n$32^2$", baseline)]
    for label, key in (
        (r"$s_k^{\mathrm{sens}}$" + "\n$32^2$", "sensor_only_sk_grid32"),
        (r"$\sigma_{\mathrm{n}}$" + "\n0.01", "noise_0p01mm_grid32"),
        (r"$\sigma_{\mathrm{n}}$" + "\n0.05", "noise_0p05mm_grid32"),
        (r"$s_k^{\mathrm{sens}}$" + "\n$8^2$", "sensor_only_sk_grid8"),
        (r"$s_k^{\mathrm{sens}}$" + "\n$4^2$", "sensor_only_sk_grid4"),
    ):
        if key in sparse_single:
            bar_items.append((label, sparse_single[key]))

    x_pos = np.arange(len(bar_items))
    bar_width = 0.25
    bar_iou = [_extract_metric(entry, "iou_0p5")[0] for _, entry in bar_items]
    bar_ux = [max(_extract_metric(entry, "r2_ux")[0], 0.0) for _, entry in bar_items]
    bar_uy = [max(_extract_metric(entry, "r2_uy")[0], 0.0) for _, entry in bar_items]

    ax.bar(x_pos - bar_width, bar_iou, width=bar_width, color="#475569", edgecolor="#000000", lw=0.6, label=r"IoU ($\phi>0.5$)")
    ax.bar(x_pos, bar_ux, width=bar_width, color=color_ux, edgecolor="#000000", lw=0.6, label=r"$R^2(u_x)$")
    ax.bar(x_pos + bar_width, bar_uy, width=bar_width, color=color_uy, edgecolor="#000000", lw=0.6, label=r"$R^2(u_y)$")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([label for label, _ in bar_items], fontsize=font_size, linespacing=1.55)
    ax.set_xlabel(r"Scaling and sensor noise ($\sigma_{\mathrm{n}}$ [mm])", labelpad=6)
    ax.set_ylim(0.65, 1.15)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel(r"Score (IoU or $R^2$)")
    ax.grid(True, axis="y", color="#e2e8f0", lw=0.6)
    leg_b = ax.legend(
        loc="upper center", ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.98,
        fontsize=font_size, columnspacing=0.65, handlelength=1.1, handletextpad=0.35, borderpad=0.35, borderaxespad=0.45,
    )
    leg_b.get_frame().set_linewidth(0.7)
    _panel_tag(ax, "(b)")

    # (c) History window length |T|
    ax = axes[1, 0]
    style_boxed_axes(ax)
    history_sweep = _first_present(history_data, "history_window", "C1_history_truncation")
    win_lens, win_iou, win_ux, win_uy = [], [], [], []
    for win_len, entry in ((1, history_sweep.get("T_1")), (3, history_sweep.get("T_3")), (5, history_sweep.get("T_5")), (10, baseline)):
        if entry is None:
            continue
        win_lens.append(win_len)
        win_iou.append(_extract_metric(entry, "iou_0p5")[0])
        win_ux.append(_extract_metric(entry, "r2_ux")[0])
        win_uy.append(_extract_metric(entry, "r2_uy")[0])

    ax.plot(win_lens, win_iou, "-o", color=color_phi, lw=1.8, ms=7.0, label=r"IoU ($\phi>0.5$)")
    ax.plot(win_lens, win_ux, "-s", color=color_ux, lw=1.7, ms=6.5, label=r"$R^2(u_x)$")
    ax.plot(win_lens, win_uy, "-^", color=color_uy, lw=1.7, ms=6.5, label=r"$R^2(u_y)$")
    ax.set_xticks([1, 3, 5, 10])
    ax.set_ylim(0.88, 1.01)
    ax.set_xlabel(r"History window length $|\mathcal{T}|$", labelpad=6)
    ax.set_ylabel(r"Score (IoU or $R^2$)")
    ax.grid(True, color="#e2e8f0", lw=0.6)
    leg_c = ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", framealpha=0.98,
        fontsize=font_size, handlelength=1.4, handletextpad=0.4, borderpad=0.42, labelspacing=0.28, borderaxespad=0.55,
    )
    leg_c.get_frame().set_linewidth(0.7)
    _panel_tag(ax, "(c)")

    # (d) Physical-scale multi-resolution transfer
    ax = axes[1, 1]
    style_boxed_axes(ax)
    scale_transfer = _first_present(scale_data, "physical_scale_transfer", "C3_physical_scale")
    res_order = [
        (r"$128^2$", scale_transfer.get("N_128")),
        (r"$256^2$", scale_transfer.get("N_256", baseline)),
        (r"$512^2$", scale_transfer.get("N_512")),
        (r"$1024^2$", scale_transfer.get("N_1024")),
    ]
    res_labels, res_iou, res_ux, res_uy = [], [], [], []
    for label, entry in res_order:
        if entry is None:
            continue
        res_labels.append(label)
        res_iou.append(_extract_metric(entry, "iou_0p5")[0])
        res_ux.append(_extract_metric(entry, "r2_ux")[0])
        res_uy.append(_extract_metric(entry, "r2_uy")[0])

    rx = np.arange(len(res_labels))
    ax.plot(rx, res_iou, "-o", color=color_phi, lw=1.8, ms=7.0, label=r"IoU ($\phi>0.5$)")
    ax.plot(rx, res_ux, "-s", color=color_ux, lw=1.7, ms=6.5, label=r"$R^2(u_x)$")
    ax.plot(rx, res_uy, "-^", color=color_uy, lw=1.7, ms=6.5, label=r"$R^2(u_y)$")

    tick_pos = list(rx)
    tick_labels = list(res_labels)
    dense_entry = scale_transfer.get("real_512_dense")
    if dense_entry is not None:
        x_dense = len(res_labels)
        ax.axvline(x_dense - 0.5, color="#94a3b8", ls=":", lw=1.0)
        ax.plot([x_dense], [_extract_metric(dense_entry, "iou_0p5")[0]], "o", color=color_phi, ms=7.0)
        ax.plot([x_dense], [_extract_metric(dense_entry, "r2_ux")[0]], "s", color=color_ux, ms=6.5)
        ax.plot([x_dense], [_extract_metric(dense_entry, "r2_uy")[0]], "^", color=color_uy, ms=6.5)
        tick_pos.append(x_dense)
        tick_labels.append("$512^2$\ndense")

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, linespacing=1.45)
    ax.set_xlim(-0.35, tick_pos[-1] + 0.35)
    ax.set_ylim(0.86, 1.012)
    ax.set_yticks([0.88, 0.92, 0.96, 1.00])
    ax.set_xlabel(r"Target raster (canonical $256^2$ scale)", labelpad=6)
    ax.set_ylabel(r"Score (IoU or $R^2$)")
    ax.grid(True, color="#e2e8f0", lw=0.6)
    leg_d = ax.legend(
        loc="lower center", bbox_to_anchor=(0.48, 0.04), frameon=True, facecolor="white",
        edgecolor="#cbd5e1", framealpha=0.98, fontsize=font_size, handlelength=1.4, handletextpad=0.4,
        borderpad=0.40, labelspacing=0.28,
    )
    leg_d.get_frame().set_linewidth(0.7)
    _panel_tag(ax, "(d)")

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=1.0)
    plt.close(fig)

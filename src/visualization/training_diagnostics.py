"""Training loss, parity, and optimizer-sweep diagnostic figures for PhFF-ML."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from ..surrogate.metrics import compute_r2
from .style import apply_publication_style, canonical_width_in, save_locked_width, style_boxed_axes


def _panel_tag(ax: plt.Axes, tag: str) -> None:
    """Place a clean (a)/(b)/(c) tag at top-left outside the axes."""
    ax.text(
        -0.02,
        1.06,
        tag,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color="#000000",
    )


def render_loss_history(
    train_losses_json: str | Path,
    *,
    output_pdf: str | Path,
    output_png: str | Path | None = None,
    font_size: int = 15,
) -> None:
    """Render 3-panel training vs. report-set loss curves with stage markers."""
    apply_publication_style(font_size=font_size)
    with open(train_losses_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    epochs = np.arange(1, len(data["train_phi"]) + 1)
    panels = [
        ("(a)", "train_phi", "test_phi", r"$\mathcal{L}(\phi')$"),
        ("(b)", "train_ux", "test_ux", r"$\mathcal{L}(\widetilde{u}_x)$"),
        ("(c)", "train_uy", "test_uy", r"$\mathcal{L}(\widetilde{u}_y)$"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(canonical_width_in(1.0), 3.6), facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.19, top=0.86, wspace=0.36)

    for idx, (ax, (tag, k_tr, k_rep, ylabel)) in enumerate(zip(axes, panels)):
        style_boxed_axes(ax)
        ax.plot(epochs, data[k_tr], color="#000000", lw=1.7, label="Training set")
        ax.plot(epochs, data[k_rep], color="#b42318", lw=1.5, ls="--", label="Report set")
        ax.axvline(30, color="#666666", lw=0.9, ls=":")
        ax.axvline(90, color="#666666", lw=0.9, ls=":")
        ax.set_yscale("log")
        ax.set_xlim(0, len(epochs) + 2)
        ax.set_xlabel("Epoch", color="#000000", labelpad=5)
        ax.set_ylabel(ylabel, color="#000000", labelpad=4)
        ax.grid(True, which="major", color="#e2e8f0", lw=0.6)
        _panel_tag(ax, tag)
        if idx == 0:
            leg = ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=font_size)
            leg.get_frame().set_linewidth(0.7)

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=1.0)
    plt.close(fig)


def render_parity_overview(
    parity_npz: str | Path,
    *,
    output_pdf: str | Path,
    output_png: str | Path | None = None,
    max_points: int = 8000,
    seed: int = 42,
    font_size: int = 15,
) -> None:
    """Render 3-panel parity plots with Report terminology and u_x bulk inset."""
    apply_publication_style(font_size=font_size)
    npz = np.load(parity_npz, mmap_mode="r")
    rng = np.random.default_rng(seed)

    fields = [
        ("(a)", "phi", r"Ground truth $\phi$", r"Predicted $\phi$", 1.0),
        ("(b)", "ux", r"Ground truth $u_x$ [mm]", r"Predicted $u_x$ [mm]", 1.0),
        ("(c)", "uy", r"Ground truth $u_y$ [mm]", r"Predicted $u_y$ [mm]", 1.0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(canonical_width_in(1.0), 3.85), facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.18, top=0.87, wspace=0.34)

    for idx, (ax, (tag, key, xlabel, ylabel, scale)) in enumerate(zip(axes, fields)):
        style_boxed_axes(ax)
        tr_t = np.asarray(npz[f"train_{key}_t"]).ravel() * scale
        tr_p = np.asarray(npz[f"train_{key}_p"]).ravel() * scale
        rp_t = np.asarray(npz[f"test_{key}_t"]).ravel() * scale
        rp_p = np.asarray(npz[f"test_{key}_p"]).ravel() * scale

        r2_tr = compute_r2(tr_t, tr_p)
        r2_rp = compute_r2(rp_t, rp_p)

        tr_idx = rng.choice(tr_t.size, size=min(max_points, tr_t.size), replace=False)
        rp_idx = rng.choice(rp_t.size, size=min(max_points, rp_t.size), replace=False)

        ax.scatter(
            tr_t[tr_idx],
            tr_p[tr_idx],
            s=6,
            color="#2b5c8f",
            alpha=0.25,
            edgecolors="none",
            label=rf"Train ($R^2={r2_tr:.4f}$)",
        )
        ax.scatter(
            rp_t[rp_idx],
            rp_p[rp_idx],
            s=6,
            color="#b42318",
            alpha=0.28,
            edgecolors="none",
            label=rf"Report ($R^2={r2_rp:.4f}$)",
        )

        lo = float(min(np.min(tr_t[tr_idx]), np.min(rp_t[rp_idx]), np.min(tr_p[tr_idx]), np.min(rp_p[rp_idx])))
        hi = float(max(np.max(tr_t[tr_idx]), np.max(rp_t[rp_idx]), np.max(tr_p[tr_idx]), np.max(rp_p[rp_idx])))
        pad = 0.03 * (hi - lo)
        lims = (-0.04, 1.04) if key == "phi" else (lo - pad, hi + pad)
        diag_lims = (0.0, 1.0) if key == "phi" else lims
        ax.plot(diag_lims, diag_lims, color="#000000", ls="--", lw=1.3, label="Perfect")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_box_aspect(1)
        if key == "phi":
            ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        elif key == "ux":
            ax.set_xticks([0, 20, 40, 60])
            ax.set_yticks([0, 20, 40, 60])
        elif key == "uy":
            ax.set_xticks([0, 1, 2, 3])
            ax.set_yticks([0, 1, 2, 3])
        ax.set_xlabel(xlabel, color="#000000", labelpad=5)
        ax.set_ylabel(ylabel, color="#000000", labelpad=4)
        ax.grid(True, color="#e2e8f0", lw=0.6)
        _panel_tag(ax, tag)

        leg_loc = "upper left" if key == "ux" else "lower right"
        leg = ax.legend(
            loc=leg_loc,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
            framealpha=0.96,
            fontsize=font_size,
            markerscale=1.6,
            handlelength=1.1,
            handletextpad=0.35,
            labelspacing=0.26,
            borderpad=0.35,
            borderaxespad=0.45,
        )
        leg.get_frame().set_linewidth(0.7)

        if key == "ux":
            ax_in = inset_axes(
                ax,
                width="100%",
                height="100%",
                bbox_to_anchor=(0.59, 0.17, 0.37, 0.35),
                bbox_transform=ax.transAxes,
                loc="lower left",
                borderpad=0.0,
            )
            style_boxed_axes(ax_in)
            ax_in.scatter(tr_t[tr_idx], tr_p[tr_idx], s=3, color="#2b5c8f", alpha=0.25, edgecolors="none")
            ax_in.scatter(rp_t[rp_idx], rp_p[rp_idx], s=3, color="#b42318", alpha=0.28, edgecolors="none")
            ax_in.plot([-10, 5], [-10, 5], color="#000000", ls="--", lw=1.0)
            ax_in.set_xlim(-12.5, 7.0)
            ax_in.set_ylim(-12.5, 7.0)
            ax_in.set_xticks([-10, 5])
            ax_in.set_yticks([-10, 5])
            ax_in.tick_params(labelsize=font_size, length=2.5, pad=3.5)
            ax_in.grid(True, color="#e2e8f0", lw=0.4)

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=1.0)
    plt.close(fig)


def render_optimizer_sweep(
    optimizer_dirs: Sequence[tuple[str, str | Path, str]],
    *,
    output_pdf: str | Path,
    output_png: str | Path | None = None,
    font_size: int = 15,
) -> None:
    """Render 3-panel optimizer sweep loss curves with a top horizontal legend."""
    apply_publication_style(font_size=font_size)
    loaded = []
    for label, dpath, color in optimizer_dirs:
        with open(Path(dpath) / "train_losses.json", "r", encoding="utf-8") as fh:
            loaded.append((label, json.load(fh), color))

    panels = [
        ("(a)", "train_phi", "test_phi", r"$\mathcal{L}(\phi')$"),
        ("(b)", "train_ux", "test_ux", r"$\mathcal{L}(\widetilde{u}_x)$"),
        ("(c)", "train_uy", "test_uy", r"$\mathcal{L}(\widetilde{u}_y)$"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(canonical_width_in(1.0), 4.4), facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.69, wspace=0.38)

    handles = []
    labels = []
    for idx, (ax, (tag, k_tr, k_rep, ylabel)) in enumerate(zip(axes, panels)):
        style_boxed_axes(ax)
        for opt_name, d, color in loaded:
            epochs = np.arange(1, len(d[k_tr]) + 1)
            l1, = ax.plot(epochs, d[k_tr], color=color, lw=1.6, ls="-")
            l2, = ax.plot(epochs, d[k_rep], color=color, lw=1.4, ls="--", alpha=0.85)
            if idx == 0:
                handles.extend([l1, l2])
                labels.extend([f"{opt_name} (train)", f"{opt_name} (report)"])
        ax.axvline(30, color="#666666", lw=0.9, ls=":")
        ax.axvline(90, color="#666666", lw=0.9, ls=":")
        ax.set_yscale("log")
        ax.set_xlim(0, 102)
        ax.set_xlabel("Epoch", color="#000000", labelpad=5)
        ax.set_ylabel(ylabel, color="#000000", labelpad=4)
        ax.grid(True, which="major", color="#e2e8f0", lw=0.6)
        _panel_tag(ax, tag)

    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=font_size,
        columnspacing=1.2,
    )
    leg.get_frame().set_linewidth(0.7)

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=1.0)
    plt.close(fig)


def render_training_and_parity(
    train_losses_json: str | Path,
    parity_npz: str | Path,
    *,
    output_pdf: str | Path,
    output_png: str | Path | None = None,
    fast_cache_npz: str | Path | None = None,
    max_points: int = 8000,
    seed: int = 42,
    font_size: int = 15,
) -> None:
    """Render unified 2x3 figure: (a)-(c) loss curves, (d)-(f) physical-unit parity."""
    apply_publication_style(font_size=font_size)
    with open(train_losses_json, "r", encoding="utf-8") as fh:
        loss_data = json.load(fh)
    fast_path = Path(fast_cache_npz) if fast_cache_npz is not None else None
    use_fast = fast_path is not None and fast_path.exists()
    npz = np.load(fast_path if use_fast else parity_npz, mmap_mode="r")
    rng = np.random.default_rng(seed)
    cache_payload: dict[str, np.ndarray] = {}

    epochs = np.arange(1, len(loss_data["train_phi"]) + 1)
    col_headers = [
        r"Phase field ($\phi$)",
        r"Horizontal disp. ($u_x$)",
        r"Vertical disp. ($u_y$)",
    ]
    loss_panels = [
        ("(a)", "train_phi", "test_phi", r"$\mathcal{L}(\phi')$"),
        ("(b)", "train_ux", "test_ux", r"$\mathcal{L}(\widetilde{u}_x)$"),
        ("(c)", "train_uy", "test_uy", r"$\mathcal{L}(\widetilde{u}_y)$"),
    ]
    parity_panels = [
        ("(d)", "phi", r"Ground truth $\phi$", r"Predicted $\phi$"),
        ("(e)", "ux", r"Ground truth $u_x$ [mm]", r"Predicted $u_x$ [mm]"),
        ("(f)", "uy", r"Ground truth $u_y$ [mm]", r"Predicted $u_y$ [mm]"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(canonical_width_in(1.0), 8.0), facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.09, top=0.88, wspace=0.38, hspace=0.42)

    # Row 1: Normalized training vs. report loss
    for idx, (ax, (tag, k_tr, k_rep, ylabel), header) in enumerate(zip(axes[0], loss_panels, col_headers)):
        style_boxed_axes(ax)
        ax.plot(epochs, loss_data[k_tr], color="#2b5c8f", lw=1.7, label="Train")
        ax.plot(epochs, loss_data[k_rep], color="#b42318", lw=1.5, ls="--", label="Report")
        ax.axvline(30, color="#666666", lw=0.9, ls=":")
        ax.axvline(90, color="#666666", lw=0.9, ls=":")
        ax.set_yscale("log")
        ax.set_xlim(0, len(epochs) + 2)
        ax.set_xlabel("Epoch", color="#000000", labelpad=5)
        ax.set_ylabel(ylabel, color="#000000", labelpad=4)
        ax.grid(True, which="major", color="#e2e8f0", lw=0.6)
        ax.text(0.5, 1.13, header, transform=ax.transAxes, ha="center", va="bottom", color="#000000")
        _panel_tag(ax, tag)
        if idx == 0:
            leg = ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=font_size)
            leg.get_frame().set_linewidth(0.7)

    # Row 2: Denormalized physical-unit parity
    for ax, (tag, key, xlabel, ylabel) in zip(axes[1], parity_panels):
        style_boxed_axes(ax)
        if use_fast:
            tr_t = np.asarray(npz[f"train_{key}_t"]).ravel()
            tr_p = np.asarray(npz[f"train_{key}_p"]).ravel()
            rp_t = np.asarray(npz[f"test_{key}_t"]).ravel()
            rp_p = np.asarray(npz[f"test_{key}_p"]).ravel()
            r2_tr = float(npz[f"r2_train_{key}"])
            r2_rp = float(npz[f"r2_test_{key}"])
            tr_idx = np.arange(tr_t.size)
            rp_idx = np.arange(rp_t.size)
        else:
            tr_t = np.asarray(npz[f"train_{key}_t"]).ravel()
            tr_p = np.asarray(npz[f"train_{key}_p"]).ravel()
            rp_t = np.asarray(npz[f"test_{key}_t"]).ravel()
            rp_p = np.asarray(npz[f"test_{key}_p"]).ravel()

            r2_tr = compute_r2(tr_t, tr_p)
            r2_rp = compute_r2(rp_t, rp_p)

            tr_idx = rng.choice(tr_t.size, size=min(max_points, tr_t.size), replace=False)
            rp_idx = rng.choice(rp_t.size, size=min(max_points, rp_t.size), replace=False)
            if fast_path is not None:
                cache_payload[f"train_{key}_t"] = tr_t[tr_idx]
                cache_payload[f"train_{key}_p"] = tr_p[tr_idx]
                cache_payload[f"test_{key}_t"] = rp_t[rp_idx]
                cache_payload[f"test_{key}_p"] = rp_p[rp_idx]
                cache_payload[f"r2_train_{key}"] = np.array(r2_tr, dtype=np.float64)
                cache_payload[f"r2_test_{key}"] = np.array(r2_rp, dtype=np.float64)

        ax.scatter(
            tr_t[tr_idx],
            tr_p[tr_idx],
            s=6,
            color="#2b5c8f",
            alpha=0.25,
            edgecolors="none",
            label=rf"Train ($R^2={r2_tr:.4f}$)",
        )
        ax.scatter(
            rp_t[rp_idx],
            rp_p[rp_idx],
            s=6,
            color="#b42318",
            alpha=0.28,
            edgecolors="none",
            label=rf"Report ($R^2={r2_rp:.4f}$)",
        )

        lo = float(min(np.min(tr_t[tr_idx]), np.min(rp_t[rp_idx]), np.min(tr_p[tr_idx]), np.min(rp_p[rp_idx])))
        hi = float(max(np.max(tr_t[tr_idx]), np.max(rp_t[rp_idx]), np.max(tr_p[rp_idx]), np.max(rp_p[rp_idx])))
        pad = 0.03 * (hi - lo)
        lims = (-0.04, 1.04) if key == "phi" else (lo - pad, hi + pad)
        diag_lims = (0.0, 1.0) if key == "phi" else lims
        ax.plot(diag_lims, diag_lims, color="#000000", ls="--", lw=1.3, label="Perfect")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_box_aspect(1)
        if key == "phi":
            ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        elif key == "ux":
            ax.set_xticks([0, 20, 40, 60])
            ax.set_yticks([0, 20, 40, 60])
        elif key == "uy":
            ax.set_xticks([0, 1, 2, 3])
            ax.set_yticks([0, 1, 2, 3])
        ax.set_xlabel(xlabel, color="#000000", labelpad=5)
        ax.set_ylabel(ylabel, color="#000000", labelpad=4)
        ax.grid(True, color="#e2e8f0", lw=0.6)
        _panel_tag(ax, tag)

        leg_loc = "upper left" if key == "ux" else "lower right"
        leg = ax.legend(
            loc=leg_loc,
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
            framealpha=0.96,
            fontsize=font_size,
            markerscale=1.6,
            handlelength=1.1,
            handletextpad=0.35,
            labelspacing=0.26,
            borderpad=0.35,
            borderaxespad=0.45,
        )
        leg.get_frame().set_linewidth(0.7)

        if key == "ux":
            ax_in = inset_axes(
                ax,
                width="100%",
                height="100%",
                bbox_to_anchor=(0.59, 0.17, 0.37, 0.35),
                bbox_transform=ax.transAxes,
                loc="lower left",
                borderpad=0.0,
            )
            style_boxed_axes(ax_in)
            ax_in.scatter(tr_t[tr_idx], tr_p[tr_idx], s=3, color="#2b5c8f", alpha=0.25, edgecolors="none")
            ax_in.scatter(rp_t[rp_idx], rp_p[rp_idx], s=3, color="#b42318", alpha=0.28, edgecolors="none")
            ax_in.plot([-10, 5], [-10, 5], color="#000000", ls="--", lw=1.0)
            ax_in.set_xlim(-12.5, 7.0)
            ax_in.set_ylim(-12.5, 7.0)
            ax_in.set_xticks([-10, 5])
            ax_in.set_yticks([-10, 5])
            ax_in.tick_params(labelsize=font_size, length=2.5, pad=3.5)
            ax_in.grid(True, color="#e2e8f0", lw=0.4)

    if cache_payload and fast_path is not None:
        fast_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fast_path, **cache_payload)

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=1.0)
    plt.close(fig)

"""Parity plots, field comparisons, and training loss figures."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

from .dataset_phase_disp import PHASE_SHIFT

try:
    import imageio
except ImportError:
    imageio = None

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from src.fem.plot_style import ensure_plot_style, FONT_SIZE  # noqa: E402

M_TO_MM = 1e3
PARITY_OVERALL_256_CACHE_NPZ = "parity_overall_256_cache.npz"
PARITY_OVERALL_256_CACHE_META = "parity_overall_256_cache_meta.json"
PARITY_OVERALL_256_CACHE_VERSION = 2


class PlotDiagnostics:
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
            axes[0].set_xlabel("Epoch", fontsize=FONT_SIZE)
            axes[0].set_ylabel(r"$\mathcal{L}(\phi')$", fontsize=FONT_SIZE)
            axes[0].set_yscale("log")
            axes[0].tick_params(axis="both", labelsize=FONT_SIZE)
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(fontsize=FONT_SIZE)

            for key, color, label, ls in (
                    ("train_ux", "darkblue", r"Train $u_x$", "-"),
                    ("test_ux", "tab:red", r"Test $u_x$", "--")):
                if key in history and history[key]:
                    axes[1].plot(epochs, history[key], color=color, linestyle=ls, label=label)
            axes[1].set_xlabel("Epoch", fontsize=FONT_SIZE)
            axes[1].set_ylabel(r"$\mathcal{L}(u_x')$", fontsize=FONT_SIZE)
            axes[1].set_yscale("log")
            axes[1].tick_params(axis="both", labelsize=FONT_SIZE)
            axes[1].grid(True, alpha=0.3)

            for key, color, label, ls in (
                    ("train_uy", "darkblue", r"Train $u_y$", "-"),
                    ("test_uy", "tab:red", r"Test $u_y$", "--")):
                if key in history and history[key]:
                    axes[2].plot(epochs, history[key], color=color, linestyle=ls, label=label)
            axes[2].set_xlabel("Epoch", fontsize=FONT_SIZE)
            axes[2].set_ylabel(r"$\mathcal{L}(u_y')$", fontsize=FONT_SIZE)
            axes[2].set_yscale("log")
            axes[2].tick_params(axis="both", labelsize=FONT_SIZE)
            axes[2].grid(True, alpha=0.3)
        else:
            # Backward-compatible plotting for legacy train_losses.json files.
            epochs = np.arange(1, len(history["train_total"]) + 1)
            axes[0].plot(epochs, history["train_total"], color="darkblue", label="Train")
            if history.get("test_total"):
                axes[0].plot(epochs, history["test_total"], color="tab:red", linestyle="--", label="Test")
            axes[0].set_xlabel("Epoch", fontsize=FONT_SIZE)
            axes[0].set_ylabel(r"$\mathcal{L}(\phi')$", fontsize=FONT_SIZE)
            axes[0].set_yscale("log")
            axes[0].tick_params(axis="both", labelsize=FONT_SIZE)
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(fontsize=FONT_SIZE)

            if "train_ux" in history and history["train_ux"]:
                axes[1].plot(epochs, history["train_ux"], color="darkblue", label=r"Train $u_x$")
            if "test_ux" in history and history["test_ux"]:
                axes[1].plot(epochs, history["test_ux"], color="tab:red", linestyle="--", label=r"Test $u_x$")
            axes[1].set_xlabel("Epoch", fontsize=FONT_SIZE)
            axes[1].set_ylabel(r"$\mathcal{L}(u_x')$", fontsize=FONT_SIZE)
            axes[1].set_yscale("log")
            axes[1].tick_params(axis="both", labelsize=FONT_SIZE)
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(fontsize=FONT_SIZE)

            if "train_uy" in history and history["train_uy"]:
                axes[2].plot(epochs, history["train_uy"], color="darkblue", label=r"Train $u_y$")
            if "test_uy" in history and history["test_uy"]:
                axes[2].plot(epochs, history["test_uy"], color="tab:red", linestyle="--", label=r"Test $u_y$")
            axes[2].set_xlabel("Epoch", fontsize=FONT_SIZE)
            axes[2].set_ylabel(r"$\mathcal{L}(u_y')$", fontsize=FONT_SIZE)
            axes[2].set_yscale("log")
            axes[2].tick_params(axis="both", labelsize=FONT_SIZE)
            axes[2].grid(True, alpha=0.3)
            axes[2].legend(fontsize=FONT_SIZE)

            # Keep compatibility with files that only store test channels.
            for key, color, label in (("test_phi", "tab:red", r"Test $\phi'$"),
                                      ("test_ux", "tab:red", r"Test $u_x$"),
                                      ("test_uy", "tab:red", r"Test $u_y$")):
                if key in history and history[key]:
                    if key == "test_phi":
                        axes[0].plot(epochs, history[key], color=color, linestyle="--", label=label)
                        axes[0].legend(fontsize=FONT_SIZE)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)

    @staticmethod
    def _sym_range(*arrs, eps=1e-12):
        m = max(float(np.max(np.abs(np.asarray(a)))) for a in arrs)
        m = max(m, eps)
        return -m, m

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
        r2 = PlotDiagnostics._compute_r2(target, pred)
        target, pred = PlotDiagnostics._subsample_parity_xy(target, pred)
        mn, mx = float(min(target.min(), pred.min())), float(max(target.max(), pred.max()))
        pad = 0.02 * (mx - mn) if mx > mn else 0.01
        lo, hi = mn - pad, mx + pad
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(target, pred, s=6, alpha=0.1, color="darkblue", rasterized=True,
                   label=rf"$R^2={r2:.2f}$")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, label="Perfect")
        ax.set_xlabel(rf"Ground truth {label}", fontsize=FONT_SIZE)
        ax.set_ylabel(rf"Predicted {label}", fontsize=FONT_SIZE)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=FONT_SIZE)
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
            r2_tr = PlotDiagnostics._compute_r2(t_tr, p_tr)
            r2_te = PlotDiagnostics._compute_r2(t_te, p_te)
            t_tr_p, p_tr_p = PlotDiagnostics._subsample_parity_xy(t_tr, p_tr, max_points)
            t_te_p, p_te_p = PlotDiagnostics._subsample_parity_xy(t_te, p_te, max_points)
            mn = float(min(t_tr_p.min(), p_tr_p.min(), t_te_p.min(), p_te_p.min()))
            mx = float(max(t_tr_p.max(), p_tr_p.max(), t_te_p.max(), p_te_p.max()))
            pad = 0.02 * (mx - mn) if mx > mn else 0.01
            lo, hi = mn - pad, mx + pad
            ax.scatter(t_tr_p, p_tr_p, s=6, alpha=0.1, color="darkblue", rasterized=True,
                       label=rf"Train $R^2={r2_tr:.2f}$")
            ax.scatter(t_te_p, p_te_p, s=6, alpha=0.1, color="tab:red", rasterized=True,
                       label=rf"Test $R^2={r2_te:.2f}$")
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=2, label="Perfect")
            ax.set_xlabel(rf"Ground truth {label}", fontsize=FONT_SIZE)
            ax.set_ylabel(rf"Predicted {label}", fontsize=FONT_SIZE)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(axis="both", labelsize=FONT_SIZE)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=FONT_SIZE)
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
            vmin_top, vmax_top = PlotDiagnostics._sym_range(truths)
        else:
            raise ValueError(f"Unknown row1_color={row1_color!r}")

        if row2_color == "sym_pred":
            vmin_bot, vmax_bot = PlotDiagnostics._sym_range(preds)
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
                [PlotDiagnostics._despeckle_zero_crossing_artifacts(t) for t in truths], axis=0)
            preds = np.stack(
                [PlotDiagnostics._despeckle_zero_crossing_artifacts(p) for p in preds], axis=0)
            interpolation = "bilinear"
        else:
            interpolation = "nearest"
        n_cols = truths.shape[0]
        H, W = truths.shape[-2], truths.shape[-1]
        per_row = row1_color is not None and row2_color is not None
        if per_row:
            vmin_top, vmax_top, vmin_bot, vmax_bot = PlotDiagnostics._row_color_limits(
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
                             labeltop=True, labelbottom=False, labelsize=FONT_SIZE)
            ax_p.tick_params(axis="x", which="both", top=False, bottom=True,
                             labeltop=False, labelbottom=False, labelsize=FONT_SIZE)
            ax_t.tick_params(axis="y", labelleft=False)
            ax_p.tick_params(axis="y", labelleft=False)
            if j == 0:
                ax_t.set_ylabel(r"$\mathbb{N}_y$", fontsize=FONT_SIZE)
                ax_p.set_ylabel(r"$\mathbb{N}_y$", fontsize=FONT_SIZE)
            ax_p.set_xlabel(r"$\mathbb{N}_x$", fontsize=FONT_SIZE)
        axes[0, 0].text(-0.32, 0.5, rf"Ground truth {label}", transform=axes[0, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=FONT_SIZE)
        axes[1, 0].text(-0.32, 0.5, rf"Predicted {label}", transform=axes[1, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=FONT_SIZE)

        def add_cbar(ax_row, im, shrink=0.75):
            pos = ax_row.get_position()
            h = pos.height * shrink
            y0 = pos.y0 + (pos.height - h) / 2.0
            cax = fig.add_axes([pos.x1 + 0.012, y0, 0.014, h])
            cbar = fig.colorbar(im, cax=cax)
            cbar.set_label(cbar_label, fontsize=FONT_SIZE)
            cbar.ax.tick_params(labelsize=FONT_SIZE)

        add_cbar(axes[0, -1], ims_top[-1])
        add_cbar(axes[1, -1], ims_bot[-1])
        fig.savefig(path, dpi=200)
        plt.close(fig)

    @staticmethod
    def plot_damage_ratio_evolution(series, path, cmap_name="tab10"):
        """Damage-ratio-vs-time for several test simulations.

        ``series`` is a list of dicts, one per simulation, each with keys
        ``config_id`` (int), ``steps`` (1D), ``gt_ratio`` (1D), ``pred_ratio`` (1D).
        Ground truth is drawn as a thin solid line; prediction as a thicker dashed
        line in the same per-simulation colour drawn from ``cmap_name`` (default
        categorical ``tab10``).
        """
        ensure_plot_style()
        if not series:
            return
        n = len(series)
        cmap = plt.get_cmap(cmap_name)
        n_colors = getattr(cmap, "N", n) or n
        colors = [cmap(i % n_colors) for i in range(n)]
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for color, s in zip(colors, series):
            steps = np.asarray(s["steps"], dtype=float)
            ax.plot(steps, 100.0 * np.asarray(s["gt_ratio"], dtype=float),
                    color=color, linestyle="-", linewidth=1.6, alpha=0.95)
            ax.plot(steps, 100.0 * np.asarray(s["pred_ratio"], dtype=float),
                    color=color, linestyle="--", linewidth=3.0, alpha=0.95)
        gt_proxy = plt.Line2D([], [], color="0.2", linestyle="-", linewidth=1.6,
                              label="Ground truth")
        pred_proxy = plt.Line2D([], [], color="0.2", linestyle="--", linewidth=3.0,
                                label="Prediction")
        ax.legend(handles=[gt_proxy, pred_proxy], fontsize=FONT_SIZE, loc="upper right")
        ax.set_xlabel("Time step", fontsize=FONT_SIZE)
        ax.set_ylabel(r"Damage ratio  $\eta$ [%]", fontsize=FONT_SIZE)
        ax.tick_params(axis="both", labelsize=FONT_SIZE)
        ax.grid(True, alpha=0.3)
        # Discrete colorbar: one band per simulation, exactly matching line colours.
        listed = mcolors.ListedColormap(colors)
        norm = mcolors.BoundaryNorm(np.arange(n + 1) - 0.5, listed.N)
        sm = plt.cm.ScalarMappable(cmap=listed, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_ticks([])
        cbar.set_label("Test simulations", fontsize=FONT_SIZE)
        fig.savefig(path, dpi=400, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def _render_phi_comparison_frame(step, gt_phi, pred_phi, grid_size, dpi=120):
        """Render one side-by-side GT | Pred phi frame as an RGB uint8 array."""
        gt_phi = np.asarray(gt_phi, dtype=np.float32)
        pred_phi = np.asarray(pred_phi, dtype=np.float32)
        H, W = gt_phi.shape[-2], gt_phi.shape[-1]
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), dpi=dpi)
        fig.subplots_adjust(left=0.06, right=0.90, top=0.88, bottom=0.12, wspace=0.08)
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
        extent = (0, W, 0, H)
        titles = (r"Ground truth $\phi$", r"Predicted $\phi$")
        ims = []
        for ax, field, title in zip(axes, (gt_phi, pred_phi), titles):
            ims.append(ax.imshow(field, cmap="seismic", origin="lower", norm=norm,
                                 aspect="equal", extent=extent, interpolation="nearest"))
            ax.set_title(title, fontsize=FONT_SIZE)
            ax.set_xlabel(r"$\mathbb{N}_x$", fontsize=FONT_SIZE)
            ax.set_ylabel(r"$\mathbb{N}_y$", fontsize=FONT_SIZE)
            ax.set_xticks([0, W])
            ax.set_yticks([0, H])
        cax = fig.add_axes([0.92, 0.18, 0.018, 0.64])
        cbar = fig.colorbar(ims[-1], cax=cax)
        cbar.set_label(r"$\phi$ [-]", fontsize=FONT_SIZE)
        fig.suptitle(f"Step {int(step)}  ($\\mathbb{{N}}={int(grid_size)}$)", fontsize=FONT_SIZE, y=0.98)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        frame = rgba[:, :, :3].copy()
        plt.close(fig)
        return frame

    @staticmethod
    def save_phi_evolution_video(frame_pairs, path, fps=10, grid_size=512):
        """Write an MP4 comparing ground-truth and predicted phi over time.

        ``frame_pairs`` is an iterable of ``(step, gt_phi, pred_phi)`` with
        unshifted phi in [0, 1] and shape ``(H, W)``.  Frames are rendered
        one at a time to keep memory use flat.
        """
        if imageio is None:
            print("imageio not available; skipping evolution video.")
            return False
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        writer = imageio.get_writer(path, fps=int(fps), macro_block_size=1)
        n_frames = 0
        try:
            for step, gt_phi, pred_phi in frame_pairs:
                frame = PlotDiagnostics._render_phi_comparison_frame(
                    step, gt_phi, pred_phi, grid_size=grid_size)
                writer.append_data(frame)
                n_frames += 1
        finally:
            writer.close()
        if n_frames == 0:
            print(f"No frames written; skipping empty video: {path}")
            return False
        print(f"Saved phi evolution video ({n_frames} frames): {path}")
        return True

    @staticmethod
    def save_phi_evolution_video_from_arrays(gt_frames, pred_frames, path, fps=10, grid_size=512):
        """Convenience wrapper when full (T, H, W) arrays are already available."""
        gt_frames = np.asarray(gt_frames, dtype=np.float32)
        pred_frames = np.asarray(pred_frames, dtype=np.float32)
        if gt_frames.shape != pred_frames.shape:
            raise ValueError("gt_frames and pred_frames must have identical shapes")
        pairs = ((k, gt_frames[k], pred_frames[k]) for k in range(gt_frames.shape[0]))
        return PlotDiagnostics.save_phi_evolution_video(
            pairs, path, fps=fps, grid_size=grid_size)
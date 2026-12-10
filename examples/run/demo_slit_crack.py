"""Single-edge notched tension (SENT) phase-field fracture demo (64-equivalent).

A horizontal pre-crack runs from the left edge to the centre of a unit square at
mid-height; the top edge is pulled up (tensile) while the bottom edge is fixed,
identical to the loading used for ``ResultsDir_random_cracks``. Geometry is scaled
x4 vs that 256-grid dataset (so the crack thickness matches at a 64x64 output grid),
while material and loading parameters are unchanged.

Outputs (into ``--output_dir``):
  - ForcevsDisp.txt and phi*/displacement* VTU series (raw solver output)
  - Fu_curve.png            F [N] vs u [mm], with $t_0$–$t_3$ at the four moments
  - phase_moments.png       compact 4-panel phase snapshot ($t_0$–$t_3$)
  - field_moments.png       compact 3×4 panel: $\phi$, $u_x$, $u_y$ × $t_0$–$t_3$
  - {phase,ux,uy}_{initial,fracture,middle,final}.png   field snapshots (transparent)
  - schematic.png           initial+final phase overlay with load/support symbols
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()
from src.plot_style import ensure_plot_style  # noqa: E402

M_TO_MM = 1.0e3
DOMAIN_BOUNDS = (-0.5, 0.5, -0.5, 0.5)
# Time labels $t_0$–$t_3$ match Fu_curve annotations and phase_moments.png subplots.
MOMENT_PANELS = (
    ("initial", 0),
    ("middle", 1),
    ("fracture", 2),
    ("final", 3),
)


class SlitCrackDemo:
    """Run a SENT phase-field fracture simulation and render diagnostic figures."""

    def __init__(self, args):
        self.args = args
        self.output_dir = os.path.abspath(args.output_dir)
        self.vtu_dir = os.path.join(self.output_dir, "vtu")
        os.makedirs(self.output_dir, exist_ok=True)
        self.grid = (args.grid_size, args.grid_size)

    def _sim_args(self):
        from types import SimpleNamespace
        return SimpleNamespace(
            fracture_energy=self.args.fracture_energy,
            length_scale=self.args.length_scale,
            lambda_param=self.args.lambda_param,
            mu_param=self.args.mu_param,
            tolerance=self.args.tolerance,
            time_step=self.args.time_step,
            crack_width=self.args.crack_width,
            displacement_ratio=self.args.displacement_ratio,
            mesh_cells=self.args.mesh_cells)

    def _slit_precrack(self):
        """SENT notch: from the left edge to the centre (x <= 0) at mid-height."""
        half_width = self.args.crack_width / 2.0

        def precrack(x):
            return abs(x[1]) < half_width and x[0] <= 0.0

        return [precrack]

    def run_simulation(self):
        from dolfin import (
            FunctionSpace, VectorFunctionSpace, Point, set_log_level, LogLevel)
        from mshr import Rectangle, generate_mesh
        from src.frac_mech_utils import PhaseFieldFracture2D

        set_log_level(LogLevel.ERROR)
        x_min, x_max, y_min, y_max = DOMAIN_BOUNDS
        mesh = generate_mesh(
            Rectangle(Point(x_min, y_min), Point(x_max, y_max)), self.args.mesh_cells)
        V = FunctionSpace(mesh, "CG", 1)
        W = VectorFunctionSpace(mesh, "CG", 1)
        WW = FunctionSpace(mesh, "DG", 0)
        frac = PhaseFieldFracture2D(
            V, W, WW, mesh, self._slit_precrack(), self._sim_args(), self.output_dir)
        frac.solve(total_time=self.args.total_time)
        frac.print_info()
        self._organize_vtu_files()

    def _organize_vtu_files(self):
        """Tuck the raw VTU/PVD series into the vtu/ subfolder."""
        import shutil
        os.makedirs(self.vtu_dir, exist_ok=True)
        for pattern in ("*.vtu", "*.pvd"):
            for f in glob.glob(os.path.join(self.output_dir, pattern)):
                shutil.move(f, os.path.join(self.vtu_dir, os.path.basename(f)))

    def _sorted_vtus(self, prefix):
        from fracture_gen import RandomCrackGenerator
        search_dir = self.vtu_dir if os.path.isdir(self.vtu_dir) else self.output_dir
        files = glob.glob(os.path.join(search_dir, prefix + "*.vtu"))
        return sorted(files, key=RandomCrackGenerator.natural_key)

    def load_results(self):
        """Read ForcevsDisp.txt and the field VTUs needed for the marked moments."""
        from fracture_gen import RandomCrackGenerator

        fu = np.loadtxt(os.path.join(self.output_dir, "ForcevsDisp.txt"))
        if fu.ndim == 1:
            fu = fu.reshape(1, -1)
        phi_vtus = self._sorted_vtus("phi")
        disp_vtus = self._sorted_vtus("displacement")
        n = min(len(fu), len(phi_vtus), len(disp_vtus))
        if n == 0:
            raise RuntimeError("No simulation output found; did the solver run?")
        self.u_mm = fu[:n, 0] * M_TO_MM
        self.force = fu[:n, 1]

        i_init, i_final = 0, n - 1
        i_mid = n // 2
        i_frac = int(np.argmax(self.force))
        self.moments = {
            "initial": i_init, "fracture": i_frac, "middle": i_mid, "final": i_final}

        self.phase, self.ux, self.uy = {}, {}, {}
        for idx in sorted(set(self.moments.values())):
            self.phase[idx] = RandomCrackGenerator.read_vtu_to_grid(
                phi_vtus[idx], target_size=self.grid)
            gx, gy = RandomCrackGenerator.read_vtu_vector_to_grids(
                disp_vtus[idx], target_size=self.grid)
            self.ux[idx] = gx * M_TO_MM
            self.uy[idx] = gy * M_TO_MM

    @staticmethod
    def _time_label(t_idx):
        return rf"$t_{t_idx}$"

    def _draw_fu_curve(self, ax):
        ax.plot(self.u_mm, self.force, "k-", lw=2, zorder=1)
        coolwarm = plt.get_cmap("coolwarm")
        for name, t_idx in MOMENT_PANELS:
            idx = self.moments[name]
            u_pt, f_pt = self.u_mm[idx], self.force[idx]
            if name == "fracture":
                ax.plot(u_pt, f_pt, "*", color="gold", ms=22,
                        markeredgecolor="k", zorder=4)
            else:
                t = {"initial": 0.0, "middle": 0.5, "final": 1.0}[name]
                ax.plot(u_pt, f_pt, "o", color=coolwarm(t), ms=10,
                        markeredgecolor="k", zorder=3)
            if t_idx == 3:
                text_offset, va = (0, 12), "bottom"
            else:
                text_offset, va = (0, -14), "top"
            ax.annotate(
                self._time_label(t_idx), (u_pt, f_pt),
                xytext=text_offset, textcoords="offset points",
                ha="center", va=va, color="k", fontsize=15,
                fontweight="bold", zorder=5)
        ax.set_xlabel(r"$u$ [mm]", fontsize=15)
        ax.set_ylabel(r"$F$ [N]", fontsize=15)
        ax.tick_params(axis="both", labelsize=15)
        ax.grid(True, alpha=0.3)

    def plot_fu_curve(self):
        ensure_plot_style()
        fig, ax = plt.subplots(figsize=(5.25, 3.75))
        self._draw_fu_curve(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "Fu_curve.png"), dpi=300,
                    transparent=False, facecolor="white")
        plt.close(fig)

    def save_phase_moments_panel(self):
        """Compact 1x4 phase panel; equal subplot size; colorbar in its own column."""
        ensure_plot_style()
        fig = plt.figure(figsize=(7.2, 1.7))
        gs = fig.add_gridspec(
            1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.02)
        axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
        cax = fig.add_subplot(gs[0, 4])
        im_last = None
        for ax, (name, t_idx) in zip(axes, MOMENT_PANELS):
            idx = self.moments[name]
            im = ax.imshow(
                self.phase[idx], cmap="seismic", vmin=0.0, vmax=1.0, origin="lower",
                aspect="equal", interpolation="bilinear", extent=DOMAIN_BOUNDS)
            if name == "final":
                im_last = im
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="box")
            ax.text(
                0.03, 0.03, self._time_label(t_idx), transform=ax.transAxes,
                color="white", fontsize=15, fontweight="bold",
                va="bottom", ha="left", zorder=10)
            ax.set_xlabel(r"$x$", fontsize=15, labelpad=1)
            if name == "initial":
                ax.set_ylabel(r"$y$", fontsize=15, labelpad=1)
        cbar = fig.colorbar(im_last, cax=cax, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
        cbar.ax.tick_params(labelsize=15)
        fig.subplots_adjust(left=0.10, right=0.87, bottom=0.26, top=0.99)
        fig.savefig(
            os.path.join(self.output_dir, "phase_moments.png"),
            dpi=300, transparent=False, facecolor="white",
            bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)

    def save_field_moments_panel(self):
        """3×4 grid: rows $\\phi$, $u_x$, $u_y$; cols $t_0$–$t_3$ (compact)."""
        from matplotlib.ticker import FormatStrFormatter
        ensure_plot_style()
        idxs = [self.moments[name] for name, _ in MOMENT_PANELS]
        ux_max = max(float(np.max(np.abs(self.ux[i]))) for i in idxs) or 1.0
        uy_max = max(float(np.max(np.abs(self.uy[i]))) for i in idxs) or 1.0
        rows = (
            (lambda i: self.phase[i], "seismic", 0.0, 1.0, r"$\phi$"),
            (lambda i: self.ux[i], "seismic", -ux_max, ux_max, r"$u_x$ [mm]"),
            (lambda i: self.uy[i], "seismic", -uy_max, uy_max, r"$u_y$ [mm]"),
        )
        fig = plt.figure(figsize=(7.4, 5.0))
        gs = fig.add_gridspec(
            3, 5, width_ratios=[1, 1, 1, 1, 0.055],
            hspace=0.10, wspace=0.02)
        for r, (getter, cmap, vmin, vmax, ylab) in enumerate(rows):
            im_row = None
            for c, (name, t_idx) in enumerate(MOMENT_PANELS):
                ax = fig.add_subplot(gs[r, c])
                idx = self.moments[name]
                im_row = ax.imshow(
                    getter(idx), cmap=cmap, vmin=vmin, vmax=vmax, origin="lower",
                    aspect="equal", interpolation="bilinear", extent=DOMAIN_BOUNDS)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect("equal", adjustable="box")
                if r == 0:
                    ax.set_title(self._time_label(t_idx), fontsize=15,
                                 color="k", pad=4)
                if c == 0:
                    ax.set_ylabel(ylab, fontsize=15, labelpad=1)
            host = fig.add_subplot(gs[r, 4])
            host.axis("off")
            cax = host.inset_axes([0.0, 0.12, 1.0, 0.76])
            if r == 0:
                ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
            else:
                ticks = np.linspace(vmin, vmax, 5)
            cbar = fig.colorbar(im_row, cax=cax, ticks=ticks)
            cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            cbar.ax.tick_params(labelsize=15)
        fig.subplots_adjust(left=0.10, right=0.88, bottom=0.08, top=0.98)
        fig.savefig(
            os.path.join(self.output_dir, "field_moments.png"),
            dpi=300, transparent=False, facecolor="white",
            bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)

    @staticmethod
    def _save_field(grid, cbar_label, path, cmap, vmin, vmax):
        ensure_plot_style()
        fig, ax = plt.subplots(figsize=(2.5, 2.5))
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower",
                       aspect="equal", interpolation="bilinear",
                       extent=DOMAIN_BOUNDS)
        cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.04)
        cbar.set_label(cbar_label, fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        ax.set_xlabel(r"$x$", fontsize=15)
        ax.set_ylabel(r"$y$", fontsize=15)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(path, dpi=300, transparent=True)
        plt.close(fig)

    def save_snapshots(self):
        idxs = [self.moments[m] for m in ("initial", "fracture", "middle", "final")]
        ux_max = max(float(np.max(np.abs(self.ux[i]))) for i in idxs) or 1.0
        uy_max = max(float(np.max(np.abs(self.uy[i]))) for i in idxs) or 1.0
        for name in ("initial", "fracture", "middle", "final"):
            idx = self.moments[name]
            self._save_field(
                self.phase[idx], r"$\phi$",
                os.path.join(self.output_dir, f"phase_{name}.png"),
                cmap="seismic", vmin=0.0, vmax=1.0)
            self._save_field(
                self.ux[idx], r"$u_x$ [mm]",
                os.path.join(self.output_dir, f"ux_{name}.png"),
                cmap="seismic", vmin=-ux_max, vmax=ux_max)
            self._save_field(
                self.uy[idx], r"$u_y$ [mm]",
                os.path.join(self.output_dir, f"uy_{name}.png"),
                cmap="seismic", vmin=-uy_max, vmax=uy_max)

    def _draw_schematic(self, ax, fig=None, show_colorbar=True):
        x_min, x_max, y_min, y_max = DOMAIN_BOUNDS
        gx = np.linspace(x_min, x_max, self.grid[1])
        gy = np.linspace(y_min, y_max, self.grid[0])
        mesh_x, mesh_y = np.meshgrid(gx, gy)
        levels = np.linspace(0.0, 1.0, 11)
        phase_init = self.phase[self.moments["initial"]]
        phase_final = self.phase[self.moments["final"]]

        cf = ax.contourf(mesh_x, mesh_y, phase_init, levels=levels, cmap="binary", alpha=1.0)
        ax.contourf(mesh_x, mesh_y, phase_final, levels=levels, cmap="binary", alpha=0.1)
        if show_colorbar and fig is not None:
            cbar = fig.colorbar(cf, ax=ax, shrink=0.8, pad=0.04)
            cbar.set_label(r"$\phi$", fontsize=15)
            cbar.ax.tick_params(labelsize=15)

        arrow_lift = 0.12
        span = np.linspace(x_min + 0.1, x_max - 0.1, 9)
        for xa in span:
            ax.annotate("", xy=(xa, y_max + arrow_lift), xytext=(xa, y_max),
                        arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.6))
        tri_h, tri_w = 0.06, 0.03
        for xt in span:
            ax.plot([xt - tri_w, xt + tri_w, xt, xt - tri_w],
                    [y_min - tri_h, y_min - tri_h, y_min, y_min - tri_h],
                    color="k", lw=1.2)
        ax.plot([x_min, x_max], [y_min - tri_h, y_min - tri_h], color="k", lw=1.2)

        ax.add_patch(plt.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            fill=False, edgecolor="gray", lw=1.5, zorder=5))

        y_top = y_max + 0.18
        y_bot = y_min - tri_h - 0.04
        x_left, x_right = x_min - 0.06, x_max + 0.06
        ax.set_aspect("equal")
        ax.set_xlim(x_left, x_right)
        ax.set_ylim(y_bot, y_top)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        return cf

    def save_schematic(self):
        ensure_plot_style()
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        self._draw_schematic(ax, fig=fig, show_colorbar=True)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "schematic.png"), dpi=300,
                    transparent=False, facecolor="white")
        plt.close(fig)

    def run(self):
        if not self.args.plot_only:
            self.run_simulation()
        self.load_results()
        self.plot_fu_curve()
        self.save_phase_moments_panel()
        self.save_field_moments_panel()
        self.save_snapshots()
        self.save_schematic()
        m = self.moments
        print(f"Moments (frame index): initial={m['initial']}, fracture={m['fracture']} "
              f"(peak F={self.force[m['fracture']]:.1f} N), middle={m['middle']}, final={m['final']}")
        print(f"Figures written to {self.output_dir}")


def build_arg_parser():
    p = argparse.ArgumentParser(description="SENT slit-crack phase-field fracture demo (64-equivalent).")
    p.add_argument("--output_dir", type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo_slit_crack"),
                   help="Output directory for raw solver files and figures.")
    p.add_argument("--grid_size", type=int, default=64, help="Output field grid (H=W).")
    p.add_argument("--mesh_cells", type=int, default=75, help="FEniCS mesh cells per side (300/4).")
    p.add_argument("--crack_width", type=float, default=0.0333333,
                   help="Pre-crack thickness (4x the 256-grid auto width 2.5/300).")
    p.add_argument("--length_scale", type=float, default=0.04,
                   help="Phase-field regularisation length l (4x 0.01; sets crack thickness).")
    p.add_argument("--fracture_energy", type=float, default=0.5, help="Fracture energy Gc.")
    p.add_argument("--lambda_param", type=float, default=1.0e6, help="Lame constant lambda.")
    p.add_argument("--mu_param", type=float, default=1.0e6, help="Shear modulus mu.")
    p.add_argument("--tolerance", type=float, default=1.0e-3, help="Staggered solver tolerance.")
    p.add_argument("--time_step", type=float, default=5.0e-2, help="Pseudo-time step.")
    p.add_argument("--displacement_ratio", type=float, default=5.0e-3, help="Applied displacement ratio u_r.")
    p.add_argument("--total_time", type=float, default=0.5, help="Total pseudo-time.")
    p.add_argument("--plot_only", action="store_true",
                   help="Skip the solve and only regenerate figures from existing VTUs.")
    return p


if __name__ == "__main__":
    SlitCrackDemo(build_arg_parser().parse_args()).run()

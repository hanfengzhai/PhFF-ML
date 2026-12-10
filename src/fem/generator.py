"""Generate random cracks in a 2D phase field fracture simulation."""
import argparse
import glob
import os
import re
import shutil
import subprocess
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation
from tqdm import tqdm

from .deps import (
    F, PhaseFieldFracture2D, _HAS_DOLFIN, _ndi_gaussian_filter,
    imageio, meshio, torch, zoom)
from .plot_style import (
    CBAR_SHRINK,
    DISPLACEMENT_MAG_CBAR_LABEL,
    GRID_CONTOUR_FIGSIZE,
    M_TO_MM,
    grid_contour_extent,
    save_grid_contour_figure,
    style_grid_contour_axes,
)

from . import plot_style  # noqa: F401
from .phase_plots import PhasePlotIO


class RandomCrackGenerator(PhasePlotIO):
    """Generate and simulate random crack configurations for phase field fracture."""
    # Sensor visualization: 33×33 dot markers; blurry |u| uses internal 32×32 downsample/upsample only.
    DISPLACEMENT_SENSOR_FIELD_N = 32
    DISPLACEMENT_SENSOR_OVERLAY_N = 33

    @classmethod
    def _normalize_sensor_args(cls, args):
        """Normalize and validate sensor field/overlay CLI arguments."""
        if getattr(args, "sensor_field_n", None) is None:
            if int(getattr(args, "target_size", 256)) >= 512:
                args.sensor_field_n = 64
            else:
                args.sensor_field_n = cls.DISPLACEMENT_SENSOR_FIELD_N
        if getattr(args, "sensor_overlay_n", None) is None:
            args.sensor_overlay_n = int(args.sensor_field_n) + 1
        args.sensor_field_n = int(args.sensor_field_n)
        args.sensor_overlay_n = int(args.sensor_overlay_n)
        if args.sensor_field_n <= 0 or args.sensor_overlay_n <= 0:
            raise SystemExit("ERROR: sensor_field_n and sensor_overlay_n must be positive integers.")
        if args.sensor_overlay_n < args.sensor_field_n:
            raise SystemExit("ERROR: sensor_overlay_n must be >= sensor_field_n.")

    @staticmethod
    def _small_components_mask(mask, max_size):
        """Keep only connected components up to max_size (8-neighborhood)."""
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

    @classmethod
    def _despeckle_scalar_field(cls, field, sigma_factor=3.5, abs_floor_rel=0.008,
                                max_component_size=12, n_passes=2):
        """Remove isolated impulse-like dots for smoother visualization only."""
        arr = np.asarray(field, dtype=np.float32).copy()
        if arr.ndim != 2:
            return arr
        if not np.isfinite(arr).all():
            finite = np.isfinite(arr)
            fill = float(np.nanmedian(arr[finite])) if np.any(finite) else 0.0
            arr[~finite] = fill
        span = float(np.max(arr) - np.min(arr))
        if span <= 0.0:
            return arr
        abs_floor = max(float(abs_floor_rel) * span, 1e-12)
        passes = max(int(n_passes), 1)
        for _ in range(passes):
            p = np.pad(arr, 1, mode="edge")
            neighbors = np.stack([
                p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                p[1:-1, :-2],               p[1:-1, 2:],
                p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
            ], axis=0)
            neigh_median = np.median(neighbors, axis=0)
            neigh_mad = np.median(np.abs(neighbors - neigh_median[None]), axis=0)
            robust_sigma = 1.4826 * neigh_mad
            candidate = np.abs(arr - neigh_median) >= (float(sigma_factor) * robust_sigma + abs_floor)
            candidate[[0, -1], :] = False
            candidate[:, [0, -1]] = False
            mask = cls._small_components_mask(candidate, max_size=max(int(max_component_size), 1))
            if not np.any(mask):
                break
            arr[mask] = neigh_median[mask]
        return arr

    @staticmethod
    def _neighbor_median_8(arr):
        """8-connected neighborhood median (same stencil as despeckle)."""
        p = np.pad(np.asarray(arr, dtype=np.float32), 1, mode="edge")
        neighbors = np.stack([
            p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
            p[1:-1, :-2],               p[1:-1, 2:],
            p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
        ], axis=0)
        return np.median(neighbors, axis=0)

    @classmethod
    def _fill_extraction_holes(cls, field, sentinel=0.0, sentinel_tol=1e-10,
                               neighbor_min_rel=0.02, max_hole_size=24):
        """Fill isolated sentinel pixels (VTU grid holes) with neighbor median."""
        arr = np.asarray(field, dtype=np.float32).copy()
        if arr.ndim != 2:
            return arr
        if not np.isfinite(arr).all():
            neigh = cls._neighbor_median_8(np.nan_to_num(arr, nan=float(sentinel)))
            arr[~np.isfinite(arr)] = neigh[~np.isfinite(arr)]
        span = float(np.max(arr) - np.min(arr))
        if span <= 0.0:
            return arr
        neighbor_min = max(float(neighbor_min_rel) * span, 1e-12)
        neigh_med = cls._neighbor_median_8(arr)
        hole_candidate = (
            (np.abs(arr - float(sentinel)) <= float(sentinel_tol))
            & (np.abs(neigh_med - float(sentinel)) > neighbor_min)
        )
        hole_candidate[[0, -1], :] = False
        hole_candidate[:, [0, -1]] = False
        hole = cls._small_components_mask(
            hole_candidate, max_size=max(int(max_hole_size), 1))
        if np.any(hole):
            arr[hole] = neigh_med[hole]
        return arr

    @classmethod
    def prepare_scalar_field_for_plot(cls, field, fill_holes=True, despeckle=True,
                                      hole_sentinel=0.0, despeckle_kwargs=None):
        """Visualization-only cleanup: neighbor fill for extraction holes, then despeckle."""
        arr = np.asarray(field, dtype=np.float32).copy()
        if arr.ndim != 2:
            return arr
        if fill_holes:
            arr = cls._fill_extraction_holes(arr, sentinel=hole_sentinel)
        if despeckle:
            kw = dict(sigma_factor=3.5, abs_floor_rel=0.008,
                      max_component_size=12, n_passes=2)
            if despeckle_kwargs:
                kw.update(despeckle_kwargs)
            arr = cls._despeckle_scalar_field(arr, **kw)
        return arr

    @classmethod
    def _smooth_scalar_field_2d(cls, field, sigma):
        """Per-frame Gaussian smoothing on a 2D field, with peak-magnitude rescaling.

        The Gaussian fills the FEM-nodal sampling gaps along the smooth crack
        interface band but also attenuates narrow saturated peaks. We restore the
        original peak by scaling so the output's max-abs matches the input's
        max-abs. No-op if scipy is missing or sigma <= 0.
        """
        arr = np.asarray(field, dtype=np.float32)
        if arr.ndim != 2 or _ndi_gaussian_filter is None or float(sigma) <= 0.0:
            return arr.copy()
        smoothed = _ndi_gaussian_filter(arr, sigma=float(sigma)).astype(np.float32)
        arr_peak = float(np.max(np.abs(arr)))
        smooth_peak = float(np.max(np.abs(smoothed)))
        if smooth_peak > 1e-12 and arr_peak > 1e-12:
            smoothed *= (arr_peak / smooth_peak)
            smoothed = np.clip(smoothed, -arr_peak, arr_peak)
        return smoothed

    @staticmethod
    def create_crack_function(crack_params, crack_width):
        """Create function defining a crack as a thin line segment."""
        cx, cy = crack_params['center']
        length, angle = crack_params['length'], crack_params['angle']
        half_len, half_width = length / 2.0, crack_width / 2.0
        cos_neg_angle, sin_neg_angle = np.cos(-angle), np.sin(-angle)

        def crack_func(x):
            px, py = x[0] - cx, x[1] - cy
            px_rot = px * cos_neg_angle - py * sin_neg_angle
            py_rot = px * sin_neg_angle + py * cos_neg_angle
            return abs(px_rot) <= half_len and abs(py_rot) <= half_width
        return crack_func

    @staticmethod
    def generate_cracks(num_cracks, domain_bounds, min_length, max_length,
                        min_dist_from_boundary, crack_width, seed=None):
        """Generate random crack parameters."""
        if seed is not None:
            np.random.seed(seed)
        if num_cracks is None:
            num_cracks = np.random.randint(5, 11)

        x_min, x_max, y_min, y_max = domain_bounds
        inner_x_min = x_min + min_dist_from_boundary
        inner_x_max = x_max - min_dist_from_boundary
        inner_y_min = y_min + min_dist_from_boundary
        inner_y_max = y_max - min_dist_from_boundary

        cracks, max_attempts = [], 1000
        for i in range(num_cracks):
            attempts, valid, crack_params = 0, False, None
            while not valid and attempts < max_attempts:
                cx = np.random.uniform(inner_x_min, inner_x_max)
                cy = np.random.uniform(inner_y_min, inner_y_max)
                length = np.random.uniform(min_length, max_length)
                angle = np.random.uniform(0, 2 * np.pi)

                half_len = length / 2.0
                dx, dy = np.cos(angle) * half_len, np.sin(angle) * half_len
                x1, y1 = cx - dx, cy - dy
                x2, y2 = cx + dx, cy + dy

                if (x_min + min_dist_from_boundary <= x1 <= x_max - min_dist_from_boundary and
                    x_min + min_dist_from_boundary <= x2 <= x_max - min_dist_from_boundary and
                    y_min + min_dist_from_boundary <= y1 <= y_max - min_dist_from_boundary and
                    y_min + min_dist_from_boundary <= y2 <= y_max - min_dist_from_boundary):
                    valid = True
                    crack_params = {'center': (cx, cy), 'length': length, 'angle': angle}
                attempts += 1

            if valid and crack_params is not None:
                cracks.append(crack_params)
            else:
                tqdm.write(f"Warning: Could not place crack {i+1} after {max_attempts} attempts. Skipping.")
        return cracks

    @staticmethod
    def create_phase_field(mesh, precrack_functions, V):
        """Create initial phase field with phi=1 on cracks and phi=0 elsewhere."""
        phi_init = Function(V)
        phi_init.vector()[:] = 0.0

        BCs_phi = [DirichletBC(V, Constant(1.0), precrack_func) for precrack_func in precrack_functions]
        for bc in BCs_phi:
            bc.apply(phi_init.vector())

        phi_vals = phi_init.vector()[:]
        num_crack_vertices = np.sum(phi_vals > 0.5)
        total_vertices = len(phi_vals)
        crack_percentage = 100.0 * num_crack_vertices / total_vertices if total_vertices > 0 else 0.0
        tqdm.write(f"    Set phi=1 on {num_crack_vertices}/{total_vertices} vertices ({crack_percentage:.2f}%)")
        return phi_init

    @staticmethod
    def plot_phase_field(mesh, phi_func, output_path, title='Phase Field', vmin=0.0, vmax=1.0, cmap='seismic', dpi=200):
        """Plot phase field as a contour plot."""
        coords = mesh.coordinates()
        x, y = coords[:, 0], coords[:, 1]
        phi_values = phi_func.compute_vertex_values(mesh)

        cells = mesh.cells()
        triang = Triangulation(x, y, cells)
        fig, ax = plt.subplots(figsize=(6, 6))

        levels = np.linspace(vmin, vmax, 21)
        contourf = ax.tricontourf(triang, phi_values, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        contour = ax.tricontour(triang, phi_values, levels=levels[::5], colors='black', linewidths=0.3, alpha=0.2)

        cbar = plt.colorbar(contourf, ax=ax, shrink=CBAR_SHRINK, pad=0.05)
        cbar.set_label(r'Phase field $\phi$', fontsize=15)
        cbar.ax.tick_params(labelsize=15)

        ax.set_xlabel(GRID_AXIS_LABEL_X, fontsize=15)
        ax.set_ylabel(GRID_AXIS_LABEL_Y, fontsize=15)
        ax.set_title(title, fontsize=15, pad=15)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.25)

        margin = 0.02
        ax.set_xlim(x.min() - margin, x.max() + margin)
        ax.set_ylim(y.min() - margin, y.max() + margin)

        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        tqdm.write(f"    Saved contour plot: {output_path} (dpi={dpi})")

    @staticmethod
    def plot_initial_phase_field(mesh, precrack_functions, V, output_dir, prefix='initial_phase_field', dpi=200):
        """Plot and save the initial phase field configuration. Ensures only one initial image per dir (removes alternate name if present)."""
        phi_init = RandomCrackGenerator.create_phase_field(mesh, precrack_functions, V)
        output_path = os.path.join(output_dir, '{}.png'.format(prefix))
        RandomCrackGenerator.plot_phase_field(mesh, phi_init, output_path, title='Initial Phase Field (Precracks)', cmap='seismic', dpi=dpi)
        alt_path = os.path.join(output_dir, 'initial_phase_field.png')
        if prefix != 'initial_phase_field' and os.path.isfile(alt_path):
            try:
                os.remove(alt_path)
            except OSError:
                pass

    @staticmethod
    def _resample_to_exact_shape(arr, target_h, target_w):
        """Crop or edge-resample to exact (target_h, target_w); avoids zero padding when scipy.zoom returns off-by-one."""
        sh, sw = arr.shape
        if sh == target_h and sw == target_w:
            return np.asarray(arr, dtype=np.float32)
        ys = np.clip(np.round(np.linspace(0, sh - 1, target_h)).astype(np.int32), 0, sh - 1)
        xs = np.clip(np.round(np.linspace(0, sw - 1, target_w)).astype(np.int32), 0, sw - 1)
        return np.asarray(arr[np.ix_(ys, xs)], dtype=np.float32)

    @staticmethod
    def resize_grid(grid, target_h=256, target_w=256):
        """Resize grid to target dimensions using interpolation."""
        H, W = grid.shape
        if H == target_h and W == target_w:
            return grid
        if zoom is not None:
            zoom_h = target_h / H
            zoom_w = target_w / W
            try:
                resized = zoom(grid, (zoom_h, zoom_w), order=1, prefilter=False, mode="reflect")
            except TypeError:
                resized = zoom(grid, (zoom_h, zoom_w), order=1, prefilter=False)
            resized = np.asarray(resized, dtype=np.float32)
            return RandomCrackGenerator._resample_to_exact_shape(resized, target_h, target_w)
        elif torch is not None and F is not None:
            grid_t = torch.from_numpy(grid).unsqueeze(0).unsqueeze(0).float()
            resized_t = F.interpolate(grid_t, size=(target_h, target_w), mode="bilinear", align_corners=False)
            return resized_t.squeeze().cpu().numpy().astype(np.float32)
        else:
            indices_h = np.linspace(0, H - 1, target_h).astype(np.int32)
            indices_w = np.linspace(0, W - 1, target_w).astype(np.int32)
            return grid[np.ix_(indices_h, indices_w)].astype(np.float32)

    @classmethod
    def _sensor_downsample_upsample_scalar_grid(cls, field_hw, sensor_n):
        """Downsample a H×W scalar map to sensor_n×sensor_n then upsample back to H×W (blurry reconstruction)."""
        H, W = field_hw.shape
        small = cls.resize_grid(field_hw.astype(np.float32), target_h=sensor_n, target_w=sensor_n)
        out = cls.resize_grid(small, target_h=H, target_w=W)
        # Bilinear resize / zoom can leave spurious zeros on top & right (origin lower: last row, last col).
        out = np.asarray(out, dtype=np.float32).copy()
        if H >= 2:
            out[-1, :] = out[-2, :]
        if W >= 2:
            out[:, -1] = out[:, -2]
        return out

    @staticmethod
    def _load_vtu_triangulation(vtu_path):
        """Read a VTU once and return (Triangulation, point_data dict, (x_min, x_max, y_min, y_max)).

        The triangulation is built from FEM vertices and triangle cells so the
        triangle topology is reused across multiple field interpolations from
        the same VTU (phi, displacement components, stress components, ...).
        """
        if meshio is None:
            raise ImportError("meshio required to read VTU files")
        m = meshio.read(vtu_path)
        pts = m.points[:, :2]
        if not m.point_data:
            raise RuntimeError("No point_data in {}".format(vtu_path))
        triangles = None
        for cell_block in getattr(m, "cells", []) or []:
            ctype = getattr(cell_block, "type", None)
            cdata = getattr(cell_block, "data", None)
            if ctype == "triangle" and cdata is not None and len(cdata) > 0:
                triangles = np.asarray(cdata, dtype=np.int64)
                break
        if triangles is None:
            raise RuntimeError("No triangle cells in {}".format(vtu_path))
        triang = Triangulation(pts[:, 0], pts[:, 1], triangles=triangles)
        extent = (float(pts[:, 0].min()), float(pts[:, 0].max()),
                  float(pts[:, 1].min()), float(pts[:, 1].max()))
        return triang, m.point_data, extent

    @staticmethod
    def _interpolate_field_to_grid(triang, values, extent, target_size, fill_value=0.0):
        """Linearly interpolate scalar nodal `values` from a triangulation onto a uniform target grid.

        Pixels outside the triangulation convex hull get `fill_value` (default 0).
        Returns a `(target_h, target_w)` float32 array.
        """
        from matplotlib.tri import LinearTriInterpolator
        target_h, target_w = int(target_size[0]), int(target_size[1])
        x_min, x_max, y_min, y_max = extent
        x_grid = np.linspace(x_min, x_max, target_w)
        y_grid = np.linspace(y_min, y_max, target_h)
        xi, yi = np.meshgrid(x_grid, y_grid)
        interp = LinearTriInterpolator(triang, np.asarray(values, dtype=np.float64).ravel())
        out = interp(xi, yi)
        return np.asarray(out.filled(float(fill_value)), dtype=np.float32)

    @classmethod
    def read_vtu_to_grid(cls, vtu_path, target_size=(256, 256), key=None, component=None):
        """Read a VTU and return a 2D grid via triangulation-based linear interpolation.

        If `key` is None, the first scalar/2D point_data array is used. If `component`
        is given, that column is selected from a 2D values array (vector/tensor data).
        """
        triang, point_data, extent = cls._load_vtu_triangulation(vtu_path)
        if key is None:
            key = next(k for k, v in point_data.items() if v.ndim in (1, 2))
        vals = point_data[key]
        if vals.ndim == 2:
            if component is not None:
                vals = vals[:, component]
            else:
                vals = vals[:, 0] if vals.shape[1] == 1 else vals.ravel()
        else:
            vals = vals.ravel()
        return cls._interpolate_field_to_grid(triang, vals, extent, target_size)

    @classmethod
    def read_vtu_vector_to_grids(cls, vtu_path, target_size=(256, 256)):
        """Read a VTU with 2D vector point_data and interpolate; return (grid_x, grid_y)."""
        triang, point_data, extent = cls._load_vtu_triangulation(vtu_path)
        key = next(k for k, v in point_data.items() if v.ndim == 2 and v.shape[1] >= 2)
        vals = point_data[key]
        g0 = cls._interpolate_field_to_grid(triang, vals[:, 0], extent, target_size)
        g1 = cls._interpolate_field_to_grid(triang, vals[:, 1], extent, target_size)
        return g0, g1

    @classmethod
    def read_vtu_tensor_to_grids(cls, vtu_path, target_size=(256, 256)):
        """Read a VTU with 2x2 tensor point_data and interpolate; return (g00, g01, g10, g11).

        FEniCS writes 2D tensors as 3x3 (9 components, row-major); the 2x2 block is
        indices 0, 1, 3, 4. Older / VTU variants may write 4 components directly.
        """
        triang, point_data, extent = cls._load_vtu_triangulation(vtu_path)
        key = next(k for k, v in point_data.items() if v.ndim == 2 and v.shape[1] >= 4)
        vals = point_data[key]
        ncomp = vals.shape[1]
        if ncomp >= 9:
            component_indices = (0, 1, 3, 4)
        else:
            component_indices = (0, 1, 2, 3)
        return [cls._interpolate_field_to_grid(triang, vals[:, c], extent, target_size)
                for c in component_indices]

    @staticmethod
    def _draw_sensor_dot_overlay(ax, H, W, sensor_n, marker_ms=1.75, mew=0.45, skip_boundary_ring=False):
        """Mark sensor cell centers on an sensor_n×sensor_n grid over H×W. If skip_boundary_ring, omit outer row/column (interior only)."""
        sn = int(sensor_n)
        if sn <= 0:
            return
        if skip_boundary_ring and sn >= 3:
            ir = range(1, sn - 1)
            jr = range(1, sn - 1)
        else:
            ir = range(sn)
            jr = range(sn)
        xs = []
        ys = []
        for i in ir:
            yi = (i + 0.5) * H / sn
            for j in jr:
                xj = (j + 0.5) * W / sn
                xs.append(xj)
                ys.append(yi)
        ax.plot(
            xs,
            ys,
            linestyle="none",
            marker="o",
            color="white",
            markeredgecolor="black",
            markeredgewidth=mew,
            markersize=marker_ms,
            clip_on=True,
            zorder=10,
        )

    @classmethod
    def plot_scalar_grid(
        cls,
        grid_data,
        output_path,
        title="",
        vmin=None,
        vmax=None,
        cmap="viridis",
        cbar_label="",
        dpi=200,
        nan_fill_value=None,
        sensor_overlay_n=None,
        sensor_overlay_skip_boundary=False,
        clean_plot=True,
    ):
        """Plot a 2D scalar field. If nan_fill_value is set (e.g. 0.0), NaNs become that value (no gray mask). Otherwise NaN shown as gray.
        If sensor_overlay_n is set, draw white dots with black edges at sensor cell centers (origin lower, index space).
        If sensor_overlay_skip_boundary, do not draw the outer ring of sensors (avoids sitting on field edges).
        If clean_plot, fill extraction holes and despeckle before rendering."""
        fig, ax = plt.subplots(figsize=GRID_CONTOUR_FIGSIZE)
        data = np.asarray(grid_data, dtype=np.float64)
        if clean_plot:
            sentinel = 0.0 if nan_fill_value is None else float(nan_fill_value)
            data = cls.prepare_scalar_field_for_plot(
                data, hole_sentinel=sentinel).astype(np.float64)
        if nan_fill_value is not None:
            data = np.nan_to_num(data, nan=float(nan_fill_value), posinf=float(nan_fill_value), neginf=float(nan_fill_value))
            plot_data = data
        else:
            plot_data = np.ma.masked_invalid(data)
        if vmin is None:
            vmin = float(np.nanmin(data)) if np.any(np.isfinite(data)) else 0.0
        if vmax is None:
            vmax = float(np.nanmax(data)) if np.any(np.isfinite(data)) else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
        cmap_obj = plt.get_cmap(cmap)
        if nan_fill_value is None:
            cmap_obj.set_bad(color="gray", alpha=0.6)
        extent = grid_contour_extent(data.shape)
        im = ax.imshow(
            plot_data, cmap=cmap_obj, vmin=vmin, vmax=vmax, origin='lower',
            aspect='equal', interpolation='bilinear', extent=extent)
        if sensor_overlay_n is not None:
            Hg, Wg = int(data.shape[0]), int(data.shape[1])
            RandomCrackGenerator._draw_sensor_dot_overlay(
                ax,
                Hg,
                Wg,
                int(sensor_overlay_n),
                skip_boundary_ring=sensor_overlay_skip_boundary,
            )
        cbar = plt.colorbar(im, ax=ax, shrink=CBAR_SHRINK, pad=0.05)
        if cbar_label:
            cbar.set_label(cbar_label, fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        style_grid_contour_axes(ax, data.shape)
        plt.tight_layout()
        save_grid_contour_figure(fig, output_path, dpi=dpi, transparent=True)

    @classmethod
    def generate_frame_plots(cls, output_dir, frames_dir='frames', dpi=200, target_size=(256, 256)):
        """Generate PNG plots from VTU files for all simulation steps."""
        vtu_pattern = os.path.join(output_dir, 'phi*.vtu')
        vtu_files = sorted(glob.glob(vtu_pattern), key=cls.natural_key)
        if not vtu_files:
            tqdm.write(f"  Warning: No VTU files found in {output_dir}")
            return []
        frames_output_dir = os.path.join(output_dir, frames_dir)
        os.makedirs(frames_output_dir, exist_ok=True)
        tqdm.write(f"  Generating {len(vtu_files)} frame plots...")
        for idx, vtu_path in enumerate(tqdm(vtu_files, desc="  Plotting frames", leave=False)):
            try:
                grid_data = cls.read_vtu_to_grid(vtu_path, target_size=target_size)
                frame_path = os.path.join(frames_output_dir, f'frame_{idx:05d}.png')
                cls.plot_phase_field_grid(grid_data, frame_path, title=f'Phase Field Evolution (Step {idx})', cmap='seismic', dpi=dpi)
            except Exception as e:
                tqdm.write(f"  Warning: Failed to plot frame {idx}: {e}")
                continue
        tqdm.write(f"  ✓ Generated {len(vtu_files)} frame plots in {frames_output_dir}")
        return vtu_files

    @staticmethod
    def _mp4_duration_seconds(path):
        """Return container duration in seconds if ffprobe is available; else None (unknown)."""
        ffprobe = shutil.which("ffprobe")
        if not ffprobe or not os.path.isfile(path):
            return None
        try:
            out = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    path,
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            return float(out.stdout.strip())
        except Exception:
            return None

    @classmethod
    def create_video_from_frames(cls, frames_dir, output_path, fps=10):
        """Create MP4 from PNG frames. Prefers ffmpeg CLI (correct duration, +faststart); else imageio."""
        png_files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")), key=cls.natural_key)
        if not png_files:
            tqdm.write("  Warning: No PNG frames found in {}".format(frames_dir))
            return False
        n = len(png_files)
        fps = float(fps)
        if fps <= 0:
            fps = 10.0
        tqdm.write("  Creating video from {} frames @ {} fps...".format(n, fps))

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin and output_path.lower().endswith(".mp4"):
            pattern = os.path.join(os.path.abspath(frames_dir), "frame_%05d.png")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-start_number",
                "0",
                "-i",
                pattern,
                "-frames:v",
                str(n),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                os.path.abspath(output_path),
            ]
            try:
                subprocess.run(cmd, check=True, timeout=7200)
                if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
                    dur = cls._mp4_duration_seconds(output_path)
                    if dur is not None and dur < 0.05:
                        tqdm.write(
                            "  Warning: ffmpeg MP4 reports duration {:.6g}s; removing and retrying with imageio...".format(
                                dur
                            )
                        )
                        try:
                            os.remove(output_path)
                        except OSError:
                            pass
                    else:
                        tqdm.write("  ✓ Created video (ffmpeg): {}".format(output_path))
                        return True
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                tqdm.write("  Warning: ffmpeg CLI failed ({}), falling back to imageio...".format(e))

        if imageio is None:
            tqdm.write("  Warning: imageio not available, skipping video creation")
            return False
        try:
            import imageio.v2 as iio
        except ImportError:
            iio = imageio
        try:
            try:
                writer = iio.get_writer(
                    output_path,
                    fps=fps,
                    codec="libx264",
                    quality=8,
                    ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                )
            except TypeError:
                writer = iio.get_writer(output_path, fps=fps, codec="libx264", quality=8)
            with writer:
                for png_file in tqdm(png_files, desc="  Writing video", leave=False):
                    image = np.asarray(iio.imread(png_file))
                    if image.ndim == 2:
                        image = np.stack([image, image, image], axis=-1)
                    elif image.shape[2] == 4:
                        image = image[:, :, :3]
                    if image.dtype != np.uint8:
                        image = np.clip(image, 0, 255).astype(np.uint8)
                    writer.append_data(image)
            if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
                tqdm.write("  ✓ Created video (imageio): {}".format(output_path))
                return True
            tqdm.write("  Warning: Video file missing or empty after write: {}".format(output_path))
            return False
        except Exception as e:
            tqdm.write("  Warning: Failed to create video: {}".format(e))
            return False

    @classmethod
    def has_valid_vtu_files(cls, output_dir):
        """Check if output directory has valid VTU files."""
        vtu_pattern = os.path.join(output_dir, 'phi*.vtu')
        vtu_files = glob.glob(vtu_pattern)
        return len(vtu_files) > 0

    @staticmethod
    def plot_force_disp_from_file(output_dir, keyword='random_cracks', dpi=300):
        """Plot force-displacement curve from existing ForcevsDisp.txt file."""
        force_disp_file = os.path.join(output_dir, 'ForcevsDisp.txt')
        if not os.path.exists(force_disp_file):
            tqdm.write(f"  Warning: ForcevsDisp.txt not found in {output_dir}")
            return
        try:
            force_disp = np.loadtxt(force_disp_file)
            if force_disp.size == 0:
                tqdm.write(f"  Warning: ForcevsDisp.txt is empty")
                return
            if force_disp.ndim == 1:
                force_disp = force_disp.reshape(1, -1)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(force_disp[:, 0], force_disp[:, 1], 'k-', lw=2)
            ax.set_xlabel(r'Displacement', fontsize=15)
            ax.set_ylabel(r'Force', fontsize=15)
            ax.ticklabel_format(style='scientific', axis='x', scilimits=(0, 0))
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'ForcevsDisp_{keyword}.png')
            plt.savefig(output_path, dpi=dpi, transparent=False, bbox_inches='tight', facecolor='white')
            plt.close()
            tqdm.write(f"  ✓ Replotted force-displacement curve: {output_path}")
        except Exception as e:
            tqdm.write(f"  Warning: Failed to plot force-displacement curve: {e}")
            import traceback
            traceback.print_exc()

    @classmethod
    def _load_phase_array(cls, output_dir):
        """Load phase_field (T, H, W) from phase_evolution.npz or phase_evolution.pth. Build from VTU if missing. Returns array or None."""
        npz_path = os.path.join(output_dir, 'phase_evolution.npz')
        pth_path = os.path.join(output_dir, 'phase_evolution.pth')
        if os.path.isfile(npz_path):
            with np.load(npz_path) as z:
                if 'phase_field' in z:
                    return np.asarray(z['phase_field'])
        if os.path.isfile(pth_path) and torch is not None:
            try:
                d = torch.load(pth_path, map_location='cpu', weights_only=True)
            except TypeError:
                d = torch.load(pth_path, map_location='cpu')
            if isinstance(d, dict) and 'phase_field' in d:
                t = d['phase_field']
                return t.numpy() if hasattr(t, 'numpy') else np.asarray(t)
            if isinstance(d, torch.Tensor):
                return d.numpy() if hasattr(d, 'numpy') else np.asarray(d)
        # Build from VTU once
        if cls.has_valid_vtu_files(output_dir):
            cls.convert_vtu_to_data(output_dir, output_file='phase_evolution.npz')
            return cls._load_phase_array(output_dir)
        return None

    @classmethod
    def _find_propagation_window(cls, arr, max_steps=10):
        """Find the contiguous simulation steps where the crack propagates most (largest frame-to-frame change).
        Returns slice (start, end) so arr[start:end] are the propagation frames (typically 5--10 steps)."""
        T = arr.shape[0]
        if T <= 1:
            return (0, max(1, T))
        # Per-step activity: L1 change from frame t to t+1
        activity = np.zeros(T - 1, dtype=np.float64)
        for t in range(T - 1):
            activity[t] = np.sum(np.abs(arr[t + 1].astype(np.float64) - arr[t].astype(np.float64)))
        n_use = min(max_steps, T)
        if T <= n_use:
            return (0, T)
        # Sliding window: find start such that sum(activity[start:start+n_use-1]) is maximum
        window_sum = np.sum(activity[: n_use - 1])
        best_sum = window_sum
        best_start = 0
        for start in range(1, T - n_use + 1):
            window_sum = window_sum - activity[start - 1] + activity[start + n_use - 2]
            if window_sum > best_sum:
                best_sum = window_sum
                best_start = start
        return (best_start, best_start + n_use)

    @classmethod
    def extract_propagation_frames(cls, output_dir, arr, max_steps=10):
        """From full simulation array, detect propagation window (5--10 steps) and save as phase_evolution_propagation.npz."""
        start, end = cls._find_propagation_window(arr, max_steps=max_steps)
        subset = np.asarray(arr[start:end], dtype=np.float32)
        npz_path = os.path.join(output_dir, 'phase_evolution_propagation.npz')
        np.savez_compressed(npz_path, phase_field=subset)
        if torch is not None:
            pth_path = os.path.join(output_dir, 'phase_evolution_propagation.pth')
            torch.save({'phase_field': torch.from_numpy(subset)}, pth_path)
        tqdm.write(f"  ✓ Propagation window: sim steps {start}--{end-1} ({subset.shape[0]} frames) -> {npz_path}")

    @classmethod
    def generate_propagation_frame_plots(cls, output_dir, frames_dir='frames_propagation', dpi=200):
        """Generate PNG frames from phase_evolution_propagation.npz and create video."""
        npz_path = os.path.join(output_dir, 'phase_evolution_propagation.npz')
        if not os.path.isfile(npz_path):
            tqdm.write(f"  Warning: No phase_evolution_propagation.npz in {output_dir}")
            return []
        with np.load(npz_path) as z:
            if 'phase_field' not in z:
                tqdm.write(f"  Warning: No phase_field in {npz_path}")
                return []
            arr = np.asarray(z['phase_field'])
        if arr.ndim != 3:
            return []
        frames_output_dir = os.path.join(output_dir, frames_dir)
        os.makedirs(frames_output_dir, exist_ok=True)
        for idx in range(arr.shape[0]):
            frame_path = os.path.join(frames_output_dir, f'frame_{idx:05d}.png')
            field = cls.prepare_scalar_field_for_plot(arr[idx])
            cls.plot_phase_field_grid(
                field, frame_path, title=f'Phase field (propagation step {idx})', cmap='seismic', dpi=dpi,
                clean_plot=False,
            )
        return list(range(arr.shape[0]))

    @classmethod
    def run_interp_video_only(cls, output_dir, max_propagation_steps=10, dpi=200, frame_duration_sec=0.5):
        """From existing simulation: find the 5--10 steps where the crack propagates (largest frame-to-frame change), save those frames to video. No simulation run.
        frame_duration_sec: seconds per frame (default 0.5 -> 10 steps = 5 s video)."""
        arr = cls._load_phase_array(output_dir)
        if arr is None or arr.ndim != 3:
            tqdm.write(f"  Warning: No phase data in {output_dir}, skipping")
            return
        T = arr.shape[0]
        tqdm.write(f"  Simulation has {T} steps; detecting propagation window (max {max_propagation_steps} frames)")
        cls.extract_propagation_frames(output_dir, arr, max_steps=max_propagation_steps)
        n_frames = cls.generate_propagation_frame_plots(output_dir, frames_dir='frames_propagation', dpi=dpi)
        if n_frames:
            video_path = os.path.join(output_dir, 'phase_evolution_propagation.mp4')
            fps = 1.0 / max(0.01, float(frame_duration_sec))
            cls.create_video_from_frames(os.path.join(output_dir, 'frames_propagation'), video_path, fps=fps)
            tqdm.write(f"  ✓ Propagation video: {video_path} ({len(n_frames)} frames, {frame_duration_sec}s/frame -> {len(n_frames) * frame_duration_sec:.1f}s)")

    @classmethod
    def convert_vtu_to_data(cls, output_dir, output_file='phase_evolution.npz', target_size=(256, 256)):
        """Convert VTU files to step-wise arrays. Save phase_evolution.npz/.pth (phase only) and
        step_data.npz/.pth (phase_field, displacement, strain, stress) when displacement/strain/stress VTUs exist."""
        vtu_pattern = os.path.join(output_dir, 'phi*.vtu')
        vtu_files = sorted(glob.glob(vtu_pattern), key=cls.natural_key)
        if not vtu_files:
            tqdm.write("  Warning: No VTU files found in {}".format(output_dir))
            return
        tqdm.write("  Converting {} VTU files to data format...".format(len(vtu_files)))
        try:
            frames = []
            for vtu_path in tqdm(vtu_files, desc="  Reading phi VTU", leave=False):
                grid = cls.read_vtu_to_grid(vtu_path, target_size=target_size)
                frames.append(grid)
            if not frames:
                tqdm.write("  Warning: No frames loaded")
                return
            data_array = np.stack(frames, axis=0).astype(np.float32)
            H, W = data_array.shape[1], data_array.shape[2]
            tqdm.write("  Data shape: {} (time={}, height={}, width={})".format(data_array.shape, len(frames), H, W))
            output_path = os.path.join(output_dir, output_file)
            np.savez_compressed(output_path, phase_field=data_array)
            npz_size = os.path.getsize(output_path)
            tqdm.write("  Saved phase NPZ: {} ({:.2f} MB)".format(output_path, npz_size / (1024 * 1024)))
            if torch is not None:
                pth_path = os.path.join(output_dir, output_file.replace('.npz', '.pth'))
                torch.save(torch.from_numpy(data_array), pth_path)
                tqdm.write("  Saved phase PTH: {}".format(pth_path))

            # Displacement, strain, stress: match to phi step count (try index-based, then glob)
            step_data = {"phase_field": data_array}
            T = len(vtu_files)
            for prefix, reader, key in [
                ("displacement", lambda p: np.stack(cls.read_vtu_vector_to_grids(p, target_size=target_size), axis=0), "displacement"),
                ("strain", lambda p: np.stack(cls.read_vtu_tensor_to_grids(p, target_size=target_size), axis=0), "strain"),
                ("stress", lambda p: np.stack(cls.read_vtu_tensor_to_grids(p, target_size=target_size), axis=0), "stress")]:
                collected = []
                for i, vtu_path in enumerate(vtu_files):
                    base = os.path.basename(vtu_path)
                    if base.startswith("phi_") and base.endswith(".vtu"):
                        suffix = base[4:-4]
                    else:
                        suffix = None
                    if suffix is None:
                        break
                    cands = [os.path.join(output_dir, prefix + "_" + suffix + ".vtu"),
                             os.path.join(output_dir, prefix + "_{:06d}.vtu".format(i)),
                             os.path.join(output_dir, prefix + "_{}.vtu".format(i))]
                    other_path = None
                    for c in cands:
                        if os.path.isfile(c):
                            other_path = c
                            break
                    if other_path is None:
                        break
                    try:
                        arr = reader(other_path)
                        collected.append(arr)
                    except Exception:
                        break
                if len(collected) < T:
                    for glob_prefix in [prefix, prefix.capitalize(), prefix.title()]:
                        other_files = sorted(glob.glob(os.path.join(output_dir, glob_prefix + "*.vtu")), key=cls.natural_key)
                        if len(other_files) != T:
                            continue
                        collected = []
                        for op in other_files:
                            try:
                                arr = reader(op)
                                collected.append(arr)
                            except Exception:
                                collected = []
                                break
                        if len(collected) == T:
                            step_data[key] = np.stack(collected, axis=0).astype(np.float32)
                            tqdm.write("  Matched {} {} VTU files via glob (T={})".format(T, prefix, T))
                            break
                if len(collected) == T and key not in step_data:
                    step_data[key] = np.stack(collected, axis=0).astype(np.float32)
                    tqdm.write("  Matched {} {} VTU files (T={})".format(T, prefix, T))
                if key not in step_data:
                    tqdm.write("  Skipping {} (found {}/{} matching files)".format(prefix, len(collected), T))

            if any(k in step_data for k in ("displacement", "strain", "stress")):
                damage_threshold = getattr(cls, "DAMAGE_THRESHOLD_VIZ", 0.5)
                phi = step_data["phase_field"]
                for key in ("displacement", "strain", "stress"):
                    if key not in step_data:
                        continue
                    arr = step_data[key]
                    damaged = phi >= damage_threshold
                    if arr.ndim == 4:
                        damaged = damaged[:, None, :, :]
                    # Use 0 in fractured region (same as displacement) so strain/stress videos and npz stay finite
                    arr = np.where(damaged, 0.0, arr)
                    step_data[key] = arr.astype(np.float32)
                tqdm.write(
                    "  Displacement/strain/stress set to 0 where phase >= {} (fractured)".format(damage_threshold)
                )

            if len(step_data) > 1:
                step_npz = os.path.join(output_dir, "step_data.npz")
                np.savez_compressed(step_npz, **step_data)
                tqdm.write("  Saved step_data.npz: phase_field, " + ", ".join(k for k in step_data if k != "phase_field"))
                if torch is not None:
                    step_pth = os.path.join(output_dir, "step_data.pth")
                    torch.save({k: torch.from_numpy(v) for k, v in step_data.items()}, step_pth)
                    tqdm.write("  Saved step_data.pth")
        except Exception as e:
            tqdm.write("  Warning: Failed to convert VTU to data: {}".format(e))
            import traceback
            traceback.print_exc()

    @classmethod
    def _von_mises_2d(cls, s00, s11, s01):
        """Von Mises stress from 2D tensor components (s_xx, s_yy, s_xy)."""
        return np.sqrt(np.maximum(s00**2 + s11**2 - s00 * s11 + 3.0 * s01**2, 0.0)).astype(np.float32)

    @classmethod
    def _strain_frobenius_2d(cls, e00, e11, e01):
        """Frobenius norm of 2D symmetric strain (e_xx, e_yy, e_xy)."""
        return np.sqrt(e00**2 + e11**2 + 2.0 * e01**2).astype(np.float32)

    @classmethod
    def generate_phase_video_from_npz(cls, output_dir, dpi=200, fps=10):
        """Build phase_evolution.mp4 from phase_evolution.npz (no VTU). Used after VTU removal or to fix failed encodes."""
        npz_path = os.path.join(output_dir, "phase_evolution.npz")
        if not os.path.isfile(npz_path):
            return False
        try:
            with np.load(npz_path) as z:
                if "phase_field" not in z:
                    return False
                arr = np.asarray(z["phase_field"])
        except Exception as e:
            tqdm.write("  Warning: Could not read {}: {}".format(npz_path, e))
            return False
        if arr.ndim != 3 or arr.shape[0] == 0:
            return False
        frames_dir = os.path.join(output_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)
        for t in range(arr.shape[0]):
            frame_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
            field = cls.prepare_scalar_field_for_plot(arr[t])
            cls.plot_phase_field_grid(
                field, frame_path, title="Phase Field Evolution (Step {})".format(t), cmap="seismic", dpi=dpi,
                clean_plot=False,
            )
        video_path = os.path.join(output_dir, "phase_evolution.mp4")
        if imageio is None:
            tqdm.write("  Warning: imageio not available, cannot write {}".format(video_path))
            return False
        ok = cls.create_video_from_frames(frames_dir, video_path, fps=fps)
        return bool(ok)

    @classmethod
    def generate_step_field_frames_and_videos(cls, output_dir, dpi=200, fps=10,
                                              sensor_field_n=None, sensor_overlay_n=None):
        """From step_data.npz, generate frames and videos for displacement magnitude, strain (Frobenius), stress (von Mises)."""
        step_npz = os.path.join(output_dir, "step_data.npz")
        if not os.path.isfile(step_npz):
            return
        try:
            with np.load(step_npz) as z:
                step_data = dict(z)
        except Exception:
            return
        T_phase = step_data["phase_field"].shape[0]
        if "displacement" in step_data:
            arr = step_data["displacement"]
            if arr.ndim == 4 and arr.shape[1] == 2:
                T = min(T_phase, arr.shape[0])
                u0_raw = np.asarray(arr[:T, 0], dtype=np.float32)
                u1_raw = np.asarray(arr[:T, 1], dtype=np.float32)
                mag_raw = np.sqrt(u0_raw ** 2 + u1_raw ** 2).astype(np.float32)
                mag = np.empty_like(mag_raw)
                for t in range(T):
                    mag[t] = cls.prepare_scalar_field_for_plot(mag_raw[t], hole_sentinel=0.0)
                mag = np.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0) * M_TO_MM
                # Fixed colorbar across all frames (global range over time + space), mm
                u_min = float(np.nanmin(mag[:T]))
                u_max = float(np.nanmax(mag[:T]))
                if not np.isfinite(u_min) or not np.isfinite(u_max):
                    u_min, u_max = 0.0, 1.0
                elif u_max <= u_min:
                    u_max = u_min + 1.0
                frames_dir = os.path.join(output_dir, "frames_displacement")
                os.makedirs(frames_dir, exist_ok=True)
                for t in range(T):
                    out_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
                    cls.plot_scalar_grid(
                        mag[t],
                        out_path,
                        title="Displacement magnitude (step {})".format(t),
                        cbar_label=DISPLACEMENT_MAG_CBAR_LABEL,
                        cmap="viridis",
                        dpi=dpi,
                        vmin=u_min,
                        vmax=u_max,
                        nan_fill_value=0.0,
                        clean_plot=False,
                    )
                tqdm.write(
                    "  Displacement video colorbar fixed: |u| [mm] in [{:.6g}, {:.6g}]".format(u_min, u_max))
                video_path = os.path.join(output_dir, "displacement_evolution.mp4")
                if imageio is not None and T > 0:
                    cls.create_video_from_frames(frames_dir, video_path, fps=fps)
                tqdm.write("  Frames and video: frames_displacement ({} steps)".format(T))

        if "strain" in step_data:
            arr = step_data["strain"]
            T = min(T_phase, arr.shape[0])
            e00 = np.nan_to_num(arr[:T, 0], nan=0.0, posinf=0.0, neginf=0.0)
            e01 = np.nan_to_num(arr[:T, 1], nan=0.0, posinf=0.0, neginf=0.0)
            e10 = np.nan_to_num(arr[:T, 2], nan=0.0, posinf=0.0, neginf=0.0)
            e11 = np.nan_to_num(arr[:T, 3], nan=0.0, posinf=0.0, neginf=0.0)
            eq = cls._strain_frobenius_2d(e00, e11, 0.5 * (e01 + e10))
            eq_min = float(np.min(eq))
            eq_max = float(np.max(eq))
            if not np.isfinite(eq_min) or not np.isfinite(eq_max):
                eq_min, eq_max = 0.0, 1.0
            elif eq_max <= eq_min:
                eq_max = eq_min + 1.0
            frames_dir = os.path.join(output_dir, "frames_strain")
            os.makedirs(frames_dir, exist_ok=True)
            for t in range(T):
                out_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
                cls.plot_scalar_grid(
                    eq[t],
                    out_path,
                    title="Strain (Frobenius) (step {})".format(t),
                    cbar_label=r"$\|\varepsilon\|$",
                    cmap="plasma",
                    dpi=dpi,
                    vmin=eq_min,
                    vmax=eq_max,
                )
            tqdm.write("  Strain video colorbar fixed: ||ε||_F in [{:.6g}, {:.6g}]".format(eq_min, eq_max))
            video_path = os.path.join(output_dir, "strain_evolution.mp4")
            if imageio is not None and T > 0:
                cls.create_video_from_frames(frames_dir, video_path, fps=fps)
            tqdm.write("  Frames and video: frames_strain ({} steps)".format(T))

        if "stress" in step_data:
            arr = step_data["stress"]
            T = min(T_phase, arr.shape[0])
            s00 = np.nan_to_num(arr[:T, 0], nan=0.0, posinf=0.0, neginf=0.0)
            s01 = np.nan_to_num(arr[:T, 1], nan=0.0, posinf=0.0, neginf=0.0)
            s10 = np.nan_to_num(arr[:T, 2], nan=0.0, posinf=0.0, neginf=0.0)
            s11 = np.nan_to_num(arr[:T, 3], nan=0.0, posinf=0.0, neginf=0.0)
            s_xy = 0.5 * (s01 + s10)
            vm = cls._von_mises_2d(s00, s11, s_xy)
            vm_min = float(np.min(vm))
            vm_max = float(np.max(vm))
            if not np.isfinite(vm_min) or not np.isfinite(vm_max):
                vm_min, vm_max = 0.0, 1.0
            elif vm_max <= vm_min:
                vm_max = vm_min + 1.0
            frames_dir = os.path.join(output_dir, "frames_stress")
            os.makedirs(frames_dir, exist_ok=True)
            for t in range(T):
                out_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
                cls.plot_scalar_grid(
                    vm[t],
                    out_path,
                    title="Von Mises stress (step {})".format(t),
                    cbar_label=r"$\sigma_{\mathrm{vm}}$",
                    cmap="hot",
                    dpi=dpi,
                    vmin=vm_min,
                    vmax=vm_max,
                )
            tqdm.write("  Stress video colorbar fixed: σ_vm in [{:.6g}, {:.6g}]".format(vm_min, vm_max))
            video_path = os.path.join(output_dir, "stress_evolution.mp4")
            if imageio is not None and T > 0:
                cls.create_video_from_frames(frames_dir, video_path, fps=fps)
            tqdm.write("  Frames and video: frames_stress ({} steps)".format(T))

        cls._generate_displacement_sensor_blurry_video(
            output_dir,
            dpi=dpi,
            fps=fps,
            field_n=sensor_field_n,
            overlay_n=sensor_overlay_n,
        )

    @classmethod
    def _displacement_sensor_blurry_basename(cls, field_n=None, overlay_n=None):
        """Stem for frames dir and evolution mp4: 33×33 overlay, 32×32 field."""
        ov = cls.DISPLACEMENT_SENSOR_OVERLAY_N if overlay_n is None else int(overlay_n)
        fn = cls.DISPLACEMENT_SENSOR_FIELD_N if field_n is None else int(field_n)
        return "displacement_sensor{}x{}_{}field".format(ov, ov, fn)

    @classmethod
    def _generate_displacement_sensor_blurry_video(cls, output_dir, dpi=200, fps=10, field_n=None, overlay_n=None):
        """Optional extra: blurry |u| from field_n×field_n down/up sample (no sensor dot overlay)."""
        if field_n is None:
            field_n = cls.DISPLACEMENT_SENSOR_FIELD_N
        if overlay_n is None:
            overlay_n = cls.DISPLACEMENT_SENSOR_OVERLAY_N
        step_npz = os.path.join(output_dir, "step_data.npz")
        if not os.path.isfile(step_npz):
            return
        try:
            with np.load(step_npz) as z:
                step_data = dict(z)
        except Exception:
            return
        if "displacement" not in step_data:
            return
        arr = step_data["displacement"]
        if arr.ndim != 4 or arr.shape[1] != 2:
            return
        T_phase = step_data["phase_field"].shape[0]
        T = min(T_phase, arr.shape[0])
        u0 = np.nan_to_num(arr[:T, 0], nan=0.0, posinf=0.0, neginf=0.0)
        u1 = np.nan_to_num(arr[:T, 1], nan=0.0, posinf=0.0, neginf=0.0)
        mag = np.sqrt(u0**2 + u1**2).astype(np.float32)
        mag = np.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0)
        u_min_m = float(np.nanmin(mag[:T]))
        u_max_m = float(np.nanmax(mag[:T]))
        if not np.isfinite(u_min_m) or not np.isfinite(u_max_m):
            u_min_m, u_max_m = 0.0, 1.0
        elif u_max_m <= u_min_m:
            u_max_m = u_min_m + 1.0
        u_min = u_min_m * M_TO_MM
        u_max = u_max_m * M_TO_MM
        base = cls._displacement_sensor_blurry_basename(field_n=field_n, overlay_n=overlay_n)
        frames_dir = os.path.join(output_dir, "frames_{}".format(base))
        os.makedirs(frames_dir, exist_ok=True)
        for t in range(T):
            mag_t = cls.prepare_scalar_field_for_plot(mag[t], hole_sentinel=0.0) * M_TO_MM
            blurry = cls._sensor_downsample_upsample_scalar_grid(mag_t, field_n)
            out_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
            cls.plot_scalar_grid(
                blurry,
                out_path,
                title=r"$|u|$ (sensors), step {}".format(t),
                cbar_label=DISPLACEMENT_MAG_CBAR_LABEL,
                cmap="viridis",
                dpi=dpi,
                vmin=u_min,
                vmax=u_max,
                nan_fill_value=0.0,
                clean_plot=False,
            )
        video_name = "{}_evolution.mp4".format(base)
        video_path = os.path.join(output_dir, video_name)
        tqdm.write(
            "  Sensor blurry |u| [mm] ({}×{} grid, {}×{} field): color scale [{:.6g}, {:.6g}]; -> {} / {}".format(
                overlay_n,
                overlay_n,
                field_n,
                field_n,
                u_min,
                u_max,
                frames_dir,
                video_name,
            )
        )
        if imageio is not None and T > 0:
            cls.create_video_from_frames(frames_dir, video_path, fps=fps)

    PROFILE_FILENAME = "initial_config_profile.npz"

    @classmethod
    def save_initial_config_profile(cls, base_output_dir, all_configs, crack_width, domain_bounds, mesh_cells, random_seed):
        """Save crack parameters for all configs to npz for reproducibility."""
        meta = {"num_configs": len(all_configs),
                "crack_width": np.float64(crack_width),
                "domain_bounds": np.array(domain_bounds, dtype=np.float64),
                "mesh_cells": np.int64(mesh_cells),
                "random_seed": np.int64(-1 if random_seed is None else random_seed)}
        data = dict(meta)
        for cfg in all_configs:
            idx = cfg["idx"]
            cracks = cfg["cracks"]
            arr = np.array([[c["center"][0], c["center"][1], c["length"], c["angle"]] for c in cracks], dtype=np.float64)
            data["config_{:03d}_cracks".format(idx)] = arr
        path = os.path.join(base_output_dir, cls.PROFILE_FILENAME)
        np.savez_compressed(path, **data)
        tqdm.write("  Saved initial config profile: {} ({} configs)".format(path, len(all_configs)))

    @classmethod
    def load_initial_config_profile(cls, base_output_dir):
        """Load crack parameters from npz. Returns (all_crack_params, crack_width, domain_bounds, mesh_cells, random_seed) or None."""
        path = os.path.join(base_output_dir, cls.PROFILE_FILENAME)
        if not os.path.isfile(path):
            return None
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.keys())
            meta_keys = ["num_configs", "crack_width", "domain_bounds", "mesh_cells", "random_seed"]
            if not all(k in keys for k in meta_keys):
                return None
            num_configs = int(z["num_configs"])
            crack_width = float(z["crack_width"])
            domain_bounds = tuple(z["domain_bounds"].tolist())
            mesh_cells = int(z["mesh_cells"])
            rs = int(z["random_seed"])
            random_seed = None if rs < 0 else rs
            all_crack_params = []
            for i in range(1, num_configs + 1):
                key = "config_{:03d}_cracks".format(i)
                if key not in z:
                    return None
                arr = z[key]
                cracks = [{"center": (float(arr[j, 0]), float(arr[j, 1])), "length": float(arr[j, 2]), "angle": float(arr[j, 3])} for j in range(arr.shape[0])]
                all_crack_params.append(cracks)
        return (all_crack_params, crack_width, domain_bounds, mesh_cells, random_seed)

    @classmethod
    def _video_file_ok(cls, path, min_bytes=256):
        if not os.path.isfile(path) or os.path.getsize(path) < min_bytes:
            return False
        if path.lower().endswith(".mp4"):
            d = cls._mp4_duration_seconds(path)
            if d is not None and d < 0.05:
                return False
        return True

    @classmethod
    def _ensure_videos_for_config_dir(cls, output_dir, args):
        """Ensure phase/displacement (and optional propagation) videos exist when npz data is present. Returns True on success."""
        phase_npz = os.path.join(output_dir, "phase_evolution.npz")
        if not os.path.isfile(phase_npz):
            return True
        dpi = getattr(args, "plot_dpi", 200)
        fps = 10
        max_prop = getattr(args, "interp_num_steps", 10)
        prop_dur = getattr(args, "propagation_frame_duration", 0.5)
        force = getattr(args, "regenerate_videos_force", False)
        ok = True
        phase_mp4 = os.path.join(output_dir, "phase_evolution.mp4")
        sensor_field_n = int(getattr(args, "sensor_field_n", cls.DISPLACEMENT_SENSOR_FIELD_N))
        sensor_overlay_n = int(getattr(args, "sensor_overlay_n", cls.DISPLACEMENT_SENSOR_OVERLAY_N))
        if force or not cls._video_file_ok(phase_mp4):
            tqdm.write("  Ensuring phase_evolution.mp4 from npz: {}".format(output_dir))
            if not cls.generate_phase_video_from_npz(output_dir, dpi=dpi, fps=fps):
                tqdm.write("  ERROR: Could not create phase_evolution.mp4 in {}".format(output_dir))
                ok = False
        step_npz = os.path.join(output_dir, "step_data.npz")
        if os.path.isfile(step_npz):
            need_step = force
            try:
                with np.load(step_npz) as z:
                    keys = list(z.keys())
                    if "displacement" in keys and (force or not cls._video_file_ok(os.path.join(output_dir, "displacement_evolution.mp4"))):
                        need_step = True
                    if "strain" in keys and (force or not cls._video_file_ok(os.path.join(output_dir, "strain_evolution.mp4"))):
                        need_step = True
                    if "stress" in keys and (force or not cls._video_file_ok(os.path.join(output_dir, "stress_evolution.mp4"))):
                        need_step = True
            except Exception as e:
                tqdm.write("  Warning: could not read step_data.npz in {}: {}".format(output_dir, e))
                need_step = force
            if need_step:
                tqdm.write("  Ensuring step field videos from step_data.npz: {}".format(output_dir))
                cls.generate_step_field_frames_and_videos(
                    output_dir,
                    dpi=dpi,
                    fps=fps,
                    sensor_field_n=sensor_field_n,
                    sensor_overlay_n=sensor_overlay_n,
                )
                try:
                    with np.load(step_npz) as z:
                        if "displacement" in z and not cls._video_file_ok(os.path.join(output_dir, "displacement_evolution.mp4")):
                            if imageio is None:
                                tqdm.write("  ERROR: displacement_evolution.mp4 missing and imageio unavailable")
                                ok = False
                            else:
                                tqdm.write("  ERROR: displacement_evolution.mp4 still missing after step field export")
                                ok = False
                except Exception:
                    pass
            else:
                # Other step-field MP4s already OK; still create sensor-grid |u| blur if missing (older runs pre-date this output)
                sensor_mp4 = os.path.join(
                    output_dir,
                    "{}_evolution.mp4".format(
                        cls._displacement_sensor_blurry_basename(
                            field_n=sensor_field_n, overlay_n=sensor_overlay_n
                        )
                    ),
                )
                try:
                    with np.load(step_npz) as z:
                        has_disp = "displacement" in z
                except Exception:
                    has_disp = False
                if has_disp and (force or not cls._video_file_ok(sensor_mp4)):
                    tqdm.write(
                        "  Ensuring displacement sensor blur ({}×{} dots, {}×{} field) only: {}".format(
                            sensor_overlay_n,
                            sensor_overlay_n,
                            sensor_field_n,
                            sensor_field_n,
                            output_dir,
                        )
                    )
                    cls._generate_displacement_sensor_blurry_video(
                        output_dir,
                        dpi=dpi,
                        fps=fps,
                        field_n=sensor_field_n,
                        overlay_n=sensor_overlay_n,
                    )
        if imageio is None:
            if not cls._video_file_ok(phase_mp4):
                tqdm.write("  ERROR: imageio is required for MP4 output; install imageio (and imageio-ffmpeg if needed).")
                ok = False
            return ok
        prop_mp4 = os.path.join(output_dir, "phase_evolution_propagation.mp4")
        if force or not cls._video_file_ok(prop_mp4):
            tqdm.write("  Ensuring phase_evolution_propagation.mp4: {}".format(output_dir))
            try:
                cls.run_interp_video_only(output_dir, max_propagation_steps=max_prop, dpi=dpi, frame_duration_sec=prop_dur)
            except Exception as e:
                tqdm.write("  Warning: propagation video failed for {}: {}".format(output_dir, e))
        return ok

    @classmethod
    def _run_regenerate_videos(cls, args):
        """For each config_* under output_dir with phase_evolution.npz, ensure evolution videos exist (recover after skipped runs or failed encodes)."""
        base_output_dir = args.output_dir
        config_dirs = []
        if os.path.isdir(base_output_dir):
            for name in sorted(os.listdir(base_output_dir)):
                if re.match(r"^config_\d+$", name):
                    config_dirs.append(os.path.join(base_output_dir, name))
        if not config_dirs:
            tqdm.write("No config_* directories under {}".format(base_output_dir))
            return
        tqdm.write("=" * 70)
        tqdm.write("Ensure evolution videos from saved npz (phase, displacement, strain, stress, propagation, sensor blur)")
        tqdm.write("=" * 70)
        failed = []
        any_phase_npz = False
        for output_dir in tqdm(config_dirs, desc="Videos"):
            tqdm.write("\n  {}".format(output_dir))
            if os.path.isfile(os.path.join(output_dir, "phase_evolution.npz")):
                any_phase_npz = True
            if not cls._ensure_videos_for_config_dir(output_dir, args):
                failed.append(output_dir)
        tqdm.write("\n" + "=" * 70)
        if failed:
            tqdm.write("FAILED ({} dirs): {}".format(len(failed), failed))
            raise SystemExit(1)
        if not any_phase_npz:
            tqdm.write("No phase_evolution.npz in any config dir; nothing to verify.")
        else:
            tqdm.write("All videos verified OK.")
        tqdm.write("=" * 70)

    @classmethod
    def _run_interp_video_only(cls, args):
        """Process only existing config dirs: find simulation steps where crack propagates (5--10 steps), save to video. No simulation."""
        base_output_dir = args.output_dir
        max_propagation_steps = getattr(args, 'interp_num_steps', 10)
        # Discover config dirs: scan for config_XXX subdirs; if none, use base dir as single config
        config_dirs = []
        if os.path.isdir(base_output_dir):
            for name in sorted(os.listdir(base_output_dir)):
                if re.match(r'^config_\d+$', name):
                    config_dirs.append(os.path.join(base_output_dir, name))
        if not config_dirs:
            config_dirs = [base_output_dir]
        to_process = []
        for d in config_dirs:
            # Prefer npz; also accept VTU or pth
            has_npz = os.path.isfile(os.path.join(d, 'phase_evolution.npz'))
            has_vtu = cls.has_valid_vtu_files(d)
            has_pth = os.path.isfile(os.path.join(d, 'phase_evolution.pth'))
            if has_npz or has_vtu or has_pth:
                to_process.append(d)
        if not to_process:
            tqdm.write(f"No config dirs with VTU or phase_evolution found under {base_output_dir}")
            return
        tqdm.write("="*70)
        tqdm.write("Propagation video only (no simulations): detect 5--{} steps where crack propagates, save video".format(max_propagation_steps))
        tqdm.write("="*70)
        frame_duration_sec = getattr(args, 'propagation_frame_duration', 0.5)
        for output_dir in tqdm(to_process, desc="Propagation video"):
            tqdm.write(f"\n  Processing: {output_dir}")
            cls.run_interp_video_only(output_dir, max_propagation_steps=max_propagation_steps, dpi=args.plot_dpi, frame_duration_sec=frame_duration_sec)
        tqdm.write("\n" + "="*70)
        tqdm.write("Done.")
        tqdm.write("="*70)

    @classmethod
    def _run_replace_failed_config(cls, args):
        """Remove one config directory, draw new random cracks into the profile, save a fresh initial phase plot."""
        base_output_dir = args.output_dir
        cid = args.config_id
        if cid is None:
            raise SystemExit("ERROR: --replace_failed_config requires --config_id N")
        loaded = cls.load_initial_config_profile(base_output_dir)
        if loaded is None:
            raise SystemExit("ERROR: Could not load initial_config_profile.npz in {}".format(base_output_dir))
        all_crack_params, crack_width, domain_bounds, mesh_cells, _rs = loaded
        n = len(all_crack_params)
        if cid < 1 or cid > n:
            raise SystemExit("ERROR: --config_id {} out of range (profile has 1..{})".format(cid, n))
        args.mesh_cells = mesh_cells
        args.crack_width = crack_width
        rng_seed = (int(time.time() * 1000) % (2**31 - 1)) + 10007 * cid
        np.random.seed(rng_seed)
        num_cracks = args.num_cracks if args.num_cracks is not None else np.random.randint(5, 11)
        new_cracks = cls.generate_cracks(
            num_cracks, domain_bounds, args.min_crack_length, args.max_crack_length,
            args.min_boundary_dist, crack_width, seed=None)
        if len(new_cracks) == 0:
            raise SystemExit("ERROR: Could not place any new cracks; adjust --min_len/--max_len or boundary distance")
        tqdm.write("=" * 70)
        tqdm.write("Replace failed config {:03d}: new random geometry ({} cracks, draw id {})".format(cid, len(new_cracks), rng_seed))
        tqdm.write("=" * 70)
        all_crack_params[cid - 1] = new_cracks
        all_cfgs = [{"idx": i + 1, "cracks": all_crack_params[i]} for i in range(n)]
        cls.save_initial_config_profile(base_output_dir, all_cfgs, crack_width, domain_bounds, mesh_cells, None)
        config_output_dir = os.path.join(base_output_dir, "config_{:03d}".format(cid))
        if os.path.isdir(config_output_dir):
            shutil.rmtree(config_output_dir)
        os.makedirs(config_output_dir, exist_ok=True)
        mesh = generate_mesh(
            Rectangle(Point(domain_bounds[0], domain_bounds[2]), Point(domain_bounds[1], domain_bounds[3])),
            mesh_cells)
        V = FunctionSpace(mesh, "CG", 1)
        precrack_functions = [
            cls.create_crack_function(
                {"center": (c["center"][0], c["center"][1]), "length": c["length"], "angle": c["angle"]},
                crack_width,
            )
            for c in new_cracks
        ]
        prefix = "initial_phase_field_{:03d}".format(cid) if n > 1 else "initial_phase_field"
        cls.plot_initial_phase_field(mesh, precrack_functions, V, config_output_dir, prefix=prefix, dpi=args.plot_dpi)
        tqdm.write("  Updated profile and saved {}.".format(os.path.join(config_output_dir, "{}.png".format(prefix))))

    @classmethod
    def _backup_or_restore(cls, original_path, backup_suffix="_orig", force_restore=False):
        """Ensure `<stem><backup_suffix><ext>` exists alongside `original_path`.

        - If backup is absent, copy original -> backup (one-time snapshot).
        - If backup exists and force_restore is True, restore original from backup.
        Returns True if a usable original now exists.
        """
        if not os.path.isfile(original_path):
            return False
        stem, ext = os.path.splitext(original_path)
        backup_path = stem + backup_suffix + ext
        if not os.path.isfile(backup_path):
            shutil.copy2(original_path, backup_path)
            tqdm.write("  Backup created: {}".format(os.path.basename(backup_path)))
        elif force_restore:
            shutil.copy2(backup_path, original_path)
            tqdm.write("  Restored from backup: {}".format(os.path.basename(backup_path)))
        return True

    @classmethod
    def _despeckle_phase_array(cls, arr, *, sigma=1.5):
        """Smooth each (H, W) frame of a (T, H, W) phase field via Gaussian filter.

        The 512x512 phase field is sampled from FEM nodal values; this produces a
        characteristic 0/non-zero alternation along the smooth interface band that
        renders as heavy speckling under `seismic`. A small Gaussian (default
        sigma=1.5) fills the gaps to recover the underlying smooth interface
        without thickening real cracks meaningfully.
        """
        out = np.empty_like(arr, dtype=np.float32)
        for t in range(arr.shape[0]):
            out[t] = cls._smooth_scalar_field_2d(arr[t], sigma=sigma)
        return out

    @classmethod
    def _despeckle_displacement_array(cls, arr, *, sigma=1.0):
        """Smooth each (H, W) channel of a (T, 2, H, W) displacement array via Gaussian filter."""
        out = np.empty_like(arr, dtype=np.float32)
        for t in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                out[t, c] = cls._smooth_scalar_field_2d(arr[t, c], sigma=sigma)
        return out

    @classmethod
    def _despeckle_phase_npz(cls, npz_path, pth_path, force_restore):
        """Backup-once, despeckle phase_field, rewrite npz/pth (pth saved as bare tensor)."""
        if not cls._backup_or_restore(npz_path, force_restore=force_restore):
            return
        with np.load(npz_path) as z:
            phase = np.asarray(z["phase_field"], dtype=np.float32)
        cleaned = cls._despeckle_phase_array(phase)
        np.savez_compressed(npz_path, phase_field=cleaned)
        tqdm.write("  Rewrote {} (phase_field, T={})".format(os.path.basename(npz_path), cleaned.shape[0]))
        if torch is not None and os.path.isfile(pth_path):
            cls._backup_or_restore(pth_path, force_restore=force_restore)
            torch.save(torch.from_numpy(cleaned), pth_path)
            tqdm.write("  Rewrote {}".format(os.path.basename(pth_path)))

    @classmethod
    def _despeckle_phase_propagation_npz(cls, npz_path, pth_path, force_restore):
        """Backup-once, despeckle phase_field, rewrite propagation npz/pth (pth saved as dict)."""
        if not cls._backup_or_restore(npz_path, force_restore=force_restore):
            return
        with np.load(npz_path) as z:
            phase = np.asarray(z["phase_field"], dtype=np.float32)
        cleaned = cls._despeckle_phase_array(phase)
        np.savez_compressed(npz_path, phase_field=cleaned)
        tqdm.write("  Rewrote {} (phase_field, T={})".format(os.path.basename(npz_path), cleaned.shape[0]))
        if torch is not None and os.path.isfile(pth_path):
            cls._backup_or_restore(pth_path, force_restore=force_restore)
            torch.save({"phase_field": torch.from_numpy(cleaned)}, pth_path)
            tqdm.write("  Rewrote {}".format(os.path.basename(pth_path)))

    @classmethod
    def _despeckle_step_data_npz(cls, npz_path, pth_path, force_restore):
        """Backup-once, despeckle phase_field and displacement in step_data, rewrite npz/pth."""
        if not cls._backup_or_restore(npz_path, force_restore=force_restore):
            return
        cleaned = {}
        with np.load(npz_path) as z:
            keys = list(z.files)
            for key in keys:
                cleaned[key] = np.asarray(z[key])
        if "phase_field" in cleaned:
            cleaned["phase_field"] = cls._despeckle_phase_array(
                cleaned["phase_field"].astype(np.float32))
            tqdm.write("  Despeckled step_data phase_field (T={})".format(cleaned["phase_field"].shape[0]))
        if "displacement" in cleaned:
            disp = cleaned["displacement"].astype(np.float32)
            if disp.ndim == 4 and disp.shape[1] == 2:
                cleaned["displacement"] = cls._despeckle_displacement_array(disp)
                tqdm.write("  Despeckled step_data displacement (T={}, components=2)".format(disp.shape[0]))
            else:
                cleaned["displacement"] = disp
                tqdm.write("  Skipped displacement (unexpected shape {})".format(disp.shape))
        np.savez_compressed(npz_path, **cleaned)
        tqdm.write("  Rewrote {} (keys: {})".format(os.path.basename(npz_path), ", ".join(cleaned.keys())))
        if torch is not None and os.path.isfile(pth_path):
            cls._backup_or_restore(pth_path, force_restore=force_restore)
            torch.save({k: torch.from_numpy(v) for k, v in cleaned.items()}, pth_path)
            tqdm.write("  Rewrote {}".format(os.path.basename(pth_path)))

    @classmethod
    def _run_despeckle_ground_truth(cls, args):
        """For each config_* under output_dir, despeckle phase_field and displacement on disk.

        Always restores from ``*_orig.*`` backups (if present) before despeckling,
        so re-running with updated despeckle logic is idempotent. The legacy
        ``--despeckle_ground_truth_force`` flag is retained for compatibility and is a no-op.
        """
        base_output_dir = args.output_dir
        force = True
        config_dirs = []
        if os.path.isdir(base_output_dir):
            for name in sorted(os.listdir(base_output_dir)):
                if re.match(r"^config_\d+$", name):
                    config_dirs.append(os.path.join(base_output_dir, name))
        if not config_dirs:
            tqdm.write("No config_* directories under {}".format(base_output_dir))
            return
        tqdm.write("=" * 70)
        tqdm.write("Smooth ground truth (Gaussian) under {}".format(base_output_dir))
        tqdm.write("Backups use *_orig suffix; auto-restore-then-resmooth on every run.")
        tqdm.write("=" * 70)
        for output_dir in tqdm(config_dirs, desc="Despeckle"):
            tqdm.write("\n  {}".format(output_dir))
            cls._despeckle_step_data_npz(
                os.path.join(output_dir, "step_data.npz"),
                os.path.join(output_dir, "step_data.pth"),
                force_restore=force,
            )
            cls._despeckle_phase_npz(
                os.path.join(output_dir, "phase_evolution.npz"),
                os.path.join(output_dir, "phase_evolution.pth"),
                force_restore=force,
            )
            cls._despeckle_phase_propagation_npz(
                os.path.join(output_dir, "phase_evolution_propagation.npz"),
                os.path.join(output_dir, "phase_evolution_propagation.pth"),
                force_restore=force,
            )
        tqdm.write("\n" + "=" * 70)
        tqdm.write("Done.")
        tqdm.write("=" * 70)

    @classmethod
    def run(cls, args):
        """Main execution method."""
        cls._normalize_sensor_args(args)

        # Propagation video only: from existing sim, find steps where crack propagates (5--10), save video. No simulation.
        if getattr(args, 'interp_video_only', False):
            cls._run_interp_video_only(args)
            return

        if getattr(args, "regenerate_videos", False):
            cls._run_regenerate_videos(args)
            return

        if getattr(args, "despeckle_ground_truth", False):
            cls._run_despeckle_ground_truth(args)
            return

        if getattr(args, "replace_failed_config", False):
            cls._run_replace_failed_config(args)
            return

        domain_bounds = (-0.5, 0.5, -0.5, 0.5)
        domain_size = 1.0

        if args.crack_width is None:
            cell_size = domain_size / args.mesh_cells
            args.crack_width = 2.5 * cell_size
            tqdm.write(f"Auto-calculated crack width: {args.crack_width:.6f} (based on mesh resolution)")

        tqdm.write("="*70)
        tqdm.write("Random Crack Generation - Phase Field Fracture Simulation")
        tqdm.write("="*70)
        tqdm.write(f"Domain: [{domain_bounds[0]}, {domain_bounds[1]}] x [{domain_bounds[2]}, {domain_bounds[3]}]")
        tqdm.write(f"Mesh cells: {args.mesh_cells} per dimension")
        tqdm.write(f"Mesh cell size: ~{domain_size/args.mesh_cells:.6f}")
        tqdm.write(f"Crack width: {args.crack_width:.6f} ({args.crack_width/(domain_size/args.mesh_cells):.1f}x mesh cell size)")
        tqdm.write(f"Number of configurations: {args.num_configs}")
        tqdm.write("="*70)

        base_output_dir = args.output_dir
        os.makedirs(base_output_dir, exist_ok=True)

        profile_path = os.path.join(base_output_dir, cls.PROFILE_FILENAME)
        run_single_config_id = getattr(args, 'config_id', None)
        if run_single_config_id is not None:
            if not os.path.isfile(profile_path):
                raise SystemExit("  ERROR: --config_id requires initial_config_profile.npz in output_dir. Run initial generation first or use --load_profile from base dir.")
            loaded = cls.load_initial_config_profile(base_output_dir)
            if loaded is None:
                raise SystemExit("  ERROR: Could not load profile from {}.".format(profile_path))
            all_crack_params_full, crack_width, domain_bounds, mesh_cells, _ = loaded
            n_total = len(all_crack_params_full)
            if run_single_config_id < 1 or run_single_config_id > n_total:
                raise SystemExit("  ERROR: --config_id {} out of range (profile has 1..{}).".format(run_single_config_id, n_total))
            all_crack_params = [all_crack_params_full[run_single_config_id - 1]]
            args.crack_width = crack_width
            args.mesh_cells = mesh_cells
            args.num_configs = n_total
            use_profile = True
            tqdm.write("  Running single config {} from profile (of {} total).".format(run_single_config_id, n_total))
        else:
            use_profile = os.path.isfile(profile_path) and (getattr(args, 'load_profile', False) or args.plot_only)

        if use_profile and run_single_config_id is None:
            loaded = cls.load_initial_config_profile(base_output_dir)
            if loaded is None:
                tqdm.write("  WARNING: Profile file missing or invalid, generating new configurations.")
                use_profile = False
            else:
                all_crack_params, crack_width, domain_bounds, mesh_cells, _ = loaded
                args.crack_width = crack_width
                args.mesh_cells = mesh_cells
                args.num_configs = len(all_crack_params)
                tqdm.write("  Loaded initial config profile ({} configs), skipping random generation.".format(len(all_crack_params)))

        if not use_profile:
            if args.crack_width is None:
                cell_size = domain_size / args.mesh_cells
                args.crack_width = 2.5 * cell_size

        tqdm.write("\nGenerating mesh...")
        mesh = generate_mesh(Rectangle(Point(domain_bounds[0], domain_bounds[2]), Point(domain_bounds[1], domain_bounds[3])), args.mesh_cells)
        V = FunctionSpace(mesh, 'CG', 1)
        W = VectorFunctionSpace(mesh, 'CG', 1)
        WW = FunctionSpace(mesh, 'DG', 0)

        all_configs = []

        tqdm.write("\n" + "="*70)
        tqdm.write("PHASE 1: Generating all configurations and saving initial phase fields")
        tqdm.write("="*70)

        if use_profile:
            num_configs_for_naming = args.num_configs
            for config_idx, cracks in enumerate(all_crack_params):
                idx_onebased = run_single_config_id if run_single_config_id is not None else (config_idx + 1)
                config_output_dir = os.path.join(base_output_dir, 'config_{:03d}'.format(idx_onebased)) if (num_configs_for_naming > 1 or run_single_config_id is not None) else base_output_dir
                os.makedirs(config_output_dir, exist_ok=True)
                precrack_functions = [cls.create_crack_function({'center': (c['center'][0], c['center'][1]), 'length': c['length'], 'angle': c['angle']}, args.crack_width) for c in cracks]
                all_configs.append({'idx': idx_onebased, 'cracks': cracks, 'precrack_functions': precrack_functions, 'output_dir': config_output_dir})
                if args.plot_initial:
                    try:
                        prefix = 'initial_phase_field_{:03d}'.format(idx_onebased) if num_configs_for_naming > 1 else 'initial_phase_field'
                        cls.plot_initial_phase_field(mesh, precrack_functions, V, config_output_dir, prefix=prefix, dpi=args.plot_dpi)
                        tqdm.write("  Restored config {:03d}: {} cracks, initial plot saved.".format(idx_onebased, len(cracks)))
                    except Exception as e:
                        tqdm.write("  ERROR: Failed to plot initial phase field for config {}: {}".format(idx_onebased, e))
                else:
                    tqdm.write("  Restored config {:03d}: {} cracks.".format(idx_onebased, len(cracks)))
        else:
            for config_idx in tqdm(range(args.num_configs), desc="Generating configurations"):
                try:
                    config_seed = args.random_seed + config_idx if args.random_seed is not None else None
                    config_output_dir = os.path.join(base_output_dir, f'config_{config_idx+1:03d}') if args.num_configs > 1 else base_output_dir
                    os.makedirs(config_output_dir, exist_ok=True)

                    cracks = cls.generate_cracks(args.num_cracks, domain_bounds, args.min_crack_length, args.max_crack_length,
                                                 args.min_boundary_dist, args.crack_width, seed=config_seed)
                    tqdm.write(f"  ✓ Generated {len(cracks)} cracks")

                    if len(cracks) == 0:
                        tqdm.write(f"  WARNING: No cracks were generated for configuration {config_idx + 1}. Skipping.")
                        continue

                    for i, crack in enumerate(cracks, 1):
                        cx, cy = crack['center']
                        angle_deg = np.degrees(crack['angle'])
                        tqdm.write(f"    Crack {i}: center=({cx:.3f}, {cy:.3f}), length={crack['length']:.3f}, angle={angle_deg:.1f}°")

                    precrack_functions = [cls.create_crack_function(crack_params, args.crack_width) for crack_params in cracks]
                    tqdm.write(f"  Creating precrack functions...")

                    all_configs.append({'idx': config_idx + 1, 'cracks': cracks, 'precrack_functions': precrack_functions, 'output_dir': config_output_dir})
                    cls.save_initial_config_profile(base_output_dir, all_configs, args.crack_width, domain_bounds, args.mesh_cells, args.random_seed)

                    if args.plot_initial:
                        try:
                            prefix = f'initial_phase_field_{config_idx+1:03d}' if args.num_configs > 1 else 'initial_phase_field'
                            cls.plot_initial_phase_field(mesh, precrack_functions, V, config_output_dir, prefix=prefix, dpi=args.plot_dpi)
                            plot_path = os.path.join(config_output_dir, f'{prefix}.png')
                            if os.path.exists(plot_path):
                                file_size = os.path.getsize(plot_path) / 1024
                                tqdm.write(f"  ✓ Saved initial phase field plot: {plot_path} ({file_size:.1f} KB)")
                            else:
                                tqdm.write(f"  ✗ ERROR: Plot file not found at {plot_path}")
                        except Exception as e:
                            tqdm.write(f"  ✗ ERROR: Failed to plot initial phase field for config {config_idx + 1}: {e}")
                            import traceback
                            traceback.print_exc()
                    else:
                        tqdm.write(f"  (Skipping initial plot - plot_initial=False)")

                except Exception as e:
                    tqdm.write(f"  ✗ ERROR: Failed to process configuration {config_idx + 1}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            if all_configs:
                cls.save_initial_config_profile(base_output_dir, all_configs, args.crack_width, domain_bounds, args.mesh_cells, args.random_seed)

        tqdm.write("\n" + "="*70)
        tqdm.write(f"✓ PHASE 1 COMPLETE: Processed {len(all_configs)} configurations")
        if args.plot_initial:
            saved_plots = 0
            for config_data in all_configs:
                config_idx = config_data['idx']
                config_output_dir = config_data['output_dir']
                prefix = f'initial_phase_field_{config_idx:03d}' if args.num_configs > 1 else 'initial_phase_field'
                plot_path = os.path.join(config_output_dir, f'{prefix}.png')
                if os.path.exists(plot_path):
                    saved_plots += 1
            tqdm.write(f"  Saved {saved_plots}/{len(all_configs)} initial phase field plots")
            if saved_plots < len(all_configs):
                tqdm.write(f"  WARNING: {len(all_configs) - saved_plots} plots were not saved!")
        tqdm.write("="*70)

        if not args.plot_only:
            tqdm.write("\n" + "="*70)
            tqdm.write("PHASE 2: Running simulations for all configurations")
            tqdm.write("="*70)

            sim_args = SimpleNamespace(fracture_energy=args.fracture_energy, length_scale=args.length_scale,
                                      lambda_param=args.lambda_param, mu_param=args.mu_param, tolerance=args.tolerance,
                                      time_step=args.time_step, crack_width=args.crack_width, displacement_ratio=args.displacement_ratio,
                                      mesh_cells=args.mesh_cells, precrack_length=None, precrack_center=None)

            for config_data in tqdm(all_configs, desc="Running simulations"):
                config_idx = config_data['idx']
                precrack_functions = config_data['precrack_functions']
                config_output_dir = config_data['output_dir']
                cracks = config_data['cracks']

                skip_simulation = False
                if args.skip_sim:
                    if cls.has_valid_vtu_files(config_output_dir):
                        skip_simulation = True
                        tqdm.write(f"\n[Config {config_idx}/{args.num_configs}] Skipping simulation (VTU files found)...")
                        tqdm.write(f"  Output directory: {config_output_dir}")
                        cls.plot_force_disp_from_file(config_output_dir, keyword='random_cracks', dpi=args.plot_dpi)
                    else:
                        tqdm.write(f"\n[Config {config_idx}/{args.num_configs}] Running simulation (no valid VTU files found)...")
                        tqdm.write(f"  Output directory: {config_output_dir}")
                else:
                    tqdm.write(f"\n[Config {config_idx}/{args.num_configs}] Running simulation...")
                    tqdm.write(f"  Output directory: {config_output_dir}")

                if not skip_simulation:
                    tqdm.write(f"  Number of cracks: {len(cracks)}")
                    FracMech2D = PhaseFieldFracture2D(V, W, WW, mesh, precrack_functions, sim_args, config_output_dir)
                    FracMech2D.solve(total_time=args.total_time)
                    FracMech2D.plot_force_disp(keyword='random_cracks')
                    FracMech2D.print_info()

                    if args.plot_final:
                        prefix = f'final_phase_field_{config_idx:03d}' if args.num_configs > 1 else 'final_phase_field'
                        final_phase_path = os.path.join(config_output_dir, f'{prefix}.png')
                        cls.plot_phase_field(mesh, FracMech2D.pnew, final_phase_path, title=f'Final Phase Field (t={args.total_time}, Config {config_idx})', cmap='seismic', dpi=args.plot_dpi)
                        tqdm.write(f"  ✓ Saved final phase field plot: {config_output_dir}/{prefix}.png")

                if meshio is not None:
                    tqdm.write("  Generating frame plots and video...")
                    vtu_files = cls.generate_frame_plots(
                        config_output_dir,
                        frames_dir="frames",
                        dpi=args.plot_dpi,
                        target_size=(int(args.target_size), int(args.target_size)),
                    )
                    if vtu_files:
                        video_path = os.path.join(config_output_dir, "phase_evolution.mp4")
                        vid_ok = cls.create_video_from_frames(os.path.join(config_output_dir, "frames"), video_path, fps=10)
                        if not vid_ok:
                            tqdm.write("  Warning: phase_evolution.mp4 not written; after npz exists, run: python3 gen_random_cracks.py --output_dir <base> --regenerate_videos")
                        cls.convert_vtu_to_data(
                            config_output_dir,
                            output_file="phase_evolution.npz",
                            target_size=(int(args.target_size), int(args.target_size)),
                        )
                        cls.generate_step_field_frames_and_videos(
                            config_output_dir,
                            dpi=args.plot_dpi,
                            fps=10,
                            sensor_field_n=args.sensor_field_n,
                            sensor_overlay_n=args.sensor_overlay_n,
                        )
                else:
                    tqdm.write("  Warning: meshio not available, skipping frame plots and video generation")

                tqdm.write(f"  ✓ Configuration {config_idx} {'post-processing' if skip_simulation else 'simulation'} completed")
        else:
            tqdm.write("\n[PLOT-ONLY MODE] Skipping simulations as requested.")
            tqdm.write(f"  All {len(all_configs)} initial phase field plots have been saved.")

        tqdm.write("\n" + "="*70)
        tqdm.write(f"✓ ALL CONFIGURATIONS COMPLETED!")
        tqdm.write("="*70)
        tqdm.write(f"  Total configurations: {len(all_configs)}")
        tqdm.write(f"  Base output directory: {base_output_dir}")
        if args.plot_initial:
            tqdm.write(f"  ✓ All initial phase field plots saved")
        if not args.plot_only and args.plot_final:
            tqdm.write(f"  ✓ All final phase field plots saved")
        if args.plot_only:
            tqdm.write(f"  Mode: Plot-only (no simulations run)")
        tqdm.write("="*70)


def build_arg_parser():
    parser = argparse.ArgumentParser(description='Generate random cracks in 2D phase field simulation')
    parser.add_argument('-Gc', '--fracture_energy', type=float, default=0.5, help='Fracture energy')
    parser.add_argument('-l', '--length_scale', type=float, default=0.01, help='Phase field length scale')
    parser.add_argument('-lmbda', '--lambda_param', type=float, default=1.0e6, help='Lamé constant')
    parser.add_argument('-mu', '--mu_param', type=float, default=1.0e6, help='Shear modulus')
    parser.add_argument('-tol', '--tolerance', type=float, default=1e-3, help='Solver tolerance')
    parser.add_argument('-deltaT', '--time_step', type=float, default=5e-2, help='Time step')
    parser.add_argument('-crack_w', '--crack_width', type=float, default=None, help='Crack width (default: auto-calculated from mesh resolution)')
    parser.add_argument('-u_r', '--displacement_ratio', type=float, default=0.005, help='Displacement ratio')
    parser.add_argument('-mesh', '--mesh_cells', type=int, default=300, help='Number of mesh cells per dimension (default: 300 for thin cracks)')
    parser.add_argument('-num_cracks', '--num_cracks', type=int, default=None, help='Number of cracks (random 5-10 if not specified)')
    parser.add_argument('-min_len', '--min_crack_length', type=float, default=0.2, help='Minimum crack length (default: 0.2 for long cracks)')
    parser.add_argument('-max_len', '--max_crack_length', type=float, default=0.4, help='Maximum crack length (default: 0.4 for long cracks)')
    parser.add_argument('-min_dist', '--min_boundary_dist', type=float, default=0.05, help='Minimum distance from domain boundary')
    parser.add_argument('-output', '--output_dir', type=str, default='ResultsDir_random_cracks', help='Output directory')
    parser.add_argument('-seed', '--random_seed', type=int, default=None, help='Random seed for reproducibility')
    parser.add_argument('-total_time', '--total_time', type=float, default=0.5, help='Total simulation time')
    parser.add_argument('--plot_initial', action='store_true', default=True, help='Plot initial phase field (default: True)')
    parser.add_argument('--plot_final', action='store_true', default=True, help='Plot final phase field after simulation (default: True)')
    parser.add_argument('--plot_dpi', type=int, default=200, help='Figure resolution in DPI (default: 200 for thin cracks)')
    parser.add_argument('--target_size', type=int, default=256,
                        help='Target grid size H=W used when converting VTU to npz/pth arrays (default: 256).')
    parser.add_argument('--sensor_field_n', type=int, default=None,
                        help='Sensor blur downsample size N for displacement sensor video (default: 32, or 64 when target_size>=512).')
    parser.add_argument('--sensor_overlay_n', type=int, default=None,
                        help='Sensor overlay grid size for displacement sensor video (default: sensor_field_n+1).')
    parser.add_argument('--num_configs', type=int, default=1, help='Number of random crack configurations to generate (default: 1)')
    parser.add_argument('--plot_only', action='store_true', default=False, help='Only plot initial phase fields without running simulation')
    parser.add_argument('--load_profile', action='store_true', default=False,
                        help='Load initial configurations from initial_config_profile.npz (reproducible; skip random generation)')
    parser.add_argument('--config_id', type=int, default=None, metavar='N',
                        help='Run only config N (1-based). Requires --output_dir=<base_dir> and profile; uses saved crack params, no regeneration.')
    parser.add_argument('--replace_failed_config', action='store_true', default=False,
                        help='With --config_id: remove that config dir, draw new random cracks into the profile, save a new initial phase plot (use after incomplete simulation)')
    parser.add_argument('--skip_sim', action='store_true', default=False, help='Skip simulation if output directory exists with valid VTU files')
    parser.add_argument('--interp_video_only', action='store_true', default=False,
                        help='Do not run simulations. From existing VTU/phase_evolution, detect 5--10 steps where crack propagates and save phase_evolution_propagation.mp4')
    parser.add_argument('--regenerate_videos', action='store_true', default=False,
                        help='Do not run simulations. From existing phase_evolution.npz and step_data.npz, ensure phase/displacement/propagation MP4s exist')
    parser.add_argument('--regenerate_videos_force', action='store_true', default=False,
                        help='With --regenerate_videos, rebuild all videos even if files already exist')
    parser.add_argument('--despeckle_ground_truth', action='store_true', default=False,
                        help='Do not run simulations. Despeckle phase_field + displacement arrays in phase_evolution.npz/.pth, step_data.npz/.pth, and phase_evolution_propagation.npz/.pth in place, with a one-time *_orig backup per config.')
    parser.add_argument('--despeckle_ground_truth_force', action='store_true', default=False,
                        help='With --despeckle_ground_truth, restore from *_orig backup before re-despeckling (idempotent re-run).')
    parser.add_argument('--interp_num_steps', type=int, default=10, help='Max number of propagation steps to include in video (default: 10)')
    parser.add_argument('--propagation_frame_duration', type=float, default=0.5,
                        help='Seconds per frame in propagation video (default: 0.5; 10 steps -> 5 s)')
    return parser


def parse_args(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.target_size <= 0:
        raise SystemExit(f"ERROR: --target_size must be a positive integer, got {args.target_size}")
    return args
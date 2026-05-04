'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code visualizes the digital rock in 2D slices, plot the mineral composition,
    and calculates the mineral ratios.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
import numpy as np
import os, argparse, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mpl_colors

GREEN = "\033[92m"
RESET = "\033[0m"
PHASE_COLORS = ["black", "dimgray", "gray", "darkgray", "lightgray"]
PHASE_CMAP = mpl_colors.ListedColormap(PHASE_COLORS)
PHASE_BOUNDS = np.arange(0.5, 6.5, 1.0)
PHASE_NORM = mpl_colors.BoundaryNorm(PHASE_BOUNDS, PHASE_CMAP.N)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
parser.add_argument("-slice", "--slice_id", default=400, type=int, help="slice index")
parser.add_argument("-dat_dir", "--data_src_dir", default=os.path.join(SCRIPT_DIR, "data_sources"), type=str, help='data source directory')
parser.add_argument("--phase_dict", default=None, type=str, help="Path to a saved 2D phase_dict_2D.pkl file")
parser.add_argument("-idx_s", "--idx_start", default=0, type=int, help='index start')
parser.add_argument("-idx_e", "--idx_end", default=100, type=int, help='index end')
args = parser.parse_args()

def _reconstruct_phase_slice_from_pickle(path):
    with open(path, "rb") as handle:
        phase_data = pickle.load(handle)

    if isinstance(phase_data, np.ndarray):
        if phase_data.ndim != 2:
            raise ValueError(f"Expected a 2D array in {path}, got shape {phase_data.shape}")
        return phase_data

    if not isinstance(phase_data, dict):
        raise TypeError(f"Expected dict or 2D numpy array in {path}, got {type(phase_data)!r}")

    max_y, max_x = 0, 0
    parsed = []
    for phase_val, coords in phase_data.items():
        if len(coords) != 2:
            raise ValueError(f"phase_dict entry {phase_val!r} must contain two coordinate arrays")
        # phase_dict_2D.pkl produced by visualize_geomat stores (x_coords, y_coords).
        x_coords = np.asarray(coords[0], dtype=np.int64)
        y_coords = np.asarray(coords[1], dtype=np.int64)
        if x_coords.size == 0 or y_coords.size == 0:
            parsed.append((phase_val, x_coords, y_coords))
            continue
        max_x = max(max_x, int(x_coords.max()))
        max_y = max(max_y, int(y_coords.max()))
        parsed.append((phase_val, x_coords, y_coords))

    phase_slice = np.zeros((max_y + 1, max_x + 1), dtype=np.int16)
    for phase_val, x_coords, y_coords in parsed:
        if x_coords.size == 0 or y_coords.size == 0:
            continue
        phase_slice[y_coords, x_coords] = int(phase_val)
    return phase_slice


def _plot_discrete(phase_slice, output_dir, slice_id):
    ydim, xdim = phase_slice.shape
    plt.figure(figsize=(5, 5))
    plt.imshow(phase_slice, cmap=PHASE_CMAP, norm=PHASE_NORM, origin="lower")
    cb = plt.colorbar(boundaries=PHASE_BOUNDS, ticks=np.arange(1, 6), fraction=0.05, shrink=0.8)
    cb.set_label("Phase")
    plt.title(rf"Digital Rock Slice @ $Z={slice_id}$" "\n" rf"(2D pickle: $\mathbb{{R}}^{{{ydim}\times {xdim}}}$)")
    plt.xlabel(r"$X$", fontsize=12)
    plt.ylabel(r"$Y$", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"digital_rock_discrete_{slice_id}.png"), dpi=300, transparent=True)
    plt.close()


def _plot_continuous(phase_slice, output_dir, slice_id):
    ydim, xdim = phase_slice.shape
    plt.figure(figsize=(5, 5))
    plt.imshow(phase_slice, cmap="gray", origin="lower")
    plt.colorbar(ticks=[1, 2, 3, 4, 5], label="Phase", fraction=0.05, shrink=0.8)
    plt.title(rf"Digital Rock Slice @ $Z={slice_id}$" "\n" rf"(2D pickle: $\mathbb{{R}}^{{{ydim}\times {xdim}}}$)")
    plt.xlabel(r"$X$", fontsize=12)
    plt.ylabel(r"$Y$", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"digital_rock_ref_{slice_id}.png"), dpi=300, transparent=True)
    plt.close()


def _calculate_mineral_ratios(phase_slice):
    phase_values, phase_counts = np.unique(phase_slice, return_counts=True)
    phase_ratio = phase_counts / np.sum(phase_counts)
    for value, ratio in zip(phase_values, phase_ratio):
        print(f" -> Phase {int(value)}: {ratio:.2%}")


def _mark_phase_visualize_2d(phase_slice, output_dir, slice_id):
    phase_dict = {}
    for phase_val, phase_color in enumerate(PHASE_COLORS, start=1):
        idx = np.where(phase_slice == phase_val)
        x_coords, y_coords = idx[1], idx[0]
        plt.figure(figsize=(3.5, 3.5))
        plt.scatter(x_coords, y_coords, c=phase_color, s=1, marker="o", label=rf"$\Phi = {phase_val}$")
        plt.xlabel(r"$X$", fontsize=12)
        plt.ylabel(r"$Y$", fontsize=12)
        plt.title(rf"Phase $\Phi = {phase_val}$ @ $Z={slice_id}$")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"mark_phase_{phase_val}_{slice_id}.png"), dpi=300, transparent=True)
        plt.close()
        phase_dict[phase_val] = (x_coords, y_coords)
    with open(os.path.join(output_dir, "phase_dict_2D.pkl"), "wb") as handle:
        pickle.dump(phase_dict, handle)


def _scatter_phase_boundary(phase_slice, output_dir, slice_id, phase_val=1):
    mask = phase_slice == phase_val
    boundary = np.zeros_like(mask, dtype=bool)
    boundary[:-1, :] |= mask[:-1, :] != mask[1:, :]
    boundary[1:, :] |= mask[:-1, :] != mask[1:, :]
    boundary[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    boundary[:, 1:] |= mask[:, :-1] != mask[:, 1:]
    y_coords, x_coords = np.where(boundary & mask)

    plt.figure(figsize=(4, 4))
    plt.scatter(x_coords, y_coords, s=1, c="red", marker="o", label=rf"boundary $\Phi={phase_val}$")
    plt.xlabel(r"$X$", fontsize=12)
    plt.ylabel(r"$Y$", fontsize=12)
    plt.title(rf"Phase $\Phi={phase_val}$ Boundary @ $Z={slice_id}$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"phase_{phase_val}_boundary_{slice_id}.png"), dpi=300, transparent=True)
    plt.close()


def _plot_2d_from_slice(phase_slice, output_dir, slice_id, source_label):
    os.makedirs(output_dir, exist_ok=True)
    _plot_discrete(phase_slice, output_dir, slice_id)
    _plot_continuous(phase_slice, output_dir, slice_id)
    _calculate_mineral_ratios(phase_slice)
    _mark_phase_visualize_2d(phase_slice, output_dir, slice_id)
    _scatter_phase_boundary(phase_slice, output_dir, slice_id, phase_val=1)
    print(f"{GREEN}2D digital rock plots saved from {source_label}{RESET}")


phase_dict_path = args.phase_dict or os.path.join(args.data_src_dir, "phase_dict_2D.pkl")
if not os.path.isfile(phase_dict_path):
    raise FileNotFoundError(
        f"2D pickle file not found: {phase_dict_path}. "
        "The NetCDF source is not used by this script; pass the real path to phase_dict_2D.pkl."
    )
phase_slice = _reconstruct_phase_slice_from_pickle(phase_dict_path)
_plot_2d_from_slice(phase_slice, args.data_src_dir, args.slice_id, phase_dict_path)
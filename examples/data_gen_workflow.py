import argparse, os, pickle, sys, numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import patches, colors, tri as mtri
from tqdm import tqdm
try: import meshio
except ImportError as exc: raise SystemExit("meshio is required to run data_gen_workflow.py") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

class DataGenWorkflow:
    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.phase_dict_path = Path(args.phase_dict).resolve()
        self.dataset_root = Path(args.dataset_root).resolve()
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_full_mask(self):
        with open(self.phase_dict_path, "rb") as handle:
            phase_dict = pickle.load(handle)
        if 1 not in phase_dict:
            raise KeyError("phase_dict_2D.pkl is missing key '1'")
        rows = np.asarray(phase_dict[1][0], dtype=np.int64)
        cols = np.asarray(phase_dict[1][1], dtype=np.int64)
        h = int(rows.max() + 1)
        w = int(cols.max() + 1)
        mask = np.zeros((h, w), dtype=np.float32)
        mask[rows, cols] = 1.0
        return mask

    def sample_boxes(self, mask):
        h, w = mask.shape
        max_i = max(0, h - self.args.crop_size)
        max_j = max(0, w - self.args.crop_size)
        boxes = []
        for _ in range(5000):
            if len(boxes) >= self.args.num_boxes: break
            i0 = int(self.rng.integers(0, max_i + 1))
            j0 = int(self.rng.integers(0, max_j + 1))
            if np.any(mask[i0 : i0 + self.args.crop_size, j0 : j0 + self.args.crop_size]):
                boxes.append((i0, j0))
        return boxes

    def plot_full(self, mask, boxes):
        fig, ax = plt.subplots(figsize=(5,5))
        ax.imshow(mask, cmap="seismic", origin="lower", vmin=-0.1, vmax=1.1)
        for i0, j0 in boxes:
            rect = patches.Rectangle((j0, i0), self.args.crop_size, self.args.crop_size, linewidth=1.8, edgecolor="white", linestyle="--", facecolor="none")
            ax.add_patch(rect)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_xlim(0, mask.shape[1])
        ax.set_ylim(0, mask.shape[0])
        fig.savefig(self.output_dir / "full_rock_with_crops.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def extract_triangles(cells):
        for block in cells:
            cell_type = getattr(block, "type", None)
            data = getattr(block, "data", None)
            if cell_type is None and isinstance(block, tuple) and len(block) == 2:
                cell_type, data = block
            if cell_type in {"triangle", "tri"} and data is not None:
                return np.asarray(data, dtype=np.int32)
        raise ValueError("No triangular cell block found")

    @staticmethod
    def select_phase_field(point_data, key_hint=None):
        candidates = ("phi", "phase", "Phase", "damage", "f")
        if key_hint and key_hint in point_data:
            key = key_hint
        else:
            key = next((k for k in candidates if any(k.lower().startswith(c) for c in ("phi", "phase", "f")) and k in point_data), None)
            if key is None:
                key = next(k for k, v in point_data.items() if v.ndim in (1, 2))
        values = point_data[key]
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        return np.asarray(values, dtype=np.float32), key

    def load_snapshots(self, sim_dir):
        xdmf_path = sim_dir / "solution.xdmf"
        if not xdmf_path.is_file():
            raise FileNotFoundError(xdmf_path)
        with meshio.xdmf.TimeSeriesReader(str(xdmf_path)) as reader:
            points, cells = reader.read_points_cells()
            tri = mtri.Triangulation(points[:, 0], points[:, 1], self.extract_triangles(cells))
            num_steps = reader.num_steps
            if num_steps == 0:
                raise RuntimeError(f"No timesteps in {xdmf_path}")
            idxs = [0, num_steps // 2, num_steps - 1] if num_steps >= 3 else list(range(num_steps))
            frames, key_hint = [], None
            for idx in idxs:
                _, point_data, _ = reader.read_data(idx)
                values, key_hint = self.select_phase_field(point_data, key_hint)
                frames.append(np.clip(values, -0.1, 1.1))
        return tri, frames

    def list_sim_dirs(self):
        sims = sorted([p for p in self.dataset_root.glob("sim_*") if p.is_dir()], key=lambda p: int(p.name.split("_")[-1]))
        if not sims:
            raise FileNotFoundError(f"No sim_* directories found in {self.dataset_root}")
        return sims

    def plot_evolution(self, sim_dirs):
        num_rows = len(sim_dirs)
        num_imgs = 3
        width_spec = [1 if i % 2 == 0 else 0.08 for i in range(num_imgs * 2 - 1)]
        fig = plt.figure(figsize=(3.2 * num_imgs + 0.45 * (num_imgs - 1), 3.2 * num_rows))
        grid = fig.add_gridspec(num_rows, num_imgs * 2 - 1, width_ratios=width_spec, hspace=0.02, wspace=0.02)
        levels = np.linspace(-0.1, 1.1, 60)
        norm = colors.Normalize(vmin=-0.1, vmax=1.1)
        first_col_axes = []
        titles = [r"$t_0$", r"$t_i$", r"$t_k$"]
        for row, sim_dir in enumerate(tqdm(sim_dirs, desc="Rendering subrocks", leave=False)):
            tri, frames = self.load_snapshots(sim_dir)
            while len(frames) < num_imgs:
                frames.append(frames[-1])
            frame_idx = 0
            for col in range(num_imgs * 2 - 1):
                if col % 2 == 1:
                    ax = fig.add_subplot(grid[row, col])
                    ax.axis("off")
                    ax.text(0.5, 0.5, "...", ha="center", va="center", fontsize=30, fontweight="bold")
                    continue
                ax = fig.add_subplot(grid[row, col])
                ax.tricontourf(tri, frames[frame_idx], levels=levels, cmap="seismic", norm=norm)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect("equal")
                if frame_idx == 0:
                    label_token = "n" if row == len(sim_dirs) - 1 else str(row + 1)
                    ax.text(-0.08, 0.5, f"subrock #{label_token}", rotation=90, va="center", ha="center", transform=ax.transAxes, fontsize=20, fontfamily="monospace")
                    first_col_axes.append(ax)
                if row == 0:
                    ax.set_title(titles[frame_idx], fontsize=25)
                frame_idx += 1
        if num_rows >= 3 and len(first_col_axes) >= 3:
            ax_mid = first_col_axes[1]
            ax_bottom = first_col_axes[-1]
            y_mid = (ax_bottom.get_position().y1 + ax_mid.get_position().y0) / 2
            fig.text(0.5, y_mid, "...", ha="center", va="center", fontsize=18, fontweight="bold")
        fig.subplots_adjust(wspace=0.02, hspace=0.02)
        fig.savefig(self.output_dir / "subrock_phase_evolution.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    def compute_correlation(self, mask):
        data = mask.astype(np.float32)
        n = data.shape[1]
        corr_sum = np.zeros(n, dtype=np.float64)
        count = 0
        idx = np.arange(n, dtype=np.float64)
        denom_pairs = n - idx
        for row in data:
            centered = row - row.mean()
            var = centered.var()
            if var <= 1e-12:
                continue
            corr_full = np.correlate(centered, centered, mode="full")[n-1:]
            corr_row = corr_full[:n] / (var * denom_pairs)
            corr_sum += corr_row
            count += 1
        if count == 0: raise RuntimeError("Unable to compute correlation: all rows have zero variance.")
        corr = corr_sum / count
        corr /= corr[0]
        return idx, corr

    def plot_correlation(self, mask):
        lags, corr = self.compute_correlation(mask)
        max_lag = min(self.args.corr_max_lag, len(lags) - 1)
        fig, ax = plt.subplots(figsize=(5,5))
        ax.plot(lags[:max_lag], corr[:max_lag],
            linestyle="", marker="o",
            markersize=6, markerfacecolor="blue",
            markeredgecolor="black", label="Correlation")
        subrock_sep = min(self.args.crop_size, max_lag)
        ax.axvline(subrock_sep, color="crimson", linestyle="--", linewidth=1.5)
        ax.text(subrock_sep + 2, 0.5, "Subrock size", color="crimson", rotation=90, va="center", fontsize=15)
        ax.set_xlim(0, max_lag)
        ax.set_ylim(-0.1, 1.1)
        ax.set_xlabel(r"Voxel separation ($\ell$)", fontsize=15)
        ax.set_ylabel(r"$x$-direction correlation", fontsize=15)
        ax.tick_params(axis="both", labelsize=15)
        ax.legend(fontsize=15)
        fig.tight_layout()
        fig.savefig(self.output_dir / "correlation.png", dpi=250, bbox_inches="tight")
        plt.close(fig)

    def run(self):
        mask = self.load_full_mask()
        boxes = self.sample_boxes(mask)
        if not boxes:
            raise RuntimeError("Failed to sample any subrock crops from the full mask.")
        self.plot_full(mask, boxes)
        self.plot_correlation(mask)
        sims = self.list_sim_dirs()
        if len(sims) < self.args.num_subrocks:
            raise ValueError(f"Requested {self.args.num_subrocks} subrocks but only found {len(sims)}")
        chosen = [sims[i] for i in self.rng.choice(len(sims), size=self.args.num_subrocks, replace=False)]
        self.plot_evolution(chosen)
        tqdm.write(f"Saved figures to {self.output_dir}")

def parse_args():
    parser = argparse.ArgumentParser(description="Visualize geomaterial data generation workflow.")
    parser.add_argument("--phase-dict", type=str, default=str(PROJECT_ROOT / "data_geomat" / "data_sources" / "phase_dict_2D.pkl"))
    parser.add_argument("--dataset-root", type=str, default=str(Path(__file__).resolve().parent / "dataset_geomaterial_crops"))
    parser.add_argument("--output-dir", type=str, default=str("data_gen_figures"))
    parser.add_argument("--crop-size", type=int, default=100)
    parser.add_argument("--num-boxes", type=int, default=6)
    parser.add_argument("--num-subrocks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--corr-max-lag", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    DataGenWorkflow(parse_args()).run()
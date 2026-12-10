import argparse, glob, os, sys, numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()
from src.plot_style import ensure_plot_style  # noqa: E402

ensure_plot_style()


class ForceDispPlotter:
    @staticmethod
    def smart_load(path):
        """Load 2-column text robustly (tries with/without header)."""
        for skip in (0, 1, 2):
            try:
                arr = np.loadtxt(path, skiprows=skip)
                if arr.ndim == 1 and arr.size == 2:
                    arr = arr.reshape(1, 2)
                if arr.shape[1] >= 2:
                    return arr[:, :2]
            except Exception:
                continue
        raise ValueError(f"Could not read a 2-column array from {path}")

    @staticmethod
    def collect_files(args):
        file_paths = []
        if args.root:
            sims = sorted(glob.glob(os.path.join(args.root, args.pattern)))
            if sims:
                for sdir in sims:
                    fpath = os.path.join(sdir, args.file)
                    if os.path.isfile(fpath):
                        file_paths.append((fpath, os.path.basename(sdir)))
            else:
                txt_files = sorted(glob.glob(os.path.join(args.root, "*.txt")))
                if txt_files:
                    for fpath in txt_files:
                        file_paths.append((fpath, os.path.splitext(os.path.basename(fpath))[0]))
                elif os.path.isfile(os.path.join(args.root, args.file)):
                    file_paths.append((os.path.join(args.root, args.file), os.path.splitext(args.file)[0]))
        else:
            txt_files = sorted(glob.glob(args.file))
            if txt_files:
                for fpath in txt_files:
                    file_paths.append((fpath, os.path.splitext(os.path.basename(fpath))[0]))
            elif os.path.isfile(args.file):
                file_paths.append((args.file, os.path.splitext(os.path.basename(args.file))[0]))
        return file_paths

    @staticmethod
    def output_path(args):
        if args.out:
            return args.out
        if args.root:
            return os.path.join(args.root, "force_disp.png")
        return "force_disp.png"

    @staticmethod
    def plot(args):
        file_paths = ForceDispPlotter.collect_files(args)
        if not file_paths:
            raise SystemExit("No valid files found. Check --root and --file arguments.")

        plt.figure(figsize=(5.5, 3.5))
        cmap = plt.cm.get_cmap("seismic", max(1, len(file_paths)))
        found_any = False
        max_x, min_x = 0, 0

        for i, (fpath, lbl) in enumerate(file_paths):
            if not os.path.isfile(fpath):
                print(f"[skip] missing: {fpath}")
                continue
            try:
                arr = ForceDispPlotter.smart_load(fpath)
            except Exception as exc:
                print(f"[skip] failed to read {fpath}: {exc}")
                continue

            x, y = arr[:, 0], arr[:, 1]
            if args.swap:
                x, y = y, x
            force = y
            max_force = np.max(force) if len(force) > 0 else 1.0
            threshold = max(1e-6, max_force * 0.01)
            idx_zero = np.where(force <= threshold)[0]
            if len(idx_zero) > 0:
                first_zero_idx = idx_zero[0]
                x = x[:first_zero_idx]
                y = y[:first_zero_idx]
            if len(x) > 0:
                max_x = max(max_x, x[-1])
                plt.plot(x, y, lw=1.5, label=lbl, color=cmap(i))
                found_any = True
                min_x = min(min_x, x[0])

        if not found_any:
            raise SystemExit("No valid curves found to plot.")
        plt.xlabel(r"$u$ [mm]", fontsize=15)
        plt.ylabel(r"$F$ [N]", fontsize=15)
        plt.yscale("log")
        plt.tick_params(labelsize=15)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if max_x > 0:
            plt.xlim(left=min_x * 0.8, right=max_x * 1.2)

        outpath = ForceDispPlotter.output_path(args)
        plt.savefig(outpath, dpi=200)
        print("Saved figure: {}".format(outpath))
        if not args.noshow:
            plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot all Force–Displacement curves from sim_* folders or directly from txt files.")
    ap.add_argument("--root", default=None, help="Directory containing sim_* subfolders, or directory containing txt files")
    ap.add_argument("--file", default="ForcevsDisp.txt", help="Filename inside each sim folder (default: ForcevsDisp.txt), or direct txt file path(s)")
    ap.add_argument("--pattern", default="sim_*", help="Subfolder glob pattern (default: sim_*)")
    ap.add_argument("--swap", action="store_true",
                    help="Swap columns if your file is [Force, Disp] instead of [Disp, Force]")
    ap.add_argument("--out", default=None, help="Output image path (e.g., curves.png). If omitted, saves to <root>/force_disp.png")
    ap.add_argument("--title", default="Force–Displacement (all sims)", help="Figure title")
    ap.add_argument("--noshow", action="store_true", help="Don't call plt.show() (useful on headless servers)")
    ForceDispPlotter.plot(ap.parse_args())
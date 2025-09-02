import os, glob, argparse, numpy as np
import matplotlib.pyplot as plt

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot all Force–Displacement curves from sim_* folders.")
    ap.add_argument("--root", required=True, help="Directory containing sim_* subfolders")
    ap.add_argument("--file", default="ForcevsDisp.txt", help="Filename inside each sim folder (default: ForcevsDisp.txt)")
    ap.add_argument("--pattern", default="sim_*", help="Subfolder glob pattern (default: sim_*)")
    ap.add_argument("--swap", action="store_true",
                    help="Swap columns if your file is [Force, Disp] instead of [Disp, Force]")
    ap.add_argument("--out", default=None, help="Output image path (e.g., curves.png). If omitted, saves to <root>/force_disp.png")
    ap.add_argument("--title", default="Force–Displacement (all sims)", help="Figure title")
    ap.add_argument("--noshow", action="store_true", help="Don’t call plt.show() (useful on headless servers)")
    args = ap.parse_args()

    sims = sorted(glob.glob(os.path.join(args.root, args.pattern)))
    if not sims:
        raise SystemExit(f"No folders matching '{args.pattern}' under {args.root}")

    plt.figure(figsize=(7, 5))
    cmap = plt.cm.get_cmap("tab20", max(1, len(sims)))
    found_any = False
    for i, sdir in enumerate(sims):
        fpath = os.path.join(sdir, args.file)
        if not os.path.isfile(fpath):
            print(f"[skip] missing: {fpath}")
            continue
        try: arr = smart_load(fpath)
        except Exception as e:
            print(f"[skip] failed to read {fpath}: {e}")
            continue
        x, y = arr[:, 0], arr[:, 1]
        if args.swap:
            x, y = y, x
        lbl = os.path.basename(sdir)
        plt.plot(x, y, lw=1.5, label=lbl, color=cmap(i))
        found_any = True

    if not found_any:
        raise SystemExit("No valid curves found to plot.")

    plt.xlabel("Displacement")
    plt.ylabel("Force")
    plt.title(args.title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.legend(ncol=2, fontsize=8, frameon=False)
    outpath = args.out or os.path.join(args.root, "force_disp.png")
    plt.savefig(outpath, dpi=200)
    print(f"Saved figure: {outpath}")
    if not args.noshow: plt.show()
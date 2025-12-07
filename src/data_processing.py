import matplotlib as mpl
import matplotlib.pyplot as plt
import torch, os, glob, re, numpy as np
import torch.nn.functional as F
try:
    import meshio
except ImportError:
    meshio = None  # Will use cached sequences only

FIX_H, FIX_W = 128, 128

global plotting_params
plotting_params = {
    "font.family": "serif",
    "font.serif": ["Libertinus Serif"],
    "mathtext.fontset": "cm",
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "axes.labelsize": 15,
    "legend.fontsize": 12}

def ensure_plot_style():
    mpl.rcParams.update(plotting_params)
    plt.rcParams.update(plotting_params)

ensure_plot_style()

def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def read_vtu_to_grid(vtu_path):
    if meshio is None:
        raise ImportError("meshio not available - use cached sequences (seq.pth)")
    m = meshio.read(vtu_path)
    pts = np.round(m.points[:, :2].astype(np.float64), 12)
    if not m.point_data: raise RuntimeError(f"No point_data in {vtu_path}")
    key = next(k for k,v in m.point_data.items() if v.ndim in (1,2))
    vals = m.point_data[key]; vals = vals[:,0] if (vals.ndim==2 and vals.shape[1]==1) else vals.ravel()
    xs = np.unique(pts[:,0]); ys = np.unique(pts[:,1])
    xmap = {x:i for i,x in enumerate(xs)}; ymap = {y:i for i,y in enumerate(ys)}
    H, W = len(ys), len(xs); grid = np.empty((H,W), dtype=np.float32)
    for p,(x,y) in enumerate(pts): grid[ymap[y], xmap[x]] = vals[p]
    return grid


def load_or_build_seq(sim_dir, cache_name="seq.pth"):
    path = os.path.join(sim_dir, cache_name)
    if os.path.isfile(path):
        try:  return torch.load(path, map_location="cpu", weights_only=True)  # torch>=2.4
        except TypeError: return torch.load(path, map_location="cpu")         # torch<2.4
    vtus = sorted(glob.glob(os.path.join(sim_dir, "phi*.vtu")), key=natural_key)
    assert vtus, f"No VTUs in {sim_dir}"
    frames = [read_vtu_to_grid(v) for v in vtus]
    H0,W0 = frames[0].shape
    for k,f in enumerate(frames):
        if f.shape != (H0,W0): raise RuntimeError(f"Mismatch at frame {k} in {sim_dir}")
    seq = torch.from_numpy(np.stack(frames,0).astype(np.float32))[:,None,:,:]  # (T,1,H0,W0)
    with torch.no_grad():
        seq = F.interpolate(seq, size=(FIX_H,FIX_W), mode="area")
    torch.save(seq, path)
    return seq  # (T,1,FIX_H,FIX_W)


def pick_one_sim(root, name=None):
    if name is not None:
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            raise FileNotFoundError(d)
        return d

    sims = sorted([d for d in glob.glob(os.path.join(root, "sim_*")) if os.path.isdir(d)], key=natural_key)
    if not sims: raise FileNotFoundError("No sim_* dirs found")
    return sims[0]


def save_loss_curve(losses, out_path="loss_curve.png"):
    ensure_plot_style()
    plt.figure(figsize=(5,4))
    plt.plot(range(1,len(losses)+1), losses, color='darkblue', lw=1.5)
    plt.yscale("log"); #plt.xticks(range(1,len(losses)+1))
    plt.xlabel("Epoch"); plt.ylabel(r"Loss $\mathcal{L}$")
    plt.tight_layout(); plt.savefig(out_path, dpi=250,); plt.close()

# from scipy.ndimage import gaussian_filter
# from matplotlib.colors import ListedColormap

# arr  = X_2D.detach().float().cpu().numpy()
# sigma = 3.0 # ↑ blur amount (try 2–6)
# blur  = gaussian_filter(arr, sigma=sigma)

# # contrast stretch to what’s actually in your data
# p_lo, p_hi = 2, 98
# vmin, vmax = np.percentile(blur, (p_lo, p_hi))

# # 1) blurred gradient view (good contrast)
# plt.figure(figsize=(6,6))
# plt.imshow(blur, cmap='viridis', origin='lower', interpolation='bicubic', vmin=vmin, vmax=vmax, aspect='equal')
# plt.colorbar(label='Value')
# plt.title('Blurred (contrast stretched)')
# plt.savefig('x2d_blur_grad.png', dpi=200)
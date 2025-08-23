import os, sys, glob, re, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim, meshio
from tqdm import tqdm
# ----- AMP shim (Torch 1.x and 2.x) -----
try:
    from torch.amp import GradScaler, autocast
    scaler_ctor = lambda use_amp: GradScaler("cuda", enabled=use_amp)
    autocast_ctx = lambda use_amp: autocast("cuda", dtype=torch.float16) if use_amp else torch.cuda.amp.autocast(enabled=False)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    scaler_ctor = lambda use_amp: GradScaler(enabled=use_amp)
    autocast_ctx = lambda use_amp: autocast(enabled=use_amp)

# ========== config (small + safe) ==========
DATASET_ROOT = os.path.join(os.path.dirname(__file__), "dataset_geomaterial_crops")
SINGLE_SIM   = None  # set to "sim_000" etc.; if None will auto-pick lexicographically first
CACHE_NAME   = "seq.pth"
FIX_H, FIX_W = 128, 128
HIST_LEN     = 5
EPOCHS       = 50
LR           = 1e-3
WEIGHT_DECAY = 0.0
CLIP_GRAD    = 1.0
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE        = torch.float32
SEED         = 0
torch.manual_seed(SEED); np.random.seed(SEED)

# ========== tiny utils ==========
def natural_key(s): return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def read_vtu_to_grid(vtu_path):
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

def load_or_build_seq(sim_dir, cache_name=CACHE_NAME):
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

def pick_one_sim(root, name=SINGLE_SIM):
    if name is not None:
        d = os.path.join(root, name)
        if not os.path.isdir(d): raise FileNotFoundError(d)
        return d
    sims = sorted([d for d in glob.glob(os.path.join(root, "sim_*")) if os.path.isdir(d)], key=natural_key)
    if not sims: raise FileNotFoundError("No sim_* dirs found")
    return sims[0]

# ========== small model (ConvGRU) ==========
class ConvGRUCell(nn.Module):
    def __init__(self, C_in, C_hidden, k=3):
        super().__init__(); p=k//2
        self.conv_xz = nn.Conv2d(C_in,    C_hidden, k, padding=p)
        self.conv_hz = nn.Conv2d(C_hidden,C_hidden, k, padding=p, bias=False)
        self.conv_xr = nn.Conv2d(C_in,    C_hidden, k, padding=p)
        self.conv_hr = nn.Conv2d(C_hidden,C_hidden, k, padding=p, bias=False)
        self.conv_xn = nn.Conv2d(C_in,    C_hidden, k, padding=p)
        self.conv_hn = nn.Conv2d(C_hidden,C_hidden, k, padding=p, bias=False)
        self.sigmoid = nn.Sigmoid(); self.tanh = nn.Tanh()
    def forward(self, x, h):
        z = self.sigmoid(self.conv_xz(x) + self.conv_hz(h))
        r = self.sigmoid(self.conv_xr(x) + self.conv_hr(h))
        n = self.tanh(   self.conv_xn(x) + self.conv_hn(r*h))
        return (1 - z)*n + z*h

class ConvGRU(nn.Module):
    def __init__(self, C_in, C_hidden, k=3):
        super().__init__(); self.cell = ConvGRUCell(C_in, C_hidden, k)
    def forward(self, x_list):
        # x_list: list of (B,C,H,W)
        B,C,H,W = x_list[0].shape
        h = torch.zeros(B, self.cell.conv_xz.out_channels, H, W, device=x_list[0].device, dtype=x_list[0].dtype)
        for xt in x_list: h = self.cell(xt, h)
        return h

class Model(nn.Module):
    def __init__(self, C_in=1, C_lat=16, C_hid=32):  # small widths to be memory‑friendly
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(C_in, C_lat, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(C_lat, C_lat, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.tem = ConvGRU(C_lat, C_hid, k=3)
        self.dec = nn.Sequential(
            nn.Conv2d(C_hid, C_lat, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(C_lat, 1, 3, padding=1),
            nn.Sigmoid(),  # fields ∈ [0,1]; remove if you want raw
        )
    def forward(self, x_hist):  # x_hist: (B,T,1,H,W) with B=1 here
        B,T,C,H,W = x_hist.shape
        enc_list = [ self.enc(x_hist[:,t]) for t in range(T) ]     # list of (B,C_lat,H,W)
        h = self.tem(enc_list)                                     # (B,C_hid,H,W)
        return self.dec(h)                                         # (B,1,H,W)

# ========== training (single sequence, tiny memory) ==========
setattr(torch.backends.cudnn, "benchmark", True)

sim_dir   = pick_one_sim(DATASET_ROOT, SINGLE_SIM)
seq       = load_or_build_seq(sim_dir)                  # (T,1,FIX_H,FIX_W) on CPU
T         = int(seq.shape[0]); assert T > HIST_LEN, "Not enough frames"

model     = Model().to(DEVICE, dtype=DTYPE)
opt       = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
lossf     = nn.MSELoss()
use_amp   = (DEVICE == "cuda")
scaler    = scaler_ctor(use_amp)

print(f"[info] training on {os.path.basename(sim_dir)} | T={T}, grid=({FIX_H},{FIX_W}), hist={HIST_LEN}, device={DEVICE}")

best = np.inf
for epoch in range(1, EPOCHS+1):
    model.train(); running = 0.0; nsteps = 0
    pbar = tqdm(range(HIST_LEN, T), desc=f"Epoch {epoch}/{EPOCHS}")
    for t in pbar:
        # window [t-HIST_LEN .. t-1] -> predict frame t
        x = seq[t-HIST_LEN:t].unsqueeze(0).to(DEVICE, dtype=DTYPE)  # (1,HIST,1,H,W)
        y = seq[t].unsqueeze(0).to(DEVICE, dtype=DTYPE)             # (1,1,H,W)

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with autocast_ctx(use_amp):
                yhat = model(x)
                loss = lossf(yhat, y)
            scaler.scale(loss).backward()
            if CLIP_GRAD: scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            scaler.step(opt); scaler.update()
        else:
            yhat = model(x); loss = lossf(yhat, y)
            loss.backward()
            if CLIP_GRAD: nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            opt.step()

        running += float(loss.item()); nsteps += 1
        pbar.set_postfix(loss=f"{loss.item():.3e}")

    epoch_loss = running / max(1, nsteps)
    print(f"epoch {epoch:03d} | loss {epoch_loss:.6e}")
    if epoch_loss < best:
        best = epoch_loss
        torch.save({"model": model.state_dict(), "epoch": epoch, "loss": epoch_loss,
                    "hist_len": HIST_LEN, "fix_hw": (FIX_H, FIX_W)}, "ckpt_best_single.pth")

torch.save({"model": model.state_dict(), "epoch": EPOCHS, "loss": best,
            "hist_len": HIST_LEN, "fix_hw": (FIX_H, FIX_W)}, "ckpt_last_single.pth")
print("done.")
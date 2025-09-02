import os, sys, glob, re, numpy as np
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname('../'))

from src.data_processing import *
from src.machine_learning import *
plt.rcParams.update(plotting_params)

import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
import meshio, matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from tqdm import tqdm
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
EPOCHS       = 10
LR           = 1e-3
WEIGHT_DECAY = 0.0
CLIP_GRAD    = 1.0
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE        = torch.float32
SEED         = 0
torch.manual_seed(SEED); np.random.seed(SEED)

# ========== training (single sequence, tiny memory) ==========
if __name__ == "__main__":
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
    epoch_losses = []; best = np.inf
    for epoch in range(1, EPOCHS+1):
        model.train(); running = 0.0; nsteps = 0
        pbar = tqdm(range(HIST_LEN, T), desc=f"Epoch {epoch}/{EPOCHS}")
        for t in pbar:
            # window [t-HIST_LEN .. t-1] -> predict frame t
            x = seq[t-HIST_LEN:t].unsqueeze(0).to(DEVICE, dtype=DTYPE)  # (1,HIST,1,H,W)
            y = seq[t].unsqueeze(0).to(DEVICE, dtype=DTYPE) # (1,1,H,W)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with autocast_ctx(use_amp):
                    yhat = model(x)
                    # X_2D = x[:,0,...].reshape(x.shape[-2], x.shape[-1])
                    # Y_2D = y.reshape(y.shape[-2], y.shape[-1])
                    # breakpoint()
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
        epoch_losses.append(epoch_loss)
        print(f"epoch {epoch:03d} | loss {epoch_loss:.6e}")
        if epoch_loss < best:
            best = epoch_loss
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "loss": epoch_loss, "hist_len": HIST_LEN,
                        "fix_hw": (FIX_H, FIX_W)}, "ckpt_best_single.pth")
    # final save
    torch.save({"model": model.state_dict(), "epoch": EPOCHS, "loss": best,
                "hist_len": HIST_LEN, "fix_hw": (FIX_H, FIX_W)}, "test.pth")
    # ---- plots: loss curve + parity ----
    save_loss_curve(epoch_losses, out_path="loss_curve.png")
    # Parity: evaluate all steps, subsample points for scatter
    model.eval()
    pred_list, true_list = [], []
    with torch.no_grad():
        for t in range(HIST_LEN, T):
            x = seq[t-HIST_LEN:t].unsqueeze(0).to(DEVICE, dtype=DTYPE)  # (1,HIST,1,H,W)
            y = seq[t].unsqueeze(0).to(DEVICE, dtype=DTYPE)             # (1,1,H,W)
            if use_amp:
                with autocast_ctx(use_amp):
                    yhat = model(x)
            else: yhat = model(x)
            pred_list.append(yhat.squeeze().detach().cpu().flatten().numpy())
            true_list.append(y.squeeze().detach().cpu().flatten().numpy())
    y_pred, y_true = np.concatenate(pred_list, axis=0), np.concatenate(true_list, axis=0)
    r2 = r2_score(y_pred, y_true); print(f"[info] R^2 score: {r2:.4f}")
    # parity plot for the predictions
    plt.figure(figsize=(5,5))
    plt.scatter(y_true, y_pred, s=5, alpha=0.5, color='darkblue', edgecolors='none',
                label=f"$R^2$={r2:.3f}")
    lo = float(min(y_true.min(), y_pred.min())); hi = float(max(y_true.max(), y_pred.max()))
    plt.plot([lo,hi],[lo,hi], '--', lw=1, color='darkred')
    plt.xlabel("True"); plt.ylabel("Predicted")
    plt.legend(loc='upper right', frameon=True, fontsize=15)
    plt.gca().set_aspect('equal', 'box'); plt.grid(True, ls='--', alpha=0.25)
    plt.tight_layout(); plt.savefig("parity.png", dpi=250,); plt.close()
    print(f'---> saved figures: loss_curve.png, parity.png')
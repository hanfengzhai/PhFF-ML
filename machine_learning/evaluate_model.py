"""Evaluate phase field model with full/sampled modes and Gaussian blur visualization."""
import os, sys, glob, re, numpy as np, matplotlib.pyplot as plt
sys.path.append(os.path.dirname('../'))
from src.data_processing import *
from src.machine_learning_lite import *  # Using ultra-lite model to match training
plt.rcParams.update(plotting_params)
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import r2_score
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from scipy.ndimage import gaussian_filter as gf
try:
    from torch.amp import GradScaler, autocast
    scaler_ctor = lambda use_amp: GradScaler("cuda", enabled=use_amp)
    autocast_ctx = lambda use_amp: autocast("cuda", dtype=torch.float16) if use_amp else torch.cuda.amp.autocast(enabled=False)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    scaler_ctor = lambda use_amp: GradScaler(enabled=use_amp)
    autocast_ctx = lambda use_amp: autocast(enabled=use_amp)

class PhaseFieldEvaluator:
    def __init__(self, dataset_root, checkpoint_path, device="cpu", hist_len=5, test_ratio=0.2, seed=0):
        self.dataset_root = dataset_root
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.hist_len = hist_len
        self.test_ratio = test_ratio
        self.dtype = torch.float32
        torch.manual_seed(seed); np.random.seed(seed)
        self.model = self._load_model()
        self.use_amp = (device == "cuda")

    def _load_model(self):
        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        model = Model().to(self.device, dtype=self.dtype).eval()
        model.load_state_dict(ckpt["model"])
        print(f"Loaded: {self.checkpoint_path}, epoch={ckpt.get('epoch','?')}, loss={ckpt.get('test_loss','?'):.2e}")
        return model

    def process_phase_field(self, data, sigma=10.0):
        a = np.nan_to_num(np.asarray(data, dtype=np.float64), nan=np.nanmedian(data))
        b = gf(a, sigma=sigma)
        vmin, vmax = np.percentile(b, [1, 99])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            m, s = float(np.mean(b)), float(np.std(b))
            vmin, vmax = m - 3*s, m + 3*s
        return b, vmin, vmax

    def load_and_split(self, limit=None):
        sim_dirs = sorted([d for d in glob.glob(os.path.join(self.dataset_root, "sim_*")) 
                          if os.path.isdir(d)], key=natural_key)
        print(f"Found {len(sim_dirs)} sims")
        dirs_to_load = sim_dirs[:limit] if limit else sim_dirs
        seqs, names = [], []
        for d in tqdm(dirs_to_load, desc="Loading"):
            try:
                s = load_or_build_seq(d)
                if s.shape[0] > self.hist_len:
                    seqs.append(s); names.append(os.path.basename(d))
            except Exception as e: print(f"Skip {d}: {e}")
        print(f"Loaded {len(seqs)} seqs")
        train_n, test_n = train_test_split(names, test_size=self.test_ratio, random_state=0)
        tr_s, tr_n, te_s, te_n = [], [], [], []
        for s, n in zip(seqs, names):
            if n in train_n: tr_s.append(s); tr_n.append(n)
            else: te_s.append(s); te_n.append(n)
        print(f"Train: {len(tr_s)}, Test: {len(te_s)}")
        return tr_s, te_s, tr_n, te_n

    def evaluate_full(self, sequences, name):
        pred, true = [], []
        with torch.no_grad():
            for seq in tqdm(sequences, desc=f"{name}"):
                for t in range(self.hist_len, seq.shape[0]):
                    x = seq[t-self.hist_len:t].unsqueeze(0).to(self.device, dtype=self.dtype)
                    y = seq[t].unsqueeze(0).to(self.device, dtype=self.dtype)
                    if self.use_amp:
                        with autocast_ctx(True): yh = self.model(x)
                    else: yh = self.model(x)
                    pred.append(yh.squeeze().cpu().flatten().numpy())
                    true.append(y.squeeze().cpu().flatten().numpy())
        yp, yt = np.concatenate(pred), np.concatenate(true)
        m = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[m], yp[m]
        r2 = r2_score(yt, yp)
        print("{} R^2: {:.4f}".format(name, r2))
        return yp, yt, r2

    def evaluate_sampled(self, seqs, names, set_name, out_dir, sigma):
        r2s = []
        for i, (seq, nm) in enumerate(tqdm(list(zip(seqs, names)), desc=f"{set_name}")):
            t_idx = seq.shape[0] // 2 if seq.shape[0] > self.hist_len else self.hist_len
            try:
                with torch.no_grad():
                    x = seq[t_idx-self.hist_len:t_idx].unsqueeze(0).to(self.device, dtype=self.dtype)
                    yt = seq[t_idx].squeeze().numpy()
                    if self.use_amp:
                        with autocast_ctx(True): yp = self.model(x).squeeze().cpu().numpy()
                    else: yp = self.model(x).squeeze().cpu().numpy()
            except Exception as e: print(f"Err {nm}: {e}"); continue
            ytb, ytmin, ytmax = self.process_phase_field(yt, sigma)
            ypb, ypmin, ypmax = self.process_phase_field(yp, sigma)
            os.makedirs(out_dir, exist_ok=True)
            # Benchmark
            fig, ax = plt.subplots(figsize=(7, 5.5))
            ax.imshow(ytb, cmap='seismic', origin='lower', vmin=ytmin, vmax=ytmax, interpolation='bilinear')
            ax.set_title(rf'Benchmark: {nm} (t={t_idx}, $\sigma$={sigma}) [${ytmin:.2e}$, ${ytmax:.2e}$]', fontsize=15)
            ax.axis('off'); plt.tight_layout()
            plt.savefig(f"{out_dir}/sample_{i:02d}_{set_name}_{nm}_benchmark.png", dpi=250, bbox_inches='tight')
            plt.close()
            # Prediction
            fig, ax = plt.subplots(figsize=(7, 5.5))
            ax.imshow(ypb, cmap='seismic', origin='lower', vmin=ypmin, vmax=ypmax, interpolation='bilinear')
            ax.set_title(rf'Prediction: {nm} (t={t_idx}, $\sigma$={sigma}) [${ypmin:.2e}$, ${ypmax:.2e}$]', fontsize=15)
            ax.axis('off'); plt.tight_layout()
            plt.savefig(f"{out_dir}/sample_{i:02d}_{set_name}_{nm}_prediction.png", dpi=250, bbox_inches='tight')
            plt.close()
            # Parity
            ytf, ypf = yt.flatten(), yp.flatten()
            m = np.isfinite(ytf) & np.isfinite(ypf)
            ytf, ypf = ytf[m], ypf[m]
            if len(ytf) > 0:
                r2 = r2_score(ytf, ypf); r2s.append(r2)
                fig, ax = plt.subplots(figsize=(5.5, 5.5))
                ax.scatter(ytf, ypf, s=25, alpha=0.5, color='darkblue', edgecolors='none', label=rf'$R^2$={r2:.4f}')
                lo, hi = min(ytf.min(), ypf.min()), max(ytf.max(), ypf.max())
                ax.plot([lo, hi], [lo, hi], '--', lw=1.5, color='red', alpha=0.8, label='Baseline')
                ax.set_xlabel("True", fontsize=15); ax.set_ylabel("Predicted", fontsize=15)
                ax.set_title(rf'Parity: {nm} ($t={t_idx}$)', fontsize=15)
                ax.legend(loc='upper left', fontsize=15); ax.set_aspect('equal')
                plt.tight_layout()
                plt.savefig(f"{out_dir}/sample_{i:02d}_{set_name}_{nm}_parity.png", dpi=250, bbox_inches='tight')
                plt.close()
        avg = np.mean(r2s) if r2s else 0.0
        print("{} avg R^2: {:.4f}".format(set_name, avg))
        return r2s

    def plot_combined_parity(self, yp_tr, yt_tr, yp_te, yt_te, r2_tr, r2_te, path):
        max_pts = 50000
        if len(yt_tr) > max_pts:
            idx = np.random.choice(len(yt_tr), max_pts, replace=False)
            yt_tr_plot, yp_tr_plot = yt_tr[idx], yp_tr[idx]
        else:
            yt_tr_plot, yp_tr_plot = yt_tr, yp_tr
        if len(yt_te) > max_pts:
            idx = np.random.choice(len(yt_te), max_pts, replace=False)
            yt_te_plot, yp_te_plot = yt_te[idx], yp_te[idx]
        else:
            yt_te_plot, yp_te_plot = yt_te, yp_te
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        lo = float(min(yt_tr.min(), yp_tr.min(), yt_te.min(), yp_te.min()))
        hi = float(max(yt_tr.max(), yp_tr.max(), yt_te.max(), yp_te.max()))
        axes[0].scatter(yt_tr_plot, yp_tr_plot, s=1, alpha=0.3, color='blue', edgecolors='none')
        axes[0].scatter(yt_te_plot, yp_te_plot, s=1, alpha=0.3, color='red', edgecolors='none')
        axes[0].plot([lo, hi], [lo, hi], '--', lw=1.5, color='black')
        axes[0].set_xlabel("True Phase Field"); axes[0].set_ylabel("Predicted Phase Field")
        axes[0].set_title(f"Parity (sampled)\nTrain $R^2$={r2_tr:.3f}, Test $R^2$={r2_te:.3f}")
        axes[0].set_aspect('equal'); axes[0].grid(True, ls='--', alpha=0.25)
        hb = axes[1].hexbin(yt_tr, yp_tr, gridsize=50, cmap='Blues', mincnt=1, alpha=0.7, edgecolors='none')
        axes[1].hexbin(yt_te, yp_te, gridsize=50, cmap='Reds', mincnt=1, alpha=0.7, edgecolors='none')
        axes[1].plot([lo, hi], [lo, hi], '--', lw=1.5, color='black')
        axes[1].set_xlabel("True Phase Field"); axes[1].set_ylabel("Predicted Phase Field")
        axes[1].set_title(f"Density (hexbin)\nAll data")
        axes[1].set_aspect('equal'); axes[1].grid(True, ls='--', alpha=0.25)
        plt.colorbar(hb, ax=axes[1], label='Count')
        plt.tight_layout()
        plt.savefig(path, dpi=250, bbox_inches='tight'); plt.close()
        print(f"Saved: {path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description='Eval phase field model')
    p.add_argument('--checkpoint', type=str, default='results/ckpt_best_test.pth', help='Checkpoint path')
    p.add_argument('--mode', choices=['full', 'sampled'], default='sampled')
    p.add_argument('--samples-per-set', type=int, default=10)
    p.add_argument('--sigma', type=float, default=10.0)
    p.add_argument('--output-dir', type=str, default='evaluation_results')
    p.add_argument('--use-cuda', action='store_true')
    p.add_argument('--hist-len', type=int, default=5)
    p.add_argument('--test-ratio', type=float, default=0.3, help='Must match training split!')
    args = p.parse_args()
    device = "cuda" if (args.use_cuda and torch.cuda.is_available()) else "cpu"
    print(f"Device: {device}, Mode: {args.mode}")
    dataset_root = os.path.join(os.path.dirname(__file__), "..", "examples", "dataset_geomaterial_crops")
    ev = PhaseFieldEvaluator(dataset_root, args.checkpoint, device, args.hist_len, args.test_ratio)
    if args.mode == 'full':
        tr_s, te_s, tr_n, te_n = ev.load_and_split(limit=None)
        yp_tr, yt_tr, r2_tr = ev.evaluate_full(tr_s, "Train")
        yp_te, yt_te, r2_te = ev.evaluate_full(te_s, "Test")
        os.makedirs(args.output_dir, exist_ok=True)
        ev.plot_combined_parity(yp_tr, yt_tr, yp_te, yt_te, r2_tr, r2_te, f"{args.output_dir}/parity_combined.png")
        print("Train R^2: {:.4f}, Test R^2: {:.4f}, Gap: {:.4f}".format(r2_tr, r2_te, r2_tr-r2_te))
    else:
        lim = int(args.samples_per_set / (1 - args.test_ratio)) + 5
        tr_s, te_s, tr_n, te_n = ev.load_and_split(limit=lim)
        tr_s, tr_n = tr_s[:args.samples_per_set], tr_n[:args.samples_per_set]
        te_s, te_n = te_s[:args.samples_per_set], te_n[:args.samples_per_set]
        print(f"Eval: {len(tr_s)} train, {len(te_s)} test")
        tr_r2 = ev.evaluate_sampled(tr_s, tr_n, "train", f"{args.output_dir}/train", args.sigma)
        te_r2 = ev.evaluate_sampled(te_s, te_n, "test", f"{args.output_dir}/test", args.sigma)
        print("Train avg R^2: {:.4f}, Test avg R^2: {:.4f}".format(np.mean(tr_r2), np.mean(te_r2)))
        print("Figs: {}/{{train,test}}/".format(args.output_dir))
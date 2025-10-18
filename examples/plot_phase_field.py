"""Visualize phase field evolution with Gaussian blur enhancement."""
import os, sys, glob, re, numpy as np, matplotlib.pyplot as plt
sys.path.append(os.path.dirname('../'))
from src.data_processing import *
from src.machine_learning import *
plt.rcParams.update(plotting_params)
import torch
from tqdm import tqdm
from scipy.ndimage import gaussian_filter as gf

class PhaseFieldVisualizer:
    def __init__(self, dataset_root, checkpoint_path="ckpt_best_single.pth", device="cpu", hist_len=5):
        self.dataset_root = dataset_root
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.hist_len = hist_len
        self.dtype = torch.float32
        self.model = None
    
    def process_phase_field(self, data, sigma=10.0):
        a = np.nan_to_num(np.asarray(data, dtype=np.float64), nan=np.nanmedian(data))
        b = gf(a, sigma=sigma)
        vmin, vmax = np.percentile(b, [1, 99])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            m, s = float(np.mean(b)), float(np.std(b))
            vmin, vmax = m - 3*s, m + 3*s
        return b, vmin, vmax
    
    def load_model(self):
        if self.model is None and os.path.exists(self.checkpoint_path):
            ckpt = torch.load(self.checkpoint_path, map_location=self.device)
            self.model = Model().to(self.device, dtype=self.dtype).eval()
            self.model.load_state_dict(ckpt["model"])
        return self.model
    
    def plot_evolution(self, sim_dir, num_frames=10, sigma=10.0):
        nm = os.path.basename(sim_dir)
        seq = load_or_build_seq(sim_dir)
        T = seq.shape[0]
        print(f"{nm}: shape={seq.shape}, T={T}, range=[{seq.min():.2e}, {seq.max():.2e}]")
        t_idx = np.linspace(0, T-1, min(num_frames, T), dtype=int)
        n_cols, n_rows = 5, (len(t_idx) + 4) // 5
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3*n_cols, 3*n_rows))
        if n_rows == 1: axes = axes.reshape(1, -1)
        for i, t in enumerate(t_idx):
            ax = axes[i // n_cols, i % n_cols]
            f, vmin, vmax = self.process_phase_field(seq[t, 0].numpy(), sigma)
            ax.imshow(f, cmap='seismic', origin='lower', vmin=vmin, vmax=vmax, interpolation='bilinear')
            ax.set_title(f't={t}\n[{vmin:.2e},{vmax:.2e}]', fontsize=9)
            ax.axis('off')
            plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
        for i in range(len(t_idx), n_rows * n_cols):
            axes[i // n_cols, i % n_cols].axis('off')
        plt.suptitle(f'Evolution: {nm}', fontsize=16, y=0.995)
        plt.tight_layout()
        path = f"plot_evolution_{nm}.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path
    
    def plot_predictions(self, sim_dir, num_timepoints=6, sigma=10.0):
        if self.load_model() is None:
            print(f"Skip predictions: {self.checkpoint_path} not found")
            return None
        nm = os.path.basename(sim_dir)
        seq = load_or_build_seq(sim_dir)
        T = seq.shape[0]
        t_idx = np.linspace(self.hist_len, T-1, min(num_timepoints, T-self.hist_len), dtype=int)
        fig, axes = plt.subplots(len(t_idx), 3, figsize=(12, 4*len(t_idx)))
        if len(t_idx) == 1: axes = axes.reshape(1, -1)
        with torch.no_grad():
            for row, t in enumerate(t_idx):
                x = seq[t-self.hist_len:t].unsqueeze(0).to(self.device, dtype=self.dtype)
                yt = seq[t, 0].numpy()
                yp = self.model(x).squeeze().cpu().numpy()
                inp = x[0, -1, 0].cpu().numpy()
                ib, ivmin, ivmax = self.process_phase_field(inp, sigma)
                tb, tvmin, tvmax = self.process_phase_field(yt, sigma)
                pb, pvmin, pvmax = self.process_phase_field(yp, sigma)
                axes[row, 0].imshow(ib, cmap='seismic', origin='lower', vmin=ivmin, vmax=ivmax, interpolation='bilinear')
                axes[row, 0].set_title(f'Input (t={t-1})\n[{ivmin:.2e},{ivmax:.2e}]', fontsize=10)
                axes[row, 0].axis('off')
                plt.colorbar(axes[row, 0].images[0], ax=axes[row, 0], fraction=0.046)
                axes[row, 1].imshow(tb, cmap='seismic', origin='lower', vmin=tvmin, vmax=tvmax, interpolation='bilinear')
                axes[row, 1].set_title(f'Truth (t={t})\n[{tvmin:.2e},{tvmax:.2e}]', fontsize=10)
                axes[row, 1].axis('off')
                plt.colorbar(axes[row, 1].images[0], ax=axes[row, 1], fraction=0.046)
                axes[row, 2].imshow(pb, cmap='seismic', origin='lower', vmin=pvmin, vmax=pvmax, interpolation='bilinear')
                axes[row, 2].set_title(f'Pred (t={t})\n[{pvmin:.2e},{pvmax:.2e}]', fontsize=10)
                axes[row, 2].axis('off')
                plt.colorbar(axes[row, 2].images[0], ax=axes[row, 2], fraction=0.046)
        plt.suptitle(f'Predictions: {nm}', fontsize=16, y=0.995)
        plt.tight_layout()
        path = f"plot_predictions_{nm}.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path
    
    def plot_histogram(self, sim_dir):
        nm = os.path.basename(sim_dir)
        seq = load_or_build_seq(sim_dir)
        t = seq.shape[0] // 2
        f = seq[t, 0].numpy()
        n0, n1 = np.sum(np.abs(f) < 0.01), np.sum(f > 0.9)
        print(f"{nm}: near_0={n0/f.size:.2%}, near_1={n1/f.size:.2%}")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(f.flatten(), bins=100, color='blue', alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Value'); axes[0].set_ylabel('Count')
        axes[0].set_title(f'Full Range\n{nm}, t={t}')
        axes[0].set_yscale('log'); axes[0].grid(True, alpha=0.3)
        p1, p99 = np.percentile(f, [1, 99])
        m = (f >= p1) & (f <= p99)
        axes[1].hist(f[m].flatten(), bins=100, color='green', alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Value'); axes[1].set_ylabel('Count')
        axes[1].set_title(f'1-99th %ile\n[{p1:.3f}, {p99:.3f}]')
        axes[1].set_yscale('log'); axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        path = f"plot_histogram_{nm}.png"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        return path

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description='Visualize phase field')
    p.add_argument('--num-sims', type=int, default=3)
    p.add_argument('--num-frames', type=int, default=10)
    p.add_argument('--sigma', type=float, default=10.0)
    p.add_argument('--skip-evolution', action='store_true')
    p.add_argument('--skip-predictions', action='store_true')
    p.add_argument('--skip-histogram', action='store_true')
    args = p.parse_args()
    dataset_root = os.path.join(os.path.dirname(__file__), "dataset_geomaterial_crops")
    vis = PhaseFieldVisualizer(dataset_root)
    sim_dirs = sorted([d for d in glob.glob(os.path.join(dataset_root, "sim_*")) 
                      if os.path.isdir(d)], key=natural_key)
    print(f"Found {len(sim_dirs)} sims, processing first {min(args.num_sims, len(sim_dirs))}")
    for d in tqdm(sim_dirs[:args.num_sims], desc="Processing"):
        try:
            if not args.skip_evolution: vis.plot_evolution(d, args.num_frames, args.sigma)
            if not args.skip_histogram: vis.plot_histogram(d)
            if not args.skip_predictions: vis.plot_predictions(d, sigma=args.sigma)
        except Exception as e:
            print(f"Error {os.path.basename(d)}: {e}")
    print("Done!")

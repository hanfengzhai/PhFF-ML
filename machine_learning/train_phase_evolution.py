"""Train phase field evolution model on single simulation."""
import os, sys, numpy as np, matplotlib.pyplot as plt
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.data_processing import *
from src.machine_learning_lite import *  # Using ultra-lite model for memory efficiency
plt.rcParams.update(plotting_params)
import torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import r2_score
from tqdm import tqdm
try:
    from torch.amp import GradScaler, autocast
    scaler_ctor = lambda ua: GradScaler("cuda", enabled=ua)
    autocast_ctx = lambda ua: autocast("cuda", dtype=torch.float16) if ua else torch.cuda.amp.autocast(enabled=False)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    scaler_ctor = lambda ua: GradScaler(enabled=ua)
    autocast_ctx = lambda ua: autocast(enabled=ua)

class PhaseFieldTrainer:
    def __init__(self, dataset_root, hist_len=5, epochs=10, lr=1e-3, weight_decay=0.0, 
                 clip_grad=1.0, seed=0, single_sim=None, output_dir=".", test_ratio=0.3,
                 scheduler_patience=5, scheduler_factor=0.5, loss_type='weighted'):
        self.dataset_root = dataset_root
        self.hist_len = hist_len
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.clip_grad = clip_grad
        self.single_sim = single_sim
        self.output_dir = output_dir
        self.test_ratio = test_ratio
        self.scheduler_patience = scheduler_patience
        self.scheduler_factor = scheduler_factor
        self.loss_type = loss_type
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float32
        torch.manual_seed(seed); np.random.seed(seed)
        torch.backends.cudnn.benchmark = True
        os.makedirs(output_dir, exist_ok=True)

    def train_step(self, model, opt, lossf, x, y, scaler, use_amp):
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with autocast_ctx(use_amp):
                yhat = model(x)
                loss = lossf(yhat, y)
            scaler.scale(loss).backward()
            if self.clip_grad: scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), self.clip_grad)
            scaler.step(opt); scaler.update()
        else:
            yhat = model(x)
            loss = lossf(yhat, y)
            loss.backward()
            if self.clip_grad: nn.utils.clip_grad_norm_(model.parameters(), self.clip_grad)
            opt.step()
        loss_val = loss.item()
        # Clear cache to prevent memory fragmentation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return loss_val
    
    def compute_loss(self, model, seq, indices, lossf, use_amp):
        model.eval()
        running = 0.0
        with torch.no_grad():
            for t in indices:
                x = seq[t-self.hist_len:t].unsqueeze(0).to(self.device, dtype=self.dtype)
                y = seq[t].unsqueeze(0).to(self.device, dtype=self.dtype)
                if use_amp:
                    with autocast_ctx(use_amp):
                        yhat = model(x)
                else:
                    yhat = model(x)
                running += lossf(yhat, y).item()
        return running / len(indices)
    
    def train(self):
        sim_dir = pick_one_sim(self.dataset_root, self.single_sim)
        seq = load_or_build_seq(sim_dir)
        T = seq.shape[0]
        assert T > self.hist_len, f"T={T} <= hist_len={self.hist_len}"
        all_idx = list(range(self.hist_len, T))
        split = int(len(all_idx) * (1 - self.test_ratio))
        train_idx, test_idx = all_idx[:split], all_idx[split:]
        
        # Data diagnostics
        nonzero_ratio = (seq > 0.01).float().mean().item()
        print(f"Training {os.path.basename(sim_dir)}: T={T}, train={len(train_idx)}, test={len(test_idx)}, device={self.device}")
        print(f"Data stats: min={seq.min():.4f}, max={seq.max():.4f}, mean={seq.mean():.4f}, nonzero_ratio={nonzero_ratio:.2%}")
        
        model = Model().to(self.device, dtype=self.dtype)
        print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
        
        opt = optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=self.scheduler_factor,
                                                          patience=self.scheduler_patience, verbose=False)
        
        # Choose loss function
        if self.loss_type == 'weighted':
            lossf = WeightedMSELoss(zero_weight=1.0, nonzero_weight=10.0)
            print("Using WeightedMSELoss (nonzero regions weighted 10x)")
        elif self.loss_type == 'focal':
            lossf = FocalMSELoss(gamma=2.0)
            print("Using FocalMSELoss (gamma=2.0)")
        else:
            lossf = nn.MSELoss()
            print("Using standard MSELoss")
        
        use_amp = (self.device == "cuda")
        scaler = scaler_ctor(use_amp)
        train_losses, test_losses, best_test = [], [], np.inf
        current_lr = self.lr
        for ep in range(1, self.epochs+1):
            model.train()
            running = 0.0
            pbar = tqdm(train_idx, desc=f"Epoch {ep}/{self.epochs}")
            for t in pbar:
                x = seq[t-self.hist_len:t].unsqueeze(0).to(self.device, dtype=self.dtype)
                y = seq[t].unsqueeze(0).to(self.device, dtype=self.dtype)
                loss = self.train_step(model, opt, lossf, x, y, scaler, use_amp)
                running += loss
                pbar.set_postfix(train=f"{loss:.3e}", lr=f"{current_lr:.2e}")
            train_loss = running / len(train_idx)
            test_loss = self.compute_loss(model, seq, test_idx, lossf, use_amp)
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            
            # Prediction diagnostics (every 5 epochs)
            if ep % 5 == 0 or ep == 1:
                model.eval()
                with torch.no_grad():
                    t_sample = train_idx[len(train_idx)//2]
                    x_sample = seq[t_sample-self.hist_len:t_sample].unsqueeze(0).to(self.device, dtype=self.dtype)
                    y_sample = seq[t_sample].unsqueeze(0)
                    pred_sample = model(x_sample).cpu()
                    print(f"  Pred stats: min={pred_sample.min():.4f}, max={pred_sample.max():.4f}, "
                          f"mean={pred_sample.mean():.4f}, nonzero={(pred_sample>0.01).float().mean():.2%}")
                model.train()
            
            scheduler.step(test_loss)
            new_lr = opt.param_groups[0]['lr']
            lr_changed = (new_lr != current_lr)
            current_lr = new_lr
            print(f"Epoch {ep:03d} | train={train_loss:.6e}, test={test_loss:.6e}, lr={current_lr:.2e}")
            if lr_changed:
                print(f"  -> LR reduced to {current_lr:.2e}")
            if test_loss < best_test:
                best_test = test_loss
                torch.save({"model": model.state_dict(), "epoch": ep, "train_loss": train_loss,
                           "test_loss": test_loss, "hist_len": self.hist_len, "fix_hw": (128, 128)}, 
                          os.path.join(self.output_dir, "ckpt_best_test.pth"))
                print(f"  -> Saved best test checkpoint (test_loss={test_loss:.6e})")
        torch.save({"model": model.state_dict(), "epoch": self.epochs, "train_loss": train_losses[-1],
                   "test_loss": test_losses[-1], "hist_len": self.hist_len, "fix_hw": (128, 128)}, 
                  os.path.join(self.output_dir, "ckpt_last.pth"))
        self.plot_results(model, seq, train_idx, test_idx, train_losses, test_losses, use_amp)
        return model

    def plot_results(self, model, seq, train_idx, test_idx, train_losses, test_losses, use_amp):
        fig, ax = plt.subplots(figsize=(7,5))
        epochs = np.arange(1, len(train_losses)+1)
        ax.plot(epochs, train_losses, 'o-', label='Train', linewidth=2, markersize=6)
        ax.plot(epochs, test_losses, 's-', label='Test', linewidth=2, markersize=6)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.set_yscale('log')
        ax.legend(loc='best', frameon=True)
        ax.grid(True, ls='--', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "loss_curve.png"), dpi=250)
        plt.close()
        model.eval()
        train_pred, train_true = [], []
        test_pred, test_true = [], []
        with torch.no_grad():
            for t in tqdm(train_idx, desc="Eval train"):
                x = seq[t-self.hist_len:t].unsqueeze(0).to(self.device, dtype=self.dtype)
                y = seq[t].unsqueeze(0).to(self.device, dtype=self.dtype)
                if use_amp:
                    with autocast_ctx(use_amp): yhat = model(x)
                else: yhat = model(x)
                train_pred.append(yhat.squeeze().cpu().flatten().numpy())
                train_true.append(y.squeeze().cpu().flatten().numpy())
            for t in tqdm(test_idx, desc="Eval test"):
                x = seq[t-self.hist_len:t].unsqueeze(0).to(self.device, dtype=self.dtype)
                y = seq[t].unsqueeze(0).to(self.device, dtype=self.dtype)
                if use_amp:
                    with autocast_ctx(use_amp): yhat = model(x)
                else: yhat = model(x)
                test_pred.append(yhat.squeeze().cpu().flatten().numpy())
                test_true.append(y.squeeze().cpu().flatten().numpy())
        yp_train, yt_train = np.concatenate(train_pred), np.concatenate(train_true)
        yp_test, yt_test = np.concatenate(test_pred), np.concatenate(test_true)
        r2_train = r2_score(yt_train, yp_train)
        r2_test = r2_score(yt_test, yp_test)
        print(f"R^2: train={r2_train:.4f}, test={r2_test:.4f}")
        max_pts = 50000
        if len(yt_train) > max_pts:
            idx = np.random.choice(len(yt_train), max_pts, replace=False)
            yt_tr_plot, yp_tr_plot = yt_train[idx], yp_train[idx]
        else:
            yt_tr_plot, yp_tr_plot = yt_train, yp_train
        if len(yt_test) > max_pts:
            idx = np.random.choice(len(yt_test), max_pts, replace=False)
            yt_te_plot, yp_te_plot = yt_test[idx], yp_test[idx]
        else:
            yt_te_plot, yp_te_plot = yt_test, yp_test
        fig, axes = plt.subplots(1, 2, figsize=(12,5))
        lo = float(min(yt_train.min(), yp_train.min(), yt_test.min(), yp_test.min()))
        hi = float(max(yt_train.max(), yp_train.max(), yt_test.max(), yp_test.max()))
        axes[0].scatter(yt_tr_plot, yp_tr_plot, s=1, alpha=0.3, color='blue', edgecolors='none')
        axes[0].scatter(yt_te_plot, yp_te_plot, s=1, alpha=0.3, color='red', edgecolors='none')
        axes[0].plot([lo,hi], [lo,hi], '--', lw=1.5, color='black')
        axes[0].set_xlabel("True Phase Field"); axes[0].set_ylabel("Predicted Phase Field")
        axes[0].set_title(f"Parity (sampled)\nTrain $R^2$={r2_train:.3f}, Test $R^2$={r2_test:.3f}")
        axes[0].set_aspect('equal', 'box'); axes[0].grid(True, ls='--', alpha=0.25)
        hb = axes[1].hexbin(yt_train, yp_train, gridsize=50, cmap='Blues', mincnt=1, alpha=0.7, edgecolors='none')
        axes[1].hexbin(yt_test, yp_test, gridsize=50, cmap='Reds', mincnt=1, alpha=0.7, edgecolors='none')
        axes[1].plot([lo,hi], [lo,hi], '--', lw=1.5, color='black')
        axes[1].set_xlabel("True Phase Field"); axes[1].set_ylabel("Predicted Phase Field")
        axes[1].set_title(f"Density (hexbin)\nAll data")
        axes[1].set_aspect('equal', 'box'); axes[1].grid(True, ls='--', alpha=0.25)
        plt.colorbar(hb, ax=axes[1], label='Count')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "parity.png"), dpi=250)
        plt.close()
        print(f"---> saved: loss_curve.png, parity.png, ckpt_best_test.pth, ckpt_last.pth")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description='Train phase field model')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--hist-len', type=int, default=5)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--clip-grad', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--test-ratio', type=float, default=0.3, help='Test set ratio')
    p.add_argument('--scheduler-patience', type=int, default=10, help='LR scheduler patience')
    p.add_argument('--scheduler-factor', type=float, default=0.5, help='LR reduction factor')
    p.add_argument('--loss-type', type=str, default='weighted', choices=['mse', 'weighted', 'focal'],
                   help='Loss function: mse (standard), weighted (emphasize nonzero), focal (hard examples)')
    p.add_argument('--single-sim', type=str, default=None, help='e.g., sim_000')
    p.add_argument('--output-dir', type=str, default="results", help='Output directory')
    args = p.parse_args()
    dataset_root = os.path.join(os.path.dirname(__file__), "..", "examples", "dataset_geomaterial_crops")
    trainer = PhaseFieldTrainer(dataset_root, hist_len=args.hist_len, epochs=args.epochs, 
                                lr=args.lr, weight_decay=args.weight_decay, clip_grad=args.clip_grad,
                                seed=args.seed, single_sim=args.single_sim, output_dir=args.output_dir,
                                test_ratio=args.test_ratio, scheduler_patience=args.scheduler_patience, 
                                scheduler_factor=args.scheduler_factor, loss_type=args.loss_type)
    trainer.train()
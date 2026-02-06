import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.metrics import r2_score, mean_squared_error
from tqdm import tqdm

# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
try:
    from src.data_processing import plotting_params
    plt.rcParams.update(plotting_params)
except ImportError:
    pass

# Phase field scaling: raw [0,1] -> phi = 2.0 - phi_raw, so phi in [1,2], intact=2, crack=1.
# Crack mask: phi < crack_thresh.

# Import FNO model (returns delta_logits; phi_pred = init - sigmoid(delta_logits))
from train_static_phase_fno import FNO2d, SpectralConv2d


def crack_iou_dice_np(phi_pred, phi_gt, crack_thresh=1.5, eps=1e-8):
    """IoU and Dice for crack masks (phi < crack_thresh = crack/damaged); numpy arrays."""
    pred_mask = (phi_pred < crack_thresh).astype(np.float64)
    gt_mask = (phi_gt < crack_thresh).astype(np.float64)
    inter = np.sum(pred_mask * gt_mask)
    union = np.sum(pred_mask) + np.sum(gt_mask) - inter
    iou = inter / (union + eps)
    dice = 2 * inter / (np.sum(pred_mask) + np.sum(gt_mask) + eps)
    return float(iou), float(dice)


def make_grid(B, H, W, device):
    """Create coordinate grid (x, y) in [0,1]^2."""
    x = torch.linspace(0, 1, H, device=device)
    y = torch.linspace(0, 1, W, device=device)
    gridx, gridy = torch.meshgrid(x, y, indexing="ij")
    grid = torch.stack((gridx, gridy), dim=-1)  # (H,W,2)
    grid = grid.unsqueeze(0).expand(B, H, W, 2)
    return grid


def prepare_input(phi_init, device):
    """
    phi_init: (H, W) or (1, H, W) - can be on any device
    returns x: (1, H, W, 3) with (phi_init, x, y) on specified device
    """
    if phi_init.ndim == 2:
        phi_init = phi_init.unsqueeze(0)  # (1, H, W)
    phi_init = phi_init.unsqueeze(0)  # (1, 1, H, W) for batch
    phi_init = phi_init.to(device)  # Move to device
    B, _, H, W = phi_init.shape
    
    coords = make_grid(B, H, W, device)  # (1, H, W, 2)
    phi_chan = phi_init.permute(0, 2, 3, 1)  # (1, H, W, 1)
    x = torch.cat([phi_chan, coords], dim=-1)  # (1, H, W, 3)
    return x


class StaticFNOEvaluator:
    """Evaluator for static FNO2d (Δφ prediction); phi in [1,2], crack_thresh=1.5."""
    def __init__(self, model_path, modes1=16, modes2=16, width=64,
                 image_size=256, device='cuda', crack_thresh=1.5):
        self.device = device
        self.image_size = image_size
        self.crack_thresh = crack_thresh

        print(f"Loading FNO2d model from: {model_path}")
        self.model = FNO2d(modes1=modes1, modes2=modes2, width=width,
                          in_channels=3, out_channels=1)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        self.model = self.model.to(device)
        self.model.eval()
        print("✓ Model loaded (outputs delta_logits; phi_pred = init - sigmoid(delta)).")

    def evaluate_config(self, pth_path, config_name):
        """Evaluate a single configuration. Load phi in [1,2], predict phi_pred in [1,2]."""
        print(f"\nEvaluating {config_name}...")
        print(f"Loading PTH: {pth_path}")

        phase_data = torch.load(pth_path, map_location='cpu')
        if isinstance(phase_data, torch.Tensor) and phase_data.ndim == 3:
            T, H, W = phase_data.shape
        else:
            raise ValueError(f"Unexpected PTH format: {type(phase_data)}")

        phi_init_raw = phase_data[0].float().clamp(0.0, 1.0)
        phi_final_raw = phase_data[-1].float().clamp(0.0, 1.0)
        # Invert: phi = 2.0 - phi_raw (intact=2, crack=1), matching train_static_phase_fno
        phi_init = (2.0 - phi_init_raw).unsqueeze(0).unsqueeze(0)   # (1,1,H,W)
        phi_final_gt = (2.0 - phi_final_raw).unsqueeze(0).unsqueeze(0)

        if H != self.image_size or W != self.image_size:
            print(f"  Resizing from {H}x{W} to {self.image_size}x{self.image_size}")
            phi_stack = torch.stack([phi_init.squeeze(0).squeeze(0), phi_final_gt.squeeze(0).squeeze(0)], dim=0).unsqueeze(1)
            phi_resized = torch.nn.functional.interpolate(
                phi_stack, size=(self.image_size, self.image_size),
                mode='bilinear', align_corners=False
            )
            phi_init = phi_resized[0:1].unsqueeze(0)   # (1,1,H,W)
            phi_final_gt = phi_resized[1:2].unsqueeze(0)

        phi_init = phi_init.to(self.device)
        phi_final_gt = phi_final_gt.to(self.device)
        x = prepare_input(phi_init.squeeze(0), self.device)

        with torch.no_grad():
            delta_logits = self.model(x)
            delta_pred = torch.sigmoid(delta_logits)
            phi_pred = torch.clamp(phi_init - delta_pred, min=1.0, max=2.0)
            phi_pred_np = phi_pred[0, 0].cpu().numpy()
            phi_final_gt_np = phi_final_gt[0, 0].cpu().numpy()
            phi_init_np = phi_init[0, 0].cpu().numpy()

        mse = mean_squared_error(phi_final_gt_np.flatten(), phi_pred_np.flatten())
        rmse = np.sqrt(mse)
        r2 = r2_score(phi_final_gt_np.flatten(), phi_pred_np.flatten())
        mae = np.mean(np.abs(phi_final_gt_np - phi_pred_np))
        max_err = np.abs(phi_final_gt_np - phi_pred_np).max()
        iou, dice = crack_iou_dice_np(phi_pred_np, phi_final_gt_np, crack_thresh=self.crack_thresh)

        print(f"  MSE: {mse:.6e}  RMSE: {rmse:.6f}  MAE: {mae:.6f}  Max Err: {max_err:.6f}  R²: {r2:.6f}")
        print(f"  Crack mask  IoU: {iou:.4f}  Dice: {dice:.4f}  (threshold={self.crack_thresh})")

        return {
            'phi_init': phi_init_np,
            'phi_final_pred': phi_pred_np,
            'phi_final_gt': phi_final_gt_np,
            'mse': mse, 'rmse': rmse, 'mae': mae, 'max_err': max_err, 'r2': r2,
            'iou': iou, 'dice': dice,
        }
    
    def plot_comparison(self, results, output_dir, config_name, dpi=200):
        """Comparison: initial, pred final, GT final, abs error; crack mask pred, GT, XOR."""
        os.makedirs(output_dir, exist_ok=True)
        phi_init = results['phi_init']
        phi_pred = results['phi_final_pred']
        phi_gt = results['phi_final_gt']
        th = self.crack_thresh
        error = np.abs(phi_pred - phi_gt)
        pred_mask = (phi_pred < th).astype(np.float32)
        gt_mask = (phi_gt < th).astype(np.float32)
        xor_mask = np.abs(pred_mask - gt_mask)
        vmin, vmax = 1.0, 2.0
        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        ax = axes[0, 0]
        im = ax.imshow(phi_init, cmap='seismic', vmin=vmin, vmax=vmax)
        ax.set_title('Initial φ [1,2]', fontsize=14, pad=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, shrink=0.7)
        ax = axes[0, 1]
        im = ax.imshow(phi_pred, cmap='seismic', vmin=vmin, vmax=vmax)
        ax.set_title('Pred Final φ', fontsize=14, pad=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, shrink=0.7)
        ax = axes[0, 2]
        im = ax.imshow(phi_gt, cmap='seismic', vmin=vmin, vmax=vmax)
        ax.set_title('GT Final φ', fontsize=14, pad=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, shrink=0.7)
        ax = axes[0, 3]
        em = error.max() if error.max() > 0 else 1.0
        im = ax.imshow(error, cmap='hot', vmin=0, vmax=em)
        ax.set_title(f'Abs Error (R²={results["r2"]:.3f})', fontsize=14, pad=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, shrink=0.7)
        ax = axes[1, 0]
        ax.imshow(pred_mask, cmap='gray', vmin=0, vmax=1)
        ax.set_title('Pred mask (φ < th)', fontsize=14, pad=10)
        ax.axis('off')
        ax = axes[1, 1]
        ax.imshow(gt_mask, cmap='gray', vmin=0, vmax=1)
        ax.set_title('GT mask', fontsize=14, pad=10)
        ax.axis('off')
        ax = axes[1, 2]
        ax.imshow(xor_mask, cmap='hot', vmin=0, vmax=1)
        ax.set_title(f'XOR (IoU={results["iou"]:.3f}, Dice={results["dice"]:.3f})', fontsize=14, pad=10)
        ax.axis('off')
        axes[1, 3].axis('off')
        fig.suptitle(f'Static FNO2d: {config_name}  (crack_thresh={th})', fontsize=16, y=1.02)
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        output_path = os.path.join(output_dir, f'{config_name}_comparison.png')
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        print(f"  Comparison plot saved: {output_path}")
    
    def plot_parity(self, results, output_dir, config_name, dpi=200):
        """Generate parity plot."""
        os.makedirs(output_dir, exist_ok=True)
        
        pred_flat = results['phi_final_pred'].flatten()
        target_flat = results['phi_final_gt'].flatten()
        
        r2 = results['r2']
        mse = results['mse']
        
        plt.figure(figsize=(8, 8))
        plt.hexbin(target_flat, pred_flat, gridsize=100, cmap='viridis', 
                   mincnt=1, norm=LogNorm())
        plt.plot([1, 2], [1, 2], 'r--', linewidth=2, label='Perfect Prediction')
        plt.xlabel(r'Ground Truth $\phi_{final}$ [1,2]', fontsize=16)
        plt.ylabel(r'Predicted $\phi_{final}$ [1,2]', fontsize=16)
        plt.title(f'Parity: {config_name}  (R²={r2:.4f}, MSE={mse:.2e})', fontsize=16)
        plt.colorbar(label='Count', shrink=0.6)
        plt.legend(fontsize=14, loc='lower right')
        plt.tick_params(labelsize=14)
        plt.grid(True, alpha=0.3)
        plt.xlim(1, 2)
        plt.ylim(1, 2)
        plt.gca().set_aspect('equal')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'{config_name}_parity_plot.png')
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        print(f"  Parity plot saved: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate static FNO2d model')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained FNO2d model (.pth file)')
    parser.add_argument('--pth-data-root', type=str, required=True,
                       help='Root directory containing config_*/phase_evolution.pth')
    parser.add_argument('--config', type=str, required=True,
                       help='Config name to evaluate (e.g., config_001)')
    parser.add_argument('--modes1', type=int, default=16,
                       help='FNO modes1 (default: 16)')
    parser.add_argument('--modes2', type=int, default=16,
                       help='FNO modes2 (default: 16)')
    parser.add_argument('--width', type=int, default=64,
                       help='FNO width (default: 64)')
    parser.add_argument('--image-size', type=int, default=256,
                       help='Image size (default: 256)')
    parser.add_argument('--output-dir', type=str, default='evaluation_results_static',
                       help='Output directory for plots')
    parser.add_argument('--crack-thresh', type=float, default=1.5,
                       help='Crack mask threshold (phi in [1,2])')
    parser.add_argument('--device', type=str,
                       default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print("="*70)
    print("Static FNO2d Model Evaluation")
    print("="*70)
    print(f"Model: {args.model_path}")
    print(f"Config: {args.config}")
    print(f"PTH data root: {args.pth_data_root}")
    print(f"Image size: {args.image_size}")
    print(f"Device: {args.device}")
    print("="*70)
    
    # Create evaluator
    evaluator = StaticFNOEvaluator(
        model_path=args.model_path,
        modes1=args.modes1,
        modes2=args.modes2,
        width=args.width,
        image_size=args.image_size,
        device=args.device,
        crack_thresh=args.crack_thresh
    )
    
    # Evaluate
    pth_path = os.path.join(args.pth_data_root, args.config, 'phase_evolution.pth')
    if not os.path.exists(pth_path):
        print(f"ERROR: PTH file not found: {pth_path}")
        sys.exit(1)
    
    results = evaluator.evaluate_config(pth_path, args.config)
    
    # Generate plots
    print("\nGenerating visualizations...")
    evaluator.plot_comparison(results, args.output_dir, args.config)
    evaluator.plot_parity(results, args.output_dir, args.config)
    
    print("\n" + "="*70)
    print("Evaluation complete!")
    print("="*70)
    print(f"Results saved to: {args.output_dir}/")
    print(f"  - Comparison: {args.output_dir}/{args.config}_comparison.png")
    print(f"  - Parity plot: {args.output_dir}/{args.config}_parity_plot.png")
    print("="*70)

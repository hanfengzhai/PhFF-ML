"""
Evaluate trained phase field evolution model on training and testing sets.
Generates benchmark, prediction, and parity plots with Gaussian blur visualization.
"""
import os, sys, glob, re, numpy as np
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname('../'))

from src.data_processing import *
from src.machine_learning import *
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

# ========== config ==========
DATASET_ROOT = os.path.join(os.path.dirname(__file__), "dataset_geomaterial_crops")
CHECKPOINT_PATH = "ckpt_best_single.pth"
FIX_H, FIX_W = 128, 128
HIST_LEN = 5
DEVICE = "cpu"  # Force CPU to avoid CUDA compatibility issues
DTYPE = torch.float32
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)

# Test set ratio
TEST_RATIO = 0.2


def process_phase_field(data, sigma=10.0):
    """Apply Gaussian blur and robust color scaling to phase field data.
    
    Args:
        data: Input phase field array
        sigma: Gaussian blur sigma parameter
        
    Returns:
        blurred: Gaussian-blurred phase field
        vmin, vmax: Color scale limits (1st-99th percentile)
    """
    a = np.asarray(data, dtype=np.float64)
    a = np.nan_to_num(a, nan=np.nanmedian(a))
    # Apply Gaussian blur
    blurred = gf(a, sigma=sigma)
    # Robust color scaling using percentiles
    vmin, vmax = np.percentile(blurred, [1, 99])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        m, s = float(np.mean(blurred)), float(np.std(blurred))
        vmin, vmax = m - 3*s, m + 3*s
    return blurred, vmin, vmax


def load_pretrained_model(checkpoint_path):
    """Load the pretrained model from checkpoint"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model = Model().to(DEVICE, dtype=DTYPE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    print(f"Checkpoint info: epoch={checkpoint.get('epoch', 'unknown')}, loss={checkpoint.get('loss', 'unknown')}")
    return model


def get_all_simulations(dataset_root):
    """Get all simulation directories"""
    sim_dirs = sorted([d for d in glob.glob(os.path.join(dataset_root, "sim_*")) 
                       if os.path.isdir(d)], key=natural_key)
    print(f"Found {len(sim_dirs)} simulations")
    return sim_dirs


def load_limited_sequences(sim_dirs, num_samples):
    """Load only a limited number of sequences"""
    all_sequences = []
    sim_names = []
    
    for sim_dir in tqdm(sim_dirs[:num_samples], desc="Loading sequences"):
        try:
            seq = load_or_build_seq(sim_dir)
            if seq.shape[0] > HIST_LEN:
                all_sequences.append(seq)
                sim_names.append(os.path.basename(sim_dir))
        except Exception as e:
            print(f"Warning: Could not load {sim_dir}: {e}")
            continue
    
    print(f"Successfully loaded {len(all_sequences)} sequences")
    return all_sequences, sim_names


def split_data(all_sequences, sim_names, test_ratio=0.2):
    """Split data into training and testing sets"""
    train_sims, test_sims = train_test_split(sim_names, test_size=test_ratio, random_state=SEED)
    
    train_sequences = []
    test_sequences = []
    train_names = []
    test_names = []
    
    for seq, name in zip(all_sequences, sim_names):
        if name in train_sims:
            train_sequences.append(seq)
            train_names.append(name)
        else:
            test_sequences.append(seq)
            test_names.append(name)
    
    print(f"Training set: {len(train_sequences)} simulations")
    print(f"Testing set: {len(test_sequences)} simulations")
    return train_sequences, test_sequences, train_names, test_names


def plot_sample(model, seq, sim_name, t_idx, sample_idx, set_name, output_dir, sigma=10.0, use_amp=True):
    """Plot benchmark, prediction, and parity plot for a single sample with Gaussian blur.
    
    Args:
        model: Trained model
        seq: Sequence tensor
        sim_name: Simulation name
        t_idx: Time index
        sample_idx: Sample index for naming
        set_name: 'train' or 'test'
        output_dir: Output directory
        sigma: Gaussian blur parameter
        use_amp: Use automatic mixed precision
        
    Returns:
        R² score for this sample
    """
    model.eval()
    
    try:
        with torch.no_grad():
            # Prepare input
            x = seq[t_idx-HIST_LEN:t_idx].unsqueeze(0).to(DEVICE, dtype=DTYPE)
            y_true = seq[t_idx].squeeze().numpy()
            
            # Get prediction
            if use_amp and DEVICE == "cuda":
                with autocast_ctx(use_amp):
                    y_pred = model(x).squeeze().detach().cpu().numpy()
            else:
                y_pred = model(x).squeeze().detach().cpu().numpy()
    except Exception as e:
        print("Error during prediction for sample {} ({}): {}, error: {}".format(
            sample_idx, set_name, sim_name, str(e)))
        return 0.0
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Process both fields with Gaussian blur
    y_true_blur, true_vmin, true_vmax = process_phase_field(y_true, sigma)
    y_pred_blur, pred_vmin, pred_vmax = process_phase_field(y_pred, sigma)
    
    # 1. Plot benchmark (ground truth)
    fig1, ax1 = plt.subplots(figsize=(8, 7))
    im1 = ax1.imshow(y_true_blur, cmap='seismic', origin='lower', 
                     vmin=true_vmin, vmax=true_vmax, interpolation='bilinear')
    ax1.set_title(f'Benchmark: {sim_name} (t={t_idx}, blur sigma={sigma})\nRange: [{true_vmin:.2e}, {true_vmax:.2e}]', fontsize=12)
    ax1.set_aspect('equal')
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    plt.tight_layout()
    save_path1 = os.path.join(output_dir, f"sample_{sample_idx:02d}_{set_name}_{sim_name}_benchmark.png")
    plt.savefig(save_path1, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Plot prediction
    fig2, ax2 = plt.subplots(figsize=(8, 7))
    im2 = ax2.imshow(y_pred_blur, cmap='seismic', origin='lower',
                     vmin=pred_vmin, vmax=pred_vmax, interpolation='bilinear')
    ax2.set_title(f'Prediction: {sim_name} (t={t_idx}, blur sigma={sigma})\nRange: [{pred_vmin:.2e}, {pred_vmax:.2e}]', fontsize=12)
    ax2.set_aspect('equal')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    plt.tight_layout()
    save_path2 = os.path.join(output_dir, f"sample_{sample_idx:02d}_{set_name}_{sim_name}_prediction.png")
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Plot parity plot for this sample
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Check for NaN or infinity values
    valid_mask = np.isfinite(y_true_flat) & np.isfinite(y_pred_flat)
    if not np.all(valid_mask):
        print("Warning: Found NaN/Inf values in sample {} ({}): {}, removing them".format(
            sample_idx, set_name, sim_name))
        y_true_flat = y_true_flat[valid_mask]
        y_pred_flat = y_pred_flat[valid_mask]
    
    if len(y_true_flat) == 0:
        print("Error: All values are NaN/Inf for sample {} ({}): {}, skipping".format(
            sample_idx, set_name, sim_name))
        return 0.0
    
    r2 = r2_score(y_true_flat, y_pred_flat)
    
    fig3, ax3 = plt.subplots(figsize=(8, 8))
    ax3.scatter(y_true_flat, y_pred_flat, s=3, alpha=0.5, color='blue', edgecolors='none')
    
    # Perfect prediction line
    lo = min(y_true_flat.min(), y_pred_flat.min())
    hi = max(y_true_flat.max(), y_pred_flat.max())
    ax3.plot([lo, hi], [lo, hi], '--', lw=2, color='red', alpha=0.8, label='Perfect prediction')
    
    ax3.set_xlabel("True Values", fontsize=14)
    ax3.set_ylabel("Predicted Values", fontsize=14)
    ax3.set_title('Parity Plot: {} (t={})\nR^2={:.4f}'.format(sim_name, t_idx, r2), fontsize=14)
    ax3.legend(loc='upper left', frameon=True, fontsize=12)
    ax3.set_aspect('equal', 'box')
    ax3.grid(True, ls='--', alpha=0.25)
    plt.tight_layout()
    save_path3 = os.path.join(output_dir, f"sample_{sample_idx:02d}_{set_name}_{sim_name}_parity.png")
    plt.savefig(save_path3, dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Saved sample {} ({}): {}, t={}, R^2={:.4f}".format(sample_idx, set_name, sim_name, t_idx, r2))
    return r2


def evaluate_samples(model, sequences, sim_names, set_name, output_dir, sigma=10.0, use_amp=True):
    """Evaluate model on a set of samples and generate plots.
    
    Args:
        model: Trained model
        sequences: List of sequence tensors
        sim_names: List of simulation names
        set_name: 'train' or 'test'
        output_dir: Output directory
        sigma: Gaussian blur parameter
        use_amp: Use automatic mixed precision
        
    Returns:
        List of R² scores
    """
    model.eval()
    
    print(f"\nProcessing {set_name} set samples...")
    
    r2_scores = []
    
    for sample_idx, (seq, sim_name) in enumerate(zip(sequences, sim_names)):
        T = seq.shape[0]
        t_idx = T // 2 if T > HIST_LEN else HIST_LEN  # Use middle time point
        
        r2 = plot_sample(model, seq, sim_name, t_idx, sample_idx, set_name, output_dir, sigma, use_amp)
        r2_scores.append(r2)
    
    avg_r2 = np.mean(r2_scores)
    print("{} set average R^2: {:.4f}".format(set_name, avg_r2))
    return r2_scores


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate phase field evolution model')
    parser.add_argument('--samples-per-set', type=int, default=10,
                       help='Number of samples per set (default: 10)')
    parser.add_argument('--sigma', type=float, default=10.0,
                       help='Gaussian blur sigma (default: 10.0)')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                       help='Output directory (default: evaluation_results)')
    args = parser.parse_args()
    
    print("=" * 70)
    print("Phase Field Evolution Model Evaluation")
    print("=" * 70)
    print(f"Loading {args.samples_per_set} samples from each set")
    
    # Load pretrained model
    model = load_pretrained_model(CHECKPOINT_PATH)
    
    # Get all simulations
    sim_dirs = get_all_simulations(DATASET_ROOT)
    
    # Calculate how many simulations to load
    total_needed = int(args.samples_per_set / (1 - TEST_RATIO)) + 5
    total_needed = min(total_needed, len(sim_dirs))
    
    # Load sequences
    all_sequences, sim_names = load_limited_sequences(sim_dirs, total_needed)
    
    # Split data
    train_sequences, test_sequences, train_names, test_names = split_data(
        all_sequences, sim_names, TEST_RATIO)
    
    # Limit to requested samples per set
    train_sequences = train_sequences[:args.samples_per_set]
    train_names = train_names[:args.samples_per_set]
    test_sequences = test_sequences[:args.samples_per_set]
    test_names = test_names[:args.samples_per_set]
    
    print(f"\nFinal counts:")
    print(f"  Training samples: {len(train_sequences)}")
    print(f"  Testing samples: {len(test_sequences)}")
    print(f"  Total samples: {len(train_sequences) + len(test_sequences)}")
    print(f"  Total figures: {3 * (len(train_sequences) + len(test_sequences))}")
    
    use_amp = (DEVICE == "cuda")
    
    # Create output directories
    train_dir = os.path.join(args.output_dir, "train")
    test_dir = os.path.join(args.output_dir, "test")
    
    # Evaluate samples
    train_r2_scores = evaluate_samples(model, train_sequences, train_names, "train", 
                                       train_dir, args.sigma, use_amp)
    test_r2_scores = evaluate_samples(model, test_sequences, test_names, "test",
                                     test_dir, args.sigma, use_amp)
    
    print("\n" + "=" * 70)
    print("Evaluation Complete")
    print("=" * 70)
    print("Training average R^2: {:.4f}".format(np.mean(train_r2_scores)))
    print("Testing average R^2: {:.4f}".format(np.mean(test_r2_scores)))
    print("Total figures generated: {}".format(3 * (len(train_sequences) + len(test_sequences))))
    print(f"\nFigures saved in:")
    print(f"  - {train_dir}/")
    print(f"  - {test_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()


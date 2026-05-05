import os, sys, glob, re, argparse
import numpy as np
import matplotlib.pyplot as plt

def get_sim_id(f):
    try:
        return os.path.basename(f).split('_nye_tensor_step_')[0]
    except:
        return None

def get_step_number(f):
    try:
        return int(os.path.basename(f).split('step_')[1].split('.')[0])
    except:
        return -1

def compute_mask(target, mode='topk', thr=0.10, topk_frac=0.02):
    """
    Compute mask matching WeightedMaskedMSELoss logic exactly.
    target: (2, H, W) numpy array with alpha_11 and alpha_12
    Returns: mask (1, H, W) in {0, 1}, fg_ratio
    """
    mag = np.abs(target)  # (2, H, W)
    mag_scalar = mag.max(axis=0, keepdims=True)  # (1, H, W)
    
    if mode == 'threshold':
        mask = (mag_scalar > thr).astype(float)  # (1, H, W)
    elif mode == 'topk':
        H, W = mag_scalar.shape[1], mag_scalar.shape[2]
        mag_flat = mag_scalar.flatten()  # (H*W,)
        k = max(1, int(mag_flat.shape[0] * topk_frac))
        topk_indices = np.argpartition(mag_flat, -k)[-k:]
        mask_flat = np.zeros_like(mag_flat)
        mask_flat[topk_indices] = 1.0
        mask = mask_flat.reshape(1, H, W).astype(float)  # (1, H, W)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    fg_ratio = mask.mean()
    return mask, fg_ratio

def load_and_process_file(npz_path, z_slice=5, n_points=32, normalize=False, global_min=None, global_max=None):
    """Load NPZ file and extract alpha_11, alpha_12 for given z_slice."""
    data = np.load(npz_path)
    nye_tensor = data['nye_tensor']
    if nye_tensor.shape != (n_points, n_points, n_points, 3, 3):
        raise ValueError(f"Unexpected shape {nye_tensor.shape} in {os.path.basename(npz_path)}")
    
    alpha_11 = nye_tensor[:, :, z_slice, 0, 0]  # (H, W)
    alpha_12 = nye_tensor[:, :, z_slice, 0, 1]  # (H, W)
    target = np.stack([alpha_11, alpha_12], axis=0)  # (2, H, W)
    
    if normalize and global_min is not None and global_max is not None:
        rng = global_max - global_min + 1e-8
        target = (target - global_min) / rng
    
    return target

def compute_global_normalization(npz_files, z_slice=5, n_points=32):
    """Compute global min/max over all selected files."""
    all_values = []
    for npz_path in npz_files:
        try:
            target = load_and_process_file(npz_path, z_slice, n_points, normalize=False)
            all_values.append(target.flatten())
        except Exception as e:
            print(f"Warning: Failed to process {os.path.basename(npz_path)}: {e}")
            continue
    if not all_values:
        raise ValueError("No valid data found for normalization")
    all_values = np.concatenate(all_values)
    return float(all_values.min()), float(all_values.max())

def plot_pair_with_mask(alpha_11, alpha_12, mask, sim_id, step, z_slice, mode, topk_frac, thr, fg_ratio, save_path, overlay_alpha=0.25):
    """Plot two-panel figure: alpha_11 and alpha_12 with mask overlay."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    mode_str = f"mode={mode}"
    if mode == 'topk':
        mode_str += f", topk_frac={topk_frac:.4f}"
    else:
        mode_str += f", thr={thr:.4f}"
    
    title = f"{sim_id}, step={step}, z={z_slice}, {mode_str}, fg_ratio={fg_ratio:.4f}"
    fig.suptitle(title, fontsize=15)
    
    mask_2d = mask.squeeze(0)  # (H, W)
    
    for idx, (ax, data, label) in enumerate(zip(axes, [alpha_11, alpha_12], [r'$\alpha_{11}$', r'$\alpha_{12}$'])):
        im = ax.imshow(data.T, cmap='seismic', aspect='equal', origin='lower')
        ax.contourf(mask_2d.T, levels=[0.5, 1.0], colors=['red'], alpha=overlay_alpha, origin='lower')
        ax.set_title(label, fontsize=15)
        ax.set_xlabel('X', fontsize=15)
        ax.set_ylabel('Y', fontsize=15)
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_magnitude_with_mask(mag_scalar, mask, sim_id, step, z_slice, mode, topk_frac, thr, fg_ratio, save_path, overlay_alpha=0.25):
    """Plot magnitude scalar with mask overlay."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    
    mode_str = f"mode={mode}"
    if mode == 'topk':
        mode_str += f", topk_frac={topk_frac:.4f}"
    else:
        mode_str += f", thr={thr:.4f}"
    
    title = f"Magnitude scalar: {sim_id}, step={step}, z={z_slice}, {mode_str}, fg_ratio={fg_ratio:.4f}"
    ax.set_title(title, fontsize=15)
    
    mask_2d = mask.squeeze(0)  # (H, W)
    im = ax.imshow(mag_scalar.squeeze(0).T, cmap='viridis', aspect='equal', origin='lower')
    ax.contourf(mask_2d.T, levels=[0.5, 1.0], colors=['red'], alpha=overlay_alpha, origin='lower')
    ax.set_xlabel('X', fontsize=15)
    ax.set_ylabel('Y', fontsize=15)
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize mask overlay on Nye tensor fields')
    parser.add_argument('--data_dir', type=str, default='gendata', help='Data directory containing NPZ files')
    parser.add_argument('--out_dir', type=str, default='./mask_debug', help='Output directory for plots')
    parser.add_argument('--sim_id', type=str, default=None, help='Simulation ID to restrict to (e.g., sim_000)')
    parser.add_argument('--step', type=int, default=None, help='Step number to restrict to')
    parser.add_argument('--n_samples', type=int, default=12, help='Number of random samples if sim_id/step not specified')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for sampling')
    parser.add_argument('--n_points', type=int, default=32, help='Grid resolution')
    parser.add_argument('--z_slice', type=int, default=5, help='Z slice index')
    parser.add_argument('--mode', type=str, choices=['topk', 'threshold'], default='topk', help='Mask mode')
    parser.add_argument('--topk_frac', type=float, default=0.02, help='Top-k fraction for topk mode')
    parser.add_argument('--thr', type=float, default=0.10, help='Threshold for threshold mode')
    parser.add_argument('--overlay_alpha', type=float, default=0.25, help='Alpha transparency for mask overlay')
    parser.add_argument('--normalize', action='store_true', help='Apply min-max normalization before plotting')
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    loop_dir = os.path.dirname(script_dir)
    
    if not os.path.isabs(args.data_dir):
        data_dir = os.path.abspath(os.path.join(loop_dir, args.data_dir))
    else:
        data_dir = args.data_dir
    
    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory not found: {data_dir}")
    
    if not os.path.isabs(args.out_dir):
        out_dir = os.path.abspath(os.path.join(script_dir, args.out_dir))
    else:
        out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    
    npz_files = sorted(glob.glob(os.path.join(data_dir, '*_nye_tensor_step_*.npz')))
    if not npz_files:
        raise ValueError(f"No NPZ files found in {data_dir}")
    
    if args.sim_id:
        npz_files = [f for f in npz_files if get_sim_id(f) == args.sim_id]
    
    if args.step is not None:
        npz_files = [f for f in npz_files if get_step_number(f) == args.step]
    
    if not npz_files:
        raise ValueError("No files match the specified sim_id/step filters")
    
    if args.sim_id is None and args.step is None:
        np.random.seed(args.seed)
        if len(npz_files) > args.n_samples:
            npz_files = np.random.choice(npz_files, size=args.n_samples, replace=False).tolist()
        npz_files = sorted(npz_files, key=lambda f: (get_sim_id(f), get_step_number(f)))

    print(f"Processing {len(npz_files)} files...")

    global_min, global_max = None, None
    if args.normalize:
        print("Computing global normalization range...")
        global_min, global_max = compute_global_normalization(npz_files, args.z_slice, args.n_points)
        print(f"Normalization range: [{global_min:.6e}, {global_max:.6e}]")
    
    for npz_path in npz_files:
        sim_id = get_sim_id(npz_path)
        step = get_step_number(npz_path)
        
        try:
            target = load_and_process_file(npz_path, args.z_slice, args.n_points, args.normalize, global_min, global_max)
            mask, fg_ratio = compute_mask(target, args.mode, args.thr, args.topk_frac)
            
            alpha_11 = target[0]  # (H, W)
            alpha_12 = target[1]  # (H, W)
            mag = np.abs(target)  # (2, H, W)
            mag_scalar = mag.max(axis=0, keepdims=True)  # (1, H, W)
            
            pair_path = os.path.join(out_dir, f"{sim_id}_step_{step:04d}_z{args.z_slice}_mask_{args.mode}_pair.png")
            plot_pair_with_mask(alpha_11, alpha_12, mask, sim_id, step, args.z_slice, args.mode, args.topk_frac, args.thr, fg_ratio, pair_path, args.overlay_alpha)
            
            mag_path = os.path.join(out_dir, f"{sim_id}_step_{step:04d}_z{args.z_slice}_mask_{args.mode}_mag.png")
            plot_magnitude_with_mask(mag_scalar, mask, sim_id, step, args.z_slice, args.mode, args.topk_frac, args.thr, fg_ratio, mag_path, args.overlay_alpha)
            
            print(f"Generated plots for {sim_id} step {step}")
        except Exception as e:
            print(f"Error processing {os.path.basename(npz_path)}: {e}")
            continue
    
    print(f"\nAll plots saved to: {out_dir}")


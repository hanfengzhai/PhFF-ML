import os, sys, glob, meshio, matplotlib.pyplot as plt, re, numpy as np
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname('../'))

from src.data_processing import *
from src.machine_learning import *
plt.rcParams.update(plotting_params)

import torch, torch.nn as nn, torch.nn.functional as F
import meshio, matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from tqdm import tqdm
from sklearn.model_selection import train_test_split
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
CHECKPOINT_PATH = "ckpt_best_single.pth"  # Change this to your checkpoint file
FIX_H, FIX_W = 128, 128
HIST_LEN = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)

# Test set ratio
TEST_RATIO = 0.2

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
    sim_dirs = sorted([d for d in glob.glob(os.path.join(dataset_root, "sim_*")) if os.path.isdir(d)], key=natural_key)
    print(f"Found {len(sim_dirs)} simulations")
    return sim_dirs

def load_all_sequences(sim_dirs):
    """Load sequences from all simulations"""
    all_sequences = []
    sim_names = []
    
    for sim_dir in tqdm(sim_dirs, desc="Loading sequences"):
        try:
            seq = load_or_build_seq(sim_dir)
            if seq.shape[0] > HIST_LEN:  # Only include if enough frames
                all_sequences.append(seq)
                sim_names.append(os.path.basename(sim_dir))
        except Exception as e:
            print(f"Warning: Could not load {sim_dir}: {e}")
            continue
    
    print(f"Successfully loaded {len(all_sequences)} sequences")
    return all_sequences, sim_names

def split_data(all_sequences, sim_names, test_ratio=0.2):
    """Split data into training and testing sets"""
    # Split by simulation (not by frames within a simulation)
    train_sims, test_sims = train_test_split(sim_names, test_size=test_ratio, random_state=SEED)
    
    train_sequences = []
    test_sequences = []
    
    for seq, name in zip(all_sequences, sim_names):
        if name in train_sims:
            train_sequences.append(seq)
        else:
            test_sequences.append(seq)
    
    print(f"Training set: {len(train_sequences)} simulations")
    print(f"Testing set: {len(test_sequences)} simulations")
    return train_sequences, test_sequences

def evaluate_sequences(model, sequences, set_name, use_amp=True):
    """Evaluate model on a set of sequences"""
    model.eval()
    pred_list, true_list = [], []
    
    print(f"Evaluating on {set_name} set...")
    
    with torch.no_grad():
        for seq_idx, seq in enumerate(tqdm(sequences, desc=f"Processing {set_name}")):
            T = seq.shape[0]
            for t in range(HIST_LEN, T):
                x = seq[t-HIST_LEN:t].unsqueeze(0).to(DEVICE, dtype=DTYPE)  # (1,HIST,1,H,W)
                y = seq[t].unsqueeze(0).to(DEVICE, dtype=DTYPE)             # (1,1,H,W)
                
                if use_amp and DEVICE == "cuda":
                    with autocast_ctx(use_amp):
                        yhat = model(x)
                else:
                    yhat = model(x)
                
                pred_list.append(yhat.squeeze().detach().cpu().flatten().numpy())
                true_list.append(y.squeeze().detach().cpu().flatten().numpy())
    
    y_pred = np.concatenate(pred_list, axis=0)
    y_true = np.concatenate(true_list, axis=0)
    r2 = r2_score(y_true, y_pred)
    
    print(f"{set_name} set R² score: {r2:.4f}")
    return y_pred, y_true, r2

def create_parity_plot(y_pred_train, y_true_train, y_pred_test, y_true_test, 
                      r2_train, r2_test, save_path="parity_comparison.png"):
    """Create parity plot with both training and testing data"""
    plt.figure(figsize=(8, 8))
    
    # Plot training data
    plt.scatter(y_true_train, y_pred_train, s=3, alpha=0.4, color='blue', 
                label=f"Training $R^2$={r2_train:.3f}", edgecolors='none')
    
    # Plot testing data
    plt.scatter(y_true_test, y_pred_test, s=3, alpha=0.4, color='red', 
                label=f"Testing $R^2$={r2_test:.3f}", edgecolors='none')
    
    # Perfect prediction line
    lo = float(min(min(y_true_train.min(), y_pred_train.min()), 
                   min(y_true_test.min(), y_pred_test.min())))
    hi = float(max(max(y_true_train.max(), y_pred_train.max()), 
                   max(y_true_test.max(), y_pred_test.max())))
    plt.plot([lo, hi], [lo, hi], '--', lw=2, color='black', alpha=0.8)
    
    plt.xlabel("True Values", fontsize=16)
    plt.ylabel("Predicted Values", fontsize=16)
    plt.legend(loc='upper left', frameon=True, fontsize=14)
    plt.gca().set_aspect('equal', 'box')
    plt.grid(True, ls='--', alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f"Saved parity plot: {save_path}")

def plot_phase_evolution(model, sequences, sim_names, set_name, use_amp=True, max_sequences=5):
    """Plot phase field evolution predictions"""
    model.eval()
    
    print(f"Generating phase evolution plots for {set_name} set...")
    
    # Limit to max_sequences for visualization
    sequences_to_plot = sequences[:max_sequences]
    sim_names_to_plot = sim_names[:max_sequences]
    
    for seq_idx, (seq, sim_name) in enumerate(zip(sequences_to_plot, sim_names_to_plot)):
        T = seq.shape[0]
        
        # Select a few time points for visualization
        time_points = [HIST_LEN, T//2, T-1] if T > HIST_LEN + 2 else [HIST_LEN]
        
        fig, axes = plt.subplots(len(time_points), 3, figsize=(15, 5*len(time_points)))
        if len(time_points) == 1:
            axes = axes.reshape(1, -1)
        
        with torch.no_grad():
            for row, t in enumerate(time_points):
                # Input history
                x = seq[t-HIST_LEN:t].unsqueeze(0).to(DEVICE, dtype=DTYPE)
                y_true = seq[t].squeeze().numpy()
                
                # Prediction
                if use_amp and DEVICE == "cuda":
                    with autocast_ctx(use_amp):
                        y_pred = model(x).squeeze().detach().cpu().numpy()
                else:
                    y_pred = model(x).squeeze().detach().cpu().numpy()
                
                # Plot input (last frame of history)
                im1 = axes[row, 0].imshow(x[0, -1, 0].cpu().numpy(), cmap='viridis', origin='lower')
                axes[row, 0].set_title(f'Input (t-1)', fontsize=12)
                axes[row, 0].set_aspect('equal')
                plt.colorbar(im1, ax=axes[row, 0])
                
                # Plot true
                im2 = axes[row, 1].imshow(y_true, cmap='viridis', origin='lower')
                axes[row, 1].set_title(f'True (t={t})', fontsize=12)
                axes[row, 1].set_aspect('equal')
                plt.colorbar(im2, ax=axes[row, 1])
                
                # Plot prediction
                im3 = axes[row, 2].imshow(y_pred, cmap='viridis', origin='lower')
                axes[row, 2].set_title(f'Predicted (t={t})', fontsize=12)
                axes[row, 2].set_aspect('equal')
                plt.colorbar(im3, ax=axes[row, 2])
        
        plt.suptitle(f'Phase Field Evolution - {sim_name} ({set_name} set)', fontsize=16)
        plt.tight_layout()
        
        save_path = f"phase_evolution_{set_name}_{sim_name}.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Saved phase evolution plot: {save_path}")

def main():
    print("=== Phase Field Evolution Model Evaluation ===")
    
    # Load pretrained model
    model = load_pretrained_model(CHECKPOINT_PATH)
    
    # Get all simulations
    sim_dirs = get_all_simulations(DATASET_ROOT)
    
    # Load all sequences
    all_sequences, sim_names = load_all_sequences(sim_dirs)
    
    # Split data
    train_sequences, test_sequences = split_data(all_sequences, sim_names, TEST_RATIO)
    
    # Get test simulation names
    train_sims, test_sims = train_test_split(sim_names, test_size=TEST_RATIO, random_state=SEED)
    train_sim_names = [name for name in sim_names if name in train_sims]
    test_sim_names = [name for name in sim_names if name in test_sims]
    
    # Evaluate on both sets
    use_amp = (DEVICE == "cuda")
    
    print("\n=== Evaluation Results ===")
    y_pred_train, y_true_train, r2_train = evaluate_sequences(model, train_sequences, "Training", use_amp)
    y_pred_test, y_true_test, r2_test = evaluate_sequences(model, test_sequences, "Testing", use_amp)
    
    # Create parity plot
    print("\n=== Creating Parity Plot ===")
    create_parity_plot(y_pred_train, y_true_train, y_pred_test, y_true_test, 
                       r2_train, r2_test)
    
    # Generate phase evolution plots
    print("\n=== Generating Phase Evolution Plots ===")
    plot_phase_evolution(model, train_sequences, train_sim_names, "train", use_amp)
    plot_phase_evolution(model, test_sequences, test_sim_names, "test", use_amp)
    
    print("\n=== Evaluation Complete ===")
    print(f"Training R²: {r2_train:.4f}")
    print(f"Testing R²: {r2_test:.4f}")
    print(f"Generalization gap: {r2_train - r2_test:.4f}")

if __name__ == "__main__":
    main()

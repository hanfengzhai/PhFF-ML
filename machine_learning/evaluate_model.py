'''
python3 evaluate_model.py  \
            --model-path results_phase_evolution/best_model.pth \
            --sim sim_001 \
            --timesteps 0 15 50 100 120 150 185
'''
import os, sys, argparse, numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from tqdm import tqdm

# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

# Import model classes from training script
sys.path.insert(0, os.path.dirname(__file__))
from train_phase_field_evolution import PhaseFieldGRUModel, FFTPreprocessor, BoundaryEncoder


class ModelEvaluator:
    """Evaluate pretrained model on specific simulations."""
    def __init__(self, model_path, phase_dir, boundary_dir, seq_len=10, 
                 use_fft=True, device='cuda'):
        self.model_path = model_path
        self.phase_dir = phase_dir
        self.boundary_dir = boundary_dir
        self.seq_len = seq_len
        self.device = device

        # Load model
        print(f"Loading model from: {model_path}")
        self.model = PhaseFieldGRUModel(image_size=128, C_hid=64, use_fft=use_fft)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model = self.model.to(device)
        self.model.eval()
        print("✓ Model loaded successfully!")

    def run_simulation(self, sim_name, max_steps=200):
        sim_phase_dir = os.path.join(self.phase_dir, sim_name)
        sim_boundary_dir = os.path.join(self.boundary_dir, sim_name)
        if not os.path.exists(sim_phase_dir) or not os.path.exists(sim_boundary_dir):
            raise FileNotFoundError(f"Simulation data not found for {sim_name}")
        # Load all timestep files
        phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
        max_files = min(max_steps, len(phase_files))
        print(f"Running simulation for {sim_name} over {max_files} timesteps...")
        # Load initial sequence
        long_phase = []
        long_boundary = []
        for i in tqdm(range(max_files), desc='Loading data'):
            phase = np.load(os.path.join(sim_phase_dir, phase_files[i]))
            boundary = np.load(os.path.join(sim_boundary_dir, phase_files[i]))
            long_phase.append(phase)
            long_boundary.append(boundary)
        long_phase = np.array(long_phase)  # (T, 1, H, W)
        long_boundary = np.array(long_boundary)  # (T, 4, 2)

        # Run autoregressive prediction
        print("Running autoregressive prediction...")
        pred_sequence = []
        with torch.no_grad():
            for t in tqdm(range(len(long_phase) - self.seq_len), desc='Predicting'):
                # Use last seq_len steps to predict next
                phase_input = torch.FloatTensor(long_phase[t:t+self.seq_len]).unsqueeze(0).to(self.device)
                boundary_input = torch.FloatTensor(long_boundary[t:t+self.seq_len]).unsqueeze(0).to(self.device)
                pred, _ = self.model(phase_input, boundary_input)
                # Take the last prediction
                pred_sequence.append(pred[0, -1].cpu().numpy())
        # Skip first seq_len timesteps (used as input)
        target_seq = long_phase[self.seq_len:]  # (T, 1, H, W)
        pred_seq = np.array(pred_sequence)  # (T, 1, H, W)
        boundary_seq = long_boundary[self.seq_len:]  # (T, 4, 2)
        print(f"✓ Simulation complete: {len(pred_seq)} timesteps predicted")
        return target_seq, pred_seq, boundary_seq

    def plot_comparison(self, target_seq, pred_seq, output_dir, timesteps, sim_name):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Generating comparison plots for timesteps: {timesteps}")
        for t in tqdm(timesteps, desc='Plotting'):
            if t >= len(pred_seq):
                print(f"Warning: Timestep {t} exceeds sequence length ({len(pred_seq)}). Skipping.")
                continue
            # Create side-by-side comparison
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            r2_phase = r2_score(target_seq[t, 0].flatten(), pred_seq[t, 0].flatten())
            # FEM (ground truth)
            ax_fem = axes[0]
            im_fem = ax_fem.imshow(target_seq[t, 0], cmap='seismic', vmin=0, vmax=1)
            ax_fem.axis('off')
            ax_fem.set_title('Phase-field FEM', fontsize=15, pad=15,
                             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                    edgecolor='gray', linewidth=1))
            plt.colorbar(im_fem, ax=ax_fem, shrink=0.9, pad=0.03)
            # CNN prediction
            ax_cnn = axes[1]
            im_cnn = ax_cnn.imshow(pred_seq[t, 0], cmap='seismic', vmin=0, vmax=1)
            ax_cnn.axis('off')
            ax_cnn.set_title('CNN-GRU', fontsize=15, pad=15,
                             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                    edgecolor='gray', linewidth=1))
            plt.colorbar(im_cnn, ax=ax_cnn, shrink=0.9, pad=0.03)
            # Add timestep info
            fig.suptitle(fr'Phase Field Evolution at $t={t}$: {sim_name}; $R^2={r2_phase:.4f}$', 
                         fontsize=15, y=0.996)
            plt.tight_layout()
            # Save with timestep suffix
            output_path = os.path.join(output_dir, f'{sim_name}_step{t}.png')
            plt.savefig(output_path, dpi=250, bbox_inches='tight')
            plt.close()
        print(f"---> saved {len([t for t in timesteps if t < len(pred_seq)])} plots to {output_dir}")

    def plot_boundary_displacements(self, boundary_seq, output_dir, timesteps, sim_name):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Generating boundary displacement plots for timesteps: {timesteps}")
        # Boundary labels
        boundary_labels = ['Top', 'Bottom', 'Left', 'Right']
        for t in tqdm(timesteps, desc='Plotting boundary'):
            if t >= len(boundary_seq):
                print(f"Warning: Timestep {t} exceeds sequence length ({len(boundary_seq)}). Skipping.")
                continue
            fig, axes = plt.subplots(2, 2, figsize=(7, 7), sharey=True, sharex=True)
            fig.suptitle(f'Boundary Displacements at $t={t}$: {sim_name}', 
                        fontsize=15, y=0.995)
            # Plot each boundary (top, bottom, left, right)
            for i, (boundary_name, ax) in enumerate(zip(boundary_labels, axes.flat)):
                boundary_data = boundary_seq[t, i]  # (u_x, u_y)
                u_x_val = boundary_data[0]
                u_y_val = boundary_data[1]
                x_line = np.linspace(0, 100, 100)
                u_x_line = np.full_like(x_line, u_x_val)
                u_y_line = np.full_like(x_line, u_y_val)
                # Plot lines
                ax.plot(x_line, u_x_line, 'b-', linewidth=2, label=r'$u_x$', alpha=0.7)
                ax.plot(x_line, u_y_line, 'r-', linewidth=2, label=r'$u_y$', alpha=0.7)
                # Customize plot
                if i == 0:
                    ax.set_ylabel('Displacement', fontsize=15)
                if i == 2:
                    ax.set_xlabel('Position along boundary', fontsize=15)
                    ax.set_ylabel('Displacement', fontsize=15)
                if i == 3:
                    ax.set_xlabel('Position along boundary', fontsize=15)
                ax.set_title(f'{boundary_name} Boundary', fontsize=15, pad=10)
                ax.tick_params(labelsize=15)
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.set_axisbelow(True)
                ax.legend(loc='best', fontsize=15)
                ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
            plt.tight_layout()
            # Save with timestep suffix
            output_path = os.path.join(output_dir, f'{sim_name}_boundary_step{t}.png')
            plt.savefig(output_path, dpi=250, bbox_inches='tight')
            plt.close()
        print(f"---> saved {len([t for t in timesteps if t < len(boundary_seq)])} boundary plots to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Evaluate pretrained phase field evolution model on specific simulations')
    parser.add_argument('--model-path', type=str, required=True, help='Path to pretrained model (.pth file)')
    parser.add_argument('--phase-dir', type=str, default='dataset_phase_images', help='Directory with phase field images')
    parser.add_argument('--boundary-dir', type=str, default='dataset_boundary_conditions', help='Directory with boundary conditions')
    parser.add_argument('--sim', type=str, required=True, help='Simulation name to evaluate (e.g., sim_001)')
    parser.add_argument('--timesteps', nargs='+', type=int, 
                        default=[0, 15, 50, 100, 150], help='Timesteps to plot (default: 0 15 50 100 150)')
    parser.add_argument('--max-steps', type=int, default=200, help='Maximum timesteps to simulate (default: 200)')
    parser.add_argument('--seq-len', type=int, default=10, help='Sequence length used during training (default: 10)')
    parser.add_argument('--no-fft', action='store_true', help='Disable FFT preprocessing')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory for plots')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    print("="*60)
    print("Phase Field Evolution Model Evaluation")
    print("="*60)
    print(f"Model: {args.model_path}")
    print(f"Simulation: {args.sim}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Max steps: {args.max_steps}")
    print(f"FFT preprocessing: {not args.no_fft}")
    print(f"Device: {args.device}")
    print("="*60)
    print("")

    # Create evaluator
    evaluator = ModelEvaluator(model_path=args.model_path, phase_dir=args.phase_dir,
        boundary_dir=args.boundary_dir, seq_len=args.seq_len,
        use_fft=not args.no_fft, device=args.device)
    # Run simulation
    target_seq, pred_seq, boundary_seq = evaluator.run_simulation(sim_name=args.sim,
        max_steps=args.max_steps)
    # Generate phase field plots
    evaluator.plot_comparison(target_seq=target_seq, pred_seq=pred_seq,
        output_dir=args.output_dir, timesteps=args.timesteps, sim_name=args.sim)
    # Generate boundary displacement plots
    evaluator.plot_boundary_displacements(boundary_seq=boundary_seq, output_dir=args.output_dir,
            timesteps=args.timesteps, sim_name=args.sim)
    print("")
    print("="*60)
    print("Evaluation complete!")
    print(f"Results saved to: {args.output_dir}/")
    print("="*60)
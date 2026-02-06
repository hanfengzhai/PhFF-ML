"""Comprehensive evaluation of super-resolution and phase evolution models."""
import os, sys, argparse
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sys.path.insert(0, os.path.dirname(__file__))
# Import from 1_gen_cond_diff - can't use standard import due to numeric prefix
import importlib.util
_ml_dir = os.path.dirname(__file__)
_data_utils_path = os.path.join(_ml_dir, "1_gen_cond_diff", "data_utils.py")
_data_utils_spec = importlib.util.spec_from_file_location("data_utils", _data_utils_path)
data_utils = importlib.util.module_from_spec(_data_utils_spec)
_data_utils_spec.loader.exec_module(data_utils)
PhaseFieldBoundaryDataset = data_utils.PhaseFieldBoundaryDataset
mean_field_upsample_sparse_measurements = data_utils.mean_field_upsample_sparse_measurements

_conditional_superres_path = os.path.join(_ml_dir, "1_gen_cond_diff", "conditional_superres_diffusion.py")
_conditional_superres_spec = importlib.util.spec_from_file_location("conditional_superres_diffusion", _conditional_superres_path)
conditional_superres_diffusion = importlib.util.module_from_spec(_conditional_superres_spec)
_conditional_superres_spec.loader.exec_module(conditional_superres_diffusion)
ConditionalSuperResDiffusion = conditional_superres_diffusion.ConditionalSuperResDiffusion

_infer_posterior_path = os.path.join(_ml_dir, "1_gen_cond_diff", "infer_posterior.py")
_infer_posterior_spec = importlib.util.spec_from_file_location("infer_posterior", _infer_posterior_path)
infer_posterior = importlib.util.module_from_spec(_infer_posterior_spec)
_infer_posterior_spec.loader.exec_module(infer_posterior)
generate_sparse_measurements = infer_posterior.generate_sparse_measurements

from 2_phase_time_evo.train_phase_field_evolution import PhaseFieldGRUModel, PhaseFieldDataset
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

class FullWorkflowEvaluator:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.superres_dir = self.output_dir / "superres_eval"
        self.evolution_dir = self.output_dir / "evolution_eval"
        self.superres_dir.mkdir(exist_ok=True)
        self.evolution_dir.mkdir(exist_ok=True)
        self.all_sims = sorted([f"sim_{i:03d}" for i in range(100)])
        np.random.seed(42)
        np.random.shuffle(self.all_sims)
        self.train_sims = self.all_sims[:80]
        self.test_sims = self.all_sims[80:]
        print(f"Train simulations: {len(self.train_sims)}")
        print(f"Test simulations: {len(self.test_sims)}")
        print(f"Test sims: {self.test_sims[:5]}...")

    def load_superres_model(self):
        model = ConditionalSuperResDiffusion(
            image_size=self.args.image_size,
            base_channels=self.args.base_channels,
            num_timesteps=self.args.num_timesteps,
            beta_schedule=self.args.beta_schedule,
            use_aux_conditioning=self.args.use_aux_conditioning).to(self.device)
        ckpt = torch.load(self.args.superres_model, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)
        for name in ("betas", "alphas", "alphas_cumprod", "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod"):
            tensor = getattr(model, name, None)
            if tensor is not None:
                setattr(model, name, tensor.to(self.device))
        model.eval()
        return model

    def load_phase_model(self):
        model = PhaseFieldGRUModel(
            image_size=self.args.image_size,
            C_hid=self.args.phase_hidden,
            use_fft=not self.args.no_fft).to(self.device)
        ckpt = torch.load(self.args.phase_model, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt)
        model.eval()
        return model

    def evaluate_superres(self):
        print("\n" + "="*60)
        print("Evaluating Super-Resolution Model")
        print("="*60)
        model = self.load_superres_model()
        dataset = PhaseFieldBoundaryDataset(
            phase_dir=self.args.phase_dir,
            boundary_dir=self.args.boundary_dir,
            sim_names=self.test_sims,
            image_size=self.args.image_size)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        all_preds, all_targets, all_sparse = [], [], []
        for batch in tqdm(dataloader, desc="SuperRes eval"):
            phi_true = batch['phi'][0, 0].cpu().numpy()
            rows, cols, sparse_vals = generate_sparse_measurements(
                phi_true, num_measurements=self.args.num_sparse, method='grid')
            sparse_map = mean_field_upsample_sparse_measurements(
                sparse_vals.numpy(), rows, cols,
                output_shape=phi_true.shape, method='bilinear')
            sparse_tensor = torch.FloatTensor(sparse_map).unsqueeze(0).unsqueeze(0).to(self.device)
            aux = torch.FloatTensor([sparse_map.mean()]).to(self.device) if self.args.use_aux_conditioning else None
            with torch.no_grad():
                phi_pred = model.sample(sparse_tensor, device=self.device, aux_cond=aux)[0, 0].cpu().numpy()
            all_preds.append(phi_pred)
            all_targets.append(phi_true)
            all_sparse.append(sparse_map)
        preds = np.array(all_preds)
        targets = np.array(all_targets)
        sparse = np.array(all_sparse)
        r2 = r2_score(targets.flatten(), preds.flatten())
        rmse = np.sqrt(mean_squared_error(targets.flatten(), preds.flatten()))
        mae = mean_absolute_error(targets.flatten(), preds.flatten())
        print(f"SuperRes R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        self._plot_superres_comparison(preds, targets, sparse)
        self._plot_superres_parity(preds, targets)
        np.savez(self.superres_dir / "superres_metrics.npz",
                 r2=r2, rmse=rmse, mae=mae, preds=preds, targets=targets)
        return r2, rmse, mae

    def _plot_superres_comparison(self, preds, targets, sparse, num_samples=6):
        n = min(num_samples, len(preds))
        fig, axes = plt.subplots(3, n, figsize=(2*n, 6))
        if n == 1:
            axes = axes[:, np.newaxis]
        indices = np.linspace(0, len(preds)-1, n, dtype=int)
        for i, idx in enumerate(indices):
            axes[0, i].imshow(sparse[idx], cmap='seismic', vmin=0, vmax=1)
            axes[0, i].set_title('Sparse Input', fontsize=15)
            axes[0, i].axis('off')
            axes[1, i].imshow(targets[idx], cmap='seismic', vmin=0, vmax=1)
            axes[1, i].set_title('Ground Truth', fontsize=15)
            axes[1, i].axis('off')
            axes[2, i].imshow(preds[idx], cmap='seismic', vmin=0, vmax=1)
            axes[2, i].set_title('Predicted', fontsize=15)
            axes[2, i].axis('off')
        plt.tight_layout()
        plt.savefig(self.superres_dir / "superres_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_superres_parity(self, preds, targets):
        pred_flat = preds.flatten()
        target_flat = targets.flatten()
        r2 = r2_score(target_flat, pred_flat)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.hexbin(target_flat, pred_flat, gridsize=50, cmap='seismic', mincnt=1)
        ax.plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect')
        ax.set_xlabel('Ground Truth', fontsize=15)
        ax.set_ylabel('Predicted', fontsize=15)
        ax.set_title(f'SuperRes Parity Plot (R² = {r2:.4f})', fontsize=15)
        ax.legend(fontsize=15)
        ax.tick_params(labelsize=15)
        plt.tight_layout()
        plt.savefig(self.superres_dir / "superres_parity.png", dpi=150, bbox_inches='tight')
        plt.close()

    def verify_future_prediction(self, model):
        """Verify that the model predicts future timesteps, not just reconstructs."""
        print("Verifying future prediction capability...")
        test_dataset = PhaseFieldDataset(
            phase_dir=self.args.phase_dir,
            boundary_dir=self.args.boundary_dir,
            sim_names=self.test_sims[:1],
            seq_len=self.args.seq_len)
        if len(test_dataset) == 0:
            print("Warning: No test data for verification")
            return
        phase_seq, boundary_seq, target_seq = test_dataset[0]
        phase_seq = phase_seq.unsqueeze(0).to(self.device)
        boundary_seq = boundary_seq.unsqueeze(0).to(self.device)
        target_seq = target_seq.unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred_seq, _ = model(phase_seq, boundary_seq)
        input_last = phase_seq[0, -1].cpu().numpy()
        pred_last = pred_seq[0, -1].cpu().numpy()
        target_last = target_seq[0, -1].cpu().numpy()
        input_target_diff = np.mean(np.abs(input_last - target_last))
        pred_target_diff = np.mean(np.abs(pred_last - target_last))
        print(f"  Input vs Target difference: {input_target_diff:.6f}")
        print(f"  Prediction vs Target difference: {pred_target_diff:.6f}")
        if pred_target_diff < input_target_diff * 0.9:
            print("  ✓ Model is predicting future (not just copying input)")
        else:
            print("  ⚠ Warning: Model may be reconstructing rather than predicting")

    def evaluate_evolution(self):
        print("\n" + "="*60)
        print("Evaluating Phase Evolution Model (Future Prediction)")
        print("="*60)
        model = self.load_phase_model()
        self.verify_future_prediction(model)
        all_preds, all_targets = [], []
        for sim_name in tqdm(self.test_sims[:10], desc="Evolution eval"):
            phase_dir = Path(self.args.phase_dir) / sim_name
            boundary_dir = Path(self.args.boundary_dir) / sim_name
            if not phase_dir.exists() or not boundary_dir.exists():
                continue
            phase_files = sorted([f for f in phase_dir.iterdir() if f.suffix == '.npy'])
            if len(phase_files) < self.args.seq_len + 20:
                continue
            phase_seq = np.stack([np.load(phase_dir / f) for f in phase_files[:self.args.seq_len]])
            boundary_files = sorted([f for f in boundary_dir.iterdir() if f.suffix == '.npy'])
            boundary_seq = np.stack([np.load(boundary_dir / f) for f in boundary_files[:self.args.seq_len]])
            target_phases = np.stack([np.load(phase_dir / f) for f in phase_files[self.args.seq_len:self.args.seq_len+20]])
            target_boundaries = np.stack([np.load(boundary_dir / f) for f in boundary_files[self.args.seq_len:self.args.seq_len+20]])
            history = list(phase_seq)
            bc_history = list(boundary_seq)
            pred_sequence = []
            with torch.no_grad():
                for t in range(20):
                    phi_window = torch.FloatTensor(np.stack(history[-self.args.seq_len:])).unsqueeze(0).to(self.device)
                    if t < len(target_boundaries):
                        bc_window = torch.FloatTensor(np.concatenate([bc_history[-(self.args.seq_len-1):], target_boundaries[t:t+1]], axis=0)).unsqueeze(0).to(self.device)
                    else:
                        bc_window = torch.FloatTensor(bc_history[-self.args.seq_len:]).unsqueeze(0).to(self.device)
                    pred_seq, _ = model(phi_window, bc_window)
                    next_frame = pred_seq[0, -1].cpu().numpy()
                    pred_sequence.append(next_frame)
                    history.append(next_frame)
                    if t < len(target_boundaries):
                        bc_history.append(target_boundaries[t])
            all_preds.append(np.array(pred_sequence))
            all_targets.append(target_phases)
        if not all_preds:
            print("No valid test sequences found")
            return None, None, None
        preds = np.array(all_preds)
        targets = np.array(all_targets)
        r2 = r2_score(targets.flatten(), preds.flatten())
        rmse = np.sqrt(mean_squared_error(targets.flatten(), preds.flatten()))
        mae = mean_absolute_error(targets.flatten(), preds.flatten())
        print(f"Evolution R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        self._plot_evolution_comparison(preds, targets)
        self._plot_evolution_parity(preds, targets)
        self._plot_evolution_timeseries(preds, targets)
        np.savez(self.evolution_dir / "evolution_metrics.npz",
                 r2=r2, rmse=rmse, mae=mae, preds=preds, targets=targets)
        return r2, rmse, mae

    def _plot_evolution_comparison(self, preds, targets, num_samples=3):
        n = min(num_samples, len(preds))
        timesteps = [0, 9, 19]
        fig, axes = plt.subplots(2*n, len(timesteps), figsize=(3*len(timesteps), 2*n))
        if n == 1:
            axes = axes[np.newaxis, :]
        for i in range(n):
            for j, t in enumerate(timesteps):
                if t >= targets.shape[1]:
                    continue
                axes[2*i, j].imshow(targets[i, t], cmap='seismic', vmin=0, vmax=1)
                axes[2*i, j].set_title(f'GT t={t}', fontsize=15)
                axes[2*i, j].axis('off')
                axes[2*i+1, j].imshow(preds[i, t], cmap='seismic', vmin=0, vmax=1)
                axes[2*i+1, j].set_title(f'Pred t={t}', fontsize=15)
                axes[2*i+1, j].axis('off')
        plt.tight_layout()
        plt.savefig(self.evolution_dir / "evolution_comparison.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_evolution_parity(self, preds, targets):
        pred_flat = preds.flatten()
        target_flat = targets.flatten()
        r2 = r2_score(target_flat, pred_flat)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.hexbin(target_flat, pred_flat, gridsize=50, cmap='seismic', mincnt=1)
        ax.plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect')
        ax.set_xlabel('Ground Truth', fontsize=15)
        ax.set_ylabel('Predicted', fontsize=15)
        ax.set_title(f'Evolution Parity Plot (R² = {r2:.4f})', fontsize=15)
        ax.legend(fontsize=15)
        ax.tick_params(labelsize=15)
        plt.tight_layout()
        plt.savefig(self.evolution_dir / "evolution_parity.png", dpi=150, bbox_inches='tight')
        plt.close()

    def _plot_evolution_timeseries(self, preds, targets):
        n = min(3, len(preds))
        fig, axes = plt.subplots(n, 1, figsize=(8, 3*n))
        if n == 1:
            axes = [axes]
        for i in range(n):
            T = min(preds.shape[1], targets.shape[1])
            t_range = np.arange(T)
            mse_per_t = [mean_squared_error(targets[i, t].flatten(), preds[i, t].flatten()) for t in range(T)]
            axes[i].plot(t_range, mse_per_t, 'b-', lw=2, label='MSE')
            axes[i].set_xlabel('Timestep (Future)', fontsize=15)
            axes[i].set_ylabel('MSE', fontsize=15)
            axes[i].set_title(f'Test Simulation {i+1}: Prediction Error Over Time', fontsize=15)
            axes[i].legend(fontsize=15)
            axes[i].tick_params(labelsize=15)
            axes[i].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.evolution_dir / "evolution_timeseries.png", dpi=150, bbox_inches='tight')
        plt.close()

    def run(self):
        print(f"\n{'='*60}")
        print("Full Workflow Evaluation")
        print(f"{'='*60}")
        print(f"Output directory: {self.output_dir}")
        superres_metrics = self.evaluate_superres()
        evolution_metrics = self.evaluate_evolution()
        print(f"\n{'='*60}")
        print("Evaluation Summary")
        print(f"{'='*60}")
        if superres_metrics:
            print(f"Super-Resolution: R²={superres_metrics[0]:.4f}, RMSE={superres_metrics[1]:.4f}, MAE={superres_metrics[2]:.4f}")
        if evolution_metrics:
            print(f"Phase Evolution: R²={evolution_metrics[0]:.4f}, RMSE={evolution_metrics[1]:.4f}, MAE={evolution_metrics[2]:.4f}")
        print(f"\nResults saved to: {self.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate full workflow on test set")
    parser.add_argument("--phase-dir", type=str, required=True, help="Phase field directory")
    parser.add_argument("--boundary-dir", type=str, required=True, help="Boundary conditions directory")
    parser.add_argument("--superres-model", type=str, required=True, help="Super-resolution model path")
    parser.add_argument("--phase-model", type=str, required=True, help="Phase evolution model path")
    parser.add_argument("--output-dir", type=str, default="evaluation_results", help="Output directory")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--num-timesteps", type=int, default=1000)
    parser.add_argument("--beta-schedule", type=str, default="linear")
    parser.add_argument("--use-aux-conditioning", action="store_true")
    parser.add_argument("--num-sparse", type=int, default=100)
    parser.add_argument("--seq-len", type=int, default=10)
    parser.add_argument("--phase-hidden", type=int, default=64)
    parser.add_argument("--no-fft", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluator = FullWorkflowEvaluator(args)
    evaluator.run()


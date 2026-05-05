"""
Evaluate a trained CNN2D-ConvGRU model on Nye tensor data.

Supports the current pipeline:
- Stacked NPZ format (sim_XXX_nye_tensor.npz with all steps)
- Multiple data_dirs (e.g. single_loop, two_loops)
- Stress-conditioned model (σ13 FiLM)
- Normalization params and step_range from training run
"""
import os, sys, glob, json, argparse
import numpy as np, torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from tqdm import tqdm
try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

script_dir = os.path.dirname(os.path.abspath(__file__))
mlnye_python_path = os.path.abspath(os.path.join(script_dir, '../../../python'))
if mlnye_python_path not in sys.path:
    sys.path.insert(0, mlnye_python_path)
from models.cnn2d_convgru import CNN2D_ConvGRU
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cnn2d_gru import NyeAlpha11Alpha12Dataset2D

plotting_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                   "mathtext.fontset": "cm", "xtick.labelsize": 15, "ytick.labelsize": 15,
                   "axes.labelsize": 15, "legend.fontsize": 15}

def sci_formatter(x, p):
    if abs(x) < 1e-10:
        return '0'
    exp = int(np.floor(np.log10(abs(x))))
    mantissa = round(x / (10 ** exp), 2)
    return f'${mantissa:.2f} \\times 10^{{{exp}}}$' if exp != 0 else f'{mantissa:.2f}'


class ModelEvaluator:
    """
    Evaluator for the current pipeline: stacked NPZ data, optional stress conditioning.
    """
    def __init__(self, model_path, data_dirs, output_dir, n_points=32, seq_len=10,
                 device='cuda', sim_ids=None, z_slice=16, norm_params_path=None,
                 manifest_path=None, step_range=None):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.output_dir = output_dir
        self.n_points = n_points
        self.seq_len = seq_len
        self.z_slice = z_slice
        os.makedirs(output_dir, exist_ok=True)
        print(f"Using device: {self.device}")

        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]
        self.data_dirs = data_dirs
        sim_ids = sim_ids or []
        if isinstance(sim_ids, str):
            sim_ids = [sim_ids]
        self.sim_ids = sim_ids if sim_ids else None  # None = use all sims

        # Resolve norm_params_path
        if not norm_params_path or not os.path.exists(norm_params_path):
            model_dir = os.path.dirname(os.path.dirname(model_path))
            cand = os.path.join(model_dir, 'normalization_params.json')
            if os.path.exists(cand):
                norm_params_path = cand
                print(f"Auto-detected normalization params: {norm_params_path}")
        if not norm_params_path or not os.path.exists(norm_params_path):
            raise ValueError("normalization_params.json not found. Pass --norm_params_path or ensure it exists next to the model.")

        with open(norm_params_path, 'r') as f:
            norm_params = json.load(f)
        self.min_val = norm_params['min_val']
        self.max_val = norm_params['max_val']
        if step_range is not None:
            self.step_range = tuple(step_range)
        else:
            self.step_range = tuple(norm_params.get('step_range', [0, 80]))
        stress_mean = norm_params.get('stress_mean')
        stress_std = norm_params.get('stress_std')
        if stress_mean is not None and not isinstance(stress_mean, (int, float)):
            stress_mean = float(stress_mean[0]) if hasattr(stress_mean, '__getitem__') else float(stress_mean)
        if stress_std is not None and not isinstance(stress_std, (int, float)):
            stress_std = float(stress_std[0]) if hasattr(stress_std, '__getitem__') else float(stress_std)
        self.stress_mean = stress_mean
        self.stress_std = stress_std

        # Detect whether the saved model uses stress (from checkpoint keys)
        checkpoint = torch.load(model_path, map_location='cpu')
        state_dict = checkpoint if isinstance(checkpoint, dict) and 'model_state_dict' not in checkpoint else checkpoint.get('model_state_dict', checkpoint)
        self.use_stress = any(k.startswith('stress_conditioner.') for k in state_dict.keys())
        print(f"Model uses stress conditioning: {self.use_stress}")
        print(f"Using normalization: min={self.min_val:.6e}, max={self.max_val:.6e}")
        print(f"Step range: {self.step_range[0]}-{self.step_range[1]-1}")

        # Build evaluation dataset (new API: data_dirs, step_range, etc.)
        self.eval_dataset = NyeAlpha11Alpha12Dataset2D(
            data_dirs=self.data_dirs,
            seq_len=seq_len,
            normalize=True,
            n_points=n_points,
            step_range=self.step_range,
            z_slice=z_slice,
            min_val=self.min_val,
            max_val=self.max_val,
            manifest_path=manifest_path,
            use_stress=self.use_stress,
            stress_mean=self.stress_mean,
            stress_std=self.stress_std,
            include_sim_ids=self.sim_ids,
        )
        self.eval_loader = DataLoader(self.eval_dataset, batch_size=1, shuffle=False)
        self.model = self._load_model(model_path, state_dict)
        print(f"Evaluating on {len(self.eval_dataset)} sequences from {self.data_dirs}")

    def _load_model(self, model_path, state_dict=None):
        if state_dict is None:
            checkpoint = torch.load(model_path, map_location=self.device)
            state_dict = checkpoint if isinstance(checkpoint, dict) and 'model_state_dict' not in checkpoint else checkpoint.get('model_state_dict', checkpoint)
        model = CNN2D_ConvGRU(
            image_size=self.n_points,
            C_hid=64,
            use_skip=False,
            use_stress=self.use_stress,
            stress_dim=1,
        ).to(self.device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    def denormalize(self, x):
        rng = self.max_val - self.min_val + 1e-8
        return x * rng + self.min_val

    def _extract_step_number(self, path):
        try:
            return int(os.path.basename(path).split('step_')[1].split('.')[0])
        except Exception:
            return 0

    def _get_target_step(self, dataset, batch_idx):
        """Get the time step (integer) being predicted for this batch (new dataset: sim_idx, input_indices, target_idx)."""
        if batch_idx >= len(dataset.sequences):
            return None
        sim_idx, _input_indices, target_idx = dataset.sequences[batch_idx]
        steps = dataset.sim_info[sim_idx][3]
        return int(steps[target_idx])

    def plot_comparison(self, truth, pred, seq=0, save_path=None):
        plt.rcParams.update(plotting_params)
        truth_11, truth_12 = truth[0], truth[1]
        pred_11, pred_12 = pred[0], pred[1]
        if (np.allclose(truth_11, 0.0, atol=1e-10) and np.allclose(pred_11, 0.0, atol=1e-10) and
            np.allclose(truth_12, 0.0, atol=1e-10) and np.allclose(pred_12, 0.0, atol=1e-10)):
            print(f"    WARNING: All-zero field at step {seq}, skipping plot")
            return None
        fig, axes = plt.subplots(2, 2, figsize=(15, 12.5))
        vmin_11, vmax_11 = min(truth_11.min(), pred_11.min()), max(truth_11.max(), pred_11.max())
        for ax, data, title in zip([axes[0, 0], axes[0, 1]], [truth_11, pred_11], ['Ground Truth', 'Prediction']):
            ax.set_aspect('equal')
            contour = ax.contourf(data.T, cmap='seismic', levels=100, vmin=vmin_11, vmax=vmax_11)
            ax.set_title(rf"{title}: $\alpha_{{11}}$", fontsize=15)
            ax.set_xlabel("X", fontsize=15)
            ax.set_ylabel("Y", fontsize=15)
            plt.colorbar(contour, ax=ax, format=FuncFormatter(sci_formatter))
        vmin_12, vmax_12 = min(truth_12.min(), pred_12.min()), max(truth_12.max(), pred_12.max())
        for ax, data, title in zip([axes[1, 0], axes[1, 1]], [truth_12, pred_12], ['Ground Truth', 'Prediction']):
            ax.set_aspect('equal')
            contour = ax.contourf(data.T, cmap='seismic', levels=100, vmin=vmin_12, vmax=vmax_12)
            ax.set_title(rf"{title}: $\alpha_{{12}}$", fontsize=15)
            ax.set_xlabel("X", fontsize=15)
            ax.set_ylabel("Y", fontsize=15)
            plt.colorbar(contour, ax=ax, format=FuncFormatter(sci_formatter))
        plt.tight_layout()
        if save_path is None:
            save_path = os.path.join(self.output_dir, f'comparison_alpha11_alpha12_step_{seq:03d}.png')
        plt.savefig(save_path, dpi=300, transparent=False, bbox_inches='tight')
        plt.close()
        return save_path

    def create_video(self, image_paths, output_path, fps=2):
        if not HAS_IMAGEIO or not image_paths:
            return
        sorted_paths = sorted(image_paths, key=self._extract_step_number)
        print(f"Creating video from {len(sorted_paths)} images...")
        images = []
        target_size = None
        for img_path in tqdm(sorted_paths, desc="Loading images"):
            if os.path.exists(img_path):
                try:
                    img = imageio.imread(img_path)
                    if target_size is None:
                        target_size = (img.shape[1], img.shape[0])
                    if (img.shape[1], img.shape[0]) != target_size and HAS_PIL:
                        img = np.array(Image.fromarray(img).resize(target_size, Image.Resampling.LANCZOS))
                    images.append(img)
                except Exception as e:
                    print(f"Warning: Failed to load {img_path}: {e}")
        if images:
            try:
                imageio.mimwrite(output_path, images, fps=fps, codec='libx264', quality=8)
                print(f"Video saved to: {output_path} ({len(images)} frames)")
            except Exception as e:
                print(f"Warning: Failed to create video: {e}")

    def _evaluate_dataset(self, loader, dataset_name, n_samples=None, denormalize_output=False):
        n_evaluated = 0
        image_paths = []
        subdir = os.path.join(self.output_dir, dataset_name)
        os.makedirs(subdir, exist_ok=True)
        dataset = loader.dataset
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(loader, desc=f"Evaluating {dataset_name}")):
                if n_samples and n_evaluated >= n_samples:
                    break
                if self.use_stress:
                    input_seq, target, stress = batch
                    stress = stress.to(self.device)
                else:
                    input_seq, target = batch
                    stress = None
                input_seq = input_seq.to(self.device)
                target = target.to(self.device)
                pred, _ = self.model(input_seq, stress=stress)
                pred_np = pred.cpu().numpy()[0]
                target_np = target.cpu().numpy()[0]
                target_step = self._get_target_step(dataset, batch_idx)
                if n_evaluated < 3:
                    step_info = f" (step {target_step})" if target_step is not None else ""
                    print(f"  Sample {n_evaluated}{step_info}: α11 pred [{pred_np[0].min():.4f}, {pred_np[0].max():.4f}], α12 pred [{pred_np[1].min():.4f}, {pred_np[1].max():.4f}]")
                if denormalize_output:
                    pred_np = self.denormalize(pred_np)
                    target_np = self.denormalize(target_np)
                step_label = target_step if target_step is not None else n_evaluated
                save_path = os.path.join(subdir, f'comparison_alpha11_alpha12_step_{step_label:03d}.png')
                saved_path = self.plot_comparison(target_np, pred_np, seq=step_label, save_path=save_path)
                if saved_path:
                    image_paths.append(saved_path)
                n_evaluated += 1
        print(f"{dataset_name.capitalize()} evaluation complete: {n_evaluated} comparison plots -> {subdir}")
        return image_paths, n_evaluated

    def evaluate(self, n_samples=None, denormalize_output=False, create_video=True, fps=2):
        image_paths, n = self._evaluate_dataset(self.eval_loader, 'eval', n_samples, denormalize_output)
        print(f"\nEvaluation complete: {n} comparison plots.")
        if create_video and image_paths:
            self.create_video(image_paths, os.path.join(self.output_dir, 'comparison_video_eval.mp4'), fps=fps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate CNN2D-ConvGRU on Nye tensor data (stacked NPZ, optional stress)')
    parser.add_argument('--model_path', type=str, default='./machine_learning/results_cnn2d_gru/models/benchmark_model.pth',
                        help='Path to saved model .pth')
    parser.add_argument('--data_dirs', type=str, nargs='+',
                        default=['./gendata/single_loop', './gendata/two_loops'],
                        help='Data directories containing *_nye_tensor.npz files')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for plots/video (default: <model_dir>/evaluation)')
    parser.add_argument('--norm_params_path', type=str, default=None,
                        help='Path to normalization_params.json (default: same dir as model)')
    parser.add_argument('--manifest_path', type=str, default=None,
                        help='Path to manifest.jsonl for σ13 stress (default: auto-detect)')
    parser.add_argument('--step_start', type=int, default=None, help='Override step range start (default: from norm params)')
    parser.add_argument('--step_end', type=int, default=None, help='Override step range end (default: from norm params)')
    parser.add_argument('--n_points', type=int, default=32)
    parser.add_argument('--seq_len', type=int, default=10)
    parser.add_argument('--n_samples', type=int, default=None, help='Limit number of samples to evaluate')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--sim_ids', type=str, nargs='*', default=None,
                        help='Restrict to these sim IDs (e.g. sim_000 sim_001); default: all')
    parser.add_argument('--z_slice', type=int, default=16)
    parser.add_argument('--denormalize', action='store_true', help='Denormalize outputs to physical Nye range')
    parser.add_argument('--create_video', action='store_true', default=True)
    parser.add_argument('--no_video', action='store_true', help='Do not create video')
    parser.add_argument('--fps', type=int, default=2)
    args = parser.parse_args()

    loop_dir = os.path.dirname(script_dir)
    if not os.path.isabs(args.model_path):
        args.model_path = os.path.abspath(os.path.join(loop_dir, args.model_path))
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    # Model path is .../results_cnn2d_gru_YYYY-MM-DD/models/benchmark_model.pth
    model_dir = os.path.dirname(args.model_path)
    results_dir = os.path.dirname(model_dir)  # parent of 'models'
    if not os.path.isabs(args.model_path):
        model_dir = os.path.abspath(os.path.join(loop_dir, model_dir))
        results_dir = os.path.abspath(os.path.join(loop_dir, results_dir))
    data_dirs = [os.path.abspath(os.path.join(loop_dir, d)) for d in args.data_dirs]
    if args.norm_params_path and not os.path.isabs(args.norm_params_path):
        args.norm_params_path = os.path.abspath(os.path.join(loop_dir, args.norm_params_path))
    if not args.norm_params_path:
        args.norm_params_path = os.path.join(results_dir, 'normalization_params.json')
    if args.output_dir is None:
        args.output_dir = os.path.join(results_dir, 'evaluation')
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.abspath(os.path.join(loop_dir, args.output_dir))
    if args.manifest_path and not os.path.isabs(args.manifest_path):
        args.manifest_path = os.path.abspath(os.path.join(loop_dir, args.manifest_path))
    if not args.manifest_path or not os.path.exists(args.manifest_path):
        # Auto-detect: train_data/manifest.jsonl next to gendata
        default_manifest = os.path.abspath(os.path.join(loop_dir, 'train_data', 'manifest.jsonl'))
        if os.path.exists(default_manifest):
            args.manifest_path = default_manifest
            print(f"Using manifest: {args.manifest_path}")
    step_range = None
    if args.step_start is not None or args.step_end is not None:
        step_range = [args.step_start if args.step_start is not None else 0,
                      args.step_end if args.step_end is not None else 80]

    print(f"Model: {args.model_path}")
    print(f"Data dirs: {data_dirs}")
    print(f"Output: {args.output_dir}")
    evaluator = ModelEvaluator(
        args.model_path,
        data_dirs,
        args.output_dir,
        n_points=args.n_points,
        seq_len=args.seq_len,
        device=args.device,
        sim_ids=args.sim_ids,
        z_slice=args.z_slice,
        norm_params_path=args.norm_params_path,
        manifest_path=args.manifest_path,
        step_range=step_range,
    )
    evaluator.evaluate(
        args.n_samples,
        args.denormalize,
        create_video=args.create_video and not args.no_video,
        fps=args.fps,
    )

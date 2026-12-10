import os, sys, glob, argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

plotting_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                   "mathtext.fontset": "cm", "xtick.labelsize": 15, "ytick.labelsize": 15,
                   "axes.labelsize": 15, "legend.fontsize": 15}

class Alpha11L2NormPlotter:
    def __init__(self, data_folder, output_path=None, sim_ids=None, train_steps=(0, 60), test_steps=(60, 80)):
        self.data_folder = data_folder
        self.output_path = output_path
        self.sim_ids = sim_ids or ['sim_000']
        self.train_steps = train_steps
        self.test_steps = test_steps

    @staticmethod
    def get_sim_id(f):
        try: return os.path.basename(f).split('_nye_tensor_step_')[0]
        except: return None

    @staticmethod
    def get_step_number(f):
        try: return int(os.path.basename(f).split('step_')[1].split('.')[0])
        except: return -1

    def _load_npz_files(self):
        all_files = [f for f in glob.glob(os.path.join(self.data_folder, '*_nye_tensor_step_*.npz')) if self.get_step_number(f) >= 0]
        if self.sim_ids:
            all_files = [f for f in all_files if self.get_sim_id(f) in self.sim_ids]
        return sorted(all_files, key=self.get_step_number)

    def _compute_l2_norms(self, npz_files):
        l2_norms, steps = [], []
        for npz_file in tqdm(npz_files, desc="Processing NPZ files"):
            try:
                step = self.get_step_number(npz_file)
                data = np.load(npz_file)
                nye_tensor = data['nye_tensor']
                if nye_tensor.shape[-2:] != (3, 3):
                    tqdm.write(f"Warning: Unexpected shape {nye_tensor.shape} in {os.path.basename(npz_file)}, skipping")
                    continue
                alpha_11 = nye_tensor[:, :, :, 0, 0]
                l2_norm = np.sqrt(np.sum(alpha_11**2))
                l2_norms.append(l2_norm)
                steps.append(step)
            except Exception as e:
                tqdm.write(f"Warning: Failed to process {os.path.basename(npz_file)}: {e}")
                continue
        if not l2_norms:
            raise ValueError("No valid L2 norm data computed")
        return steps, l2_norms

    def plot(self):
        npz_files = self._load_npz_files()
        if not npz_files:
            raise ValueError(f"No valid nye_tensor NPZ files found in {self.data_folder}")
        tqdm.write(f"Found {len(npz_files)} NPZ files. Computing L2 norm of alpha_11...")
        steps, l2_norms = self._compute_l2_norms(npz_files)
        plt.rcParams.update(plotting_params)
        plt.figure(figsize=(7, 5))
        ax = plt.gca()
        ax.axvspan(self.train_steps[0], self.train_steps[1], alpha=0.3, color='blue', label='Training regime')
        ax.axvspan(self.test_steps[0], self.test_steps[1], alpha=0.3, color='red', label='Testing regime')
        plt.plot(steps, l2_norms, 'k-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('Step', fontsize=15)
        plt.ylabel(r'$||\alpha_{11}||_2$', fontsize=15)
        plt.title(r'L2 Norm Evolution of $\alpha_{11}$', fontsize=15)
        plt.legend(fontsize=15)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        output_path = self.output_path or os.path.join(self.data_folder, 'alpha11_l2norm_evolution.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        tqdm.write(f"L2 norm evolution plot saved to: {output_path}")
        plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot L2 norm of alpha_11 from NPZ files')
    parser.add_argument('--data_folder', type=str, default='gendata', help='Folder containing nye_tensor NPZ files')
    parser.add_argument('--output', type=str, default=None, help='Output path for plot (default: alpha11_l2norm_evolution.png in data_folder)')
    parser.add_argument('--sim_ids', type=str, nargs='+', default=['sim_000'], help='Simulation IDs to plot (e.g., sim_000 sim_001). Default: sim_000')
    parser.add_argument('--n_points', type=int, default=32, help='Grid resolution (not used, kept for compatibility)')
    parser.add_argument('--sigma', type=float, default=None, help='Gaussian smoothing parameter (not used, kept for compatibility)')
    parser.add_argument('--train_steps', type=int, nargs=2, default=[0, 60], help='Training regime step range (default: 0 60)')
    parser.add_argument('--test_steps', type=int, nargs=2, default=[60, 80], help='Testing regime step range (default: 60 80)')
    args = parser.parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    loop_dir = os.path.dirname(script_dir)
    if not os.path.isabs(args.data_folder):
        data_folder = os.path.abspath(os.path.join(loop_dir, args.data_folder))
    else:
        data_folder = args.data_folder
    if not os.path.exists(data_folder):
        raise ValueError(f"Data folder not found: {data_folder}")
    output_path = args.output
    if output_path and not os.path.isabs(output_path):
        output_path = os.path.abspath(os.path.join(loop_dir, output_path))
    plotter = Alpha11L2NormPlotter(data_folder, output_path, args.sim_ids, tuple(args.train_steps), tuple(args.test_steps))
    plotter.plot()
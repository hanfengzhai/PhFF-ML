import os, sys, numpy as np, torch, torch.nn as nn, glob
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
mlnye_python_path = os.path.abspath(os.path.join(script_dir, '../../../python'))
if mlnye_python_path not in sys.path:
    sys.path.insert(0, mlnye_python_path)
from mlnye.models.cnn_gru import CNN_GRU

def predict_next_step(model, input_seq):
    """Wrapper to predict only the next step (t+1) after input sequence"""
    batch_size, input_seq_len = input_seq.size(0), input_seq.size(1)
    encoded_sequence = []
    skip_features_list = []
    for t in range(input_seq_len):
        if model.use_skip:
            encoded, skip_feats = model.encoder(input_seq[:, t], return_intermediates=True)
            skip_features_list.append(skip_feats)
        else:
            encoded = model.encoder(input_seq[:, t])
        encoded_sequence.append(encoded)
    encoded_sequence = torch.stack(encoded_sequence, dim=1)
    _, hidden = model.gru(encoded_sequence)
    last_feature = encoded_sequence[:, -1:, :]
    gru_output_future, _ = model.gru(last_feature, hidden)
    feature_future = model.gru_to_feature(gru_output_future[:, 0])
    skip_features = skip_features_list[-1] if model.use_skip and skip_features_list else None
    decoded = model.decoder(feature_future, skip_features)
    return decoded

class NyeStressDataset3DSeq(Dataset):
    def __init__(self, data_dir, seq_len=10, normalize=True, applied_stress_dir=None, n_points=32, sim_ids=None, max_step=80):
        self.data_dir = data_dir
        self.normalize = normalize
        self.n_points = n_points
        self.seq_len = seq_len
        self.max_step = max_step
        npz_files = sorted(glob.glob(os.path.join(data_dir, '*_nye_tensor_step_*.npz')))
        if not npz_files:
            raise ValueError(f"No npz files found in {data_dir}")
        def get_sim_id(filepath):
            filename = os.path.basename(filepath)
            try:
                sim_id = filename.split('_nye_tensor_step_')[0]
                return sim_id
            except:
                return None
        def get_step_number(filepath):
            filename = os.path.basename(filepath)
            try:
                step_str = filename.split('step_')[1].split('.')[0]
                return int(step_str)
            except:
                return -1
        if sim_ids is not None:
            npz_files = [f for f in npz_files if get_sim_id(f) in sim_ids]
        self.sequences = []
        sim_groups = {}
        for f in npz_files:
            sim_id = get_sim_id(f)
            if sim_id not in sim_groups:
                sim_groups[sim_id] = []
            sim_groups[sim_id].append(f)
        for sim_id in sorted(sim_groups.keys()):
            sim_files = sorted(sim_groups[sim_id], key=get_step_number)
            for i in range(len(sim_files) - seq_len):
                current_step = get_step_number(sim_files[i])
                next_step = get_step_number(sim_files[i + seq_len])
                if current_step <= self.max_step and next_step <= self.max_step:
                    input_sequence = sim_files[i:i+seq_len]
                    target_file = sim_files[i+seq_len]
                    self.sequences.append((input_sequence, target_file))
        self.applied_stress_dir = applied_stress_dir
        print(f"Loaded {len(self.sequences)} sequences from {len(sim_groups)} simulation(s) (steps 0-{self.max_step})")
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, idx):
        input_sequence_files, target_file = self.sequences[idx]
        input_sequence = []
        for current_file in input_sequence_files:
            nye_current = np.load(current_file)['nye_tensor']
            if nye_current.shape != (self.n_points, self.n_points, self.n_points, 3, 3):
                raise ValueError(f"Unexpected Nye tensor shape: {nye_current.shape}")
            nye_current = nye_current.transpose(3, 4, 0, 1, 2).reshape(9, self.n_points, self.n_points, self.n_points)
            applied_stress = np.zeros((9, self.n_points, self.n_points, self.n_points), dtype=np.float32)
            if self.applied_stress_dir:
                stress_file = os.path.join(self.applied_stress_dir, os.path.basename(current_file).replace('nye_tensor', 'applied_stress'))
                if os.path.exists(stress_file):
                    applied_stress_data = np.load(stress_file)['applied_stress']
                    if applied_stress_data.shape == (3, 3):
                        applied_stress_data = np.tile(applied_stress_data, (self.n_points, self.n_points, self.n_points, 1, 1))
                    applied_stress = applied_stress_data.transpose(3, 4, 0, 1, 2).reshape(9, self.n_points, self.n_points, self.n_points)
            input_field = np.concatenate([applied_stress, nye_current], axis=0)
            input_sequence.append(input_field)
        input_sequence = np.array(input_sequence)  # Shape: (seq_len, 18, H, W, D)
        nye_next = np.load(target_file)['nye_tensor']
        nye_next = nye_next.transpose(3, 4, 0, 1, 2).reshape(9, self.n_points, self.n_points, self.n_points)
        input_sequence = torch.from_numpy(input_sequence).float()
        target = torch.from_numpy(nye_next).float()
        if self.normalize:
            input_sequence = input_sequence * 1e7
            target = target * 1e7
        return input_sequence, target

def plot_loss(train_losses, val_losses, save_path):
    plotting_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                       "mathtext.fontset": "cm", "xtick.labelsize": 15, "ytick.labelsize": 15,
                       "axes.labelsize": 15, "legend.fontsize": 15}
    plt.rcParams.update(plotting_params)
    plt.figure(figsize=(7, 5))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    if val_losses:
        plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=15)
    plt.ylabel('Loss (MSE)', fontsize=15)
    plt.title('Training Loss - Continuous Field', fontsize=15)
    plt.legend(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved loss plot to {save_path}")
    plt.close()

def plot_parity(targets, predictions, save_path):
    plotting_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                       "mathtext.fontset": "cm", "xtick.labelsize": 15, "ytick.labelsize": 15,
                       "axes.labelsize": 15, "legend.fontsize": 15}
    plt.rcParams.update(plotting_params)
    targets_flat = targets.flatten().numpy()
    predictions_flat = predictions.flatten().numpy()
    min_val, max_val = min(targets_flat.min(), predictions_flat.min()), max(targets_flat.max(), predictions_flat.max())
    plt.figure(figsize=(5, 5))
    plt.scatter(targets_flat, predictions_flat, color='darkblue', alpha=0.5, s=1, rasterized=True)
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ss_res, ss_tot = np.sum((targets_flat - predictions_flat) ** 2), np.sum((targets_flat - np.mean(targets_flat)) ** 2)
    r2, rmse = 1 - (ss_res / ss_tot), np.sqrt(np.mean((targets_flat - predictions_flat) ** 2))
    plt.xlabel('Actual Nye Tensor (Continuous)', fontsize=15)
    plt.ylabel('Predicted Nye Tensor (Continuous)', fontsize=15)
    plt.title(f'Parity Plot - Continuous (R² = {r2:.4f}, RMSE = {rmse:.4f})', fontsize=15)
    plt.legend(fontsize=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved parity plot to {save_path}, R² = {r2:.4f}, RMSE = {rmse:.4f}")
    plt.close()

def train_model(data_dir, output_dir, seq_len=10, n_points=32, n_epochs=100, batch_size=2, learning_rate=1e-3, device='cuda', applied_stress_dir=None, single_sim_id=None):
    os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
    print("Loading data...")
    if single_sim_id is not None:
        print(f"Using single simulation for overfitting: {single_sim_id}")
        train_sim_ids = [single_sim_id]
        val_sim_ids = [single_sim_id]
    else:
        all_npz_files = sorted(glob.glob(os.path.join(data_dir, '*_nye_tensor_step_*.npz')))
        def get_sim_id(filepath):
            filename = os.path.basename(filepath)
            try:
                sim_id = filename.split('_nye_tensor_step_')[0]
                return sim_id
            except:
                return None
        sim_ids = sorted(set([get_sim_id(f) for f in all_npz_files if get_sim_id(f) is not None]))
        excluded_sims = ['sim_004', 'sim_005', 'sim_006', 'sim_008', 'sim_009']
        sim_ids = [s for s in sim_ids if s not in excluded_sims]
        test_sim_ids = ['sim_007']
        train_sim_ids = [s for s in sim_ids if s not in test_sim_ids]
        val_sim_ids = test_sim_ids
        print(f"Training on {len(train_sim_ids)} simulations: {train_sim_ids}")
        print(f"Testing on {len(val_sim_ids)} simulations: {val_sim_ids}")
    train_dataset = NyeStressDataset3DSeq(data_dir, seq_len=seq_len, normalize=True, applied_stress_dir=applied_stress_dir, n_points=n_points, sim_ids=train_sim_ids, max_step=80)
    val_dataset = NyeStressDataset3DSeq(data_dir, seq_len=seq_len, normalize=True, applied_stress_dir=applied_stress_dir, n_points=n_points, sim_ids=val_sim_ids, max_step=80)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    model = CNN_GRU(spatial_size=n_points, in_channels=18, cnn_hidden=[16, 32, 64], feature_dim=128, gru_hidden_dim=256, gru_num_layers=2, dropout=0.2, use_skip=True).to(device)
    model.decoder.conv_final = nn.Conv3d(16, 9, 3, 1, 1).to(device)
    nn.init.kaiming_normal_(model.decoder.conv_final.weight, mode='fan_out', nonlinearity='relu')
    nn.init.constant_(model.decoder.conv_final.bias, 0)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    def masked_mse_loss(pred, target, atol=1e-10):
        B, C, H, W, D = pred.shape
        valid_mask = torch.zeros(D, dtype=torch.bool, device=pred.device)
        for z in range(D):
            target_slice = target[:, :, :, :, z]
            if not torch.allclose(target_slice, torch.zeros_like(target_slice), atol=atol):
                valid_mask[z] = True
        if not valid_mask.any():
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        pred_valid = pred[:, :, :, :, valid_mask]
        target_valid = target[:, :, :, :, valid_mask]
        return nn.functional.mse_loss(pred_valid, target_valid)
    train_losses, val_losses, best_val_loss = [], [], float('inf')
    print("\nStarting training...")
    for epoch in tqdm(range(n_epochs), desc="Training"):
        model.train()
        epoch_train_loss, n_train_batches = 0.0, 0
        for input_seq, target in train_loader:
            input_seq = input_seq.to(device)
            target = target.to(device)
            pred = predict_next_step(model, input_seq)
            loss = masked_mse_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_train_loss += loss.item()
            n_train_batches += 1
        avg_train_loss = epoch_train_loss / max(n_train_batches, 1)
        train_losses.append(avg_train_loss)
        model.eval()
        epoch_val_loss, n_val_batches = 0.0, 0
        with torch.no_grad():
            for input_seq, target in val_loader:
                input_seq = input_seq.to(device)
                target = target.to(device)
                pred = predict_next_step(model, input_seq)
                val_loss = masked_mse_loss(pred, target)
                epoch_val_loss += val_loss.item()
                n_val_batches += 1
        avg_val_loss = epoch_val_loss / max(n_val_batches, 1)
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(output_dir, 'models', 'best_model.pth'))
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{n_epochs}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.2e}")
    torch.save(model.state_dict(), os.path.join(output_dir, 'models', 'final_model.pth'))
    plot_loss(train_losses, val_losses, os.path.join(output_dir, 'loss_plot.png'))
    print("\nGenerating parity plot...")
    model.eval()
    all_targets, all_predictions = [], []
    with torch.no_grad():
        for input_seq, target in val_loader:
            input_seq = input_seq.to(device)
            pred = predict_next_step(model, input_seq)
            all_predictions.append(pred.cpu())
            all_targets.append(target.cpu())
    all_predictions, all_targets = torch.cat(all_predictions, dim=0), torch.cat(all_targets, dim=0)
    plot_parity(all_targets, all_predictions, os.path.join(output_dir, 'parity_plot.png'))
    print(f"\nTraining complete! Best validation loss: {best_val_loss:.6f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='../gendata')
    parser.add_argument('--output_dir', type=str, default='./results_cnn3d_gru')
    parser.add_argument('--seq_len', type=int, default=10, help='Number of previous steps to use as input')
    parser.add_argument('--n_points', type=int, default=32)
    parser.add_argument('--n_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--applied_stress_dir', type=str, default=None, help='Directory containing applied stress files (optional)')
    parser.add_argument('--single_sim_id', type=str, default='sim_000', help='Single simulation ID to use for overfitting (e.g., sim_000)')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    train_model(args.data_dir, args.output_dir, args.seq_len, args.n_points, args.n_epochs, args.batch_size, args.learning_rate, args.device, args.applied_stress_dir, args.single_sim_id)

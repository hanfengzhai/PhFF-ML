import xarray as xr, numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from tqdm import tqdm
import sys, os, argparse
sys.path.append('../src/')
from fem_visualize_utils.py import init_color_object
color = init_color_object()

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
parser.add_argument("-slice", "--slice_id", default=400, type=int, help="slice index")
args = parser.parse_args()

data_src_dir = 'data_sources/'
# os.mkdir(data_src_dir) if not os.path.exists(data_src_dir) else None

# data source: https://www.digitalrocksportal.org/projects/421#:~:text=Origin%20Data%20Bentheimer_Segmentation
ds = xr.open_dataset(f'{data_src_dir}/BHG1eff_tst_phase.nc')
phase = ds['phase']

slice_index = args.slice_id
phase_slice = phase.isel(phase_zdim=slice_index)

'''define colormap in a discrete manner'''
cmap = colors.ListedColormap(['black','dimgrey','gray','lightgray','white'])
bounds = np.arange(0.5, 6.5, 1)  # 5 values
norm = colors.BoundaryNorm(bounds, cmap.N)

'''plot the digital rock in discrete colormap'''
plt.figure(figsize=(5, 5))
plt.imshow(phase_slice, cmap=cmap, norm=norm, origin='lower')
cb = plt.colorbar(boundaries=bounds, ticks=np.arange(1, 6), fraction=0.05, shrink=0.8)
cb.set_label('Phase')
plt.title(rf"Digital Rock Slice @ $Z={slice_index}$" "\n"
          rf"(Full Rock: $\mathbb{{R}}^{{{phase.shape[0]}\times {phase.shape[1]}\times {phase.shape[2]}}}$)")
plt.xlabel(r"$X$", fontsize=12)
plt.ylabel(r"$Y$", fontsize=12)
plt.tight_layout()
plt.savefig(f'{data_src_dir}/digital_rock_discrete_{args.slice_id}.png', dpi=300, transparent=True)
plt.close()

'''plot the digital rock in grayscale continuous colormap'''
plt.figure(figsize=(5, 5))
plt.imshow(phase_slice, cmap='gray', origin='lower')
plt.colorbar(ticks=[1, 2, 3, 4, 5], label='Phase', fraction=0.05, shrink=0.8)
plt.title(rf"Digital Rock Slice @ $Z={slice_index}$" "\n"
          rf"(Full Rock: $\mathbb{{R}}^{{{phase.shape[0]}\times {phase.shape[1]}\times {phase.shape[2]}}}$)")
plt.xlabel(r"$X$", fontsize=12)
plt.ylabel(r"$Y$", fontsize=12)
plt.tight_layout()
plt.savefig(f'{data_src_dir}/digital_rock_ref_{args.slice_id}.png', dpi=300, transparent=True)
plt.close()

# Calculate the ratio of each phase value
phase_values, phase_counts = np.unique(phase_slice, return_counts=True)
phase_ratio = phase_counts / np.sum(phase_counts)

for value, ratio in tqdm(zip(phase_values, phase_ratio)):
    tqdm.write(f" -> {color.BLUE}Phase {int(value)}{color.RESET}: {ratio:.2%}")
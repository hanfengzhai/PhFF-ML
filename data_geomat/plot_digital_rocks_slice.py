'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code visualizes the digital rock in 2D slices, plot the mineral composition,
    and calculates the mineral ratios.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
import xarray as xr, numpy as np
import sys, os, argparse, pickle
sys.path.append('../src/')
from fem_visualize_utils import visualize_geomat
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
parser.add_argument("-slice", "--slice_id", default=400, type=int, help="slice index")
parser.add_argument("-dat_dir", "--data_src_dir", default='data_sources/', type=str, help='data source directory')
parser.add_argument("-idx_s", "--idx_start", default=0, type=int, help='index start')
parser.add_argument("-idx_e", "--idx_end", default=100, type=int, help='index end')
args = parser.parse_args()

# data source: https://www.digitalrocksportal.org/projects/421#:~:text=Origin%20Data%20Bentheimer_Segmentation
ds = xr.open_dataset(f'{args.data_src_dir}/BHG1eff_tst_phase.nc')
phase = ds['phase']  # full 3D digital rock field (shape: [Z, Y, X])
phase_slice = phase.isel(phase_zdim=args.slice_id)

viz = visualize_geomat(output_folder=args.data_src_dir)

# Plot 2D slice (discrete and continuous)
viz.plot_digital_rock_discrete_gray_scale(phase_slice=phase_slice, slice_index=args.slice_id, 
    Xdim=phase.shape[0], Ydim=phase.shape[1], Zdim=phase.shape[2])
viz.plot_digital_rock_continuous_gray_scale(phase_slice=phase_slice, slice_index=args.slice_id, 
    Xdim=phase.shape[0], Ydim=phase.shape[1], Zdim=phase.shape[2])

# Calculate mineral ratios for the selected slice
viz.calculate_mineral_ratios(phase_slice=phase_slice)

# Produce the 2D phase boundary from the slice 
phase_dict_2D = viz.mark_phase_visualize(phase_slice, slice_index=args.slice_id, dim=2)
phase_coords = viz.get_phase_boundary_coords(phase_slice, phase_val=1)
viz.scatter_phase_boundary(phase_slice, phase_val=1, slice_index=args.slice_id)

# save a 3D phase dictionary
phase_field_3D = phase.values  # full 3D array (shape: [Z, Y, X])
index_range = slice(args.idx_start, args.idx_end)
phase_dict_3D = viz.mark_phase_visualize_3D(phase_field=phase_field_3D[index_range, index_range, index_range],
                                            save_dict=True, plotting=True)

# plot the subcube 3D digital rock field.
viz.plot_digital_rock_3D(phase_field=phase_field_3D[index_range, index_range, index_range], downsample=1, key='subcube')
# plot the full 3D digital rock field.
# viz.plot_digital_rock_3D(phase_field=phase_field_3D, downsample=1, key='full')
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code visualizes the digital rock in 2D slices, plot the mineral composition,
    and calculates the mineral ratios.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
import xarray as xr, numpy as np
import sys, os, argparse
sys.path.append('../src/')
from fem_visualize_utils import visualize_geomat
from tqdm import tqdm
import pickle

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
parser.add_argument("-slice", "--slice_id", default=400, type=int, help="slice index")
parser.add_argument("-dat_dir", "--data_src_dir", default='data_sources/', type=str, help='data source directory')
args = parser.parse_args()

# data source: https://www.digitalrocksportal.org/projects/421#:~:text=Origin%20Data%20Bentheimer_Segmentation
ds = xr.open_dataset(f'{args.data_src_dir}/BHG1eff_tst_phase.nc')
phase = ds['phase']
phase_slice = phase.isel(phase_zdim=args.slice_id)

viz = visualize_geomat(output_folder=args.data_src_dir)

'''plot the digital rock in discrete colormap'''
viz.plot_digital_rock_discrete_gray_scale(phase_slice=phase_slice, slice_index=args.slice_id, \
    Xdim=phase.shape[0], Ydim=phase.shape[1], Zdim=phase.shape[2])

'''plot the digital rock in grayscale continuous colormap'''
viz.plot_digital_rock_continuous_gray_scale(phase_slice=phase_slice, slice_index=args.slice_id, \
    Xdim=phase.shape[0], Ydim=phase.shape[1], Zdim=phase.shape[2])

'''Calculate the ratio of each phase value'''
viz.calculate_mineral_ratios(phase_slice=phase_slice)

'''Mark the boundary of pore phase on the digital rock'''
phase_dict = viz.mark_phase_visualize(phase_slice, slice_index=args.slice_id)

'''Find and visualize the phase boundary'''
phase_coords = viz.get_phase_boundary_coords(phase_slice, phase_val=1)
phase_coords = viz.scatter_phase_boundary(phase_slice, phase_val=1, slice_index=args.slice_id)
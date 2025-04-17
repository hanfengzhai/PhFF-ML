'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code visualizes the digital rock in 2D slices, plot the mineral composition,
    and calculates the mineral ratios.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
import xarray as xr, numpy as np
import sys, os, argparse, pickle
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

sys.path.append('../src/')
from fem_visualize_utils import visualize_geomat, init_color_object
from tqdm import tqdm
colors = init_color_object()

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
parser.add_argument("-slice", "--slice_id", default=400, type=int, help="slice index")
parser.add_argument("-dat_dir", "--data_src_dir", default='data_sources/', type=str, help='data source directory')
parser.add_argument("-idx_s", "--idx_start", default=0, type=int, help='index start')
parser.add_argument("-idx_e", "--idx_end", default=100, type=int, help='index end')
args = parser.parse_args()

# | 0--------200<---------3D Rock---------->600---------800 |
# Only rank 0 does the file I/O and plotting.
if rank == 0:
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

    # Calculate mineral ratios for the selected slice.
    viz.calculate_mineral_ratios(phase_slice=phase_slice)

    # Produce the 2D phase boundary from the slice.
    phase_dict_2D = viz.mark_phase_visualize_2D(phase_slice, slice_index=args.slice_id)
    phase_coords = viz.get_phase_boundary_coords(phase_slice, phase_val=1)
    viz.scatter_phase_boundary(phase_slice, phase_val=1, slice_index=args.slice_id)

    # Save a 3D phase dictionary.
    phase_field_3D = phase.values  # full 3D array (shape: [Z, Y, X])
    index_range = slice(args.idx_start, args.idx_end)
    phase_dict_3D = viz.mark_phase_visualize_3D(
        phase_field=phase_field_3D[index_range, index_range, index_range],  # If you want to process a subcube, pass: phase_field_3D[index_range, index_range, index_range]
        args=args, save_dict=True, plotting=True)
    print(f'{colors.GREEN}3D phase dictionary saved as{colors.RESET} {args.data_src_dir}/phase_dict_3D.pkl')

    # Plot the subcube 3D digital rock field.
    viz.plot_digital_rock_3D(phase_field=phase_field_3D[index_range, index_range, index_range], downsample=1, key='subcube')
    print(f'{colors.GREEN}3D digital rock field saved as{colors.RESET} {args.data_src_dir}/digital_rock_3D_down1_subcube.png')

    # Plot the full 3D digital rock field.
    viz.plot_digital_rock_3D(phase_field=phase_field_3D, downsample=1, key='full')
    print(f'{colors.GREEN}3D digital rock field saved as{colors.RESET} {args.data_src_dir}/digital_rock_3D_down1_full.png')

comm.Barrier()
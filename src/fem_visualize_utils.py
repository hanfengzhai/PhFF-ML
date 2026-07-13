import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import matplotlib.colors as colors
from fenics import *
from tqdm import tqdm

from src.plot_style import plotting_params, FONT_SIZE

plt.rcParams.update(plotting_params)

def init_color_object():
    color = type('', (), {})() # initialize an empty object to contain colors in a terminal

    color.RESET = '\033[0m'
    color.BOLD = '\033[1m'
    color.DIM = '\033[2m'
    color.ITALIC = '\033[3m'
    color.UNDERLINE = '\033[4m'
    color.BLINK = '\033[5m'
    color.REVERSE = '\033[7m'
    color.HIDDEN = '\033[8m'
    
    color.BLUE   = "\033[94m"
    color.GREEN  = "\033[92m"
    color.YELLOW = "\033[93m"
    color.RESET  = "\033[0m"
    color.PURPLE = "\033[95m"
    color.RED    = "\033[91m"
    color.CYAN    = "\033[96m"
    color.ORANGE  = "\033[38;5;214m"  # Approximate for orange using ANSI 256 colors
    color.GRAY    = "\033[90m"
    color.WHITE   = "\033[97m"
    color.LIGHT_GREEN = "\033[92m"
    color.LIGHT_BLUE  = "\033[94m"
    color.DARK_BLUE   = "\033[34m"
    color.LIGHT_RED   = "\033[91m"
    color.MAGENTA = "\033[95m"
    color.LIGHT_YELLOW = "\033[93m"
    color.BROWN   = "\033[38;5;94m"   # Brown approximation using ANSI 256 colors
    color.LIGHT_GRAY  = "\033[37m"

    color.BG_BLACK = '\033[40m'
    color.BG_RED = '\033[41m'
    color.BG_GREEN = '\033[42m'
    color.BG_YELLOW = '\033[43m'
    color.BG_BLUE = '\033[44m'
    color.BG_MAGENTA = '\033[45m'
    color.BG_CYAN = '\033[46m'
    color.BG_WHITE = '\033[47m'
    color.BG_BRIGHT_BLACK = '\033[100m'
    color.BG_BRIGHT_RED = '\033[101m'
    color.BG_BRIGHT_GREEN = '\033[102m'
    color.BG_BRIGHT_YELLOW = '\033[103m'
    color.BG_BRIGHT_BLUE = '\033[104m'
    color.BG_BRIGHT_MAGENTA = '\033[105m'
    color.BG_BRIGHT_CYAN = '\033[106m'
    color.BG_BRIGHT_WHITE = '\033[107m'

    return color


class mesh_visualizer():
    def __init__(self, mesh=None, output_folder='.', dim=2):
        self.mesh = mesh
        self.output_folder = output_folder
        self.dim = dim

    def coords_to_cell_indices(self, coords, mesh, Lx=10, Ly=10, nx=75, ny=75, Lz=10, nz=75):
        cell_indices = []
        if self.dim == 2:
            for x, y in coords:
                # Normalize and compute indices along x and y
                x_normalized = x / Lx * nx
                y_normalized = y / Ly * ny
                x_idx = int(round(x_normalized))
                y_idx = int(round(y_normalized))
                # Map 2D indices to a single number
                cell_index = y_idx * nx + x_idx
                cell_indices.append(cell_index)
        elif self.dim == 3:
            for x, y, z in coords:
                # Normalize and compute indices for x, y, and z
                x_normalized = x / Lx * nx
                y_normalized = y / Ly * ny
                z_normalized = z / Lz * nz
                x_idx = int(round(x_normalized))
                y_idx = int(round(y_normalized))
                z_idx = int(round(z_normalized))
                # Compute a flat index (assuming row-major order with z varying slowest)
                cell_index = z_idx * (nx * ny) + y_idx * nx + x_idx
                cell_indices.append(cell_index)
        return cell_indices

    def markers_to_array(self, mesh, markers, nx, ny, Lx=10, Ly=10, Lz=10, nz=75):
        if self.dim == 2:
            # Initialize a 2D array (rows: y, columns: x)
            marker_array = np.zeros((ny + 1, nx + 1))
            for cell in cells(mesh):
                x, y = cell.midpoint().x(), cell.midpoint().y()
                x_idx = int(round(x / Lx * nx))
                y_idx = int(round(y / Ly * ny))
                marker_array[y_idx, x_idx] = markers[cell.index()]
            return marker_array
        elif self.dim == 3:
            # Initialize a 3D array (first index: z, then y, then x)
            marker_array = np.zeros((nz + 1, ny + 1, nx + 1))
            for cell in cells(mesh):
                x = cell.midpoint().x()
                y = cell.midpoint().y()
                z = cell.midpoint().z()
                x_idx = int(round(x / Lx * nx))
                y_idx = int(round(y / Ly * ny))
                z_idx = int(round(z / Lz * nz))
                marker_array[z_idx, y_idx, x_idx] = markers[cell.index()]
            return marker_array

    def visualize_marker(self, marker_array, slice_axis='x', slice_index=None):
        if self.dim == 2:
            # Show full 2D marker array
            plt.figure(figsize=(5, 5))
            plt.imshow(marker_array, cmap='gray', origin='lower', interpolation='nearest')
            plt.colorbar()
            plt.title('Mesh Markers')
            plt.xlabel('X')
            plt.ylabel('Y')
            figname = f'{self.output_folder}/marker'
            plt.savefig(figname, dpi=300, transparent=True)
            plt.close()
        elif self.dim == 3:
            if slice_axis == 'x':
                slice_index = marker_array.shape[0] // 2 if slice_index is None else slice_index
                central_slice = marker_array[:, :, slice_index]
            elif slice_axis == 'y':
                slice_index = marker_array.shape[1] // 2 if slice_index is None else slice_index
                central_slice = marker_array[:, slice_index, :]
            elif slice_axis == 'z':
                slice_index = marker_array.shape[2] // 2 if slice_index is None else slice_index
                central_slice = marker_array[slice_index, :, :]
            plt.figure(figsize=(5, 5))
            plt.imshow(central_slice, cmap='gray', origin='lower', interpolation='nearest')
            plt.colorbar()
            plt.title('Mesh Markers (Central Z Slice)')
            plt.xlabel('X')
            plt.ylabel('Y')
            figname = f'{self.output_folder}/marker_slice'
            plt.savefig(figname, dpi=300, transparent=True)
            plt.close()


class visualize_geomat():
    def __init__(self, mesh=None, field=None, cmap='jet', name='field', vmin=0, vmax=10, output_folder='.'):
        self.mesh = mesh
        self.field = field
        self.name = name
        self.vmin = vmin
        self.vmax = vmax
        self.output_folder = output_folder
        
        # Define colormap in a discrete manner:
        self.color_list = ['black', 'dimgrey', 'gray', 'lightgray', 'white']
        self.cmap = colors.ListedColormap(self.color_list)
        self.bounds = np.arange(0.5, 6.5, 1)  # 5 values
        self.norm = colors.BoundaryNorm(self.bounds, self.cmap.N)

    def plot_field(self):
        coordinates = self.mesh.coordinates()
        values = self.field.compute_vertex_values(self.mesh)
        x, y = coordinates[:, 1], coordinates[:, 0]
        triang = Triangulation(x, y, self.mesh.cells())
        plt.figure()
        levels = np.linspace(self.vmin, self.vmax, num=100)
        plt.tricontourf(triang, values, levels=levels, cmap=self.cmap, vmin=self.vmin, vmax=self.vmax)
        plt.colorbar(label=f'{self.name}')
        plt.triplot(triang, 'k-', lw=0.5)
        plt.xlabel(r"$X$", fontsize=FONT_SIZE)
        plt.ylabel(r"$Y$", fontsize=FONT_SIZE)
        plt.title(f'{self.name} field')
        plt.savefig(f'{self.output_folder}/{self.name}.png', dpi=300, transparent=True)
        plt.close()
        return values

    def plot_digital_rock_discrete_gray_scale(self, phase_slice=None, slice_index=400, 
                                               Xdim=800, Ydim=800, Zdim=800):
        plt.figure(figsize=(5, 5))
        plt.imshow(phase_slice, cmap=self.cmap, norm=self.norm, origin='lower')
        cb = plt.colorbar(boundaries=self.bounds, ticks=np.arange(1, 6), fraction=0.05, shrink=0.8)
        cb.set_label('Phase')
        plt.title(rf"Digital Rock Slice @ $Z={slice_index}$" "\n" 
                  rf"(Full Rock: $\mathbb{{R}}^{{{Xdim}\times {Ydim}\times {Zdim}}}$)")
        plt.xlabel(r"$X$", fontsize=FONT_SIZE)
        plt.ylabel(r"$Y$", fontsize=FONT_SIZE)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/digital_rock_discrete_{slice_index}.png', dpi=300, transparent=True)
        plt.close()

    def plot_digital_rock_continuous_gray_scale(self, phase_slice=None, slice_index=400, 
                                                  Xdim=800, Ydim=800, Zdim=800):
        plt.figure(figsize=(5, 5))
        plt.imshow(phase_slice, cmap='gray', origin='lower')
        plt.colorbar(ticks=[1, 2, 3, 4, 5], label='Phase', fraction=0.05, shrink=0.8)
        plt.title(rf"Digital Rock Slice @ $Z={slice_index}$" "\n" 
                  rf"(Full Rock: $\mathbb{{R}}^{{{Xdim}\times {Ydim}\times {Zdim}}}$)")
        plt.xlabel(r"$X$", fontsize=FONT_SIZE)
        plt.ylabel(r"$Y$", fontsize=FONT_SIZE)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/digital_rock_ref_{slice_index}.png', dpi=300, transparent=True)
        plt.close()

    def plot_digital_rock_3D(self, phase_field, downsample=4, key='full'):
        """
        Plot the full 3D digital rock field as a scatter plot.
        Parameters:
            phase_field: a 3D numpy array representing the digital rock (with shape (Z, Y, X))
            downsample: integer factor to reduce the number of points plotted.
        """
        # Get indices where phase value is nonzero (or you can choose a specific phase value)
        # Here we plot all voxel centers.
        Z, Y, X = phase_field.shape
        z, y, x = np.indices(phase_field.shape)
        
        # Optionally, downsample the data to speed up plotting.
        x = x[::downsample, ::downsample, ::downsample].flatten()
        y = y[::downsample, ::downsample, ::downsample].flatten()
        z = z[::downsample, ::downsample, ::downsample].flatten()
        values = phase_field[::downsample, ::downsample, ::downsample].flatten()
        
        # Create a 3D scatter plot
        fig = plt.figure(figsize=(5, 5))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(x, y, z, c=values, cmap='gray', marker='s', s=1)
        plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.1, label='Phase')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title("Digital Rock 3D Field")
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/digital_rock_3D_down{downsample}_{key}.png', dpi=300, transparent=True)
        plt.close()

    def calculate_mineral_ratios(self, phase_slice=None):
        phase_values, phase_counts = np.unique(phase_slice, return_counts=True)
        phase_ratio = phase_counts / np.sum(phase_counts)
        for value, ratio in zip(phase_values, phase_ratio):
            print(f" -> Phase {int(value)}: {ratio:.2%}")

    def mark_phase_visualize_2D(self, phase_slice, slice_index=400, save_dict=True):
        import pickle
        phase_dict = {}
        for phase_val, phase_color in enumerate(self.color_list, start=1):
            idx = np.where(phase_slice == phase_val)
            x_coords, y_coords = idx[1], idx[0]
            plt.figure(figsize=(3.5, 3.5))
            plt.scatter(x_coords, y_coords, c=phase_color, s=1, marker='o', label=rf'$\Phi = {phase_val}$')
            plt.xlabel(r"$X$", fontsize=FONT_SIZE)
            plt.ylabel(r"$Y$", fontsize=FONT_SIZE)
            plt.title(rf"Phase $\Phi = {phase_val}$ @ $Z={slice_index}$")
            plt.legend()
            plt.tight_layout()
            out_file = f"{self.output_folder}/mark_phase_{phase_val}_{slice_index}.png"
            plt.savefig(out_file, dpi=300, transparent=True)
            plt.close()
            phase_dict[phase_val] = (x_coords, y_coords)
        if save_dict:
            with open(f"{self.output_folder}/phase_dict_2D.pkl", 'wb') as f:
                pickle.dump(phase_dict, f)
        return phase_dict
    
    def mark_phase_visualize_3D(self, phase_field, args=None, save_dict=True, plotting=True):
        import pickle
        phase_dict = {}
        unique_phases = np.unique(phase_field)
        for phase_val in tqdm(unique_phases):
            idx = np.where(phase_field == phase_val)
            z_coords, y_coords, x_coords = idx[0], idx[1], idx[2]
            # Create a 3D scatter plot for visualization.
            if plotting:
                fig = plt.figure(figsize=(5, 5))
                ax = fig.add_subplot(111, projection='3d')
                sc = ax.scatter(x_coords, y_coords, z_coords, s=1, c='white', \
                    edgecolors='black', linewidths=0.2, alpha=0.5, marker='o', label=f'Phase {phase_val}')
                ax.set_xlabel('X')
                ax.set_ylabel('Y')
                ax.set_zlabel('Z')
                ax.set_title(f"Phase {phase_val} distribution")
                ax.legend()
                plt.tight_layout()
                out_file = f"{self.output_folder}/mark_phase_{int(phase_val)}_3D_sub.png"
                plt.savefig(out_file, dpi=300, transparent=True)
                plt.close(fig)
            phase_dict[phase_val] = (z_coords, y_coords, x_coords)
        if save_dict:
            with open(f"{self.output_folder}/phase_dict_3D_{args.idx_start}_{args.idx_end}.pkl", 'wb') as f:
                pickle.dump(phase_dict, f)
        return phase_dict

    def find_phase_boundaries(self, phase_slice, phase_val):
        from scipy.ndimage import binary_erosion
        mask = (phase_slice == phase_val)
        eroded = binary_erosion(mask)
        boundary_mask = mask & (~eroded)
        return boundary_mask

    def get_phase_boundary_coords(self, phase_slice, phase_val):
        boundary_mask = self.find_phase_boundaries(phase_slice, phase_val)
        coords = np.column_stack(np.where(boundary_mask))
        return coords

    def scatter_phase_boundary(self, phase_slice, phase_val=1, slice_index=400, incl_phase=True):
        coords = self.get_phase_boundary_coords(phase_slice, phase_val)
        if coords.size == 0:
            print(f"No boundary found for phase {phase_val}")
            return None
        plt.figure(figsize=(5, 5))
        if incl_phase:
            idx = np.where(phase_slice == phase_val)
            x_coords, y_coords = idx[1], idx[0]
            plt.scatter(x_coords, y_coords, c='darkblue', s=1, marker='o', label=rf'$\Phi = {phase_val}$', alpha=0.25)
        plt.scatter(coords[:, 1], coords[:, 0], c='red', s=1, marker='.', label=rf'Boundary $\Phi = {phase_val}$')
        plt.xlabel(r"$X$", fontsize=FONT_SIZE)
        plt.ylabel(r"$Y$", fontsize=FONT_SIZE)
        plt.title(rf"Boundary for $\Phi = {phase_val}$ @ $Z={slice_index}$")
        plt.legend()
        plt.tight_layout()
        out_file = f"{self.output_folder}/boundary_phase_{phase_val}_{slice_index}.png"
        plt.savefig(out_file, dpi=300, transparent=True)
        plt.close()
        return coords
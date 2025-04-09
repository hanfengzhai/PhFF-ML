import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import matplotlib.colors as colors
from fenics import *
from tqdm import tqdm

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
    def __init__(self, mesh=None, output_folder='.'):
        self.mesh = mesh
        self.output_folder = output_folder

    def coords_to_cell_indices(self, coords, mesh, Lx=10, Ly=10, nx=75, ny=75):
        cell_indices = []
        for x, y in coords:
            # Convert coordinates to normalized coordinates
            x_normalized = x / Lx * nx
            y_normalized = y / Ly * ny
            # Round to the nearest integer
            x_idx = int(round(x_normalized))
            y_idx = int(round(y_normalized))
            # Calculate the cell index
            cell_index = y_idx * (nx) + x_idx
            cell_indices.append(cell_index)
        return cell_indices

    def markers_to_array(self, mesh, markers, nx, ny, Lx=10, Ly=10):
        # Initialize an array of zeros
        marker_array = np.zeros((ny + 1, nx + 1))
        for cell in cells(mesh):
            x, y = cell.midpoint().x(), cell.midpoint().y()
            x_idx = int(round(x / Lx * nx))
            y_idx = int(round(y / Ly * ny))
            marker_array[y_idx, x_idx] = markers[cell.index()]
        return marker_array

    def visualize_marker(self, marker_array):
        plt.figure(figsize=(5,5))
        plt.imshow(marker_array, cmap='gray', origin='lower', interpolation='nearest')
        plt.colorbar()
        plt.title('Mesh Markers')
        plt.xlabel('X')
        plt.ylabel('Y')
        figname=f'{self.output_folder}/marker'
        plt.savefig(figname, dpi=300, transparent=True)
        plt.close()


class visualize_geomat():
    def __init__(self, mesh=None, field=None, cmap='jet', name='field', vmin=0, vmax=10, output_folder='.'):
        self.mesh = mesh
        self.field = field
        self.cmap = cmap
        self.name = name
        self.vmin = vmin
        self.vmax = vmax
        self.output_folder = output_folder
        
        '''define colormap in a discrete manner'''
        self.color_list = ['black', 'dimgrey', 'gray', 'lightgray', 'white']
        self.cmap = colors.ListedColormap(self.color_list)
        self.bounds = np.arange(0.5, 6.5, 1)  # 5 values
        self.norm = colors.BoundaryNorm(self.bounds, self.cmap.N)

    def plot_field(self):
        coordinates = self.mesh.coordinates()
        values = self.field.compute_vertex_values(self.mesh)
        print(values.shape)
        x, y = coordinates[:, 1], coordinates[:, 0]

        # triang = Triangulation(x, y)
        triang = Triangulation(x, y, self.mesh.cells())
        plt.figure()
        if self.vmin is not None and self.vmax is not None:
            levels = np.linspace(self.vmin, self.vmax, num=100)  # 100 levels between vmin and vmax
        else:
            levels = 100  # default number of levels

        plt.tricontourf(triang, values, levels=levels, cmap=self.cmap, vmin=self.vmin, vmax=self.vmax)
        plt.colorbar(label=f'{self.name}')
        plt.triplot(triang, 'k-', lw=0.5)
        plt.xlabel(r"$X$", fontsize=12); plt.ylabel(r"$Y$", fontsize=12)
        plt.title(f'{self.name} field')
        plt.savefig(f'{self.output_folder}/{self.name}.png', dpi=300, transparent=True); plt.close()
        return values

    def plot_digital_rock_discrete_gray_scale(self, phase_slice=None, slice_index=400, \
            Xdim=800, Ydim=800, Zdim=800):
        plt.figure(figsize=(5, 5))
        plt.imshow(phase_slice, cmap=self.cmap, norm=self.norm, origin='lower')
        cb = plt.colorbar(boundaries=self.bounds, ticks=np.arange(1, 6), fraction=0.05, shrink=0.8)
        cb.set_label('Phase')
        plt.title(rf"Digital Rock Slice @ $Z={slice_index}$" "\n"
                rf"(Full Rock: $\mathbb{{R}}^{{{Xdim}\times {Ydim}\times {Zdim}}}$)")
        plt.xlabel(r"$X$", fontsize=12); plt.ylabel(r"$Y$", fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/digital_rock_discrete_{slice_index}.png', dpi=300, transparent=True)
        plt.close()
    
    def plot_digital_rock_continuous_gray_scale(self, phase_slice=None, slice_index=400, \
            Xdim=800, Ydim=800, Zdim=800):
        plt.figure(figsize=(5, 5))
        plt.imshow(phase_slice, cmap='gray', origin='lower')
        plt.colorbar(ticks=[1, 2, 3, 4, 5], label='Phase', fraction=0.05, shrink=0.8)
        plt.title(rf"Digital Rock Slice @ $Z={slice_index}$" "\n"
                rf"(Full Rock: $\mathbb{{R}}^{{{Xdim}\times {Ydim}\times {Zdim}}}$)")
        plt.xlabel(r"$X$", fontsize=12); plt.ylabel(r"$Y$", fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{self.output_folder}/digital_rock_ref_{slice_index}.png', dpi=300, transparent=True)
        plt.close()
    
    def calculate_mineral_ratios(self, phase_slice=None):
        color = init_color_object()
        phase_values, phase_counts = np.unique(phase_slice, return_counts=True)
        phase_ratio = phase_counts / np.sum(phase_counts)

        for value, ratio in tqdm(zip(phase_values, phase_ratio)):
            tqdm.write(f" -> {color.BLUE}Phase {int(value)}{color.RESET}: {ratio:.2%}")
    
    def mark_phase_visualize(self, phase_slice, slice_index=400, save_dict=True):
        import pickle
        phase_dict = {}
        for phase_val, phase_color in tqdm(enumerate(self.color_list, start=1)):
            idx = np.where(phase_slice == phase_val) # Get the indices (row, col) where the phase_slice equals phase_val
            x_coords, y_coords = idx[1], idx[0] # For scatter, treat the second index as x and first as y.
            
            plt.figure(figsize=(3.5, 3.5))
            plt.scatter(x_coords, y_coords, c=phase_color, s=1, marker='o', label=rf'$\Phi = {phase_val}$')
            plt.xlabel(r"$X$", fontsize=12); plt.ylabel(r"$Y$", fontsize=12)
            plt.title(rf"Phase $\Phi = {phase_val}$ @ $Z={slice_index}$")
            plt.legend()
            plt.tight_layout()
            # Save the figure; filename includes the phase value and slice index.
            out_file = f"{self.output_folder}/mark_phase_{phase_val}_{slice_index}.png"
            plt.savefig(out_file, dpi=300, transparent=True)
            plt.close()
            
            phase_dict[phase_val] = (x_coords, y_coords)
        if save_dict:
            with open(f"{self.output_folder}/phase_dict.pkl", 'wb') as f:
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
            idx = np.where(phase_slice == phase_val); x_coords, y_coords = idx[1], idx[0]
            plt.scatter(x_coords, y_coords, c='darkblue', s=1, marker='o', label=rf'$\Phi = {phase_val}$', alpha=0.25)
        plt.scatter(coords[:, 1], coords[:, 0], c='red', s=1, marker='.', label=rf'Boundary $\Phi = {phase_val}$')
        plt.xlabel(r"$X$", fontsize=12); plt.ylabel(r"$Y$", fontsize=12)
        plt.title(rf"Boundary for $\Phi = {phase_val}$ @ $Z={slice_index}$")
        plt.legend()
        plt.tight_layout()
        out_file = f"{self.output_folder}/boundary_phase_{phase_val}_{slice_index}.png"
        plt.savefig(out_file, dpi=300, transparent=True)
        plt.close()
        return coords
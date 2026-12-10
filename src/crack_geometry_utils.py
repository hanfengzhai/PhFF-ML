from dolfin import *
import numpy as np
from tqdm import tqdm

class PhaseSubDomain2D(SubDomain):
    def __init__(self, mask, x_min, x_max, y_min, y_max):
        super().__init__()
        self.mask = mask
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.Nx = mask.shape[1]  # number of columns
        self.Ny = mask.shape[0]  # number of rows

    def inside(self, x, on_boundary):
        # Map the physical coordinate x = (x[0], x[1]) to an index in the mask.
        i = int(round((x[0] - self.x_min) / ((self.x_max - self.x_min) / (self.Nx - 1))))
        j = int(round((x[1] - self.y_min) / ((self.y_max - self.y_min) / (self.Ny - 1))))
        if i < 0 or i >= self.Nx or j < 0 or j >= self.Ny:
            return False
        return self.mask[j, i]


def create_phase_subdomain2D(phase_positions, 
                             x_min=-0.5, x_max=0.5, 
                             y_min=-0.5, y_max=0.5, 
                             Nx=800, Ny=800):
    # Create a binary mask of shape (Ny, Nx)
    mask = np.zeros((Ny, Nx), dtype=bool)
    # phase_positions is assumed to be a tuple: (rows, cols)
    rows, cols = phase_positions
    mask[rows, cols] = True
    return PhaseSubDomain2D(mask, x_min, x_max, y_min, y_max)


class PhaseSubDomain3D(SubDomain):
    def __init__(self, mask, x_min, x_max, y_min, y_max, z_min, z_max):
        super().__init__()
        self.mask = mask
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.z_min = z_min
        self.z_max = z_max
        # Expect mask shape to be (Nz, Ny, Nx)
        self.Nx = mask.shape[2]
        self.Ny = mask.shape[1]
        self.Nz = mask.shape[0]

    def inside(self, x, on_boundary):
        # Map x = (x[0], x[1], x[2]) to indices in the mask.
        i = int(round((x[0] - self.x_min) / ((self.x_max - self.x_min) / (self.Nx - 1))))
        j = int(round((x[1] - self.y_min) / ((self.y_max - self.y_min) / (self.Ny - 1))))
        k = int(round((x[2] - self.z_min) / ((self.z_max - self.z_min) / (self.Nz - 1))))
        if i < 0 or i >= self.Nx or j < 0 or j >= self.Ny or k < 0 or k >= self.Nz:
            return False
        return self.mask[k, j, i]


def create_phase_subdomain3D(phase_positions, 
                             x_min=-0.5, x_max=0.5, 
                             y_min=-0.5, y_max=0.5, 
                             z_min=-0.5, z_max=0.5, 
                             Nx=800, Ny=800, Nz=800):
    # Create a binary mask of shape (Nz, Ny, Nx)
    mask = np.zeros((Nz, Ny, Nx), dtype=bool)
    # phase_positions is assumed to be a tuple: (z_indices, y_indices, x_indices)
    z_inds, y_inds, x_inds = phase_positions
    mask[z_inds, y_inds, x_inds] = True
    return PhaseSubDomain3D(mask, x_min, x_max, y_min, y_max, z_min, z_max)


def generate_spherical_hole_marker_array(nx, ny, nz=None, hole_center=None, hole_radius=None, dimension=2):
    if dimension == 2:
        marker_array = np.ones((ny + 1, nx + 1), dtype=int)
        if hole_center is None:
            hole_center = (nx // 2, ny // 2)  # (x_center, y_center)
        if hole_radius is None:
            hole_radius = min(nx, ny) // 4

        for i in range(ny + 1):
            for j in range(nx + 1):
                # Here j corresponds to x and i to y
                if (j - hole_center[0])**2 + (i - hole_center[1])**2 <= hole_radius**2:
                    marker_array[i, j] = 0
        return marker_array
    elif dimension == 3:
        # For 3D, ensure nz is defined; if not, assume a cube
        if nz is None:
            nz = nx  # or you could choose nz = ny if desired
        marker_array = np.ones((nz + 1, ny + 1, nx + 1), dtype=int)
        if hole_center is None:
            hole_center = (nx // 2, ny // 2, nz // 2)  # (x, y, z)
        if hole_radius is None:
            hole_radius = min(nx, ny, nz) // 4

        for k in range(nz + 1):
            for i in range(ny + 1):
                for j in range(nx + 1):
                    # j corresponds to x, i to y, k to z; define a spherical hole
                    if (j - hole_center[0])**2 + (i - hole_center[1])**2 + (k - hole_center[2])**2 <= hole_radius**2:
                        marker_array[k, i, j] = 0
        return marker_array


def generate_random_holes_marker_array(nx, ny, nz=None, porosity=0.3, dimension=2,
                                        min_radius=None, max_radius=None, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    if dimension == 2:
        # Create a 2D marker array: index ordering [y, x]
        marker_array = np.ones((ny + 1, nx + 1), dtype=int)
        total_cells = (ny + 1) * (nx + 1)
        target_holes = porosity * total_cells
        
        if min_radius is None:
            min_radius = 1
        if max_radius is None:
            max_radius = max(2, min(nx, ny) // 10)
        
        # Create coordinate grid with shape (ny+1, nx+1)
        yy, xx = np.indices((ny + 1, nx + 1))
        iterations = 0
        max_iter = 1000  # safety factor to avoid an infinite loop
        
        while np.sum(marker_array == 0) < target_holes and iterations < max_iter:
            iterations += 1
            # Pick a random center (cx, cy) in grid coordinates (0 ... nx/ny)
            cx = np.random.randint(0, nx + 1)
            cy = np.random.randint(0, ny + 1)
            # Choose a random radius between min and max (inclusive)
            radius = np.random.randint(min_radius, max_radius + 1)
            # Create a mask for grid points within the circle defined by (cx, cy) and radius
            mask = (xx - cx)**2 + (yy - cy)**2 <= radius**2
            marker_array[mask] = 0  # punch out the hole
        return marker_array

    elif dimension == 3:
        # For 3D, ensure we have nz defined
        if nz is None:
            nz = nx  # assume a cube if nz is not provided
        
        # Create a 3D marker array with ordering [z, y, x]
        marker_array = np.ones((nz + 1, ny + 1, nx + 1), dtype=int)
        total_cells = (nz + 1) * (ny + 1) * (nx + 1)
        target_holes = porosity * total_cells
        
        if min_radius is None:
            min_radius = 1
        if max_radius is None:
            max_radius = max(2, min(nx, ny, nz) // 10)
        
        # Create coordinate grids for z, y, and x.
        # Note: the output ordering of np.indices matches the shape (nz+1, ny+1, nx+1)
        zz, yy, xx = np.indices((nz + 1, ny + 1, nx + 1))
        iterations = 0
        max_iter = 1000
        
        while np.sum(marker_array == 0) < target_holes and iterations < max_iter:
            iterations += 1
            # Pick a random center (cx, cy, cz) in grid coordinates:
            cx = np.random.randint(0, nx + 1)
            cy = np.random.randint(0, ny + 1)
            cz = np.random.randint(0, nz + 1)
            radius = np.random.randint(min_radius, max_radius + 1)
            # Create a mask for points within the sphere defined by center (cx, cy, cz) and radius
            mask = (xx - cx)**2 + (yy - cy)**2 + (zz - cz)**2 <= radius**2
            marker_array[mask] = 0  # punch out the spherical hole
        return marker_array
    else:
        raise ValueError("Dimension must be 2 or 3.")


def generate_channel_marker_array(nx, ny, channel_width=None, orientation="horizontal"):
    marker_array = np.ones((ny+1, nx+1), dtype=int)
    if channel_width is None:
        channel_width = min(nx, ny) // 4

    if orientation.lower() == "vertical":
        # Create a vertical channel in the middle along x
        x_center = nx // 2
        x_left = x_center - channel_width // 2
        x_right = x_center + channel_width // 2
        for i in range(ny+1):
            for j in range(nx+1):
                if x_left <= j <= x_right:
                    marker_array[i, j] = 0
    elif orientation.lower() == "horizontal":
        # Create a horizontal channel in the middle along y
        y_center = ny // 2
        y_bottom = y_center - channel_width // 2
        y_top = y_center + channel_width // 2
        for i in range(ny+1):
            for j in range(nx+1):
                if y_bottom <= i <= y_top:
                    marker_array[i, j] = 0
    else:
        raise ValueError("orientation must be either 'vertical' or 'horizontal'")
    
    return marker_array


def create_mesh_markers_2D(mesh, marker_array, nx, ny, Lx, Ly):
    # from dolfin import MeshFunction, cells
    markers = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)

    for cell in cells(mesh):
        x, y = cell.midpoint().x(), cell.midpoint().y() # Map the coordinate to an index along x and y
        x_idx = min(int(round(x / Lx * nx)), nx)
        y_idx = min(int(round(y / Ly * ny)), ny)
        markers[cell] = int(marker_array[y_idx, x_idx])
    return markers


def create_mesh_markers_3D(mesh, marker_array, nx, ny, nz, Lx, Ly, Lz):
    markers = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)
    
    for cell in cells(mesh):
        x, y, z = cell.midpoint().x(), cell.midpoint().y(), cell.midpoint().z()
        
        x_idx = int(np.floor(x / Lx * nx))
        y_idx = int(np.floor(y / Ly * ny))
        z_idx = int(np.floor(z / Lz * nz))
        
        x_idx = min(x_idx, nx)  # marker_array shape is (ny+1, nx+1) so valid x index is 0 ... nx.
        y_idx = min(y_idx, ny)
        z_idx = min(z_idx, nz)
        
        markers[cell] = int(marker_array[z_idx, y_idx, x_idx])
    return markers


# Alias used by examples/3_fracture_geomat_pore_2D.py
create_phase_subdomain = create_phase_subdomain2D
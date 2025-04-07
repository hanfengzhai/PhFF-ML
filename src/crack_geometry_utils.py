from dolfin import *
import numpy as np

class PhaseSubDomain(SubDomain):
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
        
        if i < 0 or i >= self.Nx or j < 0 or j >= self.Ny: # Check bounds
            return False
        return self.mask[j, i]


def create_phase_subdomain(phase_positions, x_min=-0.5, x_max=0.5, y_min=-0.5, y_max=0.5, Nx=800, Ny=800):
    # Create a binary mask of shape (Ny, Nx)
    mask = np.zeros((Ny, Nx), dtype=bool)
    rows, cols = phase_positions
    mask[rows, cols] = True
    return PhaseSubDomain(mask, x_min, x_max, y_min, y_max)


def generate_marker_array(nx, ny, hole_center=None, hole_radius=None):
    """
    Generate a 2D marker array where '1' indicates the matrix material
    and '0' indicates a hole (different phase).

    Parameters:
        nx, ny (int): Number of markers along the x and y directions.
        hole_center (tuple, optional): (x, y) coordinates for the hole's center.
            If not provided, defaults to the center of the array.
        hole_radius (int, optional): Radius of the circular hole.
            If not provided, defaults to min(nx, ny) / 4.

    Returns:
        np.ndarray: 2D array of markers with dimensions (ny+1, nx+1).
    """
    marker_array = np.ones((ny+1, nx+1), dtype=int)
    if hole_center is None:
        hole_center = (nx // 2, ny // 2)
    if hole_radius is None:
        hole_radius = min(nx, ny) // 4

    for i in range(ny+1):
        for j in range(nx+1):
            if (i - hole_center[1])**2 + (j - hole_center[0])**2 <= hole_radius**2:
                marker_array[i, j] = 0
    return marker_array


def create_mesh_markers(mesh, marker_array, nx, ny, Lx, Ly):
    """
    Create a FEniCS MeshFunction from a marker array.

    Parameters:
        mesh (Mesh): The FEniCS mesh.
        marker_array (np.ndarray): 2D marker array.
        nx, ny (int): Number of marker divisions in the x and y directions.
        Lx, Ly (float): Dimensions of the domain.

    Returns:
        MeshFunction: Marker function over the mesh cells.
    """
    markers = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)
    for cell in cells(mesh):
        x, y = cell.midpoint().x(), cell.midpoint().y()
        x_idx = min(int(round(x / Lx * nx)), nx)
        y_idx = min(int(round(y / Ly * ny)), ny)
        markers[cell] = int(marker_array[y_idx, x_idx])
    return markers
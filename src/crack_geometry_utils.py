from dolfin import SubDomain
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
#!/usr/bin/env python3
"""Generate random 2D geological fracture simulations for ML datasets.

This script runs multiple phase-field fracture simulations with randomly
perturbed porous phases and loading magnitudes.  Each simulation runs for
approximately 100 time steps and stores the final phase field as a PyTorch
``.pth`` file for later training.
"""
from __future__ import annotations

import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from dolfin import *  # type: ignore
from mshr import *    # type: ignore

# Ensure src modules are importable when executed from repository root
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "../src")
sys.path.append(SRC_DIR)

from frac_mech_utils import PhaseFieldFracture2D  # noqa: E402
from crack_geometry_utils import (
    create_phase_subdomain2D,
    generate_random_holes_marker_array,
)


def run_random_sim(sim_id: int, out_dir: str) -> None:
    """Run one simulation with random geometry and loading."""
    seed = sim_id
    random.seed(seed)
    porosity = random.uniform(0.05, 0.3)
    displacement_ratio = random.uniform(0.002, 0.008)

    args = SimpleNamespace(
        fracture_energy=0.5,
        length_scale=0.01,
        lambda_param=1.0e6,
        mu_param=1.0e6,
        tolerance=1e-3,
        time_step=1e-3,  # ~100 steps for total_time 0.1
        crack_width=1e-2,
        displacement_ratio=displacement_ratio,
        mesh_cells=40,
        precrack_length=0.3,
        precrack_center=[0.0, 0.0],
    )

    mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)
    V = FunctionSpace(mesh, "CG", 1)
    W = VectorFunctionSpace(mesh, "CG", 1)
    WW = FunctionSpace(mesh, "DG", 0)

    marker_array = generate_random_holes_marker_array(
        80, 80, porosity=porosity, seed=seed
    )
    phase_positions = np.where(marker_array == 0)
    Ny, Nx = marker_array.shape  # grid dimensions for phase subdomain
    precrack = [create_phase_subdomain2D(phase_positions, Nx=Nx, Ny=Ny)]

    os.makedirs(out_dir, exist_ok=True)
    sim = PhaseFieldFracture2D(V, W, WW, mesh, precrack, args, out_dir)
    sim.solve(total_time=args.time_step * 100)
    sim.extract_phase_field_val(sim.pnew)

    phase_tensor = torch.from_numpy(sim.phase_values.copy())
    torch.save(
        {
            "phase": phase_tensor,
            "displacement_ratio": displacement_ratio,
            "porosity": porosity,
        },
        os.path.join(out_dir, f"result_{sim_id:03d}.pth"),
    )


def main() -> None:
    set_log_level(LogLevel.ERROR)
    dataset_dir = os.path.join(CURRENT_DIR, "dataset_random")
    for sim_id in range(100):
        sim_dir = os.path.join(dataset_dir, f"sim_{sim_id:03d}")
        run_random_sim(sim_id, sim_dir)


if __name__ == "__main__":
    main()

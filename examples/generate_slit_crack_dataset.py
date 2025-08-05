#!/usr/bin/env python3
"""Generate multiple 2D slit crack simulations with varying load magnitudes.

The script reuses :class:`PhaseFieldFracture2D` to run five loading
scenarios.  Each scenario uses a different displacement ratio to
represent different loading magnitudes.  Results (phase field and
force-displacement data) are written to separate output folders which can
later be used for machine-learning datasets.

This script intentionally keeps the mesh and total simulation time
moderate so that runs finish in a reasonable amount of time.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

from dolfin import *  # type: ignore
from mshr import *    # type: ignore

# Make src modules visible when executed from repository root
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "../src")
sys.path.append(SRC_DIR)

from frac_mech_utils import PhaseFieldFracture2D  # noqa: E402


def run_scenario(displacement_ratio: float, output_dir: str) -> None:
    """Run a single fracture simulation with a given load ratio."""
    # Collect parameters in a simple namespace expected by PhaseFieldFracture2D
    args = SimpleNamespace(
        fracture_energy=0.5,
        length_scale=0.01,
        lambda_param=1.0e6,
        mu_param=1.0e6,
        tolerance=1e-3,
        time_step=5e-2,
        crack_width=1e-2,
        displacement_ratio=displacement_ratio,
        mesh_cells=40,  # coarser mesh for faster runs
        precrack_length=0.3,
        precrack_center=[0.0, 0.0],
    )

    mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)
    os.makedirs(output_dir, exist_ok=True)

    V = FunctionSpace(mesh, "CG", 1)
    W = VectorFunctionSpace(mesh, "CG", 1)
    WW = FunctionSpace(mesh, "DG", 0)

    def slit_crack(x):
        x_pos, y_pos = args.precrack_center
        return (
            abs(x[1] - y_pos) < args.crack_width
            and (-args.precrack_length / 2 <= x[0] - x_pos <= args.precrack_length / 2)
        )

    precrack = [slit_crack]
    sim = PhaseFieldFracture2D(V, W, WW, mesh, precrack, args, output_dir)
    sim.solve(total_time=0.1)
    sim.plot_force_disp(keyword="slit")
    sim.print_info()


def main() -> None:
    displacement_ratios = [0.002, 0.004, 0.006, 0.008, 0.010]
    for i, u_r in enumerate(displacement_ratios, start=1):
        out_dir = os.path.join(CURRENT_DIR, f"dataset_scenario_{i}")
        run_scenario(u_r, out_dir)


if __name__ == "__main__":
    set_log_level(LogLevel.ERROR)
    main()

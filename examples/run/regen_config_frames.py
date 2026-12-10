#!/usr/bin/env python3
"""Regenerate frame PNGs for one config (phase, displacement, sensor blur, propagation)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()

from fracture_gen import RandomCrackGenerator  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Regenerate evolution frame PNGs for one config.")
    p.add_argument("--config_dir", type=str, required=True)
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()

    config_dir = os.path.abspath(args.config_dir)
    print(f"Regenerating frames in {config_dir}")

    if os.path.isfile(os.path.join(config_dir, "phase_evolution.npz")):
        print("  -> frames/ (phase)")
        RandomCrackGenerator.generate_phase_video_from_npz(config_dir, dpi=args.dpi)

    if os.path.isfile(os.path.join(config_dir, "step_data.npz")):
        print("  -> frames_displacement/, frames_displacement_sensor33x33_32field/")
        RandomCrackGenerator.generate_step_field_frames_and_videos(
            config_dir, dpi=args.dpi, fps=10)

    prop_npz = os.path.join(config_dir, "phase_evolution_propagation.npz")
    if os.path.isfile(prop_npz):
        print("  -> frames_propagation/")
        RandomCrackGenerator.generate_propagation_frame_plots(
            config_dir, frames_dir="frames_propagation", dpi=args.dpi)

    step_npz = os.path.join(config_dir, "step_data.npz")
    if os.path.isfile(step_npz):
        print("  -> frames_ux/, frames_uy/")
        import subprocess
        script = os.path.join(os.path.dirname(__file__), "gen_disp_component_frames.py")
        subprocess.run(
            [sys.executable, script, "--config_dir", config_dir, "--dpi", str(args.dpi)],
            check=True,
        )

    print("Done.")


if __name__ == "__main__":
    main()

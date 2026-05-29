'''Spherical hole with slit precrack — phase-field fracture in 2D.'''
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()
from fracture_sim import FractureSimRunner


def hole_precracks(args):
    x_crack, y_crack = args.precrack_center
    x_hole, y_hole = args.hole_center

    def slit(x):
        return (abs(x[1] - y_crack) < args.crack_width and
                -args.precrack_length / 2 <= x[0] - x_crack <= args.precrack_length / 2)

    def hole(x):
        return ((x[0] - x_hole) ** 2 + (x[1] - y_hole) ** 2) < args.hole_radius ** 2

    return [slit, hole]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sphere hole + slit precrack 2D fracture")
    FractureSimRunner.add_common_args(parser, "ResultsDir_SphHole_precrack_2D")
    parser.add_argument("-hole_cent", "--hole_center", default=[0.0, 0.0], type=list, help="hole center")
    parser.add_argument("-radius", "--hole_radius", default=0.1, type=float, help="hole radius")
    args = parser.parse_args()
    FractureSimRunner(args, hole_precracks(args), "ResultsDir_SphHole_precrack_2D").run(
        total_time=0.18, keyword="hole")

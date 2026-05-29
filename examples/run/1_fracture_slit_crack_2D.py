'''Slit crack phase-field fracture simulation in 2D.'''
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()
from fracture_sim import FractureSimRunner


def slit_crack(args):
    x_pos, y_pos = args.precrack_center

    def precrack(x):
        return (abs(x[1] - y_pos) < args.crack_width and
                -args.precrack_length / 2 <= x[0] - x_pos <= args.precrack_length / 2)

    return [precrack]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Slit crack 2D phase-field fracture")
    FractureSimRunner.add_common_args(parser, "ResultsDir_slit_2D")
    args = parser.parse_args()
    FractureSimRunner(args, slit_crack(args), "ResultsDir_slit_2D").run(
        total_time=0.18, keyword="slit")

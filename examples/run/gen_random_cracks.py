"""CLI entry point for random-crack phase-field dataset generation."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()

from fracture_gen import RandomCrackGenerator, parse_args

if __name__ == "__main__":
    RandomCrackGenerator.run(parse_args())

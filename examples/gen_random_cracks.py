"""CLI entry point for random-crack phase-field dataset generation."""
import os
import sys

_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from fracture_gen import RandomCrackGenerator, parse_args

if __name__ == "__main__":
    RandomCrackGenerator.run(parse_args())

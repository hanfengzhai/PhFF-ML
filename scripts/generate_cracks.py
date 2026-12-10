"""CLI entry point for randomized multi-crack phase-field dataset generation."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.fem.generator import RandomCrackGenerator, parse_args

if __name__ == "__main__":
    RandomCrackGenerator.run(parse_args())

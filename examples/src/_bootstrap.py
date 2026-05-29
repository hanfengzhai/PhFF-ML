"""Insert examples/src, examples/, and repo root on sys.path (for run/ entry points)."""
import os
import sys

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_EXAMPLES_DIR = os.path.dirname(_SRC_DIR)
_REPO_ROOT = os.path.dirname(_EXAMPLES_DIR)


def ensure_paths():
    for path in (_SRC_DIR, _EXAMPLES_DIR, _REPO_ROOT):
        if path not in sys.path:
            sys.path.insert(0, path)


def repo_root():
    return _REPO_ROOT

"""Matplotlib style for fracture example plots."""
import os
import sys

import matplotlib.pyplot as plt

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.data_processing import plotting_params

plt.rcParams.update(plotting_params)

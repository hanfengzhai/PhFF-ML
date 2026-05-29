"""Optional runtime dependencies for fracture dataset generation."""
import os
import sys

_EXAMPLES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(_EXAMPLES_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from dolfin import *  # noqa: F401, F403
    from mshr import *  # noqa: F401, F403
    _HAS_DOLFIN = True
except ImportError:
    _HAS_DOLFIN = False

try:
    from src.frac_mech_utils import PhaseFieldFracture2D
except Exception:
    PhaseFieldFracture2D = None

try:
    import meshio
except ImportError:
    meshio = None

try:
    import imageio
except ImportError:
    imageio = None

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    from scipy.ndimage import zoom
except ImportError:
    zoom = None

try:
    from scipy.ndimage import gaussian_filter as _ndi_gaussian_filter
except ImportError:
    _ndi_gaussian_filter = None

if _HAS_DOLFIN:
    set_log_level(LogLevel.ERROR)  # noqa: F405

"""Neural fracture surrogates, matched-budget backbones, datasets, and training engine."""

from .cnn2d_convgru import CNN2D_ConvGRU, ConvGRUCell
from .dataset_phase_disp import PHASE_SHIFT, PhaseDispDataset
from .param_budget import match_param_budget, reference_budget
from .seq2one_factory import ALL_BACKBONES, SPATIAL_BACKBONES, TEMPORAL_BACKBONES, build_seq2one
from .train_convgru import PhaseDispTrainer, PhiConvGRUDispModel, build_train_parser

__all__ = [
    "ALL_BACKBONES",
    "CNN2D_ConvGRU",
    "ConvGRUCell",
    "PHASE_SHIFT",
    "PhaseDispDataset",
    "PhaseDispTrainer",
    "PhiConvGRUDispModel",
    "SPATIAL_BACKBONES",
    "TEMPORAL_BACKBONES",
    "build_seq2one",
    "build_train_parser",
    "match_param_budget",
    "reference_budget",
]

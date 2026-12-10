"""CLI entry point for training CNN2D-ConvGRU and regenerating parity caches."""

from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.train_convgru import PhaseDispTrainer, build_train_parser


if __name__ == "__main__":
    parser = build_train_parser()
    args = parser.parse_args()
    args.seq2one_kwargs = {}
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    trainer = PhaseDispTrainer(args)
    if args.plot_only:
        trainer.plot_only()
    else:
        trainer.fit()

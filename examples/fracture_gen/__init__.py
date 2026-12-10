"""Fracture dataset generation: random cracks, VTU export, and evolution videos."""
from .generator import RandomCrackGenerator, build_arg_parser, parse_args

__all__ = ["RandomCrackGenerator", "build_arg_parser", "parse_args"]

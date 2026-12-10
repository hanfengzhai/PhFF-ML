"""Variational AT2 phase-field finite-element solver and multi-crack dataset generator."""

from .generator import RandomCrackGenerator, build_arg_parser, parse_args

__all__ = ["RandomCrackGenerator", "build_arg_parser", "parse_args"]

"""Backward-compatible plotting imports. Prefer ``src.plot_style`` for new code."""
from src.plot_style import ensure_plot_style, plotting_params

__all__ = ["plotting_params", "ensure_plot_style"]

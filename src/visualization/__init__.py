"""Reusable publication-grade visualization package for PhFF-ML."""

from .domain_overview import load_slit_benchmark_arrays, render_domain_overview
from .results_comparison import load_results_comparison_data, render_results_comparison
from .sensitivity_summary import render_sensitivity_summary
from .style import FieldRowSpec, MilestoneMarker, OverviewSpec, apply_publication_style
from .training_diagnostics import (
    render_loss_history,
    render_optimizer_sweep,
    render_parity_overview,
    render_training_and_parity,
)
from .workflow_overview import WorkflowRenderSpec, load_workflow_frames, render_workflow_overview

__all__ = [
    "FieldRowSpec",
    "MilestoneMarker",
    "OverviewSpec",
    "WorkflowRenderSpec",
    "apply_publication_style",
    "load_results_comparison_data",
    "load_slit_benchmark_arrays",
    "load_workflow_frames",
    "render_domain_overview",
    "render_loss_history",
    "render_optimizer_sweep",
    "render_parity_overview",
    "render_results_comparison",
    "render_sensitivity_summary",
    "render_workflow_overview",
]

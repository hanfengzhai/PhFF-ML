"""Matplotlib style for fracture_gen plots (delegates to src.plot_style)."""
from src.plot_style import (
    CBAR_SHRINK,
    DISPLACEMENT_MAG_CBAR_LABEL,
    DISPLACEMENT_UX_CBAR_LABEL,
    DISPLACEMENT_UY_CBAR_LABEL,
    GRID_AXIS_LABEL_X,
    GRID_AXIS_LABEL_Y,
    GRID_CONTOUR_FIGSIZE,
    M_TO_MM,
    ensure_plot_style,
    grid_contour_extent,
    save_grid_contour_figure,
    style_grid_contour_axes,
)

ensure_plot_style()

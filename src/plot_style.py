"""Shared matplotlib style for examples, ML diagnostics, and evaluations."""
import matplotlib as mpl
import matplotlib.pyplot as plt

CBAR_SHRINK = 0.6  # 0.8 * 0.75
GRID_CONTOUR_FIGSIZE = (4.5, 4.5)  # 6 * 0.75
GRID_AXIS_LABEL_X = r"$\mathbb{N}_x$"
GRID_AXIS_LABEL_Y = r"$\mathbb{N}_y$"
M_TO_MM = 1.0e3
DISPLACEMENT_MAG_CBAR_LABEL = r"$|u|$ [mm]"
DISPLACEMENT_UX_CBAR_LABEL = r"$u_x$ [mm]"
DISPLACEMENT_UY_CBAR_LABEL = r"$u_y$ [mm]"

plotting_params = {
    "font.family": "serif",
    "font.serif": ["Libertinus Serif"],
    "mathtext.fontset": "cm",
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "axes.labelsize": 15,
    "legend.fontsize": 15,
}


def ensure_plot_style():
    mpl.rcParams.update(plotting_params)
    plt.rcParams.update(plotting_params)


def grid_contour_extent(shape):
    """Matplotlib imshow extent (left, right, bottom, top) for an (H, W) grid."""
    h, w = int(shape[0]), int(shape[1])
    return (0.0, float(w), 0.0, float(h))


def style_grid_contour_axes(ax, shape):
    """Axis labels and ticks at 0 and grid size (e.g. 0 and 256)."""
    _, w, _, h = grid_contour_extent(shape)
    ax.set_xlabel(GRID_AXIS_LABEL_X, fontsize=15)
    ax.set_ylabel(GRID_AXIS_LABEL_Y, fontsize=15)
    ax.set_xticks([0.0, w])
    ax.set_yticks([0.0, h])
    ax.set_xlim(0.0, w)
    ax.set_ylim(0.0, h)


def save_grid_contour_figure(fig, path, dpi=200, transparent=True):
    """Save evolution-frame PNG with optional transparent background."""
    fig.patch.set_alpha(0.0 if transparent else 1.0)
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        transparent=transparent,
        facecolor="none" if transparent else "white",
        edgecolor="none",
    )
    plt.close(fig)


ensure_plot_style()

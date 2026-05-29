"""Shared matplotlib style for examples, ML diagnostics, and evaluations."""
import matplotlib as mpl
import matplotlib.pyplot as plt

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


ensure_plot_style()

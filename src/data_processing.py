import matplotlib.pyplot as plt

global plotting_params
plotting_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                   "mathtext.fontset": "stix", # custom
                   "xtick.labelsize": 15, "ytick.labelsize": 15,
                   "axes.labelsize": 15, "legend.fontsize": 12}
plt.rcParams.update(plotting_params)
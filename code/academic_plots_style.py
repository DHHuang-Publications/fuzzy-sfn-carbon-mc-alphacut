"""
academic_plots_style.py: matplotlib style for the figures
======================================
Usage:
    import academic_plots_style
    academic_plots_style.apply()

    # then plot with matplotlib as usual
"""

import matplotlib as mpl

_STYLE = {
    # fonts
    "font.family":      "serif",
    "font.serif":       ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":  "stix",
    "font.size":         13,

    # figure
    "figure.figsize":   (10, 6), 
    "figure.dpi":        150,
    "figure.facecolor":  "white",
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.15,

    # axes
    "axes.facecolor":    "white",
    "axes.edgecolor":    "#333333",
    "axes.linewidth":    0.8,
    "axes.grid":         True,
    "axes.titlesize":    15,
    "axes.titlepad":     12,
    "axes.labelsize":    13,
    "axes.labelpad":     6,

    # grid
    "grid.color":        "#d0d0d0",
    "grid.linewidth":    0.5,
    "grid.linestyle":    "-",
    "grid.alpha":        0.7,

    # ticks (inward, on all four sides)
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.size":  5,
    "ytick.major.size":  5,
    "xtick.minor.size":  3,
    "ytick.minor.size":  3,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "xtick.top":         True,
    "ytick.right":       True,

    # legend
    "legend.fontsize":   11,
    "legend.frameon":    True,
    "legend.framealpha":  0.85,
    "legend.edgecolor":  "#aaaaaa",
    "legend.fancybox":   False,

    # lines
    "lines.linewidth":   1.8,
}


def apply():
    """Apply the style; call once."""
    mpl.rcParams.update(_STYLE)

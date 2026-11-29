"""Shared plot style: one fixed colour per meaning, thin lines, quiet grid, text in grey/black."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Fixed categorical order (always the same colour for the same thing across all figures)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2 = "#191919", "#666666"           # primary and secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SHADE = "#efefef"                           # neutral background bands (regimes, periods)

# Meaning -> colour, used by every script
C_BRENT, C_WTI = BLUE, ORANGE
C_SPREAD = INK
C_FUT, C_SPOT = BLUE, ORANGE                # futures (tradable) vs spot (paper)
C_LONG, C_SHORT = AQUA, VIOLET              # long spread vs short spread
C_MODEL = AQUA                              # OU model output (fan chart, Monte Carlo)

# Single-hue sequential scale (light -> dark blue) for heatmaps
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.2,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]),
    })


def save(fig, name: str) -> None:
    out = Path(__file__).resolve().parents[2] / "figures" / name
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.relative_to(out.parents[1]))

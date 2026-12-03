from __future__ import annotations

from pathlib import Path
import sys
import os

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools import submission_figure_export


HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#83A7BE"
TEAL = "#A5CDD0"
CORAL = "#E0A39C"
GOLD = "#EDD596"
PALE = "#F5F8F8"
PALE_BLUE = "#EEF4F6"
PALE_TEAL = "#F0F6F5"
INK = "#243E4B"
MUTED = "#607985"
LINE = "#425D68"
if not (submission_figure_export.SCRIPTS / "audit_panel_alignment.py").is_file():
    submission_figure_export.SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def block(ax, xy, width, height, label, color, fontsize=10.5, weight="normal"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=color,
        edgecolor=LINE,
        linewidth=1.05,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        label,
        ha="center",
        va="center",
        color=INK,
        fontsize=fontsize,
        fontweight=weight,
        linespacing=1.2,
        zorder=3,
    )
    return patch


def arrow(ax, start, end, label=None, color=LINE, dashed=False, label_offset=(0, 0.025), lw=1.15):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=lw,
        color=color,
        linestyle=(0, (4, 3)) if dashed else "solid",
        shrinkA=1,
        shrinkB=1,
        zorder=1,
    )
    ax.add_patch(patch)
    if label:
        ax.text(
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
            label,
            ha="center",
            va="bottom",
            color=MUTED,
            fontsize=9.2,
            zorder=4,
        )


def panel(ax, xy, width, height, title, label):
    x, y = xy
    ax.add_patch(FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=PALE,
        edgecolor="#A8BCC2",
        linewidth=1.0,
        zorder=0,
    ))
    ax.text(
        x + 0.014,
        y + height - 0.028,
        f"({label})  {title}",
        ha="left",
        va="center",
        color=INK,
        fontsize=12.0,
        fontweight="bold",
        zorder=3,
    )


fig, ax = plt.subplots(figsize=(15.8, 7.3), constrained_layout=False)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
fig.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.035)

# Panel (a) gives the complete signal path and the two intermediate outputs.
panel(ax, (0.015, 0.715), 0.97, 0.255, "Overall processing", "a")
block(ax, (0.035, 0.79), 0.09, 0.105, "Input waveform\n$Y$", "#FFFFFF", 9.6)
block(ax, (0.16, 0.78), 0.205, 0.125, "Stage 1\nRegularized variable projection", BLUE, 11.0, "bold")
block(ax, (0.405, 0.83), 0.115, 0.07, "Preliminary\nrestoration $\\hat U_1$", TEAL, 9.5)
block(ax, (0.405, 0.745), 0.115, 0.07, "Removed component\n$\\hat J_1$", TEAL, 9.5)
block(ax, (0.57, 0.78), 0.18, 0.125, "Stage 2\nComplex residual refiner", BLUE, 11.0, "bold")
block(ax, (0.79, 0.78), 0.115, 0.125, "Residual gate\n$\\alpha\\in(0,1)$", GOLD, 10.0)
block(ax, (0.925, 0.78), 0.055, 0.125, "Restored\n$\\hat U$", CORAL, 9.5)
arrow(ax, (0.125, 0.842), (0.16, 0.842))
arrow(ax, (0.365, 0.852), (0.405, 0.865))
arrow(ax, (0.365, 0.82), (0.405, 0.78))
arrow(ax, (0.52, 0.865), (0.57, 0.855))
arrow(ax, (0.52, 0.78), (0.57, 0.82), dashed=True, color="#4C9295")
arrow(ax, (0.75, 0.842), (0.79, 0.842), label="$\\tilde\\delta$")
arrow(ax, (0.905, 0.842), (0.925, 0.842))

# Panel (b) expands the structured estimator.
panel(ax, (0.025, 0.115), 0.59, 0.55, "Structured estimation", "b")
block(ax, (0.055, 0.425), 0.12, 0.12, "RMS scale $r$\nand invariant\nfeatures", TEAL, 9.5)
block(ax, (0.205, 0.425), 0.12, 0.12, "Matched-filter\npeaks\n$K=16$", BLUE, 9.5)
block(ax, (0.355, 0.425), 0.12, 0.12, "Delay and\nwindow heads\n$\\{\\tau_k,m_k\\}$", CORAL, 9.2)
block(ax, (0.505, 0.425), 0.085, 0.12, "Windowed\nLFM atoms\n$B$", TEAL, 9.2)
arrow(ax, (0.175, 0.485), (0.205, 0.485))
arrow(ax, (0.325, 0.485), (0.355, 0.485))
arrow(ax, (0.475, 0.485), (0.505, 0.485))

block(ax, (0.21, 0.245), 0.245, 0.115, "Evidence-gated ridge solve\n$\\hat c=(B^HB+\\Lambda)^{-1}B^Hx$", GOLD, 9.5)
block(ax, (0.465, 0.245), 0.125, 0.115, "$\\hat J_1=rB\\hat c$\n$\\hat U_1=Y-\\hat J_1$", CORAL, 9.4)
arrow(ax, (0.545, 0.425), (0.455, 0.33), label="$B$", label_offset=(0.0, 0.015))
arrow(ax, (0.115, 0.425), (0.245, 0.36), label="$x$", label_offset=(-0.028, -0.02))
arrow(ax, (0.455, 0.302), (0.465, 0.302))
ax.text(
    0.315,
    0.175,
    "Weak matched evidence increases regularization and shrinks the atom coefficient.",
    ha="center",
    va="center",
    color=MUTED,
    fontsize=8.8,
)

# Panel (c) separates the complex proposal from its pulse-level gate.
panel(ax, (0.635, 0.115), 0.34, 0.55, "Complex residual refinement", "c")
block(ax, (0.655, 0.44), 0.085, 0.10, "$\\hat U_1/r$\n$\\hat J_1/r$", TEAL, 9.3)
block(ax, (0.755, 0.405), 0.12, 0.17, "Complex U-Net\nrefiner\n\n$\\tilde\\delta$", BLUE, 10.0, "bold")
block(ax, (0.755, 0.23), 0.12, 0.09, "Invariant statistics", TEAL, 8.9)
block(ax, (0.895, 0.23), 0.065, 0.09, "Pulse gate\n$\\alpha$", GOLD, 8.7)
ax.add_patch(Circle((0.92, 0.49), 0.025, facecolor=GOLD, edgecolor=LINE, linewidth=1.05, zorder=2))
ax.text(0.92, 0.49, "$\\times$", ha="center", va="center", color=INK, fontsize=11.0, zorder=3)
arrow(ax, (0.74, 0.49), (0.755, 0.49))
arrow(ax, (0.875, 0.49), (0.895, 0.49))
arrow(ax, (0.815, 0.405), (0.815, 0.32), label="features", label_offset=(0.035, 0.0))
arrow(ax, (0.875, 0.275), (0.895, 0.275))
arrow(ax, (0.927, 0.32), (0.92, 0.465), label="$\\alpha$", label_offset=(0.022, 0.0))
arrow(ax, (0.945, 0.49), (0.965, 0.49))

submission_figure_export.export(fig, OUT / "Fig2")
plt.close(fig)

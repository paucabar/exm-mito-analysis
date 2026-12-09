"""
Mito-density profile vs RELATIVE depth-to-membrane (0 = at the membrane, 1 =
each cell's own deepest/geometric-center point) -- normalizing away
cell-to-cell/condition-to-condition differences in absolute cell thickness,
which the raw distance-to-membrane comparison couldn't correct for.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COMPARISON_DIR = Path(__file__).parent / "outputs_final" / "comparison" / "spatial"
COND_ORDER = ["Control", "BMP4", "BD"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}

df = pd.read_csv(COMPARISON_DIR / "radial_by_relative_membrane_depth_all_cells.tsv", sep="\t")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for cond in COND_ORDER:
    sub = df[df["condition"] == cond]

    g = sub.groupby("relative_depth")["mito_fraction"]
    axes[0].fill_between(g.mean().index, g.min().values * 100, g.max().values * 100,
                          color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    axes[0].plot(g.mean().index, g.mean().values * 100, color=COND_COLOR[cond],
                 linewidth=3, label=cond, marker="o", markersize=6)

    cell_means = sub.groupby("label")["mito_fraction"].transform("mean")
    sub = sub.assign(normalized=sub["mito_fraction"] / cell_means)
    g2 = sub.groupby("relative_depth")["normalized"]
    axes[1].fill_between(g2.mean().index, g2.min().values, g2.max().values,
                          color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    axes[1].plot(g2.mean().index, g2.mean().values, color=COND_COLOR[cond],
                 linewidth=3, label=cond, marker="o", markersize=6)

axes[0].set_xlabel("Relative depth (0 = membrane, 1 = cell's own deepest point)", fontsize=10.5)
axes[0].set_ylabel("Mito fraction of cytoplasm (%)", fontsize=11)
axes[0].set_title("Absolute mito fraction", fontsize=12, fontweight="bold")
axes[0].legend(fontsize=10, frameon=False)
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].set_xlabel("Relative depth (0 = membrane, 1 = cell's own deepest point)", fontsize=10.5)
axes[1].set_ylabel("Mito fraction / cell's own mean", fontsize=11)
axes[1].set_title("Shape only (normalized per cell)", fontsize=12, fontweight="bold")
axes[1].axhline(1.0, color="gray", linewidth=1, linestyle=":")
axes[1].legend(fontsize=10, frameon=False)
axes[1].spines[["top", "right"]].set_visible(False)

fig.suptitle("Mito density vs RELATIVE depth into the cell (corrects for cells of different thickness)",
             fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "relative_depth_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: relative_depth_comparison.png")

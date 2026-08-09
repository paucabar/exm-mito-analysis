"""
Plot mito_fraction vs distance-to-membrane, alongside the existing
distance-to-nucleus profile, per condition -- checks whether the near-nucleus
mito-depletion pattern is really about nuclear proximity, or is better
explained by depth-in-cell (far from membrane) alone.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COMPARISON_DIR = Path(__file__).parent / "outputs_final" / "comparison" / "spatial"
COND_ORDER = ["Control", "BMP4", "BD"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}

nucleus_df = pd.read_csv(COMPARISON_DIR / "radial_by_nucleus_distance_all_cells.tsv", sep="\t")
membrane_df = pd.read_csv(COMPARISON_DIR / "radial_by_membrane_distance_all_cells.tsv", sep="\t")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for cond in COND_ORDER:
    sub = nucleus_df[(nucleus_df["condition"] == cond) & (nucleus_df["distance_bin_um"] <= 3.0)]
    g = sub.groupby("distance_bin_um")["mito_fraction"]
    axes[0].fill_between(g.mean().index, g.min().values * 100, g.max().values * 100,
                          color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    axes[0].plot(g.mean().index, g.mean().values * 100, color=COND_COLOR[cond],
                 linewidth=3, label=cond, marker="o", markersize=6)

    sub2 = membrane_df[membrane_df["condition"] == cond]
    g2 = sub2.groupby("distance_bin_um")["mito_fraction"]
    axes[1].fill_between(g2.mean().index, g2.min().values * 100, g2.max().values * 100,
                          color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    axes[1].plot(g2.mean().index, g2.mean().values * 100, color=COND_COLOR[cond],
                 linewidth=3, label=cond, marker="o", markersize=6)

axes[0].set_xlabel("Distance FROM nucleus (µm)", fontsize=11)
axes[0].set_ylabel("Mito fraction of cytoplasm (%)", fontsize=11)
axes[0].set_title("vs distance-to-nucleus (0-3µm)", fontsize=12, fontweight="bold")
axes[0].legend(fontsize=10, frameon=False)
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].set_xlabel("Distance FROM membrane (µm)", fontsize=11)
axes[1].set_ylabel("Mito fraction of cytoplasm (%)", fontsize=11)
axes[1].set_title("vs distance-to-membrane (full range -- note it's short)", fontsize=12, fontweight="bold")
axes[1].legend(fontsize=10, frameon=False)
axes[1].spines[["top", "right"]].set_visible(False)

fig.suptitle("Is the near-nucleus dip about nuclear proximity, or just depth-in-cell (far from membrane)?",
             fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "nucleus_vs_membrane_radial_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: nucleus_vs_membrane_radial_comparison.png")

# Print the raw numbers too, since membrane profiles are short (few bins)
print("\nMembrane-distance profile (mean mito_fraction %, per condition, per bin):")
piv = membrane_df.groupby(["condition", "distance_bin_um"])["mito_fraction"].mean().unstack("condition") * 100
print(piv.round(2).to_string())

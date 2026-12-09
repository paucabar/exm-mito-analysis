"""
Quantify the bipolar "empty pole" hollow region found by locate_hollow_region.py:
how big it is (volume fraction of cytoplasm) and how depleted it is (local
mito density inside the hollow vs the rest of the cytoplasm) per condition.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COMPARISON_DIR = Path(__file__).parent / "outputs" / "comparison"
COND_ORDER = ["Control", "BMP4", "BD"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}

df = pd.read_csv(COMPARISON_DIR / "hollow_region_locations.tsv", sep="\t")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
rng = np.random.default_rng(0)

# Panel 1: hollow volume fraction of cytoplasm.
for i, cond in enumerate(COND_ORDER):
    sub = df[df["condition"] == cond]
    jitter = rng.uniform(-0.1, 0.1, size=len(sub))
    axes[0].scatter(i + jitter, sub["hollow_volume_fraction"], s=80,
                     color=COND_COLOR[cond], edgecolors="white", linewidths=1, zorder=3)
    mean_val = sub["hollow_volume_fraction"].mean()
    axes[0].plot([i - 0.18, i + 0.18], [mean_val, mean_val], color=COND_COLOR[cond], linewidth=2.5, zorder=2)
axes[0].set_xticks(range(len(COND_ORDER)))
axes[0].set_xticklabels(COND_ORDER, fontsize=10)
axes[0].set_ylabel("Hollow volume / total cytoplasm volume", fontsize=10.5)
axes[0].set_title("Size of the empty region", fontsize=12, fontweight="bold")
axes[0].spines[["top", "right"]].set_visible(False)

# Panel 2: local mito density inside the hollow vs the rest of the cytoplasm,
# paired per cell, log scale (avoids the density_contrast ratio's instability
# when the hollow's density is near zero).
for i, cond in enumerate(COND_ORDER):
    sub = df[df["condition"] == cond]
    for _, row in sub.iterrows():
        x_in, x_rest = i - 0.15, i + 0.15
        axes[1].plot([x_in, x_rest], [row["mean_density_in_hollow"], row["mean_density_rest"]],
                     color=COND_COLOR[cond], alpha=0.5, linewidth=1.3, zorder=1)
        axes[1].scatter([x_in], [row["mean_density_in_hollow"]], s=60, marker="v",
                         color=COND_COLOR[cond], edgecolors="white", linewidths=0.8, zorder=3)
        axes[1].scatter([x_rest], [row["mean_density_rest"]], s=60, marker="^",
                         color=COND_COLOR[cond], edgecolors="white", linewidths=0.8, zorder=3)
axes[1].set_yscale("log")
axes[1].set_xticks(range(len(COND_ORDER)))
axes[1].set_xticklabels(COND_ORDER, fontsize=10)
axes[1].set_ylabel("Local mito density (log scale)", fontsize=10.5)
axes[1].set_title("Density inside hollow (▽) vs rest of cytoplasm (△)", fontsize=12, fontweight="bold")
axes[1].spines[["top", "right"]].set_visible(False)

fig.suptitle("The bipolar 'empty pole': size and severity per condition", fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "hollow_severity_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: hollow_severity_comparison.png")

print()
print(df[["condition", "label", "hollow_volume_fraction", "mean_density_in_hollow", "mean_density_rest"]].to_string(index=False))

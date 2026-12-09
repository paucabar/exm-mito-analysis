"""
compare.py — visual comparison of mitochondrial features between two conditions.

Loads per-mitochondrion feature TSVs from outputs/<sample>/mito_features.tsv
and produces violin plots, spatial scatter plots, and a summary stats table.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── CONFIG ────────────────────────────────────────────────────────────────────
SAMPLES = {
    "Control": "Control-1",
    "BMP4":    "BMP4-1",
}
COLORS = {
    "Control": "#4C72B0",
    "BMP4":    "#DD8452",
}
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR   = Path(__file__).parent / "outputs"
OUTPUT_DIR = Path(__file__).parent / "outputs" / "comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

conditions = list(SAMPLES.keys())

# ── Load data ─────────────────────────────────────────────────────────────────
dfs = []
for condition, sample in SAMPLES.items():
    df = pd.read_csv(DATA_DIR / sample / "mito_features.tsv", sep="\t")
    df["condition"] = condition
    dfs.append(df)
data = pd.concat(dfs, ignore_index=True)

for cond, sample in SAMPLES.items():
    n = (data["condition"] == cond).sum()
    print(f"{cond} ({sample}): {n} mitochondria")

# ── 1 · Violin plots ──────────────────────────────────────────────────────────
VIOLIN_FEATURES = [
    ("volume_um3",               "Volume (µm³)"),
    ("elongation",               "Elongation"),
    ("equivalent_diameter_area", "Eq. diameter (µm)"),
    ("extent",                   "Extent"),
    ("skeleton_length_um",       "Skeleton length (µm)"),
    ("n_branches",               "Branch count"),
]

ncols  = 3
nrows  = 2
fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4.5))
axes = axes.flatten()

rng = np.random.default_rng(0)

for ax, (col, label) in zip(axes, VIOLIN_FEATURES):
    groups = [data.loc[data["condition"] == c, col].dropna().values for c in conditions]

    parts = ax.violinplot(groups, positions=range(len(conditions)), showmedians=True, showextrema=True)

    for body, cond in zip(parts["bodies"], conditions):
        body.set_facecolor(COLORS[cond])
        body.set_edgecolor("none")
        body.set_alpha(0.75)

    for key in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[key].set_color("#333333")
        parts[key].set_linewidth(1.5 if key == "cmedians" else 1.0)

    # Jitter strip
    for i, (vals, cond) in enumerate(zip(groups, conditions)):
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(i + jitter, vals, color=COLORS[cond], alpha=0.3, s=6, edgecolors="none", zorder=3)

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=10)
    ax.set_ylabel(label, fontsize=10)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

handles = [mpatches.Patch(facecolor=COLORS[c], label=c) for c in conditions]
fig.legend(handles=handles, loc="lower right", fontsize=10, frameon=False)
fig.suptitle(
    "Mitochondrial morphometrics — Control vs BMP4\n(prototype · 1 cell per condition)",
    fontsize=13, y=1.01,
)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "violin_features.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: violin_features.png")

# ── 2 · Scatter: distance to nucleus vs elongation & volume ───────────────────
SCATTER_PAIRS = [
    ("dist_to_nucleus_um", "elongation",  "Distance to nucleus (µm)", "Elongation"),
    ("dist_to_nucleus_um", "volume_um3",  "Distance to nucleus (µm)", "Volume (µm³)"),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (xcol, ycol, xlabel, ylabel) in zip(axes, SCATTER_PAIRS):
    for cond in conditions:
        sub = data[data["condition"] == cond].dropna(subset=[xcol, ycol])
        ax.scatter(sub[xcol], sub[ycol], c=COLORS[cond], label=cond,
                   alpha=0.45, s=18, edgecolors="none")
        # Trend line
        x, y = sub[xcol].values, sub[ycol].values
        z = np.polyfit(x, y, 1)
        xr = np.linspace(x.min(), x.max(), 200)
        ax.plot(xr, np.polyval(z, xr), color=COLORS[cond], linewidth=1.5, linestyle="--", alpha=0.8)

    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(f"{ylabel} vs distance to nucleus", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(
    "Spatial variability — mitochondrial morphology vs nuclear distance\n(prototype · 1 cell per condition)",
    fontsize=12, y=1.02,
)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "scatter_dist_nucleus.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: scatter_dist_nucleus.png")

# ── 3 · Summary stats table ───────────────────────────────────────────────────
SUMMARY_FEATURES = [col for col, _ in VIOLIN_FEATURES] + ["dist_to_nucleus_um"]

rows = []
for cond in conditions:
    sub = data[data["condition"] == cond]
    for col in SUMMARY_FEATURES:
        vals = sub[col].dropna()
        q25, q75 = vals.quantile([0.25, 0.75])
        mean = vals.mean()
        rows.append({
            "condition": cond,
            "feature":   col,
            "n":         int(len(vals)),
            "median":    round(vals.median(), 4),
            "IQR":       round(q75 - q25, 4),
            "mean":      round(mean, 4),
            "SD":        round(vals.std(), 4),
            "CV":        round(vals.std() / mean, 4) if mean != 0 else float("nan"),
        })

summary = pd.DataFrame(rows)
summary.to_csv(OUTPUT_DIR / "summary_stats.tsv", sep="\t", index=False)
print("Saved: summary_stats.tsv")

print(f"\nAll outputs → {OUTPUT_DIR}")
print()
print(summary.to_string(index=False))

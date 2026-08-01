"""
Static PNG versions of the cross-condition comparison (Control/BMP4/BD, 3 cells
each) -- companion to the interactive artifact built the same session. Reads
the per-cell mito_features.tsv / cell_summary.tsv / radial_profile.tsv already
produced by render.py; does not recompute anything.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import read_imagej_scale

EXPANSION_FACTOR = 4.0  # matches render.py's SCALE_ZYX convention

OUT = Path(__file__).parent / "outputs"
SEMANTIC_DIR = Path(__file__).parent / "data_tom20" / "exmseg_data"
COMPARISON_DIR = OUT / "comparison"
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

CELLS = [
    ("Control", "nmat_nhs_tom20_airyscanprocessing", "cell1", "GT", "Nmat/cell1"),
    ("Control", "nmat_nhs_tom20_airyscanprocessing", "cell2", "GT", "Nmat/cell2"),
    ("Control", "2_nsc2_1_trial_nhsesterstarred_dapi_airyscan_processing", "cell1", "GT", "2_NSC2.1/cell1"),
    ("BMP4",    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", "cell1", "GT", "NBMP_1/cell1"),
    ("BMP4",    "nbmp_tom20_2_airyscan_processing", "cell1", "Predicted", "NBMP_TOM20_2/cell1"),
    ("BMP4",    "nbmp_tom20_3_airyscan_processing", "cell1", "Predicted", "NBMP_TOM20_3/cell1"),
    ("BD",      "bn_nhsesterstarred_tom20488_2_airyscan_processing", "cell1", "GT", "BN_2/cell1"),
    ("BD",      "bn_nhsesterstarred_tom20488_1_airyscan_processing", "cell1", "Predicted", "BN_1/cell1"),
    ("BD",      "bn_nhsesterstarred_tom20488_3_airyscan_processing", "cell1", "Predicted", "BN_3/cell1"),
]

COND_ORDER = ["Control", "BMP4", "BD"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}

all_features, all_summaries, all_radial = [], [], []
for condition, sample, cell, kind, label in CELLS:
    cell_dir = OUT / sample / cell
    feat = pd.read_csv(cell_dir / "mito_features.tsv", sep="\t")
    feat["condition"], feat["label"], feat["kind"] = condition, label, kind
    all_features.append(feat)

    summ = pd.read_csv(cell_dir / "cell_summary.tsv", sep="\t")
    summ["condition"], summ["label"], summ["kind"] = condition, label, kind
    all_summaries.append(summ)

    # Raw voxel counts aren't comparable across samples on their own -- each
    # acquisition has its own pixel calibration -- so convert to absolute
    # mito volume (um3) per shell using this sample's own scale, the same way
    # render.py computes SCALE_ZYX.
    xy_pixel_um, z_spacing_um = read_imagej_scale(SEMANTIC_DIR / sample / "image.tif")
    voxel_volume_um3 = (z_spacing_um / EXPANSION_FACTOR) * (xy_pixel_um / EXPANSION_FACTOR) ** 2

    rp = pd.read_csv(cell_dir / "radial_profile.tsv", sep="\t")
    rp["condition"], rp["label"] = condition, label
    rp["mito_volume_um3"] = rp["mito_voxels"] * voxel_volume_um3
    all_radial.append(rp)

features = pd.concat(all_features, ignore_index=True)
summaries = pd.concat(all_summaries, ignore_index=True)
radial = pd.concat(all_radial, ignore_index=True)

OBJECT_FEATURES = ["volume_um3", "elongation", "dist_to_nucleus_um", "n_neighbors_5um"]
per_cell_medians = features.groupby(["condition", "label", "kind"])[OBJECT_FEATURES].median().reset_index()
merged = summaries.merge(per_cell_medians, on=["condition", "label", "kind"])

# ── 1 · Radial mito-density profile ────────────────────────────────────────────
# Extended to 8.0um (checked: every cell still has >=18,600 cytoplasm voxels per
# bin out to here -- reliable; beyond ~9-11um the smaller cells' crops run out
# and per-bin counts drop to the hundreds/dozens, both noisy and no longer
# comparable across cells of different extents).
RADIAL_MAX_UM = 8.0
fig, ax = plt.subplots(figsize=(8, 5.5))
radial_capped = radial[radial["distance_bin_um"] <= RADIAL_MAX_UM]

for cond in COND_ORDER:
    sub = radial_capped[radial_capped["condition"] == cond]
    # Shaded min-max band across the 3 cells rather than a computed CI --
    # at n=3, a formal SD/CI band would be both statistically shaky and
    # visually misleading; the observed range is the honest thing to show.
    grouped = sub.groupby("distance_bin_um")["mito_fraction"]
    band_min, band_max, band_mean = grouped.min(), grouped.max(), grouped.mean()
    ax.fill_between(band_mean.index, band_min.values * 100, band_max.values * 100,
                     color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    ax.plot(band_mean.index, band_mean.values * 100, color=COND_COLOR[cond],
             linewidth=3, label=cond, marker="o", markersize=4)

ax.set_xlabel("Distance from nuclear surface (µm)", fontsize=11)
ax.set_ylabel("Mito fraction of cytoplasm (%)", fontsize=11)
ax.set_title("Radial mito-density profile\n(shaded = min-max across 3 cells, bold = condition mean)",
              fontsize=12, fontweight="bold")
ax.legend(fontsize=10, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "radial_profile_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: radial_profile_comparison.png")

# ── 1b · Same radial profile, without the cytoplasm-ratio normalization ──────
# Absolute mito volume (um3) per shell instead of mito_voxels/cytoplasm_voxels.
# NOTE: this is NOT directly comparable to the fraction version above -- shells
# further from the nucleus simply contain more available cytoplasm (bigger
# shell), so absolute mito volume tends to rise with distance even at CONSTANT
# density. The fraction plot exists specifically to correct for that; this one
# shows the raw, unnormalized signal instead, on request.
fig, ax = plt.subplots(figsize=(8, 5.5))

for cond in COND_ORDER:
    sub = radial_capped[radial_capped["condition"] == cond]
    grouped = sub.groupby("distance_bin_um")["mito_volume_um3"]
    band_min, band_max, band_mean = grouped.min(), grouped.max(), grouped.mean()
    ax.fill_between(band_mean.index, band_min.values, band_max.values,
                     color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    ax.plot(band_mean.index, band_mean.values, color=COND_COLOR[cond],
             linewidth=3, label=cond, marker="o", markersize=4)

ax.set_xlabel("Distance from nuclear surface (µm)", fontsize=11)
ax.set_ylabel("Mito volume per shell (µm³)", fontsize=11)
ax.set_title("Radial mito volume (absolute, not normalized by shell size)\n(shaded = min-max across 3 cells, bold = condition mean)",
              fontsize=12, fontweight="bold")
ax.legend(fontsize=10, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "radial_volume_absolute_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: radial_volume_absolute_comparison.png")

# ── 1c · Zoomed near-nucleus view (both relative and absolute) ───────────────
# Same 0.5um bins as above (RADIAL_BIN_WIDTH_UM in render.py -- these were
# never coarser than 0.5um) -- just restricting the x-axis so the near-nucleus
# region isn't visually compressed across the full 8um range.
NEAR_NUCLEUS_MAX_UM = 3.0
near = radial[radial["distance_bin_um"] <= NEAR_NUCLEUS_MAX_UM]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for cond in COND_ORDER:
    sub = near[near["condition"] == cond]

    g_frac = sub.groupby("distance_bin_um")["mito_fraction"]
    axes[0].fill_between(g_frac.mean().index, g_frac.min().values * 100, g_frac.max().values * 100,
                          color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    axes[0].plot(g_frac.mean().index, g_frac.mean().values * 100, color=COND_COLOR[cond],
                 linewidth=3, label=cond, marker="o", markersize=6)

    g_vol = sub.groupby("distance_bin_um")["mito_volume_um3"]
    axes[1].fill_between(g_vol.mean().index, g_vol.min().values, g_vol.max().values,
                          color=COND_COLOR[cond], alpha=0.15, linewidth=0)
    axes[1].plot(g_vol.mean().index, g_vol.mean().values, color=COND_COLOR[cond],
                 linewidth=3, label=cond, marker="o", markersize=6)

axes[0].set_xlabel("Distance from nuclear surface (µm)", fontsize=11)
axes[0].set_ylabel("Mito fraction of cytoplasm (%)", fontsize=11)
axes[0].set_title("Relative (fraction)", fontsize=12, fontweight="bold")
axes[0].legend(fontsize=10, frameon=False)
axes[0].spines[["top", "right"]].set_visible(False)
axes[0].set_xticks(np.arange(0, NEAR_NUCLEUS_MAX_UM + 0.01, 0.5))

axes[1].set_xlabel("Distance from nuclear surface (µm)", fontsize=11)
axes[1].set_ylabel("Mito volume per shell (µm³)", fontsize=11)
axes[1].set_title("Absolute (not shell-size normalized)", fontsize=12, fontweight="bold")
axes[1].legend(fontsize=10, frameon=False)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].set_xticks(np.arange(0, NEAR_NUCLEUS_MAX_UM + 0.01, 0.5))

fig.suptitle(f"Near-nucleus zoom (0–{NEAR_NUCLEUS_MAX_UM:.0f}µm, same 0.5µm bins, shaded = min-max across 3 cells)",
             fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "radial_near_nucleus_zoom.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: radial_near_nucleus_zoom.png")

# ── 2 · Per-cell metric strip plots ───────────────────────────────────────────
METRICS = [
    ("total_mito_volume_um3", "Total mito volume (µm³)"),
    ("fragmentation_index",   "Fragmentation index"),
    ("top1_volume_fraction",  "Largest-object volume share"),
    ("dist_to_nucleus_um",    "Median distance to nucleus (µm)"),
    ("elongation",            "Median elongation"),
    ("n_neighbors_5um",       "Median neighbors within 5µm"),
]

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
axes = axes.flatten()
rng = np.random.default_rng(0)

for ax, (col, title) in zip(axes, METRICS):
    for i, cond in enumerate(COND_ORDER):
        sub = merged[merged["condition"] == cond]
        jitter = rng.uniform(-0.1, 0.1, size=len(sub))
        for j, (_, row) in enumerate(sub.iterrows()):
            marker = "o" if row["kind"] == "GT" else "D"
            face = COND_COLOR[cond] if row["kind"] == "GT" else "none"
            ax.scatter(i + jitter[j], row[col], s=70, marker=marker,
                       facecolors=face, edgecolors=COND_COLOR[cond], linewidths=1.6, zorder=3)
        mean_val = sub[col].mean()
        ax.plot([i - 0.18, i + 0.18], [mean_val, mean_val], color=COND_COLOR[cond], linewidth=2.5, zorder=2)

    ax.set_xticks(range(len(COND_ORDER)))
    ax.set_xticklabels(COND_ORDER, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-0.5, len(COND_ORDER) - 0.5)

from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor="gray", markeredgecolor="gray", markersize=8, label="GT"),
    Line2D([0], [0], marker="D", color="none", markerfacecolor="none", markeredgecolor="gray", markersize=8, label="Predicted"),
]
fig.legend(handles=legend_elems, loc="lower center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Per-cell metrics across conditions (n=3 cells/condition, dot = 1 cell, line = condition mean)",
             fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "per_cell_metrics_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: per_cell_metrics_comparison.png")

print(f"\nAll outputs -> {COMPARISON_DIR}")

"""
Unified per-object shape-descriptor export -- one row per mitochondrion
across all 9 cells, joining each cell's mito_features.tsv (full per-object
feature set) with analyze_mito_morphotypes.py's morphotypes.tsv (cluster
assignment). Reusable any time a flat, ungrouped, all-objects table is
needed instead of per-cell TSVs (e.g. for external plotting/exploration).

Left join on (cell, label): objects with no morphotype (dropped upstream by
the GMM fit for missing/degenerate features) are kept with a blank
morphotype/morphotype_confidence rather than silently excluded.
"""
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("outputs_final")
COMPARISON_DIR = DATA_ROOT / "comparison" / "morphology"
MORPHOTYPES_PATH = DATA_ROOT / "comparison" / "spatial" / "morphotypes.tsv"
OUT_PATH = COMPARISON_DIR / "all_cells_shape_descriptors.csv"

# Same (path -> (condition, cell)) convention as every other stats script
# this session (export_permutation_stats.py etc.) -- kept identical for
# direct comparability.
FILE_MAP = {
    "nmat_nhs_tom20_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat_cell1"),
    "nmat_nhs_tom20_airyscanprocessing/cell2/mito_features.tsv": ("Control", "nmat_cell2"),
    "nmat_nhs_tom20_2_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat2"),
    "bn_nhsesterstarred_tom20488_1_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_1"),
    "bn_nhsesterstarred_tom20488_2_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_2"),
    "bn_nhsesterstarred_tom20488_3_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_3"),
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_cx43_1"),
    "nbmp_tom20_2_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_2"),
    "nbmp_tom20_3_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_3"),
}

FEATURE_COLUMNS = [
    "label", "volume_um3", "solidity", "sphericity", "has_sphericity",
    "elongation", "elongation_index", "flatness_index",
    "skeleton_length_um", "n_branches",
]


def main():
    rows = []
    for rel_path, (condition, cell) in FILE_MAP.items():
        df = pd.read_csv(DATA_ROOT / rel_path, sep="\t")[FEATURE_COLUMNS].copy()
        df.insert(0, "cell", cell)
        df.insert(0, "condition", condition)
        rows.append(df)
    combined = pd.concat(rows, ignore_index=True)

    morphotypes = pd.read_csv(MORPHOTYPES_PATH, sep="\t")[["cell", "label", "morphotype", "morphotype_confidence"]]
    merged = combined.merge(morphotypes, on=["cell", "label"], how="left")

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_PATH, index=False)
    n_missing = merged["morphotype"].isna().sum()
    print(f"Wrote {OUT_PATH} ({len(merged)} objects across {len(FILE_MAP)} cells, "
          f"{n_missing} without a morphotype assignment)")


if __name__ == "__main__":
    main()

"""
Unified per-cell volume export -- one row per cell (9 total) with cell,
nucleus, and cytoplasm volume, pulled from each cell's cell_summary.tsv.
Reusable any time a flat, all-cells table of these three volumes is needed
instead of opening 9 separate per-cell TSVs (e.g. for external merging with
all_cells_shape_descriptors.csv on the shared (condition, cell) key).
"""
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("outputs_final")
COMPARISON_DIR = DATA_ROOT / "comparison" / "morphology"
OUT_PATH = COMPARISON_DIR / "all_cells_volumes.csv"

# Same (path -> (condition, cell)) convention as every other stats script in
# this project (export_shape_descriptors.py, export_permutation_stats.py,
# etc.) -- kept identical for direct comparability / easy merging.
FILE_MAP = {
    "nmat_nhs_tom20_airyscanprocessing/cell1/cell_summary.tsv": ("Control", "nmat_cell1"),
    "nmat_nhs_tom20_airyscanprocessing/cell2/cell_summary.tsv": ("Control", "nmat_cell2"),
    "nmat_nhs_tom20_2_airyscanprocessing/cell1/cell_summary.tsv": ("Control", "nmat2"),
    "bn_nhsesterstarred_tom20488_1_airyscan_processing/cell1/cell_summary.tsv": ("BD", "bn_1"),
    "bn_nhsesterstarred_tom20488_2_airyscan_processing/cell1/cell_summary.tsv": ("BD", "bn_2"),
    "bn_nhsesterstarred_tom20488_3_airyscan_processing/cell1/cell_summary.tsv": ("BD", "bn_3"),
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing/cell1/cell_summary.tsv": ("BMP4", "nbmp_cx43_1"),
    "nbmp_tom20_2_airyscan_processing/cell1/cell_summary.tsv": ("BMP4", "nbmp_tom20_2"),
    "nbmp_tom20_3_airyscan_processing/cell1/cell_summary.tsv": ("BMP4", "nbmp_tom20_3"),
}

VOLUME_COLUMNS = ["cell_volume_um3", "nucleus_volume_um3", "cytoplasm_volume_um3"]


def main():
    rows = []
    for rel_path, (condition, cell) in FILE_MAP.items():
        df = pd.read_csv(DATA_ROOT / rel_path, sep="\t")[VOLUME_COLUMNS].copy()
        df.insert(0, "cell", cell)
        df.insert(0, "condition", condition)
        rows.append(df)
    combined = pd.concat(rows, ignore_index=True)

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(combined)} cells)")


if __name__ == "__main__":
    main()

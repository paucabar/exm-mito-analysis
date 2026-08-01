"""
One-off backfill: add axis_middle_length / elongation_index / flatness_index
(the corrected 3-axis Zingg-style shape decomposition -- see utils.py's
extract_features() docstring) to the 9 already-computed mito_features.tsv
files, without re-running the full render/split pipeline.

Reuses extract_features() directly on each cell's ALREADY-SAVED instance
label array (mito_instances_split.tif for the 8 split cells, the raw
mito_instances.tif for nmat2, which is never split) -- cheap (no skeleton/
sphericity/neighbor-stats recompute needed, those columns are untouched),
then merges just the 3 new columns into the existing TSV by label.

Usage:
    conda run -n mito-render python backfill_elongation_flatness.py
"""
from pathlib import Path

import pandas as pd
import tifffile

from utils import extract_features, read_imagej_scale

# NOT `from render import MAX_ELONGATION_INDEX, ...` -- render.py is a
# top-level script, not a clean module: importing it executes its entire
# pipeline as a side effect (data loading, napari viewer setup, and without
# MITO_RENDER_HEADLESS=1 set, a blocking GUI event loop). Hardcoding these 2
# constants here avoids that entirely -- confirmed the hard way: the first
# run of this script hung indefinitely with zero output and climbing memory,
# stuck inside the `import render` statement itself, before any of this
# script's own code ever ran. Keep in sync with render.py/split_mito_skeleton.py
# if this value ever changes.
MAX_ELONGATION_INDEX = 20.0
MAX_FLATNESS_INDEX = 20.0

ROOT = Path(__file__).parent
EXPANSION_FACTOR = 4.0
SPLIT_ROOT = ROOT / "outputs_skeleton_split_naivews"
SEMANTIC_DIR = ROOT / "data_tom20" / "exmseg_data"

# (sample dir under outputs_skeleton_split_naivews, cell subdir, label tif, scale-source image.tif)
SPLIT_CELLS = [
    ("nmat_nhs_tom20_airyscanprocessing", "cell1"),
    ("nmat_nhs_tom20_airyscanprocessing", "cell2"),
    ("bn_nhsesterstarred_tom20488_1_airyscan_processing", "cell1"),
    ("bn_nhsesterstarred_tom20488_2_airyscan_processing", "cell1"),
    ("bn_nhsesterstarred_tom20488_3_airyscan_processing", "cell1"),
    ("nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", "cell1"),
    ("nbmp_tom20_2_airyscan_processing", "cell1"),
    ("nbmp_tom20_3_airyscan_processing", "cell1"),
]
NEW_COLS = ["axis_middle_length", "elongation_index", "flatness_index"]


def backfill_one(label_path: Path, scale_source: Path, features_path: Path, log_prefix: str):
    print(f"{log_prefix}: starting...", flush=True)
    if not features_path.exists():
        print(f"SKIP {log_prefix}: no mito_features.tsv at {features_path}", flush=True)
        return
    labels = tifffile.imread(label_path)
    xy_um, z_um = read_imagej_scale(scale_source)
    scale_zyx = (z_um / EXPANSION_FACTOR, xy_um / EXPANSION_FACTOR, xy_um / EXPANSION_FACTOR)

    fresh = extract_features(labels, scale_zyx)
    fresh["elongation_index"] = fresh["elongation_index"].clip(upper=MAX_ELONGATION_INDEX)
    fresh["flatness_index"] = fresh["flatness_index"].clip(upper=MAX_FLATNESS_INDEX)

    existing = pd.read_csv(features_path, sep="\t")
    for col in NEW_COLS:
        if col in existing.columns:
            existing.drop(columns=[col], inplace=True)
    merged = existing.merge(fresh[["label"] + NEW_COLS], on="label", how="left")
    n_missing = merged["elongation_index"].isna().sum()
    merged.to_csv(features_path, sep="\t", index=False)
    print(f"{log_prefix}: {len(merged)} rows, {n_missing} unmatched (expected 0) -> {features_path}", flush=True)


def _main():
    for sample, cell in SPLIT_CELLS:
        label_path = SPLIT_ROOT / sample / cell / "mito_instances_split.tif"
        scale_source = SEMANTIC_DIR / sample / "image.tif"
        features_path = SPLIT_ROOT / sample / cell / "mito_features.tsv"
        backfill_one(label_path, scale_source, features_path, f"{sample}/{cell}")

    # nmat2: whole-image, never split -- source label array lives in the
    # QuPath-export data dir, not a split output tree.
    nmat2_dir = SEMANTIC_DIR / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d"
    backfill_one(
        nmat2_dir / "labels" / "mito_instances.tif",
        nmat2_dir / "image.tif",
        ROOT / "outputs" / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv",
        "nmat2",
    )
    print("\nALL DONE")


if __name__ == "__main__":
    _main()

"""
Adds cell_volume_um3, nucleus_volume_um3, and mito_volume_fraction_cytoplasm
to each cell's cell_summary.tsv -- NEW columns only, existing columns
(total_mito_volume_um3 etc., from the full render pipeline) are untouched.

Motivated by a real confound: total_mito_volume_um3 alone is dominated by
overall cell size, so two cells with identical actual mitochondrial packing
density but different size would show different "total mito volume." User's
explicit choice: normalize by CYTOPLASMIC volume (cell_volume - nucleus_
volume), not raw cell volume -- mitochondria are cytoplasmic and structurally
can't occupy the nucleus, so subtracting it isolates the space actually
available for mitochondria (if nucleus size varies between cells/conditions,
a raw-cell-volume-normalized fraction would be biased for reasons that have
nothing to do with mitochondrial packing).

Deliberately does NOT reuse render.py's get_cell_crops/run_render_pipeline
(that would mean re-running the full napari rendering pipeline just for two
volume numbers, and render.py has import-time side effects that make it
unsafe to import from). Instead re-derives cell_region and this cell's own
nucleus voxels straight from the same raw per-sample exports, using the same
assign_instances_to_cells (majority-overlap) + filter_nucleus_by_volume
logic render.py itself uses for this cell, so the numbers stay consistent
with what mito_features.tsv/compute_nucleus_distances already used.
cell_region is never cropped here (unlike get_cell_crops) -- unnecessary,
since the crop bbox render.py uses is always a superset of the cell's own
footprint, so cropping cannot change cell_region.sum().

Run: python compute_cell_nucleus_volumes.py   (any env with numpy/pandas/
tifffile/scikit-image -- no napari/pymc needed)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from utils import (
    assign_instances_to_cells,
    clean_cell_mask_fragments,
    connected_components,
    filter_nucleus_by_volume,
    load_semantic_sample,
    read_imagej_scale,
    stack_zslice_export,
)

DATA_DIR = Path(__file__).parent
SEMANTIC_DIR = DATA_DIR / "data_tom20" / "exmseg_data"
CELLS_DIR = DATA_DIR / "data_tom20" / "qppjct_nhs_tom20_annotations" / "export_semantic_cells" / "labels"
OUTPUT_ROOT = DATA_DIR / "outputs_final"

EXPANSION_FACTOR = 4.0  # same constants as render.py
MIN_NUCLEUS_VOLUME_UM3 = 3.0
MIN_NUCLEUS_SOLIDITY = 0.7

# sample_name (matches BOTH data_tom20/exmseg_data/<name> and outputs_final/<name>) -> annotated cell_value(s)
SAMPLES = {
    "nmat_nhs_tom20_airyscanprocessing": [1, 2],
    "nmat_nhs_tom20_2_airyscanprocessing": [1],
    "bn_nhsesterstarred_tom20488_1_airyscan_processing": [1],
    "bn_nhsesterstarred_tom20488_2_airyscan_processing": [1],
    "bn_nhsesterstarred_tom20488_3_airyscan_processing": [1],
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing": [1],
    "nbmp_tom20_2_airyscan_processing": [1],
    "nbmp_tom20_3_airyscan_processing": [1],
}


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _find_cell_export_prefix(cells_dir: Path, sample_name: str) -> str | None:
    if not cells_dir.exists():
        return None
    prefixes = {re.sub(r"_z\d+\.ome\.tif$", "", f.name) for f in cells_dir.glob("*_z*.ome.tif")}
    for prefix in prefixes:
        if _slugify(prefix) == sample_name:
            return prefix
    return None


def compute_for_sample(sample_name: str, cell_values: list[int]) -> list[dict]:
    sample_dir = SEMANTIC_DIR / sample_name
    _, _, nucleus = load_semantic_sample(sample_dir)

    xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
    scale_zyx = (
        z_spacing_um / EXPANSION_FACTOR,
        xy_pixel_um / EXPANSION_FACTOR,
        xy_pixel_um / EXPANSION_FACTOR,
    )
    voxel_volume_um3 = scale_zyx[0] * scale_zyx[1] * scale_zyx[2]

    cell_export_prefix = _find_cell_export_prefix(CELLS_DIR, sample_name)
    if cell_export_prefix is None:
        raise RuntimeError(f"No per-cell export found for {sample_name}")
    cell_mask = stack_zslice_export(CELLS_DIR, cell_export_prefix)
    cell_mask = clean_cell_mask_fragments(cell_mask)

    nucleus_instances = connected_components(nucleus)
    _, nuc_cell_of = assign_instances_to_cells(nucleus_instances, cell_mask)
    nuc_keep_lut = np.zeros(int(nucleus_instances.max()) + 1, dtype=np.int32)
    for iid, cv in nuc_cell_of.items():
        nuc_keep_lut[iid] = cv

    rows = []
    for cell_value in cell_values:
        cell_region = cell_mask == cell_value
        cell_volume_um3 = float(cell_region.sum()) * voxel_volume_um3

        nuc_region = nuc_keep_lut[nucleus_instances] == cell_value
        nuc_region = filter_nucleus_by_volume(nuc_region, scale_zyx, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY)
        nucleus_volume_um3 = float(nuc_region.sum()) * voxel_volume_um3

        rows.append({
            "sample": sample_name, "cell_value": cell_value,
            "cell_volume_um3": cell_volume_um3, "nucleus_volume_um3": nucleus_volume_um3,
        })
    return rows


def _main():
    for sample_name, cell_values in SAMPLES.items():
        print(f"=== {sample_name} ===", flush=True)
        rows = compute_for_sample(sample_name, cell_values)
        for r in rows:
            summary_path = OUTPUT_ROOT / sample_name / f"cell{r['cell_value']}" / "cell_summary.tsv"
            summary = pd.read_csv(summary_path, sep="\t")
            cytoplasm_volume_um3 = r["cell_volume_um3"] - r["nucleus_volume_um3"]
            summary["cell_volume_um3"] = r["cell_volume_um3"]
            summary["nucleus_volume_um3"] = r["nucleus_volume_um3"]
            summary["cytoplasm_volume_um3"] = cytoplasm_volume_um3
            summary["mito_volume_fraction_cytoplasm"] = summary["total_mito_volume_um3"] / cytoplasm_volume_um3
            summary.to_csv(summary_path, sep="\t", index=False)
            print(f"  cell{r['cell_value']}: cell_volume={r['cell_volume_um3']:.2f} um3  "
                  f"nucleus_volume={r['nucleus_volume_um3']:.2f} um3  "
                  f"cytoplasm_volume={cytoplasm_volume_um3:.2f} um3  "
                  f"mito_volume_fraction_cytoplasm={float(summary['mito_volume_fraction_cytoplasm'].iloc[0]):.5f}", flush=True)
            print(f"  updated -> {summary_path}", flush=True)

    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    _main()

"""Cell, nucleus and cytoplasm volumes, and mitochondrial volume fraction of the cytoplasm.

Same computation as the original compute_cell_nucleus_volumes.py (snapshot c97da69):
on the full (uncropped) frame, the cell-outline mask is cleaned of small fragments,
nucleus components are assigned to cells by majority overlap and filtered by
volume/solidity, and voxel counts are converted with the pre-expansion voxel volume.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import physical_scale_zyx


def cell_and_nucleus_volumes(cfg, sample: str, cell_values: list[int], log=print) -> dict[int, dict]:
    """{cell_value: {"cell_volume_um3", "nucleus_volume_um3"}} for the given cells of one sample."""
    import tifffile
    from .io import read_imagej_scale, stack_zslice_export
    from .segmentation import (assign_instances_to_cells, clean_cell_mask_fragments,
                               connected_components, filter_nucleus_by_volume)

    p = cfg.params
    sdir = cfg.path("semantic_dir") / sample
    nucleus = tifffile.imread(sdir / "labels" / "nucleus.tif").astype(bool)
    xy, z = read_imagej_scale(sdir / "image.tif")
    scale_zyx = physical_scale_zyx(xy, z, p["expansion_factor"])
    voxel_volume_um3 = scale_zyx[0] * scale_zyx[1] * scale_zyx[2]

    qupath_image = next(c.qupath_image for c in cfg.cells if c.sample == sample)
    cell_mask = stack_zslice_export(cfg.path("cell_masks_dir"), qupath_image)
    cell_mask = clean_cell_mask_fragments(cell_mask, min_voxels=p["cell_mask_min_fragment_voxels"])

    nucleus_instances = connected_components(nucleus)
    _, nuc_cell_of = assign_instances_to_cells(nucleus_instances, cell_mask)
    nuc_keep_lut = np.zeros(int(nucleus_instances.max()) + 1, dtype=np.int32)
    for iid, cv in nuc_cell_of.items():
        nuc_keep_lut[iid] = cv

    out = {}
    for cell_value in cell_values:
        cell_region = cell_mask == cell_value
        nuc_region = nuc_keep_lut[nucleus_instances] == cell_value
        nuc_region = filter_nucleus_by_volume(nuc_region, scale_zyx, p["min_nucleus_volume_um3"],
                                              p["min_nucleus_solidity"])
        out[cell_value] = {
            "cell_volume_um3": float(cell_region.sum()) * voxel_volume_um3,
            "nucleus_volume_um3": float(nuc_region.sum()) * voxel_volume_um3,
        }
        log(f"  {sample} cell{cell_value}: {out[cell_value]}")
    return out


def add_volume_columns(summary: pd.DataFrame, cell_volume_um3: float, nucleus_volume_um3: float) -> pd.DataFrame:
    """Add (or replace) the four volume columns of a one-row cell_summary table."""
    summary = summary.copy()
    cytoplasm_volume_um3 = cell_volume_um3 - nucleus_volume_um3
    summary["cell_volume_um3"] = cell_volume_um3
    summary["nucleus_volume_um3"] = nucleus_volume_um3
    summary["cytoplasm_volume_um3"] = cytoplasm_volume_um3
    summary["mito_volume_fraction_cytoplasm"] = summary["total_mito_volume_um3"] / cytoplasm_volume_um3
    return summary

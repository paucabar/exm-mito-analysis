"""Optional data-deposit export: full-frame (uncropped) label volumes aligned to image.tif.

The split step saves each cell's instance labels as a crop (``mito_instances_split.tif``).
This tool re-derives the crop position exactly as the split step does (same instance
labelling, cell assignment and margin), checks that the saved crop has that shape, and
pastes it into an empty volume the size of the image. Label values inside the crop are
copied unchanged. Nothing in the analysis outputs is modified.

Per cell, written to ``<out_root>/<sample>/``:
    cell<N>_mito_instances_fullframe.tif   all labels of the saved crop (includes the few
                                           objects < min_volume_um3 that are not in the tables)
    cell<N>_mito_instances_fullframe_table_objects.tif
                                           only labels that have a row in mito_features.tsv
    cell<N>_crop_info.json                 crop offset/shape, label counts
and once per sample:
    cells_mask.tif                         stacked QuPath cell-outline export (uncleaned)
All volumes carry the same ImageJ calibration as image.tif (expanded-sample voxel size).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _imwrite_calibrated(path: Path, data: np.ndarray, xy_um: float, z_um: float) -> None:
    import tifffile
    tifffile.imwrite(str(path), data, imagej=True, resolution=(1 / xy_um, 1 / xy_um),
                     metadata={"spacing": z_um, "unit": "um", "axes": "ZYX"})


def export_fullframe(cfg, out_root: Path, log, overwrite: bool = False) -> None:
    import tifffile
    from .io import load_semantic_sample, read_imagej_scale, stack_zslice_export
    from .segmentation import iter_cell_crops, label_instances

    for sample, cells in cfg.samples().items():
        out_dir = out_root / sample
        targets = [out_dir / f"cell{c.cell_value}_mito_instances_fullframe.tif" for c in cells] + [out_dir / "cells_mask.tif"]
        existing = [t for t in targets if t.exists()]
        if existing and not overwrite:
            raise RuntimeError(f"refusing to overwrite {existing[0]} (use --overwrite)")
        out_dir.mkdir(parents=True, exist_ok=True)

        sdir = cfg.path("semantic_dir") / sample
        image, mito_mask, nucleus = load_semantic_sample(sdir)
        labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))
        xy, z = read_imagej_scale(sdir / "image.tif")
        cell_mask = stack_zslice_export(cfg.path("cell_masks_dir"), cells[0].qupath_image)
        _imwrite_calibrated(out_dir / "cells_mask.tif", cell_mask, xy, z)
        wanted = {c.cell_value: c for c in cells}
        for crop in iter_cell_crops(image, labels, nucleus, cell_mask, margin=cfg.params["cell_crop_margin_px"]):
            if crop.cell_value not in wanted:
                continue
            c = wanted[crop.cell_value]
            cell_dir = cfg.path("output_dir") / sample / f"cell{c.cell_value}"
            saved = tifffile.imread(cell_dir / "mito_instances_split.tif")
            crop_shape = tuple(s.stop - s.start for s in crop.slices)
            if saved.shape != crop_shape:
                raise RuntimeError(f"{c.cell_id}: saved crop {saved.shape} != re-derived crop {crop_shape}")
            full = np.zeros(labels.shape, dtype=saved.dtype)
            full[crop.slices] = saved
            if not np.array_equal(full[crop.slices], saved) or int(full.astype(bool).sum()) != int(saved.astype(bool).sum()):
                raise RuntimeError(f"{c.cell_id}: pasted labels differ from the saved crop")
            table_labels = pd.read_csv(cell_dir / "mito_features.tsv", sep="\t")["label"].to_numpy()
            in_table = np.isin(full, table_labels)
            table_only = np.where(in_table, full, 0).astype(saved.dtype)
            _imwrite_calibrated(out_dir / f"cell{c.cell_value}_mito_instances_fullframe.tif", full, xy, z)
            _imwrite_calibrated(out_dir / f"cell{c.cell_value}_mito_instances_fullframe_table_objects.tif", table_only, xy, z)
            all_ids = np.unique(saved[saved > 0])
            info = {
                "cell_id": c.cell_id, "sample": sample, "cell_value": c.cell_value,
                "frame_shape_zyx": list(labels.shape),
                "crop_offset_zyx": [s.start for s in crop.slices], "crop_shape_zyx": list(crop_shape),
                "n_labels_in_crop": int(len(all_ids)), "n_labels_in_table": int(len(table_labels)),
                "labels_not_in_table": [int(v) for v in np.setdiff1d(all_ids, table_labels)],
                "image_calibration_um": {"xy": xy, "z": z},
            }
            (out_dir / f"cell{c.cell_value}_crop_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            log(f"fullframe {c.cell_id}: offset {info['crop_offset_zyx']} crop {crop_shape} -> frame {labels.shape}; "
                f"{info['n_labels_in_crop']} labels in crop, {info['n_labels_in_table']} in table")
        del image, labels, nucleus, cell_mask

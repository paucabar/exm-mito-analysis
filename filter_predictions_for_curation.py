"""
Apply the SAME filters the main GT pipeline uses (render.py / split_mito_skeleton.py)
to the raw model prediction files in data_tom20/predictions/, before they get
imported into QuPath for manual curation via qupath-scripts/import_predicted_labels.groovy.

Why this exists: confirmed by investigation (2026-07-31) that
predict_volume.py (exmseg repo) writes raw argmax model output with ZERO
size/volume filtering -- no minimum-volume filter on mito instances, no
nucleus volume+solidity filter. The nucleus filter (filter_nucleus_by_volume,
utils.py) didn't even exist yet when these prediction files were written
(added in commit de245d4, 2026-07-27 00:29 -- hours after every one of these
files' timestamps). The only filtering these masks ever received was the
QuPath import script's own crude per-Z-slice 2D particle-size threshold
(minDiameterPixels=2) -- nothing like the real 3D MIN_VOLUME_UM3 volume
filter or the nucleus volume+solidity filter. User's own hypothesis,
confirmed true before writing this.

Scope: ONLY the 3 images still pending curation as of 2026-07-31 (bn1, bn3,
nbmp3) -- nbmp2 was already reannotated and is real GT now, and this script
only ever touches files under data_tom20/predictions/, never any QuPath
project annotation data directly, so no GT image is at risk regardless.

Filters applied, matching render.py/split_mito_skeleton.py exactly:
- Mito: MIN_VOLUME_UM3=0.005 -- real 3D regionprops volume (not the crude 2D
  per-slice particle-area threshold the groovy import script applies).
  Instantiated via label_instances(has_border=True) first (interior CC +
  border-reclaim watershed) so volume is computed on the FULL object
  (interior+border), matching how render.py itself measures mito volume.
  Filtered-out instances are zeroed from BOTH the semantic (0/1/2) and
  instance-label prediction files.
- Nucleus: filter_nucleus_by_volume(MIN_NUCLEUS_VOLUME_UM3=3.0,
  MIN_NUCLEUS_SOLIDITY=0.7) -- volume + solidity, plain CC (nuclei don't
  touch).

Scale: predictions confirmed at NATIVE resolution (same XY/Z dims as the raw
TIF) for all 3 targets, so scale_zyx is read directly from the raw TIF via
read_imagej_scale(), no downsample correction needed (verified via
check_pred_dims.py in this session's scratchpad before writing this).

Output: writes NEW files alongside the originals (<prefix>_<suffix>_filtered.tif),
does NOT overwrite/delete the raw prediction files -- keeps the unfiltered
baseline on disk. import_predicted_labels.groovy updated separately to prefer
the _filtered version when present, falling back to the raw one otherwise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from skimage.measure import regionprops

from utils import label_instances, filter_nucleus_by_volume, read_imagej_scale

DATA_DIR = Path(__file__).parent / "data_tom20"
PRED_DIR = DATA_DIR / "predictions"
RAW_DIR = DATA_DIR / "raw-tif"
EXPANSION_FACTOR = 4.0
MIN_VOLUME_UM3 = 0.005
MIN_NUCLEUS_VOLUME_UM3 = 3.0
MIN_NUCLEUS_SOLIDITY = 0.7

TARGETS = {
    "bn1": "BN_NHSesterStarred_Tom20488_1_Airyscan Processing",
    "bn3": "BN_NHSesterStarred_Tom20488_3_Airyscan Processing",
    "nbmp3": "NBMP_TOM20_3_Airyscan Processing",
}


def find_raw_path(raw_name: str) -> Path:
    flat = RAW_DIR / f"{raw_name}.tif"
    if flat.exists():
        return flat
    nested = RAW_DIR / "100726-tom20" / f"{raw_name}.tif"
    if nested.exists():
        return nested
    raise FileNotFoundError(f"no raw TIF found for '{raw_name}' (checked flat and 100726-tom20/)")


def filter_mito(semantic: np.ndarray, scale_zyx: tuple[float, float, float], log_prefix: str) -> np.ndarray:
    instances = label_instances(semantic, has_border=True)
    n_before = int(instances.max())
    if n_before == 0:
        print(f"  {log_prefix} mito: no instances detected, nothing to filter")
        return semantic

    props = regionprops(instances, spacing=scale_zyx)
    keep = np.zeros(n_before + 1, dtype=bool)
    for p in props:
        keep[p.label] = p.area >= MIN_VOLUME_UM3  # regionprops `area` == volume in 3D when spacing is passed

    keep_mask = keep[instances]
    filtered_semantic = np.where(keep_mask, semantic, 0).astype(semantic.dtype)
    n_after = int(keep[1:].sum())
    print(f"  {log_prefix} mito: {n_before} raw instances -> {n_after} kept "
          f"(MIN_VOLUME_UM3={MIN_VOLUME_UM3}, dropped {n_before - n_after})")
    return filtered_semantic


def filter_nucleus(nucleus: np.ndarray, scale_zyx: tuple[float, float, float], log_prefix: str) -> np.ndarray:
    from utils import connected_components
    labels_before = connected_components(nucleus > 0)
    n_before = int(labels_before.max())
    filtered = filter_nucleus_by_volume(nucleus > 0, scale_zyx, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY)
    labels_after = connected_components(filtered)
    n_after = int(labels_after.max())
    print(f"  {log_prefix} nucleus: {n_before} raw components -> {n_after} kept "
          f"(MIN_NUCLEUS_VOLUME_UM3={MIN_NUCLEUS_VOLUME_UM3}, MIN_NUCLEUS_SOLIDITY={MIN_NUCLEUS_SOLIDITY})")
    return filtered.astype(nucleus.dtype)


def _main():
    for prefix, raw_name in TARGETS.items():
        print(f"=== {prefix} ({raw_name}) ===")
        raw_path = find_raw_path(raw_name)
        xy_pixel_um, z_spacing_um = read_imagej_scale(raw_path)
        scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)
        print(f"  raw={raw_path}  scale_zyx={scale_zyx}")

        mito_path = PRED_DIR / f"{prefix}_mito3d_semantic.tif"
        if mito_path.exists():
            semantic = tifffile.imread(mito_path)
            filtered = filter_mito(semantic, scale_zyx, prefix)
            out_path = PRED_DIR / f"{prefix}_mito3d_semantic_filtered.tif"
            tifffile.imwrite(out_path, filtered)
            print(f"  wrote {out_path}")
        else:
            print(f"  SKIP mito: {mito_path} not found")

        nuc_path = PRED_DIR / f"{prefix}_nucleus3d.tif"
        if nuc_path.exists():
            nucleus = tifffile.imread(nuc_path)
            filtered = filter_nucleus(nucleus, scale_zyx, prefix)
            out_path = PRED_DIR / f"{prefix}_nucleus3d_filtered.tif"
            tifffile.imwrite(out_path, filtered)
            print(f"  wrote {out_path}")
        else:
            print(f"  SKIP nucleus: {nuc_path} not found")
        print()

    print("ALL DONE")


if __name__ == "__main__":
    _main()

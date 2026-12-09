"""
Build one exmseg_data GT folder (image.tif + labels/{mito,nucleus}.tif) from
the current split QuPath z-stack exports (export_semantic_zstack/mitochondria,
export_semantic_zstack/nucleus_native) plus the original raw TIF.

Unlike exmseg's prepare_exmseg_data.py (written for the OLDER combined
mito+nucleus export, one semantic file per slice with values 0=bg/1=mito/
2=nucleus), this reads the two organelles from their own separate exports and
preserves mito's border-aware encoding (0=bg/1=interior/2=border) as-is --
render.py's label_instances() auto-detects and uses it for better instance
separation than a naive binary mask.

Usage:
    python build_exmseg_gt_data.py "<QuPath image name, no extension>"

Example:
    python build_exmseg_gt_data.py "BN_NHSesterStarred_Tom20488_2_Airyscan Processing"
"""
import re
import sys
from pathlib import Path

import numpy as np
import tifffile

from utils import read_imagej_scale, stack_zslice_export

DATA_DIR      = Path(__file__).parent / "data_tom20"
ZSTACK_DIR    = DATA_DIR / "qppjct_nhs_tom20_annotations" / "export_semantic_zstack"
MITO_LABELS   = ZSTACK_DIR / "mitochondria" / "labels"
NUCLEUS_LABELS = ZSTACK_DIR / "nucleus_native" / "labels"
RAW_DIR       = DATA_DIR / "raw-tif"
OUTPUT_DIR    = DATA_DIR / "exmseg_data"


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_raw_channel0(raw_path: Path) -> np.ndarray:
    raw = tifffile.imread(str(raw_path))
    if raw.ndim == 4:      # (Z, C, Y, X)
        return raw[:, 0]
    elif raw.ndim == 3:    # (Z, Y, X) -- already single-channel
        return raw
    raise ValueError(f"Unexpected raw volume shape {raw.shape} for {raw_path.name}")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    sample_name = sys.argv[1]

    raw_path = RAW_DIR / f"{sample_name}.tif"
    if not raw_path.exists():
        sys.exit(f"No raw TIF at {raw_path}")

    mito = stack_zslice_export(MITO_LABELS, sample_name)
    nucleus = stack_zslice_export(NUCLEUS_LABELS, sample_name)
    image = load_raw_channel0(raw_path)

    if not (mito.shape == nucleus.shape == image.shape):
        sys.exit(
            f"Shape mismatch -- mito={mito.shape}  nucleus={nucleus.shape}  "
            f"image={image.shape} (all three must match)"
        )

    print(f"mito values: {np.unique(mito)}  nucleus values: {np.unique(nucleus)}")
    print(f"shape: {image.shape}  mito voxels: {int((mito > 0).sum())}  "
          f"nucleus voxels: {int((nucleus > 0).sum())}")

    slug = slugify(sample_name)
    out_dir = OUTPUT_DIR / slug
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    xy_pixel_um, z_spacing_um = read_imagej_scale(raw_path)
    tifffile.imwrite(
        str(out_dir / "image.tif"), image,
        imagej=True,
        resolution=(1 / xy_pixel_um, 1 / xy_pixel_um),
        metadata={"spacing": z_spacing_um, "unit": "um", "axes": "ZYX"},
    )
    tifffile.imwrite(str(labels_dir / "mito.tif"), mito.astype(np.uint8))
    tifffile.imwrite(str(labels_dir / "nucleus.tif"), nucleus.astype(np.uint8))

    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()

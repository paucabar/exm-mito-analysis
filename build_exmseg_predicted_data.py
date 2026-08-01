"""
Build one exmseg_data folder (image.tif + labels/{mito,mito_instances,nucleus}.tif)
for a sample with no GT annotation, using existing model predictions from
data_tom20/predictions/ instead of a QuPath export. Matches the pattern
already used for nbmp_tom20_2/nbmp_tom20_3 (verified byte-identical to their
source prediction files): mito.tif/mito_instances.tif/nucleus.tif are direct
copies of the prediction files, image.tif is the raw TIF's channel 0.

Usage:
    python build_exmseg_predicted_data.py <QuPath image name, no extension> <prediction prefix>

Example:
    python build_exmseg_predicted_data.py "BN_NHSesterStarred_Tom20488_1_Airyscan Processing" bn1
"""
import re
import sys
from pathlib import Path

import numpy as np
import tifffile

from utils import read_imagej_scale

DATA_DIR   = Path(__file__).parent / "data_tom20"
PRED_DIR   = DATA_DIR / "predictions"
RAW_DIR    = DATA_DIR / "raw-tif"
OUTPUT_DIR = DATA_DIR / "exmseg_data"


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
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    sample_name, pred_prefix = sys.argv[1], sys.argv[2]

    raw_path = RAW_DIR / f"{sample_name}.tif"
    if not raw_path.exists():
        sys.exit(f"No raw TIF at {raw_path}")

    mito_sem_path = PRED_DIR / f"{pred_prefix}_mito3d_semantic.tif"
    mito_inst_path = PRED_DIR / f"{pred_prefix}_mito3d_instances.tif"
    nuc_path = PRED_DIR / f"{pred_prefix}_nucleus3d.tif"
    for p in (mito_sem_path, mito_inst_path, nuc_path):
        if not p.exists():
            sys.exit(f"Missing prediction file: {p}")

    mito_sem = tifffile.imread(str(mito_sem_path))
    mito_inst = tifffile.imread(str(mito_inst_path))
    nucleus = tifffile.imread(str(nuc_path))
    image = load_raw_channel0(raw_path)

    if not (mito_sem.shape == mito_inst.shape == nucleus.shape == image.shape):
        sys.exit(
            f"Shape mismatch -- mito_semantic={mito_sem.shape}  "
            f"mito_instances={mito_inst.shape}  nucleus={nucleus.shape}  "
            f"image={image.shape} (all four must match)"
        )

    print(f"mito_semantic values: {np.unique(mito_sem)}  nucleus values: {np.unique(nucleus)}")
    print(f"shape: {image.shape}  mito instances: {int(mito_inst.max())}  "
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
    tifffile.imwrite(str(labels_dir / "mito.tif"), mito_sem.astype(np.uint8))
    tifffile.imwrite(str(labels_dir / "mito_instances.tif"), mito_inst)
    tifffile.imwrite(str(labels_dir / "nucleus.tif"), nucleus.astype(np.uint8))

    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()

"""Reading and writing image/label volumes.

Data layout expected per sample (``<semantic_dir>/<sample>/``)::

    image.tif           single-channel ZYX volume with ImageJ calibration tags
    labels/mito.tif     uint8 semantic mito mask, border-aware: 0 background, 1 interior, 2 border
    labels/nucleus.tif  uint8 binary nucleus mask

Cell outlines are a QuPath per-z-slice export (``<cell_masks_dir>/<qupath_image>_z###.ome.tif``),
0 = outside any annotated cell, 1, 2, ... = Cell1, Cell2, ...
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import tifffile


def slugify(name: str) -> str:
    """Lower-case, non-alphanumerics collapsed to '_' (QuPath image name -> sample folder name)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_semantic_sample(sample_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``image.tif``, ``labels/mito.tif`` and ``labels/nucleus.tif`` of one sample.

    The mito mask is returned with its raw semantic values (the border value 2 is needed by
    :func:`mitoexm.segmentation.label_instances`); the nucleus mask is cast to bool.
    """
    sample_dir = Path(sample_dir)
    image = tifffile.imread(sample_dir / "image.tif")
    mito_mask = tifffile.imread(sample_dir / "labels" / "mito.tif")
    nucleus_mask = tifffile.imread(sample_dir / "labels" / "nucleus.tif").astype(bool)
    return image, mito_mask, nucleus_mask


def read_imagej_scale(image_path: str | Path) -> tuple[float, float]:
    """Return (xy_pixel_um, z_spacing_um) parsed from ImageJ TIFF metadata.

    Falls back to 1.0 for a missing tag (the pipeline's input checks compare the result
    against the voxel size declared in the config, so a missing tag is caught there).
    """
    with tifffile.TiffFile(image_path) as t:
        meta = t.imagej_metadata or {}
        z_spacing = float(meta.get("spacing", 1.0))
        xy_res_tag = t.pages[0].tags.get("XResolution")
        if xy_res_tag is not None:
            num, den = xy_res_tag.value
            xy_pixel_um = den / num  # pixels/um -> um/pixel
        else:
            xy_pixel_um = 1.0
    return xy_pixel_um, z_spacing


def read_tif_shape(image_path: str | Path) -> tuple[int, ...]:
    """Shape of the first series of a TIFF, without reading the pixel data."""
    with tifffile.TiffFile(image_path) as t:
        return tuple(t.series[0].shape)


def zslice_files(labels_dir: str | Path, prefix: str) -> list[Path]:
    """Sorted ``<prefix>_z###.ome.tif`` files of a QuPath per-slice export."""
    labels_dir = Path(labels_dir)
    slice_re = re.compile(rf"^{re.escape(prefix)}_z(\d+)\.ome\.tif$")
    return sorted(
        (f for f in labels_dir.glob(f"{prefix}_z*.ome.tif") if slice_re.match(f.name)),
        key=lambda f: int(slice_re.match(f.name).group(1)),
    )


def stack_zslice_export(labels_dir: str | Path, prefix: str) -> np.ndarray:
    """Stack a QuPath per-z-slice export (``<prefix>_z###.ome.tif``) into one ZYX volume."""
    slice_files = zslice_files(labels_dir, prefix)
    if not slice_files:
        raise FileNotFoundError(f"No '{prefix}_z###.ome.tif' files found in {labels_dir}")
    return np.stack([tifffile.imread(str(f)) for f in slice_files], axis=0)


def load_raw_channel0(raw_path: str | Path) -> np.ndarray:
    """Channel 0 of a raw ZCYX (or already single-channel ZYX) TIFF export."""
    raw = tifffile.imread(str(raw_path))
    if raw.ndim == 4:      # (Z, C, Y, X)
        return raw[:, 0]
    if raw.ndim == 3:      # (Z, Y, X)
        return raw
    raise ValueError(f"Unexpected raw volume shape {raw.shape} for {Path(raw_path).name}")


def build_semantic_sample(raw_tif: Path, mito_labels_dir: Path, nucleus_labels_dir: Path,
                          qupath_image: str, out_dir: Path) -> dict:
    """Assemble one sample folder (image.tif + labels/{mito,nucleus}.tif) from the raw TIFF and
    the QuPath per-slice mito / nucleus exports. Same logic as the original
    build_exmseg_gt_data.py; returns a small summary dict."""
    mito = stack_zslice_export(mito_labels_dir, qupath_image)
    nucleus = stack_zslice_export(nucleus_labels_dir, qupath_image)
    image = load_raw_channel0(raw_tif)
    if not (mito.shape == nucleus.shape == image.shape):
        raise ValueError(f"Shape mismatch -- mito={mito.shape} nucleus={nucleus.shape} image={image.shape}")
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    xy_pixel_um, z_spacing_um = read_imagej_scale(raw_tif)
    tifffile.imwrite(
        str(out_dir / "image.tif"), image,
        imagej=True,
        resolution=(1 / xy_pixel_um, 1 / xy_pixel_um),
        metadata={"spacing": z_spacing_um, "unit": "um", "axes": "ZYX"},
    )
    tifffile.imwrite(str(labels_dir / "mito.tif"), mito.astype(np.uint8))
    tifffile.imwrite(str(labels_dir / "nucleus.tif"), nucleus.astype(np.uint8))
    return {"shape": image.shape, "mito_values": np.unique(mito).tolist(),
            "nucleus_values": np.unique(nucleus).tolist(), "xy_um": xy_pixel_um, "z_um": z_spacing_um}

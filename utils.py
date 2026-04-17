"""
Utility functions for 3D ExM mitochondria rendering in napari.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import imageio.v3 as iio
import matplotlib.cm as mcm
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops_table


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------

def load_data(
    image_path: str | Path,
    labels_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    image = tifffile.imread(image_path)
    labels = tifffile.imread(labels_path)
    return image, labels


def read_imagej_scale(image_path: str | Path) -> tuple[float, float]:
    """Return (xy_pixel_um, z_spacing_um) parsed from ImageJ TIFF metadata."""
    with tifffile.TiffFile(image_path) as t:
        meta = t.imagej_metadata or {}
        z_spacing = float(meta.get("spacing", 1.0))
        xy_res_tag = t.pages[0].tags.get("XResolution")
        if xy_res_tag is not None:
            num, den = xy_res_tag.value
            xy_pixel_um = den / num  # pixels/µm → µm/pixel
        else:
            xy_pixel_um = 1.0
    return xy_pixel_um, z_spacing


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

_DEFAULT_PROPS = (
    "label",
    "area",                    # volume in µm³ when spacing is supplied
    "axis_major_length",       # µm
    "axis_minor_length",       # µm
    "equivalent_diameter_area",
    "extent",                  # volume / bounding-box volume
    "centroid",
    "bbox",
)


def extract_features(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    extra_props: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Compute per-label morphometric features.

    Passing `spacing` to regionprops_table causes `area` to be returned
    as physical volume (µm³) and all lengths in µm.
    """
    props_to_compute = list(_DEFAULT_PROPS) + list(extra_props or [])
    raw = regionprops_table(labels, spacing=scale_zyx, properties=props_to_compute)
    df = pd.DataFrame(raw)
    df.rename(columns={"area": "volume_um3"}, inplace=True)
    df["elongation"] = (
        df["axis_major_length"] / df["axis_minor_length"].clip(lower=1e-9)
    )
    return df


# ---------------------------------------------------------------------------
# Colormap volume builder
# ---------------------------------------------------------------------------

def build_feature_volume(
    labels: np.ndarray,
    label_values: pd.Series | dict,
) -> np.ndarray:
    """
    Return a float32 volume where each label voxel holds that label's feature value.

    Uses a lookup-table approach (O(n_voxels)) rather than per-label masking.

    Parameters
    ----------
    labels :
        Integer label array (background = 0).
    label_values :
        Mapping from label id (int) to float value.
        Pass a pd.Series indexed by label id or a plain dict.
    """
    max_label = int(labels.max())
    lut = np.zeros(max_label + 1, dtype=np.float32)
    items = label_values.items() if hasattr(label_values, "items") else label_values
    for lid, val in items:
        lid = int(lid)
        if 0 < lid <= max_label:
            lut[lid] = float(val)
    return lut[labels]


# ---------------------------------------------------------------------------
# Per-label color mapping
# ---------------------------------------------------------------------------

def feature_label_colors(
    features: pd.DataFrame,
    feature_col: str,
    label_col: str = "label",
    colormap: str = "magma",
) -> dict:
    """
    Return a {label_id: (r, g, b, a)} dict for use with napari Labels layers.

    Values are normalised to [0, 1] across the observed feature range before
    mapping to the colormap, so every label gets a visually distinct colour.
    Background (label 0) is not included — napari renders it as transparent.
    """
    vals = features[feature_col].values.astype(float)
    ids  = features[label_col].values.astype(int)
    norm = mcolors.Normalize(vmin=vals.min(), vmax=vals.max())
    cmap = mcm.get_cmap(colormap)
    return {int(lid): cmap(norm(v)) for lid, v in zip(ids, vals)}


def transparent_colormap(base_name: str):
    """
    Return a napari Colormap based on *base_name* where the first entry
    (value = 0) is fully transparent.

    With contrast_limits=(0, fg_max) this makes zero-valued background pixels
    invisible while all non-zero feature values get a clearly visible colour.
    """
    from napari.utils.colormaps import Colormap

    colors = mcm.get_cmap(base_name)(np.linspace(0, 1, 256))
    colors[0, 3] = 0.0  # alpha = 0 for the first colour → transparent background
    return Colormap(colors=colors, name=f"{base_name}_t")


# ---------------------------------------------------------------------------
# Napari rendering helpers
# ---------------------------------------------------------------------------

def save_screenshot(
    viewer,
    path: str | Path,
    camera_angles: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """
    Save a napari screenshot to *path*.

    Parameters
    ----------
    camera_angles :
        (tilt, elevation, azimuth) in degrees.
        If None, uses the current camera angles.
    """
    if camera_angles is not None:
        viewer.camera.angles = camera_angles
    frame = viewer.screenshot(canvas_only=True)
    iio.imwrite(path, frame)
    return frame


def make_rotation_animation(
    viewer,
    path: str | Path,
    n_frames: int = 120,
    elevation: float = -20.0,
    tilt: float = 0.0,
    fps: int = 24,
) -> None:
    """
    Record a full 360° azimuth rotation and write a GIF or MP4.

    Output format is inferred from the file extension.
    """
    frames = []
    for azimuth in np.linspace(0, 360, n_frames, endpoint=False):
        viewer.camera.angles = (tilt, elevation, float(azimuth))
        frames.append(viewer.screenshot(canvas_only=True))
    _write_animation(frames, Path(path), fps)
    print(f"Rotation animation → {path}")


def make_story_animation(
    viewer,
    steps: list[tuple[list[str], int]],
    path: str | Path,
    fps: int = 12,
) -> None:
    """
    Cycle through layer-visibility states and record frames.

    Parameters
    ----------
    steps :
        List of (visible_layer_names, n_frames).
        Layers not listed in visible_layer_names are hidden for that step.
    path :
        Output file (.gif or .mp4).
    """
    saved_visibility = {layer.name: layer.visible for layer in viewer.layers}
    frames = []

    for visible_names, n_frames in steps:
        for layer in viewer.layers:
            layer.visible = layer.name in visible_names
        for _ in range(n_frames):
            frames.append(viewer.screenshot(canvas_only=True))

    # Restore original visibility
    for layer in viewer.layers:
        layer.visible = saved_visibility[layer.name]

    _write_animation(frames, Path(path), fps)
    print(f"Story animation → {path}")


def _write_animation(frames: list[np.ndarray], path: Path, fps: int) -> None:
    suffix = path.suffix.lower()
    if suffix == ".gif":
        iio.imwrite(path, frames, loop=0, fps=fps)
    elif suffix in (".mp4", ".avi", ".mov"):
        iio.imwrite(path, frames, fps=fps, codec="libx264")
    else:
        iio.imwrite(path, frames, fps=fps)

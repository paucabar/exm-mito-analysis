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
from skimage.measure import label as connected_components
from skimage.measure import regionprops_table
from skimage.morphology import skeletonize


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


def load_semantic_sample(sample_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load a sample exported by ``data_tom20/prepare_exmseg_data.py``:
    ``image.tif`` + ``labels/mito.tif`` + ``labels/nucleus.tif`` (binary masks,
    not instance labels — mitochondria need connected-component labelling
    before per-object feature extraction).
    """
    sample_dir = Path(sample_dir)
    image = tifffile.imread(sample_dir / "image.tif")
    mito_mask = tifffile.imread(sample_dir / "labels" / "mito.tif").astype(bool)
    nucleus_mask = tifffile.imread(sample_dir / "labels" / "nucleus.tif").astype(bool)
    return image, mito_mask, nucleus_mask


def label_instances(mask: np.ndarray) -> np.ndarray:
    """Connected-component labelling — turns a binary organelle mask into per-object instance labels."""
    return connected_components(mask)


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
# Skeleton feature extraction
# ---------------------------------------------------------------------------

def extract_skeleton_features(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    min_branch_um: float = 0.0,
    xy_downsample: int = 1,
) -> pd.DataFrame:
    """
    Compute per-label skeleton morphometrics using Lee skeletonization + skan.

    If *xy_downsample* > 1, each per-label crop is downsampled in XY by that
    factor (nearest-neighbour) before skeletonisation. The scale passed to skan
    is adjusted accordingly so branch lengths are still returned in physical µm.
    Downsampling reduces overbranching on irregular surfaces without affecting
    the output units.

    Short endpoint branches (types 1 and 2) shorter than *min_branch_um* are
    pruned before computing statistics.

    Returns a DataFrame with columns:
        label, skeleton_length_um, n_branches,
        mean_branch_length_um, max_branch_length_um
    Labels that fail skeletonization are returned with NaN values.
    """
    scale_skel = (
        scale_zyx[0],
        scale_zyx[1] * xy_downsample,
        scale_zyx[2] * xy_downsample,
    ) if xy_downsample > 1 else scale_zyx

    records = []
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    for lid in label_ids:
        mask = labels == lid

        # Crop to bounding box + 1-voxel padding (avoids border skeletonisation artefacts)
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(mask.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        crop = mask[slices]

        if xy_downsample > 1:
            crop = crop[:, ::xy_downsample, ::xy_downsample]

        skel = skeletonize(crop)
        if not skel.any():
            records.append(_empty_skel_record(lid))
            continue

        try:
            import skan
            skel_obj = skan.Skeleton(skel, spacing=scale_skel)
            summary = skan.summarize(skel_obj)
        except Exception:
            records.append(_empty_skel_record(lid))
            continue

        if len(summary) == 0:
            records.append(_empty_skel_record(lid))
            continue

        # Prune short endpoint branches to reduce overbranching noise
        if min_branch_um > 0:
            is_endpoint = summary["branch-type"].isin([1, 2])
            summary = summary[~is_endpoint | (summary["branch-distance"] >= min_branch_um)]

        if len(summary) == 0:
            records.append(_empty_skel_record(lid))
            continue

        dist = summary["branch-distance"]
        records.append({
            "label":                  lid,
            "skeleton_length_um":     float(dist.sum()),
            "n_branches":             int(len(dist)),
            "mean_branch_length_um":  float(dist.mean()),
            "max_branch_length_um":   float(dist.max()),
        })

    return pd.DataFrame(records)


def _empty_skel_record(lid: int) -> dict:
    return {
        "label":                  lid,
        "skeleton_length_um":     float("nan"),
        "n_branches":             float("nan"),
        "mean_branch_length_um":  float("nan"),
        "max_branch_length_um":   float("nan"),
    }


def build_skeleton_volume(
    labels: np.ndarray,
    min_branch_um: float = 0.0,
    scale_zyx: tuple[float, float, float] | None = None,
    xy_downsample: int = 1,
) -> np.ndarray:
    """
    Return a boolean skeleton volume in downsampled XY space.

    If *xy_downsample* > 1, labels are downsampled in XY before skeletonisation
    and the output shape is (Z, Y//xy_downsample, X//xy_downsample). Add this
    volume to napari with scale=(sz, sy*D, sx*D) so it displays at the correct
    physical size.
    """
    scale_skel = (
        scale_zyx[0],
        scale_zyx[1] * xy_downsample,
        scale_zyx[2] * xy_downsample,
    ) if (scale_zyx is not None and xy_downsample > 1) else scale_zyx

    labels_work = labels[:, ::xy_downsample, ::xy_downsample] if xy_downsample > 1 else labels
    out = np.zeros(labels_work.shape, dtype=bool)
    label_ids = np.unique(labels_work)
    label_ids = label_ids[label_ids > 0]

    do_prune = min_branch_um > 0 and scale_skel is not None

    for lid in label_ids:
        mask = labels_work == lid
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(labels_work.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        crop = mask[slices]

        skel = skeletonize(crop)
        if not skel.any():
            continue

        if do_prune:
            try:
                import skan
                skel_obj = skan.Skeleton(skel, spacing=scale_skel)
                summary = skan.summarize(skel_obj)
                is_endpoint = summary["branch-type"].isin([1, 2])
                to_remove = summary[is_endpoint & (summary["branch-distance"] < min_branch_um)]
                for _, row in to_remove.iterrows():
                    path_coords = skel_obj.path_coordinates(int(row["skeleton-id"]))
                    for c in path_coords.astype(int):
                        skel[tuple(c)] = False
            except Exception:
                pass

        out[slices] |= skel

    return out


# ---------------------------------------------------------------------------
# Multi-organelle semantic volume
# ---------------------------------------------------------------------------

def build_semantic_volume(
    organelle_masks: list[tuple[np.ndarray, int]],
) -> np.ndarray:
    """
    Build an integer label volume where each organelle type has a fixed semantic value.

    Parameters
    ----------
    organelle_masks :
        List of (mask_array, semantic_value) pairs. Masks are applied in order;
        later entries overwrite earlier ones where they overlap.
    """
    shape = organelle_masks[0][0].shape
    out = np.zeros(shape, dtype=np.uint8)
    for mask, value in organelle_masks:
        out[mask.astype(bool)] = value
    return out


def compute_nucleus_distances(
    labels: np.ndarray,
    nucleus_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
) -> pd.DataFrame:
    """
    Compute the minimum surface distance from each label to the nucleus.

    Uses EDT on the inverted nucleus mask so every voxel outside the nucleus
    holds its distance to the nearest nucleus surface voxel. Per-label minimum
    is the closest point of that mitochondrion to the nucleus surface.

    Returns a DataFrame with columns: label, dist_to_nucleus_um.
    """
    from scipy.ndimage import distance_transform_edt

    dist_map = distance_transform_edt(
        ~nucleus_mask.astype(bool), sampling=scale_zyx
    )

    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    records = [
        {"label": int(lid), "dist_to_nucleus_um": float(dist_map[labels == lid].min())}
        for lid in label_ids
    ]
    return pd.DataFrame(records)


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


def save_colorbar(
    path: str | Path,
    vmin: float,
    vmax: float,
    cmap_name: str,
    feature_label: str,
    figsize: tuple[float, float] = (0.6, 3.0),
) -> None:
    """Save a standalone vertical colorbar as a PNG."""
    import matplotlib.pyplot as plt
    from matplotlib.colorbar import ColorbarBase

    fig, ax = plt.subplots(figsize=figsize)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cb = ColorbarBase(ax, cmap=mcm.get_cmap(cmap_name), norm=norm, orientation="vertical")
    cb.set_label(feature_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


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
    azimuth: float = 45.0,
    tilt: float = 0.0,
    fps: int = 24,
    sweep_axis: str = "azimuth",
) -> None:
    """
    Record a full 360° rotation and write a GIF or MP4.

    Parameters
    ----------
    sweep_axis :
        ``"azimuth"`` (default) — turntable rotation around the vertical axis.
        ``"elevation"`` — rolls over the top/bottom, sweeping the vertical angle.
        The complementary angle is held fixed at its parameter value.
    azimuth :
        Fixed azimuth (degrees) used when sweep_axis="elevation".
    elevation :
        Fixed elevation (degrees) used when sweep_axis="azimuth".

    Output format is inferred from the file extension.
    """
    frames = []
    angles = np.linspace(0, 360, n_frames, endpoint=False)
    for angle in angles:
        if sweep_axis == "elevation":
            viewer.camera.angles = (tilt, float(angle), azimuth)
        else:
            viewer.camera.angles = (tilt, elevation, float(angle))
        frames.append(viewer.screenshot(canvas_only=True))
    _write_animation(frames, Path(path), fps)
    print(f"Rotation animation ({sweep_axis} sweep) → {path}")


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

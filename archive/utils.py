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
from skimage.measure import block_reduce
from skimage.measure import label as connected_components
from skimage.measure import mesh_surface_area, marching_cubes
from skimage.measure import regionprops, regionprops_table
from skimage.morphology import skeletonize
from skimage.segmentation import watershed


def check_memory_safety(limit_gb: float | None) -> None:
    """
    Raise MemoryError if the current process's resident memory exceeds
    limit_gb. `limit_gb=None` disables the check entirely.

    Added after a real near-crash: napari/vispy rendering of a ~240M-voxel
    cell crop (a bounding box that was nearly the whole image frame) drove
    resident memory from ~9GB to ~52GB within a few minutes, on a 63GB
    machine, during the screenshot/rotation stages -- close enough to a full
    system OOM to warrant killing the process. The exact mechanism wasn't
    reproducible in isolation at moderate synthetic scale (tested: repeated
    screenshot() calls, repeated layer.data reassignment, camera rotation,
    and a 1500-unique-instance Labels layer -- none leaked), so rather than
    keep guessing, long screenshot/rotation/story loops call this every frame
    to abort cleanly with a clear message well before the OS itself runs out
    of memory.
    """
    if limit_gb is None:
        return
    import psutil
    mem_gb = psutil.Process().memory_info().rss / 1e9
    if mem_gb > limit_gb:
        raise MemoryError(
            f"Resident memory {mem_gb:.1f} GB exceeded safety limit {limit_gb:.1f} GB "
            "-- aborting before the system runs out of RAM."
        )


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
    ``image.tif`` + ``labels/mito.tif`` + ``labels/nucleus.tif``.

    ``mito_mask`` is returned as its raw semantic values (uint8), NOT bool-cast
    — a plain binary export only ever contains {0, 1} so downstream code that
    treats it as boolean is unaffected, but a border-aware mito export (values
    {0, 1, 2} = background/interior/border) needs the border value preserved
    for ``label_instances(..., has_border=True)`` to work. ``nucleus_mask`` has
    no border concept and is bool-cast as before.
    """
    sample_dir = Path(sample_dir)
    image = tifffile.imread(sample_dir / "image.tif")
    mito_mask = tifffile.imread(sample_dir / "labels" / "mito.tif")
    nucleus_mask = tifffile.imread(sample_dir / "labels" / "nucleus.tif").astype(bool)
    return image, mito_mask, nucleus_mask


def label_instances(semantic: np.ndarray, has_border: bool = False) -> np.ndarray:
    """Connected-component labelling — turns a semantic organelle mask into per-object instance labels.

    has_border=False (default): plain CC on `semantic` treated as a binary
    mask (any nonzero = foreground) — unchanged behaviour for a plain binary
    mito/nucleus mask.

    has_border=True: `semantic` must use the exmseg2d value convention
    (1=interior, 2=border). CC runs on the interior-only mask — this is what
    actually separates touching/adjacent organelles, since their shared
    border (drawn centered on the true annotation edge) creates a real pixel
    gap between interiors that a naive CC on the whole mask would merge
    across. Border pixels are then reclaimed via watershed expansion of the
    CC-labeled interior seeds into interior+border, so final masks aren't
    artificially eroded by the border's removal.

    Logic duplicated from `exmseg2d/exmseg2d/utils/instantiation.py`
    (dimension-agnostic — already proven correct on full 3D volumes, not just
    2D slices) rather than adding an exmseg2d package dependency here.
    """
    if not has_border:
        return connected_components(semantic > 0)

    interior_mask = semantic == 1
    border_mask = semantic == 2

    seeds = connected_components(interior_mask)
    if seeds.max() == 0:
        return seeds  # nothing detected at all

    reclaim_mask = interior_mask | border_mask
    return watershed(np.zeros_like(seeds, dtype=np.float32), markers=seeds, mask=reclaim_mask)


def filter_nucleus_by_volume(
    nucleus_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
    min_volume_um3: float,
    min_solidity: float | None = 0.7,
) -> np.ndarray:
    """
    Remove noise blobs from a binary nucleus prediction, keeping only
    connected components at or above `min_volume_um3` AND (if `min_solidity`
    is set) `min_solidity`.

    Unlike mito, nuclei aren't expected to touch, so this is a plain CC (no
    border/reclaim logic). Calibrated against real ground-truth nucleus
    annotations (2026-07-26): the smallest real nucleus across 3 annotated
    volumes was 2.41M voxels with solidity >=0.767, while segmentation-noise
    blobs observed in real predictions topped out at 122K voxels (solidity
    <=0.702) -- a ~20x volume gap and a clean solidity gap. `min_volume_um3`
    should sit well below the smallest known real value (favouring false
    positives over false negatives, per instruction) but above the largest
    observed noise blob.

    Solidity (volume / convex-hull volume) is a good second, independent
    signal: cutting a real (roughly ellipsoidal, convex) nucleus at the image
    edge still leaves a convex -- i.e. high-solidity -- partial shape, so a
    genuine nucleus that's only partially in frame is NOT penalised by this,
    while irregular noise blobs are. Solidity is only computed for candidates
    that already clear the volume floor (convex-hull computation is
    expensive on large 3D objects), so this stays fast even though real
    nucleus counts are typically just 1-3 per volume.
    """
    labels = connected_components(nucleus_mask)
    if labels.max() == 0:
        return nucleus_mask
    voxel_volume_um3 = scale_zyx[0] * scale_zyx[1] * scale_zyx[2]
    sizes = np.bincount(labels.ravel())
    keep = np.zeros(labels.max() + 1, dtype=bool)
    keep[1:] = sizes[1:] * voxel_volume_um3 >= min_volume_um3

    if min_solidity is not None:
        for region in regionprops(labels):
            if keep[region.label] and region.solidity < min_solidity:
                keep[region.label] = False

    return keep[labels]


def stack_zslice_export(labels_dir: str | Path, sample_name: str) -> np.ndarray:
    """
    Stack a QuPath per-Z-slice semantic export (e.g. from
    export_semantic_labels_cells.groovy) into one 3D volume.

    Expects files named "<sample_name>_z###.ome.tif" in labels_dir, sorted by
    the zero-padded slice index. Same convention used throughout this project
    (prepare_exmseg_data.py, exmseg's prepare_organelle_zstack_data.py).
    """
    import re

    labels_dir = Path(labels_dir)
    slice_re = re.compile(rf"^{re.escape(sample_name)}_z(\d+)\.ome\.tif$")
    slice_files = sorted(
        (f for f in labels_dir.glob(f"{sample_name}_z*.ome.tif") if slice_re.match(f.name)),
        key=lambda f: int(slice_re.match(f.name).group(1)),
    )
    if not slice_files:
        raise FileNotFoundError(f"No '{sample_name}_z###.ome.tif' files found in {labels_dir}")
    return np.stack([tifffile.imread(str(f)) for f in slice_files], axis=0)


def assign_instances_to_cells(
    instance_labels: np.ndarray,
    cell_mask: np.ndarray,
) -> tuple[np.ndarray, dict[int, int]]:
    """
    Filter an instance-labeled organelle volume (mito or nucleus) down to
    instances that mostly belong to an annotated "valid cell" region.

    `cell_mask` uses the export_semantic_labels_cells.groovy convention:
    0 = background/not inside any annotated cell, 1/2/3/... = Cell1/Cell2/...
    For each organelle instance, finds which cell_mask value it overlaps the
    MOST (by voxel count) -- if that's 0 (i.e. the instance mostly sits
    outside any annotated cell, e.g. a stray/invalid cell or background
    noise), the instance is dropped entirely rather than kept. This is a
    majority-overlap rule specifically so an imprecise/loose cell outline
    doesn't fragment a real organelle that just barely peeks over its edge --
    only the DOMINANT membership matters, not exact containment.

    Returns
    -------
    filtered : instance-labeled volume, same IDs as `instance_labels`, with
               every instance whose majority overlap is background zeroed out.
    cell_of  : {instance_id: cell_value} for every instance that WAS kept.
               Not used for filtering itself, but this is the per-instance
               cell membership needed for later per-cell spatial metrics.
    """
    n_cells = int(cell_mask.max()) + 1  # +1 to include background (value 0)
    max_instance = int(instance_labels.max())
    if max_instance == 0:
        return instance_labels, {}

    combined_idx = instance_labels.ravel().astype(np.int64) * n_cells + cell_mask.ravel().astype(np.int64)
    joint_counts = np.bincount(combined_idx, minlength=(max_instance + 1) * n_cells)
    joint_counts = joint_counts.reshape(max_instance + 1, n_cells)

    best_cell_per_instance = joint_counts.argmax(axis=1)

    keep_lut = np.ones(max_instance + 1, dtype=bool)
    cell_of = {}
    for iid in range(1, max_instance + 1):
        if joint_counts[iid].sum() == 0:
            continue  # this instance id doesn't actually occur
        best_cell = int(best_cell_per_instance[iid])
        if best_cell == 0:
            keep_lut[iid] = False
        else:
            cell_of[iid] = best_cell

    filtered = np.where(keep_lut[instance_labels], instance_labels, 0)
    return filtered, cell_of


def check_cell_connectivity(cell_mask: np.ndarray) -> dict[int, list[int]]:
    """
    QC check: each annotated Cell1/Cell2/... region should be a single
    connected 3D component (checked at the volume level, not per-2D-slice --
    a cell can look disconnected in one slice but still be one continuous 3D
    object). A cell that splits into multiple components is most likely an
    annotation error (e.g. a stray ROI not actually joined to the main cell
    body across Z), not a real biological structure.

    Read-only -- does not modify or auto-correct anything, since the actual
    fix belongs in QuPath.

    Returns {cell_value: [fragment sizes in voxels, largest first]} for every
    cell that has more than one fragment. An empty dict means everything's
    fine.
    """
    problems = {}
    for cell_value in range(1, int(cell_mask.max()) + 1):
        labels = connected_components(cell_mask == cell_value)
        if labels.max() > 1:
            sizes = np.bincount(labels.ravel())[1:]
            problems[cell_value] = sorted(sizes.tolist(), reverse=True)
    return problems


def check_one_nucleus_per_cell(nucleus_mask: np.ndarray, cell_mask: np.ndarray) -> dict[int, int]:
    """
    QC check: each annotated cell is expected to contain exactly one nucleus.

    Instantiates `nucleus_mask` into per-object IDs (plain CC, no border --
    same as filter_nucleus_by_volume's internal step) and assigns each to a
    cell via assign_instances_to_cells' majority-overlap rule, then counts
    nuclei per cell.

    Returns {cell_value: n_nuclei} for every cell where that count isn't
    exactly 1 (0 = no nucleus found inside it, >1 = multiple/oversegmented).
    An empty dict means every cell has exactly one nucleus.
    """
    nucleus_instances = connected_components(nucleus_mask)
    _, cell_of = assign_instances_to_cells(nucleus_instances, cell_mask)

    counts = {}
    for cell_value in cell_of.values():
        counts[cell_value] = counts.get(cell_value, 0) + 1

    return {
        cell_value: counts.get(cell_value, 0)
        for cell_value in range(1, int(cell_mask.max()) + 1)
        if counts.get(cell_value, 0) != 1
    }


def clean_cell_mask_fragments(cell_mask: np.ndarray, min_voxels: int = 1000) -> np.ndarray:
    """
    Zero out tiny disconnected fragments of each annotated Cell1/Cell2/...
    region -- leftover stray-pixel/ROI-vertex artifacts from QuPath polygon
    editing, not real structures (observed in practice: 2-8 voxel single-Z-
    slice specks sitting next to 20-50 MILLION-voxel real cell bodies).

    For each cell value, the LARGEST 3D-connected fragment is always kept.
    Any other fragment strictly smaller than `min_voxels` is dropped. A
    fragment at or above `min_voxels` is left untouched (NOT auto-dropped),
    so a genuine annotation error of meaningful size -- like the real,
    since-manually-fixed 81,376-voxel stray region once found on
    nbmp_tom20_2 -- still surfaces via check_cell_connectivity() for manual
    review instead of being silently swept away by too generous a threshold.
    The default sits with >100x margin above the largest observed noise
    fragment (8 voxels) and >80x margin below that known real bug's size.
    """
    cleaned = cell_mask.copy()
    for cell_value in range(1, int(cell_mask.max()) + 1):
        labels = connected_components(cell_mask == cell_value)
        if labels.max() <= 1:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0  # ignore background
        largest_fragment = int(sizes.argmax())
        for fragment_id in range(1, int(labels.max()) + 1):
            if fragment_id == largest_fragment or sizes[fragment_id] >= min_voxels:
                continue
            cleaned[labels == fragment_id] = 0
            print(f"clean_cell_mask_fragments: dropped {int(sizes[fragment_id])}-voxel stray "
                  f"fragment from Cell{cell_value}")
    return cleaned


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
    "inertia_tensor_eigvals",  # 3 eigenvalues, descending -- used to recover the MIDDLE axis (see below)
    "solidity",                # volume / convex-hull volume
    "euler_number",            # topology/branching (holes+loops), also a skeleton-free fallback signal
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
    # `elongation` (major/minor only) conflates two very different 3D shapes:
    # a rod (prolate: major >> middle ~ minor) and a flattened disc (oblate:
    # major ~ middle >> minor) can have the SAME major/minor ratio. Verified
    # on real split mito data (2026-08-01): these objects are overwhelmingly
    # disc-like, not rod-like (median major/middle ~1.1, i.e. major~middle),
    # so `elongation` here is really tracking flatness, not tubular length --
    # kept only for backward comparison, not trusted as "how rod-shaped".
    df["elongation"] = (
        df["axis_major_length"] / df["axis_minor_length"].clip(lower=1e-9)
    )
    # Proper 3-axis (Zingg-style) shape decomposition: recover the MIDDLE
    # axis length from the same 3 inertia-tensor eigenvalues skimage itself
    # uses for axis_major_length/axis_minor_length (s1>=s2>=s3 eigenvalues,
    # semi-axes a>=b>=c: a=sqrt(10*(s1+s2-s3)), b=sqrt(10*(s1-s2+s3)),
    # c=sqrt(10*(-s1+s2+s3)) -- see skimage.measure._regionprops.
    # _inertia_eigvals_to_axes_lengths_3D). skimage exposes a and c by name
    # but not b -- computed here the identical way for unit/scale consistency.
    s1, s2, s3 = df["inertia_tensor_eigvals-0"], df["inertia_tensor_eigvals-1"], df["inertia_tensor_eigvals-2"]
    df["axis_middle_length"] = np.sqrt((10 * (s1 - s2 + s3)).clip(lower=0))
    # elongation_index: major/middle -- how rod-like (prolate) the object
    # actually is, independent of flatness. High only when the object has
    # ONE genuinely long axis, not two.
    df["elongation_index"] = df["axis_major_length"] / df["axis_middle_length"].clip(lower=1e-9)
    # flatness_index: middle/minor -- how disc-like (oblate) the object is.
    # High when two axes are similar and long relative to the third.
    df["flatness_index"] = df["axis_middle_length"] / df["axis_minor_length"].clip(lower=1e-9)
    df.drop(columns=["inertia_tensor_eigvals-0", "inertia_tensor_eigvals-1", "inertia_tensor_eigvals-2"], inplace=True)
    # Solidity (volume/convex-hull-volume) can mathematically never exceed 1 --
    # a degenerate convex hull (e.g. a genuinely single-Z-slice-thick object,
    # whose points are coplanar so the 3D hull has ~zero volume) can make
    # skimage's regionprops return inf. Clip rather than let that propagate
    # into feature volumes/plots (np.clip correctly caps inf to the bound).
    df["solidity"] = df["solidity"].clip(upper=1.0)
    return df


def compute_sphericity(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    min_volume_um3: float = 0.0,
) -> pd.DataFrame:
    """
    3D equivalent of circularity (Wadell's sphericity):
    pi^(1/3) * (6V)^(2/3) / A, where V is volume and A is surface area
    (computed via marching_cubes + mesh_surface_area on each object's own
    crop, since surface area isn't a built-in regionprops property in 3D).

    Verified on synthetic shapes: a voxelized sphere scores ~0.92 (close to
    the ideal 1.0 -- the gap is expected discretization error, not a bug),
    an elongated rod scores ~0.54 (correctly much lower).

    Objects at/below `min_volume_um3` are skipped -- too few voxels for a
    meaningful surface mesh -- and returned with sphericity=0,
    has_sphericity=False rather than NaN, so they aren't silently dropped
    from downstream multi-column analyses (same policy as
    extract_skeleton_features's has_skeleton).

    Returns a DataFrame with columns: label, sphericity, has_sphericity.
    """
    voxel_volume_um3 = scale_zyx[0] * scale_zyx[1] * scale_zyx[2]
    records = []
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    for lid in label_ids:
        mask = labels == lid
        volume_um3 = int(mask.sum()) * voxel_volume_um3
        if volume_um3 <= min_volume_um3:
            records.append({"label": lid, "sphericity": 0.0, "has_sphericity": False})
            continue

        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(mask.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        crop = mask[slices]

        try:
            verts, faces, _, _ = marching_cubes(crop.astype(np.uint8), level=0.5, spacing=scale_zyx)
            area = mesh_surface_area(verts, faces)
            if area <= 0:
                raise ValueError("degenerate mesh")
            sph = (np.pi ** (1 / 3)) * ((6 * volume_um3) ** (2 / 3)) / area
            records.append({"label": lid, "sphericity": float(sph), "has_sphericity": True})
        except Exception:
            records.append({"label": lid, "sphericity": 0.0, "has_sphericity": False})

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Skeleton feature extraction
# ---------------------------------------------------------------------------

def _skeletonize_and_summarize(crop: np.ndarray, scale: tuple, min_branch_um: float):
    """Skeletonize one object's crop and return skan's branch summary, or None
    if skeletonization/summarization didn't produce anything usable."""
    skel = skeletonize(crop)
    if not skel.any():
        return None
    try:
        import skan
        skel_obj = skan.Skeleton(skel, spacing=scale)
        summary = skan.summarize(skel_obj)
    except Exception:
        return None
    if len(summary) == 0:
        return None
    if min_branch_um > 0:
        is_endpoint = summary["branch-type"].isin([1, 2])
        summary = summary[~is_endpoint | (summary["branch-distance"] >= min_branch_um)]
    return summary if len(summary) > 0 else None


def extract_skeleton_features(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    min_branch_um: float = 0.0,
    xy_downsample: int = 1,
) -> pd.DataFrame:
    """
    Compute per-label skeleton morphometrics using Lee skeletonization + skan.

    If *xy_downsample* > 1, each per-label crop is first tried downsampled in
    XY by that factor (reduces overbranching noise on large objects' irregular
    surfaces). If that produces no usable skeleton -- which happens for objects
    whose native size is already close to the downsample factor (verified: a
    mito with a ~20-22px native minor axis can collapse to a 1-6 voxel skeleton
    at 4x downsample, too few for skan to report any branches) -- falls back to
    skeletonizing that SAME object at native resolution instead of losing it.

    Short endpoint branches (types 1 and 2) shorter than *min_branch_um* are
    pruned before computing statistics.

    Returns a DataFrame with columns:
        label, skeleton_length_um, n_branches, mean_branch_length_um,
        max_branch_length_um, has_skeleton
    Labels where no skeleton could be extracted even at native resolution get
    0 (not NaN) for the length/branch columns -- so they aren't silently
    dropped by downstream code that might dropna() -- with has_skeleton=False
    marking them as genuinely absent rather than zero-length.
    """
    scale_ds = (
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

        summary = None
        if xy_downsample > 1:
            summary = _skeletonize_and_summarize(crop[:, ::xy_downsample, ::xy_downsample], scale_ds, min_branch_um)
        if summary is None:
            summary = _skeletonize_and_summarize(crop, scale_zyx, min_branch_um)

        if summary is None:
            records.append(_empty_skel_record(lid))
            continue

        dist = summary["branch-distance"]
        records.append({
            "label":                  lid,
            "skeleton_length_um":     float(dist.sum()),
            "n_branches":             int(len(dist)),
            "mean_branch_length_um":  float(dist.mean()),
            "max_branch_length_um":   float(dist.max()),
            "has_skeleton":           True,
        })

    return pd.DataFrame(records)


def _empty_skel_record(lid: int) -> dict:
    return {
        "label":                  lid,
        "skeleton_length_um":     0.0,
        "n_branches":             0,
        "mean_branch_length_um":  0.0,
        "max_branch_length_um":   0.0,
        "has_skeleton":           False,
    }


def build_skeleton_volume(
    labels: np.ndarray,
    min_branch_um: float = 0.0,
    scale_zyx: tuple[float, float, float] | None = None,
    xy_downsample: int = 1,
) -> np.ndarray:
    """
    Return a boolean skeleton volume in downsampled XY space.

    If *xy_downsample* > 1, the output shape is (Z, Y//xy_downsample,
    X//xy_downsample) -- add this volume to napari with
    scale=(sz, sy*D, sx*D) so it displays at the correct physical size.

    Each object is skeletonized at NATIVE resolution (not downsampled first)
    then the resulting boolean skeleton is downsampled via block-max-reduce
    for placement in the shared output grid -- max-pooling a thin skeleton
    survives downsampling, whereas downsampling the raw mask before
    skeletonizing (the previous approach) silently produced an empty result
    for objects whose native size is already close to the downsample factor
    (same root cause fixed in extract_skeleton_features). This is strictly
    more accurate for every object, not just small ones, since it never
    throws away shape information before extracting the skeleton.
    """
    out_shape = (
        labels.shape[0], labels.shape[1] // xy_downsample, labels.shape[2] // xy_downsample
    ) if xy_downsample > 1 else labels.shape
    out = np.zeros(out_shape, dtype=bool)
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    do_prune = min_branch_um > 0 and scale_zyx is not None

    for lid in label_ids:
        mask = labels == lid
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(labels.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        crop = mask[slices]

        skel = skeletonize(crop)
        if not skel.any():
            continue

        if do_prune:
            try:
                import skan
                skel_obj = skan.Skeleton(skel, spacing=scale_zyx)
                summary = skan.summarize(skel_obj)
                is_endpoint = summary["branch-type"].isin([1, 2])
                to_remove = summary[is_endpoint & (summary["branch-distance"] < min_branch_um)]
                for _, row in to_remove.iterrows():
                    path_coords = skel_obj.path_coordinates(int(row["skeleton-id"]))
                    for c in path_coords.astype(int):
                        skel[tuple(c)] = False
            except Exception:
                pass

        if xy_downsample > 1:
            pad_y = (-skel.shape[1]) % xy_downsample
            pad_x = (-skel.shape[2]) % xy_downsample
            skel_padded = np.pad(skel, ((0, 0), (0, pad_y), (0, pad_x)))
            skel_small = block_reduce(skel_padded, (1, xy_downsample, xy_downsample), np.max)
            z0, y0, x0 = int(lo[0]), int(lo[1]) // xy_downsample, int(lo[2]) // xy_downsample
            z1 = min(z0 + skel_small.shape[0], out.shape[0])
            y1 = min(y0 + skel_small.shape[1], out.shape[1])
            x1 = min(x0 + skel_small.shape[2], out.shape[2])
            out[z0:z1, y0:y1, x0:x1] |= skel_small[:z1 - z0, :y1 - y0, :x1 - x0]
        else:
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


def compute_membrane_distances(
    labels: np.ndarray,
    cell_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
) -> pd.DataFrame:
    """
    Compute the minimum distance from each label (mito instance) to the
    nearest edge of its own cell.

    Unlike compute_nucleus_distances (mito sits OUTSIDE the nucleus, looking
    in -- EDT on the inverted mask), mito sits INSIDE the cell, looking out --
    so this uses distance_transform_edt directly on `cell_mask` (NOT
    inverted): for every voxel inside the cell, this gives its distance to
    the nearest voxel outside it (the membrane/edge). Per-label minimum is
    the closest point of that mitochondrion to the cell edge -- same
    "closest point" convention as dist_to_nucleus_um.

    Returns a DataFrame with columns: label, dist_to_membrane_um.
    """
    from scipy.ndimage import distance_transform_edt

    dist_map = distance_transform_edt(cell_mask.astype(bool), sampling=scale_zyx)

    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    records = [
        {"label": int(lid), "dist_to_membrane_um": float(dist_map[labels == lid].min())}
        for lid in label_ids
    ]
    return pd.DataFrame(records)


def compute_neighbor_stats(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    radii_um: tuple[float, ...] = (1.0, 2.0, 5.0),
) -> pd.DataFrame:
    """
    Per-object nearest-neighbor distance and neighbor counts at fixed radii,
    computed over each object's SURFACE voxels only (mask minus its own
    binary erosion) rather than the full volume -- far fewer points to feed
    a KD-tree while still giving the correct closest-point-to-closest-point
    distance between objects.

    nearest_neighbor_dist_um: minimum surface-to-surface distance from this
    object to any OTHER object in `labels` (same volume/cell scope).

    n_neighbors_<r>um: number of DISTINCT other objects with at least one
    surface voxel within `r` microns of this object's surface -- the
    CellProfiler MeasureObjectNeighbors convention (fixed-radius distinct
    neighbor count), run at multiple radii rather than a single cutoff.
    Ripley's K-function is the classical full radius-response-curve
    alternative if a whole curve turns out more informative than a few
    fixed points.

    Returns a DataFrame with columns: label, nearest_neighbor_dist_um,
    n_neighbors_<r>um (one per entry in radii_um).
    """
    from scipy.spatial import cKDTree
    from scipy.ndimage import binary_erosion, find_objects

    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    if len(label_ids) < 2:
        # nothing to compare against for a nearest-neighbor computation
        records = []
        for lid in label_ids:
            rec = {"label": int(lid), "nearest_neighbor_dist_um": float("nan")}
            for r in radii_um:
                rec[f"n_neighbors_{r:g}um"] = 0
            records.append(rec)
        return pd.DataFrame(records)

    scale = np.array(scale_zyx)
    surface_points_by_label = {}

    # One O(N) pass to get every label's bounding box (find_objects), instead
    # of a fresh full-array `labels == lid` scan per label -- on a real
    # ~240M-voxel crop with ~90+ instances, repeating a full-array boolean
    # comparison per label was itself a major cost.
    _bboxes = find_objects(labels)
    for lid in label_ids:
        obj_slices = _bboxes[lid - 1]
        if obj_slices is None:
            continue
        lo = np.maximum(np.array([s.start for s in obj_slices]) - 1, 0)
        hi = np.minimum(np.array([s.stop for s in obj_slices]) + 1, np.array(labels.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        mask = labels[slices] == lid
        surface = mask & ~binary_erosion(mask)
        surf_coords = np.argwhere(surface) + lo  # back to full-volume coords
        pts_um = surf_coords * scale
        surface_points_by_label[lid] = pts_um

    # FOUR earlier versions of both n_neighbors_<r>um and
    # nearest_neighbor_dist_um all queried a tree covering every object's
    # points TOGETHER, with a result size that scaled with POINT DENSITY
    # (how many raw points fall within a radius, or within the k nearest) --
    # confirmed via direct memory-checkpoint instrumentation to blow up to
    # tens of GB on real data: a modest radius (5um) relative to a compact
    # crop can put a large fraction of ALL points within range of a single
    # object's thousands of surface points, and no amount of post-processing
    # (Python set vs numpy unique, expanding k vs expanding radius, batched
    # vs per-point) changes that the underlying per-point neighbor
    # enumeration is itself huge when the data is dense.
    #
    # Fix: never enumerate individual point-to-point matches at all. Build
    # ONE small KD-tree per OBJECT (over just that object's own surface
    # points -- already extracted above) and compute the minimum
    # surface-to-surface distance between every pair of objects via a single
    # k=1 query of one object's points against another's small tree. That
    # query's output size is always bounded by min(len(own_pts_i),
    # len(own_pts_j)) -- completely independent of radius and of how many
    # points happen to be physically nearby. With ~90-150 real objects per
    # cell (confirmed from real data logs, not the low-thousands originally
    # assumed), this is an O(L^2) loop of small, cheap queries, which is
    # fast in practice and immune to the density-blowup that broke every
    # previous version.
    label_trees = {lid: cKDTree(pts) for lid, pts in surface_points_by_label.items()}
    label_ids_list = list(surface_points_by_label.keys())

    records = []
    for lid in label_ids_list:
        own_pts = surface_points_by_label[lid]
        rec = {"label": int(lid)}

        other_dists = []
        for other_lid in label_ids_list:
            if other_lid == lid:
                continue
            other_pts = surface_points_by_label[other_lid]
            # Query whichever side is smaller against the other's tree --
            # keeps both the query batch and the tree itself as small as
            # possible either way.
            if len(own_pts) <= len(other_pts):
                d, _ = label_trees[other_lid].query(own_pts, k=1)
            else:
                d, _ = label_trees[lid].query(other_pts, k=1)
            other_dists.append(float(d.min()))

        dists_arr = np.array(other_dists) if other_dists else np.array([])
        for r in radii_um:
            rec[f"n_neighbors_{r:g}um"] = int(np.count_nonzero(dists_arr <= r)) if dists_arr.size else 0
        rec["nearest_neighbor_dist_um"] = float(dists_arr.min()) if dists_arr.size else float("nan")
        records.append(rec)

    return pd.DataFrame(records)


def compute_network_summary(features: pd.DataFrame) -> dict:
    """
    Per-cell mitochondrial network complexity/fragmentation summary -- same
    style as Fiji's MiNA (Mitochondrial Network Analysis) toolkit, built
    entirely from columns already computed by extract_features /
    extract_skeleton_features rather than a new low-level algorithm.

    Expects `features` to be one cell's full per-object feature table (after
    all merges). Returns a flat dict suitable for one row of a
    cell_summary.tsv (one row per cell).

    fragmentation_index = n_objects / total_mito_volume: MiNA-style ratio --
    higher means more, smaller fragments (fissioned); lower means fewer,
    larger connected components (fused/networked) at similar total mass.
    branch_density_per_um3 follows the same logic using skeleton junctions
    instead of raw object count.

    top1_volume_fraction = largest single object's volume / total_mito_volume:
    fragmentation_index is purely count-based, so it can't tell "one huge
    networked object + many small fragments" apart from "many similarly-sized
    objects" at the same n_objects/total_volume -- confirmed on real data
    (Nmat Cell1): 87 objects, fragmentation_index looks like a fragmented
    population, but the single largest object alone holds 39% of all mito
    volume, and the top 10 hold 79% -- the cell is actually network-dominated
    by mass even though most objects BY COUNT are small fragments.
    top1_volume_fraction makes that dominance visible directly.
    """
    n_objects = len(features)
    total_volume = float(features["volume_um3"].sum())
    total_branches = int(features["n_branches"].sum())
    return {
        "n_objects": n_objects,
        "total_mito_volume_um3": total_volume,
        "mean_volume_per_object_um3": total_volume / n_objects if n_objects else 0.0,
        "fragmentation_index": n_objects / total_volume if total_volume > 0 else float("nan"),
        "total_branches": total_branches,
        "branch_density_per_um3": total_branches / total_volume if total_volume > 0 else float("nan"),
        "mean_euler_number": float(features["euler_number"].mean()) if n_objects else float("nan"),
        "top1_volume_fraction": (
            float(features["volume_um3"].max()) / total_volume if total_volume > 0 else float("nan")
        ),
    }


def compute_radial_organelle_profile(
    labels: np.ndarray,
    nucleus_mask: np.ndarray,
    cell_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
    bin_width_um: float = 0.5,
) -> pd.DataFrame:
    """
    Radial mito-density profile relative to the nucleus, restricted to this
    cell's own cytoplasm (cell_mask minus nucleus_mask) -- quantifies whether
    there's a shell near the nucleus where mito occupancy drops (the
    exclusion-zone effect visually noticed in BMP4, hypothesized to be
    lysosome-filled but unconfirmable without that channel).

    Bins cytoplasm voxels by their distance-to-nucleus-surface (same EDT
    convention as compute_nucleus_distances) into `bin_width_um`-wide shells.
    Per shell: cytoplasm_voxels (available volume at that shell -- shells
    differ in size just from geometry, so mito content must be normalized by
    this, not read off raw counts) and mito_voxels, giving
    mito_fraction = mito_voxels / cytoplasm_voxels.

    Kept as a general reusable profile (not a single "exclusion index") --
    plot mito_fraction vs distance_bin_um for a few cells per condition to
    see whether/where a dip shows up before deciding on a summary statistic.

    Returns a DataFrame with columns: distance_bin_um (shell's left edge),
    cytoplasm_voxels, mito_voxels, mito_fraction.
    """
    from scipy.ndimage import distance_transform_edt

    cytoplasm = cell_mask.astype(bool) & ~nucleus_mask.astype(bool)
    dist_map = distance_transform_edt(~nucleus_mask.astype(bool), sampling=scale_zyx)

    cyto_dist = dist_map[cytoplasm]
    mito_bool = (labels > 0)[cytoplasm]

    if cyto_dist.size == 0:
        return pd.DataFrame(columns=["distance_bin_um", "cytoplasm_voxels", "mito_voxels", "mito_fraction"])

    max_dist = float(cyto_dist.max())
    n_bins = int(np.ceil(max_dist / bin_width_um)) + 1
    bin_edges = np.arange(n_bins + 1) * bin_width_um
    bin_idx = np.clip(np.digitize(cyto_dist, bin_edges) - 1, 0, n_bins - 1)

    cyto_counts = np.bincount(bin_idx, minlength=n_bins)
    mito_counts = np.bincount(bin_idx[mito_bool], minlength=n_bins)

    records = [
        {
            "distance_bin_um": float(bin_edges[i]),
            "cytoplasm_voxels": int(cyto_counts[i]),
            "mito_voxels": int(mito_counts[i]),
            "mito_fraction": float(mito_counts[i] / cyto_counts[i]),
        }
        for i in range(n_bins)
        if cyto_counts[i] > 0
    ]
    return pd.DataFrame(records)


def compute_radial_membrane_profile(
    labels: np.ndarray,
    nucleus_mask: np.ndarray,
    cell_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
    bin_width_um: float = 0.5,
) -> pd.DataFrame:
    """
    Same style/columns as compute_radial_organelle_profile, but bins
    cytoplasm voxels by distance-to-MEMBRANE instead of distance-to-nucleus --
    added to test whether an apparent near-nucleus mito-depletion pattern is
    really about nuclear proximity, or is actually explained by depth-in-cell
    (far from the membrane) alone, which spatially correlates with (but isn't
    identical to) nuclear proximity, since the nucleus tends to sit deep/
    central in the cell too.

    Distance-to-membrane convention matches compute_membrane_distances:
    distance_transform_edt directly on cell_mask (not inverted) -- for a
    voxel INSIDE the cell, this gives distance to the nearest voxel OUTSIDE
    it, i.e. distance to the membrane.

    Returns a DataFrame with columns: distance_bin_um (shell's left edge,
    distance FROM membrane), cytoplasm_voxels, mito_voxels, mito_fraction.
    """
    from scipy.ndimage import distance_transform_edt

    cytoplasm = cell_mask.astype(bool) & ~nucleus_mask.astype(bool)
    dist_map = distance_transform_edt(cell_mask.astype(bool), sampling=scale_zyx)

    cyto_dist = dist_map[cytoplasm]
    mito_bool = (labels > 0)[cytoplasm]

    if cyto_dist.size == 0:
        return pd.DataFrame(columns=["distance_bin_um", "cytoplasm_voxels", "mito_voxels", "mito_fraction"])

    max_dist = float(cyto_dist.max())
    n_bins = int(np.ceil(max_dist / bin_width_um)) + 1
    bin_edges = np.arange(n_bins + 1) * bin_width_um
    bin_idx = np.clip(np.digitize(cyto_dist, bin_edges) - 1, 0, n_bins - 1)

    cyto_counts = np.bincount(bin_idx, minlength=n_bins)
    mito_counts = np.bincount(bin_idx[mito_bool], minlength=n_bins)

    records = [
        {
            "distance_bin_um": float(bin_edges[i]),
            "cytoplasm_voxels": int(cyto_counts[i]),
            "mito_voxels": int(mito_counts[i]),
            "mito_fraction": float(mito_counts[i] / cyto_counts[i]),
        }
        for i in range(n_bins)
        if cyto_counts[i] > 0
    ]
    return pd.DataFrame(records)


def compute_radial_relative_membrane_depth_profile(
    labels: np.ndarray,
    nucleus_mask: np.ndarray,
    cell_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
    n_bins: int = 20,
) -> pd.DataFrame:
    """
    Same distance-to-membrane convention as compute_radial_membrane_profile,
    but each cell's distance is normalized by ITS OWN maximum before binning
    (0 = at the membrane, 1 = that cell's own deepest/geometric-center
    point) -- corrects for cell-to-cell/condition-to-condition differences
    in absolute cell thickness, which the raw (absolute-um) distance-to-
    membrane profile can't. Fixed n_bins across [0, 1] (not a fixed bin
    WIDTH in um, unlike the absolute-distance profiles) so every cell
    contributes to the same aligned set of relative_depth values, needed for
    a sensible per-bin mean/fill_between across cells.

    Returns a DataFrame with columns: relative_depth (bin's left edge),
    cytoplasm_voxels, mito_voxels, mito_fraction.
    """
    from scipy.ndimage import distance_transform_edt

    cytoplasm = cell_mask.astype(bool) & ~nucleus_mask.astype(bool)
    dist_map = distance_transform_edt(cell_mask.astype(bool), sampling=scale_zyx)

    cyto_dist = dist_map[cytoplasm]
    mito_bool = (labels > 0)[cytoplasm]

    if cyto_dist.size == 0 or cyto_dist.max() == 0:
        return pd.DataFrame(columns=["relative_depth", "cytoplasm_voxels", "mito_voxels", "mito_fraction"])

    relative_dist = cyto_dist / cyto_dist.max()
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(relative_dist, bin_edges) - 1, 0, n_bins - 1)

    cyto_counts = np.bincount(bin_idx, minlength=n_bins)
    mito_counts = np.bincount(bin_idx[mito_bool], minlength=n_bins)

    records = [
        {
            "relative_depth": float(bin_edges[i]),
            "cytoplasm_voxels": int(cyto_counts[i]),
            "mito_voxels": int(mito_counts[i]),
            "mito_fraction": float(mito_counts[i] / cyto_counts[i]),
        }
        for i in range(n_bins)
        if cyto_counts[i] > 0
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
    max_memory_gb: float | None = None,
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
        check_memory_safety(max_memory_gb)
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


# ── Display-only object smoothing ───────────────────────────────────────────
# Defaults tuned on the ExM thesis/analysis figure renders
# (figures/exm_analysis/render_nuc_mito_3d.py --smooth), in biological um (z, y, x).
# Mito: ~one z-slice, ~2 px in x-y.
SMOOTH_SIGMA_UM = (0.06, 0.025, 0.025)
# The nucleus is ~100x larger than a mito, so one-slice smoothing leaves
# visible z terraces on it; it takes a stronger sigma without changing shape.
NUCLEUS_SMOOTH_SIGMA_UM = (0.18, 0.05, 0.05)
# Isotropic voxel size (um) the smoothed field is resampled to before
# thresholding: ~2.5x finer than the z-step, ~2x coarser than x-y.
SMOOTH_GRID_UM = 0.025


def smooth_labels(vol, sigma_px, zoom_zyx, sigma_overrides=None):
    """Display-only smoothing, extending the AxonPath Fig 4e FIB-SEM recipe:
    Gaussian-smooth each object's mask, resample the smoothed field onto a
    ~isotropic grid (*zoom_zyx* per axis), then threshold at 0.5. Thresholding
    on the native grid (Fig 4e's version) still leaves z terraces here, since
    the surface can only step in whole ~5x-anisotropic z-slices; thresholding
    after linear resampling lets it curve between slices instead.

    An object may only take over background voxels (judged on a nearest-
    neighbour resample of *vol*), so touching neighbours don't fuse. Each
    object is processed within its own bbox (padded by 3 sigma) to keep this
    fast with hundreds of mito. *sigma_overrides* maps label -> sigma_px.
    Label ids are preserved; very thin objects can vanish entirely."""
    from scipy.ndimage import find_objects, gaussian_filter, zoom

    sigma_overrides = sigma_overrides or {}
    zoom_zyx = np.asarray(zoom_zyx)
    vol_rs = zoom(vol, zoom_zyx, order=0)
    out = np.zeros_like(vol_rs)
    for i, sl in enumerate(find_objects(vol), start=1):
        if sl is None:
            continue
        sigma = sigma_overrides.get(i, sigma_px)
        pad = [int(np.ceil(3 * s)) for s in sigma]
        box = tuple(slice(max(s.start - p, 0), min(s.stop + p, n)) for s, p, n in zip(sl, pad, vol.shape))
        field = gaussian_filter((vol[box] == i).astype(np.float32), sigma)
        out_box = tuple(
            slice(int(np.floor(b.start * f)), min(int(np.floor(b.start * f)) + max(round((b.stop - b.start) * f), 1), n))
            for b, f, n in zip(box, zoom_zyx, out.shape)
        )
        out_shape = np.array([s.stop - s.start for s in out_box])
        smooth = zoom(field, out_shape / np.array(field.shape), order=1) > 0.5
        smooth = smooth[tuple(slice(0, n) for n in out_shape)]
        sub_rs, sub_out = vol_rs[out_box], out[out_box]
        sub_out[smooth & ((sub_rs == 0) | (sub_rs == i)) & (sub_out == 0)] = i
    return out


def smooth_mito_and_nucleus(
    mito_labels: np.ndarray,
    nuc_mask: np.ndarray,
    scale_zyx: Sequence[float],
    mito_sigma_um: Sequence[float] = SMOOTH_SIGMA_UM,
    nucleus_sigma_um: Sequence[float] = NUCLEUS_SMOOTH_SIGMA_UM,
    grid_um: float = SMOOTH_GRID_UM,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Apply smooth_labels to mito instances + nucleus together (the nucleus
    joins as one extra label, so mito and nucleus can't grow into each
    other). Returns (smoothed mito labels, smoothed nucleus mask, new
    isotropic scale_zyx). Display only -- never use for measurements."""
    nuc_id = int(mito_labels.max()) + 1
    combined = np.where(nuc_mask, nuc_id, mito_labels).astype(np.int32)
    sigma_px = [s / size for s, size in zip(mito_sigma_um, scale_zyx)]
    nuc_sigma_px = [s / size for s, size in zip(nucleus_sigma_um, scale_zyx)]
    zoom_zyx = [size / grid_um for size in scale_zyx]
    smoothed = smooth_labels(combined, sigma_px, zoom_zyx, sigma_overrides={nuc_id: nuc_sigma_px})
    n_before = len(np.unique(mito_labels)) - 1
    n_after = len(np.unique(smoothed[(smoothed > 0) & (smoothed != nuc_id)]))
    print(f"  smoothing sigma_px (z,y,x) = {tuple(round(s, 2) for s in sigma_px)}, "
          f"resampled to {grid_um} um isotropic {smoothed.shape}; "
          f"mito objects {n_before} -> {n_after} (lost {n_before - n_after})")
    nuc_out = smoothed == nuc_id
    mito_out = np.where(nuc_out, 0, smoothed)
    return mito_out, nuc_out, (grid_um,) * 3

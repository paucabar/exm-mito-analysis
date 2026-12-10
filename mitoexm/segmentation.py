"""Instance labelling, nucleus filtering, cell assignment and per-cell cropping.

Numerical code copied unchanged from the original utils.py / split_mito_skeleton.py
(snapshot commit c97da69); only names, docstrings and the extra ``slices`` yielded by
:func:`iter_cell_crops` are new.
"""
from __future__ import annotations

from typing import Iterator, NamedTuple

import numpy as np
from skimage.measure import label as connected_components
from skimage.measure import regionprops
from skimage.segmentation import watershed


def check_memory_safety(limit_gb: float | None) -> None:
    """Raise MemoryError if this process's resident memory exceeds ``limit_gb`` (None disables)."""
    if limit_gb is None:
        return
    import psutil
    mem_gb = psutil.Process().memory_info().rss / 1e9
    if mem_gb > limit_gb:
        raise MemoryError(
            f"Resident memory {mem_gb:.1f} GB exceeded safety limit {limit_gb:.1f} GB "
            "-- aborting before the system runs out of RAM."
        )


def label_instances(semantic: np.ndarray, has_border: bool = False) -> np.ndarray:
    """Turn a semantic organelle mask into instance labels.

    ``has_border=False``: connected components of ``semantic > 0``.

    ``has_border=True``: ``semantic`` uses 1 = interior, 2 = border (the border is drawn on
    the annotated object edge, so it separates touching objects). Connected components are
    computed on the interior only, then the border voxels are given back to the
    neighbouring interior seed by a flat watershed restricted to interior | border.
    """
    if not has_border:
        return connected_components(semantic > 0)

    interior_mask = semantic == 1
    border_mask = semantic == 2

    seeds = connected_components(interior_mask)
    if seeds.max() == 0:
        return seeds

    reclaim_mask = interior_mask | border_mask
    return watershed(np.zeros_like(seeds, dtype=np.float32), markers=seeds, mask=reclaim_mask)


def filter_nucleus_by_volume(
    nucleus_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
    min_volume_um3: float,
    min_solidity: float | None = 0.7,
) -> np.ndarray:
    """Keep only nucleus connected components with volume >= ``min_volume_um3`` and (if set)
    solidity >= ``min_solidity``. Removes small/irregular noise blobs; a nucleus cut by the
    image edge stays convex and is kept."""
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


def assign_instances_to_cells(
    instance_labels: np.ndarray,
    cell_mask: np.ndarray,
) -> tuple[np.ndarray, dict[int, int]]:
    """Assign each instance to the cell-mask value it overlaps most (majority voxel overlap).

    Instances whose majority overlap is background (0) are zeroed out.
    Returns (filtered labels with original ids, {instance_id: cell_value} of kept instances).
    """
    n_cells = int(cell_mask.max()) + 1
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
            continue
        best_cell = int(best_cell_per_instance[iid])
        if best_cell == 0:
            keep_lut[iid] = False
        else:
            cell_of[iid] = best_cell

    filtered = np.where(keep_lut[instance_labels], instance_labels, 0)
    return filtered, cell_of


def clean_cell_mask_fragments(cell_mask: np.ndarray, min_voxels: int = 1000) -> np.ndarray:
    """Drop small disconnected fragments of each annotated cell (QuPath editing specks).

    The largest 3D fragment of each cell is always kept; other fragments smaller than
    ``min_voxels`` are set to 0. Used by the volume step only (see README, quirks)."""
    cleaned = cell_mask.copy()
    for cell_value in range(1, int(cell_mask.max()) + 1):
        labels = connected_components(cell_mask == cell_value)
        if labels.max() <= 1:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest_fragment = int(sizes.argmax())
        for fragment_id in range(1, int(labels.max()) + 1):
            if fragment_id == largest_fragment or sizes[fragment_id] >= min_voxels:
                continue
            cleaned[labels == fragment_id] = 0
            print(f"clean_cell_mask_fragments: dropped {int(sizes[fragment_id])}-voxel stray "
                  f"fragment from Cell{cell_value}")
    return cleaned


class CellCrop(NamedTuple):
    cell_value: int
    image: np.ndarray
    labels: np.ndarray        # mito instance labels of this cell only (other ids zeroed)
    nucleus: np.ndarray       # bool, nucleus instances assigned to this cell
    cell_region: np.ndarray   # bool, cell_mask == cell_value
    slices: tuple             # crop position in the full frame (z, y, x slices)


def iter_cell_crops(image, labels, nucleus, cell_mask, margin=10) -> Iterator[CellCrop]:
    """Yield one :class:`CellCrop` per annotated cell value present in ``cell_mask``.

    Mito and nucleus instances are assigned to cells by majority overlap. The crop is the
    union bounding box of the cell region, its mito and its nucleus, padded by ``margin``
    voxels and clipped to the frame.
    """
    filtered_labels, mito_cell_of = assign_instances_to_cells(labels, cell_mask)
    nucleus_instances = connected_components(nucleus)
    filtered_nucleus_instances, nuc_cell_of = assign_instances_to_cells(nucleus_instances, cell_mask)

    mito_keep_lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for iid, cv in mito_cell_of.items():
        mito_keep_lut[iid] = cv
    nuc_keep_lut = np.zeros(int(nucleus_instances.max()) + 1, dtype=np.int32)
    for iid, cv in nuc_cell_of.items():
        nuc_keep_lut[iid] = cv

    for cell_value in range(1, int(cell_mask.max()) + 1):
        cell_region = cell_mask == cell_value
        if not cell_region.any():
            continue
        mito_region = mito_keep_lut[labels] == cell_value
        nuc_region = nuc_keep_lut[nucleus_instances] == cell_value
        combined_region = cell_region | mito_region | nuc_region

        coords = np.argwhere(combined_region)
        lo = np.maximum(coords.min(axis=0) - margin, 0)
        hi = np.minimum(coords.max(axis=0) + margin + 1, np.array(cell_mask.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))

        lbl_crop = filtered_labels[slices]
        lbl_crop = np.where(mito_keep_lut[lbl_crop] == cell_value, lbl_crop, 0)
        nuc_crop = filtered_nucleus_instances[slices]
        nuc_crop = nuc_keep_lut[nuc_crop] == cell_value
        cell_region_crop = cell_region[slices]

        yield CellCrop(cell_value, image[slices], lbl_crop, nuc_crop, cell_region_crop, slices)

"""
Skeleton-caliber based mitochondria instance splitting -- overnight batch.

Motivation: some mito instances in the current segmentation look like a
single huge "network" object, but may actually be several separate,
densely-packed mitochondria merged by touching / segmentation-boundary
artifacts. This scans every mito instance's own skeleton for a genuine
"waist": an INTERIOR local minimum in cross-sectional caliber (EDT radius
along the skeleton) that is both absolutely thin and a real dip relative to
its surrounding thicker regions -- not a tapering tip. Where found, the
object is physically split via seeded watershed at the constriction(s).

This is exploratory (per user: "not sure I'll go with this approach"). The
thresholds below are reasonable first-pass defaults, not calibrated against
any ground truth -- there isn't one for this question. Review
split_events.tsv per cell in the morning before trusting the split labels.

Scope: every mito object, in every cell that already has a rendered output
under outputs/<sample>/cellN/ (per user instruction). Writes to a SEPARATE
tree, outputs_skeleton_split/<sample>/cellN/ -- the existing outputs/ (napari
renders, gifs, etc.) is left completely untouched.

Deliberately skips napari rendering (screenshots/rotations/gifs/story
animations) -- that is the most crash-prone, memory-heavy part of render.py
(GL context issues, multi-GB rotation buffers) and isn't needed to judge
whether the split algorithm itself is worth pursuing. Only the split
instance-label volume + recomputed feature tables (mito_features.tsv,
cell_summary.tsv, same columns/functions as render.py) are produced, plus a
split_events.tsv audit trail per cell.

Unattended-safe by design (see the crash history in render.py/utils.py this
session for what NOT to repeat):
  - every per-object operation works on that object's own small bounding-box
    crop (never a full-volume operation with tiny ExM voxels)
  - every candidate "carve" only touches a small local window around its own
    point, not the whole object crop
  - each (sample, cell) is wrapped in its own try/except -- one failure never
    stops the rest of the overnight batch
  - check_memory_safety() gates every object and every cell
  - full sample-level arrays (image/labels/nucleus/cell_mask) are freed
    between samples, not held for the whole run

Run: python split_mito_skeleton.py   (mito-render conda env)
"""
from __future__ import annotations

import functools
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.measure import label as cc_label
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

print = functools.partial(print, flush=True)

from utils import (
    assign_instances_to_cells,
    check_memory_safety,
    compute_membrane_distances,
    compute_network_summary,
    compute_neighbor_stats,
    compute_nucleus_distances,
    compute_sphericity,
    connected_components,
    extract_features,
    extract_skeleton_features,
    filter_nucleus_by_volume,
    label_instances,
    load_semantic_sample,
    read_imagej_scale,
    stack_zslice_export,
)

DATA_DIR = Path(__file__).parent
SEMANTIC_DIR = DATA_DIR / "data_tom20" / "exmseg_data"
CELLS_DIR = DATA_DIR / "data_tom20" / "qppjct_nhs_tom20_annotations" / "export_semantic_cells" / "labels"
OUTPUTS_DIR = DATA_DIR / "outputs"                       # read-only: discover which (sample, cell) pairs exist
# MITO_SPLIT_OUTPUT_DIR_SUFFIX lets a threshold-comparison run write to its own
# tree (e.g. "outputs_skeleton_split_prom05") without overwriting the baseline
# results or editing this file -- same override pattern as render.py's
# MITO_RENDER_SAMPLE env var.
SPLIT_OUTPUT_DIR = DATA_DIR / (
    "outputs_skeleton_split" + os.environ.get("MITO_SPLIT_OUTPUT_DIR_SUFFIX", "")
)

# -- mirrors render.py's constants (kept in sync manually, same as the
# locate_hollow_*.py scripts already did for the same reason: render.py has
# no __main__ guard and can't be safely imported) --
EXPANSION_FACTOR = 4.0
CELL_CROP_MARGIN_PX = 10
MIN_VOLUME_UM3 = 0.005
MIN_NUCLEUS_VOLUME_UM3 = 3.0
MIN_NUCLEUS_SOLIDITY = 0.7
MAX_ELONGATION = 20.0
MAX_ELONGATION_INDEX = 20.0  # same rationale as MAX_ELONGATION, applied to the corrected major/middle ratio
MAX_FLATNESS_INDEX = 20.0    # ditto for middle/minor
MIN_BRANCH_UM = 0.1
SKEL_DOWNSAMPLE = 4
NEIGHBOR_RADII_UM = (1.0, 2.0, 5.0)

# -- split-detection thresholds (exploratory defaults) --
MIN_WAIST_PROMINENCE_UM = float(os.environ.get("MITO_SPLIT_MIN_PROMINENCE_UM", "0.08"))
# dip must stand at least this far below its flanking local maxima
MAX_WAIST_RADIUS_UM     = 0.35   # the neck itself must be this thin (EDT radius) to count as a candidate bridge --
# raised from an initial 0.25 after a synthetic dumbbell self-test (neck radius 0.3um, blob radius
# ~0.5um) showed a clear, well-separated waist (prominence 0.21um) getting rejected purely by this
# absolute cap. Prominence is the primary "is this really a dip" signal; this cap is just a sanity
# ceiling against flagging normal within-tubule caliber variation as a bridge.
CARVE_RADIUS_SCALES = (1.15, 1.5, 2.0, 3.0, 4.0)   # escalating carve-ball radius multipliers -- see split_object()
MIN_SPLIT_FRAGMENT_UM3  = 0.02   # reject a split if any resulting piece ends up smaller than this

MAX_MEMORY_GB = 20.0  # this script only ever holds one sample's arrays + small per-object
# crops at a time (no napari, no rotation buffers) -- well below render.py's 30GB
# ceiling, kept as a hard safety net for an unattended overnight run regardless.


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_cell_export_prefix(cells_dir, sample_name):
    prefixes = {re.sub(r"_z\d+\.ome\.tif$", "", f.name) for f in cells_dir.glob("*_z*.ome.tif")}
    for prefix in prefixes:
        if slugify(prefix) == sample_name:
            return prefix
    return None


def get_cell_crops(image, labels, nucleus, cell_mask, margin=CELL_CROP_MARGIN_PX):
    """Identical to render.py's get_cell_crops -- see that file for the full
    rationale comments (union-of-bboxes cropping, LUT sizing off the
    original arrays). Duplicated here for the same reason locate_hollow_*.py
    already duplicated it: render.py executes its whole pipeline on import."""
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

        yield cell_value, image[slices], lbl_crop, nuc_crop, cell_region_crop


# ---------------------------------------------------------------------------
# Waist detection + splitting (per-object, local-crop only)
# ---------------------------------------------------------------------------

def find_waist_candidates(mask_crop, dist_map, scale_zyx, debug_rows=None):
    """
    Return candidate constriction ("waist") points along this single
    object's own skeleton: interior local minima of cross-sectional caliber
    (EDT radius) that are both absolutely thin (<= MAX_WAIST_RADIUS_UM) and a
    genuine dip relative to their surrounding thicker regions
    (prominence >= MIN_WAIST_PROMINENCE_UM), not a tapering tip.

    Restricted to skan branch types 0 (tip-to-tip -- the whole object is one
    unbranched path, e.g. a simple synthetic dumbbell) and 2
    (junction-to-junction -- an interior bridge between two real junctions,
    the expected signature of two touching branched mitochondria). Type 1
    (junction-to-endpoint "spurs") is excluded on purpose: a spur naturally
    tapers to a rounded free tip, which is normal single-object morphology,
    not a merge artifact.
    """
    skel = skeletonize(mask_crop)
    if skel.sum() < 5:
        return []
    try:
        import skan
        skel_obj = skan.Skeleton(skel, spacing=scale_zyx)
        summary = skan.summarize(skel_obj)
    except Exception:
        return []
    if len(summary) == 0:
        return []

    if debug_rows is not None:
        for bt, cnt in summary["branch-type"].value_counts().items():
            debug_rows.append({"kind": "branch_type_count", "branch_type": int(bt), "count": int(cnt)})

    candidates = []
    for i, row in summary.iterrows():
        if row["branch-type"] not in (0, 2):
            continue
        path_coords = skel_obj.path_coordinates(int(i)).astype(int)
        if len(path_coords) < 5:
            if debug_rows is not None:
                debug_rows.append({"kind": "path_too_short", "branch_type": int(row["branch-type"]), "n_points": len(path_coords)})
            continue
        caliber = dist_map[tuple(path_coords.T)]

        # No prominence floor here when debugging -- record every local
        # minimum's raw depth/caliber so the MIN_WAIST_PROMINENCE_UM /
        # MAX_WAIST_RADIUS_UM cutoffs can be inspected after the fact instead
        # of guessing whether they're cutting off real signal.
        peak_prominence = MIN_WAIST_PROMINENCE_UM if debug_rows is None else 1e-6
        peaks, props = find_peaks(-caliber, prominence=peak_prominence)
        for pk, prom in zip(peaks, props["prominences"]):
            waist_caliber = float(caliber[pk])
            passes = (float(prom) >= MIN_WAIST_PROMINENCE_UM) and (waist_caliber <= MAX_WAIST_RADIUS_UM)
            if debug_rows is not None:
                debug_rows.append({
                    "kind": "candidate_peak",
                    "branch_type": int(row["branch-type"]),
                    "path_len": len(path_coords),
                    "waist_caliber_um": waist_caliber,
                    "prominence_um": float(prom),
                    "caliber_max_on_path_um": float(caliber.max()),
                    "passes_radius": waist_caliber <= MAX_WAIST_RADIUS_UM,
                    "passes_prominence": float(prom) >= MIN_WAIST_PROMINENCE_UM,
                    "accepted": passes,
                })
            if not passes:
                continue
            candidates.append({
                "voxel_zyx": tuple(int(v) for v in path_coords[pk]),
                "waist_caliber_um": waist_caliber,
                "prominence_um": float(prom),
            })
    return candidates


def _carve_ball(mask, scale_zyx, center_zyx, radius_um):
    """Zero out (in place) a small ball of the given physical radius,
    centered at center_zyx (integer voxel coords). Only touches a small
    local window sized to the ball -- never scales with the full object
    crop's size, regardless of how large/sprawling that crop is."""
    margin_vox = [int(np.ceil(radius_um / s)) + 1 for s in scale_zyx]
    cz, cy, cx = center_zyx
    lo = [max(0, c - m) for c, m in zip((cz, cy, cx), margin_vox)]
    hi = [min(d, c + m + 1) for c, d, m in zip((cz, cy, cx), mask.shape, margin_vox)]
    slices = tuple(slice(l, h) for l, h in zip(lo, hi))
    zz, yy, xx = np.ogrid[slices]
    dist2 = (
        ((zz - cz) * scale_zyx[0]) ** 2 +
        ((yy - cy) * scale_zyx[1]) ** 2 +
        ((xx - cx) * scale_zyx[2]) ** 2
    )
    mask[slices] &= dist2 > radius_um ** 2


def split_object(mask_crop, dist_map, scale_zyx, candidates, debug_log=None):
    """
    Attempt to physically split one object given its confirmed waist
    candidates. Carves a small ball at every candidate point simultaneously,
    checks whether that actually disconnects the object into >=2 pieces,
    then restores every carved-away voxel via seeded watershed (markers =
    the disconnected pieces, elevation = -EDT) -- so every original voxel
    ends up assigned to exactly one output piece (no material lost), and the
    split boundary follows the natural ridge between the two thickest
    regions rather than the raw carved sphere.

    Returns None if no split is confirmed (carving didn't disconnect it, or
    a resulting piece is implausibly small -- likely a false-positive waist
    rather than a genuine second object). Otherwise returns
    (new_labels_local, piece_volumes_um3) where new_labels_local is an int
    array matching mask_crop's shape (0 = background, 1..N = pieces).

    `debug_log` (optional): a list to append a one-line reason string to,
    for diagnosing why a set of accepted waist candidates didn't end up
    producing a confirmed split.
    """
    # A ball sized to exactly the local EDT radius only guarantees removing
    # material in every direction if the cross-section at that point is
    # circular -- for a real (irregular/elongated) cross-section, a chunk
    # of material off to the side of the ball can stay connected, so the
    # object doesn't actually disconnect. Diagnosed on real data 2026-07-28:
    # a fixed CARVE_RADIUS_SCALE=1.15 confirmed a genuine object-level bridge
    # for 0/29 accepted candidates across 4 test cells, always failing with
    # "still 1 component after carving" -- never a false-positive-fragment
    # failure, i.e. the carve itself was consistently too small, not that
    # the waists were spurious. Escalate the ball radius until it actually
    # disconnects (or give up at the cap) instead of committing to one size.
    voxel_vol = scale_zyx[0] * scale_zyx[1] * scale_zyx[2]
    comp = None
    for scale in CARVE_RADIUS_SCALES:
        carved = mask_crop.copy()
        for c in candidates:
            _carve_ball(carved, scale_zyx, c["voxel_zyx"], c["waist_caliber_um"] * scale)
        trial_comp = cc_label(carved, connectivity=3)

        # Drop noise-sized components before counting them as real pieces --
        # a larger carve ball (needed once escalated past the first, tightest
        # scale) can chip off a few stray voxels alongside the real split;
        # left in as their own watershed marker, those tiny slivers survive
        # as near-zero-volume "pieces" that sink an otherwise-valid split via
        # the MIN_SPLIT_FRAGMENT_UM3 check below. Diagnosed on real data
        # 2026-07-28: exactly this pattern (piece volumes like "0.0000,
        # 0.0000, 15.9254") on objects that would otherwise be a clean split.
        sizes = np.bincount(trial_comp.ravel())
        keep_ids = [i for i in range(1, len(sizes)) if sizes[i] * voxel_vol >= MIN_SPLIT_FRAGMENT_UM3]
        if len(keep_ids) >= 2:
            remap = np.zeros(len(sizes), dtype=np.int32)
            for new_id, old_id in enumerate(keep_ids, start=1):
                remap[old_id] = new_id
            comp = remap[trial_comp]
            break

    if comp is None:
        if debug_log is not None:
            debug_log.append(f"carve did not disconnect object even at {CARVE_RADIUS_SCALES[-1]}x radius "
                              f"(still 1 component after carving {len(candidates)} ball(s))")
        return None

    new_labels = watershed(-dist_map, markers=comp, mask=mask_crop)
    piece_ids, counts = np.unique(new_labels[new_labels > 0], return_counts=True)
    if len(piece_ids) < 2:
        if debug_log is not None:
            debug_log.append(f"watershed collapsed back to {len(piece_ids)} piece(s) despite {int(comp.max())} carved components")
        return None
    piece_volumes = {int(pid): float(cnt * voxel_vol) for pid, cnt in zip(piece_ids, counts)}
    if min(piece_volumes.values()) < MIN_SPLIT_FRAGMENT_UM3:
        if debug_log is not None:
            vols_str = ", ".join(f"{v:.4f}" for v in sorted(piece_volumes.values()))
            debug_log.append(f"smallest piece below MIN_SPLIT_FRAGMENT_UM3={MIN_SPLIT_FRAGMENT_UM3} (piece volumes um3: {vols_str})")
        return None

    return new_labels.astype(np.int32), piece_volumes


def process_cell(lbl_crop, scale_zyx, log_prefix):
    """
    Scan every mito instance in this cell's label crop for skeleton-caliber
    waists and physically split any that are confirmed.

    Returns (new_lbl_crop, report_rows). new_lbl_crop always has the same
    shape/dtype-range as lbl_crop -- unchanged where nothing was split.
    """
    new_lbl_crop = lbl_crop.copy()
    next_free_label = int(lbl_crop.max()) + 1
    report_rows = []

    label_ids = np.unique(lbl_crop)
    label_ids = label_ids[label_ids > 0]
    print(f"  {log_prefix}: scanning {len(label_ids)} object(s) for waists...")

    for obj_i, lid in enumerate(label_ids):
        check_memory_safety(MAX_MEMORY_GB)
        if obj_i % 25 == 0:
            import psutil
            print(f"  {log_prefix}: object {obj_i}/{len(label_ids)} "
                  f"(mem {psutil.Process().memory_info().rss / 1e9:.2f} GB)")
        mask = lbl_crop == lid
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(lbl_crop.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        mask_crop = mask[slices]

        try:
            dist_map = ndi.distance_transform_edt(mask_crop, sampling=scale_zyx)
            candidates = find_waist_candidates(mask_crop, dist_map, scale_zyx)
            if not candidates:
                continue
            result = split_object(mask_crop, dist_map, scale_zyx, candidates)
        except Exception as e:
            print(f"  {log_prefix} label {lid}: FAILED ({type(e).__name__}: {e}) -- left unsplit")
            traceback.print_exc()
            continue

        if result is None:
            continue
        new_labels_local, piece_volumes = result

        piece_ids_sorted = sorted(piece_volumes, key=piece_volumes.get, reverse=True)
        id_map = {piece_ids_sorted[0]: int(lid)}
        for pid in piece_ids_sorted[1:]:
            id_map[pid] = next_free_label
            next_free_label += 1

        # Original objects are disjoint in the source labeling, so writing
        # only into this object's own footprint (read from the untouched
        # `lbl_crop`, never from `new_lbl_crop`) is safe regardless of
        # processing order -- no risk of clobbering an already-split object.
        new_lbl_crop[slices][mask_crop] = 0
        for local_pid, global_id in id_map.items():
            new_lbl_crop[slices][new_labels_local == local_pid] = global_id

        min_caliber = min(c["waist_caliber_um"] for c in candidates)
        max_prom = max(c["prominence_um"] for c in candidates)
        for local_pid, global_id in id_map.items():
            report_rows.append({
                "original_label": int(lid),
                "new_label": global_id,
                "n_pieces": len(piece_volumes),
                "piece_volume_um3": piece_volumes[local_pid],
                "n_waist_candidates": len(candidates),
                "min_waist_caliber_um": min_caliber,
                "max_waist_prominence_um": max_prom,
            })
        print(f"  {log_prefix} label {lid}: SPLIT into {len(piece_volumes)} piece(s) "
              f"(new ids {list(id_map.values())}, {len(candidates)} waist(s), "
              f"min caliber {min_caliber:.3f} um)")

    return new_lbl_crop, report_rows


def recompute_features(new_lbl_crop, nuc_crop, cell_region_crop, scale_zyx, log_prefix=""):
    """Same functions, same order, same thresholds as render.py's
    run_render_pipeline measurement section -- produces the exact same
    mito_features.tsv / cell_summary.tsv columns so pre/post-split TSVs are
    directly comparable.

    Prints before/after every sub-step (mirrors render.py's _StepTimer) --
    added after an overnight run died silently with no traceback somewhere
    past the last per-object SPLIT log line; this pinpoints exactly which
    step it's in if that happens again."""
    import psutil
    _proc = psutil.Process()

    def _log(step):
        print(f"  {log_prefix} recompute: {step}  (mem {_proc.memory_info().rss / 1e9:.2f} GB)")

    _log("start")
    nucleus = filter_nucleus_by_volume(nuc_crop, scale_zyx, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY)
    _log("filter_nucleus_by_volume done")

    features = extract_features(new_lbl_crop, scale_zyx)
    features = features[features["volume_um3"] >= MIN_VOLUME_UM3].copy()
    features["elongation"] = features["elongation"].clip(upper=MAX_ELONGATION)
    features["elongation_index"] = features["elongation_index"].clip(upper=MAX_ELONGATION_INDEX)
    features["flatness_index"] = features["flatness_index"].clip(upper=MAX_FLATNESS_INDEX)
    _log(f"extract_features done ({len(features)} objects)")

    sphericity = compute_sphericity(new_lbl_crop, scale_zyx, min_volume_um3=MIN_VOLUME_UM3)
    features = features.merge(sphericity, on="label", how="left")
    _log("compute_sphericity done")

    skel_features = extract_skeleton_features(
        new_lbl_crop, scale_zyx, min_branch_um=MIN_BRANCH_UM, xy_downsample=SKEL_DOWNSAMPLE
    )
    features = features.merge(skel_features, on="label", how="left")
    _log("extract_skeleton_features done")

    nucleus_dist = compute_nucleus_distances(new_lbl_crop, nucleus, scale_zyx)
    features = features.merge(nucleus_dist, on="label", how="left")
    _log("compute_nucleus_distances done")

    membrane_dist = compute_membrane_distances(new_lbl_crop, cell_region_crop, scale_zyx)
    features = features.merge(membrane_dist, on="label", how="left")
    _log("compute_membrane_distances done")

    neighbor_stats = compute_neighbor_stats(new_lbl_crop, scale_zyx, radii_um=NEIGHBOR_RADII_UM)
    features = features.merge(neighbor_stats, on="label", how="left")
    _log(f"compute_neighbor_stats done ({len(label_ids := np.unique(new_lbl_crop)[np.unique(new_lbl_crop) > 0])} objects)")

    cell_summary = compute_network_summary(features)
    _log("compute_network_summary done")
    return features, cell_summary


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def discover_cells():
    """{sample_name: [cell_values]} for every already-rendered cell under
    outputs/ -- matches "every mito object, all rendered cells"."""
    grouped = {}
    for sample_dir in sorted(OUTPUTS_DIR.iterdir()):
        if not sample_dir.is_dir() or sample_dir.name == "comparison":
            continue
        cells = []
        for cell_dir in sorted(sample_dir.glob("cell*")):
            m = re.match(r"cell(\d+)$", cell_dir.name)
            if m:
                cells.append(int(m.group(1)))
        if cells:
            grouped[sample_dir.name] = sorted(cells)
    return grouped


def _main():
    run_start = time.time()
    grouped = discover_cells()
    total_cells = sum(len(v) for v in grouped.values())
    print(f"Found {len(grouped)} sample(s), {total_cells} cell(s) total to process.")
    print(f"Output tree: {SPLIT_OUTPUT_DIR}")
    print(f"Thresholds: MIN_WAIST_PROMINENCE_UM={MIN_WAIST_PROMINENCE_UM}, "
          f"MAX_WAIST_RADIUS_UM={MAX_WAIST_RADIUS_UM}, "
          f"MIN_SPLIT_FRAGMENT_UM3={MIN_SPLIT_FRAGMENT_UM3}")

    n_done = 0
    for sample_name, cell_values in grouped.items():
        print(f"\n##### Sample: {sample_name} ({len(cell_values)} cell(s)) #####")
        check_memory_safety(MAX_MEMORY_GB)
        try:
            sample_dir = SEMANTIC_DIR / sample_name
            image, mito_mask, nucleus = load_semantic_sample(sample_dir)
            mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
            if mito_instances_path.exists():
                labels = tifffile.imread(mito_instances_path)
            else:
                labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))
            xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
            scale_zyx = (
                z_spacing_um / EXPANSION_FACTOR,
                xy_pixel_um / EXPANSION_FACTOR,
                xy_pixel_um / EXPANSION_FACTOR,
            )
            prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
            if prefix is None:
                print(f"  WARNING: no cell export found for {sample_name} -- skipping sample")
                continue
            cell_mask = stack_zslice_export(CELLS_DIR, prefix)
        except Exception:
            print(f"  ERROR loading {sample_name} -- skipping entire sample, continuing batch.")
            traceback.print_exc()
            continue

        for cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop in get_cell_crops(image, labels, nucleus, cell_mask):
            if cell_value not in cell_values:
                continue
            del img_crop  # not needed -- this script doesn't render/screenshot
            t0 = time.time()
            print(f"\n=== {sample_name} / cell{cell_value} ===")
            try:
                check_memory_safety(MAX_MEMORY_GB)
                new_lbl_crop, report_rows = process_cell(lbl_crop, scale_zyx, f"{sample_name}/cell{cell_value}")

                out_dir = SPLIT_OUTPUT_DIR / sample_name / f"cell{cell_value}"
                out_dir.mkdir(parents=True, exist_ok=True)

                features, cell_summary = recompute_features(
                    new_lbl_crop, nuc_crop, cell_region_crop, scale_zyx, log_prefix=f"{sample_name}/cell{cell_value}"
                )
                features.to_csv(out_dir / "mito_features.tsv", sep="\t", index=False)
                pd.DataFrame([cell_summary]).to_csv(out_dir / "cell_summary.tsv", sep="\t", index=False)
                tifffile.imwrite(out_dir / "mito_instances_split.tif", new_lbl_crop.astype(np.uint16))
                pd.DataFrame(report_rows).to_csv(out_dir / "split_events.tsv", sep="\t", index=False)

                if report_rows:
                    n_orig_split = len(set(r["original_label"] for r in report_rows))
                    print(f"  {n_orig_split} object(s) split into {len(report_rows)} piece(s) total -> {out_dir}")
                else:
                    print(f"  No splits found -> {out_dir} (unchanged features written for direct comparison)")
                n_done += 1
            except Exception:
                print(f"  ERROR processing {sample_name}/cell{cell_value} -- skipping, continuing batch.")
                traceback.print_exc()
            finally:
                print(f"  done in {time.time() - t0:.1f}s")

        del image, labels, nucleus, cell_mask
        print(f"  freed sample-level arrays for {sample_name}")

    print(f"\n=== ALL DONE: {n_done}/{total_cells} cell(s) processed successfully "
          f"in {time.time() - run_start:.1f}s total ===")


if __name__ == "__main__":
    _main()

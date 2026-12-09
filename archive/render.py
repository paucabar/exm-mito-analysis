"""
3D ExM mitochondria rendering and analysis.

Set SAMPLE_NAME below, then run:
    python render.py

If a per-cell export exists for the sample (data_tom20/qppjct_nhs_tom20_annotations/
export_semantic_cells, stacked via stack_zslice_export), this produces one full
output per annotated cell (outputs/<SAMPLE_NAME>/cell1/, cell2/, ...) instead of
one combined per-image output -- each cell is the real unit of analysis. Not
mandatory: a sample with no cell export keeps exactly the single-image behaviour.
"""
from __future__ import annotations

import functools
import os
import time

# Headless batch runs redirect stdout to a log file; Python block-buffers
# stdout when it isn't a terminal, so without this, a long-running sample can
# sit for many minutes with an empty-looking log even though it's actively
# working -- every print below now flushes immediately instead.
print = functools.partial(print, flush=True)

# ── CONFIG ────────────────────────────────────────────────────────────────────
# MITO_RENDER_SAMPLE / MITO_RENDER_HEADLESS env vars let batch runs override
# these without editing the file each time; both default to the values below.
SAMPLE_NAME      = os.environ.get("MITO_RENDER_SAMPLE", "BMP4-1")
# Legacy prototype samples: "Control-1", "BMP4-1"
# QuPath semantic-export samples (data_tom20/exmseg_data/): e.g.
#   "2_nsc2_1_trial_nhsesterstarred_dapi_airyscan_processing"
#   "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing"
#   "nmat_nhs_tom20_airyscanprocessing"
KEEP_VIEWER_OPEN = os.environ.get("MITO_RENDER_HEADLESS") != "1"
EXPANSION_FACTOR = 4.0
SKEL_DOWNSAMPLE  = 4
MIN_VOLUME_UM3   = 0.005
MIN_NUCLEUS_VOLUME_UM3 = 3.0  # ~300,000 voxels at native ExM scale. Calibrated
# against real GT nucleus annotations (2026-07-26): smallest real nucleus across
# 3 annotated volumes was 2.41M voxels/solidity>=0.767; largest noise blob seen
# in real predictions was 122K voxels/solidity<=0.702 -- a ~20x volume gap and a
# clean solidity gap. This sits with margin below the smallest known real value
# (favouring false positives over false negatives) but above all observed noise.
MIN_NUCLEUS_SOLIDITY = 0.7  # second, independent filter -- see filter_nucleus_by_volume
MAX_ELONGATION   = 20.0
MAX_ELONGATION_INDEX = 20.0  # same rationale as MAX_ELONGATION, applied to the corrected major/middle ratio
MAX_FLATNESS_INDEX   = 20.0  # ditto for middle/minor -- both ratios can blow up for a near-degenerate (single-voxel-thin) axis
MIN_BRANCH_UM    = 0.1
CELL_CROP_MARGIN_PX = 10  # native voxels of padding around each cell's own bounding box
NEIGHBOR_RADII_UM = (1.0, 2.0, 5.0)  # CellProfiler MeasureObjectNeighbors-style fixed radii
RADIAL_BIN_WIDTH_UM = 0.5  # shell width for the nucleus-relative mito density profile
MAX_MEMORY_GB = 30.0  # hard abort threshold for screenshot/rotation/story loops -- see
# utils.check_memory_safety. Calibrated after a real near-crash: a ~240M-voxel cell crop
# drove resident memory from ~9GB to ~52GB within minutes on a 63GB machine during
# rendering. 30GB gives a large margin below the machine's real ceiling while still
# comfortably covering normal-sized crops.
# ─────────────────────────────────────────────────────────────────────────────

import re
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

import napari
from napari.utils.colormaps import DirectLabelColormap

from utils import (
    _write_animation,
    assign_instances_to_cells,
    build_feature_volume,
    build_semantic_volume,
    build_skeleton_volume,
    check_memory_safety,
    compute_membrane_distances,
    compute_network_summary,
    compute_neighbor_stats,
    compute_nucleus_distances,
    compute_radial_organelle_profile,
    compute_sphericity,
    clean_cell_mask_fragments,
    connected_components,
    extract_features,
    extract_skeleton_features,
    filter_nucleus_by_volume,
    label_instances,
    load_data,
    load_semantic_sample,
    make_rotation_animation,
    read_imagej_scale,
    save_colorbar,
    save_screenshot,
    stack_zslice_export,
    transparent_colormap,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR     = Path(__file__).parent
LEGACY_DIR   = DATA_DIR / "data"
SEMANTIC_DIR = DATA_DIR / "data_tom20" / "exmseg_data"
CELLS_DIR    = DATA_DIR / "data_tom20" / "qppjct_nhs_tom20_annotations" / "export_semantic_cells" / "labels"
OUTPUT_DIR   = DATA_DIR / "outputs" / SAMPLE_NAME

ORGANELLES = {
    "mitochondria": (1, "orange"),
    "nucleus":      (2, "cornflowerblue"),
}


def get_cell_crops(image, labels, nucleus, cell_mask, margin=CELL_CROP_MARGIN_PX):
    """
    Yield (cell_value, image_crop, labels_crop, nucleus_crop, cell_region_crop)
    for each annotated Cell1/Cell2/... region -- mito/nucleus instances that
    mostly belong to a DIFFERENT cell (via assign_instances_to_cells'
    majority-overlap rule) are zeroed out of each crop, so a cell's own
    bounding box slightly overlapping a neighbour's doesn't leak its
    organelles in. `cell_region_crop` is this cell's own binary footprint
    (cropped to match), needed for distance-to-membrane.
    """
    filtered_labels, mito_cell_of = assign_instances_to_cells(labels, cell_mask)

    nucleus_instances = connected_components(nucleus)
    filtered_nucleus_instances, nuc_cell_of = assign_instances_to_cells(nucleus_instances, cell_mask)

    # Sized off the ORIGINAL instance-label arrays (labels/nucleus_instances),
    # not the filtered ones -- assign_instances_to_cells zeroes out dropped
    # instances but keeps the same ID space, so filtered_labels.max() can be
    # SMALLER than labels.max() if the highest-numbered instance happens to
    # be one that got dropped (mostly outside any annotated cell). Since the
    # LUTs below are indexed by the original arrays (`labels`,
    # `nucleus_instances`), sizing off the filtered arrays' max was an
    # off-by-one-instance bug -- confirmed: crashed on nbmp_tom20_3 with
    # `IndexError: index 485 is out of bounds for axis 0 with size 485`.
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

        # Crop bounds must cover the FULL extent of every organelle instance
        # assigned to this cell, not just the cell annotation's own footprint
        # -- an object can be correctly assigned to this cell by majority
        # overlap yet still extend beyond the cell outline itself (e.g. a
        # mitochondrion only partially inside the drawn boundary). Cropping
        # to the cell's own bbox alone can silently truncate such an object's
        # other Z-slices (verified: caused a real single-Z-slice-thick
        # fragment with a degenerate, infinite solidity value). Union the
        # cell region's bbox with the bbox of every assigned mito/nucleus
        # instance before cropping so nothing gets cut off.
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


class _StepTimer:
    """Prints how long each named stage of the pipeline took, plus a running
    total and the process's current resident memory -- so a headless batch
    run's log shows what it's doing, where the time is going, and (given a
    real near-crash from unbounded memory growth in the rendering stages)
    which stage is actually responsible, instead of finding out only after
    the machine runs out of RAM."""

    def __init__(self, label):
        import psutil
        self._start = time.time()
        self._last = self._start
        self._proc = psutil.Process()
        print(f"--- {label} ---")
        print(f"  [mem] {self._proc.memory_info().rss / 1e9:.2f} GB at start")

    def step(self, name):
        now = time.time()
        mem_gb = self._proc.memory_info().rss / 1e9
        print(f"  [{now - self._last:7.1f}s] {name}  (total {now - self._start:.1f}s, mem {mem_gb:.2f} GB)")
        self._last = now
        check_memory_safety(MAX_MEMORY_GB)

    def total(self):
        return time.time() - self._start


def run_render_pipeline(image, labels, nucleus, scale_zyx, output_dir, viewer_title, cell_region=None):
    """
    Full feature-extraction + napari rendering pipeline for one image/labels/
    nucleus triple. Called once per sample if no cell export exists, or once
    per annotated cell if one does (see the driver at the bottom of this file).

    `cell_region`: this cell's own binary footprint (cropped to match), if
    called from the per-cell path -- enables dist_to_membrane_um. None for
    the no-cell-export fallback (that feature simply isn't computed then).
    """
    timer = _StepTimer(viewer_title)
    output_dir.mkdir(parents=True, exist_ok=True)
    scale_zyx_skel = (
        scale_zyx[0],
        scale_zyx[1] * SKEL_DOWNSAMPLE,
        scale_zyx[2] * SKEL_DOWNSAMPLE,
    )

    _nucleus_voxels_before = int(nucleus.sum())
    nucleus = filter_nucleus_by_volume(nucleus, scale_zyx, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY)
    timer.step("nucleus volume/solidity filter")

    print(f"Output : {output_dir}")
    print(f"Image  : {image.shape}  dtype={image.dtype}  range=[{image.min():.3f}, {image.max():.3f}]")
    print(f"Labels : {labels.shape}  dtype={labels.dtype}")
    print(f"Nucleus: {nucleus.shape}  voxels={nucleus.sum()} (was {_nucleus_voxels_before} before volume filter)")
    print(f"Objects: {int(labels.max())}  (label ids 1-{int(labels.max())})")

    # ── 2 · Feature extraction ────────────────────────────────────────────────
    features = extract_features(labels, scale_zyx)
    n_before = len(features)
    features = features[features["volume_um3"] >= MIN_VOLUME_UM3].copy()
    features["elongation"] = features["elongation"].clip(upper=MAX_ELONGATION)
    features["elongation_index"] = features["elongation_index"].clip(upper=MAX_ELONGATION_INDEX)
    features["flatness_index"] = features["flatness_index"].clip(upper=MAX_FLATNESS_INDEX)
    print(f"\nKept {len(features)} / {n_before} objects (removed {n_before - len(features)} below {MIN_VOLUME_UM3} µm³)")
    timer.step(f"extract_features ({len(features)} objects)")

    sphericity = compute_sphericity(labels, scale_zyx, min_volume_um3=MIN_VOLUME_UM3)
    features = features.merge(sphericity, on="label", how="left")
    timer.step("compute_sphericity")

    skel_features = extract_skeleton_features(
        labels, scale_zyx, min_branch_um=MIN_BRANCH_UM, xy_downsample=SKEL_DOWNSAMPLE
    )
    features = features.merge(skel_features, on="label", how="left")
    timer.step("extract_skeleton_features")

    nucleus_dist = compute_nucleus_distances(labels, nucleus, scale_zyx)
    features = features.merge(nucleus_dist, on="label", how="left")
    timer.step("compute_nucleus_distances")

    if cell_region is not None:
        membrane_dist = compute_membrane_distances(labels, cell_region, scale_zyx)
        features = features.merge(membrane_dist, on="label", how="left")
        timer.step("compute_membrane_distances")

    neighbor_stats = compute_neighbor_stats(labels, scale_zyx, radii_um=NEIGHBOR_RADII_UM)
    features = features.merge(neighbor_stats, on="label", how="left")
    timer.step("compute_neighbor_stats")

    tsv_path = output_dir / "mito_features.tsv"
    features.to_csv(tsv_path, sep="\t", index=False)
    print(f"Features saved -> {tsv_path}")

    # ── 2b · Per-cell summary tables (network complexity + radial profile) ────
    cell_summary = compute_network_summary(features)
    pd.DataFrame([cell_summary]).to_csv(output_dir / "cell_summary.tsv", sep="\t", index=False)
    print(f"Cell summary saved -> {output_dir / 'cell_summary.tsv'}")
    timer.step("compute_network_summary")

    if cell_region is not None:
        radial_profile = compute_radial_organelle_profile(
            labels, nucleus, cell_region, scale_zyx, bin_width_um=RADIAL_BIN_WIDTH_UM
        )
        radial_profile.to_csv(output_dir / "radial_profile.tsv", sep="\t", index=False)
        print(f"Radial profile saved -> {output_dir / 'radial_profile.tsv'}")
        timer.step("compute_radial_organelle_profile")

    # ── 3 · Build volumes ──────────────────────────────────────────────────────
    # NOTE: sphericity and dist_to_membrane are saved to the TSV but never
    # rendered as napari layers (see the NOTE below, section 4) -- building a
    # full-size float32 volume for them here would just be a wasted ~1GB+
    # allocation per crop with nothing ever consuming it.
    feat_idx       = features.set_index("label")
    vol_volume     = build_feature_volume(labels, feat_idx["volume_um3"])
    vol_elong      = build_feature_volume(labels, feat_idx["elongation"])
    vol_solidity   = build_feature_volume(labels, feat_idx["solidity"])
    vol_skel_len   = build_feature_volume(labels, feat_idx["skeleton_length_um"].fillna(0))
    vol_n_branches = build_feature_volume(labels, feat_idx["n_branches"].fillna(0))
    vol_dist_nuc   = build_feature_volume(labels, feat_idx["dist_to_nucleus_um"].fillna(0))
    timer.step("build feature volumes")

    vol_skeleton   = build_skeleton_volume(
        labels, min_branch_um=MIN_BRANCH_UM, scale_zyx=scale_zyx, xy_downsample=SKEL_DOWNSAMPLE
    )
    timer.step("build_skeleton_volume")

    mito_value, _ = ORGANELLES["mitochondria"]
    nuc_value, _  = ORGANELLES["nucleus"]
    vol_semantic  = build_semantic_volume([
        (labels > 0, mito_value),
        (nucleus,    nuc_value),
    ])
    print("Volumes built.")
    timer.step("build_semantic_volume")

    # ── 4 · Napari viewer ──────────────────────────────────────────────────────
    viewer = napari.Viewer(title=f"Mito ExM - {viewer_title}")
    viewer.dims.ndisplay = 3

    viewer.add_image(
        image, name="ExM image", scale=scale_zyx,
        colormap="gray_r", rendering="mip", opacity=0.5,
    )
    viewer.add_labels(labels, name="Mitochondria labels", scale=scale_zyx, opacity=0.8)

    _semantic_colormap = DirectLabelColormap(color_dict={
        0: np.array([0., 0., 0., 0.]),
        **{v: color for _, (v, color) in ORGANELLES.items()},
    })
    viewer.add_labels(
        vol_semantic, name="Organelles", scale=scale_zyx,
        colormap=_semantic_colormap, opacity=0.8,
    )
    viewer.add_image(
        vol_skeleton.astype("float32"), name="Skeleton",
        scale=scale_zyx_skel, colormap="green",
        contrast_limits=(0, 1), rendering="mip", opacity=1.0,
    )

    # NOTE: only render feature-map layers for metrics that already existed
    # pre-overhaul (Solidity 1:1-replaces the dropped Extent) -- newer metrics
    # (sphericity, distance-to-membrane, and anything from items 8-10) are
    # computed and saved to the TSV/summary tables but deliberately NOT
    # rendered as napari layers/screenshots/rotations yet, until it's clear
    # which ones are actually worth the extra render time per instruction.
    _feature_layers = [
        ("Volume (µm³)",             vol_volume,     "magma"),
        ("Elongation",               vol_elong,      "cividis"),
        ("Solidity",                 vol_solidity,   "viridis"),
        ("Skeleton length (µm)",     vol_skel_len,   "YlOrRd"),
        ("Branch count",             vol_n_branches, "cool"),
        ("Distance to nucleus (µm)", vol_dist_nuc,   "RdYlGn"),
    ]
    for layer_name, vol, cmap_name in _feature_layers:
        viewer.add_image(
            vol, name=layer_name, scale=scale_zyx,
            colormap=transparent_colormap(cmap_name),
            contrast_limits=(0.0, float(vol.max()) or 1.0),
            gamma=0.5, rendering="mip", opacity=0.9,
        )
    del _feature_layers  # dropped its own references to the vol_* arrays now that they're in the viewer

    _always_visible = {"ExM image", "Mitochondria labels"}
    for layer in viewer.layers:
        layer.visible = layer.name in _always_visible
    viewer.reset_view()
    timer.step("napari viewer + layers")

    # ── 5 · Screenshots ────────────────────────────────────────────────────────
    CAMERA_OBLIQUE = (0.0, -30.0, 45.0)
    _shots = [
        ("ExM image",              "raw_image",              None,      None, None, None),
        ("Mitochondria labels",    "instance_labels",        None,      None, None, None),
        ("Organelles",             "organelles",             None,      None, None, None),
        ("Volume (µm³)",           "colormap_volume",        "magma",   0, float(vol_volume.max()),                         "Volume (µm³)"),
        ("Elongation",             "colormap_elongation",    "cividis", 0, float(vol_elong.max()),                          "Elongation"),
        ("Solidity",               "colormap_solidity",      "viridis", 0, float(vol_solidity.max()),                       "Solidity"),
        ("Skeleton length (µm)",   "colormap_skel_length",   "YlOrRd",  0, float(vol_skel_len[vol_skel_len > 0].max()) if (vol_skel_len > 0).any() else 1.0,     "Skeleton length (µm)"),
        ("Branch count",           "colormap_n_branches",    "cool",    0, float(vol_n_branches[vol_n_branches > 0].max()) if (vol_n_branches > 0).any() else 1.0, "Branch count"),
        ("Distance to nucleus (µm)", "colormap_dist_nucleus","RdYlGn",  0, float(vol_dist_nuc[vol_dist_nuc > 0].max()) if (vol_dist_nuc > 0).any() else 1.0,     "Distance to nucleus (µm)"),
    ]

    print("\nSaving screenshots...")
    for visible_name, stem, cmap, vmin, vmax, cbar_label in _shots:
        check_memory_safety(MAX_MEMORY_GB)
        for layer in viewer.layers:
            layer.visible = (layer.name == visible_name)
        save_screenshot(viewer, output_dir / f"{stem}.png", camera_angles=CAMERA_OBLIQUE)
        if cmap is not None:
            save_colorbar(output_dir / f"scalebar_{stem}.png", vmin, vmax, cmap, cbar_label)
        print(f"  {stem}.png")
    timer.step("screenshots")

    for layer in viewer.layers:
        layer.visible = True

    # Solidity is only ever shown in the screenshots above -- it's absent
    # from both the rotation set (below) and the story animations, so free
    # its full-size volume (and the napari layer holding it) now rather than
    # carrying it through the rest of the pipeline.
    del viewer.layers["Solidity"]
    del vol_solidity

    # ── 6 · Rotation animations ────────────────────────────────────────────────
    _rotation_layers = [
        ("Mitochondria labels",      "rotation_labels"),
        ("Organelles",               "rotation_organelles"),
        ("Volume (µm³)",             "rotation_volume"),
        ("Elongation",               "rotation_elongation"),
        ("Skeleton length (µm)",     "rotation_skel_length"),
        ("Branch count",             "rotation_n_branches"),
        ("Distance to nucleus (µm)", "rotation_dist_nucleus"),
    ]

    print("\nSaving rotation animations...")
    for layer_name, fname in _rotation_layers:
        for layer in viewer.layers:
            layer.visible = (layer.name == layer_name)
        make_rotation_animation(
            viewer, path=output_dir / f"{fname}_azimuth.gif",
            n_frames=72, elevation=-25.0, sweep_axis="azimuth", fps=12,
            max_memory_gb=MAX_MEMORY_GB,
        )
        make_rotation_animation(
            viewer, path=output_dir / f"{fname}_elevation.gif",
            n_frames=72, azimuth=45.0, sweep_axis="elevation", fps=12,
            max_memory_gb=MAX_MEMORY_GB,
        )
        timer.step(f"rotation: {layer_name}")

    for layer in viewer.layers:
        layer.visible = True

    # The story animations (below) only ever show "ExM image", "Organelles",
    # "Mitochondria labels", and "Branch count" -- Volume, Elongation,
    # Skeleton length, and Distance to nucleus are done being used after the
    # rotations above, so free their full-size volumes (and napari layers)
    # now rather than holding all of them through both story animations too.
    # "Branch count" (vol_n_branches) stays -- it's rendered again below.
    for _layer_name in ("Volume (µm³)", "Elongation", "Skeleton length (µm)", "Distance to nucleus (µm)"):
        del viewer.layers[_layer_name]
    del vol_volume, vol_elong, vol_skel_len, vol_dist_nuc

    # ── 7 · Story animation ────────────────────────────────────────────────────
    STORY_FPS             = 12
    HOLD_FRAMES           = 24
    ROT_FRAMES            = 72
    STORY_AZIMUTH         = 45.0
    STORY_ELEVATION_START = -25.0

    def _set_visible(viewer, names):
        for layer in viewer.layers:
            layer.visible = layer.name in names

    print("\nBuilding story animation...")
    viewer.dims.ndisplay = 3
    viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
    _set_visible(viewer, {"ExM image", "Organelles"})

    _img_full = image.copy()
    _sem_full = vol_semantic.copy()

    # Grow-in-Z reveal: rather than re-copying the FULL volume and zeroing
    # its not-yet-revealed tail on every single Z step (a fresh multi-hundred-
    # MB allocation per iteration on a near-full-frame cell crop), fill one
    # reusable zero buffer incrementally -- slice z only gets written once,
    # on its own iteration, giving byte-identical frames to the old
    # copy-then-truncate approach.
    buf_img = np.zeros_like(_img_full)
    buf_sem = np.zeros_like(_sem_full)

    frames = []
    n_z = _img_full.shape[0]
    for z in range(n_z):
        check_memory_safety(MAX_MEMORY_GB)
        buf_img[z] = _img_full[z]
        buf_sem[z] = _sem_full[z]
        viewer.layers["ExM image"].data  = buf_img
        viewer.layers["Organelles"].data = buf_sem
        frames.append(viewer.screenshot(canvas_only=True))

    viewer.layers["ExM image"].data  = _img_full
    viewer.layers["Organelles"].data = _sem_full
    timer.step("story: Z-sweep reveal")

    for _ in range(HOLD_FRAMES):
        check_memory_safety(MAX_MEMORY_GB)
        frames.append(viewer.screenshot(canvas_only=True))

    _set_visible(viewer, {"Organelles"})
    for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
        check_memory_safety(MAX_MEMORY_GB)
        viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
        frames.append(viewer.screenshot(canvas_only=True))
    timer.step("story: hold + Organelles rotation")

    _set_visible(viewer, {"Mitochondria labels"})
    for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
        check_memory_safety(MAX_MEMORY_GB)
        viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
        frames.append(viewer.screenshot(canvas_only=True))
    timer.step("story: Mitochondria labels rotation")

    _set_visible(viewer, {"Branch count"})
    for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
        check_memory_safety(MAX_MEMORY_GB)
        viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
        frames.append(viewer.screenshot(canvas_only=True))
    timer.step("story: Branch count rotation")

    for layer in viewer.layers:
        layer.visible = layer.name in {"ExM image", "Mitochondria labels"}
    viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
    _write_animation(frames, output_dir / "story.gif", fps=STORY_FPS)
    print(f"Story animation -> {output_dir / 'story.gif'}  ({len(frames)} frames)")
    timer.step("story: write story.gif")

    # ── 8 · Story 2 animation (side-by-side 2D + 3D) ──────────────────────────
    def _sem_to_rgba(sem_slice, alpha_u8):
        h, w = sem_slice.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[sem_slice == 1] = [255, 165,   0, alpha_u8]
        rgba[sem_slice == 2] = [100, 149, 237, alpha_u8]
        return rgba

    def _gray_r_rgb(arr2d):
        a = arr2d.astype(float)
        lo, hi = a.min(), a.max()
        if hi > lo:
            a = (a - lo) / (hi - lo)
        return (cm.get_cmap("gray_r")(a)[:, :, :3] * 255).astype(np.uint8)

    def _make_slice_panel(img_slice, sem_slice, target_h, target_w, mito_alpha=0.5):
        rgb  = Image.fromarray(_gray_r_rgb(img_slice)).convert("RGBA")
        over = Image.fromarray(_sem_to_rgba(sem_slice, int(mito_alpha * 255)), "RGBA")
        panel = Image.alpha_composite(rgb, over).convert("RGB")
        return np.array(panel.resize((target_w, target_h), Image.LANCZOS))

    def _composite(left_arr, right_arr):
        h, w = right_arr.shape[:2]
        left_rgb  = np.array(Image.fromarray(left_arr).resize((w, h), Image.LANCZOS))
        right_rgb = right_arr[:, :, :3]
        return np.concatenate([left_rgb, right_rgb], axis=1)

    def _capture_static(viewer, layer_names, angle_deg):
        _set_visible(viewer, layer_names)
        viewer.camera.angles = (0.0, float(angle_deg), STORY_AZIMUTH)
        return viewer.screenshot(canvas_only=True)[:, :, :3]

    print("\nBuilding story 2 animation (side-by-side)...")
    viewer.dims.ndisplay = 3
    viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
    _set_visible(viewer, {"ExM image", "Organelles"})

    _probe   = viewer.screenshot(canvas_only=True)
    _panel_h = _probe.shape[0]
    _panel_w = _probe.shape[1]

    static_organelles = _capture_static(viewer, {"Organelles"},          STORY_ELEVATION_START)
    static_labels     = _capture_static(viewer, {"Mitochondria labels"}, STORY_ELEVATION_START)
    static_branches   = _capture_static(viewer, {"Branch count"},        STORY_ELEVATION_START)

    frames2 = []

    viewer.dims.ndisplay = 3
    viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
    _set_visible(viewer, {"ExM image", "Organelles"})

    # Reuse the same grow-in-Z buffers from the story-1 sweep above (fully
    # filled by now) instead of allocating fresh ones -- just re-zero them in
    # place before refilling incrementally, same reasoning as section 7.
    buf_img[:] = 0
    buf_sem[:] = 0
    for z in range(n_z):
        check_memory_safety(MAX_MEMORY_GB)
        buf_img[z] = _img_full[z]
        buf_sem[z] = _sem_full[z]
        viewer.layers["ExM image"].data  = buf_img
        viewer.layers["Organelles"].data = buf_sem
        right = viewer.screenshot(canvas_only=True)
        left  = _make_slice_panel(_img_full[z], _sem_full[z], _panel_h, _panel_w)
        frames2.append(_composite(left, right))

    viewer.layers["ExM image"].data  = _img_full
    viewer.layers["Organelles"].data = _sem_full
    timer.step("story2: Z-sweep reveal")

    _set_visible(viewer, {"ExM image", "Organelles"})
    viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
    for _ in range(HOLD_FRAMES):
        check_memory_safety(MAX_MEMORY_GB)
        right = viewer.screenshot(canvas_only=True)
        frames2.append(_composite(static_organelles, right))

    _set_visible(viewer, {"Organelles"})
    for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
        check_memory_safety(MAX_MEMORY_GB)
        viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
        right = viewer.screenshot(canvas_only=True)
        frames2.append(_composite(static_organelles, right))
    timer.step("story2: hold + Organelles rotation")

    _set_visible(viewer, {"Mitochondria labels"})
    for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
        check_memory_safety(MAX_MEMORY_GB)
        viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
        right = viewer.screenshot(canvas_only=True)
        frames2.append(_composite(static_labels, right))
    timer.step("story2: Mitochondria labels rotation")

    _set_visible(viewer, {"Branch count"})
    for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
        check_memory_safety(MAX_MEMORY_GB)
        viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
        right = viewer.screenshot(canvas_only=True)
        frames2.append(_composite(static_branches, right))
    timer.step("story2: Branch count rotation")

    for layer in viewer.layers:
        layer.visible = layer.name in {"ExM image", "Mitochondria labels"}
    viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
    _write_animation(frames2, output_dir / "story_2.gif", fps=STORY_FPS)
    print(f"Story 2 -> {output_dir / 'story_2.gif'}  ({len(frames2)} frames)")
    timer.step("story2: write story_2.gif")

    print(f"\nAll outputs written to {output_dir}  (total {timer.total():.1f}s)")

    if KEEP_VIEWER_OPEN:
        napari.run()
    else:
        viewer.close()


# ── 1 · Load data, then drive per-cell or single-image rendering ─────────────
# Two data layouts are supported:
#   - legacy prototype samples (Control-1, BMP4-1): data/img|mito|nuc/<name>.tif,
#     mito already instance-labelled.
#   - QuPath semantic export samples (see data_tom20/prepare_exmseg_data.py):
#     data_tom20/exmseg_data/<name>/image.tif + labels/{mito,nucleus}.tif,
#     mito is a binary mask and needs connected-component labelling here.
_sample_start = time.time()
print(f"Sample : {SAMPLE_NAME}")

_semantic_sample_dir = SEMANTIC_DIR / SAMPLE_NAME
if _semantic_sample_dir.exists():
    image, mito_mask, nucleus = load_semantic_sample(_semantic_sample_dir)
    _mito_instances_path = _semantic_sample_dir / "labels" / "mito_instances.tif"
    if _mito_instances_path.exists():
        # Precomputed instance labels (e.g. exmseg-2d's or exmseg's
        # border-removal + watershed-reclaim instantiation, run once across
        # the full Z-stack so instance IDs are consistent across slices) --
        # use directly instead of re-deriving instances via a naive 3D
        # connected-components pass.
        labels = tifffile.imread(_mito_instances_path)
        print(f"Using precomputed instance labels: {_mito_instances_path.name}")
    else:
        # Auto-detect a border-aware mito export (values 0/1/2 = bg/interior/
        # border) vs a plain binary mask (values 0/1 only) from the data
        # itself, rather than needing a separate per-sample config flag.
        labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))
    _scale_source = _semantic_sample_dir / "image.tif"
else:
    image, labels = load_data(
        LEGACY_DIR / "img"  / f"{SAMPLE_NAME}.tif",
        LEGACY_DIR / "mito" / f"{SAMPLE_NAME}.tif",
    )
    nucleus = tifffile.imread(LEGACY_DIR / "nuc" / f"{SAMPLE_NAME}.tif").astype(bool)
    _scale_source = LEGACY_DIR / "img" / f"{SAMPLE_NAME}.tif"

_xy_pixel_um, _z_spacing_um = read_imagej_scale(_scale_source)
SCALE_ZYX = (
    _z_spacing_um / EXPANSION_FACTOR,
    _xy_pixel_um  / EXPANSION_FACTOR,
    _xy_pixel_um  / EXPANSION_FACTOR,
)
print(f"Scale  : xy={_xy_pixel_um:.5f} µm/px, z={_z_spacing_um:.5f} µm/slice (read from {_scale_source.name})")

def _slugify(name: str) -> str:
    """Same convention as exmseg/scripts/prepare_exmseg_data.py's slugify() --
    QuPath's original image name (used for cell export filenames) and
    SAMPLE_NAME (the slugified exmseg_data/ folder name) differ in case and
    separators, so matching requires slugifying each cell-export candidate
    the same way rather than assuming they're identical strings."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _find_cell_export_prefix(cells_dir: Path, sample_name: str) -> str | None:
    if not cells_dir.exists():
        return None
    prefixes = {re.sub(r"_z\d+\.ome\.tif$", "", f.name) for f in cells_dir.glob("*_z*.ome.tif")}
    for prefix in prefixes:
        if _slugify(prefix) == sample_name:
            return prefix
    return None


_cell_export_prefix = _find_cell_export_prefix(CELLS_DIR, SAMPLE_NAME)

if _cell_export_prefix is not None:
    cell_mask = stack_zslice_export(CELLS_DIR, _cell_export_prefix)
    cell_mask = clean_cell_mask_fragments(cell_mask)
    n_cells = int(cell_mask.max())
    print(f"Found per-cell export: {n_cells} cell(s) -- rendering one output per cell.")
    for cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop in get_cell_crops(image, labels, nucleus, cell_mask):
        cell_output_dir = OUTPUT_DIR / f"cell{cell_value}"
        print(f"\n=== Cell{cell_value} -> {cell_output_dir} ===")
        try:
            run_render_pipeline(
                img_crop, lbl_crop, nuc_crop, SCALE_ZYX, cell_output_dir, f"{SAMPLE_NAME} / Cell{cell_value}",
                cell_region=cell_region_crop,
            )
        except Exception as e:
            # Measurements (mito_features.tsv) are written early in
            # run_render_pipeline, well before napari/visual rendering --
            # a failure here (e.g. a broken OpenGL/display context) shouldn't
            # discard already-computed measurements or stop the remaining
            # cells/images in a batch from being processed.
            print(f"\nWARNING: visual rendering failed for Cell{cell_value} "
                  f"({type(e).__name__}: {e}) -- measurements were already saved "
                  f"to {cell_output_dir / 'mito_features.tsv'} before this point.")
    print(f"\n=== {SAMPLE_NAME}: all {n_cells} cell(s) done in {time.time() - _sample_start:.1f}s total ===")
else:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        run_render_pipeline(image, labels, nucleus, SCALE_ZYX, OUTPUT_DIR, SAMPLE_NAME)
    except Exception as e:
        print(f"\nWARNING: visual rendering failed ({type(e).__name__}: {e}) -- "
              f"measurements were already saved to {OUTPUT_DIR / 'mito_features.tsv'} before this point.")
    print(f"\n=== {SAMPLE_NAME}: done in {time.time() - _sample_start:.1f}s total ===")

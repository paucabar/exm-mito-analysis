"""
3D ExM mitochondria rendering and analysis.

Set SAMPLE_NAME below, then run:
    python render.py
"""
from __future__ import annotations

import os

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
MIN_BRANCH_UM    = 0.1
# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
import tifffile
from PIL import Image

import napari
from napari.utils.colormaps import DirectLabelColormap

from utils import (
    _write_animation,
    build_feature_volume,
    build_semantic_volume,
    build_skeleton_volume,
    compute_nucleus_distances,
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
    transparent_colormap,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR     = Path(__file__).parent
LEGACY_DIR   = DATA_DIR / "data"
SEMANTIC_DIR = DATA_DIR / "data_tom20" / "exmseg_data"
OUTPUT_DIR   = DATA_DIR / "outputs" / SAMPLE_NAME
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ORGANELLES = {
    "mitochondria": (1, "orange"),
    "nucleus":      (2, "cornflowerblue"),
}

# ── 1 · Load data ─────────────────────────────────────────────────────────────
# Two data layouts are supported:
#   - legacy prototype samples (Control-1, BMP4-1): data/img|mito|nuc/<name>.tif,
#     mito already instance-labelled.
#   - QuPath semantic export samples (see data_tom20/prepare_exmseg_data.py):
#     data_tom20/exmseg_data/<name>/image.tif + labels/{mito,nucleus}.tif,
#     mito is a binary mask and needs connected-component labelling here.
print(f"Sample : {SAMPLE_NAME}")
print(f"Output : {OUTPUT_DIR}")

_semantic_sample_dir = SEMANTIC_DIR / SAMPLE_NAME
if _semantic_sample_dir.exists():
    image, mito_mask, nucleus = load_semantic_sample(_semantic_sample_dir)
    _mito_instances_path = _semantic_sample_dir / "labels" / "mito_instances.tif"
    if _mito_instances_path.exists():
        # Precomputed instance labels (e.g. exmseg-2d's border-removal +
        # watershed-reclaim instantiation, run once across the full Z-stack so
        # instance IDs are consistent across slices) -- use directly instead
        # of re-deriving instances via a naive 3D connected-components pass.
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
SCALE_ZYX_SKEL = (
    SCALE_ZYX[0],
    SCALE_ZYX[1] * SKEL_DOWNSAMPLE,
    SCALE_ZYX[2] * SKEL_DOWNSAMPLE,
)

_nucleus_voxels_before = int(nucleus.sum())
nucleus = filter_nucleus_by_volume(nucleus, SCALE_ZYX, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY)

print(f"Scale  : xy={_xy_pixel_um:.5f} µm/px, z={_z_spacing_um:.5f} µm/slice (read from {_scale_source.name})")
print(f"Image  : {image.shape}  dtype={image.dtype}  range=[{image.min():.3f}, {image.max():.3f}]")
print(f"Labels : {labels.shape}  dtype={labels.dtype}")
print(f"Nucleus: {nucleus.shape}  voxels={nucleus.sum()} (was {_nucleus_voxels_before} before volume filter)")
print(f"Objects: {int(labels.max())}  (label ids 1–{int(labels.max())})")

# ── 2 · Feature extraction ────────────────────────────────────────────────────
features = extract_features(labels, SCALE_ZYX)
n_before = len(features)
features = features[features["volume_um3"] >= MIN_VOLUME_UM3].copy()
features["elongation"] = features["elongation"].clip(upper=MAX_ELONGATION)
print(f"\nKept {len(features)} / {n_before} objects (removed {n_before - len(features)} below {MIN_VOLUME_UM3} µm³)")

skel_features = extract_skeleton_features(
    labels, SCALE_ZYX, min_branch_um=MIN_BRANCH_UM, xy_downsample=SKEL_DOWNSAMPLE
)
features = features.merge(skel_features, on="label", how="left")

nucleus_dist = compute_nucleus_distances(labels, nucleus, SCALE_ZYX)
features = features.merge(nucleus_dist, on="label", how="left")

tsv_path = OUTPUT_DIR / "mito_features.tsv"
features.to_csv(tsv_path, sep="\t", index=False)
print(f"Features saved → {tsv_path}")

# ── 3 · Build volumes ─────────────────────────────────────────────────────────
feat_idx       = features.set_index("label")
vol_volume     = build_feature_volume(labels, feat_idx["volume_um3"])
vol_elong      = build_feature_volume(labels, feat_idx["elongation"])
vol_eqd        = build_feature_volume(labels, feat_idx["equivalent_diameter_area"])
vol_extent     = build_feature_volume(labels, feat_idx["extent"])
vol_skel_len   = build_feature_volume(labels, feat_idx["skeleton_length_um"].fillna(0))
vol_n_branches = build_feature_volume(labels, feat_idx["n_branches"].fillna(0))
vol_dist_nuc   = build_feature_volume(labels, feat_idx["dist_to_nucleus_um"].fillna(0))
vol_skeleton   = build_skeleton_volume(
    labels, min_branch_um=MIN_BRANCH_UM, scale_zyx=SCALE_ZYX, xy_downsample=SKEL_DOWNSAMPLE
)

mito_value, _ = ORGANELLES["mitochondria"]
nuc_value, _  = ORGANELLES["nucleus"]
vol_semantic  = build_semantic_volume([
    (labels > 0, mito_value),
    (nucleus,    nuc_value),
])
print("Volumes built.")

# ── 4 · Napari viewer ─────────────────────────────────────────────────────────
viewer = napari.Viewer(title=f"Mito ExM — {SAMPLE_NAME}")
viewer.dims.ndisplay = 3

viewer.add_image(
    image, name="ExM image", scale=SCALE_ZYX,
    colormap="gray_r", rendering="mip", opacity=0.5,
)
viewer.add_labels(labels, name="Mitochondria labels", scale=SCALE_ZYX, opacity=0.8)

_semantic_colormap = DirectLabelColormap(color_dict={
    0: np.array([0., 0., 0., 0.]),
    **{v: color for _, (v, color) in ORGANELLES.items()},
})
viewer.add_labels(
    vol_semantic, name="Organelles", scale=SCALE_ZYX,
    colormap=_semantic_colormap, opacity=0.8,
)
viewer.add_image(
    vol_skeleton.astype("float32"), name="Skeleton",
    scale=SCALE_ZYX_SKEL, colormap="green",
    contrast_limits=(0, 1), rendering="mip", opacity=1.0,
)

_feature_layers = [
    ("Volume (µm³)",             vol_volume,     "magma"),
    ("Elongation",               vol_elong,      "cividis"),
    ("Equivalent diameter",      vol_eqd,        "viridis"),
    ("Extent",                   vol_extent,     "plasma"),
    ("Skeleton length (µm)",     vol_skel_len,   "YlOrRd"),
    ("Branch count",             vol_n_branches, "cool"),
    ("Distance to nucleus (µm)", vol_dist_nuc,   "RdYlGn"),
]
for layer_name, vol, cmap_name in _feature_layers:
    viewer.add_image(
        vol, name=layer_name, scale=SCALE_ZYX,
        colormap=transparent_colormap(cmap_name),
        contrast_limits=(0.0, float(vol.max())),
        gamma=0.5, rendering="mip", opacity=0.9,
    )

_always_visible = {"ExM image", "Mitochondria labels"}
for layer in viewer.layers:
    layer.visible = layer.name in _always_visible
viewer.reset_view()

# ── 5 · Screenshots ───────────────────────────────────────────────────────────
CAMERA_OBLIQUE = (0.0, -30.0, 45.0)
_shots = [
    ("ExM image",              "raw_image",              None,      None, None, None),
    ("Mitochondria labels",    "instance_labels",        None,      None, None, None),
    ("Organelles",             "organelles",             None,      None, None, None),
    ("Volume (µm³)",           "colormap_volume",        "magma",   0, float(vol_volume.max()),                         "Volume (µm³)"),
    ("Elongation",             "colormap_elongation",    "cividis", 0, float(vol_elong.max()),                          "Elongation"),
    ("Equivalent diameter",    "colormap_eqdiameter",    "viridis", 0, float(vol_eqd.max()),                            "Eq. diameter (µm)"),
    ("Skeleton length (µm)",   "colormap_skel_length",   "YlOrRd",  0, float(vol_skel_len[vol_skel_len > 0].max()),     "Skeleton length (µm)"),
    ("Branch count",           "colormap_n_branches",    "cool",    0, float(vol_n_branches[vol_n_branches > 0].max()), "Branch count"),
    ("Distance to nucleus (µm)", "colormap_dist_nucleus","RdYlGn",  0, float(vol_dist_nuc[vol_dist_nuc > 0].max()),     "Distance to nucleus (µm)"),
]

print("\nSaving screenshots...")
for visible_name, stem, cmap, vmin, vmax, cbar_label in _shots:
    for layer in viewer.layers:
        layer.visible = (layer.name == visible_name)
    save_screenshot(viewer, OUTPUT_DIR / f"{stem}.png", camera_angles=CAMERA_OBLIQUE)
    if cmap is not None:
        save_colorbar(OUTPUT_DIR / f"scalebar_{stem}.png", vmin, vmax, cmap, cbar_label)
    print(f"  {stem}.png")

for layer in viewer.layers:
    layer.visible = True

# ── 6 · Rotation animations ───────────────────────────────────────────────────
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
        viewer, path=OUTPUT_DIR / f"{fname}_azimuth.gif",
        n_frames=72, elevation=-25.0, sweep_axis="azimuth", fps=12,
    )
    make_rotation_animation(
        viewer, path=OUTPUT_DIR / f"{fname}_elevation.gif",
        n_frames=72, azimuth=45.0, sweep_axis="elevation", fps=12,
    )

for layer in viewer.layers:
    layer.visible = True

# ── 7 · Story animation ───────────────────────────────────────────────────────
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

frames = []
n_z = _img_full.shape[0]
for z in range(n_z):
    masked_img = _img_full.copy(); masked_img[z + 1:] = 0
    masked_sem = _sem_full.copy(); masked_sem[z + 1:] = 0
    viewer.layers["ExM image"].data  = masked_img
    viewer.layers["Organelles"].data = masked_sem
    frames.append(viewer.screenshot(canvas_only=True))

viewer.layers["ExM image"].data  = _img_full
viewer.layers["Organelles"].data = _sem_full

for _ in range(HOLD_FRAMES):
    frames.append(viewer.screenshot(canvas_only=True))

_set_visible(viewer, {"Organelles"})
for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
    viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
    frames.append(viewer.screenshot(canvas_only=True))

_set_visible(viewer, {"Mitochondria labels"})
for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
    viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
    frames.append(viewer.screenshot(canvas_only=True))

_set_visible(viewer, {"Branch count"})
for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
    viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
    frames.append(viewer.screenshot(canvas_only=True))

for layer in viewer.layers:
    layer.visible = layer.name in {"ExM image", "Mitochondria labels"}
viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
_write_animation(frames, OUTPUT_DIR / "story.gif", fps=STORY_FPS)
print(f"Story animation → {OUTPUT_DIR / 'story.gif'}  ({len(frames)} frames)")

# ── 8 · Story 2 animation (side-by-side 2D + 3D) ─────────────────────────────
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

for z in range(n_z):
    masked_img = _img_full.copy(); masked_img[z + 1:] = 0
    masked_sem = _sem_full.copy(); masked_sem[z + 1:] = 0
    viewer.layers["ExM image"].data  = masked_img
    viewer.layers["Organelles"].data = masked_sem
    right = viewer.screenshot(canvas_only=True)
    left  = _make_slice_panel(_img_full[z], _sem_full[z], _panel_h, _panel_w)
    frames2.append(_composite(left, right))

viewer.layers["ExM image"].data  = _img_full
viewer.layers["Organelles"].data = _sem_full

_set_visible(viewer, {"ExM image", "Organelles"})
viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
for _ in range(HOLD_FRAMES):
    right = viewer.screenshot(canvas_only=True)
    frames2.append(_composite(static_organelles, right))

_set_visible(viewer, {"Organelles"})
for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
    viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
    right = viewer.screenshot(canvas_only=True)
    frames2.append(_composite(static_organelles, right))

_set_visible(viewer, {"Mitochondria labels"})
for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
    viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
    right = viewer.screenshot(canvas_only=True)
    frames2.append(_composite(static_labels, right))

_set_visible(viewer, {"Branch count"})
for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
    viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
    right = viewer.screenshot(canvas_only=True)
    frames2.append(_composite(static_branches, right))

for layer in viewer.layers:
    layer.visible = layer.name in {"ExM image", "Mitochondria labels"}
viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
_write_animation(frames2, OUTPUT_DIR / "story_2.gif", fps=STORY_FPS)
print(f"Story 2 → {OUTPUT_DIR / 'story_2.gif'}  ({len(frames2)} frames)")

print(f"\nAll outputs written to {OUTPUT_DIR}")

if KEEP_VIEWER_OPEN:
    # Keep viewer open for interactive exploration
    napari.run()
else:
    viewer.close()

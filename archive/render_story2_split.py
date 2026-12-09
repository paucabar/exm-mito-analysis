"""
Generate story_2.gif (side-by-side 2D+3D animation) for every cell already
processed by split_mito_skeleton.py, using the SPLIT instance labels.

split_mito_skeleton.py deliberately skips all napari rendering (that's the
crash-prone part of the pipeline) -- this is the follow-up visualization
pass, run separately and interactively (not as part of the unattended
overnight batch) once the split results themselves are in hand.

Reproduces render.py's "Story 2 animation" section (same layers, camera
angles, frame counts, colors) but built from
outputs_final/<sample>/cellN/mito_instances_split.tif and mito_features.tsv
(for the optional Branch count layer) instead of the original unsplit
labels -- so these gifs show the split boundaries, not the original
segmentation.

By default (MITO_STORY2_FEATURE_LOOPS unset/0) this generates a SIMPLIFIED
gif: Z-sweep reveal -> hold -> Organelles rotation -> Mitochondria-labels
rotation, stopping there. The original "Branch count" (feature-colored)
rotation loop is still fully implemented below, just skipped by default --
set MITO_STORY2_FEATURE_LOOPS=1 to include it again.

MITO_STORY2_SMOOTH=1 writes story_2_smooth.gif instead (story_2.gif is left
untouched): the 3D label layers use display-only object smoothing
(utils.smooth_mito_and_nucleus -- same recipe as the ExM analysis figure's
--smooth renders, itself extended from the AxonPath Fig 4e FIB-SEM render),
resampled to a ~isotropic grid. The left 2D panel and the ExM image MIP
stay on the native, unsmoothed data.

Run: python render_story2_split.py   (mito-render conda env)
"""
from __future__ import annotations

import functools
import os
import re
import time
import traceback
from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

import napari
from napari.utils.colormaps import DirectLabelColormap

print = functools.partial(print, flush=True)

from split_mito_skeleton import (
    SEMANTIC_DIR, CELLS_DIR, EXPANSION_FACTOR, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY,
    find_cell_export_prefix, get_cell_crops,
)
from utils import (
    _write_animation,
    build_feature_volume,
    build_semantic_volume,
    check_memory_safety,
    filter_nucleus_by_volume,
    label_instances,
    load_semantic_sample,
    read_imagej_scale,
    smooth_mito_and_nucleus,
    stack_zslice_export,
    transparent_colormap,
)

DATA_DIR = Path(__file__).parent
SPLIT_DIR = DATA_DIR / "outputs_final"

# See module docstring -- default OFF, keeps the "Branch count" rotation loop
# available without running it on every batch.
STORY2_FEATURE_LOOPS = os.environ.get("MITO_STORY2_FEATURE_LOOPS", "0") == "1"
STORY2_SMOOTH = os.environ.get("MITO_STORY2_SMOOTH", "0") == "1"
STORY2_GIF_NAME = "story_2_smooth.gif" if STORY2_SMOOTH else "story_2.gif"

ORGANELLES = {
    "mitochondria": (1, "orange"),
    "nucleus":      (2, "cornflowerblue"),
}

STORY_FPS             = 12
HOLD_FRAMES            = 24
ROT_FRAMES             = 72
STORY_AZIMUTH          = 45.0
STORY_ELEVATION_START  = -25.0
MAX_MEMORY_GB          = 20.0
# 3D canvas size (h, w) in px. Matches the original story_2.gif batch; without
# it the canvas follows napari's default window size, which depends on the
# display session (a larger one gave ~3x bigger gifs).
CANVAS_HW              = (632, 575)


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


def _set_visible(viewer, names):
    for layer in viewer.layers:
        layer.visible = layer.name in names


def _fix_canvas_size(viewer, target_hw=CANVAS_HW, max_tries=4):
    """Resize the window until a screenshot's canvas is *target_hw*. Window
    chrome (menus, dock widgets) eats an unknown margin, so correct by the
    measured difference rather than guessing it."""
    from qtpy.QtWidgets import QApplication
    for _ in range(max_tries):
        h, w = viewer.screenshot(canvas_only=True).shape[:2]
        dh, dw = target_hw[0] - h, target_hw[1] - w
        if dh == 0 and dw == 0:
            return
        win = viewer.window._qt_window
        viewer.window.resize(win.width() + dw, win.height() + dh)
        QApplication.processEvents()
    h, w = viewer.screenshot(canvas_only=True).shape[:2]
    print(f"  WARNING: canvas is {h}x{w}, wanted {target_hw[0]}x{target_hw[1]}")


def _capture_static(viewer, layer_names, angle_deg):
    _set_visible(viewer, layer_names)
    viewer.camera.angles = (0.0, float(angle_deg), STORY_AZIMUTH)
    return viewer.screenshot(canvas_only=True)[:, :, :3]


def build_story2(image, split_labels, nucleus, features, scale_zyx, output_dir, viewer_title):
    """Same visual result as render.py's "Story 2 animation" section, built
    from the SPLIT labels + their recomputed features instead of the
    original ones. `nucleus` must already be volume/solidity-filtered (see
    the caller)."""
    mito_value, _ = ORGANELLES["mitochondria"]
    nuc_value, _  = ORGANELLES["nucleus"]
    # Native-grid semantic volume: always used for the left 2D slice panel.
    vol_semantic = build_semantic_volume([
        (split_labels > 0, mito_value),
        (nucleus,          nuc_value),
    ])

    # 3D-view volumes: the native ones, or their smoothed ~isotropic
    # resample (label ids preserved, so instance colours match story_2.gif).
    if STORY2_SMOOTH:
        labels_3d, nucleus_3d, scale_3d = smooth_mito_and_nucleus(split_labels, nucleus, scale_zyx)
        vol_semantic_3d = build_semantic_volume([
            (labels_3d > 0, mito_value),
            (nucleus_3d,    nuc_value),
        ])
        del nucleus_3d
    else:
        labels_3d, vol_semantic_3d, scale_3d = split_labels, vol_semantic, scale_zyx

    if STORY2_FEATURE_LOOPS:
        feat_idx = features.set_index("label")
        vol_n_branches = build_feature_volume(labels_3d, feat_idx["n_branches"].fillna(0))

    viewer = napari.Viewer(title=f"Mito ExM (split) - {viewer_title}")
    viewer.dims.ndisplay = 3

    viewer.add_image(
        image, name="ExM image", scale=scale_zyx,
        colormap="gray_r", rendering="mip", opacity=0.5,
    )
    viewer.add_labels(labels_3d, name="Mitochondria labels", scale=scale_3d, opacity=0.8)

    semantic_colormap = DirectLabelColormap(color_dict={
        0: np.array([0., 0., 0., 0.]),
        **{v: color for _, (v, color) in ORGANELLES.items()},
    })
    viewer.add_labels(
        vol_semantic_3d, name="Organelles", scale=scale_3d,
        colormap=semantic_colormap, opacity=0.8,
    )
    if STORY2_SMOOTH:
        for name in ("Mitochondria labels", "Organelles"):
            viewer.layers[name].iso_gradient_mode = "smooth"
    if STORY2_FEATURE_LOOPS:
        viewer.add_image(
            vol_n_branches, name="Branch count", scale=scale_3d,
            colormap=transparent_colormap("cool"),
            contrast_limits=(0.0, float(vol_n_branches.max()) or 1.0),
            gamma=0.5, rendering="mip", opacity=0.9,
        )

    try:
        _fix_canvas_size(viewer)
        viewer.reset_view()
        viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
        _set_visible(viewer, {"ExM image", "Organelles"})

        _probe   = viewer.screenshot(canvas_only=True)
        _panel_h = _probe.shape[0]
        _panel_w = _probe.shape[1]

        static_organelles = _capture_static(viewer, {"Organelles"},          STORY_ELEVATION_START)
        static_labels     = _capture_static(viewer, {"Mitochondria labels"}, STORY_ELEVATION_START)
        if STORY2_FEATURE_LOOPS:
            static_branches = _capture_static(viewer, {"Branch count"}, STORY_ELEVATION_START)

        frames2 = []
        viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
        _set_visible(viewer, {"ExM image", "Organelles"})

        buf_img = np.zeros_like(image)
        buf_sem = np.zeros_like(vol_semantic_3d)
        n_z = image.shape[0]
        n_z_3d = vol_semantic_3d.shape[0]
        z3_done = 0
        for z in range(n_z):
            check_memory_safety(MAX_MEMORY_GB)
            buf_img[z] = image[z]
            # Reveal the 3D grid up to the same physical depth as native
            # slice z (1:1 when not smoothing).
            z3_end = n_z_3d if z == n_z - 1 else min(int(round((z + 1) * n_z_3d / n_z)), n_z_3d)
            buf_sem[z3_done:z3_end] = vol_semantic_3d[z3_done:z3_end]
            z3_done = max(z3_done, z3_end)
            viewer.layers["ExM image"].data  = buf_img
            viewer.layers["Organelles"].data = buf_sem
            right = viewer.screenshot(canvas_only=True)
            left  = _make_slice_panel(image[z], vol_semantic[z], _panel_h, _panel_w)
            frames2.append(_composite(left, right))
        viewer.layers["ExM image"].data  = image
        viewer.layers["Organelles"].data = vol_semantic_3d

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

        _set_visible(viewer, {"Mitochondria labels"})
        for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
            check_memory_safety(MAX_MEMORY_GB)
            viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
            right = viewer.screenshot(canvas_only=True)
            frames2.append(_composite(static_labels, right))

        if STORY2_FEATURE_LOOPS:
            _set_visible(viewer, {"Branch count"})
            for angle in np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False):
                check_memory_safety(MAX_MEMORY_GB)
                viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
                right = viewer.screenshot(canvas_only=True)
                frames2.append(_composite(static_branches, right))

        _write_animation(frames2, output_dir / STORY2_GIF_NAME, fps=STORY_FPS)
        print(f"  {STORY2_GIF_NAME} -> {output_dir / STORY2_GIF_NAME}  ({len(frames2)} frames)")
    finally:
        viewer.close()


def discover_split_cells():
    # MITO_STORY2_SAMPLE_FILTER: comma-separated substrings -- only samples
    # whose name contains one of them are processed. Lets a single-sample
    # test run (e.g. re-checking a fix) skip the other 8 without editing
    # this file, same override pattern as render.py's MITO_RENDER_SAMPLE.
    sample_filter = os.environ.get("MITO_STORY2_SAMPLE_FILTER")
    filters = [f.strip() for f in sample_filter.split(",")] if sample_filter else None

    grouped = {}
    for sample_dir in sorted(SPLIT_DIR.iterdir()):
        if not sample_dir.is_dir():
            continue
        if filters is not None and not any(f in sample_dir.name for f in filters):
            continue
        cells = []
        for cell_dir in sorted(sample_dir.glob("cell*")):
            if (cell_dir / "mito_instances_split.tif").exists():
                m = re.match(r"cell(\d+)$", cell_dir.name)
                if m:
                    cells.append(int(m.group(1)))
        if cells:
            grouped[sample_dir.name] = sorted(cells)
    return grouped


def _main():
    run_start = time.time()
    grouped = discover_split_cells()
    total_cells = sum(len(v) for v in grouped.values())
    print(f"Found {len(grouped)} sample(s), {total_cells} cell(s) with split results to render story_2 for.")

    n_done = 0
    for sample_name, cell_values in grouped.items():
        print(f"\n##### Sample: {sample_name} ({len(cell_values)} cell(s)) #####")
        try:
            sample_dir = SEMANTIC_DIR / sample_name
            image, mito_mask, nucleus = load_semantic_sample(sample_dir)
            mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
            if mito_instances_path.exists():
                labels = tifffile.imread(mito_instances_path)
            else:
                labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))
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
            t0 = time.time()
            cell_dir = SPLIT_DIR / sample_name / f"cell{cell_value}"
            print(f"\n=== {sample_name} / cell{cell_value} -> {cell_dir} ===")
            try:
                split_labels = tifffile.imread(cell_dir / "mito_instances_split.tif")
                features = pd.read_csv(cell_dir / "mito_features.tsv", sep="\t")
                xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
                scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)
                nucleus_filtered = filter_nucleus_by_volume(nuc_crop, scale_zyx, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY)

                check_memory_safety(MAX_MEMORY_GB)
                build_story2(img_crop, split_labels, nucleus_filtered, features, scale_zyx, cell_dir, f"{sample_name}/cell{cell_value}")
                n_done += 1
            except Exception:
                print(f"  ERROR generating story_2 for {sample_name}/cell{cell_value} -- skipping, continuing batch.")
                traceback.print_exc()
            finally:
                print(f"  done in {time.time() - t0:.1f}s")

        del image, labels, nucleus, cell_mask

    print(f"\n=== ALL DONE: {n_done}/{total_cells} story_2.gif(s) generated in {time.time() - run_start:.1f}s total ===")
    print("(headless -- no napari.run(), each viewer closed after its gif)")


if __name__ == "__main__":
    _main()

"""
Generate story_3_clip.gif -- a "peel the cell open" reveal animation, built
for BD/BMP4 cells only (the spatial/Delaunay-clustering analysis gave no
clear condition-level result -- see project_spatial_morphology_analysis
memory -- so this is a qualitative visual instead, not a statistics figure).

Sequence (camera fixed in 3D throughout, no z-sweep intro like story_2.gif):
1. Hold: translucent cell mask (nucleus visible inside it), mitochondria not
   yet visible.
2. Clip sweep: a single moving plane, oriented along the fixed camera's view
   direction (sweeping from the viewer towards the "back" of the cell), cuts
   the cell mask away -- and, via a SECOND clipping plane at the same
   position but with the OPPOSITE normal on the mitochondria-labels layer,
   simultaneously reveals mitochondria (per-instance label colors) in the
   region the mask has already receded from. Nucleus is never clipped.
3. Once the cell mask is fully gone and all mitochondria revealed: labels
   switch to a volume_um3 colormap (magma, matching render.py's "Volume"
   layer convention), and the cell's Delaunay graph (the same
   nucleus/hull-filtered edge set analyze_mito_delaunay.py already computed
   and wrote to delaunay_edges.tsv -- not a fresh triangulation) fades in,
   a dim gray (not full white -- too glaring/blown-out against the busy
   scene) so it doesn't compete visually with the magma mitochondria.
4. Slow turntable rotation of the mitochondria+graph scene.
5. Mitochondria removed (no stop/hold at the transition -- rotation just
   keeps going at the same pace), leaving just the graph (nodes + edges).
   A few frames later (a small beat, not a full stop) edges switch from
   dim gray to a length_um colormap, then the rotation continues for a
   second loop of matching length.

Run: python render_story3_clip.py   (mito-render conda env)
MITO_STORY3_SAMPLE_FILTER: comma-separated substrings, same convention as
render_story2_split.py's MITO_STORY2_SAMPLE_FILTER -- for testing one cell
at a time before batching all 6.
"""
from __future__ import annotations

import functools
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import napari
from napari.layers.utils.plane import ClippingPlane
from skimage.measure import regionprops

print = functools.partial(print, flush=True)

from split_mito_skeleton import (
    SEMANTIC_DIR, CELLS_DIR, EXPANSION_FACTOR, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY,
    find_cell_export_prefix, get_cell_crops,
)
from utils import (
    _write_animation,
    build_feature_volume,
    check_memory_safety,
    filter_nucleus_by_volume,
    label_instances,
    load_semantic_sample,
    read_imagej_scale,
    stack_zslice_export,
    transparent_colormap,
)

DATA_DIR = Path(__file__).parent
SPLIT_DIR = DATA_DIR / "outputs_final"
EDGES_PATH = SPLIT_DIR / "comparison" / "spatial" / "delaunay_edges.tsv"

# Same (sample, cell_value) -> (condition, cell_label) convention as every
# other stats/render script this session -- BD/BMP4 only, no Control cells.
FILE_MAP = {
    ("bn_nhsesterstarred_tom20488_1_airyscan_processing", 1): ("BD", "bn_1"),
    ("bn_nhsesterstarred_tom20488_2_airyscan_processing", 1): ("BD", "bn_2"),
    ("bn_nhsesterstarred_tom20488_3_airyscan_processing", 1): ("BD", "bn_3"),
    ("nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", 1): ("BMP4", "nbmp_cx43_1"),
    ("nbmp_tom20_2_airyscan_processing", 1): ("BMP4", "nbmp_tom20_2"),
    ("nbmp_tom20_3_airyscan_processing", 1): ("BMP4", "nbmp_tom20_3"),
}

STORY_FPS             = 12
HOLD_FRAMES_START      = 12
CLIP_FRAMES            = 72
HOLD_FRAMES_END        = 24
ROT_FRAMES             = 72
GRAPH_ROT_FRAMES       = ROT_FRAMES  # same pace/duration as the mito+graph rotation, no separate hold in between
EDGE_COLOR_SWITCH_PAUSE_FRAMES = 8    # small static pause bridging mito-disappear -> edge-recolor, before the graph-only loop starts
STORY_AZIMUTH          = 45.0
STORY_ELEVATION_START  = -25.0
CLIP_PAD_FRAC          = 0.08  # fraction of sweep range added past each extreme, so start/end are fully un/clipped
MAX_MEMORY_GB          = 20.0


def _sweep_positions(content_mask, normal_world, scale_zyx, n_frames):
    """t-parametrised plane positions along `normal_world` (unit length,
    WORLD/physical coordinates) that sweep `content_mask`'s true extent, with
    padding so frame 0 clips nothing and the last frame clips everything.

    napari's docs describe ClippingPlane position/normal as "sliced data
    coordinates", but empirically (verified with a direct scaled-vs-unscaled
    A/B screenshot test before trusting this) that's only true for an
    UNSCALED layer -- for a layer created with `scale=`, the plane must be
    given in WORLD coordinates (data * scale) or it silently clips relative
    to a position far outside the actual (physically tiny, anisotropic z<<xy)
    volume, which reads as either "nothing ever clips" or "everything is
    already clipped" depending on sign. Content is restricted to the
    mitochondria/nucleus (not the full cell mask) for a second reason: the
    cell's real shape can include long, mostly-empty membrane protrusions
    that would otherwise swallow most of the sweep's frame budget with
    nothing visibly changing.
    """
    coords_world = np.argwhere(content_mask) * np.array(scale_zyx)
    center = coords_world.mean(axis=0)
    proj = (coords_world - center) @ normal_world
    t_min, t_max = proj.min(), proj.max()
    pad = (t_max - t_min) * CLIP_PAD_FRAC
    ts = np.linspace(t_min - pad, t_max + pad, n_frames)
    return [tuple(center + t * normal_world) for t in ts]


def _load_cell_edges(cell_label, labels_in_cell):
    """Delaunay edges for this cell only, as (start_vox, direction_vox)
    pairs plus their length_um -- reuses the already-filtered edge list
    from analyze_mito_delaunay.py, not a fresh triangulation."""
    edges_df = pd.read_csv(EDGES_PATH, sep="\t")
    cell_edges = edges_df[edges_df["cell"] == cell_label]
    vectors, lengths = [], []
    for _, row in cell_edges.iterrows():
        li, lj = int(row["label_i"]), int(row["label_j"])
        if li in labels_in_cell and lj in labels_in_cell:
            start = labels_in_cell[li]
            direction = labels_in_cell[lj] - start
            vectors.append([start, direction])
            lengths.append(float(row["length_um"]))
    vectors = np.array(vectors) if vectors else np.zeros((0, 2, 3))
    return vectors, np.array(lengths)


def build_story3_clip(image_shape, split_labels, nucleus_filtered, cell_region_crop,
                       features, cell_label, scale_zyx, output_dir, viewer_title):
    vol_volume = build_feature_volume(split_labels, features.set_index("label")["volume_um3"])

    # Restrict graph nodes to the volume-filtered label set (same convention
    # as analyze_mito_delaunay.py) -- mito_instances_split.tif still holds a
    # few pre-filter debris labels that were never real graph nodes.
    keep_labels = set(features["label"].astype(int))
    props = regionprops(split_labels)
    labels_in_cell = {p.label: np.array(p.centroid) for p in props if p.label in keep_labels}
    vectors, edge_lengths = _load_cell_edges(cell_label, labels_in_cell)
    node_points = np.array(list(labels_in_cell.values())) if labels_in_cell else np.zeros((0, 3))
    print(f"  {len(vectors)} Delaunay edges, {len(node_points)} nodes for this cell")

    viewer = napari.Viewer(title=f"Mito ExM (clip reveal) - {viewer_title}")
    viewer.window.resize(1100, 850)  # default/inherited window size is unreliable (can end up tiny/oddly proportioned)
    viewer.dims.ndisplay = 3

    # rendering="iso" (not "translucent", not "mip") -- translucent's
    # accumulated-opacity-along-the-ray look is angle-dependent (a ray that
    # crosses more of the object looks much darker/denser than one grazing
    # it), which on rotation made both layers flicker between "barely
    # visible" and "much darker" depending on view angle. Plain MIP is
    # angle-independent but reads flat/2D (no shading). Isosurface rendering
    # gives real lit-surface shading/depth cues from surface normals while
    # staying visually consistent across very different camera angles
    # (verified with a direct side-by-side comparison against
    # attenuated_mip/average before picking this).
    # "autumn" (not gray, not "Oranges" -- too brown/muddy under iso shading)
    # -- vivid warm complementary partner to the nucleus's cool "Blues", so
    # the two read as clearly distinct structures rather than a neutral gray
    # shell around a blue core. Chosen from a 5-candidate side-by-side
    # comparison (autumn/YlOrRd/spring/Wistia/OrRd); see
    # feedback_colormaps memory for the full candidate list.
    cell_layer = viewer.add_image(
        cell_region_crop.astype(np.uint8) * 255, name="Cell mask", scale=scale_zyx,
        colormap=transparent_colormap("autumn"), opacity=0.55, rendering="iso", iso_threshold=0.3,
    )
    nucleus_layer = viewer.add_image(
        nucleus_filtered.astype(np.uint8) * 255, name="Nucleus", scale=scale_zyx,
        colormap=transparent_colormap("Blues"), opacity=0.7, rendering="iso", iso_threshold=0.3,
    )
    mito_labels_layer = viewer.add_labels(
        split_labels, name="Mitochondria labels", scale=scale_zyx, opacity=0.9,
    )
    # gamma=1.0 (not render.py's usual 0.5) -- 0.5 brightens strongly enough
    # that many objects wash out toward magma's pale yellow/white end instead
    # of showing real color variation (confirmed with a direct gamma
    # comparison: 0.5 read as "too bright", 1.0 kept clear per-object color
    # differences at the same opacity).
    mito_volume_layer = viewer.add_image(
        vol_volume, name="Mitochondria volume", scale=scale_zyx,
        colormap=transparent_colormap("magma"),
        contrast_limits=(0.0, float(vol_volume.max()) or 1.0),
        gamma=1.0, rendering="mip", opacity=0.9,
    )
    mito_volume_layer.visible = False  # visible=False at construction is broken in napari 0.7 (see render.py)

    # Edges start dim gray, not full white (stage 3/4, alongside
    # mitochondria) -- full white read as too bright/glaring against the
    # busy scene, making individual overlapping edges hard to tell apart.
    # Switched to a length_um colormap (viridis) a few frames after mito is
    # removed in stage 5, as a cheap, already-computed proxy for "does this
    # connection cross the cell interior or stay local": short edges are
    # typically immediate neighbors, long edges more often bridge across
    # open/interior space.
    #
    # `edge_colormap` is deliberately NOT passed at construction -- doing so
    # (even alongside edge_color="white") silently activates colormap mode
    # immediately, so edges never actually render white (confirmed by
    # comparing edge_color_mode/values before and after the intended
    # switch -- both were "colormap" from the start). Both `features` and
    # `edge_colormap` are set only at the stage 5 transition below, together
    # with the edge_color reassignment.
    has_edges = len(edge_lengths) > 0
    delaunay_layer = viewer.add_vectors(
        vectors, name="Delaunay graph", scale=scale_zyx, edge_color="#999999", edge_width=2.0, length=1.0,
    )
    delaunay_layer.visible = False
    nodes_layer = viewer.add_points(
        node_points, name="Delaunay nodes", scale=scale_zyx,
        size=3.0, face_color="white", border_width=0,
    )
    nodes_layer.visible = False

    try:
        viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
        viewer.reset_view()
        viewer.camera.angles = (0.0, STORY_ELEVATION_START, STORY_AZIMUTH)
        view_direction = np.array(viewer.camera.view_direction, dtype=float)
        normal_world = view_direction / np.linalg.norm(view_direction)

        frames = []
        content_mask = (split_labels > 0) | nucleus_filtered.astype(bool)
        sweep_positions = _sweep_positions(content_mask, normal_world, scale_zyx, CLIP_FRAMES)
        start_position = sweep_positions[0]

        # Stage 1: hold -- cell mask fully present, mito labels fully clipped
        # away (opposite normal, so nothing has been "revealed" yet).
        cell_layer.experimental_clipping_planes = [
            ClippingPlane(position=start_position, normal=tuple(normal_world), enabled=False)
        ]
        mito_labels_layer.experimental_clipping_planes = [
            ClippingPlane(position=start_position, normal=tuple(-normal_world), enabled=True)
        ]
        for _ in range(HOLD_FRAMES_START):
            check_memory_safety(MAX_MEMORY_GB)
            frames.append(viewer.screenshot(canvas_only=True)[:, :, :3])

        # Stage 2: clip sweep -- cell mask peels away, mito labels reveal in
        # the same swept region (mirrored normal, same moving position).
        for position in sweep_positions:
            check_memory_safety(MAX_MEMORY_GB)
            cell_layer.experimental_clipping_planes = [
                ClippingPlane(position=position, normal=tuple(normal_world), enabled=True)
            ]
            mito_labels_layer.experimental_clipping_planes = [
                ClippingPlane(position=position, normal=tuple(-normal_world), enabled=True)
            ]
            frames.append(viewer.screenshot(canvas_only=True)[:, :, :3])

        # Stage 3/4: cell mask gone, mito switches to volume colormap (no
        # clipping -- everything already revealed), Delaunay graph appears,
        # hold then rotate.
        cell_layer.visible = False
        mito_labels_layer.visible = False
        mito_volume_layer.visible = True
        delaunay_layer.visible = True

        for _ in range(HOLD_FRAMES_END):
            check_memory_safety(MAX_MEMORY_GB)
            frames.append(viewer.screenshot(canvas_only=True)[:, :, :3])

        main_rot_angles = np.linspace(STORY_ELEVATION_START, STORY_ELEVATION_START + 360, ROT_FRAMES, endpoint=False)
        for angle in main_rot_angles:
            check_memory_safety(MAX_MEMORY_GB)
            viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
            frames.append(viewer.screenshot(canvas_only=True)[:, :, :3])

        # Stage 5: mitochondria removed, graph (nodes + edges) only. A small
        # STATIC pause (camera frozen, not baked into ongoing rotation) sits
        # between mito disappearing and the edge-color switch -- short
        # enough not to read as a dead stop (the earlier 12-frame hold was
        # too long), but long enough that the two changes register as two
        # separate beats before the second rotation loop begins.
        mito_volume_layer.visible = False
        nodes_layer.visible = True
        last_angle = float(main_rot_angles[-1])

        for _ in range(EDGE_COLOR_SWITCH_PAUSE_FRAMES // 2):
            check_memory_safety(MAX_MEMORY_GB)
            frames.append(viewer.screenshot(canvas_only=True)[:, :, :3])

        if has_edges:
            delaunay_layer.features = {"length_um": edge_lengths}
            delaunay_layer.edge_colormap = "viridis"
            delaunay_layer.edge_color = "length_um"

        for _ in range(EDGE_COLOR_SWITCH_PAUSE_FRAMES - EDGE_COLOR_SWITCH_PAUSE_FRAMES // 2):
            check_memory_safety(MAX_MEMORY_GB)
            frames.append(viewer.screenshot(canvas_only=True)[:, :, :3])

        for angle in np.linspace(last_angle, last_angle + 360, GRAPH_ROT_FRAMES, endpoint=False):
            check_memory_safety(MAX_MEMORY_GB)
            viewer.camera.angles = (0.0, float(angle), STORY_AZIMUTH)
            frames.append(viewer.screenshot(canvas_only=True)[:, :, :3])

        out_path = output_dir / "story_3_clip.gif"
        _write_animation(frames, out_path, fps=STORY_FPS)
        print(f"  story_3_clip.gif -> {out_path}  ({len(frames)} frames)")
    finally:
        viewer.close()


def _main():
    run_start = time.time()
    sample_filter = os.environ.get("MITO_STORY3_SAMPLE_FILTER")
    filters = [f.strip() for f in sample_filter.split(",")] if sample_filter else None

    targets = [
        (sample_name, cell_value, condition, cell_label)
        for (sample_name, cell_value), (condition, cell_label) in FILE_MAP.items()
        if filters is None or any(f in sample_name or f in cell_label for f in filters)
    ]
    print(f"Found {len(targets)} cell(s) targeted for story_3_clip.gif (BD/BMP4 only).")

    n_done = 0
    for sample_name, cell_value, condition, cell_label in targets:
        t0 = time.time()
        cell_dir = SPLIT_DIR / sample_name / f"cell{cell_value}"
        print(f"\n=== {condition} / {cell_label} ({sample_name} cell{cell_value}) -> {cell_dir} ===")
        try:
            sample_dir = SEMANTIC_DIR / sample_name
            image, mito_mask, nucleus = load_semantic_sample(sample_dir)
            prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
            if prefix is None:
                print(f"  WARNING: no cell export found for {sample_name} -- skipping")
                continue
            cell_mask = stack_zslice_export(CELLS_DIR, prefix)

            # Instance-labeled mito for cropping (same convention as
            # render_story2_split.py/analyze_mito_delaunay.py) -- passing
            # the raw binary/border-aware mito_mask directly to
            # get_cell_crops() instead is wrong (assign_instances_to_cells
            # expects real per-object IDs) and can silently shift the
            # computed crop bounding box; only surfaced as a hard shape
            # mismatch against mito_instances_split.tif on bn_3, but was
            # equally wrong (just not shape-visibly so) for every other cell.
            mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
            if mito_instances_path.exists():
                mito_instance_labels = tifffile.imread(mito_instances_path)
            else:
                mito_instance_labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))

            split_labels = tifffile.imread(cell_dir / "mito_instances_split.tif")
            features = pd.read_csv(cell_dir / "mito_features.tsv", sep="\t")
            xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
            scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)

            nuc_crop = cell_region_crop = None
            for cv, _img_crop, _lbl_crop, nuc_c, cell_region_c in get_cell_crops(image, mito_instance_labels, nucleus, cell_mask):
                if cv == cell_value:
                    nuc_crop, cell_region_crop = nuc_c, cell_region_c
                    break
            if nuc_crop is None:
                raise RuntimeError(f"cell{cell_value} not found via get_cell_crops for {sample_name}")
            if split_labels.shape != nuc_crop.shape:
                raise RuntimeError(f"shape mismatch: split labels {split_labels.shape} vs masks {nuc_crop.shape}")
            nucleus_filtered = filter_nucleus_by_volume(nuc_crop, scale_zyx, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY)

            check_memory_safety(MAX_MEMORY_GB)
            build_story3_clip(
                split_labels.shape, split_labels, nucleus_filtered, cell_region_crop,
                features, cell_label, scale_zyx, cell_dir, f"{sample_name}/cell{cell_value}",
            )
            n_done += 1
            del image, mito_mask, nucleus, cell_mask
        except Exception:
            print(f"  ERROR generating story_3_clip for {sample_name}/cell{cell_value} -- skipping, continuing batch.")
            traceback.print_exc()
        finally:
            print(f"  done in {time.time() - t0:.1f}s")

    print(f"\n=== ALL DONE: {n_done}/{len(targets)} story_3_clip.gif(s) generated in {time.time() - run_start:.1f}s total ===")


if __name__ == "__main__":
    _main()

"""
Visualize the 'hollow' region as: a compact cavity ENCLOSED BY mitochondria
(not just any low-density cytoplasm, which was wrong -- it picked up open
cell-periphery areas with no mito nearby at all, confirmed visually).

Method: binary_closing on the mito mask fills small gaps BETWEEN individual
mitochondria (normal inter-organelle spacing) without filling large open
areas that were never surrounded by mito to begin with. The newly-filled
voxels (closed & ~mito & cytoplasm) are candidate hollows; keep the largest
connected one AND require most of its immediate boundary shell to actually
be mito (confirms "surrounded", not just "adjacent to some mito somewhere").

Only 3 representative GT cells (one per condition) -- fast visual check
before re-running on the full 9-cell set.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label

from utils import (
    assign_instances_to_cells,
    connected_components,
    label_instances,
    load_semantic_sample,
    read_imagej_scale,
    stack_zslice_export,
)

DATA_DIR = Path(__file__).parent
SEMANTIC_DIR = DATA_DIR / "data_tom20" / "exmseg_data"
CELLS_DIR = DATA_DIR / "data_tom20" / "qppjct_nhs_tom20_annotations" / "export_semantic_cells" / "labels"
COMPARISON_DIR = DATA_DIR / "outputs" / "comparison"
EXPANSION_FACTOR = 4.0
CELL_CROP_MARGIN_PX = 10
CLOSING_RADIUS_UM = 1.2   # fills gaps up to ~this size between individual mitochondria
MIN_SURROUND_FRACTION = 0.65  # of the hollow's boundary shell that must be mito


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_cell_export_prefix(cells_dir, sample_name):
    prefixes = {re.sub(r"_z\d+\.ome\.tif$", "", f.name) for f in cells_dir.glob("*_z*.ome.tif")}
    for prefix in prefixes:
        if slugify(prefix) == sample_name:
            return prefix
    return None


def get_cell_crops(image, labels, nucleus, cell_mask, margin=CELL_CROP_MARGIN_PX):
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


def find_enclosed_hollow(mito_mask, cytoplasm, scale_zyx):
    # Closing via two EDT passes instead of scipy's structuring-element
    # binary_closing -- at this physical radius (1.2um), the equivalent
    # structuring element is ~195 voxels across in XY (voxels are tiny after
    # expansion-factor correction), which made scipy's footprint-based
    # binary_dilation blow up with a MemoryError. EDT-based morphology is
    # O(N) regardless of radius (same technique already used safely
    # elsewhere in this pipeline, e.g. compute_membrane_distances).
    dist_to_mito = distance_transform_edt(~mito_mask, sampling=scale_zyx)
    dilated = dist_to_mito <= CLOSING_RADIUS_UM
    dist_inside_dilated = distance_transform_edt(dilated, sampling=scale_zyx)
    closed = dist_inside_dilated >= CLOSING_RADIUS_UM
    # closed is a (conservative) erosion of `dilated` -- OR it back with the
    # original mito mask so we get the full standard closing = dilate then
    # erode, not just the "core" of the dilated region.
    closed = closed | mito_mask
    filled_gaps = closed & ~mito_mask & cytoplasm

    comp, n = cc_label(filled_gaps)
    if n == 0:
        return None
    sizes = np.bincount(comp.ravel())
    sizes[0] = 0

    # Check candidates largest-first; keep the first one whose boundary
    # shell is mostly actual mito (confirms "surrounded", not a filling
    # artifact along an open edge).
    for candidate_id in np.argsort(sizes)[::-1]:
        if sizes[candidate_id] == 0:
            break
        blob = comp == candidate_id
        shell = binary_dilation(blob) & ~blob
        if shell.sum() == 0:
            continue
        surround_frac = mito_mask[shell].sum() / shell.sum()
        if surround_frac >= MIN_SURROUND_FRACTION:
            return blob, float(surround_frac), int(sizes[candidate_id])
    return None


SAMPLES = [
    ("Control", "2_nsc2_1_trial_nhsesterstarred_dapi_airyscan_processing"),
    ("BMP4",    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing"),
    ("BD",      "bn_nhsesterstarred_tom20488_2_airyscan_processing"),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 6))

for ax, (condition, sample_name) in zip(axes, SAMPLES):
    sample_dir = SEMANTIC_DIR / sample_name
    image, mito_mask_full, nucleus = load_semantic_sample(sample_dir)
    mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
    if mito_instances_path.exists():
        labels = tifffile.imread(mito_instances_path)
    else:
        labels = label_instances(mito_mask_full, has_border=bool(mito_mask_full.max() > 1))

    xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
    scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)

    prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
    cell_mask = stack_zslice_export(CELLS_DIR, prefix)

    cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop = next(
        get_cell_crops(image, labels, nucleus, cell_mask)
    )

    cytoplasm = cell_region_crop.astype(bool) & ~nuc_crop.astype(bool)
    mito_bool = lbl_crop > 0

    result = find_enclosed_hollow(mito_bool, cytoplasm, scale_zyx)

    if result is not None:
        # A full-Z max-intensity-projection was hiding the hollow entirely --
        # mito present ANYWHERE along a Z-column paints over that XY pixel,
        # and with dense mito that's most columns. Show an actual Z-slice
        # through the hollow's own centroid instead, cropped tight around it,
        # so the cavity is visible in true cross-section.
        hollow_blob, surround_frac, n_voxels = result
        z_center = int(round(np.argwhere(hollow_blob)[:, 0].mean()))
        coords = np.argwhere(hollow_blob)
        margin = 15
        y_lo, y_hi = max(0, coords[:, 1].min() - margin), coords[:, 1].max() + margin
        x_lo, x_hi = max(0, coords[:, 2].min() - margin), coords[:, 2].max() + margin

        nuc_slice = nuc_crop[z_center, y_lo:y_hi, x_lo:x_hi]
        mito_slice = mito_bool[z_center, y_lo:y_hi, x_lo:x_hi]
        cell_slice = cell_region_crop[z_center, y_lo:y_hi, x_lo:x_hi]
        hollow_slice = hollow_blob[z_center, y_lo:y_hi, x_lo:x_hi]
        title_extra = f"\nZ={z_center}, surround={surround_frac:.0%}, {n_voxels} vox"
    else:
        nuc_slice = nuc_crop.any(axis=0)
        mito_slice = mito_bool.any(axis=0)
        cell_slice = cell_region_crop.any(axis=0)
        hollow_slice = np.zeros_like(nuc_slice)
        title_extra = "\nno enclosed hollow found (full-Z MIP shown)"

    h, w = nuc_slice.shape
    rgb = np.zeros((h, w, 3), dtype=float)
    rgb[cell_slice] = [0.92, 0.92, 0.90]
    rgb[hollow_slice] = [0.95, 0.55, 0.95]
    rgb[mito_slice] = [0.93, 0.55, 0.10]
    rgb[nuc_slice & ~mito_slice] = [0.16, 0.47, 0.84]

    ax.imshow(rgb, origin="upper")
    ax.set_title(f"{condition}: {sample_name.split('_')[0]}{title_extra}", fontsize=10.5, fontweight="bold")
    ax.axis("off")

legend_elems = [
    plt.Rectangle((0, 0), 1, 1, color=[0.16, 0.47, 0.84], label="Nucleus"),
    plt.Rectangle((0, 0), 1, 1, color=[0.93, 0.55, 0.10], label="Mitochondria"),
    plt.Rectangle((0, 0), 1, 1, color=[0.95, 0.55, 0.95], label="Enclosed 'hollow'"),
    plt.Rectangle((0, 0), 1, 1, color=[0.92, 0.92, 0.90], label="Cell (empty of both)"),
]
fig.legend(handles=legend_elems, loc="lower center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("Cavity enclosed BY mitochondria (v2, morphological-closing based)", fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(COMPARISON_DIR / "hollow_region_visual_check_v2.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: hollow_region_visual_check_v2.png")

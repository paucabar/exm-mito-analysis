"""Default analysis parameters -- the values used for the mCAT paper.

Every value here can be overridden in the [parameters] / [bayes] tables of a run
config (see config/paper_ctrl_bmp4.toml, which lists them all explicitly). These
defaults exist so that tests and library users get the published behaviour.

Lengths are in micrometres of the PRE-expansion (biological) sample: voxel sizes read
from the image are divided by ``expansion_factor`` before any measurement.
"""

PAPER_DEFAULTS = {
    # Physical expansion factor applied to the image voxel size (nominal gel expansion).
    "expansion_factor": 4.0,
    # Naive-watershed splitting: minimum distance (um) between EDT maxima used as seeds.
    # The paper used 0.5 (the historical code default in split_mito_naive_watershed.py was 0.8).
    "min_dist_um": 0.5,
    # EDT maxima below this value (um) are not used as watershed seeds.
    "peak_threshold_um": 0.05,
    # Watershed pieces smaller than this (um^3) are not kept as separate objects; their
    # voxels are erased from the label volume (see README, "Known quirks").
    "min_split_fragment_um3": 0.02,
    # Objects with fewer voxels than this are never split.
    "min_split_voxels": 10,
    # Objects smaller than this (um^3) are removed from the feature tables.
    "min_volume_um3": 0.005,
    # Nucleus noise filter: connected components below this volume (um^3) or solidity are removed.
    "min_nucleus_volume_um3": 3.0,
    "min_nucleus_solidity": 0.7,
    # Upper clip applied to the axis ratios.
    "max_elongation": 20.0,
    "max_elongation_index": 20.0,
    "max_flatness_index": 20.0,
    # Skeleton analysis: endpoint branches shorter than this (um) are pruned; objects are
    # first skeletonised after this XY downsampling factor (native resolution as fallback).
    "min_branch_um": 0.1,
    "skeleton_xy_downsample": 4,
    # Radii (um) for the neighbour counts.
    "neighbor_radii_um": [1.0, 2.0, 5.0],
    # Padding (voxels) around the union bounding box of a cell, its mito and its nucleus.
    "cell_crop_margin_px": 10,
    # Cell-mask cleaning used by the volume step: fragments smaller than this (voxels) that
    # are not the largest fragment of their cell are dropped.
    "cell_mask_min_fragment_voxels": 1000,
    # Abort a split/measurement run if the process resident memory exceeds this (GB).
    "max_memory_gb": 20.0,
}

BAYES_DEFAULTS = {
    "draws": 2000,
    "tune": 2000,
    "chains": 4,
    "target_accept": 0.95,
    "random_seed": 0,
    "hdi_prob": 0.94,
    # Separate refit of elongation_index (kept as a check; equals target_accept in the paper run).
    "sensitivity_target_accept": 0.95,
    # Adequacy check: the bayes step fails if any model-implied cell mean deviates more than
    # this fraction from the observed cell mean.
    "adequacy_max_rel_dev": 0.10,
    # Per-model sampler settings that replace the ones above for one metric, e.g.
    # {"sphericity": {"target_accept": 0.99, "tune": 4000}}. Allowed keys: BAYES_OVERRIDE_KEYS.
    "metric_overrides": {},
}
BAYES_OVERRIDE_KEYS = ("draws", "tune", "target_accept")

# Metrics analysed by each statistics step (order = output row order).
PERMUTATION_OBJECT_METRICS = [
    "skeleton_length_um", "n_branches", "elongation", "sphericity", "volume_um3", "solidity",
    "elongation_index", "flatness_index",
]
CELL_LEVEL_METRICS = [
    "total_mito_volume_um3", "n_objects", "total_skeleton_length_um",
    "mean_dist_to_nucleus_um", "mean_dist_to_membrane_um", "mito_volume_fraction_cytoplasm",
]
SIZE_HETEROGENEITY_METRICS = ["gini_volume", "top1_volume_fraction", "top5_volume_fraction", "l50_fraction"]

# (metric, likelihood family, link) for the Bayesian GLMs, in fitting order.
BAYES_PLAN = [
    ("skeleton_length_um", "Gamma", "log"),
    ("elongation_index", "Gamma", "log"),
    ("volume_um3", "Gamma", "log"),
    ("sphericity", "Beta", "logit"),
    ("solidity", "Beta", "logit"),
    ("n_branches", "NegativeBinomial", "log"),
]

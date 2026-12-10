# archive/

Historical scripts, kept unchanged for provenance. They are **not** needed to reproduce the
paper and are not maintained: they assume the original project folder layout (paths relative
to the repository root, which they computed from their own location, so most will not run
from `archive/`) and several refer to the coculture (BD) cells, which are not part of the
published analysis.

To run any of them exactly as they were run, check out commit `c97da69` ("Snapshot of the
working tree that produced the mCAT paper outputs"), where they sit at the repository root.

## Superseded by the `mitoexm` package (paper pipeline)

| Original script | Replaced by | Notes |
|---|---|---|
| `build_exmseg_gt_data.py` | `run_pipeline.py --steps build` (`mitoexm/io.py`) | |
| `split_mito_naive_watershed.py` (run with `MITO_NAIVEWS_MIN_DIST_UM=0.5`) | `--steps split` (`mitoexm/split.py`, `mitoexm/features.py`) | code default was 0.8; the paper used 0.5 |
| `split_mito_skeleton.py` | constants -> `mitoexm/constants.py`; `get_cell_crops` -> `mitoexm/segmentation.iter_cell_crops`; `recompute_features` -> `mitoexm/features.measure_cell` | its skeleton-caliber splitting was explored and not used |
| `utils.py` | `mitoexm/io.py`, `mitoexm/segmentation.py`, `mitoexm/features.py` | rendering helpers were not carried over |
| `compute_cell_nucleus_volumes.py` | `--steps volumes` (`mitoexm/volumes.py`) | |
| `export_permutation_stats.py` | `--steps stats` -> `stats/permutation_object_metrics.tsv` | original printed p-values only |
| `export_cell_level_comparison.py` | `--steps stats` -> `stats/permutation_cell_level.tsv` | original printed p-values only; plots not carried over |
| `export_size_heterogeneity_comparison.py` | `--steps stats` -> `stats/size_heterogeneity_percell.tsv`, `permutation_size_heterogeneity.tsv` | plots not carried over |
| `export_bayesian_stats_paper.py` | `--steps bayes` (`mitoexm/stats/bayes.py`) | |
| `check_elongation_index_ta095.py` | `--steps sensitivity` | |

## Not part of the paper

- Napari 3D rendering and animations: `render.py`, `render_story2_split.py`,
  `render_story3_clip.py`, `compare.py`, `visualize_hollow_region.py`.
- Thesis / exploratory analyses (9 cells, including coculture): `analyze_*`, `compute_membrane_radial_profiles.py`,
  `compute_relative_depth_profiles.py`, `export_bayesian_stats.py`, `export_bayesian_stats_v2.py`,
  `export_bayesian_stats_v3.py`, `export_condition_comparison.py`, `export_instance_stats_comparison.py`,
  `export_membrane_radial_comparison.py`, `export_mixedlm_stats.py` (retracted approach),
  `export_networkness_comparison.py`, `export_relative_depth_comparison.py`, `export_shape_descriptors.py`,
  `export_cell_volumes.py`, `recompute_cell_summaries.py`, `backfill_elongation_flatness.py`,
  `run_delaunay_edge_sweep.py`, `scratch_write_size_heterogeneity_docx.py`.
- Abandoned "hollow cavity" exploration: `locate_hollow_*.py`, `export_hollow_*.py`, `inspect_marked_points.py`.
- Annotation helpers: `build_exmseg_predicted_data.py`, `filter_predictions_for_curation.py`,
  `export_semantic_stack_for_fiji.py` (model predictions were used only as a starting point for
  manual curation; the analysed masks are fully hand-curated).

# exm-mito-analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25073101.svg)](https://doi.org/10.5281/zenodo.25073101)

Morphometry of individual mitochondria and whole-cell mitochondrial content in 3D
expansion-microscopy (ExM) volumes, from curated segmentation masks to cell-level statistics.
The Python package is imported as `mitoexm`.

This repository contains the analysis code behind the expansion-microscopy part of the mCAT
paper (Control vs BMP4-treated adult mouse neural stem cells; 6 cells, 889 mitochondria).
Segmentation itself (the 3D U-Net used to pre-annotate the volumes) is a separate project,
`exmseg`; the masks analysed here were fully curated by
hand in QuPath, so the model is not needed to reproduce the results.

What the pipeline does, per annotated cell:

1. **Instance labelling** of the semantic mitochondria mask (border-aware when the mask has a
   border class, plain connected components otherwise).
2. **Cell assignment and cropping**: mitochondria and nucleus components are assigned to the
   annotated cell they overlap most; the cell is cropped with a 10-voxel margin.
3. **Naive watershed splitting** of merged mitochondria (distance-transform maxima at least
   0.5 µm apart as seeds).
4. **Per-object features** in pre-expansion units (image voxel size / 4): volume, axis
   lengths and ratios (elongation index = major/middle, flatness index = middle/minor),
   solidity, sphericity, skeleton length and branch count, distances to nucleus and cell edge,
   neighbour counts; and a per-cell summary.
5. **Cell, nucleus and cytoplasm volumes**, and the mitochondrial volume fraction of the cytoplasm.
6. **Statistics** with the cell as the experimental unit: exact permutation tests on per-cell
   values, and Bayesian hierarchical GLMs (random intercept per cell) on per-object values:
   Gamma (log link, constant shape) for skeleton length, elongation index and volume, Beta
   (logit link) for sphericity and solidity, negative binomial (log link) for branch count.
   Every model is checked for adequacy: its implied mean for each cell must lie within 10 %
   of the observed cell mean, otherwise the `bayes` step fails.

## Installation

The paper outputs were produced on Windows with two conda environments, exported exactly in
this repository (they have not been re-created from these files on another machine):

| File | Used for |
|---|---|
| `environment-render.yml` (lock: `environment/explicit-render-win64.txt`) | image steps: `build`, `check`, `split`, `volumes`, `fullframe` (numpy, scipy, scikit-image 0.26, skan, tifffile) |
| `environment-stats.yml` (lock: `environment/explicit-stats-win64.txt`) | statistics: `stats`, `bayes`, `sensitivity` (pandas, PyMC 5.25, ArviZ) |

```bash
git clone https://github.com/paucabar/exm-mito-analysis
cd exm-mito-analysis
conda env create -f environment-render.yml   # creates "mito-render"
conda env create -f environment-stats.yml    # creates "mito-stats"
```

The environment files list many packages that this pipeline does not need (napari etc. were
used for the 3D renderings that are now in `archive/`). For other platforms, the minimal
dependencies are declared in `pyproject.toml` (Python >= 3.11; `numpy`, `pandas`; extras
`image` = scipy, scikit-image, tifffile, skan, psutil; `bayes` = pymc, arviz). Exact
numerical reproduction is only expected with the exported versions.

No installation of the package itself is needed: `run_pipeline.py` works from any working
directory.

Run the statistics from an *activated* `mito-stats` environment (`conda activate mito-stats`).
The environment ships a C++ compiler that PyTensor (PyMC's backend) uses only when it is on
`PATH`; calling the environment's `python.exe` directly without activation makes PyTensor fall
back to its slow pure-Python mode ("g++ not available" warning). The log of the paper's
Bayesian run contains no such warning, i.e. it ran with the compiler available.

## Data layout

```
<semantic_dir>/<sample>/image.tif            single-channel ZYX volume, ImageJ calibration tags
<semantic_dir>/<sample>/labels/mito.tif      uint8 mito mask: 0 background, 1 interior, 2 border (or binary 0/1)
<semantic_dir>/<sample>/labels/nucleus.tif   uint8 binary nucleus mask
<cell_masks_dir>/<qupath_image>_z###.ome.tif QuPath per-z-slice cell outlines: 0 outside, 1 = Cell1, 2 = Cell2, ...
```

All files of one sample have the same ZYX shape. The voxel size is read from `image.tif`
(ImageJ `XResolution` and `spacing` tags, in µm of the expanded sample) and divided by the
expansion factor. Cell outlines only need to be approximate: organelles are assigned to the
cell they overlap most.

These inputs were exported from QuPath with the scripts in `qupath-scripts/` (see the README
there). The optional `build` step assembles `<semantic_dir>/<sample>/` from the raw TIFF
export and the per-slice QuPath mito / nucleus exports.

## Quick start

```bash
cp config/paths.example.toml config/paths.local.toml   # then edit the paths
# image steps (mito-render environment)
python run_pipeline.py --config config/paper_ctrl_bmp4.toml --steps measure
# statistics (mito-stats environment)
python run_pipeline.py --config config/paper_ctrl_bmp4.toml --steps statistics
```

`config/paths.local.toml` (git-ignored) is picked up automatically when it sits next to the
config; otherwise pass `--paths FILE`. `--output-dir DIR` overrides the output folder.
Existing outputs are never overwritten unless `--overwrite` is given.

Steps (`--steps`, comma-separated; run in this order):

| Step | Environment | What it does |
|---|---|---|
| `build` (optional) | render | `<semantic_dir>/<sample>/` from raw TIFF + QuPath per-slice exports |
| `check` | render | inputs exist; calibration and shape match the config; cell values present; no stray `labels/mito_instances.tif` |
| `split` | render | instance labels, splitting, features -> `<output_dir>/<sample>/cell<N>/` |
| `volumes` | render | adds cell / nucleus / cytoplasm volumes to `cell_summary.tsv` (needs `split`) |
| `stats` | either | exact permutation tests -> `<output_dir>/stats/*.tsv` |
| `bayes` | stats | hierarchical GLMs -> `<output_dir>/stats/bayes/` |
| `sensitivity` | stats | elongation-index model refitted with `sensitivity_target_accept` (a convergence check; in the paper config it equals `target_accept`, so it repeats the main fit) |
| `fullframe` (optional) | render | uncropped label volumes for data deposit -> `<output_dir>/fullframe_labels/` |
| `verify` | either | compare outputs with `--reference DIR` |

Groups: `measure` = check, split, volumes; `statistics` = stats, bayes, sensitivity;
`all` = both. `--cells id1,id2` restricts image steps to some cells.
Every run is logged to `<output_dir>/logs/pipeline.log`.

## Reproducing the paper

1. Obtain the ExM data record (raw images as CZI and TIFF, curated annotations as exported
   from QuPath; see "Data availability" in the article).
2. Copy `config/paths.deposit.example.toml` to `config/paths.local.toml` and point it at the
   record and at a new, empty working folder.
3. Run `--steps build,check,split,volumes` (mito-render; `build` assembles the image and mask
   volumes from the TIFFs and the per-slice QuPath exports), then `--steps statistics`
   (mito-stats).
   On the original workstation (Windows, 64 GB RAM) the image steps took about 2 h for the
   6 cells (split about 85 min, volumes about 45 min; peak memory of the split about 12 GB);
   the statistics take about 3 min.
4. Check the outputs against the frozen paper reference:

```bash
python run_pipeline.py --config config/paper_ctrl_bmp4.toml --steps verify --reference reference/paper_ctrl_bmp4
# or
MITOEXM_OUTPUT_DIR=<output_dir> python -m unittest tests.test_regression -v
```

Per-cell tables and p-values must be identical; Bayesian posterior summaries are compared
with a tolerance (effect mean 0.02, HDI bounds 0.03 on the link scale, same "HDI excludes 0"
decision), since MCMC draws may differ across platforms or library builds.

`config/paper_ctrl_bmp4.toml` defines the six cells, their expected voxel sizes and object
counts, and every parameter. The paper's figures were drawn from these tables
(`mito_features.tsv`, `cell_summary.tsv`, `stats/`), mostly in GraphPad Prism.

Paper read-outs and where they come from:

| Read-out | File | Columns |
|---|---|---|
| per-cell mean skeleton length, branch count, sphericity, elongation index | `stats/object_metrics_cell_means.tsv` | permutation p in `stats/permutation_object_metrics.tsv` |
| mitochondrial volume fraction of the cytoplasm | `<sample>/cell<N>/cell_summary.tsv` (`mito_volume_fraction_cytoplasm`), `stats/cell_level_percell.tsv` | `stats/permutation_cell_level.tsv` |
| top-5 volume fraction (size heterogeneity) | `stats/size_heterogeneity_percell.tsv` | `stats/permutation_size_heterogeneity.tsv` |
| BMP4/Control ratios with 94% HDI | `stats/bayes/bayesian_glm_summary.tsv` | `ratio_mean`, `ratio_hdi_3%`, `ratio_hdi_97%` |

## Using your own data

Copy `config/paper_ctrl_bmp4.toml`, list your conditions (the first one is the reference
level of the Bayesian models; those models currently compare exactly two conditions) and add
one `[[cells]]` entry per annotated cell:

```toml
[[cells]]
cell_id = "ctrl_1"                 # short id used in all tables
condition = "Control"
sample = "my_image_1"              # folder name under semantic_dir
qupath_image = "My image 1"        # prefix of the per-slice cell-outline export
cell_value = 1                     # Cell1 = 1, Cell2 = 2, ...
voxel_size_um = { x = 0.05, y = 0.05, z = 0.25 }   # calibration of image.tif (expanded sample)
image_shape_zyx = [90, 1688, 1688]  # optional, checked
expected_n_objects = 150            # optional; set after a first run to lock the result
```

Then check the parameters (below), in particular `expansion_factor` and `min_dist_um`.

## Parameters

All lengths in µm and volumes in µm³ of the pre-expansion sample. Defaults (= paper values)
are in `mitoexm/constants.py`; the paper config lists them all.

| Parameter | Paper value | Meaning |
|---|---|---|
| `expansion_factor` | 4.0 | image voxel size is divided by this (nominal expansion) |
| `min_dist_um` | 0.5 | minimum spacing of watershed seeds (distance-transform maxima, rectangular window of 2 × min_dist per axis) |
| `peak_threshold_um` | 0.05 | seeds need a distance-transform value of at least this |
| `min_split_fragment_um3` | 0.02 | smaller watershed pieces are not kept (see quirks) |
| `min_split_voxels` | 10 | smaller objects are never split |
| `min_volume_um3` | 0.005 | smaller objects are excluded from the tables |
| `min_nucleus_volume_um3`, `min_nucleus_solidity` | 3.0, 0.7 | nucleus noise filter |
| `max_elongation`, `max_elongation_index`, `max_flatness_index` | 20 | upper clip of the axis ratios |
| `min_branch_um` | 0.1 | shorter skeleton end branches are pruned |
| `skeleton_xy_downsample` | 4 | skeletons are computed after 4× XY downsampling; native resolution if that gives no skeleton |
| `neighbor_radii_um` | 1, 2, 5 | radii of the neighbour counts |
| `cell_crop_margin_px` | 10 | margin of the per-cell crop (voxels) |
| `cell_mask_min_fragment_voxels` | 1000 | volume step: smaller stray fragments of a cell outline are dropped |
| `max_memory_gb` | 20 | the image steps abort above this resident memory |
| `[bayes]` | 2000 draws, 2000 tune, 4 chains, target_accept 0.95, seed 0, 94% HDI | PyMC NUTS settings |
| `[bayes.metric_overrides.<metric>]` | sphericity: target_accept 0.99, tune 4000 | replaces `draws` / `tune` / `target_accept` for one model (see Known quirks) |
| `adequacy_max_rel_dev` (`[bayes]`) | 0.10 | the `bayes` step fails if any model-implied cell mean deviates more than this fraction from the observed cell mean |

## Outputs

`<output_dir>/<sample>/cell<N>/`

- `mito_features.tsv`, one row per mitochondrion: `label` (id in the label volume),
  `volume_um3`, `axis_major_length`, `axis_middle_length`, `axis_minor_length` (µm, from the
  inertia tensor), `elongation` (major/minor), `elongation_index` (major/middle),
  `flatness_index` (middle/minor), `solidity`, `euler_number`, `sphericity` and
  `has_sphericity` (False -> no valid surface mesh, value 0), `skeleton_length_um`,
  `n_branches`, `mean_branch_length_um`, `max_branch_length_um`, `has_skeleton` (False -> no
  skeleton, values 0), `dist_to_nucleus_um`, `dist_to_membrane_um` (closest voxel to the
  nucleus / to the cell-outline edge), `n_neighbors_{1,2,5}um` and `nearest_neighbor_dist_um`
  (surface to surface), `centroid-*` (µm, crop coordinates) and `bbox-*` (voxels, crop coordinates).
- `cell_summary.tsv`: `n_objects`, `total_mito_volume_um3`, `mean_volume_per_object_um3`,
  `fragmentation_index` (objects per µm³ of mitochondria), `total_branches`,
  `branch_density_per_um3`, `mean_euler_number`, `top1_volume_fraction`, and (volume step)
  `cell_volume_um3`, `nucleus_volume_um3`, `cytoplasm_volume_um3`, `mito_volume_fraction_cytoplasm`.
- `split_events.tsv`: one row per piece of every split object (`original_label`, `new_label`,
  `n_pieces`, `piece_volume_um3`).
- `mito_instances_split.tif`: uint16 label volume of the cell crop; `crop_info.json`: crop
  offset in the full frame.

`<output_dir>/stats/`: per-cell tables (`object_metrics_cell_means.tsv`,
`cell_level_percell.tsv`, `size_heterogeneity_percell.tsv`) and the matching
`permutation_*.tsv` (one row per metric and pair of conditions: `observed_diff` =
mean(group_a) - mean(group_b), `exact_p`, `n_permutations`, `min_attainable_p`).
`stats/bayes/`: `bayesian_glm_summary.tsv` (with `converged`: r-hat <= 1.01 and bulk ESS >= 400;
`max_rel_dev_cell_mean` and `adequate`: the adequacy check), `model_check_cell_means.tsv`
(observed vs model-implied mean per cell and model), `trace_<metric>.nc` (full posteriors), the
sensitivity check, and the log.

## Known quirks and limitations

These behaviours are part of the published results and are kept on purpose; changing them
would change the numbers.

- **Fragments erased by the watershed.** Watershed pieces smaller than 0.02 µm³ are not
  kept as objects and their voxels are set to background.
- **Two versions of the cell outline.** Splitting and features use the cell outline as
  exported; the volume step first removes stray fragments (< 1000 voxels) of each outline.
- **Objects below 0.005 µm³** are absent from the tables but remain in
  `mito_instances_split.tif` and still count as neighbours in the neighbour statistics.
- **Sphericity** can exceed 1 for very small objects (marching-cubes discretisation; 6
  objects in the paper data). Per-cell means use the raw values; the Beta model clips to (0, 1).
- **Objects without a skeleton** (5 small objects in the paper data) have skeleton length
  and branch count 0. They are included in per-cell means and the branch-count model, and
  excluded from the skeleton-length (Gamma) model, which needs positive values.
- **Anisotropy.** Volumes are not resampled to isotropic voxels; measurements use the
  anisotropic voxel size.
- **Expansion factor.** The nominal factor 4 is used for all images.
- **Solidity model.** The Bayesian solidity model did not converge on the first-draft inputs;
  on the current inputs it converges (`converged = True` in the reference summary). It is
  fitted for completeness and not reported in the paper's main results.
- **Sphericity sampler.** With the default settings (target_accept 0.95, tune 2000) the
  sphericity Beta model showed divergent transitions and, for some random seeds, did not
  converge. It is fitted with target_accept 0.99 and tune 4000
  (`[bayes.metric_overrides.sphericity]`), which gives 0 divergences for every seed tested
  (0-4) without moving the estimate (odds ratio 1.56-1.59 across seeds).
- **Curated masks.** The reference is computed from the masks deposited in the data record,
  which contain only the objects assigned to an annotated cell. Removing the other objects
  changes how the flat watershed of `label_instances` breaks ties for a few border voxels
  between touching mitochondria (14 objects of the three Control cells, volume changes
  < 1 %); object counts are unchanged and per-cell totals change by < 0.001 %.
- **Gamma models changed after the first draft.** The original scripts (commit `c97da69`) used
  a Gamma likelihood with a constant standard deviation. It failed the adequacy check
  (model-implied cell means up to 81 % off, effects shrunk towards no change) and was replaced
  by the standard constant-shape form; the check is now part of the `bayes` step.
- **Errors during splitting** leave the object unsplit (as in the original code); they are
  logged and listed in `crop_info.json`, and the run reports them.
- Statistical power: with 3 cells per condition the smallest attainable permutation p-value
  is 0.10.

## Repository layout

```
run_pipeline.py          entry point
mitoexm/                 the pipeline (config, io, segmentation, split, features, volumes, stats)
config/                  paper configuration and the paths template
reference/paper_ctrl_bmp4/  frozen paper outputs used by the regression test
tests/                   unit tests and the regression test (python -m unittest discover -s tests -t .)
qupath-scripts/          QuPath export / import scripts used to create the inputs
archive/                 historical scripts (exploratory analyses, 3D rendering); not maintained
environment-*.yml, environment/   exact conda environments
```

## Citation

See `CITATION.cff`. Release v1.0.0 is archived on Zenodo, https://doi.org/10.5281/zenodo.25073102
(all versions: https://doi.org/10.5281/zenodo.25073101). Please also cite the article (reference to be
added on publication).

## Related repositories

- [exmseg](https://github.com/paucabar/exmseg): the 3D segmentation models used to
  pre-annotate the volumes before manual curation.
- [nsc-bmp4-cellpainting](https://github.com/paucabar/nsc-bmp4-cellpainting): the Cell Painting analysis of the same paper.

## License

Apache License 2.0 (see `LICENSE`).

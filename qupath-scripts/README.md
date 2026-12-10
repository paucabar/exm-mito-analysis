# QuPath scripts

Groovy scripts run inside the QuPath project that holds the manual annotations (classes
`Mitochondria`, `Nucleus`, `Cell1`, `Cell2`, ...). Run them on each image (or with
"Run for project"); outputs go into the QuPath project folder.

| Script | Output (inside the QuPath project folder) | Used for |
|---|---|---|
| `export_semantic_mito_zstack.groovy` | `export_semantic_zstack/mitochondria/labels/<image>_z###.ome.tif` (0 background, 1 interior, 2 border; native resolution) | `mito.tif` input (`--steps build`) |
| `export_semantic_nucleus_zstack_native.groovy` | `export_semantic_zstack/nucleus_native/labels/...` (native resolution) | `nucleus.tif` input (`--steps build`) |
| `export_semantic_labels_cells.groovy` | `export_semantic_cells/labels/<image>_z###.ome.tif` (0 outside, N = CellN) | cell outlines (`cell_masks_dir`) |
| `import_predicted_labels.groovy` | annotations in the open image | imports model predictions (from `exmseg`) as a starting point for manual curation |
| `export_semantic_nucleus_zstack.groovy` | `export_semantic_zstack/nucleus/` (3x downsampled) | training data for the segmentation models, not this analysis |
| `export_semantic_labels_2d.groovy` | 2D exports | training data for 2D models, not this analysis |

Labels are written as `.ome.tif`: QuPath's plain ImageJ TIFF writer fails for label servers
over multi-channel images. The mito border is 2 px wide and drawn on the annotated object edge.

Note: in the paper analysis all six cells use masks built by `--steps build` from these
exports, with the border class. The first manuscript draft used an earlier, binary export
(no border class) for `Nmat_NHS_TOM20_airyscanprocessing` (cells `nmat_cell1`, `nmat_cell2`)
and `NBMP_NHSesterSTARred_CX43-488_1_Airyscan Processing` (`nbmp_cx43_1`); see
`reference/README.md`.

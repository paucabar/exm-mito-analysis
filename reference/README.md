# reference/

Frozen outputs of the mCAT paper run (Control vs BMP4, 6 cells, 889 mitochondria), used by
`tests/test_regression.py` and `run_pipeline.py --steps verify --reference reference/paper_ctrl_bmp4`.
Files are stored byte-for-byte (`.gitattributes`: no line-ending conversion); checksums in
`paper_ctrl_bmp4/SHA256SUMS.txt`.

| Files | Origin |
|---|---|
| `<sample>/cell<N>/mito_features.tsv`, `cell_summary.tsv`, `split_events.tsv` | `split` + `volumes` steps of this package, run 2026-12-09 on semantic folders built by the `build` step from the current QuPath export (border-aware mito masks for all six cells) |
| `stats/*.tsv` | `stats` step (exact permutation tests, per-cell tables) |
| `stats/bayes/bayesian_glm_summary.tsv`, `model_check_cell_means.tsv`, `check_elongation_index_ta095.txt` | `bayes` and `sensitivity` steps (constant-shape Gamma, target_accept 0.95, seed 0; all models pass the adequacy check) |

History. The first manuscript draft used tables in which three cells (`nmat_cell1`,
`nmat_cell2`, `nbmp_cx43_1`) came from older binary masks, and Gamma models with a constant
standard deviation (860 mitochondria). Those tables are kept in git history (commit `79d882f`).
The release regression (2026-12-09) showed that both the original scripts (commit `c97da69`)
and this package reproduce them exactly, so the change to this reference reflects the new
inputs and the corrected Gamma model, not a change in the processing code.

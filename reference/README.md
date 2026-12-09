# reference/

Frozen outputs of the mCAT paper run (Control vs BMP4, 6 cells, 860 mitochondria), used by
`tests/test_regression.py` and `run_pipeline.py --steps verify --reference reference/paper_ctrl_bmp4`.
Files are stored byte-for-byte (`.gitattributes`: no line-ending conversion); checksums in
`paper_ctrl_bmp4/SHA256SUMS.txt`.

| Files | Origin |
|---|---|
| `<sample>/cell<N>/mito_features.tsv`, `cell_summary.tsv`, `split_events.tsv` | copied unchanged from the original output tree the paper used (`outputs_final/`, produced 2026-08-09/10, `nmat2` 2026-08-17, volume columns 2026-08-19, per the project notes) |
| `stats/bayes/bayesian_glm_summary.tsv`, `check_elongation_index_ta095.txt` | copied unchanged from the paper run (`outputs_final/comparison/paper_ctrl_bmp4/`, 2026-11-18) |
| `stats/*.tsv` (permutation tests, per-cell tables) | written by this package's `stats` step from the tables above; values verified identical (bit for bit) to those re-derived with the original scripts at commit `ac04eef`, which only printed them to the console |

The release regression (2026-12-09) re-ran both the original scripts (commit `ac04eef`) and
this package from the curated masks and reproduced these tables; see the release notes /
report for details.

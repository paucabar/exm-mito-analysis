"""
Recompute cell_summary.tsv for already-rendered cells from their saved
mito_features.tsv, without re-running the full render pipeline.

Useful whenever compute_network_summary (utils.py) gains a new column --
every per-object feature it depends on is already saved in mito_features.tsv,
so the summary can be regenerated cheaply instead of re-rendering (which can
take tens of minutes per cell on large crops).

Usage:
    python recompute_cell_summaries.py
"""
from pathlib import Path

import pandas as pd

from utils import compute_network_summary

OUTPUT_DIR = Path(__file__).parent / "outputs"

for summary_path in sorted(OUTPUT_DIR.glob("*/*/cell_summary.tsv")):
    features_path = summary_path.parent / "mito_features.tsv"
    if not features_path.exists():
        print(f"SKIP {summary_path} -- no mito_features.tsv alongside it")
        continue
    features = pd.read_csv(features_path, sep="\t")
    summary = compute_network_summary(features)
    pd.DataFrame([summary]).to_csv(summary_path, sep="\t", index=False)
    print(f"Updated {summary_path}")

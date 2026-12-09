"""Compare pipeline outputs with a reference output tree (used by ``--steps verify`` and tests).

Tables are compared exactly (same columns, same row order, values equal; NaN == NaN).
Bayesian summaries are compared with an absolute tolerance on the posterior summaries:
with the same platform and library versions the draws are bit-identical (verified for the
paper run), but MCMC output may differ in the last digits across platforms/library builds.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CELL_TABLES = ["mito_features.tsv", "cell_summary.tsv", "split_events.tsv"]
BAYES_TOL = {"effect_mean": 0.02, "hdi_3%": 0.03, "hdi_97%": 0.03}


def read_tsv(path) -> pd.DataFrame:
    """Read a TSV with exact float parsing (pandas' default parser can be 1 ulp off)."""
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def tables_equal(a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, str]:
    if list(a.columns) != list(b.columns):
        return False, f"columns differ: {set(a.columns) ^ set(b.columns)}"
    if len(a) != len(b):
        return False, f"row count {len(a)} != {len(b)}"
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            xf, yf = x.astype(float), y.astype(float)
            same = (xf == yf) | (np.isnan(xf) & np.isnan(yf))
        else:
            same = x == y
        if not np.all(same):
            i = int(np.argmin(same))
            return False, f"column {col!r} differs first at row {i}: {x[i]!r} vs {y[i]!r}"
    return True, "identical values"


def compare_cell_tables(out_root: Path, ref_root: Path, rel_dirs: list[str]) -> list[tuple[str, bool, str]]:
    results = []
    for rel in rel_dirs:
        for name in CELL_TABLES:
            a, b = Path(out_root) / rel / name, Path(ref_root) / rel / name
            if not b.exists():
                results.append((f"{rel}/{name}", False, "missing in reference"))
                continue
            if not a.exists():
                results.append((f"{rel}/{name}", False, "missing in output"))
                continue
            if a.stat().st_size == 0 and b.stat().st_size <= 1:
                results.append((f"{rel}/{name}", True, "both empty"))
                continue
            ok, msg = tables_equal(read_tsv(a), read_tsv(b))
            if ok and a.read_bytes() == b.read_bytes():
                msg += " (byte-identical)"
            results.append((f"{rel}/{name}", ok, msg))
    return results


def compare_bayes(summary: Path, reference: Path, tol: dict = BAYES_TOL) -> list[tuple[str, bool, str]]:
    a, b = read_tsv(summary), read_tsv(reference)
    results = []
    for metric in b["metric"]:
        ra, rb = a[a["metric"] == metric], b[b["metric"] == metric]
        if ra.empty:
            results.append((metric, False, "missing"))
            continue
        ra, rb = ra.iloc[0], rb.iloc[0]
        diffs = {k: abs(float(ra[k]) - float(rb[k])) for k in tol}
        ok = all(diffs[k] <= tol[k] for k in tol) and bool(ra["hdi_excludes_0"]) == bool(rb["hdi_excludes_0"]) \
            and int(ra["n_objects"]) == int(rb["n_objects"])
        exact = all(diffs[k] == 0 for k in tol)
        results.append((metric, ok, ("exact" if exact else "within tolerance" if ok else "OUTSIDE tolerance")
                        + f" {({k: round(v, 5) for k, v in diffs.items()})}"))
    return results

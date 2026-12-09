"""Command-line entry point.

    python run_pipeline.py --config config/paper_ctrl_bmp4.toml --paths config/paths.local.toml --steps measure
    python run_pipeline.py --config config/paper_ctrl_bmp4.toml --paths config/paths.local.toml --steps statistics

Steps (run in this order; groups: measure = check,split,volumes; statistics = stats,bayes,sensitivity;
all = measure + statistics):
    build        (optional) assemble semantic sample folders from QuPath exports + raw TIFFs
    check        verify inputs against the config (calibration, shapes, stray files, cell values)
    split        instance labels -> naive watershed split -> per-object features (per cell)
    volumes      add cell / nucleus / cytoplasm volume columns to cell_summary.tsv
    stats        exact permutation tests -> TSVs in <output_dir>/stats/
    bayes        Bayesian hierarchical GLMs -> <output_dir>/stats/bayes/
    sensitivity  elongation_index refit with target_accept 0.95
    fullframe    (optional) full-frame label volumes for data deposit
    verify       compare outputs with --reference (exact for tables, tolerance for MCMC)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .pipeline import GROUPS, ORDER, STEPS, Log, StepError, stats_dir


def _parse_steps(text: str) -> list[str]:
    requested = []
    for token in [t.strip() for t in text.split(",") if t.strip()]:
        requested += GROUPS.get(token, [token])
    unknown = [s for s in requested if s not in STEPS and s != "verify"]
    if unknown:
        raise SystemExit(f"unknown step(s): {unknown}; choose from {ORDER + ['verify']} or {list(GROUPS)}")
    order = ORDER + ["verify"]
    return sorted(set(requested), key=order.index)


def _default_paths_file(config: Path) -> Path | None:
    candidate = config.resolve().parent / "paths.local.toml"
    return candidate if candidate.exists() else None


def _verify(cfg, reference: Path, log) -> bool:
    from .compare import compare_bayes, compare_cell_tables
    ok_all = True
    for name, ok, msg in compare_cell_tables(cfg.path("output_dir"), reference, [c.rel_dir for c in cfg.cells]):
        log(f"  {'OK  ' if ok else 'FAIL'} {name}: {msg}")
        ok_all &= ok
    ref_stats = reference / "stats"
    if ref_stats.is_dir():
        from .compare import tables_equal
        import pandas as pd
        for f in sorted(ref_stats.glob("*.tsv")):
            out = stats_dir(cfg) / f.name
            ok, msg = (tables_equal(pd.read_csv(out, sep="\t"), pd.read_csv(f, sep="\t")) if out.exists()
                       else (False, "missing in output"))
            log(f"  {'OK  ' if ok else 'FAIL'} stats/{f.name}: {msg}")
            ok_all &= ok
        ref_bayes = ref_stats / "bayes" / "bayesian_glm_summary.tsv"
        out_bayes = stats_dir(cfg) / "bayes" / "bayesian_glm_summary.tsv"
        if ref_bayes.exists() and out_bayes.exists():
            for name, ok, msg in compare_bayes(out_bayes, ref_bayes):
                log(f"  {'OK  ' if ok else 'FAIL'} bayes {name}: {msg}")
                ok_all &= ok
    return ok_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="run_pipeline.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="run config (TOML), e.g. config/paper_ctrl_bmp4.toml")
    ap.add_argument("--paths", type=Path, default=None,
                    help="paths file whose [paths] override the config (default: paths.local.toml next to --config, if present)")
    ap.add_argument("--steps", default="all", help="comma-separated steps or groups (default: all)")
    ap.add_argument("--cells", default=None, help="comma-separated cell_ids to restrict image steps to")
    ap.add_argument("--output-dir", type=Path, default=None, help="override paths.output_dir")
    ap.add_argument("--reference", type=Path, default=None, help="reference output tree for --steps verify")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing existing outputs")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, args.paths or _default_paths_file(args.config))
    except (ConfigError, FileNotFoundError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    if args.output_dir is not None:
        cfg.paths["output_dir"] = args.output_dir.resolve()
    steps = _parse_steps(args.steps)
    image_steps = {"build", "check", "split", "volumes", "fullframe"}
    if args.cells:
        if set(steps) - image_steps - {"verify"}:
            print("--cells only applies to image steps (statistics need all cells)", file=sys.stderr)
            return 2
        cfg = cfg.select([c.strip() for c in args.cells.split(",")])

    try:
        out_root = cfg.path("output_dir")
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    log = Log(out_root / "logs" / "pipeline.log")
    log(f"config {cfg.source} ({len(cfg.cells)} cells, conditions {cfg.conditions})")
    log(f"paths: " + ", ".join(f"{k}={v}" for k, v in cfg.paths.items()))
    log(f"parameters: {cfg.params}")
    log(f"steps: {steps}")
    try:
        for step in steps:
            log(f"\n##### step: {step} #####")
            if step == "verify":
                if args.reference is None:
                    raise StepError("--steps verify needs --reference DIR")
                if not _verify(cfg, args.reference.resolve(), log):
                    raise StepError("outputs differ from the reference")
                log("verify: outputs match the reference")
            else:
                STEPS[step](cfg, log, overwrite=args.overwrite)
    except (StepError, ConfigError) as e:
        log(f"\nERROR in step '{step}': {e}")
        return 1
    finally:
        log.close()
    return 0

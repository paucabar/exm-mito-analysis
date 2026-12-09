"""Pipeline steps. Each step reads/writes under the configured paths only.

Step order (see README): [build] -> check -> split -> volumes -> stats -> bayes -> sensitivity.
``fullframe`` (data-deposit export) and ``verify`` (compare with a reference) are optional.
Image steps (build, check, split, volumes, fullframe) need the image-analysis environment;
bayes/sensitivity need PyMC; stats and verify need only numpy/pandas.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RunConfig, physical_scale_zyx, voxel_size_matches


class StepError(RuntimeError):
    pass


class Log:
    """Print to stdout and append to a log file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")
        self("=" * 72)
        self(f"{datetime.now().isoformat(timespec='seconds')}  {' '.join(sys.argv)}")

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        self._fh.write(msg + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _guard_outputs(paths: list[Path], overwrite: bool) -> None:
    existing = [p for p in paths if p.exists()]
    if existing and not overwrite:
        raise StepError("refusing to overwrite existing output(s) (use --overwrite):\n  "
                        + "\n  ".join(str(p) for p in existing[:10]))


def cell_out_dir(cfg: RunConfig, cell) -> Path:
    return cfg.path("output_dir") / cell.sample / f"cell{cell.cell_value}"


def stats_dir(cfg: RunConfig) -> Path:
    return cfg.path("output_dir") / "stats"


# ---------------------------------------------------------------------------
# build (optional): QuPath per-slice exports + raw TIFF -> semantic sample folder
# ---------------------------------------------------------------------------

def step_build(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    from .io import build_semantic_sample
    raw_dir, mito_dir, nuc_dir = cfg.path("raw_tif_dir"), cfg.path("mito_zslice_dir"), cfg.path("nucleus_zslice_dir")
    for sample, cells in cfg.samples().items():
        spec = cells[0]
        if not spec.raw_tif:
            raise StepError(f"{sample}: 'raw_tif' not set in the config")
        out = cfg.path("semantic_dir") / sample
        _guard_outputs([out / "image.tif", out / "labels" / "mito.tif", out / "labels" / "nucleus.tif"], overwrite)
        t0 = time.time()
        info = build_semantic_sample(raw_dir / spec.raw_tif, mito_dir, nuc_dir, spec.qupath_image, out)
        log(f"build {sample}: {info} -> {out} ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------------------
# check: inputs exist and agree with the config
# ---------------------------------------------------------------------------

def step_check(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    import tifffile
    from .io import read_imagej_scale, read_tif_shape, slugify, zslice_files

    problems: list[str] = []
    for sample, cells in cfg.samples().items():
        sdir = cfg.path("semantic_dir") / sample
        image_path = sdir / "image.tif"
        for f in [image_path, sdir / "labels" / "mito.tif", sdir / "labels" / "nucleus.tif"]:
            if not f.exists():
                problems.append(f"{sample}: missing {f}")
        if problems and not image_path.exists():
            continue
        # A labels/mito_instances.tif was used as a silent override by the historical scripts;
        # this pipeline never reads it, but its presence means the folder holds stale data.
        if (sdir / "labels" / "mito_instances.tif").exists():
            problems.append(f"{sample}: stray labels/mito_instances.tif present (stale override file) -- move it away")
        xy, z = read_imagej_scale(image_path)
        shape = read_tif_shape(image_path)
        for c in cells:
            if not voxel_size_matches(c.voxel_size_um, xy, z):
                problems.append(f"{c.cell_id}: image.tif calibration xy={xy!r} z={z!r} != config {c.voxel_size_um}")
            if c.image_shape_zyx is not None and list(shape) != list(c.image_shape_zyx):
                problems.append(f"{c.cell_id}: image shape {shape} != config {c.image_shape_zyx}")
        for name in ["mito.tif", "nucleus.tif"]:
            lp = sdir / "labels" / name
            if lp.exists() and read_tif_shape(lp) != shape:
                problems.append(f"{sample}: labels/{name} shape {read_tif_shape(lp)} != image {shape}")
        mito_values = np.unique(tifffile.imread(sdir / "labels" / "mito.tif"))
        if not set(mito_values.tolist()) <= {0, 1, 2}:
            problems.append(f"{sample}: mito.tif values {mito_values.tolist()} not within {{0,1,2}}")
        if 2 not in mito_values:
            log(f"  note: {sample}: mito.tif has no border value 2 -> plain connected components will be used")
        spec = cells[0]
        if slugify(spec.qupath_image) != sample:
            log(f"  note: {sample}: slugify(qupath_image)={slugify(spec.qupath_image)!r} differs from sample name")
        slices = zslice_files(cfg.path("cell_masks_dir"), spec.qupath_image)
        if len(slices) != shape[0]:
            problems.append(f"{sample}: {len(slices)} cell-mask slices for {shape[0]} z-planes")
        elif slices:
            first = tifffile.imread(slices[0])
            if first.shape != tuple(shape[1:]):
                problems.append(f"{sample}: cell-mask slice shape {first.shape} != image YX {shape[1:]}")
            present = set()
            for f in slices:
                present |= set(np.unique(tifffile.imread(f)).tolist())
            for c in cells:
                if c.cell_value not in present:
                    problems.append(f"{c.cell_id}: cell value {c.cell_value} not found in the cell-mask export")
        log(f"check {sample}: shape {shape}, xy {xy:.6g} um, z {z:.6g} um, mito values {mito_values.tolist()}, "
            f"{len(slices)} cell-mask slices")
    if problems:
        for p in problems:
            log(f"  PROBLEM: {p}")
        raise StepError(f"{len(problems)} input problem(s)")
    log("check: all inputs consistent with the config")


# ---------------------------------------------------------------------------
# split: instance labels -> per-cell crop -> naive watershed -> features
# ---------------------------------------------------------------------------

def _load_sample_for_cells(cfg: RunConfig, sample: str):
    import tifffile  # noqa: F401  (fail early if the image environment is missing)
    from .io import load_semantic_sample, read_imagej_scale
    from .segmentation import label_instances

    sdir = cfg.path("semantic_dir") / sample
    if (sdir / "labels" / "mito_instances.tif").exists():
        raise StepError(f"{sample}: stray labels/mito_instances.tif present (stale override file of the "
                        "historical scripts) -- move it away; this pipeline always labels mito.tif itself")
    image, mito_mask, nucleus = load_semantic_sample(sdir)
    labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))
    xy, z = read_imagej_scale(sdir / "image.tif")
    scale_zyx = physical_scale_zyx(xy, z, cfg.params["expansion_factor"])
    return image, labels, nucleus, scale_zyx, (xy, z)


def step_split(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    import tifffile
    from .features import measure_cell
    from .io import stack_zslice_export
    from .segmentation import check_memory_safety, iter_cell_crops
    from .split import split_cell_objects

    p = cfg.params
    count_problems = []
    for sample, cells in cfg.samples().items():
        out_dirs = {c.cell_value: cell_out_dir(cfg, c) for c in cells}
        names = ["mito_features.tsv", "cell_summary.tsv", "split_events.tsv", "mito_instances_split.tif"]
        _guard_outputs([d / n for d in out_dirs.values() for n in names], overwrite)
        t0 = time.time()
        log(f"\n=== split {sample} (cells {[c.cell_id for c in cells]}) min_dist_um={p['min_dist_um']} ===")
        image, labels, nucleus, scale_zyx, (xy, z) = _load_sample_for_cells(cfg, sample)
        for c in cells:
            if not voxel_size_matches(c.voxel_size_um, xy, z):
                raise StepError(f"{c.cell_id}: image calibration xy={xy!r} z={z!r} != config {c.voxel_size_um}")
        cell_mask = stack_zslice_export(cfg.path("cell_masks_dir"), cells[0].qupath_image)
        log(f"  scale_zyx (um, pre-expansion) = {scale_zyx}; {int(labels.max())} instances in frame")
        wanted = {c.cell_value: c for c in cells}
        done = set()
        for crop in iter_cell_crops(image, labels, nucleus, cell_mask, margin=p["cell_crop_margin_px"]):
            if crop.cell_value not in wanted:
                continue
            c = wanted[crop.cell_value]
            check_memory_safety(p["max_memory_gb"])
            new_lbl, events, failures = split_cell_objects(crop.labels, scale_zyx, p, log_prefix=c.cell_id, log=log)
            features, summary = measure_cell(new_lbl, crop.nucleus, crop.cell_region, scale_zyx, p, log=log)
            out = out_dirs[c.cell_value]
            out.mkdir(parents=True, exist_ok=True)
            features.to_csv(out / "mito_features.tsv", sep="\t", index=False)
            pd.DataFrame([summary]).to_csv(out / "cell_summary.tsv", sep="\t", index=False)
            tifffile.imwrite(out / "mito_instances_split.tif", new_lbl.astype(np.uint16))
            pd.DataFrame(events).to_csv(out / "split_events.tsv", sep="\t", index=False)
            (out / "crop_info.json").write_text(json.dumps({
                "cell_id": c.cell_id, "sample": sample, "cell_value": c.cell_value,
                "crop_offset_zyx": [s.start for s in crop.slices],
                "crop_shape_zyx": list(new_lbl.shape),
                "frame_shape_zyx": list(labels.shape),
                "scale_zyx_um_pre_expansion": list(scale_zyx),
                "objects_left_unsplit_after_error": failures,
            }, indent=2), encoding="utf-8")
            n_split = len({r["original_label"] for r in events})
            log(f"  {c.cell_id}: {n_split} object(s) split into {len(events)} piece(s); "
                f"{len(features)} objects in table; {len(failures)} split error(s) -> {out}")
            if failures:
                count_problems.append(f"{c.cell_id}: {len(failures)} object(s) left unsplit after an error")
            if c.expected_n_objects is not None and len(features) != c.expected_n_objects:
                count_problems.append(f"{c.cell_id}: {len(features)} objects, config expects {c.expected_n_objects}")
            done.add(crop.cell_value)
        missing = set(wanted) - done
        if missing:
            raise StepError(f"{sample}: cell value(s) {sorted(missing)} not found in the cell mask")
        del image, labels, nucleus, cell_mask
        log(f"  {sample} done in {time.time() - t0:.0f}s")
    if count_problems:
        for msg in count_problems:
            log(f"  PROBLEM: {msg}")
        raise StepError("split finished, but results differ from the expectations in the config")


# ---------------------------------------------------------------------------
# volumes: cell / nucleus / cytoplasm volume columns added to cell_summary.tsv
# ---------------------------------------------------------------------------

def step_volumes(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    from .volumes import add_volume_columns, cell_and_nucleus_volumes

    for sample, cells in cfg.samples().items():
        for c in cells:
            if not (cell_out_dir(cfg, c) / "cell_summary.tsv").exists():
                raise StepError(f"{c.cell_id}: no cell_summary.tsv -- run the split step first")
        t0 = time.time()
        vols = cell_and_nucleus_volumes(cfg, sample, [c.cell_value for c in cells], log=log)
        for c in cells:
            summary_path = cell_out_dir(cfg, c) / "cell_summary.tsv"
            summary = add_volume_columns(pd.read_csv(summary_path, sep="\t"), **vols[c.cell_value])
            summary.to_csv(summary_path, sep="\t", index=False)
            row = summary.iloc[0]
            log(f"  {c.cell_id}: cell {row['cell_volume_um3']:.2f} um3, nucleus {row['nucleus_volume_um3']:.2f} um3, "
                f"mito fraction of cytoplasm {row['mito_volume_fraction_cytoplasm']:.5f} -> {summary_path}")
        log(f"  {sample} done in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------
# stats: exact cell-level permutation tests (numpy/pandas only)
# ---------------------------------------------------------------------------

def step_stats(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    from .stats import permutation as perm

    out = stats_dir(cfg)
    files = {k: out / f"{k}.tsv" for k in [
        "object_metrics_cell_means", "permutation_object_metrics",
        "cell_level_percell", "permutation_cell_level",
        "size_heterogeneity_percell", "permutation_size_heterogeneity"]}
    _guard_outputs(list(files.values()), overwrite)
    out.mkdir(parents=True, exist_ok=True)
    root = cfg.path("output_dir")

    means = perm.object_metric_cell_means(root, cfg.cells)
    cell_level = perm.cell_level_table(root, cfg.cells)
    size_het = perm.size_heterogeneity_table(root, cfg.cells)
    tables = {
        "object_metrics_cell_means": (means, perm.run_tests(means, perm.OBJECT_METRICS, cfg.conditions)),
        "cell_level_percell": (cell_level, perm.run_tests(cell_level, perm.CELL_METRICS, cfg.conditions)),
        "size_heterogeneity_percell": (size_het, perm.run_tests(size_het, perm.SIZE_METRICS, cfg.conditions)),
    }
    test_names = {"object_metrics_cell_means": "permutation_object_metrics",
                  "cell_level_percell": "permutation_cell_level",
                  "size_heterogeneity_percell": "permutation_size_heterogeneity"}
    for name, (per_cell, tests) in tables.items():
        per_cell.to_csv(files[name], sep="\t", index=False)
        tests.to_csv(files[test_names[name]], sep="\t", index=False)
        log(f"\n{name}:\n{per_cell.to_string(index=False)}")
        log(tests[["metric", "group_a", "group_b", "observed_diff", "exact_p", "n_permutations"]].to_string(index=False))
    log(f"\nstats written to {out}")


# ---------------------------------------------------------------------------
# bayes / sensitivity: hierarchical GLMs (PyMC)
# ---------------------------------------------------------------------------

def step_bayes(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    from .stats import bayes
    out = stats_dir(cfg) / "bayes"
    _guard_outputs([out / "bayesian_glm_summary.tsv"], overwrite)
    failed = bayes.run_all(cfg, out, log)
    if failed:
        raise StepError(f"model adequacy check failed for {failed}: model-implied cell means deviate "
                        f"more than {cfg.bayes['adequacy_max_rel_dev']:.0%} from the observed means "
                        f"(see {out / 'model_check_cell_means.tsv'})")


def step_sensitivity(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    from .stats import bayes
    out = stats_dir(cfg) / "bayes"
    _guard_outputs([out / "check_elongation_index_ta095.txt"], overwrite)
    bayes.run_sensitivity(cfg, out, log)


# ---------------------------------------------------------------------------
# fullframe (optional, data deposit): uncropped label volumes aligned to image.tif
# ---------------------------------------------------------------------------

def step_fullframe(cfg: RunConfig, log: Log, overwrite: bool = False) -> None:
    from .fullframe import export_fullframe
    export_fullframe(cfg, cfg.path("output_dir") / "fullframe_labels", log, overwrite)


STEPS = {
    "build": step_build,
    "check": step_check,
    "split": step_split,
    "volumes": step_volumes,
    "stats": step_stats,
    "bayes": step_bayes,
    "sensitivity": step_sensitivity,
    "fullframe": step_fullframe,
}
ORDER = ["build", "check", "split", "volumes", "stats", "bayes", "sensitivity", "fullframe"]
GROUPS = {
    "measure": ["check", "split", "volumes"],
    "statistics": ["stats", "bayes", "sensitivity"],
    "all": ["check", "split", "volumes", "stats", "bayes", "sensitivity"],
}

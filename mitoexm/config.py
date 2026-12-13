"""Run configuration: TOML file with per-cell entries, analysis parameters and data paths.

TOML is used (not YAML) because ``tomllib`` is in the Python >= 3.11 standard library,
so both conda environments can read the config without extra packages.

Relative paths are resolved against the directory of the TOML file that defines them.
Machine-specific paths normally live in a separate, git-ignored paths file
(``config/paths.local.toml``, template ``config/paths.example.toml``) whose ``[paths]``
table overrides the one in the run config.
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .constants import BAYES_DEFAULTS, BAYES_OVERRIDE_KEYS, BAYES_PLAN, PAPER_DEFAULTS

PATH_KEYS = {
    "semantic_dir": "per-sample folders with image.tif + labels/{mito,nucleus}.tif",
    "cell_masks_dir": "QuPath per-z-slice cell-outline export (<qupath_image>_z###.ome.tif)",
    "output_dir": "where all pipeline outputs are written",
    "raw_tif_dir": "(build step only) raw multi-channel TIFF exports",
    "mito_zslice_dir": "(build step only) QuPath per-z-slice mito export",
    "nucleus_zslice_dir": "(build step only) QuPath per-z-slice nucleus export",
}
REQUIRED_PATHS = ("semantic_dir", "cell_masks_dir", "output_dir")


class ConfigError(ValueError):
    pass


@dataclass
class CellSpec:
    """One analysed cell (one annotated cell value in one image)."""
    cell_id: str                 # short id used in all tables (also sets the cell order in the models)
    condition: str
    sample: str                  # sample folder name under semantic_dir / output_dir
    qupath_image: str            # QuPath image name (prefix of the per-slice exports)
    cell_value: int              # value of this cell in the cell-outline mask (Cell1 = 1, ...)
    voxel_size_um: dict          # {"x", "y", "z"} image calibration BEFORE dividing by the expansion factor
    image_shape_zyx: list | None = None
    expected_n_objects: int | None = None
    raw_tif: str | None = None   # relative to raw_tif_dir (build step)
    source_czi: str | None = None
    notes: str = ""

    @property
    def rel_dir(self) -> str:
        return f"{self.sample}/cell{self.cell_value}"


@dataclass
class RunConfig:
    name: str
    conditions: list[str]
    cells: list[CellSpec]
    params: dict
    bayes: dict
    paths: dict = field(default_factory=dict)
    source: Path | None = None

    def path(self, key: str) -> Path:
        if key not in self.paths:
            raise ConfigError(f"path '{key}' is not set ({PATH_KEYS.get(key, '')}); "
                              f"set it in [paths] of the run config or of the paths file")
        return self.paths[key]

    def samples(self) -> dict[str, list[CellSpec]]:
        """Cells grouped by sample, in config order."""
        out: dict[str, list[CellSpec]] = {}
        for c in self.cells:
            out.setdefault(c.sample, []).append(c)
        return out

    def select(self, cell_ids: list[str] | None) -> "RunConfig":
        if not cell_ids:
            return self
        unknown = set(cell_ids) - {c.cell_id for c in self.cells}
        if unknown:
            raise ConfigError(f"unknown cell id(s): {sorted(unknown)}")
        cells = [c for c in self.cells if c.cell_id in cell_ids]
        return RunConfig(self.name, self.conditions, cells, self.params, self.bayes, self.paths, self.source)


def _resolve_paths(table: dict, base: Path) -> dict:
    out = {}
    for key, value in table.items():
        if key not in PATH_KEYS:
            raise ConfigError(f"unknown path key '{key}' (known: {sorted(PATH_KEYS)})")
        p = Path(value)
        out[key] = (p if p.is_absolute() else (base / p)).resolve()
    return out


def _merge_known(defaults: dict, given: dict, table_name: str) -> dict:
    unknown = set(given) - set(defaults)
    if unknown:
        raise ConfigError(f"unknown key(s) in [{table_name}]: {sorted(unknown)}")
    merged = dict(defaults)
    merged.update(given)
    return merged


def load_config(config_path: str | Path, paths_file: str | Path | None = None) -> RunConfig:
    config_path = Path(config_path).resolve()
    with open(config_path, "rb") as f:
        raw = tomllib.load(f)

    params = _merge_known(PAPER_DEFAULTS, raw.get("parameters", {}), "parameters")
    bayes = _merge_known(BAYES_DEFAULTS, raw.get("bayes", {}), "bayes")
    known_metrics = {m for m, _, _ in BAYES_PLAN}
    for metric, over in bayes["metric_overrides"].items():
        if metric not in known_metrics:
            raise ConfigError(f"[bayes.metric_overrides]: unknown metric '{metric}' (models: {sorted(known_metrics)})")
        bad = set(over) - set(BAYES_OVERRIDE_KEYS)
        if bad:
            raise ConfigError(f"[bayes.metric_overrides.{metric}]: unknown key(s) {sorted(bad)}; "
                              f"allowed: {list(BAYES_OVERRIDE_KEYS)}")
    conditions = list(raw.get("conditions", []))
    if len(conditions) < 2:
        raise ConfigError("'conditions' must list at least two conditions (first = reference level)")

    cells = []
    for i, c in enumerate(raw.get("cells", [])):
        try:
            spec = CellSpec(**c)
        except TypeError as e:
            raise ConfigError(f"[[cells]] entry {i + 1}: {e}") from None
        if spec.condition not in conditions:
            raise ConfigError(f"cell {spec.cell_id}: condition '{spec.condition}' not in {conditions}")
        if set(spec.voxel_size_um) != {"x", "y", "z"}:
            raise ConfigError(f"cell {spec.cell_id}: voxel_size_um needs keys x, y, z")
        cells.append(spec)
    if not cells:
        raise ConfigError("no [[cells]] entries")
    ids = [c.cell_id for c in cells]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"duplicate cell_id in {ids}")
    keys = [(c.sample, c.cell_value) for c in cells]
    if len(set(keys)) != len(keys):
        raise ConfigError("the same (sample, cell_value) is listed twice")

    paths = _resolve_paths(raw.get("paths", {}), config_path.parent)
    if paths_file is not None:
        paths_file = Path(paths_file).resolve()
        with open(paths_file, "rb") as f:
            paths.update(_resolve_paths(tomllib.load(f).get("paths", {}), paths_file.parent))

    return RunConfig(raw.get("name", config_path.stem), conditions, cells, params, bayes, paths, config_path)


def voxel_size_matches(expected: dict, xy_um: float, z_um: float, rel_tol: float = 1e-9) -> bool:
    """True if the image calibration equals the config value (x and y must both equal ``xy_um``)."""
    return (math.isclose(expected["x"], xy_um, rel_tol=rel_tol)
            and math.isclose(expected["y"], xy_um, rel_tol=rel_tol)
            and math.isclose(expected["z"], z_um, rel_tol=rel_tol))


def physical_scale_zyx(xy_um: float, z_um: float, expansion_factor: float) -> tuple[float, float, float]:
    """Pre-expansion voxel size (z, y, x) in um, exactly as computed by the original scripts."""
    return (z_um / expansion_factor, xy_um / expansion_factor, xy_um / expansion_factor)

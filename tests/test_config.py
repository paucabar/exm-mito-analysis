"""Config loading and validation."""
import tempfile
import unittest
from pathlib import Path

from tests._helpers import REPO
from mitoexm.config import ConfigError, load_config, physical_scale_zyx, voxel_size_matches
from mitoexm.constants import PAPER_DEFAULTS

PAPER_CONFIG = REPO / "config" / "paper_ctrl_bmp4.toml"


class TestPaperConfig(unittest.TestCase):
    def test_paper_config_matches_published_analysis(self):
        cfg = load_config(PAPER_CONFIG, REPO / "config" / "paths.example.toml")
        self.assertEqual(cfg.conditions, ["Control", "BMP4"])
        self.assertEqual([c.cell_id for c in cfg.cells],
                         ["nmat_cell1", "nmat_cell2", "nmat2", "nbmp_cx43_1", "nbmp_tom20_2", "nbmp_tom20_3"])
        self.assertEqual(sum(c.expected_n_objects for c in cfg.cells), 889)
        self.assertEqual(cfg.params, PAPER_DEFAULTS)  # config lists the paper values explicitly
        self.assertEqual(cfg.params["min_dist_um"], 0.5)
        self.assertEqual(cfg.bayes["random_seed"], 0)
        # no coculture cells in the paper configuration
        self.assertFalse(any(c.sample.startswith("bn_") for c in cfg.cells))
        # example paths are resolved relative to the paths file, not the working directory
        self.assertEqual(cfg.paths["output_dir"], (REPO / "outputs_paper").resolve())

    def test_unknown_parameter_is_rejected(self):
        text = PAPER_CONFIG.read_text(encoding="utf-8").replace("[parameters]", "[parameters]\nmin_dist = 0.5", 1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.toml"
            p.write_text(text, encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(p)

    def test_sphericity_sampler_override(self):
        from mitoexm.stats.bayes import _sampler
        cfg = load_config(PAPER_CONFIG, REPO / "config" / "paths.example.toml")
        self.assertEqual(cfg.bayes["metric_overrides"], {"sphericity": {"target_accept": 0.99, "tune": 4000}})
        sph = _sampler(cfg, metric="sphericity")
        self.assertEqual((sph["target_accept"], sph["tune"], sph["draws"]), (0.99, 4000, 2000))
        for metric in ("skeleton_length_um", "elongation_index", "volume_um3", "solidity", "n_branches"):
            other = _sampler(cfg, metric=metric)
            self.assertEqual((other["target_accept"], other["tune"]), (0.95, 2000), metric)
        # the elongation sensitivity refit keeps its explicit target_accept
        self.assertEqual(_sampler(cfg, target_accept=0.95, metric=None)["target_accept"], 0.95)

    def test_bad_metric_override_is_rejected(self):
        for bad in ("[bayes.metric_overrides.not_a_metric]\ntune = 1\n",
                    "[bayes.metric_overrides.solidity]\nchains = 2\n"):
            text = PAPER_CONFIG.read_text(encoding="utf-8").replace("[[cells]]", bad + "\n[[cells]]", 1)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "c.toml"
                p.write_text(text, encoding="utf-8")
                with self.assertRaises(ConfigError):
                    load_config(p)

    def test_voxel_size_helpers(self):
        self.assertTrue(voxel_size_matches({"x": 0.05, "y": 0.05, "z": 0.25}, 0.05, 0.25))
        self.assertFalse(voxel_size_matches({"x": 0.05, "y": 0.05, "z": 0.25}, 0.05, 0.26))
        self.assertEqual(physical_scale_zyx(0.04, 0.2, 4.0), (0.2 / 4.0, 0.04 / 4.0, 0.04 / 4.0))


if __name__ == "__main__":
    unittest.main()

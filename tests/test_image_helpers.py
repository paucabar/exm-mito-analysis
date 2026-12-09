"""Unit tests for the image-analysis helpers (need scipy, scikit-image; skipped otherwise)."""
import unittest

import numpy as np

from tests._helpers import has

HAVE_IMAGE = has("skimage") and has("scipy")


def ball(shape, center, radius):
    zz, yy, xx = np.indices(shape)
    return (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2 <= radius ** 2


@unittest.skipUnless(HAVE_IMAGE, "scikit-image / scipy not available")
class TestSegmentation(unittest.TestCase):
    def test_label_instances_border_separates_touching_objects(self):
        from mitoexm.segmentation import label_instances
        sem = np.zeros((1, 5, 9), dtype=np.uint8)
        sem[0, 1:4, 1:4] = 1
        sem[0, 1:4, 5:8] = 1
        sem[0, 1:4, 4] = 2           # shared border column
        self.assertEqual(label_instances(sem > 0).max(), 1)            # binary: merged
        lab = label_instances(sem, has_border=True)
        self.assertEqual(lab.max(), 2)                                 # border-aware: separate
        self.assertTrue(np.all(lab[sem > 0] > 0))                      # border voxels reclaimed

    def test_assign_instances_majority_overlap(self):
        from mitoexm.segmentation import assign_instances_to_cells
        inst = np.array([[1, 1, 1, 2, 2]])
        cells = np.array([[1, 1, 0, 0, 0]])
        filtered, cell_of = assign_instances_to_cells(inst, cells)
        self.assertEqual(cell_of, {1: 1})
        self.assertTrue(np.array_equal(filtered, [[1, 1, 1, 0, 0]]))

    def test_clean_cell_mask_keeps_largest_fragment(self):
        from mitoexm.segmentation import clean_cell_mask_fragments
        m = np.zeros((1, 10, 10), dtype=np.uint8)
        m[0, :5, :5] = 1
        m[0, 8, 8] = 1                  # 1-voxel stray fragment
        out = clean_cell_mask_fragments(m, min_voxels=10)
        self.assertEqual(int(out.sum()), 25)

    def test_iter_cell_crops_slices_index_full_frame(self):
        from mitoexm.segmentation import iter_cell_crops
        shape = (6, 30, 30)
        cell_mask = np.zeros(shape, dtype=np.uint8)
        cell_mask[1:5, 5:20, 5:20] = 1
        labels = np.zeros(shape, dtype=np.int32)
        labels[2:4, 8:11, 8:11] = 7
        nucleus = np.zeros(shape, dtype=bool)
        nucleus[2:4, 14:18, 14:18] = True
        image = np.arange(np.prod(shape)).reshape(shape)
        crops = list(iter_cell_crops(image, labels, nucleus, cell_mask, margin=2))
        self.assertEqual(len(crops), 1)
        c = crops[0]
        self.assertTrue(np.array_equal(image[c.slices], c.image))
        self.assertTrue(np.array_equal(labels[c.slices], c.labels))
        self.assertEqual([s.start for s in c.slices], [0, 3, 3])


@unittest.skipUnless(HAVE_IMAGE, "scikit-image / scipy not available")
class TestSplit(unittest.TestCase):
    params = {"min_dist_um": 0.5, "peak_threshold_um": 0.05, "min_split_fragment_um3": 0.02,
              "min_split_voxels": 10, "max_memory_gb": None}

    def test_two_overlapping_balls_are_split(self):
        from mitoexm.split import naive_watershed_split
        scale = (0.1, 0.1, 0.1)
        mask = ball((30, 30, 50), (15, 15, 15), 9) | ball((30, 30, 50), (15, 15, 34), 9)
        res = naive_watershed_split(mask, scale, min_dist_um=0.5)
        self.assertIsNotNone(res)
        labels_out, volumes = res
        self.assertEqual(len(volumes), 2)
        self.assertTrue(np.all(labels_out[mask] > 0))

    def test_single_ball_is_not_split(self):
        from mitoexm.split import naive_watershed_split
        mask = ball((30, 30, 30), (15, 15, 15), 9)
        self.assertIsNone(naive_watershed_split(mask, (0.1, 0.1, 0.1), min_dist_um=0.5))

    def test_split_cell_objects_ids(self):
        from mitoexm.split import split_cell_objects
        mask = ball((30, 30, 50), (15, 15, 15), 9) | ball((30, 30, 50), (15, 15, 34), 7)
        lbl = np.where(mask, 5, 0).astype(np.int32)
        new, events, failures = split_cell_objects(lbl, (0.1, 0.1, 0.1), self.params, log=lambda *_: None)
        self.assertEqual(failures, [])
        self.assertEqual(sorted(np.unique(new[new > 0]).tolist()), [5, 6])   # largest piece keeps id 5
        v5, v6 = (new == 5).sum(), (new == 6).sum()
        self.assertGreater(v5, v6)
        self.assertEqual({e["original_label"] for e in events}, {5})


@unittest.skipUnless(HAVE_IMAGE, "scikit-image / scipy not available")
class TestFeatures(unittest.TestCase):
    def test_extract_features_box(self):
        from mitoexm.features import extract_features
        lbl = np.zeros((10, 20, 20), dtype=np.int32)
        lbl[2:4, 2:12, 2:6] = 1          # 2 x 10 x 4 voxels
        df = extract_features(lbl, (0.5, 0.1, 0.1))
        self.assertAlmostEqual(float(df.volume_um3.iloc[0]), 80 * 0.5 * 0.1 * 0.1)
        self.assertGreaterEqual(float(df.elongation_index.iloc[0]), 1.0)
        self.assertLessEqual(float(df.solidity.iloc[0]), 1.0)

    def test_network_summary(self):
        import pandas as pd
        from mitoexm.features import compute_network_summary
        f = pd.DataFrame({"volume_um3": [1.0, 3.0], "n_branches": [1, 4], "euler_number": [1, 0]})
        s = compute_network_summary(f)
        self.assertEqual(s["n_objects"], 2)
        self.assertAlmostEqual(s["top1_volume_fraction"], 0.75)
        self.assertAlmostEqual(s["fragmentation_index"], 0.5)


if __name__ == "__main__":
    unittest.main()

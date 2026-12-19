import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import splits
from demo import examples, measure
from layers import Gabor
from predict import predict


class InspectionTests(unittest.TestCase):
    def test_internal_gap_preserves_outline(self):
        dents, dark = measure(examples())
        self.assertAlmostEqual(dents[0], dents[2], delta=1)
        self.assertGreater(dark[2] - dark[0], 15)

    def test_edge_dent(self):
        dents, _ = measure(examples())
        self.assertGreater(dents[1] - dents[0], 10)

    def test_texture_features(self):
        batch = torch.from_numpy(examples()[:, None]).repeat(1, 3, 1, 1)
        features = Gabor()(batch)
        self.assertEqual(features.shape, (3, 32))
        self.assertTrue(torch.isfinite(features).all())

    def test_stratified_folds(self):
        labels = torch.tensor([0] * 450 + [1] * 50)
        seen = []
        for _, train, val, test in splits(np.arange(500), labels):
            self.assertEqual(len(set(train) | set(val) | set(test)), 500)
            self.assertEqual([len(train), len(val), len(test)], [320, 80, 100])
            self.assertEqual([int(labels[i].sum()) for i in (train, val, test)], [32, 8, 10])
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(500)))

    def test_wrong_resolution(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.png"
            Image.new("RGB", (128, 256)).save(path)
            with self.assertRaisesRegex(ValueError, "256"):
                predict(None, path)

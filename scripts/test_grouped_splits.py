#!/usr/bin/env python3
"""Regression tests for exact-image split isolation in the alphabet trainer."""
import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_combined_arsl31 import make_split_indices


class GroupedSplitTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([0, 0, 0, 0, 1, 1], dtype=np.int32)
        self.sources = np.array([0, 0, 0, 0, 0, 0], dtype=np.int8)
        self.indices = np.array([0, 1, 140, 170, 0, 140], dtype=np.int32)
        self.hashes = np.array(["repeat", "repeat", "repeat", "test-only", "train-only", "val-only"])
        self.raw_counts = {(0, 0): 200, (0, 1): 200}

    def test_every_same_label_duplicate_goes_to_training_only(self):
        train, validation, test = make_split_indices(
            self.labels, self.sources, self.indices, self.hashes, self.raw_counts
        )
        duplicate_rows = {0, 1, 2}
        self.assertTrue(duplicate_rows.issubset(set(train)))
        self.assertTrue(duplicate_rows.isdisjoint(set(validation)))
        self.assertTrue(duplicate_rows.isdisjoint(set(test)))

    def test_unique_samples_keep_their_nominal_split(self):
        train, validation, test = make_split_indices(
            self.labels, self.sources, self.indices, self.hashes, self.raw_counts
        )
        self.assertIn(4, train)
        self.assertIn(5, validation)
        self.assertIn(3, test)


if __name__ == "__main__":
    unittest.main()

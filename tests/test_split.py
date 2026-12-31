"""Check the split assignments without needing a single photo."""

from collections import Counter
import unittest

from Training.working.input_pipeline import CLASSES, SPLITS, read_manifest


class SplitTest(unittest.TestCase):
    def test_membership(self):
        rows = read_manifest()
        self.assertEqual({r["breed"] for r in rows}, set(CLASSES))
        self.assertEqual(Counter(r["split"] for r in rows), SPLITS)
        self.assertEqual(len({r["split_group"] for r in rows}), 393)
        self.assertEqual(len({r["sha256"] for r in rows}), len(rows))
        for key in ("split_group", "animal_id", "keep_together", "canonical_sha256"):
            assignments = {}
            for row in rows:
                if row[key]:
                    partition = assignments.setdefault(row[key], row["split"])
                    self.assertEqual(partition, row["split"], key)

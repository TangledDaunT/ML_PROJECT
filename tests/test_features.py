import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from shared.features import extract_features, feature_names
from shared.train import discover_images


class FeatureTests(unittest.TestCase):
    def test_feature_vector_is_named_finite_and_stable(self):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        image[10:35, 18:48] = (40, 120, 210)

        vector = extract_features(image)

        self.assertEqual(vector.shape, (len(feature_names()),))
        self.assertEqual(vector.shape, (92,))
        self.assertTrue(np.isfinite(vector).all())

    def test_discovery_uses_nested_category_folder_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data" / "archive"
            for label in ("ants", "catterpillar"):
                category = root / label
                category.mkdir(parents=True)
                for index in range(8):
                    image = np.full((16, 16, 3), index * 10, dtype=np.uint8)
                    cv2.imwrite(str(category / f"{index}.png"), image)

            found = discover_images(Path(temporary) / "data")

        self.assertEqual(set(found), {"ants", "catterpillar"})
        self.assertEqual([len(found[label]) for label in sorted(found)], [8, 8])


if __name__ == "__main__":
    unittest.main()

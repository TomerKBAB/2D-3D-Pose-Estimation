import json
import os
import tempfile
import unittest

import numpy as np

from core.feature_map import FeatureMap
from picking.feature_matcher import remap_pt2d

META = {"width": 4, "depth": 4, "scale_xz": 0.25, "scale_y": 8.0}
POSE = {"position": np.zeros(3), "orientation": np.array([0.0, 0, 0, 1])}


def _noise(w, h):
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)


def _map_with_landmark():
    fm = FeatureMap()
    fm.register_view(POSE, _noise(400, 600))
    assert fm.set_pending_keypoint(0)
    fm.add_landmark(np.array([1.0, 2.0, 3.0]))
    return fm


class RemapTests(unittest.TestCase):
    def test_height_scales_both_axes_and_x_stays_centred(self):
        out = remap_pt2d((300, 100), (400, 600), (900, 300))
        np.testing.assert_allclose(out, (500, 50))

    def test_unknown_size_is_identity(self):
        np.testing.assert_allclose(remap_pt2d((3, 4), (0, 0), (9, 9)), (3, 4))


class FeatureMapTests(unittest.TestCase):
    def test_reopening_a_view_never_changes_landmarks(self):
        fm = _map_with_landmark()
        before = json.dumps(fm.to_dict(META, None))
        fm.register_view(POSE, _noise(700, 500))
        self.assertEqual(before, json.dumps(fm.to_dict(META, None)))

    def test_malformed_data_leaves_map_untouched(self):
        fm = _map_with_landmark()
        data = fm.to_dict(META, None)
        del data["reference_views"][0]["pose"]
        self.assertFalse(fm.from_dict(data))
        self.assertEqual(fm.landmark_count, 1)

    def test_truncated_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.json")
            with open(path, "w") as f:
                f.write('{"version": 2, "refer')
            self.assertFalse(FeatureMap().load_from_json(path, META))


if __name__ == "__main__":
    unittest.main()

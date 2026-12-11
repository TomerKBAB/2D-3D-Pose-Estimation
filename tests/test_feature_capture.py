import unittest
from unittest import mock

import numpy as np

from core.app import App, AppMode
from core.camera import Camera
from core.recorder import Recorder
from picking.picker import FEATURE_MIN_INLIERS, Picker

W, H = 800, 600


def _correspondences(n):
    """``n`` exact 2D-3D pairs seen by a camera at the origin looking -Z."""
    rng = np.random.default_rng(1)
    f = (H / 2) / np.tan(np.radians(30))
    out = []
    for _ in range(n):
        x, y, z = rng.uniform(-3, 3), rng.uniform(-2, 2), rng.uniform(-12, -6)
        out.append({"pt3d": np.array([x, y, z]),
                    "pt2d": np.array([W / 2 + f * x / -z, H / 2 - f * y / -z])})
    return out


def _capture(n):
    """Run the real Feature RUN capture on ``n`` matches; return the app."""
    app = mock.MagicMock()
    app.mode = AppMode.NAVIGATE
    app.camera = Camera(position=np.zeros(3))
    app.picker = Picker()
    app.recorder = Recorder()
    app.renderer.camera_viewport = (0, 0, W, H)
    app.feature_map.landmark_count = 100
    app.feature_map.match_view.return_value = _correspondences(n)
    with mock.patch("core.app.feature_matcher.detect_and_compute",
                    return_value=([], None)):
        App._capture_feature_frame(app)
    return app


class FeatureCaptureTests(unittest.TestCase):
    def test_too_few_agreeing_matches_are_rejected(self):
        app = _capture(FEATURE_MIN_INLIERS - 1)
        self.assertEqual(app.recorder.feature_true_poses, [])
        self.assertIsNone(app.picker.computed_camera)
        self.assertEqual(app.picker.picks, [])

    def test_enough_agreeing_matches_are_saved(self):
        app = _capture(FEATURE_MIN_INLIERS)
        self.assertEqual(len(app.recorder.feature_computed_poses), 1)

    def test_other_picking_still_accepts_four_points(self):
        picker = Picker()
        picker.set_correspondences(
            _correspondences(4), viewport_w=W, viewport_h=H)
        self.assertIsNotNone(picker.compute_pose(W, H))


if __name__ == "__main__":
    unittest.main()

import math
import unittest

from core.camera import Camera, poses_match


def _yawed(deg):
    cam = Camera()
    cam._apply_yaw(math.radians(deg))
    return cam.get_pose()


class PosesMatchTests(unittest.TestCase):
    def test_same_pose_matches(self):
        self.assertTrue(poses_match(_yawed(30), _yawed(30)))

    def test_one_key_frame_of_yaw_does_not(self):
        self.assertFalse(poses_match(_yawed(0), _yawed(0.86)))


class PitchTests(unittest.TestCase):
    def test_pitch_stops_short_of_vertical_both_ways(self):
        for step in (Camera.pitch_up, Camera.pitch_down):
            cam = Camera()
            for _ in range(200):
                step(cam)
            self.assertGreater(cam.up[1], 0.0)
            self.assertLessEqual(abs(cam.forward[1]), math.sin(math.radians(85)))


if __name__ == "__main__":
    unittest.main()

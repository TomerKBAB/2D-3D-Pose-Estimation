"""Unit tests for flow-chart state resolution and transition guards."""

import unittest

from core.recorder import Recorder, RecorderState
from core.app_state import (
    NAVIGATION,
    RECORD,
    PLAYBACK,
    PLAYBACK_PICKING,
    PICKING,
    TRACKERS,
    FEATURE_PRE,
    FEATURE_RUN,
    TransitionAction,
    composite_state_from,
    can_transition,
)


class CompositeStateTests(unittest.TestCase):
    def test_navigation(self):
        self.assertEqual(
            composite_state_from("NAVIGATE", "IDLE", "OFF"), NAVIGATION)

    def test_record(self):
        self.assertEqual(
            composite_state_from("NAVIGATE", "RECORDING", "OFF"), RECORD)

    def test_playback(self):
        self.assertEqual(
            composite_state_from("PLAYBACK", "PLAYBACK", "OFF"), PLAYBACK)

    def test_playback_picking(self):
        self.assertEqual(
            composite_state_from("PICK", "PLAYBACK", "OFF"), PLAYBACK_PICKING)

    def test_picking(self):
        self.assertEqual(
            composite_state_from("PICK", "IDLE", "OFF"), PICKING)

    def test_trackers(self):
        self.assertEqual(
            composite_state_from("TRACKERS", "IDLE", "OFF"), TRACKERS)

    def test_feature_pre_overrides_pick_mode(self):
        self.assertEqual(
            composite_state_from("PICK", "IDLE", "PRE"), FEATURE_PRE)

    def test_feature_run(self):
        self.assertEqual(
            composite_state_from("NAVIGATE", "IDLE", "RUN"), FEATURE_RUN)


class AllowedTransitionTests(unittest.TestCase):
    def test_chart_edges_allowed(self):
        cases = [
            (NAVIGATION, TransitionAction.R),
            (RECORD, TransitionAction.R),
            (PLAYBACK, TransitionAction.R),
            (RECORD, TransitionAction.CTRL_R),
            (NAVIGATION, TransitionAction.P),
            (PICKING, TransitionAction.P),
            (PLAYBACK, TransitionAction.P),
            (PLAYBACK_PICKING, TransitionAction.P),
            (NAVIGATION, TransitionAction.I),
            (TRACKERS, TransitionAction.I),
            (NAVIGATION, TransitionAction.F),
            (FEATURE_PRE, TransitionAction.F),
            (FEATURE_RUN, TransitionAction.F),
            (FEATURE_PRE, TransitionAction.ENTER),
        ]
        for state, action in cases:
            with self.subTest(state=state, action=action):
                ok, reason = can_transition(state, action, has_poses=True)
                self.assertTrue(ok, reason)

    def test_ctrl_r_requires_poses(self):
        ok, _ = can_transition(RECORD, TransitionAction.CTRL_R, has_poses=False)
        self.assertFalse(ok)


class RejectedTransitionTests(unittest.TestCase):
    def test_ctrl_r_only_from_record(self):
        for state in (NAVIGATION, PLAYBACK, PICKING, TRACKERS, FEATURE_PRE):
            with self.subTest(state=state):
                ok, _ = can_transition(state, TransitionAction.CTRL_R,
                                       has_poses=True)
                self.assertFalse(ok)

    def test_p_from_record_and_feature(self):
        for state in (RECORD, FEATURE_PRE, FEATURE_RUN, TRACKERS):
            with self.subTest(state=state):
                ok, _ = can_transition(state, TransitionAction.P)
                self.assertFalse(ok)

    def test_f_from_record_playback_picking(self):
        for state in (RECORD, PLAYBACK, PLAYBACK_PICKING, PICKING, TRACKERS):
            with self.subTest(state=state):
                ok, _ = can_transition(state, TransitionAction.F)
                self.assertFalse(ok)

    def test_i_only_navigation_and_trackers(self):
        for state in (RECORD, PLAYBACK, PICKING, FEATURE_PRE):
            with self.subTest(state=state):
                ok, _ = can_transition(state, TransitionAction.I)
                self.assertFalse(ok)

    def test_r_blocked_from_non_record_playback_states(self):
        for state in (PICKING, TRACKERS, FEATURE_PRE, FEATURE_RUN):
            with self.subTest(state=state):
                ok, _ = can_transition(state, TransitionAction.R)
                self.assertFalse(ok)

    def test_enter_only_from_feature_pre(self):
        for state in (NAVIGATION, FEATURE_RUN, PLAYBACK):
            with self.subTest(state=state):
                ok, _ = can_transition(state, TransitionAction.ENTER)
                self.assertFalse(ok)


class RecorderGuardTests(unittest.TestCase):
    def test_toggle_record_rejects_playback(self):
        rec = Recorder()
        rec.poses.append({"position": [0, 0, 0], "orientation": [0, 0, 0, 1]})
        rec.state = RecorderState.PLAYBACK
        rec.toggle_record()
        self.assertEqual(rec.state, RecorderState.PLAYBACK)

    def test_enter_playback_requires_recording(self):
        rec = Recorder()
        rec.poses.append({"position": [0, 0, 0], "orientation": [0, 0, 0, 1]})
        rec.enter_playback()
        self.assertEqual(rec.state, RecorderState.IDLE)

    def test_enter_playback_from_recording(self):
        rec = Recorder()
        rec.poses.append({"position": [0, 0, 0], "orientation": [0, 0, 0, 1]})
        rec.start_recording()
        rec.enter_playback()
        self.assertEqual(rec.state, RecorderState.PLAYBACK)

    def test_start_stop_recording(self):
        rec = Recorder()
        rec.start_recording()
        self.assertEqual(rec.state, RecorderState.RECORDING)
        rec.stop_recording()
        self.assertEqual(rec.state, RecorderState.IDLE)


if __name__ == "__main__":
    unittest.main()

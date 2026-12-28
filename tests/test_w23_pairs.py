"""Synthetic W23 event selection and scale controls."""
import unittest

import numpy as np

from scripts import w23_pairs as p


def drive(count=170, stop=(28, 39)):
    steps = np.full(count-1, 4.)
    if stop:
        steps[slice(*stop)] = 0.
    x = np.r_[0., np.cumsum(steps)]
    indices = np.arange(4500, 4500+20*count, 20)
    times = np.arange(indices[-1]+1)
    positions = np.zeros((len(times), 3))
    positions[:, 0] = np.interp(times, indices, x)
    return times, positions


class TestSelection(unittest.TestCase):
    def test_centered_stop_and_disjoint_control(self):
        times, xyz = drive()
        rows, audit = p.select(times, xyz)
        self.assertEqual(len(rows), 2)
        stop, moving = rows
        self.assertEqual((stop["kind"], moving["kind"]), ("stop", "moving"))
        self.assertEqual(stop["start"], 4580)
        self.assertEqual((stop["left"], stop["right"]), (11, 15))
        self.assertEqual((moving["left"], moving["right"]), (11, 15))
        self.assertGreaterEqual(moving["start"], stop["start"]+1200)
        self.assertAlmostEqual(stop["meters"], 192.)
        self.assertAlmostEqual(moving["meters"], 236.)
        self.assertGreater(audit["stops"], 0)

    def test_no_stop_no_overlap_and_no_prefix_reuse(self):
        for t, xyz in (drive(stop=None), drive(count=100), drive(stop=(0, 20))):
            rows, stats = p.select(t, xyz)
            self.assertFalse(rows)
            self.assertFalse(stats["selected"])
        t, xyz = drive()
        xyz[:4200] = np.nan
        t[20] = t[19]
        rows, _ = p.select(t, xyz)
        self.assertTrue(rows)

    def test_reject_time_glitch_inside_event(self):
        for delta in (0, 100):
            times, xyz = drive()
            times[5100] = times[5099]+delta
            rows, stats = p.select(times, xyz)
            self.assertFalse(rows)
            self.assertGreater(stats["bad"], 0)

    def test_control_matches_path_before_start_time(self):
        t, xyz = drive(count=230)
        xyz[7500:, 0] = xyz[7500, 0]+.8*(xyz[7500:, 0]-xyz[7500, 0])
        rows, _ = p.select(t, xyz)
        self.assertGreater(rows[1]["start"], 7000)
        self.assertLess(abs(rows[0]["meters"]-rows[1]["meters"]), 1.)

    def test_two_separate_stops_inside_window_do_not_qualify(self):
        t, xyz = drive(count=120, stop=(13, 23))
        xyz[5200:, 0] -= np.clip(t[5200:]-5200, 0, 200)*.2
        rows, _ = p.select(t, xyz)
        self.assertFalse(rows)


class TestControls(unittest.TestCase):
    def test_hard_switch_uses_same_cutoff_and_handles_missing_evidence(self):
        rows = [dict(depth=d, parallax=q, full=.1, chain=-.1) for d,q in
                ((.4, 14.), (.4, 14.01), (None, 0.), (.4, None))]
        np.testing.assert_allclose(p.switch(rows, "full"), [.4,.1,.1,.1])
        np.testing.assert_allclose(p.switch(rows, "chain"), [.4,-.1,-.1,-.1])

    def test_augmented_predictions_keep_w22_unmodified(self):
        v = np.tile([1., 0., 0.], (27, 7, 1))
        edges = np.tile(np.eye(4), (59, 1, 1))
        edges[:, 0, 3] = 1.
        arrays = dict(vectors=v, chain_edges=edges.copy(), gate_edges=edges.copy())
        rows = [dict(depth=np.log(2.), parallax=0. if i == 10 else 15., chain=0., full=0.)
                for i in range(26)]
        p.controls(arrays, rows)
        np.testing.assert_array_equal(arrays["gate_edges"], edges)
        np.testing.assert_array_equal(arrays["chain_edges"], edges)
        for name in ("hard", "hard_chain"):
            self.assertEqual(arrays[name+"_x"][10], 0.)
            self.assertAlmostEqual(arrays[name+"_x"][11], np.log(2.))
            self.assertAlmostEqual(arrays[name+"_edges"][-1, 0, 3], 2.)

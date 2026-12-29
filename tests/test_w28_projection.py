"""Synthetic checks for W28 geometry and the time-separated selection rule."""
import unittest

import numpy as np

from scripts import w26_transfer as t
from scripts import w28_projection as proj


def event(a=6, b=9, q=.1, delta=.04, keep=False):
    hard = np.linspace(0., .3, 27)
    full = hard.copy()
    full[:a] += 2.
    full[b:] += delta
    obs = dict(a=a, b=b, forward=q, keep=keep)
    return proj.decide(hard, full, obs)


class TestProjection(unittest.TestCase):
    def test_project_onto_signed_interval(self):
        self.assertAlmostEqual(event()["projected"], .04)
        self.assertAlmostEqual(event(delta=-.04)["projected"], 0.)
        self.assertAlmostEqual(event(delta=-.04)["unsigned"], .04)
        self.assertAlmostEqual(event(delta=-.04, q=-.2)["projected"], -.04)
        self.assertAlmostEqual(event(delta=.04, q=-.2)["projected"], 0.)
        self.assertAlmostEqual(event(delta=.4)["projected"], t.DEV_GT + .1 - t.FIXED)

    def test_exact_overlap_boundary_and_controls(self):
        for b, shared in ((8, 4), (9, 2), (10, 0), (11, 0)):
            e = event(b=b, q=.11)
            self.assertEqual(e["shared_frames"], shared)
            self.assertAlmostEqual(e["always"], .04)
            self.assertAlmostEqual(e["projected"], .04 if shared else e["centered"])
            self.assertAlmostEqual(e["project_gt"], .04 if shared else t.DEV_GT)
            self.assertIsNone(e["guarded"])
        self.assertAlmostEqual(event(keep=True)["guarded"], event()["centered"])

    def test_no_trigger_missing_and_zero_are_distinct(self):
        d = proj.decide(np.zeros(27), np.zeros(27), dict(a=None, b=None, forward=None, keep=False))
        self.assertTrue(all(d[k] is None for k in proj.NEW))
        self.assertIsNone(event(q=None)["projected"])
        self.assertAlmostEqual(event(q=None)["project_gt"], .04)
        self.assertAlmostEqual(event(q=0.)["projected"], .04)
        with self.assertRaises(ValueError):
            event(delta=float("nan"))

    def test_only_endpoint_differences_affect_bounds(self):
        x, y = np.arange(27.), np.arange(27.) + 20.
        y[5] += .03
        y[4] += 100.
        e = dict(a=2, b=5, forward=.2, keep=False)
        for a, b in ((x, y), (x + 100., y - 100.)):
            self.assertAlmostEqual(proj.decide(a, b, e)["projected"], .03)


class TestSelection(unittest.TestCase):
    @staticmethod
    def route():
        t = np.arange(4600)
        u = t / 5.
        x = u - np.clip(u - 88., 0., 60.) - .9 * np.clip(u - 688., 0., 60.)
        return t, np.stack([x, 0. * x, 0. * x], axis=1)

    def test_old_intervals_are_closed_and_all_are_excluded(self):
        t, xyz = self.route()
        clips, audit = proj.select(t, xyz, [(1180, 1500), (2900, 4599)], [])
        self.assertTrue(audit["excluded"] > 0)
        self.assertEqual([c["kind"] for c in clips], ["slow"])
        self.assertTrue(all(c["start"] > 1500 and c["start"] + 1180 < 2900 for c in clips))

    def test_slowest_internal_control_first_then_disjoint_stop(self):
        t, xyz = self.route()
        clips, audit = proj.select(t, xyz, [], [np.array([88., 0.])])
        slow, stop = clips
        self.assertEqual((slow["kind"], stop["kind"]), ("slow", "stop"))
        self.assertGreaterEqual(abs(stop["start"] - slow["start"]), 1200)
        self.assertAlmostEqual(slow["inner"], 2.8)
        self.assertFalse(stop["fresh"])
        self.assertGreater(audit["stops"], 0)
        self.assertGreater(audit["slow"], 0)

    def test_no_forced_pair_and_corrupted_timeline(self):
        t, xyz = self.route()
        clips, _ = proj.select(t[:1200], xyz[:1200], [], [])
        self.assertEqual([r["kind"] for r in clips], ["stop"])
        t[110] = t[109]
        clips, audit = proj.select(t[:1200], xyz[:1200], [], [])
        self.assertFalse(clips)
        self.assertEqual(audit["bad"], 1)

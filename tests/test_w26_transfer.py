"""Synthetic checks of the W26 sampling, fixed controls and donor test."""
import unittest
import numpy as np

from scripts import w26_transfer as t
from scripts import w26_report as report


def drive(n, stops):
    speed = np.full(n, .2)
    for start, end, v in stops:
        speed[start:end] = v
    return np.column_stack((np.cumsum(speed), np.zeros((n, 2))))


def observations():
    return [dict(link=i, depth=.1, parallax=1. if 6 <= i < 10 else 20.) for i in range(26)]


class TestPairing(unittest.TestCase):
    def test_disjoint_from_previous_experiment_and_from_other_clip(self):
        xyz = drive(6800, [(530, 750, 0.), (2900, 3180, 0.), (5300, 5500, .01)])
        pair, audit = t.select(range(len(xyz)), xyz, (0, 1200), [[0., 0.]])
        self.assertTrue(audit["selected"])
        stop, slow = pair
        self.assertGreater(stop["start"], 1200)
        self.assertLessEqual(stop["start"], 2900)
        self.assertGreaterEqual(abs(slow["start"] - stop["start"]), 1200)
        self.assertAlmostEqual(slow["min7"], 1.4)
        self.assertLess(stop["min7"], 1.)
        self.assertGreater(stop["distance"], 25.)

    def test_prefer_different_stop_location(self):
        xyz = drive(7000, [(600, 850, 0.), (3600, 3850, 0.)])
        pair, _ = t.select(range(len(xyz)), xyz, (5200, 6500), [xyz[650, :2]])
        self.assertGreater(pair[0]["start"], 2000)
        self.assertTrue(pair[0]["fresh"])

    def test_invalid_timeline_and_missing_pair_do_not_weaken_rule(self):
        xyz = drive(3400, [(600, 820, 0.)])
        times = np.arange(len(xyz))
        times[700] = times[699]
        pair, audit = t.select(times, xyz, (2500, 3000), [[0., 0.]])
        self.assertEqual(pair, [])
        self.assertGreater(audit["bad"], 0)
        pair, audit = t.select(range(len(xyz)), xyz, (1300, 3399), [[0., 0.]])
        self.assertFalse(audit["selected"])

    def test_no_stop_without_a_seven_step_interval_below_one_meter(self):
        xyz = drive(6000, [(600, 880, .01)])
        pair, _ = t.select(range(len(xyz)), xyz, (1000, 2180), [[0., 0.]])
        self.assertEqual(pair, [])


class TestControl(unittest.TestCase):
    def test_forward_is_not_a_bidirectional_average(self):
        calls = []
        def query(ids):
            calls.append(ids)
            return (.3, .4) if ids[0] < ids[-1] else (.9, .8)
        event = t.measure(observations(), np.arange(27) * .05, query)
        self.assertEqual((event["a"], event["b"]), (6, 10))
        self.assertEqual(calls[0], calls[1][::-1])
        self.assertAlmostEqual(event["forward"], .1)
        self.assertAlmostEqual(event["bridge"], .4)
        self.assertAlmostEqual(event["one_depth"], .2)
        self.assertAlmostEqual(event["fixed"], .087757)
        self.assertAlmostEqual(event["dev_gt"], .1477955)

    def test_invalid_query_does_not_disable_zero_query_controls(self):
        obs = t.measure(observations(), np.zeros(27), lambda ids: (None, .2))
        self.assertIsNone(obs["forward"])
        self.assertIsNone(obs["bridge"])
        self.assertEqual(obs["fixed"], t.FIXED)
        self.assertAlmostEqual(obs["one_depth"], .2)

    def test_no_event_no_bias_and_no_query(self):
        rows = observations()
        for r in rows:
            r["parallax"] = 15.
        obs = t.measure(rows, np.zeros(27), lambda ids: self.fail("unexpected query"))
        self.assertIsNone(obs["a"])
        for name in t.NEW:
            self.assertIsNone(obs[name])

    def test_unmatched_link_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            t.measure(observations()[::-1], np.zeros(27), lambda ids: None)


class TestExchange(unittest.TestCase):
    def test_crossed_costs_are_averaged_per_recipient(self):
        matrix = np.array([[1., 3., 5.], [2., 1., 2.], [4., 5., 6.]])
        r = report.assignment(matrix, ["a", "b", "c"])
        self.assertAlmostEqual(r["delta"], (-3. - 1. + 1.5) / 3)
        self.assertEqual(r["wins"], 2)
        self.assertAlmostEqual(r["drop"], 0.)  # removing a removes both its row and column
        self.assertAlmostEqual(r["own"], 8. / 3.)
        self.assertAlmostEqual(r["other"], 21. / 6.)

    def test_one_donor_and_ties_are_not_evidence(self):
        self.assertIsNone(report.assignment(np.array([[1.]]), ["a"]))
        r = report.assignment(np.ones((3, 3)), ["a", "b", "c"])
        self.assertEqual(r["wins"], 0)
        self.assertFalse(report.robust(r))
        with self.assertRaises(ValueError):
            report.assignment(np.ones((2, 3)), ["a", "b"])

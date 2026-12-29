"""Calibration, gating and leave-site-out invariants on synthetic events."""
import unittest

import numpy as np

from scripts import w26_transfer as t
from scripts import w27_calibration as cal


def sample(pixels):
    values = [20.] * 26
    values[5:5 + len(pixels)] = pixels
    links = [dict(link=i, parallax=p, depth=0., full=0.) for i, p in enumerate(values)]
    return links


class TestCalibration(unittest.TestCase):
    def test_core_needs_two_adjacent_links_inside_selected_run(self):
        for values, expected in (([.2, 1., 4.], 1.), ([.1, 5., .1], 5.), ([3., 4., .1, .3], .3)):
            links = sample(values)
            links[1]["parallax"] = links[2]["parallax"] = 0.
            evidence = cal.detect(links)
            self.assertEqual(evidence["a"], 5)
            self.assertAlmostEqual(evidence["px"], expected)
            self.assertEqual(evidence["keep"], expected <= 1.)

    def test_bad_inputs_and_no_event(self):
        links = sample([.3, .4])
        links[5]["depth"] = None
        self.assertIsNone(cal.detect(links)["px"])
        self.assertFalse(cal.detect(links)["keep"])
        self.assertTrue(all(x is None for x in cal.offsets(cal.detect(links), None).values()))
        for bad in (links[::-1], links[:10], [dict(links[0], parallax=-1.)] + links[1:]):
            with self.assertRaises(ValueError):
                cal.detect(bad)

    def test_controls_share_bias_and_keep_rule(self):
        e = cal.detect(sample([.4, .5]))
        for q in (0., -.1, .2, t.FIXED):
            a = cal.offsets(e, q)
            self.assertAlmostEqual(a["guarded"] - a["guard_gt"], q - t.FIXED)
            self.assertEqual(a["guard_raw"], q)
            self.assertEqual(a["centered"], a["guarded"])
        b = cal.offsets(cal.detect(sample([2., .2])), .12)
        self.assertAlmostEqual(b["centered"], t.DEV_GT + .12 - t.FIXED)
        for name in ("guard_gt", "guard_raw", "guarded"):
            self.assertIsNone(b[name])
        c = cal.offsets(e, None)
        self.assertIsNone(c["guarded"])
        self.assertEqual(c["guard_gt"], t.DEV_GT)

    def test_group_fit_excludes_all_dates_including_noncontiguous_revisits(self):
        obs = dict(a=(-.5, .2), b=(-.1, .01), c=(-.3, .1), d=(2., 1.))
        fitted = cal.fit_outside(obs, ["d", "a"])
        self.assertAlmostEqual(fitted["constant"], .2)
        self.assertAlmostEqual(fitted["typical"], .055)
        self.assertEqual(fitted["train"], ["b", "c"])
        obs.update(a=(999., -9.), d=(-7., -4.))
        self.assertEqual(cal.fit_outside(obs, ["a", "d"]), fitted)
        with self.assertRaises(ValueError):
            cal.fit_outside(obs, list(obs))

    def test_expected_switch_and_observation_checked(self):
        links = sample([.3, .4])
        x = np.zeros(27)
        e = dict(a=5, b=7, original=0., forward=.2)
        self.assertTrue(cal.validate(links, x, e)["keep"])
        for field, val in (("a", 4), ("original", .2), ("forward", float("nan"))):
            with self.assertRaises(ValueError):
                cal.validate(links, x, dict(e, **{field: val}))
        with self.assertRaises(ValueError):
            cal.validate(links, np.arange(27), e)

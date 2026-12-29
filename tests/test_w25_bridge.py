"""Geometry and negative controls for the two-sided W25 measurement."""
import unittest

import numpy as np

from scripts import w25_bridge as b


def window(centers, z):
    t = np.tile(np.eye(4), (8, 1, 1))
    t[:, 0, 3] = centers
    return dict(T_wc=t, depth=np.full((8, 8, 8), float(z)), conf=np.ones((8, 8, 8)))


def query(gap=50., scale=1.):
    return window(np.r_[np.arange(4), gap + np.arange(4) * 2] * scale, 12. * scale)


class TestSchedule(unittest.TestCase):
    def test_longest_bracketed_run_and_earliest_tie(self):
        mask = np.zeros(26, bool)
        mask[:5] = mask[7:10] = mask[11:14] = mask[18:20] = mask[21:] = True
        self.assertEqual(b.select(mask), (7, 10))
        self.assertEqual(b.indices(7, 10), [14, 15, 16, 17, 24, 25, 26, 27])

    def test_no_change_on_isolated_or_unbounded_low_motion(self):
        mask = np.zeros(26, bool)
        mask[[0, 1, 5, 9, 24, 25]] = True
        self.assertIsNone(b.select(mask))
        self.assertIsNone(b.select(np.ones(26, bool)))
        with self.assertRaises(ValueError):
            b.select(np.ones(25))

    def test_windows_are_chronological_and_in_bounds(self):
        self.assertEqual(b.indices(1, 25), [2, 3, 4, 5, 54, 55, 56, 57])
        for a, c in [(0, 3), (5, 6), (5, 26), (8, 5)]:
            with self.assertRaises(ValueError):
                b.indices(a, c)


class TestEstimate(unittest.TestCase):
    def setUp(self):
        self.left = window(np.arange(8) * 3., 36.)
        self.right = window(np.arange(8) * 4., 24.)

    def test_sign_and_missing_middle_step(self):
        for gap in (0., 3., 10000.):
            m, d = b.measure(self.left, self.right, query(gap), False)
            self.assertAlmostEqual(m, np.log(1.5))
            self.assertAlmostEqual(d, np.log(1.5))

    def test_reverse_maps_all_eight_predictions_to_physical_time(self):
        q = query()
        q["depth"][4:] *= 3
        rev = {k: v[::-1] for k, v in q.items()}
        x = b.measure(self.left, self.right, q, False)
        np.testing.assert_allclose(x, b.measure(self.left, self.right, rev, True))
        self.assertAlmostEqual(x[1], np.log(4.5))

    def test_query_gauge_cancels_and_endpoint_gauge_transforms(self):
        for k in (.01, 100.):
            q = query(scale=k)
            y = b.measure(self.left, self.right, q, False)
            np.testing.assert_allclose(y, [np.log(1.5)] * 2)
            left = window(np.arange(8) * 3. * k, 36. * k)
            np.testing.assert_allclose(b.measure(left, self.right, q, False), np.array(y) + np.log(k))

    def test_depth_and_motion_can_fail_independently(self):
        q = query()
        q["T_wc"][:4, 0, 3] = 0.
        m, d = b.measure(self.left, self.right, q, False)
        self.assertIsNone(m)
        self.assertIsNotNone(d)
        q = query()
        q["depth"][:2] = 0.
        m, d = b.measure(self.left, self.right, q, False)
        self.assertIsNotNone(m)
        self.assertIsNone(d)

    def test_average_is_in_log_space_and_fallback_is_explicit(self):
        v = b.offsets(.4, (.1, None), (.9, .3))
        self.assertAlmostEqual(v["forward"], -.3)
        self.assertAlmostEqual(v["reverse"], .5)
        self.assertAlmostEqual(v["bridge"], .1)
        self.assertIsNone(v["paired_depth"])
        self.assertIsNone(b.offsets(.3, (None, .1), (.2, .2))["bridge"])

    def test_shared_control_excludes_current_track_and_other_order(self):
        rows = [dict(mode=m, bridge=x) for m, x in
                (("s3", .7), ("s3", .1), ("s3", .3), ("both", 1.), ("s3", None))]
        b.pool(rows)
        np.testing.assert_allclose([r["shared"] for r in rows[:3]], [.2, .5, .4])
        self.assertIsNone(rows[3]["shared"])
        self.assertIsNone(rows[4]["shared"])

    def test_only_interval_increments_change_and_rotation_is_preserved(self):
        x = np.linspace(0., .26, 27)
        e = np.tile(np.eye(4), (59, 1, 1))
        e[:, 0, 3] = 1.
        track = dict(vectors=np.ones((27, 7, 3)), hard_edges=e, hard_x=x)
        new, edges = b.render(track, 4, 10, .6)
        np.testing.assert_allclose(np.diff(new - x), np.r_[np.zeros(4), np.full(6, .1), np.zeros(16)], atol=1e-12)
        np.testing.assert_array_equal(edges[:, :, :3], e[:, :, :3])
        for a, c, value in [(None, None, None), (4, 10, None), (4, 10, 0.)]:
            old, original = b.render(track, a, c, value)
            np.testing.assert_array_equal(old, x)
            np.testing.assert_array_equal(original, e)

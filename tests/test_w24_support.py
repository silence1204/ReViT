"""Synthetic checks for the W24 switches and offline interventions."""
import unittest
from itertools import permutations

import numpy as np

from scripts import w24_support as s


def decision(values):
    rows = [dict(link=i, parallax=float(np.nanmedian(v)), depth=.1, full=-.1)
            for i, v in enumerate(values)]
    return s.decide(rows, np.array(values, dtype=float))


class TestSupport(unittest.TestCase):
    def test_same_physical_step_must_be_visible_in_both(self):
        px = np.ones((27,7))
        px[0, :3] = 50
        px[1, 1] = 60
        px[1, 5:] = 40
        a = s.paired(px)
        self.assertEqual(a.shape, (26,5))
        np.testing.assert_array_equal(a[0], np.ones(5))
        px[1, 0] = 30
        np.testing.assert_array_equal(s.paired(px)[0], [30,1,1,1,1])

    def test_peak_requires_strict_threshold_and_budget_controls_count(self):
        vals = [[1,1,1,1,15], [4,4,4,4,14], [17]*5, [1,1,1,1,18]]
        masks = decision(vals)
        self.assertEqual(masks["hard"].tolist(), [True,True,False,True])
        self.assertEqual(masks["peak"].tolist(), [False,True,False,False])
        self.assertEqual(masks["budget"].tolist(), [True,False,False,False])

    def test_partial_support_keeps_hard_and_missing_depth_keeps_motion(self):
        v = np.array([[1,1,1,18,np.nan], [1,1,1,1,1], [1,1,np.nan,np.nan,np.nan]])
        rows = [dict(link=i, depth=d, parallax=p) for i,(d,p) in enumerate(((0.,1.),(None,1.),(0.,None)))]
        masks = s.decide(rows, v)
        for mask in masks.values():
            self.assertEqual(mask.tolist(), [True,False,False])

    def test_wrong_link_or_median_is_rejected(self):
        for i, val in [(1,1.),(0,2.)]:
            with self.assertRaises(ValueError):
                s.decide([dict(link=i, parallax=val, depth=.1)], np.ones((1,5)))

    def test_only_changed_log_increment_propagates_and_rotations_stay_fixed(self):
        steps = np.ones((26,5))
        steps[4,-1] = 18.
        rows = [dict(link=i, parallax=1., depth=.1, full=-.1) for i in range(26)]
        track = dict(vectors=np.ones((27,7,3)), chain_edges=np.tile(np.eye(4), (59,1,1)))
        masks = s.decide(rows, steps)
        s.extend(track, rows, masks)
        x = track["peak_x"]
        np.testing.assert_allclose(x[:5], np.arange(5)*.1)
        np.testing.assert_allclose(x[5:], np.arange(5,27)*.1-.2)
        np.testing.assert_equal(track["peak_edges"][:,:,:3], track["chain_edges"][:,:,:3])

    def test_no_threshold_search_when_no_depth_is_selected(self):
        masks = decision([[1,1,1,18,19], [15]*5])
        self.assertEqual(masks["budget"].sum(), 0)
        self.assertEqual(masks["peak"].sum(), 0)


class TestZones(unittest.TestCase):
    def test_two_links_per_side_can_share_an_interior_step(self):
        z = s.zones(11,15)
        self.assertEqual(np.flatnonzero(z == 0).tolist(), [11,12,13,14])
        self.assertEqual(np.flatnonzero(z == 1).tolist(), [9,10,15,16])
        self.assertEqual(np.sum(z == 2), 18)
        with self.assertRaises(ValueError):
            s.zones(12,12)

    def test_contributions_match_all_orders_in_nonlinear_case(self):
        costs = np.array([3., 1., 3., 7., 4., 8., 0., 1.])
        expected = np.zeros(3)
        for order in permutations(range(3)):
            mask = 0
            for i in order:
                expected[i] += (costs[mask | (1 << i)]-costs[mask])/6
                mask |= 1 << i
        got = s.allocate(costs)
        np.testing.assert_allclose(got, expected)
        self.assertAlmostEqual(sum(got), costs[7]-costs[0])
        with self.assertRaises(ValueError):
            s.allocate([np.nan]*8)

    def test_offline_swap_uses_increments_not_absolute_scales(self):
        z = s.zones(10,13)
        a, b = np.ones(27)*3, np.r_[0., np.cumsum(np.arange(26)/100.)]
        hybrids = s.hybrids(a, b, z)
        np.testing.assert_allclose(hybrids[0], a)
        np.testing.assert_allclose(hybrids[7]-a[0], b, atol=1e-12)
        self.assertAlmostEqual(hybrids[1,-1], 3.+.10+.11+.12)
        self.assertAlmostEqual(hybrids[6,-1], 3.+b[-1]-.10-.11-.12)

"""Synthetic reference controls and distance diagnostics for W18."""
import unittest
from collections import Counter

import numpy as np

from scripts import w17_graph as old
from scripts import w18_reference as ref
from scripts import w18_report as report


def poses(ids):
    t = np.array(ids)/20.
    T = np.tile(np.eye(4), (len(ids), 1, 1))
    T[:, 0, 3] = t
    T[:, 1, 3] = np.sin(.3*t)
    T[:, 2, 3] = .003*t**2
    return T


class TestReference(unittest.TestCase):
    def test_all_positions_and_w17_orders(self):
        self.assertEqual(len(ref.SCHEDULES), 22)
        self.assertEqual(len(set(ref.SCHEDULES.values())), 22)
        calls = ref.orders()
        self.assertEqual(len({tuple(f) for block in calls.values() for f in block.values()}), 216)
        for name, order in ref.SCHEDULES.items():
            self.assertEqual(len(order), 27)
            for i, (base, k) in enumerate(zip(ref.STARTS, order)):
                ids = calls[base][str(k)]
                self.assertEqual(sorted(ids), list(ref.NODES[2*i:2*i+8]))
                self.assertEqual(ids[0], base+20*k)
                self.assertEqual(ids[1:], sorted(ids[1:]))
        for w18, w17 in (("s0","A"), ("s3","mid"), ("center","center"), ("both","both")):
            for i, k in enumerate(ref.SCHEDULES[w18]):
                ids = old.orders(ref.STARTS[(i//3)*3])[old.ORDERS[w17][i%3]]
                self.assertEqual(calls[ref.STARTS[i]][str(k)], ids)

    def test_shared_controls_are_position_matched(self):
        shared, shifted = ref.GROUPS["shared"], ref.GROUPS["shifted"]
        for i in range(27):
            hist = lambda group: Counter(ref.SCHEDULES[n][i] for n in group)
            self.assertEqual(hist(shared), hist(shifted))
            self.assertEqual(hist(shared), Counter(range(1, 7)))
        for a, b in zip(shared, shifted):
            self.assertEqual(Counter(ref.SCHEDULES[a]), Counter(ref.SCHEDULES[b]))
            for n, expected in ((a, (17, 18)), (b, (0,))):
                ids = np.arange(27)*2+ref.SCHEDULES[n]
                self.assertIn(int(sum(np.diff(ids) == 0)), expected)

    def test_only_uses_selected_predictions_and_preserves_gauge(self):
        for name in ("s3", "share10", "shift10"):
            data = {}
            for i, (base, slot) in enumerate(zip(ref.STARTS, ref.SCHEDULES[name])):
                ids = ref.orders()[base][str(slot)]
                T = poses(ids)
                T[:, :3, 3] = T[:, :3, 3]*(i+1)+[5, 1, 7]
                data["seq", base] = {str(slot): dict(frame_idxs=ids, T_wc=T)}
            edges, info, links = ref.fuse(data, "seq", name)
            self.assertEqual(info["extra_components"], 0)
            self.assertEqual(len(links), 26)
            np.testing.assert_allclose(edges[:, :3, 3], np.diff(poses(ref.NODES)[:, :3, 3], axis=0), atol=1e-8)

    def test_reject_wrong_first_position(self):
        data = {}
        for base, block in ref.orders().items():
            ids = block["4"]
            data["seq", base] = {"3": dict(frame_idxs=ids, T_wc=poses(ids))}
        with self.assertRaisesRegex(ValueError, "order"):
            ref.fuse(data, "seq", "s3")

    def test_drift_detects_scale_but_ignores_global_gauge(self):
        gt = np.array([[1., 0., 0.]]*4)
        self.assertAlmostEqual(report.diagnose(7*gt, gt)["drift_pct"], 0.)
        pred = gt*np.array([1., 1., 3., 3.])[:, None]
        r = report.diagnose(pred, gt)
        self.assertAlmostEqual(r["drift_pct"], 25.)
        self.assertAlmostEqual(r["mag_mse"], .25)
        self.assertAlmostEqual(r["dir_mse"], 0.)

    def test_direction_decomposition_with_zero_motion(self):
        gt = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        r = report.diagnose(-gt, gt)
        self.assertAlmostEqual(r["drift_pct"], 0.)
        self.assertAlmostEqual(r["dir_mse"], 8./3.)
        self.assertAlmostEqual(r["mag_mse"], 0.)
        with self.assertRaises(ValueError):
            report.diagnose(gt, np.zeros_like(gt))

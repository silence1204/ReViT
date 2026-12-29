"""Image-only keyframes, variable-size fusion and full timeline restoration."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts import w22_depth as d
from scripts import w25_bridge as bridge
from scripts import w29_keyframes as k


def window(ids):
    T = np.tile(np.eye(4), (8, 1, 1))
    T[:, 0, 3] = np.asarray(ids) * .8
    return dict(T_wc=T, K=np.tile([[300., 0., 32.], [0., 300., 32.], [0., 0., 1.]], (8, 1, 1)),
                depth=np.full((8, 8, 8), 20.), conf=np.ones((8, 8, 8)))


class TestKeyframes(unittest.TestCase):
    def test_texture_and_motion(self):
        x = np.random.RandomState(8).randint(10, 190, (192, 320))
        f = k.describe(x)
        self.assertAlmostEqual(k.similarity(f, k.describe(x + 30)), 1.)
        self.assertLess(k.similarity(f, k.describe(np.roll(x, 5, 1))), .95)
        self.assertIsNone(k.similarity(f, k.describe(0*x)))

    def test_run_needs_anchor_consistency_to_avoid_slow_creep(self):
        def score(i, j):
            return 1. if abs(i-j) <= 1 else .4
        runs = k.static_runs(list(range(60)), score)
        self.assertFalse(runs)

    def test_timing_endpoints_and_budget(self):
        values = list(range(60))
        values[20:33] = [20] * 13
        runs = k.static_runs(values, lambda i, j: float(i == j))
        self.assertEqual(runs, [(20, 32)])
        plan = k.schedule(runs)
        m = plan["motion"]
        self.assertEqual(len(m), 50)
        self.assertEqual(len(m), len(plan["even"]))
        self.assertTrue({0, 20, 32, 59} <= set(m))
        self.assertNotEqual(m, plan["even"])
        self.assertEqual(k.schedule([])["motion"], list(range(60)))
        self.assertEqual(len(k.schedule([(0, 59)])["motion"]), 16)

    def test_placement_uses_image_endpoints_and_controls_match_span(self):
        runs = [(20, 35)]
        for ids in k.schedule(runs).values():
            a, b = k.placement(ids, runs)
            self.assertLessEqual(ids[2*a + 3], 20)
            self.assertGreaterEqual(ids[2*b + 4], 35)
            offsets = k.controls(len(ids), (a, b))
            self.assertEqual(len(offsets), 3)
            for i, j in offsets:
                self.assertEqual(j - i, b - a)
                self.assertLess(max(bridge.indices(i, j)), len(ids))
        self.assertIsNone(k.placement(list(range(60)), [(0, 12)]))

    def test_restored_edge_composes_and_retains_endpoints(self):
        z = np.tile(np.eye(4), (2, 1, 1))
        z[0, :3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        z[:, 0, 3] = [4., 2.]
        t = np.array([0, 1, 4, 5])
        out = k.restore(z, [0, 2, 3], t)
        np.testing.assert_allclose(out[0] @ out[1], z[0], atol=1e-10)
        np.testing.assert_allclose(out[0, :3, 3], [1., 0., 0.])
        np.testing.assert_array_equal(out[2], z[1])
        np.testing.assert_array_equal(k.restore(out, list(range(4)), t), out)
        with self.assertRaises(ValueError):
            k.restore(z, [0, 2, 3], [0, 0, 4, 5])

    def test_fusion_on_even_keyframe_counts(self):
        for n in (16, 32, 60):
            ids = list(range(n))
            windows = [dict(frame_idxs=ids[i:i+8], **window(ids[i:i+8])) for i in range(0, n-7, 2)]
            track, links = d.assemble(windows, ids)
            x, z = k.hard(track, links)
            self.assertEqual(len(x), (n-6)//2)
            self.assertEqual(z.shape, (n-1, 4, 4))
            np.testing.assert_allclose(z[:, 0, 3], .8, atol=1e-8)
            y, adjusted = bridge.render(track, 1, 3, .2)
            np.testing.assert_allclose(y[-1]-x[-1], .2)
            np.testing.assert_array_equal(adjusted[:, :, :3], z[:, :, :3])

    def test_no_trigger_exact_fallback(self):
        ids = list(range(30))
        windows = [window(ids[i:i+8]) for i in range(0, 24, 2)]
        record, poses = k.predict(ids, [], windows, lambda ids, role: self.fail(role))
        self.assertEqual(record["base_windows"], 12)
        self.assertIsNone(record["target"])
        np.testing.assert_array_equal(poses["hard"], poses["raw"])
        np.testing.assert_array_equal(poses["hard"], poses["native"])

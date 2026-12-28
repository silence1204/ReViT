"""Analytic checks for W19, with no data or model dependencies."""
import unittest

import numpy as np

from scripts import w17_graph as graph
from scripts import w18_reference as ref
from scripts import w19_bias as bias


def track(ids):
    t = np.asarray(ids, dtype=float)/20.
    P = np.tile(np.eye(4), (len(ids), 1, 1))
    P[:, 0, 3] = t
    return P


def windows(slot, gauges=None):
    result = []
    for i, b in enumerate(ref.STARTS):
        ids = ref.order(b, slot)
        T = track(ids)
        T[:, 0, 3] -= T[0, 0, 3]
        if gauges is not None:
            T[:, :3, 3] *= gauges[i]
        result.append(dict(frame_idxs=ids, T_wc=T))
    return result


class TestBias(unittest.TestCase):
    def setUp(self):
        self.gt = track(range(5181))

    def state(self, slot, x, w=None, mode="path"):
        return bias.factor(w or windows(slot), x, self.gt, ref.NODES, mode)

    def test_window_scale_changes_cancel(self):
        gauge = np.linspace(.2, 9., 27)
        x = np.sin(np.arange(27))*.2
        for mode in ("path", "rms"):
            a = self.state(0, x, mode=mode)
            b = self.state(3, x+3.-np.log(gauge), windows(3, gauge), mode)
            np.testing.assert_allclose(a["residual"], b["residual"], atol=1e-10)
            np.testing.assert_allclose(bias.render(a, a), bias.render(b, a), atol=1e-10)
            np.testing.assert_allclose(bias.render(b, None)[:, 0, 3], 1., atol=1e-10)

    def test_scale_only_attribution_and_telescoping(self):
        a = self.state(0, .04*np.arange(27))
        b = self.state(3, np.zeros(27))
        stats = bias.propagation(a)
        self.assertAlmostEqual(stats["signed"], .04)
        self.assertAlmostEqual(stats["lag12"], .48)
        result = bias.swap(a, b, self.gt)
        self.assertAlmostEqual(result["geometry"], 0., places=9)
        self.assertAlmostEqual(result["scale"], result["total"])
        self.assertGreater(result["scale"], 0.)
        self.assertAlmostEqual(result["neutral0"], 0., places=9)

    def test_rotation_and_heading_error_stay_in_geometry(self):
        w = windows(0)
        for entry in w:
            entry["T_wc"][:, 0, 3] *= -1.
        a = self.state(0, np.zeros(27), w)
        b = self.state(3, np.zeros(27))
        r = bias.swap(a, b, self.gt)
        self.assertAlmostEqual(r["scale"], 0.)
        self.assertGreater(r["geometry"], 1.)
        self.assertAlmostEqual(r["total"], r["scale"]+r["geometry"])

    def test_static_window_retains_native_scale(self):
        self.gt[list(ref.NODES[:8]), 0, 3] = 200.
        x = np.arange(27)*.02
        a = self.state(0, x)
        b = self.state(3, -x)
        self.assertFalse(a["valid"][0])
        self.assertEqual(a["residual"][0], 0.)
        self.assertAlmostEqual(bias.render(a, b)[0, 0, 3], bias.render(a, a)[0, 0, 3])
        self.assertEqual(bias.propagation(a)["valid_windows"], 26)
        self.assertEqual(bias.propagation(a)["valid_links"], 25)

    def test_physical_edge_matching(self):
        states = [self.state(k, np.zeros(27)) for k in range(8)]
        rows = bias.distance_profile(states)
        self.assertEqual(len(rows), 27*7)
        self.assertTrue(all(r["near_angle"] == r["far_angle"] == 0. for r in rows))
        self.assertTrue(all(r["near_count"] and r["far_count"] for r in rows))
        with self.assertRaises(ValueError):
            bias.distance_profile(states[:-1])

    def test_graph_controls_isolate_weighting(self):
        rows = graph.links(windows(3))
        rows[9]["log_ratio"] = 1.3
        rows[9]["mad"] = 1.
        fits = {m: graph.solve(27, rows, m)[0] for m in ("ls", "graph", "spread", "huber")}
        self.assertGreater(np.linalg.norm(fits["ls"]), np.linalg.norm(fits["huber"]))
        self.assertGreater(np.linalg.norm(fits["huber"]), np.linalg.norm(fits["spread"]))
        for r in rows:
            r["mad"] = 0.
        np.testing.assert_allclose(graph.solve(27, rows, "graph")[0], fits["huber"])

    def test_signed_calibration_uses_date_medians(self):
        rows = [dict(seq=s, method=n, signed=y) for s, y in enumerate([.1, .1, .1, .1, .2, 1.])
                for n in ("s0", "s3")]
        model = bias.calibrate(rows)
        self.assertAlmostEqual(model["s0"], .1)
        corrected = bias.adjust(windows(0), np.arange(27)*.1, ref.NODES, model["s0"])
        np.testing.assert_allclose(corrected[:, 0, 3], 1., atol=1e-10)

"""Synthetic geometry, VGGT output layout and numerical controls for W22."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from scripts import w22_depth as d


def window(i, scale=1.):
    ids = np.arange(2*i, 2*i+8)
    T = np.tile(np.eye(4), (8, 1, 1))
    T[:, 0, 3] = scale*ids
    return dict(frame_idxs=ids.tolist(), T_wc=T,
                K=np.tile([[300., 0., 32.], [0., 300., 32.], [0., 0., 1.]], (8, 1, 1)),
                depth=np.broadcast_to((10.+ids[:, None, None])*scale, (8, 8, 8)).copy(),
                conf=np.ones((8, 8, 8)))


class TestGeometry(unittest.TestCase):
    def test_median_shared_depth_in_physical_order_ignores_two_bad_frames(self):
        a, b = window(0, 2.), window(1, 5.)
        b["depth"][:2] *= 100.
        b["depth"][6:] = 0.
        row = d.evidence(a, b)
        self.assertAlmostEqual(row["depth"], np.log(.4))
        self.assertEqual(row["frames"], 6)
        b["frame_idxs"].reverse()
        with self.assertRaisesRegex(ValueError, "overlap"):
            d.evidence(a, b)

    def test_disjoint_confidence_masks_do_not_fabricate_a_ratio(self):
        a, b = window(0), window(1)
        a["conf"][:, :4] = 2.
        b["conf"][:, 4:] = 2.
        row = d.evidence(a, b)
        self.assertEqual(row["frames"], 0)
        self.assertIsNone(row["depth"])

    def test_parallax_depends_on_camera_centers_and_not_rotation_only(self):
        a = window(0)
        a["T_wc"][:, 0, 3] = 0.
        a["T_wc"][1, :2, :2] = [[0., -1.], [1., 0.]]
        np.testing.assert_allclose(d.parallax(a), 0., atol=1e-10)
        p = d.parallax(window(0))
        self.assertTrue(28. < p[0] < 31.)
        np.testing.assert_allclose(p, d.parallax(window(0, 17.)), atol=1e-10)

    def test_gate_prefers_depth_at_rest_not_in_fast_translation(self):
        a, b = window(0), window(1)
        self.assertLess(d.evidence(a, b)["alpha"], .5)
        b["T_wc"][:, 0, 3] = 0.
        self.assertEqual(d.evidence(a, b)["alpha"], 1.)

    def test_controls_preserve_total_weight_and_missing_depth_falls_back(self):
        rows = [dict(full=.1, depth=.5, alpha=i/25.) for i in range(26)]
        rows[5].update(alpha=0., depth=None)
        out = d.increments(rows)
        for k in ("depth", "mean", "shift", "gate"):
            self.assertEqual(out[k][5], .1)
        for k in ("mean", "shift"):
            self.assertAlmostEqual(out[k].sum(), out["gate"].sum())
            self.assertFalse(np.allclose(out[k], out["gate"]))
        self.assertAlmostEqual(out["gate"][-1], .5)
        self.assertAlmostEqual(out["gate"][0], .1)
        self.assertAlmostEqual(out["gate"][10], .26)
        for row in rows:
            row.update(depth=None, alpha=0.)
        for y in d.increments(rows).values():
            np.testing.assert_allclose(y, .1)

    def test_recover_all_scales_and_trajectory_with_independent_window_units(self):
        windows = [window(i, 1./(i+1)) for i in range(27)]
        arrays, rows = d.assemble(windows, tuple(range(60)))
        self.assertEqual(len(rows), 26)
        for method in d.METHODS:
            np.testing.assert_allclose(arrays[method+"_x"], np.log(np.arange(1, 28)), atol=1e-9)
            np.testing.assert_allclose(arrays[method+"_edges"][:, 0, 3], 1., atol=1e-9)

    def test_two_fusion_policies_share_exact_depth_transport(self):
        windows = [window(i) for i in range(27)]
        windows[3]["depth"] *= 2.
        arrays, _ = d.assemble(windows, tuple(range(60)))
        np.testing.assert_array_equal(arrays["depth_x"], arrays["depth_eq_x"])
        self.assertFalse(np.allclose(arrays["depth_edges"], arrays["depth_eq_edges"]))
        self.assertAlmostEqual(arrays["depth_x"][3], -np.log(2.))
        self.assertAlmostEqual(arrays["full_x"][3], 0.)


class TestReadout(unittest.TestCase):
    def setUp(self):
        self.block = nn.Identity()
        marker = torch.tensor([2., 1.]).reshape(1, 2, 1, 1)
        self.agg = SimpleNamespace(camera_token=marker, register_token=marker.expand(1, 2, 4, 1),
                                   frame_blocks=[self.block])
        self.runner = SimpleNamespace(model=SimpleNamespace(aggregator=self.agg), predict=self.predict)

    def predict(self, paths):
        x = torch.ones(8, 6, 1)
        x[0, :5] = 2.
        role = self.block(x)
        self.first = paths[role[:, 0, 0].argmax().item()]
        ids = np.array(paths, dtype=float)
        T = np.tile(np.eye(4), (8, 1, 1))
        T[:, 0, 3] = -ids
        K = np.tile(np.eye(3), (8, 1, 1))
        K[:, 0, 0] += ids
        return dict(T_cw=T[:, :3], K=K, depth=np.broadcast_to(ids[:, None, None, None]+1., (8, 64, 64, 1)),
                    depth_conf=np.broadcast_to(10.-ids[:, None, None], (8, 64, 64)))

    def test_capture_restores_all_outputs_and_cleans_up_hook(self):
        for mode in ("s3", "both"):
            w = d.capture(self.runner, list(range(8)), mode)
            self.assertEqual(self.first, 3)
            self.assertFalse(self.block._forward_pre_hooks)
            np.testing.assert_array_equal(w["T_wc"][:, 0, 3], np.arange(8))
            np.testing.assert_array_equal(w["K"][:, 0, 0], np.arange(8)+1)
            np.testing.assert_array_equal(w["depth"][:, 2, 2], np.arange(8)+1)
            np.testing.assert_array_equal(w["conf"][:, 2, 2], 10.-np.arange(8))

    def test_failed_inference_removes_hook(self):
        self.runner.predict = lambda paths: 1/0
        with self.assertRaises(ZeroDivisionError):
            d.capture(self.runner, list(range(8)), "both")
        self.assertFalse(self.block._forward_pre_hooks)

    def test_cache_signature_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"sample.npz"

            def make():
                return d.capture(self.runner, list(range(8)), "s3")

            self.assertFalse(d.cached(p, "a", make)[1])
            self.assertTrue(d.cached(p, "a", make)[1])
            self.assertFalse(d.cached(p, "b", make)[1])
            p.write_bytes(b"corrupted")
            self.assertFalse(d.cached(p, "b", make)[1])
            bad = make()
            bad["K"][2, 0, 0] = 0.
            with self.assertRaises(ValueError):
                d.cached(p, "c", lambda: bad)

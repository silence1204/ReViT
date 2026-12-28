"""Synthetic windows in arbitrary, independent local gauges."""
import unittest

import numpy as np

from scripts import w17_graph as graph
from scripts import w19_bias as bias
from scripts import w21_transport as t


def synthetic():
    poses = np.tile(np.eye(4), (59, 1, 1))
    steps = np.column_stack([np.linspace(1, 2, 59), np.sin(np.arange(59)), np.zeros(59)])
    poses[:, :3, 3] = steps
    gauge = np.exp(np.linspace(0., 3., 27))
    v = np.stack([steps[i:i+7] for i in range(0, 54, 2)]) * gauge[:, None, None]
    return dict(vectors=v, x=-np.log(gauge), edges=poses, extra=0)


class TestTransport(unittest.TestCase):
    def test_independent_gauges_preserve_all_59_translations(self):
        rec = synthetic()
        for slot in (0, 3):
            predictions, links = t.predict(rec, slot)
            self.assertEqual(len(links), 26)
            self.assertEqual(sum(r["fallback"] for r in links), 0)
            for method in t.METHODS:
                x, edges = predictions[method]
                np.testing.assert_allclose(x, rec["x"], atol=1e-12)
                np.testing.assert_allclose(edges, rec["edges"], atol=1e-12)

    def test_replay_original_chain_with_turns_and_varying_window_origins(self):
        paths = []
        for i in range(27):
            ids = graph.NODES[2*i:2*i+8]
            times = np.arange(2*i, 2*i+8)
            poses = np.tile(np.eye(4), (8, 1, 1))
            poses[:, 0, 3] = (times+10*i)/(i+1)
            poses[:, 1, 3] = np.cos(times)/(i+1)
            a = .05*times
            poses[:, 0, 0] = poses[:, 1, 1] = np.cos(a)
            poses[:, 0, 1], poses[:, 1, 0] = -np.sin(a), np.sin(a)
            paths.append(dict(frame_idxs=list(ids), T_wc=poses))
        edges, info, links = graph.fuse(paths, "chain")
        x = np.array([0.]+[r["log_scale_j"] for r in links[:26]])
        rec = dict(vectors=bias.local_vectors(paths), x=x, edges=edges, extra=info["extra_components"])
        predictions, _ = t.predict(rec, 3)
        np.testing.assert_allclose(np.exp(predictions["full"][0]), np.arange(1., 28.), atol=1e-9)
        np.testing.assert_allclose(predictions["full"][1], edges, atol=1e-9)

    def test_opposite_direction_and_one_oversized_step(self):
        a = np.tile([1., 0., 0.], (5, 1))
        b = a.copy()
        b[0] *= -4.
        b[2] *= 1e5
        row = t.link(a, b, 3, .04)
        self.assertLess(abs(row["full"]), .001)
        self.assertLess(row["path"], -9.)
        self.assertFalse(row["fallback"])

    def test_projection_symmetric_in_two_window_scales(self):
        a = np.arange(1., 16.).reshape(5, 3)
        b = a.copy()
        b[2, 0] *= 2.
        row = t.link(a, b, 3, .2)
        swapped = t.link(5*b, 2*a, 3, -.2)
        for key in ("path", "near", "agree", "full", "reverse"):
            self.assertAlmostEqual(row[key]+swapped[key], np.log(2.5))

    def test_weak_alignment_preserves_original_link(self):
        a = np.tile([1., 0., 0.], (5, 1))
        b = a.copy()
        b[:3] *= -1.
        row = t.link(a, b, 3, .17)
        self.assertEqual(row["full"], .17)
        self.assertEqual(row["agree"], .17)
        self.assertEqual(row["path"], 0.)
        self.assertTrue(row["fallback"])
        b[:] = 0.
        row = t.link(a, b, 0, -.12)
        self.assertEqual(row["path"], -.12)
        self.assertEqual(row["full"], -.12)

    def test_reference_weights_favor_closer_candidate_and_leave_rotations(self):
        rec = synthetic()
        v = np.zeros_like(rec["vectors"])
        v[:, :, 0] = 1.
        v[0, 2, 0] = 3.
        ref = rec["edges"]
        ref[2, :2, :2] = [[0., -1.], [1., 0.]]
        values = [t.fuse(v, np.zeros(27), ref, slot, power) for slot, power in
                  ((3, 0), (3, 1), (3, -1), (0, 1))]
        self.assertEqual(values[0][2, 0, 3], 2.)
        self.assertGreater(values[1][2, 0, 3], 2.)
        for out in values[2:]:
            self.assertLess(out[2, 0, 3], 2.)
        for out in values:
            np.testing.assert_array_equal(out[:, :3, :3], ref[:, :3, :3])
            self.assertEqual(out[58, 0, 3], 1.)

    def test_mismatched_fusion_or_disconnected_archive_stops(self):
        for name in ("edges", "x", "vectors", "extra"):
            rec = synthetic()
            rec[name] = rec[name]+.1 if name != "extra" else 1
            with self.assertRaises(ValueError):
                t.predict(rec, 3)

    def test_ablation_isolates_transport_and_fusion(self):
        rec = synthetic()
        rec["vectors"][6, 4] *= 1.6
        rec["edges"] = t.fuse(rec["vectors"], rec["x"], rec["edges"], 3, 0)
        p, _ = t.predict(rec, 3)
        np.testing.assert_array_equal(p["chain"][0], p["fuse"][0])
        np.testing.assert_array_equal(p["full"][0], p["scale"][0])
        for a, b in (("full", "scale"), ("full", "fuse"), ("full", "near"), ("full", "agree")):
            self.assertGreater(np.max(np.abs(p[a][1]-p[b][1])), 1e-6)

    def test_exchange_uses_scaled_path_not_raw_window_gauge(self):
        a = synthetic()
        b = synthetic()
        b["vectors"] *= 3.
        b["x"] -= np.log(3.)
        b["x"][7:] += np.log(2.)
        out = t.exchange(a["vectors"], a["edges"], b["vectors"], b["x"], 3, 0)
        np.testing.assert_allclose(out[:14], a["edges"][:14], atol=1e-12)
        np.testing.assert_allclose(out[20:, :3, 3], 2*a["edges"][20:, :3, 3], atol=1e-12)

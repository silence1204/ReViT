"""Synthetic tests for long-window synchronization and the W17 server pipeline."""
import unittest

import numpy as np

from scripts import w17_graph as graph
from scripts import w16_reference as ref


def track(ids, scale=1.):
    poses = np.tile(np.eye(4), (len(ids), 1, 1))
    poses[:, 0, 3] = (np.asarray(ids) - ids[0]) * scale / 20.
    return poses


def block(base, varied=False):
    results = {}
    for i, (name, ids) in enumerate(graph.orders(base).items()):
        T = track(ids, (i+1)*.37 if varied else 1.)
        if varied:
            # Independent local world rotations and origins should cancel out.
            T[:, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) @ T[:, :3]
            T[:, :3, 3] += [5., -9., 11.]
        results[name] = dict(frame_idxs=ids, T_wc=T)
    return results


class TestGraph(unittest.TestCase):
    def test_budget_and_midpoint(self):
        for names in graph.ORDERS.values():
            calls = [graph.orders(b)[k] for b in graph.BASES for k in names]
            self.assertEqual(len(calls), 27)
            for t, ids in enumerate(calls):
                self.assertEqual(sorted(ids), list(graph.NODES[2*t:2*t+8]))
                if names == graph.ORDERS["mid"]:
                    self.assertEqual(ids[0], sorted(ids)[3])
        self.assertEqual(len({tuple(v) for b in graph.BASES for v in graph.orders(b).values()}), 81)

    def test_ratio_orientation_and_shared_support(self):
        w = block(1000, True)
        a, b, c = [w[k] for k in graph.ORDERS["center"]]
        links = graph.links([a, b, c])
        self.assertEqual([v["count"] for v in links], [15, 15, 6])
        self.assertAlmostEqual(np.exp(links[0]["log_ratio"]), ref.overlap_ratio(b, a, "pair")[0])
        self.assertAlmostEqual(links[0]["log_ratio"]+links[1]["log_ratio"], links[2]["log_ratio"])
        with self.assertRaises(ValueError):
            ref.overlap_ratio(c, a, "pair")

    def test_se3_and_scale_invariance_all_methods(self):
        blocks = {b: block(b, True) for b in graph.BASES}
        for method in graph.LONG:
            order, mode = method.split("_")
            w = [blocks[b][k] for b in graph.BASES for k in graph.ORDERS[order]]
            edges, info, _ = graph.fuse(w, mode)
            self.assertEqual(edges.shape, (59, 4, 4))
            self.assertEqual(info["extra_components"], 0)
            np.testing.assert_allclose(edges[:, :3, :3], np.tile(np.eye(3), (59, 1, 1)), atol=1e-10)
            np.testing.assert_allclose(edges[:, 0, 3], edges[0, 0, 3], atol=1e-10)
            self.assertGreater(edges[0, 0, 3], 0)
            np.testing.assert_allclose(edges[:, 1:3, 3], 0., atol=1e-10)

    def test_robust_fit_against_one_corrupted_constraint(self):
        links = [dict(i=i, j=i+d, log_ratio=0., count=15, mad=0.)
                 for d in (1, 2) for i in range(9-d)]
        links[4]["log_ratio"] = 2.
        chain, _ = graph.solve(9, links, "chain")
        ls, _ = graph.solve(9, links, "ls")
        robust, _ = graph.solve(9, links, "graph")
        self.assertAlmostEqual(chain[-1], 2.)
        self.assertLess(np.linalg.norm(robust), np.linalg.norm(ls))
        self.assertLess(abs(robust[-1]), .3)

    def test_disconnected_graph_keeps_every_window(self):
        rows = [dict(i=1, j=2, log_ratio=np.log(2.), count=15, mad=0.)]
        x, n = graph.solve(4, rows, "graph")
        self.assertEqual(n, 2)
        np.testing.assert_allclose(x, [0., 0., np.log(2.), 0.], atol=1e-10)
        w = block(1000)
        for a in w.values():
            a["T_wc"][:, :3, 3] = 0.
        x, n = graph.solve(3, graph.links([w[k] for k in graph.ORDERS["A"]]), "graph")
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(x, np.zeros(3))

    def test_incorrect_physical_mapping_rejected(self):
        windows = [block(b)[k] for b in graph.BASES for k in graph.ORDERS["mid"]]
        windows[9]["frame_idxs"][0] = 42
        with self.assertRaisesRegex(ValueError, "physical"):
            graph.fuse(windows, "graph")

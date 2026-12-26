"""Synthetic checks only. No VGGT, CUDA, or Boreas files are required."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from scripts import w14_inference as inf
from scripts import w14_probe as probe
from scripts import w14_report as report
from scripts import w14_server as server
from scripts.w12_policy import NEW_SEQS, NEW_BATCHES, BASES, SIDES
from scripts.w9_action_manifest import GROUPS, atomic_json


def poses(ids):
    p = np.tile(np.eye(4), (len(ids), 1, 1))
    p[:, 0, 3] = np.asarray(ids) / 20.
    return p


def fake_window(ids, baseline):
    data = dict(T_wc=poses(ids))
    if baseline:
        data.update(tokens=np.arange(64).reshape(8, 8), depth_conf=np.ones(8),
                    world_conf=np.ones(8))
    return data


def mock_fold():
    rng = np.random.RandomState(14)
    features, labels = {}, {}
    for seq in NEW_SEQS:
        for batch in NEW_BATCHES:
            for g, base in zip(GROUPS, BASES[batch]):
                key = (seq, g, 20, base)
                features[key] = {s: dict(external=rng.rand(4), token=rng.rand(12)) for s in SIDES}
                labels[key] = {a: dict(rpe=rng.rand()) for a in inf.PAID}
                labels[key]["A"] = dict(rpe=rng.rand(), risk_H=rng.rand(), risk_T=rng.rand())
    return features, labels


class TestW14(unittest.TestCase):
    def test_physical_frame_order(self):
        key = ("test", 0, 20, 100)
        ids = inf.window_ids(100)
        for s, mid in zip(SIDES, (120, 300)):
            for a, b in (("O-", "R-"), ("D-", "DR-")):
                self.assertEqual(ids[b+s], [mid] + [i for i in ids[a+s] if i != mid])
        windows = {n: dict(frame_idxs=f, **fake_window(f, n in inf.ORIGINAL)) for n, f in ids.items()}
        a, _ = inf.describe(key, {n: windows[n] for n in inf.ORIGINAL})
        for edges in inf.assemble(key, a, windows).values():
            np.testing.assert_allclose(edges[:, 0, 3], np.ones(11))
        with self.assertRaisesRegex(ValueError, "Candidate"):
            inf.describe(key, windows)

    def test_camera_hook_and_cleanup(self):
        runner = MagicMock()
        register = runner.model.camera_head.register_forward_pre_hook
        tensor = MagicMock(ndim=4, shape=(1, 8, 5, 6))
        tensor.__getitem__.return_value.detach().float().cpu().numpy.return_value = np.ones((8, 6))

        def run(paths):
            register.call_args[0][0](None, ([None, tensor],))
            return dict(T_cw=poses(range(8))[:, :3], depth_conf=np.ones((8, 2, 2)),
                        world_conf=np.ones((8, 2, 2)))

        runner.predict.side_effect = run
        data = inf.capture(runner, [], True)
        self.assertTrue(inf.valid(data, True))
        tensor.__getitem__.assert_called_once_with((0, slice(None), 0, slice(None)))
        register.return_value.remove.assert_called_once()
        runner.predict.side_effect = RuntimeError("fake error")
        with self.assertRaises(RuntimeError):
            inf.capture(runner, [], True)
        self.assertEqual(register.return_value.remove.call_count, 2)

    def test_cache_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.npz"
            predict = MagicMock(return_value=fake_window(range(8), True))
            for sig, hit in (("a", False), ("a", True), ("b", False)):
                self.assertEqual(inf.cached_call(path, sig, True, predict)[1], hit)
            path.write_bytes(b"interrupted")
            self.assertFalse(inf.cached_call(path, "b", True, predict)[1])
            self.assertEqual(predict.call_count, 3)

    def test_heldout_labels_never_affect_own_predictions(self):
        features, labels = mock_fold()
        decisions, scores = probe.cross_fit(features, labels)
        test = [k for k in labels if k[0] == NEW_SEQS[0]]
        for k in test:
            labels[k]["A"].update(rpe=200, risk_H=500, risk_T=0)
            labels[k]["DR-T"]["rpe"] = 300
        changed, rows = probe.cross_fit(features, labels)
        self.assertEqual([r for r in scores if r["seq"] == NEW_SEQS[0]],
                         [r for r in rows if r["seq"] == NEW_SEQS[0]])
        for policy in decisions:
            for k in test:
                self.assertEqual(decisions[policy][k], changed[policy][k])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            probe.predict(features, {k: labels[k] for k in test}, test)

    def test_matching_budgets_and_actions(self):
        features, labels = mock_fold()
        decisions, _ = probe.cross_fit(features, labels)
        for (name, k), table in decisions.items():
            for seq in NEW_SEQS:
                for b in NEW_BATCHES:
                    chosen = [a for i, a in table.items() if i[0] == seq and i[3] in BASES[b] and a != "A"]
                    if name == "joint_skip":
                        self.assertLessEqual(len(chosen), k)
                    else:
                        self.assertEqual(len(chosen), k)
                    if name in ("risk_D", "gain_D"):
                        self.assertTrue(all(a.startswith("D-") for a in chosen))
        self.assertEqual(decisions["risk_order", 5], decisions[probe.PRIMARY, 5])

    def test_truth_upper_bound_and_abstention(self):
        labels = {i: {"A": {"rpe": 1}, "x": {"rpe": i + .5}} for i in range(5)}
        self.assertEqual(report.oracle(range(5), labels, ["x"], 3), {0: "x", 1: "x", 2: "x"})
        self.assertEqual(report.oracle(range(5), labels, ["x"], 3, True), {0: "x"})

    def test_truth_risk_is_distinct_from_gain(self):
        labels = {i: {"A": dict(rpe=1., risk_H=0, risk_T=i+1), "D-T": dict(rpe=i),
                      "D-H": dict(rpe=1.)} for i in range(5)}
        self.assertEqual(report.true_risk_d(range(5), labels, 1), {4: "D-T"})
        self.assertEqual(report.oracle(range(5), labels, inf.PAID[:2], 1), {0: "D-T"})
        self.assertAlmostEqual(report.random_mean(labels, inf.PAID[:2], 3), 1.3)

    def test_synthetic_pipeline(self):
        times = {seq: list(range(13921)) for seq in NEW_SEQS}
        sources, images, actions = server.timeline.build_plan(times)

        def fake_capture(runner, paths, baseline):
            return fake_window([int(Path(p).stem) for p in paths], baseline)

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            root = Path(folder)
            atomic_json(root / "actions.json", actions)
            for rel in images:
                (root / rel).parent.mkdir(exist_ok=True, parents=True)
                (root / rel).touch()
            with patch.object(server.timeline, "preflight", return_value=(sources, images, times)):
                plan, groups = server.make_inputs(root, root)
            with patch.object(inf, "capture", side_effect=fake_capture):
                results, stats = inf.infer(plan, root, root / "cache", None, "mock", root)
            self.assertEqual(len(stats), 270)
            baseline, features = server.extract(results, root)
            with patch.object(server, "load_camera_poses", return_value=(None, poses(range(13921)))):
                labels = server.evaluate_actions(root, groups, results, baseline, root)
            decisions, scores = probe.cross_fit(features, labels)
            self.assertEqual(len(scores), 180)
            meta = dict(commit="synthetic", gpu="fake", torch="none", peak_mib=0, reused=0, wall_sec=0)
            report.report(root, groups, labels, decisions, meta)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["counts"]["A"], 12)
            self.assertIn(probe.PRIMARY, (root / "W14_RESULT.md").read_text(encoding="utf-8"))

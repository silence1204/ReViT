"""W13 synthetic checks only. No VGGT model or Boreas data required."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import w13_motion as motion
from scripts import w13_server as server
from scripts import w12_policy as w12
from scripts import w9_local_actions as w9


def straight():
    edges = np.tile(np.eye(4), (11, 1, 1))
    edges[:, 0, 3] = 1.
    return edges


class TestMotion(unittest.TestCase):
    def test_time_and_rotated_velocity(self):
        a = straight()
        times = np.arange(12, dtype=np.int64)**2
        a[:, 0, 3] = np.diff(times)
        a[0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        a[1:, 1, 3] = -a[1:, 0, 3]
        a[1:, 0, 3] = 0.
        ctx = motion.context(a, times, "H")
        self.assertLess(ctx["risk"], 1e-20)
        np.testing.assert_allclose(motion.smooth(a, ctx), a, atol=1e-12)
        times[2] = times[1]
        with self.assertRaises(ValueError):
            motion.context(a, times, "T")

    def test_both_sides_and_rejection(self):
        for side, idx in (("H", 0), ("T", 10)):
            a, c = straight(), straight()
            a[idx, 0, 3] += 1.
            c[idx, :3, :3] = np.diag([-1., -1., 1.])
            ctx = motion.context(a, range(12), side)
            variants, weight = motion.fuse(a, c, ctx)
            self.assertAlmostEqual(weight, .5)
            self.assertEqual(variants["adaptive"][idx, 0, 3], 1.5)
            np.testing.assert_array_equal(variants["adaptive"][:, :3, :3], a[:, :3, :3])
            wrong = a.copy()
            wrong[idx, 0, 3] += 1.
            self.assertEqual(motion.fuse(a, wrong, ctx)[1], 0.)
            self.assertEqual(motion.fuse(a, a, ctx)[1], 0.)
            self.assertLess(motion.smooth(a, ctx)[idx, 0, 3], 2.)
            scaled = a.copy()
            scaled[:, :3, 3] *= 7
            self.assertAlmostEqual(ctx["risk"], motion.context(scaled, range(12), side)["risk"])

    def test_budget_and_ties(self):
        batch = {i: straight() for i in reversed(range(5))}
        times = {k: range(12) for k in batch}
        self.assertEqual(motion.allocate(batch, times)[0], {0: "H", 1: "H", 2: "H"})
        batch[4][10, 0, 3] += 2.
        self.assertEqual(motion.allocate(batch, times)[0], {4: "T", 0: "H", 1: "H"})
        with self.assertRaises(ValueError):
            motion.allocate(batch, {})

    def test_regret_decomposition_and_veto(self):
        groups = {"test": [dict(key=i) for i in range(5)]}
        selected = {i: {"p": "T" if i < 3 else "A"} for i in range(5)}
        losses = {i: dict(A=10., H=10.-i, T=11.) for i in range(5)}
        r = server.decomposition(losses, selected, groups, "p")
        self.assertAlmostEqual(r["raw"], 10.6)
        self.assertAlmostEqual(r["oracle_keep"], 10.)
        self.assertAlmostEqual(r["best_side"], 9.4)
        self.assertAlmostEqual(r["oracle"], 8.2)
        self.assertAlmostEqual(r["side_gap"] + r["selection_gap"], r["raw"] - r["oracle"])

    def test_synthetic_archive_to_markdown(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest, choices, actions = [], [], []
            pred = root / "cache/predictions/predictions"
            for seq in w12.NEW_SEQS:
                for b in w12.NEW_BATCHES:
                    for i, (group, base) in enumerate(zip(w12.GROUPS, w12.BASES[b])):
                        k = (seq, group, 20, base)
                        ident = server.identity(k, b)
                        for offset in (0, 2, 4):
                            idx = [base + 20*(offset+j) for j in range(8)]
                            manifest.append(dict(seq=seq, group=group, stride=20, base_idx=base,
                                                 offset=offset, frame_idxs=idx, timestamps=idx, ready=True))
                        side = "T" if i % 2 == 0 else "A"
                        choices.append(dict(**ident, fixed_T=side, gain_rank=side))
                        for s in w9.ACTIONS:
                            w9.save_prediction(pred / w9.clip_name(k) / (s + ".npz"), k, s, straight(),
                                               None, "ok", int(s in motion.SIDES), 0., None)
                            actions.append(dict(**ident, action=s, status="ok", rpe_trans=0., ate=0.,
                                                rpe_rot=0.))
            for seq in w12.NEW_SEQS:
                path = root / seq / "applanix/camera_poses.csv"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"mock")
            gt = np.tile(np.eye(4), (13921, 1, 1))
            gt[:, 0, 3] = np.arange(len(gt)) / 20.
            w12.write_table(root / "choices.csv", choices)
            w12.write_table(root / "actions.csv", actions)
            with zipfile.ZipFile(root / "input.zip", "w") as z:
                z.write(root / "choices.csv", "future/choices.csv")
                z.write(root / "actions.csv", "future/evaluation/actions.csv")
                meta = dict(commit=server.SOURCE, protocol="W12-R1", finished_utc="mock",
                            choices_sha256=server.sha((root / "choices.csv").read_bytes()), history_only=False)
                z.writestr("run.json", json.dumps(meta))
                z.writestr("future/manifest.json", json.dumps(manifest))
                z.writestr("future/gpu.json", json.dumps(dict(
                    gt_sha256={s: server.sha(b"mock") for s in w12.NEW_SEQS})))
                methods = ["A", "fixed_T", "gain_rank", "matched_scale", "oracle_gain"]
                z.writestr("future/summary.json", json.dumps(dict(overall=[
                    dict(policy=m, mean_m=0.) for m in methods])))
            argv = ["test", "--cache", str(root / "cache"), "--archive", str(root / "input.zip"),
                    "--boreas-root", d, "--out-dir", str(root / "result")]
            with patch.object(sys, "argv", argv), patch.object(server, "load_camera_poses",
                    return_value=(np.arange(len(gt)), gt)), contextlib.redirect_stdout(io.StringIO()):
                server.main()
            target, = (root / "result").glob("*/W13_RESULT.md")
            self.assertIn("motion_adaptive", target.read_text(encoding="utf-8"))
            totals = json.loads((target.parent / "summary.json").read_text())["metrics"]
            self.assertEqual(totals["motion_adaptive"]["calls"], 18)
            self.assertEqual(totals["motion_smooth"]["calls"], 0)
            self.assertAlmostEqual(totals["motion_adaptive"]["mean"], 0.)


if __name__ == "__main__":
    unittest.main()

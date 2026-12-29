"""Synthetic archives for W29. No actual GPU, model, historical images or pose data."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts import w26_server as source
from scripts import w28_server as last
from scripts import w29_keyframes as k
from scripts import w29_server as server
from scripts import w29_report as report


def positions(ids):
    x = ids / 5.
    return x - np.clip(x - 88., 0., 60.)


def capture(runner, paths, mode):
    ids = np.array([int(Path(f).stem) for f in paths])
    T = np.tile(np.eye(4), (8, 1, 1))
    T[:, 0, 3] = positions(ids) + .0001 * ids
    return dict(T_wc=T, K=np.tile([[300., 0., 32.], [0., 300., 32.], [0., 0., 1.]], (8, 1, 1)),
                depth=np.full((8, 8, 8), 20.), conf=np.ones((8, 8, 8)))


class TestServer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        sink = redirect_stdout(StringIO())
        sink.__enter__()
        self.addCleanup(sink.__exit__, None, None, None)
        folder = root / "W28" / "run"
        folder.mkdir(parents=True)
        self.args = SimpleNamespace(source_dir=folder, boreas_root=root, out_dir=root / "W29",
                                    stage="preflight", plan_dir=None, gpu=0)
        path = root / "day/applanix/camera_poses.csv"
        path.parent.mkdir(parents=True)
        path.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n" + "".join(
            f"{i},{v},0,0,0,0,0,0,0,0\n" for i, v in enumerate(positions(np.arange(2400)))))
        model = dict(weights="w", vggt_source="v", gt={"day": source.file_sha256(path)})
        gpu = dict(torch="torch", gpu="mock", cuda="mock")
        clips = []
        (root / "day/camera").mkdir()
        for name, kind, start in (("c00", "stop", 0), ("c01", "slow", 1200)):
            paths = []
            for i in range(60):
                j = start + 20*i
                rel = f"day/camera/{j}.png"
                noise = np.random.RandomState(440 if 440 <= j <= 740 else j)
                Image.fromarray(noise.randint(0, 256, (48, 80), dtype=np.uint8)).save(root / rel)
                paths.append(rel)
            clips.append(dict(seq="day", clip=name, kind=kind, start=start, paths=paths, left=10, right=16))
        plan = dict(clips=clips)
        source.atomic_json(folder / "manifest.json", plan)
        images = source.prepare(plan, root, folder, False)
        meta = dict(protocol="W28", stage="validate", commit=server.W28, count=2, **model, **gpu)
        version = meta["cache_version"] = source.cache_version(meta)
        with patch.object(source.d, "capture", side_effect=capture):
            source.infer(images, root, None, folder.parent / "cache" / version, version, folder, bidirectional=False)
        meta["frozen"] = last.freeze(folder, {"new": last.read_new(folder, images)})
        meta["manifest_sha256"] = meta["frozen"]["manifest.json"]
        source.atomic_json(folder / "run.json", meta)
        self.meta = meta

        def start(args, run):
            run.update(gpu)
            return object()

        for f in (patch.object(server, "provenance", side_effect=lambda *_: dict(commit="new", **model)),
                  patch.object(server, "start_gpu", side_effect=start),
                  patch.object(server, "finish_gpu"),
                  patch.object(source.d, "capture", side_effect=capture)):
            f.start()
            self.addCleanup(f.stop)

    def prepare(self):
        a = self.args
        a.plan_dir = server.run(a)
        self.assertTrue((a.plan_dir / "W29_READY.md").exists())
        plan = server.read_json(a.plan_dir / "schedule.json")
        self.assertEqual(plan["c00"]["runs"], [[22, 37]])
        self.assertEqual(len(plan["c00"]["ids"]["motion"]), 46)
        self.assertEqual(len(plan["c01"]["ids"]["motion"]), 60)
        server.start_gpu.assert_not_called()
        a.stage = "validate"

    def test_every_arm_uses_same_times_and_frozen_scoring(self):
        self.prepare()
        original = server.old.load_truth

        def truth(root, gt):
            folder = max(self.args.out_dir.glob("*/predictions.npz")).parent
            meta = server.read_json(folder / "run.json")
            for name in ("predictions.npz", "decisions.json", "schedule.json", "timing.csv"):
                self.assertEqual(source.file_sha256(folder / name), meta["frozen"][name])
            return original(root, gt)

        with patch.object(server.old, "load_truth", truth):
            out = server.run(self.args)
            count = source.d.capture.call_count
            self.assertGreater(count, 0)
            repeat = server.run(self.args)
            self.assertEqual(source.d.capture.call_count, count)
        summary = server.read_json(out / "summary.json")
        self.assertEqual(summary, server.read_json(repeat / "summary.json"))
        self.assertLess(summary["max_replay_error"], 1e-9)
        self.assertEqual(summary["stop"]["target"], 1)
        self.assertEqual(summary["slow"]["target"], 0)
        self.assertFalse(summary["candidate"])
        run = server.read_json(out / "run.json")
        self.assertGreaterEqual(run["historical"], 54)
        with np.load(out / "predictions.npz", allow_pickle=False) as z:
            self.assertEqual(len(z.files), 2 * len(k.STREAMS) * len(k.METHODS))
            self.assertTrue(all(z[f].shape == (59, 4, 4) for f in z.files))
            np.testing.assert_array_equal(z["c01_motion_raw"], z["c01_dense_hard"])
        text = (out / "W29_RESULT.md").read_text(encoding="utf-8")
        self.assertIn("等预算", text)
        self.assertIn("证据不足", text)
        cols = 0
        for line in text.splitlines():
            if line.startswith("|"):
                cols = cols or line.count("|")
                self.assertEqual(cols, line.count("|"))
            else:
                cols = 0

    def test_preflight_rejects_changed_image_and_plan(self):
        self.prepare()
        (self.args.plan_dir / "schedule.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "preflight"):
            server.run(self.args)
        (self.args.boreas_root / "day/camera/20.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "image"):
            server.run(self.args)
        server.start_gpu.assert_not_called()

    def test_changed_w28_adjustments_fail_before_gpu(self):
        (self.args.source_dir / "adjusted.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "adjusted"):
            server.run(self.args)
        server.start_gpu.assert_not_called()

    def test_unpinned_source_fails(self):
        self.meta["commit"] = "unknown"
        source.atomic_json(self.args.source_dir / "run.json", self.meta)
        with self.assertRaisesRegex(ValueError, "source"):
            server.run(self.args)

    def test_bad_historical_cache_cannot_be_used(self):
        self.prepare()
        root = self.args.source_dir.parent / "cache" / self.meta["cache_version"]
        rows = server.read_csv(self.args.source_dir / "timing.csv")
        sig = rows[0]["signature"]
        path = root / sig[:2] / (sig + ".npz")
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "cache"):
            server.run(self.args)
        self.assertEqual(path.read_bytes(), b"changed")

    def test_w26_pins_and_classification(self):
        pins = ("w26", self.meta["frozen"]["predictions.npz"], self.meta["manifest_sha256"], 1)
        self.meta.update(commit="w26", protocol="W26", pairs=1)
        self.meta["cache_version"] = source.cache_version(self.meta)
        source.atomic_json(self.args.source_dir / "run.json", self.meta)
        with patch.object(server, "W26", pins):
            self.prepare()
            out = server.run(self.args)
        self.assertFalse(server.read_json(out / "summary.json")["candidate"])
        self.assertIn("回顾性", (out / "W29_RESULT.md").read_text(encoding="utf-8"))


class TestScoring(unittest.TestCase):
    def test_separate_drift_from_scale_jump(self):
        gold = np.zeros((59, 3))
        gold[:22, 0] = 3.
        gold[37:, 0] = 2.
        pred = gold.copy()
        pred[22:37, 0] = .1
        pred[37:, 0] *= 1.5
        r = report.restart(pred, gold, 10, 16)
        self.assertAlmostEqual(r["rest"], 1.5)
        self.assertAlmostEqual(r["jump"], np.log(1.5))
        scaled = report.restart(3. * pred, gold, 10, 16)
        self.assertAlmostEqual(r["jump"], scaled["jump"])

    def test_uniform_expected_cost_uses_scores_not_pose_averaging(self):
        rows = {m: dict(rpe=x) for m, x in zip(k.GRID, (1., 4., 7.))}
        self.assertEqual(report.value(rows, "grid", "rpe"), 4.)

    def test_single_date_or_no_useful_controls_insufficient(self):
        metrics = dict(delta=-.1, drop=-.09, relative=-.1, wins=8)
        def trial(n, distinct):
            stop = dict(n=n, target=n, valid=n, distinct=distinct, thinned=n,
                        tests={name: dict(**metrics, jump=metrics, moving=metrics, active=metrics) for name in report.PAIRS})
            return report.checks(stop, None)
        self.assertFalse(trial(1, 1)["coverage"])
        self.assertFalse(trial(10, 0)["coverage"])
        self.assertTrue(trial(10, 8)["coverage"])

    def test_thinning_and_slow_risks_are_required(self):
        d = dict(delta=-.1, drop=-.09, relative=-.1, wins=6, worst=.01)
        tests = {key: dict(**d, jump=d, moving=d, active=d.copy(), distinct=d) for key in report.PAIRS}
        stop = dict(n=6, target=6, valid=6, thinned=6, distinct=6, tests=tests)
        slow = dict(n=6, target=1, tests=tests)
        self.assertTrue(all(report.checks(stop, slow).values()))
        self.assertFalse(all(report.checks(dict(stop, thinned=0), slow).values()))
        tests["vs_full"]["active"]["worst"] = .101
        self.assertFalse(report.checks(stop, slow)["slow"])
        self.assertFalse(all(report.checks(None, slow).values()))
        self.assertFalse(all(report.checks(stop, None).values()))

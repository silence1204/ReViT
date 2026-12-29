"""End-to-end W26 tests with synthetic pose CSVs and a mock VGGT readout."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import w26_transfer as t
from scripts import w26_server as server
from scripts import w26_report as report


def position(ids, stop=True):
    x = ids / 5.
    return x - np.clip(x - 112., 0., 50.) if stop else x


def capture(runner, paths, mode):
    ids = np.array([int(Path(p).stem) for p in paths])
    T = np.tile(np.eye(4), (8, 1, 1))
    T[:, 0, 3] = position(ids) + .0001 * ids
    return dict(T_wc=T, K=np.tile([[300., 0., 32.], [0., 300., 32.], [0., 0., 1.]], (8, 1, 1)),
                depth=np.full((8, 8, 8), 20.), conf=np.ones((8, 8, 8)))


def data(root, seq, stop=True):
    path = root / seq / "applanix/camera_poses.csv"
    path.parent.mkdir(parents=True)
    x = position(np.arange(4800), stop)
    path.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n" + "".join(
        f"{i},{v},0,0,0,0,0,0,0,0\n" for i, v in enumerate(x)), encoding="utf-8")
    return server.file_sha256(path)


class TestServer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        output = redirect_stdout(StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        h23, h25 = root / "w23", root / "w25"
        h23.mkdir()
        h25.mkdir()
        server.atomic_json(h23 / "manifest.json", dict(clips=[
            dict(seq="old", kind="stop", start=0, left=10, right=16)]))
        server.atomic_json(h25 / "measurements.json", [
            dict(clip=str(i), mode="s3", forward=t.FIXED) for i in range(10)])
        (h25 / "predictions.npz").write_bytes(b"mock")
        model = dict(weights="w", vggt_source="v")
        prior = dict(protocol="W25", stage="validate", commit=server.SOURCE, gt={"old": data(root, "old")},
                     frozen ={f: server.file_sha256(h25 / f) for f in ("predictions.npz", "measurements.json")},
                     w23_files={"manifest.json": server.file_sha256(h23 / "manifest.json")}, **model)
        server.atomic_json(h25 / "run.json", prior)
        self.args = SimpleNamespace(boreas_root=root, w23_dir=h23, w25_dir=h25, stage="preflight",
                                    fetch=False, plan_dir=None, gpu=0, out_dir=root / "out")
        self.model = dict(commit="new", gt={s: data(root, s) for s in ("one", "two")}, **model)
        def fake_gpu(args, meta):
            meta.update(torch="mock", gpu="simulated", cuda="none")
            return object()

        for p in (patch.object(server, "EXCLUDED", {s: (1200, 2380) for s in self.model["gt"]}),
                  patch.object(server, "DIGEST", prior["frozen"]["predictions.npz"]),
                  patch.object(server, "MANIFEST", prior["w23_files"]["manifest.json"]),
                  patch.object(server, "provenance", return_value=self.model),
                  patch.object(server, "start_gpu", side_effect=fake_gpu),
                  patch.object(server, "finish_gpu"), patch.object(server.d, "capture", side_effect=capture)):
            p.start()
            self.addCleanup(p.stop)

    def prepare(self):
        self.args.plan_dir = server.run(self.args)
        self.assertTrue((self.args.plan_dir / "W26_READY.md").is_file())
        plan = server.read_json(self.args.plan_dir / "manifest.json")
        self.assertEqual(len(plan["clips"]), 4)
        for clip in plan["clips"]:
            for rel in clip["paths"]:
                (self.root / rel).parent.mkdir(exist_ok=True)
                (self.root / rel).write_bytes(b"image")
        self.args.stage = "validate"
        server.start_gpu.assert_not_called()

    def test_predictions_freeze_first_and_replay(self):
        self.prepare()
        original = server.old.load_truth

        def truth(root, digests):
            path, = self.args.out_dir.glob("*/predictions.npz")
            meta = server.read_json(path.parent / "run.json")
            for name in ("manifest.json", "images.json", "predictions.npz", "measurements.json", "links.json", "timing.csv"):
                self.assertEqual(server.file_sha256(path.parent / name), meta["frozen"][name])
            return original(root, digests)

        with patch.object(server.old, "load_truth", truth):
            out = server.run(self.args)
        self.assertEqual(server.d.capture.call_count, 112)
        summary = server.read_json(out / "summary.json")
        self.assertFalse(summary["candidate"])
        self.assertEqual(summary["counts"]["stop"]["valid"], 2)
        self.assertEqual(summary["counts"]["slow"]["trigger"], 0)
        self.assertEqual(len(server.read_json(out / "exchange.json")), 4)
        with np.load(out / "predictions.npz", allow_pickle=False) as z:
            np.testing.assert_equal(z["c01_forward_edges"], z["c01_hard_edges"])
            self.assertAlmostEqual(z["c00_fixed_x"][-1] - z["c00_hard_x"][-1], t.FIXED)
        body = (out / "W26_RESULT.md").read_text(encoding="utf-8")
        self.assertIn("未触发", body)
        cols = 0
        for line in body.splitlines():
            if line.startswith("|"):
                cols = cols or line.count("|")
                self.assertEqual(cols, line.count("|"))
            else:
                cols = 0
        replay = server.run(self.args)
        self.assertEqual(server.d.capture.call_count, 112)
        self.assertEqual(server.read_json(replay / "run.json")["reused"], 112)
        self.assertEqual(server.read_json(replay / "summary.json"), summary)

    def test_tampered_manifest_stops_before_inference(self):
        self.prepare()
        (self.args.plan_dir / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "preflight"):
            server.run(self.args)
        server.start_gpu.assert_not_called()

    def test_missing_pair_has_receipt_only(self):
        for s in self.model["gt"]:
            path = self.root / s / "applanix/camera_poses.csv"
            path.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n" + "".join(
                f"{i},{i},0,0,0,0,0,0,0,0\n" for i in range(4000)))
        out = server.run(self.args)
        self.assertEqual(server.read_json(out / "run.json")["pairs"], 0)
        self.assertFalse((out / "predictions.npz").exists())
        server.start_gpu.assert_not_called()

    def test_rejects_wrong_archives_and_calibration(self):
        path = self.args.w25_dir / "measurements.json"
        rows = json.loads(path.read_text())
        for r in rows:
            r["forward"] = .5
        server.atomic_json(path, rows)
        with self.assertRaisesRegex(ValueError, "measurements"):
            server.run(self.args)
        run = self.args.w25_dir / "run.json"
        meta = server.read_json(run)
        meta["frozen"]["measurements.json"] = server.file_sha256(path)
        server.atomic_json(run, meta)
        with self.assertRaisesRegex(ValueError, "calibration"):
            server.run(self.args)

    def test_no_overlap_with_development_dates(self):
        with patch.object(server, "EXCLUDED", {"old": (1200, 2380)}):
            with self.assertRaisesRegex(ValueError, "date"):
                server.run(self.args)


class TestDecision(unittest.TestCase):
    def test_tie_with_fixed_calibration_or_no_slow_trigger_cannot_pass(self):
        dates = list("abcdefghij")
        groups = [dates[i:i + 2] for i in range(0, 10, 2)]
        rows = []
        for s in dates:
            for kind in t.KINDS:
                for name in t.METHODS:
                    x = .6 if kind == "stop" and name == "forward" else 1.
                    rows.append(dict(seq=s, kind=kind, method=name, rpe=x, ate=x, wide=x, length_rpe=x,
                                     edge_p90=x, sides=-x, gap=x, trigger=1, valid=1, depth_ok=1, covers=1, fresh=True))
        match = dict(n=10, delta=-.2, drop=-.1, wins=8)
        self.assertTrue(report.summarize(rows, dates, groups, match)["candidate"])
        for r in rows:
            if r["kind"] == "slow":
                r.update(trigger=0, valid=0, depth_ok=0)
            if r["kind"] == "stop" and r["method"] == "fixed":
                r["rpe"] = .6
        result = report.summarize(rows, dates, groups, match)
        self.assertFalse(result["checks"]["fixed"])
        self.assertFalse(result["checks"]["slow"])
        self.assertFalse(result["candidate"])
        self.assertIsNone(result["tests"]["slow"]["hard"]["active"])

    def test_slow_subset_exposes_harm_hidden_in_overall_mean(self):
        dates = list("abcdefghij")
        rows = []
        for s in dates:
            for kind in t.KINDS:
                for m in t.METHODS:
                    active = kind == "stop" or s in "abc"
                    x = 1.05 if active and kind == "slow" and m == "forward" else 1.
                    rows.append(dict(seq=s, kind=kind, method=m, rpe=x, ate=x, wide=x, length_rpe=x,
                                     edge_p90=x, sides=-x, gap=x, trigger=active, valid=active,
                                     depth_ok=active, covers=active, fresh=True))
        result = report.summarize(rows, dates, [dates], None)
        contrast = result["tests"]["slow"]["hard"]
        self.assertAlmostEqual(contrast["relative"], .015)
        self.assertAlmostEqual(contrast["active"]["relative"], .05)
        self.assertFalse(result["checks"]["slow"])

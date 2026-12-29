"""W28 synthetic archive, CPU/GPU handoff and report checks. No actual model or data."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import w27_server as prev
from scripts import w28_report as report
from scripts import w28_server as server
from scripts import w28_projection as proj


def x_position(ids):
    d = ids / 5.
    return d - np.clip(d - 88., 0., 60.) - np.clip(d - 568., 0., 60.)


def capture(runner, paths, mode):
    ids = np.array([int(Path(f).stem) for f in paths])
    T = np.tile(np.eye(4), (8, 1, 1))
    T[:, 0, 3] = x_position(ids) + .0001 * ids
    return dict(T_wc=T, K=np.tile([[300., 0., 32.], [0., 300., 32.], [0., 0., 1.]], (8, 1, 1)),
                depth=np.full((8, 8, 8), 20.), conf=np.ones((8, 8, 8)))


class TestRun(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        stream = redirect_stdout(StringIO())
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)
        h23, h26, h27 = [root / k for k in ("W23", "W26", "W27")]
        for path in (h23, h26, h27):
            path.mkdir()
        self.args = SimpleNamespace(w23_dir=h23, w26_dir=h26, w27_dir=h27, boreas_root=root,
                                    stage="preflight", plan_dir=None, out_dir=root / "out", gpu=0, fetch=False)
        csv = root / "day/applanix/camera_poses.csv"
        csv.parent.mkdir(parents=True)
        csv.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n" + "".join(
            f"{i},{v},0,0,0,0,0,0,0,0\n" for i, v in enumerate(x_position(np.arange(5200)))))
        server.atomic_json(h23 / "manifest.json", dict(clips=[]))
        gt = {"day": server.file_sha256(csv)}
        model = dict(weights="w", vggt_source="v", gt=gt)
        clips, images = [], {}
        for key, kind, start in (("c00", "stop", 0), ("c01", "slow", 1200)):
            paths = [f"day/camera/{j}.png" for j in server.p.nodes(start)]
            clips.append(dict(seq="day", clip=key, kind=kind, start=start, paths=paths,
                              left=10, right=16, fresh=False))
            images[key] = [dict(path=f, sha256="x") for f in paths]
        server.atomic_json(h26 / "manifest.json", dict(clips=clips))
        with patch.object(server.gpu.d, "capture", side_effect=capture):
            server.gpu.infer(images, root, None, root / "cache", "mock", h26)
        frozen = {k: server.file_sha256(h26 / k) for k in
                  ("manifest.json", "measurements.json", "links.json", "predictions.npz")}
        meta = dict(protocol="W26", stage="validate", commit="old", pairs=1, frozen=frozen,
                    source=prev.PINS["W25"][0], source_digest=prev.PINS["W25"][1],
                    manifest_sha256=frozen["manifest.json"], **model)
        server.atomic_json(h26 / "run.json", meta)
        pins = dict(prev.PINS, W26=("old", frozen["predictions.npz"], frozen["manifest.json"], 1))
        change = patch.object(prev, "PINS", pins)
        change.start()
        self.addCleanup(change.stop)
        _, records, prior = prev.inputs(h26, h26, "W26")
        freeze = prev.freeze(h27, records)
        server.atomic_json(h27 / "run.json", dict(protocol="W27", commit="prev", W25=dict(gt={}),
                                                 W26=prior, frozen=freeze))

        def start(args, run):
            run.update(torch="torch", gpu="mock", cuda="mock")
            return object()

        for f in (patch.object(server, "SCHEDULE", {"day": [(5040, 5199)]}),
                  patch.object(server, "W23", server.file_sha256(h23 / "manifest.json")),
                  patch.object(server, "W27", ("prev", freeze["predictions.npz"])),
                  patch.object(server, "provenance", return_value=dict(commit="new", **model)),
                  patch.object(server.gpu, "start_gpu", side_effect=start),
                  patch.object(server.gpu, "finish_gpu"),
                  patch.object(server.gpu.d, "capture", side_effect=capture)):
            f.start()
            self.addCleanup(f.stop)

    def prepare(self):
        a = self.args
        a.plan_dir = server.run(a)
        self.assertTrue((a.plan_dir / "W28_READY.md").exists())
        server.gpu.start_gpu.assert_not_called()
        a.stage = "validate"
        clips = server.read_json(a.plan_dir / "manifest.json")["clips"]
        self.assertEqual(len(clips), 2)
        for c in clips:
            self.assertGreaterEqual(c["start"], 2400)
            for rel in c["paths"]:
                path = a.boreas_root / rel
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"data")

    def test_predictions_before_scoring_and_cache_reuse(self):
        self.prepare()
        original = server.old.load_truth

        def load(root, gt):
            npz = max(self.args.out_dir.glob("*/adjusted.npz"))
            meta = server.read_json(npz.parent / "run.json")
            for name in ("adjusted.npz", "predictions.npz", "decisions.json", "manifest.json"):
                self.assertEqual(server.file_sha256(npz.parent / name), meta["frozen"][name])
            return original(root, gt)

        with patch.object(report, "check_history") as audit, patch.object(server.old, "load_truth", load):
            out = server.run(self.args)
            audit.assert_called_once()
            n = server.gpu.d.capture.call_count
            self.assertEqual(n, 55)
            ledger = server.read_csv(out / "timing.csv")
            self.assertEqual(sum(r["role"] == "forward" for r in ledger), 1)
            self.assertNotIn("reverse", {r["role"] for r in ledger})
            repeat = server.run(self.args)
            self.assertEqual(n, server.gpu.d.capture.call_count)
            self.assertEqual(server.read_json(repeat / "run.json")["reused"], n)
            self.assertEqual(server.read_json(repeat / "summary.json"), server.read_json(out / "summary.json"))
        scores = server.read_json(out / "summary.json")
        self.assertFalse(scores["candidate"])
        self.assertEqual(scores["new"]["stop"]["n"], 1)
        self.assertEqual(scores["new"]["slow"]["active"], 0)
        self.assertEqual(len(server.read_csv(out / "tracks.csv")), 4 * len(proj.METHODS))
        text = (out / "W28_RESULT.md").read_text(encoding="utf-8")
        self.assertIn("历史回放", text)
        self.assertIn("新片段", text)
        cols = 0
        for line in text.splitlines():
            if line.startswith("|"):
                cols = cols or line.count("|")
                self.assertEqual(cols, line.count("|"))
            else:
                cols = 0

    def test_tampered_plan_stops_before_gpu(self):
        self.prepare()
        (self.args.plan_dir / "manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "preflight"):
            server.run(self.args)
        server.gpu.start_gpu.assert_not_called()

    def test_tampered_history_stops_before_gpu(self):
        (self.args.w27_dir / "predictions.npz").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "W27"):
            server.run(self.args)
        server.gpu.start_gpu.assert_not_called()

    def test_empty_preflight_has_receipt(self):
        with patch.object(server, "SCHEDULE", {"day": [(0, 5199)]}):
            out = server.run(self.args)
        self.assertEqual(server.read_json(out / "run.json")["count"], 0)
        self.assertTrue((out / "W28_READY.md").exists())
        server.gpu.start_gpu.assert_not_called()


class TestRisk(unittest.TestCase):
    @staticmethod
    def synthetic():
        rows = []
        for i in range(10):
            for m in proj.METHODS:
                r = dict(seq=str(i), method=m, active=int(i < 6), overlap=int(i < 3),
                         changed=int(i < 3), fresh=False, covered=0)
                rows.append(dict(**r, **{f: 1. for f in report.FIELDS}))
        return rows

    def test_zero_active_is_insufficient(self):
        rows = self.synthetic()
        for r in rows:
            r.update(active=0, overlap=0, changed=0)
        summary = report.summarize(rows)
        self.assertIsNone(summary["risk"]["active"])
        self.assertFalse(report.protected(summary))

    def test_worst_day_vs_either_baseline_is_preserved(self):
        rows = self.synthetic()
        for r in rows:
            if r["seq"] == "1" and r["method"] == "full":
                r["rpe"] = .89
        summary = report.summarize(rows)
        self.assertAlmostEqual(summary["risk"]["all"]["projected"]["worst"], .11)
        self.assertEqual(summary["risk"]["active"]["projected"]["failures"], 1)
        self.assertFalse(report.protected(summary))

    def test_overlap_subset_cannot_be_diluted_by_inactive_days(self):
        rows = self.synthetic()
        self.assertTrue(report.protected(report.summarize(rows)))
        for r in rows:
            if r["overlap"] and r["method"] == "projected":
                r["rpe"] = 1.03
        summary = report.summarize(rows)
        self.assertLess(summary["tests"]["hard"]["relative"], .02)
        self.assertFalse(report.protected(summary))

    def test_insufficient_new_stops_do_not_borrow_old_evidence(self):
        summary = report.summarize(self.synthetic())
        self.assertFalse(all(report.checks({"slow": summary}, None).values()))
        self.assertFalse(all(report.checks({}, None).values()))

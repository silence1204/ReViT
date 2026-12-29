"""Run the W25 CPU and mocked GPU stages with synthetic W23 and W24 archives."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import w23_server as w23
from scripts import w24_server as w24
from scripts import w25_server as server
from scripts import w25_report as report


def capture(runner, paths, mode):
    ids = np.array([int(Path(p).stem) for p in paths])
    t = np.tile(np.eye(4), (8, 1, 1))
    t[:, 0, 3] = ids / 5. - np.clip((ids - 5060) / 5., 0., 44.) + .0001 * (ids - 4500)
    return dict(T_wc=t, K=np.tile([[300., 0., 32.], [0., 300., 32.], [0., 0., 1.]], (8, 1, 1)),
                depth=np.full((8, 8, 8), 20.), conf=np.ones((8, 8, 8)))


def archives(root):
    h23, h24 = root / "w23" / "history", root / "w24"
    h23.mkdir(parents=True)
    h24.mkdir()
    seq = "synthetic"
    data = root / seq / "applanix/camera_poses.csv"
    data.parent.mkdir(parents=True)
    x = np.arange(8100) / 5.
    x -= np.clip(x - x[5060], 0., 44.)
    data.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n" + "".join(
        f"{i},{val},0,0,0,0,0,0,0,0\n" for i, val in enumerate(x)), encoding="utf-8")
    model = dict(weights="w", vggt_source="v", gt={seq: w23.file_sha256(data)})
    m = dict(protocol="W23", stage="validate", commit=w24.SOURCE, torch="t", gpu="fake", cuda="c", **model)
    version = m["cache_version"] = w24.cache_version(m)
    with patch.object(w23, "DATES", (seq,)):
        w23.curate(root, h23, m)
    plan = w23.read_json(h23 / "manifest.json")
    for c in plan["clips"]:
        for rel in c["paths"]:
            (root / rel).parent.mkdir(exist_ok=True)
            (root / rel).write_bytes(b"img")
    frames = w23.prepare(plan, root, h23, False)
    cache = h23.parent / "cache"
    with patch.object(w23.d, "capture", capture):
        w23.infer(frames, root, cache / version, None, version, h23)
    m["frozen"] = {f: w23.file_sha256(h23 / f) for f in
                   ("images.json", "manifest.json", "timing.csv", "links.json", "predictions.npz")}
    w23.atomic_json(h23 / "run.json", m)
    pins = dict(PAIRS=1, MANIFEST=m["manifest_sha256"], DIGEST=m["frozen"]["predictions.npz"])
    with patch.multiple(w24, **pins):
        _, images, sigs, _ = w24.history(h23)
        frozen = w24.freeze(h23, h24, cache, version, images, sigs)
    meta = dict(protocol="W24", commit=server.SOURCE, source=w24.SOURCE, cache_version=version,
                source_files=m["frozen"], frozen=frozen, gt=m["gt"])
    w23.atomic_json(h24 / "run.json", meta)
    args = SimpleNamespace(stage="preflight", plan_dir=None, w23_dir=h23, w24_dir=h24, cache_root=cache,
                           boreas_root=root, out_dir=root / "out", gpu=0)
    return args, pins, frozen["predictions.npz"], dict(commit="new", **model)


class TestServer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        output = redirect_stdout(StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        self.args, pins, digest, model = archives(Path(tmp.name))
        for p in (patch.multiple(w24, **pins), patch.object(server, "DIGEST", digest),
                  patch.object(server, "provenance", return_value=model),
                  patch.object(report, "check_history"), patch.object(server, "start_gpu", return_value=object()),
                  patch.object(server, "finish_gpu"), patch.object(w23.d, "capture", side_effect=capture)):
            p.start()
            self.addCleanup(p.stop)

    def prepare(self):
        self.args.plan_dir = server.run(self.args)
        self.assertTrue((self.args.plan_dir / "W25_READY.md").is_file())
        server.start_gpu.assert_not_called()
        self.args.stage = "validate"

    def test_two_bridges_then_reuse_and_moving_identity(self):
        self.prepare()
        real = server.old.load_truth

        def score(root, digests):
            path, = self.args.out_dir.glob("*/predictions.npz")
            meta = w23.read_json(path.parent / "run.json")
            for k in ("predictions.npz", "events.json", "measurements.json", "timing.csv"):
                self.assertEqual(w23.file_sha256(path.parent / k), meta["frozen"][k])
            return real(root, digests)

        with patch.object(server.old, "load_truth", score):
            out = server.run(self.args)
        self.assertEqual(w23.d.capture.call_count, 4)
        report_text = (out / "W25_RESULT.md").read_text(encoding="utf-8")
        self.assertIn("行驶段没有触发", report_text)
        width = 0
        for line in report_text.splitlines():
            if not line.startswith("|"):
                width = 0
            else:
                width = width or line.count("|")
                self.assertEqual(width, line.count("|"))
        self.assertEqual(len(w24.read_csv(out / "tracks.csv")), 44)
        self.assertEqual(len(w24.read_csv(out / "timing.csv")), 4)
        with np.load(out / "predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["c01_s3_bridge_edges"], z["c01_s3_hard_edges"])
        out2 = server.run(self.args)
        self.assertEqual(w23.d.capture.call_count, 4)
        self.assertEqual(w23.read_json(out2 / "run.json")["reused"], 4)
        self.assertEqual(w23.read_json(out / "summary.json"), w23.read_json(out2 / "summary.json"))

    def test_modified_preflight_aborts_before_gpu(self):
        self.prepare()
        (self.args.plan_dir / "events.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "preflight"):
            server.run(self.args)
        server.start_gpu.assert_not_called()

    def test_rejects_modified_previous_prediction(self):
        (self.args.w24_dir / "predictions.npz").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "predictions.npz"):
            server.run(self.args)
        server.start_gpu.assert_not_called()

    def test_rejects_replaced_anchor_before_gpu(self):
        self.prepare()
        events = w23.read_json(self.args.plan_dir / "events.json")
        event = next(e for e in events if e["anchors"])
        sig = event["anchors"][0]["signature"]
        path, = self.args.cache_root.rglob(sig + ".npz")
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "W23 anchor"):
            server.run(self.args)
        server.start_gpu.assert_not_called()

    def test_rejects_changed_image_before_gpu(self):
        self.prepare()
        for path in self.args.boreas_root.glob("synthetic/camera/*.png"):
            path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "image"):
            server.run(self.args)
        server.start_gpu.assert_not_called()


class TestDecision(unittest.TestCase):
    def test_missing_measurements_cannot_pass_by_inheriting_hard(self):
        dates = list("abcdefghij")
        groups = [dates[i:i + 2] for i in range(0, 10, 2)]
        rows = []
        for seq in dates:
            for kind in ("stop", "moving"):
                for mode in ("s3", "both"):
                    for method in report.b.METHODS:
                        v = .6 if kind == "stop" and method == "bridge" else 1.
                        rows.append(dict(seq=seq, kind=kind, mode=mode, method=method, rpe=v, ate=v,
                                         length_rpe=v, edge_p90=v, wide=v, gap=v, sides=-v, trigger=int(kind == "stop"),
                                         valid=int(kind == "stop"), depth_ok=int(kind == "stop")))
        with patch.object(report, "check_history"):
            self.assertTrue(report.summarize(rows, dates, groups)["candidate"])
            for r in rows:
                r["valid"] = 0
                if r["method"] == "shared" and r["kind"] == "stop":
                    r["rpe"] = .6
            summary = report.summarize(rows, dates, groups)
            self.assertFalse(summary["checks"]["coverage"])
            self.assertFalse(summary["checks"]["specific"])
            self.assertFalse(summary["candidate"])

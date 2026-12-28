"""CPU tests of the entire W22 path with only VGGT and its provenance substituted."""
import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import w19_archive as archive
from scripts import w21_server as prior
from scripts import w22_report as report
from scripts import w22_server as server


def fixture(root):
    h20, h21 = root/"w20", root/"w21"
    h20.mkdir()
    h21.mkdir()
    gt, records, arrays, pins = {}, {}, {}, {}
    for batch, pin in archive.PINS.items():
        paths = []
        nodes = archive.NODES[batch]
        for seq in pin[3]:
            p = root/seq/"applanix/camera_poses.csv"
            p.parent.mkdir(parents=True)
            p.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n"+"".join(
                f"{i},{i/20},0,0,0,0,0,0,0,0\n" for i in range(nodes[-1]+1)), encoding="utf-8")
            gt[seq] = server.file_sha256(p)
            (root/seq/"camera").mkdir()
            frames = []
            for node in nodes:
                path = f"{seq}/camera/{node}.png"
                (root/path).write_bytes(b"synthetic")
                paths.append(path)
                frames.append(dict(path=path, sha256=server.file_sha256(root/path)))
            records[seq] = dict(batch=batch, frames=frames)
            for mode in ("s3", "both"):
                for method in ("chain", "full", "near") if mode == "s3" else ("chain", "full"):
                    edges = np.tile(np.eye(4), (59, 1, 1))
                    edges[:, 0, 3] = 1.
                    arrays[f"{seq}_{mode}_{method}_edges"] = edges
        pins[batch] = (*pin[:2], server.sha("\n".join(sorted(paths)).encode()), pin[3])
    model = dict(gt=gt, weights="weights", vggt_source="code")
    server.atomic_json(h20/"manifest.json", dict(records=records))
    manifest = server.file_sha256(h20/"manifest.json")
    (h20/"predictions.npz").write_bytes(b"w20")
    first = server.file_sha256(h20/"predictions.npz")
    server.atomic_json(h20/"run.json", dict(**model, protocol="W20", stage="validate", commit=prior.SOURCE,
        manifest_sha256=manifest, frozen={"manifest.json": manifest, "predictions.npz": first}))
    np.savez(h21/"predictions.npz", **arrays)
    second = server.file_sha256(h21/"predictions.npz")
    server.atomic_json(h21/"run.json", dict(protocol="W21", commit=server.SOURCE, source=prior.SOURCE,
        gt=gt, predictions_sha256=first, frozen={"predictions.npz": second}))
    args = SimpleNamespace(stage="preflight", w20_dir=h20, w21_dir=h21, out_dir=root/"out", boreas_root=root)
    return args, dict(**model, commit="test"), pins, first, second


def fake_capture(runner, paths, mode):
    ids = np.array([int(Path(p).stem) for p in paths])
    poses = np.tile(np.eye(4), (8, 1, 1))
    poses[:, 0, 3] = ids/20.
    return dict(T_wc=poses, K=np.tile([[300.,0.,32.], [0.,300.,32.], [0.,0.,1.]], (8,1,1)),
                depth=np.full((8, 8, 8), 10.), conf=np.ones((8, 8, 8)))


class TestReplay(unittest.TestCase):
    def test_preflight_checks_images_and_pinned_archive(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, model, pins, first, second = fixture(Path(tmp))
            with patch.object(archive, "PINS", pins), patch.object(prior, "DIGEST", first), \
                    patch.object(server, "DIGEST", second), patch.object(server, "provenance", return_value=model):
                out = server.run(args)
                self.assertTrue((out/"manifest.json").is_file())
                self.assertFalse((out/"predictions.npz").exists())
                img = next(Path(tmp).glob("*/camera/*.png"))
                img.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "image"):
                    server.run(args)
                img.write_bytes(b"synthetic")
                (args.w21_dir/"predictions.npz").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "W21"):
                    server.run(args)

    def test_freeze_before_scoring_entire_synthetic_experiment(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, model, pins, first, second = fixture(Path(tmp))
            args.stage = "validate"

            def gpu(cfg, records, root, out, meta):
                meta.update(gpu="fake", wall_sec=1., peak_mib=0.)
                meta["reused"] = server.infer(records, root, cfg.out_dir/"cache", None, "test", out)

            def score(root, gt):
                saved, = args.out_dir.glob("*/run.json")
                meta = json.loads(saved.read_text(encoding="utf-8"))
                for k in ("predictions.npz", "links.json", "timing.csv", "manifest.json"):
                    self.assertEqual(meta["frozen"][k], server.file_sha256(saved.parent/k))
                return real_truth(root, gt)

            real_truth = server.old.load_truth
            with patch.object(archive, "PINS", pins), patch.object(prior, "DIGEST", first), \
                    patch.object(server, "DIGEST", second), patch.object(server, "provenance", return_value=model), \
                    patch.object(server, "gpu", gpu), patch.object(server.d, "capture", fake_capture), \
                    patch.object(server.old, "load_truth", score):
                out = server.run(args)
            summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
            for batch in ("W17", "W18"):
                self.assertFalse(summary[batch]["passed"])
                self.assertTrue(summary[batch]["reproduced"])
            for name, count in (("tracks", 192), ("timing", 648), ("intervals", 624)):
                with (out/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), count)
                if name == "tracks":
                    self.assertLess(max(float(r["rpe"]) for r in rows), 1e-9)
            meta = json.loads((out/"run.json").read_text(encoding="utf-8"))
            (out/"links.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "links.json"):
                server.verify(out, meta)


class TestAnalysis(unittest.TestCase):
    def test_gaps_cover_stops_but_not_trailing_invalid_windows(self):
        valid = np.array([True, True, False, False, True, False])
        residual = np.array([0., .1, 70., 90., -.4, 10.])
        pairs = report.intervals(valid, {"gate":residual}, [0., .1, .8, .9, .5])
        self.assertEqual([(r["start"], r["end"]) for r in pairs], [(0,1),(1,4)])
        self.assertAlmostEqual(pairs[1]["gate"], .5)
        self.assertAlmostEqual(pairs[1]["alpha"], .6)

    def test_success_requires_replica_and_reproduction_and_leave_best(self):
        c = dict(relative=-.1, wins=4, drop_date=-.01, ate=-.1, length=-.01)
        self.assertTrue(report.passes(c, -.1, True))
        self.assertFalse(report.passes(c, -.1, False))
        self.assertFalse(report.passes(c, .1, True))
        self.assertFalse(report.passes(dict(c, drop_date=.01), -.1, True))

    def test_candidate_requires_matched_controls_and_improved_bridges(self):
        summaries = {
            "W17": dict(passed=True, bridges=2, improved=2, comparisons={"full": dict(delta=-.3)}),
            "W18": dict(passed=True, comparisons={"full": dict(relative=.01)})}
        rows = [dict(mode="s3", seq=str(i), method=n, rpe=1. if n == "gate" else 1.1)
                for i in range(12) for n in ("depth", "mean", "shift", "gate")]

        def candidate():
            return report.mechanism(summaries, rows)[1]["candidate"]

        self.assertTrue(candidate())
        summaries["W17"]["improved"] = 1
        self.assertFalse(candidate())
        summaries["W17"]["improved"] = 2
        summaries["W18"]["comparisons"]["full"]["relative"] = .03
        self.assertFalse(candidate())
        summaries["W18"]["comparisons"]["full"]["relative"] = .01
        for row in rows:
            if row["method"] == "shift":
                row["rpe"] = 2. if row["seq"] == "1" else .99
        self.assertFalse(candidate())

    def test_drift_cannot_cancel_across_dates(self):
        v = np.array([1., 1., 1., 1., 1., 1.])
        result = report.drift(v+np.array([.3,-.3,0,0,0,0]), v)
        self.assertAlmostEqual(result, .1)

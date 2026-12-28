"""End-to-end W23 tests with synthetic camera trajectories and no GPU."""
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

from scripts import w23_report as report
from scripts import w23_server as server


def fixture(root, has_stop=True):
    seq = "synthetic"
    h22 = root/"w22"
    h22.mkdir()
    data = root/seq/"applanix/camera_poses.csv"
    data.parent.mkdir(parents=True)
    x = np.arange(8000)/5.
    if has_stop:
        x[5060:] -= np.clip(x[5060:]-x[5060], 0., 44.)
    data.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n"+"".join(
        f"{i},{p},0,0,0,0,0,0,0,0\n" for i,p in enumerate(x)), encoding="utf-8")
    model = dict(weights="weights", vggt_source="source")
    server.atomic_json(h22/"run.json", dict(**model, protocol="W22", stage="validate", commit=server.SOURCE,
                       frozen={"predictions.npz":server.DIGEST}))
    args = SimpleNamespace(stage="preflight", out_dir=root/"out", w22_dir=h22, boreas_root=root,
                           fetch=False, plan_dir=None, gpu=None)
    return args, dict(**model, commit="new", gt={seq:server.file_sha256(data)})


def capture(runner, paths, mode):
    ids = np.array([int(Path(p).stem) for p in paths])
    T = np.tile(np.eye(4), (8,1,1))
    T[:,0,3] = ids/5.-np.clip((ids-5060)/5., 0., 44.) + .0001*(ids-4500)
    return dict(T_wc=T, K=np.tile([[300.,0.,32.], [0.,300.,32.], [0.,0.,1.]], (8,1,1)),
                depth=np.full((8,8,8), 20.), conf=np.ones((8,8,8)))


class TestServer(unittest.TestCase):
    def test_zero_pairs_produces_preflight_receipt_without_images(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, model = fixture(Path(tmp), False)
            with patch.object(server, "DATES", ("synthetic",)), patch.object(server, "provenance", return_value=model):
                out = server.run(args)
            self.assertTrue((out/"W23_READY.md").is_file())
            self.assertEqual(json.loads((out/"manifest.json").read_text())["clips"], [])
            self.assertFalse((out/"predictions.npz").exists())

    def test_invalid_plan_stops_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, model = fixture(Path(tmp))
            with patch.object(server, "DATES", ("synthetic",)), patch.object(server, "provenance", return_value=model):
                args.plan_dir = server.run(args)
                args.stage = "validate"
                (args.plan_dir/"manifest.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    server.run(args)
            self.assertFalse(list(args.out_dir.glob("*/predictions.npz")))

    def test_frozen_pair_two_orders_and_all_methods(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            args, model = fixture(root)

            def gpu(cfg, images, out, meta):
                meta.update(gpu="fake", wall_sec=1., peak_mib=0.)
                meta["reused"] = server.infer(images, root, cfg.out_dir/"cache", None, "test", out)

            real_truth = server.old.load_truth

            def score(src, gt):
                file, = args.out_dir.glob("*/predictions.npz")
                meta = json.loads((file.parent/"run.json").read_text(encoding="utf-8"))
                for k in ("predictions.npz", "manifest.json", "images.json", "links.json", "timing.csv"):
                    self.assertEqual(meta["frozen"][k], server.file_sha256(file.parent/k))
                return real_truth(src, gt)

            with patch.object(server, "DATES", ("synthetic",)), patch.object(server, "provenance", return_value=model), \
                    patch.object(server, "gpu", gpu), patch.object(server.d, "capture", capture), \
                    patch.object(server.old, "load_truth", score):
                args.plan_dir = server.run(args)
                plan = json.loads((args.plan_dir/"manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(len(plan["clips"]), 2)
                for clip in plan["clips"]:
                    for rel in clip["paths"]:
                        (root/rel).parent.mkdir(exist_ok=True)
                        (root/rel).write_bytes(b"synthetic")
                args.stage = "validate"
                out = server.run(args)
            for name, expected in (("tracks",40),("timing",108),("intervals",4)):
                with (out/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), expected)
            summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["decision"]["candidate"])
            self.assertTrue((out/"W23_RESULT.md").is_file())
            meta = json.loads((out/"run.json").read_text(encoding="utf-8"))
            (out/"links.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "links.json"):
                server.verify(out, meta, plan)


class TestAnalysis(unittest.TestCase):
    def test_location_balancing_counts_revisits_once_and_respects_connectivity(self):
        xy = dict(a=(0., 0.), b=(20., 0.), c=(40., 0.), d=(100., 0.), e=(100., 50.))
        rows = []
        for day in xy:
            for name in ("gate","full"):
                score = 1. if name == "full" else (.1 if day in "abc" else 1.2)
                rows.append(dict(seq=day, kind="stop", mode="s3", method=name, gap=score, rpe=score))
        out = report.site_balance(xy, rows)
        self.assertEqual(out["groups"], [["a","b","c"],["d"],["e"]])
        self.assertAlmostEqual(out["rpe"]["delta"], -1./6)
        self.assertAlmostEqual(out["gap"]["drop"], .2)
        self.assertFalse(out["robust"])

    def test_paired_statistics_expose_single_day_gain(self):
        dates = list("abcdef")
        r = report.contrast(np.array([.4]+[1.1]*5), np.ones(6), dates)
        self.assertEqual(r["wins"], 1)
        self.assertLess(r["delta"], 0.)
        self.assertAlmostEqual(r["drop"], .1)
        self.assertEqual(r["best_date"], "a")
        self.assertIsNone(report.contrast(np.array([1.]), np.ones(1), ["s"])["drop"])

    def test_identical_baselines_are_not_evidence_for_soft_weighting(self):
        dates = list("abcdefghi")
        rows = []
        for day in dates:
            for scene in ("stop", "moving"):
                for mode in ("s3", "both"):
                    for name in server.p.METHODS:
                        err = 1. if scene == "moving" or name in ("gate","hard","hard_chain") else 2.
                        rows.append(dict(seq=day, kind=scene, mode=mode, method=name, rpe=err, gap=err,
                                         ate=err, length_rpe=err, missing=0, edge_p90=err, alpha=.1))
        _, summary = report.summarize(rows, dates)
        self.assertTrue(summary["decision"]["bridge"])
        self.assertFalse(summary["decision"]["soft"])
        self.assertFalse(summary["decision"]["candidate"])
        for r in rows:
            if r["kind"] == "stop" and r["method"] in ("hard","hard_chain"):
                r["rpe"] = 1.5
        _, summary = report.summarize(rows, dates)
        self.assertTrue(summary["decision"]["candidate"])
        for r in rows:
            if r["kind"] == "moving" and r["method"] == "gate":
                r["rpe"] = 1.15
        _, summary = report.summarize(rows, dates)
        self.assertFalse(summary["decision"]["candidate"])

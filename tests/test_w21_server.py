"""Run the W21 CPU entry point on a miniature W20 archive with synthetic camera tracks."""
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
from scripts import w21_server as server
from scripts import w21_report as report


def fixture(root):
    folder = root/"w20"
    folder.mkdir()
    hashes, arrays = {}, {}
    for batch in ("W17", "W18"):
        nodes = archive.NODES[batch]
        for seq in archive.PINS[batch][3]:
            path = root/seq/"applanix/camera_poses.csv"
            path.parent.mkdir(parents=True)
            path.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n"+"".join(
                f"{i},{i/20},0,0,0,0,0,0,0,0\n" for i in range(nodes[-1]+1)), encoding="utf-8")
            hashes[seq] = server.file_sha256(path)
            for name in ("s0", "perm", "s3", "both"):
                edges = np.tile(np.eye(4), (59, 1, 1))
                edges[:, 0, 3] = 1.
                key = f"{seq}_{name}_"
                arrays[key+"edges"] = edges
                arrays[key+"x"] = np.zeros(27)
                arrays[key+"vectors"] = np.tile([1., 0., 0.], (27, 7, 1))
                arrays[key+"extra"] = np.array(0)
    np.savez(folder/"predictions.npz", **arrays)
    digest = server.file_sha256(folder/"predictions.npz")
    server.atomic_json(folder/"run.json", dict(protocol="W20", stage="validate", commit=server.SOURCE,
        gt=hashes, frozen={"predictions.npz": digest}))
    return SimpleNamespace(w20_dir=folder, out_dir=root/"output", boreas_root=root), digest


class TestOrder(unittest.TestCase):
    def test_bridge_across_excluded_windows_and_gauge_offset(self):
        valid = np.array([True, True, False, False, True, True])
        a = np.array([0., .2, 0., 0., .2, .2])
        b = np.array([7., 7.2, 40., -75., 8.2, 8.3])
        intervals = report.gaps(a, b, valid)
        self.assertEqual(len(intervals), 3)
        worst = max(intervals, key=lambda r: r["gap"])
        self.assertEqual((worst["start"], worst["end"]), (1, 4))
        self.assertAlmostEqual(worst["gap"], 1.)
        self.assertAlmostEqual(intervals[-1]["gap"], .1)

    def test_order_exchange_sign_and_interaction(self):
        r = report.allocate(10., 6., 9., 3.)
        self.assertEqual(r["delta"], -7.)
        self.assertEqual(r["path_effect"], -5.)
        self.assertEqual(r["shape_effect"], -2.)

    def test_gate_rejects_single_date_win_or_unstable_replication(self):
        d = dict(relative=-.1, wins=4, drop_date=-.03, ate=-.1, length=-.02)
        self.assertTrue(report.passes(d, -.02))
        self.assertFalse(report.passes(d, .01))
        for k, v in dict(relative=-.04, wins=3, drop_date=.02, ate=.1, length=.03).items():
            self.assertFalse(report.passes(dict(d, **{k:v}), -.02))

    def test_one_scale_jump_has_no_shape_effect(self):
        seq = "synthetic"
        nodes = archive.NODES["W17"]
        gt = np.tile(np.eye(4), (nodes[-1]+1, 1, 1))
        gt[:, 0, 3] = np.arange(len(gt))/20.
        edges = np.tile(np.eye(4), (59, 1, 1))
        v = np.tile([1., 0., 0.], (27, 7, 1))
        inputs = {}
        for mode, slot in server.t.SLOTS.items():
            prefix = seq+"_"+mode+"_"
            x = np.zeros(27)
            if mode == "perm":
                x[10:] += np.log(2.)
            inputs[prefix+"vectors"] = v
            for method in server.t.variants(mode):
                inputs[prefix+method+"_x"] = x
                inputs[prefix+method+"_edges"] = server.t.fuse(v, x, edges, slot, 0)
        for a, b in server.t.PAIRS:
            for name in ("chain", "full"):
                for m, n in ((a, b), (b, a)):
                    inputs[f"{seq}_{m}_{name}_swap"] = inputs[f"{seq}_{n}_{name}_edges"]
        orders = []
        report.score_day(inputs, "W17", seq, gt, [], orders, [])
        peak = next(r for r in orders if r["mode"] == "s0" and r["method"] == "chain")
        self.assertEqual((peak["start"], peak["end"]), (9, 10))
        self.assertAlmostEqual(peak["gap"], np.log(2.))
        self.assertGreater(peak["path_effect"], .1)
        self.assertAlmostEqual(peak["shape_effect"], 0.)

    def test_equal_orders_have_no_measurable_order_ratio(self):
        a = np.ones(6)
        summary = report.sensitivity(a, a, a, a)
        self.assertIsNone(summary["ratio"])
        b = a.copy()
        b[0] += 6.
        summary = report.sensitivity(a, b, 2*a, 2*a)
        self.assertAlmostEqual(summary["ratio"], .5)
        self.assertAlmostEqual(summary["drop_noisiest"], 0.)


class TestReplay(unittest.TestCase):
    def test_damaged_archive_fails_before_freezing(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, digest = fixture(Path(tmp))
            (args.w20_dir/"predictions.npz").write_bytes(b"changed")
            with patch.object(server, "DIGEST", digest), self.assertRaisesRegex(ValueError, "W20 predictions"):
                server.run(args)
            self.assertFalse(list(args.out_dir.rglob("predictions.npz")))

    def test_real_cpu_pipeline_freezes_before_gt_and_checks_for_changes(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, digest = fixture(Path(tmp))
            expected = {k: {m: (0., 0.) for m in ("s0", "perm", "s3", "both")} for k in archive.PINS}
            with patch.object(server, "DIGEST", digest), patch.object(report, "EXPECTED", expected):
                args.boreas_root = Path(tmp)/"absent"
                with self.assertRaises(FileNotFoundError):
                    server.run(args)
                self.assertEqual(len(list(args.out_dir.rglob("predictions.npz"))), 1)
                self.assertFalse(list(args.out_dir.rglob("tracks.csv")))
                args.boreas_root = Path(tmp)
                out = server.run(args)
            meta = json.loads((out/"run.json").read_text(encoding="utf-8"))
            summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["W17"]["passed"])
            self.assertFalse(summary["W18"]["passed"])
            for name, n in (("tracks", 168), ("transport", 1248), ("orders", 48), ("intervals", 1248)):
                with (out/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), n)
                if name == "tracks":
                    self.assertLess(max(float(r["rpe"]) for r in rows), 1e-9)
            self.assertEqual(server.file_sha256(args.w20_dir/"predictions.npz"), digest)
            (out/"predictions.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "predictions.npz"):
                server.verify(out, meta)

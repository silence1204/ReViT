"""W24 CPU integration checks using a tiny W23-format archive, no real data or model."""
import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import w23_server as w23
from scripts import w24_report as report
from scripts import w24_server as server


def synthetic(root):
    past = root/"w23"/"history"
    past.mkdir(parents=True)
    seq = "test"
    csv_path = root/seq/"applanix/camera_poses.csv"
    csv_path.parent.mkdir(parents=True)
    x = np.arange(8100)/5.
    x -= np.clip(x-x[5060], 0., 44.)
    csv_path.write_text("GPSTime,x,y,z,a,b,c,r,p,h\n"+"".join(
        f"{i},{val},0,0,0,0,0,0,0,0\n" for i,val in enumerate(x)), encoding="utf-8")
    meta = dict(protocol="W23", stage="validate", commit=server.SOURCE, weights="w", gpu="fake",
                torch="t", cuda="c", vggt_source="v", gt={seq:w23.file_sha256(csv_path)})
    version = meta["cache_version"] = w23.w16_server.cache_version(meta)
    with patch.object(w23,"DATES",(seq,)):
        w23.curate(root, past, meta)
    plan = w23.read_json(past/"manifest.json")
    images = {c["clip"]:[dict(path=p, sha256="dummy") for p in c["paths"]] for c in plan["clips"]}
    w23.atomic_json(past/"images.json", images)

    def capture(runner, paths, mode):
        ids = np.array([int(Path(p).stem) for p in paths])
        T = np.tile(np.eye(4), (8,1,1))
        T[:,0,3] = x[ids]+.0001*(ids-4500)
        return dict(T_wc=T, K=np.tile([[300.,0.,32.], [0.,300.,32.], [0.,0.,1.]], (8,1,1)),
                    depth=np.full((8,8,8), 20.), conf=np.ones((8,8,8)))

    cache = past.parent/"cache"
    with patch.object(w23.d,"capture",capture):
        w23.infer(images, root, cache/version, None, version, past)
    meta["frozen"] = {f:w23.file_sha256(past/f) for f in
                      ("images.json","manifest.json","timing.csv","links.json","predictions.npz")}
    w23.atomic_json(past/"run.json",meta)
    args = SimpleNamespace(w23_dir=past, cache_root=None, boreas_root=root, out_dir=root/"out")
    return args, dict(PAIRS=1, MANIFEST=meta["manifest_sha256"], DIGEST=meta["frozen"]["predictions.npz"])


class TestArchive(unittest.TestCase):
    def test_end_to_end_and_modified_ledger(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, pins = synthetic(Path(tmp))
            real = server.old.load_truth

            def truth(root, digests):
                path, = args.out_dir.glob("*/run.json")
                meta = w23.read_json(path)
                for name in ("predictions.npz","switches.csv","cache.csv"):
                    self.assertEqual(meta["frozen"][name], w23.file_sha256(path.parent/name))
                return real(root,digests)

            with patch.multiple(server, **pins), patch.object(server.old,"load_truth",truth), \
                    patch.object(report,"REFERENCE",{}):
                out = server.run(args)
                self.assertTrue((out/"W24_RESULT.md").is_file())
                self.assertEqual(w23.read_json(out/"summary.json")["dates"],1)
                with (out/"allocations.csv").open(encoding="utf-8",newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows),16)
                for r in rows:
                    self.assertAlmostEqual(float(r["delta"]),sum(float(r[k]) for k in ("inside","rim","far")))
                (out/"allocations.csv").write_text("clip,mode,target,base\n")
                with self.assertRaisesRegex(ValueError, "allocations"):
                    server.verify(out, w23.read_json(out/"run.json"), w23.read_json(args.w23_dir/"manifest.json"))

    def test_rejects_wrong_manifest_before_prediction(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, pins = synthetic(Path(tmp))
            (args.w23_dir/"manifest.json").write_text("{}")
            with patch.multiple(server, **pins), self.assertRaisesRegex(ValueError,"manifest"):
                server.run(args)
            self.assertFalse(list(args.out_dir.glob("*/predictions.npz")))

    def test_damaged_cache_is_never_repaired_or_scored(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args, pins = synthetic(Path(tmp))
            path = next((args.w23_dir.parent/"cache").rglob("*.npz"))
            np.savez(path,signature="bad")
            with patch.multiple(server, **pins), patch.object(server.old,"load_truth") as gt, \
                    self.assertRaisesRegex(ValueError,"signature"):
                server.run(args)
            gt.assert_not_called()
            with np.load(path,allow_pickle=False) as z:
                self.assertEqual(str(z["signature"]),"bad")

    def test_replay_rejects_a_different_history_mean(self):
        with self.assertRaisesRegex(ValueError,"historical"):
            report.replay({"stop":{"chain":dict(rpe=0.,both=0.,gap=0.)}})


class TestChecks(unittest.TestCase):
    def test_equal_budget_tie_or_one_day_cannot_justify_position_claim(self):
        days = list("abcdefghij")
        for values in ([1.]*10, [.1]+[1.01]*9, [.8]*10):
            c = report.contrast(np.array(values), np.ones(10), days)
            self.assertEqual(report.robust(c), values[0] == .8)

    def test_report_requires_all_checks_including_location_and_moving_tail(self):
        days = list("abcdefghij")
        groups = [days[i:i+2] for i in range(0,10,2)]
        rows = []
        for seq in days:
            for kind in ("stop","moving"):
                for mode in ("s3","both"):
                    for m in report.s.METHODS:
                        p = m == "peak" and kind == "stop"
                        rows.append(dict(seq=seq,kind=kind,mode=mode,method=m,rpe=.8 if p else 1.,
                                         ate=1.,length_rpe=1.,edge_p90=1.,gap=.1 if p else .4,wide=.3,
                                         n_hard=2,n_peak=1,inside=0,rim=1,far=0,differing=2))
        with patch.object(report,"REFERENCE",{}):
            result = report.summarize(rows,days,groups)
            self.assertTrue(result["candidate"])
            for r in rows:
                if r["kind"] == "moving" and r["seq"] == "a" and r["method"] == "peak":
                    r["rpe"] = 1.11
                if r["kind"] == "stop" and r["method"] == "budget":
                    r["rpe"] = .8
            result = report.summarize(rows,days,groups)
            self.assertFalse(result["candidate"])
            self.assertFalse(result["checks"]["location"])
            self.assertFalse(result["checks"]["moving"])

    def test_unchanged_position_masks_cannot_have_different_scores(self):
        with self.assertRaisesRegex(ValueError, "mask"):
            report.check_masks(dict(hard=np.array([1,1]), peak=np.array([1,0]), budget=np.array([1,0])),
                               dict(hard=np.zeros(3), peak=np.zeros(3), budget=np.array([0.,0.,1.])))

    def test_site_groups_are_weighted_equally(self):
        dates = list("abcd")
        values = np.array([-.1,-.1,-.1,.15])
        r = report.by_site(values, dates, [list("abc"),["d"]])
        self.assertAlmostEqual(r["delta"], .025)
        self.assertFalse(report.robust(r))

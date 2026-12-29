"""Synthetic W23/W25/W26 archives. No historical data, cache, model or GPU."""
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import w25_bridge as bridge
from scripts import w26_transfer as t
from scripts import w27_calibration as cal
from scripts import w27_server as server
from scripts import w27_report as report


def archive(root, batch, other):
    old = batch == "W25"
    folder = root / batch
    plan = root / "W23" if old else folder
    folder.mkdir()
    clips, events, links, gt, data = [], [], [], {}, {}
    for i in range(3):
        seq = batch + str(i)
        path = root / seq / "applanix/camera_poses.csv"
        path.parent.mkdir(parents=True)
        x = np.arange(2400) / 5.
        x -= np.clip(x - 88., 0., 60.)
        path.write_text("t,x,y,z,a,b,c,r,p,h\n" + "".join(
            f"{j},{xx},{i * 100},0,0,0,0,0,0,0\n" for j, xx in enumerate(x)), encoding="utf-8")
        gt[seq] = server.file_sha256(path)
        for kind in ("stop", other):
            c = f"c{len(clips):02d}"
            stop = kind == "stop"
            active = stop or (not old and i != 2)
            clips.append(dict(clip=c, seq=seq, kind=kind, start=0 if stop else 1200,
                              left=10, right=16, fresh=True))
            a, b = (9, 17) if active else (None, None)
            q = t.FIXED + .02 * (i - 1) if active else None
            events.append(dict(clip=c, mode="s3", a=a, b=b, forward=q, original=0. if active else None))
            px = .4 if (i == 0 or (stop and i == 1)) else 5.
            for j in range(26):
                links.append(dict(clip=c, mode="s3", link=j, depth=0., full=0.,
                                  parallax=px if active and a <= j < b else 30.))
            prefix = c + ("_s3_" if old else "_")
            v = np.zeros((27, 7, 3))
            v[:, :, 0] = 4.
            edges = np.tile(np.eye(4), (59, 1, 1))
            edges[:, 0, 3] = 4.
            tr = dict(hard_x=np.zeros(27), hard_edges=edges, vectors=v)
            data[prefix + "vectors"] = v
            for m in cal.BASE:
                if old and m in ("dev_gt", "one_depth"):
                    continue
                d = {"forward": q, "dev_gt": t.DEV_GT, "one_depth": .04}.get(m) if active else None
                z, e = bridge.render(tr, a, b, d)
                data[prefix + m + "_x"], data[prefix + m + "_edges"] = z, e
    server.atomic_json(plan / "manifest.json", dict(clips=clips))
    server.atomic_json(plan / "links.json", links)
    server.atomic_json(folder / "measurements.json", events)
    np.savez(folder / "predictions.npz", **data)
    source = {f: server.file_sha256(plan / f) for f in ("manifest.json", "links.json")}
    frozen = {f: server.file_sha256(folder / f) for f in ("predictions.npz", "measurements.json")}
    meta = dict(protocol=batch, commit=batch, stage="validate", frozen=frozen, gt=gt,
                weights="w", vggt_source="v")
    if old:
        meta["w23_files"] = source
    else:
        frozen.update(source)
        meta.update(pairs=3, manifest_sha256=source["manifest.json"], source="W25",
                    source_digest=server.file_sha256(root / "W25/predictions.npz"))
        gt["unselected"] = "absent"
    server.atomic_json(folder / "run.json", meta)
    return batch, frozen["predictions.npz"], source["manifest.json"], 3


class TestReplay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(w23_dir=root / "W23", w25_dir=root / "W25", w26_dir=root / "W26",
                                    boreas_root=root, out_dir=root / "out")
        pins = {k: archive(root, k, v) for k, v in (("W25", "moving"), ("W26", "slow"))}
        p = patch.object(server, "PINS", pins)
        p.start()
        self.addCleanup(p.stop)
        revision = patch.object(server.old, "revision", return_value="synthetic-W27")
        revision.start()
        self.addCleanup(revision.stop)
        sink = redirect_stdout(StringIO())
        sink.__enter__()
        self.addCleanup(sink.__exit__, None, None, None)

    def test_freeze_before_truth_then_hold_out_whole_sites(self):
        original = server.old.load_truth

        def load(root, digests):
            path, = self.args.out_dir.glob("*/run.json")
            meta = server.read_json(path)
            for name in ("predictions.npz", "decisions.json"):
                self.assertEqual(server.file_sha256(path.parent / name), meta["frozen"][name])
            self.assertNotIn("unselected", digests)
            return original(root, digests)

        with patch.object(server.old, "load_truth", load), patch.object(report, "check_history") as check:
            out = server.run(self.args)
        check.assert_called_once()
        summary = server.read_json(out / "summary.json")
        self.assertEqual(summary["counts"]["stop"]["kept"], 2)
        self.assertEqual(summary["counts"]["slow"]["kept"], 1)
        self.assertEqual(summary["counts"]["slow"]["active"], 2)
        self.assertFalse(summary["candidate"])
        self.assertEqual(len(server.read_json(out / "exchange.json")), 9)
        folds = server.read_json(out / "folds.json")
        self.assertEqual(len(folds), 3)
        for f in folds:
            self.assertEqual(len(f["test"]), 2)
            self.assertEqual(len(f["train"]), 4)
            self.assertFalse(set(f["test"]) & set(f["train"]))
        with np.load(out / "predictions.npz", allow_pickle=False) as z:
            self.assertAlmostEqual(z["c01_guarded_x"][-1], t.DEV_GT - .02)
            np.testing.assert_array_equal(z["c03_guarded_x"], np.zeros(27))
        body = (out / "W27_RESULT.md").read_text(encoding="utf-8")
        cols = 0
        for line in body.splitlines():
            if line.startswith("|"):
                cols = cols or line.count("|")
                self.assertEqual(cols, line.count("|"))
            else:
                cols = 0
        self.assertIn("整组留出", body)
        self.assertIn("回顾性", body)
        self.assertIn("W262", body)

    def test_archive_damage_blocks_scoring(self):
        (self.args.w23_dir / "links.json").write_text("[]")
        with patch.object(server.old, "load_truth") as load:
            with self.assertRaisesRegex(ValueError, "links"):
                server.run(self.args)
            load.assert_not_called()

    def test_changed_target_pose_rejected(self):
        (self.args.boreas_root / "W260/applanix/camera_poses.csv").write_text("x")
        with self.assertRaisesRegex(ValueError, "GT file mismatch"):
            server.run(self.args)

    def test_history_means_must_match(self):
        with self.assertRaisesRegex(ValueError, "Changed W25 hard"):
            server.run(self.args)

    def test_unselected_dates_and_duplicate_pairs(self):
        path = self.args.w26_dir / "manifest.json"
        plan = server.read_json(path)
        plan["clips"][0]["seq"] = plan["clips"][2]["seq"]
        with self.assertRaisesRegex(ValueError, "pairs"):
            server.selected(plan["clips"], {"W260": "", "W261": "", "W262": ""}, "W26")


class TestDecision(unittest.TestCase):
    def example(self):
        dates = [str(i) for i in range(9)]
        groups = [dates[i:i + 3] for i in range(0, 9, 3)]
        clips, records, scores = [], {}, {}
        for seq in dates:
            for k in ("stop", "slow"):
                key = k + seq
                clips.append(dict(seq=seq, kind=k, clip=key, left=9, right=15, fresh=True))
                keep = k == "stop" or int(seq) < 3
                records[key] = (None, dict(a=9, b=15, keep=keep, forward=.1))
                for method in cal.METHODS:
                    x = 1.
                    if k == "stop":
                        x = {"guarded": .5, "centered": .5, "hard": 1., "full": 1.}.get(method, .8)
                    scores[seq, k, method] = {f: x for f in report.FIELDS}
        return clips, records, scores, groups

    def result(self, clips, records, scores, groups):
        r = report.summarize(clips, records, scores, groups)
        gain = dict(delta=-.1, drop=-.08)
        r.update(matches=dict(guarded=dict(n=9, wins=6, **gain)), pooled=groups,
                 held=dict(guarded=dict(rpe=gain, wide=gain)))
        return r

    def test_zero_kept_has_no_subset_score_and_cannot_claim_match(self):
        args = self.example()
        for _, e in args[1].values():
            e["keep"] = False
        r = self.result(*args)
        r["matches"]["guarded"] = None
        self.assertIsNone(r["tests"]["slow"]["guarded-hard"]["kept"])
        self.assertFalse(report.checks(r)["coverage"])
        self.assertFalse(report.checks(r)["exchange"])

    def test_single_bad_slow_day_or_marginal_scale_can_block(self):
        args = self.example()
        self.assertTrue(all(report.checks(self.result(*args)).values()))
        args[2]["0", "slow", "guarded"]["rpe"] = 1.11
        for s in range(9):
            args[2][str(s), "stop", "guarded"]["wide"] = .9
        r = self.result(*args)
        self.assertLess(r["tests"]["slow"]["guarded-hard"]["relative"], .02)
        checks = report.checks(r)
        self.assertFalse(checks["slow"])
        self.assertFalse(checks["scale"])

    def test_equal_constant_fails_even_with_good_hard_baseline(self):
        args = self.example()
        for s in range(9):
            args[2][str(s), "stop", "guard_gt"]["rpe"] = .5
        r = self.result(*args)
        self.assertFalse(report.checks(r)["calibration"])
        self.assertTrue(report.checks(r)["accuracy"])

    def test_valid_archived_means_and_rounded_calibration(self):
        hist = [dict(method="hard", rpe=.963309), dict(method="forward", rpe=.704472)]
        m = {k: {name: dict(rpe=v) for name, v in zip(("hard", "forward", "dev_gt"), row)} for k, row in
             (("stop", [1.024895, .629526, .588858]), ("slow", [1.495689, 1.286628, 1.302003]))}
        obs = {"s": (-t.DEV_GT, t.FIXED + 4e-7)}
        with redirect_stdout(StringIO()):
            report.check_history(hist, m, obs)
        m["slow"]["forward"]["rpe"] += 1e-4
        with self.assertRaisesRegex(ValueError, "W26 slow"):
            report.check_history(hist, m, obs)

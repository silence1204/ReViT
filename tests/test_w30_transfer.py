"""Synthetic W29 archives and paired counterfactuals. Never starts real inference."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import test_w29_server as prior
from scripts import w29_server as w29
from scripts import w30_transfer as t
from scripts import w30_report as report
from scripts import w30_server as server


class TestTransfer(unittest.TestCase):
    def test_center_and_failures(self):
        self.assertAlmostEqual(t.amounts(t.MEAN)["recenter"], t.DEV_GT)
        self.assertAlmostEqual(t.amounts(.14)["recenter"]-t.amounts(.04)["recenter"], .1)
        self.assertIsNone(t.amounts(None)["recenter"])
        self.assertIsNone(t.amounts(None)["raw"])
        self.assertEqual(t.amounts(None)["fixed"], t.MEAN)
        with self.assertRaises(ValueError):
            t.amounts(np.nan)

    def test_assignment_and_permutation(self):
        costs = np.ones((4, 4)) - np.eye(4)
        r = report.match(costs, list("abcd"))
        self.assertAlmostEqual(r["delta"], -1.)
        self.assertEqual(r["wins"], 4)
        self.assertAlmostEqual(r["drop"], -1.)
        self.assertAlmostEqual(r["p"], 1./24.)
        self.assertEqual(report.match(np.ones((5, 5)), list("abcde"))["p"], 1.)
        self.assertIsNone(report.match(np.ones((1, 1)), ["a"]))
        self.assertIsNone(report.match(np.empty((0, 0)), []))
        a = np.eye(10)
        self.assertEqual(report.match(a, list(range(10))), report.match(a, list(range(10))))

    def test_fixed_method_needs_real_savings_and_safe_controls(self):
        tests = {k: dict(delta=-.03, drop=-.01, relative=-.1, worst=.04) for k in report.PAIRS}
        stats = {"dev_gt": dict(windows=20), "dense.native": dict(windows=28)}
        stop = dict(n=8, triggered=7, tests=tests, stats=stats)
        slow = dict(n=6, triggered=1, tests=tests, stats=stats)
        self.assertTrue(all(report.fixed_checks(stop, slow).values()))
        self.assertFalse(all(report.fixed_checks(None, slow).values()))
        self.assertFalse(all(report.fixed_checks(stop, None).values()))
        stats["dev_gt"]["windows"] = 28
        self.assertFalse(report.fixed_checks(stop, slow)["cheaper"])
        tests["constant_full"]["triggered"] = dict(relative=.2, worst=.02)
        self.assertFalse(report.fixed_checks(stop, slow)["risk"])

    def test_donor_preserves_recipient_and_disabled_trigger(self):
        from test_w29_keyframes import window
        plan = dict(ids={"motion": list(range(60))}, times=list(range(60)), runs=[(20, 31)])
        windows = [dict(frame_idxs=list(range(i, i+8)), **window(list(range(i, i+8))))
                   for i in range(0, 54, 2)]
        event = dict(target=list(w29.k.placement(plan["ids"]["motion"], plan["runs"])), amounts=dict(target=.03))
        poses = t.predict(windows, plan, event, {"a": .03, "b": .13})
        np.testing.assert_array_equal(poses["raw"], poses["swap_raw_a"])
        self.assertGreater(np.max(np.abs(poses["raw"] - poses["swap_raw_b"])), 1e-4)
        np.testing.assert_array_equal(poses["raw"][:, :3, :3], poses["swap_raw_b"][:, :3, :3])
        event["amounts"]["target"] = None
        missing = t.predict(windows, plan, event, {"b": .13})
        self.assertNotIn("swap_raw_b", missing)
        np.testing.assert_array_equal(missing["recenter"], missing["hard"])
        np.testing.assert_array_equal(missing["dev_gt"], poses["dev_gt"])

    def test_calibration_can_win_without_assignment(self):
        dates = list("abcde")
        good = dict(delta=-.1, drop=-.07, wins=5, relative=-.1, worst=-.02)
        stop = dict(n=5, valid=5, tests={k: dict(good) for k in report.PAIRS},
                    exchange={k: report.match(np.ones((5, 5)), dates) for k in t.DONORS})
        slow = dict(n=5, tests={k: dict(good) for k in report.PAIRS})
        self.assertFalse(report.checks(stop, slow)["assignment"])
        self.assertFalse(all(report.checks(stop, None).values()))
        self.assertFalse(all(report.checks(None, slow).values()))
        stop["exchange"] = {k: report.match(1.-np.eye(5), dates) for k in t.DONORS}
        self.assertTrue(all(report.checks(stop, slow).values()))
        slow["tests"]["vs_full"]["worst"] = .101
        self.assertFalse(report.checks(stop, slow)["risk"])


class TestOfflineRun(unittest.TestCase):
    def setUp(self):
        fixture = prior.TestServer(methodName="test_every_arm_uses_same_times_and_frozen_scoring")
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        original = fixture.args
        with patch.object(w29, "provenance", side_effect=lambda *_: dict(
                commit=server.PIN, weights="w", vggt_source="v", gt=fixture.meta["gt"])):
            fixture.prepare()
            self.folder = w29.run(original)
        self.base = original.source_dir
        self.args = SimpleNamespace(w29_dir=self.folder, source_dir=self.base,
                                    boreas_root=original.boreas_root, out_dir=original.out_dir.parent / "W30")
        self.run_meta = w29.read_json(self.folder / "run.json")
        self.count = prior.source.d.capture.call_count
        self.assertGreater(self.run_meta["historical"], 0)
        self.assertGreater(self.run_meta["memory"], 0)
        self.assertGreater(self.run_meta["inferred"], 0)

    def test_frozen_counterfactuals_and_full_replay(self):
        original = server.old.load_truth

        def truth(root, digests):
            out = next(self.args.out_dir.glob("*/run.json")).parent
            meta = w29.read_json(out / "run.json")
            for f in ("predictions.npz", "events.json", "windows.csv"):
                self.assertEqual(meta["frozen"][f], w29.file_sha256(out / f))
            return original(root, digests)

        with patch.object(server.old, "load_truth", truth), patch.object(server, "revision", return_value="test"):
            out = server.run(self.args)
        self.assertEqual(self.count, prior.source.d.capture.call_count)
        result = w29.read_json(out / "summary.json")
        self.assertEqual(result["stop"]["valid"], 1)
        self.assertEqual(result["slow"]["valid"], 0)
        self.assertFalse(result["candidate"])
        self.assertLess(result["max_replay_error"], 1e-8)
        with np.load(out / "predictions.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["c01_recenter"], z["c01_hard"])
            np.testing.assert_array_equal(z["c00_swap_raw_c00"], z["c00_raw"])
        text = (out / "W30_RESULT.md").read_text(encoding="utf-8")
        self.assertIn("证据不足", text)
        self.assertIn("test", text)
        width = 0
        for line in text.splitlines():
            if line.startswith("|"):
                width = width or line.count("|")
                self.assertEqual(width, line.count("|"))
            else:
                width = 0

    def test_corrupt_cache_never_recomputed(self):
        times = w29.read_csv(self.folder / "timing.csv")
        row = next(r for r in times if r["stream"] == "motion" and r["source"] == "gpu" and r["role"].isdigit())
        sig = row["signature"]
        file = self.folder.parent / "cache" / self.run_meta["cache_version"] / sig[:2] / (sig + ".npz")
        file.write_bytes(b"corrupt")
        with patch.object(server, "revision", return_value="test"), patch.object(server.old, "load_truth") as gt:
            with self.assertRaisesRegex(ValueError, "cache"):
                server.run(self.args)
            gt.assert_not_called()
        self.assertEqual(file.read_bytes(), b"corrupt")
        self.assertEqual(self.count, prior.source.d.capture.call_count)

    def test_changed_schedule_or_archive_rejected(self):
        (self.folder / "schedule.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "schedule"):
            server.inputs(self.args)

    def test_changed_parent_and_unpinned_diagnostic_rejected(self):
        self.run_meta["batch"] = "W26"
        w29.atomic_json(self.folder / "run.json", self.run_meta)
        with self.assertRaisesRegex(ValueError, "W26"):
            server.inputs(self.args)
        self.run_meta["batch"] = "W28"
        w29.atomic_json(self.folder / "run.json", self.run_meta)
        (self.base / "run.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "parent"):
            server.inputs(self.args)

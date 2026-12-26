"""Synthetic W12-R1 integrity checks, without model inference or dataset evaluation."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import w12_policy as policy
from scripts import w12_timeline as t


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.lengths = dict(zip(policy.DEV_SEQS, (20624, 19091, 9965)))
        self.times = {s: list(range(n)) for s, n in self.lengths.items()}

    def test_server_lengths_and_frozen_split(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            with patch.object(t, "image_timeline", side_effect=lambda root, s: self.times[s]) as read, \
                    patch.object(t, "check_history"):
                src, paths, _ = t.preflight(None, out, False)
            self.assertEqual([c.args[1] for c in read.call_args_list], list(policy.DEV_SEQS[:2]))
            actions = json.loads((out / "actions.json").read_text())
            self.assertEqual(len(json.loads((out / "timeline.json").read_text())["batches"]), 6)
        self.assertEqual((len(src), len(paths), len(actions)), (30, 480, 60))
        self.assertEqual(max(max(r["frame_idxs"]) for r in actions), 13920)
        keys = {(r["seq"], r["group"], r["stride"], r["base_idx"]): r["batch_id"]
                for r in actions}
        clips = [dict(key=k, date=k[0], batch_id=b) for k, b in keys.items()]
        policy.validate_split(clips, t.NEW_BATCHES)
        for seq in t.NEW_SEQS:
            bases = sorted(k[3] for k in keys if k[0] == seq)
            self.assertEqual(bases, list(range(9500, 14000, 300)))
            self.assertGreater(bases[0], max(policy.BASES[2]) + t.SPAN)
        with self.assertRaises(ValueError):
            policy.validate_split(clips[:-1], t.NEW_BATCHES)

    def test_manifest_matches_original_actions(self):
        from scripts import w9_action_manifest as w9
        _, _, actions = t.build_plan(self.times)
        for b in t.NEW_BATCHES:
            windows = []
            for seq in policy.DEV_SEQS:
                for g, base in zip(t.GROUPS, policy.BASES[b]):
                    for offset in (0, 2, 4):
                        idx = [base + (i + offset) * t.STRIDE for i in range(8)]
                        windows.append(dict(seq=seq, group=g, stride=20, offset=offset,
                                            base_idx=base, frame_idxs=idx, timestamps=idx))
            with patch.object(w9, "image_timeline", return_value=list(range(13921))):
                expected = [dict(r, stage="expand", batch_id=b)
                            for r in w9.build_records(windows, None) if r["seq"] in t.NEW_SEQS]
            actual = [r for r in actions if r["batch_id"] == b]
            self.assertEqual(json.loads(json.dumps(actual)), expected)

    def test_one_missing_frame_stops_before_actions(self):
        self.times[t.NEW_SEQS[0]] = list(range(13920))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            with patch.object(t, "image_timeline", side_effect=lambda root, s: self.times[s]):
                with self.assertRaisesRegex(ValueError, "need 13921 rows, got 13920"):
                    t.preflight(None, out, False)
            self.assertFalse((out / "actions.json").exists())
            self.assertTrue((out / "timeline.json").exists())
        self.assertTrue(all(r["eligible"] for r in t.inspect_timeline(range(13921), "seq")))

    def test_duplicate_and_reversal_include_the_exact_indices(self):
        for i, reason in ((2, "duplicate"), (10921, "duplicate"), (13920, "reversal")):
            times = list(range(13921))
            times[i] = times[i - 1] - int(i == 13920)
            failures = [r for r in t.inspect_timeline(times, "seq") if not r["eligible"]]
            self.assertEqual(len(failures), 1)
            self.assertIn(f"{reason}: frames {i-1}/{i}", failures[0]["reasons"][0])

    def test_historical_index_mismatch_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            t.check_history(self.times)

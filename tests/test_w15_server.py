"""Synthetic W15 regression tests, requiring no server data or GPU."""
import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from infer.cache import file_sha256
from scripts import w12_policy as w12
from scripts import w14_inference as inf
from scripts import w15_policy as policy
from scripts import w15_server as server
from scripts.w9_action_manifest import atomic_json
from scripts.w13_server import identity
from scripts.w15_report import contrasts


def train_data():
    rng = np.random.RandomState(15)
    train, labels = {}, {}
    for date in w12.NEW_SEQS:
        for b in w12.NEW_BATCHES:
            for g, base in zip(w12.GROUPS, w12.BASES[b]):
                k = (date, g, 20, base)
                train[k] = {s: dict(external=rng.rand(4), token=rng.rand(16)) for s in w12.SIDES}
                labels[k] = {a: dict(rpe=rng.rand(), risk_H=.01, risk_T=.1)
                             for a in ("A", *inf.PAID, *inf.FREE)}
    return train, labels


def poses(ids):
    p = np.tile(np.eye(4), (len(ids), 1, 1))
    p[:, 0, 3] = np.asarray(ids) / 20.
    return p


def save_training(folder):
    train, labels = train_data()
    keys = sorted(train)
    atomic_json(folder / "feature_keys.json", keys)
    arrays, rows = {}, []
    for i, k in enumerate(keys):
        for s, blocks in train[k].items():
            arrays.update({f"clip{i}_{s}_{f}": a for f, a in blocks.items()})
        batch = next(b for b in w12.NEW_BATCHES if k[3] in w12.BASES[b])
        for a, vals in labels[k].items():
            rows.append(dict(**identity(k, batch), action=a, **vals))
    w12.write_table(folder / "labels.csv", rows)
    np.savez_compressed(folder / "baseline_features.npz", **arrays)
    atomic_json(folder / "run.json", dict(commit=policy.SOURCE, protocol="W14", preflight_only=False,
                                          features_sha256=file_sha256(folder / "baseline_features.npz")))
    choices, _ = policy.probe.cross_fit(train, labels)
    choices["A", 3] = dict.fromkeys(keys, "A")
    return {n: np.mean([labels[k][choices[n, 3][k]]["rpe"] for k in keys]) for n in policy.REPLAY}


class TestW15(unittest.TestCase):
    def test_training_archive_and_replay(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            values = save_training(folder)
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                policy.training_data(folder)
            with patch.object(policy, "REPLAY", values):
                train, labels, meta = policy.training_data(folder)
                self.assertEqual(set(train), set(labels))
                self.assertEqual(len(train), 30)
                self.assertEqual(values, meta["replay"])
                self.assertEqual(len(meta["token_audit"]), 3)
                self.assertAlmostEqual(meta["token_audit"][-1]["token"], values["gain_token"])
            (folder / "baseline_features.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                policy.training_data(folder)

    def test_transfer_and_comparators(self):
        train, labels = train_data()
        groups = policy.batches()
        target = {c["key"]: v for batch in groups.values()
                  for c, v in zip(batch, train.values())}
        plans, rows, scores = policy.plan_actions(train, labels, target, groups)
        self.assertEqual(len(scores), 360)
        self.assertEqual(len(rows), 3900)
        self.assertEqual(plans["gain_token", 5], plans["token_risk_order", 5])
        self.assertEqual(plans["gain_token", 5], plans["uniform_token", 5])
        for clip in target:
            self.assertEqual(plans["gain_token", 3][clip] == "A", plans["selected_RT", 3][clip] == "A")
            self.assertEqual(plans["uniform_RT", 3][clip] == "A", plans["uniform_token", 3][clip] == "A")
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            policy.probe.fit_transfer(train, labels, list(train)[:1])

    def test_unrelated_target_does_not_rescale_predictions(self):
        train, labels = train_data()
        target = [batch[0]["key"] for batch in policy.batches().values()]
        features = {**train, **dict(zip(target, train.values()))}
        pred, _ = policy.probe.fit_transfer(features, labels, target)
        features[target[-1]] = {s: dict(external=np.ones(4)*50, token=np.ones(16)) for s in w12.SIDES}
        other, _ = policy.probe.fit_transfer(features, labels, target)
        for mode in pred:
            np.testing.assert_allclose(pred[mode][target[0], "H"], other[mode][target[0], "H"])

    def test_shuffle_expectation_includes_no_call(self):
        keys = range(5)
        acts = ["A", "A", "R-T", "R-T", "D-H"]
        labels = {i: {a: {"rpe": (i+1)*j} for j, a in enumerate(sorted(set(acts)))} for i in keys}
        got = policy.assignment_means(keys, dict(enumerate(acts)), labels)
        for k in keys:
            expected = np.mean([labels[k][p[k]]["rpe"] for p in permutations(acts)])
            self.assertAlmostEqual(got[k], expected)

    def test_zero_cost_reordering(self):
        key = ("fake", 0, 20, 1000)
        frames = inf.window_ids(key[3])
        for name, order in policy.REORDER.items():
            windows = {n: dict(frame_idxs=frames[n], T_wc=poses(frames[n])) for n in order}
            self.assertEqual(len(windows), 3)
            np.testing.assert_allclose(policy.reassemble(key, windows, name)[:, 0, 3], np.ones(11))

    def test_timeline_prefix_duplicates_preserve_row_indices(self):
        # January 19: eight ties well before the first selected row. Never deduplicate.
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            repeats = [77, 98, 100, 103, 105, 108, 111, 113]
            for seq in policy.DATES:
                path = root / seq / "applanix" / "camera_poses.csv"
                path.parent.mkdir(parents=True)
                t = list(range(9460))
                if seq == policy.DATES[0]:
                    for i in repeats:
                        t[i+1] = t[i]
                path.write_text("GPSTime\n" + "".join(f"{stamp}\n" for stamp in t), encoding="utf-8")
            try:
                manifest, paths, _ = server.preflight(root, policy.batches(), False, root)
            except ValueError as exc:
                self.fail(f"Unused prefix duplicates blocked the original plan: {exc}")
            self.assertEqual((len(manifest), len(paths)), (60, 960))
            for row in manifest:
                for i, p in row["frames"].items():
                    self.assertEqual(p, f"{row['seq']}/camera/{i}.png")
            audit = json.loads((root / "timeline.json").read_text(encoding="utf-8"))
            self.assertEqual(audit[policy.DATES[0]]["prefix_duplicate_left"], repeats)

    def test_timeline_excludes_transitions_outside_the_selected_span(self):
        times = list(range(3922))
        times[100], times[101] = 101, 100
        times[999] = times[1000]
        times[3921] = times[3920]
        with redirect_stdout(StringIO()):
            audit = server.audit_timeline("example", times, 1000, 3920)
        self.assertEqual((audit["start"], audit["end"]), (1000, 3920))

    def test_timeline_reports_offending_pair(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            for left, diff in ((1000, 0), (1205, -1), (1499, 0), (3919, 0)):
                t = list(range(3921))
                t[left+1] = t[left] + diff
                with self.subTest(left=left), patch.object(server, "image_timeline", return_value=t), \
                        patch.object(server, "file_sha256", return_value="x"):
                    with self.assertRaisesRegex(ValueError, f"frames {left}/{left+1}"):
                        server.preflight(root, policy.batches(), False, root)
                    self.assertFalse((root / "manifest.json").exists())

    def test_bad_timeline_before_images(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            for t in (list(range(3920)), list(range(3920)) + [3919]):
                with patch.object(server, "image_timeline", return_value=t), \
                        patch.object(server, "file_sha256", return_value="x"):
                    with self.assertRaisesRegex(ValueError, "timeline"):
                        server.preflight(Path(td), policy.batches(), False, Path(td))

    def test_date_sensitivity(self):
        keys = [(s, i) for s in policy.DATES for i in range(10)]
        losses = {n: dict.fromkeys(keys, 1.) for n in ("A", "shuffle", *policy.POLICIES)}
        for k in keys[:10]:
            losses[policy.PRIMARY][k] = .4
        delta = contrasts(losses, keys)[0]
        self.assertAlmostEqual(delta["delta"], -.1)
        self.assertAlmostEqual(delta["max_leave_date"], 0.)
        self.assertEqual(delta["dates_won"], 1)
        self.assertEqual(delta["dates_tied"], 5)

    def test_synthetic_end_to_end(self):
        train, labels = train_data()
        groups = policy.batches()
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            times = list(range(3921))
            with patch.object(server, "image_timeline", return_value=times), \
                    patch.object(server, "file_sha256", return_value="test"):
                manifest, missing, _ = server.preflight(root, groups, False, root)
                self.assertEqual(len(missing), 960)
                with self.assertRaisesRegex(ValueError, "Missing validation"):
                    server.prepare(root, manifest, missing, False, root)
                plan = server.prepare(root, manifest, [], False, root)

            def fake_capture(runner, paths, baseline):
                self.assertEqual((root / "frozen.csv").exists(), not baseline)
                data = dict(T_wc=poses([int(Path(p).stem) for p in paths]))
                if baseline:
                    data.update(tokens=np.arange(64).reshape(8, 8), depth_conf=np.ones(8),
                                world_conf=np.ones(8))
                return data

            meta = dict(commit="mock", history=dict(replay={}, token_audit=[]), gpu="fake", torch="fake", peak_mib=0,
                        gt=dict.fromkeys(w12.NEW_SEQS, "test"), validation_gt=dict.fromkeys(policy.DATES, "test"))
            with patch.object(inf, "capture", side_effect=fake_capture):
                results, a, choices = server.pipeline(plan, groups, root, root / "cache", None, "test",
                                                       root, train, labels, meta)
            self.assertEqual(meta["reused"], 0)
            with patch.object(server, "load_camera_poses", return_value=(None, poses(range(13921)))), \
                    patch.object(server, "file_sha256", side_effect=lambda p: file_sha256(p)
                                 if p.name == "frozen.csv" else "test"):
                server.evaluate(root, root, train, groups, results, a, choices, meta)
            self.assertIn("gain_token", (root / "W15_RESULT.md").read_text(encoding="utf-8"))
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["counts"]["A"], 24)
            for name, expected in (("decisions", 6600), ("budgets", 110), ("labels", 720),
                                   ("timing", 540), ("paired", 60), ("frozen", 3900), ("scores", 360)):
                with (root / (name + ".csv")).open(newline="", encoding="utf-8") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), expected, name)
            (root / "frozen.csv").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Policy file changed"):
                server.evaluate(root, root, train, groups, results, a, choices, meta)

"""Synthetic W16 checks. No VGGT, external data, or model weights."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import w16_reference as ref
from scripts import w16_server as server
from scripts import w16_report as report
from scripts import w14_inference as inf
from scripts import w15_policy as w15
from scripts.w13_server import sha


def track(frames, scale=1.):
    poses = np.tile(np.eye(4), (len(frames), 1, 1))
    poses[:, 0, 3] = (np.asarray(frames) - frames[0]) * scale / 20
    return poses


def windows(base):
    return {name: dict(frame_idxs=ids, T_wc=track(ids)) for name, ids in ref.orders(base).items()}


class TestW16(unittest.TestCase):
    def test_reference_positions_and_controls(self):
        plan = ref.orders(1000)
        self.assertEqual(len(plan), 11)
        for name in ref.ORDERS:
            chosen = ref.ORDERS[name]
            self.assertEqual(len(set(chosen)), 3)
            for i, n in zip((0, 2, 4), chosen):
                self.assertEqual(sorted(plan[n]), [1000 + 20*(j+i) for j in range(8)])
        self.assertEqual(plan["R-H"][0], 1020)
        self.assertEqual(plan["R-T"][0], 1200)
        self.assertEqual(plan["P-T"], [1080, 1220, 1200, 1180, 1160, 1140, 1120, 1100])
        for n in ref.OLD_NAMES:
            self.assertEqual(plan[n], inf.window_ids(1000)[n])

    def test_only_three_inputs_and_arbitrary_gauge(self):
        for name, order in ref.ORDERS.items():
            w = {n: windows(1000)[n] for n in order}
            for n, scale in zip(order, (7, 1, .25)):
                w[n]["T_wc"][:, :3, 3] *= scale
                w[n]["T_wc"][:, :3, 3] += [20., -30., 100.]
            edges, info = ref.fuse(w, name, "pair", 1000)
            np.testing.assert_allclose(edges[:, 0, 3], 1., atol=1e-10)
            self.assertAlmostEqual(info["scale_H"], 1/7)
            self.assertAlmostEqual(info["scale_T"], 4)

    def test_pair_scale_uses_all_overlaps_and_rejects_one_bad_point(self):
        w = windows(0)
        w["O-H"]["T_wc"][4, 0, 3] += 1000
        scale, count = ref.overlap_ratio(w["O-H"], w["C"], "pair")
        self.assertEqual(count, 15)
        self.assertAlmostEqual(scale, 1.)
        self.assertEqual(ref.overlap_ratio(w["O-H"], w["C"], "adj")[1], 5)
        w["O-H"]["T_wc"][:, 0, 3] = 0.
        self.assertEqual(ref.overlap_ratio(w["O-H"], w["C"], "pair"), (None, 0))
        edges, info = ref.fuse(w, "A", "pair", 0)
        self.assertTrue(info["fallback_H"])
        self.assertTrue(np.isfinite(edges).all())

    def test_original_b2_reproduction(self):
        w = windows(1000)
        rng = np.random.RandomState(16)
        for v in w.values():
            v["T_wc"][:, :3, 3] += rng.normal(size=(8, 3)) * .03
        key = ("seq", 0, 20, 1000)
        for method, old in (("H", "reorder_H"), ("T", "reorder_T"), ("both", "reorder_both")):
            got = ref.fuse(w, method, "legacy", 1000)[0]
            np.testing.assert_allclose(got, w15.reassemble(key, w, old), atol=1e-12)

    def test_cache_signature_and_physical_order(self):
        key = ("seq", 0, 20, 1000)
        ids = inf.window_ids(1000)["R-T"]
        mapping = {str(i): dict(path=f"{i}.png", sha256="test") for i in ids}
        sig = sha(json.dumps(["version", "R-T", ids, [mapping[str(i)] for i in ids]],
                             sort_keys=True).encode())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "R-T.npz"
            np.savez(path, signature=sig, T_wc=track(ids))
            got = server.read_old(path, key, "R-T", ids, mapping, "version")
            self.assertEqual(got["frame_idxs"], ids)
            with self.assertRaisesRegex(ValueError, "order"):
                server.read_old(path, key, "R-T", sorted(ids), mapping, "version")
            with self.assertRaisesRegex(ValueError, "signature"):
                server.read_old(path, key, "R-T", ids, mapping, "wrong")

    def test_consistent_center_scale_and_direction(self):
        key = ("seq", 0, 20, 0)
        w = windows(0)
        gt = track(list(range(221)), 3)
        rows = report.score(key, w, gt, replay=False)
        self.assertEqual(len(rows), 16)
        for r in rows:
            self.assertAlmostEqual(r["center_scale"], 3.)
            self.assertAlmostEqual(r["outer"], 0.)
            self.assertAlmostEqual(r["angle"], 0.)
        w["R-T"]["T_wc"][w["R-T"]["frame_idxs"].index(220), 0, 3] -= 3
        altered = {r["method"]: r for r in report.score(key, w, gt, False)}
        self.assertNotAlmostEqual(altered["both_pair"]["own_scale"], altered["A"]["own_scale"])
        self.assertGreater(altered["both_pair"]["outer"], 0.)
        self.assertAlmostEqual(altered["both_pair"]["center_scale"], 3.)
        self.assertAlmostEqual(altered["A"]["outer"], 0.)

    def test_w15_cache_replay_and_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            history = root / "w15"
            history.mkdir()
            rows, plan = [], {}
            for (_, b), clips in w15.batches().items():
                for c in clips:
                    k = c["key"]
                    ids = inf.window_ids(k[3])
                    frames = {i: dict(path=f"{i}.png", sha256="x")
                              for i in {i for seq in ids.values() for i in seq}}
                    rows.append(dict(**server.identity(k, b), frames=frames, windows=ids))
                    plan[k] = frames
            server.atomic_json(history / "windows.json", rows)
            (history / "frozen.csv").write_bytes(b"mock")
            old = dict(protocol="W15", commit=server.SOURCE, gpu="mock", torch="mock", cuda="mock",
                       weights="mock", vggt_source="mock", preflight_only=False,
                       windows_sha256=server.file_sha256(history / "windows.json"),
                       frozen_sha256=sha(b"mock"), validation_gt=dict.fromkeys(w15.DATES, "mock"))
            version = server.cache_version(old)
            server.atomic_json(history / "run.json", dict(old, cache_version=version))
            def fake(runner, paths, baseline):
                data = dict(T_wc=track([int(Path(p).stem) for p in paths]))
                if baseline:
                    data.update(tokens=np.ones((8, 4)), depth_conf=np.ones(8), world_conf=np.ones(8))
                return data
            with patch.object(inf, "capture", side_effect=fake):
                inf.infer_windows(plan, root, root / "cache" / version, None, version, ref.OLD_NAMES, "test")
            with patch.object(server, "FROZEN", sha(b"mock")):
                results, _ = server.replay_inputs(history)
                self.assertEqual(sum(len(w) for w in results.values()), 300)
                gt = dict.fromkeys(w15.DATES, track(list(range(3921))))
                with patch.object(report, "REPLAY", dict.fromkeys(report.REPLAY, (0., 0.))):
                    name = report.generate(root, results, gt, dict(stage="replay", commit="mock"))
                self.assertEqual(name, "W16_REPLAY.md")
                (history / "windows.json").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "archive mismatch"):
                    server.replay_inputs(history)

    def test_independent_plan_and_short_timeline(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            with patch.object(server, "image_timeline", return_value=list(range(3921))), \
                    patch.object(server, "file_sha256", return_value="test"):
                with self.assertRaisesRegex(ValueError, "digest"):
                    server.new_plan(root, root, False)
            with patch.object(server, "image_timeline", return_value=list(range(3920))), \
                    patch.object(server, "file_sha256", return_value="test"):
                with self.assertRaisesRegex(ValueError, "short timeline"):
                    server.new_plan(root, root, False)
            self.assertTrue(set(server.DATES).isdisjoint(w15.DATES))

    def test_date_level_influence(self):
        dates = [f"d{i}" for i in range(6) for _ in range(10)]
        d = np.zeros(60)
        d[0] = -6.
        r = report.compare(d, dates)
        self.assertAlmostEqual(r["delta"], -.1)
        self.assertAlmostEqual(r["drop_clip"], 0.)
        self.assertAlmostEqual(r["drop_date"], 0.)
        self.assertEqual(r["wins"], 1)

    def test_synthetic_end_to_end(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(StringIO()):
            root = Path(td)
            fake_paths = sorted(f"{s}/camera/{base+20*i}.png" for s in server.DATES
                                for base in range(1000,3701,300) for i in range(12))
            with patch.object(server, "image_timeline", return_value=list(range(3921))), \
                    patch.object(server, "file_sha256", return_value="test"), \
                    patch.object(server, "PATH_DIGEST", sha("\n".join(fake_paths).encode())):
                plan, gt, missing = server.new_plan(root, root, False)
            self.assertEqual(len(missing), 720)
            def fake(runner, paths, baseline):
                return dict(T_wc=track([int(Path(p).stem) for p in paths]))
            with patch.object(inf, "capture", side_effect=fake):
                results, stats = server.infer(plan, root, root / "cache", None, "test")
            self.assertEqual(len(stats), 660)
            self.assertEqual(len(results), 60)
            _, resumed = server.infer(plan, root, root / "cache", None, "test")
            self.assertEqual(sum(r["hit"] for r in resumed), 660)
            meta = dict(commit="test", stage="validate", gpu="fake", wall_sec=0., peak_mib=0., reused=0)
            truth = dict.fromkeys(server.DATES, track(list(range(3921))))
            report.generate(root, results, truth, meta)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["metrics"]), 16)
            self.assertEqual(summary["clips"], 60)
            self.assertIn("both_pair", (root / "W16_RESULT.md").read_text(encoding="utf-8"))

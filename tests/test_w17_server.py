"""W17 synthetic server tests. Never download data or load real weights."""
import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import w16_server as old
from scripts import w17_server as server
from scripts import w17_graph as graph
from scripts import w17_report as report
from scripts.w13_server import sha


def poses(ids):
    x = np.asarray(ids) / 20.
    T = np.tile(np.eye(4), (len(x), 1, 1))
    T[:, 0, 3] = x
    T[:, 1, 3] = np.sin(x*.1)
    T[:, 2, 3] = .01*x**2
    return T


def synthetic_plan(root):
    times = range(2200)
    names = [f"{seq}/camera/{i}.png" for seq in server.DATES for i in graph.NODES]
    digest = sha("\n".join(sorted(names)).encode())
    for seq in server.DATES:
        f = root / seq / "applanix/camera_poses.csv"
        f.parent.mkdir(parents=True)
        f.write_text("GPSTime\n"+"".join(f"{i}\n" for i in times))
    return digest


def archive(old_dir):
    server.atomic_json(old_dir/"run.json", dict(commit=server.SOURCE, protocol="W16", stage="validate"))
    rows = [dict(seq=s, base=1000+300*i, method=k, stride=20, rpe=report.OLD.get(k, 1.),
                 path_m=12, center=.5, ate=.6, rot=.02)
            for s in old.DATES for i in range(10) for k, _, _ in old.ref.methods(False)]
    server.write_table(old_dir/"clips.csv", rows)
    return rows


class TestServer(unittest.TestCase):
    def test_dates_and_manifest_guard(self):
        self.assertTrue(set(server.DATES).isdisjoint(old.DATES+tuple(old.w15.DATES)))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            synthetic_plan(root)
            with self.assertRaisesRegex(ValueError, "digest"):
                server.new_plan(root, root, False)

    def test_archive_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = archive(root)
            report.replay(root, root, old.DATES, "test")
            self.assertIn("center_pair", (root/"W17_REPLAY.md").read_text(encoding="utf-8"))
            rows[-1] = rows[0]
            server.write_table(root/"clips.csv", rows)
            with self.assertRaises(ValueError):
                report.replay(root, root, old.DATES, "test")

    def test_single_alignment_penalizes_late_scale_drift(self):
        gt = poses(range(2181))
        sample = gt[list(graph.NODES)]
        edges = np.linalg.inv(sample[:-1]) @ sample[1:]
        good = report.long_metrics(edges, gt)
        self.assertLess(good["rpe"], 1e-8)
        edges[30:, :3, 3] *= 2.
        bad = report.long_metrics(edges, gt)
        self.assertGreater(bad["rpe"], .1)
        self.assertGreater(bad["ate"], 1.)
        self.assertGreater(bad["length_rpe"], .1)

    def test_short_block_matches_w16_scoring(self):
        b = graph.BASES[4]
        gt = poses(range(2181))
        windows = {}
        rng = np.random.RandomState(17)
        for k, ids in old.ref.orders(b).items():
            T = poses(ids)
            T[:, :3, 3] += rng.normal(size=(8, 3))*.2
            windows[k] = dict(frame_idxs=ids, T_wc=T)
        expected = {r["method"]: r for r in old.report.score(("seq", 1, 20, b), windows, gt, False)}
        arrays = {f"seq_{b}_positions": windows["C"]["T_wc"][:, :3, 3]}
        diag = {}
        for name in graph.SHORT:
            order, _, mode = name.partition("_")
            arrays[f"seq_{b}_{name}"], diag[f"{b}_{name}"] = old.ref.fuse(windows, order, mode or "legacy", b)
        rows = list(report.short_metrics(arrays, "seq", b, gt, diag))
        self.assertEqual(len(rows), 6)
        for r in rows:
            for k in ("rpe", "ate", "rot", "center", "path_m", "scale_H", "scale_T"):
                self.assertAlmostEqual(r[k], expected[r["method"]][k], places=10)

    def test_decisions_do_not_ignore_tail_or_concentrated_gains(self):
        def pair(a, b):
            return dict(method=a, control=b, wins=5, delta=-.1, drop_date=-.05, center=-.02, length_rpe=-.04)

        metrics = {n: dict(ate=1., worst=.3, severe=2, extra_components=0) for n in graph.LONG}
        p = graph.PRIMARY
        metrics[p].update(ate=.9, worst=.1, severe=1)
        lc, sc = ([pair(*r) for r in pairs] for pairs in (report.LONG_PAIRS, report.SHORT_PAIRS))
        self.assertTrue(all(report.decisions(metrics, lc, sc).values()))
        metrics[p]["worst"] = .4
        self.assertFalse(report.decisions(metrics, lc, sc)["scale"])
        lc[0]["drop_date"] = .01
        self.assertFalse(report.decisions(metrics, lc, sc)["overall"])
        metrics[p]["extra_components"] = 1
        self.assertFalse(report.decisions(metrics, lc, sc)["reference"])

    def test_simulated_pipeline_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            out = root/"results"
            out.mkdir()
            digest = synthetic_plan(root)
            with patch.object(server, "PATH_DIGEST", digest):
                plan, gt_hash, missing = server.new_plan(root, out, False)
            self.assertEqual(len(missing), 360)
            for mapping in plan.values():
                for v in mapping.values():
                    v["sha256"] = "test"
            server.atomic_json(out/"images.json", plan)

            def fake(runner, paths, baseline):
                return dict(T_wc=poses([int(Path(p).stem) for p in paths]))

            with patch.object(server.inf, "capture", side_effect=fake) as call:
                args = (plan, root, root/"cache", None, "v")
                data, stats = server.infer(*args)
                self.assertEqual(call.call_count, 486)
                _, reused = server.infer(*args)
                self.assertEqual(sum(r["hit"] for r in reused), 486)
                plan[server.DATES[0]][1000]["sha256"] = "changed"
                _, changed = server.infer(*args)
                self.assertEqual(sum(1-r["hit"] for r in changed), 3)
            server.write_table(out/"timing.csv", stats)
            meta = dict(protocol="W17", stage="validate", commit="test", gt=gt_hash,
                        manifest_sha256=server.file_sha256(out/"manifest.json"),
                        images_sha256=server.file_sha256(out/"images.json"), paths_sha256=digest,
                        gpu="synthetic", peak_mib=0., reused=0, wall_sec=0.)
            server.freeze(data, out, meta)
            truth = dict.fromkeys(server.DATES, poses(range(2181)))
            report.generate(out, truth, meta)
            with patch.object(server, "PATH_DIGEST", digest):
                server.verify(out, "test")
            summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
            self.assertLess(summary["long"]["center_graph"]["rpe"], 1e-8)
            self.assertFalse(any(summary["gates"].values()))
            with (out/"long.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 54)
            (out/"predictions.npz").write_bytes(b"corrupted")
            with patch.object(server, "PATH_DIGEST", digest), self.assertRaisesRegex(ValueError, "predictions"):
                server.verify(out, "test")

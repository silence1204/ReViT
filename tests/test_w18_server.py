"""W18 negative controls, old-archive checks and synthetic server pipeline."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from infer.cache import file_sha256
from scripts import w17_graph as graph
from scripts import w17_server as old
from scripts import w18_reference as ref
from scripts import w18_report as report
from scripts import w18_server as server
from scripts.w13_server import sha


def poses(ids):
    t = np.array(ids)/20.
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, 0, 3] = t
    T[:, 1, 3] = np.sin(t)
    T[:, 2, 3] = np.cos(t*.2)
    return T


def timelines(root, dates):
    gt = {}
    for s in dates:
        path = root/s/"applanix/camera_poses.csv"
        path.parent.mkdir(parents=True)
        path.write_text("GPSTime\n"+"".join(f"{i}\n" for i in range(5181)))
        gt[s] = file_sha256(path)
    return gt


def args(root, stage):
    return SimpleNamespace(out_dir=root/"out", boreas_root=root, stage=stage,
                           w17_dir=root/"history", fetch=False, gpu=0)


class TestServer(unittest.TestCase):
    def test_manifest_rejects_changed_paths(self):
        self.assertEqual(len(set(server.DATES)), 6)
        self.assertTrue(set(server.DATES).isdisjoint(old.DATES))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            timelines(root, server.DATES)
            with self.assertRaisesRegex(ValueError, "digest"):
                server.new_plan(root, root, False)

    def test_group_means_are_per_date(self):
        rows = [dict(seq=s, method=m, **dict.fromkeys(report.FIELDS, float(i)))
                for s in server.DATES for i, m in enumerate(ref.SCHEDULES)]
        _, contrasts, data = report.analyze(rows, server.DATES, False)
        self.assertEqual(data[server.DATES[0], "middle"]["rpe"], 3.5)
        self.assertEqual(len(contrasts), len(report.PAIRS))
        self.assertAlmostEqual(contrasts[0]["delta"], 3.)
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            report.analyze(rows, server.DATES, False)

    def test_gates_distinguish_average_tail_and_disconnected_tracks(self):
        c = [dict(method=a, control=b, wins=5, delta=-.3, drop_date=-.2, ate=-.1,
                  length_rpe=-.2, drift_pct=-.1, worst=.05) for a, b in report.PAIRS]
        info = {s: {m: dict(extra_components=0) for m in ref.SCHEDULES} for s in server.DATES}
        self.assertTrue(all(report.decisions(c, info).values()))
        c[0]["worst"] = .11
        self.assertFalse(report.decisions(c, info)["tail"])
        self.assertTrue(report.decisions(c, info)["replicate"])
        c[0]["drop_date"] = .01
        self.assertFalse(report.decisions(c, info)["replicate"])
        info[server.DATES[0]]["shift20"]["extra_components"] = 1
        self.assertFalse(report.decisions(c, info)["shared"])

    def test_pinned_replay_and_wrong_archive(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            cfg = args(root, "replay")
            folder = cfg.w17_dir
            folder.mkdir()
            gt = timelines(root, old.DATES)
            target = poses(graph.NODES)
            edges = np.linalg.inv(target[:-1]) @ target[1:]
            path = folder/"predictions.npz"
            np.savez(path, **{f"{s}_{m}": edges for s in old.DATES for m in graph.LONG})
            digest = file_sha256(path)
            old.atomic_json(folder/"run.json", dict(protocol="W17", stage="validate", commit=server.SOURCE,
                                                     predictions_sha256=digest, gt=gt))
            with self.assertRaisesRegex(ValueError, "archive"):
                server.run(cfg)
            with patch.object(server, "PREDICTIONS", digest), patch.object(server, "load_camera_poses",
                    return_value=(None, poses(range(2181)))), patch.object(report, "ARCHIVE",
                    dict.fromkeys(graph.LONG, (0., 0.))):
                out = server.run(cfg)
                self.assertTrue((out/"W18_REPLAY.md").is_file())
                path.write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "archive"):
                    server.run(cfg)

    def test_preflight_infer_cache_freeze_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            gt = timelines(root, server.DATES)
            names = sorted(f"{s}/camera/{i}.png" for s in gt for i in ref.NODES)
            digest = sha("\n".join(names).encode())

            def fake(runner, paths, baseline):
                return dict(T_wc=poses([int(Path(p).stem) for p in paths]))

            def gpu(cfg, plan, missing, root, out, meta, predict):
                self.assertEqual(len(missing), 360)
                for frames in plan.values():
                    for record in frames.values():
                        record["sha256"] = "synthetic"
                old.atomic_json(out/"images.json", plan)
                meta.update(gpu="fake", peak_mib=0., wall_sec=0., reused=0,
                            images_sha256=file_sha256(out/"images.json"))
                with patch.object(old.inf, "capture", side_effect=fake) as calls:
                    data, stats = predict(plan, root, root/"cache", None, "v")
                    _, again = predict(plan, root, root/"cache", None, "v")
                    self.assertEqual(calls.call_count, 1296)
                    self.assertEqual(sum(r["hit"] for r in again), 1296)
                old.write_table(out/"timing.csv", stats)
                return data

            def truth(path):
                self.assertEqual(len(list((root/"out").glob("*/predictions.npz"))), 1)
                return None, poses(range(5181))

            with patch.object(server, "PATH_DIGEST", digest), patch.object(server, "provenance",
                    return_value=dict(gt=gt, commit="test")), patch.object(server, "revision",
                    return_value="test"), patch.object(old, "gpu_stage", side_effect=gpu), patch.object(
                    server, "load_camera_poses", side_effect=truth):
                pre = server.run(args(root, "preflight"))
                out = server.run(args(root, "validate"))
                self.assertEqual((pre/"manifest.json").read_bytes(), (out/"manifest.json").read_bytes())
                summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
                self.assertLess(summary["metrics"]["s3"]["rpe"], 1e-8)
                self.assertFalse(any(summary["gates"].values()))
                with (out/"tracks.csv").open("a") as f:
                    f.write("bad,row\n")
                with self.assertRaisesRegex(ValueError, "tracks.csv"):
                    server.verify(out, "test")

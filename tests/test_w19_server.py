"""CPU-only W19 archive integration with generated pose tensors."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import w17_graph as graph
from scripts import w17_server as w17
from scripts import w18_server as w18
from scripts import w19_archive as archive
from scripts import w19_server as server
from scripts.w13_server import sha


def track(ids):
    t = np.array(ids)/20.
    poses = np.tile(np.eye(4), (len(ids), 1, 1))
    poses[:, 0, 3] = t
    poses[:, 1, 3] = np.sin(t*.1)
    poses[:, 2, 3] = np.cos(t*.05)
    return poses


def fake_capture(runner, paths, baseline):
    return dict(T_wc=track([int(Path(p).stem) for p in paths]))


def fixture(folder, label):
    folder.mkdir(parents=True)
    source = w17 if label == "W17" else w18
    nodes = archive.NODES[label]
    plan = {s: {i: dict(path=f"{s}/camera/{i}.png", sha256="image") for i in nodes} for s in source.DATES}
    w17.atomic_json(folder/"images.json", plan)
    meta = dict(commit="test", protocol=label, stage="validate", gt=dict.fromkeys(source.DATES, "gt"),
                paths_sha256="test", images_sha256=w17.file_sha256(folder/"images.json"),
                weights="weights", gpu="mock", torch="test", vggt_source="mock", cuda=None)
    ver = meta["cache_version"] = archive.cache_version(meta)
    with patch.object(w17.inf, "capture", side_effect=fake_capture):
        source.infer(plan, folder, folder.parent/"cache"/ver, None, ver)
    P = track(nodes)
    edges = np.linalg.inv(P[:-1]) @ P[1:]
    names = archive.ORIGINAL.values() if label == "W17" else archive.ref.SLOTS
    np.savez(folder/"predictions.npz", **{f"{s}_{n}": edges for s in source.DATES for n in names})
    meta["predictions_sha256"] = w17.file_sha256(folder/"predictions.npz")
    w17.atomic_json(folder/"run.json", meta)
    return ("test", meta["predictions_sha256"], "test", source.DATES)


class TestArchives(unittest.TestCase):
    def test_read_only_signature_and_wrong_order(self):
        ids = list(graph.NODES[:8])
        mapping = {str(i): dict(path=str(i), sha256="test") for i in ids}
        signature = sha(json.dumps(["v", "k", ids, list(mapping.values())], sort_keys=True).encode())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"k.npz"
            np.savez(path, signature=signature, T_wc=track(ids))
            before = path.read_bytes()
            w = archive.read_window(path, "v", "k", ids, mapping)
            self.assertEqual(w["frame_idxs"], ids)
            with self.assertRaisesRegex(ValueError, "signature"):
                archive.read_window(path, "v", "k", ids[::-1], mapping)
            with self.assertRaisesRegex(ValueError, "Missing"):
                archive.read_window(path.with_suffix(".other"), "v", "k", ids, mapping)
            self.assertEqual(before, path.read_bytes())

    def test_means_guard(self):
        rows = [dict(method=n, rpe=r, ate=a) for n, (r, a) in server.EXPECTED["W18"].items()
                for _ in range(6)]
        server.check_means("W18", rows)
        rows[-1]["ate"] += .1
        with self.assertRaisesRegex(ValueError, "Mean mismatch"):
            server.check_means("W18", rows)

    def test_full_replay_and_target_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            cfg = SimpleNamespace(out_dir=root/"out", boreas_root=root, w17_dir=root/"w17"/"run",
                                  w18_dir=root/"w18"/"run")
            pins = {label: fixture(folder, label) for label, folder in
                    (("W17", cfg.w17_dir), ("W18", cfg.w18_dir))}
            zero = {k: dict.fromkeys(m, (0.,0.)) for k, m in server.EXPECTED.items()}
            reads = []

            def truth(folder, digests):
                if set(digests) == set(w18.DATES):
                    self.assertEqual(reads, ["W17"])
                    self.assertEqual(len(list(cfg.out_dir.glob("*/transfer.npz"))), 1)
                    self.assertEqual(len(list(cfg.out_dir.glob("*/calibration.json"))), 1)
                    reads.append("W18")
                else:
                    self.assertFalse(list(cfg.out_dir.glob("*/transfer.npz")))
                    reads.append("W17")
                return dict.fromkeys(digests, track(range(5181)))

            with patch.object(archive, "PINS", pins), patch.object(server, "EXPECTED", zero), patch.object(
                    w18, "load_truth", side_effect=truth), patch.object(w18, "revision", return_value="test"):
                out = server.run(cfg)
                self.assertEqual(reads, ["W17", "W18"])
                data = json.loads((out/"summary.json").read_text(encoding="utf-8"))
                self.assertEqual(data["W18"]["matched"]["pairs"], 6*27*7)
                self.assertLess(abs(data["W18"]["split"]["rms"]["total"]), 1e-8)
                self.assertLess(data["W18"]["transfer"]["s3"]["corrected"], 1e-8)
                self.assertLess(abs(data["W17"]["graph_deltas"]["huber"]), 1e-8)
                self.assertIn("W17", (out/"W19_RESULT.md").read_text(encoding="utf-8"))
                (cfg.w18_dir/"predictions.npz").write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "predictions"):
                    archive.inputs(cfg.w18_dir, "W18")

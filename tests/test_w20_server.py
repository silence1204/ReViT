"""No GPUs or real data. Exercise W20 scoring, isolation and all output checks."""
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
from scripts import w20_effects as effects
from scripts import w20_probe as probe
from scripts import w20_server as server


def poses(ids):
    t = np.asarray(ids)/20.
    T = np.tile(np.eye(4), (len(ids), 1, 1))
    T[:, 0, 3] = t
    T[:, 1, 3] = np.sin(.1*t)
    return T


def fake(runner, paths, name):
    ids = [int(Path(p).stem) for p in paths]
    return dict(T_wc=poses(ids), mass=np.full((4, 8, 8, 3), 1./24),
                tokens=np.tile(np.eye(8), (4, 1, 1)))


def fixture(root, cfg):
    pins = {}
    model = dict(commit="test", weights="weights", vggt_source="code", gt={})
    for batch, folder in (("W17", cfg.w17_dir), ("W18", cfg.w18_dir)):
        folder.mkdir()
        nodes = archive.NODES[batch]
        dates = archive.PINS[batch][3]
        images, frozen, paths = {}, {}, []
        for seq in dates:
            timeline = root/seq/"applanix/camera_poses.csv"
            timeline.parent.mkdir(parents=True)
            timeline.write_text("GPSTime\n"+"".join(f"{i}\n" for i in range(5181)))
            model["gt"][seq] = server.file_sha256(timeline)
            (root/seq/"camera").mkdir()
            images[seq] = {}
            for i in nodes:
                rel = f"{seq}/camera/{i}.png"
                paths.append(rel)
                (root/rel).write_bytes(b"synthetic")
                images[seq][i] = dict(path=rel, sha256=server.file_sha256(root/rel))
            P = poses(nodes)
            edges = np.linalg.inv(P[:-1]) @ P[1:]
            for name in ("s0", "s3"):
                key = archive.ORIGINAL[name] if batch == "W17" else name
                frozen[f"{seq}_{key}"] = edges
        np.savez(folder/"predictions.npz", **frozen)
        server.atomic_json(folder/"images.json", images)
        digest = server.file_sha256(folder/"predictions.npz")
        path_hash = server.sha("\n".join(sorted(paths)).encode())
        pins[batch] = ("historical", digest, path_hash, dates)
        server.atomic_json(folder/"run.json", dict(protocol=batch, stage="validate", commit="historical",
            paths_sha256=path_hash, images_sha256=server.file_sha256(folder/"images.json"),
            predictions_sha256=digest, gt={s: model["gt"][s] for s in dates},
            weights=model["weights"], vggt_source=model["vggt_source"]))
    return pins, model


class TestAnalysis(unittest.TestCase):
    def test_factorial_effects_allow_negative_contributions(self):
        r = effects.factorial(dict(s0=6, cam=7, reg=3, both=3))
        self.assertEqual(r, dict(camera=-.5, register=3.5, total=3., synergy=1.))

    def test_risk_screen_excludes_one_day_gains_and_unreproduced_controls(self):
        test = server.report.risk_screen
        pairs = [(.6, .5)]*6
        self.assertTrue(test(pairs, True)["passed"])
        self.assertFalse(test(pairs, False)["passed"])
        self.assertFalse(test(pairs[:5], True)["passed"])
        unstable = [(.51,.50)]*4 + [(.1,.5),(.9,.3)]
        self.assertFalse(test(unstable, True)["passed"])

    def test_tied_ranks_and_undefined_correlations(self):
        self.assertAlmostEqual(effects.spearman([1,2,2,3], [10,4,4,1]), -1.)
        self.assertIsNone(effects.spearman([1,1,1], [1,2,3]))
        self.assertIsNone(effects.spearman([], []))

    def test_shared_features_ignore_nonoverlap(self):
        paths = [str(k) for k in range(10)]
        a = dict(frame_idxs=list(range(8)), **fake(None, paths[:8], "s0"))
        b = dict(frame_idxs=list(range(2, 10)), **fake(None, paths[2:], "s0"))
        a["tokens"][:, :2] = 1.
        r = effects.risk(a, b, .05)
        self.assertEqual((r["mad"], r["token18"], r["attention18"]), (.05, 0., 0.))
        b["tokens"][2, 1] = b["tokens"][2, 0]
        b["mass"][2, 0, 0, 0] += .02
        b["mass"][2, 0, 7, 0] -= .02
        r = effects.risk(a, b, .05)
        self.assertAlmostEqual(r["token18"], 1/15)
        self.assertAlmostEqual(r["attention18"], .02/6)
        b["frame_idxs"].reverse()
        with self.assertRaisesRegex(ValueError, "overlap"):
            effects.risk(a, b, .05)

    def test_cache_signature_changes_and_bad_mass(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"w.npz"
            def predict():
                return fake(None, list(map(str, range(8))), "s0")
            self.assertFalse(probe.cached(p, "a", predict)[1])
            self.assertTrue(probe.cached(p, "a", predict)[1])
            self.assertFalse(probe.cached(p, "b", predict)[1])
            p.write_bytes(b"broken")
            self.assertFalse(probe.cached(p, "b", predict)[1])
            bad = predict()
            bad["mass"][0] = 0.
            self.assertFalse(probe.valid(bad))

    def test_smoke_detects_probe_effect(self):
        records = {b: dict(batch=b, frames=[dict(path=str(i)) for i in range(8)]) for b in archive.PINS}
        with patch.object(probe, "capture", side_effect=fake), patch.object(probe, "plain",
                return_value=poses(range(8))+.1):
            with self.assertRaisesRegex(ValueError, "Passive readout"):
                server.smoke(None, Path("."), records)

    def test_end_to_end_with_mocked_network(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            cfg = SimpleNamespace(out_dir=root/"out", stage="preflight", w17_dir=root/"history17",
                                  w18_dir=root/"history18", boreas_root=root)
            pins, model = fixture(root, cfg)

            def gpu(args, records, src, out, meta):
                with patch.object(probe, "capture", side_effect=fake) as called:
                    hits = server.infer(records, src, root/"cache", None, "ver", out)
                    self.assertEqual(called.call_count, 1944)
                meta.update(smoke=[dict(max_abs=0.)]*4, reused=hits, gpu="mock", peak_mib=0., wall_sec=0.)

            def truth(src, digests):
                out, = list(cfg.out_dir.glob("*/predictions.npz"))
                self.assertTrue((out.parent/"signals.json").is_file())
                self.assertTrue(json.loads((out.parent/"run.json").read_text())["frozen"])
                return dict.fromkeys(digests, poses(range(5181)))

            with patch.object(archive, "PINS", pins), patch.object(server, "provenance", return_value=model), \
                    patch.object(server, "gpu", side_effect=gpu), patch.object(server.old, "load_truth", side_effect=truth):
                first = server.run(cfg)
                cfg.stage = "validate"
                out = server.run(cfg)
                self.assertEqual((first/"manifest.json").read_bytes(), (out/"manifest.json").read_bytes())
                summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
                self.assertFalse(summary["W18"]["control_ok"])
                self.assertLess(summary["W17"]["metrics"]["s3"]["rpe"], 1e-7)
                meta = json.loads((out/"run.json").read_text())
                (out/"links.csv").write_text("seq,method,link\n")
                with self.assertRaisesRegex(ValueError, "links"):
                    server.verify(out, meta)
                sample = root/archive.PINS["W18"][3][0]/"camera/4000.png"
                sample.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Unexpected image"):
                    server.run(cfg)

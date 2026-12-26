"""Budget and leakage regression checks. No model weights or image files required."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import w12_policy as p
from scripts import w12_server as server


def batch(seq):
    result = []
    for i in range(5):
        clip = dict(key=(seq, i * 4, 20, 1000 + 300 * i), date=seq, batch_id=0,
                    A=1., H=1.1, T=0.9, gain_H=-0.1, gain_T=0.1)
        clip.update({"S-H": 1.03, "S-T": 0.97})
        clip["secondary"] = {a: dict(rot_deg=1., fixed_scale_m=clip[a], ate_m=1.)
                             for a in ("A", "H", "T", "S-H", "S-T")}
        for s in p.SIDES:
            for field in p.SIGNALS:
                clip[f"{field}_{s}"] = 1.
        result.append(clip)
    return result


class TestW12(unittest.TestCase):
    def test_constant_signals_and_ties(self):
        train = batch("a")
        target = [p.visible(c) for c in reversed(batch("b"))]
        model = p.fit(train)
        choices, scores = p.choose(target, model)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(choices, {c["key"]: "T" for c in batch("b")[:3]})
        model["coef"] = [0.] * len(model["columns"])
        self.assertEqual(p.choose(target, model)[0], {key: "H" for key in choices})
        self.assertEqual(p.choose(target, model, 0)[0], {})
        with self.assertRaises(ValueError):
            p.choose(target, model, 6)

    def test_target_labels_cannot_change_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            train, target = batch("a"), batch("b")
            rows = p.plan(train, [p.visible(c) for c in target], out)
            for c in target:
                c.update(gain_H=1000., risk_T=1e6, A=500., T=0., H=-20.)
            self.assertEqual(rows, p.plan(train, target, out))
            with self.assertRaises(ValueError):
                p.plan(train, train, out)
            with self.assertRaises(ValueError):
                p.plan(train, target[:-1], out)
            target[0]["world_conf_T"] = np.nan
            with self.assertRaises(ValueError):
                p.plan(train, target, out)

    def test_matched_scale_and_drop_without_replacement(self):
        target = batch("b")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            rows = p.plan(batch("a"), target, out)
            self.assertEqual([r["matched_scale"] for r in rows], ["S-T"] * 3 + ["A"] * 2)
            summary = p.evaluate(target, rows, out)
            metrics = {r["policy"]: r for r in summary["overall"]}
            self.assertAlmostEqual(metrics["gain_rank"]["mean_m"], .94)
            self.assertEqual(metrics["matched_scale"]["calls"], 0)
            self.assertEqual(metrics["gain_rank"]["calls"], 3)
            with (out / "metrics.csv").open(newline="") as f:
                drop = [r for r in csv.DictReader(f)
                        if r["scope"] == "drop_max" and r["policy"] == "gain_rank"]
            self.assertEqual((drop[0]["n"], drop[0]["calls"]), ("4", "2"))

    def test_new_timeline_and_short_sequence(self):
        with patch.object(server, "image_timeline", return_value=list(range(12421))):
            src, paths = server.sources_and_images(None)
        self.assertEqual((len(src), len(paths)), (30, 480))
        bases = sorted(s["frame_idxs"][0] for s in src if s["seq"] == p.DEV_SEQS[0])
        self.assertEqual(bases, list(range(9500, 12500, 300)))
        self.assertGreater(min(bases), max(p.BASES[2]) + 220)
        with patch.object(server, "image_timeline", return_value=list(range(12420))):
            with self.assertRaises(ValueError):
                server.sources_and_images(None)

    def test_server_replay_reproduces_archived_controls(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            p.historical(out)
            for seq in p.DEV_SEQS:
                model = json.loads((out / seq / "models.json").read_text())["gain_rank"]
                self.assertNotIn(seq, model["train_dates"])
                self.assertEqual(model["n_train"], 30)
            for name, expected in (("w9", (.526990, .530459, .522511)),
                                   ("w11", (.619582, .583366, .614274))):
                summary = json.loads((out / name / "summary.json").read_text())
                rows = {r["policy"]: r for r in summary["overall"]}
                for control, mean in zip(("A", "fixed_T", "low_confidence"), expected):
                    self.assertAlmostEqual(rows[control]["mean_m"], mean, delta=1e-6)


if __name__ == "__main__":
    unittest.main()

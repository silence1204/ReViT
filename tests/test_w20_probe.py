"""Tiny synthetic inputs through VGGT's own attention implementation. No pretrained model."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"vggt_repo"))
from vggt.layers.block import Block
from vggt.layers.rope import RotaryPositionEmbedding2D
from scripts import w20_probe as probe


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_start_idx = 5
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, 16))
        self.register_token = nn.Parameter(torch.randn(1, 2, 4, 16))
        self.rope = RotaryPositionEmbedding2D()
        self.frame_blocks = nn.ModuleList([Block(16, 2, qk_norm=True, rope=self.rope)])
        self.global_blocks = nn.ModuleList([Block(16, 2, qk_norm=True, rope=self.rope) for _ in range(24)])
        self.patches = torch.randn(8, 2, 16)
        self.fail = False

    def predict(self, paths):
        order = [int(p) for p in paths]
        special = torch.cat([self.camera_token, self.register_token], dim=2)[0]
        x = torch.cat([special[[0]+[1]*7], self.patches[order]], dim=1)
        pos = torch.zeros(8, 7, 2, dtype=torch.long)
        pos[:, -2:] = torch.tensor([[1, 1], [1, 2]])
        x = self.frame_blocks[0](x, pos=pos).reshape(1, 56, 16)
        if self.fail:
            raise RuntimeError("fake error")
        for layer in probe.LAYERS:
            x = self.global_blocks[layer-1](x, pos=pos.reshape(1, 56, 2))
        pose = np.tile(np.eye(4), (8, 1, 1))
        pose[:, :3, 3] = x[0, ::7, :3].detach().numpy()
        return {"T_cw": pose}


class TestIntervention(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(20)
            self.model = Tiny().eval()
        self.runner = SimpleNamespace(model=SimpleNamespace(aggregator=self.model), predict=self.model.predict)

    def test_first_block_changes_only_requested_role(self):
        x = torch.arange(8*7*4).reshape(8, 7, 4)
        saved = x.clone()
        for name, (order, c, r) in probe.MODES.items():
            z = probe.relocate(x, c, r)
            self.assertTrue(torch.equal(z[:, 5:], x[:, 5:]))
            self.assertTrue(torch.equal(z[c, :1], x[0, :1]))
            self.assertTrue(torch.equal(z[r, 1:5], x[0, 1:5]))
            self.assertTrue(torch.equal(x, saved))
            self.assertEqual(sorted(order), list(range(8)))

    def test_real_blocks_are_invariant_after_restoring_roles(self):
        paths = list(map(str, range(8)))
        runs = {k: probe.capture(self.runner, paths, k) for k in probe.MODES}
        for a, b in (("s0", "perm"), ("both", "s3")):
            for key in ("T_wc", "tokens", "mass"):
                np.testing.assert_allclose(runs[a][key], runs[b][key], atol=2e-5, rtol=2e-5)
        self.assertFalse(np.allclose(runs["s0"]["tokens"], runs["cam"]["tokens"]))
        self.assertFalse(np.allclose(runs["s0"]["tokens"], runs["reg"]["tokens"]))
        self.assertEqual(runs["reg"]["mass"].shape, (4, 8, 8, 3))
        np.testing.assert_allclose(runs["reg"]["mass"].sum((2, 3)), 1., atol=1e-6)
        self.assertFalse(self.model.rope._forward_hooks)

    def test_passive_readout_leaves_outputs_and_weights_intact(self):
        paths = list(map(str, range(8)))
        saved = {k: v.clone() for k, v in self.model.state_dict().items()}
        expected = probe.plain(self.runner, paths, "s3")
        actual = probe.capture(self.runner, paths, "s3")["T_wc"]
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(all(torch.equal(v, saved[k]) for k, v in self.model.state_dict().items()))

    def test_hook_cleanup_on_error(self):
        self.model.fail = True
        with self.assertRaisesRegex(RuntimeError, "fake error"):
            probe.capture(self.runner, list(map(str, range(8))), "both")
        for m in self.model.modules():
            self.assertFalse(m._forward_hooks or m._forward_pre_hooks)

    def test_attention_mass_preserves_special_and_patch_groups(self):
        q = torch.zeros(1, 2, 8, 4)
        k = torch.zeros(1, 2, 8*9, 4)
        mass = probe.attention_mass(q, k)
        np.testing.assert_allclose(mass[2, 7], [1/72, 4/72, 4/72], atol=1e-7)

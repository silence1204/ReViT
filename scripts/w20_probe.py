"""Instrument VGGT without patching the model source or changing its weights."""
import os
import zipfile

import numpy as np
import torch

from geometry.pose import inv_se3
from scripts.w13_server import check

LAYERS = (6, 12, 18, 24)  # one-based global block numbers
NATURAL = tuple(range(8))
PERMUTED = (3, 0, 1, 2, 4, 5, 6, 7)
# Input ordering, then INPUT slots that receive the two first-view roles.
MODES = dict(s0=(NATURAL, 0, 0), cam=(NATURAL, 3, 0), reg=(NATURAL, 0, 3),
             both=(NATURAL, 3, 3), s3=(PERMUTED, 0, 0), perm=(PERMUTED, 1, 1))


def relocate(x, camera, registers):
    """Swap initial special tokens between two images. All patch tokens stay put."""
    if not camera and not registers:
        return x
    y = x.clone()
    for slot, positions in ((camera, slice(0, 1)), (registers, slice(1, 5))):
        if slot:
            y[0, positions] = x[slot, positions]
            y[slot, positions] = x[0, positions]
    return y


def attention_mass(q, k):
    """Replay only 8 camera query rows from actual post-RoPE Q,K in float32."""
    check(q.ndim == k.ndim == 4 and q.shape[0] == k.shape[0] == 1 and q.shape[2] == 8
          and k.shape[2] % 8 == 0 and k.shape[2] > 40, "Unexpected query/key layout")
    with torch.autocast(device_type=q.device.type, enabled=False):
        score = (q.float() @ k.float().transpose(-2, -1)) * (q.shape[-1]**-.5)
        probs = score.softmax(-1).mean(1).reshape(8, 8, -1)
        mass = torch.stack([probs[:, :, 0], probs[:, :, 1:5].sum(-1), probs[:, :, 5:].sum(-1)], -1)
    return mass.detach().cpu().numpy().copy()


class Observe:
    """Per-call state. RoPE can be a single module shared by all attention blocks."""
    def __init__(self, agg, mode):
        self.agg = agg
        self.order, self.camera, self.registers = MODES[mode]
        self.handles = []
        self.active = self.query = None
        self.seen = 0
        self.mass, self.tokens = [], []

    def start(self, module, args):
        self.seen += 1
        x = args[0]
        check(self.seen == 1 and x.ndim == 3 and x.shape[0] == 8 and x.shape[1] > 5,
              "Expected eight separate frame sequences before first frame attention")
        role = torch.cat((self.agg.camera_token, self.agg.register_token), dim=2)[0].to(x)
        expected = torch.cat((role[:1], role[1:].expand(7, -1, -1)), dim=0)
        check(torch.equal(x[:, :5], expected), "Initial special tokens differ from expected assignments")
        if self.camera or self.registers:
            return (relocate(x, self.camera, self.registers),)+args[1:]

    def enter(self, module, args):
        check(self.active is None, "Nested global attention")
        self.active = module.rope

    def rotated(self, module, args, tensor):
        if module is not self.active:
            return
        check(tensor.ndim == 4 and tensor.shape[2] % 8 == 0, "Unexpected global RoPE layout")
        if self.query is None:
            self.query = tensor[:, :, ::tensor.shape[2]//8, :].detach().clone()
        else:
            self.mass.append(attention_mass(self.query, tensor))
            self.query = self.active = None

    def output(self, module, args, x):
        check(self.active is None and len(self.mass) == len(self.tokens)+1, "Missing global Q/K readout")
        check(x.ndim == 3 and x.shape[0] == 1 and x.shape[1] % 8 == 0, "Global token shape")
        self.tokens.append(x[0, ::x.shape[1]//8, :].detach().float().cpu().numpy().copy())

    def install(self):
        a = self.agg
        check(not a.training and a.patch_start_idx == 5 and len(a.global_blocks) >= max(LAYERS),
              "Require frozen VGGT with 1 camera, 4 registers, 24 global blocks")
        self.handles.append(a.frame_blocks[0].register_forward_pre_hook(self.start))
        roped = set()
        for layer in LAYERS:
            block = a.global_blocks[layer-1]
            attn = block.attn
            check(isinstance(attn.rope, torch.nn.Module), "Post-RoPE capture is unavailable")
            self.handles.append(attn.register_forward_pre_hook(self.enter))
            if attn.rope not in roped:
                self.handles.append(attn.rope.register_forward_hook(self.rotated))
                roped.add(attn.rope)
            self.handles.append(block.register_forward_hook(self.output))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.query = self.active = None


@torch.no_grad()
def plain(runner, paths, mode):
    check(mode in ("s0", "s3"), "Plain run requires an original order")
    order = MODES[mode][0]
    return inv_se3(runner.predict([paths[i] for i in order])["T_cw"])[np.argsort(order)]


@torch.no_grad()
def capture(runner, paths, mode):
    obs = Observe(runner.model.aggregator, mode)
    try:
        obs.install()
        pose = runner.predict([paths[i] for i in obs.order])["T_cw"]
        check(obs.seen == 1 and len(obs.tokens) == len(LAYERS), "Incomplete layer capture")
        idx = np.argsort(obs.order)
        return dict(T_wc=inv_se3(pose)[idx], tokens=np.stack(obs.tokens)[:, idx],
                    mass=np.stack(obs.mass)[:, idx][:, :, idx])
    finally:
        obs.remove()


def valid(data):
    mass, tokens = data["mass"], data["tokens"]
    return (data["T_wc"].shape == (8, 4, 4) and tokens.ndim == 3 and tokens.shape[:2] == (4, 8)
            and tokens.shape[-1] > 0 and mass.shape == (4, 8, 8, 3) and np.all(mass >= 0)
            and np.allclose(mass.sum((2, 3)), 1., atol=1e-5)
            and all(np.isfinite(t).all() for t in data.values()))


def cached(path, signature, predict):
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as z:
                if str(z["signature"]) == signature:
                    data = {k: z[k] for k in ("T_wc", "tokens", "mass")}
                    if valid(data):
                        return data, True
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
            pass
    data = predict()
    check(valid(data), f"Invalid probe output {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, signature=signature, **data)
    os.replace(tmp, path)
    return data, False

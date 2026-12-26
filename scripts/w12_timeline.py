"""Determine W12 eligibility from GPSTime only, before downloading any images."""
import json
from itertools import product

from scripts import w12_policy as policy
from scripts.w9_action_manifest import (
    ACTION_SPECS, GROUPS, REF_OFFSET, STRIDE, atomic_json, image_timeline,
)
from scripts.w12_policy import NEW_BATCHES, NEW_SEQS

SPAN = 11 * STRIDE


def inspect_timeline(times, seq):
    """Keep CSV row indices intact. Never sort timestamps or truncate a batch."""
    reports = []
    for b in NEW_BATCHES:
        start, end = policy.BASES[b][0], policy.BASES[b][-1] + SPAN
        reasons = []
        if len(times) <= end:
            reasons.append(f"short: need {end + 1} rows, got {len(times)}")
        # Include the entire prefix once, then check through each next batch.
        prev = 0 if b == NEW_BATCHES[0] else policy.BASES[b - 1][-1] + SPAN
        for i in range(prev, min(end, len(times) - 1)):
            if times[i + 1] <= times[i]:
                kind = "duplicate" if times[i + 1] == times[i] else "reversal"
                reasons.append(f"{kind}: frames {i}/{i+1} GPSTime {times[i]}/{times[i+1]}")
                break
        reports.append(dict(seq=seq, batch_id=b, start=start, end=end, rows=len(times),
                            eligible=not reasons, reasons=reasons))
    return reports


def check_history(timelines):
    """Detect truncated or reindexed historical data before interpreting new rows."""
    clips = json.loads((policy.ROOT / "report/w11_frozen30/clips.json").read_text())
    for clip in clips:
        seq = clip["seq"]
        if seq not in NEW_SEQS:
            continue
        for i, stamp in zip(clip["frame_idxs"], clip["timestamps"]):
            if i >= len(timelines[seq]) or stamp != timelines[seq][i]:
                raise ValueError(f"{seq}: W11 reference mismatch at frame {i}. "
                                 "Verify the Boreas root and original camera_poses.csv.")


def build_plan(timelines):
    sources, images, actions = [], set(), []
    for seq, b in product(NEW_SEQS, NEW_BATCHES):
        times = timelines[seq]
        for g, base in zip(GROUPS, policy.BASES[b]):
            idx = [base + i * STRIDE for i in range(12)]
            sources.append(dict(seq=seq, group=g, stride=STRIDE, frame_idxs=idx[:8]))
            images.update(f"{seq}/camera/{times[i]}.png" for i in idx)
            for side, spec in ACTION_SPECS.items():
                frames = [base + i for i in spec["rel_idxs"]]
                stamps = [times[i] for i in frames]
                paths = [f"{seq}/camera/{t}.png" for t in stamps]
                images.update(paths)
                actions.append(dict(seq=seq, group=g, batch_id=b, base_idx=base, stride=STRIDE,
                                    action=side, stage="expand", frame_idxs=frames,
                                    timestamps=stamps, paths_rel=paths, ref_offset=REF_OFFSET,
                                    **{k: spec[k] for k in ("source_offset", "replace_edges",
                                                            "anchor_edges", "target_nodes")}))
    if (len(sources), len(images), len(actions)) != (30, 480, 60):
        raise ValueError("Unexpected image or action count in W12 plan")
    return sources, sorted(images), actions


def preflight(root, out, fetch):
    if fetch:
        from ReViT_prepare_holdout import download
        for seq in NEW_SEQS:
            download(f"{seq}/applanix/camera_poses.csv", root=root)
    timelines = {seq: image_timeline(root, seq) for seq in NEW_SEQS}
    reports = [r for seq, times in timelines.items() for r in inspect_timeline(times, seq)]
    for r in reports:
        reason = "; ".join(r["reasons"]) or "eligible"
        print(f"W12 timeline {r['seq']} rows={r['rows']} batch={r['batch_id']} "
              f"frames={r['start']}..{r['end']} {reason}", flush=True)
    atomic_json(out / "timeline.json", dict(protocol="W12-R1", batches=reports))
    failures = [r for r in reports if not r["eligible"]]
    if failures:
        raise ValueError(f"W12-R1 requires all six batches: {failures}")
    check_history(timelines)
    sources, images, actions = build_plan(timelines)
    atomic_json(out / "actions.json", actions)
    print("W12-R1 preflight OK: 6 batches, 30 clips, 480 images", flush=True)
    return sources, images, timelines

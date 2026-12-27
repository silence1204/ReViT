"""W18 equal-budget schedules. Selection and chain fusion never receive GT."""
from scripts import w17_graph as graph
from scripts.w13_server import check

NODES = tuple(range(4000, 5181, 20))
STARTS = NODES[:-7:2]
PRIMARY = "s3"
SLOTS = tuple(f"s{k}" for k in range(8))


def schedules():
    plans = {n: (k,)*27 for k, n in enumerate(SLOTS)}
    plans.update(center=(3, 0, 4)*9, both=(1, 0, 6)*9)
    groups = dict(middle=("s3", "s4"), ends=("s0", "s7"), flanks=("s1", "s2", "s5", "s6"),
                  shared=[], shifted=[])
    # Windows advance two nodes. A -2 change of local slot keeps the physical
    # reference fixed. Match both marginal slot counts and slots per window.
    for low in (1, 2):
        asc = (low, low+2, low+4)
        for phase in range(3):
            for prefix, group, cycle in (("share", "shared", asc[::-1]), ("shift", "shifted", asc)):
                name = f"{prefix}{low}{phase}"
                plans[name] = (cycle[phase:]+cycle[:phase])*9
                groups[group].append(name)
    return plans, groups


SCHEDULES, GROUPS = schedules()


def order(base, slot):
    ids = list(range(base, base+160, 20))
    return [ids[slot]] + ids[:slot] + ids[slot+1:]


def orders():
    return {b: {str(k): order(b, k) for k in range(8)} for b in STARTS}


def fuse(data, seq, name):
    windows = []
    for b, k in zip(STARTS, SCHEDULES[name]):
        w = data[seq, b][str(k)]
        check(w["frame_idxs"] == order(b, k), f"Incorrect input order {seq}/{b}/{k}")
        windows.append(w)
    edges, info, links = graph.fuse(windows, "chain", nodes=NODES)
    return edges, info, [r for r in links if r["j"]-r["i"] == 1]

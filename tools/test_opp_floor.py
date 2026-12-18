"""Checks for the learner's per-matchup floor (12-07, learner.py --opp-floor /
--floor-since), no game needed (torch: run with the venv's python):

- floor_key: the opponent's character without the skin, and the variation
- a matchup the play moves away from keeps its newest `floor` decisions
  (slots and contents), and without the floor it leaves the buffer
- a write of the same matchup may replace its own floored slot
- the counts kept as the buffer changes equal a recount of the slots
- against an independent model of the buffer (the counts recounted from the
  slots on every write), on random sequences of plain, demonstration and
  online decisions from several matchups: with the floor and without it
  (without it, the old behaviour)
- a buffer where every slot is kept: the write stops, nothing is lost or
  counted
- the learner runs end to end with --opp-floor on recorded runs and logs the
  floor

    python tools/test_opp_floor.py [--runs DIR] [--no-learner]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.learner import Replay, floor_key  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
ap.add_argument("--no-learner", action="store_true")
a = ap.parse_args()


def batch(ids):
    """transitions whose obs carry an id, to see which decision sits where"""
    ids = np.asarray(ids, dtype=np.float32)
    n = len(ids)
    return {"obs": ids[:, None], "next_obs": ids[:, None], "action": np.zeros(n, np.int64),
            "ret": np.zeros(n, np.float32), "disc": np.ones(n, np.float32)}


def recount(r):
    return [int((r.group[:r.cap] == g).sum()) for g in range(len(r.group_count))]


# ---- floor_key
check("floor_key: skin dropped, variation kept", floor_key({"opp_char": "char_triborg_b", "opp_trait": 1}),
      "char_triborg:1")
check("floor_key: no opponent recorded", floor_key({"opp_trait": 1}), None)

# ---- a matchup the play moves away from
for floor in (0, 10):
    r = Replay(1, capacity=100, opp_floor=floor)
    gb, ga = r.group_id("b"), r.group_id("a")
    r.add(batch(range(1000, 1030)), group=gb)        # 30 of matchup b in slots 0-29
    r.add(batch(range(300)), group=ga)               # then 300 of a
    left = sorted(int(x) for x in r.obs[:, 0] if x >= 1000)
    if floor:
        check("floor 10: b keeps its newest 10 decisions", left, list(range(1020, 1030)))
        check("floor 10: counts", (r.group_count, recount(r)), ([10, 90], [10, 90]))
        check("floor 10: floor_kept", r.floor_kept(), (1, 10))
        check("floor 10: everything added counted, buffer full", (r.added, r.n), (330, 100))
    else:
        check("no floor: b has left the buffer", left, [])
        check("no floor: no matchups kept", (r.group_count, int((r.group >= 0).sum())), ([], 0))

r = Replay(1, capacity=100, opp_floor=10)
gb, ga = r.group_id("b"), r.group_id("a")
r.add(batch(range(1000, 1030)), group=gb)
r.add(batch(range(300)), group=ga)
r.add(batch(range(2000, 2005)), group=gb)            # b plays again: 5 new b decisions
left = sorted(int(x) for x in r.obs[:, 0] if x >= 1000)
check("b again: its new decisions go in, it stays at 15 (over the floor until a's writes reach it)",
      (len(left), r.group_count[gb], recount(r)[gb]), (15, 15, 15))
r.add(batch(range(400, 600)), group=ga)              # a again: b back down to 10, its newest
left = sorted(int(x) for x in r.obs[:, 0] if x >= 1000)
check("b down to the floor again, its newest 10 kept", left, list(range(1025, 1030)) + list(range(2000, 2005)))

# ---- an independent model of the buffer
def model(cap, seq, floor, keep_online):
    slots, w = [None] * cap, 0                       # slot: (id, demo, online, group)
    for ident, demo, online, group in seq:
        online = online and keep_online and not demo
        if demo or online or not floor:
            group = -1

        def kept(s):
            if s is None:
                return False
            if s[2] or (s[1] and not demo):
                return True
            return (floor > 0 and s[3] >= 0 and s[3] != group
                    and sum(1 for x in slots if x is not None and x[3] == s[3]) <= floor)

        skipped = 0
        while skipped < cap and kept(slots[w]):
            w, skipped = (w + 1) % cap, skipped + 1
        if skipped >= cap:
            continue
        slots[w] = (ident, demo, online, group)
        w = (w + 1) % cap
    return slots


rng = np.random.default_rng(5)
for trial in range(12):
    cap = int(rng.integers(20, 80))
    floor = [0, 3, 8][trial % 3]
    keep_online = bool(trial % 2)
    r = Replay(1, capacity=cap, keep_online=keep_online, opp_floor=floor)
    gids = [r.group_id(k) for k in "abcd"]
    seq = []
    weights = rng.dirichlet(np.ones(4))
    for i in range(int(rng.integers(cap, 6 * cap))):
        if i % 50 == 0:                               # the play moves to other matchups now and then
            weights = rng.dirichlet(np.ones(4) * 0.5)
        g = int(rng.choice(4, p=weights))
        u = rng.random()
        demo, online = u < 0.05, 0.05 <= u < 0.10
        seq.append((i + 1, demo, online, gids[g] if floor else -1))
    for ident, demo, online, group in seq:            # one decision per write, as the model
        r.add(batch([ident]), demo=demo, online=online, group=group)
    want = model(cap, seq, floor, keep_online)
    got = [None if r.obs[k, 0] == 0 else                # ids start at 1: 0 = never written
           (int(r.obs[k, 0]), bool(r.demo[k]), bool(r.online[k]), int(r.group[k])) for k in range(cap)]
    same = got == want
    counts = r.group_count == recount(r) if floor else r.group_count == []
    check(f"model {trial:2d} (cap {cap}, floor {floor}, kept online {keep_online}, {len(seq)} writes): "
          f"same slots, counts = recount", (same, counts), (True, True))

# ---- every slot kept: the write stops
r = Replay(1, capacity=20, opp_floor=10)
ga, gb, gc = r.group_id("a"), r.group_id("b"), r.group_id("c")
r.add(batch(range(1, 11)), group=ga)
r.add(batch(range(11, 21)), group=gb)
before = (r.obs[:, 0].copy(), r.added, list(r.group_count))
r.add(batch(range(100, 105)), group=gc)             # a and b both at the floor: no room for c
check("all slots kept: nothing written, nothing counted",
      (np.array_equal(r.obs[:, 0], before[0]), r.added, r.group_count), (True, 20, [10, 10, 0]))
r.add(batch([200]), group=ga)                       # a may still replace its own
check("all slots kept: a matchup may replace its own", (int(r.obs[0, 0]), r.group_count), (200, [10, 10, 0]))

# ---- the learner end to end
if not a.no_learner:
    cand = sorted(p.parent for p in a.runs.glob("1207_0[45]*_win*_s*/meta.json"))
    cand = [p for p in cand if any(p.glob("chunk_*.npz"))][:-3]       # the newest may still be written
    if len(cand) < 6:
        print(f"skip the learner check: {len(cand)} runs from 12-07 04:00-05:59 under {a.runs}")
    else:
        tmp = Path(tempfile.mkdtemp(prefix="of_"))
        try:
            pick = cand[:6]
            for p in pick:
                shutil.copytree(p, tmp / "runs" / p.name)
            n = sum(len(np.load(f)["action"]) for p in pick for f in p.glob("chunk_*.npz"))
            cap = max(200, n // 2)
            cmd = [sys.executable, "-m", "mkx.learner", "--runs", str(tmp / "runs"), "--out", str(tmp / "w.npz"),
                   "--extra-features", "--once", "--max-updates", "20", "--min-data", "50", "--capacity", str(cap),
                   "--device", "cpu", "--threads", "2", "--export-every", "1000", "--opp-floor", "100",
                   "--floor-since", "1207_0400"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=ROOT)
            logl = [json.loads(x) for x in (tmp / "learner_log.jsonl").read_text().splitlines()] \
                if (tmp / "learner_log.jsonl").exists() else []
            fl = logl[-1].get("floor") if logl else None
            said = "per-matchup floor 100 decisions (bot runs from 1207_0400 on)" in r.stdout
            print(f"     {len(pick)} runs, {n} decisions, capacity {cap}: floor {fl}")
            check("learner: runs with --opp-floor, says so, logs [matchups, at floor, their slots]",
                  (r.returncode, said, isinstance(fl, list) and len(fl) == 3 and fl[0] >= 2),
                  (0, True, True))
            if r.returncode:
                print(r.stdout[-1500:], r.stderr[-1500:])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)

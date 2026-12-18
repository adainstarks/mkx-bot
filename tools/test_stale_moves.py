"""Checks for the learner's stale moves (12-06, learner.py --stale-moves,
RunLoader(stale=...)), no game or torch needed, on a recorded run:
- no transition of a stale move is left
- the transition before a stale decision is cut (no multi-step return across it)
- every other transition is unchanged (obs, action, reward, frames, next_obs),
  the stale move still showing as the last move in the next state's features
- the learner's stamp rule: a run before a move's stamp loses it, a later one keeps it

    python tools/test_stale_moves.py [--runs DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.actions import action_set  # noqa: E402
from mkx.dataset import RunLoader, read_meta  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
a = ap.parse_args()
macros = [m.name for m in action_set("char_scorpion_a", "Hellfire")]
# finished lockhard runs (the newest may still be being written), the one with the most chunks
cand = [p.parent for p in sorted(a.runs.glob("*_lockhard_s*/meta.json"))[:-4]
        if (read_meta(p.parent) or {}).get("bot") != "human"]
if not cand:
    print(f"skip: no lockhard runs under {a.runs}")
    sys.exit(0)
run = max(cand, key=lambda r: len(list(r.glob("chunk_*.npz"))))
STALE = {"3", "jump_f", "2,1", "b+1,2"}
base = RunLoader(run, macros).poll()
out = RunLoader(run, macros, stale=STALE).poll()
idx = np.array([macros.index(n) for n in STALE])
st = np.isin(base["action"], idx)
n = len(base["action"])
print(f"     {run.name}: {n} transitions, {int(st.sum())} of them stale moves")
check("some stale decisions to test on", st.sum() >= 3, int(st.sum()))
check("no stale move left", not np.isin(out["action"], idx).any())
keep = ~st
check("the rest kept, in order", len(out["action"]) == int(keep.sum())
      and np.array_equal(out["action"], base["action"][keep]), (len(out["action"]), int(keep.sum())))
same = all(np.array_equal(out[k], base[k][keep]) for k in ("obs", "reward", "frames", "next_obs"))
check("obs, reward, frames, next_obs unchanged", same)
nxt = np.zeros(n, dtype=bool)
nxt[:-1] = st[1:] & ~base["cut"][:-1]
want = (base["cut"] | nxt)[keep]
check("cut before every stale decision, else as before", np.array_equal(out["cut"][:-1], want[:-1]),
      (int(out["cut"].sum()), int(want.sum())))
check("... and some newly cut", int(want.sum()) > int(base["cut"][keep].sum()))

# the learner's stamp rule (same expression as learner.py)
table = {"3": "1206_0358", "jump_f": "1206_0502"}
rule = lambda name: {m for m, s in table.items() if name[:len(s)] < s}
check("run before both stamps: both stale", rule("1205_220000_h6on_s1") == {"3", "jump_f"})
check("run between: only the later stamp", rule("1206_0420_lockin_s1") == {"jump_f"})
check("run after both: none", rule("1206_055419_lockhard_s3") == set())
check("the stale file names only moves in the list",
      all(m in macros for m in json.loads((ROOT / "data" / "stale_moves.json").read_text())))
print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

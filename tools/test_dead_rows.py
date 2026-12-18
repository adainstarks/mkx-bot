"""Checks for the learner's dead-fight filter (12-06, RunLoader.dead), no
game or torch needed, on a recorded run copied to a temp folder:
- a run whose fight never ran (both fighters at y 0 with action 0 on every
  frame, as copies 1 and 2 of worstmm recorded) gives no transitions at all
- a dead stretch in the middle of a real run: its decisions are left out, the
  transition before it is cut, and the decisions before it are unchanged
- a real run is untouched (nothing counted dead)

    python tools/test_dead_rows.py [--runs DIR]
"""
import argparse
import shutil
import sys
import tempfile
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
cand = [p.parent for p in sorted(a.runs.glob("*_lockhard_s*/meta.json"))[:-4]
        if (read_meta(p.parent) or {}).get("bot") != "human"]
if not cand:
    print(f"skip: no lockhard runs under {a.runs}")
    sys.exit(0)
run = max(cand, key=lambda r: len(list(r.glob("chunk_*.npz"))))
tmp = Path(tempfile.mkdtemp(prefix="dead_rows_"))


def copy_run(name, edit=None):
    d = tmp / name
    d.mkdir()
    shutil.copy(run / "meta.json", d / "meta.json")
    for i, f in enumerate(sorted(run.glob("chunk_*.npz"))):
        with np.load(f) as c:
            arrs = {k: c[k].copy() for k in c.files}
        if edit:
            edit(i, arrs)
        np.savez(d / f.name, **arrs)
    return d


def kill(raw, lo, hi):
    raw[lo:hi, 4] = 0.0
    raw[lo:hi, 12] = 0.0
    raw[lo:hi, 6] = 0.0
    raw[lo:hi, 14] = 0.0


try:
    base_ld = RunLoader(run, macros)
    base = base_ld.poll()
    n = len(base["action"])
    print(f"     {run.name}: {n} transitions")
    check("a real run: nothing dead", base_ld.dead == 0, base_ld.dead)

    all_dead = copy_run("all_dead", lambda i, c: kill(c["raw"], 0, len(c["raw"])))
    ld = RunLoader(all_dead, macros)
    out = ld.poll()
    check("a fight that never ran: no transitions", out is None, None if out is None else len(out["action"]))
    check("  and every decision counted dead", ld.dead > 100, ld.dead)

    # a dead stretch in chunk 0: decisions 40..59 (their frames)
    with np.load(sorted(run.glob("chunk_*.npz"))[0]) as c0:
        fr0 = c0["frames"].astype(int)
    starts = np.concatenate([[0], np.cumsum(fr0)])
    D0, D1 = 40, 60
    mid = copy_run("mid_dead", lambda i, c: kill(c["raw"], starts[D0], starts[D1]) if i == 0 else None)
    ld = RunLoader(mid, macros)
    out = ld.poll()
    check("a dead stretch: its 20 decisions counted dead", ld.dead == D1 - D0, ld.dead)
    # transition j of the base = decision j+1's pending... the record's first decision has no obs,
    # so transition t belongs to decision t + 1. Dead decisions D0..D1-1 -> transitions D0-1..D1-2
    t0, t1 = D0 - 1, D1 - 1
    keep = np.ones(n, dtype=bool)
    keep[t0:t1] = False
    check("  their transitions are gone, the rest kept in order",
          len(out["action"]) == int(keep.sum()) and np.array_equal(out["action"], base["action"][keep]),
          (len(out["action"]), int(keep.sum())))
    same_before = all(np.array_equal(out[k][:t0 - 1], base[k][:t0 - 1])
                      for k in ("obs", "action", "reward", "frames", "next_obs"))
    check("  the transitions before it are unchanged", same_before)
    check("  the transition just before it is cut", bool(out["cut"][t0 - 1]), out["cut"][t0 - 3:t0 + 2])
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

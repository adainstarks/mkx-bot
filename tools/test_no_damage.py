r"""Checks for the no-damage watchdog rule (12-07), no game needed:
- train_copies.no_damage: 1,800 played frames of a block with nothing dealt or
  taken is a fight with damage off; any damage, or fewer frames, is not
- the watchdog ends the block with a reason that starts with "the game", which
  run_copy relaunches the copy for (after a capture)
- with --runs DIR [--since S --until U]: replays train.py's heartbeat (played,
  dealt, taken summed decision by decision) over real runs and prints where the
  rule would have fired (12-07: 0 of 4,154 normal runs 12-05..12-07, all 50
  damage-off runs in data/runs_broken at 1,803-1,945 frames)
    "C:\Program Files\Python312\python.exe" tools/test_no_damage.py [--runs data/runs --since 1207 --until 1208]"""
import argparse
import glob
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


spec = importlib.util.spec_from_file_location("train_copies_nd", ROOT / "tools" / "train_copies.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

check("the limit is 1,800 frames (30 game seconds)", tc.NO_DAMAGE_FRAMES == 1800)
check("1,800 frames, nothing either way: damage off", tc.no_damage({"played": 1800, "dealt": 0.0, "taken": 0.0}))
check("1,799 frames: not yet", not tc.no_damage({"played": 1799, "dealt": 0.0, "taken": 0.0}))
check("chip damage dealt: not", not tc.no_damage({"played": 9000, "dealt": 0.001, "taken": 0.0}))
check("damage taken only: not", not tc.no_damage({"played": 9000, "dealt": 0.0, "taken": 0.002}))
check("an empty heartbeat (block just started): not", not tc.no_damage({}))
check("float noise is not damage", tc.no_damage({"played": 2000, "dealt": 1e-9, "taken": 0.0}))
src = (ROOT / "tools" / "train_copies.py").read_text()
m = re.search(r'if b and b\.get\("run"\) and no_damage\(b\):\s+return end\(f"(the game[^"]*)"', src)
check("the watchdog ends the block on it", m is not None)
check("  with a reason run_copy relaunches for (starts with 'the game')", m is not None and m.group(1).startswith("the game"))
check("  and the reason says no damage (the capture's label keys on it)", m is not None and "does no damage" in m.group(1))

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=None)
ap.add_argument("--since", default="0000")
ap.add_argument("--until", default="9999")
a = ap.parse_args()
if a.runs:
    import numpy as np
    fired, quiet = [], 0
    for r in sorted(glob.glob(os.path.join(a.runs, "*"))):
        name = os.path.basename(r)
        if not (a.since <= name < a.until) or "online" in name:
            continue
        try:
            if json.load(open(os.path.join(r, "meta.json"))).get("bot") == "human":
                continue
        except (OSError, ValueError):
            continue
        fs, dl, tk = [], [], []
        for c in sorted(glob.glob(os.path.join(r, "chunk_*.npz"))):
            try:
                with np.load(c) as z:
                    fs.append(z["frames"]); dl.append(z["dealt"]); tk.append(z["taken"])
            except Exception:
                pass
        if not fs:
            continue
        played, dealt, taken = (np.cumsum(np.concatenate(x)) for x in (fs, dl, tk))
        hit = next((int(played[i]) for i in range(len(played))
                    if tc.no_damage({"played": int(played[i]), "dealt": float(dealt[i]), "taken": float(taken[i])})), None)
        if hit is None:
            quiet += 1
        else:
            fired.append((name, hit))
    print(f"replay {a.runs} {a.since}..{a.until}: would fire on {len(fired)} runs, quiet on {quiet}"
          + (f"; e.g. {fired[:3]}" if fired else ""))
print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

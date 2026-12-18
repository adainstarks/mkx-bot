"""data/moves/miss_measured.json: what the recordings add to the game's 'miss' numbers (12-11, the exact whiff punish).

  python tools/build_miss_measured.py MISSLEN.json

MISSLEN.json holds one row per attack of the opponent's that touched nobody (scratch misslen.py over the run records):
character, variation digit, move hash, frames it was shown, the table's miss length, first and last active tick,
whether another attack followed it at once, online or not, his next word, the gap and the reach.

Out, per character / variation digit / fold of the hash:
  miss  frames until he is free, where the recordings agree on another number than the table (2 or more off)
  wait  frames past the last active one from which at most LATE of those still in the move go on into another attack
        (a string's next hit comes out 1-6 frames after the active end: at end + 5 still 44% of the strings with a
        next hit go on, at end + 6 14%; 12-11, 502 online misses), -1 when that is never so within 12
  var   1 when its length varies (jump attacks: until he lands): no window is known
Moves without an entry: the table's length, and the wait of their kind ("*": child = a string with a next hit,
ender, special).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx import movedata  # noqa: E402
from mkx.attack_props import fold  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "moves" / "miss_measured.json"
LATE, KMAX, PRIOR = .17, 12, 8.0


def func(c, h):
    return (movedata.by_hash(f"char_{c}_a", h) or {}).get("func") or ""


def main():
    rows = json.loads(Path(sys.argv[1]).read_text())
    names = defaultdict(set)
    for r in rows:
        names[r[0]].add(func(r[0], r[2]))

    def kind(c, h):
        f = func(c, h)
        if "jump" in f or "Air" in f:
            return "air"
        if f.startswith("attack"):
            return "child" if any(a.startswith(f + "_") for a in names[c]) else "ender"
        return "special"

    def late(v, k):              # those still in it at end + k, and how many of them go on later; online counts double
        st = [(x[7], 1.0 + x[8]) for x in v if x[3] > x[6] + k]
        return sum(w for g, w in st if g), sum(w for _, w in st)

    base = {}
    for kd in ("child", "ender", "special"):
        v = [r for r in rows if r[8] and kind(r[0], r[2]) == kd]
        base[kd] = [late(v, k)[0] / max(1.0, late(v, k)[1]) for k in range(KMAX + 1)]
    base["special"] = [.08] * (KMAX + 1)     # nearly all of their 24% are a few stances and teleports: own entries
    out = {"*": {kd: {"wait": next((k for k in range(KMAX + 1) if base[kd][k] <= LATE), 8 if kd == "special" else -1)}
                 for kd in base}}
    strings = {c: sorted({f for f in fs if any(a.startswith(f + "_") for a in fs)}) for c, fs in names.items()}
    out["*"]["strings"] = {c: v for c, v in strings.items() if v}
    by = defaultdict(list)
    for r in rows:
        by[(r[0], r[1], r[2])].append(r)
    kept = defaultdict(int)
    for (c, d, h), v in sorted(by.items()):
        kd, e = kind(c, h), {}
        free = np.array([x[3] for x in v if not x[7]], float)
        tab = v[0][4]
        if len(free) >= 5:
            m = float(np.median(free))
            if np.mean(np.abs(free - m) <= 1) < .7:
                e["var"] = 1
            elif abs(m - tab) >= 2:
                e["miss"] = int(round(m))
        elif kd == "air":
            e["var"] = 1
        if kd != "air":
            w = -1
            for k in range(KMAX + 1):
                g, n = late(v, k)
                if (g + PRIOR * base[kd][k]) / (n + PRIOR) <= LATE:
                    w = k
                    break
            if len(v) >= 4 or w != out["*"][kd]["wait"]:
                e["wait"] = w
        if e:
            e["n"], e["kind"] = len(v), kd
            out.setdefault(c, {}).setdefault(str(d), {})[fold(h)] = e
            for k in e:
                kept[k] += 1
    # which moves are which kind, for those never seen missing
    OUT.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print("wait by kind", {k: v["wait"] for k, v in out["*"].items() if k != "strings"}, {k: [round(x, 2) for x in v] for k, v in base.items()})
    print("entries", dict(kept), "size", OUT.stat().st_size)


if __name__ == "__main__":
    main()

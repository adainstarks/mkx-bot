"""data/moves/punish_reach.json: where each of the bot's attacks touches a recovering opponent, and when.

Input: a scan of every attack the bot started in the recorded runs (tools/bot_attacks_scan.py: the gap on the attack's
first row, his state, the row he was first touched). Kept: attacks started while he was in an attack's recovery
(phase 3) with his feet on the ground. Per move: "first" = the rows from the attack's first row to its earliest usual
contact; "stand" / "crouch" = [gap, share touched] in steps of 10, smoothed and never rising with the gap, by whether he
recovered from a standing (0x52) or a crouching (0x53) move; "time" = {"stand" / "crouch": [[gap, [share touched by
row first, first + 1, ...]], ...]}, when the touch came, in steps of 20. "late" = {his character: {his move: {the bot's
move: rows later (or earlier) than that}}}: some recoveries lean away (12-11: Johnny Cage's d+3 lets the bot's 3 in
three rows later, and the CPU blocked nine of nine that were counted at the usual time).

    python tools/build_punish_reach.py ATTACKS.npz [char_scorpion_a/Hellfire]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import movedata  # noqa: E402
from mkx.attack_props import fold  # noqa: E402

OUT = ROOT / "data" / "moves" / "punish_reach.json"
STEP, PRIOR = 10, 6.0


def curve(g, t):
    """[gap, share] from the closest bin with data on; a light prior toward the neighbour, then non-increasing. It
    stops at the first two bins in a row with under 3 attacks: nothing is claimed past the gaps that were tried."""
    out, last, thin = [], None, 0
    for a in range(60, 480, STEP):
        k = (g >= a) & (g < a + STEP)
        n = int(k.sum())
        if last is None:
            if n < 5:
                continue
            last = float(t[k].mean())
        thin = thin + 1 if n < 3 else 0
        if thin == 2:
            out.pop()
            break
        p = (float(t[k].sum()) + PRIOR * last) / (n + PRIOR)
        out.append([a + STEP, p, n])
        last = p
    if not out:
        return None
    # pool adjacent violators: never rising with the gap
    blocks = [[p, max(n, 1), [g_]] for g_, p, n in out]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0] - 1e-9:
            a, b = blocks[i], blocks.pop(i + 1)
            w = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / w, w, a[2] + b[2]]
            i = max(0, i - 1)
        else:
            i += 1
    return [[g_, round(p, 3)] for p, _, gs in blocks for g_ in gs]


ROWS = 8                       # how many rows past "first" the time table runs


def times(g, t, first: int):
    """[[gap, cumulative shares]]: each 20 of gap with the neighbour before it as a light prior."""
    out, last = [], None
    for a in range(60, 480, 20):
        k = (g >= a) & (g < a + 20)
        n = int(k.sum())
        if last is None and n < 8:
            continue
        h = np.array([float((t[k] <= first + r).sum()) for r in range(ROWS)])
        prior = last if last is not None else h / n
        c = (h + 8.0 * prior) / (n + 8.0)
        if n:
            out.append([a + 20, [round(float(x), 3) for x in c]])
            last = c
    return out


def main():
    key = sys.argv[2] if len(sys.argv) > 2 else "char_scorpion_a/Hellfire"
    char = key.split("/")[0]
    z = np.load(sys.argv[1])
    a, cols = z["A"], [str(x) for x in z["cols"]]
    c = {k: a[:, i] for i, k in enumerate(cols)}
    rec = (c["oph"] == 3) & (c["oz"] + 203 <= 10)
    res = {}
    for h, _ in Counter(c["h"][rec].tolist()).most_common(60):
        name = (movedata.by_hash(char, int(h)) or {}).get("func")
        if not name or "jump" in name:
            continue
        m = rec & (c["h"] == h)
        t = c["c"] > 0
        if (m & t).sum() < 40:
            continue
        ct = Counter(c["c"][m & t].tolist())
        top = max(ct.values())
        first = min(k for k, v in ct.items() if v >= .25 * top)
        e = {"first": int(first), "n": int(m.sum())}
        for kind, nm in ((0x52, "stand"), (0x53, "crouch")):
            k = m & (c["ok"] == kind)
            if k.sum() >= 60:
                e[nm] = curve(c["gap"][k], t[k].astype(float))
            if (k & t).sum() >= 40:
                e.setdefault("time", {})[nm] = times(c["gap"][k & t], c["c"][k & t], first)
        res[name] = e
    # his move by his move: later (or earlier) than the usual touch at that gap
    chars = [str(x) for x in z["chars"]]
    res["late"] = late = {}
    for h in {int(x) for x in c["h"][rec]}:
        name = (movedata.by_hash(char, h) or {}).get("func")
        if name not in res or "first" not in res[name]:
            continue
        m = rec & (c["h"] == h) & (c["c"] > 0)
        bins = (c["gap"] // 20).astype(int)
        med = {b: float(np.median(c["c"][m & (bins == b)])) for b in set(bins[m].tolist())
               if (m & (bins == b)).sum() >= 15}
        by = {}
        for i in np.flatnonzero(m):
            if int(bins[i]) in med:
                by.setdefault((int(c["char"][i]), int(c["oh"][i])), []).append(float(c["c"][i]) - med[int(bins[i])])
        for (ch, oh), v in by.items():
            s = float(np.median(v)) * len(v) / (len(v) + 2.0)
            if len(v) >= 5 and abs(s) >= .5:
                late.setdefault(chars[ch], {}).setdefault(fold(oh), {})[name] = int(round(s))
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[key] = res
    OUT.write_text(json.dumps(data, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    late = res.pop("late")
    print("his moves with their own touch times:", sum(len(v) for v in late.values()))
    for nm, e in res.items():
        r = [g for g, p in e.get("stand") or [] if p >= .85]
        print(f"{nm:20s} first {e['first']:3d} n {e['n']:6d} 85% to {max(r) if r else None}")


if __name__ == "__main__":
    main()

"""Meaty targets (12-08): where each macro's first hit should fall against his
get-up, for the predicted-timing picks (Env._predict_hold, train.py
--predict-time).

The idea (12-08): a string timed for the frame
the enemy goes from lying flat to rising would hit every time. He can be
hit from his get-up start G + 9 (0x6202 lasts 9 frames). Measured on the
training CPU before building (gate A/B runs 1208_0346-0912): the bot's main
string 1,2,3~tele (hits at t, t+11, t+27) did best with its SECOND hit on
that frame (first hit at G-2: net +9.3% in 150 frames, n 235; G-3..-1 +9.1 to
+10.4) and worse with the first hit there (G+9: +5.6%, n 59; G+8..+11 +5.5 to
+7.6); a whole string over before he is up did worst (G-10: +3.6%, n 159).
So the target is measured per macro instead of assumed.

For every full get-up (0x6202 for 8+ frames) in the training runs between
--since and --until: the bot's first attack whose move starts in
[G-30, G+12], its first hit's frame a = move start - G + startup - 1
(startup from the move table, mkx.actions.starter_startup; the measured
reaction picks fit it: 1,2,3 started at G+4 and hit at G+12) and the outcome:
life he lost minus life the bot lost in [G, G+150]. Per macro, the centre of
the 3-frame window of a with the best lower bound of its mean net (mean - 1
standard error; pooled n >= --min-n) is the target, each of its three frames with 10+ cases (the press can land a
frame off); macros without such a window are left out (Env._predict_hold then
aims the first hit at G+9).

    python tools/build_meaty_targets.py [--since 1208_0346] [--until 1208_0912]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mkx import actions  # noqa: E402

OUT = os.path.join(ROOT, "data", "moves", "meaty_targets.json")
GROUPS = ("winpp", "winners_o", "winners_m")
DEFAULT_A = 9            # his first hittable frame after the get-up start
MIN_FRAME = 10           # cases on each frame of a target's 3-frame window
WINDOW = 150             # frames of outcome after the get-up start


def cases(run_dir: str, startup) -> list[tuple[str, int, float]]:
    """(macro, a, net) for each full get-up of one run."""
    try:
        meta = json.load(open(os.path.join(run_dir, "meta.json")))
    except Exception:
        return []
    if meta.get("variation") != "Hellfire" or not str(meta.get("me", "")).startswith("char_scorpion"):
        return []
    chunks = sorted(glob.glob(os.path.join(run_dir, "chunk_*.npz")))
    raws, acts, nfrs = [], [], []
    for c in chunks:
        try:
            with np.load(c) as z:
                if z["raw"].size:
                    raws.append(z["raw"]); acts.append(z["action"]); nfrs.append(z["frames"])
        except Exception:
            pass
    if not raws:
        return []
    R = np.concatenate(raws)
    act = np.concatenate(acts).astype(int)
    nfr = np.concatenate(nfrs).astype(int)
    macros = meta.get("macros", [])
    me = int(meta.get("player", 0))
    b0, o0 = (1, 9) if me == 0 else (9, 1)
    n = len(R)
    dec = np.full(n, -1)
    rep = np.repeat(np.arange(len(act)), nfr)[:n]
    dec[:len(rep)] = rep
    OA = R[:, o0 + 5].astype(np.int64) & 0xFFFF
    bk = (R[:, b0 + 5].astype(np.int64) >> 8) & 0xFF
    L, OL = R[:, b0], R[:, o0]
    att = np.isin(bk, (0x52, 0x53))
    m = np.concatenate(([False], OA == 0x6202, [False])).astype(np.int8)
    dm = np.diff(m)
    out = []
    for g, e in zip(np.flatnonzero(dm == 1), np.flatnonzero(dm == -1) - 1):
        if e - g < 7 or g < 31 or g + WINDOW + 1 >= n or OL[g] <= 0 or L[g] <= 0:
            continue
        ms = next((t for t in range(g - 30, g + 13) if att[t] and not att[t - 1]), None)
        if ms is None:
            continue
        i = dec[ms]
        if not (0 <= i < len(act) and 0 <= act[i] < len(macros)):
            continue
        name = macros[act[i]]
        su = startup(name)
        if su is None:
            continue
        net = float(OL[g - 1] - OL[g:g + WINDOW].min()) - float(L[g - 1] - L[g:g + WINDOW].min())
        out.append((name, int(ms - g + su - 1), net))
    return out


def targets(rows, min_n: int) -> dict:
    """{macro: {a, net, n, net_a9, n_a9}} from (macro, a, net) rows."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for name, a, net in rows:
        by[name][a].append(net)
    out = {}
    for name, per_a in by.items():
        best = None
        for c in range(min(per_a) + 1, max(per_a)):
            # each of the three frames measured (a ~1-frame miss lands on a
            # neighbour), the pool large enough
            if min(len(per_a.get(k, [])) for k in (c - 1, c, c + 1)) < MIN_FRAME:
                continue
            pool = [x for k in (c - 1, c, c + 1) for x in per_a.get(k, [])]
            if len(pool) >= min_n:
                # the lower bound (mean - 1 standard error): a small window's
                # lucky mean must not beat a large, steady one
                mean = float(np.mean(pool))
                se = float(np.std(pool, ddof=1) / np.sqrt(len(pool)))
                if best is None or mean - se > best[1] - best[3]:
                    best = (c, mean, len(pool), se)
        if best is None:
            continue
        nine = [x for k in (DEFAULT_A - 1, DEFAULT_A, DEFAULT_A + 1) for x in per_a.get(k, [])]
        out[name] = {"a": int(best[0]), "net": round(best[1], 4), "n": int(best[2]), "se": round(best[3], 4),
                     "net_a9": round(float(np.mean(nine)), 4) if nine else None, "n_a9": len(nine)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=os.path.join(ROOT, "data", "runs"))
    ap.add_argument("--since", default="1208_0346")
    ap.add_argument("--until", default="1208_0912")
    ap.add_argument("--min-n", type=int, default=45)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    cache = {}

    def startup(name):
        if name not in cache:
            cache[name] = actions.starter_startup("char_scorpion_a", "Hellfire", name)
        return cache[name]

    names = [x for x in sorted(os.listdir(a.runs)) if a.since <= x < a.until and "_online" not in x
             and "exam" not in x and any(f"_{g}_s" in x for g in GROUPS)]
    rows = []
    for x in names:
        rows += cases(os.path.join(a.runs, x), startup)
    t = targets(rows, a.min_n)
    data = {"built": time.strftime("%Y-%m-%d %H:%M"), "since": a.since, "until": a.until, "runs": len(names),
            "cases": len(rows), "default_a": DEFAULT_A, "window": WINDOW, "min_n": a.min_n, "targets": t}
    with open(a.out, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    print(f"{len(names)} runs, {len(rows)} get-ups with a bot attack; {len(t)} macros with a target -> {a.out}")
    for name, e in sorted(t.items(), key=lambda kv: -kv[1]["n"]):
        nine = "-" if e["net_a9"] is None else f"{100 * e['net_a9']:+.1f} (n {e['n_a9']})"
        print(f"  {name:22s} first hit at G{e['a']:+d}: net {100 * e['net']:+.1f} +- {100 * e['se']:.1f} (n {e['n']}); at G+9: {nine}")


if __name__ == "__main__":
    main()

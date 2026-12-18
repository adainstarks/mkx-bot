"""Build data/moves/oki_tables.json for the knockdown-timing gate (mkx/oki_gate.py).

    python tools/build_oki_tables.py [--since 1205_0902] [--until STAMP] [--train-runs 600] [--out PATH]

Reads the bot's Hellfire runs in data/runs: the online runs since --since and
the newest --train-runs training runs of the current setup (winpp, winners_o, winners_m).

  lie[pop][cause]  lying lengths (0x460D frames per knockdown, both alive, gaps
                   of up to 2 frames joined) -> count, by the movedata func of
                   the bot's last move hash in the 40 frames up to the first
                   down frame ('-' = none); pop = online / training
  active[macro]    the bot's last active frame (phase 2 of an attack state),
                   from the decision's first frame, on clean whiffs: the bot
                   free at the decision (not attacking, hit or blocking),
                   nothing hit him (to 10 frames after), the bot not hit, he
                   did not block. est = max(online p90, training p90 + 2):
                   online was up to 2 frames later than training (12-08).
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
from mkx import movedata  # noqa: E402
from mkx.oki_gate import LIE, WAKE  # noqa: E402

BUSY = (0x52, 0x53, 0x46, 0x42, 0x4A, 0x4B)
TRAIN_GROUPS = ("winpp", "winners_o", "winners_m")
MIN_N = 5
OTG_MIN, OTG_RATE = 3, 0.05     # hits while he lay (count, share of the tries) that mark a move as hitting him down


def load(d):
    try:
        meta = json.load(open(os.path.join(d, "meta.json")))
    except Exception:
        return None
    if meta.get("variation") != "Hellfire" or not str(meta.get("me", "")).startswith("char_scorpion"):
        return None
    raws, acts, nfrs = [], [], []
    for c in sorted(glob.glob(os.path.join(d, "chunk_*.npz"))):
        try:
            with np.load(c) as z:
                if z["raw"].size:
                    raws.append(z["raw"]); acts.append(z["action"]); nfrs.append(z["frames"])
        except Exception:
            pass
    if not raws:
        return None
    return meta, np.concatenate(raws), np.concatenate(acts).astype(int), np.concatenate(nfrs).astype(int)


def scan(d, lie, offs, otg):
    got = load(d)
    if got is None:
        return False
    meta, R, act, nfr = got
    me = int(meta.get("player", 0))
    b0, o0 = (1, 9) if me == 0 else (9, 1)
    hcol = 19 if me == 0 else 21
    char = meta.get("me", "char_scorpion_a")
    macros = meta.get("macros", [])
    L, OL = R[:, b0], R[:, o0]
    k = (R[:, b0 + 5].astype(np.int64) >> 8) & 0xFF
    PH = R[:, b0 + 7].astype(np.int64)
    OA = R[:, o0 + 5].astype(np.int64) & 0xFFFF
    ok = (R[:, o0 + 5].astype(np.int64) >> 8) & 0xFF
    H = R[:, hcol].astype(np.int64)
    n = len(R)
    # knockdowns
    down = np.isin(OA, WAKE) & (L > 0) & (OL > 0)
    i = 0
    while i < n:
        if not down[i]:
            i += 1
            continue
        j = i
        while True:
            nxt = next((t for t in range(j + 1, min(j + 4, n)) if down[t]), None)
            if nxt is None:
                break
            j = nxt
        if i > 0 and j + 1 < n:
            h = next((int(H[t]) for t in range(i, max(i - 40, -1), -1) if H[t]), 0)
            e = movedata.by_hash(char, h) if h else None
            cause = (e or {}).get("func") or ("-" if not h else "?")
            lie[cause][int((OA[i:j + 1] == LIE).sum())] += 1
        i = j + 1
    # clean whiffs
    starts = np.concatenate([[0], np.cumsum(nfr)])
    for dd in range(len(nfr)):
        t0, t1 = int(starts[dd]), min(int(starts[dd + 1]), n)
        if t1 - t0 < 2 or t1 + 10 >= n or k[t0] in BUSY or L[t0] <= 0 or OL[t0] <= 0:
            continue
        w = slice(t0, t1)
        if (OL[t0:t1 + 10] < OL[t0] - 1e-4).any() or (L[w] < L[t0] - 1e-4).any():
            continue
        if np.isin(ok[w], (0x4A, 0x4B)).any() or np.isin(k[w], (0x46, 0x42)).any():
            continue
        a = np.flatnonzero(((k[w] == 0x52) | (k[w] == 0x53)) & (PH[w] == 2))
        if len(a) and act[dd] < len(macros):
            offs[macros[act[dd]]].append(int(a[-1]))
    # moves that hit him while he lies: decisions taken while he lay (0x460D the
    # frame before); a hit = his life drops while his state the frame before is
    # 0x460D and on the hit frame is a 0x46 reaction (lying -> hit straight away;
    # a drop on the frame he starts to rise, 0x6202, or starts a wake-up move
    # (0x52) is a hit as he gets up, not on the ground: 1,2,3~tele 22 of 26 in training)
    for dd in range(len(nfr)):
        t0, t1 = int(starts[dd]), min(int(starts[dd + 1]), n)
        if t0 == 0 or t1 + 10 >= n or OA[t0 - 1] != LIE or L[t0] <= 0 or OL[t0] <= 0 or act[dd] >= len(macros):
            continue
        m = macros[act[dd]]
        otg[m][0] += 1
        t = np.arange(t0 + 1, t1 + 10)
        if ((OL[t] < OL[t - 1] - 1e-4) & (OA[t - 1] == LIE) & ((OA[t] >> 8) == 0x46)).any():
            otg[m][1] += 1
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=os.path.join(ROOT, "data", "runs"))
    ap.add_argument("--since", default="1205_0902", help="online runs from this stamp on (12-05 09:02: the input fixes)")
    ap.add_argument("--until", default="", help="only runs before this stamp (held-out checks)")
    ap.add_argument("--train-runs", type=int, default=600)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "moves", "oki_tables.json"))
    a = ap.parse_args()
    names = sorted(x for x in os.listdir(a.runs) if not a.until or x < a.until)
    online = [x for x in names if "_online" in x and x >= a.since]
    train = [x for x in names if x >= a.since and "_online" not in x and "exam" not in x
             and any(f"_{g}_s" in x for g in TRAIN_GROUPS)][-a.train_runs:]
    lie = {"online": collections.defaultdict(collections.Counter),
           "training": collections.defaultdict(collections.Counter)}
    offs = {"online": collections.defaultdict(list), "training": collections.defaultdict(list)}
    otg = {"online": collections.defaultdict(lambda: [0, 0]), "training": collections.defaultdict(lambda: [0, 0])}
    used = {"online": 0, "training": 0}
    for pop, dirs in (("online", online), ("training", train)):
        for x in dirs:
            used[pop] += scan(os.path.join(a.runs, x), lie[pop], offs[pop], otg[pop])
    active = {}
    for m in sorted(set(offs["online"]) | set(offs["training"])):
        on, tr = offs["online"].get(m, []), offs["training"].get(m, [])
        p_on = float(np.percentile(on, 90)) if len(on) >= MIN_N else None
        p_tr = float(np.percentile(tr, 90)) if len(tr) >= MIN_N else None
        if p_on is None and p_tr is None:
            continue
        est = max(v for v in (p_on, None if p_tr is None else p_tr + 2) if v is not None)
        active[m] = {"est": est, "p90_online": p_on, "n_online": len(on),
                     "p90_training": p_tr, "n_training": len(tr)}
    out = {"built": time.strftime("%Y-%m-%d %H:%M"), "since": a.since, "until": a.until or None,
           "runs": used, "character": "char_scorpion_a", "variation": "Hellfire",
           "lie": {pop: {c: {str(k): v for k, v in sorted(h.items())} for c, h in sorted(lie[pop].items())}
                   for pop in lie},
           "active": active,
           "otg": {m: {"otg": any(otg[p][m][1] >= OTG_MIN and otg[p][m][1] >= OTG_RATE * otg[p][m][0]
                                  for p in otg if m in otg[p]),
                       **{f"{p}_lying": otg[p][m][0] for p in otg if m in otg[p]},
                       **{f"{p}_hit_lying": otg[p][m][1] for p in otg if m in otg[p]}}
                   for m in sorted(set(otg["online"]) | set(otg["training"]))}}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"runs: {used}; {len(active)} macros timed; written to {a.out}")
    print("moves that hit him while he lies (exempt from the gate):",
          ", ".join(f"{m} ({' / '.join(str(e.get(k, 0)) for k in ('online_hit_lying', 'online_lying', 'training_hit_lying', 'training_lying'))})"
                    for m, e in out["otg"].items() if e["otg"]))
    print("lying length by cause, online vs training (n: p5/p50/p90):")
    tops = sorted(lie["online"], key=lambda c: -sum(lie["online"][c].values()))[:12]
    for c in tops:
        row = []
        for pop in ("online", "training"):
            h = lie[pop].get(c)
            if not h:
                row.append("-")
                continue
            v = np.repeat(list(h.keys()), list(h.values()))
            row.append(f"{len(v):5d}: " + "/".join(f"{x:.0f}" for x in np.percentile(v, [5, 50, 90])))
        print(f"    {c[:30]:30s} {row[0]:22s} {row[1]}")


if __name__ == "__main__":
    main()

"""Every round the bot lost, one by one (12-09: every lost round gets
a deep analysis). Read only: recorded runs (data/runs/<run>/chunk_*.npz + meta.json).

Per lost round with the bot on the pad (at least half the round's frames):
  * each hit sequence the bot took (block chip left out, life steadied over the
    next 10 frames so rollback flicker does not count): when in the round, the
    opponent's move at the first hit and its block height (the game's block_req),
    what the bot was doing (its state and the decision it was on), how far its back
    was from its wall (cornered = 220 or less, walls at |y| 1300 on every stage
    seen), the bot's guard if it was blocking, damage, hits, and whether the hits
    were one true combo (the can-block split: a frame where the bot could block
    between two hits ends the true combo there)
  * what the bot dealt: its damage sequences and the move it opened each with
  * what it picked: its decisions in the round by move

    python tools/analysis/lost_rounds.py RUN [RUN ...] [--all-rounds]

RUN is a folder name under data/runs (e.g. 1209_032057_online_s1). Moved here from
a scratch script on 12-09; its 12-09 report is data/analysis/lost_rounds_1209.txt.
"""

import glob
import json
import os
import sys
from collections import Counter, defaultdict

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx import actions as A  # noqa: E402
from mkx import movedata  # noqa: E402
from mkx.state import block_name  # noqa: E402

PASSIVE = A.PASSIVE | {"human_control"}
BLOCK = {0x0800, 0x0A01, 0x0901, 0x0B00, 0x0A00}
NEUTRAL = {0x0000, 0x0100, 0x0101, 0x2000, 0x2001, 0x2013}


def cat(a, fl, ph):
    """The bot's state from its action word, flags and attack phase."""
    a &= 0xFFFF
    k = a >> 8
    if a in BLOCK or k in (0x4A, 0x4B):
        return "blocking"
    if fl & 8 or a in (0x2004, 0x2005, 0x2006, 0x2007, 0x2009, 0x200E):
        return "airborne"
    if k in (0x52, 0x53):
        return ("attack startup", "attack active", "attack recovery")[ph - 1] if ph in (1, 2, 3) else "attack (no phase)"
    if a in (0x6202, 0x2003):
        return "getting up"
    if a in NEUTRAL:
        return "neutral/walking"
    if a in (0x2010, 0x2011, 0x2014):
        return "dash/run"
    if a == 0x1201:
        return "throwing"
    if k == 0x46:
        return "already in hitstun"
    return f"other {a:#06x}"


_fn = {}


def fname(char, h):
    """The game's function name for a move hash ('-' for none)."""
    key = (char, int(h))
    if key not in _fn:
        e = movedata.by_hash(char, int(h)) if h else None
        _fn[key] = e.get("func", "?") if e else (f"?{int(h):08x}" if h else "-")
    return _fn[key]


def load(d):
    """(meta, raw rows, actions, frames per decision) of a recorded run, or None."""
    meta = json.load(open(d + "/meta.json"))
    zs = [np.load(f) for f in sorted(glob.glob(d + "/chunk_*.npz"))]
    if not zs:
        return None
    R = np.concatenate([z["raw"] for z in zs])
    if R.shape[1] < 23:
        return None
    act = np.concatenate([z["action"] for z in zs]).astype(int)
    nfr = np.concatenate([z["frames"] for z in zs]).astype(int)
    return meta, R, act, nfr


def rounds(me, op, fr):
    """(start, stop, place in match, W/L/?) per round; stop = the KO row (or end)."""
    jump = np.flatnonzero((np.diff(me) > 0.3) | (np.diff(op) > 0.3)) + 1
    starts = [0, *jump.tolist()]
    ends = [*(jump - 1).tolist(), len(me) - 1]
    out, place, w, l, prev = [], 0, 0, 0, None
    for s, e in zip(starts, ends):
        if e - s < 120 or me[s] < 0.95 or op[s] < 0.95:
            continue
        dead = (me[s:e + 1] <= 0) | (op[s:e + 1] <= 0)
        stop = e
        for i in np.flatnonzero(dead):
            if dead[i:i + 30].all():
                stop = s + int(i)
                break
        new_load = prev is not None and bool(np.any(np.diff(fr[prev:s + 1]) < -600))
        if new_load or w >= 2 or l >= 2:
            place, w, l = 0, 0, 0
        place += 1
        res = "W" if op[stop] <= 0 < me[stop] else ("L" if me[stop] <= 0 < op[stop] else "?")
        w += res == "W"
        l += res == "L"
        out.append((s, stop, place, res))
        prev = s
    return out


WALL, CORNER = 1300.0, 220.0
GUARD = {0x0800: "block start", 0x0A00: "standing block", 0x0A01: "standing block",
         0x0901: "crouch block (going down)", 0x0B00: "crouch block"}


def steady(x):
    """life steadied: the most it reaches over the next 10 frames (a dip that comes back
    within 10 frames is rollback flicker, not damage)"""
    n = len(x)
    out = np.empty(n)
    for i in range(n):
        out[i] = x[i:i + 10].max()
    return out


def back_gap(me_y, op_y):
    return (me_y + WALL) if me_y <= op_y else (WALL - me_y)


def analyze_run(run, all_rounds=False):
    L_ = load("data/runs/" + run)
    if L_ is None:
        return []
    meta, R, act, nfr = L_
    macros = meta["macros"]
    human = macros.index("human_control") if "human_control" in macros else -1
    dec_of_row = np.repeat(np.arange(len(nfr)), nfr)[:len(R)]
    if len(dec_of_row) < len(R):
        dec_of_row = np.concatenate([dec_of_row, np.full(len(R) - len(dec_of_row), len(nfr) - 1)])
    botctl = act[dec_of_row] != human
    me_p = int(meta.get("player", 0)) + 1
    b0, o0 = (1, 9) if me_p == 1 else (9, 1)
    oh = 21 if me_p == 1 else 19                       # his move hash; his block_req = oh + 1
    cb_me = 23 if me_p == 1 else 24
    L, OL = steady(R[:, b0]), steady(R[:, o0])
    A_, OA = R[:, b0 + 5].astype(np.int64), R[:, o0 + 5].astype(np.int64)
    FL, PH = R[:, b0 + 6].astype(np.int64), R[:, b0 + 7].astype(np.int64)
    Y, OY = R[:, b0 + 3], R[:, o0 + 3]
    OH, OREQ = R[:, oh].astype(np.int64), R[:, oh + 1]
    CB = R[:, cb_me] if R.shape[1] > cb_me else np.full(len(R), -1.0)
    opp, trait = meta.get("opp_char", "?"), meta.get("opp_trait")
    var = movedata.variation_name(opp, trait) or str(trait)
    k, ok = (A_ >> 8) & 0xFF, (OA >> 8) & 0xFF
    inhit = (k == 0x46) | (k == 0x42) | ((A_ & 0x30000) != 0) | ((A_ & 0xFFFF) == 0x4610)
    oinhit = (ok == 0x46) | (ok == 0x42) | ((OA & 0x30000) != 0) | ((OA & 0xFFFF) == 0x4610)
    notin = np.concatenate([[0], np.cumsum(~inhit)])
    onotin = np.concatenate([[0], np.cumsum(~oinhit)])
    out, match = [], 0
    for s, stop, place, res in rounds(R[:, b0], R[:, o0], R[:, 0]):
        if place == 1:
            match += 1
        if botctl[s:stop + 1].mean() < 0.5 or (res != "L" and not all_rounds):
            continue
        rows = np.arange(s, stop + 1)
        # ---- what the bot took
        seqs, chip, cur, last = [], 0.0, None, -10 ** 9
        for i in rows[1:][np.diff(L[s:stop + 1]) < -1e-4]:
            dmg = L[i - 1] - L[i]
            if np.isin(k[max(i - 1, 0):i + 4], (0x4A, 0x4B)).any():   # blockstun at or just after: chip
                chip += dmg
                continue
            if cur is not None and notin[i] - notin[last] < 12:
                cur["dmg"] += dmg
                cur["hits"] += 1
                # 12-13: a frame it could block on and was out of the hit reaction (CB alone is also 1
                # inside hit reactions: 344 of 681 online 'gaps' since 12-06 had no such frame)
                if np.any((CB[last + 1:i] == 1) & ~inhit[last + 1:i]):
                    cur["gaps"] += 1
                last = i
                continue
            j = i - 1
            hh = next((int(OH[t]) for t in range(i, max(i - 30, 0), -1) if OH[t]), 0)
            rq = next((int(OREQ[t]) for t in range(i, max(i - 30, 0), -1) if OREQ[t] >= 0), -1)
            c = cat(int(A_[j]), int(FL[j]), int(PH[j]))
            detail = ""
            if c in ("attack startup", "attack active"):
                st = j
                while st > 0 and ((A_[st - 1] >> 8) & 0xFF) in (0x52, 0x53) and st > j - 90:
                    st -= 1
                detail = "his move already out" if ((OA[st] >> 8) & 0xFF) in (0x52, 0x53) else "he pressed after"
            if c == "blocking":
                detail = GUARD.get(int(A_[j]) & 0xFFFF, f"{int(A_[j]) & 0xFFFF:#06x}")
            q = int(dec_of_row[j])
            pick = macros[act[q]]
            q2 = q
            while q2 > 0 and macros[act[q2]] in PASSIVE and q - q2 < 6:
                q2 -= 1
            last_press = macros[act[q2]] if macros[act[q2]] not in PASSIVE else "-"
            his = fname(opp, hh)
            req = block_name(rq) if rq >= 0 else "?"
            if req == "none" and his.startswith("pFunc"):
                req = "projectile"
            cur = dict(t=(i - s) / 60.0, his=his, req=req,
                       state=c, detail=detail, pick=pick, last_press=last_press,
                       gap=back_gap(Y[i], OY[i]), his_gap=WALL - abs(OY[i]), dmg=dmg, hits=1, gaps=0)
            seqs.append(cur)
            last = i
        # ---- what the bot dealt
        dealt, dcur, dlast = [], None, -10 ** 9
        for i in rows[1:][np.diff(OL[s:stop + 1]) < -1e-4]:
            dmg = OL[i - 1] - OL[i]
            if ok[i] in (0x4A, 0x4B) or ok[i - 1] in (0x4A, 0x4B):
                continue
            if dcur is not None and onotin[i] - onotin[dlast] < 12:
                dcur["dmg"] += dmg
                dcur["hits"] += 1
                dlast = i
                continue
            q = int(dec_of_row[i - 1])
            q2 = q
            while q2 > 0 and macros[act[q2]] in PASSIVE and q - q2 < 6:
                q2 -= 1
            dcur = dict(t=(i - s) / 60.0, opener=macros[act[q2]], dmg=dmg, hits=1)
            dealt.append(dcur)
            dlast = i
        picks = Counter(macros[act[q]] for q in sorted(set(dec_of_row[s:stop + 1].tolist()))
                        if act[q] != human)
        out.append(dict(run=run, opp=opp, var=var, match=match, round=place, res=res,
                        secs=(stop - s) / 60.0, taken=float(R[s, b0] - R[stop, b0]),
                        dealt_total=float(R[s, o0] - R[stop, o0]), chip=chip,
                        seqs=seqs, dealt=dealt, picks=picks,
                        cornered_share=float(np.mean([back_gap(Y[i], OY[i]) <= CORNER for i in rows]))))
    return out


def show(r):
    print(f"\n### {r['run']} match {r['match']} round {r['round']}: {r['res']} vs {r['opp']} ({r['var']})")
    print(f"~{r['secs']:.0f} s; took {100 * r['taken']:.0f}% (chip {100 * r['chip']:.0f}%), dealt {100 * r['dealt_total']:.0f}%; "
          f"bot cornered {100 * r['cornered_share']:.0f}% of the round")
    print("  hits taken (t s | his move [height] | bot state | bot's last press / decision | back to wall | dmg | hits, true combo?):")
    for q in r["seqs"]:
        tc = "true combo" if q["gaps"] == 0 else f"{q['gaps']} escapable gap(s)"
        st = q["state"] + (f" ({q['detail']})" if q["detail"] else "")
        corner = "CORNERED " if q["gap"] <= CORNER else ""
        print(f"   {q['t']:5.1f} | {q['his']:24s} [{q['req']:8s}] | {st:44s} | {q['last_press']:16s} / {q['pick']:14s} | "
              f"{corner}{max(q['gap'], 0):5.0f} | {100 * q['dmg']:4.1f}% | {q['hits']}, {tc}")
    if r["dealt"]:
        agg = defaultdict(lambda: [0.0, 0])
        for d in r["dealt"]:
            agg[d["opener"]][0] += d["dmg"]
            agg[d["opener"]][1] += 1
        print("  dealt by opener: " + "; ".join(f"{m} {100 * v[0]:.0f}% ({v[1]})" for m, v in
                                               sorted(agg.items(), key=lambda kv: -kv[1][0])))
    print("  picks: " + ", ".join(f"{m} {n}" for m, n in r["picks"].most_common(12)))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    res = []
    for run in args:
        res += analyze_run(run, "--all-rounds" in sys.argv)
    for r in res:
        show(r)
    if res:
        # across the lost rounds
        tot = sum(q["dmg"] for r in res for q in r["seqs"])
        by = defaultdict(float)
        for r in res:
            for q in r["seqs"]:
                by[q["state"]] += q["dmg"]
        print(f"\n== {len(res)} rounds, {100 * tot:.0f}% of a bar taken in hit sequences; by the bot's state: "
              + ", ".join(f"{s} {100 * v / max(tot, 1e-9):.0f}%" for s, v in sorted(by.items(), key=lambda kv: -kv[1])))
        cor = sum(q["dmg"] for r in res for q in r["seqs"] if q["gap"] <= CORNER)
        print(f"   taken while cornered: {100 * cor / max(tot, 1e-9):.0f}%")

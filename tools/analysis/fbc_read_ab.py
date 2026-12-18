"""Judge the FBC read's online cross (12-17: --fbc-read online from a session start).

    python tools/analysis/fbc_read_ab.py [--since 1217] [--copies]

Fights: online runs of the A/B v2r_1216 whose meta.json has ab_cross "fr:on" or "fr:off" (tools/takeover.py --ab
data/ab/v2r_1216.json: the read, train.py --fbc-read on, crossed over the base / esc2 arms in shuffled pairs inside
each arm), not excluded, the bot on the pad 30 s or more. --copies reads the indexed copy runs instead, the state from
their meta's fbc_read (a dry run of this reader on the 12-17 copies' A/B: MKX_DATA set to those runs).

Situations: every FBC finisher of the bot with the pad: the first 2,1 / d+1 / throw the bot starts within 120 frames
of its fireball (pFuncFireball; another fireball first ends the look), the throw's outcome taken from its attempt row
(mkx.analysis moves table: hit, blocked, stuffed, whiff, dmg, back_dmg). The read acts when he blocks (the moves
table's def_state 'blocking' at the finisher's start), so the primary counts those.

Why the copies could not judge it (12-17, copies hy4-hy7, 288 runs against the level-19 CPU): the CPU escaped 88% of
the read's throws (7 of 135 landed on a blocking CPU); the read lost -0.044 +- 0.028 net a minute (better on 42 of
99 opponents). Online (on-record 12-03..12-16) the FBC finisher's throw on a blocker landed 8 of 8 and its 2,1 / d+1
were blocked 15 of 15.

Each finisher's net: the life he lost minus the life the bot lost over the 150 frames (2.5 s) from its start, read
from the recorded life (a throw's damage lands late in its animation, past the moves table's outcome window), cut
at a round's end.

Judging rule (written 12-17, before any online fight with the read):
* primary: the mean net per finisher on a blocker, read on minus off, with a 95% interval from redrawing the fights
  inside each state (a fight's finishers stay together), 5000 times;
* the read must have acted as set: on a blocker the throw is about 3 finishers in 4 with it on, and the old mix's
  share (1 in 4, [2,1|2,1|th|d+1]) with it off;
* harm check: net damage a minute with the pad (dealt - taken), on minus off, the same redraw over fights;
* verdict once each state has 30+ finishers on a blocker from fights on 2+ days: it stays on if the primary interval
  is above 0 and the harm check's interval is not wholly below 0; it goes off if the primary interval is below 0 or
  the harm check's interval is wholly below 0; otherwise nothing is shown yet, and with nothing shown at 60 a state
  it goes off (the default), reported as a null result.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mkx.analysis import index, tables  # noqa: E402
from mkx.analysis.paths import RUNS  # noqa: E402

FIN = {"attack2": "2,1", "attack1down": "d+1", "throw": "throw", "0xfb5f2494": "throw"}
THROW_START = "0xfb5f2494"
MIN_SIT, MIN_DAYS, STOP_SIT = 30, 2, 60
WINDOW = 150


def life_nets(run: str, rows: list[int]) -> list[float]:
    """For each raw row: his life lost minus the bot's over the next WINDOW frames, cut at a round's end (the
    frame counter going back or a refill); nan when the run's raw rows cannot be read."""
    d = RUNS / run
    try:
        meta = json.load(open(d / "meta.json"))
        R = np.concatenate([np.load(f)["raw"] for f in sorted(glob.glob(os.path.join(d, "chunk_*.npz")))])
    except (OSError, ValueError, KeyError):
        return [float("nan")] * len(rows)
    b0, o0 = (1, 9) if int(meta.get("player", 0)) == 0 else (9, 1)
    L, OL, fr = R[:, b0], R[:, o0], R[:, 0]
    out = []
    for r in rows:
        if not 0 < r < len(R) - 1:
            out.append(float("nan"))
            continue
        end = min(r + WINDOW, len(R) - 1)
        for j in range(r + 1, end + 1):
            if fr[j] < fr[j - 1] or L[j] - L[j - 1] > 0.3 or OL[j] - OL[j - 1] > 0.3:
                end = j - 1
                break
        out.append(float((OL[r] - OL[end]) - (L[r] - L[end])))
    return out


def states(runs, copies: bool, since: str) -> dict[str, str]:
    """run name -> 'on' / 'off'."""
    out = {}
    for r in runs.itertuples():
        name = r.name
        if name[:len(since)] < since:
            continue
        if copies:
            if r.kind != "copy":
                continue
        elif r.kind != "online" or bool(getattr(r, "excluded", False)):
            continue
        try:
            meta = json.load(open(RUNS / name / "meta.json"))
        except (OSError, ValueError):
            continue
        if copies:
            if "fbc_read" in meta:
                out[name] = "on" if meta["fbc_read"] else "off"
        elif meta.get("ab") == "v2r_1216" and str(meta.get("ab_cross", "")).startswith("fr:"):
            out[name] = meta["ab_cross"].split(":", 1)[1]
    return out


def finishers(state: dict[str, str]) -> dict[str, list[tuple]]:
    """run -> [(finisher, his state, hit, blocked, stuffed, whiff, dmg, back_dmg, net)] for the bot's FBC finishers
    (net: life_nets from the finisher's start)."""
    days = sorted({n[:4] for n in state})
    mv = tables.load("moves", days=days, columns=["run", "r", "side", "move", "def_state", "hit", "blocked",
                                                  "stuffed", "whiff", "dmg", "back_dmg", "pad"])
    k = np.array([x in state for x in mv["run"]], dtype=bool) & (mv["side"] == "bot")
    mv = {a: b[k] for a, b in mv.items()}
    o = np.lexsort((mv["r"], mv["run"]))
    mv = {a: b[o] for a, b in mv.items()}
    n = len(mv["run"])
    out = defaultdict(list)
    for i in range(n):
        if mv["move"][i] != "pFuncFireball" or not bool(mv["pad"][i]):
            continue
        run = mv["run"][i]
        j = None
        for jj in range(i + 1, min(i + 12, n)):
            if mv["run"][jj] != run or mv["r"][jj] - mv["r"][i] > 120 or mv["move"][jj] == "pFuncFireball":
                break
            if mv["move"][jj] in FIN:
                j = jj
                break
        if j is None:
            continue
        src = j
        if mv["move"][j] == THROW_START:
            nxt = next((q for q in range(j + 1, min(j + 4, n)) if mv["run"][q] == run and mv["move"][q] == "throw"),
                       None)
            if nxt is not None:
                src = nxt
        out[run].append([FIN[mv["move"][j]], str(mv["def_state"][j]), int(mv["hit"][src]), int(mv["blocked"][src]),
                         int(mv["stuffed"][src]), int(mv["whiff"][src]), float(mv["dmg"][src]),
                         float(mv["back_dmg"][src]), int(mv["r"][j])])
    for run, v in out.items():
        nets = life_nets(run, [x[8] for x in v])
        out[run] = [tuple(x[:8]) + (nt,) for x, nt in zip(v, nets)]
    return out


def redraw(groups: dict[str, list], stat, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """stat(on fights) - stat(off fights) and its 95% interval, the fights redrawn inside each state."""
    rng = np.random.default_rng(seed)
    on, off = groups.get("on", []), groups.get("off", [])
    if not on or not off:
        return float("nan"), float("nan"), float("nan")
    d0 = stat(on) - stat(off)
    ds = [stat([on[i] for i in rng.integers(len(on), size=len(on))])
          - stat([off[i] for i in rng.integers(len(off), size=len(off))]) for _ in range(n)]
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="1217")
    ap.add_argument("--copies", action="store_true", help="the copies' runs (meta fbc_read) instead of online")
    a = ap.parse_args()
    runs, _ = index.load()
    st = states(runs, a.copies, a.since)
    pad_min = {}
    for r in runs.itertuples():
        if r.name in st:
            frac = 1.0 if a.copies else float(getattr(r, "bot_frac", 1.0) or 0.0)
            pad_min[r.name] = (float(r.game_min) * frac, float(r.dealt or 0.0), float(r.taken or 0.0))
    st = {n: s for n, s in st.items() if pad_min.get(n, (0,))[0] >= 0.5}
    fins = finishers(st)
    print(f"fights: on {sum(s == 'on' for s in st.values())}, off {sum(s == 'off' for s in st.values())}"
          f" ({'copies' if a.copies else 'online, A/B v2r_1216 cross fr'}, since {a.since})")
    blk = {s: [] for s in ("on", "off")}           # per fight: its finishers on a blocker
    days = {s: set() for s in ("on", "off")}
    for s in ("on", "off"):
        rows = [x for n, v in fins.items() if st[n] == s for x in v]
        onb = [x for x in rows if x[1] == "blocking"]
        print(f"\n== read {s}: {len(rows)} FBC finishers, {len(onb)} on a blocker")
        print("finisher  his state             n   hit  blk stuff whiff  dmg/try back/try  net 2.5s")
        agg = defaultdict(list)
        for x in rows:
            agg[(x[0], "ALL")].append(x)
            agg[(x[0], x[1])].append(x)
        for key in sorted(agg, key=lambda kk: (kk[0], kk[1] != "ALL", -len(agg[kk]))):
            g = agg[key]
            if key[1] != "ALL" and len(g) < 3:
                continue
            m = len(g)
            print(f"{key[0]:8s}  {key[1][:20]:20s} {m:4d} {sum(x[2] for x in g):5d} {sum(x[3] for x in g):4d}"
                  f" {sum(x[4] for x in g):5d} {sum(x[5] for x in g):5d}  {sum(x[6] for x in g) / m:7.3f}"
                  f"  {sum(x[7] for x in g) / m:7.3f}  {np.nanmean([x[8] for x in g]):+7.3f}")
        if onb:
            print(f"on a blocker: throw {sum(x[0] == 'throw' for x in onb) / len(onb):.0%} of finishers")
        for n, v in fins.items():
            if st[n] == s:
                b = [x[8] for x in v if x[1] == "blocking" and np.isfinite(x[8])]
                if b:
                    blk[s].append(b)
                    days[s].add(n[:4])

    def per_fin(fights):
        allx = [x for f in fights for x in f]
        return sum(allx) / max(1, len(allx))

    d, lo, hi = redraw(blk, per_fin)
    nb = {s: sum(len(f) for f in blk[s]) for s in blk}
    print(f"\nprimary (net over 2.5 s per finisher on a blocker), on - off: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
          f"   finishers on a blocker: on {nb['on']}, off {nb['off']}; days on {len(days['on'])}, off "
          f"{len(days['off'])}")
    nets = {s: [pad_min[n] for n in st if st[n] == s] for s in ("on", "off")}

    def per_min(fights):
        return sum(x[1] - x[2] for x in fights) / max(1e-9, sum(x[0] for x in fights))

    hd, hlo, hhi = redraw(nets, per_min, seed=1)
    print(f"harm check (net a minute with the pad), on - off: {hd:+.3f} [{hlo:+.3f}, {hhi:+.3f}]")
    ready = all(nb[s] >= MIN_SIT and len(days[s]) >= MIN_DAYS for s in nb)
    if not ready:
        print(f"verdict: not yet (each state needs {MIN_SIT}+ finishers on a blocker from {MIN_DAYS}+ days)")
    elif lo > 0 and not hhi < 0:
        print("verdict: the read stays on")
    elif hi < 0 or hhi < 0:
        print("verdict: the read goes off")
    elif all(nb[s] >= STOP_SIT for s in nb):
        print(f"verdict: nothing shown at {STOP_SIT} a state: the read goes off (the default), a null result")
    else:
        print("verdict: nothing shown yet")
    print("by state, finisher kinds:", {s: dict(Counter(x[0] for n, v in fins.items() if st[n] == s for x in v))
                                        for s in ("on", "off")})


if __name__ == "__main__":
    main()

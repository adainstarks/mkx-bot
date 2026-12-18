"""The far teleport against each move of his, next to guarding the same move (12-17).

For every pick the bot made 250+ away while he was in an attack (action 0x52/0x53), grouped by his character and
the move he was in at the pick (its movedata func): the teleport family (teleport, R_tele, ex_teleport) and the guard
family (crouch, block, block_low, guard, wait, walk_f) made in the same spots, each with its count, net (dealt -
taken, bars) per pick and per 60 frames. A decision k spans (frame[k-1], frame[k]]: a chunk's "frame" is where a
decision ENDS (mkx/runner.py records out.state.frame).

    python tools/analysis/tele_vs_guard.py --runs "121[4567]_*_h*_s*" --since 1214_0000
    python tools/analysis/tele_vs_guard.py ... --write data/moves/tele_table.json

--write keeps the moves where the teleport did worse: at least --min-tele teleport picks and --min-guard guard picks,
a net per pick below 0 and a net per 60 frames at least --margin below the guard family's (PolicyBot.TELE_TABLE
reads the file). Runs with the gun guard on (meta gun_guard) are left out: they hold the teleport there.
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

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)

from mkx import movedata  # noqa: E402

TELES = ("teleport", "R_tele", "ex_teleport")
GUARDS = ("crouch", "block", "block_low", "guard", "wait", "walk_f")
TELE_HASHES = {0xdde88898, 0x774b5d4b, 0xf7f56b64, 0x3ba8192f, 0x1f992208}


def scan(runs_glob: str, since: str, gap_min: float = 250.0) -> dict:
    res = collections.defaultdict(lambda: {"t": [0, 0.0, 0, 0], "g": [0, 0.0, 0, 0]})
    for r in sorted(glob.glob(runs_glob)):
        if os.path.basename(r)[:11] < since:
            continue
        try:
            m = json.load(open(os.path.join(r, "meta.json")))
        except (OSError, ValueError):
            continue
        if m.get("me") != "char_scorpion_a" or "macros" not in m or m.get("gun_guard") or m.get("tele_table"):
            continue
        me = int(m.get("player", 0) or 0)
        b, o = (1, 9) if me == 0 else (9, 1)
        raws, df, da, dd, dt = [], [], [], [], []
        for ch in sorted(glob.glob(os.path.join(r, "chunk_*.npz"))):
            try:
                with np.load(ch) as z:
                    raws.append(z["raw"]); df.append(z["frame"]); da.append(z["action"])
                    dd.append(z["dealt"]); dt.append(z["taken"])
            except (OSError, ValueError, KeyError):
                pass
        if not raws:
            continue
        raw = np.concatenate(raws); df = np.concatenate(df); da = np.concatenate(da)
        dd = np.concatenate(dd); dt = np.concatenate(dt)
        mac = m["macros"]
        opp = m.get("opp_char") or ""
        mh = raw[:, 19 if me == 0 else 21].astype(np.int64) & 0xFFFFFFFF
        oh = raw[:, 21 if me == 0 else 19].astype(np.int64) & 0xFFFFFFFF
        oa = raw[:, o + 5].astype(np.int64) & 0xFFFF
        gap = np.abs(raw[:, b + 3] - raw[:, o + 3])
        idx = {int(f): i for i, f in enumerate(raw[:, 0].astype(np.int64))}
        for k in range(1, len(df)):
            nm = mac[int(da[k])] if 0 <= int(da[k]) < len(mac) else ""
            kind = "t" if nm in TELES else "g" if nm in GUARDS else None
            if kind is None:
                continue
            i0, i1 = idx.get(int(df[k - 1])), idx.get(int(df[k]))
            if (i0 is None or i1 is None or i1 <= i0 or gap[i0] < gap_min
                    or (int(oa[i0]) >> 8) not in (0x52, 0x53)):
                continue
            e = movedata.by_hash(opp, int(oh[i0])) or {}
            v = res[(opp, e.get("func", f"{int(oh[i0]):08x}"))][kind]
            v[0] += 1
            v[1] += float(dd[k]) - float(dt[k])
            v[2] += i1 - i0
            if kind == "t":
                v[3] += bool(np.isin(mh[i0:i1 + 1], list(TELE_HASHES)).any())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="121[4567]_*_h*_s*", help="run folders (glob) under --root")
    ap.add_argument("--root", default="data/runs_xcheck")
    ap.add_argument("--since", default="1214_0000")
    ap.add_argument("--min-tele", type=int, default=8)
    ap.add_argument("--min-guard", type=int, default=5)
    ap.add_argument("--margin", type=float, default=0.015, help="per 60 frames, bars")
    ap.add_argument("--write", default="")
    a = ap.parse_args()
    res = scan(os.path.join(a.root, a.runs), a.since)
    rows = []
    for (opp, fn), v in res.items():
        t, g = v["t"], v["g"]
        if t[0] < a.min_tele or g[0] < a.min_guard:
            continue
        rows.append(dict(opp=opp, func=fn, tele_n=t[0], tele_out=round(t[3] / t[0], 3),
                         tele_pick=round(t[1] / t[0], 4), tele_rate=round(t[1] / max(t[2], 1) * 60, 4),
                         guard_n=g[0], guard_pick=round(g[1] / g[0], 4), guard_rate=round(g[1] / max(g[2], 1) * 60, 4)))
    rows.sort(key=lambda x: x["tele_rate"] - x["guard_rate"])
    keep = [x for x in rows if x["tele_pick"] < 0 and x["tele_rate"] - x["guard_rate"] <= -a.margin]
    print(f"{len(rows)} moves with tele n >= {a.min_tele} and guard n >= {a.min_guard}; {len(keep)} where the teleport"
          f" did worse (net < 0 a pick, {a.margin} per 60 frames below guarding):")
    for x in rows[:60]:
        mark = "*" if x in keep else " "
        print(f" {mark} {x['opp'].replace('char_', ''):16s} {x['func']:32s} tele {x['tele_n']:4d} out {x['tele_out']:.2f}"
              f" {x['tele_pick']:+.3f} {x['tele_rate']:+.3f}/60f | guard {x['guard_n']:4d} {x['guard_pick']:+.3f}"
              f" {x['guard_rate']:+.3f}/60f")
    if a.write:
        out = {"made": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "runs": a.runs, "since": a.since,
               "min_tele": a.min_tele, "min_guard": a.min_guard, "margin": a.margin, "moves": keep}
        with open(a.write + ".new", "w") as f:
            json.dump(out, f, indent=1)
        os.replace(a.write + ".new", a.write)
        print("wrote", a.write, len(keep), "moves")


if __name__ == "__main__":
    main()

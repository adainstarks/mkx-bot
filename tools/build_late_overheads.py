"""Late overheads (12-16: Ninjutsu Scorpion's sword spam beat the bot every time): opponent moves the game marks
overhead only late in their start-up. Ninjutsu Scorpion's f+2 (SC_ATTACK2TOWARDS_TRAIT1) reads mid in his
AttackProps (Fighter.block_req) for its first 17-19 frames and overhead only 2-4 frames before it lands (online
12-07: 5 of 5 against a crouch-block that stood at the label, too late). Built from the recordings' per-frame move
hash and block_req (12-04 on): for each opponent move (character, move hash) that attacks, how often the game's
label showed overhead inside it, the frame it first did (median), and how often it showed a low (any low: left out,
standing early would eat it). Writes data/moves/late_overheads.json {base char: {hash hex: {...}}}; Env.LATE_OVERHEAD
(train.py --late-overhead on) stands from the first frame of every move there.

usage: python tools/build_late_overheads.py RUNS_DIR[,RUNS_DIR...] [OUT] [--minutes M]"""
import glob
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
LOWS, OVERHEAD = (2, 4), 3                  # mkx.state._BLOCK_NAMES: 2 and 4 low, 3 overhead
ATTACK = (0x52, 0x53)


def base_char(name: str) -> str:
    return name[:-1] + "a" if name.startswith("char_") else name


def scan(run: str, acc) -> int:
    try:
        m = json.load(open(os.path.join(run, "meta.json")))
    except Exception:
        return 0
    opp = m.get("opp_char")
    if not opp:
        return 0
    me = int(m.get("player", 0) or 0)
    hc, bc, ac = (21, 22, 14) if me == 0 else (19, 20, 6)
    raws = []
    for ch in sorted(glob.glob(os.path.join(run, "chunk_*.npz"))):
        try:
            with np.load(ch) as z:
                r = z["raw"]
                if r.ndim == 2 and r.shape[1] >= 23:
                    raws.append(r[:, [hc, bc, ac]])
        except Exception:
            pass
    if not raws:
        return 0
    raw = np.concatenate(raws)
    h = raw[:, 0].astype(np.int64) & 0xFFFFFFFF
    b = raw[:, 1].astype(np.int64)
    cls = (raw[:, 2].astype(np.int64) >> 8) & 0xFF
    cut = np.flatnonzero(np.diff(h) != 0) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(h)]
    g = acc[base_char(opp)]
    n = 0
    for s, e in zip(starts, ends):
        if h[s] == 0 or s == 0:
            continue
        seg_c = cls[s:e]
        if not np.isin(seg_c, ATTACK).any():
            continue
        seg_b = b[s:e]
        rec = g[int(h[s])]
        rec[0] += 1
        oh = np.flatnonzero(seg_b == OVERHEAD)
        if len(oh):
            rec[1] += 1
            rec[3].append(int(oh[0]))
        if np.isin(seg_b, LOWS).any():
            rec[2] += 1
        n += 1
    return n


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    minutes = 20.0
    if "--minutes" in sys.argv:
        minutes = float(sys.argv[sys.argv.index("--minutes") + 1])
        args = [a for a in args if a != str(sys.argv[sys.argv.index("--minutes") + 1])]
    # 12-16: several folders, comma-separated (Hamilton: the guard test's runs_gtest, runs_xcheck, the learners' runs);
    # each run once (by name), every online fight first, then the newest of the rest
    seen, online, rest = set(), [], []
    for runs_dir in args[0].split(","):
        if not os.path.isdir(runs_dir):
            continue
        for d in os.listdir(runs_dir):
            if not (d[:4].isdigit() and d >= "1204") or d in seen:
                continue
            seen.add(d)
            (online if "online" in d else rest).append((d, os.path.join(runs_dir, d)))
    online.sort(reverse=True)
    rest.sort(reverse=True)
    out = args[1] if len(args) > 1 else os.path.join(ROOT, "data", "moves", "late_overheads.json")
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, []]))
    t0, nr, ni = time.time(), 0, 0
    for _d, path in online + rest:                  # every online fight first, then the newest copies
        if time.time() - t0 > minutes * 60:
            break
        ni += scan(path, acc)
        nr += 1
    try:
        from mkx import movedata
    except Exception:
        movedata = None
    table, report = {}, []
    for ch, g in acc.items():
        keys = {}
        if movedata is not None:
            try:
                keys = {h: e.get("key", "") for h, e in movedata._hashes(ch).items()}
            except Exception:
                keys = {}
        for h, (n, n_oh, n_low, first) in g.items():
            if n_oh >= 2 and n_low == 0:
                med = float(np.median(first))
                table.setdefault(ch, {})[f"{h:#010x}"] = {"key": keys.get(h, ""), "n": n, "n_overhead": n_oh,
                                                         "first_overhead": med}
                report.append((med, ch, keys.get(h, hex(h)), n, n_oh))
    meta = {"built": time.strftime("%Y-%m-%d %H:%M"), "runs": nr, "online_runs": min(nr, len(online)),
            "moves_seen": ni, "rule": "overhead label seen in 2+ uses, never a low", "sources": args[0]}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump({"_meta": meta, **table}, f, indent=1, sort_keys=True)
    os.replace(out + ".tmp", out)
    print(f"{nr} runs ({meta['online_runs']} online), {ni} opponent attack moves; {len(report)} overhead moves -> {out}")
    for med, ch, k, n, n_oh in sorted(report, reverse=True)[:40]:
        print(f"  {ch:26s} {k:40s} label at +{med:4.1f} (overhead in {n_oh} of {n})")


if __name__ == "__main__":
    main()

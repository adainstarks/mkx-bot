"""How far each move carries the opponent away from the bot after the bot
blocks it, counted from the bot's first free frame (the end of its
blockstun), for the punish-by-recovery reach check (mkx/env.py).

12-04 night: a blocked Sonya Air Strike bounces her up and then slides her
back ~80 units over ~16 rows; the bot's punish checked reach against her
speed on one frame, which is about 0 at the moment the bot is free, so
punishes that started at 135-148 whiffed at ~220. This table holds, per
opponent character and move (the script function name, as env.py names it),
the median and 75th-percentile distance she has moved away t frames after
the bot is free, t = 0..FRAMES, from every such block in the recorded runs.
A sample stops counting when she is hit or leaves her attack (her move is
over: from there the punish window is closed anyway) and keeps its last
value.

    python tools/block_slide.py [--runs data/runs] [--out data/moves/block_slide.json]
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from mkx import movedata  # noqa: E402

FRAMES = 60
MIN_N = 3


def move_name(char: str, h: int) -> str:
    """The name env.py gives a move hash (its script function, else hex)."""
    return (movedata.by_hash(char, int(h)) or {}).get("func", f"{int(h) & 0xFFFFFFFF:08x}")


def run_samples(d: Path, out: dict) -> int:
    try:
        meta = json.loads((d / "meta.json").read_text())
    except Exception:
        return 0
    char = movedata.base_char(meta.get("opp_char", ""))
    if not char:
        return 0
    zl = []
    for f in sorted(d.glob("chunk_*.npz")):
        try:
            zl.append(np.load(f)["raw"])
        except Exception:
            pass
    if not zl:
        return 0
    R = np.concatenate(zl)
    if R.shape[1] < 23:
        return 0
    me, q = int(meta.get("player", 0)), 1 - int(meta.get("player", 0))
    fr = R[:, 0].astype(np.int64)
    km = (R[:, 6 + 8 * me].astype(np.int64) >> 8) & 0xFF
    ko = (R[:, 6 + 8 * q].astype(np.int64) >> 8) & 0xFF
    ph = R[:, 8 + 8 * q].astype(np.int64)
    ho = R[:, 19 + 2 * q].astype(np.int64)
    ym, yq = R[:, 4 + 8 * me].astype(np.float64), R[:, 4 + 8 * q].astype(np.float64)
    lq = R[:, 1 + 8 * q]
    stun = np.isin(km, (0x4A, 0x4B))
    n = 0
    for i in np.flatnonzero(stun[:-1] & ~stun[1:]) + 1:
        if i + FRAMES >= len(R) or fr[i + FRAMES] - fr[i] != FRAMES:
            continue
        if ko[i] not in (0x52, 0x53) or ph[i] != 3:
            continue
        side = 1.0 if yq[i] >= ym[i] else -1.0
        d = np.zeros(FRAMES + 1)
        last = 0.0
        on = True
        for t in range(1, FRAMES + 1):
            j = i + t
            if on and (ko[j] not in (0x52, 0x53) or lq[j] < lq[j - 1] - 1e-4):
                on = False
            if on:
                last = (yq[j] - yq[i]) * side
            d[t] = last
        out[(char, move_name(char, ho[i]))].append(d)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(ROOT / "data" / "runs"))
    ap.add_argument("--out", default=str(ROOT / "data" / "moves" / "block_slide.json"))
    a = ap.parse_args()
    samples: dict = defaultdict(list)
    runs = sorted(p for p in Path(a.runs).iterdir() if p.is_dir())
    total = sum(run_samples(d, samples) for d in runs)
    table: dict = {}
    for (char, move), ds in sorted(samples.items()):
        if len(ds) < MIN_N:
            continue
        D = np.stack(ds)
        table.setdefault(char, {})[move] = {
            "n": len(ds),
            "median": [round(float(x), 1) for x in np.median(D, axis=0)],
            "p75": [round(float(x), 1) for x in np.percentile(D, 75, axis=0)],
        }
    Path(a.out).write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "frames": FRAMES,
                                       "runs": len(runs), "blocks": total, "chars": table}))
    print(f"{len(runs)} runs, {total} blocks with him recovering, "
          f"{sum(len(v) for v in table.values())} moves with >= {MIN_N} -> {a.out}")


if __name__ == "__main__":
    main()

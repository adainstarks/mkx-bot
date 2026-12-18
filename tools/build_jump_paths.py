"""Forward-jump paths per character (12-05): how far a forward jump has carried the
jumper along the stage (toward the side he faced at take-off) and how high he is,
f frames after take-off, f = 0..FRAMES-1. Every character's forward jump follows
the same path each time (12-05, h6 runs: the spread between jumps 20 frames in is
0-13 units for every character), though not the same path for all: most travel
~5.5 units a frame all the way (215-225 in all), Scorpion, Sub-Zero, Sonya and
Kung Lao fast going up and hardly at all near the top. So the env can tell where a
jumper will be when its anti-air comes out (Env.aa_box).

From the recorded fights (the bot as P1, policy runs): the opponent's jumps with
action 0x2004 on the first airborne frame (z > 1), 34-42 frames long, nobody hit
during them; the median per frame. Characters with fewer than MIN_JUMPS use the
median over all jumps ("default").

    python tools/build_jump_paths.py [--since MMDD] [--out FILE] [--runs DIR]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "moves" / "jump_paths.json"
FRAMES = 46
MIN_JUMPS = 12
FORWARD_JUMP = 0x2004


def jumps_in(raw: np.ndarray):
    """(travel, height) arrays over FRAMES frames for each clean forward jump of P2."""
    n = len(raw)
    y1, y2, z2, l1, l2 = raw[:, 4], raw[:, 12], raw[:, 13], raw[:, 1], raw[:, 9]
    a2 = raw[:, 14].astype(np.int64)
    air = z2 > 1
    for j in np.nonzero(air[1:] & ~air[:-1])[0] + 1:
        if a2[j] != FORWARD_JUMP or j + FRAMES >= n:
            continue
        land = j
        while land < n - 1 and air[land]:
            land += 1
        if not 34 <= land - j <= 42:
            continue
        if np.ptp(l1[j:land + 1]) > 1e-6 or np.ptp(l2[j:land + 1]) > 1e-6:
            continue
        dirn = 1.0 if y1[j] > y2[j] else -1.0          # he jumps toward the bot
        yield dirn * (y2[j:j + FRAMES] - y2[j]), z2[j:j + FRAMES].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="1203", help="first run day, MMDD (run folders start with it)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs", help="folder of recorded runs")
    a = ap.parse_args()
    per: dict[str, list] = defaultdict(list)
    for d in sorted(a.runs.iterdir()):
        if not re.match(r"^\d{4}_\d{4,6}_", d.name) or d.name[:4] < a.since or not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("bot") != "policy" or int(meta.get("player", 0)) != 0 or not meta.get("opp_char"):
            continue
        chunks = []
        for f in sorted(d.glob("chunk_*.npz")):
            try:
                with np.load(f) as z:
                    chunks.append(z["raw"])
            except Exception:
                pass
        if chunks:
            per[meta["opp_char"]].extend(jumps_in(np.concatenate(chunks)))
    def summary(js):
        tr = np.array([t for t, _ in js]); ht = np.array([h for _, h in js])
        return {"n": len(js), "travel": np.round(np.median(tr, axis=0), 1).tolist(),
                "height": np.round(np.median(ht, axis=0), 1).tolist(),
                "spread20": round(float(np.subtract(*np.percentile(tr[:, 20], [75, 25]))), 1)}
    out = {"about": "forward jump (0x2004) path per character: travel toward the bot and height, "
                    "f frames after take-off (tools/build_jump_paths.py)",
           "frames": FRAMES, "chars": {}}
    every = []
    for ch in sorted(per):
        js = per[ch]
        every += js
        if len(js) >= MIN_JUMPS:
            out["chars"][ch] = summary(js)
            s = out["chars"][ch]
            print(f"{ch:18s} n {s['n']:4d}  travel at 10/20/30/40: "
                  f"{s['travel'][10]:5.0f} {s['travel'][20]:5.0f} {s['travel'][30]:5.0f} {s['travel'][40]:5.0f}"
                  f"  height {s['height'][10]:4.0f} {s['height'][20]:4.0f} {s['height'][30]:4.0f}  spread@20 {s['spread20']}")
        else:
            print(f"{ch:18s} n {len(js):4d}  (default)")
    out["default"] = summary(every)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"default from {len(every)} jumps -> {a.out}")


if __name__ == "__main__":
    main()

"""Step 1 of turning a recorded session into training data: clean frames.

    python tools/human_clean.py SESSION

Reads data/matches/SESSION/chunk_*.npz and labels.json, keeps only the
labelled stretches, removes online rollback duplicates (keeps the last,
corrected sample of every frame number, in frame order) and writes
data/matches/SESSION/clean.npz with one row per game frame:

    stretch, frame, t
    per player p (1, 2): life, meter, stamina, x, y, z, action, flags, phase,
                         input (the game's player input record), lastmove
                         (PlayerInfo + 0x228)
"""
from __future__ import annotations

import datetime
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREC = lambda i: 0x30C + i * 0x2E8      # noqa: E731  input record i in the saved area


def clock(day: datetime.date, hms: str) -> float:
    """'21:05' or '21:05:30' on that day, as a timestamp."""
    h, m, sec = (hms.split(":") + ["0"])[:3]
    return datetime.datetime.combine(day, datetime.time(int(h), int(m), int(sec))).timestamp()


def stretch_bounds(session_dir: Path) -> list[tuple[int, float, float, dict]]:
    """[(id, t_start, t_end, label), ...] for the confirmed stretches.

    A stretch starts at the fight (fights.json) nearest its "from" time and
    takes in every fight that starts by its "to" time; with no "to", only
    that one fight. It ends where the next fight after those starts. An
    online set kept one fight counter for a whole matchup (2 December), while
    offline a rematch can start a new fight, so "to" lets one label cover a
    set of fights.
    """
    labels = json.loads((session_dir / "labels.json").read_text())
    fights = json.loads((session_dir / "fights.json").read_text())
    starts = sorted(f["start"] for f in fights)
    day = datetime.datetime.fromtimestamp(starts[0]).date()
    out = []
    for k, s in enumerate(labels["stretches"]):
        if "confirmed" not in s["confidence"]:
            continue
        # a session can run past midnight: take the day that lands nearer a fight
        t0 = min((clock(day + datetime.timedelta(days=dd), s["from"]) for dd in (0, 1)),
                 key=lambda v: min(abs(v - w) for w in starts))
        t0 = min(starts, key=lambda v: abs(v - t0))          # snap to the stretch start
        last = t0
        if s.get("to"):
            t_to = clock(datetime.datetime.fromtimestamp(t0).date(), s["to"])
            if t_to < t0 - 60:                               # "to" is after midnight
                t_to += 86400
            last = max(v for v in starts if v <= max(t_to, t0))
        later = [v for v in starts if v > last + 1]
        t1 = later[0] if later else float("inf")
        out.append((k, t0, t1, s))
    return out


def main(session: str) -> None:
    d = ROOT / "data" / "matches" / session
    bounds = stretch_bounds(d)
    cols = defaultdict(list)
    for f in sorted(glob.glob(str(d / "chunk_*.npz"))):
        with np.load(f) as c:
            t = c["t"]
            sid = np.full(len(t), -1)
            for k, t0, t1, _ in bounds:
                sid[(t >= t0) & (t < t1)] = k
            keep = sid >= 0
            if not keep.any():
                continue
            cols["stretch"].append(sid[keep])
            cols["frame"].append(c["frame"][keep])
            cols["t"].append(t[keep])
            inp = c["inputs"][keep]
            for p in (1, 2):
                o = c[f"obj{p}"][keep]
                a = c[f"actor{p}"][keep]
                info = c[f"info{p}"][keep]
                f32 = lambda arr, off: arr[:, off:off + 4].copy().view("<f4")[:, 0]  # noqa: E731
                u32 = lambda arr, off: arr[:, off:off + 4].copy().view("<u4")[:, 0]  # noqa: E731
                cols[f"life{p}"].append(f32(o, 0xA38))
                cols[f"action{p}"].append(u32(o, 0xA2C))
                cols[f"flags{p}"].append(u32(o, 0xA28))
                cols[f"phase{p}"].append(u32(o, 0xC78))
                cols[f"x{p}"].append(f32(a, 0xE8))
                cols[f"y{p}"].append(f32(a, 0xEC))
                cols[f"z{p}"].append(f32(a, 0xF0))
                cols[f"meter{p}"].append(f32(info, 0x28C))
                cols[f"stamina{p}"].append(f32(info, 0x244))
                cols[f"lastmove{p}"].append(u32(info, 0x228))
                cols[f"input{p}"].append(inp[:, PREC(3 + p):PREC(3 + p) + 4].copy().view("<u4")[:, 0])
    x = {k: np.concatenate(v) for k, v in cols.items()}
    # rollbacks: per stretch, the last sample of each frame number, in frame order
    order = []
    for k, *_ in bounds:
        idx = np.flatnonzero(x["stretch"] == k)
        last = {}
        for i in idx:
            last[int(x["frame"][i])] = i
        order.extend(last[v] for v in sorted(last))
    order = np.array(order)
    clean = {k: v[order] for k, v in x.items()}
    np.savez_compressed(d / "clean.npz", **clean)
    meta = []
    for k, t0, t1, s in bounds:
        m = clean["stretch"] == k
        fr = clean["frame"][m]
        gaps = np.diff(fr)
        meta.append({"stretch": k, **s, "frames": int(m.sum()),
                     "minutes": round(int(m.sum()) / 3600, 2),
                     "rollback_samples_removed": int((x["stretch"] == k).sum() - m.sum()),
                     "missing_frames": int((gaps[gaps > 1] - 1).sum())})
    (d / "clean.json").write_text(json.dumps(meta, indent=1))
    for s in meta:
        p1 = f"{s.get('p1_who', 'William')} {s.get('p1', s.get('william', '?'))}"
        p2 = f"{s.get('p2_who', 'Gus')} {s.get('p2', s.get('gus', '?'))}"
        print(f"stretch {s['stretch']} {s['from']} {s['minutes']:5.1f} min  P1 {p1:<32s} "
              f"P2 {p2:<28s} rollback samples removed {s['rollback_samples_removed']}, "
              f"missing frames {s['missing_frames']}")


if __name__ == "__main__":
    main(sys.argv[1])

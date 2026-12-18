"""Summarise a match recording: frames, dropped frames, size, who fought.

    python tools/check_recording.py                 (newest folder in data/matches)
    python tools/check_recording.py data/matches/1202_0100_gus
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) > 1:
        d = Path(sys.argv[1])
    else:
        d = Path(sorted(glob.glob(str(ROOT / "data" / "matches" / "*")))[-1])
    files = sorted(glob.glob(str(d / "chunk_*.npz")))
    if not files:
        raise SystemExit(f"{d}: no chunks yet")
    frame, t, fight, keys = [], [], [], 0
    for f in files:
        with np.load(f) as c:
            frame.append(c["frame"])
            t.append(c["t"])
            fight.append(c["fight"])
            keys += int(np.unpackbits(c["keys"]).sum())
    frame, t, fight = np.concatenate(frame), np.concatenate(t), np.concatenate(fight)
    size = sum(os.path.getsize(f) for f in files)
    steps = np.diff(frame)
    same_fight = np.diff(fight) == 0
    gaps = steps[same_fight & (steps > 0) & (steps < 600)]
    dropped = int((gaps - 1).sum())
    print(f"{d.name}: {len(frame)} frames = {len(frame) / 3600:.1f} min of fighting, "
          f"{len(files)} files, {size / 1e6:.1f} MB")
    print(f"dropped frames: {dropped} ({100 * dropped / max(len(frame), 1):.2f}%)")
    print(f"key-down samples: {keys}")
    meta = json.loads((d / "meta.json").read_text())
    for i, fi in enumerate(meta.get("fights", []), 1):
        n = int((fight == i).sum())
        print(f"  fight {i} at {fi['time']}: {fi['p1']} vs {fi['p2']}, {n / 60:.0f} s")


if __name__ == "__main__":
    main()

"""Measure when ranged throws reach the bot, per move, from recorded runs, and
write data/moves/proj_arrival.json for the projectile dodge (env._proj_dodge).

    python tools/proj_arrival.py data/runs [more run dirs ...]

For every throw the tracker would see (the opponent's hash changes into
projectiles.table at gap >= MIN_GAP, nothing tracked yet, no skipped frames in
the next 110), the first fresh contact of the bot (hit reaction or blockstun,
gap still >= 80 so it is the projectile) is taken as its arrival, k frames
after the first hash. 12-04 night, 323 runs, 8,027 throws: k - gap/22 has
p1 -2.6, p5 0.7, median 13.8 pooled, and the move table's start-up does not
predict it (the first guess, start-up + gap/22, was 10-30 frames late for
most named moves). So the dodge uses gap/22 + a per-move offset: the 5th
percentile of k - gap/22 minus 1 (moves with 15+ contacts at k >= 5, capped
at 20), DEFAULT for the rest (pooled p1, rounded down). Replayed at the
first seen frame, with the dodge's own limits (15 frames to arrival, he
busy 33+): the per-move table takes 79% of the real chances, 0.1% of the
dodges it allows would have been hit first; one offset of -3 for all: 49%.
Contacts closer than 5 frames to the first hash are an earlier projectile.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
import numpy as np  # noqa: E402

from mkx import movedata, projectiles  # noqa: E402

CONTACT = (0x46, 0x4A, 0x4B)
SPEED = 22.0
DEFAULT = -3.0
CAP = 20.0
MIN_N = 15
OUT = _ROOT / "data" / "moves" / "proj_arrival.json"


def events(roots):
    for root in roots:
        for d in sorted(Path(root).iterdir()):
            mf = d / "meta.json"
            if not mf.exists():
                continue
            try:
                meta = json.loads(mf.read_text())
            except Exception:
                continue
            opp = meta.get("opp_char")
            if not opp or not projectiles.table(opp):
                continue
            zs = []
            for f in sorted(d.glob("chunk_*.npz")):
                try:
                    zs.append(np.load(f)["raw"])
                except Exception:
                    pass
            if not zs:
                continue
            try:
                R = np.concatenate(zs)
            except ValueError:
                continue
            if R.shape[1] < 23 or len(R) < 200:
                continue
            me = int(meta.get("player", 0))
            q = 1 - me
            tab, names = projectiles.table(opp), movedata._hashes(opp)
            kind = (R[:, 6 + 8 * me].astype(np.int64) >> 8) & 0xFF
            contact = np.isin(kind, CONTACT)
            gap = np.abs(R[:, 4 + 8 * me] - R[:, 4 + 8 * q])
            ho = R[:, 19 + 2 * q].astype(np.int64)
            fr = R[:, 0].astype(np.int64)
            busy_until = -1
            for i in np.flatnonzero(ho[1:] != ho[:-1]) + 1:
                h = int(ho[i])
                if h not in tab or gap[i] < projectiles.MIN_GAP or i <= busy_until:
                    continue
                end = i + 110
                if end > len(R) or fr[end - 1] - fr[i] != end - 1 - i:
                    continue
                busy_until = i + projectiles.flight(gap[i], tab[h][0])
                if contact[i]:
                    continue
                seg = contact[i:end]
                fresh = [int(k) for k in np.flatnonzero(seg[1:] & ~seg[:-1]) + 1 if gap[i + k] >= 80]
                e = names.get(h, {})
                yield opp, projectiles.move_name(e) or hex(h), float(gap[i]), (fresh[0] if fresh else -1)


def main():
    roots = sys.argv[1:] or [str(_ROOT / "data" / "runs")]
    res = defaultdict(list)
    n = 0
    for char, name, gap, k in events(roots):
        n += 1
        if k >= 5:
            res[f"{char}|{name}"].append(k - gap / SPEED)
    offsets = {key: round(min(float(np.percentile(v, 5)) - 1.0, CAP), 1)
               for key, v in sorted(res.items()) if len(v) >= MIN_N}
    OUT.write_text(json.dumps({
        "about": "frames from a throw's first seen hash to its arrival >= gap/speed + offset "
                 "(tools/proj_arrival.py; per move: p5 - 1, capped; default: the rest)",
        "speed": SPEED, "default": DEFAULT, "throws": n, "offsets": offsets}, indent=1), encoding="utf-8")
    print(f"{n} throws, {len(offsets)} moves with their own offset -> {OUT}")


if __name__ == "__main__":
    main()

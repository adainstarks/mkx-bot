"""data/moves/high_misses.json: blocked moves that the bot's high attacks pass over (12-11).

Input: a scan of the bot's first attack after every block (tools/punish_scan.py). Kept: attacks that had the reach
(data/moves/punish_reach.json: 70% or more from that gap) and were out at least a row before he could act
(attack_props). A move where its highs touched under 70% of what the gap promises, over five or more, is listed as
[touched, promised] so Env.punish_exact can weigh them; everything else is left out.

    python tools/build_high_misses.py AFTERBLOCK.npz
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import attack_props, movedata  # noqa: E402
from mkx.punish_table import touch  # noqa: E402

HIGHS = {"attack1", "attack2", "attack3", "attack4", "attack2down"}
OUT = ROOT / "data" / "moves" / "high_misses.json"


def main():
    z = np.load(sys.argv[1])
    a, cols, chars = z["A"], [str(x) for x in z["cols"]], [str(x) for x in z["chars"]]
    c = {k: a[:, i] for i, k in enumerate(cols)}
    reach = json.loads((ROOT / "data" / "moves" / "punish_reach.json").read_text())["char_scorpion_a/Hellfire"]
    func = {h: (movedata.by_hash("char_scorpion_a", int(h)) or {}).get("func") for h in set(c["bh"].tolist())}
    g = defaultdict(lambda: [0, 0.0, 0])
    for i in np.flatnonzero((c["still"] == 1) & (c["h2"] != 0)):
        f = func[int(c["bh"][i])]
        e = reach.get(f)
        if f not in HIGHS or not e:
            continue
        ch, t, h = chars[c["char"][i]], int(c["trait"][i]), int(c["h2"][i])
        row = attack_props.row(ch, t, h)
        if row is None or row.block <= 0 or c["press"][i] + e["first"] > row.block - c["es2"][i] - 1:
            continue
        p = touch(e["stand"], float(c["gapa"][i]))
        if p < .7:
            continue
        for tt in {t, 0}:
            s = g[(ch, tt, h)]
            s[0] += int(0 < c["c"][i] <= e["first"] + 4)
            s[1] += p
            s[2] += 1
    out, n = {}, 0
    for (ch, t, h), (hit, want, k) in sorted(g.items()):
        if t >= 0 and k >= 5 and hit < .7 * want:
            out.setdefault(ch, {}).setdefault(str(t), {})[attack_props.fold(h)] = [hit, round(want, 1)]
            n += 1
    OUT.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(n, "moves ->", OUT)


if __name__ == "__main__":
    main()

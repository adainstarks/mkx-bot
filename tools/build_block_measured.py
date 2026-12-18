"""data/moves/block_measured.json: what the recordings add to the game's own attack table (attack_props.json).

Input: a scan of every blocked hit in the recorded runs (tools/blocked_hits_scan.py, run on Hamilton: one row per
contact with his move, the contact's offset in it, whether another hit followed, and the row each fighter was free).

Three things per (character, variation, move), keyed as attack_props.json (the 20-bit fold of the move's script hash):

  free: when he can act again after the bot blocked the move's last hit, only where the game's table has no row (the
        follow-up states a blocked special turns into: BlockSlide, SpearBlock, AssassinateBlock ...) or where his free
        row in the recordings is another one (projectiles, moves that end a fixed time after they touch):
        ["s", rows] = rows after his move's start, ["c", rows] = rows after the contact, with the share of blocks
        within a row of it; "loose" (no rule fits 60% of them) = the 15th percentile after the contact, so the window
        is never taken for longer than it nearly always is. A state seen too rarely for a rule: "few" = the shortest of
        its one to four clean endings, "atleast" = how long he was still stuck when something cut it short. Character
        "*": states every character shares (JumpForwardAtk1Block ...), pooled.
        Where the contact's offset in the move tells two endings apart, "free" is a list of [offsets up to, kind, rows,
        share]: Sub-Zero's ice ball up close and from afar, Reptile's moves with his speed-up on (they touch earlier
        and end earlier).
  stun: the bot's blockstun in rows, only where it is not the game's (victim_block - 1): a number, or a list of
        [offsets up to, rows] as above.
  last: for a move that can hit more than once, the first offset (rows from its start) from which a contact is the
        last one at least 90% of the time: before it the bot keeps its guard up.

Chip ticks are not hits (12-11 09:40): Liu Kang's Flame Fist and Scorpion's Hellfire burn a blocking fighter once more
14 rows after their normals, inside the same blockstun and without lengthening it. 4,098 of 16,181 second contacts in
one blockstun were such ticks; counted as hits they had made the bot wait for "more hits" after every one of those
normals. A contact whose blockstun ends when one contact alone would end it is the last; what follows is left out.

Later hits that landed (12-16, --landed): the scan counts blocked contacts only, so when the bot let go of block
before a move's later hit (the exact punish pressing into it), that hit never showed as "another hit followed" and
the recordings could not learn 'last' for exactly the moves the exact punish loses to (Mileena's EX Ball Roll: hits at
about 16, 23 and 44 from its start; no row, so the bot pressed after the second and the third hit it). With --landed a
run's last contact also counts as followed when the bot was hit after the blockstun while his same move (same hash,
same start) was still on screen: the hit row from his move's start (fromstart + adv) is within his move (dur + 1).

    python tools/build_block_measured.py SCAN.npz [OUT.json] [--landed]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import attack_props, movedata  # noqa: E402

MIN_N = 5                # clean endings needed for a measured rule
FIT = 0.6                # share of the blocks within a row that makes a rule
OUT = ROOT / "data" / "moves" / "block_measured.json"


def drop_chips(c):
    """The contacts without chip ticks; a blockstun's last real hit takes over how the blockstun ended."""
    n = len(c["h"])
    first = np.ones(n, bool)
    first[1:] = c["last"][:-1] == 1              # rows come out blockstun by blockstun, contacts in order
    alone = defaultdict(list)
    for i in np.where(first & (c["last"] == 1))[0]:
        alone[(c["char"][i], c["trait"][i], c["h"][i])].append(int(c["stun"][i]))
    mode = {k: Counter(v).most_common(1)[0][0] for k, v in alone.items() if len(v) >= 3}
    keep = np.ones(n, bool)
    ends = ("last", "nk", "nd", "nh", "adv", "act", "press", "h2", "free2", "endk", "okrun")
    i = 0
    while i < n:
        j = i
        while c["last"][j] == 0 and j + 1 < n:
            j += 1
        for k in range(i, j):
            m = mode.get((c["char"][k], c["trait"][k], c["h"][k]))
            if m is not None and m > 2 and abs(int(c["stun"][k]) - m) <= 1:
                if c["h2"][j] != c["h"][k]:
                    break                        # he went on into another move: not a tick of this one
                for e in ends:
                    c[e][k] = c[e][j]
                keep[k + 1:j + 1] = False
                break
        i = j + 1
    return {k: v[keep] for k, v in c.items()}, int((~keep).sum())


def rule(s, q, row):
    """(kind, rows, share) that puts most endings within a row: the game's row, from the start or from the contact."""
    best = None
    if row is not None and row.block > 0:
        best = ("g", row.block, float(np.mean(abs(s - row.block) <= 1)))
    for kind, v in (("s", s), ("c", q)):
        m = int(np.median(v))
        f = float(np.mean(abs(v - m) <= 1))
        if best is None or f > best[2] + (.05 if best[0] == "g" else 0):
            best = (kind, m, f)
    return best


def split(off, score):
    """The contact offset that tells two endings apart: (offset, gain) or None. score(mask) -> (share, rule)."""
    n = len(off)
    whole = score(np.ones(n, bool))[0]
    best = None
    for o in np.unique(off)[:-1]:
        a = off <= o
        if a.sum() < MIN_N or (~a).sum() < MIN_N:
            continue
        f = (score(a)[0] * a.sum() + score(~a)[0] * (~a).sum()) / n
        if best is None or f > best[1]:
            best = (int(o), f)
    return best if best is not None and best[1] >= whole + .1 else None


def landed_later(c) -> np.ndarray:
    """A run's last blocked contact after which the bot was hit by the same move instance (12-16, --landed)."""
    return ((c["last"] == 1) & (c["nk"] != 1) & (c["endk"] == 1) & (c["h"] == c["h2"]) & (c["adv"] >= 0)
            & (c["fromstart"] + c["adv"] <= c["dur"] + 1))


def main():
    argv = [x for x in sys.argv[1:] if not x.startswith("--")]
    landed_on = "--landed" in sys.argv[1:]
    z = np.load(argv[0])
    a, cols, chars = z["A"], [str(x) for x in z["cols"]], [str(x) for x in z["chars"]]
    c, chips = drop_chips({k: a[:, i].copy() for i, k in enumerate(cols)})
    landed = landed_later(c) if landed_on else np.zeros(len(c["h"]), bool)
    fin = (c["last"] == 1) & (c["nk"] != 1)
    clean = fin & (c["okrun"] == 1) & (c["endk"] == 0) & (c["h"] == c["h2"]) & (c["adv"] < 130)
    after = c["adv"] + c["stun"]
    groups = defaultdict(list)
    for i, (ci, t, h) in enumerate(zip(c["char"].tolist(), c["trait"].tolist(), c["h"].tolist())):
        if h:
            groups[(ci, t, h)].append(i)
            groups[(ci, 0, h)].append(i)         # pooled over variations: the fallback
            groups[(-1, 0, h)].append(i)         # and over characters (the shared jump-attack states)
    out, stat = {}, defaultdict(int)
    for (ci, t, h), ix in sorted(groups.items()):
        if t < 0:
            continue
        ix = np.array(ix)
        ch = chars[ci] if ci >= 0 else "*"
        row = attack_props.row(ch, t, h) if ci >= 0 else None
        if ci < 0 and any(attack_props.row(chars[k], 0, h) is not None for k in set(c["char"][ix].tolist())):
            continue                             # a character's own move: not a shared state
        g = ix[clean[ix]]
        e = {}
        if len(g) >= MIN_N:
            s, q, off = c["free2"][g], after[g], c["contact"][g]

            def one(mask):
                kind, v, f = rule(s[mask], q[mask], row)
                if f < FIT:
                    return f, ["loose", int(np.percentile(q[mask], 15)), round(f, 2)]
                return f, [kind, v, round(f, 2)]

            cut = split(off, one)
            parts = [one(np.ones(len(g), bool))[1]] if cut is None else [one(off <= cut[0])[1], one(off > cut[0])[1]]
            if cut is None:
                if parts[0][0] == "g":
                    stat["game row"] += 1
                else:
                    e["free"] = parts[0]
                    stat[{"s": "from the start", "c": "from the contact"}.get(parts[0][0], "loose")] += 1
            else:
                e["free"] = [[cut[0]] + ([*parts[0]] if parts[0][0] != "g" else ["s", row.block, parts[0][2]]),
                             [999] + ([*parts[1]] if parts[1][0] != "g" else ["s", row.block, parts[1][2]])]
                stat["two endings by the contact's offset"] += 1
        elif row is None or row.block <= 0:
            # no row and under five clean endings: the shortest seen; none at all: how long he was still stuck when
            # something cut it short (at least that)
            if len(g):
                e["free"] = ["few", int(after[g].min()), len(g)]
                stat["few endings"] += 1
            else:
                cut = ix[fin[ix] & (c["okrun"][ix] == 1)]
                if len(cut):
                    e["free"] = ["atleast", int(np.median(after[cut])), len(cut)]
                    stat["only a lower bound"] += 1
                else:
                    stat["nothing"] += 1
        else:
            stat["game row, too few to check"] += 1
        # the bot's own blockstun after the last hit
        # (not one cut short by the string's next hit: his next contact has to come later than the stun's end)
        st = ix[fin[ix] & (c["okrun"][ix] == 1) & ((c["nk"][ix] == -1) | (c["nd"][ix] > c["stun"][ix] + 3))]
        if len(st) >= (MIN_N if row is not None and row.victim_block > 0 else 1):
            v, off = c["stun"][st], c["contact"][st]
            know = row.victim_block - 1 if row is not None and row.victim_block > 0 else None

            def two(mask):
                m = Counter(v[mask].tolist()).most_common(1)[0][0]
                f, fk = float(np.mean(abs(v[mask] - m) <= 1)), (0 if know is None else float(np.mean(abs(v[mask] - know) <= 1)))
                return (fk, know) if know is not None and fk >= f - .05 else (f, int(m))

            cut = split(off, two) if len(st) >= 2 * MIN_N else None
            if cut is None:
                f, m = two(np.ones(len(st), bool))
                if know is None or m != know:
                    e["stun"] = m
                    stat["stun measured" if know is None else "stun not the game's"] += 1
            else:
                e["stun"] = [[cut[0], two(off <= cut[0])[1]], [999, two(off > cut[0])[1]]]
                stat["two stuns by the contact's offset"] += 1
        more = (c["nk"][ix] == 1) | landed[ix]
        if more.mean() >= .05 and len(ix) >= 4:
            off = c["contact"][ix]
            best = None
            for o in np.unique(off):
                k = off >= o
                if np.mean(more[k]) <= .1:
                    best = int(o)
                    break
            e["last"] = best if best is not None else int(off.max()) + 1
            stat["more than one hit"] += 1
        if e:
            e["n"] = int(len(ix))
            f = (movedata.by_hash(f"char_{ch if ci >= 0 else chars[c['char'][ix[0]]]}_a", h) or {}).get("func")
            if f:
                e["name"] = f
            out.setdefault(ch, {}).setdefault(str(t), {})[attack_props.fold(h)] = e
    to = Path(argv[1]) if len(argv) > 1 else OUT
    stat["landed later hits counted" if landed_on else "landed later hits not counted"] = int(landed.sum())
    to.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(chips, "chip ticks left out;", dict(stat), "->", to, to.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

"""Work out who was playing which character (and variation) in a recording,
from the frame data of the attacks they threw.

    python tools/identify_fighters.py check           test on the bot's runs (answer known)
    python tools/identify_fighters.py index SESSION   build data/matches/SESSION/index.npz
    python tools/identify_fighters.py fights SESSION  split into fights, name the fighters

The recorder keeps each fighter's attack phase every frame (0 none, 1 start-up,
2 active, 3 recovery). The length of the start-up and active stretches of
every attack is matched against the game's own move tables
(data/moves/mkx_moves.json): each character and variation is scored by how
likely it is to have produced the attacks seen (naive Bayes, so characters
with long move lists get no free advantage).
"""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOVES = json.loads((ROOT / "data" / "moves" / "mkx_moves.json").read_text(encoding="utf-8"))
START_OFFSET = 1          # table start-up = frames seen in phase 1 + this (calibrated by `check`)
TOL = 1                   # frames of slack on start-up and active


# ---- move tables -------------------------------------------------------------

def tables() -> dict[tuple[str, str], list[tuple[int, int, float, float]]]:
    """(character, variation) -> [(startup, active, damage %, block damage %), ...]."""
    out = {}
    for key, c in MOVES["characters"].items():
        names = [v["name"] for v in c["variations"]] or ["?"]
        for var in names:
            # Real attacks only: drop modifier rows and the extra sub-hits some
            # variations add to strings (Thunder God Raiden's zaps: start-up
            # 2-4, active 0-2), and count each distinct move once, so a
            # character is not penalised for a padded table.
            rows = sorted({(m["startup"], m["active"], m["damage"], m["block_damage"]) for m in c["moves"]
                           if not m.get("modifier") and 5 <= m["startup"] < 80 and 1 <= m["active"] < 60
                           and ("all" in m["variations"] or var in m["variations"])})
            if rows:
                out[(c["name"], var)] = rows
    return out


TABLES = tables()


def score(obs: list[tuple], offset: int = START_OFFSET) -> list[tuple[float, str, str, float]]:
    """Rank (character, variation) by log-likelihood of the observed attacks.
    obs items are (frames in start-up, frames active, damage % or None)."""
    res = []
    for (ch, var), tab in TABLES.items():
        n = len(tab)
        ll = 0.0
        hit = 0
        for s1, a, dmg in obs:
            st = s1 + offset
            if dmg is None:
                k = sum(1 for (ts, ta, _, _) in tab if abs(ts - st) <= TOL and abs(ta - a) <= TOL)
            else:
                k = sum(1 for (ts, ta, td, tb) in tab if abs(ts - st) <= TOL and abs(ta - a) <= TOL
                        and (abs(td - dmg) <= 0.12 or abs(tb - dmg) <= 0.06))
            hit += k > 0
            ll += math.log((k + 0.05) / (n + 2.0))
        res.append((ll, ch, var, hit / max(len(obs), 1)))
    res.sort(reverse=True)
    return res


# ---- attacks from a phase timeline --------------------------------------------

def attacks(phase: np.ndarray, opp_life: np.ndarray | None = None,
            opp_act: np.ndarray | None = None) -> list[tuple]:
    """Runs of phase 1 followed directly by phase 2 -> (frames in 1, frames in 2,
    damage % dealt by it or None). Damage only counts for a fresh hit: the
    opponent was not already being hit when the attack started (no combo
    scaling), and only one life drop happened in the window."""
    out = []
    i, n = 0, len(phase)
    while i < n:
        if phase[i] == 1 and (i == 0 or phase[i - 1] != 1):
            j = i
            while j < n and phase[j] == 1:
                j += 1
            k = j
            while k < n and phase[k] == 2:
                k += 1
            if j < n and k > j and k < n:
                dmg = None
                if opp_life is not None and i > 0 and ((int(opp_act[i - 1]) >> 8) & 0xFF) != 0x46:
                    before = float(opp_life[i - 1])
                    window = opp_life[j:min(n, k + 3)]
                    drops = np.flatnonzero(np.diff(np.r_[before, window]) < -1e-5)
                    if len(drops) == 1:
                        d = (before - float(window.min())) * 100
                        if 0.05 < d < 40:
                            dmg = round(d, 2)
                out.append((j - i, k - j, dmg))
            i = k if k > i else i + 1
        else:
            i += 1
    return out


# ---- the bot's own runs (known answer) ----------------------------------------

def check() -> None:
    for d in sorted(glob.glob(str(ROOT / "data" / "runs*" / "*"))):
        meta = json.loads((Path(d) / "meta.json").read_text())
        raws = [np.load(f)["raw"] for f in sorted(glob.glob(d + "/chunk_*.npz"))]
        if not raws:
            continue
        raw = np.concatenate(raws)
        line = [Path(d).name[:34], f"{len(raw) / 3600:5.1f} min"]
        for who, col, oc in (("P1", 8, 9), ("P2", 16, 1)):
            pr = attacks(raw[:, col].astype(int), raw[:, oc], raw[:, oc + 5])
            r = score(pr)
            line.append(f"{who}: {r[0][1]} ({r[0][2]}) {100 * r[0][3]:.0f}% "
                        f"next {r[1][1]} ({r[1][2]}) by {r[0][0] - r[1][0]:.0f} "
                        f"[{len(pr)} attacks, {sum(1 for o in pr if o[2] is not None)} with damage]")
        print(" | ".join(line), "| truth:", meta.get("me"), "vs", meta.get("opp"))


# ---- human recordings ----------------------------------------------------------

def build_index(session: str) -> Path:
    d = ROOT / "data" / "matches" / session
    out = d / "index.npz"
    cols = defaultdict(list)
    P = lambda i: 0x30C + i * 0x2E8          # noqa: E731
    for f in sorted(glob.glob(str(d / "chunk_*.npz"))):
        with np.load(f) as c:
            cols["t"].append(c["t"])
            cols["tick"].append(c["tick"])
            cols["frame"].append(c["frame"])
            for p in (1, 2):
                o = c[f"obj{p}"]
                cols[f"life{p}"].append(o[:, 0xA38:0xA3C].copy().view("<f4")[:, 0])
                cols[f"act{p}"].append(o[:, 0xA2C:0xA30].copy().view("<u4")[:, 0])
                cols[f"flags{p}"].append(o[:, 0xA28:0xA2C].copy().view("<u4")[:, 0])
                cols[f"phase{p}"].append(o[:, 0xC78:0xC7C].copy().view("<u4")[:, 0])
                cols[f"y{p}"].append(c[f"actor{p}"][:, 0xEC:0xF0].copy().view("<f4")[:, 0])
                cols[f"meter{p}"].append(c[f"info{p}"][:, 0x28C:0x290].copy().view("<f4")[:, 0])
                cols[f"name_ptr{p}"].append(c[f"info{p}"][:, 0x128:0x130].copy().view("<u8")[:, 0])
            inp = c["inputs"]
            for i in range(6):
                cols[f"in{i}"].append(inp[:, P(i):P(i) + 4].copy().view("<u4")[:, 0])
            cols["pads"].append(c["pads"])
    np.savez_compressed(out, **{k: np.concatenate(v) for k, v in cols.items()})
    return out


def fights(session: str) -> list[dict]:
    path = ROOT / "data" / "matches" / session / "index.npz"
    if not path.exists():
        build_index(session)
    x = dict(np.load(path))
    n = len(x["frame"])
    # a new fight: the fighters' records moved (name pointers changed) or the
    # fight counter went back by more than a rollback ever does
    newfight = np.zeros(n, dtype=bool)
    newfight[0] = True
    newfight[1:] |= (x["name_ptr1"][1:] != x["name_ptr1"][:-1]) | (x["name_ptr2"][1:] != x["name_ptr2"][:-1])
    newfight[1:] |= (x["frame"][1:] + 600 < x["frame"][:-1])
    starts = np.flatnonzero(newfight)
    ends = np.r_[starts[1:], n]
    out = []
    for s, e in zip(starts, ends):
        fr = x["frame"][s:e]
        # rollbacks: keep the last sample of every frame number, in frame order
        last = {}
        for i, f in enumerate(fr):
            last[int(f)] = s + i
        idx = np.array([last[f] for f in sorted(last)])
        if len(idx) < 600:
            continue
        rec = {"start": float(x["t"][s]), "frames": len(idx),
               "rollbacks": int((np.diff(fr) < 0).sum()),
               "pressed1": float((x["in4"][idx] != 0).mean()),
               "pressed2": float((x["in5"][idx] != 0).mean())}
        for p in (1, 2):
            q = 3 - p
            pr = attacks(x[f"phase{p}"][idx].astype(int), x[f"life{q}"][idx], x[f"act{q}"][idx])
            r = score(pr)
            rec[f"p{p}"] = {"character": r[0][1], "variation": r[0][2], "matched": round(r[0][3], 2),
                            "runner_up": f"{r[1][1]} ({r[1][2]})", "margin": round(r[0][0] - r[1][0], 1),
                            "attacks": len(pr),
                            "best_other_character": next((f"{c} ({v}) by {round(r[0][0] - ll, 1)}"
                                                          for ll, c, v, _ in r if c != r[0][1]), "")}
            life = x[f"life{p}"][idx]
            rec[f"p{p}"]["life_min"] = round(float(life.min()), 2)
        out.append(rec)
    (ROOT / "data" / "matches" / session / "fights.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        check()
    elif cmd == "index":
        print(build_index(sys.argv[2]))
    elif cmd == "fights":
        import datetime
        for f in fights(sys.argv[2]):
            when = datetime.datetime.fromtimestamp(f["start"]).strftime("%H:%M:%S")
            p1, p2 = f["p1"], f["p2"]
            print(f"{when} {f['frames'] / 60:5.0f} s  rb {f['rollbacks']:4d}  "
                  f"P1 {p1['character']} ({p1['variation']}) {100 * p1['matched']:.0f}% "
                  f"[{p1['attacks']} att, vs {p1['best_other_character']}]  |  "
                  f"P2 {p2['character']} ({p2['variation']}) {100 * p2['matched']:.0f}% "
                  f"[{p2['attacks']} att, vs {p2['best_other_character']}]")


if __name__ == "__main__":
    main()

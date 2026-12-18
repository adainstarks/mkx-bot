"""Combo lab, run inside the workbench (tools/session.py) by tools/combo_lab.py.

Practice must be loaded: bot = player 1 (Hellfire Scorpion), player 2 the
standing dummy. Uses the workbench's `pad` and `reader()`.
"""
import importlib
import json
import sys
import time

for _n in ("mkx.actions", "mkx.env"):
    if _n in sys.modules:
        importlib.reload(sys.modules[_n])

import struct  # noqa: E402

from mkx.actions import Macro, ROUTES, GAPS, route_gaps, route_steps  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import GI_PLAYERS, INFO_OBJ  # noqa: E402

LAB_KEY = ("char_scorpion_a", "Hellfire")
BUSY = (0x46, 0x52, 0x53, 0x42, 0x4A, 0x4B, 0x12)
_lab = {}


def lab_env():
    r = reader()  # noqa: F821  (workbench)
    e = _lab.get("env")
    if e is None or e.reader is not r:
        # lab_copy.py --sim-delay / --tick-clock / --net-delay / --link-lead (12-04):
        # the route's inputs go through env_pad (a DelayedPad), setting up and
        # walking in use the plain pad
        e = Env(r, globals().get("env_pad", pad), me=0, **globals().get("ENV_KW", {}))  # noqa: F821
        _lab["env"] = e
    return e


def kind(f):
    return (f.action >> 8) & 0xFF


def can_block(idx=1):
    """The game's own 'could block a hit landing now' for fighter idx, from
    FGCharacterObj::CanIBeInABlockingState (PDB + Ghidra, 12-03): fighter
    object, mMutableData at +0xA28: PlayerFlags (bit 8 set while airborne:
    no blocking); mMoveLimitors at +0xA28+0x670: mNoBlockAttack, mNoBlockReact
    and their MKTimers (mIsSet at +0x28 of each). A hit reaction sets
    mNoBlockReact (FGCharacterObj::ReactionBlockFlagHandler, by the attack's
    reaction flags) and the reaction's script clears it
    (EnableBlockingInReaction), often long before the 0x46xx state ends:
    12-03, a jump-in 2 on a standing opponent let him block again 16 frames
    after the hit, with 27 more frames of 0x4600 to go. Also no blocking with
    bit 19 or bit 6 set in any of mCharOverrideFlags[4] (+0xA28+0x4F8), or in
    state st_throw_attempt / st_flip_stance / st_frozen_airborn (mState,
    +0xA28+4). Left out: one unnamed field and "just landed". None = no
    fighter."""
    r = reader()  # noqa: F821
    p = r.p
    info = p.ptr(r.game_info() + GI_PLAYERS + 8 * idx)
    obj = p.ptr(info + INFO_OBJ) if info else 0
    if not obj:
        return None
    pf, st = struct.unpack("<II", p.read(obj + 0xA28, 8))
    if pf & 8 or st in (0x1201, 0x2013, 0x4605):
        return False
    if any(f & ((1 << 19) | (1 << 6)) for f in struct.unpack("<4Q", p.read(obj + 0xF20, 32))):
        return False
    nba, nbr = struct.unpack("<II", p.read(obj + 0x1098, 8))
    return not (nba or nbr or p.u32(obj + 0x10C8) or p.u32(obj + 0x10F8))


def neutral(n):
    e = lab_env()
    pad.set(Dir.NONE, Btn.NONE)  # noqa: F821
    for _ in range(n):
        e.next_frame()
    return e.state


def settle(max_frames=900, calm=20):
    """Wait until both fighters are idle on the ground and the dummy is full."""
    e = lab_env()
    e.sync()
    pad.set(Dir.NONE, Btn.NONE)  # noqa: F821
    ok = 0
    for _ in range(max_frames):
        s = e.next_frame()
        idle = (kind(s.p1) not in BUSY and kind(s.p2) not in BUSY
                and abs(s.p1.z) < 1 and abs(s.p2.z) < 1 and s.p2.life > 0.995)
        ok = ok + 1 if idle else 0
        if ok >= calm:
            return True
    return False


def reset_positions():
    """Practice: Back resets both fighters to the start (checked by reading y)."""
    pad.tap(buttons=Btn.BACK, hold=0.12, gap=0.2)  # noqa: F821
    neutral(40)
    # the reset ends a Flame Aura (12-05, 2 of 2: a Burner ~325 frames after the last came out;
    # without the reset 150 frames on gave b+4) and the fight frame does not go back, so the env
    # cannot see it: tell it
    lab_env()._aura_from = None
    s = lab_env().state
    return s.p1.y, s.p2.y


def approach(dist, max_frames=240):
    """Walk forward until the gap is at most `dist`."""
    e = lab_env()
    for _ in range(max_frames):
        s = e.state
        if abs(s.p1.y - s.p2.y) <= dist:
            break
        pad.set(Dir.RIGHT if e.facing_right() else Dir.LEFT, Btn.NONE)  # noqa: F821
        e.next_frame()
    pad.set(Dir.NONE, Btn.NONE)  # noqa: F821
    neutral(4)
    s = e.state
    return abs(s.p1.y - s.p2.y)


def trial(spec, dist=110, tail=90, reset=True):
    """Play one route from a fixed spacing; damage in % of a life bar.

    `combo` is the damage up to the first frame after the first hit where the
    dummy could have blocked (can_block(): the game's own flags, not the
    0x46xx state, which lasts long after blocking is allowed again; 12-03: a
    standing dummy also takes hits after a dropped combo, which a real
    opponent would block); `drop_at` is that frame (None = never until the
    end), `after` the damage that came later.

    `gaps` (12-03: a string that does not chain directly can still work, so
    measure how many frames the enemy has to react): every
    stretch after the first hit where he could block and then got hit again.
    `len` = frames he could have blocked in (holding block through it, the
    next hit is blocked; 0 stretches are not listed), `free` = frames in it
    where he could also start a move (standing, crouching, walking), `kd` = it
    began from a knockdown (wake-up options: tech roll, delayed or attacking
    wake-up), `states` his actions in it, `dmg` = what the hits up to the next
    stretch did."""
    if reset:
        reset_positions()
    if not settle():
        return {"err": "never settled"}
    gap0 = approach(dist)
    e = lab_env()
    e.sync()
    life0 = e.state.p2.life
    rows = []                            # (frame, life, kind, action, free, can block)

    def watch(s, d, b):
        rows.append((e.frames, s.p2.life, kind(s.p2), s.p2.action, bool(s.p2.free),
                     bool(can_block(1))))

    t0 = e.frames
    getattr(e.pad, "reset", lambda: None)()     # a DelayedPad starts each route empty
    out = e.run(Macro("lab", route_steps(spec)), on_frame=watch)
    pad.set(Dir.NONE, Btn.NONE)  # noqa: F821
    for _ in range(tail):
        watch(e.next_frame(), None, None)
    # hits = frames where life went down; then cut into combo + stretches
    n = len(rows)
    guard = (0x4A, 0x4B)                 # blockstun standing, crouching

    def blocking(i):
        return any(rows[m][2] in guard for m in range(i, min(i + 2, n)))

    hits, prev = [], life0
    for i, r in enumerate(rows):
        if r[1] < prev - 1e-4 and not blocking(i):   # chip on a block is not a hit
            hits.append(i)
        prev = min(prev, r[1])
    blocked = sum(1 for i in range(1, n) if rows[i][2] in guard and rows[i - 1][2] not in guard)
    held = [not r[5] for r in rows]      # could not block (read after the frame)
    for h in hits:                       # the frame a hit lands is never a hole
        held[h] = True
    gaps, drop, i = [], None, (hits[0] if hits else n)
    while i < n:
        if held[i]:
            i += 1
            continue
        j = i                            # he could block from i to j
        while j < n and not held[j]:
            j += 1
        if drop is None:
            drop = i
        if j >= n:
            break                        # never hit again: the route is over
        k = j
        while k < n and held[k]:
            k += 1
        free = [m for m in range(i, j) if rows[m][4]]
        gaps.append({"at": rows[i][0] - t0, "len": j - i, "free": len(free),
                     "to_free": (free[0] - i) if free else None,
                     "kd": any(rows[m][3] in (0x460D, 0x6202) for m in range(max(i - 1, 0), j)),
                     "states": [hex(a) for a in dict.fromkeys(rows[m][3] for m in range(i, j))],
                     "dmg": round(100 * (rows[j - 1][1] - rows[k - 1][1]), 1)})
        i = k
    total = life0 - min(r[1] for r in rows) if rows else 0.0
    combo = life0 - rows[drop - 1][1] if drop else total
    return {"dmg": round(100 * total, 1), "combo": round(100 * combo, 1),
            "drop_at": rows[drop][0] - t0 if drop else None,
            "after": round(100 * (total - combo), 1), "hits": len(hits), "blocked": blocked,
            "gaps": gaps,
            "aborted": out.aborted, "frames": out.frames, "start_gap": round(gap0)}


def trace(spec, dist=110, tail=60):
    """Frame-by-frame changes while a spec plays: my action/phase, the
    opponent's action, life and height, the gap, and what is pressed."""
    reset_positions()
    settle()
    approach(dist)
    e = lab_env()
    e.sync()
    rows = []

    def watch(s, d, b):
        rows.append((len(rows), hex(s.p1.action), s.p1.phase, hex(s.p2.action),
                     round(100 * s.p2.life, 1), round(s.p2.z), round(abs(s.p1.y - s.p2.y)), d, b))

    out = e.run(Macro("t", route_steps(spec + f" w{tail}")), on_frame=watch)
    prev = None
    for r in rows:
        key = r[1:5]
        if key != prev:
            print(r)
        prev = key
    print("dealt", round(100 * out.dealt, 1), "aborted", out.aborted)


def spec_of(name, **over):
    g = route_gaps(*LAB_KEY, name)
    g.update(over)
    return ROUTES[LAB_KEY][name].format(**g)


def try_route(name, n=2, dist=110, **over):
    spec = spec_of(name, **over)
    res = [trial(spec, dist=dist) for _ in range(n)]
    print(name, over or "", "->", res)
    return res


def score(res):
    d = [r.get("dmg", 0.0) for r in res]
    return sum(d) / max(len(d), 1)


def tune(name, keys, values, n=2, dist=110, passes=1):
    """Coordinate search: for each gap in turn keep the value with the most damage."""
    best = {k: route_gaps(*LAB_KEY, name)[k] for k in keys}
    best_score = score([trial(spec_of(name, **best), dist=dist) for _ in range(n)])
    print(f"{name} start {best} -> {best_score:.1f}%", flush=True)
    for _ in range(passes):
        for k in keys:
            for v in values:
                if v == best[k]:
                    continue
                cand = dict(best, **{k: v})
                sc = score([trial(spec_of(name, **cand), dist=dist) for _ in range(n)])
                print(f"  {k}={v}: {sc:.1f}%", flush=True)
                if sc > best_score + 0.4:
                    best, best_score = cand, sc
            print(f"{name} after {k}: {best} -> {best_score:.1f}%", flush=True)
    return best, best_score


def save_gaps(name, gaps):
    p = ROOT / "data" / "moves" / "pro_gaps.json"  # noqa: F821
    table = json.loads(p.read_text()) if p.exists() else {}
    key = "/".join(LAB_KEY)
    table.setdefault(key, {}).setdefault(name, {}).update({k: int(v) for k, v in gaps.items()})
    p.write_text(json.dumps(table, indent=1))
    print("saved", name, gaps)

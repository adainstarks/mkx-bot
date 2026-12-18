"""Projectiles (12-04: ranged fireball spam beat the bot
easily).

Online that night, from range (gap > 250 at the throw) the bot was hit by
61% of Predator's plasma shots (98), 64% of Ermac's soul balls (11), 53% of
Kitana's fan tosses (17) and 50% of Liu Kang's fireballs (18), mostly while
walking forward or in `guard`, whose early end ("he stopped attacking")
came while the projectile was still in the air. Contact came 22-46 frames
after the throw started at gaps of 290-516 (speeds ~11-22 units a frame).

Which moves throw something:
- the game's own move table: a projectile's hit stays live long after the
  thrower can act again, so the table lists a long active window and a
  negative recovery (Liu Kang's fireball: active 101, recovery -66; Kitana's
  Fan Toss 200 / -174; Kotal's Sword Toss 101 / -82; Predator's Disc Throw
  53 / -35);
- moves the table under-describes, by name (Predator's low Plasma Shot is
  listed active 6 / recovery 4, yet it was most of his zoning on 12-04);
- script functions some throws show up under in a fight instead of the
  move's name (pFuncDragonFireLow, pFuncFanTossAir, pFuncLowProjectile ...),
  by name.
Checked against the opponents' move starts in the 12-04 recordings (21
characters). Left out: unblockables (level type4, Hell Fire) and throws,
which blocking does not help against, and things that stay put (Sub-Zero's
ice clone, Predator's traps, Kung Lao's hat orbit).

`table(char)` maps move hash -> (start-up frames or None, hit level or
None). `flight(gap, startup)` is how long to keep guarding after a throw
seen at `gap`: start-up, travel at the slowest speed seen, a margin, capped.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

from . import movedata

NAME = re.compile(r"(Fire(?!port|Fist)|Plasma|FanToss|SoulBall|Hat_?Toss|Ring|Bolt|Kunai|Knife|Arrow|"
                  r"Gun|Shot|Bullet|Spit|Orb(?:\b|_|EX)|Blast|Missile|Bomb|Toss|Ice_?Ball|Laser|Beam|"
                  r"Shuriken|Dynamite|Grenade|Projectile|Skull|Disc|Machete|Coin|SandBall|ForceBall)", re.I)
NOISE = re.compile(r"(^AI|^FX|^Fx|^Blood|^DmgRx|^AutoRun|^FKill|^Brutality|^CharIntro|_FX|FX_|Callback|"
                   r"Chores|Clean|Sound|Attach|Hit|Block|Land|Bounce|Explode|Impact|Recover|Pickup|"
                   r"Catch|Collision|Spawn|Valid|Should|Setup|Victim|Reroute|Check|Cancel|HellFire|"
                   r"Intro|Victory|Fatality|Friendship|Reflect|Buff|Throw(?:Attack|Reversed|Trait)|"
                   r"IceClone|Trap|Orbit|StopBall|Supermove|Reload|Watcher)", re.I)

MIN_GAP = 150          # closer than this it is a normal attack's business (attack_coming)
OFFSET = 20            # start-up when the table has none (pFunc throws: contact 22-46 frames in at 290-516)
SPEED = 11.0           # units a frame: slowest projectile seen online (Ermac's soul ball)
MARGIN = 6
CAP = 110              # Kotal's Sword Toss starts in 57 frames


def _num(x):
    return x if isinstance(x, (int, float)) else None


def move_name(e: dict) -> str:
    """The name a move-hash entry goes by here: its table key, or its function
    name when it has no row or its row came from one of build_move_hashes'
    links (12-05: those keep the name, and so the class, flight time and
    arrival offset, they had before, until each one's numbers are checked)."""
    return (e.get("func") if e.get("link") else (e.get("key") or e.get("func"))) or ""


@lru_cache(maxsize=None)
def table(character_id: str) -> dict:
    try:
        moves = (movedata.info(character_id) or {}).get("moves", []) or []
        hashes = movedata._hashes(character_id)
    except Exception:
        return {}
    keys = {}
    for m in moves:
        k = m.get("key") or ""
        lvl = m.get("level")
        if not k or lvl in ("type4", "throw", "n/a") or NOISE.search(k):
            continue
        act, rec = _num(m.get("active")), _num(m.get("recover"))
        if (act is not None and rec is not None and act >= 25 and rec < 0) or NAME.search(k):
            keys[k] = (_num(m.get("startup")), lvl)
    out = {}
    for h, e in hashes.items():
        name = move_name(e)
        if name in keys:
            out[h] = keys[name]
        elif name.startswith("pFunc") and NAME.search(name) and not NOISE.search(name):
            out[h] = (None, None)
    return out


def hashes(character_id: str) -> frozenset:
    return frozenset(table(character_id))


def is_projectile(character_id: str, move_hash: int) -> bool:
    return bool(move_hash) and move_hash in table(character_id)


# Projectiles the dodge (env._proj_dodge) leaves alone, by name prefix: the
# teleport loses to them. 12-05, training runs 14:42-19:40 against Very Hard
# Jacqui (variation 2): 267 dodge teleports through her machine gun, the bot
# hit first 98.5% of the time, 0.071 life each in the next 60 frames. It fires
# a stream (a bullet about every 6 frames) that is still coming when Scorpion
# reappears. Crouch-blocking the same gun cost 0.047 life in 90 frames against
# 0.087 for a teleport hit, and the bot landed the next hit 37% of the time
# against 9% (INPUTS.md row AA). Every other projectile dodged in those runs:
# the opponent hit first 87-100%, no life lost. The EX machine gun is in by
# its name; none came up.
# tools/analysis/dodge_outcomes.py reads the outcomes back per move.
NO_DODGE = ("JJ_MachineGun",)

# Throws that come back (12-13: the bot got hit on the glaive's return, not the
# initial throw). Kitana's EX glaive: in her 4 online runs on 12-13 (tools/analysis/move_hit_timing.py)
# 12 of its 13 hits on the bot came after her throw animation had ended, 10 of them 57-62 frames after
# the throw, after the bot had blocked the glaive on its way out and let go of block (to press a move,
# 10 times). Her plain glaive's hits were all juggles inside combos. She threw it from 142-164 away,
# under MIN_GAP half the time. With Env.return_hold on, a throw named here is tracked from any gap and
# its guard lasts RETURN_HOLD frames from the throw, past its first contact with the bot, to the
# return. By name, as NO_DODGE; only Kitana's is measured.
RETURNS = ("pFuncGlaiveTossEX", "KT_GlaiveThrowEX")
RETURN_HOLD = 70

# Hazards that linger (12-14: Bo' Rai Cho's EX Gas Blast leaves a floating cloud, a combo starter that
# cannot be touched, though it can probably be blocked). The frame data agrees: BO_GasBlastEX is
# a mid, -2 on block, active 241 frames after a 22-frame start-up. In every recorded run (copies and online), 20 of
# his EX Gas Blasts started while the bot was free: the cloud hit it 18 times, every one after his 41-frame
# animation had ended (20-242 frames later, most about 70, i.e. 99-100 frames from his start), thrown from 277-487
# away, while the bot pressed an attack (16) or teleported (2: one pFuncTeleport into the cloud). It was never
# blocked because the bot never held block then: the projectile guard counts a fast flight and let go long before
# the cloud came. The hazards agent (data/agents/1214_0356_hazards): online, the bot's dodge teleport stuffed 14
# of the 17 free casts at his frame 25-33 (it hit him every time); the cloud stays at his cast point and the bot,
# landing behind it, walked into it with its next pick (a takedown in 8 of 15). Contacts came 49-138 frames from
# his start (15 of 15 under 150, but every one of them was the bot walking in at its first chance, so they say
# nothing of how long the cloud stays: the hold runs to the frame data's 22 + 241 = 263; the agent measured the
# bot's own damage lost in 150-263 at 0.04 bars over 17 casts); casts cut at 12-17 frames left no cloud (0 of 6),
# one cut at 25 did. Liu Kang's pFuncDarkBallMB
# (Dualist; not in table(): no frame data, cast from about 130, inside MIN_GAP): 17 of 50 casts hit the bot, 4.14
# bars, 31-34 frames from his start; 6 of the 17 while the bot had blocked the cast and let go of block to press.
# With Env.return_hold on, a move named here is tracked from any gap and guarded to its first contact with the
# bot or HOLD frames from his start; if his move ends before MIN_ANIM frames, nothing came out and the hold ends.
# The teleport dodge stays (it beats the cast). By name; only these two are measured. MIN_ANIM 20 sits in a gap of
# the data (140 recorded casts ran 12-17, 25-33 or 39-41 frames; the hazard comes out somewhere in 18-24, unmeasured).
# The game shows the EX gas as pFuncGasBlastEX (hash 2673604541) in 140 of 140 casts. The agent's other
# candidates (plain gas 70, Predator's discs 95/110, Triborg's up-missiles 80/110, Tremor's rock shower 85 standing)
# are mostly the CPU's and the hold masks the bot's follow-ups while it runs: not added.
LINGERS = {"BO_GasBlastEX": (263, 20), "pFuncGasBlastEX": (263, 20), "pFuncDarkBallMB": (45, 0)}   # HOLD, MIN_ANIM


def returns(character_id: str, move_hash: int) -> bool:
    """This throw of his comes back for a second hit (RETURNS)."""
    if not move_hash or not character_id:
        return False
    return move_name(movedata._hashes(character_id).get(int(move_hash), {})).startswith(RETURNS)


def linger(character_id: str, move_hash: int) -> tuple[int, int]:
    """(HOLD, MIN_ANIM) for a hazard of his that lingers (LINGERS): guard HOLD frames from his move's
    start, unless his move ends before MIN_ANIM frames (nothing came out); (0, 0) = not one."""
    if not move_hash or not character_id:
        return 0, 0
    name = move_name(movedata._hashes(character_id).get(int(move_hash), {}))
    return next((v for k, v in LINGERS.items() if name.startswith(k)), (0, 0))


def linger_frames(character_id: str, move_hash: int) -> int:
    """How long this hazard of his is guarded (LINGERS HOLD), in frames from his move's start; 0 = not one."""
    return linger(character_id, move_hash)[0]


def dodge_fails(character_id: str, move_hash: int) -> bool:
    """The teleport dodge loses to this projectile (NO_DODGE)."""
    if not move_hash or not character_id:
        return False
    return move_name(movedata._hashes(character_id).get(int(move_hash), {})).startswith(NO_DODGE)


# When a throw reaches the bot, for the projectile dodge (env._proj_dodge):
# at least gap / speed + offset frames after its first seen hash. Per-move
# offsets measured from the recorded runs by tools/proj_arrival.py (12-04
# night: the move table's start-up does not predict it).
ARRIVAL = movedata.PATH.parent / "proj_arrival.json"


@lru_cache(maxsize=1)
def _arrival() -> dict:
    try:
        return json.loads(ARRIVAL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"speed": 22.0, "default": -3.0, "offsets": {}}


def arrival_speed() -> float:
    return float(_arrival().get("speed", 22.0))


def _arrival_key(table: dict, character_id: str, name) -> str | None:
    """The table's key for this throw: the fighter's own costume when it was
    measured, else the base costume's. 12-08: the table holds the ids of the
    measured runs (mostly _a), so every other costume had fallen to the default
    timing, 43 of 95 online runs since 12-05 (all 7 against the Imposter Shinnok,
    costume f). Costumes are cosmetic, the moves are the same."""
    for cid in dict.fromkeys((character_id, movedata.base_char(character_id))):
        k = f"{cid}|{name}"
        if k in table:
            return k
    return None


def arrival_offset(character_id: str, move_hash: int) -> float:
    a = _arrival()
    e = movedata._hashes(character_id).get(move_hash, {}) if character_id else {}
    offsets = a.get("offsets", {})
    k = _arrival_key(offsets, character_id, move_name(e) or None)
    return float(offsets[k] if k else a.get("default", -3.0))


def arrival_frames(character_id: str, move_hash: int, gap: float) -> float:
    """Frames from a throw's first seen hash until it can reach a bot `gap` away.
    12-06 (every projectile in this game flies at a constant speed): per
    move, spawn + max(0, gap - reach) / speed, from the "hinge" table (inside its
    reach it is on the bot the frame it appears; Kitana's Fan Toss: 16.3 frames
    up to 220, then 17.2 units a frame), fitted on the 12-06 runs; the one shared
    speed of 22 had made fast throws look early up close (no Fan Toss inside 250
    was ever dodged). Moves without an entry: gap / 22 + their offset."""
    a = _arrival()
    e = movedata._hashes(character_id).get(move_hash, {}) if character_id else {}
    hinge = a.get("hinge", {})
    k = _arrival_key(hinge, character_id, move_name(e) or None)
    p = hinge[k] if k else None
    if p:
        return float(p["spawn"]) + max(0.0, float(gap) - float(p["reach"])) / float(p["speed"])
    return float(gap) / arrival_speed() + arrival_offset(character_id, move_hash)


def flight(gap: float, startup: float | None = None) -> int:
    """frames to keep guarding after a throw seen at this gap"""
    st = OFFSET if startup is None or startup <= 0 else startup
    return int(min(CAP, st + max(gap, 0.0) / SPEED + MARGIN))


def guard_until(character_id: str, move_hash: int) -> float | None:
    """The latest this throw has been seen to reach the bot, in frames after its
    first seen hash (proj_arrival.json "guard_until"); None without an entry."""
    if not character_id or not move_hash:
        return None
    e = movedata._hashes(character_id).get(int(move_hash), {})
    table = _arrival().get("guard_until", {})
    k = _arrival_key(table, character_id, move_name(e) or None)
    return float(table[k]) if k else None


def guard_frames(character_id: str, move_hash: int, gap: float, startup: float | None = None) -> int:
    """flight(), but at least the measured latest arrival + MARGIN for throws that
    have one (12-09: Predator's discs reach the bot 67-80 frames after the throw
    at every gap; flight() had ended the guard at 41-64 frames under 450, and the
    bot walked or crouched into 35 of them in the recorded runs). Used by the
    guard with train.py --proj-guard-until on."""
    left = flight(gap, startup)
    until = guard_until(character_id, move_hash)
    if until is not None:
        left = max(left, int(min(CAP, until + MARGIN)))
    return left

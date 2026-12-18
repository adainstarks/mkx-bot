"""The game's own numbers for every attack (12-11: no move missing from the table).

data/moves/attack_props.json is the table the game's AI reads (MK10AI.mko; tools/build_attack_props.py): for every
character and variation, each attack with its first and last active tick, its length when it misses, hits or is
blocked, how long the victim is stuck, damage, height and reach. It is keyed by the 20-bit fold of the move hash the
game shows (Fighter.move_hash), so no name is needed. data/moves/block_measured.json adds what 467,032 recorded
blocked hits say where the game has no row (the states a blocked special turns into) or the row is not what happens
(projectiles), and which moves hit more than once (tools/build_block_measured.py).

Checked on the same recordings (12-11): he is free exactly on start + block for 698 of 769 moves with a row and five
or more clean endings (287,834 blocked hits); 62 more follow a measured rule, and 9 have none (treated as short).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

DIR = Path(__file__).resolve().parents[1] / "data" / "moves"
HIGH, MID, LOW, OVERHEAD, THROW = 0, 1, 2, 3, 15      # block_req (mkx/state.py block_name)


class Row(NamedTuple):
    start: int            # first active tick
    end: int
    miss: int             # ticks until he can act again: it missed / hit / was blocked
    hit: int
    block: int
    victim_hit: int       # ticks the victim is stuck after the contact
    victim_block: int
    damage: float         # percent of a life bar
    block_damage: float
    block_req: int
    reach: float
    name: str | None


def fold(move_hash: int) -> str:
    """The table's key for a move hash (the low 20 bits of MK10AISensoryInterface::CreateHashFromScriptFunc)."""
    h = int(move_hash) & 0xFFFFFFFF
    return f"{(h >> 12) ^ (h & 0xFFFFF):05x}"


def char_key(name: str) -> str:
    """'char_subzero_c' / 'SubZero' / 'subzero' -> 'subzero'."""
    n = str(name or "").lower()
    m = re.match(r"^char_(.+?)(?:_[a-z0-9])?$", n)
    return m.group(1) if m else n


def digit(trait) -> int:
    """'trait_subzero3' -> 3; 0 when there is none."""
    if isinstance(trait, int):
        return max(0, trait)
    m = re.search(r"(\d+)$", str(trait or ""))
    return int(m.group(1)) if m else 0


@lru_cache(maxsize=None)
def _missed() -> dict:
    p = DIR / "miss_measured.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@lru_cache(maxsize=65536)
def miss_window(char: str, trait, move_hash: int) -> tuple[int, int] | None:
    """(ticks from its start until he can act again when this move touched nobody, ticks from its start from which he
    hardly ever goes on into another attack); None when its length varies (until he lands), it always goes on, or
    there is no row. tools/build_miss_measured.py."""
    r = row(char, trait, move_hash)
    if r is None or r.miss <= 0 or r.end <= 0 or r.end >= r.miss:
        return None
    t, c, d = _missed(), char_key(char), digit(trait)
    e = t.get(c, {}).get(str(d), {}).get(fold(move_hash)) or {}
    f = r.name or ""
    if e.get("var") or (not e and ("jump" in f or "Air" in f)):
        return None
    wait = e.get("wait")
    if wait is None:
        kinds = t.get("*", {})
        kind = "special" if not f.startswith("attack") else "child" if f in kinds.get("strings", {}).get(c, ()) else "ender"
        wait = kinds.get(kind, {}).get("wait", 1)
    return (e.get("miss", r.miss), r.end + wait) if wait >= 0 else None


@lru_cache(maxsize=None)
def _tables() -> tuple[dict, dict, dict]:
    def load(name):
        p = DIR / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    props = {k.lower(): v for k, v in (load("attack_props.json").get("chars") or {}).items()}
    return props, load("block_measured.json"), load("high_misses.json")


@lru_cache(maxsize=65536)
def row(char: str, trait, move_hash: int) -> Row | None:
    """The game's row for this move: the variation's own first, then the character's."""
    t = _tables()[0].get(char_key(char))
    if not t or not move_hash:
        return None
    k, d = fold(move_hash), digit(trait)
    for tab in ((str(d),) if d else ()) + ("0",):
        r = t.get(tab, {}).get(k)
        if r is not None:
            return Row(*r)
    return None


@lru_cache(maxsize=65536)
def measured(char: str, trait, move_hash: int) -> dict | None:
    """What the recordings add for this move (block_measured.json), None when nothing."""
    if not move_hash:
        return None
    t, k, d = _tables()[1], fold(move_hash), digit(trait)
    own = t.get(char_key(char), {})
    if d and k in own.get(str(d), {}):
        return own[str(d)][k]
    return own.get("0", {}).get(k) or t.get("*", {}).get("0", {}).get(k)


def _by_offset(v, offset: int):
    """A measured value as it stands for a contact this many ticks into the move: [[offsets up to, ...], ...] -> the
    part that covers it, anything else as it is."""
    if isinstance(v, list) and v and isinstance(v[0], list):
        for part in v:
            if offset <= part[0]:
                return part[1:] if len(part) > 2 else part[1]
        return v[-1][1:] if len(v[-1]) > 2 else v[-1][1]
    return v


def free_after_block(char: str, trait, move_hash: int, started: int, contact: int) -> tuple[int, str] | None:
    """(the tick he can act again after the bot blocked this move, what says so), from his move's start tick and the
    contact's tick. "game": the game's row; "start" / "contact": a measured rule; "loose", "few", "atleast": a short
    guess (tools/build_block_measured.py). None when neither table knows the move."""
    m = _by_offset((measured(char, trait, move_hash) or {}).get("free"), contact - started)
    if m:
        return (started + m[1], "start") if m[0] == "s" else (contact + m[1], {"c": "contact"}.get(m[0], m[0]))
    r = row(char, trait, move_hash)
    if r is not None and r.block > 0:
        return started + r.block, "game"
    return None


def stun_after_block(char: str, trait, move_hash: int, offset: int) -> int | None:
    """The bot's blockstun in ticks from the contact (the first blockstun frame) to its first free frame, for a contact
    `offset` ticks into his move: measured where the recordings say other than the game's victim_block - 1. None when
    neither knows it."""
    m = _by_offset((measured(char, trait, move_hash) or {}).get("stun"), offset)
    if m is not None:
        return int(m)
    r = row(char, trait, move_hash)
    return r.victim_block - 1 if r is not None and r.victim_block > 0 else None


@lru_cache(maxsize=65536)
def high_share(char: str, trait, move_hash: int) -> float:
    """How much of their usual touch rate the bot's highs keep against this move (1.0: no sign that they pass over it;
    data/moves/high_misses.json)."""
    t = _tables()[2].get(char_key(char))
    if not t or not move_hash:
        return 1.0
    k, d = fold(move_hash), digit(trait)
    e = (t.get(str(d), {}).get(k) if d else None) or t.get("0", {}).get(k)
    return min(1.0, (e[0] + 1.0) / (e[1] + 1.0)) if e else 1.0


LAB_HITS = False      # 12-15: also the labs' hits (block_lab.json) where the recordings have no 'last' (--exact-lab-hits)


@lru_cache(maxsize=1)
def _lab() -> dict:
    f = Path(__file__).resolve().parents[1] / "data" / "moves" / "block_lab.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def lab_entry(char: str, trait, move_hash: int) -> dict | None:
    """The labs' entry for this move (block_lab.json), None when none."""
    if not move_hash:
        return None
    own, k, d = _lab().get(char_key(char), {}), fold(move_hash), digit(trait)
    if d and k in own.get(str(d), {}):
        return own[str(d)][k]
    return own.get("0", {}).get(k)


# Later hits that landed (12-16, --exact-late-hits): block_measured.json learned 'last' from blocked contacts only, so
# a later hit that landed because the bot let go never counted, and the moves the exact punish loses to got no 'last'
# (Mileena's EX Ball Roll: hits at about 16, 23 and 44; the bot pressed after the second and the third hit it 7 times
# in the 12-16 bundle runs). block_last.json: the 'last' rules rebuilt from every recorded blocked hit with those
# later hits counted (tools/build_block_measured.py --landed); with LATE_HITS the later of the two rules is used.
LATE_HITS = False
LATE_FILE = "block_last.json"


@lru_cache(maxsize=1)
def _late() -> dict:
    f = Path(__file__).resolve().parents[1] / "data" / "moves" / LATE_FILE
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def late_last(char: str, trait, move_hash: int) -> int | None:
    """block_last.json's 'last' for this move (12-16), None when none."""
    if not move_hash:
        return None
    t, k, d = _late(), fold(move_hash), digit(trait)
    own = t.get(char_key(char), {})
    e = own[str(d)][k] if d and k in own.get(str(d), {}) else (own.get("0", {}).get(k) or t.get("*", {}).get("0", {}).get(k))
    return None if e is None else int(e)


def more_hits(char: str, trait, move_hash: int, offset: int) -> bool:
    """Whether a hit of this move at `offset` ticks from its start is usually followed by another of its hits."""
    last = (measured(char, trait, move_hash) or {}).get("last")
    if last is None and LAB_HITS:
        last = (lab_entry(char, trait, move_hash) or {}).get("last")
    if LATE_HITS:
        late = late_last(char, trait, move_hash)
        if late is not None and (last is None or late > last):
            last = late
    return last is not None and offset < last

"""The game's own move data (data/moves/mkx_moves.json), for the bot.

    info("char_scorpion_a")            -> the character's entry
    kombos("char_scorpion_a", "Ninjitsu") -> [("2,1,4", {...}), ...]
    lows_and_overheads(...)            -> inputs that must be blocked low / high
    by_hash("char_scorpion_a", 0x93993cb3) -> {"func": "pFuncHellFireEX", "startup": 27, ...}

Built by tools/parse_mko_moves.py + tools/build_movedata.py; see docs/MOVES.md.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "data" / "moves" / "mkx_moves.json"


@lru_cache(maxsize=1)
def _data() -> dict:
    if not PATH.exists():
        return {"characters": {}}
    return json.loads(PATH.read_text(encoding="utf-8"))


def game_key(character_id: str) -> str | None:
    """'char_scorpion_a' (the name the game reports) -> 'Scorpion' (file key)."""
    m = re.match(r"^char_(.+?)(?:_[a-z0-9])?$", character_id.lower())
    name = m.group(1) if m else character_id.lower()
    for key in _data()["characters"]:
        if key.lower() == name:
            return key
    return None


HASHES = PATH.parent / "hashes"


@lru_cache(maxsize=64)
def _hashes(character_id: str) -> dict[int, dict]:
    key = game_key(character_id)
    f = HASHES / f"{key}.json" if key else None
    if f is None or not f.exists():
        return {}
    return {int(h, 16): e for h, e in json.loads(f.read_text(encoding="utf-8")).items()}


def by_hash(character_id: str, move_hash: int, trait: str | None = None) -> dict | None:
    """The move a fighter is doing, from Fighter.move_hash (the FNV-1 hash of
    its script function, see tools/build_move_hashes.py): its function name and,
    when the move table has it, key, level ('high', 'mid', 'low', 'overhead',
    'type4' = unblockable), damage and frame data. None if unknown.

    With trait (the fighter's variation as the game names it, 'trait_raiden1'):
    the move table's row for that variation when the hash file's row is not in
    it (trait_entry)."""
    if not move_hash:
        return None
    if trait is None:
        return _hashes(character_id).get(move_hash)
    return trait_entry(character_id, move_hash, trait_digit(trait))


GAME = PATH.parent / "game"
ROW_FIELDS = ("level", "level_id", "damage", "block_damage", "startup", "active", "recover",
              "block_adv", "hit_adv", "cancel")
_TRAIT_KEY = re.compile(r"_TRAIT\d+$")


def trait_digit(trait: str | None) -> int | None:
    """'trait_raiden1' -> 1 (the game's trait number = the bit in a row's
    variations mask); None without a number."""
    m = re.search(r"(\d+)$", trait or "")
    return int(m.group(1)) if m else None


@lru_cache(maxsize=64)
def _game_rows(character_id: str) -> dict[str, dict]:
    """The move table rows (data/moves/game/<Name>.json) by key."""
    key = game_key(character_id)
    f = GAME / f"{key}.json" if key else None
    if f is None or not f.exists():
        return {}
    return {r["key"]: r for r in json.loads(f.read_text(encoding="utf-8")) if r.get("key")}


@lru_cache(maxsize=4096)
def trait_entry(character_id: str, move_hash: int, trait: int | None) -> dict | None:
    """by_hash's row for a fighter in variation `trait` (12-07). The hash files
    keep one row per function, the table's first: a function with a row per
    variation (Raiden's attack1_1_2: RA_ATTACK1_1_2, traits 0/2/3, +2 on block;
    RA_ATTACK1_1_2_TRAIT1, Thunder God, -16) has the first one for every
    variation, so the bot read Thunder God's 1,1,2 as safe. When the row's
    variations mask leaves `trait` out and the table has <key>_TRAIT<trait>
    in that variation, its frame data replaces the row's ('trait_row': True;
    func, file and link stay: the function-to-key match is the same one).
    Anything else: the hash file's row as it is."""
    e = _hashes(character_id).get(move_hash)
    if e is None or trait is None:
        return e
    mask, key = e.get("variations"), e.get("key")
    if not isinstance(mask, int) or not key or mask >> trait & 1:
        return e
    row = _game_rows(character_id).get(f"{_TRAIT_KEY.sub('', key)}_TRAIT{trait}")
    if row is None or not isinstance(row.get("variations"), int) or not row["variations"] >> trait & 1:
        return e
    out = dict(e)
    out.update({k: row[k] for k in ROW_FIELDS if k in row})
    out.update(key=row["key"], variations=row["variations"], trait_row=True)
    return out


def info(character_id: str) -> dict | None:
    key = game_key(character_id)
    return _data()["characters"].get(key) if key else None


@lru_cache(maxsize=64)
def motions(character_id: str) -> dict[tuple[str, str], int]:
    """Two-direction specials ('d,b,3', 'b,f,1', 'd,b,4+bl') of every
    variation: {(first, second): buttons} with 1-4 as pad bits (FP 1, BP 2,
    FK 4, BK 8). Any '+bl' is left off: the lab (12-05) got Burner, listed
    as d,b,4+bl, from a plain d,b,4. Scorpion: (d, b) all four, (b, f) 1 and
    4. Used by Env's motion hold."""
    c = info(character_id)
    out: dict[tuple[str, str], int] = {}
    for m in (c or {}).get("moves", []):
        g = re.fullmatch(r"([dbf]),([dbf]),([1-4])(?:\+bl)?", (m.get("input") or "").strip())
        if g:
            key = (g.group(1), g.group(2))
            out[key] = out.get(key, 0) | (1 << (int(g.group(3)) - 1))
    return out


SLIDES = PATH.parent / "block_slide.json"


def base_char(character_id: str) -> str:
    """'char_sonya_c' -> 'char_sonya_a' (costumes share the moves)."""
    return re.sub(r"_[a-z0-9]$", "_a", (character_id or "").lower())


@lru_cache(maxsize=1)
def _slides() -> dict:
    if not SLIDES.exists():
        return {}
    return json.loads(SLIDES.read_text(encoding="utf-8")).get("chars", {})


def block_slide(character_id: str, move: str) -> list[float] | None:
    """How far a move the bot blocked carries the opponent away from it, t
    frames after the bot's blockstun ends (median of the recorded blocks,
    t = 0..60, negative = towards the bot; tools/block_slide.py). move = the
    name env.py gives it (by_hash's func, else the hash in hex). None when
    fewer than 3 blocks of it were recorded."""
    e = _slides().get(base_char(character_id), {}).get(move)
    return e["median"] if e else None


def variations(character_id: str) -> list[str]:
    c = info(character_id)
    return [v["name"] for v in c["variations"]] if c else []


def variation_name(character_id: str, trait: str) -> str | None:
    """'trait_scorpion2' -> 'Hellfire' (the game's trait number; None if unknown)."""
    m = re.search(r"(\d+)$", trait or "")
    if m is None:
        return None
    for v in (info(character_id) or {}).get("variations", []):
        if str(v.get("trait")) == m.group(1):
            return v.get("name")
    return None


def _in_variation(move: dict, variation: str | None) -> bool:
    v = move["variations"]
    return "all" in v or (variation is not None and variation in v)


def moves(character_id: str, variation: str | None, section: str) -> list[dict]:
    """Rows of one section that this variation really has. A variation's own
    version of a move replaces the generic one with the same input."""
    c = info(character_id)
    if not c:
        return []
    rows = [m for m in c["moves"] if m["section"] == section and not m.get("modifier")
            and m.get("input") and _in_variation(m, variation)]
    own = {m["input"] for m in rows if variation in m["variations"]}
    return [m for m in rows if variation in m["variations"] or m["input"] not in own]


def kombos(character_id: str, variation: str | None) -> list[dict]:
    return moves(character_id, variation, "Combo Attacks")


def lows_and_overheads(character_id: str, variation: str | None) -> tuple[set[str], set[str]]:
    lows, highs = set(), set()
    for section in ("Basic Attacks", "Combo Attacks", "Special Moves"):
        for m in moves(character_id, variation, section):
            if m["level"] == "low":
                lows.add(m["input"])
            elif m["level"] == "overhead":
                highs.add(m["input"])
    return lows, highs

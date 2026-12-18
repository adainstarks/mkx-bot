"""Where a forward-jumping fighter will be (12-05). Every character's forward
jump (action 0x2004 on its first airborne frame) follows the same path each time
(the spread between jumps 20 frames in is 1-19 units, 22,194 jumps), so the
travel along the stage and the height f frames after take-off come from a table
built from the recorded fights (tools/build_jump_paths.py ->
data/moves/jump_paths.json). Env.aa_box times the anti-air with it."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PATHS = Path(__file__).resolve().parents[1] / "data" / "moves" / "jump_paths.json"
FORWARD_JUMP = 0x2004


@lru_cache(maxsize=1)
def _table() -> dict | None:
    try:
        return json.loads(PATHS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=64)
def path(name: str | None) -> dict | None:
    """{"travel": [...], "height": [...]} for the character, else its first
    skin's (char_scorpion_b -> char_scorpion_a), else the all-character path."""
    t = _table()
    if not t:
        return None
    chars = t.get("chars", {})
    if name:
        if name in chars:
            return chars[name]
        if name.startswith("char_") and name[-2:-1] == "_" and name[:-1] + "a" in chars:
            return chars[name[:-1] + "a"]
    return t.get("default")


def at(name: str | None, f: float) -> tuple[float, float] | None:
    """(travel toward the side he faced at take-off, height) f frames after
    take-off; past the end of the table, its last frame."""
    p = path(name)
    if p is None:
        return None
    tr, ht = p["travel"], p["height"]
    i = min(max(int(round(f)), 0), len(tr) - 1)
    return float(tr[i]), float(ht[i])


def frames(name: str | None) -> int:
    p = path(name)
    return len(p["travel"]) if p else 0

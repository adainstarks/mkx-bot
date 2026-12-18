"""What move a press means (12-05, press log): from the inputs of the macro that
made it, as the game reads them, not from what the game did.

    tab = table("char_scorpion_a", "Hellfire")
    intent(tab, own_dirs, t_now, rel="b", x=4, ex=False, last=None, air=False)
      -> ("normal", "SC_ATTACK3AWAY")

own_dirs: the macro's own stick changes as (game frame, relative direction
string of 'u' 'd' 'b' 'f'), the press's own direction last. A special is meant
when those make its motion the way the game reads one (env.MOTION_WINDOW,
lab 12-04: the button at most 17 frames after the first direction's press,
the second direction any time after it); the next hit of the string the macro
is in when `last` (the move its previous press meant) has that continuation;
else the normal for the press's direction. In the air: an air attack (or the
special's air version).
"""
from __future__ import annotations

import re
from functools import lru_cache

from . import movedata

MOTION_WINDOW = 17
NUM = {1: "1", 2: "2", 4: "3", 8: "4"}
SUFFIX = {"f": "TOWARDS", "b": "AWAY", "d": "DOWN"}


def _trait_of(character_id: str, variation: str | None) -> int | None:
    info = movedata.info(character_id) or {}
    for v in info.get("variations", []):
        if variation and v.get("name") == variation:
            return v.get("trait")
    return None


@lru_cache(maxsize=None)
def table(character_id: str, variation: str | None) -> dict:
    """prefix, the move keys of this character and variation, and the special
    motions: {(first, second, button digit, ex): key}."""
    info = movedata.info(character_id) or {}
    prefix = (info.get("key_prefix") or "").rstrip("_")
    trait = _trait_of(character_id, variation)
    keys = set()
    specials: dict[tuple, str] = {}
    for m in info.get("moves", []):
        k = m.get("key")
        if not k:
            continue
        t = re.search(r"_TRAIT(\d)$", k)
        if t and trait is not None and int(t.group(1)) != trait:
            continue
        keys.add(k)
        inp = (m.get("input") or "").replace(" ", "")
        mm = re.fullmatch(r"([dbf]),([dbf]),([1-4])(\+bl)?", inp)
        if mm and "Air" not in k:
            ex = "EX" in k
            specials.setdefault((mm.group(1), mm.group(2), mm.group(3), ex), k)
    air = {}
    for m in info.get("moves", []):
        k = m.get("key") or ""
        if "Air" in k and (m.get("input") or ""):
            mm = re.fullmatch(r"([dbf]),([dbf]),([1-4])(\+bl)?", m["input"].replace(" ", ""))
            if mm:
                air.setdefault((mm.group(1), mm.group(2), mm.group(3), "EX" in k), k)
    return {"prefix": prefix, "trait": trait, "keys": keys, "specials": specials, "air": air}


def _with_trait(tab: dict, key: str) -> str | None:
    t = tab["trait"]
    if t is not None and f"{key}_TRAIT{t}" in tab["keys"]:
        return f"{key}_TRAIT{t}"
    return key if key in tab["keys"] else None


def motion(tab: dict, own_dirs: list, t_now: int, x: str, ex: bool, air: bool = False) -> str | None:
    """The special the macro's own stick steps make with button x, if any."""
    found = None
    for (first, second, digit, sx), key in (tab["air"] if air else tab["specials"]).items():
        if digit != x or sx != ex:
            continue
        seen_second = False
        for t, rel in reversed(own_dirs):
            if t_now - t > MOTION_WINDOW:
                break
            if "u" in rel and not air:
                continue
            if first in rel and seen_second:
                found = key
                break
            if second in rel:
                seen_second = True
        if found:
            break
    if found is None and ex:
        # an EX press with no EX version: the plain special
        return motion(tab, own_dirs, t_now, x, False, air)
    return found


def intent(tab: dict, own_dirs: list, t_now: int, rel: str, x: str, ex: bool = False,
           last: str | None = None, air: bool = False) -> tuple[str, str | None]:
    """(kind, key): kind 'special' / 'string' / 'normal' / 'air'; key None
    when the table has no such move."""
    sp = motion(tab, own_dirs, t_now, x, ex, air)
    if sp:
        return "special", sp
    if air:
        k = f"AIR_ATTACK{x}"
        return "air", k if k in tab["keys"] else None
    sfx = "DOWN" if "d" in rel else SUFFIX.get(rel.replace("u", ""), "")
    if last:
        k = _with_trait(tab, f"{strip_trait(last)}_{x}{sfx}")
        if k:
            return "string", k
    p = tab["prefix"]
    k = _with_trait(tab, f"{p}_ATTACK{x}{sfx}") or _with_trait(tab, f"{p}_ATTACK{x}")
    return "normal", k


def strip_trait(key: str | None) -> str | None:
    return re.sub(r"_TRAIT\d$", "", key) if key else key

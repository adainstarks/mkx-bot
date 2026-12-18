"""Every attack's frame data as the game's own AI keeps it, for every character and
variation (12-11: no move missing from the table).

MKScript/MK10AI.mko (the "master AI script") holds one gAIAttackPropTable per character
script and per variation script: 3,942 rows of AIAttackProps (0xB8 bytes each, the same
struct the running game keeps per fighter, mkx/sensory.py). The move list the hash files are
joined to (tools/parse_mko_moves.py) has only the moves the pause menu shows, ~70 a
character; this has all of them: EX and variation versions, follow-ups, stance moves, throws,
jump attacks, the walk / dash / jump entries.

A row's key is made from the script's hash and the move's function hash (the FNV-1 hash the
game shows at CharacterAttackProc + 0x140, Fighter.move_hash), read from
MK10AISensoryInterface::CreateHashFromScriptFunc (0x140380a80):

    key = ((script ^ script << 20) & 0xFFF00000) | ((func >> 12) ^ (func & 0xFFFFF))

so the low 20 bits name the move and the top 12 the script. Which script a table belongs to
is found from the names: each table's low 20 bits are matched to the identifiers in every
CHAR_/TRAIT_ script, weighted by how rare the name is (all 141 tables have one clear best).

    python tools/build_attack_props.py      -> data/moves/attack_props.json
        {"chars": {"Scorpion": {"0": {"<low20 hex>": [start, end, miss, hit, block, vhit,
         vblock, damage, block damage, block req, reach, name]}, "1": ..., }}}

mkx/attack_props.py reads it. Nothing is written to the game folder.
"""
from __future__ import annotations

import json
import re
import struct
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME = Path(r"C:\Program Files (x86)\Steam\steamapps\common\MK10\MKScript")
OUT = ROOT / "data" / "moves" / "attack_props.json"
REC = 0xB8
THROW_KEY = 0x2D709166          # the throw, shared by every character's table
FIRST = 102488                  # a row of the first table (Scorpion's); the walk finds both ends


def fnv1(name: str) -> int:
    h = 0x811C9DC5
    for b in name.encode():
        h = (h * 0x01000193) & 0xFFFFFFFF
        h ^= b
    return h


def fold(func_hash: int) -> int:
    """The low 20 bits of a row's key from the move's function hash."""
    return (func_hash >> 12) ^ (func_hash & 0xFFFFF)


def row(b: bytes, o: int) -> tuple:
    key, = struct.unpack_from("<I", b, o)
    ticks = struct.unpack_from("<7i", b, o + 0x10)
    dmg, bdmg = struct.unpack_from("<ff", b, o + 0x68)
    req, = struct.unpack_from("<I", b, o + 0x70)
    reach, = struct.unpack_from("<f", b, o + 0x84)
    return key, ticks, dmg, bdmg, req, reach


def good(b: bytes, o: int) -> bool:
    if o < 0 or o + REC > len(b):
        return False
    key, ticks, dmg, bdmg, req, reach = row(b, o)
    return (key > 0xFFFFF and all(-5 <= x < 3000 for x in ticks) and req <= 32
            and 0 <= dmg <= 1.01 and 0 <= bdmg <= 1.01 and -2000 < reach < 20000)


def tables(b: bytes) -> list[tuple[bool, list[tuple]]]:
    """(is a character's base table, rows) in file order."""
    o = FIRST
    while good(b, o - REC):
        o -= REC
    rows = []
    while good(b, o):
        rows.append(row(b, o))
        o += REC
    out, i = [], 0
    while i < len(rows):
        top, part, base = rows[i][0] >> 20, [rows[i]], False
        i += 1
        while i < len(rows):
            if rows[i][0] >> 20 == top:
                part.append(rows[i])
            elif rows[i][0] == THROW_KEY and i + 1 < len(rows) and rows[i + 1][0] >> 20 == top:
                part.append(rows[i])
                base = True
            else:
                break
            i += 1
        out.append((base, part))
    return out


def identifiers(path: Path) -> set[str]:
    return {m.group().decode() for m in re.finditer(rb"[A-Za-z_][A-Za-z0-9_]{2,63}", path.read_bytes())}


def main() -> None:
    files = {p.name.lower(): p for p in GAME.glob("*.mko")}
    chars = sorted({p.name[5:-6] for p in GAME.glob("CHAR_*_A.mko")})
    ids = {}
    for c in chars:
        ids[(c, 0)] = identifiers(files[f"char_{c}_a.mko".lower()])
        for k in (1, 2, 3):
            f = files.get(f"trait_{c}{k}.mko".lower())
            if f is not None:
                ids[(c, k)] = identifiers(f)
    for boss in ("Baraka", "Rain", "ShinnokBoss", "Sindel", "Tanya"):
        f = files.get(f"{boss}_a.mko".lower())
        if f is not None:
            ids[(boss, 0)] = identifiers(f)
    seen = Counter(n for s in ids.values() for n in s)
    folds = {k: {fold(fnv1(n)): n for n in v} for k, v in ids.items()}
    out: dict[str, dict[str, dict]] = {}
    named = total = skipped = 0
    for base, rows in tables((GAME / "MK10AI.mko").read_bytes()):
        score = []
        for key, m in folds.items():
            if base != (key[1] == 0):
                continue
            hits = [m[r[0] & 0xFFFFF] for r in rows if (r[0] & 0xFFFFF) in m]
            score.append((sum(1 / seen[h] for h in hits), len(hits), key))
        score.sort(reverse=True)
        best = score[0]
        if best[1] < max(2, 0.6 * len(rows)) or (len(score) > 1 and best[0] <= score[1][0]):
            # (a trait table of 2-4 rows whose names its sisters share too: the file order,
            # the tables follow their character's base table 1, 2, 3)
            if best[1] < 2:
                skipped += len(rows)           # arena interactables: no character's
                continue
            last = list(out)[-1]
            k = str(max(int(x) for x in out[last]) + 1)
            best = (0, 0, (last, int(k)))
        (c, t) = best[2]
        if not base and c != list(out)[-1]:
            c, t = list(out)[-1], max(int(x) for x in out[list(out)[-1]]) + 1
        table = out.setdefault(c, {}).setdefault(str(t), {})
        for key, ticks, dmg, bdmg, req, reach in rows:
            total += 1
            low = key & 0xFFFFF
            name = "throw" if key == THROW_KEY else folds[(c, t)].get(low) or folds[(c, 0)].get(low)
            if name is None:
                name = next((folds[k][low] for k in folds if k[0] == c and low in folds[k]), None)
            named += name is not None
            table[f"{low:05x}" if key != THROW_KEY else "throw"] = [
                *ticks, round(dmg * 100, 3), round(bdmg * 100, 3), req, round(reach, 1), name]
    OUT.write_text(json.dumps({"fields": ["start", "end", "miss", "hit", "block", "victim_hit", "victim_block",
                                          "damage", "block_damage", "block_req", "reach", "name"],
                               "chars": out}, separators=(",", ":")), encoding="utf-8")
    print(f"{len(out)} characters, {sum(len(t) for t in out.values())} tables, {total} rows, {named} named,"
          f" {skipped} arena rows left out -> {OUT} ({OUT.stat().st_size // 1024} KB)")
    for c, t in out.items():
        print(f"  {c:14s} " + "  ".join(f"{k}: {len(v)}" for k, v in sorted(t.items())))


if __name__ == "__main__":
    main()

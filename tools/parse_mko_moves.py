"""Read every character's move list straight out of the game's script files.

    python tools/parse_mko_moves.py            -> data/moves/game/<Character>.json

Each MKScript/CHAR_<Name>_A.mko holds the table the pause menu's Move List is
drawn from: one 0x68-byte record per move, in the order shown in the game
(basic attacks, jumping attacks, throws, combo attacks, special moves,
finishing moves). Found by locating a move's on-screen numbers in memory and
then the same bytes in the file; see docs/MEMORY_MAP.md.

Record layout (little endian):
    +0x00 u64  offset of the move's key string in the file's string section
    +0x08 i32  1 for a real move, 0 for a heading
    +0x0C i32  row style (2 = move, 1 = modifier such as a cancel or meter burn)
    +0x28 i32  which variations have it: bit 0 none chosen, bits 1-3 = variation 1-3
    +0x38 i32  hit level: 1 high, 2 mid, 3 low, 5 throw, 6 overhead, 7 n/a
    +0x3C f32  damage (fraction of a life bar)      +0x40 f32  block damage
    +0x44 6 x i32  start-up, active, recover, block advantage, hit advantage, cancel
Nothing is written to the game folder.
"""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME = Path(r"C:\Program Files (x86)\Steam\steamapps\common\MK10\MKScript")
OUT = ROOT / "data" / "moves" / "game"
REC = 0x68
ZERO = bytes(REC - 8)
HIT_LEVEL = {0: "", 1: "high", 2: "mid", 3: "low", 4: "type4", 5: "throw",
             6: "overhead", 7: "n/a", 8: "type8"}
KEY_RE = re.compile(rb"^[A-Za-z0-9_ '\-+.!?/&:,()]{1,80}$")


def cstring(b: bytes, off: int) -> bytes | None:
    if not 0 <= off < len(b):
        return None
    end = b.find(b"\0", off, off + 96)
    if end < 0:
        return None
    return b[off:end]


def find_table(b: bytes) -> tuple[int, int] | None:
    """(file offset of the 'BASIC ATTACKS' heading record, string-section base)."""
    k = b.find(b"BASIC ATTACKS\0")
    if k < 0:
        return None
    for p in range(0, len(b) - 2 * REC, 8):
        if b[p + 8:p + REC] != ZERO:
            continue
        name_off = struct.unpack_from("<Q", b, p)[0]
        if not 0 < name_off < len(b):
            continue
        base = k - name_off
        if base < 0:
            continue
        nxt = b[p + REC:p + 2 * REC]
        off2, real, style = struct.unpack_from("<Qii", nxt, 0)
        if real != 1 or style not in (1, 2):
            continue
        key = cstring(b, base + off2)
        if key and KEY_RE.match(key):
            return p, base
    return None


def parse(path: Path) -> list[dict] | None:
    b = path.read_bytes()
    found = find_table(b)
    if found is None:
        return None
    p, base = found
    rows = []
    section = ""
    blanks = 0
    while p + REC <= len(b):
        e = b[p:p + REC]
        name_off, real, style = struct.unpack_from("<Qii", e, 0)
        misc = struct.unpack_from("<6i", e, 0x10)
        var, = struct.unpack_from("<i", e, 0x28)
        misc2 = struct.unpack_from("<3i", e, 0x2C)
        level, = struct.unpack_from("<i", e, 0x38)
        dmg, blk = struct.unpack_from("<ff", e, 0x3C)
        fd = struct.unpack_from("<6i", e, 0x44)
        tail = struct.unpack_from("<3i", e, 0x5C)
        key = cstring(b, base + name_off) if name_off else b""
        ok = (key is not None and (key == b"" or KEY_RE.match(key))
              and real in (0, 1) and 0 <= style <= 4 and 0 <= var <= 31   # Triborg: 4 variations = bits 1-4 (12-04)
              and 0 <= level <= 8 and 0.0 <= dmg <= 1.5 and 0.0 <= blk <= 1.5
              and all(-2000 < v < 2000 for v in fd))
        if not ok:
            break
        if key == b"":
            blanks += 1
            if blanks > 3:
                break
            p += REC
            continue
        blanks = 0
        name = key.decode("ascii")
        if real == 0 and level == 0 and name.isupper() and not any(fd) and dmg == 0:
            section = name
            if name not in ("BASIC ATTACKS", "JUMPING ATTACKS", "COMBO ATTACKS",
                            "SPECIAL MOVES", "FINISHING MOVES", "THROWS") \
                    and section and rows and rows[-1]["section"] == "FINISHING MOVES":
                section = "FINISHING MOVES"     # faction kills etc. stay there
            if name == section:
                p += REC
                continue
        rows.append({
            "key": name, "section": section, "row": style, "variations": var,
            "level": HIT_LEVEL.get(level, str(level)), "level_id": level,
            "damage": round(dmg * 100, 3), "block_damage": round(blk * 100, 3),
            "startup": fd[0], "active": fd[1], "recover": fd[2],
            "block_adv": fd[3], "hit_adv": fd[4], "cancel": fd[5],
            "misc": list(misc) + list(misc2) + list(tail),
        })
        p += REC
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(GAME.glob("CHAR_*_A.mko"))
    summary = []
    for f in files:
        name = f.stem[len("CHAR_"):-2]
        rows = parse(f)
        if not rows:
            summary.append((name, 0, {}))
            continue
        (OUT / f"{name}.json").write_text(json.dumps(rows, indent=0))
        by = {}
        for r in rows:
            by[r["section"]] = by.get(r["section"], 0) + 1
        summary.append((name, len(rows), by))
    for name, n, by in summary:
        short = ", ".join(f"{k.split()[0].lower()} {v}" for k, v in by.items())
        print(f"{name:<14s} {n:4d}  {short}")
    print(len([s for s in summary if s[1]]), "of", len(files), "characters parsed")


if __name__ == "__main__":
    sys.exit(main())

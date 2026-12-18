"""Decode the game's per-player input records (what each player is pressing).

The game keeps, in its static data, one input record per controller and one
per player (see docs/MEMORY_MAP.md). In the player records:

    directions (screen, not relative to facing; a diagonal is its own bit)
        0x1 up   0x2 down   0x4 left   0x8 right
        0x20000 up-left   0x40000 up-right   0x80000 down-left   0x100000 down-right
    buttons
        0x40 X / front punch   0x10 Y / back punch   0x20 A / front kick
        0x80 B / back kick     0x8000 RT / block     0x1000 LB / throw
        0x2000 RB / interact   0x4000 LT / flip stance   0x100 Start

Checked 2 December 2026 against a real controller on every frame of an
online session (the direction bits matched it 97-100%, facing either way).
"""
from __future__ import annotations

import numpy as np

from .pad import Btn, Dir

UP_BITS = 0x1 | 0x20000 | 0x40000
DOWN_BITS = 0x2 | 0x80000 | 0x100000
LEFT_BITS = 0x4 | 0x20000 | 0x80000
RIGHT_BITS = 0x8 | 0x40000 | 0x100000
BUTTONS = {0x40: Btn.FP, 0x10: Btn.BP, 0x20: Btn.FK, 0x80: Btn.BK, 0x8000: Btn.BLOCK,
           0x1000: Btn.THROW, 0x2000: Btn.INTERACT, 0x4000: Btn.STANCE, 0x100: Btn.START}


def directions(words: np.ndarray) -> np.ndarray:
    """Input words -> screen directions as Dir bits (UP 1, DOWN 2, LEFT 4, RIGHT 8)."""
    w = words.astype(np.int64)
    out = np.zeros(len(w), dtype=np.int64)
    out |= np.where(w & UP_BITS, int(Dir.UP), 0)
    out |= np.where(w & DOWN_BITS, int(Dir.DOWN), 0)
    out |= np.where(w & LEFT_BITS, int(Dir.LEFT), 0)
    out |= np.where(w & RIGHT_BITS, int(Dir.RIGHT), 0)
    return out


def buttons(words: np.ndarray) -> np.ndarray:
    """Input words -> buttons as Btn bits."""
    w = words.astype(np.int64)
    out = np.zeros(len(w), dtype=np.int64)
    for bit, b in BUTTONS.items():
        out |= np.where(w & bit, int(b), 0)
    return out


def relative(dirs: np.ndarray, facing_right: np.ndarray) -> list[str]:
    """Screen directions -> tokens relative to facing: '', 'u', 'd', 'f', 'b',
    'uf', 'ub', 'df', 'db' (forward = toward the opponent)."""
    out = []
    for d, fr in zip(dirs.tolist(), facing_right.tolist()):
        s = ""
        if d & Dir.UP:
            s += "u"
        elif d & Dir.DOWN:
            s += "d"
        right, left = bool(d & Dir.RIGHT), bool(d & Dir.LEFT)
        if right != left:
            s += "f" if (right == fr) else "b"
        out.append(s)
    return out

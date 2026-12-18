"""Checks for the input words in the frame rows (12-12): what each player is pressing, every frame.

StateReader._pad_word reads the u32 at + PAD_WORD of the input record PlayerInfo + INFO_PAD points at (looked up
again every PAD_EVERY reads or when the PlayerInfo changes); runner.raw_row writes it as columns 27 (player 1) and
28 (player 2), -1 when not read; dataset.state_from_row reads it back. No game needed.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mkx.dataset import state_from_row  # noqa: E402
from mkx.inputs import buttons, directions  # noqa: E402
from mkx.mem import ReadError  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.runner import RAW_PAD, raw_row  # noqa: E402
from mkx.state import INFO_PAD, PAD_EVERY, PAD_WORD, Fighter, GameState, StateReader  # noqa: E402

import numpy as np  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, got=None) -> None:
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  (got {got!r})"))
    if not ok:
        fails.append(name)


class FakeProc:
    """ptr / u32 over a dict of address -> value, counting the reads; `bad` addresses raise ReadError."""

    def __init__(self, mem: dict[int, int], bad=()):
        self.mem, self.bad, self.reads = dict(mem), set(bad), []

    def u32(self, a: int) -> int:
        self.reads.append(("u32", a))
        if a in self.bad or a not in self.mem:
            raise ReadError(f"{a:#x}")
        return self.mem[a] & 0xFFFFFFFF

    def ptr(self, a: int) -> int:
        self.reads.append(("ptr", a))
        if a in self.bad or a not in self.mem:
            raise ReadError(f"{a:#x}")
        return self.mem[a]


def reader(proc: FakeProc) -> StateReader:
    r = StateReader.__new__(StateReader)
    r.p = proc
    r._pad_at = [[0, 0, 0], [0, 0, 0]]
    return r


INFO1, INFO2, REC1, REC2 = 0x1000, 0x2000, 0x50000, 0x60000
FP_RIGHT = 0x40 | 0x8                       # front punch + right on the screen

# 1. the reader
p = FakeProc({INFO1 + INFO_PAD: REC1, REC1 + PAD_WORD: FP_RIGHT, INFO2 + INFO_PAD: REC2, REC2 + PAD_WORD: 0})
r = reader(p)
check("reader: player 1's word", r._pad_word(INFO1, 0) == FP_RIGHT, r._pad_word(INFO1, 0))
check("reader: player 2's word", r._pad_word(INFO2, 1) == 0)
p.reads.clear()
for _ in range(PAD_EVERY * 3):
    r._pad_word(INFO1, 0)
n_ptr = sum(1 for k, _ in p.reads if k == "ptr")
check(f"reader: the record is looked up again every {PAD_EVERY} reads, one read a frame otherwise",
      n_ptr == 3 and len(p.reads) == PAD_EVERY * 3 + 3, (n_ptr, len(p.reads)))
p.mem[INFO1 + INFO_PAD] = REC2               # a new fight binds another record
p.mem[0x3000 + INFO_PAD] = REC1
p.reads.clear()
check("reader: a new PlayerInfo looks the record up at once", r._pad_word(0x3000, 0) == FP_RIGHT
      and p.reads[0] == ("ptr", 0x3000 + INFO_PAD), p.reads)
p.bad.add(REC1 + PAD_WORD)
check("reader: an unreadable word gives None", r._pad_word(0x3000, 0) is None)
p.bad.discard(REC1 + PAD_WORD)
p.reads.clear()
check("reader: after a failed read it looks the record up again", r._pad_word(0x3000, 0) == FP_RIGHT
      and p.reads[0][0] == "ptr", p.reads)
q = FakeProc({INFO1 + INFO_PAD: 0})
r2 = reader(q)
check("reader: no record bound gives None", r2._pad_word(INFO1, 0) is None)
q2 = FakeProc({}, bad={INFO1 + INFO_PAD})
check("reader: an unreadable PlayerInfo gives None, no exception", reader(q2)._pad_word(INFO1, 0) is None)


# 2. the frame rows
def fighter(w):
    return Fighter(name="x", life=1.0, meter=0.0, stamina=1.0, x=0.0, y=0.0, z=0.0, action=0, flags=0, phase=0,
                   pad_word=w)


row = raw_row(GameState(frame=7, ticks=0, timer=0, p1=fighter(FP_RIGHT), p2=fighter(0x8000 | 0x2)), 0, 0)
check("rows: 29 columns", len(row) == 29, len(row))
check("rows: RAW_PAD names one column per fighter", RAW_PAD == ("pad_word",))
check("rows: player 1's word at 27, player 2's at 28", row[27] == FP_RIGHT and row[28] == 0x8002, row[27:])
row_none = raw_row(GameState(frame=7, ticks=0, timer=0, p1=fighter(None), p2=fighter(None)), 0, 0)
check("rows: not read = -1", row_none[27:] == [-1.0, -1.0], row_none[27:])
big = 0x100000 | 0x8000 | 0x80
row_big = raw_row(GameState(frame=7, ticks=0, timer=0, p1=fighter(big), p2=fighter(0xFFFFFFFF)), 0, 0)
arr = np.asarray([row_big], dtype=np.float64)
check("rows: float64 keeps every u32 exactly", int(arr[0, 27]) == big and int(arr[0, 28]) == 0xFFFFFFFF)

# 3. read back
s = state_from_row(np.asarray(row, dtype=np.float64))
check("read back: both words", s.p1.pad_word == FP_RIGHT and s.p2.pad_word == 0x8002, (s.p1.pad_word, s.p2.pad_word))
s = state_from_row(np.asarray(row_none, dtype=np.float64))
check("read back: -1 = None", s.p1.pad_word is None and s.p2.pad_word is None)
s = state_from_row(np.asarray(row[:27], dtype=np.float64))
check("read back: an older 27-column row has no words", s.p1.pad_word is None and s.frame == 7)

# 4. decoding (mkx/inputs.py)
w = np.asarray([row[27], row[28]], dtype=np.int64)
check("decode: player 1 holds front punch and right", int(buttons(w)[0]) == int(Btn.FP)
      and int(directions(w)[0]) == int(Dir.RIGHT), (buttons(w), directions(w)))
check("decode: player 2 holds block and down", int(buttons(w)[1]) == int(Btn.BLOCK)
      and int(directions(w)[1]) == int(Dir.DOWN))

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)

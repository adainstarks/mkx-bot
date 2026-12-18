"""Who drives the player: the person's own controller or the bot (12-03 night).

tools/takeover.py hooks XInputGetState inside the game the person plays and
passes his controller straight through, except while the bot has control:
then the game reads the bot's pad from this shared block instead. Both tools
use this layout (little endian), named "mkx_pad_<slot>" like mkx/hookpad.py:

    0   XINPUT_STATE the bot is pressing (written by mkx.hookpad.HookPad)
    16  u32 connected (HookPad writes 1)
    20  u32 mode: 0 = the person plays, 1 = the bot plays
    24  u32 number of hand-overs so far
    28  u32 bot alive: train.py sets it while it plays a fight

The game only gets the bot's pad while mode is 1 *and* the bot is alive, so
menus, loading and the moments between fights always belong to the person.
tools/takeover.py must create the block (32 bytes) before train.py opens it.
"""
from __future__ import annotations

import mmap
import struct

SIZE = 32
MODE, HANDOVERS, ALIVE = 20, 24, 28
PERSON, BOT = 0, 1


class Takeover:
    def __init__(self, slot: int):
        self.slot = slot
        self._mm = mmap.mmap(-1, SIZE, tagname=f"mkx_pad_{slot}")

    def _get(self, off: int) -> int:
        return struct.unpack_from("<I", self._mm, off)[0]

    def _put(self, off: int, v: int) -> None:
        struct.pack_into("<I", self._mm, off, v & 0xFFFFFFFF)

    def mode(self) -> int:
        return self._get(MODE)

    def human(self) -> bool:
        """The person has control (the bot's presses do not reach the game)."""
        return self._get(MODE) != BOT

    def set_mode(self, mode: int) -> None:
        if mode != self._get(MODE):
            self._put(MODE, mode)
            self._put(HANDOVERS, self._get(HANDOVERS) + 1)

    def toggle(self) -> int:
        self.set_mode(PERSON if self._get(MODE) == BOT else BOT)
        return self._get(MODE)

    def handovers(self) -> int:
        return self._get(HANDOVERS)

    def alive(self) -> bool:
        return self._get(ALIVE) == 1

    def set_alive(self, on: bool) -> None:
        self._put(ALIVE, 1 if on else 0)

    def close(self) -> None:
        self._mm.close()

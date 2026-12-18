"""A controller for one game copy that needs no virtual device: the copy's
XInputGetState is hooked (tools/launch_copy.py --slot N) to read a 20-byte
shared-memory block, which this class writes. Same interface as pad.Pad, so
Env / train.py can use either.

Block "mkx_pad_<slot>" (little endian): XINPUT_STATE (u32 packet, u16
buttons, u8 left trigger, u8 right trigger, 4 x i16 sticks) + u32 connected,
then (12-05, lockstep gate) u32 ack at +20 and u32 lock at +24: with lock 1 the
copy's pad poll waits until ack (the fight frame the bot has answered) reaches
the game's fight frame, so every input lands on the frame it was meant for.
u32 polled at +28 is written by the copy: the fight frame at its latest pad
poll, set before the wait. The poll comes after the frame's simulation, so
polled >= f means frame f is finished (the fight frame counter itself moves
before the fighters are written: reading on its change saw half a frame).
"""
from __future__ import annotations

import mmap
import struct
import time

from .pad import Btn, Dir

BLOCK = struct.Struct("<IHBBhhhhI")
SIZE = 32                    # BLOCK (20) + ack + lock + polled
ACK_AT, LOCK_AT, POLLED_AT = 20, 24, 28
_U32 = struct.Struct("<I")

_BUTTONS = {
    Btn.FP: 0x4000,      # X
    Btn.BP: 0x8000,      # Y
    Btn.FK: 0x1000,      # A
    Btn.BK: 0x2000,      # B
    Btn.THROW: 0x0100,   # LB
    Btn.INTERACT: 0x0200,  # RB
    Btn.START: 0x0010,
    Btn.BACK: 0x0020,
}
_DPAD = {Dir.UP: 0x1, Dir.DOWN: 0x2, Dir.LEFT: 0x4, Dir.RIGHT: 0x8}


def block_name(slot: int) -> str:
    return f"mkx_pad_{slot}"


class HookPad:
    kind = "hook"

    def __init__(self, slot: int, name: str | None = None):
        """name: another block than mkx_pad_<slot> (P2's pad: block_name(slot) + "_p2",
        tools/launch_copy.py --p2-pad)"""
        self.slot = slot
        self._mm = mmap.mmap(-1, SIZE, tagname=name or block_name(slot))
        self._packet = 0
        self._dir, self._btn = None, None
        self._locked = False
        self.set(Dir.NONE, Btn.NONE)

    def set(self, direction: Dir = Dir.NONE, buttons: Btn = Btn.NONE) -> None:
        if direction == self._dir and buttons == self._btn:
            return
        w = 0
        for flag, bit in _DPAD.items():
            if direction & flag:
                w |= bit
        for flag, bit in _BUTTONS.items():
            if buttons & flag:
                w |= bit
        lt = 255 if buttons & Btn.STANCE else 0
        rt = 255 if buttons & Btn.BLOCK else 0
        self._packet = (self._packet + 1) & 0xFFFFFFFF
        self._mm.seek(0)
        self._mm.write(BLOCK.pack(self._packet, w, lt, rt, 0, 0, 0, 0, 1))
        self._dir, self._btn = direction, buttons

    def release(self) -> None:
        self.set(Dir.NONE, Btn.NONE)

    def ack(self, frame: int) -> None:
        """The bot's input for the frame after `frame` is set (lockstep gate)."""
        self._mm.seek(ACK_AT)
        self._mm.write(_U32.pack(int(frame) & 0xFFFFFFFF))

    def polled(self) -> int:
        """The fight frame at the copy's latest poll of this pad (0: none yet,
        or a copy launched before 12-05 evening)."""
        return _U32.unpack_from(self._mm, POLLED_AT)[0]

    def lockstep(self, on: bool) -> None:
        """Make the copy wait for ack() every frame (on) or not (off)."""
        self._locked = bool(on)
        self._mm.seek(LOCK_AT)
        self._mm.write(_U32.pack(1 if on else 0))

    def tap(self, direction: Dir = Dir.NONE, buttons: Btn = Btn.NONE,
            hold: float = 0.05, gap: float = 0.05) -> None:
        self.set(direction, buttons)
        time.sleep(hold)
        self.release()
        time.sleep(gap)

    def close(self) -> None:
        try:
            if self._locked:
                self.lockstep(False)
            self.release()
        finally:
            self._mm.close()

    def __enter__(self) -> "HookPad":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

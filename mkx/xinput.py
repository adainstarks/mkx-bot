"""Read controllers through XInput, the same way the game does.

Read-only and separate from pad.py on purpose: the match recorder uses this
and must never load the virtual-controller library.
"""
from __future__ import annotations

import ctypes


class _XGamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _XState(ctypes.Structure):
    _fields_ = [("dwPacketNumber", ctypes.c_ulong), ("Gamepad", _XGamepad)]


_xinput = ctypes.WinDLL("xinput1_4")


def read_slot(slot: int) -> tuple[int, int, int] | None:
    """(buttons, left trigger, right trigger) or None if nothing is plugged in."""
    st = _XState()
    if _xinput.XInputGetState(slot, ctypes.byref(st)) != 0:
        return None
    g = st.Gamepad
    return g.wButtons, g.bLeftTrigger, g.bRightTrigger


def xinput_slots() -> dict[int, tuple[int, int, int]]:
    """Connected XInput slots -> (buttons, left trigger, right trigger)."""
    out = {}
    for i in range(4):
        s = read_slot(i)
        if s is not None:
            out[i] = s
    return out

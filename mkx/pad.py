"""The bot's hands: a virtual Xbox 360 controller (ViGEmBus + vgamepad).

MKX reads controllers through XInput, so the game sees this exactly like a
real pad plugged into the PC. Button names follow the game's default layout:

    X  front punch (1)     Y  back punch (2)
    A  front kick  (3)     B  back kick  (4)
    RT block               LB throw
    RB interact            LT flip stance
    d-pad move             Start pause / Back reset (practice)

`Pad.set()` takes a direction and a set of buttons and holds them until the
next call, which is what a frame-by-frame controller loop wants.
"""
from __future__ import annotations

import ctypes
import time
from enum import IntFlag

try:
    import vgamepad as vg
except ImportError:     # Linux (the learner on Hamilton): only Btn / Dir are used there
    vg = None


class _XUSB:
    """XInput's button masks (XINPUT_GAMEPAD_*), the values vgamepad's
    XUSB_BUTTON carries; stands in for it where vgamepad is not installed."""
    XUSB_GAMEPAD_DPAD_UP, XUSB_GAMEPAD_DPAD_DOWN = 0x0001, 0x0002
    XUSB_GAMEPAD_DPAD_LEFT, XUSB_GAMEPAD_DPAD_RIGHT = 0x0004, 0x0008
    XUSB_GAMEPAD_START, XUSB_GAMEPAD_BACK = 0x0010, 0x0020
    XUSB_GAMEPAD_LEFT_THUMB, XUSB_GAMEPAD_RIGHT_THUMB = 0x0040, 0x0080
    XUSB_GAMEPAD_LEFT_SHOULDER, XUSB_GAMEPAD_RIGHT_SHOULDER = 0x0100, 0x0200
    XUSB_GAMEPAD_GUIDE = 0x0400
    XUSB_GAMEPAD_A, XUSB_GAMEPAD_B, XUSB_GAMEPAD_X, XUSB_GAMEPAD_Y = 0x1000, 0x2000, 0x4000, 0x8000


B = vg.XUSB_BUTTON if vg is not None else _XUSB


class Btn(IntFlag):
    NONE = 0
    FP = 1 << 0        # front punch  (X)
    BP = 1 << 1        # back punch   (Y)
    FK = 1 << 2        # front kick   (A)
    BK = 1 << 3        # back kick    (B)
    BLOCK = 1 << 4     # RT
    THROW = 1 << 5     # LB
    INTERACT = 1 << 6  # RB
    STANCE = 1 << 7    # LT
    START = 1 << 8
    BACK = 1 << 9


class Dir(IntFlag):
    """Absolute screen directions. Use `Pad.set(..., facing=)` for forward/back."""
    NONE = 0
    UP = 1
    DOWN = 2
    LEFT = 4
    RIGHT = 8


_DIGITAL = {
    Btn.FP: B.XUSB_GAMEPAD_X,
    Btn.BP: B.XUSB_GAMEPAD_Y,
    Btn.FK: B.XUSB_GAMEPAD_A,
    Btn.BK: B.XUSB_GAMEPAD_B,
    Btn.THROW: B.XUSB_GAMEPAD_LEFT_SHOULDER,
    Btn.INTERACT: B.XUSB_GAMEPAD_RIGHT_SHOULDER,
    Btn.START: B.XUSB_GAMEPAD_START,
    Btn.BACK: B.XUSB_GAMEPAD_BACK,
}
_DPAD = {
    Dir.UP: B.XUSB_GAMEPAD_DPAD_UP,
    Dir.DOWN: B.XUSB_GAMEPAD_DPAD_DOWN,
    Dir.LEFT: B.XUSB_GAMEPAD_DPAD_LEFT,
    Dir.RIGHT: B.XUSB_GAMEPAD_DPAD_RIGHT,
}


def relative_dir(up: bool = False, down: bool = False, forward: bool = False,
                 back: bool = False, facing_right: bool = True) -> Dir:
    """Forward/back (relative to the way the fighter faces) -> screen direction."""
    d = Dir.NONE
    if up:
        d |= Dir.UP
    if down:
        d |= Dir.DOWN
    if forward:
        d |= Dir.RIGHT if facing_right else Dir.LEFT
    if back:
        d |= Dir.LEFT if facing_right else Dir.RIGHT
    return d


_DS4_DIGITAL: dict = {}
_DS4_DPAD: dict = {}
if vg is not None:     # the DualShock 4 tables are only needed to drive a real virtual pad
    D4 = vg.DS4_BUTTONS
    _DS4_DIGITAL = {
        Btn.FP: D4.DS4_BUTTON_SQUARE,
        Btn.BP: D4.DS4_BUTTON_TRIANGLE,
        Btn.FK: D4.DS4_BUTTON_CROSS,
        Btn.BK: D4.DS4_BUTTON_CIRCLE,
        Btn.THROW: D4.DS4_BUTTON_SHOULDER_LEFT,
        Btn.INTERACT: D4.DS4_BUTTON_SHOULDER_RIGHT,
        Btn.BLOCK: D4.DS4_BUTTON_TRIGGER_RIGHT,
        Btn.STANCE: D4.DS4_BUTTON_TRIGGER_LEFT,
        Btn.START: D4.DS4_BUTTON_OPTIONS,
        Btn.BACK: D4.DS4_BUTTON_SHARE,
    }
    _DD = vg.DS4_DPAD_DIRECTIONS
    _DS4_DPAD = {
        Dir.NONE: _DD.DS4_BUTTON_DPAD_NONE,
        Dir.UP: _DD.DS4_BUTTON_DPAD_NORTH,
        Dir.DOWN: _DD.DS4_BUTTON_DPAD_SOUTH,
        Dir.LEFT: _DD.DS4_BUTTON_DPAD_WEST,
        Dir.RIGHT: _DD.DS4_BUTTON_DPAD_EAST,
        Dir.UP | Dir.LEFT: _DD.DS4_BUTTON_DPAD_NORTHWEST,
        Dir.UP | Dir.RIGHT: _DD.DS4_BUTTON_DPAD_NORTHEAST,
        Dir.DOWN | Dir.LEFT: _DD.DS4_BUTTON_DPAD_SOUTHWEST,
        Dir.DOWN | Dir.RIGHT: _DD.DS4_BUTTON_DPAD_SOUTHEAST,
    }


class Pad:
    """kind="x360": a virtual Xbox 360 pad (the default).
    kind="ds4": a virtual DualShock 4. Steam turns PlayStation pads into Xbox
    ones for the game itself; use this when a real PlayStation controller was
    player 1 and Steam is keeping its slot (an Xbox-type pad then lands on
    slot 2 and the game ignores it)."""

    def __init__(self, kind: str = "x360") -> None:
        self.kind = kind
        self._pad = vg.VDS4Gamepad() if kind == "ds4" else vg.VX360Gamepad()
        self._dir = Dir.NONE
        self._btn = Btn.NONE
        self._pad.reset()
        self._pad.update()

    def _set_ds4(self, direction: Dir, buttons: Btn) -> None:
        p = self._pad
        p.reset()
        d = direction
        if d & Dir.UP and d & Dir.DOWN:
            d &= ~(Dir.UP | Dir.DOWN)
        if d & Dir.LEFT and d & Dir.RIGHT:
            d &= ~(Dir.LEFT | Dir.RIGHT)
        p.directional_pad(direction=_DS4_DPAD[d])
        for flag, b in _DS4_DIGITAL.items():
            if buttons & flag:
                p.press_button(button=b)
        p.right_trigger(value=255 if buttons & Btn.BLOCK else 0)
        p.left_trigger(value=255 if buttons & Btn.STANCE else 0)
        p.update()

    def set(self, direction: Dir = Dir.NONE, buttons: Btn = Btn.NONE) -> None:
        """Hold exactly this direction and these buttons until the next call."""
        if direction == self._dir and buttons == self._btn:
            return
        if self.kind == "ds4":
            self._set_ds4(direction, buttons)
            self._dir, self._btn = direction, buttons
            return
        p = self._pad
        p.reset()
        for flag, xb in _DPAD.items():
            if direction & flag:
                p.press_button(button=xb)
        for flag, xb in _DIGITAL.items():
            if buttons & flag:
                p.press_button(button=xb)
        p.right_trigger(value=255 if buttons & Btn.BLOCK else 0)
        p.left_trigger(value=255 if buttons & Btn.STANCE else 0)
        p.update()
        self._dir, self._btn = direction, buttons

    def release(self) -> None:
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, direction: Dir = Dir.NONE, buttons: Btn = Btn.NONE,
            hold: float = 0.05, gap: float = 0.05) -> None:
        """Press, wait, let go. For menus and tests, not for the fight loop."""
        self.set(direction, buttons)
        time.sleep(hold)
        self.release()
        time.sleep(gap)

    def close(self) -> None:
        try:
            self.release()
        finally:
            del self._pad

    def __enter__(self) -> "Pad":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# -- reading controllers back through XInput (what the game itself sees) ------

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


_xinput = ctypes.WinDLL("xinput1_4") if hasattr(ctypes, "WinDLL") else None


def xinput_slots() -> dict[int, tuple[int, int, int]]:
    """Connected XInput slots -> (buttons, left trigger, right trigger)."""
    out = {}
    for i in range(4):
        st = _XState()
        if _xinput.XInputGetState(i, ctypes.byref(st)) == 0:
            g = st.Gamepad
            out[i] = (g.wButtons, g.bLeftTrigger, g.bRightTrigger)
    return out


class DelayedPad:
    """Offline stand-in for online input delay (train.py --sim-delay N, 12-04):
    every set() reaches the wrapped pad N set() calls later. Env sets the pad
    once per frame it plays, so that is N frames late, like the ~3 frames
    measured online. tap() (Start in menus) and close() act at once.

    release() (12-05) makes the newest queued input neutral instead of queueing
    one more: called between two frames' set()s (Env lets go when a macro
    aborts), an extra queued input pushed the next one out within the same
    frame, so one input never reached the game, the next two came a frame
    early and a stray neutral frame followed. Online a let-go inside a frame
    is that frame's input, late like any other. ack()/lockstep() (the copy's
    lockstep gate) go straight to the wrapped pad: they are about the frame
    the bot is on, not delayed input."""

    def __init__(self, pad, frames: int):
        from collections import deque
        self.pad = pad
        self.frames = max(0, int(frames))
        self.kind = getattr(pad, "kind", "")
        self._q = deque()

    def set(self, direction: Dir = Dir.NONE, buttons: Btn = Btn.NONE) -> None:
        self._q.append((direction, buttons))
        while len(self._q) > self.frames:
            self.pad.set(*self._q.popleft())

    def release(self) -> None:
        if self._q:
            self._q[-1] = (Dir.NONE, Btn.NONE)
        else:
            self.pad.set(Dir.NONE, Btn.NONE)

    def release_now(self) -> None:
        """Let go of everything at once (a stall: paused or loading)."""
        self._q.clear()
        self.pad.release()

    def ack(self, frame: int) -> None:
        f = getattr(self.pad, "ack", None)
        if f is not None:
            f(frame)

    def lockstep(self, on: bool) -> None:
        f = getattr(self.pad, "lockstep", None)
        if f is not None:
            f(on)

    def polled(self) -> int | None:
        f = getattr(self.pad, "polled", None)
        return f() if f is not None else None

    def reset(self) -> None:
        """Drop inputs not yet sent (tests: each trial starts empty)."""
        self._q.clear()

    def tap(self, *args, **kwargs) -> None:
        self._q.clear()
        self.pad.tap(*args, **kwargs)

    def close(self) -> None:
        self._q.clear()
        self.pad.close()


class RemapPad:
    """What the bot presses is what its fighter does, even after the game has
    swapped the bot's inputs (12-06).

    The game keeps a table per controller (GAMEPAD + 0x78, 25 u32: for each
    input slot, the physical switch that now feeds it; Input::RemapButtons
    reads it). Input::SwapButtons swaps two entries, and
    RandomizeFaceButtonMapping (callable from character scripts) makes two
    random swaps among the four attack buttons. Jason's Pursuit (Relentless,
    plain and EX; 12-06 14:2x: 7 of 7 Pursuits in a copy 1 fight, 4 plain,
    3 EX, each flipped the table 25-29 frames in) scrambles the other
    player's controls this way:
    worstmm 12-06, every run against Jason, in the 2 s after an EX Pursuit 6%
    of the bot's presses came out as meant (95% otherwise), 52% in the next
    3 s; directions were swapped too (back read as forward, down as up).

    Every set() reads the table (table_fn() -> the first 8 entries, or None)
    and, for each input the bot means, presses the switch the table now gives
    that input's slot. Slots (12-06 probe on copy 2: entries swapped, each
    input pressed, the move read): 0 up, 1 down, 2 left, 3 right (absolute),
    4 back punch (Y), 5 front kick (A), 6 front punch (X), 7 back kick (B);
    the switches are the identity's values. Block, throw, stance and the menu
    buttons are not in those slots and go through as they are. Sits under
    DelayedPad, so the table is the one when the input reaches the game."""

    SLOTS = ((Dir.UP, 0, True), (Dir.DOWN, 1, True), (Dir.LEFT, 2, True), (Dir.RIGHT, 3, True),
             (Btn.BP, 4, False), (Btn.FK, 5, False), (Btn.FP, 6, False), (Btn.BK, 7, False))
    IDENTITY = (0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80)
    _BY_SWITCH = {0x1: (Dir.UP, True), 0x2: (Dir.DOWN, True), 0x4: (Dir.LEFT, True), 0x8: (Dir.RIGHT, True),
                  0x10: (Btn.BP, False), 0x20: (Btn.FK, False), 0x40: (Btn.FP, False), 0x80: (Btn.BK, False)}
    _DIRS = int(Dir.UP | Dir.DOWN | Dir.LEFT | Dir.RIGHT)
    _ATTACKS = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)

    def __init__(self, pad, table_fn):
        self.pad = pad
        self.table_fn = table_fn
        self.kind = getattr(pad, "kind", "")
        self.swapped_sets = 0      # set() calls with input while the table was not the identity
        self.remapped = 0          # ... whose input had to change
        self.unknown = 0           # entries holding a switch outside the 8 known (left as meant)
        self.read_fails = 0
        self.last_table = None     # the last table that was not the identity

    def scrambled(self) -> bool:
        """The table is not the identity now. 12-06: this is Jason's Pursuit
        debuff itself (Env.pursuit_on): while it is on, none of the bot's
        dashes or runs come out."""
        try:
            table = self.table_fn()
        except Exception:  # noqa: BLE001 - a failed read must not stop the bot
            self.read_fails += 1
            return False
        return table is not None and tuple(table[:8]) != self.IDENTITY

    def translate(self, direction, buttons, table):
        """(direction, buttons) to press for the bot's (direction, buttons) under `table`."""
        if table is None or tuple(table[:8]) == self.IDENTITY:
            return direction, buttons
        d_in, b_in = int(direction), int(buttons)
        d_out, b_out = d_in & ~self._DIRS, b_in & ~self._ATTACKS
        for flag, slot, is_dir in self.SLOTS:
            if not ((d_in if is_dir else b_in) & int(flag)):
                continue
            tgt = self._BY_SWITCH.get(int(table[slot]))
            if tgt is None:
                self.unknown += 1
                tgt = (flag, is_dir)
            f2, to_dir = tgt
            if to_dir:
                d_out |= int(f2)
            else:
                b_out |= int(f2)
        return Dir(d_out), Btn(b_out)

    def set(self, direction: Dir = Dir.NONE, buttons: Btn = Btn.NONE) -> None:
        if int(direction) & self._DIRS or int(buttons) & self._ATTACKS:
            try:
                table = self.table_fn()
            except Exception:  # noqa: BLE001 - a failed read must not stop the bot
                table, self.read_fails = None, self.read_fails + 1
            if table is not None and tuple(table[:8]) != self.IDENTITY:
                self.swapped_sets += 1
                self.last_table = tuple(table[:8])
                d2, b2 = self.translate(direction, buttons, table)
                self.remapped += (int(d2), int(b2)) != (int(direction), int(buttons))
                direction, buttons = d2, b2
        self.pad.set(direction, buttons)

    def __getattr__(self, name):
        # release, release_now, tap, close, ack, lockstep, polled, ...: the wrapped pad's
        return getattr(self.pad, name)


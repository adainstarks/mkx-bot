"""Keeps a partner process in step with the bot on one copy (12-12, docs/PARTNERS.md).

In lockstep the copy waits at its pad poll until the bot acks the frame, so the fight's memory holds still there. The
bot's Env publishes each frame (TickHost, as Env.p2: called after it has read the frame, before its own input and ack)
and waits for the partner; the partner's Env (TickFollower, Env(follow=...)) reads the same frame, sets its pad (player
2's block of the copy) and says done. So both inputs are in place when the copy moves on, as the stand-in's are.

Shared memory "mkx_tick_<slot>", little endian u32s:
  +0  the fight frame the bot published
  +4  the publish count the partner is done with (its input for the next frame is set)
  +8  the publish count (the bot bumps it every frame it publishes; a fight frame seen again, a new round going back,
      is still new)
  +12 the partner's process id while it follows (0: none)
"""
from __future__ import annotations

import mmap
import os
import struct
import time

SIZE = 16
SPIN = 0.0003      # seconds of busy waiting before sleeping (a sleep is about 0.5 ms here: a frame at 8x is 2 ms)
_U32 = struct.Struct("<I")
FRAME_AT, DONE_AT, SEQ_AT, PID_AT = 0, 4, 8, 12


def tick_name(slot: int) -> str:
    return f"mkx_tick_{slot}"


class _Block:
    def __init__(self, name: str):
        self._mm = mmap.mmap(-1, SIZE, tagname=name)

    def get(self, at: int) -> int:
        return _U32.unpack_from(self._mm, at)[0]

    def put(self, at: int, v: int) -> None:
        self._mm[at:at + 4] = _U32.pack(int(v) & 0xFFFFFFFF)


class TickHost(_Block):
    """The bot's side (Env.p2). frame(s): publish the frame, then wait for the partner at most WAIT seconds. A partner
    that has missed GONE frames running is left out (no waiting) until it is done with a frame again."""
    WAIT = 0.02
    GONE = 30

    def __init__(self, name: str):
        super().__init__(name)
        self.seq = self.get(SEQ_AT)
        self.frames = self.met = self.late = self.alone = 0
        self.waited = 0.0
        self._miss = 0

    def partner(self) -> int:
        return self.get(PID_AT)

    def frame(self, s) -> None:
        self.frames += 1
        prev, self.seq = self.seq, (self.seq + 1) & 0xFFFFFFFF
        if self._miss >= self.GONE and self.get(DONE_AT) == prev:
            self._miss = 0                       # it caught up: wait for it again
        self.put(FRAME_AT, s.frame)
        self.put(SEQ_AT, self.seq)
        if not self.partner() or self._miss >= self.GONE:
            self.alone += 1
            return
        t0 = time.perf_counter()
        while self.get(DONE_AT) != self.seq:
            t = time.perf_counter() - t0
            if not self.get(PID_AT):             # it has said it is gone (TickFollower.close)
                self.alone += 1
                return
            if t > self.WAIT:
                self.late += 1
                self._miss += 1
                self.waited += t
                return
            if t > SPIN:
                time.sleep(0.0001)
        self._miss = 0
        self.met += 1
        self.waited += time.perf_counter() - t0

    def stats(self) -> dict:
        return {"tick_frames": self.frames, "tick_met": self.met, "tick_late": self.late, "tick_alone": self.alone,
                "tick_wait_ms": round(1000 * self.waited / max(1, self.met + self.late), 3)}

    def dump(self, path) -> None:     # (Env.p2's interface: the stand-in writes its events here)
        pass

    def reset(self) -> None:
        pass


class TickFollower(_Block):
    """The partner's side (Env(follow=...)): done() after its input for the frame is set, wait() for the next one."""

    def __init__(self, name: str):
        super().__init__(name)
        self.seq = self.get(SEQ_AT)
        self.put(DONE_AT, self.seq)
        self.put(PID_AT, os.getpid())
        self.skipped = 0

    def done(self) -> None:
        self.put(DONE_AT, self.seq)

    def wait(self, timeout: float) -> int | None:
        """The fight frame of the next publish (None: none within timeout). Publishes it missed are counted."""
        t0 = time.perf_counter()
        while True:
            q = self.get(SEQ_AT)
            if q != self.seq:
                self.skipped += ((q - self.seq) & 0xFFFFFFFF) - 1
                self.seq = q
                return self.get(FRAME_AT)
            t = time.perf_counter() - t0
            if t > timeout:
                return None
            if t > SPIN:
                time.sleep(0.0001)

    def close(self) -> None:
        if self.get(PID_AT) == os.getpid():
            self.put(PID_AT, 0)

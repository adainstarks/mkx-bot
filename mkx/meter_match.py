"""Meter as in online play, for training copies only (12-06).

Online (12-04/05, 340 minutes against people) the enemy held 2+ bars ~41% of
the time and a full meter ~24% (the training CPU: 7% and 0.6%), and broke
31-35% of the bot's 15%+ combos. The Hard CPU breaks nearly every time it can
(88% of the big combos it could break, people 89%); it just rarely has the
meter (4% of the bot's big combos, online 40%). The bot itself had a full
meter 5-14% of the time online, 2% in training. So training never showed the
bot what breakers do to its long routes, and almost never let it play its own
X-ray enders (actions._TELE_END) or breakers.

MeterMatch sets both fighters' super meter to a level drawn from the online
histograms (data/online_meter.json: the bot's own, and the enemy's) every
`period` game seconds; in between the game runs it as usual (built by hits
and blocks, spent on EX moves, X-rays and breakers). It writes the game's
memory: offline copies only, never a game that is online.

A due write waits while a combo or an X-ray is on (either fighter in a hit
reaction, or the bot still losing life to a hit sequence): a meter that
appears mid-combo would start a breaker the fight never had. Routes cannot
see a write between their meter check and their X-ray press, because writes
only happen between decisions and a route plays inside one decision.

Each fighter has its own period (12-06 06:50, first worstmm blocks with 20 s
for both: the Very Hard CPU spends its meter at once, so between writes it
held 2+ bars 11% of the time (online 41%) and broke 12% of the bot's big
combos (online 31-35%)). The enemy's is short (train.py --meter-match-opp):
his meter at a decision is still exactly his meter through the route picked
there, so the bot can still learn when a long route will be broken. The
bot's is longer, so spending its own meter still costs it most of the
learner's ~4 s horizon.

12-15 20:0x: not the enemy's meter when the enemy is a partner (train.py
--partner on: a second train.py on P2, docs/PARTNERS.md): MeterMatch(opp=False)
writes the bot's own meter only. With the enemy's 3-s period a learning P2 got
every bar it spent back within seconds; the Bo' Rai Cho exploiter learned to
spend it at once (EX Tumble Kicks 3% -> 20% of its picks, about 12 EX moves a
game minute, the people far fewer) and its meter followed our draws, not the
game. The CPU's period stays (it spends its meter at once; the draws are what
make it hold breaker meter as people do).
"""
from __future__ import annotations

import ctypes
import json
import random
import struct
from pathlib import Path

from .state import GI_PLAYERS, INFO_METER

TABLE = Path(__file__).resolve().parents[1] / "data" / "online_meter.json"


def _win_writer(pid: int):
    """write(addr, bytes) into process `pid` (WriteProcessMemory)."""
    from ctypes import wintypes as wt
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wt.HANDLE
    k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    k32.WriteProcessMemory.argtypes = [wt.HANDLE, wt.LPVOID, wt.LPCVOID, ctypes.c_size_t,
                                       ctypes.POINTER(ctypes.c_size_t)]
    k32.WriteProcessMemory.restype = wt.BOOL
    h = k32.OpenProcess(0x0008 | 0x0020 | 0x0400, False, pid)   # VM_OPERATION | VM_WRITE | QUERY
    if not h:
        raise ctypes.WinError(ctypes.get_last_error())

    def write(addr: int, data: bytes) -> bool:
        n = ctypes.c_size_t()
        return bool(k32.WriteProcessMemory(h, ctypes.c_void_p(addr), data, len(data), ctypes.byref(n)))
    return write


class MeterMatch:
    """Every `period` game seconds, both fighters' meter set to a draw from
    the online table (only the bot's with opp=False). me = the bot's player index (0 = P1)."""

    def __init__(self, reader, me: int, period: float, write=None, table: Path | dict | None = None,
                 seed: int | None = None, opp_period: float | None = None, opp: bool = True):
        self.reader = reader
        self.me = int(me)
        self.sides = (0, 1) if opp else (self.me,)   # 12-15: opp=False = the bot's own meter only (partner fights)
        self.period = max(1, round(period * 60))                  # the bot's, in frames
        self.opp_period = max(1, round((opp_period or period) * 60))
        t = table if isinstance(table, dict) else json.loads(Path(table or TABLE).read_text())
        self.hist = {"bot": t["bot"], "opp": t["opp"]}
        self.write = write or _win_writer(reader.p.pid)
        self.rng = random.Random(seed)
        self.next_at: int | None = None        # the earliest of the two fighters' next writes
        self.due: dict[int, int] = {}
        self.sets = 0
        self.fails = 0
        self.deferred = 0          # due decisions that waited out a combo
        self.written: dict[int, float] = {}   # the last step's writes that went in: player index -> meter

    HIT_CLASSES = (0x46, 0x42)     # hit reactions (0x42 also holds both fighters during an X-ray, 0x14201)

    @staticmethod
    def busy(state, combo_taken: float = 0.0) -> bool:
        """A combo or an X-ray is going on (either fighter in a hit reaction,
        or the bot in a hit sequence): no meter change now."""
        if combo_taken > 0:
            return True
        return any(((int(f.action) >> 8) & 0xFF) in MeterMatch.HIT_CLASSES for f in (state.p1, state.p2))

    def draw(self, who: str) -> float:
        """A meter level from the table: 20 bins of 0.05 below full, then full."""
        h = self.hist[who]
        k = self.rng.choices(range(len(h)), weights=h)[0]
        if k == len(h) - 1:
            return 1.0
        return min(0.9999, (k + self.rng.random()) * 0.05)

    def period_of(self, idx: int) -> int:
        return self.period if idx == self.me else self.opp_period

    def step(self, frame: int, busy: bool = False) -> bool:
        """Call once a decision with the game frame (and busy = MeterMatch.busy(...)):
        True when it set a meter. A due write waits for a decision that is not busy.
        `written` then holds what went in; the caller hands it to Env.patch_meter, as
        the next pick is made from the row read before the write (12-06: 68 EX spears
        picked on a bar the write had just taken away came out plain)."""
        if not self.due:
            for idx in self.sides:             # copies (and the two fighters) out of step
                self.due[idx] = frame + self.rng.randrange(self.period_of(idx))
            self.next_at = min(self.due.values())
            return False
        todo = [idx for idx in self.sides if frame >= self.due[idx]]
        if not todo:
            return False
        if busy:
            self.deferred += 1
            return False
        gi = self.reader.game_info()
        ok = bool(gi)
        self.written = {}
        for idx in todo:
            self.due[idx] = frame + self.period_of(idx)
            info = self.reader.p.ptr(gi + GI_PLAYERS + 8 * idx) if gi else 0
            if not info:
                ok = False
                continue
            v = self.draw("bot" if idx == self.me else "opp")
            raw = struct.pack("<f", v)
            if self.write(info + INFO_METER, raw):
                self.written[idx] = struct.unpack("<f", raw)[0]    # as the game holds it (float32)
            else:
                ok = False
        self.next_at = min(self.due.values())
        self.sets += ok
        self.fails += not ok
        return ok

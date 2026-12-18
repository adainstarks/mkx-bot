"""Which side of the fight is ours, read from the game's input records (12-04).

Online both fighters sit on network slots (player 1 on slot 8, player 2 on
slot 9), and in a king of the hill lobby our side changes from fight to
fight, so --player cannot say it (12-04: the person was player 2 and the bot
only looked at player 1). The fighters' characters cannot say it either in
a mirror match.

The game keeps one input record per slot, 0x2E8 bytes apart, with the
button word at record + 0x1C. This is the array docs/MEMORY_MAP.md
describes: its "device i" is slot i + 4, and its "records 4 and 5" are
slots 8 and 9. PlayerInfo + 0x50 points at a player's record, whose first
u32 is the slot. Our controller is a local slot: 4 is the DualSense through
DirectInput and 5 is XInput (tools/takeover.py feeds the bot's presses into
both), or whatever FGGameInfo + 0xC0 names.

Whatever our controller presses, our side's record shows within a
millisecond or two (measured 12-04), and the other side's record carries the other player. So every
change of our controller's buttons is an event, and a side scores when its
record changes to the same buttons within WINDOW. A side that already held
those buttons cannot score, so a player who holds block all the time is
not taken for us. Our side scores on most events (86-88% in the first live
fight, 12-04), the other side only by chance (7-8%).

This only reads memory: nothing is injected and the game is never paused.
"""
from __future__ import annotations

import threading
import time

from .mem import Process, ReadError
from .pad import Btn
from .state import GFG_GAME_INFO, GI_PLAYERS

WORD0 = 0x1433A376C        # button word of slot 0 (MKXHook-style address); slot s at + s * RECORD
RECORD = 0x2E8
INFO_PAD = 0x50            # PlayerInfo + 0x50: the player's pad record (u32 slot first)
GI_PRIMARY = 0xC0          # FGGameInfo + 0xC0: the primary pad's record
BUTTONS = 0x10 | 0x20 | 0x40 | 0x80 | 0x1000 | 0x2000 | 0x4000 | 0x8000
LOCAL_SLOTS = (4, 5)
NETWORK_SLOTS = 8          # online players sit on slots 8 and up
WINDOW = 0.1               # s; measured 12-04: our side's record changes in the same 1-2 ms
                           # as our controller's record (no lag), so a tight window cuts chance
                           # matches by the other side (21-28% with 0.25 s)
MIN_EVENTS = 6
SURE = 0.6                 # first live fight (12-04, the person on player 2): ours copied 86-88% of
APART = 0.35               # his presses, the other side 7-8%; demand a clear gap, not 85%
SETTLED = 20               # events: past this the answer cannot change


class SideFinder:
    """Watches the records on its own thread with its own handle."""

    def __init__(self, pid: int, poll: float = 0.002):
        self.p = Process.attach(pid=pid)
        self.poll = poll
        self.words = self.p.rebase(WORD0)
        self.gi_addr = self.p.rebase(GFG_GAME_INFO)
        self.slots: tuple = (None, None)
        self.slots_changed = False         # the game rebound the players (fight unloading)
        self.primary = None
        self.events = 0
        self.eligible = [0, 0]
        self.hits = [0, 0]
        self.error: str | None = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="side-finder", daemon=True)
        self._t.start()

    # -- reading ------------------------------------------------------------
    def _read_slots(self) -> None:
        gi = self.p.ptr(self.gi_addr)
        out = []
        for i in range(2):
            info = self.p.ptr(gi + GI_PLAYERS + 8 * i)
            rec = self.p.ptr(info + INFO_PAD) if info else 0
            out.append(self.p.u32(rec) if rec else None)
        prim = self.p.ptr(gi + GI_PRIMARY)
        self.primary = self.p.u32(prim) if prim else None
        # Keep the first complete pair: when a fight unloads the game puts
        # player 1 back on our controller's menu slot (12-04: slots went from
        # (8, 9) to (4, None)), which would read as "player 1 is ours".
        if self.slots[0] is None or self.slots[1] is None:
            self.slots = tuple(out)
        elif tuple(out) != self.slots:
            self.slots_changed = True

    def _word(self, slot: int) -> int:
        return self.p.u32(self.words + slot * RECORD) & BUTTONS

    def _run(self) -> None:
        local_prev: dict[int, int] = {}
        side_prev = [None, None]
        pending: list[list] = []          # [deadline, buttons, eligible[2], hit[2]]
        slots_at = 0.0
        while not self._stop.is_set():
            try:
                now = time.perf_counter()
                if now - slots_at > 0.5:
                    self._read_slots()
                    slots_at = now
                s = self.slots
                if s[0] is None or s[1] is None or s[0] == s[1] or self.slots_changed:
                    time.sleep(0.05)
                    continue
                sw = [self._word(s[0]), self._word(s[1])]
                local = set(LOCAL_SLOTS)
                if self.primary is not None and self.primary < NETWORK_SLOTS:
                    local.add(self.primary)
                local -= set(s)               # a player's own slot is not evidence
                for ls in sorted(local):
                    w = self._word(ls)
                    old = local_prev.get(ls)
                    local_prev[ls] = w
                    if old is None or w == old or side_prev[0] is None:
                        continue
                    pending.append([now + WINDOW, w, [side_prev[0] != w, side_prev[1] != w],
                                    [False, False]])
                keep = []
                for e in pending:
                    for i in (0, 1):
                        if e[2][i] and sw[i] == e[1]:
                            e[3][i] = True
                    if now < e[0]:
                        keep.append(e)
                        continue
                    self.events += 1
                    for i in (0, 1):
                        if e[2][i]:
                            self.eligible[i] += 1
                            self.hits[i] += e[3][i]
                pending = keep
                side_prev = sw
            except ReadError:
                time.sleep(0.05)              # loading or the game closing
                continue
            except Exception as ex:           # keep the bot alive whatever happens here
                self.error = repr(ex)
                return
            time.sleep(self.poll)

    # -- answers ------------------------------------------------------------
    def bound_side(self) -> int | None:
        """Offline a local controller is bound to its player directly (both
        players bound, exactly one of them on a local slot)."""
        if self.slots[0] is None or self.slots[1] is None:
            return None
        local = set(LOCAL_SLOTS) | ({self.primary} if self.primary is not None else set())
        mine = [i for i in (0, 1) if self.slots[i] in local]
        return mine[0] if len(mine) == 1 else None

    def side(self) -> int | None:
        """0 (player 1) or 1 (player 2) once the evidence is clear, else None."""
        b = self.bound_side()
        if b is not None:
            return b
        rate = [self.hits[i] / self.eligible[i] if self.eligible[i] else 0.0 for i in (0, 1)]
        for i in (0, 1):
            if self.eligible[i] >= MIN_EVENTS and rate[i] >= SURE and rate[i] - rate[1 - i] >= APART:
                return i
        return None

    def spectating(self) -> bool:
        """Our controller's presses show on neither side: someone else's fight
        (king of the hill lobbies show the other players' fights too)."""
        if self.bound_side() is not None or self.events < 10 or max(self.eligible) < 6:
            return False
        return all(self.eligible[i] == 0 or self.hits[i] < 0.3 * self.eligible[i] for i in (0, 1))

    def settled(self) -> bool:
        s = self.side()
        return s is not None and (self.bound_side() is not None or self.eligible[s] >= SETTLED)

    def wait(self, seconds: float) -> int | None:
        end = time.time() + seconds
        while time.time() < end:
            s = self.side()
            if s is not None:
                return s
            time.sleep(0.02)
        return self.side()

    def summary(self) -> str:
        return (f"slots {self.slots}, primary {self.primary}, {self.events} presses: "
                f"player 1 copied {self.hits[0]}/{self.eligible[0]}, "
                f"player 2 copied {self.hits[1]}/{self.eligible[1]}"
                + (f", error {self.error}" if self.error else ""))

    def halt(self) -> None:
        """Stop reading (the counters stay); safe to call from the bot's loop."""
        self._stop.set()

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=1.0)
        self.p.close()


# -- the intro probe (12-09) --------------------------------------------------
# Online the bot starts a fight on a guess when nothing has told it its side
# ("the only Hellfire fighter", "--player 1 (mirror)"). On 12-09 two guesses were
# wrong: once the person was on Sub-Zero against a Hellfire Scorpion and the
# bot's walk forward drove his Sub-Zero for ~0.3 s after FIGHT, until his own
# presses settled it; at 03:13 (a mirror) the bot's own b+3,2,f+2 settled it
# before FIGHT, with no move on either fighter (the game ignores attacks then,
# the records still copy them). Directions and the triggers are not in BUTTONS
# (block is RT), so walking, crouching and blocking never count: that is also
# why the 12-04 confirm, which tapped block, never saw its own taps. So while
# the round intro runs, tap one face button and let the records answer.
PROBE_BUTTON = Btn.FP
PROBE_TAPS = 6            # 12 events; MIN_EVENTS (6) is reached after three taps
PROBE_HOLD = 4            # frames down, then as many up
PROBE_LAST_FRAME = 200    # online round starts 12-03..12-09: in the 163 that show the intro
                          # state nobody moved before frame 228; 6 others had a block start at
                          # frame 87-154, so the probe also stops at any move (INTRO_ACTIONS)
INTRO_ACTIONS = (0x0, 0x14201)   # neutral, and the round-intro state (from frame ~2)


def _wait_frames(read, target: int, now, sleep, poll: float, stall: float = 0.5) -> bool:
    """Wait until the fight frame reaches target; False if the fight is gone or
    its frames stop for `stall` seconds."""
    last, seen = None, now()
    while True:
        s = read()
        if s is None:
            return False
        if s.frame >= target:
            return True
        if s.frame != last:
            last, seen = s.frame, now()
        elif now() - seen > stall:
            return False
        sleep(poll)


def intro_quiet(s, last_frame: int = PROBE_LAST_FRAME) -> str:
    """Why a press now might not be ignored by the game ('' = safe to tap)."""
    if s is None:
        return "no fight"
    if s.frame >= last_frame:
        return f"too late in the intro (frame {s.frame})"
    for f in (s.p1, s.p2):
        if f.action not in INTRO_ACTIONS or f.life < 0.999:
            return f"the round is live ({f.action:#x}, life {f.life:.2f})"
    return ""


def probe_side(finder, pad, read, human, *, taps: int = PROBE_TAPS, hold: int = PROBE_HOLD,
               last_frame: int = PROBE_LAST_FRAME, button=PROBE_BUTTON, settle: float = 0.25,
               poll: float = 0.002, now=time.perf_counter, sleep=time.sleep) -> tuple[int | None, str]:
    """Tap `button` while the round has not started, until the input records
    say which side our pad drives. Returns (side or None, why it stopped).
    Presses only while intro_quiet() says the game ignores them; None when
    nothing could be told (the person has the pad, the round went live, the
    intro ran out, or no record copied the taps)."""
    why = f"{taps} taps, no answer"
    try:
        for _ in range(taps):
            if finder.side() is not None:
                why = "answered"
                break
            if finder.spectating():
                why = "not our fight"
                break
            if human():
                why = "the person has the pad"
                break
            s = read()
            why_not = intro_quiet(s, last_frame)
            if why_not:
                why = why_not
                break
            pad.set(buttons=button)
            if not _wait_frames(read, s.frame + hold, now, sleep, poll):
                why = "no fight"
                break
            pad.release()
            if not _wait_frames(read, s.frame + 2 * hold, now, sleep, poll):
                why = "no fight"
                break
    finally:
        pad.release()
    end = now() + settle              # the finder judges an event WINDOW after it
    while finder.side() is None and not finder.spectating() and now() < end:
        sleep(0.01)
    side = finder.side()
    if side is not None:
        return side, ("answered" if why.endswith("no answer") else why)
    if finder.spectating():
        return None, "not our fight"
    return None, why

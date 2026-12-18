"""Checks for the online fixes (12-04, train.py --online-fix) with fake game
states: no game needed.

  python tools/test_online_fix.py

1. tick clock: one step per frame the fight advances, at most one per game
   tick; a rollback's rewind and re-simulation inside one tick is no extra
   step; a new round's counter reset is a step; the old frame clock (off)
   still steps on every change.
2. net_delay: every reflex's timing gets the delay; off = unchanged.
3. links: a route's `r` lets go link_lead frames before the bot can act (from
   its own attack record, or frames to landing in the air), not on a stale
   record, and never with link_lead 0.
4. stuff gate: the delay shrinks what may start while his attack is coming.
5. reach slack: 0 turns away moves that only reached with the slack.
6. DelayedPad (--sim-delay): inputs reach the pad N frames late.
7. train.py flags: --online-fix turns on all four, each can be overridden.
"""
import os as _os, sys as _sys
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from dataclasses import dataclass

import numpy as np

from mkx.actions import Macro, route
from mkx.bots import PolicyBot
from mkx.env import Env, NoFight
from mkx.pad import Btn, DelayedPad, Dir
from mkx.state import Fighter, GameState

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(action=0x0000, z=0.0, y=0.0, move_hash=0, name="char_scorpion_a", phase=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class ScriptReader:
    """Plays back polls of (game ticks, fight frame); read() is the state at
    the last poll, its fighters from `who(frame)` -> (p1, p2)."""

    def __init__(self, polls, who=None):
        self.polls, self.i, self.p = list(polls), 0, None
        self.who = who or (lambda f: (fighter(), fighter(y=100.0)))

    def clock(self):
        if self.i >= len(self.polls):
            raise RuntimeError("end of script")
        t, f = self.polls[self.i]
        self.i += 1
        return t, f

    def frame(self):
        return self.clock()[1]

    def ticks(self):
        return self.polls[max(self.i - 1, 0)][0]

    def read(self):
        t, f = self.polls[max(self.i - 1, 0)]
        p1, p2 = self.who(f)
        return GameState(frame=f, ticks=t, timer=99, p1=p1, p2=p2)


class RecPad:
    kind = "test"

    def __init__(self, env_ref=None):
        self.sets, self.env_ref = [], env_ref

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        e = self.env_ref[0] if self.env_ref else None
        self.sets.append((e._state.frame if e is not None and e._state is not None else None,
                          int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass

    def close(self):
        pass


def steps_of(env, n_max=50):
    frames = []
    try:
        for _ in range(n_max):
            frames.append(env.next_frame().frame)
    except NoFight:
        pass
    return frames


# 1. tick clock ---------------------------------------------------------------
POLLS = [
    (100, 500),                 # sync
    (100, 500), (101, 500),     # tick moved, fight not yet
    (101, 501),                 # step
    (101, 501), (102, 502),     # step
    (102, 499), (102, 500), (102, 501), (102, 502), (102, 503),   # rollback inside tick 102
    (103, 503),                 # step (the re-simulated frame, once)
    (104, 503),                 # a tick where the fight did not move: no step
    (105, 504),                 # step
    (106, 506),                 # step, one frame skipped
    (107, 10),                  # new round: counter restarted -> step
    (108, 11),                  # step
]
env = Env(ScriptReader(POLLS), RecPad(), tick_clock=True)
env.sync()
got = steps_of(env)
check("tick clock: one step per advance, at most one per tick",
      got == [501, 502, 503, 504, 506, 10, 11], got)
check("tick clock: rollback rewind counted once", env.rewinds == 1, env.rewinds)
check("tick clock: skipped frame counted as missed", env.missed == 1, env.missed)

env = Env(ScriptReader(POLLS), RecPad(), tick_clock=False)
env.sync()
got = steps_of(env)
check("frame clock (off): unchanged, a step on every change",
      got == [501, 502, 499, 500, 501, 502, 503, 504, 506, 10, 11], got)

# 2. net_delay -----------------------------------------------------------------
names = ("WHIFF_LAG", "PUNISH_LAG", "AA_LEAD", "INT_LAG", "DODGE_FROM", "DODGE_BUSY")
base = {n: getattr(Env, n) for n in names}
e0 = Env(ScriptReader(POLLS), RecPad())
e3 = Env(ScriptReader(POLLS), RecPad(), net_delay=3)
check("net_delay 0: reflex timing unchanged", all(getattr(e0, n) == base[n] for n in names),
      {n: getattr(e0, n) for n in names})
check("net_delay 3: +3 on every reflex timing", all(getattr(e3, n) == base[n] + 3 for n in names),
      {n: getattr(e3, n) for n in names})
check("net_delay 3: class values untouched (training copies)",
      all(getattr(Env, n) == base[n] for n in names))
check("link_lead defaults to net_delay - 1", e3.link_lead == 2 and e0.link_lead == 0,
      (e3.link_lead, e0.link_lead))


# 3. links -----------------------------------------------------------------------
@dataclass
class Rec:
    left: int | None
    started: int


class FakeSensory:
    """The bot's own attack record: free at frame `free_at`; started at `started`."""

    def __init__(self, free_at, started, land_at=None, record_left_extra=0):
        self.free_at, self.started, self.land_at = free_at, started, land_at
        self.extra = record_left_extra
        self.calls = 0

    def recovery(self, idx, now):
        self.calls += 1
        return Rec(left=max(0, self.free_at + self.extra - now), started=self.started)

    def land_in(self, idx):
        return None if self.land_at is None else float(max(0, self.land_at - self._now))


def link_run(link_lead, started=1000, airborne=False, land_at=None, record_free_at=1020):
    """Bot (P1) does '1 r 2': in an attack (move hash 0xABC) until frame 1020,
    free from 1020 (and landed by then if airborne). Returns the state frame
    when 2 was first set on the pad, and the env."""
    free_at = 1020

    def who(f):
        if f < free_at:
            me = fighter(action=0x5203, phase=3, move_hash=0xABC, z=40.0 if airborne else 0.0)
        else:
            me = fighter(action=0x0000)
        return me, fighter(y=100.0)

    polls = [(5000 + k, 1000 + k) for k in range(0, 80)]
    ref = [None]
    pad = RecPad(ref)
    env = Env(ScriptReader(polls, who), pad, link_lead=link_lead)
    ref[0] = env
    sens = FakeSensory(record_free_at, started, land_at)
    real_land = sens.land_in
    sens.land_in = lambda idx: (sens.__setattr__("_now", env._state.frame), real_land(idx))[1]
    env._sensory = sens
    env.sync()
    m = route("test_link", "1 r 2")
    try:
        env.run(m)
    except NoFight:
        pass
    first2 = next((f for f, d, b in pad.sets if b & int(Btn.BP)), None)
    return first2, env


f0, env0 = link_run(0)
check("links, link_lead 0: next input set once free (unchanged)", f0 == 1020, f0)
check("links, link_lead 0: no record reads", env0._sensory.calls == 0, env0._sensory.calls)
f3, env3 = link_run(3)
check("links, link_lead 3: next input set 3 frames before free", f3 == 1017, f3)
check("links: early release counted", env3.early_links == 1, env3.early_links)
fs, _ = link_run(3, started=900)
check("links: a stale record (older than the move) is not used", fs == 1020, fs)
fa, _ = link_run(3, airborne=True, land_at=1020, record_free_at=1010)
check("links in the air: by frames to landing", fa == 1017, fa)
fb, _ = link_run(3, airborne=True, land_at=1012, record_free_at=1020)
check("links in the air: by the attack record when that is later", fb == 1017, fb)
fn, _ = link_run(3, airborne=True, land_at=None)
check("links in the air: no landing info -> wait for free", fn == 1020, fn)


# 4. stuff gate --------------------------------------------------------------------
class GateEnv:
    def __init__(self, net_delay, incoming):
        e = Env(ScriptReader(POLLS), RecPad(), net_delay=net_delay)
        self.INT_LAG, self.DODGE_FROM, self.net_delay = e.INT_LAG, e.DODGE_FROM, e.net_delay
        self._inc = incoming

    def seen(self):
        return fighter(), fighter(action=0x5201, phase=1, y=100.0)

    def _incoming(self):
        return self._inc


mac = [Macro("a", ()), Macro("b", ()), Macro("block", ())]
first = {"a": 8, "b": 12}


def gate(net_delay, incoming):
    bot = PolicyBot(mac, policy=None, first_hit=first)
    ok = bot.stuff_mask(GateEnv(net_delay, incoming))
    return None if ok is None else [bool(x) for x in ok]


check("stuff gate, his move unknown, no delay: <=10 frames allowed",
      gate(0, None) == [True, False, True], gate(0, None))
check("stuff gate, his move unknown, delay 3: <=7 frames allowed",
      gate(3, None) == [False, False, True], gate(3, None))
inc = (11, 100.0, 200.0, None)
check("stuff gate, his hit 11 away, no delay: limit 10", gate(0, inc) == [True, False, True],
      gate(0, inc))
check("stuff gate, his hit 11 away, delay 3: limit 7", gate(3, inc) == [False, False, True],
      gate(3, inc))


# 5. reach slack ----------------------------------------------------------------------
class ReachEnv:
    def seen(self):
        return fighter(y=0.0), fighter(y=120.0)

    def _incoming(self):
        return None


mac2 = [Macro("short", ()), Macro("long", ())]
bot = PolicyBot(mac2, policy=None, reach=[100.0, 200.0])
a40 = [bool(x) for x in bot.allowed(ReachEnv())]
bot.REACH_SLACK = 0.0
a0 = [bool(x) for x in bot.allowed(ReachEnv())]
check("reach slack 40: a 100-reach move allowed at 120", a40 == [True, True], a40)
check("reach slack 0: turned away at 120", a0 == [False, True], a0)
check("reach slack: class value untouched", PolicyBot.REACH_SLACK == 40.0)

# 6. DelayedPad ----------------------------------------------------------------------------
inner = RecPad()
dp = DelayedPad(inner, 3)
for k in range(1, 7):
    dp.set(Dir.NONE, Btn(k))
check("DelayedPad: inputs arrive 3 sets late", [b for _, _, b in inner.sets] == [1, 2, 3],
      [b for _, _, b in inner.sets])
dp.release()
# 12-05 (cause L): release() makes the newest queued input neutral instead of
# queueing one more (an extra queued input pushed the next one out in the same frame)
check("DelayedPad: release() makes the newest queued input neutral, nothing extra sent",
      [b for _, _, b in inner.sets] == [1, 2, 3] and [int(b) for _, b in dp._q] == [4, 5, 0],
      ([b for _, _, b in inner.sets], [int(b) for _, b in dp._q]))
dp0 = DelayedPad(RecPad(), 0)
dp0.set(Dir.NONE, Btn.FP)
check("DelayedPad 0: straight through", [b for _, _, b in dp0.pad.sets] == [int(Btn.FP)])

# 7. train.py flags --------------------------------------------------------------------------
import train  # noqa: E402

a = train.parse_args([])
check("flags: nothing new by default",
      (a.tick_clock, a.stuff_gate, a.net_delay, a.reach_slack, a.link_lead, a.sim_delay)
      == (False, False, 0, None, None, 0))
a = train.parse_args(["--online-fix"])
check("flags: --online-fix = tick clock, delay 3, stuff gate, reach slack 0",
      (a.tick_clock, a.stuff_gate, a.net_delay, a.reach_slack) == (True, True, 3, 0.0),
      (a.tick_clock, a.stuff_gate, a.net_delay, a.reach_slack))
a = train.parse_args(["--online-fix", "--net-delay", "2", "--reach-slack", "10", "--link-lead", "4"])
check("flags: each can be overridden",
      (a.net_delay, a.reach_slack, a.link_lead) == (2, 10.0, 4), (a.net_delay, a.reach_slack, a.link_lead))

check("flags: the wake-up guard on by default (12-06: a command that left --wake-guard out had it off "
      "for 5 h of training), --no-wake-guard turns it off",
      (train.parse_args([]).wake_guard, train.parse_args(["--wake-guard"]).wake_guard,
       train.parse_args(["--no-wake-guard"]).wake_guard) == (True, True, False))

print()
print("all passed" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

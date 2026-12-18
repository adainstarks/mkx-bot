"""Checks for the predictive punish (12-07, mkx/env.py Env._punish_ahead, train.py
--predict-punish) with fake game states: no game needed.

    "C:\\Program Files\\Python312\\python.exe" tools/test_predict_punish.py

The bot blocks a Sonya move with a table row (blockstun on frames 505-526, first free
frame 527); the game AI's record (faked) says the same: his move started on 500, the bot's
breakout on block 27 ticks later. Online (net delay 3) the plain punish needs start-up + 4
+ 2 <= the window, so nothing punishes a -9; ahead of the free frame the press is set to
apply on 528 (free + 1): block let go on 522 and 523, the press set on 524 (a press set
after reading frame x applies on x + 1 + net_delay). Also: off by default; a -13 gets a
stronger punisher than the plain punish's; the record's window must agree with the
table's; no record / his move hit / too far = nothing ahead (logged once per block); he
starts something else in the pre frames = called off and block held again; a stun wait
that starts late fires late only if the punisher still fits; train.py's flag.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from types import SimpleNamespace  # noqa: E402

from mkx import movedata  # noqa: E402
from mkx.actions import action_set, first_hit_reach, punish_options  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.sensory import RESULT_BLOCKED, RESULT_HIT, AttackProps, Recovery  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


SC, SO = "char_scorpion_a", "char_sonya_a"


def table_move(adv):
    return next(h for h, e in sorted(movedata._hashes(SO).items())
                if e.get("block_adv") == adv and not e.get("link"))


M9, M13, M7 = table_move(-9), table_move(-13), table_move(-7)
OTHER = table_move(-10)
macros = {m.name: m for m in action_set(SC, "Hellfire")}
PUNISHERS = punish_options(SC, "Hellfire", list(macros.values()))
F = 527                                       # the bot's first free frame


def fighter(action=0x0000, y=0.0, move_hash=0, name=SC, phase=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    """The bot blocks on frames `stun` (0x4A00); he is in `move` (phase 3) on `busy`,
    then in `then` (a new move, phase 1) on `then_at` on, `gap` away."""

    def __init__(self, move=M9, gap=100.0, stun=range(505, F), busy=range(500, 560), then=None,
                 then_at=None, n=300, slide=0.0):
        self.move, self.gap, self.stun, self.busy = move, gap, set(stun), set(busy)
        self.slide, self.stun0, self.stun1 = slide, min(stun), max(stun)   # the bot slides back in blockstun
        self.then, self.then_at = then, then_at
        self.f, self.end = 499, 500 + n

    def who(self, f):
        me = fighter(action=0x4A00 if f in self.stun else 0x0A01,
                     y=-self.slide * (min(max(f, self.stun0), self.stun1 + 1) - self.stun0))
        if self.then is not None and f >= self.then_at:
            opp = fighter(action=0x5200, y=self.gap, move_hash=self.then, name=SO, phase=1)
        elif f in self.busy:
            opp = fighter(action=0x5200, y=self.gap, move_hash=self.move, name=SO, phase=3)
        else:
            opp = fighter(y=self.gap, name=SO)
        return me, opp

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me, opp = self.who(self.f)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=opp)


class RecPad:
    """Every pad set with the frame just read when it was set."""
    kind = "test"

    def __init__(self, script):
        self.script, self.sets = script, []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((self.script.f, int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


class FakeSensory:
    """His move started on `started`, first active (start) on its tick 0, touched the bot
    `contact` ticks after it started; the bot's blockstun `vblock` ticks from the contact
    (12-07: the record's victim breakouts count from the contact tick, the reached-by tick);
    his own breakout `window` ticks after the bot's with contact on the first active tick;
    `reached` = the bot's reached-by record."""

    def __init__(self, window=9, started=500, vblock=F - 500, reached=RESULT_BLOCKED, none=False,
                 contact=0):
        self.window, self.started, self.vblock, self.reached, self.none = window, started, vblock, reached, none
        self.contact = contact
        self.calls = 0

    def recovery(self, idx, now):
        self.calls += 1
        if idx != 1 or self.none:
            return None
        # the game AI's own record type (12-07: a SimpleNamespace with made-up field names let
        # env.py read pr.vblock, which the real AttackProps does not have; train.py crashed on
        # its first blocked move)
        props = AttackProps(key=1, start=0, end=0, miss=0, hit=0, block=self.vblock + self.window,
                            victim_hit=0, victim_block=self.vblock, damage=0.0, block_damage=0.0,
                            block_req=0, reach=0.0)
        return Recovery(move=1, started=self.started, props=props, reached=self.reached,
                        since=now - self.started, left=None, reached_tick=self.started + self.contact)


def run_block(script=None, sensory=None, predict=True, net_delay=3, macro="block", start=503,
              first_reach=None, **kw):
    script = script or Script()
    env = Env(script, RecPad(script), net_delay=net_delay, **kw)
    if first_reach is not None:
        env.first_reach = first_reach
    env.sync()
    while env.state.frame < start:
        env.next_frame()
    env._sensory = sensory or FakeSensory()
    env.punishers = PUNISHERS
    env.whiff_punishers = []
    env.predict_punish = predict
    env.pad.sets.clear()
    env.run(macros[macro])
    return env


def press_frame(env, name):
    """The frame after which the punisher's first press was set, and its (dir, buttons)."""
    st = macros[name].steps[0]
    d, b = int(st.direction(env.facing_right())), int(st.buttons)
    return next(((f, dd, bb) for f, dd, bb in env.pad.sets if bb == b and dd == d), None)


check("table moves found: -9, -13, -7, -10", None not in (M9, M13, M7, OTHER))
check("Env default: predictive punish off", Env.predict_punish is False)

# plain punish online: nothing fits a -9 (start-up + 4 + 2 <= 9 needs start-up 3)
env = run_block(predict=False)
check("off, net delay 3, blocked -9: no punish", env.punishes == 0 and env.ahead_punishes == 0,
      (env.punishes, env.last_punish))

# ahead: d2 (8 + 1 <= 9), the strongest that fits and reaches 100
env = run_block()
check("on, blocked -9 at 100: d2 ahead (8 + 1 <= 9)",
      env.ahead_punishes == 1 and env.punishes == 1 and env.last_punish == "d2",
      (env.ahead_punishes, env.punishes, env.last_punish, env.ahead_log))
d = int(macros["d2"].steps[0].direction(env.facing_right()))
win = [s for s in env.pad.sets if 520 <= s[0] <= 524]
check("block held to 521, let go on 522 and 523 (down alone), d2's press set on 524 (applies on "
      "524 + 1 + 3 = 528 = free + 1)",
      win[:2] == [(520, d, int(Btn.BLOCK)), (521, d, int(Btn.BLOCK))]
      and win[2:4] == [(522, d, 0), (523, d, 0)] and press_frame(env, "d2")[0] == 524, win)
check("logged once: (move, d2, 5 frames to free, record's window 9, table's 9)",
      env.ahead_log == [(M9, "d2", 5, 9, 9)] and env.ahead_seen == 1, env.ahead_log)

# a -13: plain punish online gets 3 (7 + 4 + 2 <= 13); ahead gets b+3,2,f+2 (11 + 1)
env0 = run_block(script=Script(move=M13), sensory=FakeSensory(window=13), predict=False)
env1 = run_block(script=Script(move=M13), sensory=FakeSensory(window=13))
check("blocked -13: plain punish '3', ahead 'b+3,2,f+2' (and no second punish after it)",
      (env0.last_punish, env0.ahead_punishes, env1.last_punish, env1.ahead_punishes)
      == ("3", 0, "b+3,2,f+2", 1), (env0.last_punish, env1.last_punish, env1.ahead_log))
p1 = press_frame(env1, "b+3,2,f+2")
check("... its press set on 524 too (pre 2, applies on 528)", p1 is not None and p1[0] == 524, (p1, env1.ahead_log))

# a -7: d1 (6 + 1 <= 7)
env = run_block(script=Script(move=M7), sensory=FakeSensory(window=7))
check("blocked -7: d1 ahead (6 + 1 <= 7)", (env.last_punish, env.ahead_punishes) == ("d1", 1), env.ahead_log)

# the record must agree with the table
env = run_block(sensory=FakeSensory(window=11))
check("record's window 11 vs table's 9: nothing ahead, logged once",
      env.ahead_punishes == 0 and env.ahead_log == [(M9, "record differs", 22, 11, 9)], env.ahead_log)
env = run_block(sensory=FakeSensory(window=10))
check("record's window 10 vs table's 9 (within a frame): ahead as usual", env.ahead_punishes == 1, env.ahead_log)
# reach: its FIRST hit has to reach (Env.first_reach, train.py sets it): a -13 blocked 200 away
# goes to b+3,2,f+2 (b+3 reaches 230); 240 away nothing does, though the string's own reach is 450
FR = first_hit_reach(SC, "Hellfire", list(macros))     # what train.py gives Env.first_reach
env = run_block(script=Script(move=M13, gap=200.0), sensory=FakeSensory(window=13), first_reach=FR)
check("-13 at 200, first hits' reach: b+3,2,f+2 ahead", env.ahead_punishes == 1 and env.last_punish == "b+3,2,f+2",
      env.ahead_log)
env = run_block(script=Script(move=M13, gap=240.0), sensory=FakeSensory(window=13), first_reach=FR)
check("-13 at 240: no first hit reaches, nothing ahead", env.ahead_punishes == 0 and env.ahead_log[-1][1] == "nothing fits",
      env.ahead_log)
# the bot slides back 4 a frame in its blockstun (505-526): 168 away at the look 5 frames before
# free (in d2's 180 by the gap then), 168 + 4 x 5 = 188 at the free frame: d2 is out, b4 (8 f,
# reach 230) goes instead
env = run_block(script=Script(gap=100.0, slide=4.0), sensory=FakeSensory(), first_reach=FR)
check("sliding back 4 a frame: d2 (180) out at the free-frame gap 188, b4 (230) ahead instead",
      env.ahead_punishes == 1 and env.last_punish == "b4", env.ahead_log)
env = run_block(script=Script(gap=100.0, slide=8.0), sensory=FakeSensory(), first_reach=FR)
check("sliding back 8 a frame (276 away at the free frame): nothing reaches, nothing ahead",
      env.ahead_punishes == 0, env.ahead_log)
env = run_block(script=Script(gap=100.0, slide=0.5), sensory=FakeSensory(), first_reach=FR)
check("sliding 0.5 a frame: still in reach, d2 ahead", env.ahead_punishes == 1 and env.last_punish == "d2", env.ahead_log)

# it touched a frame late (contact 1 tick after the first active one): the bot is free on the
# same frame (blockstun from the contact), his window is a frame shorter, so d2 (8 + 1 > 8) is
# out and 3 (7 + 1 <= 8) goes; three late (window 6): nothing fits (d1 6 + 1 > 6)
env = run_block(sensory=FakeSensory(vblock=F - 500 - 1, contact=1))
check("touched 1 tick late: window 8, 3 ahead instead of d2",
      env.ahead_punishes == 1 and env.last_punish == "3" and env.ahead_log[-1][3:] == (9, 8), env.ahead_log)
env = run_block(sensory=FakeSensory(vblock=F - 500 - 3, contact=3))
check("touched 3 ticks late: window 6, nothing fits",
      env.ahead_punishes == 0 and env.ahead_log[-1][1] == "nothing fits" and env.ahead_log[-1][3:] == (9, 6),
      env.ahead_log)
# the old reading (blockstun from his move's start) would put the bot's free frame 'contact'
# ticks early: the record's tick-form window disagreed with the table on every move in 12-07 training
env = run_block(sensory=FakeSensory(none=True))
check("no record: nothing ahead, logged once (no frames, table's window)",
      env.ahead_punishes == 0 and env.ahead_log == [(M9, "no record", None, None, 9)], env.ahead_log)
env = run_block(sensory=FakeSensory(reached=RESULT_HIT))
check("the bot's record says it was hit: nothing ahead", env.ahead_punishes == 0 and env.punishes == 0,
      env.ahead_log)
env = run_block(script=Script(gap=300.0))
check("300 away: nothing reaches in time (b+3,2,f+2 is 11 + 1 > 9), logged",
      env.ahead_punishes == 0 and env.ahead_log == [(M9, "nothing fits", 22, 9, 9)], env.ahead_log)

# he starts something else in the pre frames: called off, block again, no punish at the free frame
env = run_block(script=Script(then=OTHER, then_at=523))
after = [s for s in env.pad.sets if 522 <= s[0] <= 526]
check("he starts another move on 523 (seen in the pre frames): called off",
      env.ahead_aborts == 1 and env.ahead_punishes == 0 and env.punishes == 0
      and env.ahead_log == [(M9, "called off", 5, 9, 9)], (env.ahead_aborts, env.ahead_log))
check("... down alone on 522, block again from 524 on", after[0] == (522, d, 0)
      and all(b & int(Btn.BLOCK) for f, _, b in after if f >= 524), after)

# the blockstun starts later (the block pick, 6 frames, from 521): still in time (first look 6
# frames before the free one)
env = run_block(script=Script(stun=range(524, F + 3)), sensory=FakeSensory(vblock=F + 3 - 500), start=521)
check("blockstun 524-529 (free 530): d2 ahead, press set on 527 (applies on 531 = free + 1)",
      env.ahead_punishes == 1 and env.last_punish == "d2" and press_frame(env, "d2")[0] == 527,
      (env.ahead_log, [s for s in env.pad.sets if 523 <= s[0] <= 528]))
# ... and too short to be on time: blockstun 524-527 (free 528), first look 4 frames before
# (due 5): one frame late, so d2 (8 + 1 + 1 > 9) is out and 3 (7 + 1 + 1 <= 9) goes
env = run_block(script=Script(stun=range(524, F + 1)), sensory=FakeSensory(vblock=F + 1 - 500), start=521)
p3 = press_frame(env, "3")
check("blockstun 524-527 (free 528): a frame late, 3 ahead, press set on 526 (applies on 530 = free + 2)",
      env.ahead_punishes == 1 and env.last_punish == "3" and p3 is not None and p3[0] == 526,
      (env.ahead_log, p3))

# offline (no net delay) it still runs when switched on: press applies on free + 1
env = run_block(net_delay=0)
pf = press_frame(env, "d2")
check("no net delay: d2 ahead, block let go on 525 and 526, press set on 527 (applies on 528)",
      env.ahead_punishes == 1 and pf is not None and pf[0] == 527, (env.ahead_log, pf))

import train  # noqa: E402
check("train.py --predict-punish: off by default, on when given",
      (train.parse_args([]).predict_punish, train.parse_args(["--predict-punish"]).predict_punish) == (False, True))

print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
_sys.exit(1 if FAILS else 0)

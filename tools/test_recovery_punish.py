"""Checks for the punish by recovery (12-04 night, mkx/env.py
Env._punish_by_recovery) with fake game states: no game needed.

    python tools/test_recovery_punish.py

A blocked move with no move-table row (Sonya's AirStrikes_Block) is
remembered with an unknown advantage; on the bot's first free frame the
game AI's recovery count (faked here) decides: the strongest whiff punisher
that comes out in time and reaches plays. Not when the bot's record says it
was not blocked, not when nothing fits (logged), not when he went on into
another move. In the air (a blocked Air Strike bounces her back up), the
first hit has to come out after she lands; with no arc to read, block is
held until she is down. A move with a table row still goes
through the table punish, as before.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from types import SimpleNamespace  # noqa: E402

from mkx import movedata  # noqa: E402
from mkx.actions import first_hit_reach, action_set, punish_options, whiff_options  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.sensory import RESULT_BLOCKED, RESULT_HIT  # noqa: E402
from mkx.state import FLAG_AIRBORNE, Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def hash_of(char, name):
    return next(h for h, e in movedata._hashes(char).items() if (e.get("key") or e.get("func")) == name)


SC, SO = "char_scorpion_a", "char_sonya_a"
AIR_BLOCK = hash_of(SO, "AirStrikes_Block")
TABLE_MOVE = next(h for h, e in movedata._hashes(SO).items()       # in the table: block_adv -15
                  if e.get("key") == "SO_ATTACK1AWAY" and e.get("block_adv") == -15)
check("AirStrikes_Block has no table advantage", (movedata.by_hash(SO, AIR_BLOCK) or {}).get("block_adv") is None)
check("SO_ATTACK1AWAY has one (-15)", (movedata.by_hash(SO, TABLE_MOVE) or {}).get("block_adv") == -15)

real = movedata.block_slide(SO.replace("_a", "_c"), "AirStrikes_Block")
check("the recorded slide table has AirStrikes_Block (costume _c reads _a): 61 frames, far by 16",
      real is not None and len(real) == 61 and real[0] == 0 and real[16] > 50, real and real[:20])
SLIDE: dict = {}       # the slide table the env sees here: empty = one-frame speed (as before 12-04 22:00)
movedata.block_slide = lambda char, move: SLIDE.get(move)

macros = {m.name: m for m in action_set(SC, "Hellfire")}
MACRO_LIST = list(macros.values())
PUNISHERS = punish_options(SC, "Hellfire", MACRO_LIST)
WHIFFERS = whiff_options(SC, "Hellfire", MACRO_LIST)
FIRST = first_hit_reach(SC, "Hellfire", [m.name for m, _, _ in WHIFFERS + PUNISHERS])
check("first-hit reach: R_aura_b12_tight 180 (b+1, not b+1,2's 230), R_b3 230, takedown 290, "
      "R_spear unlimited, b+3,2,f+2 230 (b+3)", FIRST.get("R_aura_b12_tight") == 180 and FIRST.get("R_b3") == 230
      and FIRST.get("takedown") == 290 and FIRST.get("R_spear", 0) >= 9999 and FIRST.get("b+3,2,f+2") == 230,
      {k: FIRST.get(k) for k in ("R_aura_b12_tight", "R_b3", "takedown", "R_spear", "b+3,2,f+2", "R_aura_f4_tight")})


def fighter(action=0x0000, y=0.0, move_hash=0, name=SC, phase=0, airborne=False):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=FLAG_AIRBORNE if airborne else 0, phase=phase,
                   move_hash=move_hash)


class Script:
    """The bot blocks a hit on frames `stun` (blockstun 0x4A00); the
    opponent is in `move` (phase 3, recovery) on frames `busy`, `gap` away,
    in the air on frames `air`."""

    def __init__(self, gap=150.0, move=AIR_BLOCK, stun=range(505, 527), busy=range(500, 560), air=(),
                 n=300, vy=0.0):
        self.gap, self.move, self.stun, self.busy, self.air = gap, move, set(stun), set(busy), set(air)
        self.vy = vy      # her drift per frame (the gap is `gap` at frame 527, the bot's first free one)
        self.f, self.end = 499, 500 + n

    def who(self, f):
        me = fighter(action=0x4A00 if f in self.stun else 0x0A01)
        on = f in self.busy
        opp = fighter(action=0x5200 if on else 0x0000, y=self.gap + self.vy * (f - 527),
                      move_hash=self.move if on else 0,
                      name=SO, phase=3 if on else 0, airborne=f in self.air)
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
    kind = "test"

    def __init__(self):
        self.sets = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


class FakeSensory:
    """The game AI's record of the opponent (idx 1): `left` frames until he
    can act; `reached` = what the bot's reached-by record says of it."""

    def __init__(self, left=23, reached=RESULT_BLOCKED, since=40, land=None):
        self.left, self.reached, self.since, self.land = left, reached, since, land

    def recovery(self, idx, now):
        if idx != 1:
            return None
        return SimpleNamespace(left=self.left, since=self.since, props=None, move=1, started=0,
                               reached=self.reached)

    def land_in(self, idx):
        return self.land if idx == 1 else None


def run_block(script=None, left=23, reached=RESULT_BLOCKED, whiffers=True, land=None, first=False, **kw):
    """The bot picks `block` at frame 503, blocks the hit from 505 to 526."""
    env = Env(script or Script(), RecPad(), **kw)
    env.sync()
    while env.state.frame < 503:
        env.next_frame()
    env._sensory = FakeSensory(left=left, reached=reached, land=land)
    env.punishers = PUNISHERS
    env.whiff_punishers = WHIFFERS if whiffers else []
    if first:            # train.py sets it (12-04 22:10)
        env.first_reach = FIRST
    env.pad.sets.clear()
    env.run(macros["block"])
    return env


env = run_block()
check("blocked Air Strike, 23 frames left at 150: the strongest whiff punisher that fits plays "
      "(R_aura_b12_tight: 12 + 1 <= 23, reach 230)",
      env.recovery_punishes == 1 and env.last_punish == "R_aura_b12_tight" and env.punishes == 0,
      (env.recovery_punishes, env.last_punish, env.rpunish_log))
check("logged (his move, frames left, gap, choice, frames to his landing)",
      env.rpunish_log == [("AirStrikes_Block", 23, 150, "R_aura_b12_tight", 0)] and env.rpunish_seen == 1,
      env.rpunish_log)

env = run_block(net_delay=3)
check("net delay 3: 12 + 4 <= 23 still fits", env.recovery_punishes == 1
      and env.last_punish == "R_aura_b12_tight", (env.recovery_punishes, env.last_punish))

env = run_block(left=10)
check("10 frames left, block still held: the release gap's extra frame rules out d2 (9 + 1 + 1 > 10); "
      "the 7-frame 3 plays (7 + 1 + 1)",
      env.recovery_punishes == 1 and env.last_punish == "3", (env.last_punish, env.rpunish_log))

env = run_block(left=11)
check("11 frames left: d2 (9 + 1 + 1)",
      env.recovery_punishes == 1 and env.last_punish == "d2", (env.last_punish, env.rpunish_log))

env = run_block(left=10, net_delay=3)
check("10 frames left with net delay 3: nothing fits (logged with None)",
      env.recovery_punishes == 0 and env.rpunish_log[-1][3] is None, env.rpunish_log)

env = run_block(left=23, reached=RESULT_HIT)
check("the bot's record says the move hit (not blocked): no punish",
      env.recovery_punishes == 0 and env.punishes == 0, (env.recovery_punishes, env.rpunish_log))

env = run_block(script=Script(air=range(500, 560)))
check("in the air with no arc to read and not down within AIR_WAIT frames: no punish (logged)",
      env.recovery_punishes == 0 and env.rpunish_log == [("AirStrikes_Block", None, 150, None, None)],
      env.rpunish_log)

env = run_block(script=Script(air=range(500, 531)))
check("in the air with no arc to read, down 4 frames after the bot is free: block held, then "
      "judged on the ground (R_aura_b12_tight)",
      env.recovery_punishes == 1 and env.last_punish == "R_aura_b12_tight"
      and env.rpunish_log[-1][4] == 0, env.rpunish_log)

env = run_block(script=Script(air=range(500, 560)), land=5)
check("in the air, lands in 5 (her arc): R_aura_b12_tight at once (its hit is out after she lands)",
      env.recovery_punishes == 1 and env.last_punish == "R_aura_b12_tight"
      and env.rpunish_log[-1] == ("AirStrikes_Block", 23, 150, "R_aura_b12_tight", 5), env.rpunish_log)

env = run_block(script=Script(air=range(500, 560)), land=15)
b12 = next(m for m, _, _ in WHIFFERS if m.name == "R_aura_b12_tight").steps[0]
d = int(b12.direction(env.facing_right()))
pat = [(0, int(Btn.BLOCK))] * 2 + [(d, 0)] * 2 + [(d, int(b12.buttons))]
i = next((k for k in range(len(env.pad.sets) - 4) if env.pad.sets[k:k + 5] == pat), None)
j = next((k for k in range(len(env.pad.sets)) if env.pad.sets[k] == (d, int(b12.buttons))), 0)
check("in the air, lands in 15: block 2 frames, b alone 2 (the release gap), then b+1 of "
      "R_aura_b12_tight (hit out 1 after she lands: 2 + 2 + 12 = 16)",
      env.last_punish == "R_aura_b12_tight" and i is not None,
      (env.rpunish_log, env.pad.sets[max(0, j - 6):j + 2]))

env = run_block(script=Script(air=range(500, 560)), land=40, left=70)
check("in the air, lands in 40 (a float) with 70 left: every punisher would wait more than "
      "AIR_WAIT (12) frames for her landing: no punish (logged)",
      env.recovery_punishes == 0 and env.rpunish_log[-1] == ("AirStrikes_Block", 70, 150, None, 40),
      env.rpunish_log)

env = run_block(script=Script(air=range(500, 560), vy=4.0), land=8)
check("in the air drifting away 4 a frame, lands in 8: R_aura_b12_tight, judged at where she is when "
      "its hit comes out (150 + 4 * (2 pre + 1 lag + 12) = 210 <= 230)",
      env.last_punish == "R_aura_b12_tight" and env.rpunish_log[-1][2] == 210, env.rpunish_log)

env = run_block(script=Script(air=range(500, 560), vy=8.0), land=8)
check("drifting away 8 a frame: 150 + 8 * 14 = 262 is past every 230 reach; takedown "
      "(reach 290, 150 + 8 * (pre + 1 + 15) = 278 or 286)",
      env.last_punish == "takedown" and env.rpunish_log[-1][2] in (278, 286), env.rpunish_log)

env = run_block(script=Script(vy=10.0))
check("on the ground sliding away 10 a frame (the push back of a blocked Air Strike): takedown would "
      "be at 310+, past 290; b+3,2,f+2 (reach 450) at 150 + 10 * (2 + 1 + 12) = 300",
      env.last_punish == "b+3,2,f+2" and env.rpunish_log[-1][2] == 300, env.rpunish_log)

env = run_block(script=Script(vy=-10.0))
check("coming toward the bot: no credit for it, judged at 150 (R_aura_b12_tight)",
      env.last_punish == "R_aura_b12_tight" and env.rpunish_log[-1][2] == 150, env.rpunish_log)

SLIDE["AirStrikes_Block"] = [5.0 * t for t in range(61)]
env = run_block()
check("slide table, 5 a frame from the free frame: R_aura_b12_tight judged at 150 + 5 * (2 pre + 1 "
      "lag + 12) = 225 <= 230", env.last_punish == "R_aura_b12_tight"
      and env.rpunish_log[-1][2] == 225, env.rpunish_log)

SLIDE["AirStrikes_Block"] = [8.0 * t for t in range(61)]
env = run_block()
check("slide table, 8 a frame: b12 at 262 is out; takedown at 150 + 8 * (pre + 1 + 15) = 278 or 286",
      env.last_punish == "takedown" and env.rpunish_log[-1][2] in (278, 286), env.rpunish_log)

SLIDE["AirStrikes_Block"] = [0.0] * 61
env = run_block(script=Script(vy=10.0))
check("a table row wins over her speed on the last frame (still 0 in the table: judged at 150 though "
      "she moves 10 a frame now)", env.last_punish == "R_aura_b12_tight"
      and env.rpunish_log[-1][2] == 150, env.rpunish_log)

SLIDE["AirStrikes_Block"] = [-5.0 * t for t in range(61)]
env = run_block()
check("table says she comes closer: no credit, judged at 150", env.last_punish == "R_aura_b12_tight"
      and env.rpunish_log[-1][2] == 150, env.rpunish_log)

SLIDE["AirStrikes_Block"] = [min(5.0 * t, 40.0) for t in range(61)]
env = run_block(script=Script(air=range(500, 531)))
check("table + block held 4 frames for her landing (no arc): only what is still to come counts, "
      "slide[4 + 14] - slide[4] = 40 - 20, judged at 170",
      env.last_punish == "R_aura_b12_tight" and env.rpunish_log[-1][2] == 170, env.rpunish_log)
SLIDE.clear()

env = run_block(first=True)
check("first-hit reach on, 150 away, no slide: R_aura_b12_tight still (150 <= 180)",
      env.last_punish == "R_aura_b12_tight" and env.rpunish_log[-1][2] == 150, env.rpunish_log)

SLIDE["AirStrikes_Block"] = [5.0 * t for t in range(61)]
env = run_block(first=True)
got = env.rpunish_log[-1]
check("first-hit reach on, sliding 5 a frame: b12 would land its b+1 at 220 > 180, so not b12; what "
      "plays has a first hit that reaches where she will be", env.last_punish not in (None, "R_aura_b12_tight")
      and got[3] == env.last_punish and FIRST.get(got[3], 1e9) >= got[2], got)
SLIDE.clear()

env = run_block(script=Script(gap=190.0), first=True)
got = env.rpunish_log[-1]
check("first-hit reach on, 190 away: not b12 (its b+1 reaches 180); a first hit that reaches 190 plays",
      env.last_punish not in (None, "R_aura_b12_tight") and FIRST.get(got[3], 1e9) >= 190, got)

env = run_block(script=Script(busy=range(500, 527)))
check("he went on into something else (neutral when the bot is free): no punish",
      env.recovery_punishes == 0, env.rpunish_log)

env = run_block(script=Script(gap=700.0))
check("far away (700): only the full-screen starters reach; R_spear needs 27 + 1 > 23: nothing",
      env.recovery_punishes == 0, env.rpunish_log)

env = run_block(script=Script(gap=700.0), left=40)
check("far away (700) with 40 left: R_spear (27 + 1 <= 40, reach 9999)",
      env.recovery_punishes == 1 and env.last_punish == "R_spear", (env.last_punish, env.rpunish_log))

env = run_block(whiffers=False)
check("no whiff punishers (train.py --no-whiff): the normal punishers are used "
      "(b+3,2,f+2 reaches 450 in data/moves/reach.json)",
      env.recovery_punishes == 1 and env.last_punish == "b+3,2,f+2", (env.last_punish, env.rpunish_log))

env = run_block(script=Script(gap=60.0), whiffers=False)
check("... and at 60 the strongest normal punisher that fits plays",
      env.recovery_punishes == 1 and env.last_punish in {m.name for m, _, _ in PUNISHERS},
      (env.last_punish, env.rpunish_log))

LEGS = next(h for h, e in movedata._hashes(SO).items() if e.get("func") == "pFuncKrazyLegs")
check("pFuncKrazyLegs has a linked row (SO_LegGrab, -22, build_move_hashes 12-05)",
      (movedata.by_hash(SO, LEGS) or {}).get("link") == "alias"
      and movedata.by_hash(SO, LEGS).get("block_adv") == -22, movedata.by_hash(SO, LEGS))
env = run_block(script=Script(move=LEGS))
check("... and still goes the recovery way, as when it had no row (a linked row is not acted on)",
      env.recovery_punishes == 1 and env.punishes == 0 and env.rpunish_log
      and env.rpunish_log[-1][0] == "pFuncKrazyLegs", (env.recovery_punishes, env.punishes, env.rpunish_log))

env = run_block(script=Script(gap=60.0, move=TABLE_MOVE, busy=range(500, 535)))
check("a move with a table row (-15) goes the table way: a normal punisher, not by recovery",
      env.punishes == 1 and env.recovery_punishes == 0, (env.punishes, env.last_punish, env.rpunish_log))

first = next(m for m, _, _ in WHIFFERS if m.name == "R_aura_b12_tight").steps[0]
env = run_block()
d = int(first.direction(env.facing_right()))
pre = [i for i in range(3, len(env.pad.sets))
       if env.pad.sets[i] == (d, int(first.buttons)) and env.pad.sets[i - 2:i] == [(d, 0)] * 2
       and env.pad.sets[i - 3][1] & int(Btn.BLOCK)]
check("the punisher's direction is held alone 2 frames after block before its button (block, b, b, "
      "then b+1: RELEASE_GAP)", len(pre) == 1 and d != 0 and first.buttons and env.release_gaps == 0,
      (d, int(first.buttons), env.release_gaps, env.pad.sets[-30:]))

print()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

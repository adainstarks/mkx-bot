"""Checks for the 12-06 early-escape timing fix with fake game states: no game needed.

    python tools/test_early_ub.py

Goro's Jump Stomp is unblockable and its flag shows too late, so the escape
(the teleport) fires at a fixed move frame (Env.EARLY_UB: plain 40, EX 31,
less the net delay), counted from when the bot first sees the move. That
time was kept per move hash, so from the second stomp of a run on the
escape fired the moment the stomp was seen (8-9 frames in) and the stomp
landed on the bot after the teleport (worstmm vs Very Hard Goro 13:00-15:20:
179 of 194 such stomps hit). And the once-per-move memory (_escaped) was the
hash too: a second stomp was "already escaped" unless the bot had looked
while he was out of a move. Now both go by the occurrence (_opp_seen_move,
kept every frame in _push):
  - every stomp gets its escape at the same move frame, once
  - a second stomp still gets one when the bot did not look in between
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx.actions import action_set  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, GO = "char_scorpion_a", "char_goro_a"
PLAIN, EX = 0x096B16A4, 0xA7FED113
MACROS = action_set(SC, "Hellfire")
M = {m.name: m for m in MACROS}


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


class Script:
    """Fight frames 500, 501, ...: the bot standing at 0, Goro 200 away,
    in `hash_` during each (start, end) of `stomps`, standing otherwise."""

    def __init__(self, stomps, hash_=EX, n=3000, meter=0.0, opp=GO, block_req=0, air=None):
        self.f, self.end = 499, 500 + n
        self.stomps, self.hash = stomps, hash_
        self.meter, self.opp, self.block_req = meter, opp, block_req
        self.air = air                    # (start, end): the bot in the air in between

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        on = any(a <= self.f < b for a, b in self.stomps)
        up = bool(self.air) and self.air[0] <= self.f < self.air[1]
        me = Fighter(name=SC, life=1.0, meter=self.meter, stamina=100.0, x=0.0, y=0.0, z=60.0 if up else 0.0,
                     action=0x0000, flags=0x8 if up else 0, phase=0, move_hash=0)
        op = Fighter(name=self.opp, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=200.0, z=0.0,
                     action=0x5200 if on else 0x0000, flags=0, phase=1 if on else 0,
                     move_hash=self.hash if on else 0, block_req=self.block_req if on else -1, can_block=not on)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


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


def new_env(stomps, hash_=EX, meter=0.0, opp=GO, block_req=0, meter_escape=None, dash=None, air=None):
    script = Script(stomps, hash_, meter=meter, opp=opp, block_req=block_req, air=air)
    env = Env(script, RecPad())
    env.unblockable_escape = M["teleport"]
    env.ub_escape_meter = meter_escape
    env.ub_escape_dash = dash
    env.sync()
    env.next_frame()
    fired = []
    env.fired_names = []
    orig = env._steps

    def rec(macro, frame, acc, old_block, *a, **k):
        if k.get("src") == "ub_escape":
            fired.append(script.f)        # the escape: note the frame, press nothing
            env.fired_names.append(macro.name)
            return None
        return orig(macro, frame, acc, old_block, *a, **k)
    env._steps = rec
    return env, script, fired


def play_until(env, script, last):
    while script.f < last:
        env.run(M["wait"])


def due(env, start, move_frame):
    """The frame the escape should fire for a stomp starting at `start`."""
    return start + env.feat.reaction_delay + move_frame - env.net_delay


# 1. two EX stomps, the bot looking every frame ---------------------------------------------------
S1, S2 = 520, 720
env, script, fired = new_env([(S1, S1 + 150), (S2, S2 + 150)])
play_until(env, script, S2 + 160)
want = [due(env, S1, 31), due(env, S2, 31)]
check("two EX stomps: one escape each", len(fired) == 2, fired)
check("first EX stomp: escape at its move frame 31 less the net delay (+-1)",
      len(fired) >= 1 and abs(fired[0] - want[0]) <= 1, (fired[:1], want[0]))
check("second EX stomp: the same move frame, not the moment it is seen (the bug: ~frame "
      f"{S2 + env.feat.reaction_delay})", len(fired) >= 2 and abs(fired[1] - want[1]) <= 1, (fired[1:2], want[1]))

# 2. the bot does not look while he is out of a move between them --------------------------------
env, script, fired = new_env([(S1, S1 + 150), (S2, S2 + 150)])
play_until(env, script, S1 + 155)
while script.f < S2 + 3:                  # busy: frames go by, no reflex looks
    env.next_frame()
play_until(env, script, S2 + 160)
check("second stomp after a gap the bot did not look in: still escaped, on time",
      len(fired) == 2 and abs(fired[1] - due(env, S2, 31)) <= 1, (fired, due(env, S2, 31)))

# 3. a plain stomp ----------------------------------------------------------------------------------
env, script, fired = new_env([(S1, S1 + 155)], hash_=PLAIN)
play_until(env, script, S1 + 160)
check("plain stomp: one escape at its move frame 40 less the net delay (+-1)",
      len(fired) == 1 and abs(fired[0] - due(env, S1, 40)) <= 1, (fired, due(env, S1, 40)))

# 3b. Shinnok's Skeletal Smash (12-16): no flag, no guard blocks it -> the timed escape at move frame 43 ----------
SKEL, SKEL_EX = 0xA43B89EC, 0x14FE698B
check("Skeletal Smash and its EX in EARLY_UB_EFFECT at 43", Env.EARLY_UB_EFFECT.get(("char_shinnok_a", SKEL)) == 43
      and Env.EARLY_UB_EFFECT.get(("char_shinnok_a", SKEL_EX)) == 43)
check("... not in EARLY_UB by default (joins with --effect-guard on)", ("char_shinnok_a", SKEL) not in Env.EARLY_UB)
env, script, fired = new_env([(S1, S1 + 90)], hash_=SKEL, opp="char_shinnok_a")
play_until(env, script, S1 + 95)
check("Skeletal Smash, effect guard off: no escape (as before)", fired == [], fired)
env, script, fired = new_env([(S1, S1 + 90)], hash_=SKEL, opp="char_shinnok_a")
env.EARLY_UB = {**Env.EARLY_UB, **Env.EARLY_UB_EFFECT}       # what train.py does with --effect-guard on
play_until(env, script, S1 + 95)
check("Skeletal Smash: one escape at its move frame 43 less the net delay (+-1)",
      len(fired) == 1 and abs(fired[0] - due(env, S1, 43)) <= 1, (fired, due(env, S1, 43)))

# 4. the per-frame record itself --------------------------------------------------------------------
env, script, fired = new_env([(S1, S1 + 150)])
while script.f < S1 + 40:
    env.next_frame()
h, t = env._opp_seen_move
check("_opp_seen_move: his move as seen, first seen reaction_delay frames after it began",
      h == EX and env._mono - t == script.f - (S1 + env.feat.reaction_delay), (hex(h), env._mono - t))

# 5. the meter escape (12-06): with a bar, ub_escape_meter instead of the teleport ---------------
from mkx.actions import meter_escape  # noqa: E402
MEX = meter_escape(SC, "Hellfire")
first = MEX.steps[:3] if MEX else ()
check("meter_escape(Hellfire): the EX teleport first (d, b, b+3+block), not in the move list",
      MEX is not None and MEX.name not in M and len(first) == 3 and first[0].down and first[1].back
      and first[2].back and first[2].buttons == (Btn.FK | Btn.BLOCK), (MEX and MEX.name, first))
check("meter_escape for another variation: none", meter_escape(SC, "Ninjutsu") is None)
env, script, fired = new_env([(S1, S1 + 150)], meter=0.40, meter_escape=MEX)
play_until(env, script, S1 + 160)
check("EX stomp, a bar (0.40): the meter escape, at the same move frame",
      env.fired_names == ["stomp_ex"] and env.escapes_meter == 1 and abs(fired[0] - due(env, S1, 31)) <= 1,
      (env.fired_names, fired, env.escapes_meter))
env, script, fired = new_env([(S1, S1 + 155)], hash_=PLAIN, meter=1.0, meter_escape=MEX)
play_until(env, script, S1 + 160)
check("plain stomp, three bars: the meter escape", env.fired_names == ["stomp_ex"], env.fired_names)
env, script, fired = new_env([(S1, S1 + 150)], meter=0.30, meter_escape=MEX)
play_until(env, script, S1 + 160)
check("EX stomp, under a bar (0.30): the plain teleport", env.fired_names == ["teleport"] and env.escapes_meter == 0,
      (env.fired_names, env.escapes_meter))
env, script, fired = new_env([(S1, S1 + 150)], meter=1.0, meter_escape=None)
play_until(env, script, S1 + 160)
check("no meter escape set (--no-meter-escape): the plain teleport", env.fired_names == ["teleport"], env.fired_names)
env, script, fired = new_env([(S1, S1 + 150)], hash_=0x12345678, meter=1.0, opp=SC, block_req=7, meter_escape=MEX)
play_until(env, script, S1 + 30)
check("another unblockable (flag shown, not a stomp), three bars: the plain teleport",
      env.fired_names[:1] == ["teleport"] and env.escapes_meter == 0, (env.fired_names, env.escapes_meter))

# 6. a pick made while a timed escape is pending is not played: the bot stands for the escape (12-06)
from mkx.actions import Macro, route_steps  # noqa: E402
RD = None
env, script, fired = new_env([(S1, S1 + 150)])
RD = env.feat.reaction_delay
play_until(env, script, S1 + RD + 3)            # he is seen in the stomp, the escape not due yet
n0 = len(env.pad.sets)
env.run(M["d4"])
bk = [s for s in env.pad.sets[n0:] if s[1] & int(Btn.BK)]
check("pick while the stomp's escape is pending (d+4): held, the escape at its move frame, no 4 pressed",
      env.ub_holds == 1 and fired == [due(env, S1, 31)] and not bk, (env.ub_holds, fired, due(env, S1, 31), len(bk)))
env, script, fired = new_env([(S1, S1 + 150)])
while script.f < S1 - 1:                        # nothing pending yet: the pick plays
    env.next_frame()
n0 = len(env.pad.sets)
env.run(M["d4"])
bk = [s for s in env.pad.sets[n0:] if s[1] & int(Btn.BK)]
check("pick before the stomp is seen: played (4 pressed), no hold", env.ub_holds == 0 and bk, (env.ub_holds, len(bk)))

# 7. a pick's macro begun before the stomp could be seen stops at its next step once it is pending
env, script, fired = new_env([(S1, S1 + 150)])
while script.f < S1 - 3:
    env.next_frame()
n0 = len(env.pad.sets)
env.run(Macro("t_1w30_2", route_steps("1 w30 2")))
bp = [s for s in env.pad.sets[n0:] if s[1] & int(Btn.BP)]
fp = [s for s in env.pad.sets[n0:] if s[1] & int(Btn.FP)]
check("macro '1 w30 2' begun before the stomp: 1 pressed, stopped before 2", env.ub_aborts == 1 and fp and not bp,
      (env.ub_aborts, len(fp), len(bp)))
play_until(env, script, S1 + 160)
check("...and the escape at its move frame after it", fired == [due(env, S1, 31)], (fired, due(env, S1, 31)))
env, script, fired = new_env([(S1, S1 + 150)], opp=SC, hash_=0x12345678, block_req=0)
play_until(env, script, S1 + RD + 3)
n0 = len(env.pad.sets)
env.run(M["d4"])
bk = [s for s in env.pad.sets[n0:] if s[1] & int(Btn.BK)]
check("another opponent's move (not timed): the pick plays", env.ub_holds == 0 and bk, (env.ub_holds, len(bk)))

# 8. route token r-N ------------------------------------------------------------------------------
st = route_steps("r-4")[0]
check("r-4: until_free with lead 4; r: lead 0", st.until_free and st.lead == 4 and route_steps("r")[0].lead == 0, st)

# 9. the dash escape (12-06 17:40): on the ground, UB_DASH_EARLIER frames before the teleport -----
from mkx.actions import dash_escape  # noqa: E402
MD = dash_escape(SC, "Hellfire")
st = MD.steps if MD else ()
check("dash_escape(Hellfire): starts with the forward dash (f, nothing, f), not in the move list",
      MD is not None and MD.name == "stomp_dash" and MD.name not in M and len(st) > 3
      and st[0].fwd and not st[1].fwd and st[2].fwd, (MD and MD.name, st[:3]))
check("dash_escape for another variation: none", dash_escape(SC, "Ninjutsu") is None)
E = Env.UB_DASH_EARLIER
env, script, fired = new_env([(S1, S1 + 150)], dash=MD)
play_until(env, script, S1 + 160)
check(f"EX stomp, on the ground: the dash, {E} frames before the teleport's 31 (+-1)",
      env.fired_names == ["stomp_dash"] and env.escapes_dash == 1 and abs(fired[0] - due(env, S1, 31 - E)) <= 1,
      (env.fired_names, fired, due(env, S1, 31 - E)))
env, script, fired = new_env([(S1, S1 + 155)], hash_=PLAIN, dash=MD)
play_until(env, script, S1 + 160)
check(f"plain stomp, on the ground: the dash at 40 - {E}",
      env.fired_names == ["stomp_dash"] and abs(fired[0] - due(env, S1, 40 - E)) <= 1,
      (env.fired_names, fired, due(env, S1, 40 - E)))
env, script, fired = new_env([(S1, S1 + 150)], meter=1.0, meter_escape=MEX, dash=MD)
play_until(env, script, S1 + 160)
check("EX stomp, three bars, both set: the dash (the bars stay for the route)",
      env.fired_names == ["stomp_dash"] and env.escapes_meter == 0, (env.fired_names, env.escapes_meter))
env, script, fired = new_env([(S1, S1 + 150)], dash=MD, air=(S1 + 5, S1 + 30))
play_until(env, script, S1 + 160)
check("EX stomp, the bot in the air through the dash's frames: the teleport at 31",
      env.fired_names == ["teleport"] and env.escapes_dash == 0 and abs(fired[0] - due(env, S1, 31)) <= 1,
      (env.fired_names, fired, due(env, S1, 31)))
env, script, fired = new_env([(S1, S1 + 150)], meter=0.40, meter_escape=MEX, dash=MD, air=(S1 + 5, S1 + 30))
play_until(env, script, S1 + 160)
check("...the same with a bar: the meter escape at 31", env.fired_names == ["stomp_ex"]
      and abs(fired[0] - due(env, S1, 31)) <= 1, (env.fired_names, fired))
L = Env.UB_DASH_LATE
env, script, fired = new_env([(S1, S1 + 150)], dash=MD, air=(S1 + 5, S1 + 31 - E + L))
play_until(env, script, S1 + 160)
check(f"landed {L} frames after the dash's frame: the dash then",
      env.fired_names == ["stomp_dash"] and abs(fired[0] - due(env, S1, 31 - E + L)) <= 1,
      (env.fired_names, fired, due(env, S1, 31 - E + L)))
env, script, fired = new_env([(S1, S1 + 150)], dash=MD, air=(S1 + 5, S1 + 31 - E + L + 1))
play_until(env, script, S1 + 160)
check(f"landed {L + 1} frames after it: no dash, the teleport at 31",
      env.fired_names == ["teleport"] and abs(fired[0] - due(env, S1, 31)) <= 1, (env.fired_names, fired))
env, script, fired = new_env([(S1, S1 + 150)], hash_=0x12345678, opp=SC, block_req=7, dash=MD)
play_until(env, script, S1 + 30)
check("another unblockable (flag shown, not a stomp): the plain teleport, no dash",
      env.fired_names[:1] == ["teleport"] and env.escapes_dash == 0, (env.fired_names, env.escapes_dash))
env, script, fired = new_env([(S1, S1 + 150)], dash=MD)
play_until(env, script, S1 + RD + 3)
n0 = len(env.pad.sets)
env.run(M["d4"])
bk = [s for s in env.pad.sets[n0:] if s[1] & int(Btn.BK)]
check("pick while the dash is pending (d+4): held, the dash at its frame, no 4 pressed",
      env.ub_holds == 1 and env.fired_names == ["stomp_dash"] and abs(fired[0] - due(env, S1, 31 - E)) <= 1
      and not bk, (env.ub_holds, env.fired_names, fired, len(bk)))

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

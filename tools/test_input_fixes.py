"""Checks for the 12-05 input fixes with fake game states: no game needed.

    python tools/test_input_fixes.py

The press audit (tools/analysis/press_log_audit.py) and the lab on a gated
copy (every input traced into the game) found presses the game never played,
or played as another move. Each fix here, with the cause it answers:

  actionable wait (A, F, M): before the policy picks again the bot waits,
      pressing nothing, until it can act: not in its own move, a dash, a hit,
      knocked down, getting up or in the air, and with no press of its own
      still on its way (in_flight). Online it starts link_lead frames early
      out of its own attack (the press lands as it ends), never out of a dash
  fresh first direction (C): a special whose first direction is already held
      gets one neutral frame first (lab: crouch 30 frames, then d,b,b+1 with
      down held on = b+1; with one neutral frame = Fire Ball; crouch-block >
      teleport and walk back > spear the same, 3 of 3 each)
  doomed cancel (G): a confirm off the very move being cancelled, too late
      for its cancel window, drops the rest (the stray motion came out later
      as another move)
  meter mask (B): an EX move only with the bars (without, the plain special
      came out: the bot picked one move and played another)
  lockstep read (K): the bot reads a frame only once the copy has polled the
      pad at it (the fight frame counter moves before the fighters are
      written), and its first input after sync() lands on the next frame;
      without the gate (online, 1x) each read waits READ_DELAY
  dash taps: the game reads stick positions; a dash's first tap counts only
      out of neutral (a dash or run begun with a direction held gets one
      neutral frame first), the second also out of down, the other side
      between calls it off; walks that would be a second tap are held
  stamina: a run or a back dash only with 50 (49: steps and a block, or
      steps back); the bot does not pick one without it and the env drops
      one that still falls short at its start; a forward dash needs none
"""
import os as _os
import sys as _sys
import time

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from collections import Counter  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from mkx import movedata  # noqa: E402
from mkx.actions import Macro, Step, action_set, route_steps  # noqa: E402
from mkx.actions import step as mk_step  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC = "char_scorpion_a"
D, B, F = int(Dir.DOWN), int(Dir.LEFT), int(Dir.RIGHT)     # facing right: back = left
BLOCK, FP, BP, FK, BK = int(Btn.BLOCK), int(Btn.FP), int(Btn.BP), int(Btn.FK), int(Btn.BK)
MACROS = action_set(SC, "Hellfire")
M = {m.name: m for m in MACROS}
NAMES = [m.name for m in MACROS]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(action=0x0000, z=0.0, y=0.0, move_hash=0, meter=0.0, life=1.0, stamina=100.0):
    return Fighter(name=SC, life=life, meter=meter, stamina=stamina, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=0, move_hash=move_hash)


def hash_of(name):
    return next(h for h, e in movedata._hashes(SC).items() if (e.get("key") or e.get("func")) == name)


class Script:
    """Fight frames 500, 501, ...: one per frame() call; the bot's fighter
    from me(frame), the opponent standing 300 away."""

    def __init__(self, me=None, n=3000):
        self.f, self.end = 499, 500 + n
        self.me = me or (lambda f: fighter())

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=self.me(self.f), p2=fighter(y=300.0))


class RecPad:
    kind = "test"

    def __init__(self):
        self.sets, self.env = [], None

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        st = self.env._state if self.env is not None else None
        self.sets.append((st.frame if st is not None else None, int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def new_env(me=None, n=3000, **kw):
    pad = RecPad()
    env = Env(Script(me, n), pad, **kw)
    pad.env = env
    env.sync()
    env.next_frame()              # frame 500
    return env, pad


class FakeSens:
    """The bot's own attack record: free at `free_at`, started at `started`."""

    def __init__(self, free_at, started):
        self.free_at, self.started, self.calls = free_at, started, 0

    def recovery(self, idx, now):
        self.calls += 1
        return SimpleNamespace(left=max(0, self.free_at - now), started=self.started)

    def land_in(self, idx):
        return None


# 1. actionable(): able to start something new ------------------------------------------
for label, act, z, want in (("standing", 0x0000, 0.0, True), ("crouched", 0x0101, 0.0, True),
                            ("crouch-blocking", 0x0B00, 0.0, True), ("standing block", 0x0A01, 0.0, True),
                            ("walking forward", 0x2000, 0.0, True), ("running", 0x2014, 0.0, True),
                            ("dashing", 0x2010, 0.0, False), ("back dash", 0x2011, 0.0, False),
                            ("in its own attack", 0x5203, 0.0, False), ("jumping", 0x2004, 60.0, False),
                            ("teleport (attack, in the air)", 0x5203, 90.0, False),
                            ("being hit", 0x4600, 0.0, False), ("knocked down", 0x460D, 0.0, False),
                            ("getting up", 0x6202, 0.0, False)):
    env, _ = new_env(lambda f, a=act, z=z: fighter(action=a, z=z))
    check(f"actionable: {label} -> {want}", env.actionable() == want, env.actionable())

# 2. in_flight(): a press is on its way until it can show ----------------------------------
for delay in (0, 3):
    env, _ = new_env(net_delay=delay)
    env._t_press = env._mono              # a press set now
    seen = []
    for _ in range(5):
        env.next_frame()
        seen.append(env.in_flight())
    want = [k < delay for k in range(5)]  # it shows on the (delay + 1)th frame after
    check(f"in_flight, net delay {delay}: {want}", seen == want, seen)
    env._t_press = env._mono
    env.next_frame()
    check(f"... and actionable() is false while it is (delay {delay})", env.actionable() == (delay == 0))
jab_last = Macro("t_jab_last", (Step(frames=2), Step(frames=1, buttons=Btn.FP)))
for delay, want in ((0, 0), (3, 3)):
    env, pad = new_env(net_delay=delay)
    env.run(jab_last)
    check(f"net delay {delay}: a pick ending in a press waits {want} frames for it to show",
          env.act_wait_frames == want and env.act_waits == (1 if want else 0),
          (env.act_waits, env.act_wait_frames))

# 3. the actionable wait after the bot's own move -----------------------------------------


def me_attack(f):
    return fighter(action=0x5203, move_hash=0xABC) if 505 <= f < 530 else fighter()


env, pad = new_env(me_attack)
env.run(M["1"])
after = [(d, b) for fr, d, b in pad.sets if fr is not None and fr >= 507]
check("in its own move to 530: nothing pressed until it can act, next pick at 530",
      env._state.frame == 530 and env.act_waits == 1 and after and all(x == (0, 0) for x in after),
      (env._state.frame, env.act_waits, after[:3]))

# link_lead 2 (online): out of its own attack it goes link_lead frames early ...
env, pad = new_env(me_attack, link_lead=2)
env._sensory = FakeSens(530, 505)
env.run(M["wait"])
check("link_lead 2, its own attack to 530: next pick at 528 (the press lands as it ends)",
      env._state.frame == 528 and env.act_early == 1, (env._state.frame, env.act_early))
# ... never out of a dash (_free_in says 0 for any 0x20 state on the ground)
env, pad = new_env(lambda f: fighter(action=0x2010) if 503 <= f < 525 else fighter(), link_lead=2)
env._sensory = FakeSens(0, 0)
env.run(M["wait"])
check("link_lead 2, a dash to 525: waits it out (no early exit, no record read)",
      env._state.frame == 525 and env.act_early == 0 and env._sensory.calls == 0,
      (env._state.frame, env.act_early, env._sensory.calls))

# knocked down (not 'helpless': no stun wait) then up at 600: waits, at most ACT_WAIT_MAX
env, pad = new_env(lambda f: fighter(action=0x460D) if 503 <= f < 600 else fighter())
env.run(M["wait"])
check("knocked down until 600: the next pick at 600", env._state.frame == 600, env._state.frame)
env, pad = new_env(lambda f: fighter(action=0x460D) if f >= 503 else fighter())
out = env.run(M["wait"])
check(f"down for good: the wait stops after ACT_WAIT_MAX ({Env.ACT_WAIT_MAX}) frames",
      env.act_wait_frames == Env.ACT_WAIT_MAX and out.frames == 6 + Env.ACT_WAIT_MAX,
      (env.act_wait_frames, out.frames))

# hit until 540: the stun wait blocks it out, then the pick ends at once
env, pad = new_env(lambda f: fighter(action=0x4600) if 503 <= f < 540 else fighter())
env.run(M["wait"])
check("hit 503-539: stun wait (crouch block), next pick at 540", env._state.frame == 540
      and pad.sets[-1][1:] == (D, BLOCK), (env._state.frame, pad.sets[-1]))
# hit for good: bounded (run()'s stun wait of 600, then the act wait's, which end at STUN_WAIT_MAX)
env, pad = new_env(lambda f: fighter(action=0x4600) if f >= 503 else fighter(), n=6000)
out = env.run(M["wait"])
check(f"hit for good: run()'s 600-frame stun wait, then the act wait's, bounded by STUN_WAIT_MAX "
      f"({Env.STUN_WAIT_MAX}; counted as a cap)",
      600 + Env.STUN_WAIT_MAX <= out.frames <= 610 + Env.STUN_WAIT_MAX and env.act_wait_caps == 1,
      (out.frames, env.act_wait_caps))
# hit again after waiting a while (down, then a hit 580-599): one stun wait inside the act wait
env, pad = new_env(lambda f: fighter(action=0x460D) if 503 <= f < 580
                   else fighter(action=0x4600) if 580 <= f < 600 else fighter())
env.run(M["wait"])
check("down, then hit 580-599 while waiting: blocked out, next pick at 600", env._state.frame == 600,
      env._state.frame)


# hit twice while waiting (12-05 diag6: 106 of 4,246 picks were made in hitstun): its own
# move to 560, hit 560-589, knocked down to 610, the get-up (0x6202) to 619 and a meaty hit
# on the first frame up, 619-648. Both hits are blocked out and the pick comes at 649; the
# old rule waited out the first hit only and let the next pick go in at 619, in hitstun.
def two_hits(f):
    if 505 <= f < 560:
        return fighter(action=0x5203, move_hash=0xABC)
    if 560 <= f < 590 or 619 <= f < 649:
        return fighter(action=0x4600)
    if 590 <= f < 610:
        return fighter(action=0x460D)
    if 610 <= f < 619:
        return fighter(action=0x6202)
    return fighter()


env, pad = new_env(two_hits)
env.run(M["1"])
pressed = [x for x in pad.sets if x[0] is not None and 560 <= x[0] < 649 and x[2] & (FP | BP | FK | BK)]
blocked = [x for x in pad.sets if x[0] is not None and (561 <= x[0] < 589 or 620 <= x[0] < 648)]
check("hit twice while waiting (own move, hit, down, get-up, a meaty hit 619-648): both blocked "
      "out (2 stun waits), next pick at 649, no attack button meanwhile",
      env._state.frame == 649 and env.act_stun_waits == 2 and not pressed and not env.helpless()
      and blocked and all(x[1:] == (D, BLOCK) for x in blocked),
      (env._state.frame, env.act_stun_waits, pressed[:3], blocked[:2]))


# the rise after a knockdown can act (12-05 wake lab: every input pressed in it came out on
# the frame it landed). Own move to 560, hit 560-589, down to 610, get-up to 619, rising
# 619-656: the pick comes on the first rising row; the old rule waited out all 38 frames
# of the rise with nothing pressed (diag3-diag8: 1,001 of 1,480 rises ended in a hit)
def rise(f):
    if 505 <= f < 560:
        return fighter(action=0x5203, move_hash=0xABC)
    if 560 <= f < 590:
        return fighter(action=0x4600)
    if 590 <= f < 610:
        return fighter(action=0x460D)
    if 610 <= f < 619:
        return fighter(action=0x6202)
    if 619 <= f < 657:
        return fighter(action=0x2003)
    return fighter()


env, pad = new_env(rise)
env.run(M["1"])
check("own move, hit, down, get-up, rising 619-656: next pick at 619 (the rise can act), "
      "1 stun wait", env._state.frame == 619 and env.act_stun_waits == 1 and env.actionable(),
      (env._state.frame, env.act_stun_waits))
env, pad = new_env(rise)
env.run(M["1"])
out = env.run(M["1"])
mine = [x for x in pad.sets if x[0] is not None and x[0] >= 619 and x[2] & FP]
check("... and the pick made there presses at once (its 1 is set on row 619)",
      bool(mine) and mine[0][0] == 619, mine[:2])
check("Fighter.free: rising (0x2003) yes; knocked down (0x460D), get-up (0x6202), run (0x2014) no",
      fighter(action=0x2003).free and not fighter(action=0x460D).free
      and not fighter(action=0x6202).free and not fighter(action=0x2014).free)
# hit at the very start of the wait (run()'s own stun wait ran out its 600 frames: a
# hit stretch of 700, longer than any measured): the act wait blocks out the rest
env, pad = new_env(lambda f: fighter(action=0x4600) if 503 <= f < 1203 else fighter(), n=4000)
env.run(M["wait"])
check("hit 503-1202 (700 frames): run()'s stun wait (600), then the act wait's; next pick at 1203",
      env._state.frame == 1203 and env.act_stun_waits == 1 and env.act_wait_caps == 0,
      (env._state.frame, env.act_stun_waits, env.act_wait_caps))
# a pick after a stun wait inside an act wait is never made in hitstun (blockstun too)
for label, act in (("hit", 0x4600), ("blockstun", 0x4B00)):
    env, pad = new_env(lambda f, a=act: fighter(action=0x5203, move_hash=0xABC) if 505 <= f < 520
                       else fighter(action=a) if 520 <= f < 540 or 560 <= f < 575
                       else fighter(action=0x460D) if 540 <= f < 560 else fighter())
    env.run(M["1"])
    check(f"own move, {label} 520-539, down, {label} 560-574: next pick at 575, not helpless",
          env._state.frame == 575 and not env.helpless(), (env._state.frame, env.act_stun_waits))
# a long juggle (diag7): hit 560-1059, down to 1100, hit 1100-1599. The hit frames have their
# own cap (STUN_WAIT_MAX); the first build counted them against ACT_WAIT_MAX (900), which
# ran out in long juggles and let the pick go in while hit
env, pad = new_env(lambda f: fighter(action=0x5203, move_hash=0xABC) if 505 <= f < 560
                   else fighter(action=0x4600) if 560 <= f < 1060 or 1100 <= f < 1600
                   else fighter(action=0x460D) if 1060 <= f < 1100 else fighter(), n=4000)
env.run(M["1"])
check("own move, hit 560-1059, down, hit 1100-1599 (1,000 hit frames): next pick at 1600, no cap",
      env._state.frame == 1600 and env.act_wait_caps == 0 and env.act_stun_waits == 2,
      (env._state.frame, env.act_wait_caps, env.act_stun_waits))
# a pick that stops at once still takes a frame (so the policy cannot spin in place); a hit
# landing on that frame is waited out too (diag7: oki_hf with nobody down, then the next pick
# made on the first frame of a hit)
env, pad = new_env(lambda f: fighter(action=0x4600) if 501 <= f < 530 else fighter())
out = env.run(M["oki_hf"])
check("oki_hf with him standing (stops at once), hit 501-529: the pick's one frame, then the hit "
      "blocked out, next pick at 530",
      env._state.frame == 530 and not env.helpless() and out.frames >= 1,
      (env._state.frame, out.frames))
env, pad = new_env()
out = env.run(M["oki_hf"])
check("oki_hf with him standing, nobody hits: one frame, next pick at 501", env._state.frame == 501
      and out.frames == 1, (env._state.frame, out.frames))

# 4. fresh first direction (C) ----------------------------------------------------------
for prev, held, name in (("crouch", D, "fireball"), ("block", D, "teleport"), ("walk_b", B, "spear"),
                         ("d1", D, "hellfire"), ("block", D, "ex_flame_aura")):
    env, pad = new_env()
    env.run(M[prev])
    n0 = len(pad.sets)
    env.run(M[name])
    got = [(d, b) for _, d, b in pad.sets[n0:n0 + 3]]
    check(f"{prev}, then {name}: one neutral frame, then its first direction pressed fresh",
          got[0] == (0, 0) and got[1][0] == held and got[2][0] == held and env.fresh_dirs == 1, got)
for prev in ("wait", "walk_f", "1"):
    env, pad = new_env()
    env.run(M[prev])
    n0 = len(pad.sets)
    env.run(M["fireball"])
    got = [(d, b) for _, d, b in pad.sets[n0:n0 + 1]]
    check(f"{prev}, then fireball: nothing held, no extra frame", got == [(D, 0)] and env.fresh_dirs == 0, got)
calls = []
env, _ = new_env()
env._prev_d = 0
env._fresh_motion(route_steps("~d,b,4"), 0, lambda d, b: calls.append((d, b)))
env._prev_d = D
env._fresh_motion(route_steps("~b,f,1"), 0, lambda d, b: calls.append((d, b)))
check("_fresh_motion: nothing held, or another direction held: no frame", calls == [], calls)
env._prev_d = B
env._fresh_motion(route_steps("~b,f,?1"), 0, lambda d, b: calls.append((d, b)))
check("_fresh_motion: back held, then the ~b,f,?1 hold form: one frame", calls == [(0, 0)], calls)

ms = Env._motion_start
check("_motion_start: the specials (Fire Ball, Teleport, Spear, Takedown, Flame Aura, EX Hell Fire)",
      all(ms(M[n].steps, 0) for n in ("fireball", "teleport", "spear", "takedown", "flame_aura", "ex_hellfire")))
check("_motion_start: not b3, f4, d1, crouch, walk_b, dash_f, jump_b, run",
      not any(ms(M[n].steps, 0) for n in ("b3", "f4", "d1", "crouch", "walk_b", "dash_f", "jump_b"))
      and not ms(route_steps("run8"), 0))
check("_motion_start: b then b+3 (one direction twice) is a normal", not ms(route_steps("~b,3"), 0))
check("_motion_start: the hold form ~b,f,?1 (button three steps on)", ms(route_steps("~b,f,?1"), 0))
# 12-15: the down double tap (Bo' Rai Cho's Sumo Stomp d,d,4): out of a crouch-block the game read one d and gave d+4
BRC = {m.name: m for m in action_set("char_boraichodlc_a", "Dragon Breath")}
check("_motion_start: the down double tap (Sumo Stomp, EX Sumo Stomp)",
      ms(BRC["sumo_stomp"].steps, 0) and ms(BRC["ex_sumo_stomp"].steps, 0))
check("_motion_start: Bo' Rai Cho's d,b and b,f specials still, not his crouch, d1, d4, dash_f",
      all(ms(BRC[n].steps, 0) for n in ("gas", "tumble_kicks", "belly_bash", "up_fire_spit", "fire_spit"))
      and not any(ms(BRC[n].steps, 0) for n in ("crouch", "d1", "d4", "dash_f", "dash_b")))
for prev, name in (("crouch", "sumo_stomp"), ("block_low", "ex_sumo_stomp"), ("d1", "sumo_stomp")):
    env, pad = new_env()
    env.run(BRC[prev])
    n0 = len(pad.sets)
    env.run(BRC[name])
    got = [(d, b) for _, d, b in pad.sets[n0:n0 + 6]]
    check(f"{prev}, then {name}: one neutral frame, then d, neutral, d with the kick",
          got[0] == (0, 0) and got[1][0] == D and got[2][0] == D and got[3][0] == 0 and got[5][0] == D
          and got[5][1] & BK and env.fresh_dirs == 1, got)
for prev in ("wait", "walk_f", "1"):
    env, pad = new_env()
    env.run(BRC[prev])
    n0 = len(pad.sets)
    env.run(BRC["sumo_stomp"])
    got = [(d, b) for _, d, b in pad.sets[n0:n0 + 1]]
    check(f"{prev}, then sumo_stomp: nothing held, no extra frame", got == [(D, 0)] and env.fresh_dirs == 0, got)

# 5. doomed cancels (G) ---------------------------------------------------------------
H21, H4T, H1 = hash_of("SC_ATTACK2_1"), hash_of("SC_ATTACK4TOWARDS"), hash_of("SC_ATTACK1")


def doomed(spec, h, ago, delay=0, contact_h=None):
    env, _ = new_env(lambda f: fighter(action=0x5203, move_hash=h), net_delay=delay)
    env.next_frame()
    steps = route_steps(spec)
    i = next(k for k, st in enumerate(steps) if st.until_hit)
    if ago is not None:
        env._contact = (env._mono - ago, h if contact_h is None else contact_h)
    return env._cancel_doomed(steps, i, steps[i])


check("2,1~aura confirmed off the 1's own hit (window 5): d,b + landing = +5 on the contact row (in time), "
      "+6 a row later (doomed)", not doomed("2,1 ?24 ~d,b,4", H21, 0) and doomed("2,1 ?24 ~d,b,4", H21, 1)
      and doomed("2,1 ?24 ~d,b,4", H21, 2))
check("... confirmed off the 2 (an earlier hit; now in the 1): not doomed",
      not doomed("2,1 ?24 ~d,b,4", H21, 2, contact_h=H1))
check("... no contact seen: not doomed", not doomed("2,1 ?24 ~d,b,4", H21, None))
check("f+4 (window 14), contact 3 ago: +8 (delay 0), +11 (delay 3) -> in time",
      not doomed("f+4 ?30 ~d,b,4", H4T, 3) and not doomed("f+4 ?30 ~d,b,4", H4T, 3, delay=3))
check("f+4, delay 3: contact 6 ago +14 in time, 7 ago +15 doomed",
      not doomed("f+4 ?30 ~d,b,4", H4T, 6, delay=3) and doomed("f+4 ?30 ~d,b,4", H4T, 7, delay=3))
check("f+4 ~b,f,?1 (hold form: the button next), delay 3: contact 10 ago +14 in time, 11 ago +15 doomed",
      not doomed("f+4 ~b,f,?1", H4T, 10, delay=3) and doomed("f+4 ~b,f,?1", H4T, 11, delay=3))
check("the windows re-measured 12-05 at every frame (cancel_lab.py): 1,2,3 5, 2,1 5, b+1,2 5, f+4 14, "
      "b+3 6, b+1 4 (12-06 b1 lab); 2,1 on block 6; no 2,1,4 entry (cause X)",
      Env.CANCEL_WINDOW == {"SC_ATTACK1_2_3": 5, "SC_ATTACK2_1": 5, "SC_ATTACK1AWAY_2": 5,
                            "SC_ATTACK4TOWARDS": 14, "SC_ATTACK3AWAY": 6, "SC_ATTACK1AWAY": 4}
      and Env.CANCEL_WINDOW_BLOCK == {"SC_ATTACK2_1": 6})
H214 = hash_of("SC_ATTACK2_1_4")
check("cause X: the aura tail's 2,1,4 ~tele confirmed off the 4's own hit is never doomed "
      "(the teleport starts 19-20 frames after the 4's first contact), at delay 0 and 3",
      not any(doomed("2,1,4 w24 ?24 ~d,b,3", H214, ago, delay=dl) for ago in (0, 1, 5, 12) for dl in (0, 3)))
check("a move with no cancel window known (plain 1): never doomed", not doomed("1 ?24 ~d,b,4", H1, 9))
env, _ = new_env()
env._contact = (env._mono, H21)
env.sync()
check("sync() forgets the last contact", env._contact is None)

# block-confirmed cancels (12-05 diag9): 2,1~fbc waits for a block (?b24) and then plays the
# fireball cancel; on a hit it plays its aura route instead. Both now ask _cancel_doomed.
# The bot's 2 (H2) 505-514, its 1 (H21) 515-569; the opponent's contact and state by case.
H2 = hash_of("SC_ATTACK2")


class Both(Script):
    def __init__(self, me, opp, n=3000):
        super().__init__(me, n)
        self.opp = opp

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=self.me(self.f), p2=self.opp(self.f))


def fbc_case(contact, opp_state, delay=3):
    def me(f):
        if 505 <= f < 515:
            return fighter(action=0x5203, move_hash=H2)
        if 515 <= f < 570:
            return fighter(action=0x5203, move_hash=H21)
        return fighter()

    def opp(f):
        if f < contact:
            return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=300.0, z=0.0,
                           action=0x0000, flags=0, phase=0, move_hash=0)
        return Fighter(name=SC, life=0.99, meter=0.0, stamina=100.0, x=0.0, y=300.0, z=0.0,
                       action=opp_state if f < contact + 30 else 0x0000, flags=0, phase=0, move_hash=0)

    pad = RecPad()
    env = Env(Both(me, opp), pad, net_delay=delay)
    pad.env = env
    env._sensory = FakeSens(570, 515)    # the 1 recovers at 570 (the act wait asks)
    env.sync()
    env.next_frame()
    out = env.run(M["2,1~fbc"])
    late = [x for x in pad.sets if x[0] is not None and x[0] >= contact and x[2] & (FP | BK)]
    return env, out, late


env, out, late = fbc_case(532, 0x4A00)
check("2,1~fbc, the 2 whiffed and the 1 blocked at 532 (confirmed 533, delay 3): the fireball would land "
      "at +9 (block window 6) -> dropped, no 1 or 4 after contact, counted (confirm_late)",
      out.aborted and not late and env.confirm_late == 1 and env.block_confirms == 0,
      (out.aborted, late[:2], env.confirm_late, env.block_confirms))
env, out, late = fbc_case(511, 0x4A00)
check("... the 2 blocked at 511 (contact by the 2, the confirm then in the 1): not doomed, the fireball "
      "cancel plays (1 pressed)", env.confirm_late == 0 and env.block_confirms == 1
      and any(x[2] & FP for x in late), (env.confirm_late, env.block_confirms, late[:2]))
env, out, late = fbc_case(532, 0x4600, delay=0)
check("2,1~fbc, the 1 hit at 532 (delay 0): the aura route's Burner would land at +6 (hit window 5) -> "
      "dropped before the hit branch", out.aborted and env.confirm_late == 1 and env.hit_branches == 0
      and not any(x[2] & BK for x in late), (out.aborted, env.confirm_late, env.hit_branches, late[:2]))
env, out, late = fbc_case(511, 0x4600)
check("... the 2 hit at 511 (contact by the 2): the hit branch plays, its Burner pressed (4)",
      env.hit_branches == 1 and env.confirm_late == 0 and any(x[2] & BK for x in late),
      (env.hit_branches, env.confirm_late, late[:2]))

# teleport recovery (12-05 diag7-diag10, tools/tele_lab.py): the game AI's record says the
# teleport recovers 35 frames from its start on a hit, 53 on a whiff. A late contact (a running or
# attacking opponent) put the real end at contact + 14-15, and whiffs ran up to 80 frames, so the
# record let the next press go into the recovery. The bot's teleport from 500; link_lead 2.
# the move's own hash (key SC_Teleport); hash_of would find a script function of that name first
TELE, TELE_EX = (next(h for h, e in movedata._hashes(SC).items() if e.get("key") == k)
                 for k in ("SC_Teleport", "SC_TeleportEX"))


class FakeTele:
    """The game's record of the teleport: started 500, a hit from `contact` on."""

    def __init__(self, contact):
        self.contact, self.calls = contact, 0

    def recovery(self, idx, now):
        self.calls += 1
        hit = self.contact is not None and now >= self.contact
        return SimpleNamespace(left=max(0, 500 + (35 if hit else 53) - now), started=500,
                               reached=1 if hit else 0)

    def land_in(self, idx):
        return None


def tele_case(contact, end):
    def me(f):
        return fighter(action=0x5200, move_hash=TELE) if 500 <= f < end else fighter()

    def opp(f):
        hit = contact is not None and f >= contact
        return Fighter(name=SC, life=0.95 if hit else 1.0, meter=0.0, stamina=100.0, x=0.0, y=300.0, z=0.0,
                       action=0x4600 if hit else 0x0000, flags=0, phase=0, move_hash=0)

    pad = RecPad()
    env = Env(Both(me, opp), pad, link_lead=2)
    pad.env = env
    env._sensory = FakeTele(contact)
    env.sync()
    env.next_frame()
    env.run(M["wait"])
    return env


env = tele_case(531, 546)
check("teleport hit with a late contact (531, free at 546): the record says free at 535, the env counts "
      "contact + 14 and lets go at 543, not 533", env._state.frame == 543 and env.act_early == 1,
      (env._state.frame, env.act_early))
env = tele_case(520, 535)
check("teleport hit with the usual contact (520, free at 535): lets go at 533 as the record says",
      env._state.frame == 533 and env.act_early == 1, (env._state.frame, env.act_early))
env = tele_case(None, 560)
check("teleport whiff (free at 560): the record (free at 553) is not trusted, waits to 560",
      env._state.frame == 560 and env.act_early == 0, (env._state.frame, env.act_early))
check("Env._teleport_hashes: the plain teleport only (not the EX one)",
      Env._teleport_hashes(env, SC) == frozenset({TELE}) and TELE_EX not in Env._teleport_hashes(env, SC))

# 6. meter mask (B) -------------------------------------------------------------------
EX1 = {"ex_spear", "ex_teleport", "ex_fireball", "ex_hellfire", "ex_flame_aura", "R_aura_f4_ex"}
check("ex_presses: the five EX specials and R_aura_f4_ex need one bar, R_aura_f4_ex2 two, nothing else",
      {m.name: PolicyBot.ex_presses(m.steps) for m in MACROS if PolicyBot.ex_presses(m.steps)}
      == {**{n: 1 for n in EX1}, "R_aura_f4_ex2": 2})
check("ex_presses: the FBC's run (f+1+block, 1 held from the fireball) is no EX",
      PolicyBot.ex_presses(M["fbc"].steps) == 0 and PolicyBot.ex_presses(route_steps("fbc6.8")) == 0)
check("ex_presses: a hit branch ends the macro (the larger path counts, not both)",
      PolicyBot.ex_presses(route_steps("2,1 ?b24[~d,b,4+bl] ~d,b,1+bl")) == 1
      and PolicyBot.ex_presses(route_steps("~d,b,4+bl ?b24[~d,b,1+bl]")) == 2)
check("ex_presses: a choice counts its most", PolicyBot.ex_presses(route_steps("[2,1|~d,b,1+bl]")) == 1)
bot = PolicyBot(MACROS, policy=None)
# 12-05 diag6: one bar reads 0.333329 (EX came out); 0.333205 and 0.332667 gave the plain
# Hell Fire; two bars read 0.666663
for meter, want in ((0.0, EX1 | {"R_aura_f4_ex2"}), (0.30, EX1 | {"R_aura_f4_ex2"}),
                    (0.332667, EX1 | {"R_aura_f4_ex2"}), (0.333205, EX1 | {"R_aura_f4_ex2"}),
                    (0.333329, {"R_aura_f4_ex2"}), (1 / 3, {"R_aura_f4_ex2"}), (0.66, {"R_aura_f4_ex2"}),
                    (0.666410, {"R_aura_f4_ex2"}), (0.666663, set()), (2 / 3, set()), (1.0, set())):
    m = bot.meter_mask(fighter(meter=meter))
    out = set() if m is None else {NAMES[i] for i in np.flatnonzero(~m)}
    check(f"meter {meter:.2f}: ruled out {sorted(out) if len(out) < 3 else str(len(out)) + ' EX moves'}",
          out == want, sorted(out))


class Prefers:
    def __init__(self, first):
        self.first = first

    def q(self, obs):
        q = np.zeros(len(MACROS))
        q[NAMES.index(self.first)] = 2.0
        q[NAMES.index("wait")] = 1.0
        return q


me = fighter(meter=0.2)
fake = SimpleNamespace(seen=lambda: (me, fighter(y=100.0)), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0, net_delay=0)
bot = PolicyBot(MACROS, policy=Prefers("ex_teleport"))
pick = NAMES[bot.act(fake)]
check("act(): EX Teleport wanted at 0.2 meter -> its next choice, counted", pick == "wait"
      and (bot.masked_meter, bot.masked_top) == (1, 1), (pick, bot.masked_meter, bot.masked_top))
me = fighter(meter=0.4)
check("act(): ... at 0.4 meter -> EX Teleport", NAMES[bot.act(fake)] == "ex_teleport")

# 6a. stamina (12-05 lab: runs and back dashes need 50, a forward dash none) ------------
check("needs_stamina: dash_b, run and R_123 (its run after the teleport); nothing else",
      {m.name for m in MACROS if Env.needs_stamina(m.steps)} == {"dash_b", "run", "R_123"},
      sorted(m.name for m in MACROS if Env.needs_stamina(m.steps)))
bot = PolicyBot(MACROS, policy=None)
for stam, masked in ((0.0, True), (49.0, True), (49.9, True), (50.0, False), (100.0, False)):
    mk = bot.stamina_mask(fighter(stamina=stam))
    got = set() if mk is None else {NAMES[i] for i in np.flatnonzero(~mk)}
    check(f"stamina {stam}: ruled out {sorted(got)}", got == ({"dash_b", "run", "R_123"} if masked else set()))
me = fighter(stamina=30.0, meter=1.0)
fake = SimpleNamespace(seen=lambda: (me, fighter(y=100.0)), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0, net_delay=0)
bot = PolicyBot(MACROS, policy=Prefers("dash_b"))
pick = NAMES[bot.act(fake)]
check("act(): back dash wanted at 30 stamina -> its next choice, counted", pick == "wait"
      and (bot.masked_stamina, bot.masked_top) == (1, 1), (pick, bot.masked_stamina, bot.masked_top))
me = fighter(stamina=60.0, meter=1.0)
check("act(): ... at 60 stamina -> the back dash", NAMES[bot.act(fake)] == "dash_b")
for name, side in (("dash_b", B), ("run", F)):
    env, pad = new_env(lambda f: fighter(stamina=40.0))
    out = env.run(M[name])
    check(f"env: {name} at 40 stamina is dropped at its start (nothing pressed), counted",
          out.aborted and env.stamina_drops == 1 and not any(x[1] & side for x in pad.sets),
          (out.aborted, env.stamina_drops, pad.sets[:4]))
env, pad = new_env(lambda f: fighter(stamina=0.0))
out = env.run(M["dash_f"])
check("env: dash_f at 0 stamina plays (a forward dash needs none)",
      not out.aborted and env.stamina_drops == 0 and env.dash_taps == 1, (out.aborted, env.stamina_drops))
env, pad = new_env(lambda f: fighter(stamina=50.0))
out = env.run(M["dash_b"])
check("env: dash_b at 50 stamina plays", not out.aborted and env.stamina_drops == 0 and env.dash_taps == 1)

# 6c. sides: the bot crosses to the right of the opponent (y 300) at fight frame 503
crossed = lambda f: fighter(y=0.0) if f < 503 else fighter(y=400.0)     # noqa: E731
for delay, want in ((0, 0), (3, 3)):
    env, pad = new_env(crossed, net_delay=delay)
    env.run(M["walk_f"])
    flips = [x[1] for x in pad.sets if x[1]]
    check(f"walk_f across a side change, delay {delay}: {want} stick frames counted stale, one flip; "
          "forward follows the side it reads", env.facing_stale == want and env.facing_flips == 1
          and F in flips and B in flips, (env.facing_stale, env.facing_flips, pad.sets[:8]))

# 6b. dash taps --------------------------------------------------------------------------
for delay, want in ((0, 2), (3, 5)):
    env, pad = new_env(net_delay=delay)
    env.run(M["dash_f"])
    check(f"dash_f, delay {delay}: its second tap is a dash coming; the wait covers the 2 frames it shows late, "
          f"3 in a few ({want} frames, nothing pressed)", env.dash_taps == 1 and env.act_wait_frames == want
          and all(x[1:] == (0, 0) for x in pad.sets[-want:]), (env.dash_taps, env.act_wait_frames))
# a dash a frame later than most (diag9: dash_b, then R_aura_21_open's 2 went into it): the
# second tap set at s, net delay 3, the dash showing s+7 to s+26; the next pick's 2 waits it out
env, pad = new_env(net_delay=3)
env.run(M["dash_b"])
taps = [x[0] for i, x in enumerate(pad.sets) if x[1] == B and (i == 0 or pad.sets[i - 1][1] != B)]
s = taps[1]
for late, show in ((False, s + 6), (True, s + 7)):
    env, pad = new_env(lambda f, a=show: fighter(action=0x2011) if a <= f < a + 20 else fighter(), net_delay=3)
    env.run(M["dash_b"])
    n0 = len(pad.sets)
    env.run(M["2"])
    two = [x for x in pad.sets[n0:] if x[2] & BP]
    check(f"dash_b, its dash showing {'a frame late (s+7)' if late else 'as most do (s+6)'}, delay 3: the 2 "
          f"picked next is set only once the dash is over ({show + 20})",
          len(taps) >= 2 and bool(two) and two[0][0] >= show + 20, (s, show, two[:1]))
env, pad = new_env(lambda f: fighter(action=0x2010) if 507 <= f < 525 else fighter())
env.run(M["dash_f"])
check("dash_f, the dash showing 507-524: the next pick waits it out (525)", env._state.frame == 525,
      env._state.frame)


def walk_after(prev, mid=None, walk="walk_f"):
    env, pad = new_env()
    env.run(M[prev])
    if mid:
        env.run(M[mid])
    n0 = len(pad.sets)
    env.run(M[walk])
    return env, [x[1:] for x in pad.sets[n0:]]


env, got = walk_after("walk_f", "wait")
check("walk_f, wait, walk_f: the second walk is held to 14 frames after the first (no dash), then walks",
      env.walk_holds == 1 and env.walk_hold_frames == 2 and got[:2] == [(0, 0), (0, 0)]
      and got[2] == (F, 0) and env.dash_taps == 0, (env.walk_holds, env.walk_hold_frames, got[:4]))
env, got = walk_after("walk_b", "wait", "walk_b")
check("walk_b, wait, walk_b: the same backwards", env.walk_holds == 1 and got[2] == (B, 0) and env.dash_taps == 0,
      (env.walk_holds, got[:4]))
env, got = walk_after("walk_f")
check("walk_f, walk_f: forward held on (no new press), no hold", env.walk_holds == 0 and got[0] == (F, 0))
env, got = walk_after("f4")
check("f4, walk_f: f+4 is no tap (it had a button), no hold", env.walk_holds == 0 and got[0] == (F, 0))
env, got = walk_after("walk_b", "wait")
check("walk_b, wait, walk_f: another direction, no hold", env.walk_holds == 0 and got[0] == (F, 0))
env, _ = new_env()
env.run(M["walk_f"])
env.run(M["wait"])
env.sync()
env.run(M["walk_f"])
check("sync() between: the old tap is forgotten", env.walk_holds == 0)

DTAP = Macro("dtap", (mk_step("d", 1),))
M["dtap"] = DTAP
env, got = walk_after("walk_f", "dtap")
check("walk_f, a down tap, walk_f: forward out of down is a second tap -> held",
      env.walk_holds == 1 and env.dash_taps == 0, (env.walk_holds, env.dash_taps, got[:4]))
env, got = walk_after("walk_f", "walk_b")
check("walk_f, walk_b, walk_f: back called the forward tap off -> no hold", env.walk_holds == 0 and got[0] == (F, 0),
      (env.walk_holds, got[:2]))


# 12-05 lab: the game reads stick positions (Env.DASH_WINDOW)
def tap_count(spec):
    env, _ = new_env()
    env.run(Macro("t", tuple(mk_step(t.split(":")[0], int(t.split(":")[1])) for t in spec.split())))
    return env.dash_taps


for spec, want, what in (
        ("f:2 n:2 f:8", 1, "f2 n2 f8"),
        ("f:2 n:2 d:1 f:8", 1, "second tap out of down"),
        ("f:2 d:2 f:8", 1, "second tap out of down, no neutral between"),
        ("f:2 n:2 d+f:1 f:8", 1, "second tap out of down-forward"),
        ("b:2 n:2 d+b:1 b:8", 1, "second tap out of down-back (the stick to back alone)"),
        ("f:2 n:1 d:1 n:1 f:8", 1, "down between"),
        ("f:2 n:1 bl:1 n:1 f:8", 1, "block between"),
        ("f+bl:2 n:2 f:8", 1, "first tap with block"),
        ("f:2 n:2 b:1 f:8", 0, "second tap out of back"),
        ("f:2 n:1 b:1 n:1 f:8", 0, "back between"),
        ("f:2 n:1 d+b:1 n:1 f:8", 0, "down-back between"),
        ("f:2 n:2 b+bl:1 n:1 f:8", 0, "back+block between"),
        ("f:2 n:2 d+f:8", 0, "second tap with down held"),
        ("d:1 f:3 n:2 f:8", 0, "first tap out of down"),
        ("d+f:1 f:3 n:2 f:8", 0, "first tap out of down-forward"),
        ("f:20 b:3 n:2 b:8", 0, "back out of a forward walk, then back again")):
    got = tap_count(spec)
    check(f"dash taps: {what} -> {'a dash' if want else 'none'}", got == want, got)


def after(prev, nxt, me=None):
    env, pad = new_env(me)
    for m in prev:
        env.run(m if isinstance(m, Macro) else M[m])
    held = pad.sets[-1][1] if pad.sets else 0
    n0, f0, t0 = len(pad.sets), env.fresh_dirs, env.dash_taps
    env.run(M[nxt])
    return env, [x[1:] for x in pad.sets[n0:]], env.fresh_dirs - f0, env.dash_taps - t0, held


for prev, nxt, what in ((["crouch"], "dash_b", "crouch"), ([DTAP], "dash_f", "a down tap"),
                        (["walk_f"], "dash_b", "walk forward"), (["walk_b"], "dash_f", "walk back"),
                        (["walk_b"], "dash_b", "walk back (the same side)")):
    env, got, fr, dt, _ = after(prev, nxt)
    s_ = B if nxt == "dash_b" else F
    check(f"{what}, then {nxt}: one neutral frame first, then the taps; a dash coming",
          got[:7] == [(0, 0), (s_, 0), (s_, 0), (0, 0), (0, 0), (s_, 0), (s_, 0)] and fr == 1 and dt >= 1,
          (got[:8], fr, dt))
env, got, fr, dt, _ = after([], "dash_f")
check("standing, then dash_f: no extra frame", got[:2] == [(F, 0), (F, 0)] and fr == 0 and dt == 1, (got[:3], fr, dt))
env, got, fr, dt, held = after(["block"], "dash_f")
check(f"block (last frame's stick {held}), then dash_f: a neutral frame only if a direction was held",
      fr == (1 if held else 0) and dt == 1 and got[fr] == (F, 0), (got[:4], fr, dt))
env, got, fr, dt, _ = after(["crouch"], "run")
check("crouch, then run: a neutral frame before f2 n2 f+bl (its dash start)",
      fr == 1 and got[:4] == [(0, 0), (F, 0), (F, 0), (0, 0)] and got[5] == (F, BLOCK) and dt == 1, (got[:7], fr, dt))
env, got, fr, dt, _ = after([], "run", lambda f: fighter(action=0x2014) if f < 503 else fighter())
check("running, then run: no stop tap (it ends a run), no extra frame", env.run_stops == 0 and fr == 0, (got[:4], fr))
running = lambda f: fighter(action=0x2014) if f < 503 else fighter()     # noqa: E731
env, got, fr, dt, _ = after([], "dash_b", running)
k = next((i for i, x in enumerate(got) if x == (0, 0)), None)
check("running, then dash_b: down tapped out of the run, one neutral frame, then the taps (a dash)",
      env.run_stops == 1 and k is not None and all(x == (D, 0) for x in got[:k])
      and got[k:k + 7] == [(0, 0), (B, 0), (B, 0), (0, 0), (0, 0), (B, 0), (B, 0)] and fr == 1 and dt == 1,
      (got[:10], fr, dt))
check("_dash_start: dash_f / dash_b at 0, run at 1, R_123's run after its teleport at 12; nothing else",
      {m.name: [i for i in range(len(m.steps)) if Env._dash_start(m.steps, i)] for m in MACROS
       if any(Env._dash_start(m.steps, i) for i in range(len(m.steps)))}
      == {"dash_f": [0], "dash_b": [0], "run": [1], "R_123": [12]})

# run stop: picks that would run on as a run tap down first
check("_ends_run: wait, walks, jumps and dashes run on (tap down first); nothing else in the set",
      {m.name for m in MACROS if not Env._ends_run(m.steps)}
      == {"wait", "walk_f", "walk_b", "jump", "jump_f", "jump_b", "dash_f", "dash_b"},
      sorted(m.name for m in MACROS if not Env._ends_run(m.steps)))
check("_ends_run: spear / takedown (b,f then the button), b3, teleport, guard, run, throw, X-ray end it",
      all(Env._ends_run(M[n].steps) for n in ("spear", "takedown", "b3", "teleport", "block", "run", "throw",
                                               "xray", "fbc", "R_spear")))
check("_ends_run: 20 frames of nothing before the button: runs on meanwhile",
      not Env._ends_run(route_steps("w20 1")) and Env._ends_run(route_steps("?24 1")))
running = lambda f: fighter(action=0x2014) if f < 503 else fighter()     # noqa: E731
env, pad = new_env(running)
env.run(M["wait"])
check("running, then wait: down tapped until out of the run, then nothing",
      env.run_stops == 1 and [x[1:] for x in pad.sets[:3]] == [(D, 0), (D, 0), (D, 0)]
      and all(x[1:] == (0, 0) for x in pad.sets[3:]), [x[1:] for x in pad.sets[:5]])
env, pad = new_env(running)
env.run(M["spear"])
check("running, then the spear: no tap (its button ends the run)", env.run_stops == 0 and pad.sets[0][1:] == (B, 0),
      pad.sets[:2])

# press log air flag: kind 0x12 is the bot's own throw; online a press landing after landing is a ground move


def air_key(me, delay=0, land=None):
    env, _ = new_env(me, net_delay=delay)
    env._sensory = SimpleNamespace(recovery=lambda i, n: None, land_in=lambda i: land)
    env.run(Macro("t_air", (Step(frames=4), Step(frames=2, buttons=Btn.FP))))
    return env.press_log[-1][4]


jumping = lambda f: fighter(action=0x2005, z=50.0)          # noqa: E731
throwing = lambda f: fighter(action=0x1201)                  # noqa: E731
check("press log: a press in a jump wants an air attack", air_key(jumping).startswith("AIR_ATTACK"),
      air_key(jumping))
check("press log: a press while throwing (0x1201) is no air press", not air_key(throwing).startswith("AIR"),
      air_key(throwing))
# 12-05 diag6: a run bobs up to z 7.3 and the rise after a knockdown to 1.7; presses
# there were logged as air attacks (labels only)
running_up = lambda f: fighter(action=0x2014, z=5.0)       # noqa: E731
check("press log: a press in a run (0x2014, z 5) is no air press", not air_key(running_up).startswith("AIR"),
      air_key(running_up))
check("press log, delay 3: landing in 2 frames -> the press lands on the ground", not air_key(jumping, 3, 2.0)
      .startswith("AIR"), air_key(jumping, 3, 2.0))
check("press log, delay 3: landing in 9 frames -> still an air press", air_key(jumping, 3, 9.0)
      .startswith("AIR_ATTACK"), air_key(jumping, 3, 9.0))

# 6d. jumps (12-05 lab): a jump's state can show up to 3 frames after the up press lands
# (a back jump out of a crouch-block: crouch-out, standing, then 0x2006)


def jump_late(delay, land=546):
    """The jump_b macro's up press is set at 500 and lands at L = 501 + delay
    (a fake game takes it then). Crouch-block before L, crouch-out at L,
    standing L+1 and L+2, then the back jump: 0x2006 on the ground from L+3
    (the lab's worst case), in the air 3 frames later, landed at `land`."""
    L = 501 + delay

    def me(f):
        if f < L:
            return fighter(action=0x0B00)
        if f == L:
            return fighter(action=0x0100)
        if f < L + 3:
            return fighter()
        if f < L + 6:
            return fighter(action=0x2006)
        if f < land:
            return fighter(action=0x2007, z=40.0)
        return fighter()
    return me


# the plain jumps as they were before 12-06 (the policy's jump / jump_b now carry a
# jump attack when he is in reach, Step.a2a; these checks are about the jump itself)
PLAIN_JUMP = Macro("jump", (mk_step("u", 3), mk_step("n", 3)))
PLAIN_JUMP_B = Macro("jump_b", (mk_step("u+b", 3), mk_step("n", 3)))
for delay in (0, 3):
    env, pad = new_env(jump_late(delay), net_delay=delay)
    env._sensory = FakeSens(0, 0)        # (no landing estimate: the act wait waits for the ground)
    env.run(PLAIN_JUMP_B)
    end_jump = env._state.frame
    n0 = len(pad.sets)
    env.run(M["b2"])
    first = next((fr for fr, d, b in pad.sets[n0:] if b), None)
    check(f"delay {delay}: jump_b out of a crouch-block (jump state 3 frames after landing), then b2: b2 "
          "is pressed only after the landing (546), never into the jump start", first is not None
          and first >= 546, (end_jump, first, env.jump_waits))
    if delay == 3:
        check("... the frames from the landing to the jump showing are counted (jump_waits 3)",
              env.jump_waits == 3, env.jump_waits)
# the same with the old in_flight() (no jump rule): b2 went into the jump start (diag4)
env, pad = new_env(jump_late(3), net_delay=3)
env._sensory = FakeSens(0, 0)
env._jump_pending = lambda: False
env.run(PLAIN_JUMP_B)
n0 = len(pad.sets)
env.run(M["b2"])
first = next((fr for fr, d, b in pad.sets[n0:] if b), None)
check("(control: without the jump rule, b2 is pressed at 506, as the bot looked standing)", first == 506, first)

# a jump that never comes (the bot stays standing): in flight at most JUMP_SHOWS frames past landing
env, pad = new_env(lambda f: fighter(), net_delay=3)
t0 = env._mono
env.run(PLAIN_JUMP)
seen = env._state.frame
check(f"an up press with no jump: the wait gives up JUMP_SHOWS ({Env.JUMP_SHOWS}) frames past landing "
      "(net delay 3: 8 frames after the press)", not env.in_flight() and env._mono - t0 == 3 + 1 + Env.JUMP_SHOWS
      and env.jump_waits == Env.JUMP_SHOWS, (env._mono - t0, env.jump_waits, seen))

# a jump that shows on time (standing, forward): no extra wait
env, pad = new_env(lambda f: fighter(action=0x2004) if 501 <= f < 504 else
                   fighter(action=0x2005, z=50.0) if 504 <= f < 540 else fighter())
env.run(M["jump_f"])
check("delay 0, a forward jump that shows at once: jump_waits 0, next pick after the landing (540)",
      env.jump_waits == 0 and env._state.frame == 540, (env.jump_waits, env._state.frame))
check("the jump states: straight 0x200E/0x2009, forward 0x2004/0x2005, back 0x2006/0x2007",
      Env.JUMP_STATES == {0x200E, 0x2009, 0x2004, 0x2005, 0x2006, 0x2007}, sorted(Env.JUMP_STATES))

# 6e. Flame Aura (12-05 lab): no Burner while the last one burns (439 frames from its
# start); being hit or thrown ends it, a blocked hit does not
# the move table's entry (pFuncBurner): the hash the game shows on a Burner (diag, diag3, diag4:
# 76 of 76); a script function of the same name (0xdacf9f85) is another hash
AURA_H = next(h for h, e in movedata._hashes(SC).items() if e.get("key") == "SC_Burner_TRAIT2")
# 12-06: R_b3, R_spear and after_spear have their Burner only in {@aura ...|...}
# alternatives (the spear tail picks the no-aura one while it burns): never ruled out
AURA_MACROS = {"flame_aura", "ex_flame_aura", "2,1~fbc", "2,1~aura", "b+1,2~aura", "f+4~aura", "R_aura_21",
               "R_aura_b12", "R_aura_f4", "R_aura_21_open", "R_aura_f4_tight",
               "R_aura_21_tight", "R_aura_b12_tight", "R_aura_f4_ex", "R_aura_f4_ex2"}
got = {m.name: Env.aura_offsets(m.steps) for m in MACROS if Env.aura_offsets(m.steps)}
check("aura_offsets: the macros with a Burner (plain or EX, hit branches too) and its earliest button",
      set(got) == AURA_MACROS and got["flame_aura"] == [4] and got["R_aura_b12"] == [26]
      and "R_b3" not in got and got["2,1~fbc"] == [24], {k: v for k, v in got.items()})
# 12-09: with --string-watch on (actions.WATCH_FORMS) the two-hit starters' cancel is the first-direction
# confirm `~d,?b,4` (d 2, d held until the hit, then b+4): its button can come 2 frames after the motion
# starts (R_aura_b12 26 -> 24); the old form stays 4. Off, nothing changes.
import mkx.actions as _actions_mod
_actions_mod.WATCH_FORMS = True
try:
    got_w = {m.name: Env.aura_offsets(m.steps) for m in action_set(SC, "Hellfire") if Env.aura_offsets(m.steps)}
    spear_w = next(m for m in action_set(SC, "Hellfire") if m.name == "2,1~spear").steps
finally:
    _actions_mod.WATCH_FORMS = False
spear_o = next(m for m in action_set(SC, "Hellfire") if m.name == "2,1~spear").steps
check("WATCH_FORMS: the same Burner macros, the two-hit starters' button 2 frames sooner, f+4's as before; "
      "2,1~spear holds b for the 1's hit",
      set(got_w) == AURA_MACROS and got_w["R_aura_b12"] == [24] and got_w["R_aura_21"] == [got["R_aura_21"][0] - 2]
      and got_w["R_aura_f4"] == got["R_aura_f4"] and any(st.until_hit and st.hold for st in spear_w)
      and not any(st.until_hit and st.hold for st in spear_o),
      {k: (got.get(k), v) for k, v in got_w.items() if got.get(k) != v})
check("aura button: ~d,b,4 at 4, ~d,?b,4 at 2 (the hold may end at once), a plain d+4 none",
      Env.aura_offsets(route_steps("~d,b,4")) == [4] and Env.aura_offsets(route_steps("~d,?b,4")) == [2]
      and Env.aura_offsets(route_steps("d+4")) == [],
      (Env.aura_offsets(route_steps("~d,b,4")), Env.aura_offsets(route_steps("~d,?b,4"))))


def aura_me(start=510, end=580, then=None):
    """The bot does a Burner on [start, end), then stands (or then(f))."""
    def me(f):
        if start <= f < end:
            return fighter(action=0x5203, move_hash=AURA_H)
        if then is not None:
            r = then(f)
            if r is not None:
                return r
        return fighter()
    return me


env, pad = new_env(aura_me())
for _ in range(20):
    env.next_frame()                       # frame 520
check("Burner started at 510: at 520, aura_left = 439 - 10 (a button landing then gives b+4)",
      env.aura_left() == 429 and env.aura_left(lead=5) == 424, (env._state.frame, env.aura_left()))
while env._state.frame < 948:
    env.next_frame()
check("... at 948 (438 frames on) 1 left, at 949 (439 on) none: the next Burner can start",
      env.aura_left() == 1, env.aura_left())
env.next_frame()
check("... (949)", env.aura_left() == 0, env.aura_left())

env, pad = new_env(aura_me(then=lambda f: fighter(action=0x4600) if 600 <= f < 622 else None))
while env._state.frame < 600:
    env.next_frame()
check("hit at 600: after one frame of 0x4600 the aura still counts (a blocked hit looks the same)",
      env.aura_left() > 0, env.aura_left())
env.next_frame()
check("... a second frame of 0x4600 (a real hit): the aura is over", env.aura_left() == 0, env.aura_left())
env, pad = new_env(aura_me(then=lambda f: fighter(action=0x4600) if f == 600 else
                           fighter(action=0x4A00) if 601 <= f < 620 else None))
while env._state.frame < 630:
    env.next_frame()
check("blocked at 600 (one frame of 0x4600, then blockstun): the aura goes on",
      env.aura_left() == 439 - 120, env.aura_left())
env, pad = new_env(aura_me(then=lambda f: fighter(action=0x4600) if f == 600 else
                           fighter(action=0x4610) if 601 <= f < 700 else None))
while env._state.frame < 610:
    env.next_frame()
check("thrown at 600 (0x4600, then held 0x4610): the aura is over", env.aura_left() == 0, env.aura_left())


class NewFight(Script):
    """Fight frames jump back to 100 at 700 (a new fight): no aura carried over."""

    def frame(self):
        f = super().frame()
        return f

    def read(self):
        st = super().read()
        if self.f >= 700:
            return GameState(frame=self.f - 600, ticks=self.f, timer=99, p1=st.p1, p2=st.p2)
        return st


pad = RecPad()
env = Env(NewFight(aura_me()), pad)
pad.env = env
env.sync()
while env._state.frame < 650:
    env.next_frame()
before = env.aura_left()
while env.reader.f < 702:
    env.next_frame()
check("a new fight (the fight frame back from 699 to 100): the aura is forgotten",
      before > 0 and env.aura_left() == 0, (before, env.aura_left()))

# the mask: picks whose earliest Burner button would land inside the aura
bot = PolicyBot(MACROS, policy=None)
env, pad = new_env(aura_me())
for _ in range(20):
    env.next_frame()
ok = bot.aura_mask(env)
masked = {MACROS[i].name for i in np.flatnonzero(~ok)} if ok is not None else set()
check("aura burning (429 left): every macro with a Burner is ruled out, nothing else",
      masked == AURA_MACROS, sorted(masked ^ AURA_MACROS))
while env.aura_left(env.net_delay + 1) > 30:
    env.next_frame()
ok = bot.aura_mask(env)
masked = {MACROS[i].name for i in np.flatnonzero(~ok)} if ok is not None else set()
check("30 frames left: R_b3 / R_spear allowed (no Burner outside an @aura alternative), "
      "the early Burners not (flame_aura 4, R_aura_b12 26)", "R_b3" not in masked and "R_spear" not in masked
      and {"flame_aura", "R_aura_b12", "2,1~aura"} <= masked, sorted(masked))
while env.aura_left() > 0:
    env.next_frame()
check("aura over: nothing ruled out", bot.aura_mask(env) is None)
env, pad = new_env(aura_me())
for _ in range(20):
    env.next_frame()
bot.masked_aura = 0
picks = Counter(bot.act(env) for _ in range(300))
check("act() while the aura burns never picks one of them (random picks, 300 tries)",
      not any(MACROS[i].name in AURA_MACROS for i in picks), sorted(MACROS[i].name for i in picks)[:5])

# 6g. 12-06 route timing: a `w` right after a wait for something seen is cut by
# the net delay online (Step.obs_wait), so the next press lands on the frame it
# does offline; the jump-in table (Step.jump_in); the 1,2,3 conversion's run
check("`w` tokens are route waits (obs_wait); a run's neutral frames are not",
      route_steps("r w12 2")[1].obs_wait and not any(s_.obs_wait for s_ in route_steps("run6")))


def first_2(net_delay):
    env, pad = new_env(net_delay=net_delay)     # the bot free at once: `r` ends at once
    n0 = len(pad.sets)
    env.run(Macro("t_rw", route_steps("r w12 2")))
    return next(i for i, s_ in enumerate(pad.sets[n0:]) if s_[2] & int(Btn.BP))


check("r w12 2: online (delay 3) the 2 is set 3 frames sooner than offline (same game frame)",
      first_2(0) - first_2(3) == 3, (first_2(0), first_2(3)))
check("jin parses to the mid jump-in table; from 190 no air attack (no jump), 150 j2, 220 j1, 250 j2",
      route_steps("jin")[0].jump_in == "mid"
      and [next(a for top, a, t in Env.JUMP_IN["mid"] if g <= top) for g in (150, 190, 220, 250)]
      == ["j2", "", "j1", "j2"])
check("12-06 reach: 350 still j2, past Env.JUMP_REACH (356) no jump (no row: the step skips)",
      next((a for top, a, t in Env.JUMP_IN["mid"] if 350 <= top), "") == "j2"
      and next((a for top, a, t in Env.JUMP_IN["mid"] if 420 <= top), "") == "")
_ji = next(m for m in MACROS if m.name == "jump_f").steps[0].best
check("12-06 jump_f: every alternative that jumps at once is gap-capped (corner rows @g150 / @g356)",
      all(any(c_[0] == "g" for c_ in conds) for conds, alt in _ji if alt and getattr(alt[0], "up", False)),
      [(conds, getattr(alt[0], "up", None)) for conds, alt in _ji])
# 12-06 jump attacks off the plain jumps (Step.a2a, token a2a110): "jump" / "jump_b"
class Script2(Script):
    def __init__(self, me, opp, n=3000):
        super().__init__(me, n)
        self.opp = opp

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=self.me(self.f), p2=self.opp(self.f))


def new_env2(me, opp, **kw):
    pad = RecPad()
    env = Env(Script2(me, opp), pad, **kw)
    pad.env = env
    env.sync()
    env.next_frame()              # frame 500
    return env, pad


def bot_jump(f):                  # take-off 501-502, off the ground 503-540
    if 503 <= f <= 540:
        return fighter(action=0x2009, z=10.0 + 8 * min(f - 503, 540 - f))
    return fighter(action=0x200E if f in (501, 502) else 0x0000)


def his_jump(f):                  # his forward jump toward the bot: 300 away at 495, 5 a frame
    if 495 <= f <= 535:
        return fighter(action=0x2005, z=100.0, y=300.0 - 5 * (f - 495))
    return fighter(y=300.0 if f < 495 else 100.0)


def fk_frames(pad, n0):
    return [fr for fr, d, b in pad.sets[n0:] if b & FK]


def btn_frames(pad, n0, btn):
    return [fr for fr, d, b in pad.sets[n0:] if b & btn]


def his_jump_from(y0, last=545):     # his jump toward the bot, y0 away at 495, 5 a frame
    def f_(f):
        if 495 <= f <= last:
            return fighter(action=0x2005, z=100.0, y=y0 - 5.0 * (f - 495))
        return fighter(y=y0 if f < 495 else y0 - 5.0 * (last - 495))
    return f_


_J, _JB = M["jump"].steps, M["jump_b"].steps
check("jump is 'ju a2a110p j1 ?+40 land60 {@far140 spear}', jump_b 'jb a2a110 j3' (the policy's plain jumps)",
      [(s_.a2a, s_.a2a_punch, int(s_.buttons)) for s_ in _J[:3]] == [(0.0, False, 0), (110.0, True, 0), (0.0, False, FP)]
      and _J[3].until_hit and _J[3].fresh and _J[4].land_z == 60.0 and _J[5].best[0][0] == ("far140",)
      and [(s_.a2a, s_.a2a_punch, int(s_.buttons)) for s_ in _JB] == [(0.0, False, 0), (110.0, False, 0), (0.0, False, FK)]
      and _JB[0].back and _JB[0].up and _J[0].up and not _J[0].back)
check("route token a2a110p: a punch a2a step; a2a110 a kick one",
      [(s_.a2a, s_.a2a_punch) for s_ in route_steps("ju a2a110p j1") if s_.a2a] == [(110.0, True)]
      and [(s_.a2a, s_.a2a_punch) for s_ in route_steps("jb a2a95 j3") if s_.a2a] == [(95.0, False)])
for nd in (0, 3):
    # the punch: he is within 110 at its first active frame (press + delay + 10)
    env, pad = new_env2(bot_jump, his_jump, net_delay=nd)
    env._sensory = FakeSens(0, 0)
    n0 = len(pad.sets)
    env.run(M["jump"])
    got = btn_frames(pad, n0, FP)
    want = next(f for f in range(500, 540) if 300 - 5 * (f + nd + Env.A2A_LEAD_PUNCH - 495) <= 110)
    check(f"a2a punch, delay {nd}: air-to-air punch set when he will be in reach ({want})",
          bool(got) and got[0] == want and env.a2a_presses == 1 and not btn_frames(pad, n0, FK),
          (got[:2], env.a2a_presses))
    # the kick (jump_b): first active frame press + delay + 6
    env, pad = new_env2(bot_jump, his_jump, net_delay=nd)
    env._sensory = FakeSens(0, 0)
    n0 = len(pad.sets)
    env.run(M["jump_b"])
    got = btn_frames(pad, n0, FK)
    want = next(f for f in range(500, 540) if 300 - 5 * (f + nd + Env.A2A_LEAD - 495) <= 110)
    check(f"a2a kick (jump_b), delay {nd}: air-to-air kick set when he will be in reach ({want})",
          bool(got) and got[0] == want and env.a2a_presses == 1, (got[:2], env.a2a_presses))
    # the late guard: the last press that lands by A2A_AIR_LAST (33 frames after take-off)
    # goes out, one frame later it rides the jump out (no kick on the ground, a2a_late)
    for y0, ok in ((335, True), (340, False)):
        env, pad = new_env2(bot_jump, his_jump_from(y0), net_delay=nd)
        env._sensory = FakeSens(0, 0)
        n0 = len(pad.sets)
        env.run(M["jump_b"])
        got = btn_frames(pad, n0, FK)
        k_ = (got[0] - 502) if got else None          # frames up at the press (k 1 = 503)
        if ok:
            check(f"a2a late guard, delay {nd}: in reach when the kick lands 33 frames up: pressed (k {k_})",
                  bool(got) and k_ + 1 + nd == Env.A2A_AIR_LAST and env.a2a_presses == 1 and env.a2a_late == 0,
                  (got[:2], env.a2a_presses, env.a2a_late))
        else:
            sets_after = [fr for fr, d, b in pad.sets[n0:] if b]
            check(f"a2a late guard, delay {nd}: in reach one frame too late: no kick, rides out to the landing, a2a_late 1",
                  not got and env.a2a_late == 1 and env.a2a_presses == 0 and env.a2a_empty == 0
                  and not sets_after and env.reader.f >= 541, (got[:2], env.a2a_late, env.a2a_empty, env.reader.f))
env, pad = new_env2(bot_jump, lambda f: fighter(y=300.0))
n0 = len(pad.sets)
env.run(M["jump"])
check("a2a: him 300 away on the ground: no punch, an empty jump to the landing",
      not btn_frames(pad, n0, FP) and env.a2a_empty == 1 and env.a2a_presses == 0 and env.a2a_late == 0,
      (btn_frames(pad, n0, FP), env.a2a_empty, env.a2a_late))
for nd in (0, 3):
    env, pad = new_env2(bot_jump, lambda f: fighter(y=100.0), net_delay=nd)
    env._sensory = FakeSens(0, 0)
    n0 = len(pad.sets)
    env.run(M["jump"])
    got = btn_frames(pad, n0, FP)
    check(f"a2a punch, delay {nd}: him standing 100 away: the punch starts 25 frames up (press {503 + Env.A2A_GROUND_FROM_PUNCH - 1 - nd})",
          bool(got) and got[0] == 503 + Env.A2A_GROUND_FROM_PUNCH - 1 - nd, got[:2])
    env, pad = new_env2(bot_jump, lambda f: fighter(y=100.0), net_delay=nd)
    env._sensory = FakeSens(0, 0)
    n0 = len(pad.sets)
    env.run(M["jump_b"])
    got = btn_frames(pad, n0, FK)
    check(f"a2a kick, delay {nd}: him standing 100 away: the kick only once the bot has been up 18 frames",
          bool(got) and got[0] == 503 + Env.A2A_GROUND_FROM - 1 - nd, got[:2])
    # a standing target in reach from 26 frames up: punched then; from 27: no punch
    # (lab: 27 still hit, 28 whiffed on both a standing and a crouching dummy)
    env, pad = new_env2(bot_jump, lambda f: fighter(y=300.0 if f < 528 - nd else 100.0), net_delay=nd)
    env._sensory = FakeSens(0, 0)
    n0 = len(pad.sets)
    env.run(M["jump"])
    check(f"a2a punch, delay {nd}: him standing in reach from 26 frames up: punched at once ({528 - nd})",
          btn_frames(pad, n0, FP)[:1] == [528 - nd], btn_frames(pad, n0, FP)[:2])
    env, pad = new_env2(bot_jump, lambda f: fighter(y=300.0 if f < 529 - nd else 100.0), net_delay=nd)
    env._sensory = FakeSens(0, 0)
    n0 = len(pad.sets)
    env.run(M["jump"])
    check(f"a2a punch, delay {nd}: him standing in reach only from 27 frames up: no punch",
          not btn_frames(pad, n0, FP) and env.a2a_presses == 0, btn_frames(pad, n0, FP))
env, _ = new_env2(lambda f: fighter(y=0.0), lambda f: fighter(y=150.0))
env2, _ = new_env2(lambda f: fighter(y=0.0), lambda f: fighter(y=100.0))
check("@far140: gap 150 yes, gap 100 no", env._best_ok(("far140",), ()) and not env2._best_ok(("far140",), ()))


# 12-06 landing recovery (state.LANDING_LAG): it reads standing but presses are dropped
from mkx.state import LANDING_LAG  # noqa: E402
PADUP = 0x06C30F70
check("LANDING_LAG: PadUpAfterLand 8, JumpForwardAfterLand 8, JumpBackwardAfterLand 10",
      LANDING_LAG[PADUP] == 8 and LANDING_LAG[0x382CDC01] == 8 and LANDING_LAG[0x7858B7EB] == 10)
check("Fighter.free: standing in PadUpAfterLand no, standing yes",
      not fighter(move_hash=PADUP).free and fighter().free)
env, _ = new_env(lambda f: fighter(move_hash=PADUP))
check("env.free() / actionable() no in a landing recovery", not env.free() and not env.actionable())
for nd in (0, 3):
    # landing recovery on rows 500-507 (8 frames), free from 508: a press must land on 509 or later
    # (worstmm: 0 of 14 came out on the first free row). Seen at harness frame F, it lands on F + 1 + nd.
    me_ = (lambda f: fighter(move_hash=PADUP) if 500 <= f <= 507 else
           fighter(action=0x5200, z=30.0, move_hash=hash_of("UP_AIR_ATTACK_PUNCH")) if f < 500 else fighter())
    env, pad = new_env(me_, net_delay=nd)
    env.run(Macro("t_wait1", (mk_step("n", 1),)))
    n0 = len(pad.sets)
    env.run(M["3"])
    got = btn_frames(pad, n0, FK)
    check(f"landing recovery, delay {nd}: the next pick's press lands on the second free row (509)",
          bool(got) and got[0] + 1 + nd == 509, (got[:2], env.act_early))
    # after a hit the recovery shows for 1 frame: no long wait
    me_ = (lambda f: fighter(move_hash=PADUP) if f == 500 else
           fighter(action=0x5200, z=30.0, move_hash=hash_of("UP_AIR_ATTACK_PUNCH")) if f < 500 else fighter())
    env, pad = new_env(me_, net_delay=nd)
    env.run(Macro("t_wait1", (mk_step("n", 1),)))
    n0 = len(pad.sets)
    env.run(M["3"])
    got = btn_frames(pad, n0, FK)
    check(f"landing recovery after a hit (1 frame), delay {nd}: pressed as soon as free is seen ({got[:1]})",
          bool(got) and got[0] <= 502, got[:2])
env, _ = new_env(lambda f: fighter(move_hash=PADUP) if f >= 500 else fighter(action=0x5200, z=30.0))
for _ in range(3):
    env.next_frame()
check("_free_in in a landing recovery: its frames left after the row seen (8 - 1 - 3 = 4)",
      env._free_in() == 4, env._free_in())
env, _ = new_env(lambda f: fighter(action=0x5200, z=60.0, move_hash=hash_of("UP_AIR_ATTACK_PUNCH")))
env._sensory = FakeSens(0, 0)
check("_free_in in an air attack: None (it lands into a recovery unless it hit; no early press)",
      env._free_in() is None, env._free_in())


check("1,2,3 conversion: its run is an @s50 alternative (not masked at low stamina)",
      not Env.needs_stamina(M["1,2,3"].steps) if "M" in globals() else
      not Env.needs_stamina(next(m for m in MACROS if m.name == "1,2,3").steps))

# the env drops a macro at a Burner motion inside the aura (a reflex's route, or the mask's
# lower bound off): "3, then ~d,b,4" with no confirm
cancel = Macro("t_3_aura", route_steps("3 w5 ~d,b,4"))
env, pad = new_env(aura_me())
for _ in range(20):
    env.next_frame()
n0 = len(pad.sets)
env.run(cancel)
got = pad.sets[n0:]
check("aura burning: '3 w5 ~d,b,4' presses its 3, then stops at the motion (no d, no b+4): aura_drops 1",
      env.aura_drops == 1 and any(b == FK for _, d, b in got) and not any(b & BK for _, d, b in got)
      and not any(d == D for _, d, b in got[:12]), (env.aura_drops, got[:12]))
env, pad = new_env()
env.run(cancel)
check("no aura: the same macro plays its Burner motion", env.aura_drops == 0
      and any(b & BK for _, d, b in pad.sets), env.aura_drops)

# reflexes: aura_blocked() passes over a route whose Burner would land inside the aura
env, pad = new_env(aura_me())
for _ in range(20):
    env.next_frame()
check("aura_blocked: R_aura_21_tight (a recovery punish route) yes, b+3,2,f+2 / R_tele no",
      env.aura_blocked(M["R_aura_21_tight"]) and not env.aura_blocked(M["b+3,2,f+2"])
      and not env.aura_blocked(M["R_tele"]))
env, pad = new_env()
check("... and with no aura burning, R_aura_21_tight is fine", not env.aura_blocked(M["R_aura_21_tight"]))

# 6f. act wait through long moves of its own (12-05 diag5): the bot's landed throw is
# busy 181 frames, its X-ray 592-640; the old 150-frame cap let the next pick go in
# during them (lost)
THROW_H = 0xFB5F2494


def long_move(start, parts):
    """The bot does [(action, frames, hash), ...] from `start` on, then stands."""
    def me(f):
        t = start
        for a, n, h in parts:
            if t <= f < t + n:
                return fighter(action=a, move_hash=h)
            t += n
        return fighter()
    return me


THROW_PARTS = [(0x5200, 10, THROW_H), (0x1201, 171, hash_of("pFuncThrowAttack"))]
XRAY_PARTS = [(0x5200, 100, hash_of("SC_SUPERMOVE")), (0x4200, 514, hash_of("pFuncSupermoveHit"))]
for label, parts, total in (("throw", THROW_PARTS, 181), ("X-ray", XRAY_PARTS, 614)):
    for cap in (None, 150):
        env, pad = new_env(long_move(503, parts), n=4000)
        if cap:
            env.ACT_WAIT_MAX = cap
        env.run(M["throw"] if label == "throw" else M["xray"])
        end = env._state.frame
        if cap is None:
            check(f"own {label} ({total} frames from 503): the act wait waits it out, the next pick "
                  f"comes at {503 + total} or later", end >= 503 + total and env.act_wait_caps == 0,
                  (end, env.act_wait_caps))
        else:
            check(f"... control, the old cap 150: it gave up inside the {label} (act_wait_caps 1)",
                  end < 503 + total and env.act_wait_caps == 1, (end, env.act_wait_caps))
env, pad = new_env(long_move(503, [(0x1201, 3000, THROW_H)]), n=4000)
env.run(M["throw"])
check("a state that never ends: gives up after ACT_WAIT_MAX (900) frames, counted (act_wait_caps 1)",
      env.ACT_WAIT_MAX == 900 and env.act_wait_caps == 1 and 500 + 900 <= env._state.frame < 500 + 960,
      (env._state.frame, env.act_wait_caps))

# 6g. run start (12-05 diag6-diag8: 75 of 120 runs began with the bot hit, knocked down or
# getting up, and the first pick was made at once, so its presses were lost). Env.start_wait
# plays what follows a macro (stun wait, act wait) before the first decision.
def start_hit(f):
    if f < 530:
        return fighter(action=0x4600)        # hit from the first row
    if f < 550:
        return fighter(action=0x460D)        # knocked down
    if f < 559:
        return fighter(action=0x6202)        # get-up
    if f < 597:
        return fighter(action=0x2003)        # rise: can act
    return fighter()


env, pad = new_env(start_hit)
waited = env.start_wait()
attack = [x for x in pad.sets if x[2] & (FP | BP | FK | BK | int(Btn.THROW))]
hit_rows = [x for x in pad.sets if x[0] is not None and 500 <= x[0] < 529]
check("run start while hit, then down, get-up: start_wait() waits to the rise (559), "
      "blocking the hit (D+BLOCK), no attack pressed, counted",
      waited == 59 and env._state.frame == 559 and env.actionable() and not attack
      and hit_rows and all(x[1:] == (D, BLOCK) for x in hit_rows)
      and env.start_waits == 1 and env.start_wait_frames == 59 and not env.press_log,
      (waited, env._state.frame, attack[:2], hit_rows[:2], env.start_waits, env.start_wait_frames))
env, pad = new_env()
check("run start, able to act: start_wait() returns 0 at once (no frame, nothing set)",
      env.start_wait() == 0 and env._state.frame == 500 and not pad.sets and env.start_waits == 0,
      (env._state.frame, pad.sets[:2], env.start_waits))
env, pad = new_env(lambda f: fighter(action=0x460D) if f < 520 else
                   fighter(action=0x6202) if f < 529 else fighter())
check("run start lying down (0x460D to 520, get-up to 529): waits to 529 with nothing pressed",
      env.start_wait() == 29 and env._state.frame == 529
      and not [x for x in pad.sets if x[1] or x[2]], (env._state.frame, pad.sets[:3]))
# thrown at the start (he is in 0x12xx, the bot held in 0x4610 to 540): the escape presses
# are logged, but no decision owns them
class ThrownAtStart(Script):
    def read(self):
        if self.f < 540:
            return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(action=0x4610),
                             p2=fighter(action=0x1200, y=300.0))
        return super().read()


pad = RecPad()
env = Env(ThrownAtStart(), pad)
pad.env = env
env.sync()
env.next_frame()
env.start_wait()
esc = [x for x in pad.sets if x[2] & FP]
check("run start while thrown: escapes (1 pressed), waits it out (540), press log left empty "
      "for the first decision", bool(esc) and env._state.frame == 540 and not env.press_log,
      (esc[:1], env._state.frame, env.press_log[:2]))


class FirstPicks:
    """A stand-in bot: always 'wait', remembers the row of every pick."""

    def __init__(self):
        self.macros, self.rows = MACROS, []

    def act(self, env):
        self.rows.append(env._state.frame)
        return NAMES.index("wait")


from mkx.runner import run_bot  # noqa: E402

env, pad = new_env(start_hit)
bot = FirstPicks()
run_bot(env, bot, seconds=0.2)
check("run_bot: the first pick of a run is made at the rise (559), not on the first row (500)",
      bool(bot.rows) and bot.rows[0] == 559 and env.start_waits == 1, (bot.rows[:3], env.start_waits))
env, pad = new_env()
bot = FirstPicks()
run_bot(env, bot, seconds=0.2)
check("run_bot, able to act at the start: first pick on the first row (500)",
      bool(bot.rows) and bot.rows[0] == 500 and env.start_waits == 0, (bot.rows[:3], env.start_waits))


# wake-up guard (12-05 diag9: all 48 rises hit on rise+1..+3 had his attack already coming;
# Env.wake_guard): knocked down to 530, getting up to 539, rising 539-576; he attacks from 200
# away 520-544 (z 0, or 80 for a jump-in). The act wait guards only while he attacks.
def wake_case(guard, opp_z=0.0, attacking=True):
    def me(f):
        if f < 530:
            return fighter(action=0x460D)
        if f < 539:
            return fighter(action=0x6202)
        if f < 577:
            return fighter(action=0x2003)
        return fighter()

    def opp(f):
        act = 0x5200 if attacking and 520 <= f < 545 else 0x0000
        return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=200.0,
                       z=opp_z if act else 0.0, action=act, flags=0, phase=1 if act else 0, move_hash=0)

    pad = RecPad()
    env = Env(Both(me, opp), pad)
    env.wake_guard = guard
    pad.env = env
    env.sync()
    env.next_frame()
    env.start_wait()
    return env, pad


env, pad = wake_case(True)
early = [x for x in pad.sets if x[0] < 520]
held = [x for x in pad.sets if 520 <= x[0] < 539]
check("wake guard on: nothing pressed while he is not attacking (500-519), down+block while he is "
      "(520-538), the pick at the rise (539); 1 stretch, 19 frames",
      all(x[1:] == (0, 0) for x in early) and len(held) == 19 and all(x[1:] == (D, BLOCK) for x in held)
      and env._state.frame == 539 and env.wake_guards == 1 and env.wake_guard_frames == 19,
      (early[:1], held[:2], env._state.frame, env.wake_guards, env.wake_guard_frames))
env, pad = wake_case(True, opp_z=80.0)
held = [x for x in pad.sets if 520 <= x[0] < 539]
check("... his attack in the air (a jump-in, an overhead threat): standing block",
      held and all(x[1:] == (0, BLOCK) for x in held), held[:2])
env, pad = wake_case(True, attacking=False)
check("... nobody attacking: nothing pressed through the knockdown and get-up, no stretch counted",
      all(x[1:] == (0, 0) for x in pad.sets) and env.wake_guards == 0 and env._state.frame == 539,
      (pad.sets[:2], env.wake_guards))
env, pad = wake_case(False)
check("wake guard off (the default): nothing pressed even with his attack coming",
      all(x[1:] == (0, 0) for x in pad.sets) and env.wake_guards == 0 and not Env.wake_guard,
      (pad.sets[20:22], env.wake_guards))


# 7. lockstep read (K) ------------------------------------------------------------------


class Copy:
    """A gated game copy: it polls the pad once per frame, after the frame;
    with the lock on it waits there until ack reaches the frame it has done.
    The fight frame counter moves as the next frame's simulation starts, the
    fighters are written `lag` reads later (torn until then: life 0.5), and
    its next poll (polled) comes after that; for frames in `slow` the poll
    comes `slow_s` seconds after the counter moved (a hitch)."""

    def __init__(self, lag=3, start=500, slow=(), slow_s=0.045):
        self.F = self.P = start
        self.A, self.lock, self.lag, self.left = 0, False, lag, 0
        self.cur, self.took = (0, 0), {}
        self.slow, self.slow_s, self.t_move = set(slow), slow_s, 0.0

    def step(self):
        if self.P == self.F:
            if not self.lock or self.A >= self.P:
                self.F += 1
                self.took[self.F] = self.cur
                self.left, self.t_move = self.lag, time.perf_counter()
        elif self.F in self.slow:
            if time.perf_counter() - self.t_move >= self.slow_s:
                self.P = self.F
        else:
            self.left -= 1
            if self.left <= 0:
                self.P = self.F

    def frame(self):
        self.step()
        return self.F

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        torn = self.P < self.F and (self.F not in self.slow or time.perf_counter() - self.t_move < 0.003)
        return GameState(frame=self.F, ticks=self.F, timer=99, p1=fighter(life=0.5 if torn else 1.0),
                         p2=fighter(y=300.0))


class CopyPad:
    kind = "test"

    def __init__(self, copy):
        self.copy, self.sets, self.env = copy, [], None

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.copy.cur = (int(direction), int(buttons))
        self.sets.append((self.env._state.frame, int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def ack(self, f):
        self.copy.A = f

    def lockstep(self, on):
        self.copy.lock = bool(on)

    def polled(self):
        self.copy.step()
        return self.copy.P

    def tap(self, *a, **k):
        pass


def gated(copy):
    pad = CopyPad(copy)
    env = Env(copy, pad, lockstep=True)
    pad.env = env
    lives = [env.sync().p1.life]
    seq = Macro("t_seq", tuple(Step(frames=1, buttons=b) for b in (Btn.FP, Btn.NONE, Btn.BP, Btn.FK,
                                                                     Btn.NONE, Btn.BK, Btn.FP)))
    env.run(seq, on_frame=lambda s, d, b: lives.append(s.p1.life))
    for _ in range(5):
        lives.append(env.next_frame().p1.life)
    return env, pad, lives


copy = Copy()
env, pad, lives = gated(copy)
check("lockstep: no read delay (the gate replaces it)", env.read_delay is False)
check("lockstep: every frame read only once the copy polled at it (no torn read)",
      all(x == 1.0 for x in lives) and env.torn_waits > 0 and env.poll_timeouts == 0,
      (lives, env.torn_waits, env.poll_timeouts))
landed = [copy.took.get(fr + 1) == (d, b) for fr, d, b in pad.sets]
check("lockstep: each input set on frame f is the one the copy plays on f+1 (the first one too)",
      landed and all(landed) and pad.sets[0][0] == 500 and copy.took[501] == pad.sets[0][1:],
      [(fr, d, b, copy.took.get(fr + 1)) for fr, d, b in pad.sets][:4])
copy = Copy(slow={503})
env, pad, lives = gated(copy)
landed = [copy.took.get(fr + 1) == (d, b) for fr, d, b in pad.sets]
check("lockstep, a 45 ms hitch before one poll: one poll timeout (30 ms), inputs still land on f+1",
      env.poll_timeouts == 1 and all(landed), (env.poll_timeouts, landed))

# 8. read delay without the gate (online / 1x) -----------------------------------------


class Paced:
    """A 1x game without the gate: the counter moves every 1/60 s by the
    clock and the fighters are written 2 ms later (torn before)."""

    def __init__(self):
        self.t0 = time.perf_counter()

    def _now(self):
        dt = time.perf_counter() - self.t0
        f = 500 + int(dt * 60)
        return f, dt - (f - 500) / 60

    def frame(self):
        return self._now()[0]

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        f, since = self._now()
        return GameState(frame=f, ticks=f, timer=99, p1=fighter(life=0.5 if since < 0.002 else 1.0),
                         p2=fighter(y=300.0))


for rd in (True, False):
    env = Env(Paced(), RecPad(), read_delay=rd)
    env.sync()
    torn = [env.next_frame().p1.life < 1.0 for _ in range(45)]
    if rd:
        check("no gate, 1x: the read delay starts once the frame period is measured (~9 frames), then no "
              "torn read", not any(torn[15:]) and env.read_delays >= 25 and 0.013 < env._period < 0.020,
              (sum(torn[:15]), sum(torn[15:]), env.read_delays, round(env._period, 4)))
    else:
        check("no gate, 1x, read delay off: the fake tears as the game did (sanity)", sum(torn) >= 35,
              sum(torn))
env, _ = new_env()
for _ in range(200):
    env.next_frame()
check("frames faster than 10 ms apart (8x, fakes): no read delay", env.read_delays == 0 and env._period < 0.010,
      (env.read_delays, env._period))

# 12-06 X-ray enders (meter audit): @m3 three bars of meter, @h11 his life above
# 11%; the routes' teleport ending picks the X-ray only then (Env._best_ok)
for meter, life, want in ((1.0, 0.5, True), (0.66, 0.5, False), (1.0, 0.11, False), (1.0, 0.12, True)):
    env, pad = new_env2(lambda f, m=meter: fighter(meter=m), lambda f, l=life: fighter(life=l, y=300.0))
    check(f"@m3 @h11, meter {meter}, his life {life}: {want}", env._best_ok(("m3", "h11"), ()) == want)
XR = int(Btn.STANCE) | int(Btn.BLOCK)


def xray_alts(steps, out, outer=()):
    """(conditions, is the X-ray press) of every {...} alternative, nested ones
    too, each with the conditions of the alternatives it sits in."""
    for st in steps:
        for conds, alt in st.best or ():
            c = tuple(outer) + tuple(conds)
            out.append((c, bool(alt) and int(alt[0].buttons) & XR == XR))
            xray_alts(alt, out, c)
        if st.on_hit:
            xray_alts(st.on_hit, out, outer)
    return out


for nm in ("R_aura_f4_tight", "R_aura_21_tight", "f+4~aura", "2,1,4", "2,1,4~tele", "1,1,4", "3", "jump_f"):
    m = next(x for x in MACROS if x.name == nm)
    alts = xray_alts(m.steps, [])
    xr = [c for c, x in alts if x]
    check(f"{nm}: has an X-ray ender, only behind @m3 + @h", bool(xr) and all("m3" in c and any(k.startswith("h") for k in c) for c in xr),
          xr)


# cause AC (12-06 worstmm press audit): the 2,1 / b+1,2 / f+4 / 2 conversions confirm into
# {@aura ~d,b,4 ...|~b,f,1 ...}. The doomed-cancel check stopped at the {, so an aura off the 1's
# own hit (the 2 whiffed over a crouch) was pressed 9 frames past contact; it never came out and
# the route's next 2 read its d,b as Hell Fire (4 times in ~60 game minutes, plus 30 cancels after
# a hit that never came out). Now the check resolves the branch, and a route special that has not
# started by the next r / ready drops the rest.
check("doomed through {...}: 2,1 confirmed off the 1's own hit into {@aura ~d,b,4 r 2,1,4|~b,f,1}: "
      "in time on the contact row, doomed a row later",
      not doomed("2,1 w14 ?24 {@aura ~d,b,4 r 2,1,4|~b,f,1}", H21, 0)
      and doomed("2,1 w14 ?24 {@aura ~d,b,4 r 2,1,4|~b,f,1}", H21, 1))
for nm in ("2,1", "b+1,2", "f4"):
    m = M[nm]
    i = next(k for k, st in enumerate(m.steps) if st.until_hit)
    hh = {"2,1": H21, "b+1,2": hash_of("SC_ATTACK1AWAY_2"), "f4": H4T}[nm]
    late = {"2,1": 1, "b+1,2": 1, "f4": 7}[nm]
    env, _ = new_env(lambda f, hh=hh: fighter(action=0x5203, move_hash=hh), net_delay=3)
    env.next_frame()
    env._contact = (env._mono - late, hh)
    d_late = env._cancel_doomed(m.steps, i, m.steps[i])
    env._contact = (env._mono + 10, hh)     # contact still to come (a confirm off an earlier hit)
    d_early = env._cancel_doomed(m.steps, i, m.steps[i])
    check(f"the {nm} conversion (delay 3): its cancel {late} frames past its own contact is doomed, "
          f"one before contact is not", d_late and not d_early, (d_late, d_early))
check("doomed through [...]: every branch a cancel -> the quickest decides",
      doomed("2,1 ?24 [~d,b,4|~b,f,1]", H21, 1) and not doomed("2,1 ?24 [~d,b,4|~b,f,1]", H21, 0))
check("... a branch that is no cancel -> not doomed", not doomed("2,1 ?24 [~d,b,4|r 2]", H21, 1))
env, _ = new_env(lambda f: fighter(action=0x5203, move_hash=H21, meter=0.0))
env.next_frame()
env._contact = (env._mono - 1, H21)
st_ = route_steps("2,1 ?24 {@m1 r 2,1|~d,b,4}")
i_ = next(k for k, s_ in enumerate(st_) if s_.until_hit)
no_meter = env._cancel_doomed(st_, i_, st_[i_])
env, _ = new_env(lambda f: fighter(action=0x5203, move_hash=H21, meter=1.0))
env.next_frame()
env._contact = (env._mono - 1, H21)
with_meter = env._cancel_doomed(st_, i_, st_[i_])
check("{@m1 r 2,1|~d,b,4}: no bar -> the aura branch, doomed; a bar -> `r 2,1`, no cancel, not doomed",
      no_meter and not with_meter, (no_meter, with_meter))
check("route_steps marks the special's button: ~d,b,4 / ~b,f,1 / ~b,?f,1 / ~d,b,4+bl yes, ~b,3 (a normal) no",
      all(route_steps(t)[-1].special for t in ("~d,b,4", "~b,f,1", "~b,?f,1", "~d,b,4+bl"))
      and not route_steps("~b,3")[-1].special and not any(s_.special for s_ in route_steps("2,1 w14 ?24 r 2,1,4")))
BURNER = next(h for h, e in movedata._hashes(SC).items() if e.get("key") == "SC_Burner_TRAIT2")
check("_specials: Spear, Teleport, Flame Aura, Hell Fire in; 2,1 and b+3 out",
      all(next(h for h, e in movedata._hashes(SC).items() if e.get("key") == k) in Env._specials(new_env()[0], SC)
          for k in ("SC_Spear", "SC_Teleport", "SC_Burner_TRAIT2", "SC_HellFire_TRAIT2", "SC_TeleportEX"))
      and H21 not in Env._specials(new_env()[0], SC) and hash_of("SC_ATTACK3AWAY") not in Env._specials(new_env()[0], SC))


def aura_case(aura_from, delay=0):
    """2,1 hits at 511 (by the 2), the route presses ~d,b,4; the aura starts at aura_from
    (None: never; the 1 recovers at 570)."""
    def me(f):
        if 505 <= f < 515:
            return fighter(action=0x5203, move_hash=H2)
        if aura_from is not None and aura_from <= f < aura_from + 45:
            return fighter(action=0x5203, move_hash=BURNER)
        if 515 <= f < (570 if aura_from is None else aura_from):
            return fighter(action=0x5203, move_hash=H21)
        return fighter()

    def opp(f):
        hit = 511 <= f < 560
        return Fighter(name=SC, life=1.0 if f < 511 else 0.97, meter=0.0, stamina=100.0, x=0.0, y=300.0,
                       z=0.0, action=0x4600 if hit else 0x0000, flags=0, phase=0, move_hash=0)

    pad = RecPad()
    env = Env(Both(me, opp), pad, net_delay=delay)
    pad.env = env
    env._sensory = FakeSens(570 if aura_from is None else aura_from + 45, 515)
    env.sync()
    env.next_frame()
    out = env.run(Macro("t", route_steps("2,1 w14 ?24 ~d,b,4 r 2,1,4")))
    free_at = 570 if aura_from is None else aura_from + 45
    after = [x for x in pad.sets if x[0] is not None and x[0] >= free_at - 3 and x[2] & (FP | BP | FK | BK)]
    return env, out, after


for dl in (0, 3):
    env, out, after = aura_case(None, delay=dl)
    check(f"cause AC (delay {dl}): the aura never starts -> at the 1's end the rest is dropped "
          "(no 2 / 1 / 4 pressed; it would read d,b,2 = Hell Fire), counted",
          out.aborted and not after and env.cancel_fails == 1, (out.aborted, after[:3], env.cancel_fails))
    env, out, after = aura_case(535, delay=dl)
    check(f"... (delay {dl}) the aura starts at 535 -> the route goes on after it (2 pressed), nothing counted",
          not out.aborted and any(x[2] & BP for x in after) and env.cancel_fails == 0,
          (out.aborted, after[:3], env.cancel_fails))


# 12-06 one-frame confirm (flag lab, 16 starters): the first 0x46 frame confirms when the game's
# can-block flag is off on it; on (a blocked attack's one 0x4600 frame, or a low's hit) or unread
# (None) it takes two frames as before.
def hs_trace(cb1, a2=0x4600, cb2=False):
    def opp(f):
        if f < 503:
            a, cb, life = 0x0000, True, 1.0
        elif f == 503:
            a, cb, life = 0x4600, cb1, 0.97
        else:
            a, cb, life = a2, cb2, 0.97
        return Fighter(name=SC, life=life, meter=0.0, stamina=100.0, x=0.0, y=300.0, z=0.0,
                       action=a, flags=0, phase=0, move_hash=0, can_block=cb)
    pad = RecPad()
    env = Env(Both(lambda f: fighter(), opp), pad)
    pad.env = env
    env.sync()
    env.next_frame()
    seen = {}
    while env.feat.hist[-1].frame < 506:
        env.next_frame()
        seen[env.feat.hist[-1].frame] = env.opponent_in_hitstun()
    return seen


s_ = hs_trace(False)
check("one-frame confirm: 0x4600 with the can-block flag off -> confirmed on its first frame", s_[503] and s_[504], s_)
s_ = hs_trace(True, 0x4A00, True)
check("... a blocked attack's 0x4600 frame (flag on), then blockstun -> never", not any(s_.values()), s_)
s_ = hs_trace(None, 0x4600, None)
check("... flag unread (None) -> the second frame, as before", not s_[503] and s_[504], s_)
s_ = hs_trace(True, 0x4600, True)
check("... a low's hit (flag on, still 0x4600) -> the second frame", not s_[503] and s_[504], s_)
H1A = hash_of("SC_ATTACK1AWAY")
check("b+1 ~b,?f,1 (hold), delay 3: confirmed on the contact row = button at +4, in time; a row later "
      "(+5) doomed (CANCEL_WINDOW 4)",
      not doomed("b+1 ~b,?f,1", H1A, 0, delay=3) and doomed("b+1 ~b,?f,1", H1A, 1, delay=3))


def b1_case(cb, delay=3):
    """b1 = b+1 ~b,?f,1 then the spear: the bot's b+1 (H1A) 503-539, his contact at 516
    (0x4600, can-block flag `cb`)."""
    def me(f):
        return fighter(action=0x5200, move_hash=H1A) if 503 <= f < 540 else fighter()

    def opp(f):
        hit = 516 <= f < 545
        return Fighter(name=SC, life=1.0 if f < 516 else 0.97, meter=0.0, stamina=100.0, x=0.0, y=300.0,
                       z=0.0, action=0x4600 if hit else 0x0000, flags=0, phase=0, move_hash=0,
                       can_block=cb if hit else True)
    pad = RecPad()
    env = Env(Both(me, opp), pad, net_delay=delay)
    pad.env = env
    env._sensory = FakeSens(540, 503)
    env.sync()
    env.next_frame()
    n0 = len(pad.sets)
    out = env.run(M["b1"])
    fwd_fp = [fr for fr, d, b in pad.sets[n0:] if b & FP and d & F]
    return env, out, fwd_fp


env, out, fp_ = b1_case(False)
check("b1, delay 3, his hit at 516 with the flag off: f+1 set at 516 (lands 520 = contact +4, the "
      "lab's last frame that throws the spear), nothing dropped",
      fp_[:1] == [516] and env.confirm_late == 0, (fp_[:3], env.confirm_late, out.aborted))
env, out, fp_ = b1_case(None)
check("... flag unread: confirmed a frame later, the button would land at +5 -> dropped "
      "(no f+1, counted confirm_late)", not fp_ and env.confirm_late == 1 and out.aborted,
      (fp_[:3], env.confirm_late, out.aborted))


# 12-06 meter patch: MeterMatch writes between decisions; the next pick must see the written meter
env, pad = new_env(lambda f: fighter(meter=1.0))
env.next_frame()
before = env.feat.hist[-1]
env.patch_meter({0: 0.1, 1: 0.9})
me_, opp_ = env.seen()
check("patch_meter: the bot's and the enemy's meter in the last row (state, history, seen), the rest as read",
      me_.meter == 0.1 and opp_.meter == 0.9 and env.state.p1.meter == 0.1 and env.feat.hist[-1].p1.meter == 0.1
      and env.feat.hist[-1].frame == before.frame and env.feat.hist[-1].p1.y == before.p1.y
      and env.meter_patches == 1, (me_.meter, opp_.meter, env.feat.hist[-1].frame, before.frame))
bot = PolicyBot(MACROS, policy=Prefers("ex_teleport"))
pick = NAMES[bot.act(env)]
check("... and the pick right after a write that took the bar away: no EX Teleport (its next choice)",
      pick == "wait" and bot.masked_meter == 1, (pick, bot.masked_meter))
env.patch_meter({})
check("patch_meter({}): nothing changes", env.meter_patches == 1 and env.seen()[0].meter == 0.1)

print()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

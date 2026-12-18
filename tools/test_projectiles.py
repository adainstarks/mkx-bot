"""Checks for the anti-zoning rules (12-04 night) with fake game states: no
game needed.

    python tools/test_projectiles.py

1. projectiles.py: which moves count (the move table's long-active /
   negative-recovery throws, name matches, pFunc throws), what is left out
   (Hell Fire, throws, Sub-Zero's ice clone), flight times.
2. Env: a throw from range is tracked from the frame it is seen; the guard
   stays on after his animation ends, until it reaches the bot (a fresh hit
   or block) or the flight time is up; not from close; not when off; an
   overhead projectile makes the guard stand.
3. Passive steps crouch-block while it is out (walk_f), and `guard` does not
   end early while it is out.
4. Hell Fire is allowed against a throw from 200+ away (and not from closer,
   not against other moves, not with the rule off).
5. The projectile dodge: the teleport route plays instead of the pick when
   the projectile is far enough away and he stays busy long enough; once
   per projectile; not without dodgers, not with the rule off, not when the
   pick is itself a teleport or Hell Fire; inside passive moves too; the
   net delay raises both limits.
6. 12-09: with proj_guard_until the guard lasts at least a throw's measured
   latest arrival (Predator's discs: 80 + 6 frames); off by default; a
   contact still ends it.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from mkx import movedata, projectiles  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def hash_of(char, name):
    # by the name projectiles.py gives it (a linked row keeps its function name, 12-05)
    return next(h for h, e in movedata._hashes(char).items() if projectiles.move_name(e) == name)


LK, QC, SZ, SC, PR = "char_liukang_a", "char_quanchi_a", "char_subzero_a", "char_scorpion_a", "char_predator_a"
DF = hash_of(LK, "LK_DragonFire_TRAIT2")
DROP = hash_of(QC, "QC_SkullDrop")

# 1. the move set ---------------------------------------------------------------
t = projectiles.table(LK)
check("Liu Kang's Dragon Fire is a projectile, start-up 31", t.get(DF, (None,))[0] == 31, t.get(DF))
check("Liu Kang's low fireball script function counts",
      projectiles.is_projectile(LK, hash_of(LK, "pFuncDragonFireLow")))
check("Predator's low Plasma Shot counts (by name)",
      projectiles.is_projectile(PR, hash_of(PR, "PR_PlasmaShotLow_TRAIT3")))
check("Predator's Disc Throw counts (move table)", projectiles.is_projectile(PR, hash_of(PR, "PR_DiscThrow")))
check("Hell Fire does not (unblockable)",
      not projectiles.is_projectile(SC, hash_of(SC, "SC_HellFire_TRAIT2"))
      and not projectiles.is_projectile(SC, hash_of(SC, "SC_HellFireEX_TRAIT2")))
check("Sub-Zero's ice clone does not (stays put)",
      not projectiles.is_projectile(SZ, hash_of(SZ, "SZ_IceClone_TRAIT3")))
check("throws do not", not projectiles.is_projectile(LK, hash_of(LK, "pFuncThrowAttack")))
check("Quan Chi's sky drop counts, as an overhead", projectiles.table(QC).get(DROP, (0, ""))[1] == "overhead",
      projectiles.table(QC).get(DROP))
check("hash 0 / unknown character", not projectiles.is_projectile(LK, 0)
      and projectiles.table("char_nobody_a") == {})
check("flight: start-up + gap at 11/frame + 6", projectiles.flight(400, 31) == 73, projectiles.flight(400, 31))
check("flight: no start-up -> 20", projectiles.flight(220, None) == 46, projectiles.flight(220, None))
check("flight: capped at 110", projectiles.flight(1200, 57) == 110, projectiles.flight(1200, 57))


# 2. tracking ----------------------------------------------------------------------
def fighter(action=0x0000, y=0.0, move_hash=0, name=SC, z=0.0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=0, move_hash=move_hash)


class Script:
    """frame -> (bot, opponent). The opponent throws `move` at frame `at`,
    his animation lasting `anim` frames; the bot is in blockstun on the
    frames in `stun`."""

    def __init__(self, gap=400.0, move=DF, opp=LK, at=510, anim=30, stun=(), n=200):
        self.gap, self.move, self.opp, self.at, self.anim = gap, move, opp, at, anim
        self.stun, self.f, self.end, self.p = set(stun), 499, 500 + n, None

    def who(self, f):
        me = fighter(action=0x4B00 if f in self.stun else 0x0000, y=0.0)
        throwing = self.at <= f < self.at + self.anim
        opp = fighter(action=0x5200 if throwing else 0x0000, y=self.gap,
                      move_hash=self.move if throwing else 0, name=self.opp)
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


def env_at(script, frame, **kw):
    env = Env(script, RecPad(), **kw)
    env.sync()
    while env.state.frame < frame:
        env.next_frame()
    return env


s = Script(stun=range(560, 576))
env = env_at(s, 509)
check("before the throw: nothing out", not env.projectile_out() and not env.attack_coming())
env.next_frame()                                   # 510: throw starts
check("throw from 400 seen", env.projectile_out() and env.projectiles_seen == 1)
while env.state.frame < 545:
    env.next_frame()
check("his animation over (545), projectile still out", env.projectile_out(), env._proj_left)
check("attack_coming holds at 400 (beyond the 360 reflex range) only for it", env.attack_coming())
check("a mid projectile: crouch (no overhead)", not env.overhead_threat())
while env.state.frame < 560:
    env.next_frame()
check("blocked at 560: guard ends", not env.projectile_out())
check("contact counted, log (move, gap, given, frames to contact)",
      env.projectile_contacts == 1 and env.proj_log[-1] == ["LK_DragonFire_TRAIT2", 400, 73, 50],
      (env.projectile_contacts, env.proj_log))

env = env_at(Script(), 582)
check("no contact: still out 72 frames after the throw (582)", env.projectile_out(), env._proj_left)
env.next_frame()
check("... and over at 583 (73 frames)", not env.projectile_out(), env._proj_left)
check("no contact: none counted, log says -1", env.projectile_contacts == 0 and env.proj_log[-1][3] == -1,
      env.proj_log)

env = env_at(Script(gap=100.0), 530)
check("thrown from 100: not tracked (attack_coming's business)", env.projectiles_seen == 0)

env = env_at(Script(stun=list(range(505, 521)) + list(range(560, 570))), 540)
check("already in blockstun when thrown: that is no contact", env.projectile_out(), env._proj_left)
while env.state.frame < 560:
    env.next_frame()
check("a fresh block later is", not env.projectile_out() and env.projectile_contacts == 1)

env = env_at(Script(), 545, projectile_guard=False)
check("off: never tracked", not env.projectile_out() and env.projectiles_seen == 0 and not env.attack_coming())

env = env_at(Script(move=DROP, opp=QC, anim=20), 535)
check("overhead projectile, his animation over: stand", env.projectile_out() and env.overhead_threat())

# 3. passive steps and guard --------------------------------------------------------
macros = {m.name: m for m in action_set(SC, "Hellfire")}
env = env_at(Script(), 504)
env.pad.sets.clear()
env.run(macros["walk_f"])
check("walk_f with nothing out walks forward", env.pad.sets[:6] == [(int(Dir.RIGHT), 0)] * 6, env.pad.sets[:6])
env = env_at(Script(), 545)
env.pad.sets.clear()
env.run(macros["walk_f"])
check("walk_f while a projectile is out crouch-blocks",
      env.pad.sets[:6] == [(int(Dir.DOWN), int(Btn.BLOCK))] * 6, env.pad.sets[:6])
check("... counted", env.projectile_guards >= 6, env.projectile_guards)

env = env_at(Script(), 541)
out = env.run(macros["guard"])
check("guard after his animation, projectile out: full 30 frames", out.frames == 30, out.frames)
env = env_at(Script(), 541, projectile_guard=False)
out = env.run(macros["guard"])
check("guard with the rule off: ends once he is calm (7 frames)", out.frames == 7, out.frames)

# 4. Hell Fire against throws --------------------------------------------------------
names = list(macros)
bot = PolicyBot(list(macros.values()), policy=None)
hf = [names.index("hellfire"), names.index("ex_hellfire")]
me = fighter(y=0.0)
throw = fighter(action=0x5200, y=400.0, move_hash=DF, name=LK)
check("throw from 400: Hell Fire allowed", bot.hellfire_mask(throw, me) is None and bot.hellfire_throw_ok == 1)
close = fighter(action=0x5200, y=150.0, move_hash=DF, name=LK)
m = bot.hellfire_mask(close, me)
check("throw from 150: not", m is not None and not m[hf].any())
other = fighter(action=0x5200, y=400.0, move_hash=hash_of(LK, "pFuncThrowAttack"), name=LK)
m = bot.hellfire_mask(other, me)
check("another move from 400: not", m is not None and not m[hf].any())
after = fighter(action=0x0000, y=400.0, move_hash=0, name=LK)
m = bot.hellfire_mask(after, me)
check("his throw over (back in neutral): not", m is not None and not m[hf].any())
check("no `me` given (old callers): not", bot.hellfire_mask(throw) is not None)
bot.HELLFIRE_ON_THROWS = False
check("HELLFIRE_ON_THROWS off: not", bot.hellfire_mask(throw, me) is not None)
bot.HELLFIRE_ON_THROWS = True


class Policy:
    def q(self, obs):
        q = np.zeros(len(names))
        q[hf[1]] = 2.0
        q[names.index("wait")] = 1.0
        return q


import dataclasses as _dc  # noqa: E402
me = _dc.replace(me, meter=1.0 / 3.0)     # one bar: EX allowed (12-05 meter mask)
state = {"opp": throw}
fake = SimpleNamespace(seen=lambda: (me, state["opp"]), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0, net_delay=0)
bot = PolicyBot(list(macros.values()), policy=Policy())
check("act(): EX Hell Fire on his throw from 400", names[bot.act(fake)] == "ex_hellfire")
state["opp"] = after
check("act(): wait once he is back in neutral", names[bot.act(fake)] == "wait")



# 5. projectile dodge ------------------------------------------------------------------
class FakeSensory:
    """The game AI's record: the opponent (idx 1) is busy `left` more frames."""

    def __init__(self, left=40, since=5):
        self.left, self.since = left, since

    def recovery(self, idx, now):
        if idx != 1:
            return None
        return SimpleNamespace(left=self.left, since=self.since, props=None, move=1, started=0)

    def land_in(self, idx):
        return None


def dodge_env(script, frame, left=40, dodgers=True, **kw):
    env = env_at(script, frame, **kw)
    env._sensory = FakeSensory(left=left)
    env.dodgers = [macros["R_tele"]] if dodgers else []
    env.pad.sets.clear()
    return env


TELE_START = [(int(Dir.DOWN), 0)] * 2               # ~d,b,3 begins with d (no block)
env = dodge_env(Script(), 511)                      # thrown at 510 from 400 (start-up 31)
env.run(macros["walk_f"])
check("dodge: walk_f picked with Dragon Fire out from 400 -> teleport input",
      env.pad.sets[:2] == TELE_START and env.proj_dodges == 1, (env.pad.sets[:4], env.proj_dodges))
check("dodge: logged (projectile, arrival, gap, his busy frames, macro)",
      env.int_log and env.int_log[-1][0] == "projectile" and env.int_log[-1][2] == 400
      and env.int_log[-1][3] == 40 and env.int_log[-1][4] == "R_tele", env.int_log[-1:])
n = len(env.pad.sets)
env.pad.sets.clear()
if env.projectile_out():
    env.run(macros["walk_f"])
    check("dodge: once per projectile (the next walk_f does not teleport again)",
          env.proj_dodges == 1 and env.pad.sets[:2] != TELE_START, (env.proj_dodges, env.pad.sets[:2]))
else:
    check("dodge: once per projectile (the next walk_f does not teleport again)", False, "projectile gone")

env = dodge_env(Script(), 511, left=20)
env.run(macros["walk_f"])
check("no dodge when he is busy for fewer than DODGE_BUSY frames",
      env.proj_dodges == 0 and env.pad.sets[:2] != TELE_START, (env.proj_dodges, env.pad.sets[:2]))

env = dodge_env(Script(gap=200.0), 545)             # 35 frames in: 0 start-up left + 200/22 = 9
env.run(macros["walk_f"])
check("no dodge when it arrives in under DODGE_FROM frames",
      env.projectile_out() is not None and env.proj_dodges == 0 and env.pad.sets[:2] != TELE_START,
      (env.proj_dodges, env.pad.sets[:2]))

env = dodge_env(Script(), 511, dodgers=False)
env.run(macros["walk_f"])
check("no dodge without dodgers (train.py --interrupt off)", env.proj_dodges == 0)

env = dodge_env(Script(), 511, projectile_guard=False)
env.run(macros["walk_f"])
check("no dodge with the anti-zoning rules off", env.proj_dodges == 0)

env = dodge_env(Script(), 511)
env.run(macros["hellfire"])
check("a Hell Fire pick is not replaced by the dodge", env.proj_dodges == 0
      and (int(Dir.DOWN), 0) in env.pad.sets[:3], (env.proj_dodges, env.pad.sets[:5]))

env = dodge_env(Script(), 506)                      # walk_f (6 frames) running when he throws at 510
env.run(macros["walk_f"])
check("dodge from inside a passive move (walk_f started before the throw)",
      env.proj_dodges == 1 and (int(Dir.RIGHT), 0) in env.pad.sets[:10]
      and env.int_log[-1][0] == "projectile", (env.proj_dodges, env.pad.sets[:14]))

env = dodge_env(Script(gap=500.0), 511, net_delay=3, left=32)
check("net delay 3: DODGE_FROM 15, DODGE_BUSY 33", env.DODGE_FROM == 15 and env.DODGE_BUSY == 33)
env.run(macros["walk_f"])
check("net delay 3: busy 32 is not enough (from 500)", env.proj_dodges == 0)
env = dodge_env(Script(gap=500.0), 511, net_delay=3, left=33)
env.run(macros["walk_f"])
check("net delay 3: busy 33 is (from 500)", env.proj_dodges == 1)
env = dodge_env(Script(gap=400.0), 511, net_delay=3, left=60)
env.run(macros["walk_f"])
check("net delay 3: from 400 an unmeasured throw arrives too soon (400/22 - 3 - 1 = 14)",
      env.proj_dodges == 0)

# no dodge against Jacqui's machine gun (projectiles.NO_DODGE, 12-05: the teleport is shot 98.5%)
JJ = "char_jaxjr_a"
MG = hash_of(JJ, "JJ_MachineGun_TRAIT2")
check("dodge_fails: Jacqui's machine gun (and its EX by name), not Dragon Fire, not hash 0",
      projectiles.dodge_fails(JJ, MG) and projectiles.dodge_fails(JJ, hash_of(JJ, "JJ_MachineGunEX_TRAIT2"))
      and not projectiles.dodge_fails(LK, DF) and not projectiles.dodge_fails(JJ, 0)
      and not projectiles.dodge_fails("", MG))
env = dodge_env(Script(move=MG, opp=JJ, gap=500.0), 511, left=60)
check("machine gun from 500 is tracked", env.projectile_out() and env._proj_nododge, env._proj_left)
env.run(macros["walk_f"])
check("machine gun: no teleport, the skip counted once, walk_f guards (crouch-block: down + block)",
      env.proj_dodges == 0 and env.proj_dodge_skips == 1 and env.pad.sets[:2] != TELE_START
      and env.pad.sets[:4] == [(int(Dir.DOWN), int(Btn.BLOCK))] * 4, (env.proj_dodges, env.proj_dodge_skips, env.pad.sets[:6]))
if env.projectile_out():
    env.run(macros["walk_f"])
check("machine gun: still no teleport on the next pick, skip not counted again",
      env.proj_dodges == 0 and env.proj_dodge_skips == 1, (env.proj_dodges, env.proj_dodge_skips))
env = dodge_env(Script(gap=500.0), 511, left=60)
env.run(macros["walk_f"])
check("Dragon Fire from 500 with the same busy time is still dodged", env.proj_dodges == 1 and env.proj_dodge_skips == 0)

# the measured arrival table (data/moves/proj_arrival.json)
LOW = hash_of(LK, "pFuncDragonFireLow")
check("arrival offset: Liu Kang's low fireball has its own (-0.2)",
      abs(projectiles.arrival_offset(LK, LOW) + 0.2) < 0.05, projectiles.arrival_offset(LK, LOW))
check("arrival offset: an unmeasured move gets the default (-3)",
      projectiles.arrival_offset(LK, DF) == -3.0 and projectiles.arrival_speed() == 22.0)
# 12-06: the fighters the table never had (Kitana, Goro, Predator, Ermac, Sonya), measured from the
# 12-06 worstmm runs the same way; Kitana's Fan Toss reaches the bot ~18 frames after the throw from
# anywhere up to ~400, so with the default (-3) no Fan Toss inside 400 was ever dodged
KT = "char_kitana_a"
FAN = hash_of(KT, "KT_FanToss")
check("arrival offset: Kitana's Fan Toss has its own (3.7)",
      abs(projectiles.arrival_offset(KT, FAN) - 3.7) < 0.05, projectiles.arrival_offset(KT, FAN))
env = dodge_env(Script(move=FAN, opp=KT, gap=280.0), 511, left=60)
env.run(macros["walk_f"])
check("Fan Toss from 280 (16.3 + 60/17.2 - 1 = 18.8) is dodged (shared speed, offset -3: 8.7, never)",
      env.proj_dodges == 1, env.int_log[-1:])
# 12-06, constant speed per move: Fan Toss on the bot 16.3 frames after the throw
# anywhere inside its reach (220), then 17.2 units a frame
check("arrival: Fan Toss from 180 = 16.3 frames (inside its reach), from 400 = 16.3 + 180/17.2 = 26.8",
      abs(projectiles.arrival_frames(KT, FAN, 180.0) - 16.3) < 0.05
      and abs(projectiles.arrival_frames(KT, FAN, 400.0) - 26.77) < 0.05,
      (projectiles.arrival_frames(KT, FAN, 180.0), projectiles.arrival_frames(KT, FAN, 400.0)))
check("arrival: a move without a constant-speed entry keeps gap/22 + offset (Liu Kang's Dragon Fire: 400/22 - 3)",
      abs(projectiles.arrival_frames(LK, DF, 400.0) - (400 / 22 - 3)) < 0.01, projectiles.arrival_frames(LK, DF, 400.0))
env = dodge_env(Script(move=FAN, opp=KT, gap=180.0), 511, left=60)
env.run(macros["walk_f"])
check("Fan Toss from 180 (16.3 - 1 = 15.3) is dodged (the shared speed gave 10.9: never)",
      env.proj_dodges == 1, env.int_log[-1:])
env = dodge_env(Script(gap=180.0), 511, left=60)
env.run(macros["walk_f"])
check("Dragon Fire from 180 (no entry: 180/22 - 3 - 1 = 4.2) is not", env.proj_dodges == 0, env.int_log[-1:])
env = dodge_env(Script(move=LOW, gap=400.0), 511, net_delay=3, left=60)
env.run(macros["walk_f"])
check("net delay 3: the low fireball from 400 (10.0 + 180/14.1 - 1 = 21.8) is dodged", env.proj_dodges == 1,
      env.int_log[-1:])

# 6. 12-09: the disc guard (projectiles.guard_frames, train.py --proj-guard-until on) --------
DISC = hash_of(PR, "PR_DiscThrow")
check("guard_until: Predator's disc 80, its EX 80, air 77, air EX 79",
      [projectiles.guard_until(PR, hash_of(PR, n)) for n in
       ("PR_DiscThrow", "PR_DiscThrowEX", "pFuncDiscThrowAir", "pFuncDiscThrowAirEX")] == [80, 80, 77, 79])
check("guard_until: other costumes use the _a entry", projectiles.guard_until("char_predator_c", DISC) == 80)
check("guard_until: no entry -> None (Dragon Fire, hash 0)",
      projectiles.guard_until(LK, DF) is None and projectiles.guard_until(PR, 0) is None)
check("guard_frames: the disc from 200 = 86 (flight alone 46)",
      projectiles.guard_frames(PR, DISC, 200.0, 22) == 86 and projectiles.flight(200.0, 22) == 46)
check("guard_frames: from 1000 flight is longer (110, the cap)", projectiles.guard_frames(PR, DISC, 1000.0, 22) == 110)
check("guard_frames: no entry = flight (Dragon Fire from 400: 73)", projectiles.guard_frames(LK, DF, 400.0, 31) == 73)


def disc_env(on, frame):
    env = env_at(Script(move=DISC, opp=PR, gap=200.0, anim=20), 509)
    env.proj_guard_until = on
    while env.state.frame < frame:
        env.next_frame()
    return env


env = disc_env(True, 595)
check("on: the disc from 200 still out 85 frames after the throw (595)", env.projectile_out(), env._proj_left)
env.next_frame()
check("on: ... over at 596 (86 frames)", not env.projectile_out(), env._proj_left)
check("on: the log gives 86", env.proj_log[-1][:3] == ["PR_DiscThrow", 200, 86], env.proj_log[-1:])
env = disc_env(False, 555)
check("off (default): out until 555 (46 frames)", env.projectile_out(), env._proj_left)
env.next_frame()
check("off: over at 556", not env.projectile_out(), env._proj_left)
env = env_at(Script(stun=range(580, 590), move=DISC, opp=PR, gap=200.0, anim=20), 509)
env.proj_guard_until = True
while env.state.frame < 580:
    env.next_frame()
check("on: a block at 580 (70 frames in) still ends it", not env.projectile_out() and env.projectile_contacts == 1)
check("Env default: off", Env(Script(), RecPad()).proj_guard_until is False)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

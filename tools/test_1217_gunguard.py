"""Checks for the 12-17 gun guard with fake game states (no game needed):

    python tools/test_1217_gunguard.py

PolicyBot.GUN_GUARD + Env.GUN_GUARD (train.py --gun-guard): while Jacqui's machine gun (or its EX) is out as the bot
sees her, 150 or more away, no ex_teleport / teleport / R_tele / walk_b / dash_b / run is picked and no dodge teleport
goes out (Env._interrupt). Her other moves, a closer gun and the rule off change nothing.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from collections import namedtuple  # noqa: E402

import numpy as np  # noqa: E402

from mkx import movedata  # noqa: E402
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, JJ = "char_scorpion_a", "char_jaxjr_a"
GUN, GUN_EX, LOW_ROCKET, UP_ROCKET = 0xB3498112, 0x03CC27C3, 0x29223B15, 0x64BF529E
macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
OUT = [names.index(n) for n in PolicyBot._GUN_OUT if n in names]
KEEP = [names.index(n) for n in ("crouch", "block", "block_low", "guard", "walk_f", "wait")
        if n in names]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(name, y, action=0x0000, phase=0, move_hash=0):
    return Fighter(name=name, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    def __init__(self, me_at, opp_at, n=400):
        self.me_at, self.opp_at = me_at, opp_at
        self.f, self.f0, self.end = 499, 500, 500 + n

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        k = self.f - self.f0
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=self.me_at(k), p2=self.opp_at(k))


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


class Prefers:
    """A fake network: `name` best, then guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


def new_env(opp, gun_guard=False):
    r = Script(lambda k: fighter(SC, 0.0), lambda k: opp)
    env = Env(r, RecPad())
    env.GUN_GUARD = gun_guard
    env.sync()
    env.next_frame()
    return env


def new_bot(policy=None, **flags):
    bot = PolicyBot(macros, policy=policy, epsilon=0.0)
    for name, v in flags.items():
        setattr(bot, name, v)
    return bot


check("off by default (PolicyBot, Env)", PolicyBot.GUN_GUARD is False and Env.GUN_GUARD is False)
check("all eight moves it holds are in the Hellfire set (v2: Hell Fire and EX Hell Fire too)", len(OUT) == 8,
      [names[i] for i in OUT])
check("move table: the gun and its EX are the GUN_FUNCS",
      (movedata.by_hash(JJ, GUN) or {}).get("func") == "pFuncMachineGun"
      and (movedata.by_hash(JJ, GUN_EX) or {}).get("func") == "pFuncMachineGunMB")

# Env.gun_out
for desc, opp, want in (
        ("gun 450 away, start-up", fighter(JJ, 450.0, 0x5200, 1, GUN), True),
        ("gun 450 away, recovery", fighter(JJ, 450.0, 0x5200, 3, GUN), True),
        ("EX gun 300 away", fighter(JJ, 300.0, 0x5200, 2, GUN_EX), True),
        ("gun just 150 away", fighter(JJ, 150.0, 0x5200, 2, GUN), True),
        ("gun 149 away", fighter(JJ, 149.0, 0x5200, 2, GUN), False),
        ("low rocket 450 away", fighter(JJ, 450.0, 0x5200, 1, LOW_ROCKET), False),
        ("up rocket 450 away", fighter(JJ, 450.0, 0x5200, 1, UP_ROCKET), False),
        ("gun hash but standing (0x0000)", fighter(JJ, 450.0, 0x0000, 0, GUN), False)):
    check(f"gun_out: {desc} -> {want}", new_env(opp).gun_out() is want)

# PolicyBot.allowed
env = new_env(fighter(JJ, 450.0, 0x5200, 2, GUN))
bot = new_bot(GUN_GUARD=True)
ok = bot.allowed(env)
check("rule on, gun 450 away: the eight are not allowed", ok is not None and not any(ok[i] for i in OUT),
      None if ok is None else [names[i] for i in OUT if ok[i]])
check("rule on, gun 450 away: guard, crouch, block, walk forward and wait kept by the gun guard",
      bot._gg_ok is not None and all(bot._gg_ok[i] for i in KEEP), [names[i] for i in KEEP])
check("counted applied", bot.gun_guard_applied == 1, bot.gun_guard_applied)
ok = new_bot().allowed(env)
check("rule off, gun 450 away: the teleports allowed (no other rule takes them here)",
      ok is None or all(ok[names.index(n)] for n in ("teleport", "R_tele", "ex_teleport")))
for desc, opp in (("low rocket 450 away", fighter(JJ, 450.0, 0x5200, 1, LOW_ROCKET)),
                  ("gun 120 away", fighter(JJ, 120.0, 0x5200, 2, GUN)),
                  ("her standing 450 away", fighter(JJ, 450.0))):
    b = new_bot(GUN_GUARD=True)
    b.allowed(new_env(opp))
    check(f"rule on, {desc}: the gun guard does not apply", b._gg_ok is None and b.gun_guard_applied == 0)
for want_pick in ("teleport", "R_tele", "walk_b", "hellfire", "ex_hellfire"):
    bot = new_bot(Prefers(want_pick), GUN_GUARD=True)
    got = names[bot.act(new_env(fighter(JJ, 450.0, 0x5200, 2, GUN)))]
    check(f"act(): the network wants {want_pick} while her gun is out 450 away -> guard, counted",
          got == "guard" and bot.masked_gun_guard == 1, (got, bot.masked_gun_guard))
bot = new_bot(Prefers("teleport"), GUN_GUARD=True)
got = names[bot.act(new_env(fighter(JJ, 450.0, 0x5200, 1, LOW_ROCKET)))]
check("act(): teleport into her low rocket stays a teleport", got == "teleport" and bot.masked_gun_guard == 0, got)

# Env._interrupt: the dodge teleport
RC = namedtuple("RC", "move started left since")
tele = next(m for m in macros if m.name == "teleport")
for on in (False, True):
    env = new_env(fighter(JJ, 300.0, 0x5200, 1, GUN), gun_guard=on)
    env.dodgers, env.interrupters = [tele], []
    env._incoming = lambda: (40, 300.0, 600.0, RC(GUN, 480, 60, 0))
    played = []
    env._steps = lambda macro, *a, **k: played.append(macro.name)
    got = env._interrupt(None, {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0}, [False])
    if on:
        check("_interrupt, rule on, gun 300 away: no dodge teleport, counted",
              got is False and not played and env.gun_dodge_skips == 1, (got, played, env.gun_dodge_skips))
    else:
        check("_interrupt, rule off, gun 300 away: the dodge teleport goes (as before)",
              got is True and played == ["teleport"], (got, played))

# 12-17 07:2x Env.gun_into, the late-gun run (GUN_LATE) and the gun run-in (GUN_RUNIN)
RUN = names.index("run")


def gun_env(gap, into, opp_hash=GUN, action=0x5200, me_action=0x0000):
    opp = fighter(JJ, gap, action, 1, opp_hash)
    env = Env(Script(lambda k: fighter(SC, 0.0, me_action), lambda k: opp), RecPad())
    env.sync()
    env.next_frame()
    env._opp_move = (opp_hash, env._mono - into)
    return env


check("gun_into: gun 450 away, 60 frames in -> 60", gun_env(450.0, 60).gun_into() == 60, gun_env(450.0, 60).gun_into())
e = gun_env(450.0, 60)
e.reaction_delay = 2
check("gun_into: the reaction delay comes off (60 live -> 58 seen)", e.gun_into() == 58, e.gun_into())
e = gun_env(450.0, 60)
e._opp_move = (LOW_ROCKET, e._mono - 60)
check("gun_into: his live move is another one -> None", e.gun_into() is None, e.gun_into())
check("gun_into: low rocket -> None", gun_env(450.0, 60, LOW_ROCKET).gun_into() is None)
check("gun_into: gun 149 away -> None", gun_env(149.0, 60).gun_into() is None)
check("gun_into: gun hash, standing -> None", gun_env(450.0, 60, GUN, 0x0000).gun_into() is None)
for into, want in ((54, False), (55, True), (73, True)):
    b = new_bot(GUN_GUARD=True)
    ok = b.allowed(gun_env(450.0, into))
    check(f"rule on, gun 450 away, {into} frames in: run {'let through' if want else 'held'}; the other seven held",
          ok is not None and bool(ok[RUN]) is want and not any(ok[i] for i in OUT if i != RUN)
          and b.gun_late == int(want), (None if ok is None else bool(ok[RUN]), b.gun_late))
check("gun run-in off by default", PolicyBot.GUN_RUNIN is False)
b = new_bot(Prefers("crouch"), GUN_GUARD=True)
got = names[b.act(gun_env(450.0, 73))]
check("run-in off, gun 450 away 73 frames in, the net wants crouch -> crouch", got == "crouch" and b.gun_runins == 0, got)
for want_pick in ("crouch", "walk_f", "block", "run"):
    b = new_bot(Prefers(want_pick), GUN_GUARD=True, GUN_RUNIN=True)
    got = names[b.act(gun_env(450.0, 73))]
    check(f"run-in on, gun 450 away 73 frames in, the net wants {want_pick} -> run (counted {int(want_pick != 'run')})",
          got == "run" and b.gun_runin_applied == 1 and b.gun_runins == int(want_pick != "run") and b.last_prob == 1.0,
          (got, b.gun_runin_applied, b.gun_runins))
b = new_bot(Prefers("crouch"), GUN_RUNIN=True)
got = names[b.act(gun_env(450.0, 73))]
check("run-in on with the gun guard off: still runs in", got == "run" and b.gun_runins == 1, got)
for desc, env, keep in (("40 frames in (bullets to come)", gun_env(450.0, 40), "crouch"),
                        ("299 away", gun_env(299.0, 73), "crouch"),
                        ("low rocket 450 away", gun_env(450.0, 73, LOW_ROCKET), "crouch"),
                        ("her standing 450 away", gun_env(450.0, 73, GUN, 0x0000), "crouch")):
    b = new_bot(Prefers("crouch"), GUN_GUARD=True, GUN_RUNIN=True)
    got = names[b.act(env)]
    check(f"run-in on, {desc}: no run-in", got == keep and b.gun_runin_applied == 0, (got, b.gun_runin_applied))
for desc, act in (("holding crouch block (0xB00)", 0x0B00), ("crouched (0x101)", 0x0101),
                  ("holding standing block (0xA01)", 0x0A01)):
    b = new_bot(Prefers("crouch"), GUN_GUARD=True, GUN_RUNIN=True)
    got = names[b.act(gun_env(450.0, 73, me_action=act))]
    check(f"run-in on, the bot {desc}, gun 450 away 73 frames in: run", got == "run" and b.gun_runins == 1, got)
for desc, act in (("in blockstun (0x4B00)", 0x4B00), ("in hitstun (0x4600)", 0x4600)):
    b = new_bot(Prefers("crouch"), GUN_GUARD=True, GUN_RUNIN=True)
    got = names[b.act(gun_env(450.0, 73, me_action=act))]
    check(f"run-in on, the bot {desc}: no run-in", got != "run" and b.gun_runin_applied == 0, got)

# 12-17 07:5x the gun-end teleport (Env.GUN_TELE): the dodge's teleport route once a gun, from her frame 55 on
check("gun-end teleport off by default", Env.GUN_TELE is False)
rtele = next(m for m in macros if m.name == "R_tele")


def tele_try(env, on=True):
    env.GUN_TELE = on
    env.dodgers = [rtele]
    env._proj_left = 0      # no projectile tracked: only the gun-end teleport can play (the plain dodge reads memory)
    played = []
    env._steps = lambda macro, *a, **k: played.append((macro.name, k.get("src")))
    got = env._proj_dodge(None, {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0}, [False])
    return got, played


got, played = tele_try(gun_env(400.0, 60), on=False)
check("gun tele off: gun 400 away 60 frames in -> nothing", got is False and not played, (got, played))
e = gun_env(400.0, 60)
got, played = tele_try(e)
check("gun tele on: gun 400 away 60 frames in -> the teleport route, counted",
      got is True and played == [("R_tele", "dodge")] and e.gun_teles == 1, (got, played, e.gun_teles))
got, played = tele_try(e)
check("gun tele on: the same gun again -> nothing (once a gun)", got is False and not played and e.gun_teles == 1,
      (got, played, e.gun_teles))
e._opp_move = (GUN, e._mono - 58)
got, played = tele_try(e)
check("gun tele on: her next gun (a new start) 58 frames in -> again", got is True and e.gun_teles == 2, (got, e.gun_teles))
for desc, env in (("54 frames in", gun_env(400.0, 54)), ("140 away", gun_env(140.0, 60)),
                  ("low rocket 60 frames in", gun_env(400.0, 60, LOW_ROCKET)),
                  ("the bot in blockstun", gun_env(400.0, 60, me_action=0x4B00)),
                  ("the bot in hitstun", gun_env(400.0, 60, me_action=0x4600))):
    got, played = tele_try(env)
    check(f"gun tele on, {desc}: nothing", got is False and not played, (got, played))
for desc, act in (("holding crouch block", 0x0B00), ("standing", 0x0000), ("crouched", 0x0101)):
    got, played = tele_try(gun_env(160.0, 73, me_action=act))
    check(f"gun tele on, the bot {desc}, gun 160 away 73 frames in: the teleport route", got is True and played,
          (got, played))
e = gun_env(400.0, 60)
e.dodgers = []
e.GUN_TELE = True
e._proj_left = 0
check("gun tele on without dodgers (interrupt off): nothing",
      e._proj_dodge(None, {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0}, [False]) is False)

# 12-17 08:5x the stop after GUN_TELE_BLOCK_MAX blocked gun-end teleports
check("gun tele block stop default 2", Env.GUN_TELE_BLOCK_MAX == 2)


def tele_seq(env, answers, frames=6):
    """One gun-end teleport whose route runs `frames` frames; answers: per frame (hitstun, blockstun) as seen."""
    env.GUN_TELE = True
    env.dodgers = [rtele]
    env._proj_left = 0
    k = [0]

    def at(i):
        return answers[min(i, len(answers) - 1)]
    env.opponent_in_hitstun = lambda: at(k[0] - 1)[0]
    env.starter_failed = lambda: at(k[0] - 1)[1]

    def fake_frame(*a, **kw):
        k[0] += 1
    env._steps = lambda macro, frame, *a, **kw: [frame(0, 0) for _ in range(frames)]
    return env._proj_dodge(fake_frame, {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0}, [False])


e = gun_env(400.0, 60)
blocked = [(False, False)] * 3 + [(False, True)]
check("blocked once: played, counted 1", tele_seq(e, blocked) is True and e.gun_tele_blocked == 1, e.gun_tele_blocked)
e._opp_move = (GUN, e._mono - 65)     # her next gun (a new start)
check("blocked twice: played, counted 2", tele_seq(e, blocked) is True and e.gun_tele_blocked == 2, e.gun_tele_blocked)
e._opp_move = (GUN, e._mono - 70)
n0 = e.gun_teles
check("after 2 blocked: her next gun -> no teleport", tele_seq(e, blocked) is False and e.gun_teles == n0, e.gun_teles)
e = gun_env(400.0, 60)
hit_then_block = [(False, False)] * 2 + [(True, False), (False, True)]
check("hit (then a blocked hit later in the combo): not counted",
      tele_seq(e, hit_then_block) is True and e.gun_tele_blocked == 0, e.gun_tele_blocked)
e = gun_env(400.0, 60)
e.GUN_TELE_WATCH = 3
check("blocked only after the watch: not counted", tele_seq(e, blocked) is True and e.gun_tele_blocked == 0,
      e.gun_tele_blocked)
e = gun_env(400.0, 60)
check("nothing seen (whiff): not counted", tele_seq(e, [(False, False)]) is True and e.gun_tele_blocked == 0)

# 12-17 08:5x the stop counts her hits too: blocked >= max(GUN_TELE_BLOCK_MAX, hits)
e = gun_env(400.0, 60)
hit = [(True, False)]
for n in range(3):
    e._opp_move = (GUN, e._mono - 60 - 5 * n)
    tele_seq(e, hit)
check("3 hits counted", e.gun_tele_hits == 3 and e.gun_tele_blocked == 0, (e.gun_tele_hits, e.gun_tele_blocked))
for n in range(2):
    e._opp_move = (GUN, e._mono - 80 - 5 * n)
    tele_seq(e, blocked)
e._opp_move = (GUN, e._mono - 95)
n0 = e.gun_teles
check("3 hits, 2 blocked: still goes", tele_seq(e, blocked) is True and e.gun_teles == n0 + 1 and e.gun_tele_blocked == 3,
      (e.gun_teles, e.gun_tele_blocked))
e._opp_move = (GUN, e._mono - 100)
check("3 hits, 3 blocked: stops", tele_seq(e, hit) is False, e.gun_tele_blocked)
print("FAILS:", len(FAILS))

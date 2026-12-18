"""Checks for the ice clone rule (12-10: a human player only teleports if the ice
clone is in front of Sub-Zero; a clone behind him is the trap for a teleport): the clone read
from memory (StateReader._ice_clone, on a fake process), where it counts as a trap (Env.clone_trap), which moves
are a teleport (Env._tele_starts), and what the rule holds back (the network's picks, a route's teleport, a
{...} alternative, the projectile dodge). Fake game states.
    python tools/test_clone_rule.py"""
import os as _os
import struct
import sys as _sys
from types import SimpleNamespace

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx import state as _state  # noqa: E402
from mkx.actions import Macro, action_set, route_steps  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env, _Aborted  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState, StateReader  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


SC, SZ = "char_scorpion_a", "char_subzero_a"


def fighter(y=0.0, name=SC, clone_y=None, action=0x0000, meter=0.0):
    return Fighter(name=name, life=1.0, meter=meter, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=0, move_hash=0, clone_y=clone_y)


class Script:
    """The bot at `me_y`, Sub-Zero at `opp_y` (moving `opp_v` a frame, + = up the stage), his clone at
    `clone_y` (None = none). His y is where he is on the frame the test looks (frame 508)."""

    def __init__(self, me_y=0.0, opp_y=300.0, clone_y=None, n=400, opp_v=0.0):
        self.me_y, self.opp_y0, self.clone_y, self.opp_v = me_y, opp_y, clone_y, opp_v
        self.f, self.end = 499, 500 + n

    @property
    def opp_y(self):
        return self.opp_y0 + self.opp_v * min(self.f - 508, 0)

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(self.me_y, meter=1.0),
                         p2=fighter(self.opp_y, SZ, self.clone_y))


class RecPad:
    kind = "test"

    def __init__(self):
        self.pressed = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        if int(buttons):
            self.pressed.append(int(buttons))

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


def fr_of(env):
    """The per-frame callback Env.act hands to _play / _proj_dodge, cut down: press, then a frame."""
    def fr(d, buttons, tag=None):
        env.pad.set(d, buttons)
        env.next_frame()
    return fr


def env_at(script, on=True, frames=8):
    env = Env(script, RecPad())
    env.CLONE_RULE = on
    env.sync()
    while env.state.frame < 500 + frames:
        env.next_frame()
    return env


# -- 1. where the clone is a trap -------------------------------------------------------------
check("off by default (class)", Env.CLONE_RULE is False)
cases = (  # bot y, his y, clone y, his speed (+ up the stage), trap?, what
    (0, 300, 600, 0, True, "behind him (the far side from the bot), him still"),
    (0, 300, 900, 0, True, "far behind him (the lab: 302 behind froze)"),
    (0, 300, 100, 0, False, "200 in front, him still"),
    (0, 300, 200, 0, False, "100 in front, him still (the lab: in front never froze)"),
    (0, 300, 285, 0, True, "15 in front, him still (under CLONE_MARGIN 20)"),
    (0, 300, 275, 0, False, "25 in front, him still"),
    (0, 300, 300, 0, True, "on him"),
    (0, 300, None, 0, False, "no clone"),
    (0, 300, 200, -3.9, True, "100 in front, him walking in (3.9 a frame: past it before the teleport lands)"),
    (0, 300, 100, -3.9, False, "200 in front, him walking in"),
    (0, 300, 290, 3.9, True, "10 in front, him walking away (his speed away does not count)"),
    (0, 300, 200, 3.9, False, "100 in front, him walking away"),
    (600, 300, 0, 0, True, "mirrored: behind him on the left"),
    (600, 300, 500, 0, False, "mirrored: 200 in front of him on the right"),
    (600, 300, 400, 3.9, True, "mirrored: 100 in front, him walking in (up the stage)"),
    (-1000, -1300, -1300, 0, True, "12-10 03:1x round 1: him cornered at -1300, the clone on him (froze 273)"),
)
for me_y, opp_y, cy, v, want, what in cases:
    env = env_at(Script(me_y, opp_y, cy, opp_v=v))
    check(f"trap: clone {what} -> {want}", env.clone_trap() is want)
env = env_at(Script(0, 300, 140, opp_v=-3.9))
check("trap: 160 in front, him walking in: no trap offline (lead 32: 125 covered)", env.clone_trap() is False)
env.net_delay = 10
check("... but a trap with 10 frames of net delay (lead 42: 164 covered)", env.clone_trap() is True)
check("rule off: never a trap", env_at(Script(0, 300, 600), on=False).clone_trap() is False)

# -- 2. which moves are a teleport ------------------------------------------------------------
macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]
by = {m.name: m for m in macros}
env = env_at(Script())
opens = {m.name for m in macros if 0 in env._tele_starts(m.steps)}
check("moves opening with a teleport: teleport, ex_teleport, R_tele", opens == {"teleport", "ex_teleport", "R_tele"},
      sorted(opens))
later = {n for n in ("1,2,3~tele", "R_123", "R_aura_21") if env._tele_starts(by[n].steps) - {0}}
check("a teleport further in: 1,2,3~tele, R_123, R_aura_21", len(later) == 3, sorted(later))
grp = [alt for st in by["2,1,4~tele"].steps for _c, alt in (st.best or ())]
check("2,1,4~tele: its teleport opens the second alternative of its {...} (_best_ok's check)",
      not env._tele_starts(by["2,1,4~tele"].steps) and len(grp) == 2 and 0 in env._tele_starts(grp[1])
      and not env._tele_starts(grp[0]))
for spec, what in (("b+3", "b+3 (the low kick, back + 3 without d, b)"), ("~d,b,4", "the Flame Aura (d,b,4)"),
                   ("~d,b,2", "d,b,2"), ("~b,f,1", "the spear"), ("~b,f,4", "the takedown"), ("d+3", "d3")):
    check(f"not a teleport: {what}", not env._tele_starts(route_steps(spec)))
check("route text ~d,b,3 and ~d,b,3+bl are", env._tele_starts(route_steps("~d,b,3")) == {0}
      and env._tele_starts(route_steps("~d,b,3+bl")) == {0})
check("cached per step list (same answer twice)", env._tele_starts(by["R_tele"].steps) is env._tele_starts(by["R_tele"].steps))

# -- 3. a route's teleport and a {...} alternative --------------------------------------------
for name in ("teleport", "ex_teleport", "R_tele"):
    env = env_at(Script(0, 300, 600))
    try:
        env._play(Macro(name, by[name].steps), fr_of(env), {}, [])
        raised = False
    except _Aborted:
        raised = True
    check(f"_play: {name} with the clone behind him stops before its motion (nothing pressed)",
          raised and env.clone_aborts == 1 and not env.pad.pressed, (raised, env.clone_aborts, env.pad.pressed))
env = env_at(Script(0, 300, 100))
try:
    env._play(Macro("teleport", by["teleport"].steps), fr_of(env), {}, [])
    raised = False
except _Aborted:
    raised = True
check("_play: the teleport with the clone in front of him plays (3 pressed)",
      not raised and env.clone_aborts == 0 and int(Btn.FK) in env.pad.pressed, (raised, env.pad.pressed))
tele_alt, other = route_steps("~d,b,3 r 2,1"), route_steps("2,1,4")
env = env_at(Script(0, 300, 600))
check("{...}: an alternative opening with a teleport does not hold with the clone behind him",
      env._best_ok((), tele_alt) is False and env.clone_aborts == 1)
check("... one without a teleport still does", env._best_ok((), other) is True)
check("{...}: with the clone in front it holds", env_at(Script(0, 300, 100))._best_ok((), tele_alt) is True)
check("{...}: rule off: it holds", env_at(Script(0, 300, 600), on=False)._best_ok((), tele_alt) is True)


# -- 4. the network's picks -------------------------------------------------------------------
class Prefers:
    def __init__(self, name, then="b+1,2"):
        self.i, self.j = names.index(name), names.index(then)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i], q[self.j] = 5.0, 1.0
        return q


def off_names(mask):
    return None if mask is None else {names[i] for i in np.flatnonzero(~mask)}


bot = PolicyBot(macros, policy=None, epsilon=0.0)
check("mask: the clone behind him -> exactly the three teleport openers out",
      off_names(bot.clone_tele_mask(env_at(Script(0, 300, 600)))) == {"teleport", "ex_teleport", "R_tele"})
check("mask: clone in front -> none", bot.clone_tele_mask(env_at(Script(0, 300, 100))) is None)
check("mask: no clone -> none", bot.clone_tele_mask(env_at(Script(0, 300, None))) is None)
check("mask: rule off -> none", bot.clone_tele_mask(env_at(Script(0, 300, 600), on=False)) is None)
for name in ("teleport", "ex_teleport", "R_tele"):
    bot = PolicyBot(macros, policy=Prefers(name), epsilon=0.0)
    pick = bot.act(env_at(Script(0, 300, 600)))
    check(f"act(): the network wants {name} with the clone behind him -> its next best (b+1,2), counted",
          names[pick] == "b+1,2" and bot.clone_tele_applied == 1 and bot.masked_clone_tele == 1,
          (names[pick], bot.clone_tele_applied, bot.masked_clone_tele))
    bot = PolicyBot(macros, policy=Prefers(name), epsilon=0.0)
    pick = bot.act(env_at(Script(0, 300, 100)))
    check(f"act(): {name} with the clone in front goes through", names[pick] == name and bot.masked_clone_tele == 0)
bot = PolicyBot(macros, policy=Prefers("2,1,4~tele"), epsilon=0.0)
pick = bot.act(env_at(Script(0, 300, 600)))
check("act(): a route with a teleport further in still starts (Env._play stops it at the teleport)",
      names[pick] == "2,1,4~tele" and bot.masked_clone_tele == 0, names[pick])


# -- 5. the projectile dodge (a teleport) -----------------------------------------------------
def dodge_env(cy):
    env = env_at(Script(0, 600, cy, n=600))
    env.projectile_guard, env.dodgers = True, [by["teleport"]]
    env._proj_left, env._proj_dodged, env._proj_seq = 1, -1, 0
    env._proj_who, env._proj_off, env._proj_t, env._proj_nododge = None, 0.0, 0, False
    env._sensory = SimpleNamespace(recovery=lambda who, f: SimpleNamespace(left=60, since=5))
    return env


env = dodge_env(900)
played = env._proj_dodge(fr_of(env), {}, [])
check("dodge: clone behind him -> no teleport, counted, the projectile not marked dodged",
      played is False and env.clone_dodge_skips == 1 and env._proj_dodged == -1 and not env.pad.pressed,
      (played, env.clone_dodge_skips, env._proj_dodged))
env = dodge_env(300)
played = env._proj_dodge(fr_of(env), {}, [])
check("dodge: clone in front -> the teleport plays", played is True and env.proj_dodges == 1 and env.clone_dodge_skips == 0)
src = open("mkx/env.py", encoding="utf-8").read()
check("reflexes: no dodger offered while trapped (source)",
      "and not self.clone_trap(me, opp)]       # 12-10: not into his ice clone" in src)


# -- 5b. the interrupt's teleport-dodge (12-10 pm: his clone, then b+2 lunging past it) -------
B2, TOSS = 0x1b3c6b5b, 0xc149a171     # Sub-Zero's attack2away (b+2), pFuncCloneToss


class HashScript(Script):
    def __init__(self, *a, opp_hash=0, **k):
        super().__init__(*a, **k)
        self.opp_hash = opp_hash

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=fighter(self.me_y, meter=1.0),
                         p2=Fighter(name=SZ, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.opp_y, z=0.0,
                                    action=0, flags=0, phase=0, move_hash=self.opp_hash, clone_y=self.clone_y))


def int_env(cy, opp_hash=B2, on=True, interrupters=()):
    env = env_at(HashScript(0, 300, cy, n=600, opp_hash=opp_hash), on=on)
    env.dodgers, env.interrupters = [by["R_tele"]], list(interrupters)
    rc = SimpleNamespace(move=B2, started=600, left=40)
    env._incoming = lambda: (25, 300.0, 230.0, rc)
    env._interrupted = None
    return env, rc


env, rc = int_env(200)       # 100 in front of him, him still: clone_trap lets it through, the new gate does not
check("interrupt: the clone is not a trap by clone_trap here (100 in front, him still)", not env.clone_trap())
played = env._interrupt(fr_of(env), {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0, "bonus": 0.0}, [])
check("interrupt: clone standing -> no teleport-dodge, counted once, nothing pressed",
      played is False and env.clone_int_skips == 1 and not env.pad.pressed and env.interrupts == 0,
      (played, env.clone_int_skips, env.pad.pressed))
env._interrupt(fr_of(env), {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0, "bonus": 0.0}, [])
check("interrupt: the same attack seen again is not counted again", env.clone_int_skips == 1, env.clone_int_skips)
rc.started = 700
env._interrupt(fr_of(env), {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0, "bonus": 0.0}, [])
check("interrupt: his next attack is counted", env.clone_int_skips == 2, env.clone_int_skips)
env, rc = int_env(200, interrupters=[(by["3"], 5, 400.0, False)])
played = env._interrupt(fr_of(env), {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0, "bonus": 0.0}, [])
check("interrupt: clone standing, an interrupter that fits -> the interrupter plays instead",
      played is True and env.int_log and env.int_log[-1][-1] == "3" and env.clone_int_skips == 1,
      (played, env.int_log[-1:] if env.int_log else None))
for cy, h, on, what in ((200, TOSS, True, "clone tossed at the bot (0 of 106 froze)"),
                        (None, B2, True, "no clone"), (200, B2, False, "the rule off")):
    env, rc = int_env(cy, opp_hash=h, on=on)
    played = env._interrupt(fr_of(env), {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0, "bonus": 0.0}, [])
    check(f"interrupt: {what} -> the teleport-dodge plays",
          played is True and env.int_log[-1][-1] == "R_tele" and env.clone_int_skips == 0 and env.pad.pressed,
          (played, env.int_log[-1:], env.clone_int_skips))


# -- 6. reading the clone (a fake process) ----------------------------------------------------
class FakeProc:
    def __init__(self):
        self.mem = {}

    def rebase(self, va):
        return va

    def write(self, a, b):
        for i, x in enumerate(b):
            self.mem[a + i] = x

    def read(self, a, n):
        if a not in self.mem:
            raise OSError("unmapped")
        return bytes(self.mem.get(a + i, 0) for i in range(n))

    def ptr(self, a):
        return struct.unpack("<Q", self.read(a, 8))[0]

    def i32(self, a):
        return struct.unpack("<i", self.read(a, 4))[0]

    def u32(self, a):
        return struct.unpack("<I", self.read(a, 4))[0]

    def vec3(self, a):
        return struct.unpack("<3f", self.read(a, 12))


NAME = 996
OBJ, MAP, VAL, H1, A1, H2, A2 = 0x1000000, 0x2000000, 0x3000000, 0x4000000, 0x5000000, 0x6000000, 0x7000000


def world(entries=((5, 0), (NAME, VAL), (7, 0x9999))):
    p = FakeProc()
    p.write(_state.SZ_ICE_CLONE_NAME, struct.pack("<ii", NAME, 0))
    p.write(OBJ + _state.OBJ_ATTACHED, struct.pack("<Qi", MAP, len(entries)))
    for i, (k, v) in enumerate(entries):
        p.write(MAP + 24 * i, struct.pack("<iiQ", k, 0, v))
    p.write(VAL, b"\0" * 0x28)
    for h, a, oid, y in ((H1, A1, 11, 640.0), (H2, A2, 12, -200.0)):
        p.write(h, b"\0" * 0x28)
        p.write(h + 8, struct.pack("<I", oid))
        p.write(h + _state.OBJ_ACTOR, struct.pack("<Q", a))
        p.write(a + _state.ACTOR_POS, struct.pack("<3f", 0.0, y, 1.0))
    return p


def out(p, val, h, hid, inuse):
    p.write(val + 0x10, struct.pack("<Q", h))
    p.write(val + 0x18, struct.pack("<I", hid))
    p.write(val + 0x20, struct.pack("<i", inuse))


p = world()
rd = StateReader(p)
check("read: entry there, not in use -> None", rd._ice_clone(OBJ) is None)
out(p, VAL, H1, 11, 1)
check("read: in use -> its y (640)", rd._ice_clone(OBJ) == 640.0, rd._ice_clone(OBJ))
p.write(A1 + _state.ACTOR_POS, struct.pack("<3f", 13.0, 1252.0, 92.0))
check("read: it moves (thrown) -> the new y", rd._ice_clone(OBJ) == 1252.0)
out(p, VAL, H1, 11, 0)
check("read: gone (the pooled object keeps its place) -> None", rd._ice_clone(OBJ) is None)
out(p, VAL, H2, 12, 1)
check("read: the next clone is another pooled object -> its y (-200)", rd._ice_clone(OBJ) == -200.0)
out(p, VAL, H1, 11, 1)
check("read: swapped for another clone between two reads (id changed) -> the new one's y (1252)",
      rd._ice_clone(OBJ) == 1252.0, rd._ice_clone(OBJ))
out(p, VAL, H2, 0, 0)
rd._ice_clone(OBJ)
out(p, VAL, H2, 99, 1)
check("read: the handle's id is not the object's -> None", rd._ice_clone(OBJ) is None)
out(p, VAL, H2, 0, 0)
rd._ice_clone(OBJ)
p.write(H2 + 8, struct.pack("<I", 12 | 0x40000000))
out(p, VAL, H2, 12 | 0x40000000, 1)
check("read: the object marked pending kill (bit 30) -> None", rd._ice_clone(OBJ) is None)
out(p, VAL, H2, 0xFFFFFFFF, 1)
check("read: id -1 -> None", rd._ice_clone(OBJ) is None)
p2 = world(entries=((5, 0), (7, 0x9999)))
rd = StateReader(p2)
check("read: no clone entry (another variation) -> None", rd._ice_clone(OBJ) is None)
p2.write(MAP + 48, struct.pack("<iiQ", NAME, 0, VAL))
p2.write(OBJ + _state.OBJ_ATTACHED + 8, struct.pack("<i", 3))
out(p2, VAL, H1, 11, 1)
early = rd._ice_clone(OBJ)
for _ in range(125):
    late = rd._ice_clone(OBJ)
check("read: an entry that turns up later is found within 120 reads", early is None and late == 640.0, (early, late))
p3 = world()
rd = StateReader(p3)
out(p3, VAL, H1, 11, 0)
rd._ice_clone(OBJ)
VAL2 = 0x3100000
p3.write(VAL2, b"\0" * 0x28)
p3.write(MAP + 24, struct.pack("<iiQ", NAME, 0, VAL2))   # a new fight's character at the same address
out(p3, VAL, H1, 11, 7)                                  # the old library data: garbage, nonzero
out(p3, VAL2, H2, 12, 0)
check("read: a stale entry reading 'in use' is looked up again -> the new one (not out) -> None",
      rd._ice_clone(OBJ) is None)
out(p3, VAL2, H2, 12, 1)
check("... and its clone is read once out", rd._ice_clone(OBJ) == -200.0, rd._ice_clone(OBJ))
rd = StateReader(world())
check("read: a broken pointer (nothing mapped) -> None, no exception", rd._ice_clone(0xDEAD0000) is None)
src = open("mkx/state.py", encoding="utf-8").read()
check("Fighter.clone_y read for Sub-Zero only (source)",
      'clone_y=self._ice_clone(obj) if name.startswith("char_subzero") else None' in src)
check("Fighter.clone_y defaults to None", fighter().clone_y is None)

# -- 7. train.py wiring -----------------------------------------------------------------------
tsrc = open("train.py", encoding="utf-8").read()
for frag, what in (('"--clone-rule", choices=("on", "off"), default="off"', "the flag, off by default"),
                   ('Env.CLONE_RULE = args.clone_rule == "on"', "it sets Env.CLONE_RULE"),
                   ('meta["clone_rule"] = bool(Env.CLONE_RULE)', "recorded in meta"),
                   ('"clone_rule_picks"', "counted in the curve rows"),
                   ('"clab": getattr(env, "clone_aborts", 0)', "counted in the heartbeat"),
                   ('"clone_rule_int_skips"', "interrupt dodges sat out: in the curve rows"),
                   ('"clis": getattr(env, "clone_int_skips", 0)', "interrupt dodges sat out: in the heartbeat")):
    check(f"train.py: {what}", frag in tsrc)

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
_sys.exit(1 if FAILS else 0)

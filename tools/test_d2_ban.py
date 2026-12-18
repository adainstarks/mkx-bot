"""Checks for the d2 ban (12-12, train.py --d2-ban: no d2 except inside
combo routes) with fake game states: no game needed.

    python tools/test_d2_ban.py

Env.d2_ban: the d+2 anti-air reflex never fires (the harness of test_aa_box.py: he jumps at the bot
from 200; without the ban the d2 goes out), AirRead is never offered the d2, the get-up call under his
jump is the block. PolicyBot.D2_BAN: the d2 pick is never allowed, whatever the other rules allow
(nothing else left = guard); routes that end in d+2 (R_123, 1,2,3) still go through.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import jumps  # noqa: E402
from mkx.actions import Macro, Step, action_set, antiair_option  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import FLAG_AIRBORNE, Fighter, GameState  # noqa: E402

FAILS = []
SC, OPP = "char_scorpion_a", "char_kitana_a"
M = {m.name: m for m in action_set(SC, "Hellfire")}
AA = antiair_option(SC, "Hellfire", list(M.values()))
D2_BTN = int(M["d2"].steps[0].buttons)
WAIT1 = Macro("test_wait1", [Step(frames=1)])
FIRST_HIT = 7        # press -> its first hit at net_delay 0 (d2: start-up 8)


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def me():
    return Fighter(name=SC, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                   action=0x0000, flags=0, phase=0, move_hash=0)


class Jumper:
    """The bot stands at 0; he stands at y0 (> 0) and at frame j0 jumps at it
    (act0 on the jump's first frame: 0x2004 = his own forward jump, 0x4600 =
    launched, a juggle), 40 frames in the air; from frame `cut` he is in a hit
    reaction (still in the air)."""

    def __init__(self, y0, j0=10 ** 6, act0=0x2004, cut=None, n=400):
        self.y0, self.j0, self.act0, self.cut = y0, j0, act0, cut
        self.f, self.end = 499, 500 + n

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def jf(self):
        return self.f - self.j0          # frames into his jump

    def opp(self):
        f = self.jf()
        if f < 0 or f >= 40:
            y = self.y0 if f < 0 else self.y0 - jumps.at(OPP, 40)[0]
            return Fighter(name=OPP, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                           action=0x0000, flags=0, phase=0, move_hash=0)
        tr, z = jumps.at(OPP, f)
        a = self.act0 if (f < 20 or self.act0 != 0x2004) else 0x2005
        if self.cut is not None and self.f >= self.cut:
            a = 0x4600
        return Fighter(name=OPP, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.y0 - tr,
                       z=max(z, 2.0), action=a, flags=FLAG_AIRBORNE, phase=0, move_hash=0)

    def read(self):
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me(), p2=self.opp())


class FakeSens:
    """land_in from the script (40 frames in the air)."""

    def __init__(self, reader):
        self.r = reader

    def land_in(self, idx):
        f = self.r.jf()
        return float(40 - f) if 0 <= f < 40 else None

    def recovery(self, idx, now):
        return None


class RecPad:
    kind = "test"

    def __init__(self):
        self.sets = []
        self.frames = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


def new_env(y0, act0=0x2004, cut_at=None, box=True, lead=3):
    """Env with the anti-air on; he jumps `lead` frames after the env's first frame."""
    r = Jumper(y0, act0=act0)
    env = Env(r, RecPad())
    env.sync()
    env.next_frame()
    env.antiair = AA
    env.aa_box = box
    env._sensory = FakeSens(r)
    r.j0 = env.state.frame + lead
    if cut_at is not None:
        r.cut = r.j0 + cut_at
    return env, r


def first_d2(env, r, n0=0):
    """(jump frame of the first d2 press, its direction) in the pad's sets from n0 on."""
    f_first = r.f - len(env.pad.sets) + 1          # frame of sets[0]
    for i, (d, b) in enumerate(env.pad.sets[n0:], n0):
        if b & D2_BTN:
            return f_first + i - r.j0, d
    return None, None


def to_jump_frame(env, r, k):
    """Step until he is k frames into his jump; a pick run next starts on frame k + 1."""
    while r.jf() < k:
        env.run(WAIT1)



import numpy as np  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402

check("the anti-air option is the d2 (what the ban stops)", AA is not None and AA[0].name == "d2", AA)
check("Env.d2_ban off by default (class)", Env.d2_ban is False)

# the d+2 anti-air reflex, guarding from 200 (as test_aa_box): fires without the ban, never with it
for ban in (False, True):
    env, r = new_env(200, box=True)
    env.d2_ban = ban
    to_jump_frame(env, r, 2)
    n0 = len(env.pad.sets)
    while r.jf() < 38:
        env.run(M["block"])
    jf, _ = first_d2(env, r, n0)
    if not ban:
        check("ban off: the d2 anti-air fires on his jump from 200", jf is not None and env.antiairs == 1, (jf, env.antiairs))
    else:
        check("ban on: no d2 pressed through his whole jump, no anti-air counted, the ban counted",
              jf is None and env.antiairs == 0 and env.aa_d2_banned >= 1, (jf, env.antiairs, env.aa_d2_banned))

# the get-up call under his jump: d2 without the ban, block with it
for ban, want in ((False, "d2"), (True, "block")):
    env, r = new_env(200, box=True)
    env.d2_ban = ban
    to_jump_frame(env, r, 3)
    env.wake_air = True
    env._off_ground = env._mono
    env.getup_left = lambda: 0
    got = env.wake_call()
    check(f"get-up call with him jumping in, ban {'on' if ban else 'off'}: {want}", got == want, got)

# AirRead's choice: never the d2 with the ban
from mkx.air_read import AirRead  # noqa: E402
for ban in (False, True):
    env, r = new_env(200, box=True)
    env.d2_ban = ban
    to_jump_frame(env, r, 3)
    env.air = AirRead()
    env.antiair_aura = None
    t0 = env._jump[0] if env._jump is not None else env._mono
    env._jump = env._jump or (t0, 200.0, -1.0)
    env._air_cur = {"done": False, "t0": env._jump[0], "pick": None, "aura": False, "gap": 200.0}
    got = env._air_pick()
    if ban:
        check("AirRead with the ban: offered only the guard (no aura out): guard", got == "guard", got)
    else:
        check("AirRead without the ban: one of d2 / guard", got in ("d2", "guard"), got)

# the bot's picks
macros = list(M.values())
names = [m.name for m in macros]


class Prefers:
    """A fake network: `name` best, then guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


def new_bot(ban=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.D2_BAN = ban
    return bot


check("PolicyBot.D2_BAN off by default (class)", PolicyBot.D2_BAN is False)
for y0 in (60.0, 150.0, 300.0):
    env, r = new_env(y0, box=False)
    ok = new_bot().allowed(env)
    check(f"ban on, him standing {y0:.0f} away: d2 not allowed", ok is not None and not ok[names.index("d2")])
env, r = new_env(100.0, box=False)
check("ban off: no mask from it (d2 allowed)", (lambda ok: ok is None or ok[names.index("d2")])(new_bot(ban=False).allowed(env)))
bot = new_bot()
bot.policy = Prefers("d2")
env, r = new_env(100.0, box=False)
got = names[bot.act(env)]
check("act(): the network wants d2 -> guard, counted", got == "guard" and bot.masked_d2 == 1 and bot.d2_ban_applied >= 1,
      (got, bot.masked_d2, bot.d2_ban_applied))
for route in ("R_123", "1,2,3"):
    if route not in names:
        check(f"{route} is in the Hellfire set", False)
        continue
    bot = new_bot()
    bot.policy = Prefers(route)
    env, r = new_env(100.0, box=False)
    got = names[bot.act(env)]
    check(f"act(): the combo route {route} (ends in d+2) still goes through", got == route and bot.masked_d2 == 0, got)
# every other rule allowing only the d2 (the get-up call, forced): the ban still wins, guard instead
bot = new_bot()
bot.policy = Prefers("d2")
env, r = new_env(100.0, box=False)
env.wake_call = lambda: "d2"
got = names[bot.act(env)]
check("only the d2 left by another rule (wake_mask): the ban wins, guard", got == "guard", got)
bot = new_bot(ban=False)
bot.policy = Prefers("d2")
env, r = new_env(100.0, box=False)
check("ban off: the network's d2 goes through", names[bot.act(env)] == "d2")

# the env's own move lists: the d2 goes, the routes stay
from mkx.actions import dodge_options, interrupt_options, punish_options, whiff_options, with_routes  # noqa: E402
from mkx.punish_table import PunishTable  # noqa: E402
env, r = new_env(100.0, box=False)
env.punishers = with_routes(SC, "Hellfire", macros, punish_options(SC, "Hellfire", macros))
env.whiff_punishers = whiff_options(SC, "Hellfire", macros)
env.interrupters = interrupt_options(SC, "Hellfire", macros)
env.dodgers = dodge_options(SC, "Hellfire", macros)
env.punish_table = PunishTable(SC, "Hellfire", macros)


def has_d2(v):
    return any(getattr(x[0] if isinstance(x, tuple) else x, "name", None) == "d2" for x in (v or []))


before = {a: has_d2(getattr(env, a)) for a in ("punishers", "whiff_punishers", "interrupters", "dodgers")}
before["punish_table"] = any(getattr(o[1], "name", None) == "d2" for o in env.punish_table.options)
n_routes = sum(1 for x in env.punishers if getattr(x[0], "name", "").startswith(("R_", "1,2,3")))
check("before the ban the d2 is in some of the env's lists", any(before.values()), before)
gone = env.ban_d2()
after = {a: has_d2(getattr(env, a)) for a in ("punishers", "whiff_punishers", "interrupters", "dodgers")}
after["punish_table"] = any(getattr(o[1], "name", None) == "d2" for o in env.punish_table.options)
check("ban_d2(): the d2 is in none of them, d2_ban set", not any(after.values()) and env.d2_ban and gone >= 1, (after, gone))
check("ban_d2(): the routes in the punish list stay",
      sum(1 for x in env.punishers if getattr(x[0], "name", "").startswith(("R_", "1,2,3"))) == n_routes, n_routes)
check("ban_d2(): the exact punish table keeps its other options", len(env.punish_table.options) >= 1, len(env.punish_table.options))

# 12-13: d2 back as an anti-air (Env.d2_antiair / PolicyBot.D2_BAN_AIR_OK, train.py --d2-antiair on), the ground d2 still banned
check("Env.d2_antiair and PolicyBot.D2_BAN_AIR_OK off by default (class)", Env.d2_antiair is False and PolicyBot.D2_BAN_AIR_OK is False)
env, r = new_env(200, box=True)
env.d2_ban, env.d2_antiair = True, True
to_jump_frame(env, r, 2)
n0 = len(env.pad.sets)
while r.jf() < 38:
    env.run(M["block"])
jf, _ = first_d2(env, r, n0)
check("ban + anti-air allowed: the d2 anti-air fires on his jump from 200", jf is not None and env.antiairs == 1 and env.aa_d2_banned == 0,
      (jf, env.antiairs, env.aa_d2_banned))
env, r = new_env(200, box=True)
env.d2_ban, env.d2_antiair = True, True
to_jump_frame(env, r, 3)
env.wake_air = True
env._off_ground = env._mono
env.getup_left = lambda: 0
check("ban + anti-air allowed: the get-up call under his jump is the d2 again", env.wake_call() == "d2", env.wake_call())
picks = {}
for ban, aa in ((False, False), (True, True)):
    env, r = new_env(200, box=True)
    env.d2_ban, env.d2_antiair = ban, aa
    to_jump_frame(env, r, 3)
    env.air = AirRead()
    env.antiair_aura = None
    env._jump = env._jump or (env._mono, 200.0, -1.0)
    env._air_cur = {"done": False, "t0": env._jump[0], "pick": None, "aura": False, "gap": 200.0}
    picks[(ban, aa)] = env._air_pick()
check("ban + anti-air allowed: AirRead answers as with no ban (d2 offered again)", picks[(True, True)] == picks[(False, False)] == "d2", picks)
env, r = new_env(150.0, box=False)
env.d2_antiair = True
env.punishers = with_routes(SC, "Hellfire", macros, punish_options(SC, "Hellfire", macros))
had = has_d2(env.punishers)
env.ban_d2()
check("ban + anti-air allowed: ban_d2() still takes the d2 out of the punish lists", had and env.punishers and not has_d2(env.punishers), had)
bot = new_bot()
bot.D2_BAN_AIR_OK = True
env, r = new_env(150.0, box=False)
ok = bot.allowed(env)
check("anti-air allowed, him standing on the ground 150 away: the d2 pick still not allowed", ok is not None and not ok[names.index("d2")])
bot.policy = Prefers("d2")
got = names[bot.act(env)]
check("act(), him on the ground: the network wants d2 -> guard, counted as banned", got == "guard" and bot.masked_d2 == 1, (got, bot.masked_d2))
to_jump_frame(env, r, 20)
_me, _opp = env.seen()
ok = bot.allowed(env)
check(f"anti-air allowed, him in the air (z {float(_opp.z):.0f}): the d2 pick allowed", ok is None or ok[names.index("d2")])
got = names[bot.act(env)]
check("act(), him in the air: the network wants d2 -> d2, not counted as banned", got == "d2" and bot.masked_d2 == 1 and bot.d2_air_allowed >= 1,
      (got, bot.masked_d2, bot.d2_air_allowed))
bot = new_bot()
bot.policy = Prefers("d2")
env, r = new_env(150.0, box=False)
to_jump_frame(env, r, 20)
check("full ban (anti-air off), him in the air: the network's d2 -> guard", names[bot.act(env)] == "guard")

# 12-18 the jump-ups (PolicyBot.D2_AIR_FWD, train.py --d2-air-fwd): the air d2 pick only in his forward jump
check("PolicyBot.D2_AIR_FWD off by default (class), Env.track_jumps too", PolicyBot.D2_AIR_FWD is False and Env.track_jumps is False)
for act0, way, want in ((0x2004, "forward", True), (0x2009, "straight", False), (0x200E, "straight (take-off code)", False),
                        (0x2007, "back", False)):
    bot = new_bot()
    bot.D2_BAN_AIR_OK = bot.D2_AIR_FWD = True
    env, r = new_env(150.0, act0=act0, box=False)
    env.track_jumps = True
    to_jump_frame(env, r, 12)
    _me, _opp = env.seen()
    ok = bot.allowed(env)
    allowed = ok is None or bool(ok[names.index("d2")])
    check(f"D2_AIR_FWD, him {float(_opp.z):.0f} up in a {way} jump: d2 pick {'allowed' if want else 'not allowed'}",
          allowed == want and (bot.d2_air_fwd_masked == (0 if want else 1)), (allowed, bot.d2_air_fwd_masked, env._jump))
    bot.policy = Prefers("d2")
    got = names[bot.act(env)]
    check(f"   act(), the network wants d2 in his {way} jump -> {'d2' if want else 'not the d2'}", (got == "d2") == want, got)
bot = new_bot()
bot.D2_BAN_AIR_OK, bot.D2_AIR_FWD = True, False
env, r = new_env(150.0, act0=0x2009, box=False)
to_jump_frame(env, r, 12)
ok = bot.allowed(env)
check("D2_AIR_FWD off: the d2 pick allowed in his straight jump (as 12-13)", ok is None or ok[names.index("d2")])
bot = new_bot()
bot.D2_BAN_AIR_OK = bot.D2_AIR_FWD = True
env, r = new_env(150.0, box=False)
env.track_jumps = True
ok = bot.allowed(env)
check("D2_AIR_FWD, him on the ground: the d2 pick not allowed, not counted as an air mask",
      ok is not None and not ok[names.index("d2")] and bot.d2_air_fwd_masked == 0, bot.d2_air_fwd_masked)
src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: --d2-air-fwd default on, needs --d2-antiair, env tracks jumps, meta + curve",
      '"--d2-air-fwd", choices=("on", "off"), default="on"' in src
      and 'bot.D2_AIR_FWD = bool(bot.D2_BAN_AIR_OK and args.d2_air_fwd == "on")' in src
      and "env.track_jumps = env.track_jumps or bot.D2_AIR_FWD" in src and 'meta["d2_air_fwd"]' in src
      and '"d2_air_fwd_masked"' in src)

print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
_sys.exit(1 if FAILS else 0)

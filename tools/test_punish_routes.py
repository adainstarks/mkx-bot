"""Checks for the route punish (12-10, train.py --punish-routes, actions.ROUTE_PUNISH,
Env.punish_crouch) with fake game states: no game needed.

    "C:\\Program Files\\Python312\\python.exe" tools/test_punish_routes.py

The harness is test_predict_punish.py's: the bot blocks a Sonya move with a table row
(blockstun on frames 505-526, first free frame 527) and the game AI's record (faked) agrees.
With the switch on, the punish tries the combo routes first, each held to its first hit's
start-up and reach: a -10 or -13 at 100 gets the 2,1 Flame Aura route instead of the d2 /
b+3,2,f+2; at 200 (past standing 2's 180) the b+3 route; a -9 still the d2. When his blocked
move is a crouching one (0x5300), a punisher whose first hit is a high is passed over: a -13
gets the b+1,2 Flame Aura route (a mid), a -10 the b4 (a low; the d2 0 of 25 after Tremor's
d+4 on the copies). Also: off by default (the d2 on his crouching move, as before); the
plain punish after the blockstun and its crouch check; train.py's switch and the list it
builds.
"""
import os as _os
import subprocess
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

from mkx import movedata  # noqa: E402
from mkx.actions import (action_set, first_hit_reach, high_first, punish_options,  # noqa: E402
                         route_punish_options, whiff_options, with_routes)
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.sensory import RESULT_BLOCKED, AttackProps, Recovery  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


SC, SO, V = "char_scorpion_a", "char_sonya_a", "Hellfire"


def table_move(*advs):
    for adv in advs:
        h = next((h for h, e in sorted(movedata._hashes(SO).items())
                  if e.get("block_adv") == adv and not e.get("link")), None)
        if h is not None:
            return h, adv
    return None, None


(M9, _), (M10, _) = table_move(-9), table_move(-10)
M12, A12 = table_move(-12, -13)          # Sonya has no -12 row: her -13 stands in
M15, A15 = table_move(-15, -16, -17)
macros = {m.name: m for m in action_set(SC, V)}
PLAIN = punish_options(SC, V, list(macros.values()))
ROUTED = with_routes(SC, V, list(macros.values()), PLAIN)
WHIFFS = whiff_options(SC, V, list(macros.values()))
NAMES = [m.name for m, _, _ in WHIFFS + ROUTED]
REACH = first_hit_reach(SC, V, NAMES)
HIGHS = high_first(SC, V, NAMES)
F = 527


def fighter(action=0x0000, y=0.0, move_hash=0, name=SC, phase=0):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    """The bot blocks on frames `stun` (0x4A00); he is in `move` (action `kind`, phase 3)
    on `busy`, `gap` away."""

    def __init__(self, move=M10, gap=100.0, kind=0x5200, stun=range(505, F), busy=range(500, 560), n=300):
        self.move, self.gap, self.kind, self.stun, self.busy = move, gap, kind, set(stun), set(busy)
        self.f, self.end = 499, 500 + n

    def who(self, f):
        me = fighter(action=0x4A00 if f in self.stun else 0x0A01)
        if f in self.busy:
            opp = fighter(action=self.kind, y=self.gap, move_hash=self.move, name=SO, phase=3)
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
    """As test_predict_punish.py's: his move started on 500, the bot's blockstun F - 500
    ticks from the contact, his own breakout `window` ticks after the bot's."""

    def __init__(self, window=10, started=500, vblock=F - 500):
        self.window, self.started, self.vblock = window, started, vblock

    def recovery(self, idx, now):
        if idx != 1:
            return None
        props = AttackProps(key=1, start=0, end=0, miss=0, hit=0, block=self.vblock + self.window,
                            victim_hit=0, victim_block=self.vblock, damage=0.0, block_damage=0.0,
                            block_req=0, reach=0.0)
        return Recovery(move=1, started=self.started, props=props, reached=RESULT_BLOCKED,
                        since=now - self.started, left=None, reached_tick=self.started)


def run_block(script, window, routes=True, predict=True, crouch=None):
    env = Env(script, RecPad(script), net_delay=3)
    env.first_reach = REACH
    env.sync()
    while env.state.frame < 503:
        env.next_frame()
    env._sensory = FakeSensory(window=window)
    env.punishers = ROUTED if routes else PLAIN
    env.whiff_punishers = []
    env.high_first = HIGHS
    env.punish_crouch = routes if crouch is None else crouch
    env.predict_punish = predict
    env.pad.sets.clear()
    env.run(macros["block"])
    return env


def press_frame(env, name):
    st = macros[name].steps[0]
    d, b = int(st.direction(env.facing_right())), int(st.buttons)
    return next(((f, dd, bb) for f, dd, bb in env.pad.sets if bb == b and dd == d), None)


check("table moves found: -9, -10, -12 or -13, one of -15..-17", None not in (M9, M10, M12, M15), (A12, A15))
check("Env defaults: crouch check off, no highs listed", Env.punish_crouch is False and not Env.high_first)
check("the routes, in order, with their first hit's start-up and reach",
      [(m.name, s, r) for m, s, r in route_punish_options(SC, V, list(macros.values()))]
      == [("R_aura_21_tight", 9, 180.0), ("R_aura_b12_tight", 11, 180.0), ("R_b3", 11, 230.0), ("R_123", 9, 180.0)],
      [(m.name, s, r) for m, s, r in route_punish_options(SC, V, list(macros.values()))])
check("routed list: the routes first, then every plain move once, in its old order",
      [m.name for m, _, _ in ROUTED[4:]] == [m.name for m, _, _ in PLAIN if m.name not in
                                             ("R_aura_21_tight", "R_aura_b12_tight", "R_b3", "R_123")]
      and len(ROUTED) == len(PLAIN) + 4)
check("highs: d2, 2,1,4, the 2,1 and 1,2,3 routes; not b+3,2,f+2, b4, d1, the b+1,2 or b+3 routes",
      {"d2", "2,1,4", "R_aura_21_tight", "R_123"} <= HIGHS
      and not {"b+3,2,f+2", "b4", "d1", "R_aura_b12_tight", "R_b3"} & HIGHS, sorted(HIGHS))

# standing moves (0x5200)
env0 = run_block(Script(move=M10), 10, routes=False)
env1 = run_block(Script(move=M10), 10)
check("standing -10 at 100: off d2, on the 2,1 Flame Aura route (9 + 1 <= 10)",
      (env0.last_punish, env1.last_punish, env1.ahead_punishes) == ("d2", "R_aura_21_tight", 1),
      (env0.last_punish, env1.last_punish, env1.ahead_log))
p = press_frame(env1, "R_aura_21_tight")
check("... its 2 set on 524, as the d2's (pre 2: applies on 528 = free + 1)",
      p is not None and p[0] == 524, (p, press_frame(env0, "d2")))
env = run_block(Script(move=M9), 9)
check("standing -9: still the d2 (no route fits 9)", (env.last_punish, env.ahead_punishes) == ("d2", 1),
      env.ahead_log)
env0 = run_block(Script(move=M12), -A12, routes=False)
env1 = run_block(Script(move=M12), -A12)
check(f"standing {A12} at 100: off b+3,2,f+2, on the 2,1 route",
      (env0.last_punish, env1.last_punish) == ("b+3,2,f+2", "R_aura_21_tight"), (env0.last_punish, env1.last_punish))
env = run_block(Script(move=M12, gap=200.0), -A12)
check(f"standing {A12} at 200 (past standing 2's 180): the b+3 route (reach 230)",
      env.last_punish == "R_b3", (env.last_punish, env.ahead_log))
check("... no crouch skip counted on standing moves", env1.crouch_skips == 0 and env.crouch_skips == 0)

# his crouching moves (0x5300)
env0 = run_block(Script(move=M10, kind=0x5300), 10, routes=False)
check("crouching -10, switch off: the d2, as before (no check)", (env0.last_punish, env0.crouch_skips) == ("d2", 0),
      env0.ahead_log)
env1 = run_block(Script(move=M10, kind=0x5300), 10)
check("crouching -10, on: highs passed over, b4 (a low, 8 + 1 <= 10), one skip counted",
      (env1.last_punish, env1.ahead_punishes, env1.crouch_skips) == ("b4", 1, 1),
      (env1.last_punish, env1.crouch_skips, env1.ahead_log))
env = run_block(Script(move=M12, kind=0x5300), -A12)
check(f"crouching {A12} at 100, on: the b+1,2 Flame Aura route (a mid, 11 + 1 <= {-A12})", env.last_punish == "R_aura_b12_tight",
      (env.last_punish, env.ahead_log))
env = run_block(Script(move=M10, kind=0x5300), 10, routes=False, crouch=True)
check("the check alone (old list): crouching -10 gets b4, not the d2", env.last_punish == "b4", env.last_punish)

# the plain punish after the blockstun (predict off): start-up + 4 + 2 <= the window
w = -A15
env0 = run_block(Script(move=M15), w, routes=False, predict=False)
env1 = run_block(Script(move=M15), w, predict=False)
check(f"plain punish, standing {A15}: off the d2, on the 2,1 route (9 + 6 <= {w})",
      (env0.last_punish, env1.last_punish, env1.ahead_punishes) == ("d2", "R_aura_21_tight", 0),
      (env0.last_punish, env1.last_punish))
env = run_block(Script(move=M15, kind=0x5300), w, predict=False)
want = next(m.name for m, s, r in ROUTED if m.name not in HIGHS and s + 6 <= w and r >= 100)
check(f"plain punish, crouching {A15}: the first non-high that fits ({want}), one skip",
      (env.last_punish, env.crouch_skips) == (want, 1), (env.last_punish, env.crouch_skips))

# train.py: the switch, the list and the check
code = ("import sys; sys.argv=['x']; import train; "
        "d=train.parse_args([]); g=train.parse_args(['--punish-routes','on']); "
        "print(d.punish_routes, g.punish_routes)")
r = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True, cwd=_ROOT)
check("train.py: --punish-routes, default off", r.stdout.split()[-2:] == ["off", "on"], (r.stdout[-200:], r.stderr[-300:]))
src = open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read()
check("train.py: on puts the routes first and turns the check on; high_first and the curve counter are wired",
      'if args.punish_routes == "on" and env.punishers:' in src and "with_routes(mine.name, variation, macros" in src
      and "env.punish_crouch = True" in src and "env.high_first = high_first(" in src
      and '"crouch_skips": getattr(env, "crouch_skips", 0) - c0.get("cs", 0)' in src
      and '"punish_routes": bool(env.punish_crouch)' in src)


# version 2 (12-10 ~01:00): the whiff, free-move and projectile punishes check too
R21_B3 = [w for w in WHIFFS if w[0].name in ("R_aura_21_tight", "R_b3")]
check("whiff list: the 2,1 route (a high) before the b+3 route (a low)", [w[0].name for w in R21_B3] == ["R_aura_21_tight", "R_b3"],
      [w[0].name for w in R21_B3])


class WhiffScript(Script):
    """No block: the bot stands at 0; he is in `move` (action `kind`, phase 3) on `busy`."""

    def who(self, f):
        me = fighter(action=0x0000)
        if f in self.busy:
            return me, fighter(action=self.kind, y=self.gap, move_hash=self.move, name=SO, phase=3)
        return me, fighter(y=self.gap, name=SO)


class MissSensory:
    """His move started on 480, touched nothing, 40 frames left in it."""

    def recovery(self, idx, now):
        if idx != 1:
            return None
        props = AttackProps(key=1, start=0, end=0, miss=0, hit=0, block=0, victim_hit=0, victim_block=0,
                            damage=0.0, block_damage=0.0, block_req=0, reach=0.0)
        return Recovery(move=1, started=480, props=props, reached=0, since=now - 480, left=40, reached_tick=None)


def run_whiff(kind, crouch):
    sc = WhiffScript(move=M10, gap=150.0, kind=kind, stun=range(0), busy=range(500, 600))
    env = Env(sc, RecPad(sc), net_delay=3)
    env.first_reach = REACH
    env.sync()
    while env.state.frame < 503:
        env.next_frame()
    env._sensory = MissSensory()
    env.punishers, env.whiff_punishers = [], list(R21_B3)
    env.high_first, env.punish_crouch = HIGHS, crouch
    env.run(macros["wait"])
    return env


e0, e1, e2 = run_whiff(0x5300, False), run_whiff(0x5300, True), run_whiff(0x5200, True)
check("whiff punish, his crouching move missed: off the 2,1 route, on the b+3 route (one skip); standing: the 2,1 route",
      (e0.last_whiff, e1.last_whiff, e1.crouch_skips, e2.last_whiff, e2.crouch_skips)
      == ("R_aura_21_tight", "R_b3", 1, "R_aura_21_tight", 0),
      (e0.last_whiff, e1.last_whiff, e1.crouch_skips, e2.last_whiff, e2.whiff_log[-1:]))

JV, PURSUIT = "char_jason_a", 0xdf901bb9


class FreeScript:
    """As test_free_punish.py's: Jason in Pursuit (`action`) from frame 500, `gap` away."""

    def __init__(self, gap, action):
        self.f, self.end, self.gap, self.action = 499, 3500, gap, action

    def frame(self):
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me = Fighter(name=SC, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0x0000, flags=0, phase=0, move_hash=0)
        op = Fighter(name=JV, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=self.gap, z=0.0, action=self.action,
                     flags=0, phase=1, move_hash=PURSUIT, block_req=19, can_block=False)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


def run_free(action, crouch):
    sc = FreeScript(150.0, action)
    env = Env(sc, RecPad(sc))
    env.whiff_punishers = list(R21_B3)
    env.first_reach = REACH
    env.high_first, env.punish_crouch = HIGHS, crouch
    env.sync()
    env.next_frame()
    env.run(macros["wait"])
    return env


f0, f1, f2 = run_free(0x5300, False), run_free(0x5300, True), run_free(0x5200, True)
check("free-move punish (Pursuit faked as a crouching move): off the 2,1 route, on the b+3 route; standing: the 2,1 route",
      (f0.free_log[-1][3], f1.free_log[-1][3], f1.crouch_skips, f2.free_log[-1][3], f2.crouch_skips)
      == ("R_aura_21_tight", "R_b3", 1, "R_aura_21_tight", 0),
      (f0.free_log[-1:], f1.free_log[-1:], f2.free_log[-1:]))
src_env = open(_os.path.join(_ROOT, "mkx", "env.py"), encoding="utf-8").read()
check("the projectile punish calls the check too (no fake for it here)",
      'self._ducks(live, macro, ("proj", live.move_hash, start))' in src_env)
check("train.py records the check's version in the meta", '"punish_crouch_v": env.PUNISH_CROUCH_V if env.punish_crouch else 0'
      in open(_os.path.join(_ROOT, "train.py"), encoding="utf-8").read() and Env.PUNISH_CROUCH_V >= 2)


# version 3: the plain punish judges reach by the first hit (2,1,4's string reaches 230, its 2 180)
env0 = run_block(Script(move=M15, gap=220.0), w, routes=False, predict=False)
env1 = run_block(Script(move=M15, gap=220.0), w, predict=False)
check(f"plain punish, standing {A15} at 220: off 2,1,4 (its string's 230), on b4 (2,1,4's first hit reaches 180)",
      (env0.last_punish, env1.last_punish) == ("2,1,4", "b4"), (env0.last_punish, env1.last_punish))
env1 = run_block(Script(move=M15, gap=240.0), w, predict=False)
check(f"plain punish, standing {A15} at 240: on, nothing (no first hit reaches 240)", env1.punishes == 0, env1.last_punish)
check("version 3 recorded", Env.PUNISH_CROUCH_V == 3)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

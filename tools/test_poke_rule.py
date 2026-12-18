"""Checks for the mid-range poke rule (12-08, mkx/poke_rule.py, train.py --poke-rule;
option B of the A + B + C tournament), no game needed:
- PokeTracker: his fast ground pokes out of a free state that reach the bot (its
  hit- or blockstun while his move is on) count; armed after 3 within 30 s, with
  the range (farthest start gap + slack) and his fastest start-up; not counted:
  strings (not from a free state), air attacks, projectiles, slow moves, pokes
  that never reach, the bot already in a reaction; the window expires; the fight
  frame going back resets
- applies(): only while armed, he is free on the ground and the gap within range
- PolicyBot.poke_mask: turns away moves with first hit > his fastest + the input
  delay; keeps the fast pokes, everything passive and the X-ray; EX moves by their
  plain version's time; never empties the allowed set; counts the pick it changed
- Env feeds env.pokes from the state the bot sees (with --hide-frames, late)
- train.py: the option parses

    python tools/test_poke_rule.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import movedata, projectiles  # noqa: E402
from mkx.actions import action_set, attack_first_hits, throw_first_hits  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env, NoFight  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.poke_rule import PokeTracker, applies, poke_startup  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


def hash_of(char, key):
    return next(h for h, e in movedata._hashes(char).items() if e.get("key") == key)


SH = "char_shinnok_f"
D1 = hash_of(SH, "SH_ATTACK1DOWN")          # start-up 6
F4 = hash_of(SH, "SH_ATTACK4TOWARDS")       # 7
AIR = hash_of(SH, "AIR_ATTACK1")            # 6, a jump attack
RBX = hash_of(SH, "SH_RapidBlastEX")        # 7, a projectile
SLOW = hash_of(SH, "SH_ATTACK2")            # 15


def F(action=0x0000, move_hash=0, y=0.0, z=0.0, name=SH):
    return Fighter(name=name, life=1.0, meter=0.0, stamina=100.0, x=0.0, y=y, z=z,
                   action=action, flags=0, phase=0, move_hash=move_hash)


BOT = "char_scorpion_a"


def poke(tr, f0, h=D1, gap=180.0, contact=True, from_kind=0x0000, z=0.0, bot_before=0x0000, contact_at=5):
    """his poke started at frame f0 from from_kind; the bot goes into blockstun at f0 + contact_at"""
    tr.frame(F(bot_before, name=BOT), F(from_kind, y=gap), f0 - 1)
    for i in range(0, 14):
        f = f0 + i
        me_kind = 0x4A00 if contact and i >= contact_at else bot_before
        tr.frame(F(me_kind, name=BOT), F(0x5200, h, y=gap, z=z), f)
    for i in range(14, 30):
        tr.frame(F(0x0000, name=BOT), F(0x0000, y=gap), f0 + i)


check("poke_startup: d+1 is 6", poke_startup(F(0x5200, D1)), 6)
check("poke_startup: air attack, projectile: None", (poke_startup(F(0x5200, AIR)), poke_startup(F(0x5200, RBX))),
      (None, None))
check("RapidBlastEX is a projectile in the table", projectiles.is_projectile(SH, RBX), True)

tr = PokeTracker()
poke(tr, 100)
poke(tr, 400, gap=210.0)
check("two pokes that reached: not armed", (tr.reached, tr.armed()), (2, None))
poke(tr, 700, h=F4, gap=150.0)
check("three within 30 s: armed with the farthest gap + 20 and the fastest start-up", tr.armed(), (230.0, 6))

tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0, contact=False)
check("pokes that never reached: not counted", (tr.pokes, tr.reached, tr.armed()), (3, 0, None))
tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0, from_kind=0x5200)
check("a string's next hit (not from a free state): not a poke", (tr.pokes, tr.armed()), (0, None))
tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0, h=AIR, z=40.0)
check("air attacks: not pokes", tr.pokes, 0)
tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0, h=RBX)
check("a fast projectile (Rapid Blast EX): not a poke", tr.pokes, 0)
tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0, h=SLOW)
check("a slow move (start-up 15): not a poke", tr.pokes, 0)
tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0, bot_before=0x4600)
check("the bot already in a reaction: not counted", tr.reached, 0)
tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0, contact_at=13)       # 6 + 8 = 14 frames: the 13th is still in
check("contact within start-up + 8 frames: counted", tr.reached, 3)
tr = PokeTracker()
for f0 in (100, 1000, 1850):
    poke(tr, f0)
check("contacts at 105, 1005, 1855: armed", tr.armed() is not None, True)
tr.frame(F(name=BOT), F(y=180.0), 1906)
check("the first one 1,800 frames old: not armed any more", tr.armed(), None)
tr = PokeTracker()
for f0 in (100, 200, 300):
    poke(tr, f0)
tr.frame(F(name=BOT), F(y=180.0), 5)
check("the fight frame going back: reset", tr.armed(), None)

arm = (200.0, 6)
check("applies: armed, he free, in range", applies(arm, F(name=BOT), F(0x0000, y=190.0)), True)
check("applies: walking or crouching counts as free", (applies(arm, F(name=BOT), F(0x2001, y=150.0)),
                                                      applies(arm, F(name=BOT), F(0x0100, y=150.0))), (True, True))
check("applies: not armed", applies(None, F(name=BOT), F(y=100.0)), False)
check("applies: beyond range", applies(arm, F(name=BOT), F(y=201.0)), False)
check("applies: he is attacking (the stuff gate's case)", applies(arm, F(name=BOT), F(0x5200, D1, y=100.0)), False)
check("applies: he is in the air", applies(arm, F(name=BOT), F(0x2005, y=100.0, z=50.0)), False)
check("applies: he is in hitstun", applies(arm, F(name=BOT), F(0x4600, y=100.0)), False)

# -- PolicyBot ----------------------------------------------------------------------
macros = action_set(BOT, "Hellfire")
times = {**throw_first_hits(BOT, "Hellfire", macros), **attack_first_hits(BOT, "Hellfire", macros)}
bot = PolicyBot(macros, policy=None, epsilon=1.0, reach=None)
bot.set_poke_rule(times)
idx = bot.index
armed = SimpleNamespace(armed=lambda: (200.0, 6))
env3 = SimpleNamespace(pokes=armed, net_delay=3)
ok = bot.poke_mask(env3, F(name=BOT), F(y=150.0))
names_off = {m.name for m, k in zip(macros, ok) if not k}
check("mask (his 6 + delay 3): 1, 2, 4 and the throws turned away",
      {n for n in ("1", "2", "4", "throw", "throw_f") if n in idx} <= names_off, True)
check("mask: the fast pokes kept (3 at 8, d1 at 7, d2/d4 at 9)",
      [bool(ok[idx[n]]) for n in ("3", "d1", "d2", "d4") if n in idx], [True] * len([n for n in ("3", "d1", "d2", "d4") if n in idx]))
check("mask: nothing passive turned away", all(ok[i] for i, m in enumerate(macros) if m.name not in times
                                                and not (m.name.startswith("ex_") and m.name[3:] in times)
                                                and not ("ex_" + m.name) in times), True)
if "xray" in idx:
    check("mask: the X-ray kept (armour)", bool(ok[idx["xray"]]), True)
ex = [m.name for m in macros if m.name.startswith("ex_") and m.name[3:] in times and times[m.name[3:]] > 9]
check("mask: EX moves turned away by their plain version's time", bool(ex) and all(not ok[idx[n]] for n in ex), True)
check("mask counted", bot.poke_applied, 1)
check("mask: not armed -> None", bot.poke_mask(SimpleNamespace(pokes=SimpleNamespace(armed=lambda: None), net_delay=3),
                                               F(name=BOT), F(y=150.0)), None)
check("mask: no tracker -> None", bot.poke_mask(SimpleNamespace(pokes=None, net_delay=3), F(name=BOT), F(y=150.0)), None)
ok0 = bot.poke_mask(SimpleNamespace(pokes=armed, net_delay=0), F(name=BOT), F(y=150.0))
check("mask offline (delay 0, limit 6): 3 (8) turned away too, d1 (7) as well", (bool(ok0[idx["3"]]), bool(ok0[idx["d1"]])),
      (False, False))
off = PolicyBot(macros, policy=None, epsilon=1.0, reach=None)
check("rule not set: None", off.poke_mask(env3, F(name=BOT), F(y=150.0)), None)


# allowed(): the rule joins the others, never empties the set
class StubEnv:
    pokes, net_delay = armed, 3

    def seen(self):
        return F(name=BOT), F(y=150.0)


def quiet(b):
    for n in ("xray_ok",):
        setattr(b, n, lambda *a: True)
    for n in ("stuff_mask", "fireball_mask", "hellfire_mask", "meter_mask", "stamina_mask", "pursuit_mask",
              "aura_mask", "dead_pick_mask", "oki_timing_mask", "zoner_range_mask", "adapt_mask"):
        setattr(b, n, lambda *a: None)
    return b


b2 = quiet(PolicyBot(macros, policy=None, epsilon=1.0, reach=None))
b2.set_poke_rule(times)
al = b2.allowed(StubEnv())
check("allowed(): the poke mask applied", bool(al is not None and not al[idx["4"]] and al[idx["3"]]), True)
only_slow = np.zeros(len(macros), dtype=bool)
only_slow[idx["4"]] = True
b2.meter_mask = lambda me: only_slow.copy()
al2 = b2.allowed(StubEnv())
check("allowed(): would leave nothing -> the poke mask is dropped", (bool(al2[idx["4"]]), int(al2.sum()), b2._poke_ok),
      (True, 1, None))
b2.meter_mask = lambda me: None
q = np.zeros(len(macros))
q[idx["4"]] = 1.0
b2.policy, b2.epsilon = SimpleNamespace(q=lambda obs: q), 0.0
b2._mixup = lambda env, q, ok, pick: pick
StubEnv.obs = lambda self: 0
a = b2.act(StubEnv())
check("act(): the first choice (4) turned away and counted", (a != idx["4"], b2.masked_poke), (True, 1))


# -- Env feeds the tracker -------------------------------------------------------------
class ScriptReader:
    def __init__(self, polls, who):
        self.polls, self.i, self.who, self.p = list(polls), 0, who, None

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

    def trait(self, idx):
        return None


class Pad:
    kind = "test"

    def set(self, *a, **k):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass

    def close(self):
        pass


def who(f):
    if 1010 <= f < 1030:
        opp = F(0x5200, D1, y=180.0)
        me = F(0x4A00 if f >= 1015 else 0x0000, name=BOT)
    else:
        opp, me = F(y=180.0), F(name=BOT)
    return me, opp


def run_env(hide):
    env = Env(ScriptReader([(5000 + k, 1000 + k) for k in range(60)], who), Pad(), hide_frames=hide)
    env.pokes = PokeTracker()
    env.sync()
    seen_start = None
    try:
        for _ in range(55):
            s = env.next_frame()
            if seen_start is None and env.pokes._pending:
                seen_start = env.pokes._pending[0][0]
    except NoFight:
        pass
    return env.pokes, seen_start


tr0, st0 = run_env(0)
check("env: his poke seen at frame 1010 and counted when it reached", (st0, tr0.pokes, tr0.reached), (1010, 1, 1))
tr3, st3 = run_env(3)
check("env with --hide-frames 3: the poke seen 3 frames late, still counted", (st3, tr3.pokes, tr3.reached), (1013, 1, 1))

# -- train.py ------------------------------------------------------------------------
sys.argv = ["train.py"]
import train  # noqa: E402

check("train: --poke-rule parses", (train.parse_args(["--poke-rule"]).poke_rule, train.parse_args([]).poke_rule),
      (True, False))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

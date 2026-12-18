"""12-16 corner flip (train.py --corner-flip RATE; PolicyBot.CORNER_FLIP). Run with the torch venv:
python tools/test_1216_cflip.py"""
import os as _os
import sys as _sys
from types import SimpleNamespace as _NS
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
import numpy as np  # noqa: E402
import mkx.actions as _A  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
import train  # noqa: E402

FAILS = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


macros = _A.action_set("char_scorpion_a", "Hellfire")
names = [m.name for m in macros]
JF, G = names.index("jump_f"), names.index("guard")


def env(me_y=-1200.0, op_y=-1080.0, op_action=0x460D, me_z=0.0, free=True, me_action=0, free_in=None, link_lead=1,
        down=True, lain=9, cause=0x1234):
    me = _NS(y=me_y, z=me_z, action=me_action)
    op = _NS(y=op_y, z=0.0, action=op_action)
    return _NS(seen=lambda: (me, op), free=lambda: free, actionable=lambda: free, _free_in=lambda: free_in,
               link_lead=link_lead, oki=_NS(down=down, lain=lain, cause=cause, knockdowns=1, start=100))


SEEN = []


def bot(rate, left=41.0, tables=True):
    """left: what the fake get-up tables say he must still lie (OkiTables.rise_left); tables=False: none loaded."""
    b = PolicyBot(macros, policy=None, epsilon=0.0)
    b.CORNER_FLIP = rate
    b.last_prob = 0.5
    b.oki_gate = _NS(tables=_NS(rise_left=lambda c, l: (SEEN.append((c, l)), left)[1])) if tables else None
    return b


check("off by default", PolicyBot.CORNER_FLIP == 0.0)
check("off: the net's pick", bot(0.0).corner_flip(env(), None, G) == G)
b = bot(1.0)
check("on: back 100 from the left wall, him lying 120 in front -> jump_f (probability 1)",
      b.corner_flip(env(), None, G) == JF and b.corner_flip_picks == 1 and abs(b.last_prob - 1.0) < 1e-9)
check("on: the right wall the same way", bot(1.0).corner_flip(env(1200.0, 1080.0), None, G) == JF)
check("on: back 300 from the wall -> the net's pick", bot(1.0).corner_flip(env(-1000.0, -880.0), None, G) == G)
check("on: him behind the bot (the bot's back is to the open stage) -> the net's pick",
      bot(1.0).corner_flip(env(-1200.0, -1290.0), None, G) == G)
check("on: gap 250 -> the net's pick", bot(1.0).corner_flip(env(-1200.0, -950.0), None, G) == G)
check("on: gap 40 -> the net's pick", bot(1.0).corner_flip(env(-1200.0, -1160.0), None, G) == G)
check("on: him getting up (0x6202), not lying -> the net's pick",
      bot(1.0).corner_flip(env(op_action=0x6202), None, G) == G)
check("on: the bot in the air or not free -> the net's pick",
      bot(1.0).corner_flip(env(me_z=30.0), None, G) == G and bot(1.0).corner_flip(env(free=False), None, G) == G)
check("12:4x: the bot still in its own move (0x5204) but free when the pick's press lands (free in 1, link_lead 1)"
      " -> jump_f", bot(1.0).corner_flip(env(free=False, me_action=0x5204, free_in=1), None, G) == JF)
check("... free in 2 with link_lead 2 (online's net delay 3) -> jump_f",
      bot(1.0).corner_flip(env(free=False, me_action=0x5204, free_in=2, link_lead=2), None, G) == JF)
check("... but 6 frames of its move left, or no count -> the net's pick",
      bot(1.0).corner_flip(env(free=False, me_action=0x5204, free_in=6), None, G) == G
      and bot(1.0).corner_flip(env(free=False, me_action=0x5204, free_in=None), None, G) == G)
check("... in blockstun (0x4A01) -> the net's pick", bot(1.0).corner_flip(env(free=False, me_action=0x4A01, free_in=0), None, G) == G)
# 12-16 14:5x: no flip unless he lies long enough for the jump to land (CF_RISE_MIN by the get-up tables)
check("CF_RISE_MIN is 30", PolicyBot.CF_RISE_MIN == 30.0)
b = bot(1.0, left=24.0)
check("the get-up tables give 24 frames (his earliest rise after the sweep) -> the net's pick, counted early",
      b.corner_flip(env(), None, G) == G and b.corner_flip_early == 1 and b.corner_flip_draws == 0)
check("... 29.9 -> the net's pick; 30 -> jump_f", bot(1.0, left=29.9).corner_flip(env(), None, G) == G
      and bot(1.0, left=30.0).corner_flip(env(), None, G) == JF)
b = bot(1.0, tables=False)
check("no get-up tables loaded -> never a flip, counted early", b.corner_flip(env(), None, G) == G and b.corner_flip_early == 1)
check("tables say None (too few lengths left) -> the net's pick", bot(1.0, left=None).corner_flip(env(), None, G) == G)
check("no knockdown tracker on the env, or not down -> the net's pick",
      bot(1.0).corner_flip(_NS(seen=env().seen, free=lambda: True, actionable=lambda: True, _free_in=lambda: None,
                                link_lead=1), None, G) == G
      and bot(1.0).corner_flip(env(down=False), None, G) == G)
SEEN.clear()
bot(1.0).corner_flip(env(lain=17), None, G)
check("the tables are asked with his frames lain (17) and the cause ('?' for an unknown move of an unnamed bot)",
      SEEN == [("?", 17)])
SEEN.clear()
bot(1.0).corner_flip(env(cause=0), None, G)
check("... no cause seen -> '-'", SEEN == [("-", 9)])
ok = np.ones(len(macros), dtype=bool)
ok[JF] = False
b = bot(1.0)
check("on: a rule took jump_f away -> the net's pick, counted", b.corner_flip(env(), ok, G) == G and b.corner_flip_masked == 1)
b = bot(0.3)
got, probs = [], []
for kd in range(4000):
    b.last_prob = 0.5
    e = env()
    e.oki = _NS(knockdowns=kd, start=100 * kd, down=True, lain=9, cause=0x1234)
    got.append(b.corner_flip(e, None, G))
    probs.append(b.last_prob)
share = got.count(JF) / len(got)
check("0.3, a new knockdown each decision: about 30% jump_f, probability recorded",
      0.27 < share < 0.33 and b.corner_flip_applied == 4000 and b.corner_flip_draws == 4000
      and all(abs(p - (0.3 if g == JF else 0.35)) < 1e-9 for g, p in zip(got, probs)))


def env_kd(kd):
    e = env()
    e.oki = _NS(knockdowns=kd, start=100 * kd, down=True, lain=9, cause=0x1234)
    return e


b = bot(0.5)
per_kd = []
for kd in range(600):
    picks = {b.corner_flip(env_kd(kd), None, G) for _ in range(5)}
    per_kd.append(picks)
check("0.5 with the tracker: one coin per knockdown (each knockdown all jump_f or all the net's pick)",
      all(len(p) == 1 for p in per_kd) and b.corner_flip_draws == 600
      and 0.42 < sum(JF in p for p in per_kd) / 600 < 0.58)


# 12-16: through act(), on the path where the net's top pick is allowed (the flip used to run only when it was masked)
class _Pol:
    recurrent = False

    def q(self, obs):
        v = np.zeros(len(macros))
        v[G] = 1.0
        return v


for mask in (None, np.ones(len(macros), dtype=bool)):
    b = PolicyBot(macros, policy=_Pol(), epsilon=0.0)
    b.CORNER_FLIP = 1.0
    b.oki_gate = _NS(tables=_NS(rise_left=lambda c, l: 41.0))
    b.allowed = lambda e, _m=mask: _m
    b._final = lambda e, q, ok, pick: pick
    b._soft = lambda q, ok, pick: pick
    e = env()
    e.obs = lambda: np.zeros(4)
    check(f"act(): the net's top pick allowed ({'no mask' if mask is None else 'all allowed'}) -> the flip still runs",
          b.act(e) == JF and b.corner_flip_picks == 1)
a = train.parse_args(["--corner-flip", "0.5"]) if hasattr(train, "parse_args") else None
print("FAILS:", len(FAILS))
_sys.exit(1 if FAILS else 0)

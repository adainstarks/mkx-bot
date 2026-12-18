"""Checks for the EX-to-plain swap (12-11, PolicyBot.EX_KILL_SWAP: the network's EX special becomes its plain twin
when the plain hit kills): fake game states.
    python tools/test_ex_kill_swap.py"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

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


SC, KN = "char_scorpion_a", "char_kano_a"


class Script:
    """Every frame the same: the bot at y 0 with three bars, him `gap` away in action `act` with `life` (a fraction)."""

    def __init__(self, life=0.005, gap=600.0, n=40, act=0x0000):
        self.life, self.gap, self.act = life, gap, act
        self.f, self.end = 499, 500 + n

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        me = Fighter(name=SC, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=0.0, z=0.0,
                     action=0, flags=0, phase=0, move_hash=0)
        op = Fighter(name=KN, life=self.life, meter=0.0, stamina=100.0, x=0.0, y=self.gap, z=0.0,
                     action=self.act, flags=0, phase=0, move_hash=0)
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=me, p2=op)


class RecPad:
    kind = "test"

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        pass

    def release(self):
        pass

    def tap(self, *a, **k):
        pass


def env_at(script, frames=4):
    env = Env(script, RecPad())
    env.sync()
    while env.state.frame < 500 + frames:
        env.next_frame()
    return env


macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]


def new_bot(on=True):
    bot = PolicyBot(macros, policy=None, epsilon=0.0)
    bot.EX_KILL_SWAP = on
    return bot


class Prefers:
    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        return q


def pick_for(want, life, on=True):
    """Hell Fire picks with him in a standing hit reaction on the ground (the Hell Fire rule allows both there)."""
    bot = new_bot(on)
    bot.policy = Prefers(want)
    act = 0x4600 if "hellfire" in want else 0x0000
    return names[bot.act(env_at(Script(life=life, act=act)))], bot


check("every EX twin pair is in the Hellfire set",
      all(e in names and p in names for e, p in PolicyBot.EX_TWINS.items()),
      [(e, p) for e, p in PolicyBot.EX_TWINS.items() if e not in names or p not in names])
check("off by default (class)", PolicyBot.EX_KILL_SWAP is False)
for want, life, expect in (("ex_hellfire", 0.005, "hellfire"),      # the 12-11 case: his 0.5%
                           ("ex_hellfire", 0.054, "hellfire"),      # 0.9 x 6 = 5.4: inclusive
                           ("ex_hellfire", 0.06, "ex_hellfire"),
                           ("ex_teleport", 0.04, "teleport"), ("ex_teleport", 0.05, "ex_teleport"),
                           ("ex_fireball", 0.06, "fireball"), ("ex_fireball", 0.07, "ex_fireball"),
                           ("ex_spear", 0.02, "spear"), ("ex_spear", 0.03, "ex_spear"),
                           ("ex_flame_aura", 0.05, "flame_aura"), ("ex_flame_aura", 0.30, "ex_flame_aura")):
    got, bot = pick_for(want, life)
    check(f"network wants {want} at his {life * 100:g}%: plays {expect}", got == expect, got)
    check("... counted" if got != want else "... not counted", bot.ex_kill_swaps == (1 if got != want else 0),
          bot.ex_kill_swaps)
got, bot = pick_for("ex_hellfire", 0.0)
check("him at 0 (already down): no swap", got == "ex_hellfire" and bot.ex_kill_swaps == 0, got)
got, bot = pick_for("ex_hellfire", 0.005, on=False)
check("flag off: no swap", got == "ex_hellfire" and bot.ex_kill_swaps == 0, got)
got, bot = pick_for("3", 0.005)
check("a plain attack at his 0.5% is untouched", got == "3" and bot.ex_kill_swaps == 0, got)
got, bot = pick_for("hellfire", 0.005)
check("a plain Hell Fire stays plain", got == "hellfire" and bot.ex_kill_swaps == 0, got)
bot = new_bot()
env = env_at(Script(life=0.005, act=0x4600))
ok = np.ones(len(names), dtype=bool)
ok[names.index("hellfire")] = False
check("the plain twin masked now (e.g. the Hell Fire rule's EX-only states): the EX stays",
      names[bot.ex_kill_swap(env, ok, names.index("ex_hellfire"))] == "ex_hellfire" and bot.ex_kill_swaps == 0)
bot2 = new_bot()
bot2.policy = Prefers("ex_hellfire")
got = names[bot2.act(env_at(Script(life=0.005, act=0x460D)))]
check("him lying (0x460D, the Hell Fire rule's EX-only state): the EX Hell Fire stays", got == "ex_hellfire"
      and bot2.ex_kill_swaps == 0, got)
check("no mask (None): the swap goes through",
      names[bot.ex_kill_swap(env, None, names.index("ex_hellfire"))] == "hellfire" and bot.ex_kill_swaps == 1)
src = open("train.py", encoding="utf-8").read()
check("train.py: --ex-kill-swap auto = on with --online",
      'bot.EX_KILL_SWAP = args.ex_kill_swap == "on" or (args.ex_kill_swap == "auto" and bool(args.online))' in src)
check("train.py: recorded in meta and the curve rows", 'meta["ex_kill_swap"]' in src and '"ex_kill_swaps"' in src)
bsrc = open("mkx/bots.py", encoding="utf-8").read()
# 12-16 (a95c59a) the returns wrap _final in corner_flip (and try_run): count the return lines that call it
final_returns = [ln for ln in bsrc.splitlines() if ln.strip().startswith("return ") and "self._final(env, q, ok, " in ln]
check("all three returns of PolicyBot._act go through _final, and that ends in the swap",
      len(final_returns) == 3 and bsrc.count("self._final(env, q, ok, ") == 3
      and bsrc.count("return self.ex_kill_swap(env, ok, pick)") == 1 and "return self._mixup(" not in bsrc)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

"""Checks for the teleport rule (mkx/bots.py PolicyBot teleport_mask), no game
needed. 12-09 evening: no ex_teleport, teleport or R_tele while he could block a
hit (Fighter.can_block True); with the flag off (his moves, his hit reactions,
his combos) or unread (None) nothing is ruled out; the rest of the moves stay
untouched; act() takes the network's next choice and counts the blocked pick.

    python tools/test_tele_rule.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.actions import action_set  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


macros = action_set("char_scorpion_a", "Hellfire")
names = [m.name for m in macros]
bot = PolicyBot(macros, policy=None)
tele = sorted(names.index(n) for n in ("ex_teleport", "teleport", "R_tele"))
check("the three teleport moves found", sorted(bot._tele_i), tele)


def opp(action, can_block, z=0.0, y=300.0):
    return SimpleNamespace(action=action, z=z, y=y, life=1.0, phase=0, block_req=0,
                           name="", move_hash=0, can_block=can_block)


def only_out(ok, out):
    """ok rules out exactly the moves in `out`."""
    return ok is not None and not ok[out].any() and int(ok.sum()) == len(macros) - len(out)


for label, a in (("standing (0000)", 0x0000), ("walking (2000)", 0x2000), ("standing block (0a01)", 0x0A01),
                 ("crouch block (0b00)", 0x0B00), ("blockstun (4b00)", 0x4B00)):
    check(f"{label}, could block: the three teleports out, nothing else",
          only_out(bot.teleport_mask(opp(a, True)), tele), True)
for label, a, z in (("attacking (5200)", 0x5200, 0.0), ("being hit (4600)", 0x4600, 0.0),
                    ("juggled (4600, z 80)", 0x4600, 80.0), ("knocked down (460d)", 0x460D, 0.0),
                    ("jump attack (5200, z 120)", 0x5200, 120.0)):
    check(f"{label}, could not block: nothing ruled out", bot.teleport_mask(opp(a, False, z)), None)
check("flag not read (None): nothing ruled out", bot.teleport_mask(opp(0x0A01, None)), None)
check("no flag at all (older state): nothing ruled out",
      bot.teleport_mask(SimpleNamespace(action=0x0A01, z=0.0, y=300.0)), None)
bot.TELE_RULE = False
check("rule off: nothing ruled out while he could block", bot.teleport_mask(opp(0x0A01, True)), None)
bot.TELE_RULE = True

# a move list without the teleports: the rule has nothing to do
bare = PolicyBot([m for m in macros if m.name not in ("ex_teleport", "teleport", "R_tele")], policy=None)
check("move list without teleports: nothing ruled out", bare.teleport_mask(opp(0x0A01, True)), None)


# act(): the network wants EX teleport, then wait
class Policy:
    def __init__(self, order):
        self.order = order

    def q(self, obs):
        q = np.zeros(len(macros))
        for k, n in enumerate(self.order):
            q[names.index(n)] = 10.0 - k
        return q


# one bar, so the EX version passes the meter mask (12-05)
me = SimpleNamespace(action=0, y=0.0, z=0.0, stamina=100.0, meter=1.0 / 3.0, life=1.0, phase=0, block_req=0)
state = {"opp": opp(0x0A01, True)}
env = SimpleNamespace(seen=lambda: (me, state["opp"]), obs=lambda: np.zeros(4),
                      aura_left=lambda lead=0: 0, net_delay=0)
bot = PolicyBot(macros, policy=Policy(["ex_teleport", "R_tele", "teleport", "wait"]))
check("he is blocking: next choice that is not a teleport", names[bot.act(env)], "wait")
check("... counted", (bot.masked_tele, bot.masked_top), (1, 1))
state["opp"] = opp(0x5200, False)
check("he is attacking (can not block): EX teleport", names[bot.act(env)], "ex_teleport")
check("... not counted", (bot.masked_tele, bot.masked_top), (1, 1))
state["opp"] = opp(0x4600, False)
check("he is being hit (its own combo): EX teleport", names[bot.act(env)], "ex_teleport")
state["opp"] = opp(0x0000, None)
check("flag unread: EX teleport", names[bot.act(env)], "ex_teleport")
check("... not counted", (bot.masked_tele, bot.masked_top), (1, 1))
me.meter = 0.0
state["opp"] = opp(0x5200, False)
check("no bar, he can not block: the plain R_tele (EX out by the meter mask)", names[bot.act(env)], "R_tele")
check("... counted as a meter mask, not the teleport rule", (bot.masked_meter, bot.masked_tele), (1, 1))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

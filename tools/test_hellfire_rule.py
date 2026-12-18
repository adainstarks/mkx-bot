"""Checks for the Hell Fire rules (mkx/bots.py PolicyBot hellfire_mask), no
game needed. 12-04 evening: plain and EX Hell Fire only while the enemy is in
a hit reaction (0x46xx), the rest of the moves untouched, the network's next
choice taken instead, and the count of blocked picks. 12-05 ground rule
(HF_GROUND_RULE): plain Hell Fire and oki_hf only with the enemy on the ground
and not lying (0x460D) or held in a grab (0x4610); EX in any hit reaction; at
a projectile thrower only when the thrower is on the ground.

    python tools/test_hellfire_rule.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import movedata, projectiles  # noqa: E402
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
hf = [names.index("hellfire"), names.index("ex_hellfire")]
plain = [names.index("hellfire"), names.index("oki_hf")]
check("both Hell Fires found", sorted(bot._hf_i), sorted(hf))
check("plain Hell Fire moves found (hellfire, oki_hf)", sorted(bot._hfp_i), sorted(plain))


def opp(action, z=0.0, y=300.0, name="", move_hash=0):
    return SimpleNamespace(action=action, z=z, y=y, life=1.0, phase=0, block_req=0,
                           name=name, move_hash=move_hash)


def only_out(ok, out):
    """ok rules out exactly the moves in `out`."""
    return ok is not None and not ok[out].any() and int(ok.sum()) == len(macros) - len(out)


for label, a in (("hover (5200)", 0x5200), ("disappear (6200)", 0x6200), ("jump (2007)", 0x2007),
                 ("standing (0000)", 0x0000), ("blocking (0a01)", 0x0A01), ("blockstun (4b00)", 0x4B00),
                 ("getting up (6202)", 0x6202)):
    check(f"{label}: Hell Fires out, nothing else", only_out(bot.hellfire_mask(opp(a)), hf), True)
for label, a in (("being hit (4600)", 0x4600), ("spear stun (4609)", 0x4609)):
    check(f"{label}, on the ground: allowed", bot.hellfire_mask(opp(a)), None)
    check(f"{label}, on the ground: not the ground rule", bot._hf_ground_ok, None)
for label, a, z in (("knocked down (460d)", 0x460D, 0.0), ("held in a grab (4610)", 0x4610, 0.0),
                    ("juggled (4600, z 80)", 0x4600, 80.0), ("falling hit (4603, z 12)", 0x4603, 12.0)):
    ok = bot.hellfire_mask(opp(a, z))
    check(f"{label}: plain Hell Fire and oki_hf out, EX allowed, nothing else", only_out(ok, plain), True)
    check(f"{label}: marked as the ground rule",
          bot._hf_ground_ok is not None and not bot._hf_ground_ok[plain].any(), True)
bot.HF_GROUND_RULE = False
check("ground rule off: knocked down allowed", bot.hellfire_mask(opp(0x460D)), None)
check("ground rule off: juggled allowed", bot.hellfire_mask(opp(0x4600, 80.0)), None)
bot.HF_GROUND_RULE = True
bot.HELLFIRE_RULE = False
check("rule off: allowed in the air", bot.hellfire_mask(opp(0x5200)), None)
check("rule off: knocked down allowed", bot.hellfire_mask(opp(0x460D)), None)
bot.HELLFIRE_RULE = True

# projectile throws from range: on the ground allowed, from the air not (12-05)
LK = "char_liukang_a"
fire = next(h for h, e in movedata._hashes(LK).items() if projectiles.move_name(e) == "LK_DragonFire_TRAIT2")
check("Liu Kang's fireball is a projectile", projectiles.is_projectile(LK, fire), True)
me0 = SimpleNamespace(action=0, y=0.0, z=0.0)
n0 = bot.hellfire_throw_ok
check("ground throw from 300: allowed", bot.hellfire_mask(opp(0x5200, 0.0, 300.0, LK, fire), me0), None)
check("... counted as a throw", bot.hellfire_throw_ok - n0, 1)
check("air throw from 300: Hell Fires out",
      only_out(bot.hellfire_mask(opp(0x5200, 60.0, 300.0, LK, fire), me0), hf), True)
check("... marked as the ground rule, not counted as a throw",
      (bot._hf_ground_ok is not None, bot.hellfire_throw_ok - n0), (True, 1))
check("ground throw from 150: Hell Fires out",
      only_out(bot.hellfire_mask(opp(0x5200, 0.0, 150.0, LK, fire), me0), hf), True)
check("... not the ground rule", bot._hf_ground_ok, None)
bot.HF_GROUND_RULE = False
check("ground rule off: air throw allowed", bot.hellfire_mask(opp(0x5200, 60.0, 300.0, LK, fire), me0), None)
bot.HF_GROUND_RULE = True

# act(): the network wants Hell Fire; the rule takes its next choice
class Policy:
    def __init__(self, order):
        self.order = order

    def q(self, obs):
        q = np.zeros(len(macros))
        for k, n in enumerate(self.order):
            q[names.index(n)] = 10.0 - k
        return q


# one bar: the EX version is allowed (12-05 meter mask; tested below without it)
me = SimpleNamespace(action=0, y=0.0, z=0.0, stamina=100.0, meter=1.0 / 3.0, life=1.0, phase=0, block_req=0)
state = {"opp": opp(0x5200)}
env = SimpleNamespace(seen=lambda: (me, state["opp"]), obs=lambda: np.zeros(4),
                      aura_left=lambda lead=0: 0, net_delay=0)
bot = PolicyBot(macros, policy=Policy(["ex_hellfire", "wait"]))
check("hover: next choice taken", names[bot.act(env)], "wait")
check("hover: counted", (bot.masked_hellfire, bot.masked_top), (1, 1))
state["opp"] = opp(0x460D)
check("knocked down: EX Hell Fire", names[bot.act(env)], "ex_hellfire")
check("knocked down: not counted", (bot.masked_hellfire, bot.masked_top), (1, 1))
# 12-05 meter mask: without the bar the EX version would come out plain, so it is not allowed
me.meter = 0.3
check("knocked down, 0.9 of a bar: EX Hell Fire masked, next choice", names[bot.act(env)], "wait")
check("... counted as a meter mask", (bot.masked_meter, bot.masked_hellfire, bot.masked_top), (1, 1, 2))

# 12-05 ground rule in act(): the network wants plain, then oki_hf, then EX
me.meter = 1.0 / 3.0
bot = PolicyBot(macros, policy=Policy(["hellfire", "oki_hf", "ex_hellfire", "wait"]))
state["opp"] = opp(0x460D)
check("knocked down, wants plain: EX instead", names[bot.act(env)], "ex_hellfire")
check("... counted as the ground rule", (bot.masked_hf_ground, bot.masked_hellfire, bot.masked_top), (1, 1, 1))
state["opp"] = opp(0x4600, 80.0)
check("juggled, wants plain: EX instead", names[bot.act(env)], "ex_hellfire")
state["opp"] = opp(0x4600)
check("hit on the ground, wants plain: plain", names[bot.act(env)], "hellfire")
check("... not counted", (bot.masked_hf_ground, bot.masked_top), (2, 2))
me.meter = 0.0
state["opp"] = opp(0x460D)
check("knocked down, no bar: neither Hell Fire", names[bot.act(env)], "wait")

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

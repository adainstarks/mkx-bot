"""Checks for the dead-pick mask (12-05, mkx/bots.py PolicyBot.dead_pick_mask),
no game needed: oki_hf only while he is in a hit reaction (0x46xx), after_spear
only while he is in hitstun or the bot's own spear is out and not blocked (12-06:
before, any time the bot was not free, which a block and a crouch are too);
everything else untouched, the network's next choice taken instead, the count
of masked picks, the switch, and a stand-in env without free() left alone.

    python tools/test_dead_pick_mask.py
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
OKI, ASP, CROUCH = names.index("oki_hf"), names.index("after_spear"), names.index("crouch")
D2 = names.index("d2")
bot = PolicyBot(macros, policy=None)
check("indices found", (bot._oki_i, bot._aspear_i), (OKI, ASP))


def opp(action):
    return SimpleNamespace(action=action, y=300.0, life=1.0, phase=0, block_req=0, name="char_scorpion_a",
                           move_hash=0)


me = SimpleNamespace(action=0, y=0.0, stamina=100.0, meter=0.0, life=1.0, phase=0, block_req=0,
                     name="char_scorpion_a", move_hash=0)
SPEAR_H = next(h for h, e in __import__("mkx.movedata", fromlist=["x"])._hashes("char_scorpion_a").items()
               if e.get("func") == "SC_Spear")
st = {"opp": opp(0x0000), "free": True, "hit": False}
env = SimpleNamespace(seen=lambda: (me, st["opp"]), obs=lambda: np.zeros(4), aura_left=lambda lead=0: 0,
                      net_delay=0, free=lambda: st["free"], opponent_in_hitstun=lambda: st["hit"])


def mask(a, free, hit):
    st.update(opp=opp(a), free=free, hit=hit)
    return bot.dead_pick_mask(env, st["opp"])


for label, a in (("standing (0000)", 0x0000), ("attacking (5200)", 0x5200), ("blockstun (4b00)", 0x4B00),
                 ("jumping (2005)", 0x2005), ("getting up (2003)", 0x2003)):
    ok = mask(a, True, False)
    check(f"{label}, bot free, no hitstun: both out, nothing else",
          (ok is not None and not ok[OKI] and not ok[ASP] and int(ok.sum()) == len(macros) - 2), True)
for label, a in (("being hit (4600)", 0x4600), ("knocked down (460d)", 0x460D), ("juggled (4610)", 0x4610)):
    ok = mask(a, True, False)
    kd = int(a == 0x460D)    # 12-06 d2 audit: no d2 on him lying knocked down (bots.py)
    check(f"{label}: oki_hf allowed (after_spear still out: no hitstun)" + (", d2 out" if kd else ""),
          (ok is not None and bool(ok[OKI]) and not ok[ASP] and (not kd or not ok[D2])
           and int(ok.sum()) == len(macros) - 1 - kd), True)
    got = mask(a, True, True)
    if kd:
        check(f"{label} with hitstun: only d2 out", (got is not None and not got[D2]
                                                    and int(got.sum()) == len(macros) - 1), True)
    else:
        check(f"{label} with hitstun: nothing out", got, None)
me.action = 0x0B00                          # crouch-blocking: not free, nothing of ours out
ok = mask(0x5200, False, False)
check("bot crouch-blocking while he attacks (not free, no spear): after_spear out (12-06)",
      (ok is not None and not ok[ASP] and not ok[OKI]), True)
me.action, me.move_hash = 0x5200, SPEAR_H   # the bot's spear on its way
ok = mask(0x0000, False, False)
check("the bot's spear out, him standing: after_spear allowed, oki_hf out",
      (ok is not None and bool(ok[ASP]) and not ok[OKI]), True)
ok = mask(0x4B00, False, False)
check("the bot's spear blocked: after_spear out", (ok is not None and not ok[ASP]), True)
me.move_hash = 0x12345678                   # another move of ours (not in the table)
ok = mask(0x0000, False, False)
check("another move of ours out (not the spear): after_spear out", (ok is not None and not ok[ASP]), True)
me.action, me.move_hash = 0, 0
ok = mask(0x0000, True, True)
check("hitstun with him standing-coded: after_spear allowed, oki_hf out", (bool(ok[ASP]), bool(ok[OKI])), (True, False))
bot.DEAD_PICK_MASK = False
check("switched off: nothing out", mask(0x0000, True, False), None)
bot.DEAD_PICK_MASK = True
bare = SimpleNamespace(seen=env.seen)       # a stand-in env with no free() / hitstun check
st.update(opp=opp(0x0000))
ok = bot.dead_pick_mask(bare, st["opp"])
check("stand-in env without free(): only oki_hf out", (bool(ok[ASP]), bool(ok[OKI])), (True, False))


class Policy:
    def q(self, obs):
        q = np.zeros(len(macros))
        q[OKI], q[ASP], q[CROUCH] = 3.0, 2.0, 1.0
        return q


bot = PolicyBot(macros, policy=Policy())
st.update(opp=opp(0x0000), free=True, hit=False)
check("neutral: crouch (the next choice) instead", names[bot.act(env)], "crouch")
check("... counted once", (bot.masked_dead, bot.masked_top), (1, 1))
# being hit on the ground (12-05: with the enemy lying, plain Hell Fire and so
# oki_hf are the Hell Fire ground rule's to rule out, tools/test_hellfire_rule.py)
st.update(opp=opp(0x4600))
check("the enemy is being hit on the ground: oki_hf", names[bot.act(env)], "oki_hf")
check("... not counted", (bot.masked_dead, bot.masked_top), (1, 1))
st.update(opp=opp(0x4B00), free=False)
check("he blocks, our move still out (12-06: not the spear): crouch", names[bot.act(env)], "crouch")
check("... counted (oki_hf was first)", (bot.masked_dead, bot.masked_top), (2, 2))
me.move_hash = SPEAR_H
st.update(opp=opp(0x0000), free=False)
check("our spear on its way: after_spear", names[bot.act(env)], "after_spear")
check("... counted (oki_hf was first)", (bot.masked_dead, bot.masked_top), (3, 3))
me.move_hash = 0
st.update(opp=opp(0x0000), free=True)
bot.epsilon, bot.rng = 1.0, np.random.default_rng(0)
picks = {names[bot.act(env)] for _ in range(3000)}
check("random picks in neutral never take oki_hf / after_spear", bool(picks & {"oki_hf", "after_spear"}), False)

# 12-06 22:15: the learner's masker (mkx/target_mask.py) runs this mask through ReplayEnv,
# whose fighters() took a state only; dead_pick_mask calls env.fighters() (after_spear,
# 09:35), so a learner restarted with --masked-targets would have died on its first run
from mkx.dataset import state_from_row  # noqa: E402
from mkx.target_mask import TargetMasker  # noqa: E402
row = np.zeros(25)
row[1], row[9], row[3], row[11], row[12] = 1.0, 1.0, 100.0, 100.0, 300.0
tm = TargetMasker("char_scorpion_a", "Hellfire", names, me=0, own_bot=True)
for f in range(3):
    row[0] = 1000 + f
    tm.push(state_from_row(row, ("char_scorpion_a", "char_kitana_a")))
try:
    ok = tm.mask()
    got = (bool(ok[ASP]), bool(ok[OKI]))
except TypeError as e:
    got = f"TypeError: {e}"
check("learner's masker, bot free, him standing: runs, after_spear and oki_hf out", got, (False, False))

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

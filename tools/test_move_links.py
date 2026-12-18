"""Checks for the move-hash links (12-05, tools/build_move_hashes.py): rows
joined to script functions past the plain name match carry "link"; the net's
inputs get their frame data (features.py), while the reflexes and the
projectile code treat them as before they had a row. No game needed.

    python tools/test_move_links.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
from types import SimpleNamespace  # noqa: E402

from mkx import movedata, projectiles  # noqa: E402
from mkx.env import Env  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def entry(char, func):
    return next(((h, e) for h, e in movedata._hashes(char).items() if e.get("func") == func), (None, None))


WANT = [("char_sonya_a", "pFuncKrazyLegs", "SO_LegGrab", "alias"),
        ("char_sonya_a", "pFuncMilitaryStance_KartwheelBash", "SO_Military_DKick_TRAIT1", "alias"),
        ("char_sonya_a", "pFuncAirStrikes", "SO_Airstrike", "plural"),
        ("char_ermac_a", "pFuncTeleportAirEX", "ER_AirTeleportEX", "air"),
        ("char_ermac_a", "pFuncBurstShot", "ER_SoulBurst", "alias"),
        ("char_kitana_a", "pFuncFanTossAir", "KT_AirFanToss", "air"),
        ("char_kitana_a", "pFuncUppercut", "KT_RisingFan", "alias"),
        ("char_liukang_a", "pFuncDragonFireLow", "LK_LowFireball_TRAIT2", "alias"),
        ("char_kunglao_a", "pFuncSpinEXTrait1", "KL_SpinEX_TRAIT1", "trait"),
        ("char_kunglao_a", "pFuncHatOrbitEXTrait1", "KL_HatOrbitEX_Trait1", "trait"),
        ("char_scorpion_a", "attack3jumpforward", "AIR_ATTACK3", "jump"),
        ("char_scorpion_a", "attack1jumpup", "UP_AIR_ATTACK_PUNCH", "jump"),
        ("char_scorpion_a", "attack4jumpup", "UP_AIR_ATTACK_KICK", "jump")]
for char, func, key, rule in WANT:
    _, e = entry(char, func)
    check(f"{char[5:-2]} {func} -> {key} ({rule})", bool(e) and e.get("key") == key and e.get("link") == rule
          and "startup" in e, e)

_, e = entry("char_liukang_a", "pFuncDragonFire")
check("a plain name match has no link tag (pFuncDragonFire -> LK_DragonFire_TRAIT2)",
      bool(e) and e.get("key") == "LK_DragonFire_TRAIT2" and "link" not in e, e)
_, e = entry("char_scorpion_a", "pFuncHellFireEX")
check("the bot's own pFuncHellFireEX keeps its plain match", bool(e) and "link" not in e and e.get("key"), e)

# no linked row of the bot's own character lands in a set env.py acts on by key
own = [e for e in movedata._hashes("char_scorpion_a").values() if e.get("link")]
keys = {e["key"] for e in own}
bad = keys & (set(Env.CANCEL_WINDOW) | set(Env.CANCEL_WINDOW_BLOCK) | {"SC_Teleport"})
bad |= {k for k in keys if k.startswith(Env.AURA_KEYS)}
check("Scorpion's linked rows are only the 12 jump attacks, none in the cancel / teleport / aura sets",
      len(own) == 12 and all(e["link"] == "jump" for e in own) and not bad, (len(own), sorted(keys), bad))

# projectiles: a linked row keeps the name, class and flight it had before
for char, func in (("char_ermac_a", "pFuncBurstShot"), ("char_liukang_a", "pFuncDragonFireLow"),
                   ("char_reptile_a", "pFuncAcidspit")):
    h, e = entry(char, func)
    check(f"{char[5:-2]} {func}: named by its function, a projectile by that name as before (no start-up)",
          projectiles.move_name(e) == func and projectiles.table(char).get(h) == (None, None),
          (projectiles.move_name(e), projectiles.table(char).get(h)))
h, e = entry("char_kitana_a", "pFuncFanTossAir")
check("Kitana's air fan toss: a projectile by its name, as before (the row's start-up is not used)",
      projectiles.move_name(e) == "pFuncFanTossAir" and projectiles.table("char_kitana_a").get(h) == (None, None),
      projectiles.table("char_kitana_a").get(h))

# the unblockable escape ignores a linked row's hit level
stub = SimpleNamespace(_escaped=0, _opp_seen_move=(0x1234, 0), EARLY_UB=Env.EARLY_UB,
                       seen=lambda: (None, SimpleNamespace(action=0x5200, block_req=-1,
                                                                        move_hash=0x1234, name="char_x_a")))
# 12-06 17:40: unblockable_coming goes through Env._ub_due (the dash escape's timing)
stub.ub_escape_dash, stub.UB_ESCAPE_METER = None, Env.UB_ESCAPE_METER
stub._ub_due = lambda: Env._ub_due(stub)
real = movedata.by_hash
try:
    movedata.by_hash = lambda c, h: {"key": "X", "level_id": 4, "link": "alias"}
    linked = Env.unblockable_coming(stub)
    movedata.by_hash = lambda c, h: {"key": "X", "level_id": 4}
    plain = Env.unblockable_coming(stub)
finally:
    movedata.by_hash = real
check("unblockable escape: a level-4 row counts, a linked level-4 row does not", plain and not linked,
      (plain, linked))
# Goro's stomp (EARLY_UB, 12-05): the escape at move frame 40 less the net delay
goro = SimpleNamespace(_escaped=0, _opp_seen_move=(0x096B16A4, 100), _mono=100, net_delay=3, EARLY_UB=Env.EARLY_UB,
                       seen=lambda: (None, SimpleNamespace(action=0x5200, block_req=0, move_hash=0x096B16A4,
                                                           name="char_goro_b")))
goro.ub_escape_dash, goro.UB_ESCAPE_METER = None, Env.UB_ESCAPE_METER
goro._ub_due = lambda: Env._ub_due(goro)
first = Env.unblockable_coming(goro)
goro._mono = 136
early = Env.unblockable_coming(goro)
goro._mono = 137
due = Env.unblockable_coming(goro)
check("Goro's stomp: escape at move frame 37 (40 less delay 3), not before", (first, early, due) == (False, False, True),
      (first, early, due))

print()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
_sys.exit(1 if FAILS else 0)

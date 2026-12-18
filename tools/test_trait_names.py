"""Checks for the variation names of each fighter's traits (12-08,
tools/build_movedata.py trait_names; data/moves/mkx_moves.json).

The game numbers a fighter's variations 1-3 ('trait_tremor3' in memory, bit t
of a move row's variations mask). Which website name goes with which number
was guessed from the _TRAIT<n> in the special moves' keys, and those are asset
names: Tremor 2/3, Shinnok 1/3 and Bo' Rai Cho 2/3 came out the wrong way
round (logs and reports named the wrong variation; the bot's frame data goes
by hash and trait number and was right). Each fighter below was checked on
12-08 by the moves only one trait has (its mask) against the site's
description of each variation's moves (Tremor: trait 2 has Lava Skin and Gold
Skin = Metallic, trait 3 the crystal skin and Rock Summon = Crystalline;
Shinnok: trait 1 MoveSteal = Imposter, trait 3 the skeletal hand =
Necromancer; Bo' Rai Cho: trait 2 Drink = Drunken Master, trait 3 the cane =
Bartitsu), and against the game screen where it was seen (Tremor 3
Crystalline, Shinnok 1 Imposter and 2 Bone Shaper, Scorpion 1-3, Johnny Cage 3
A-List, Leatherface 1 Killer, Tanya 3 Pyromancer, Sub-Zero 3 Grandmaster, Liu
Kang 1 Flame Fist).

    python tools/test_trait_names.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import build_movedata as B  # noqa: E402
from mkx import movedata  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    """check(name, bool[, detail]) or check(name, got, want): the second form compares."""
    if not isinstance(ok, (bool, np.bool_)):
        got, want = ok, detail
        ok = bool(got == want)
        detail = f"got {got!r}, want {want!r}"
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# 12-08, every fighter: trait number -> the site's variation name (see above)
VERIFIED = {
    "Alien": ("Acidic", "Konjurer", "Tarkatan"),
    "Kotal Kahn": ("Blood God", "War God", "Sun God"),
    "Bo' Rai Cho": ("Dragon Breath", "Drunken Master", "Bartitsu"),
    "Cassie Cage": ("Hollywood", "Brawler", "Spec Ops"),
    "Ermac": ("Mystic", "Master of Souls", "Spectral"),
    "Goro": ("Kuatan Warrior", "Dragon Fangs", "Tigrar Fury"),
    "Jason": ("Slasher", "Relentless", "Unstoppable"),
    "Jax": ("Heavy Weapons", "Pumped Up", "Wrestler"),
    "Jacqui Briggs": ("Shotgun", "Full Auto", "High Tech"),
    "Johnny Cage": ("Fisticuffs", "Stunt Double", "A-List"),
    "Kano": ("Cutthroat", "Cybernetic", "Commando"),
    "Kenshi": ("Balanced", "Possessed", "Kenjutsu"),
    "Takeda": ("Shirai Ryu", "Lasher", "Ronin"),
    "Kitana": ("Royal Storm", "Assassin", "Mournful"),
    "Kung Lao": ("Tempest", "Buzz Saw", "Hat Trick"),
    "Kung Jin": ("Ancestral", "Bojutsu", "Shaolin"),
    "D'Vorah": ("Brood Mother", "Swarm Queen", "Venomous"),
    "Leatherface": ("Killer", "Butcher", "Pretty Lady"),
    "Liu Kang": ("Flame Fist", "Dragon's Fire", "Dualist"),
    "Ferra/Torr": ("Ruthless", "Vicious", "Lackey"),
    "Mileena": ("Piercing", "Ethereal", "Ravenous"),
    "Erron Black": ("Gunslinger", "Outlaw", "Marksman"),
    "Predator": ("Warrior", "Hunter", "Hish-Qu-Ten"),
    "Quan Chi": ("Sorcerer", "Warlock", "Summoner"),
    "Raiden": ("Thunder God", "Displacer", "Master of Storms"),
    "Reptile": ("Deceptive", "Nimble", "Noxious"),
    "Scorpion": ("Ninjitsu", "Hellfire", "Inferno"),
    "Shinnok": ("Imposter", "Bone Shaper", "Necromancer"),
    "Sonya Blade": ("Covert Ops", "Demolition", "Special Forces"),
    "Sub-Zero": ("Cryomancer", "Unbreakable", "Grandmaster"),
    "Tanya": ("Kobu Jutsu", "Dragon Naginata", "Pyromancer"),
    "Tremor": ("Aftershock", "Metallic", "Crystalline"),
    "Triborg": ("Sektor", "Cyrax", "Smoke", "Cyber Sub-Zero"),
}

site = B.parse_site()
shipped = json.load(open(os.path.join(ROOT, "data", "moves", "mkx_moves.json"), encoding="utf-8"))["characters"]
check("every fighter of the builder has a verified row", sorted(d for _, d in B.CHARS.values()), sorted(VERIFIED))
for game, (anchor, display) in B.CHARS.items():
    want = {t: n for t, n in enumerate(VERIFIED.get(display, ()), start=1)}
    if game in B.TRAIT_OVERRIDE:
        got = B.TRAIT_OVERRIDE[game]
    else:
        rows = json.loads((B.GAME / f"{game}.json").read_text())
        got = B.trait_names(rows, site.get(anchor, {"variations": [], "specials": {}}))
    check(f"trait_names: {display}", got, want)
    check(f"shipped table: {display}", {v["trait"]: v["name"] for v in shipped[game]["variations"]}, want)

# the names the logs and reports use (opp_trait -> name)
for cid, trait, want in (("char_tremor_a", "trait_tremor2", "Metallic"), ("char_tremor_a", "trait_tremor3", "Crystalline"),
                         ("char_tremor_a", "trait_tremor1", "Aftershock"), ("char_shinnok_a", "trait_shinnok1", "Imposter"),
                         ("char_shinnok_a", "trait_shinnok2", "Bone Shaper"), ("char_shinnok_a", "trait_shinnok3", "Necromancer"),
                         ("char_boraichodlc_a", "trait_boraichodlc2", "Drunken Master"),
                         ("char_boraichodlc_a", "trait_boraichodlc3", "Bartitsu"),
                         ("char_scorpion_a", "trait_scorpion2", "Hellfire"), ("char_scorpion_b", "trait_scorpion1", "Ninjitsu")):
    check(f"variation_name({cid}, {trait})", movedata.variation_name(cid, trait), want)

# the moves' variation labels follow the mask
labels = {(g, m["key"]): m["variations"] for g in ("Tremor", "Shinnok", "BoRaiChoDLC") for m in shipped[g]["moves"]}
for g, key, want in (("Tremor", "TR_LavaSkin_TRAIT3", ["Metallic"]), ("Tremor", "TR_GoldSkin_TRAIT3", ["Metallic"]),
                     ("Tremor", "TR_IronSkin_TRAIT3", ["Crystalline"]), ("Tremor", "TR_RockSummon_TRAIT3", ["Crystalline"]),
                     ("Tremor", "TR_AirQuake_TRAIT1", ["Aftershock"]), ("Shinnok", "SH_SkelSmash_TRAIT1", ["Necromancer"]),
                     ("Shinnok", "SH_MoveSteal_TRAIT1", ["Imposter"]), ("Shinnok", "SH_StaffStab_TRAIT2", ["Bone Shaper"]),
                     ("Shinnok", "SH_Amulet", ["Imposter", "Necromancer"])):
    check(f"label {g} {key}", labels.get((g, key)), want)
bo = {m["key"]: m for m in shipped["BoRaiChoDLC"]["moves"]}
check("Bo' Rai Cho d+2 in trait 3 is Bartitsu's High Sticking",
      (bo["BO_ATTACK2DOWN_TRAIT3"]["variations"], bo["BO_ATTACK2DOWN_TRAIT3"].get("name")), (["Bartitsu"], "High Sticking"))
check("Bo' Rai Cho b+3,1+3 in trait 2 is Drunken Master's Topsy-Turvy",
      (bo["BO_ATTACK3AWAY_1N3_TRAIT2"]["variations"], bo["BO_ATTACK3AWAY_1N3_TRAIT2"].get("name")),
      (["Drunken Master"], "Topsy-Turvy"))

# a variation's move list (movedata.moves: the rows with an input) holds only
# game rows of its own trait, by the mask (rows of one key can repeat with
# other masks: their union counts)
keys = lambda cid, var: {m.get("key") for m in movedata.moves(cid, var, "Special Moves")}  # noqa: E731
check("Tremor Metallic's specials have Lava Skin (it has an input), Crystalline's do not",
      ("TR_LavaSkin_TRAIT3" in keys("char_tremor_a", "Metallic"), "TR_LavaSkin_TRAIT3" in keys("char_tremor_a", "Crystalline")),
      (True, False))
for g, cid, display in (("Tremor", "char_tremor_a", "Tremor"), ("Shinnok", "char_shinnok_a", "Shinnok"),
                        ("BoRaiChoDLC", "char_boraichodlc_a", "Bo' Rai Cho")):
    masks: dict[str, int] = {}
    for r in json.loads((B.GAME / f"{g}.json").read_text()):
        if isinstance(r.get("variations"), int):
            masks[r["key"]] = masks.get(r["key"], 0) | r["variations"]
    n, wrong = 0, []
    for t, var in enumerate(VERIFIED[display], start=1):
        for sec in ("Special Moves", "Basic Attacks", "Combo Attacks"):
            for m in movedata.moves(cid, var, sec):
                if (m.get("key") or "") in masks:
                    n += 1
                    if not masks[m["key"]] >> t & 1:
                        wrong.append((var, m["key"]))
    check(f"{display}: each variation's move list has only its own trait's game moves ({n} looked at)", (n > 0, wrong), (True, []))

# the practice jump turns a name into the game's trait (a number passes through unchanged)
try:
    import jump_to_practice as J  # needs frida (the system python)
except ImportError as e:
    print(f"skip  jump_to_practice checks ({e})")
else:
    for cid, var, want in (("char_tremor_a", "Crystalline", "trait_tremor3"), ("char_tremor_a", "Metallic", "trait_tremor2"),
                           ("char_tremor_a", "3", "trait_tremor3"), ("char_shinnok_a", "Imposter", "trait_shinnok1"),
                           ("char_shinnok_a", "1", "trait_shinnok1"), ("char_shinnok_a", "Necromancer", "trait_shinnok3"),
                           ("char_boraichodlc_a", "Bartitsu", "trait_boraichodlc3"),
                           ("char_scorpion_a", "Hellfire", "trait_scorpion2")):
        check(f"jump_to_practice.trait_name({cid}, {var})", J.trait_name(cid, var), want)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)

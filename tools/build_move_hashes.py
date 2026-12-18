"""Name every move the game can tell the bot about: the hash at
CharacterAttackProc + 0x140 (Fighter.move_hash) is the FNV-1 hash of the
move's script function name (ScriptNameHash, 0x140CBC520), set from the
move's first frame. Found 12-03: the Very Hard Scorpion AI's f+4 always
carried hash('attack4towards'), d+3 hash('attack3down'), its 69-frame
unblocked special hash('pFuncHellFireEX').

This hashes every identifier in each character's scripts
(MKScript/CHAR_<Name>_A.mko and TRAIT_<Name>1-3.mko; the hash names follow-up
states too, e.g. SpearHit while the spear pulls, JumpForwardAtk2Hit) and
joins the attack functions (attack*, pFunc*) to the move table (data/moves/game/<Name>.json, from
tools/parse_mko_moves.py) by name: key SC_ATTACK1_2_3 <-> attack1_2_3,
SC_HellFireEX_TRAIT2 <-> pFuncHellFireEX (character prefix, pFunc and the
_TRAITn suffix dropped, case ignored). Functions without a table row (helpers,
follow-up states) are kept with their name only.

Links past the plain name match (12-05, LINK_RULES below): functions whose
script name differs from the table key (Sonya's pFuncKrazyLegs is the table's
SO_LegGrab), a TraitN suffix on the function, a plural, "Air" at the end of the
function and the start of the key, and the jump attacks. Each such entry
carries "link": <rule>. Code that acts on frame data at once (env.py's punish
reflex and unblockable escape, projectiles.py) keeps treating a linked entry as
it did before it had a row, until that move's numbers are checked on their own;
features.py gives its frame data to the net.

    python tools/build_move_hashes.py [--out DIR]   -> data/moves/hashes/<Name>.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME = Path(r"C:\Program Files (x86)\Steam\steamapps\common\MK10\MKScript")
TABLES = ROOT / "data" / "moves" / "game"
OUT = ROOT / "data" / "moves" / "hashes"

FIELDS = ("key", "section", "level", "level_id", "damage", "startup", "active",
          "recover", "block_adv", "hit_adv", "cancel", "variations")

# Script function -> exact table key, where the names differ. Each one checked
# against the recorded training fights (12-05): the block height the game read
# on the move's frames and the frames from its first frame to contact against
# the row's level and start-up.
ALIASES = {
    "Sonya": {"pFuncKrazyLegs": "SO_LegGrab", "pFuncKrazyLegsEX": "SO_LegGrabEX",
              "pFuncMilitaryStance": "SO_Military_TRAIT1",
              "pFuncMilitaryStance_BaseKick": "SO_Military_RKick_TRAIT1",
              "pFuncMilitaryStance_KartwheelBash": "SO_Military_DKick_TRAIT1",
              "pFuncMilitaryStance_StarsNStripes": "SO_Military_Grab_TRAIT1",
              "pFuncMilitaryStance_ExitStance": "SO_Military_Cancel_TRAIT1"},
    "Ermac": {"pFuncBurstShot": "ER_SoulBurst", "pFuncBurstShotEX": "ER_SoulBurstEX"},
    "Kitana": {"pFuncUppercut": "KT_RisingFan", "pFuncUppercutEX": "KT_RisingFanEX"},
    "LiuKang": {"pFuncDragonFireLow": "LK_LowFireball_TRAIT2",
                "pFuncDragonFireAir": "LK_AirFireball_TRAIT2",
                "pFuncDragonsRoar": "LK_Dragon",
                "pFuncFlyingSidekickTrait2": "LK_FlyKick_TRAIT2"},
    "Reptile": {"pFuncAcidspit": "RP_Spit"},
    "Nomad": {"pFuncTackle": "NO_ThrowTackle", "pFuncTackleEX": "NO_ThrowTackleEX"},
}

LINK_RULES = ("alias", "trait", "plural", "air", "jump")


def fnv1(name: str) -> int:
    h = 0x811C9DC5
    for b in name.encode():
        h = (h * 0x01000193) & 0xFFFFFFFF
        h ^= b
    return h


def functions(script_name: str) -> dict[str, str]:
    """Identifiers in the character's scripts -> file they came from."""
    out: dict[str, str] = {}
    files = [GAME / f"CHAR_{script_name}_A.mko"] + [GAME / f"TRAIT_{script_name}{i}.mko" for i in (1, 2, 3)]
    for f in files:
        if not f.exists():
            continue
        for m in re.finditer(rb"[A-Za-z_][A-Za-z0-9_]{3,63}", f.read_bytes()):
            out.setdefault(m.group().decode(), f.name)
    return out


def norm_key(key: str, prefix: str, any_case: bool = False) -> str:
    k = key
    if prefix and k.startswith(prefix + "_"):
        k = k[len(prefix) + 1:]
    # Triborg's Cyber Sub-Zero rows end in _NoTRAIT (12-04); any_case also
    # takes Kung Lao's KL_HatOrbitEX_Trait1 (12-05, for the trait rule only:
    # the plain match keeps its old keys)
    k = re.sub(r"_(TRAIT\d|NoTRAIT)$", "", k, flags=re.I if any_case else 0)
    return k.lower()


def norm_func(name: str) -> str:
    return (name[5:] if name.startswith("pFunc") else name).lower()


def link(func: str, rows: dict, rows_ci: dict, by_key: dict, aliases: dict) -> tuple[str, dict] | None:
    """(rule, table row) for a function the plain name match missed, or None."""
    if func in aliases:
        row = by_key.get(aliases[func])
        if row is None:
            print(f"  alias {func} -> {aliases[func]}: no such row")
            return None
        return "alias", row
    m = re.fullmatch(r"(.+?)_?Trait(\d)", func)
    if m:
        # pFuncSpinEXTrait1 -> KL_SpinEX_TRAIT1 (the trait's own row, never the base one)
        want = f"_trait{m.group(2)}"
        hits = [r for r in rows_ci.get(norm_func(m.group(1)), []) if r["key"].lower().endswith(want)]
        return ("trait", hits[0]) if hits else None
    n = norm_func(func)
    if n.endswith("s") and rows.get(n[:-1]):
        return "plural", rows[n[:-1]][0]                 # pFuncAirStrikes -> SO_Airstrike
    m = re.fullmatch(r"(.+?)air(ex)?", n)
    if m and rows.get(f"air{m.group(1)}{m.group(2) or ''}"):
        return "air", rows[f"air{m.group(1)}{m.group(2) or ''}"][0]   # pFuncTeleportAirEX -> ER_AirTeleportEX
    m = re.fullmatch(r"attack([1-4])jump(forward|backward|up)", func)
    if m:
        k = (f"air_attack{m.group(1)}" if m.group(2) != "up" else
             "up_air_attack_punch" if m.group(1) in "12" else "up_air_attack_kick")
        return ("jump", rows[k][0]) if rows.get(k) else None
    return None


def build(table_file: Path) -> dict | None:
    name = table_file.stem
    script = next((p.name[5:-6] for p in GAME.glob("CHAR_*_A.mko")
                   if p.name[5:-6].lower() == name.lower()), None)
    if script is None:
        return None
    moves = json.loads(table_file.read_text(encoding="utf-8"))
    # the character prefix is the most common KEY_ prefix in its table (SC_ for Scorpion)
    pre = Counter(m["key"].split("_", 1)[0] for m in moves if "_" in m["key"])
    prefix = pre.most_common(1)[0][0] if pre else ""
    rows: dict[str, list[dict]] = {}
    rows_ci: dict[str, list[dict]] = {}
    by_key: dict[str, dict] = {}
    for m in moves:
        rows.setdefault(norm_key(m["key"], prefix), []).append(m)
        rows_ci.setdefault(norm_key(m["key"], prefix, any_case=True), []).append(m)
        by_key.setdefault(m["key"], m)
    aliases = ALIASES.get(name, {})
    out = {}
    for func, src in sorted(functions(script).items()):
        entry = {"func": func, "file": src}
        attack = re.match(r"(attack\d|pFunc)", func)
        hits = rows.get(norm_func(func)) if attack else None
        if hits:
            # first row = the move itself (later rows with the same key are
            # cancels / meter-burn modifiers of it)
            entry.update({f: hits[0].get(f) for f in FIELDS})
        elif attack:
            got = link(func, rows, rows_ci, by_key, aliases)
            if got:
                entry.update({f: got[1].get(f) for f in FIELDS})
                entry["link"] = got[0]
        out[f"{fnv1(func):08x}"] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for t in sorted(TABLES.glob("*.json")):
        d = build(t)
        if d is None:
            print(f"{t.stem}: no script found")
            continue
        named = sum(1 for e in d.values() if "key" in e)
        linked = Counter(e["link"] for e in d.values() if "link" in e)
        (a.out / t.name).write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        print(f"{t.stem:14s} {len(d):5d} names, {named:3d} with frame data"
              + (f" ({sum(linked.values())} by link: {dict(linked)})" if linked else ""))


if __name__ == "__main__":
    main()

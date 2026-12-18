"""Merge every source of MKX move data into one file.

    python tools/build_movedata.py     -> data/moves/mkx_moves.json (+ summary.txt)

Sources, in order of trust:
  game   data/moves/game/*.json      the game's own move tables (parse_mko_moves.py):
                                     hit level, damage, frame data, variations
  mkk    data/moves/raw/mkksg_*.htm  MKKomplete fan site: display names and inputs
                                     for basic attacks, kombos, specials
  yt     data/moves/raw/yt_*.json    ahmz1404's combo-guide playlist: combo routes

Input notation used everywhere in the output: steps separated by ",", each step
is directions (b f u d, relative to facing) and buttons joined by "+":
1 2 3 4 = front punch, back punch, front kick, back kick; bl block; th throw;
st flip stance; in interact. Example: spear = "b,f,1", enhanced = "b,f,1+bl".
"""
from __future__ import annotations

import difflib
import html
import itertools
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "moves" / "raw"
GAME = ROOT / "data" / "moves" / "game"
OUT = ROOT / "data" / "moves"

# game file name -> (MKKomplete anchor, display name)
CHARS = {
    "Alien": ("Xenomorph", "Alien"), "Aztec": ("KotalKahn", "Kotal Kahn"),
    "BoRaiChoDLC": ("BoRaiCho", "Bo' Rai Cho"), "CageJr": ("CassieCage", "Cassie Cage"),
    "Ermac": ("Ermac", "Ermac"), "Goro": ("Goro", "Goro"),
    "Jason": ("JasonVoorhees", "Jason"), "Jax": ("JaxBriggs", "Jax"),
    "JaxJr": ("JacquiBriggs", "Jacqui Briggs"), "JohnnyCage": ("JohnnyCage", "Johnny Cage"),
    "Kano": ("Kano", "Kano"), "Kenshi": ("Kenshi", "Kenshi"),
    "KenshiJr": ("TakahashiTakeda", "Takeda"), "Kitana": ("Kitana", "Kitana"),
    "Kunglao": ("KungLao", "Kung Lao"), "KungLaoJr": ("KungJin", "Kung Jin"),
    "LadyBug": ("DVorah", "D'Vorah"), "LeatherFace": ("Leatherface", "Leatherface"),
    "LiuKang": ("LiuKang", "Liu Kang"), "MasterMale": ("FerraTorr", "Ferra/Torr"),
    "Mileena": ("Mileena", "Mileena"), "Nomad": ("ErronBlack", "Erron Black"),
    "Predator": ("Predator", "Predator"), "QuanChi": ("QuanChi", "Quan Chi"),
    "Raiden": ("Raiden", "Raiden"), "Reptile": ("Reptile", "Reptile"),
    "Scorpion": ("Scorpion", "Scorpion"), "Shinnok": ("Shinnok", "Shinnok"),
    "Sonya": ("SonyaBlade", "Sonya Blade"), "SubZero": ("SubZero", "Sub-Zero"),
    "TanyaDLC": ("Tanya", "Tanya"), "Tremor": ("Tremor", "Tremor"),
    "Triborg": ("Triborg", "Triborg"),
}
BTN = {"FP": "1", "BP": "2", "FK": "3", "BK": "4", "BL": "bl", "FS": "st",
       "TH": "th", "SI": "in", "U": "u", "D": "d", "B": "b", "F": "f"}
DIRS = {"AWAY": "b", "TOWARDS": "f", "TOWARD": "f", "DOWN": "d", "UP": "u"}


# ---- the fan site ----------------------------------------------------------

def site_lines(path: Path) -> dict[str, list[str]]:
    s = path.read_text(encoding="utf-8", errors="replace")
    marks = [(m.start(), m.group(1)) for m in re.finditer(r'<a href="#top" name="([A-Za-z0-9]+)">', s)]
    out = {}
    for k, (pos, name) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(s)
        t = re.sub(r"<br\s*/?>", "\n", s[pos:end])
        t = re.sub(r"</(tr|p|div|h\d|li|table)>", "\n", t)
        t = html.unescape(re.sub(r"<[^>]+>", "", t))
        lines = []
        for ln in t.split("\n"):
            core = ln.strip(" \t\r")
            if not core.strip():
                continue
            # detail lines are indented with non-breaking spaces / box characters
            sub = not (core[0].isascii() and (core[0].isalnum() or core[0] in "*("))
            clean = re.sub(r"[ \t\xa0]+", " ", re.sub(r"^[^A-Za-z0-9*(]+", "", core)).strip()
            if clean:
                lines.append(("~" if sub else "") + clean)
        out[name] = lines
    return out


def is_sub(line: str) -> bool:
    """Indented detail lines (marked with ~ by site_lines)."""
    return line.startswith("~")


def parse_input(rhs: str) -> dict:
    """'D, B, (FK+BL) (Also in Air) [5%]' -> {input, notes, damage}"""
    out: dict = {"raw": rhs}
    m = re.search(r"\[(\d+(?:\.\d+)?)%\]", rhs)
    if m:
        out["damage"] = float(m.group(1))
        rhs = rhs.replace(m.group(0), "")
    notes = []

    def paren(mm):
        inner = mm.group(1)
        if re.fullmatch(r"[A-Z]{1,2}(?:[+/][A-Z]{1,2})*", inner) and all(
                t in BTN for t in re.split(r"[+/]", inner)):
            return "<" + inner + ">"
        notes.append(inner)
        return ""

    rhs = re.sub(r"\(([^)]*)\)", paren, rhs)
    steps = []
    ok = True
    for tok in [t.strip() for t in rhs.split(",") if t.strip()]:
        tok = tok.strip("<>")
        parts = re.split(r"\+", tok)
        if all(p in BTN for p in parts):
            steps.append("+".join(BTN[p] for p in parts))
        elif "/" in tok and all(p in BTN for p in tok.split("/")):
            steps.append("/".join(BTN[p] for p in tok.split("/")))
        else:
            ok = False
            steps.append(tok)
    out["input"] = ",".join(steps)
    out["parsed"] = ok
    if notes:
        out["notes"] = notes
    return out


def parse_site() -> dict:
    idx, cmb = site_lines(RAW / "mkksg_index.htm"), site_lines(RAW / "mkksg_combos.htm")
    out = {}
    for name in idx:
        c = {"variations": [], "specials": {}, "xray": [], "basics": [], "kombos": []}
        section, var = "", ""
        last = None
        for ln in idx[name]:
            if ln.endswith(":") and not is_sub(ln):
                head = ln[:-1]
                if head == "Variations":
                    section = "variations"
                elif head.startswith("Special Moves"):
                    section, var = "specials", head.split(" - ", 1)[-1].strip()
                    c["specials"].setdefault(var, [])
                elif head == "X-Ray Attack":
                    section = "xray"
                else:
                    section = "other"
                continue
            if section == "variations":
                if is_sub(ln):
                    if c["variations"]:
                        c["variations"][-1]["about"] = ln[1:]
                else:
                    c["variations"].append({"name": ln})
            elif section in ("specials", "xray") and ":" in ln:
                label, rhs = ln.split(":", 1)
                if is_sub(ln):
                    if last is not None:
                        last.setdefault("modifiers", []).append(
                            {"name": label[1:].strip(), **parse_input(rhs.strip())})
                    continue
                last = {"name": label.lstrip("*").strip(), "only_here": label.startswith("*"),
                        **parse_input(rhs.strip())}
                (c["specials"][var] if section == "specials" else c["xray"]).append(last)
        section, vars_here = "", []
        for ln in cmb.get(name, []):
            if ln.endswith(":"):
                if ln.startswith("Basic Attacks"):
                    section = "basics"
                elif ln.startswith("Combos"):
                    section = "kombos"
                    vars_here = [v.strip() for v in re.sub(r"^Combos\s*-?\s*", "", ln[:-1]).split("/")]
                else:
                    section = ""
                continue
            if section and ":" in ln and not is_sub(ln) and not ln.startswith("Click"):
                label, rhs = ln.split(":", 1)
                item = {"name": label.lstrip("*").strip(), **parse_input(rhs.strip())}
                # notes can lose the ")" ("Smoke (LK-7T2"): compare without the model number
                only = [v["name"] for v in c["variations"]
                        if any(short_var(n) == short_var(v["name"]) for n in item.get("notes", []))]
                if only:
                    item["variation"] = only[0]
                elif section == "kombos" and vars_here and "Default" not in vars_here:
                    item["variation"] = "/".join(vars_here)
                c[section].append(item)
        out[name] = c
    return out


# ---- the game's keys -------------------------------------------------------

def decode_key(key: str) -> dict | None:
    """'SC_ATTACK3AWAY_2_2TOWARDS_TRAIT1' -> {'input': 'b+3,2,f+2', 'trait': 1}"""
    m = re.match(r"^[A-Z0-9]+_ATTACK(.+)$", key)
    if not m:
        return None
    body = m.group(1)
    trait = None
    tm = re.search(r"_TRAIT(\d)(?:_.*)?$", body)
    if tm:
        trait = int(tm.group(1))
        body = body[:tm.start()]
    steps = []
    for seg in body.split("_"):
        sm = re.fullmatch(r"(\d)(?:N(\d))?(AWAY|TOWARDS|TOWARD|DOWN|UP)?(?:N(\d))?", seg)
        if not sm:
            sm2 = re.fullmatch(r"(AWAY|TOWARDS|TOWARD|DOWN|UP)(\d)", seg)
            if not sm2:
                return {"input": None, "trait": trait, "undecoded": seg}
            steps.append(f"{DIRS[sm2.group(1)]}+{sm2.group(2)}")
            continue
        btns = "+".join(b for b in (sm.group(1), sm.group(2), sm.group(4)) if b)
        steps.append(f"{DIRS[sm.group(3)]}+{btns}" if sm.group(3) else btns)
    return {"input": ",".join(steps), "trait": trait}


def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    return s.replace("k", "c").replace("ph", "f")


# Variations that cannot be matched by name (12-04): Triborg has four. Read
# from his script files: TRAIT_Triborg1 has the flamethrower, missiles and
# teleport punch (Sektor), TRAIT_Triborg2 the net, bombs and chest saw (Cyrax),
# TRAIT_Triborg3 the spear, smoke bomb and stealth (Smoke); the move table's
# _NoTRAIT rows (ice ball, slide, ice bomb: Cyber Sub-Zero) carry bit 4.
TRAIT_OVERRIDE = {"Triborg": {1: "Sektor", 2: "Cyrax", 3: "Smoke", 4: "Cyber Sub-Zero"}}


def short_var(label: str) -> str:
    """The site writes Triborg's variations as 'Smoke (LK-7T2)'; the traits
    above say 'Smoke'. Compare them without the model number."""
    return "/".join(re.sub(r"\s*\(.*$", "", v).strip() for v in label.split("/"))


# Specials whose game key has a different name than the move (fuzzy matching
# can't know that the game's "SmokeBomb" is the plain Smoke Cloud). game key ->
# MKKomplete special name; name AND input are taken from that site entry.
# Checked 12-05 against the in-game move list and Practice-mode measurements
# (Trident -19, Tri-Cution -4, Smoke Bomb +5 on block). Triborg Smoke only.
SPECIAL_LINKS = {"Triborg": {
    "TB_Spear_TRAIT3": "Trident", "TB_SpearEX_TRAIT3": "Tri-Cution",
    "TB_SmokeBomb_TRAIT3": "Smoke Cloud", "TB_SmokeBombEX_TRAIT3": "Smoke Bomb",
    "TB_SmokeBombClose_TRAIT3": "Close Smoke Cloud", "TB_SmokeBombCloseEX_TRAIT3": "Close Smoke Bomb",
    "TB_SmokeBombFar_TRAIT3": "Far Smoke Cloud", "TB_SmokeBombFarEX_TRAIT3": "Far Smoke Bomb",
    "TB_TeleportDrop": "Fade-Port", "TB_TeleportDropEX": "Smoke-Port",
    "TB_TeleportAway_TRAIT3": "Smoke Away", "TB_TeleportAwayEX_TRAIT3": "Phase Away",
    "TB_TeleportForward_TRAIT3": "Smoke Forward", "TB_TeleportForwardEX_TRAIT3": "Phase Forward",
    "TB_Stealth_TRAIT3": "Dissipate", "TB_StealthEX_TRAIT3": "Evaporate",
}}
# Air-only versions: named, but no input, so an input lookup never picks the
# air row for the grounded move (the notation has no "in the air" marker).
AIR_SPECIAL_NAMES = {"Triborg": {
    "TeleportDropAir": "Fade-Port (air)", "TeleportDropAirEX": "Smoke-Port (air)",
    "AirThrow": "Air Smoke Storm",
}}


def trait_names(rows: list[dict], site: dict) -> dict[int, str]:
    """Which variation is TRAIT1/2/3: match variation-only specials by name.

    A special's trait is its row's variations mask (bit t = trait t, the
    game's own number, as in 'trait_tremor3'), not the _TRAIT<n> in its key:
    the keys are asset names, and in 9 fighters some disagree with the mask
    (12-08: Tremor's LavaSkin_TRAIT3 / GoldSkin_TRAIT3 are trait 2, Shinnok's
    SkelGrab / SkelSmash / SkelFlick _TRAIT1 are trait 3). Grouping by the key
    named Tremor 2/3, Shinnok 1/3 and Bo' Rai Cho 2/3 the wrong way round
    (checked against the game screen and the site's description of each
    variation's moves: tools/test_trait_names.py)."""
    variations = [v["name"] for v in site["variations"]]
    if len(variations) != 3:
        return {}
    keys: dict[int, list[str]] = {t: [] for t in (1, 2, 3)}
    for r in rows:
        mask = r.get("variations")
        if r["section"] != "SPECIAL MOVES" or not isinstance(mask, int):
            continue
        bits = [t for t in (1, 2, 3) if mask >> t & 1]
        if len(bits) == 1:                # only one variation has it
            keys[bits[0]].append(norm(re.sub(r"_?TRAIT\d.*$", "", r["key"], flags=re.I).split("_", 1)[-1]))
    names = {v: [norm(s["name"]) for s in site["specials"].get(v, []) if s["only_here"]]
             for v in variations}

    def score(t: int, v: str) -> float:
        if not keys[t] or not names[v]:
            return 0.0
        return sum(max(difflib.SequenceMatcher(None, k, n).ratio() for n in names[v])
                   for k in keys[t]) / len(keys[t])

    best = max(itertools.permutations(variations),
               key=lambda perm: sum(score(t, v) for t, v in zip((1, 2, 3), perm)))
    return {t: v for t, v in zip((1, 2, 3), best)}


def mask_names(mask: int, traits: dict[int, str]) -> list[str]:
    n = max(traits) if traits else 3                 # 4 for Triborg
    every = (1 << (n + 1)) - 2                        # bits 1..n
    if mask & every == every:
        return ["all"]
    return [traits.get(t, f"variation {t}") for t in range(1, n + 1) if mask & (1 << t)]


# ---- the combo guides ------------------------------------------------------

def parse_guides() -> dict[str, list[dict]]:
    path = RAW / "yt_descriptions.json"
    if not path.exists():
        return {}
    by_name = {norm(disp): game for game, (_, disp) in CHARS.items()}
    by_name.update({norm("Jacqui"): "JaxJr", norm("Ferra/Torr"): "Nomad", norm("Sonya Blade"): "Sonya"})
    out: dict[str, list[dict]] = {}
    for vid, v in json.loads(path.read_text(encoding="utf-8")).items():
        m = re.match(r"Mortal Kombat X:\s*(.+?)\s*(?:\((.+?)\))?\s*((?:Beginner|NEW|Updated|CORNER)?\s*)Combo Guide", v["title"])
        if not m:
            continue
        who = by_name.get(norm(m.group(1)))
        if not who:
            continue
        guide = {"video": vid, "title": v["title"], "published": v["published"][:10],
                 "variation": m.group(2) or "", "tag": m.group(3).strip(), "combos": []}
        section = ""
        for ln in v["description"].splitlines():
            ln = ln.strip()
            sm = re.match(r"^(?:\d\d:\d\d\s+)?\*{2,}\s*(.+?)\s*\*{2,}$", ln)
            if sm:
                section = sm.group(1).title()
                continue
            cm = re.match(r"^(\d\d:\d\d)\s+(.+)$", ln)
            if cm:
                guide["combos"].append({"at": cm.group(1), "section": section,
                                        "route": cm.group(2).strip()})
        out.setdefault(who, []).append(guide)
    for g in out.values():
        g.sort(key=lambda x: x["published"])
    return out


# ---- putting it together ---------------------------------------------------

def build() -> dict:
    site = parse_site()
    guides = parse_guides()
    data = {"notation": __doc__.split("Input notation", 1)[1].strip(), "characters": {}}
    report = []
    for game, (anchor, display) in CHARS.items():
        path = GAME / f"{game}.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        s = site.get(anchor, {"variations": [], "specials": {}, "xray": [], "basics": [], "kombos": []})
        traits = TRAIT_OVERRIDE.get(game) or trait_names(rows, s)
        prefix = next((r["key"].split("_ATTACK")[0] for r in rows if "_ATTACK" in r["key"]), "")
        by_input: dict[tuple, dict] = {}
        for item in s["basics"] + s["kombos"]:
            by_input.setdefault((item["input"], short_var(item.get("variation", ""))), item)
        moves = []
        named = 0
        for r in rows:
            mv = {k: r[k] for k in ("key", "level", "damage", "block_damage", "startup",
                                    "active", "recover", "block_adv", "hit_adv", "cancel")}
            mv["section"] = r["section"].title()
            mv["variations"] = mask_names(r["variations"], traits)
            if r["row"] == 1:
                mv["modifier"] = True
            # jumps and throws first: decode_key reads "AIR_ATTACK1" as a plain
            # "1", which gave every jump attack the standing move's input and name
            dec = None if r["key"].startswith(("AIR_ATTACK", "UP_AIR_ATTACK", "THROW")) \
                else decode_key(r["key"])
            if dec and dec.get("input"):
                mv["input"] = dec["input"]
                var = traits.get(dec["trait"], "") if dec["trait"] else ""
                if not var and len(mv["variations"]) == 1 and mv["variations"] != ["all"]:
                    var = mv["variations"][0]          # e.g. Smoke's b+2 has no _TRAIT in its key
                hit = by_input.get((dec["input"], var)) or by_input.get((dec["input"], "")) \
                    or next((v for (i, _), v in by_input.items() if i == dec["input"]), None)
                if hit:
                    mv["name"] = hit["name"]
                    named += 1
            elif r["key"].startswith(("AIR_ATTACK", "UP_AIR_ATTACK", "THROW")):
                mv["input"] = {"AIR_ATTACK1": "j.1", "AIR_ATTACK2": "j.2", "AIR_ATTACK3": "j.3",
                               "AIR_ATTACK4": "j.4", "UP_AIR_ATTACK_PUNCH": "nj.1|nj.2",
                               "UP_AIR_ATTACK_KICK": "nj.3|nj.4", "THROWTOWARDS": "f+th",
                               "THROWAWAY": "th", "THROWTOWARDSMB": "f+th,bl",
                               "THROWAWAYMB": "th,bl"}.get(r["key"], "")
            moves.append(mv)
        # specials: link the site's names/inputs to the game's keys by name
        sp_keys = [m for m in moves if m["section"] == "Special Moves" and not m.get("modifier")]
        site_sp = {}
        for var, items in s["specials"].items():
            for it in items:
                site_sp.setdefault(it["name"], {**it, "variations": []})["variations"].append(var)
        linked = 0
        manual, air_names = SPECIAL_LINKS.get(game, {}), AIR_SPECIAL_NAMES.get(game, {})
        for m in sp_keys:
            if m["key"] in air_names:
                m["name"] = air_names[m["key"]]
                continue
            if m["key"] in manual and manual[m["key"]] in site_sp:
                n = manual[m["key"]]
                m["name"], m["input"], m["link"] = n, site_sp[n]["input"], "manual"
                linked += 1
                continue
            base = norm(re.sub(r"_TRAIT\d.*$", "", m["key"]).split("_", 1)[-1])
            cands = [(difflib.SequenceMatcher(None, base, norm(n)).ratio(), n) for n in site_sp]
            if cands:
                ratio, n = max(cands)
                if ratio >= 0.72:
                    m["name"], m["input"] = n, site_sp[n]["input"]
                    m["link"] = round(ratio, 2)
                    linked += 1
        data["characters"][game] = {
            "name": display, "key_prefix": prefix,
            "variations": [{"trait": t, **next((v for v in s["variations"] if v["name"] == n), {"name": n})}
                           for t, n in sorted(traits.items())],
            "moves": moves,
            "site_specials": s["specials"], "site_xray": s["xray"],
            "combo_guides": guides.get(game, []),
        }
        basics = [m for m in moves if m["section"] in ("Basic Attacks", "Combo Attacks")]
        report.append(f"{display:<14s} moves {len(moves):3d} | basic+kombo named "
                      f"{named:2d}/{len(basics):2d} | specials linked {linked:2d}/{len(sp_keys):2d} | "
                      f"variations {', '.join(traits.get(t, '?') for t in (1, 2, 3))} | "
                      f"guides {len(guides.get(game, []))} "
                      f"({sum(len(g['combos']) for g in guides.get(game, []))} combos)")
    (OUT / "mkx_moves.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    (OUT / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return data


if __name__ == "__main__":
    build()

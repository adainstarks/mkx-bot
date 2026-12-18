"""Check the move dataset against the SuperCombo wiki and write docs/MOVES.md.

    python tools/make_moves_doc.py [Character Variation ...]

The wiki has hand-copied in-game numbers for about ten characters; comparing
them with what was parsed from the game files is an independent check of the
parser. Then a digest is written for the characters that matter most here.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data" / "moves" / "mkx_moves.json").read_text(encoding="utf-8"))
WIKI = ROOT / "data" / "moves" / "raw" / "supercombo"
WIKI_PAGES = {"Ermac": "Ermac", "CageJr": "Cassie_Cage", "LadyBug": "D_Vorah",
              "MasterMale": "Ferra_Torr", "Nomad": "Erron_Black", "JaxJr": "Jacqui_Briggs",
              "Jason": "Jason", "Alien": "Alien", "BoRaiChoDLC": "Bo_Rai_Cho", "Goro": "Goro"}
LEVELS = {"high": "High", "mid": "Mid", "low": "Low", "overhead": "Overhead", "throw": "Throw"}


def wiki_rows(page: str) -> list[dict]:
    path = WIKI / f"Mortal_Kombat_X_{page}.wiki"
    if not path.exists():
        return []
    rows = []
    for block in path.read_text(encoding="utf-8").split("\n|-"):
        cells = [c.strip() for c in re.findall(r"^\|\s?(.*)$", block, re.M)]
        cells = [c for c in cells if not c.startswith("}")]
        if len(cells) < 11:
            continue
        try:
            nums = [int(c) for c in cells[5:11]]
            dmg = float(cells[3].rstrip("%").split("-")[0])
        except ValueError:
            continue
        rows.append({"name": cells[0], "seq": cells[1], "level": cells[2], "damage": dmg,
                     "fd": tuple(nums)})
    return rows


def check() -> list[str]:
    out = []
    for game, page in WIKI_PAGES.items():
        wr = wiki_rows(page)
        if not wr or game not in DATA["characters"]:
            continue
        moves = DATA["characters"][game]["moves"]
        index = {}
        for m in moves:
            index.setdefault((m["startup"], m["active"], m["recover"], m["block_adv"],
                              m["hit_adv"], m["cancel"]), []).append(m)
        real = [r for r in wr if any(r["fd"])]
        hit = level_ok = 0
        for r in real:
            cands = index.get(r["fd"], [])
            if cands:
                hit += 1
                if any(LEVELS.get(c["level"], "") == r["level"] for c in cands):
                    level_ok += 1
        out.append(f"{DATA['characters'][game]['name']:<14s} wiki rows with numbers {len(real):3d}, "
                   f"same six frame numbers in the game files {hit:3d} "
                   f"({100 * hit / max(len(real), 1):.0f}%), hit level also the same {level_ok:3d}")
    return out


def adv(n: int) -> str:
    return f"+{n}" if n > 0 else str(n)


def table(game: str, variation: str) -> list[str]:
    c = DATA["characters"][game]
    lines = [f"### {c['name']} ({variation})", ""]
    for section in ("Basic Attacks", "Combo Attacks", "Special Moves", "Xray"):
        rows = [m for m in c["moves"] if m["section"] == section and not m.get("modifier")
                and ("all" in m["variations"] or variation in m["variations"])]
        # a variation's version replaces the generic move with the same input
        own = {m.get("input") for m in rows if variation in m["variations"]}
        rows = [m for m in rows if variation in m["variations"] or m.get("input") not in own
                or not m.get("input")]
        if not rows:
            continue
        lines += [f"**{section}**", "",
                  "| Move | Input | Hits | Dmg % | Start | Active | Recover | On block | On hit | Cancel |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m in rows:
            lines.append(f"| {m.get('name') or m['key']} | {m.get('input', '') or ''} | {m['level']} | "
                         f"{m['damage']:g} | {m['startup']} | {m['active']} | {m['recover']} | "
                         f"{adv(m['block_adv'])} | {adv(m['hit_adv'])} | {m['cancel']} |")
        lines.append("")
    normals = [m for m in c["moves"] if m["section"] in ("Basic Attacks", "Combo Attacks")
               and not m.get("modifier") and ("all" in m["variations"] or variation in m["variations"])]
    lows = sorted({m.get("input", m["key"]) for m in normals if m["level"] == "low"})
    ovh = sorted({m.get("input", m["key"]) for m in normals if m["level"] == "overhead"})
    fast = sorted((m for m in normals if m["section"] == "Basic Attacks" and m["startup"] > 0),
                  key=lambda m: m["startup"])[:4]
    unsafe = sorted((m for m in normals if m["block_adv"] <= -10), key=lambda m: m["block_adv"])[:8]
    plus = [m for m in normals if m["block_adv"] > 0]
    lines += ["**What a bot needs from this**", "",
              f"- Lows (must be blocked crouching): {', '.join(lows) or 'none'}",
              f"- Overheads (must be blocked standing): {', '.join(ovh) or 'none'}",
              "- Fastest normals: " + ", ".join(f"{m.get('input')} ({m['startup']}f)" for m in fast),
              "- Most punishable when blocked: " + ", ".join(
                  f"{m.get('input')} ({m['block_adv']})" for m in unsafe),
              "- Plus on block: " + (", ".join(f"{m.get('input')} ({adv(m['block_adv'])})" for m in plus) or "none"),
              ""]
    guides = c.get("combo_guides", [])
    wanted = [g for g in guides if not g["variation"] or variation.lower()[:5] in g["variation"].lower()
              or g["variation"].lower()[:5] in variation.lower()]
    for g in wanted:
        lines += [f"**Combo routes: {g['title']}** ({g['published']}, "
                  f"https://www.youtube.com/watch?v={g['video']})", ""]
        section = None
        for k in g["combos"]:
            if k["section"] != section:
                section = k["section"]
                lines.append(f"- *{section or 'Midscreen'}*")
            lines.append(f"  - `{k['route']}`")
        lines.append("")
    return lines


def main() -> None:
    pairs = sys.argv[1:] or ["Scorpion", "Ninjitsu", "Scorpion", "Hellfire", "SubZero", "Grandmaster"]
    chk = check()
    print("\n".join(chk))
    n_moves = sum(len(c["moves"]) for c in DATA["characters"].values())
    n_combos = sum(len(g["combos"]) for c in DATA["characters"].values() for g in c["combo_guides"])
    doc = ["# MKX move data", "",
           f"`data/moves/mkx_moves.json` holds {n_moves} move rows for "
           f"{len(DATA['characters'])} characters and {n_combos} combo routes.", "",
           "## Where it comes from", "",
           "- **Hit level, damage, frame data, variations:** the game's own move tables, read from "
           "`MKScript/CHAR_*_A.mko` in the install folder (`tools/parse_mko_moves.py`). These are "
           "the numbers the pause menu's Move List shows.",
           "- **Display names and special-move inputs:** the MKKomplete fan site, joined to the "
           "game's rows by input (basic attacks, kombos) or by name (specials; the `link` field is "
           "the match score and low ones are guesses).",
           "- **Combo routes:** the descriptions of ahmz1404's combo-guide playlist (97 videos, "
           "2015 to 2019; later videos are post-patch).", "",
           "Notation: `b f u d` are back, forward, up, down; `1 2 3 4` are front punch, back punch, "
           "front kick, back kick; `bl` block; `th` throw. `b,f,1` is back, forward, front punch. "
           "In combo routes `~` means cancel into, `mb` meter burn, `njp` neutral jump punch, "
           "`run` forward, forward + block.", "",
           "Columns: start-up, active and recover are frames (60 per second). On block / on hit are "
           "the attacker's frame advantage: negative means the defender moves first. Cancel is the "
           "frame a special can be cancelled into.", "",
           "## Check against the SuperCombo wiki", "",
           "The wiki has hand-copied in-game numbers for some characters. Share of its rows whose six "
           "frame numbers appear in the game-file data:", "", "```"] + chk + ["```", ""]
    doc += ["## Digests", ""]
    for game, var in zip(pairs[0::2], pairs[1::2]):
        doc += table(game, var)
    (ROOT / "docs" / "MOVES.md").write_text("\n".join(doc) + "\n", encoding="utf-8")
    print("wrote docs/MOVES.md,", len(doc), "lines")


if __name__ == "__main__":
    main()

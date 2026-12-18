"""Step 2: turn a cleaned session into the bot's training format.

    python tools/human_runs.py SESSION      (after tools/human_clean.py)

One run folder per player per stretch in data/human_runs/, readable by
mkx.dataset.RunLoader exactly like the bot's own runs:

  * every game frame of the stretch as a raw row (both fighters' state and
    the player's own decoded input), and
  * the player's play cut into decisions in the bot's vocabulary: what they
    pressed, turned into the macro the bot would have used ("block_low",
    "walk_f", "d2", "spear", the "2,1,4" string ...), with the damage dealt
    and taken over it.

Moves the bot's list does not have (Hellfire's fireball, jump attacks,
other characters' specials) keep a label of their own and are appended to the
run's move list; the learner skips them without breaking the chain.

How a press becomes a label:
  * attacks are anchored on the frames where the game starts a move (attack
    phase goes to 1). The press that caused it is the latest new attack
    button in the 15 frames before (online it is usually the same frame or
    the one before; longer gaps are presses buffered during the previous
    move). Moves that follow while the fighter never leaves the attacking
    state form a string, cut to strings the character really has. A motion
    in the 15 frames before a press that matches one of the character's
    specials makes it that special. Throw button or 1+3: throw. In the air:
    jump attack. LT+RT: X-ray.
  * otherwise what is held: block (low with down), crouch, jumps, walking,
    a quick re-press of a direction = dash, nothing = wait; cut into 6-frame
    decisions like the bot's.
Each attack label is checked against the game: the start-up of the move in
the table should match the start-up the game actually showed (agreement).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import inputs as I  # noqa: E402
from mkx import movedata  # noqa: E402
from mkx.actions import SPECIAL_INPUTS, action_set, special_name  # noqa: E402
from mkx.features import Featurizer  # noqa: E402
from mkx.pad import Btn  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

HOLD = 6
RUN_INTO = 6      # 12-15: a run an attack comes out of within this many frames of its end is `run`
MOTION_WINDOW = 15
PRESS_WINDOW = 15
ATTACK_BTNS = Btn.FP | Btn.BP | Btn.FK | Btn.BK
BTN_DIGIT = {Btn.FP: "1", Btn.BP: "2", Btn.FK: "3", Btn.BK: "4"}
SCORPION_SPECIALS = {"b,f,1": "spear", "d,b,3": "teleport", "b,f,4": "takedown",
                     "b,f,1+bl": "ex_spear", "d,b,3+bl": "ex_teleport"}


def char_id(display: str) -> tuple[str, str]:
    """'Sub-Zero (Grandmaster)' -> ('char_subzero_a', 'Grandmaster')."""
    name, var = re.match(r"^(.*?)\s*\((.*)\)$", display).groups()
    for key, c in movedata._data()["characters"].items():
        if c["name"] == name:
            return f"char_{key.lower()}_a", var
    raise KeyError(display)


def specials_of(character: str, variation: str) -> list[tuple]:
    """[(motion tokens, button digit, needs block, name, input), ...], longest motion first."""
    c = movedata.info(character)
    out = []
    for var in ("Default", variation):
        for sp in c["site_specials"].get(var, []):
            inp = sp.get("input", "")
            if not sp.get("parsed", True) or not inp or "," not in inp:
                continue
            toks = inp.split(",")
            m = re.fullmatch(r"([1-4])(\+bl)?", toks[-1])
            if not m or not all(t in ("u", "d", "f", "b") for t in toks[:-1]):
                continue
            out.append((toks[:-1], m.group(1), bool(m.group(2)), sp["name"], inp))
    seen, uniq = set(), []
    for o in sorted(out, key=lambda o: -len(o[0])):
        if o[4] not in seen:
            seen.add(o[4])
            uniq.append(o)
    return uniq


def motion_in(window: list[str], motion: list[str]) -> bool:
    """Do the motion's directions appear in order in the window of tokens?"""
    k = 0
    for tok in window:
        if k < len(motion) and tok and (tok == motion[k] or (len(tok) == 2 and motion[k] in tok)):
            k += 1
            if k == len(motion):
                return True
    return False


def table_startups(character: str, variation: str) -> dict[str, set[int]]:
    """input notation -> start-ups in the move table (for the agreement check)."""
    out: dict[str, set[int]] = {}
    for section in ("Basic Attacks", "Combo Attacks", "Special Moves"):
        for m in movedata.moves(character, variation, section):
            out.setdefault(m["input"], set()).add(m["startup"])
    return out


def valid_notations(character: str, variation: str) -> set[str]:
    """Normals and kombo strings the character really has, in input notation."""
    out = set()
    for section in ("Basic Attacks", "Combo Attacks"):
        for m in movedata.moves(character, variation, section):
            out.add(m["input"])
    return out


def bot_name(notation: str) -> str:
    """'d+1' -> 'd1' (the bot's names for single normals); strings unchanged."""
    return notation.replace("+", "") if re.fullmatch(r"[dfb]\+[1-4]", notation) else notation


def label_player(c: dict, me: int, character: str, variation: str):
    """-> (decisions [(start, end, label, check)], stats) for one player."""
    p, q = me + 1, 2 - me
    n = len(c["frame"])
    facing = c[f"y{p}"] <= c[f"y{q}"]
    dirs = I.directions(c[f"input{p}"])
    btns = I.buttons(c[f"input{p}"])
    rel = I.relative(dirs, facing)
    new = btns & ~np.r_[0, btns[:-1]]
    phase = c[f"phase{p}"].astype(int)
    kind = (c[f"action{p}"].astype(np.int64) >> 8) & 0xFF
    attacking = np.isin(kind, (0x52, 0x53, 0x12, 0x42))
    # 12-15: the run (state 0x2014, and the forward dash 0x2010 straight into it). Forward, forward with block
    # held was labelled block (and the frames around it wait or walk): the Bo' Rai Cho people's 95 run decisions
    # were block 54, wait 26, walk 14, never run, and the margin loss held run under every pick of theirs. A run
    # that an attack comes out of (within RUN_INTO frames of its end) is `run` (the Bo' Rai Cho run-in), else
    # `walk_f` (closing in, no attack)
    act16 = c[f"action{p}"].astype(np.int64) & 0xFFFF
    running = act16 == 0x2014
    t = len(running) - 1
    while t > 0:
        if running[t] and not running[t - 1] and act16[t - 1] == 0x2010:
            u = t - 1
            while u >= 0 and act16[u] == 0x2010:
                running[u] = True
                u -= 1
            t = u
        else:
            t -= 1
    run_end = np.full(len(running), -1, dtype=np.int64)
    t = 0
    while t < len(running):
        if running[t]:
            u = t
            while u < len(running) and running[u]:
                u += 1
            run_end[t:u] = u
            t = u
        else:
            t += 1
    air = (c[f"flags{p}"].astype(np.int64) & 0x8) != 0
    specials = specials_of(character, variation)
    startups = table_startups(character, variation)
    valid = valid_notations(character, variation)

    def note_at(j: int) -> str:
        b = new[j] & ATTACK_BTNS
        digits = "+".join(d for bit, d in BTN_DIGIT.items() if b & bit)
        r = rel[j]
        pre = "d" if r.startswith("d") else ("f" if r == "f" else ("b" if r == "b" else ""))
        return (pre + "+" if pre else "") + digits

    def special_at(j: int):
        digit = note_at(j)[-1:]
        win = rel[max(0, j - MOTION_WINDOW):j + 1]
        for motion, d, needs_bl, name, inp in specials:
            if d == digit and (not needs_bl or btns[j] & Btn.BLOCK) and motion_in(win, motion):
                lab = special_name(character, variation, inp)
                return lab or f"sp:{name}", inp
        return None

    def s1_at(h: int) -> int:
        k = h
        while k < n and phase[k] == 1:
            k += 1
        return k - h

    # 1. the game's move starts, each with the press that caused it
    hits = []
    for h in range(1, n):
        if phase[h] == 1 and phase[h - 1] != 1:
            press = next((j for j in range(h, max(-1, h - PRESS_WINDOW - 1), -1)
                          if new[j] & (ATTACK_BTNS | Btn.THROW)), None)
            hits.append({"h": h, "press": press, "s1": s1_at(h), "air": bool(air[h])})
    # 2. group hits into moves (still attacking in between); drop extra hits of one press
    groups: list[list[dict]] = []
    for hit in hits:
        prev = groups[-1][-1] if groups else None
        same_move = (prev is not None and hit["h"] - prev["h"] <= 60
                     and bool(attacking[prev["h"]:hit["h"]].all()))
        prev_press = prev["press"] if (prev is not None and prev["press"] is not None) else -1
        if same_move and (hit["press"] is None or hit["press"] <= prev_press):
            continue                               # a further hit of the same input
        if same_move:
            groups[-1].append(hit)
        else:
            groups.append([hit])
    # 3. label each group: throws, jump attacks, specials, normals and strings
    attacks = []                                   # (press frame, label, check, delay)
    for g in groups:
        k = 0
        while k < len(g):
            hit = g[k]
            j = hit["press"]
            if j is None:
                attacks.append((max(0, hit["h"] - 1), "attack?", None, None))
                k += 1
                continue
            if new[j] & Btn.THROW or (new[j] & Btn.FP and new[j] & Btn.FK):
                attacks.append((j, "throw_f" if rel[j] == "f" else "throw", None, hit["h"] - j))
                break
            if hit["air"]:
                attacks.append((j, "jump_attack", None, hit["h"] - j))
                k += 1
                continue
            sp = special_at(j)
            if sp:
                # not checked against start-up: projectiles, stances and
                # teleports do not show a normal start-up/active pattern
                attacks.append((j, sp[0], None, hit["h"] - j))
                k += 1
                continue
            notes = []
            for hh in g[k:]:
                if hh["press"] is None or hh["air"] or special_at(hh["press"]):
                    break
                notes.append(note_at(hh["press"]))
            best = 1
            for L in range(len(notes), 0, -1):
                if ",".join(notes[:L]) in valid:
                    best = L
                    break
            notation = ",".join(notes[:best]) if notes else note_at(j)
            first = notes[0] if notes else note_at(j)
            exp = startups.get(first)
            chk = None if not exp else min(abs(hit["s1"] + 1 - e) for e in exp) <= 2
            attacks.append((j, bot_name(notation), chk, hit["h"] - j))
            k += max(best, 1)
    attacks.sort()
    # drop duplicate decisions at the same press frame (keep the first)
    uniq, seen = [], set()
    for a in attacks:
        if a[0] not in seen:
            seen.add(a[0])
            uniq.append(a)
    attacks = uniq
    # 4. the timeline: attack decisions, and what is held in between
    out = []
    starts = [a[0] for a in attacks] + [n]
    i, ai = 0, 0
    while i < n:
        while ai < len(attacks) and attacks[ai][0] < i:
            ai += 1                                # an attack inside the previous one
        if ai < len(attacks) and attacks[ai][0] == i:
            j0, lab, chk, _ = attacks[ai]
            e = min(n, max(j0 + 1, min(starts[ai + 1], j0 + 20)))
            out.append((i, e, lab, chk))
            i = e
            ai += 1
            continue
        limit = starts[ai] if ai < len(attacks) else n
        r = rel[i]
        blk = bool(btns[i] & Btn.BLOCK)
        if running[i]:
            label = "run" if limit - run_end[i] <= RUN_INTO else "walk_f"
        elif blk:
            label = "block_low" if r.startswith("d") else "block"
        elif r.startswith("u"):
            label = {"u": "jump", "uf": "jump_f", "ub": "jump_b"}[r]
        elif r.startswith("d"):
            label = "crouch"
        elif r in ("f", "b"):
            back = rel[max(0, i - 12):i]
            dash = (i > 0 and rel[i - 1] != r and r in back
                    and "" in back[back.index(r):])
            label = ("dash_" if dash else "walk_") + r
        else:
            label = "wait"
        j = i + 1
        while (j < limit and j - i < HOLD and rel[j] == r and bool(btns[j] & Btn.BLOCK) == blk
               and running[j] == running[i]):
            j += 1
        out.append((i, j, label, None))
        i = j
    delays = [a[3] for a in attacks if a[3] is not None]
    return out, {"delay_median": float(np.median(delays)) if delays else None,
                 "moves_started": len(hits)}


def write_run(c: dict, me: int, decisions, character: str, variation: str,
              opp: str, who: str, stretch: dict, folder: Path) -> dict:
    vocab = [m.name for m in action_set(character, variation)]
    extra = sorted({lab for _, _, lab, _ in decisions if lab not in vocab})
    names = vocab + extra
    index = {nm: k for k, nm in enumerate(names)}
    p, q = me + 1, 2 - me
    n = len(c["frame"])
    raw = np.zeros((n, 19), dtype=np.float64)
    raw[:, 0] = c["frame"]
    for pl, o in ((1, 1), (2, 9)):
        for k, col in enumerate(("life", "meter", "stamina", "y", "z", "action", "flags", "phase")):
            raw[:, o + k] = c[f"{col}{pl}"]
    raw[:, 17] = I.directions(c[f"input{p}"])
    raw[:, 18] = I.buttons(c[f"input{p}"])
    feat = Featurizer(me, len(names), 0)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"bot": "human", "who": who, "me": character, "variation": variation,
            "opp": opp, "opp_char": opp, "macros": names, "vocab_size": len(vocab),
            "player": me, "reaction_delay": 0, "source": stretch.get("source"),
            "stretch": {k: stretch[k] for k in ("from", "to", "minutes", "william", "gus")},
            "label_confidence": stretch["confidence"]}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    life_me, life_op = c[f"life{p}"], c[f"life{q}"]
    chunk = {"obs": [], "action": [], "reward": [], "dealt": [], "taken": [], "frames": [],
             "ko": [], "frame": []}
    raw_rows: list[np.ndarray] = []
    n_chunks = 0
    last_label = -1

    def state(i: int) -> GameState:
        r = raw[i]

        def f(o):
            return Fighter("", r[o], r[o + 1], r[o + 2], 0.0, r[o + 3], r[o + 4],
                           int(r[o + 5]), int(r[o + 6]), int(r[o + 7]))
        return GameState(int(r[0]), 0, 0, f(1), f(9))

    def flush():
        nonlocal n_chunks
        if not chunk["action"]:
            return
        np.savez_compressed(folder / f"chunk_{n_chunks:04d}.npz",
                            obs=np.asarray(chunk["obs"], dtype=np.float32),
                            action=np.asarray(chunk["action"], dtype=np.int16),
                            reward=np.asarray(chunk["reward"], dtype=np.float32),
                            dealt=np.asarray(chunk["dealt"], dtype=np.float32),
                            taken=np.asarray(chunk["taken"], dtype=np.float32),
                            frames=np.asarray(chunk["frames"], dtype=np.int16),
                            ko=np.asarray(chunk["ko"], dtype=np.int8),
                            frame=np.asarray(chunk["frame"], dtype=np.int64),
                            raw=np.concatenate(raw_rows))
        n_chunks += 1
        for v in chunk.values():
            v.clear()
        raw_rows.clear()

    feat.push(state(0))
    for s, e, lab, _ in decisions:
        obs = feat.obs(last_label)
        dl = np.diff(np.r_[life_op[max(s - 1, 0)], life_op[s:e]])
        tl = np.diff(np.r_[life_me[max(s - 1, 0)], life_me[s:e]])
        dealt, taken = float(-dl[dl < 0].sum()), float(-tl[tl < 0].sum())
        a = index[lab]
        chunk["obs"].append(obs)
        chunk["action"].append(a)
        chunk["reward"].append(dealt - taken)
        chunk["dealt"].append(dealt)
        chunk["taken"].append(taken)
        chunk["frames"].append(e - s)
        chunk["ko"].append(0)
        chunk["frame"].append(int(raw[e - 1, 0]))
        raw_rows.append(raw[s:e])
        for i in range(s, e):
            feat.push(state(i))
        last_label = a
        if len(chunk["action"]) >= 300:
            flush()
    flush()
    return {"names": names, "vocab": vocab, "extra": extra}


def sides_of(s: dict) -> list[tuple[str, int, str, str]]:
    """[(who, player index, 'Character (Variation)', opponent's), ...] from a
    labels.json stretch: either the 12-02 session's "william" (player 1) and
    "gus" (player 2) fields, or the general "p1"/"p2" with "p1_who"/"p2_who"
    (a name; "AI" = the computer, skipped)."""
    if "p1" in s or "p2" in s:
        return [(s.get("p1_who", "P1"), 0, s.get("p1", ""), s.get("p2", "")),
                (s.get("p2_who", "P2"), 1, s.get("p2", ""), s.get("p1", ""))]
    return [("William", 0, s["william"], s["gus"]), ("Gus", 1, s["gus"], s["william"])]


def main(session: str) -> None:
    d = ROOT / "data" / "matches" / session
    clean = dict(np.load(d / "clean.npz"))
    meta = json.loads((d / "clean.json").read_text())
    out_root = ROOT / "data" / "human_runs"
    report = []
    for s in meta:
        m = clean["stretch"] == s["stretch"]
        c = {k: v[m] for k, v in clean.items()}
        s["source"] = session
        for who, me, label, opp in sides_of(s):
            if not label or who.lower() in ("ai", "cpu", "nobody", "dummy"):
                continue                  # the AI's presses are not in its input record
            ch, var = char_id(label)
            dec, stats = label_player(c, me, ch, var)
            name = f"{session[:4]}_s{s['stretch']}_{who.lower()}_{ch[5:-2]}_{var.replace(' ', '').lower()}"
            info = write_run(c, me, dec, ch, var, opp, who, s, out_root / name)
            labs = Counter(lab for _, _, lab, _ in dec)
            frames_by = Counter()
            for a, b, lab, _ in dec:
                frames_by[lab] += b - a
            checks = [ck for *_, ck in dec if ck is not None]
            total = max(1, sum(frames_by.values()))
            in_vocab = sum(f for lab, f in frames_by.items() if lab in info["vocab"]) / total
            attacks = [lab for _, _, lab, _ in dec if lab not in
                       ("wait", "block", "block_low", "crouch", "walk_f", "walk_b", "dash_f",
                        "dash_b", "jump", "jump_f", "jump_b")]
            report.append({
                "run": name, "who": who, "character": label,
                "minutes": round(len(c["frame"]) / 3600, 1), "decisions": len(dec),
                "moves_started_in_game": stats["moves_started"], "attack_decisions": len(attacks),
                "share_of_time_in_bot_vocabulary": round(in_vocab, 3),
                "normal_labels_matching_game_startup": (round(sum(checks) / len(checks), 3)
                                                        if checks else None),
                "normals_checked": len(checks),
                "specials": sum(1 for lab in attacks if lab.startswith("sp:")
                                or any(lab in d.values() for d in SPECIAL_INPUTS.values())),
                "press_to_move_delay_median": stats["delay_median"],
                "top_actions": labs.most_common(14),
                "outside_vocabulary": sorted(info["extra"]),
            })
            r = report[-1]
            print(f"{name}: {r['minutes']} min, {r['decisions']} decisions "
                  f"({r['attack_decisions']} attacks for {r['moves_started_in_game']} moves the game started), "
                  f"{100 * r['share_of_time_in_bot_vocabulary']:.0f}% of time in the bot's list, "
                  f"normals agree with the game's start-up {r['normal_labels_matching_game_startup']} "
                  f"({r['normals_checked']} checked), {r['specials']} specials, "
                  f"press->move {r['press_to_move_delay_median']} f")
            print("    most common:", ", ".join(f"{k} {v}" for k, v in r["top_actions"]))
            print("    not in the bot's list:", ", ".join(r["outside_vocabulary"][:24]) or "-")
    (out_root / f"{session}_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

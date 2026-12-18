"""The tormentor (12-16: put the bot through every overhead move in the game until its guard
against them is solid).

A second player for a training copy's second pad, inside the bot's process like mkx/person.py (Env.p2, train.py
--p2-torment on, tools/train_copies.py 'char_x_a:Variation@torment'). No net and no recording: it walks in and throws
every attack its character and variation has, in turn, from the game's own move list (data/moves/mkx_moves.json):
every basic attack and kombo string (each row, so every string ender), every special of the variation (EX ones too;
the ones the move list says work in the air also after a forward jump), and jump-in attacks with all four buttons at
two timings. Overhead moves come up three times as often as mids and highs, lows twice: standing early has to cost.
It starts again as soon as it is free, so strings and specials also come while the bot is still in blockstun.

What came out is in the recording (his move hash per frame), so the audit counts the bot's blocks and hits per move
he really did; p2_events.jsonl lists what was tried (frame, name, level, kind, gap).
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter

from . import movedata
from .actions import TAP, Step, second_pad_frames, step, string_macro
from .pad import Btn, Dir
from .person import A, B, D, H, J, K, N, T, cls

U_, D_, F_, B_ = 1, 2, 4, 8                   # relative directions (f = towards the bot), as mkx/person.py
STRING = re.compile(r"(?:[bfud]\+)?[1-4](?:\+[1-4])?")
BUTTON = re.compile(r"(?:^|\+)(?:[1-4]|bl|th|st|in)(?:\+|$)")
HAS_DIR = re.compile(r"(?:^|\+)[udfb](?:\+|$)")
SHARE = {"overhead": 3, "low": 2}             # copies of a move per deck by its level (others 1)


def special_steps(inp: str) -> tuple[Step, ...] | None:
    """'d,b,1+bl' -> the motion (2 frames a direction, a neutral between two equal ones), the button held with the
    last direction, then any directions after the button ('d,f,4,f': God Ray - Far), then neutral. As the hand-made
    specials in mkx/actions.py SPECIALS (Bo' Rai Cho's, tried on both pads 12-15). None: not an input we can play."""
    toks = [t.strip() for t in inp.split(",") if t.strip()]
    if not toks:
        return None
    k = next((i for i, t in enumerate(toks) if BUTTON.search(t)), None)
    motion = toks if k is None else toks[:k]
    try:
        out = []
        for i, d in enumerate(motion):
            if i and d == motion[i - 1]:
                out.append(step("n", 2))
            out.append(step(d, 2))
        if k is not None:
            press = toks[k]
            if motion and not HAS_DIR.search(press):
                press = motion[-1] + "+" + press
            out.append(step(press, TAP))
            for d in toks[k + 1:]:
                out.append(step(d, 3))
        out.append(step("n", 2))
    except Exception:
        return None
    return tuple(out)


def frames_of(steps, roll: bool) -> list[tuple[int, int]]:
    """[(relative direction bits, buttons)] one per frame. roll: special motions as the second pad needs them
    (actions.second_pad_frames: d,db,b; b,db,d,df,f). Strings are tapped as written (no motion in them)."""
    plan = second_pad_frames(steps) if roll else [None] * len(steps)
    out = []
    for st, x in zip(steps, plan):
        seq = [st] * st.frames if x is None else list(x[0]) + list(x[1])
        for s in seq:
            out.append(((U_ if s.up else 0) | (D_ if s.down else 0) | (F_ if s.fwd else 0) | (B_ if s.back else 0),
                        int(s.buttons)))
    return out


def late_keys(character: str) -> set:
    """Move keys the recordings saw labelled overhead (data/moves/late_overheads.json, tools/build_late_overheads.py):
    overheads the move list calls mid, e.g. Ninjitsu's f+2 (SC_ATTACK2TOWARDS_TRAIT1)."""
    try:
        tab = json.loads((movedata.PATH.parent / "late_overheads.json").read_text())
    except Exception:
        return set()
    base = character[:-1] + "a" if character.startswith("char_") else character
    return {e.get("key") for e in tab.get(base, {}).values() if isinstance(e, dict) and e.get("key")}


THROW_GAP = 70.0                              # throws start from this close or nearer (or where walking in stops)


def site_rows(character: str, variation: str | None) -> list[dict]:
    """The move list's specials of a variation (site_specials). 12-16: Triborg's keys carry the model ('Smoke
    (LK-7T2)') while his variation names do not ('Smoke'), so a plain lookup found none of his specials (the jump
    pass threw no Fade-Port, Smoke-Port or Dive Kick in 79 Triborg runs)."""
    ss = (movedata.info(character) or {}).get("site_specials") or {}
    if variation in ss:
        return list(ss[variation] or [])
    key = next((k for k in ss if variation and k.startswith(f"{variation} (")), None)
    return list(ss.get(key or "Default", []) or [])


def section_rows(character: str, variation: str | None, section: str) -> list[dict]:
    """movedata.moves, or (12-16) where the move list tags none of a section for this variation (Triborg's Cyber
    Sub-Zero: its shared normals are tagged with his other three only), those of his other variations."""
    rows = movedata.moves(character, variation, section)
    if rows or section == "Special Moves":
        return rows
    seen, out = set(), []
    for v in movedata.variations(character):
        for m in movedata.moves(character, v, section):
            if m.get("input") not in seen:
                seen.add(m.get("input"))
                out.append(m)
    return out


FOLLOW_WAITS = (8, 16)        # frames after a stance / teleport / other no-damage special before each follow-up button


def build_moves(character: str, variation: str | None, close: float, jump_gap: tuple) -> list[dict]:
    """Every attack the tormentor throws: {name, level, kind, frames, gap: (nearest, furthest) to start from}."""
    out, seen = [], set()
    near = (0.0, close)
    late = late_keys(character)
    for section in ("Basic Attacks", "Combo Attacks"):
        for m in section_rows(character, variation, section):
            inp = m.get("input") or ""
            if not inp or inp in seen or not all(STRING.fullmatch(t) for t in inp.split(",")):
                continue
            seen.add(inp)
            out.append({"name": inp, "level": "overhead" if m.get("key") in late else m.get("level") or "?",
                        "kind": "string", "frames": frames_of(string_macro(inp).steps, roll=False), "gap": near})
    lv: dict = {}
    for m in movedata.moves(character, variation, "Special Moves"):
        lv.setdefault(m.get("input"), "overhead" if m.get("key") in late else m.get("level") or "?")
    for r in site_rows(character, variation):
        inp = (r.get("input") or "").strip()
        if not inp:
            continue
        st = special_steps(inp)
        if st is None:
            continue
        level = lv.get(inp, "?")
        if level == "throw":
            seen.add(inp)
            continue
        name = r.get("name") or inp
        air = bool(re.search(r"\bair\b", (r.get("raw") or "") + " " + name, re.I))   # "(Also in Air)", "Air Takedown"
        # 12-16: an air special whose input is also a ground normal (Tanya's Air Staff Stance d+2, Cyber Sub-Zero
        # Triborg's Dive Kicks d+3 / d+4) was dropped with the ground one; its air version stands on its own now
        if inp not in seen:
            seen.add(inp)
            if level != "n/a":
                out.append({"name": f"{name} ({inp})", "level": level, "kind": "special",
                            "frames": frames_of(st, roll=True), "gap": near})
            elif "Passive" not in name and "Passive" not in inp:
                # 12-16: stances, teleports and other no-damage specials (level n/a) were left out, and with them
                # everything that comes out of them (Sonya's Kartwheel from Military Stance, Leatherface's No Escape
                # from Berserker Stance, Kung Lao's teleport strikes): the special, then each button after it
                out.append({"name": f"{name} ({inp})", "level": level, "kind": "special",
                            "frames": frames_of(st, roll=True), "gap": near})
                for wait in FOLLOW_WAITS:
                    for b in "1234":
                        fs = st + (step("n", wait), step(b, TAP), step("n", 2))
                        out.append({"name": f"{name} ({inp}) then {b} at +{wait}", "level": "?", "kind": "follow-up",
                                    "frames": frames_of(fs, roll=True), "gap": near})
        if air and f"{inp} in the air" not in seen:
            seen.add(f"{inp} in the air")
            ast = (step("u+f", 3), step("n", 7)) + st
            out.append({"name": f"{name} ({inp}) in the air", "level": "overhead", "kind": "air special",
                        "frames": frames_of(ast, roll=True), "gap": jump_gap})
            if "Stance" in name:        # Tanya's Air Staff Stance: its own overhead, low and mid come out of it
                for wait in (4, 8):
                    for b in "1234":
                        fs = ast + (step("n", wait), step(b, TAP), step("n", 2))
                        out.append({"name": f"{name} ({inp}) in the air then {b} at +{wait}", "level": "overhead",
                                    "kind": "air special", "frames": frames_of(fs, roll=True), "gap": jump_gap})
    # 12-16 12:2x: + two deep timings (a forward jump lasts 46 frames). With only +9 / +15, the full pass with every
    # guard on (1216_1055-1208) put 1,102 jump attacks on a guarding bot (all blocked), but 208 overhead hashes of the
    # recordings never met the guard, most of them a fighter's forward, neutral or back jump attack (oh_cover8).
    for b in "1234":
        for wait in (6, 12, 24, 30):
            steps = (step("u+f", 3), step("n", wait), step(b, TAP), step("n", 2))
            out.append({"name": f"jump-in {b} at +{wait + 3}", "level": "overhead", "kind": "jump",
                        "frames": frames_of(steps, roll=False), "gap": jump_gap})
    # 12-16: neutral jumps too, from close (online their attacks landed as overheads: Raiden's jump-up 1 and
    # Sub-Zero's jump-up 3 hit 34 times each since 12-05; the forward jump-ins alone never threw them); 12:2x + two
    # timings on the way down
    for b in "1234":
        for wait in (4, 10, 16, 22):
            steps = (step("u", 3), step("n", wait), step(b, TAP), step("n", 2))
            out.append({"name": f"neutral jump {b} at +{wait + 3}", "level": "overhead", "kind": "jump",
                        "frames": frames_of(steps, roll=False), "gap": near})
    # 12-16 12:3x: throws (--torment-only throws; kept out of the full deck): the plain throw, forward and back, and
    # tick throws (a jab or a low jab first, the throw as its blockstun ends), from closer than the attacks start
    for name, steps in (("throw (th)", (step("th", TAP), step("n", 2))),
                        ("forward throw (f+th)", (step("f+th", TAP), step("n", 2))),
                        ("back throw (b+th)", (step("b+th", TAP), step("n", 2))),
                        ("tick throw (1, th)", (step("1", TAP), step("n", 9), step("th", TAP), step("n", 2))),
                        ("tick throw (1, f+th)", (step("1", TAP), step("n", 9), step("f+th", TAP), step("n", 2))),
                        ("tick throw (d+1, th)", (step("d+1", TAP), step("n", 9), step("th", TAP), step("n", 2)))):
        out.append({"name": name, "level": "throw", "kind": "throw", "frames": frames_of(steps, roll=False),
                    "gap": (0.0, THROW_GAP)})
    # 12-16 12:2x: back jumps from close (Kitana's back-jump 2 met the bot 32 times online, never in the tormentor)
    for b in "1234":
        for wait in (2, 8):
            steps = (step("u+b", 3), step("n", wait), step(b, TAP), step("n", 2))
            out.append({"name": f"back jump {b} at +{wait + 3}", "level": "overhead", "kind": "jump",
                        "frames": frames_of(steps, roll=False), "gap": near})
    return out


class TormentDriver:
    """Plays every attack of its fighter on a pad, overheads most. frame(state) once per game frame, before the
    frame's input is due (Env.p2)."""
    CLOSE = 95.0                  # walk in until this close, or until walking in stops closing the gap (pushboxes)
    JUMP_GAP = (150.0, 240.0)     # jump-ins and air specials start from here (a forward jump travels ~250)
    STALL = 8                     # frames of walking without getting closer: close enough
    FAR_SHARE = 0.3               # specials: this share from wherever he is (projectiles, teleports, far starts)
    WAIT = (0, 10)                # frames he waits before a start (free again: the next one at once, or a little later)

    ONLY = {"all": lambda k: k != "throw", "jumps": lambda k: k in ("jump", "air special"),   # train.py --torment-only
            "throws": lambda k: k == "throw"}

    def __init__(self, pad, character: str, variation: str | None, me: int = 1, seed: int | None = None,
                 only: str = "all"):
        self.pad, self.me = pad, me
        self.character, self.variation = character, variation
        self.rng = random.Random(seed)
        self.moves = [m for m in build_moves(character, variation, self.CLOSE, self.JUMP_GAP) if self.ONLY[only](m["kind"])]
        if not self.moves:
            raise SystemExit(f"the tormentor has no moves for {character} {variation}")
        self.deck: list = []
        self.starts: Counter = Counter()
        self.levels: Counter = Counter()
        self.events: list = []
        self.frame_no = None
        self.reset()

    def reset(self):
        self.plan, self.k = None, 0
        self.want, self.wait, self.gap_now = None, 0, None
        self.stall, self.last_gap = 0, None
        self.pad.set(Dir.NONE, Btn.NONE)

    def _next(self) -> dict:
        if not self.deck:
            for mv in self.moves:
                self.deck += [mv] * SHARE.get(mv["level"], 1)
            self.rng.shuffle(self.deck)
        mv = self.deck.pop()
        gap = mv["gap"]
        if mv["kind"] == "special" and self.rng.random() < self.FAR_SHARE:
            gap = (0.0, 10000.0)
        return dict(mv, gap=gap)

    def frame(self, s) -> None:
        him, bot = (s.p2, s.p1) if self.me == 1 else (s.p1, s.p2)
        if self.frame_no is not None and not 0 < s.frame - self.frame_no < 60:
            self.reset()
        self.frame_no = s.frame
        hc = cls(him.action)
        gap = abs(float(him.y) - float(bot.y))
        d = b = 0
        if self.plan is not None:
            if self.k < len(self.plan) and hc not in (H, K, T):
                d, b = self.plan[self.k]
                self.k += 1
            else:
                self.plan = None              # played out, or he was hit, knocked down or thrown: start over
        elif hc in (N, D):                    # free on the ground
            if self.want is None:
                self.want = self._next()
                self.wait = self.rng.randint(*self.WAIT)
                self.stall, self.last_gap = 0, None
            lo, hi = self.want["gap"]
            if gap > hi and self.stall < self.STALL:
                d = F_
                self.stall = self.stall + 1 if self.last_gap is not None and gap >= self.last_gap - 0.5 else 0
            elif gap < lo and self.stall < self.STALL:
                d = B_
                self.stall = self.stall + 1 if self.last_gap is not None and gap <= self.last_gap + 0.5 else 0
            elif self.wait > 0:
                self.wait -= 1
            else:
                mv, self.want = self.want, None
                self.plan, self.k = mv["frames"], 1
                d, b = self.plan[0]
                self.starts[mv["name"]] += 1
                self.levels[mv["level"]] += 1
                self.events.append({"frame": int(s.frame), "name": mv["name"], "level": mv["level"],
                                    "kind": mv["kind"], "gap": round(gap, 1)})
            self.last_gap = gap
        right = float(him.y) <= float(bot.y)
        o = Dir.NONE
        if d & U_:
            o |= Dir.UP
        if d & D_:
            o |= Dir.DOWN
        if d & F_:
            o |= Dir.RIGHT if right else Dir.LEFT
        if d & B_:
            o |= Dir.LEFT if right else Dir.RIGHT
        self.pad.set(o, Btn(b))

    def dump(self, path) -> None:
        """Append the starts since the last dump to path (jsonl)."""
        if not self.events:
            return
        with open(path, "a") as f:
            for e in self.events:
                f.write(json.dumps(e) + "\n")
        self.events = []

    def stats(self) -> dict:
        return {"tormentor": f"{self.character} {self.variation}", "moves": len(self.moves),
                "starts": int(sum(self.starts.values())), "by_level": dict(self.levels),
                "kinds_started": len(self.starts)}

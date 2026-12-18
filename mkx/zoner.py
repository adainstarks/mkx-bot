"""The zoner (12-17: a fully automatic Jacqui Briggs zoning test; zoning spam beat the bot,
so it needed real fixes).

A second player for a training copy's second pad, inside the bot's process like mkx/torment.py (Env.p2, train.py
--p2-zoner on, tools/train_copies.py 'char_jaxjr_a:2@zoner'). No net and no recording of its own: it plays
a zoning spammer the way people zone with Full Auto Jacqui online. From range it fires as soon as it is free (Hand
Cannon, Low Rocket, sometimes held for a late rocket, Up Rocket, the EX ones with meter); it answers a jump with
Rising Steel up close or Up Rocket from further; a run gets a Low Rocket or a backdash; when the bot gets close it
blocks the bot's attacks, then backdashes, pokes low or throws, and goes back to range; between shots it walks back
to keep the screen between them. Its specials use the tormentor's inputs (special_steps, frames_of with the second
pad's rolls): on the tormentor's 12-16 runs every Hand Cannon, Low Rocket and Up Rocket it tried came out.

v2 (12-17 05:2x, after the first runs: the bot won 85% of the damage, teleporting in 62 times, mostly on her slow
rockets): the gun most of the time, rockets less; she answers the bot's specials 10 frames after they start, as a
person does: a teleport is blocked standing, a spear or fireball crouch-blocked, a Hell Fire backdashed out of; when
her blockstun ends with the bot still in its attack close by (a blocked teleport is -23) she punishes (1,1,4 or a
throw); up close she also just blocks.

v3 (12-17 05:3x, after v2 lost 98.5% of the damage, 85% of the time within 150: she only ever blocked up close, stood
against lows, and "punished" the bot's next attack after its +2 2,1,4): from range nearly only the gun (a blocked
4-bullet gun leaves her -4: the bot leaves blockstun at her frame 73 of 77); a crouch-block unless the bot's attack
is an overhead; she punishes only the bot's attack in its recovery phase; with the bot free close by she gets out
(backdash), blocks, pokes or throws.

v4 (12-17 05:4x, v3 lost 94% of the damage): two thirds of the guns from range are held (60 or 150 frames), to see
whether the held gun keeps firing (the move table lists it active 224 frames).

v5 (12-17 06:3x, v4 lost 96.5%; a held gun is the same 77 frames and 4 bullets as a tapped one, and holding the
button left her idle up to 73 frames after it; the bot got in on her rockets 42 of 60 times, on the gun 3): the
gun spam a person zones with: tapped guns chained 0-3 frames apart, rockets from range rarely, a backdash or a
walk back when the bot gets to mid range. (v5 as run from 06:28 also backdashed from the bot's Flame Aura,
SC_Burner_TRAIT2, taken for its Hell Fire by mistake: the real Hell Fire is SC_HellFire_TRAIT2, start-up 27, which
v2-v4 already answered.)

v5.1 (12-17 07:0x): no answer to the Flame Aura.

v6 (12-17 08:5x, train.py --zoner-read): the bot now teleports at the end of her gun (Env.GUN_TELE) and hits her
as she starts the next one (34 of 36 against v5.1). A person who has seen that stops chaining guns now and then:
after a gun, READ_WAIT of the time she waits READ_FRAMES before the next shot (walking back), and a teleport seen
in that time gets her standing guard (REACT) and the punish.

What came out is in the recording (his move hash per frame); p2_events.jsonl lists what was tried (frame, name,
gap, why).
"""
from __future__ import annotations

import dataclasses
import json
import random
from collections import Counter

from . import movedata
from .actions import TAP, step, string_macro
from .pad import Btn, Dir
from .person import A, B, D, H, J, K, N, T, cls
from .state import PHASE_ACTIVE, PHASE_RECOVERY, PHASE_STARTUP
from .torment import B_, D_, F_, U_, frames_of, special_steps


def _special(inp: str, hold: int = 0) -> list:
    """A special's frames for the second pad; hold: frames the button stays down (Low Rocket's delay)."""
    st = list(special_steps(inp) or ())
    if not st:
        raise SystemExit(f"the zoner cannot play {inp}")
    if hold:
        i = next(i for i, x in enumerate(st) if x.buttons)
        st[i] = dataclasses.replace(st[i], frames=hold)
    return frames_of(tuple(st), roll=True)


def _string(inp: str) -> list:
    return frames_of(string_macro(inp).steps, roll=False)


def _plain(*steps) -> list:
    return frames_of(tuple(step(a, n) for a, n in steps), roll=False)


BACKDASH = (("b", 2), ("n", 2), ("b", 2), ("n", 6))

# (game key, variation) -> the zoner's moves by situation: [(weight, name, frames, needs meter)]
STYLES = {
    ("JaxJr", "Full Auto"): {
        # 12-17 v2: the gun most (its stream covers the teleport); the slow rockets less (the bot teleported in on
        # them 31 times in the first runs)
        # 12-17 v3: a 4-bullet gun leaves her -4 at range (the bot leaves blockstun at her frame 73 of 77): the gun
        # nearly always from range; the slow rockets (teleported on 100%) rarely
        # 12-17 v4: the gun held (its table entry: active 224 frames): does it keep firing? (no: 77 frames, 4 bullets)
        # 12-17 v5: tapped guns chained; the rockets (the bot's way in: 42 of 60 times) rarely
        "far": [(0.78, "Hand Cannon", lambda: _special("d,f,2"), False),
                (0.03, "Low Rocket", lambda: _special("d,b,3"), False),
                (0.02, "Up Rocket", lambda: _special("d,b,2"), False),
                (0.05, "walk back", lambda: _plain(("b", 10)), False),
                (0.10, "EX Hand Cannon", lambda: _special("d,f,2+bl"), True),
                (0.02, "Rocket Crater", lambda: _special("d,b,3+bl"), True)],
        "mid": [(0.45, "Hand Cannon", lambda: _special("d,f,2"), False),
                (0.35, "backdash", lambda: _plain(*BACKDASH), False),
                (0.15, "walk back", lambda: _plain(("b", 10)), False),
                (0.05, "Up Rocket", lambda: _special("d,b,2"), False)],
        "close": [(0.45, "backdash", lambda: _plain(*BACKDASH), False),
                  (0.20, "block", lambda: _plain(("bl", 12)), False),
                  (0.15, "d+1", lambda: _string("d+1"), False),
                  (0.12, "throw", lambda: _plain(("th", TAP), ("n", 2)), False),
                  (0.08, "1,1", lambda: _string("1,1"), False)],
        "run": [(0.45, "Hand Cannon", lambda: _special("d,f,2"), False),
                (0.25, "Low Rocket", lambda: _special("d,b,3"), False),
                (0.30, "backdash", lambda: _plain(*BACKDASH), False)],
        # the bot in its attack's recovery close by (a blocked teleport is -23; 2,1,4 is +2 and is not punished)
        "punish": [(0.70, "1,1,4", lambda: _string("1,1,4"), False),
                   (0.30, "throw", lambda: _plain(("th", TAP), ("n", 2)), False)],
        "hellfire": [(1.0, "backdash", lambda: _plain(*BACKDASH), False)],
        "air_near": [(0.75, "Rising Steel", lambda: _string("d+2"), False),
                     (0.25, "block", lambda: _plain(("bl", 14)), False)],
        "air_far": [(0.60, "Up Rocket", lambda: _special("d,b,2"), False),
                    (0.25, "Hand Cannon", lambda: _special("d,f,2"), False),
                    (0.15, "walk back", lambda: _plain(("b", 12)), False)],
    },
}


# the bot's specials she reacts to, by a word of the move's name (its move hash): a teleport is blocked standing, a
# spear or fireball crouch-blocked, a Hell Fire (unblockable, it rises where she stands) backdashed out of
REACT_KINDS = (("Teleport", "teleport"), ("Spear", "spear"), ("HellFire", "hellfire"), ("Fireball", "fireball"))


class ZonerDriver:
    """Zones with its fighter on a pad. frame(state) once per game frame, before the frame's input is due (Env.p2)."""
    FAR = 230.0                   # from here out it fires
    CLOSE = 125.0                 # nearer than this it gets out, pokes or throws
    THROW = 75.0                  # throws only from this close (else the close pick is a d+1)
    AIR_NEAR = 170.0              # a jump nearer than this gets Rising Steel, further Up Rocket
    GUARD = 190.0                 # the bot's attacks nearer than this are blocked (crouching against a low)
    RUN_NEAR = 330.0              # a dash or run nearer than this gets an answer
    WAIT = (0, 3)                 # frames between one start and the next (spam; v5: 0-3, was 0-6)
    METER = 0.34                  # EX moves from this much meter (1.0 = full)
    REACT = 10                    # 12-17 v2: frames from the bot's special starting to her answer (a person's)
    HOLD = {"teleport": 45, "spear": 45, "fireball": 60, "hellfire": 30}    # how long the answer lasts from its start
    PUNISH = 160.0                # her blockstun over and the bot still attacking this close: punish
    ABORTABLE = ("walk back", "block")      # plans a reaction cuts short
    READ_WAIT = 0.0               # v6 (train.py --zoner-read): how often she waits after a gun to see a teleport
    READ_FRAMES = (10, 25)        # how long (frames, from her gun's end: the bot presses it at her frame 75-77)
    GUNS = ("Hand Cannon", "EX Hand Cannon")

    def __init__(self, pad, character: str, variation: str | None, me: int = 1, seed: int | None = None):
        self.pad, self.me = pad, me
        self.character, self.variation = character, variation
        style = STYLES.get((movedata.game_key(character), variation))
        if style is None:
            raise SystemExit(f"the zoner has no style for {character} {variation} (mkx/zoner.py STYLES)")
        self.style = {k: [(w, name, f(), ex) for w, name, f, ex in v] for k, v in style.items()}
        self.moves = [name for v in self.style.values() for _, name, _, _ in v]
        self.rng = random.Random(seed)
        self.starts: Counter = Counter()
        self.reads = 0
        self.whys: Counter = Counter()
        self.events: list = []
        self.frame_no = None
        self._kinds: dict = {}
        self.reset()

    def reset(self):
        self.plan, self.k, self.wait, self.plan_name = None, 0, 0, None
        self.react_kind, self.react_at, self.react_done, self.prev_hc = None, 0, None, None
        self.pad.set(Dir.NONE, Btn.NONE)

    def _kind(self, bot) -> str | None:
        """Which of REACT_KINDS the bot's move is (by its move hash's name), or None."""
        h = int(getattr(bot, "move_hash", 0) or 0)
        if not h:
            return None
        name = getattr(bot, "name", "") or ""
        key = (name, h)
        if key not in self._kinds:
            e = (movedata._hashes(name).get(h) or {}) if name else {}
            txt = f"{e.get('func') or ''} {e.get('key') or ''}".lower()
            self._kinds[key] = next((k for w, k in REACT_KINDS if w.lower() in txt), None)
        return self._kinds[key]

    def _start(self, s, why: str, name: str, frames: list, gap: float) -> tuple:
        self.plan, self.k, self.plan_name = frames, 1, name
        self.starts[name] += 1
        self.whys[why] += 1
        self.events.append({"frame": int(s.frame), "name": name, "why": why, "gap": round(gap, 1)})
        return self.plan[0]

    def _pick(self, why: str, meter: float):
        rows = [r for r in self.style[why] if not r[3] or meter >= self.METER]
        x = self.rng.random() * sum(r[0] for r in rows)
        for w, name, frames, _ in rows:
            x -= w
            if x <= 0:
                return name, frames
        return rows[-1][1], rows[-1][2]

    @staticmethod
    def _guard(bot) -> tuple:
        """Block, crouching unless the bot's attack is an overhead (a crouch-block takes highs, mids and lows)."""
        return (0 if getattr(bot, "hit_height", "") == "overhead" else D_), int(Btn.BLOCK)

    def choose(self, him, bot, gap: float) -> tuple[str | None, str | None, list | None, tuple]:
        """What to do now that he is free: (why, name, frames) to start, or a hold for this frame ((dir, btn))."""
        bc = cls(bot.action)
        phase = getattr(bot, "phase", None)
        if bc == A and gap < self.GUARD and phase != PHASE_RECOVERY:
            return "guard", None, None, self._guard(bot)
        if bc == A and gap < self.PUNISH and phase == PHASE_RECOVERY:
            why = "punish"
        elif bc == J or bot.airborne:
            why = "air_near" if gap < self.AIR_NEAR else "air_far"
        elif self.wait > 0:
            self.wait -= 1
            return "wait", None, None, (B_ if gap < 420 else 0, 0)
        elif gap < self.CLOSE:
            why = "close"
        elif bc == D and gap < self.RUN_NEAR:
            why = "run"
        elif gap < self.FAR:
            why = "mid"
        else:
            why = "far"
        name, frames = self._pick(why, float(him.meter))
        if name == "throw" and gap > self.THROW:
            name, frames = ("1,1,4", _string("1,1,4")) if why == "punish" else ("d+1", _string("d+1"))
        return why, name, frames, (0, 0)

    def frame(self, s) -> None:
        him, bot = (s.p2, s.p1) if self.me == 1 else (s.p1, s.p2)
        if self.frame_no is not None and not 0 < s.frame - self.frame_no < 60:
            self.reset()
        self.frame_no = s.frame
        hc = cls(him.action)
        gap = abs(float(him.y) - float(bot.y))
        kind = self._kind(bot)
        if kind is not None and kind != self.react_kind:
            self.react_kind, self.react_at = kind, s.frame
        elif kind is None and self.react_kind is not None and s.frame - self.react_at > self.HOLD[self.react_kind]:
            self.react_kind = None
        react = (self.react_kind if self.react_kind is not None
                 and self.REACT <= s.frame - self.react_at <= self.HOLD[self.react_kind] else None)
        d = b = 0
        if self.plan is not None and react is not None and self.plan_name in self.ABORTABLE:
            self.plan = None                  # a walk or a held guard gives way to the answer
        if self.plan is not None:
            if self.k < len(self.plan) and hc not in (H, K, T):
                d, b = self.plan[self.k]
                self.k += 1
            else:
                gun = self.plan_name in self.GUNS
                self.plan = None              # played out, or he was hit, knocked down or thrown
                self.wait = self.rng.randint(*self.WAIT)
                if gun and self.READ_WAIT > 0 and self.rng.random() < self.READ_WAIT:
                    self.wait = self.rng.randint(*self.READ_FRAMES)     # v6: she waits to see a teleport coming
                    self.reads += 1
        elif hc == B:                         # blockstun: keep the guard
            d, b = self._guard(bot)
        elif hc in (N, D):                    # free on the ground
            if react == "teleport":
                d, b = 0, int(Btn.BLOCK)
            elif react in ("spear", "fireball"):
                d, b = D_, int(Btn.BLOCK)
            elif react == "hellfire" and self.react_done != (self.react_kind, self.react_at):
                self.react_done = (self.react_kind, self.react_at)
                name, frames = self._pick("hellfire", float(him.meter))
                d, b = self._start(s, "hellfire", name, frames, gap)
            else:
                why, name, frames, hold = self.choose(him, bot, gap)
                if name is not None:
                    d, b = self._start(s, why, name, frames, gap)
                else:
                    d, b = hold
        self.prev_hc = hc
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
        return {"zoner": f"{self.character} {self.variation}", "starts": int(sum(self.starts.values())),
                "by_move": dict(self.starts), "by_why": dict(self.whys), "reads": int(self.reads)}

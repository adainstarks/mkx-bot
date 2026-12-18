"""The takedown read (12-11, train.py --slide on): when Hellfire Scorpion's takedown (b,f,4) will hit.

Measured on copies (tools/armor_lab.py, tools/reversal_lab.py): the takedown is a low, 11 frames to its first contact at
every distance up to 270 units (13 at 320), 11% of a bar, and passes under highs from its 7th frame. The EX one (a bar,
15%) has armor from its first frame: jabs, d+1, d+3, d+4, b+1 (both hits), f+4, b+2, 3, 4, 2, a throw attempt and a flying
kick all went into it and it still threw him. After a block a special comes out on the bot's first free frame when it is
pressed up to 6 frames early (a normal pressed early is lost), and in the get-up (0x6202) it comes out at once, up to 5
frames before the bot is otherwise free. The bot had never had the EX one among its moves.

On block it is -32, so it needs him not to be blocking low. Nobody can answer an 11-frame move on sight (11 frames is
183 ms), so what he will be doing when it touches does not depend on the takedown: it can be read off the recorded online
fights for every frame. Over 644 minutes, on matches left out of the fit: coming out of blockstun the better half of the
moments hit 94% of the time (3.4 a minute), getting up 98.5%, out of a hit 97%, and in neutral within 320 units the better
half 96%. Real takedowns the bot had done online in the moments this liked (68): 2 blocked, and 26 hit out of their
first frames, which the EX one's armor takes.

SlideRead keeps the spot, frame by frame, as the recordings have it (mkx/person.py Spot: what this PC shows) and what he did
the last times he had the choice; SlideModel (weights/slide/latest.npz, four small nets, tools/build_slide.py) gives from
it, LEAD frames before the takedown's first frame: P(it hits), P(he blocks it low), P(he is over it or gone), and P(he
touches the bot within its first 6 / 10 frames).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import movedata
from .person import A, B, D, FIELDS, H, J, K, N, Spot, T

FILE = Path(__file__).resolve().parents[1] / "weights" / "slide" / "latest.npz"
I = {n: i for i, n in enumerate(FIELDS)}
LEAD = 4                     # frames from the last look to the takedown's first frame (the pad's delay online, 3, and one)
REACH = 330.0                # the gap on its first frame: 89% of those that met a recovering opponent up to here
NEUTRAL, BLOCKED, RISING, HURT, OWN, LANDED = range(6)          # the bot's state right before its first frame
KIND_OF = {B: BLOCKED, K: RISING, H: HURT, A: OWN, J: LANDED, D: LANDED}
LEVELS = {"high": 0, "mid": 1, "low": 2, "overhead": 3, "throw": 4}
_moves: dict = {}


def touch_at(gap: float) -> int:
    """Frames from the takedown's first one to its contact."""
    return 11 if gap <= 270 else int(min(11 + (gap - 270) / 22.0, 15))


def move_row(char: str, h: int) -> np.ndarray:
    """The move table's numbers for one attack, 0 when there is none."""
    k = (char, int(h))
    if k not in _moves:
        r = (movedata.by_hash(char, int(h)) or {}) if h else {}
        f = np.zeros(14, np.float32)
        if r:
            f[:7] = (1, (r.get("startup") or 0) / 20, (r.get("active") or 0) / 10, (r.get("recover") or 0) / 30,
                     (r.get("block_adv") or 0) / 15, (r.get("hit_adv") or 0) / 30, (r.get("damage") or 0) / 10)
            lv = LEVELS.get(r.get("level"))
            if lv is not None:
                f[7 + lv] = 1
            sec = str(r.get("section") or "")
            f[12], f[13] = "SPECIAL" in sec, "COMBO" in sec
        _moves[k] = f
    return _moves[k]


def features(q: np.ndarray, gap4: float, kind: int, his: np.ndarray, own: np.ndarray, habits) -> np.ndarray:
    """One look: the spot's row, the gap 4 rows before, the kind of moment, both fighters' latest moves, his habits."""
    hc, hw, bc, bw = int(q[I["hc"]]), int(q[I["hw"]]), int(q[I["bc"]]), int(q[I["bw"]])
    g, hte, bte = float(q[I["gap"]]), float(q[I["hte"]]), float(q[I["bte"]])
    f = np.zeros(58, np.float32)
    f[hc] = 1
    if hc == N and hw < 6:
        f[8 + hw] = 1
    elif hc == D and hw < 3:
        f[14 + hw] = 1
    elif hc == J and hw < 3:
        f[17 + hw] = 1
    f[20:23] = min(hte, 60) / 20, min(hte, 8) / 8, hte < 3
    f[23 + bc] = 1
    if bc == N and bw < 6:
        f[31 + bw] = 1
    f[37:39] = min(bte, 60) / 20, min(bte, 8) / 8
    f[39:52] = (g / 100, min(g, 130) / 50, max(g - 210, 0) / 50, min(max(g - gap4, -40), 40) / 10, q[I["hz"]] / 100,
                q[I["hzv"]] / 10, min(q[I["hcor"]], 400) / 200, min(q[I["bcor"]], 400) / 200, q[I["hm"]] * 3, q[I["hl"]],
                q[I["bl"]], min(q[I["tf"]], 60) / 20, min(q[I["btf"]], 60) / 20)
    f[52 + kind] = 1
    return np.concatenate([f, his, own, np.asarray(habits, np.float32)])


class Habits:
    """What he was doing at the moments a takedown would have touched him, so far in this match."""

    def __init__(self):
        self.past: list[tuple[float, float, int]] = []      # (blocking low, in the air, kind of moment)
        self.due: list[tuple[int, int]] = []

    def row(self, kind: int) -> tuple:
        h = self.past[-40:]
        s = [p for p in h if p[2] == kind]
        return ((sum(p[0] for p in s) + .3) / (len(s) + 3), (sum(p[1] for p in s) + .3) / (len(s) + 3), min(len(s), 20) / 10,
                (sum(p[0] for p in h) + .5) / (len(h) + 5), (sum(p[1] for p in h) + .5) / (len(h) + 5), min(len(self.past), 40) / 20)

    def frame(self, t: int, q: np.ndarray, prev_bot: int) -> None:
        """Row t as seen: look at the moments that are due, and note a new one."""
        hc = int(q[I["hc"]])
        if self.due:
            if hc in (H, K, T) or hc == B:
                self.due.clear()                             # the bot's own attack got there first
            else:
                for u, kind in self.due:
                    if u <= t:
                        self.past.append((float(hc == N and int(q[I["hw"]]) == 5), float(hc == J or q[I["hz"]] > 40), kind))
                self.due = [d for d in self.due if d[0] > t]
        bc = int(q[I["bc"]])
        if bc == N and q[I["bz"]] < 2 and q[I["gap"]] <= REACH and hc not in (H, K, T, B):
            kind = KIND_OF.get(prev_bot, NEUTRAL)
            if kind or t % 12 == 0:
                self.due.append((t + touch_at(float(q[I["gap"]])), kind))


class SlideModel:
    def __init__(self, path=FILE):
        with np.load(path, allow_pickle=False) as z:
            w = {k: z[k] for k in z.files}
        self.mu, self.sd = w["mu"].astype(np.float32), w["sd"].astype(np.float32)
        self.people = {str(c): i + 1 for i, c in enumerate(w["chars"])}                 # "subzero_2": its row
        self.moves = {(int(c), int(h)): i + 1 for i, (c, h) in enumerate(w["ids"])}       # (people row - 1, move hash)
        self.nets = []
        while f"{len(self.nets)}.e.weight" in w:
            q = len(self.nets)
            g = lambda k: w[f"{q}.{k}"].astype(np.float32)
            self.nets.append((g("e.weight"), g("c.weight"), [(g(f"b.{i}.weight"), g(f"b.{i}.bias"), g(f"b.{i + 1}.weight"),
                              g(f"b.{i + 1}.bias")) for i in (0, 4)], (g("o.weight"), g("o.bias")), (g("t.weight"), g("t.bias"))))

    def __call__(self, x: np.ndarray, who: int, move: int) -> np.ndarray:
        """(P hit, P blocked low, P over it, P he touches the bot by frame 6, by frame 10): the nets' mean."""
        x = np.clip((x - self.mu) / self.sd, -5, 5).astype(np.float32)
        out = np.zeros(5)
        for e, c, layers, o, t in self.nets:
            h = np.concatenate([x, e[move], c[who]])
            for w, b, g, d in layers:
                h = w @ h + b
                h = (h - h.mean()) / np.sqrt(h.var() + 1e-5) * g + d
                np.maximum(h, 0.0, out=h)
            z = o[0] @ h + o[1]
            z = np.exp(z - z.max())
            out[:3] += z / z.sum()
            out[3:] += 1.0 / (1.0 + np.exp(-(t[0] @ h + t[1])))
        return out / len(self.nets)


class SlideRead:
    """The model on the live fight. frame() on every new state; look(kind) for a takedown LEAD frames from now."""

    # what a takedown brought over the next 150 frames online, % of a bar (12-11): hit 10.3 net of its 11 (95), blocked -7.8
    # (29, few people punished it in full), gone past him -8.0 (51); a little worse here, since it will be seen more often
    WORTH, BLOCK_COST, MISS_COST, STUFFED, BAR = 10.3, 13.0, 9.0, 15.0, 5.0     # (a breaker takes two bars)
    EX_MORE = 4.0                                             # 15% instead of 11%
    ABSORBED = 3.0                                            # what the hit it takes in costs

    LOW_PRIOR, LOW_HALF = 1.5, 3600.0          # his answer to the bot's own takedowns: prior weight, half-life in frames

    def __init__(self, model: SlideModel):
        self.model = model
        self.who, self.name, self.char = 0, "", ""
        self.reset()

    def reset(self) -> None:
        self.spot, self.rows, self.t, self.prev_bot = Spot(), [], 0, N
        self.his_move = self.own_move = 0
        self.habits = Habits()
        self.last = None
        self.low_n = self.low_told = self.low_seen = 0.0    # takedowns, what the model said, what he did: this match, decaying
        self.low_at = 0

    def note(self, low: float, blocked: bool) -> None:
        """One of the bot's own takedowns came to an end: the model's chance that he blocks it low, and whether he did.
        People learn to crouch-block it faster than the recordings (made before the bot had it) can show: from here on
        his chance of blocking low gets an extra share: the blocks beyond the model's word over the takedowns so far
        (prior LOW_PRIOR), so one blocked takedown keeps all but the surest moments off for a minute or two; the evidence
        halves every LOW_HALF frames."""
        k = 0.5 ** ((self.t - self.low_at) / self.LOW_HALF)
        self.low_n, self.low_at = self.low_n * k + 1.0, self.t
        self.low_told, self.low_seen = self.low_told * k + low, self.low_seen * k + float(blocked)

    def low_extra(self) -> float:
        k = 0.5 ** ((self.t - self.low_at) / self.LOW_HALF)
        return max(0.0, self.low_seen - self.low_told) * k / (self.low_n * k + self.LOW_PRIOR)

    def opponent(self, char: str, trait) -> None:
        """A new opponent: his row in the model ("char_subzero_b", "trait_subzero2" -> "subzero_2"), habits from nothing."""
        key = f"{char[:-2]}|{trait}"
        if key != self.name:
            self.name = key
            self.char = char
            base = char[5:-2] if char.startswith("char_") else char
            num = "".join(ch for ch in str(trait or "") if ch.isdigit())[-1:]
            self.who = self.model.people.get(f"{base}_{num}", 0)
            self.reset()

    def frame(self, me, opp) -> None:
        q = self.spot.push(opp.action, opp.move_hash, opp.y, opp.z, opp.meter, opp.life, me.action, me.move_hash, me.y, me.z, me.life)
        self.feed(q, int(self.spot.hh), int(self.spot.bh))

    def feed(self, q: np.ndarray, hh: int, bh: int) -> None:
        self.his_move, self.own_move = hh or self.his_move, bh or self.own_move
        self.t += 1
        self.habits.frame(self.t, q, self.prev_bot)
        self.prev_bot = int(q[I["bc"]])
        self.rows.append(q)
        del self.rows[:-6]

    def look(self, kind: int = NEUTRAL) -> np.ndarray | None:
        if len(self.rows) < 5:
            return None
        self.last = self.model(self.x(kind), self.who, self.model.moves.get((self.who - 1, self.his_move), 0))
        return self.last

    def x(self, kind: int) -> np.ndarray:
        return features(self.rows[-1], float(self.rows[-5][I["gap"]]), kind, move_row(self.char, self.his_move),
                        move_row("char_scorpion_a", self.own_move), self.habits.row(kind))

    def worth(self, p: np.ndarray, meter: float, bar: float = 1 / 3) -> tuple[float, str]:
        """(expected % of a bar, "ex" or "plain") of the better takedown for these chances."""
        plain, ex = self.both(p)
        return (ex, "ex") if meter >= bar - 1e-6 and ex > plain else (plain, "plain")

    def both(self, p: np.ndarray) -> tuple[float, float]:
        """Expected % of a bar of the plain and of the EX takedown for these chances (the bar's price counted in)."""
        hit, low, over, t6, t10 = (float(v) for v in p)
        q = self.low_extra()
        if q > 0.0:
            hit, low, over = hit * (1.0 - q), low + (1.0 - low) * q, over * (1.0 - q)
        early = t6 + 0.6 * max(0.0, t10 - t6)                 # (from frame 7 highs pass over it)
        plain = hit * ((1 - early) * self.WORTH - early * self.STUFFED) - low * self.BLOCK_COST - over * self.MISS_COST
        ex = hit * (self.WORTH + self.EX_MORE) - t10 * self.ABSORBED - low * self.BLOCK_COST - over * self.MISS_COST - self.BAR
        return plain, ex

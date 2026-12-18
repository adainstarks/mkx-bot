"""A second player that does what real opponents did in the same spot (12-11).

The online recordings show every frame of every fight: both fighters' states, moves, places, meters. tools/
build_person_db.py turns the opponents' side back into pad inputs, one per frame ("what he must hold after this frame so
that the next frames look as they did"), next to a short description of the spot (Spot) on every frame. PersonDriver
plays from that on a copy's second pad: it looks up the recorded moment most like the one on screen, then plays his
recorded inputs on from there, frame by frame, for as long as the fight goes the way the recording went. When it goes
another way (his attack is blocked where it hit, the bot does something else, he is hit) it looks up the next moment.
So his strings, hit confirms, jump-ins, wake-ups, pokes after a block and his waiting keep their real timing, and what
follows what is what people did against this bot, not a rule. No learning, nothing of the bot's is read.

Inside the bot's process (Env.p2, train.py --p2-person FILE), called on every new frame before the bot's input goes in:
with the lockstep gate both inputs are in place when the copy moves on.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .pad import Btn, Dir

WALL = 1300.0
N, D, J, A, B, H, K, T = range(8)           # free on the ground, dash/run, jump, attack, blockstun, hit, down/rising, throw
NAMES = "NDJABHKT"
JUMPS = {0x2004: 0, 0x2005: 0, 0x2006: 2, 0x2007: 2, 0x2008: 1, 0x2009: 1, 0x200E: 1}
BUSY = (B, H, K, T)
FREE_AT = (N, D, J)
U_, D_, F_, B_ = 1, 2, 4, 8                   # relative directions in a track (f = towards the other fighter)
FIELDS = ("hc", "hte", "hw", "hh", "bc", "bte", "bw", "bh", "gap", "hz", "bz", "hzv", "bzv", "hcor", "bcor",
          "hm", "hl", "bl", "tf", "btf")


def cls(word: int) -> int:
    """The class of an action word."""
    w = word & 0xFFFF
    k = w >> 8
    if k in (0x52, 0x53):
        return A
    if k in (0x4A, 0x4B):
        return B
    if k == 0x46:
        return H
    if k in (0x42, 0x62) or w == 0x2003:
        return K
    if k == 0x12:
        return T
    if w in JUMPS:
        return J
    if w in (0x2010, 0x2011, 0x2014):
        return D
    return N


def sub(word: int) -> int:
    """What kind of it: standing, walking f / b, crouching, blocking high / low; dash f / run / dash b; jump f / n / b."""
    w = word & 0xFFFF
    k = w >> 8
    if w in JUMPS:
        return JUMPS[w]
    if w == 0x2000:
        return 1
    if w == 0x2001:
        return 2
    if w == 0x2010:
        return 0
    if w == 0x2014:
        return 1
    if w == 0x2011:
        return 2
    if k == 0x01:
        return 3
    if k in (0x08, 0x0A, 0x4A):
        return 4
    if k in (0x09, 0x0B, 0x4B):
        return 5
    return 0


class Spot:
    """Both fighters on one frame, as the look-up compares them. Fed frame by frame, live and from a recording alike."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.h = [None, 0, 0, 60]         # his class, word group, frames in it, frames since he was last busy
        self.b = [None, 0, 0, 60]
        self.hh = self.bh = 0
        self.hz = self.bz = 0.0

    @staticmethod
    def _side(st, word, hsh, old):
        c = cls(word)
        same = c == st[0] and (c != A or hsh == old or hsh == 0)
        st[2] = min(st[2] + 1, 250) if same else 0
        st[0], st[1] = c, sub(word)
        st[3] = min(st[3] + 1, 60) if c in FREE_AT else 0
        return c

    def push(self, hw, hh, hy, hz, hm, hl, bw, bh, by, bz, bl) -> np.ndarray:
        """his word, hash, place, height, meter, life; the bot's word, hash, place, height, life"""
        hh, bh = int(hh) if cls(hw) == A else 0, int(bh) if cls(bw) == A else 0
        self._side(self.h, hw, hh, self.hh)
        self._side(self.b, bw, bh, self.bh)
        hzv, bzv = hz - self.hz, bz - self.bz
        self.hh, self.bh, self.hz, self.bz = hh, bh, hz, bz
        right = hy <= by                        # he is on the left side: his back is to the low wall
        hcor = hy + WALL if right else WALL - hy
        bcor = WALL - by if right else by + WALL
        return np.array([self.h[0], self.h[2], self.h[1], 0, self.b[0], self.b[2], self.b[1], 0, abs(hy - by), hz, bz,
                         min(max(hzv, -40), 40), min(max(bzv, -40), 40), min(max(hcor, 0), 600), min(max(bcor, 0), 600),
                         hm, hl, bl, self.h[3], self.b[3]], np.float32)


I = {n: i for i, n in enumerate(FIELDS)}


# The scales. NEUTRAL: tuned on held-out fights (12-11, 15 people's files, 1,800 moments where the bot began something or
# he came free): the log-likelihood of what he did in the next 20 frames. TIGHT: in a combo or a string, where the same
# press only works from the same place.
NEUTRAL = {"gap": 50.0, "gapfar": 98.0, "hz": 35.0, "bz": 50.0, "hzv": 8.4, "bzv": 8.4, "cor": 900.0, "hm": 0.3, "life": 0.14,
           "tf": 45.0, "btf": 20.0, "bte": 9.0, "nbte": 0.15, "cfree": 2.24, "cls": 2.8, "bw": 1.05, "bh": 1.8, "hw": 2.8,
           "K": 25, "T": 1.68}
TIGHT = {"gap": 24.0, "gapfar": 70.0, "hz": 40.0, "bz": 50.0, "hzv": 10.0, "bzv": 12.0, "cor": 330.0, "hm": 0.3, "life": 0.4,
         "tf": 20.0, "btf": 20.0, "bte": 9.0, "nbte": 0.15, "cfree": 1.6, "cls": 4.0, "bw": 0.7, "bh": 1.8, "hw": 0.9,
         "K": 6, "T": 0.6}


def scaled(x: np.ndarray, c: dict = TIGHT) -> np.ndarray:
    """The numbers of a spot on a look-up's scale: one unit = a clear difference."""
    g = x[..., I["gap"]]
    cols = [np.where(g < 320, g / c["gap"], 320 / c["gap"] + (g - 320) / c["gapfar"]),
            x[..., I["hz"]] / c["hz"], x[..., I["bz"]] / c["bz"], x[..., I["hzv"]] / c["hzv"], x[..., I["bzv"]] / c["bzv"],
            np.minimum(x[..., I["hcor"]], 450) / c["cor"], np.minimum(x[..., I["bcor"]], 450) / c["cor"],
            np.minimum(x[..., I["hm"]] * 3.0, 3.0) * c["hm"], x[..., I["hl"]] * c["life"], x[..., I["bl"]] * c["life"],
            np.minimum(x[..., I["tf"]], 40) / c["tf"], np.minimum(x[..., I["btf"]], 40) / c["btf"],
            np.minimum(x[..., I["bte"]], 45) / c["bte"]]
    return np.stack(cols, -1).astype(np.float32)


class PersonDB:
    """tools/build_person_db.py's file for one character variation."""
    AHEAD = 150

    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.path = Path(path)
        self.x = z["x"].astype(np.float32)          # (rows, FIELDS) without the hashes
        self.hh, self.bh = z["hh"].astype(np.int64), z["bh"].astype(np.int64)
        self.dir, self.btn = z["dir"], z["btn"].astype(np.int64)
        self.run, self.mid, self.ok = z["run"], z["mid"].astype(bool), z["ok"].astype(bool)
        self.nxt, self.need = z["nxt"].astype(np.int32), z["need"].astype(np.float32)
        self.names = [str(n) for n in z["names"]]
        self.lab = z["lab"]
        self.s = {id(c): scaled(self.x, c) for c in (NEUTRAL, TIGHT)}
        self.hc, self.bc = self.x[:, I["hc"]].astype(np.int8), self.x[:, I["bc"]].astype(np.int8)
        self.hw, self.bw = self.x[:, I["hw"]].astype(np.int8), self.x[:, I["bw"]].astype(np.int8)
        self.hte = self.x[:, I["hte"]].astype(np.int32)
        # the bot's moves: frames from the start to the first active one and to the end (data/persons/bot_moves.json,
        # tools/build_person_db.py --bot-moves), so that two spots inside a move of the bot's compare by how long its hit
        # and its end are away, not by its name
        f = self.path.parent / "bot_moves.json"
        self.bot_moves = {int(h): (int(v[0]), int(v[2])) for h, v in json.loads(f.read_text()).items()} if f.exists() else {}
        hashes, inv = np.unique(self.bh, return_inverse=True)
        t = np.array([self.bot_moves.get(int(h) & 0xFFFFFFFF, (12, 45)) for h in hashes], np.float32)[inv]
        bte = self.x[:, I["bte"]]
        self.bta, self.bend = np.clip(t[:, 0] - bte, -12, 25), np.clip(t[:, 1] - bte, -5, 45)
        # the frames he could move again on, by what he came out of: his own attack, a block, a hit, a knockdown / throw.
        # Half of all starts come within 3 frames of one (12-11), so these moments are looked up among themselves
        fr = np.isin(self.hc, FREE_AT)
        first = np.flatnonzero(fr[1:] & ~fr[:-1] & self.ok[1:] & (self.run[1:] == self.run[:-1])) + 1
        was = self.hc[first - 1]
        self.free_at = {c: first[np.isin(was, (K, T) if c in (K, T) else (c,))] for c in (A, B, H, K, T)}
        # how it went for him from each frame: life he took minus life he lost in the next AHEAD frames, in tenths of a bar
        n = len(self.run)
        steps = np.zeros((2, n + 1))
        for i, f in enumerate(("bl", "hl")):
            d = np.clip(self.x[:-1, I[f]] - self.x[1:, I[f]], 0, 0.5) * (self.ok[1:] & (self.run[1:] == self.run[:-1]))
            steps[i, 2:] = np.cumsum(d)
        ends = np.searchsorted(self.run, self.run, side="right")
        to = np.minimum(np.arange(n) + self.AHEAD, ends)
        took = [steps[i, to] - steps[i, np.arange(n) + 1] for i in (0, 1)]
        self.val = np.clip(took[0] - took[1], -0.4, 0.4).astype(np.float32) * 10
        good = self.ok & ~self.mid
        self.by_class = {c: np.flatnonzero(good & (self.hc == c)) for c in range(8)}
        self.by_hash: dict[int, np.ndarray] = {}
        rows = np.flatnonzero(self.ok & (self.hc == A))
        for h in np.unique(self.hh[rows]):
            self.by_hash[int(h)] = rows[self.hh[rows] == h]


class PersonDriver:
    """Plays a PersonDB on a pad. frame(state) once per game frame, before the frame's input is due."""
    # settings (PARAMS: data/persons/skill.json per character, or train.py --p2-params "REACT=13,skill=0.7")
    LOOSE = 0             # 1: the NEUTRAL scale when he is choosing (predicts people better, fights worse: 12-11)
    K_NEAR = 0            # drawn from this many nearest moments (0: the scale's own K)
    TEMP = 0.0            # and this spread (0: the scale's own T)
    REACT = 13            # the bot does something else than in the recording: his plan goes on this long before he sees it
    FAR = 5.0             # he starts an attack from his recorded distance: at most this much (plus 2%) further away, or
    NEAR = 45.0           # this much closer. Further away it misses, and a missed attack is what he was hit for (12-11)
    START = 2.6           # he is about to start something: look again when the spot is further than this
    AGAIN = 3.2           # every PERIOD frames of neutral
    PERIOD = 30
    COOL = 7              # frames between two look-ups (a contact looks at once)
    BTA = 0.0             # the bot is in a move: one unit of distance per this many frames its first active frame is off
    BEND = 0.0            # ... and its end. 0: by the move's name and the frames in it (as before 12-11 11:50)
    BSTUN = 0.0           # the bot is in a block or hit stun: one unit per this many frames in it (0: the scale's own 9)
    BMOVE = 0.6           # with BTA: another move than the bot's

    def __init__(self, db: PersonDB, pad, me: int = 1, seed: int | None = None, breaks: list | None = None,
                 break_p: float = 0.89, params: dict | None = None):
        # skill: how much more often he does what went well in the recordings among equally similar moments. A replay
        # alone is weaker than the people it came from (they saw what the look-up cannot); set per character so that the
        # bot that fought them online does as well against the stand-in as it did against them (data/persons/skill.json)
        if params is None:
            f = db.path.parent / "skill.json"
            params = json.loads(f.read_text()).get(db.path.stem, {}) if f.exists() else {}
        self.params = dict(params)
        self.skill = float(self.params.get("skill", 0.0))
        for k, v in self.params.items():
            if k != "skill":
                setattr(self, k, type(getattr(type(self), k))(v))          # (an unknown name is an error)
        self.db, self.pad, self.me = db, pad, me
        self.rng = random.Random(seed)
        self.breaks, self.break_p = breaks or [], break_p
        self.spot = Spot()
        self.why: Counter = Counter()
        self.starts = self.came = 0
        self.dist: list = []
        self.events: list = []        # (frame, "q", why, distance, row) look-ups; (frame, "s", label, came, frames it took) starts
        self.reset()

    def reset(self):
        self.spot.reset()
        self.cur = -1
        self.cool = 0
        self.mis = 0
        self.div = 0                  # frames the bot has been doing something else than in the recording
        self.behind = 0               # frames behind the recording (a motion begun late): made up by skipping double rows
        self.hc0 = N
        self.since = 0
        self.checked = -1
        self.combo0 = None
        self.plan = None
        self.prev = None
        self.frame_no = None
        self.expect = None            # (label of a start, the hash it should show, frames left)
        self.pad.set(Dir.NONE, Btn.NONE)

    # -- the look-up ---------------------------------------------------------
    def scale(self, x: np.ndarray) -> dict:
        """TIGHT in his own attack or while the bot is being hit; NEUTRAL else, with LOOSE."""
        return NEUTRAL if self.LOOSE and int(x[0]) != A and int(x[I["bc"]]) not in (H, T) else TIGHT

    def _dist(self, rows: np.ndarray, x: np.ndarray, hh: int, bh: int) -> np.ndarray:
        db, c = self.db, self.scale(x)
        d = np.abs(db.s[id(c)][rows] - scaled(x, c))
        bc, bw = int(x[I["bc"]]), int(x[I["bw"]])
        rb = db.bc[rows]
        d[:, 12] *= np.where(rb == N, c["nbte"], 1.0)     # how long the bot has stood there hardly matters
        both = (rb == A) & (bc == A)
        if self.BSTUN and bc in (B, H):
            d[:, 12] *= np.where(rb == bc, c["bte"] / self.BSTUN, 1.0)
        if self.BTA and bc == A:
            a, e = db.bot_moves.get(bh & 0xFFFFFFFF, (12, 45))
            t = float(x[I["bte"]])
            near = (np.abs(db.bta[rows] - min(max(a - t, -12), 25)) / self.BTA
                    + np.abs(db.bend[rows] - min(max(e - t, -5), 45)) / (self.BEND or 8.0))
            d[:, 12] = np.where(both, near, d[:, 12])
        out = d.sum(1)
        out += np.where(rb != bc, np.where((rb <= J) & (bc <= J), c["cfree"], c["cls"]), 0.0)
        out += np.where((rb == bc) & (bc != A) & (db.bw[rows] != bw), c["bw"], 0.0)
        if bc == A:
            out += np.where(both & (db.bh[rows] != bh), self.BMOVE if self.BTA else c["bh"], 0.0)
        out += np.where(db.hw[rows] != int(x[I["hw"]]), c["hw"], 0.0)
        out += np.where(db.need[rows] > float(x[I["hm"]]) + 0.01, 5.0, 0.0)
        return out

    def _query(self, x: np.ndarray, hh: int, bh: int, why: str) -> int:
        db, hc = self.db, int(x[I["hc"]])
        if hc == A:
            rows = db.by_hash.get(hh)
            if rows is None:
                return -1
            te = int(x[I["hte"]])
            near = rows[np.abs(db.hte[rows] - te) <= 1]
            if not len(near):
                return -1
            rows = near
        elif why == "free" and len(db.free_at.get(self.hc0, ())) >= 8:
            rows = db.free_at[self.hc0]
        else:
            rows = db.by_class[hc]
            if not len(rows):
                return -1
        d = self._dist(rows, x, hh, bh)
        if hc in BUSY:
            d = d + np.minimum(np.abs(db.hte[rows] - int(x[I["hte"]])), 40) / 5.0
        c = self.scale(x)
        near_n = self.K_NEAR or c["K"]
        k = min(len(d), near_n * 12)
        order = np.argpartition(d, k - 1)[:k]
        order = order[np.argsort(d[order])]
        pick, seen = [], []
        for j in order:                                 # one per recorded moment
            r = int(rows[j])
            if any(abs(r - q) < 25 for q in seen):
                continue
            seen.append(r)
            pick.append((float(d[j]), r))
            if len(pick) >= near_n:
                break
        # (an attack right after this moment only works from its own distance)
        off = [self._reach_off(x, r) if int(x[0]) != A and self._attacks(r) else 0.0 for _, r in pick]
        w = [np.exp(-(q - pick[0][0]) / (self.TEMP or c["T"]) - o + self.skill * float(db.val[r])) for (q, r), o in zip(pick, off)]
        if sum(w) <= 0:
            w = [1.0] * len(pick)
        q, r = self.rng.choices(pick, weights=w)[0]
        self.why[why] += 1
        self.dist.append(q)
        self.events.append((self.frame_no, "q", why, round(float(q), 2), int(r)))
        if len(self.dist) > 4000:
            del self.dist[:2000]
        self.since, self.cool, self.mis, self.div, self.behind = 0, self.COOL, 0, 0, 0
        if db.mid[r]:                                   # he was half-way through a motion when he came free: all of it
            r0 = r
            while r > 0 and db.mid[r] and db.run[r - 1] == db.run[r]:
                r -= 1
            self.behind = r0 - r
        return r

    def _reach_off(self, x: np.ndarray, r: int) -> float:
        """How far outside its own distance an attack recorded after row r would start from here."""
        g = float(x[I["gap"]]) - float(self.db.x[r, I["gap"]])
        return max(0.0, g - self.FAR) / 8.0 + max(0.0, -g - self.NEAR) / 20.0

    def _attacks(self, r: int) -> bool:
        """Does the recording begin an attack (not a jump or a dash) within 15 frames of row r?"""
        db = self.db
        t = r + int(db.nxt[r])
        return 0 < db.nxt[r] <= 15 and t < len(db.hc) and db.hc[t] == A

    # -- one frame -----------------------------------------------------------
    def frame(self, s) -> None:
        him, bot = (s.p2, s.p1) if self.me == 1 else (s.p1, s.p2)
        if self.frame_no is not None and not 0 < s.frame - self.frame_no < 60:
            self.reset()
        self.frame_no = s.frame
        x = self.spot.push(him.action, him.move_hash, him.y, him.z, him.meter, him.life,
                           bot.action, bot.move_hash, bot.y, bot.z, bot.life)
        hh, bh = self.spot.hh, self.spot.bh
        db = self.db
        self.cool = max(0, self.cool - 1)
        self.since += 1
        hc, bc = int(x[0]), int(x[4])
        cur = self.cur
        if cur >= 0:
            cur += 1
            if self.behind and cur + 1 < len(db.run) and db.mid[cur] and db.dir[cur] == db.dir[cur - 1] and db.btn[cur] == db.btn[cur - 1]:
                cur += 1                                # the second frame of the same direction: left out
                self.behind -= 1
            if cur >= len(db.run) or db.run[cur] != db.run[cur - 1] or not db.ok[cur]:
                cur = -1
        why = "new" if cur < 0 else self._off(x, hh, bh, cur)
        if why == "new" and hc in FREE_AT and self.hc0 not in FREE_AT:
            why = "free"
        if why:
            q = self._query(x, hh, bh, why)
            if q >= 0:
                cur = q
            elif cur < 0 or why in ("free", "hit", "blocked"):
                cur = -1
        self.cur = cur
        if cur >= 0:
            d, b = int(db.dir[cur]), int(db.btn[cur])
        else:
            d, b = 0, int(Btn.BLOCK) if hc in BUSY else 0
        if self._break(him, x):
            d, b = F_, int(Btn.BLOCK)
        right = him.y <= bot.y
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
        self.hc0 = hc
        self._count(cur, hh, hc)

    def _off(self, x, hh, bh, cur) -> str | None:
        """Why the recording no longer fits (None: it still does)."""
        db = self.db
        hc, bc = int(x[0]), int(x[4])
        rh, rb = int(db.hc[cur]), int(db.bc[cur])
        hte, bte = int(x[1]), int(x[5])
        committed = bool(db.mid[cur])                 # half-way through a motion: finish it
        if hc != rh:
            self.mis += 1
            if hc == H and hte == 0:
                return None                           # a blocked hit shows one frame of 0x4600 first: wait for the next
            if hc in BUSY:
                if hte <= 1 or rh not in BUSY:        # just hit / blocked something, or thrown
                    return {B: "blocked", H: "hit", K: "down", T: "throw"}[hc] if self.cool == 0 or hte <= 1 else None
                return None if self.mis < 4 else "busy"
            if rh in BUSY or (rh == A and hc in FREE_AT and self.hc0 == A):
                return "free"                         # he can move and the recording cannot yet
            if committed and self.mis < 10:
                return None
            return "other" if self.mis > 7 else None
        if hc == A and hh and db.hh[cur] and int(db.hh[cur]) != hh:
            self.mis += 1
            return "move" if self.mis > 4 else None
        hit = bc in (B, H, K, T)
        if bc != rb or (bc == A and bh and int(db.bh[cur]) != bh):
            if hit != (rb in (B, H, K, T)) or (hit and bc != rb and not (bc in (H, K) and rb in (H, K))):
                self.mis += 1                         # a hit here, none there (or blocked / clean)
                if committed or int(db.btn[cur]) & ~int(Btn.BLOCK):
                    return None                       # (not in the middle of a press)
                return "contact" if self.mis >= 2 and (hc != A or self.cool == 0) else None
            self.mis = 0
            self.div += 1
            if hc == A or committed or self.cool or db.nxt[cur] <= 3:
                return None
            if self.div >= self.REACT if self.REACT else bte <= 1 or int(db.x[cur, I["bte"]]) <= 1:
                return "bot"                          # the bot began something there or here
        else:
            self.mis = self.div = 0
        if hc == A or committed or hc in BUSY:
            return None
        if 0 < db.nxt[cur] <= 9 and self.checked != cur + int(db.nxt[cur]) and self.cool == 0:
            self.checked = cur + int(db.nxt[cur])
            g, r = float(x[I["gap"]]), float(db.x[cur, I["gap"]])
            far = self._attacks(cur) and not -self.NEAR <= g - r <= self.FAR + 0.02 * r
            if far or float(self._dist(np.array([cur]), x, hh, bh)[0]) > self.START:
                return "start"
        if self.since >= self.PERIOD and self.cool == 0:
            self.since = 0
            if float(self._dist(np.array([cur]), x, hh, bh)[0]) > self.AGAIN:
                return "drift"
        return None

    def _break(self, him, x) -> bool:
        """Breakers as people break: once a combo, at a depth they broke at, with the meter and stamina for it."""
        if int(x[0]) != H:
            self.combo0 = self.plan = None
            return False
        if self.combo0 is None:
            self.combo0 = him.life
        if not self.breaks or him.meter < 0.66 or him.stamina < 99:
            return False
        if self.plan is None:
            self.plan = (self.rng.random() < self.break_p, self.rng.choice(self.breaks))
        return bool(self.plan[0]) and self.combo0 - him.life >= self.plan[1] - 1e-9

    def _count(self, cur: int, hh: int, hc: int) -> None:
        """How many of the recorded starts came out as they should."""
        db = self.db
        if self.expect is not None:
            h, left, lab = self.expect
            if hh == h or left <= 0:
                self.came += hh == h
                self.events.append((self.frame_no, "s", lab, int(hh == h), 8 - left))
                self.expect = None
            else:
                self.expect = (h, left - 1, lab)
        if cur >= 0 and db.nxt[cur] == 1 and cur + 1 < len(db.hh) and int(db.hh[min(cur + 1, len(db.hh) - 1)]):
            self.starts += 1
            self.expect = (int(db.hh[cur + 1]), 8, db.names[int(db.lab[cur + 1])] if db.lab[cur + 1] >= 0 else "")

    def dump(self, path) -> None:
        """The look-ups and starts since the last dump, appended as JSON lines."""
        ev, self.events = self.events, []
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in ev)

    def stats(self) -> dict:
        return {"p2_file": self.db.path.stem, "p2_params": self.params, "p2_looks": dict(self.why), "p2_starts": self.starts, "p2_came": self.came,
                "p2_dist": round(float(np.median(self.dist)), 2) if self.dist else None}

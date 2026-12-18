"""Turn game states into the vector a policy sees.

One implementation for both uses: the live loop pushes each frame as it
arrives, and the learner replays recorded frames through the same code, so a
change to the features never leaves old recordings behind (runs keep the raw
per-frame numbers, not just the vectors).

Everything is from the bot's side (me / opponent, forward = toward the
opponent), so one policy plays either player on either side of the screen.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .state import GameState

VERSION = 2
VERSION_EXTRA = 3          # with the extra block below

# high byte of the action word; anything else lands in a shared "other" slot
KINDS = (0x00, 0x01, 0x08, 0x09, 0x0A, 0x0B, 0x12, 0x20, 0x42, 0x46, 0x4A,
         0x4B, 0x52, 0x53, 0x62)
N_KIND = len(KINDS) + 1
N_SUB = 22                 # low byte 0..20, + "other"
N_FLAG = 4                 # airborne, settled, cinematic, grabbed
PER_FIGHTER = N_KIND + N_SUB + 4 + N_FLAG + 1
N_SCALAR = 13

Y_SCALE = 400.0            # about mid-screen
STAGE_SCALE = 1200.0       # the stage runs to about +-1300
Z_SCALE = 200.0            # about one jump
DT_CAP = 60                # "frames in this action" saturates at one second

ACT_CINEMATIC = 0x10000    # both fighters locked in an X-ray (scripted 12-02)
ACT_GRABBED = 0x20000      # name kept for the feature layout: it is the side knocked
                           # off by a breaker (scripted 12-02), not a throw victim


# -- the extra block (12-04: the bot may cheat and play unfair) -------
# Appended after the last-move one-hot, only when asked for (extra=True), so
# networks trained without it keep working. What a person reads from the
# animation, read from the game's own data on the move's first frame instead:
# the opponent's move (the height of the hit about to come from the game's
# AttackProps, Fighter.block_req; start-up, active, recovery, advantage and
# damage from the move table by move hash, mkx.movedata.by_hash; how far into
# the move he is), the bot's own move (how minus it is, how long until it can
# act), and who the opponent is (character and variation). Recordings keep
# the move hash and block_req per frame (mkx.runner.raw_row, 12-04 on), and
# meta.json the opponent's trait, so the learner rebuilds the same vector.
ROSTER = ("Alien", "Aztec", "BoRaiChoDLC", "CageJr", "Ermac", "Goro", "Jason", "Jax",
          "JaxJr", "JohnnyCage", "Kano", "Kenshi", "KenshiJr", "Kitana", "KungLaoJr",
          "Kunglao", "LadyBug", "LeatherFace", "LiuKang", "MasterMale", "Mileena",
          "Nomad", "Predator", "QuanChi", "Raiden", "Reptile", "Scorpion", "Shinnok",
          "Sonya", "SubZero", "TanyaDLC", "Tremor", "Triborg")   # frozen: the layout depends on it
N_ROSTER = len(ROSTER) + 1                  # + unknown
N_VAR = 5                                   # trait 1..4 (Triborg has four) + unknown
HEIGHTS = ("high", "mid", "low", "overhead", "unblockable", "throw")
_LEVEL = {"high": "high", "mid": "mid", "low": "low", "overhead": "overhead",
          "type4": "unblockable"}
N_MOVE = 1 + len(HEIGHTS) + 9               # opponent's move, see _opp_move
N_MINE = 4                                  # the bot's own move, see _my_move
N_EXTRA = N_MOVE + N_MINE + N_ROSTER + N_VAR
HASH_CAP = 120                              # "frames into this move" saturates at 2 s

# -- the habit block (12-16, docs/BOLT_ONS.md part 4; ROADMAP phase 2's first item) ---------
# Running counts of what the opponent does, this round and this match (the run), as rates,
# read from the frames the bot may see him in (the reaction delay): his jump-ins on the bot's
# get-ups; what he does after blocking; his throws; his attacks' hit heights and how long his
# strings are; whether he punishes the bot's whiffs. Hand-built counts cannot memorise a fight,
# so what the net learns from them carries over to new people (DRON, He et al. 2016). Appended
# after everything else, only when asked for (habits=True), so nets without it keep working;
# a net grown to it starts with zero weights on it and plays as before until it learns them.
VERSION_HABITS = 4
HABIT_HEIGHTS = ("high", "mid", "low", "overhead")
N_HABIT_SCALE = 17                          # one scale's numbers, see _HabitCounts.write
N_HABIT = 2 * N_HABIT_SCALE + 1             # this round, this match, the round number
GETUP_KIND = 0x62                           # the bot's get-up after a knockdown (state.ACT_GRABBED)
STUN_KINDS = (0x4A, 0x4B)                   # blockstun
HIT_KIND, JUMP_KIND, THROW_KIND = 0x46, 0x20, 0x12
GETUP_AFTER = 20        # frames after the bot's get-up in which his jump still counts as a jump-in on it
AFTER_BLOCK = 30        # frames after his blockstun in which his first action is read (none: "waits")
WHIFF_GRACE = 6         # frames after the bot's attack in which a hit or block still makes it no whiff
WHIFF_AFTER = 30        # frames after a whiff in which a hit on the bot counts as a punish
STRING_GAP = 10         # frames between two of his attacks that still make them one string
JUMP_Z = 20.0           # height above which he is in the air (env.py's jump-in reads)
ATTACK_KINDS = (0x12, 0x52, 0x53)           # throw, attack, attack (second word)


def obs_size(n_actions: int, extra: bool = False, habits: bool = False) -> int:
    return N_SCALAR + 2 * PER_FIGHTER + n_actions + (N_EXTRA if extra else 0) + (N_HABIT if habits else 0)


def layout_of(n_in: int, n_actions: int) -> tuple[bool, bool]:
    """(extra, habits) of a net whose input is n_in wide (its weights file's n0_w0.shape[1])."""
    for extra in (True, False):
        for habits in (False, True):
            if obs_size(n_actions, extra, habits) == n_in:
                return extra, habits
    raise ValueError(f"no feature layout is {n_in} inputs wide with {n_actions} moves")


def trait_number(trait: str | None) -> int:
    """'trait_aztec2' -> 2; 0 = unknown."""
    digits = ""
    for ch in reversed(trait or ""):
        if not ch.isdigit():
            break
        digits = ch + digits
    return int(digits) if digits else 0


def _roster_index(name: str) -> int:
    from . import movedata
    key = movedata.game_key(name) if name else None
    return ROSTER.index(key) if key in ROSTER else len(ROSTER)


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


class Featurizer:
    def __init__(self, me: int = 0, n_actions: int = 0, reaction_delay: int = 0,
                 extra: bool = False, opp_trait: str | None = None, habits: bool = False):
        self.me = me
        self.n_actions = n_actions
        self.reaction_delay = reaction_delay
        self.extra = extra
        self.habits = HabitTracker(me, reaction_delay) if habits else None
        self.size = obs_size(n_actions, extra, habits)
        self.hist: deque[GameState] = deque(maxlen=reaction_delay + 2)
        self._since = [0, 0]
        self._last_action = [-1, -1]
        self._hash = [0, 0]
        self._into = [0, 0]              # frames since each fighter's move hash changed
        self.opp_var = trait_number(opp_trait)
        self._roster: dict[str, int] = {}

    def set_opp_trait(self, trait: str | None) -> None:
        self.opp_var = trait_number(trait)

    def reset(self) -> None:
        self.hist.clear()
        self._since = [0, 0]
        self._last_action = [-1, -1]
        self._hash = [0, 0]
        self._into = [0, 0]
        # not the habit counts: they run the whole run (one Featurizer a run, when playing and in the learner, which
        # never resyncs); a resync (the run's start, the online intro's side probe) forgets frames, not his habits

    def push(self, s: GameState) -> None:
        for i, f in enumerate((s.p1, s.p2)):
            if f.action == self._last_action[i]:
                if self._since[i] < DT_CAP:
                    self._since[i] += 1
            else:
                self._since[i] = 0
                self._last_action[i] = f.action
            if f.move_hash == self._hash[i]:
                if self._into[i] < HASH_CAP:
                    self._into[i] += 1
            else:
                self._into[i] = 0
                self._hash[i] = f.move_hash
        self.hist.append(s)
        if self.habits is not None:
            self.habits.push(s)

    # -- extra block --------------------------------------------------------
    @staticmethod
    def _entry(f) -> dict | None:
        if not f.move_hash or not f.name:
            return None
        from . import movedata
        e = movedata.by_hash(f.name, f.move_hash)
        return e if e and "startup" in e else None

    def _opp_move(self, out: np.ndarray, i: int, opp, into: int) -> int:
        e = self._entry(opp)
        attacking = (opp.action >> 8) & 0xFF in ATTACK_KINDS
        if e is not None:
            out[i] = 1.0
        h = ""
        if attacking:
            if opp.block_req >= 0:
                from .state import block_name
                h = block_name(opp.block_req)
            elif e is not None:
                h = _LEVEL.get(e.get("level", ""), "")
        if h in HEIGHTS:
            out[i + 1 + HEIGHTS.index(h)] = 1.0
        j = i + 1 + len(HEIGHTS)
        if e is not None:
            su, ac, rc = float(e["startup"]), float(e.get("active", 0)), float(e.get("recover", 0))
            ba, ha = float(e.get("block_adv", 0)), float(e.get("hit_adv", 0))
            out[j] = _clip(su / 40.0, 0.0, 2.0)
            out[j + 1] = _clip(ac / 20.0, 0.0, 2.0)
            out[j + 2] = _clip(rc / 60.0, 0.0, 2.0)
            out[j + 3] = _clip(ba / 40.0)
            out[j + 4] = _clip(ha / 40.0)
            out[j + 5] = _clip(float(e.get("damage", 0)) / 20.0, 0.0, 2.0)
            out[j + 6] = 1.0 if ba <= -6 else 0.0           # Hellfire's fastest punish is 6 frames
            out[j + 7] = _clip((su - into) / 60.0, 0.0, 1.0)  # until the hit is out
            out[j + 8] = _clip((su + ac + rc - into) / 120.0, 0.0, 1.0)  # until he can act
        return i + N_MOVE

    def _my_move(self, out: np.ndarray, i: int, me, into: int) -> int:
        e = self._entry(me)
        if e is not None:
            su, ac, rc = float(e["startup"]), float(e.get("active", 0)), float(e.get("recover", 0))
            out[i] = 1.0
            out[i + 1] = _clip(float(e.get("block_adv", 0)) / 40.0)
            out[i + 2] = _clip((su + ac + rc - into) / 120.0, 0.0, 1.0)
        out[i + 3] = into / HASH_CAP
        return i + N_MINE

    def _extra(self, out: np.ndarray, i: int, me, opp) -> None:
        d = self.reaction_delay
        opp_into = max(0, self._into[1 - self.me] - d)
        i = self._opp_move(out, i, opp, opp_into)
        i = self._my_move(out, i, me, self._into[self.me])
        if opp.name not in self._roster:
            self._roster[opp.name] = _roster_index(opp.name)
        out[i + self._roster[opp.name]] = 1.0
        i += N_ROSTER
        out[i + (self.opp_var - 1 if 1 <= self.opp_var <= 4 else N_VAR - 1)] = 1.0

    def delayed(self) -> GameState:
        """The state the bot is allowed to see the opponent in."""
        d = self.reaction_delay
        return self.hist[-1 - d] if len(self.hist) > d else self.hist[0]

    def obs(self, last_macro: int = -1) -> np.ndarray:
        h = self.hist
        s = h[-1]
        prev = h[-2] if len(h) >= 2 else s
        d = self.reaction_delay
        s_opp = h[-1 - d] if len(h) > d else h[0]
        s_opp_prev = h[-2 - d] if len(h) > d + 1 else s_opp
        if self.me == 0:
            me, me_prev, opp, opp_prev = s.p1, prev.p1, s_opp.p2, s_opp_prev.p2
        else:
            me, me_prev, opp, opp_prev = s.p2, prev.p2, s_opp.p1, s_opp_prev.p1
        sign = 1.0 if me.y <= opp.y else -1.0
        out = np.zeros(self.size, dtype=np.float32)
        out[0] = me.life
        out[1] = opp.life
        out[2] = me.meter
        out[3] = opp.meter
        out[4] = me.stamina / 100.0
        out[5] = opp.stamina / 100.0
        out[6] = abs(opp.y - me.y) / Y_SCALE
        out[7] = me.z / Z_SCALE
        out[8] = opp.z / Z_SCALE
        out[9] = sign * me.y / STAGE_SCALE      # near -1: my back is on the wall
        out[10] = sign * (me.y - me_prev.y) / 10.0
        out[11] = sign * (opp.y - opp_prev.y) / 10.0
        out[12] = (me.z - me_prev.z) / 10.0
        i = N_SCALAR
        since_opp = min(self._since[1 - self.me] + d, DT_CAP)
        for f, since in ((me, self._since[self.me]), (opp, since_opp)):
            kind = (f.action >> 8) & 0xFF
            out[i + (KINDS.index(kind) if kind in KINDS else N_KIND - 1)] = 1.0
            i += N_KIND
            sub = f.action & 0xFF
            out[i + (sub if sub < N_SUB - 1 else N_SUB - 1)] = 1.0
            i += N_SUB
            out[i + min(f.phase, 3)] = 1.0
            i += 4
            if f.flags & 0x8:
                out[i] = 1.0
            if f.flags & 0x80000:
                out[i + 1] = 1.0
            if f.action & ACT_CINEMATIC:
                out[i + 2] = 1.0
            if f.action & ACT_GRABBED:
                out[i + 3] = 1.0
            i += N_FLAG
            out[i] = since / DT_CAP
            i += 1
        if self.n_actions and 0 <= last_macro < self.n_actions:
            out[i + last_macro] = 1.0
        if self.extra:
            self._extra(out, i + self.n_actions, me, opp)
        if self.habits is not None:
            self.habits.write(out, self.size - N_HABIT)
        return out


# -- the habit block's counting (see "the habit block" above) --------------------------------
def _attack_height(f) -> str:
    """The hit height of the attack he is in ('' unknown): the game's AttackProps when read
    (block_req), else the move table's level."""
    if f.block_req >= 0:
        from .state import block_name
        return block_name(f.block_req)
    e = Featurizer._entry(f)
    return _LEVEL.get(e.get("level", ""), "") if e else ""


class _HabitCounts:
    """One scale's counts (this round, or this match)."""

    __slots__ = ("getups", "jumpins", "after", "attacks", "throws", "heights", "strings", "string_hits",
                 "whiffs", "punished")

    def __init__(self) -> None:
        self.getups = self.jumpins = 0
        self.after = [0, 0, 0, 0]               # after his blockstun: presses, throws, jumps, waits
        self.attacks = self.throws = 0
        self.heights = [0, 0, 0, 0]             # HABIT_HEIGHTS
        self.strings = self.string_hits = 0
        self.whiffs = self.punished = 0

    def write(self, out: np.ndarray, i: int) -> int:
        def rate(a: float, b: float) -> float:
            return a / b if b else 0.0
        out[i] = rate(self.jumpins, self.getups)              # he jumps in on the bot's get-ups
        out[i + 1] = min(self.getups, 4) / 4.0                # ... out of this many (how sure)
        n = sum(self.after)
        for k in range(4):
            out[i + 2 + k] = rate(self.after[k], n)           # after blocking: presses, throws, jumps, waits
        out[i + 6] = min(n, 6) / 6.0
        out[i + 7] = rate(self.throws, self.throws + self.attacks)   # his throws among his moves
        out[i + 8] = self.throws / (self.throws + 2.0)        # how many throws (saturating)
        nh = sum(self.heights)
        for k in range(4):
            out[i + 9 + k] = rate(self.heights[k], nh)        # his attacks' hit heights
        out[i + 13] = min(self.attacks, 10) / 10.0
        out[i + 14] = min(rate(self.string_hits, self.strings) / 4.0, 1.0)   # attacks a string, /4
        out[i + 15] = rate(self.punished, self.whiffs)        # he punishes the bot's whiffs
        out[i + 16] = min(self.whiffs, 5) / 5.0
        return i + N_HABIT_SCALE


class HabitTracker:
    """The habit block's counts, one frame at a time: Featurizer.push gives it every frame, and it
    counts each one `delay` frames late, as the bot may see him (its own queue: Featurizer.reset
    leaves it be). A round starts where a life bar refills (by more than 0.2): online that is the
    next round; on the copies' practice blocks, the refill after a knockout."""

    def __init__(self, me: int, delay: int = 0) -> None:
        self.me = me
        self.delay = delay
        self._q: deque[GameState] = deque(maxlen=delay + 1)
        self.reset()

    def push(self, s: GameState) -> None:
        self._q.append(s)
        if len(self._q) > self.delay:
            self.step(self._q[0])

    def reset(self) -> None:
        self.match = _HabitCounts()
        self.round = _HabitCounts()
        self.round_no = 0
        self._life: tuple[float, float] | None = None
        self._windows()
        self._ok = -1
        self._opp_hash = 0

    def _windows(self) -> None:
        self._gu_open = False          # a get-up of the bot's, or the frames after it, is being watched
        self._gu_left = 0
        self._gu_jump = False
        self._ab_armed = False         # his blockstun ended: his first action is being read
        self._ab_left = 0
        self._my_atk = False           # the bot is in an attack
        self._my_contact = False       # ... that hit or was blocked
        self._grace = -1               # frames left in which a late contact still cancels a whiff
        self._wh_left = -1             # frames left in which a hit on the bot punishes its whiff
        self._hit_run = 0
        self._since_atk: int | None = None    # frames since his last attack frame

    def _add(self, name: str, k: int | None = None) -> None:
        for c in (self.round, self.match):
            if k is None:
                setattr(c, name, getattr(c, name) + 1)
            else:
                getattr(c, name)[k] += 1

    def step(self, s: GameState) -> None:
        me, opp = (s.p1, s.p2) if self.me == 0 else (s.p2, s.p1)
        life = (me.life, opp.life)
        if self._life is not None and (life[0] - self._life[0] > 0.2 or life[1] - self._life[1] > 0.2):
            self.round = _HabitCounts()
            self.round_no += 1
            self._windows()
        self._life = life
        mk = (me.action >> 8) & 0xFF
        ok = (opp.action >> 8) & 0xFF
        air = opp.z > JUMP_Z
        # his jump-ins on the bot's get-ups
        if mk == GETUP_KIND:
            if not self._gu_open:
                self._gu_open, self._gu_jump = True, False
            self._gu_left = GETUP_AFTER
        if self._gu_open:
            if air and ok in (JUMP_KIND,) + ATTACK_KINDS[1:]:
                self._gu_jump = True
            if mk != GETUP_KIND:
                self._gu_left -= 1
                if self._gu_left <= 0:
                    self._add("getups")
                    if self._gu_jump:
                        self._add("jumpins")
                    self._gu_open = False
        # what he does after blocking
        if ok in STUN_KINDS:
            self._ab_armed, self._ab_left = True, AFTER_BLOCK
        elif self._ab_armed:
            k = None
            if ok in ATTACK_KINDS[1:]:
                k = 0
            elif ok == THROW_KIND:
                k = 1
            elif ok == JUMP_KIND and air:
                k = 2
            elif ok == HIT_KIND:
                k = 3                  # hit before he did anything: he waited
            else:
                self._ab_left -= 1
                if self._ab_left <= 0:
                    k = 3
            if k is not None:
                self._add("after", k)
                self._ab_armed = False
        # his throws, attacks, their heights and strings
        attacking = ok in ATTACK_KINDS[1:]
        if ok == THROW_KIND and self._ok != THROW_KIND:
            self._add("throws")
        if attacking and (self._ok not in ATTACK_KINDS[1:] or opp.move_hash != self._opp_hash):
            self._add("attacks")
            h = _attack_height(opp)
            if h in HABIT_HEIGHTS:
                self._add("heights", HABIT_HEIGHTS.index(h))
            if self._since_atk is None or self._since_atk > STRING_GAP:
                self._add("strings")
            self._add("string_hits")
        if attacking:
            self._since_atk = 0
        elif self._since_atk is not None:
            self._since_atk += 1
        self._opp_hash = opp.move_hash
        # whether he punishes the bot's whiffs
        contact = ok == HIT_KIND or ok in STUN_KINDS
        if mk in ATTACK_KINDS[1:]:
            if not self._my_atk:
                self._my_atk, self._my_contact = True, False
            self._my_contact |= contact
        elif self._my_atk:
            self._my_atk = False
            if not self._my_contact and mk != HIT_KIND:     # hit out of it: beaten, not a whiff
                self._grace = WHIFF_GRACE
        if self._grace > 0:
            if contact:
                self._grace = -1       # it connected late (a projectile, a slow hit): no whiff
            else:
                self._grace -= 1
                if self._grace == 0:
                    self._add("whiffs")
                    self._wh_left, self._hit_run = WHIFF_AFTER, 0
                    self._grace = -1
        if self._wh_left > 0:
            self._hit_run = self._hit_run + 1 if mk == HIT_KIND else 0
            if self._hit_run >= 2:     # two frames: a lone 0x46 frame in blockstun is a chip blip
                self._add("punished")
                self._wh_left = -1
            else:
                self._wh_left -= 1
        self._ok = ok

    def write(self, out: np.ndarray, i: int) -> None:
        i = self.round.write(out, i)
        i = self.match.write(out, i)
        out[i] = min(self.round_no, 2) / 2.0

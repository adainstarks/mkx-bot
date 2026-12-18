"""The moves the bot could pick on a recorded state (12-05), for the learner's
masked Double DQN target (learner.py --masked-targets).

The bot picks under masks (reach, X-ray rule, fireball rules, Hell Fire rules,
EX meter, stamina, Flame Aura, dead picks), but the learner's target took its
argmax over all moves: with the 15:00 h6 net the target's best next move was
one the bot could not pick in 59% of 17,826 recorded next states (X-ray
11,111, EX Hell Fire 1,597), worth 0.19 a target on average. A move the bot
never takes in a state is never corrected there, so it can stay overrated and
lift every target that looks at it.

TargetMasker runs PolicyBot's own allowed() on the rows of a recording, in
order, through ReplayEnv: a stand-in for Env with what allowed() reads (the
latest state as the bot saw it, free(), opponent_in_hitstun(), aura_left()
and net_delay), its frame clock and Flame Aura tracking rebuilt from the rows
the way Env._push keeps them. The rules are today's for every recording (the
target asks what the bot can do now), at the training copies' settings:
reaction delay 0, net delay 3, reach slack PolicyBot.REACH_SLACK, no stuff
gate.

    m = TargetMasker("char_scorpion_a", "Hellfire", macro_names, me=0)
    for row in rows: m.push(state_from_row(row, names))
    ok = m.mask()       # bool per macro: the bot could pick it on the last row
"""
from __future__ import annotations

import numpy as np

from . import movedata
from .actions import action_set, move_reach
from .bots import PolicyBot
from .env import Env
from .state import GameState


class ReplayEnv:
    """What PolicyBot.allowed() reads from Env, fed with recorded rows."""

    def __init__(self, me: int, net_delay: int = 3, burners: frozenset = frozenset()):
        self.me = me
        self.net_delay = net_delay
        self.burners = burners
        self.reset()

    def reset(self) -> None:
        self._prev: GameState | None = None
        self._cur: GameState | None = None
        self._mono = 0
        self._my_hash: int | None = None
        self._aura_from: int | None = None
        self._hit_run = 0

    def fighters(self, s: GameState | None = None):
        """As Env.fighters: the last row pushed when no state is given (12-06:
        PolicyBot.dead_pick_mask calls env.fighters() since the after_spear change)."""
        s = s if s is not None else self._cur
        return (s.p1, s.p2) if self.me == 0 else (s.p2, s.p1)

    def push(self, s: GameState) -> None:
        """One row, as Env._push keeps its clock and aura (same order)."""
        prev = self._cur
        step = s.frame - prev.frame if prev is not None else 1
        self._mono += step if 0 < step < 1000 else 1
        me, _ = self.fighters(s)
        if me.move_hash != self._my_hash:
            self._my_hash = me.move_hash
            if me.move_hash and me.move_hash in self.burners:
                self._aura_from = self._mono         # a Flame Aura starts burning
        self._hit_run = self._hit_run + 1 if (me.action >> 8) & 0xFF == 0x46 else 0
        if self._hit_run >= 2 or (prev is not None and s.frame < prev.frame - 60):
            self._aura_from = None
        self._prev, self._cur = prev, s

    @property
    def ready(self) -> bool:
        return self._cur is not None

    def seen(self):
        return self.fighters(self._cur)                # reaction delay 0

    def free(self) -> bool:
        me = self.fighters(self._cur)[0]
        return (me.action >> 8) & 0xFF in (0x00, 0x20) and abs(me.z) < 1

    @staticmethod
    def _comboable(f) -> bool:
        return (f.action >> 8) & 0xFF == 0x46 and f.action & 0xFF not in Env.NOT_COMBOABLE

    def opponent_in_hitstun(self) -> bool:
        if self._prev is None:
            return False
        return (self._comboable(self.fighters(self._cur)[1])
                and self._comboable(self.fighters(self._prev)[1]))

    def aura_left(self, lead: int = 0) -> int:
        if self._aura_from is None:
            return 0
        return max(0, self._aura_from + Env.AURA_FRAMES - (self._mono + lead))


def burner_hashes(character: str) -> frozenset:
    try:
        return frozenset(h for h, e in movedata._hashes(character).items()
                         if (e.get("key") or "").startswith(Env.AURA_KEYS))
    except Exception:
        return frozenset()


_BOTS: dict = {}


def _bot(character: str, variation: str | None, macro_names: tuple, reach_slack: float | None):
    """One PolicyBot per move list, shared by every run's masker (allowed()
    keeps no state between calls that matters here; the learner is one thread)."""
    key = (character, variation, macro_names, reach_slack)
    if key not in _BOTS:
        by_name = {m.name: m for m in action_set(character, variation)}
        missing = [n for n in macro_names if n not in by_name]
        if missing:
            raise ValueError(f"TargetMasker: {character} ({variation}) has no {missing}")
        macros = [by_name[n] for n in macro_names]
        bot = PolicyBot(macros, policy=None, reach=move_reach(character, variation, macros))
        if reach_slack is not None:
            bot.REACH_SLACK = float(reach_slack)
        _BOTS[key] = (bot, burner_hashes(character))
    return _BOTS[key]


class TargetMasker:
    """PolicyBot's act-time masks on one recording's rows (see the module
    docstring). `macro_names` is the learner's move list, in its order."""

    def __init__(self, character: str, variation: str | None, macro_names: list[str], me: int,
                 net_delay: int = 3, reach_slack: float | None = None, own_bot: bool = False):
        if own_bot:      # a bot of its own, for changing its switches (validation, tests)
            _BOTS.pop((character, variation, tuple(macro_names), reach_slack), None)
        self.bot, burners = _bot(character, variation, tuple(macro_names), reach_slack)
        if own_bot:
            _BOTS.pop((character, variation, tuple(macro_names), reach_slack), None)
        macros = self.bot.macros
        self.env = ReplayEnv(me, net_delay, burners)
        self.n = len(macros)
        self._all = np.ones(self.n, dtype=bool)

    def reset(self) -> None:
        self.env.reset()

    def push(self, s: GameState) -> None:
        self.env.push(s)

    def mask(self) -> np.ndarray:
        """Moves the bot could pick on the last row pushed (all of them before
        the first row)."""
        if not self.env.ready:
            return self._all.copy()
        ok = self.bot.allowed(self.env)
        return self._all.copy() if ok is None else np.asarray(ok, dtype=bool)

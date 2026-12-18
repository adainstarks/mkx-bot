"""The end of a match, from the fight's own numbers (12-09, for the online A/B).

12-09: rematches never swapped nets, so a long rematch set
(11 matches against Erron, 12 against Liu Kang) went to one net and counted
as one fight. With train.py --one-match the bot stops at the end of each
match (exit MATCH_DONE) and tools/takeover.py --per-match gives the next
match to the next arm, so every match is a turn and a rematch set gives both
nets turns against the same player.

Fed with the fight tick and both lives once per bot decision:

* a round is under way from the moment both lives are full (0.95+), or from
  the first reading if both fighters are alive then (a bot started again
  in the middle of a match: the rounds before it are unknown, so the count
  can only come up short, never long);
* it ends with a KO when exactly one life has stayed at 0 for KO_FRAMES
  frames (rollback flicker never lasts that long) and the round had run for
  MIN_ROUND frames before it (no real round is shorter; lost_rounds.rounds
  skips them too). Anything else (both at 0, a short one) counts for nobody;
* the match is over when one side has two KOs, or when the fight reloads
  (the tick drops by RELOAD_DROP or more: a rematch) after at least one
  counted KO, whatever the count, so a timeout, a draw or a round the count
  missed still ends it, at the reload instead of at the KO.

tools/analysis/lost_rounds.py rounds() splits recorded runs the same way;
tools/analysis/match_end_check.py replays this on recorded runs against it.
Never raises: a bad reading only leaves the match running.
"""
from __future__ import annotations


class MatchEnd:
    KO_FRAMES = 30
    RELOAD_DROP = 600
    FULL = 0.95
    MIN_ROUND = 120

    def __init__(self) -> None:
        self.wins = 0
        self.losses = 0
        self.finished = 0          # counted KOs since we started
        self.played = False        # a round ran MIN_ROUND frames while we watched
        self.in_round = False
        self.round_from = 0
        self.dead_since: int | None = None
        self.last_frame: int | None = None
        self.done = False
        self.why = ""

    def _begin(self, frame: int) -> None:
        self.in_round, self.round_from, self.dead_since = True, frame, None

    def step(self, frame: int, mine: float, theirs: float) -> bool:
        """True once the match is over (and from then on)."""
        if self.done:
            return True
        try:
            frame, mine, theirs = int(frame), float(mine), float(theirs)
        except (TypeError, ValueError):
            return False
        last, self.last_frame = self.last_frame, frame
        if last is None:
            if mine > 0.0 and theirs > 0.0:
                self._begin(frame)
            return False
        if frame <= last - self.RELOAD_DROP:
            if self.finished:
                self.done = True
                self.why = f"the fight reloaded (a rematch) after {self.wins}-{self.losses}"
                return True
            self.in_round, self.dead_since = False, None      # nothing counted yet: go on
        if not self.in_round:
            if mine >= self.FULL and theirs >= self.FULL:
                self._begin(frame)
            return False
        if frame - self.round_from >= self.MIN_ROUND and mine > 0.0 and theirs > 0.0:
            self.played = True
        if mine <= 0.0 or theirs <= 0.0:
            if self.dead_since is None or frame < self.dead_since:
                self.dead_since = frame
            if frame - self.dead_since >= self.KO_FRAMES:
                long_enough = self.dead_since - self.round_from >= self.MIN_ROUND
                self.in_round, self.dead_since = False, None
                if long_enough and (mine <= 0.0) != (theirs <= 0.0):
                    self.finished += 1
                    if theirs <= 0.0:
                        self.wins += 1
                    else:
                        self.losses += 1
                    if self.wins >= 2 or self.losses >= 2:
                        self.done = True
                        self.why = f"{'won' if self.wins >= 2 else 'lost'} {self.wins}-{self.losses}"
                        return True
        else:
            self.dead_since = None
        return False

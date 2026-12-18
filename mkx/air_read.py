"""Which anti-air pays against his next forward jump, from what he did in the ones before it (12-11).

The flame aura anti-air has a big upside when it lands, but its first version was
wrong. What was wrong:
  * it went out against every jump. His jump punches (1, 2) and empty jumps meet the flames, his jump kicks
    (3, 4) are out early and high and hit the bot before the flames are up. Online since 12-04, forward jumps
    that met a bot able to act: the aura beat 16 of 20 punches and empty jumps (true combo 34.3% when he does
    not break it, the d2's 14.0) and lost to 12 of 15 kicks;
  * part of them started too late (up to 17 frames after he left the ground; the flames need 16 more).
Players keep to one kind: a kick or special share over half so far was followed by one 57-65% of the time,
under 0.3 by one 20% of the time (373 jumps, 80 opponents).

So Env watches each of his forward jumps at a bot that could act (Env._air_watch) and AirRead keeps his
shares of punches, kicks, air specials and empty jumps, faded, over the shares of everybody so far. PAY is
what each answer was worth against each kind at each take-off distance, in % of a life bar (the bot's true
combo when it hit first less his when he did), from replaying the recorded online jumps on a copy's second
pad with the bot playing as online (tools/jumpin_replay_lab.py). pick() takes the answer worth most.
"""
from __future__ import annotations

import re

KINDS = ("punch", "kick", "special", "empty")
ANSWERS = ("aura", "d2", "guard")


def kind_of(func: str | None) -> str:
    """His air move's kind from its name in the move tables ('attack1jumpforward' -> punch)."""
    m = re.match(r"attack([1-4])jump", func or "")
    if m is None:
        return "special"
    return "punch" if m.group(1) in "12" else "kick"


def _at(table, gap: float) -> float:
    for top, v in table:
        if gap < top:
            return v
    return table[-1][1]


class AirRead:
    # 360 forward jumps at a bot able to act, online 12-04..12-11: 253 punches, 69 kicks, 35 specials, 8 empty
    PRIOR = {"punch": 0.69, "kick": 0.19, "special": 0.10, "empty": 0.02}
    PRIOR_N = 3.0
    FADE = 0.93          # each new jump counts this much less the older it is
    # {answer: {kind: ((take-off gap below, worth), ...)}}, 12-11 09:30: 774 replays of 293 recorded online jumps (12
    # characters, 6 lists) with the aura started on the frame after his take-off: how often each answer hit first
    # against each kind from each gap, at what the opener earned online (the aura 20% of a bar, the d2 13, breakers and
    # knockouts in), less 17 for a punch jump-in that hits the bot, 8 for a kick, 3 for an aura that meets nothing.
    # The aura: punches 80-100% at every gap up to 400; kicks 5 of 27 from 180-240 (the d2 half), 56% from 240, 71%
    # from 270, 95% from 300. Air specials were not replayed (the second pad cannot throw them): guesses.
    PAY = {
        "aura": {
            "punch": ((150, 15.5), (210, 14.0), (240, 15.5), (300, 12.5), (360, 20.0), (400, 12.0), (999, 0.0)),
            "kick": ((180, 8.0), (210, -8.0), (240, -2.5), (270, 7.5), (300, 12.0), (330, 18.5), (360, 10.0),
                     (400, 1.0), (999, -1.0)),
            "special": ((999, -12.0),),
            "empty": ((300, 18.0), (360, 10.0), (999, -3.0)),
        },
        "d2": {
            "punch": ((120, 13.0), (150, 4.5), (180, 5.5), (210, 10.5), (240, 8.0), (270, 2.0), (330, 1.2), (999, 0.0)),
            "kick": ((180, 10.0), (210, 4.0), (240, 2.5), (300, -2.2), (330, -0.3), (999, 0.0)),
            "special": ((999, -3.0),),
            "empty": ((240, 12.0), (300, 4.0), (999, 0.0)),
        },
        "guard": {k: ((999, 0.0),) for k in KINDS},
    }

    def __init__(self) -> None:
        self.who: str | None = None
        self.n = dict.fromkeys(KINDS, 0.0)
        self.seen = 0                      # jumps counted against this opponent
        self.picks = dict.fromkeys(ANSWERS, 0)

    def opponent(self, name: str | None) -> None:
        """A new opponent (fighter or skin) starts from everybody's shares."""
        if name != self.who:
            self.who = name
            self.n = dict.fromkeys(KINDS, 0.0)
            self.seen = 0

    def add(self, kind: str, gap: float = 0.0, frame: int | None = None) -> None:
        for k in KINDS:
            self.n[k] *= self.FADE
        self.n[kind] += 1.0
        self.seen += 1

    def shares(self) -> dict[str, float]:
        tot = sum(self.n.values()) + self.PRIOR_N
        return {k: (self.n[k] + self.PRIOR_N * self.PRIOR[k]) / tot for k in KINDS}

    def worth(self, answer: str, gap: float) -> float:
        s = self.shares()
        return sum(s[k] * _at(self.PAY[answer][k], gap) for k in KINDS)

    def pick(self, gap: float, answers=ANSWERS) -> str:
        best = max(answers, key=lambda a: self.worth(a, gap))
        self.picks[best] += 1
        return best

"""12-11: the match-end count fed every frame (train.py now also feeds the recorder's frames) against the old
per-decision feed. A bot that lies KO'd makes no decision until the next round, so fed per decision the detector never
saw its own KOs: a 0-2 never ended the turn (1211_020629 played two matches in one run). Synthetic fights only;
the real-run replay is tools/analysis/match_end_check.py [--per-frame].

    python tools/test_match_end_frames.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx.match_end import MatchEnd  # noqa: E402

FAILS = []


def check(name: str, ok: bool) -> None:
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def fight(rounds: list[str], intro: int = 90, length: int = 1500, ko_hold: int = 240, gap: int = 200):
    """Frames of a match: (frame, mine, theirs, bot_free). 'W' = he goes to 0, 'L' = the bot does. The bot is not
    free (makes no decision) from its own KO until the next round starts."""
    out, f = [], 1000
    for r in rounds:
        for i in range(intro):
            out.append((f, 1.0, 1.0, False)); f += 1
        for i in range(length):
            x = 1.0 - 0.9 * i / length
            out.append((f, x if r == "L" else 1.0 - 0.4 * i / length, x if r == "W" else 1.0 - 0.4 * i / length, True))
            f += 1
        for i in range(ko_hold):
            mine, theirs = (0.0, 0.6) if r == "L" else (0.6, 0.0)
            out.append((f, mine, theirs, r == "W"))
            f += 1
        for i in range(gap):
            out.append((f, 1.0, 1.0, False)); f += 1
    return out


def per_decision(frames, every: int = 20):
    """Old feed: the state at the end of each decision; while the bot is not free a decision lasts until it is."""
    det, i = MatchEnd(), 0
    while i < len(frames):
        j = i
        if frames[i][3]:
            j = min(len(frames) - 1, i + every)
        else:
            while j < len(frames) - 1 and not frames[j][3]:
                j += 1
        f, mine, theirs, _ = frames[j]
        if det.step(f, mine, theirs):
            return det
        i = j + 1
    return det


def per_frame(frames):
    det = MatchEnd()
    for f, mine, theirs, _ in frames:
        if det.step(f, mine, theirs):
            break
    return det


for score in (["L", "L"], ["W", "L", "L"], ["L", "W", "L"]):
    fr = fight(score)
    old, new = per_decision(fr), per_frame(fr)
    tag = "".join(score)
    check(f"{tag}: per frame ends the match as lost (got done={new.done} '{new.why}')",
          new.done and new.why.startswith("lost") and new.losses == 2)
    check(f"{tag}: the old per-decision feed misses the bot's KOs (losses {old.losses}, done {old.done})",
          old.losses == 0)

for score in (["W", "W"], ["L", "W", "W"], ["W", "L", "W"]):
    fr = fight(score)
    new = per_frame(fr)
    tag = "".join(score)
    check(f"{tag}: per frame ends the match as won (got '{new.why}')", new.done and new.why.startswith("won"))
    check(f"{tag}: per frame counts the lost round too (losses {new.losses})", new.losses == score.count("L"))

# never early: a match still running (one round each) is not over, fed every frame
fr = fight(["W", "L"])
check("1-1 so far: not over", not per_frame(fr).done)
# rollback flicker: one life at 0 for under KO_FRAMES frames is no KO
fr = [(f, 1.0, 1.0, True) for f in range(1000, 1200)] + [(f, 0.0, 0.5, True) for f in range(1200, 1210)] \
    + [(f, 0.4, 0.5, True) for f in range(1210, 1400)]
check("a 10-frame flicker to 0 is no KO", per_frame(fr).losses == 0 and per_frame(fr).wins == 0)
# the same frame fed twice (per frame and per decision both feed it) counts once
det = MatchEnd()
for f, mine, theirs, _ in fight(["L", "L"]):
    det.step(f, mine, theirs)
    det.step(f, mine, theirs)
check("feeding each frame twice still ends 0-2 once", det.done and det.losses == 2)

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)

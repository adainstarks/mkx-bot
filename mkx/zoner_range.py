"""Per-opponent range limits for long strings (12-06).

Against a zoner, a string started from too far whiffs its first hits while it
walks in, and the throw comes out first. Vs Very Hard Kitana (12-06, 16:00 to
21:15, 41,143 decisions in 134 runs): b+3,2,f+2 started 300 or more away was
hit first by her fan in 39% of the picks and lost 6.1% life a pick; b+1,2,1
from 250, 43% and 9.1%; b+3,2 from 275, 30% and 4.9%; b+1,2 from 250 to 270
(the reach rule's end), 20% and 4.2%, where inside 250 it hits 75% and breaks
even. data/moves/zoner_range.json holds, per opponent, the farthest gap from
which each move may START; PolicyBot.zoner_range_mask rules a move out from
that gap on.

"slots" in the file: the copies on which train.py --zoner-range auto (the
default) turns it on. train.py reads it at every block start, so an A/B on one
copy is switched by editing the file, without restarting the copy. Never on
online or in a takeover unless --zoner-range on.
"""
import json
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "data" / "moves" / "zoner_range.json"


def _load() -> dict:
    try:
        return json.loads(FILE.read_text())
    except (OSError, ValueError):
        return {}


def slot_on(slot: int) -> bool:
    """train.py --zoner-range auto: on for the copies the file lists."""
    return slot >= 0 and slot in {int(s) for s in _load().get("slots", [])}


# Online reach caps (12-07): in the online
# fights 12-04 evening .. 12-07 (free spots: he was not attacking, blocking or in a
# hit; outcome = dealt - taken over the next 120 frames), these pokes started from
# past the cap mostly whiffed while people stepped back during the input delay:
# d1 from 160-180 lost 2.5% a pick (21 picks, contact 13-33%; at 150-160 it broke
# even with the other picks), b3 from 150-200 about 3% (26 picks, contact 0-25%),
# R_b3 (its first hit is b3) from 150 on 3.2% (29), plain 1,2 from 150-160 2.0%
# (27 picks, never touched anything); the other picks made from the same gaps
# netted -1.0 to +0.9. The strings that walk in (R_123 +2.1%, 1,2,3~tele +2.9%
# from past 140), d2 and 3 were fine and are not capped. b+1,2,1 from 260 on
# (it walks in, but not that far): 33 picks, contact 0-15%, -2.6% a pick against
# +1.0 for the other picks there (from 230-260 it broke even or won). Used like the zoner
# limits (a move may start only from closer than its cap), online and in a
# takeover only (train.py --no-online-caps leaves them off); the bot's zoner_range
# counter counts these too.
ONLINE_CAPS = {"d1": 160.0, "b3": 150.0, "R_b3": 150.0, "1,2": 150.0, "b+1,2,1": 260.0}


def with_online_caps(limits: dict[str, float]) -> dict[str, float]:
    """limits plus ONLINE_CAPS (the smaller one where both have a move)."""
    out = dict(limits)
    for k, g in ONLINE_CAPS.items():
        out[k] = min(out.get(k, float("inf")), g)
    return out


def limits_for(character_id: str) -> dict[str, float]:
    """Move name -> the farthest gap from which it may start, against this
    fighter ({} when none are set)."""
    lim = _load().get("limits", {}).get(character_id or "", {}) or {}
    return {k: float(v) for k, v in lim.items()}

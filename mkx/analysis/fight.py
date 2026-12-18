"""The fight arithmetic every analysis shares: columns, damage, rounds, true combos, who had the pad.

The definitions are the ones the separate scripts used before (tools/analysis/online_fights.py,
lost_rounds.py, and the virtual-rounds counter of 12-11), now in one place so every tool counts alike.

Raw rows (mkx/runner.py raw_row), one per game frame:
  0 frame; per fighter p (0 = player 1, 1 = player 2) life 1+8p, meter 2+8p, stamina 3+8p, y 4+8p,
  z 5+8p, action 6+8p, flags 7+8p, phase 8+8p; pad dir 17, pad btn 18; move_hash 19+2p and
  block_req 20+2p (12-04 on, 23+ columns); can_block 23+p (12-06 on, 25+); clone_y 25+p (12-10 on, 27+);
  pad_word 27+p (12-12 on, 29: what each player is pressing, the word of its input record, mkx/inputs.py
  decodes it; -1 = not read).

Copies play Practice, where life refills, so their rounds are *virtual*: a round ends once either side
has taken a full bar since it began; the side that took the bar lost it (both past it: the one further
past lost). Damage there is the raw life's drop per frame, capped at half a bar.

Online the game has *real* rounds (life refills to full at each new one). Damage uses steadied life,
the most it reaches over the next 10 frames, so a dip that comes back (rollback flicker) is not damage;
a drop over half a bar is a refill read backwards and is dropped.

Drops (drop_classes; 12-11 evening, after the table check in data/agents/1211_2034_table_qa): a drop is block
chip when the victim is in blockstun (action kind 0x4A/0x4B) on its row or the next; otherwise a hit when he is in
a hit reaction (0x46, or 0x42: X-ray, breaker) on its row or the next two (61,590 of 61,619 hits show it on the
row itself); otherwise damage with no reaction (armour, damage over time; 346 drops, 25 bars, on 4 hours of
level-19 copies), which counts as damage (damage_mask) but not as a hit (hit_mask). The rule used before
(blockstun from the row before to 3 rows after, or a guard stance on the row or the one before) called 157 hits
in 12 runs chip: overheads, lows and throws that beat a guard, and the first hit of a combo off a blocked string.

True combos (needs can_block, 12-06 on) follow Env._combo_count, the rule the bot's combo reward uses: a hit that
lands right after a frame where the victim could block (flag on, or not read while he is out of a reaction)
starts a new combo, and a frame where he is out of his hit reaction with nothing landing ends one. A could-block
window inside the reaction does not end it (the corner slam's 12 frames). The strict split used before (any
could-block frame ends it) cut the 12-07 round 3 ender, one 40.0% combo by the game's own counter, into 30.2 +
9.8; the 15-frame rule of the 12-10 lab script (scratchpad closeout/twins_envrule.py) joins separate exchanges
(a hit, he walks for 3 frames, attacks for 100+, gets hit again) into 44-51% 'combos'.

Fighter states (state_names) are lost_rounds.py's cat(): blocking, airborne, attack startup / active /
recovery, getting up, neutral/walking, dash/run, throwing, already in hitstun, other.
"""
from __future__ import annotations

import numpy as np

COL = dict(life=1, meter=2, stamina=3, y=4, z=5, action=6, flags=7, phase=8)
GUARD_ACTIONS = (0x0800, 0x0A00, 0x0A01, 0x0901, 0x0B00)   # block start, standing block, crouch block
BLOCKSTUN_KINDS = (0x4A, 0x4B)
NEUTRAL_ACTIONS = (0x0000, 0x0100, 0x0101, 0x2000, 0x2001, 0x2013)
FPS = 60.0
WALL = 1300.0           # the walls are at |y| 1300 on every stage seen (lost_rounds.py)
CORNER = 220.0          # back to the wall this close or closer = cornered (lost_rounds.py)
DIST_BANDS = (150.0, 300.0, 450.0)   # close / mid / far / full; 12-11 decisions: 36% / 39% / 20% / 5%
DIST_NAMES = ("close", "mid", "far", "full")


def col(name: str, p: int) -> int:
    """raw column of fighter p's value (name in COL)"""
    return COL[name] + 8 * p


def move_hash_col(p: int) -> int:
    return 19 + 2 * p


def block_req_col(p: int) -> int:
    return 20 + 2 * p


def can_block_col(p: int) -> int:
    return 23 + p


def steady(life: np.ndarray) -> np.ndarray:
    """the most life reaches over this frame and the next 9"""
    n = len(life)
    if n == 0:
        return np.asarray(life, float)
    w = np.lib.stride_tricks.sliding_window_view(np.concatenate([life, np.repeat(life[-1], 9)]), 10)
    return w.max(axis=1)[:n]


def raw_drops(life: np.ndarray) -> np.ndarray:
    """per row t: life[t-1] - life[t], at least 0, at most half a bar (row 0: 0). Copies."""
    d = np.zeros(len(life))
    if len(life) > 1:
        d[1:] = np.clip(life[:-1] - life[1:], 0.0, 0.5)
    return d


def steady_drops(life: np.ndarray) -> np.ndarray:
    """per row t: the steadied life's drop into t; drops over half a bar dropped (row 0: 0). Online."""
    d = np.zeros(len(life))
    if len(life) > 1:
        st = steady(life)
        x = np.clip(st[:-1] - st[1:], 0.0, None)
        x[x > 0.5] = 0.0
        d[1:] = x
    return d


REACTION_KINDS = (0x46, 0x42)       # hit reaction (lying and grabbed included); X-ray and breaker
DROP_NONE, DROP_HIT, DROP_CHIP, DROP_NOREACT = 0, 1, 2, 3


def _ahead(m: np.ndarray, j: int) -> np.ndarray:
    """m shifted so that row i reads row i+j (False past the end)"""
    return np.concatenate([m[j:], np.zeros(min(j, len(m)), bool)])


def drop_classes(drops: np.ndarray, action: np.ndarray, thr: float = 1e-4) -> np.ndarray:
    """per row: 0 no drop, 1 a hit, 2 block chip, 3 damage with no reaction (see the top of this file)"""
    k = (np.asarray(action).astype(np.int64) >> 8) & 0xFF
    bs = np.isin(k, BLOCKSTUN_KINDS)
    rx = np.isin(k, REACTION_KINDS)
    chip = bs | _ahead(bs, 1)
    react = rx | _ahead(rx, 1) | _ahead(rx, 2)
    land = np.asarray(drops) > thr
    c = np.zeros(len(k), np.int8)
    c[land & chip] = DROP_CHIP
    c[land & ~chip & react] = DROP_HIT
    c[land & ~chip & ~react] = DROP_NOREACT
    return c


def chip_mask(drops: np.ndarray, action: np.ndarray, thr: float = 1e-4) -> np.ndarray:
    """per row: a drop on this fighter that is block chip"""
    return drop_classes(drops, action, thr) == DROP_CHIP


def hit_mask(drops: np.ndarray, action: np.ndarray, thr: float = 1e-4) -> np.ndarray:
    """per row: a drop on this fighter that is a hit (he went into a hit reaction)"""
    return drop_classes(drops, action, thr) == DROP_HIT


def damage_mask(drops: np.ndarray, action: np.ndarray, thr: float = 1e-4) -> np.ndarray:
    """per row: a drop that is not block chip: hits, plus damage with no reaction (armour, damage over time)"""
    c = drop_classes(drops, action, thr)
    return (c == DROP_HIT) | (c == DROP_NOREACT)


_STATES: dict = {}


def state_name(a: int, fl: int, ph: int) -> str:
    """lost_rounds.py cat(): a fighter's state from its action word, flags and attack phase"""
    a &= 0xFFFF
    k = a >> 8
    if a in GUARD_ACTIONS or k in BLOCKSTUN_KINDS:
        return "blocking"
    if fl & 8 or a in (0x2004, 0x2005, 0x2006, 0x2007, 0x2009, 0x200E):
        return "airborne"
    if k in (0x52, 0x53):
        return ("attack startup", "attack active", "attack recovery")[ph - 1] if ph in (1, 2, 3) else "attack (no phase)"
    if a in (0x6202, 0x2003):
        return "getting up"
    if a in NEUTRAL_ACTIONS:
        return "neutral/walking"
    if a in (0x2010, 0x2011, 0x2014):
        return "dash/run"
    if a == 0x1201:
        return "throwing"
    if k == 0x46:
        return "already in hitstun"
    return "other"


def state_names(action: np.ndarray, flags: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """state_name for many rows at once"""
    a = np.asarray(action).astype(np.int64) & 0xFFFF
    f = (np.asarray(flags).astype(np.int64) & 8)
    p = np.asarray(phase).astype(np.int64)
    key = (a << 8) | (f << 4) | (p & 0xF)
    u, inv = np.unique(key, return_inverse=True)
    names = np.array([_STATES.setdefault(int(x), state_name(int(x) >> 8, int((x >> 4) & 0xF), int(x & 0xF))) for x in u],
                     dtype=object)
    return names[inv]


def back_gap(y: np.ndarray, oy: np.ndarray) -> np.ndarray:
    """how far a fighter's back is from his wall (lost_rounds.py back_gap)"""
    y, oy = np.asarray(y, float), np.asarray(oy, float)
    return np.where(y <= oy, y + WALL, WALL - y)


def dist_band(d: np.ndarray) -> np.ndarray:
    """'close' / 'mid' / 'far' / 'full' for distances between the fighters"""
    return np.array(DIST_NAMES, dtype=object)[np.searchsorted(DIST_BANDS, np.asarray(d, float), side="right")]


def window_sum(cs: np.ndarray, start: np.ndarray, length: int | np.ndarray) -> np.ndarray:
    """sums of x[start : start+length] from cs = concatenate([[0], cumsum(x)])"""
    n = len(cs) - 1
    a = np.clip(start, 0, n)
    return cs[np.clip(a + length, 0, n)] - cs[a]


def first_after(idx: np.ndarray, start: np.ndarray, within: int) -> np.ndarray:
    """frames from each start to the first of the sorted rows idx at or after it, within `within`; -1 if none"""
    if len(idx) == 0:
        return np.full(len(start), -1, np.int32)
    j = np.searchsorted(idx, start, side="left")
    ok = j < len(idx)
    gap = np.full(len(start), -1, np.int64)
    gap[ok] = idx[j[ok]] - start[ok]
    gap[(gap >= within) | (gap < 0)] = -1
    return gap.astype(np.int32)


def virtual_rounds(dealt: np.ndarray, taken: np.ndarray) -> list[tuple[int, int, bool, float, float]]:
    """(first row, last row, won, dealt, taken) per virtual round; an unfinished last round is left out.
    A bar is full when the summed drops reach 1.0 exactly, with no tolerance (as the 12-11 counter these numbers
    were checked against)."""
    A, C = np.cumsum(dealt), np.cumsum(taken)
    out, a0, c0, i0, n = [], 0.0, 0.0, 0, len(dealt)
    while i0 < n:
        i = min(int(np.searchsorted(A, a0 + 1.0, "left")), int(np.searchsorted(C, c0 + 1.0, "left")))
        if i >= n:
            break
        a, c = float(A[i] - a0), float(C[i] - c0)
        won = (a >= 1.0 and c < 1.0) or (a >= 1.0 and c >= 1.0 and a > c)
        out.append((i0, i, bool(won), a, c))
        a0, c0, i0 = A[i], C[i], i + 1
    return out


def real_rounds(me: np.ndarray, op: np.ndarray, fr: np.ndarray, ko: float = 0.0) -> list[tuple[int, int, int, str]]:
    """Online: (start row, stop row, place in its match, 'W'/'L'/'?') per real round, from the raw life of
    the bot (me) and the opponent (op). stop = the KO row (or the round's end). A new match starts after
    a reload (the fight tick drops by more than 600 between two rounds' starts) or once a side has two.
    ko = the life at or below which a side counts as knocked out: 0 online; people's 12-02 recordings never
    show 0 (their rounds end with the loser at 0.03-3% of a bar), so they are read with ko=0.01."""
    jump = np.flatnonzero((np.diff(me) > 0.3) | (np.diff(op) > 0.3)) + 1
    out, place, w, l, prev = [], 0, 0, 0, None
    for s, e in zip([0, *jump.tolist()], [*(jump - 1).tolist(), len(me) - 1]):
        if e - s < 120 or me[s] < 0.95 or op[s] < 0.95:
            continue
        dead = (me[s:e + 1] <= ko) | (op[s:e + 1] <= ko)
        stop = e
        for i in np.flatnonzero(dead):
            if dead[i:i + 30].all():
                stop = s + int(i)
                break
        new_load = prev is not None and bool(np.any(np.diff(fr[prev:s + 1]) < -600))
        if new_load or w >= 2 or l >= 2:
            place, w, l = 0, 0, 0
        place += 1
        res = "W" if op[stop] <= ko < me[stop] else ("L" if me[stop] <= ko < op[stop] else "?")
        w += res == "W"
        l += res == "L"
        out.append((s, stop, place, res))
        prev = s
    return out


def pad_mask(n_rows: int, actions: np.ndarray, frames_per_decision: np.ndarray, human_id: int) -> np.ndarray:
    """True on rows the bot had the pad (its decision was not 'human_control'); online_fights.py's rule:
    decision k covers the next frames_per_decision[k] rows."""
    nfr = np.maximum(np.asarray(frames_per_decision, int), 0)
    if len(actions) == 0:
        return np.zeros(n_rows, bool)
    dec = np.repeat(np.arange(len(nfr)), nfr)[:n_rows]
    if len(dec) < n_rows:
        dec = np.concatenate([dec, np.full(n_rows - len(dec), max(len(nfr) - 1, 0))])
    return np.asarray(actions)[dec] != human_id


def true_combos(drops: np.ndarray, action: np.ndarray, can_block: np.ndarray,
                thr: float = 1e-4) -> list[tuple[int, int, int, float]]:
    """Hit sequences on one fighter: (first row, last row, hits, damage), by Env._combo_count's rule (the top of
    this file). drops = his life's drop per row (raw_drops or steady_drops), action = his action word, can_block =
    his can-block flag (1 could, 0 could not, -1 not read). Damage is every drop from the first hit to the last
    (damage with no reaction inside the combo included); a chip drop ends a combo, so none sits inside one."""
    a = np.asarray(action).astype(np.int64)
    d = np.asarray(drops)
    hits = np.flatnonzero(drop_classes(d, a, thr) == DROP_HIT)
    if len(hits) == 0:
        return []
    in_hit = np.isin((a >> 8) & 0xFF, REACTION_KINDS)
    cb = np.asarray(can_block).astype(np.int64)
    could = (cb == 1) | ((cb != 0) & (cb != 1) & ~in_hit)      # flag not read: the env's fallback
    could_prev = np.concatenate([[True], could[:-1]])
    land = d > thr
    brk = np.cumsum((~land & ~in_hit) | (land & could_prev))   # rows that end a combo or start a new one
    joined = (brk[hits[1:]] - brk[hits[:-1]]) == 0             # none in (this hit, the next one]
    starts = np.flatnonzero(np.concatenate([[True], ~joined]))
    ends = np.concatenate([starts[1:] - 1, [len(hits) - 1]])
    cs = np.concatenate([[0.0], np.cumsum(d)])
    return [(int(hits[s]), int(hits[e]), int(e - s + 1), float(cs[hits[e] + 1] - cs[hits[s]]))
            for s, e in zip(starts, ends)]


def combo_summary(seqs: list[tuple[int, int, int, float]]) -> dict:
    """hits, true combos of 2+ hits, their damage, the biggest one"""
    big = [s for s in seqs if s[2] >= 2]
    return {"hits": int(sum(s[2] for s in seqs)), "combos": len(big),
            "combo_dmg": float(sum(s[3] for s in big)), "max_combo": float(max((s[3] for s in big), default=0.0))}

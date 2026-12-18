"""Per-event tables, built in the index pass (index.py VERSION 2 on). numpy only, so the Sonnet agents'
sandbox (numpy, no pandas) reads them too.

One file per table per day: data/index/tables/<table>_<MMDD>.npz
  decisions  one row per decision of the bot: what it picked, the state it picked in, what followed
  combos     one row per hit sequence (the true-combo split; runs from 12-06 on), both ways: side 'bot' = the
             bot's hits on the opponent, side 'opp' = the opponent's hits on the bot
  moves      one row per move a fighter started (an attack or a throw attempt), both ways: side 'opp' = the
             opponent's moves (his habits and what came of them), side 'bot' = the bot's own

    from mkx.analysis import tables
    d = tables.load("moves", days=["1211"], runs=[...])   # dict of numpy arrays, strings as object arrays
    df = tables.frame("decisions", days=["1211"])          # a pandas DataFrame (needs pandas)

Columns in every table: run (folder name), r (the event's first raw row), t (seconds into the run), pad (online:
the bot had the pad on that row; elsewhere True), rnd (the round's i in rounds.parquet, -1 outside a round).
Damage is in bars. 'Damage' is every drop that is not block chip (hits, plus armour and damage over time); a 'hit'
is a drop the victim reacted to (fight.drop_classes). Both changed 12-11 evening (VERSION 3) after the table check.

decisions: i (decision index), nfr (frames it lasted), pick, idle (the pick only moves or guards: wait, walk,
  crouch, block, guard, jump, dash, run, or the pad was the human's), reflex / reflex_move (the kind and macro of
  the first press that was not the pick's inside the decision's frames: antiair, punish, punish_exact, whiff,
  interrupt, dodge...; '' none: then what happened in the decision is the pick's doing), me_state / op_state
  (fight.state_names), dist (|y_me - y_op|), band (close < 150 <= mid < 300 <= far < 450 <= full), me_back /
  op_back (how far each fighter's back is from its wall; 220 or less = cornered), me_life / op_life, me_meter /
  op_meter, op_move (the opponent's move if he is attacking then, else ''), op_phase (1 start-up, 2 active, 3
  recovery), op_blk (that move's block height), can_block (the bot's flag then; -9 not recorded),
  then over the decision's own frames (*_own) and over the 60 frames (1 s) from its start (*_60, which run on
  into the next decisions: what followed, not what the pick did): dealt / taken (damage), chip_d / chip_t (block
  chip dealt / taken); t_hit / t_taken (frames from the start to the first hit dealt / taken within the 60, -1
  none); op_guard60 (the opponent was guarding or in blockstun on some row of the 60).
combos (the true-combo split, fight.true_combos; runs from 12-06 on): side ('bot' = the bot's hits on the
  opponent, 'opp' = the opponent's on the bot), last (the last hit's row), hits, dmg, opener / opener_kind (side
  'bot': the macro of the last press at or before the first hit, at most 120 rows back, and its kind: 'pick' or
  the reflex that pressed it; runs with no press log: the last pick that was not idle, at most 6 decisions back;
  side 'opp': the opponent's move at the first hit, kind ''), move (the attacker's move at the first hit),
  victim_state (the victim's state on the row before), dist, cornered (the victim's back 220 or less from the
  wall).
moves (one row per move a fighter started, by move hash, plus throw attempts; both sides): side, move, follow
  (an outcome animation of the move before it, such as SpearHit, SpearBlock, HellFireHit, TakedownHit,
  pFuncSupermoveHit: not an attack of its own; drop these when counting attacks), ph0 (the attack phase on its
  first row; 1 for nearly every move, string parts included), blk (block height), dist, band, def_state (the
  defender's state then), att_back / def_back, dur (rows to the attacker's next move start that is not a
  follow-up, at most 90: the window for the outcome), own_len (rows until the attacker is out of attacks and
  throws: the move with any string parts and outcome animations after it), hit (the defender took damage within
  dur), dmg, blocked (no damage, and the defender took chip or was in blockstun within dur; this can carry over
  from an earlier blocked part of a string), stuffed (the defender hit the attacker in the move's start-up),
  whiff (none of the three: it touched nothing and was not hit out of its start-up), back_t / back_ph / back_dmg
  (the defender's hits back on the attacker from the start until 45 rows after own_len or the attacker's next
  move, whichever comes first: rows to the first one, -1 none; the attacker's phase on the row before it: 1
  start-up, 2 active, 3 recovery, 0 attacking with no phase, 4 the move was over; the damage), punish (back_dmg
  when the first hit back came in recovery or after the move: the move was punished), after45 (the defender's
  damage on the attacker in the 45 rows after dur: the 'punish' of VERSION 2, which mostly caught the
  attacker's next move), prev (the attacker's previous move if it started at most 30 frames before, else '').
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from . import fight
from .paths import INDEX

TABLES = INDEX / "tables"
NAMES = ("decisions", "combos", "moves")
OPENER_BACK = 6          # decisions looked back for a combo's opener (tools/analysis/lost_rounds.py)
MOVE_MAX = 90            # frames a move's outcome is looked for, unless the next move starts sooner
PUNISH_WIN = 45          # frames after a move in which the defender's hits count as its punish
PREV_GAP = 30            # frames between two moves for the first to count as the second's 'prev'
OPENER_PRESS_BACK = 120  # rows looked back from a combo's first hit for the press that started it
FOLLOW = re.compile(r"(Hit|Block|Cancel)(EX)?$")   # outcome animations: SpearHit, SpearEXBlock, TakedownHitEX ...
IDLE = {"wait", "walk_f", "walk_b", "crouch", "block", "block_low", "guard", "jump", "jump_f", "jump_b",
        "dash_f", "dash_b", "run", "human_control"}
ATTACK_KINDS = (0x52, 0x53)

_names: dict = {}


def move_name(char: str, h: int) -> str:
    """the move's function name from mkx/movedata.py, or the hash in hex"""
    if not h:
        return ""
    k = (char, int(h))
    if k not in _names:
        name = ""
        try:
            from mkx import movedata
            e = movedata.by_hash(char, int(h))
            name = (e or {}).get("func") or ""
        except Exception:                       # noqa: BLE001
            pass
        _names[k] = name or f"{int(h) & 0xFFFFFFFF:#010x}"
    return _names[k]


_blk: dict = {}


def block_names(v: np.ndarray) -> np.ndarray:
    u, inv = np.unique(np.asarray(v, np.int64), return_inverse=True)
    out = []
    for x in u:
        x = int(x)
        if x not in _blk:
            try:
                from mkx.state import block_name
                _blk[x] = block_name(x) or ""
            except Exception:                   # noqa: BLE001
                _blk[x] = str(x)
        out.append(_blk[x])
    return np.array(out, dtype=object)[inv] if len(u) else np.zeros(0, object)


def move_names(char: str, H: np.ndarray) -> np.ndarray:
    u, inv = np.unique(np.asarray(H, np.int64), return_inverse=True)
    return np.array([move_name(char, x) for x in u], dtype=object)[inv] if len(u) else np.zeros(0, object)


def _cs(x: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])


def _round_of(rows: np.ndarray, rounds: list[dict]) -> np.ndarray:
    if not rounds:
        return np.full(len(rows), -1, np.int16)
    first = np.array([r["first"] for r in rounds])
    last = np.array([r["last"] for r in rounds])
    j = np.searchsorted(first, rows, side="right") - 1
    ok = (j >= 0) & (rows <= last[np.maximum(j, 0)])
    return np.where(ok, j, -1).astype(np.int16)


def press_rows(presses: list | None, frame_col: np.ndarray, pad: tuple | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """the press log (chunk 'presses': [frame, kind, macro, step, move, type, dir, btn] per press) as rows of R:
    (rows, kind, macro), in log order. A press goes to the first row whose game frame (raw column 0) is at or
    after its frame. The game's counter starts over inside some runs (a rematch: 23 of 398 runs on 12-11), so
    the same frame can be on several rows: then the row is the first one at or after the previous press's row
    where the pad (pad = (dir column, btn column)) shows the press's stick and button within 2 rows, else the
    first one at or after the previous press's row. Presses that fit nowhere are left out."""
    if not presses:
        return np.zeros(0, np.int64), np.zeros(0, object), np.zeros(0, object)
    fr = np.array([int(p[0]) for p in presses], np.int64)
    fc = np.asarray(frame_col).astype(np.int64)
    n = len(fc)
    cuts = np.flatnonzero(np.diff(fc) < 0) + 1
    if not len(cuts):
        rows = np.searchsorted(fc, fr, side="left")
    else:
        lo = np.concatenate([[0], cuts])
        hi = np.concatenate([cuts, [n]])
        smin, smax = fc[lo], np.maximum.reduceat(fc, lo)
        rows = np.full(len(fr), n, np.int64)
        prev = 0
        for i, (f, p) in enumerate(zip(fr.tolist(), presses)):
            cands = []
            for k in range(len(lo)):
                if hi[k] <= prev or not smin[k] <= f <= smax[k]:
                    continue
                j = int(lo[k] + np.searchsorted(fc[lo[k]:hi[k]], f, side="left"))
                if j >= prev:
                    cands.append(j)
            if not cands:
                continue
            got = cands[0]
            if pad is not None and len(cands) > 1 and len(p) >= 8:
                for j in cands:
                    if any(int(pad[0][x]) == p[6] and int(pad[1][x]) == p[7] for x in range(j, min(j + 3, n))):
                        got = j
                        break
            rows[i] = got
            prev = got
    kind = np.array([str(p[1]) for p in presses], dtype=object)
    macro = np.array([str(p[2]) for p in presses], dtype=object)
    keep = rows < n
    o = np.argsort(rows[keep], kind="stable")
    return rows[keep][o], kind[keep][o], macro[keep][o]


def _next_in(sorted_rows: np.ndarray, start: np.ndarray, n: int, side: str = "right") -> np.ndarray:
    """for each start, the first of sorted_rows after it (side 'right') or at or after it ('left'); n if none"""
    if len(sorted_rows) == 0:
        return np.full(len(start), n, np.int64)
    j = np.searchsorted(sorted_rows, start, side=side)
    return np.where(j < len(sorted_rows), sorted_rows[np.minimum(j, len(sorted_rows) - 1)], n)


def build(name: str, R: np.ndarray, act: np.ndarray, nfr: np.ndarray, macros: list, b: int, mask: np.ndarray,
          dd: np.ndarray, tt: np.ndarray, rounds: list[dict], me_char: str, opp_char: str,
          presses: list | None = None) -> dict:
    """the three tables for one run. dd / tt = the opponent's / the bot's life drop per row (raw on copies,
    steadied online), mask = rows the bot had the pad, rounds = the run's rounds as in rounds.parquet, presses =
    the run's press log (None: not recorded)"""
    n = len(R)
    out: dict = {}
    if n < 2:
        return out
    o = 1 - b
    has_hash = R.shape[1] >= 23
    has_cb = R.shape[1] >= 25
    y = {b: R[:, fight.col("y", b)], o: R[:, fight.col("y", o)]}
    A = {p: R[:, fight.col("action", p)].astype(np.int64) for p in (b, o)}
    PH = {p: R[:, fight.col("phase", p)].astype(np.int64) for p in (b, o)}
    ST = {p: fight.state_names(A[p], R[:, fight.col("flags", p)], PH[p]) for p in (b, o)}
    back = {b: fight.back_gap(y[b], y[o]), o: fight.back_gap(y[o], y[b])}
    dist = np.abs(y[b] - y[o])
    drop = {o: dd, b: tt}                                          # life lost by fighter p
    cls = {p: fight.drop_classes(drop[p], A[p]) for p in (b, o)}
    hit = {p: cls[p] == fight.DROP_HIT for p in (b, o)}
    chip = {p: cls[p] == fight.DROP_CHIP for p in (b, o)}
    dmgv = {p: np.where(hit[p] | (cls[p] == fight.DROP_NOREACT), drop[p], 0.0) for p in (b, o)}
    chipv = {p: np.where(chip[p], drop[p], 0.0) for p in (b, o)}
    csd = {p: _cs(dmgv[p]) for p in (b, o)}                         # damage (not chip) taken by p
    csc = {p: _cs(chipv[p]) for p in (b, o)}
    kind = {p: (A[p] >> 8) & 0xFF for p in (b, o)}
    guard = {p: np.isin(A[p] & 0xFFFF, fight.GUARD_ACTIONS) | np.isin(kind[p], fight.BLOCKSTUN_KINDS) for p in (b, o)}
    csg = {p: _cs(guard[p]) for p in (b, o)}
    bstun = {p: _cs(np.isin(kind[p], fight.BLOCKSTUN_KINDS)) for p in (b, o)}
    hit_rows = {p: np.flatnonzero(hit[p]) for p in (b, o)}
    H = {p: (R[:, fight.move_hash_col(p)].astype(np.int64) if has_hash else np.zeros(n, np.int64)) for p in (b, o)}
    char = {b: me_char or "", o: opp_char or ""}
    pr, pk, pm = press_rows(presses, R[:, 0], (R[:, 17], R[:, 18]))

    # ---- decisions
    nf = np.maximum(np.asarray(nfr, np.int64), 0)
    ds_all = np.concatenate([[0], np.cumsum(nf)[:-1]]) if len(nf) else np.zeros(0, np.int64)
    keep = ds_all < n
    r0 = ds_all[keep]
    L = nf[keep]
    a = np.asarray(act, np.int64)[keep]
    voc = np.array(list(macros) + ["?"], dtype=object)
    pick = voc[np.where((a >= 0) & (a < len(macros)), a, len(macros))]
    idle = np.isin(pick, list(IDLE))
    if len(r0):
        hb = H[o][r0]
        opm = np.where(np.isin(kind[o][r0], ATTACK_KINDS), move_names(char[o], hb), "")
        reflex = np.full(len(r0), "", dtype=object)
        reflex_move = np.full(len(r0), "", dtype=object)
        other = pk != "pick"
        rr = pr[other]
        if len(rr):
            j = np.searchsorted(rr, r0, side="left")
            jj = np.minimum(j, len(rr) - 1)
            got = (j < len(rr)) & (rr[jj] < r0 + L)
            reflex[got] = pk[other][jj[got]]
            reflex_move[got] = pm[other][jj[got]]
        out["decisions"] = {
            "run": np.full(len(r0), name, dtype=object), "r": r0.astype(np.int32),
            "t": (r0 / fight.FPS).astype(np.float32), "pad": mask[r0], "rnd": _round_of(r0, rounds),
            "i": np.flatnonzero(keep).astype(np.int32), "nfr": np.minimum(L, 32767).astype(np.int16),
            "pick": pick, "idle": idle, "reflex": reflex, "reflex_move": reflex_move,
            "me_state": ST[b][r0], "op_state": ST[o][r0],
            "dist": np.clip(dist[r0], 0, 32767).astype(np.int16), "band": fight.dist_band(dist[r0]),
            "me_back": np.clip(back[b][r0], -32768, 32767).astype(np.int16),
            "op_back": np.clip(back[o][r0], -32768, 32767).astype(np.int16),
            "me_life": R[r0, fight.col("life", b)].astype(np.float16),
            "op_life": R[r0, fight.col("life", o)].astype(np.float16),
            "me_meter": R[r0, fight.col("meter", b)].astype(np.float16),
            "op_meter": R[r0, fight.col("meter", o)].astype(np.float16),
            "op_move": opm, "op_phase": PH[o][r0].astype(np.int8),
            "op_blk": (block_names(R[r0, fight.block_req_col(o)]) if has_hash else np.full(len(r0), "", object)),
            "can_block": (R[r0, fight.can_block_col(b)].astype(np.int8) if has_cb else np.full(len(r0), -9, np.int8)),
            "dealt_own": fight.window_sum(csd[o], r0, L).astype(np.float32),
            "taken_own": fight.window_sum(csd[b], r0, L).astype(np.float32),
            "chip_d_own": fight.window_sum(csc[o], r0, L).astype(np.float32),
            "chip_t_own": fight.window_sum(csc[b], r0, L).astype(np.float32),
            "dealt_60": fight.window_sum(csd[o], r0, 60).astype(np.float32),
            "taken_60": fight.window_sum(csd[b], r0, 60).astype(np.float32),
            "chip_d_60": fight.window_sum(csc[o], r0, 60).astype(np.float32),
            "chip_t_60": fight.window_sum(csc[b], r0, 60).astype(np.float32),
            "t_hit": fight.first_after(hit_rows[o], r0, 60).astype(np.int16),
            "t_taken": fight.first_after(hit_rows[b], r0, 60).astype(np.int16),
            "op_guard60": fight.window_sum(csg[o], r0, 60) > 0,
        }

    # ---- combos (hit sequences, the true-combo split)
    if has_cb:
        rows = []
        for side, att, vic in (("bot", b, o), ("opp", o, b)):
            for first, last, hits, dmg in fight.true_combos(drop[vic], A[vic], R[:, fight.can_block_col(vic)]):
                mv = move_name(char[att], int(H[att][first] or H[att][max(first - 1, 0)])) if has_hash else ""
                opener, okind = "", ""
                if side == "bot":
                    if presses is not None:
                        j = int(np.searchsorted(pr, first, side="right")) - 1
                        if j >= 0 and first - pr[j] <= OPENER_PRESS_BACK:
                            opener, okind = str(pm[j]), str(pk[j])
                    else:
                        j = int(np.searchsorted(r0, first, side="right")) - 1
                        for k in range(j, max(j - OPENER_BACK, -1), -1):
                            if not idle[k]:
                                opener, okind = pick[k], "pick"
                                break
                else:
                    opener = mv
                rows.append((side, first, last, hits, dmg, opener, okind, mv, ST[vic][max(first - 1, 0)],
                             dist[first], back[vic][first] <= fight.CORNER))
        if rows:
            c = list(zip(*rows))
            first = np.array(c[1], np.int64)
            out["combos"] = {
                "run": np.full(len(rows), name, dtype=object), "r": first.astype(np.int32),
                "t": (first / fight.FPS).astype(np.float32), "pad": mask[first], "rnd": _round_of(first, rounds),
                "side": np.array(c[0], dtype=object), "last": np.array(c[2], np.int32),
                "hits": np.array(c[3], np.int16), "dmg": np.array(c[4], np.float32),
                "opener": np.array(c[5], dtype=object), "opener_kind": np.array(c[6], dtype=object),
                "move": np.array(c[7], dtype=object), "victim_state": np.array(c[8], dtype=object),
                "dist": np.clip(np.array(c[9]), 0, 32767).astype(np.int16), "cornered": np.array(c[10], bool),
            }

    # ---- moves (attacks by move hash, throw attempts by action word), both sides
    if has_hash:
        parts = []
        for side, att, dfd in (("opp", o, b), ("bot", b, o)):
            h, ph, ak = H[att], PH[att], kind[att]
            attacking = np.isin(ak, ATTACK_KINDS) & (h != 0)
            prev_att = np.concatenate([[False], attacking[:-1]])
            prev_h = np.concatenate([[0], h[:-1]])
            prev_ph = np.concatenate([[0], ph[:-1]])
            st_att = attacking & (~prev_att | (h != prev_h) | ((ph <= 1) & (prev_ph >= 2)))
            thr = (A[att] & 0xFF00) == 0x1200
            st_thr = thr & ~np.concatenate([[False], thr[:-1]])
            s = np.flatnonzero(st_att | st_thr)
            if not len(s):
                continue
            mv = np.where(st_thr[s], "throw", move_names(char[att], h[s]))
            follow = prev_att[s] & ~st_thr[s] & np.array([bool(FOLLOW.search(str(x))) for x in mv], bool)
            nxt = _next_in(s[~follow], s, n)                          # the next start that is not a follow-up
            dur = np.minimum(nxt - s, MOVE_MAX)
            on = attacking | thr
            own_len = _next_in(np.flatnonzero(~on), s, n) - s
            blk = np.where(st_thr[s], "throw", block_names(R[s, fight.block_req_col(att)]))
            gap = np.concatenate([[PREV_GAP + 1], np.diff(s)])
            prev = np.concatenate([[""], mv[:-1]]).astype(object)
            prev[gap > PREV_GAP] = ""
            taken = fight.window_sum(csd[dfd], s, dur)
            ishit = taken > 0
            blocked = ((fight.window_sum(csc[dfd], s, dur) > 0) | (fight.window_sum(bstun[dfd], s, dur) > 0)) & ~ishit
            bwin = np.clip(np.minimum(own_len + PUNISH_WIN, nxt - s), 1, MOVE_MAX + PUNISH_WIN)
            back_dmg = fight.window_sum(csd[att], s, bwin)
            back_t = fight.first_after(hit_rows[att], s, bwin)
            before = np.maximum(s + np.maximum(back_t, 0) - 1, s)    # the row before the first hit back
            phb = np.where(np.isin(ph[before], (1, 2, 3)), ph[before], 0)
            back_ph = np.where(back_t < 0, -1, np.where(on[before], phb, 4))
            stuffed = back_ph == 1
            parts.append({
                "run": np.full(len(s), name, dtype=object), "r": s.astype(np.int32),
                "t": (s / fight.FPS).astype(np.float32), "pad": mask[s], "rnd": _round_of(s, rounds),
                "side": np.full(len(s), side, dtype=object), "move": mv.astype(object), "follow": follow,
                "ph0": ph[s].astype(np.int8), "blk": blk.astype(object),
                "dist": np.clip(dist[s], 0, 32767).astype(np.int16), "band": fight.dist_band(dist[s]),
                "def_state": ST[dfd][s], "att_back": np.clip(back[att][s], -32768, 32767).astype(np.int16),
                "def_back": np.clip(back[dfd][s], -32768, 32767).astype(np.int16),
                "dur": dur.astype(np.int16), "own_len": np.minimum(own_len, 32767).astype(np.int16),
                "hit": ishit, "dmg": taken.astype(np.float32), "blocked": blocked, "stuffed": stuffed,
                "whiff": ~ishit & ~blocked & ~stuffed,
                "back_t": back_t.astype(np.int16), "back_ph": back_ph.astype(np.int8),
                "back_dmg": back_dmg.astype(np.float32),
                "punish": np.where((back_ph == 3) | (back_ph == 4), back_dmg, 0.0).astype(np.float32),
                "after45": fight.window_sum(csd[att], s + dur, PUNISH_WIN).astype(np.float32),
                "prev": prev,
            })
        if parts:
            out["moves"] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


# ---------------------------------------------------------------- storage
def _path(table: str, day: str) -> Path:
    return TABLES / f"{table}_{day}.npz"


def _encode(cols: dict) -> dict:
    z = {}
    for k, v in cols.items():
        if v.dtype == object:
            voc, codes = np.unique(v.astype(str), return_inverse=True)
            z["s:" + k] = codes.astype(np.int16 if len(voc) < 32000 else np.int32)
            z["v:" + k] = voc if len(voc) else np.array([], dtype="<U1")
        else:
            z["c:" + k] = v
    return z


def _read(path: Path, drop_runs: set | None = None, runs: set | None = None, columns=None) -> dict | None:
    """a shard as {column: array} (strings as object arrays); drop_runs / runs filter rows by run"""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            files = set(z.files)
            m = None
            if (drop_runs or runs is not None) and "s:run" in files:
                voc = z["v:run"]
                codes = z["s:run"]
                if runs is not None:
                    m = np.isin(codes, np.flatnonzero(np.isin(voc, list(runs))))
                if drop_runs:
                    d = ~np.isin(codes, np.flatnonzero(np.isin(voc, list(drop_runs))))
                    m = d if m is None else m & d
            out = {}
            for f in sorted(files):
                tag, col = f[:2], f[2:]
                if tag == "v:" or (columns and col not in columns and col != "run"):
                    continue
                if tag == "c:":
                    v = z[f]
                else:
                    v = z["v:" + col].astype(object)[z[f]]
                out[col] = v if m is None else v[m]
            return out
    except Exception:                           # noqa: BLE001  (a shard being replaced)
        return None


def _write(path: Path, cols: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **_encode(cols))
    os.replace(tmp, path)


def _concat(parts: list[dict]) -> dict:
    keys = list(parts[0])
    parts = [p for p in parts if set(p) == set(keys)]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


class Writer:
    """collects the tables of the runs an index pass reads and merges them into the day files"""

    def __init__(self, redo: set, fresh: bool):
        self.redo = set(redo)           # runs whose old rows go
        self.fresh = fresh              # a full rebuild: what is on disk now is dropped
        self.buf: dict = {}
        self.touched: set = set()

    def add(self, run: str, tabs: dict) -> None:
        day = run[:4]
        for t, cols in (tabs or {}).items():
            if cols and len(cols["run"]):
                self.buf.setdefault((t, day), []).append(cols)

    def flush(self) -> None:
        for (t, day), parts in self.buf.items():
            p = _path(t, day)
            old = None
            if (t, day) in self.touched:
                old = _read(p)
            elif not self.fresh:
                old = _read(p, drop_runs=self.redo)
            if old is not None and set(old) != set(parts[0]):
                old = None                      # columns changed (a new VERSION): start the day over
            _write(p, _concat(([old] if old and len(old.get("run", [])) else []) + parts))
            self.touched.add((t, day))
        self.buf = {}

    def finish(self, gone: set) -> None:
        self.flush()
        days = {g[:4] for g in gone}
        for t in NAMES:
            for day in days:
                if (t, day) in self.touched:
                    continue
                p = _path(t, day)
                old = _read(p, drop_runs=gone)
                if old is not None and len(old.get("run", [])):
                    _write(p, old)


def days() -> list[str]:
    return sorted({f.stem.split("_")[-1] for f in TABLES.glob("*_*.npz")})


def load(table: str, days: list | set | None = None, runs: list | set | None = None, columns=None) -> dict:
    """rows of one table as {column: numpy array}; days = 'MMDD' list, runs = run names (both optional)"""
    if table not in NAMES:
        raise ValueError(f"table is one of {NAMES}")
    want = set(days) if days else None
    rs = set(runs) if runs is not None else None
    if rs is not None and want is None:
        want = {r[:4] for r in rs}
    parts = []
    for f in sorted(TABLES.glob(f"{table}_*.npz")):
        if want is not None and f.stem.split("_")[-1] not in want:
            continue
        d = _read(f, runs=rs, columns=columns)
        if d and len(d.get("run", [])):
            parts.append(d)
    return _concat(parts) if parts else {}


def frame(table: str, days=None, runs=None, columns=None):
    """load() as a pandas DataFrame, the text columns as categories"""
    import pandas as pd
    d = load(table, days, runs, columns)
    df = pd.DataFrame(d)
    for k, v in d.items():
        if v.dtype == object:
            df[k] = df[k].astype("category")
    return df

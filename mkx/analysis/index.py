"""The run index: one row per recorded run and one per round, cached as parquet in data/index/, so a
question over thousands of runs takes a second instead of re-reading every chunk.

    python tools/q.py index           # add new and changed runs (quick when little is new)
    python tools/q.py index --full    # redo everything (VERSION bumps do this too)

A run still being written is indexed as it stands and redone once its files change. The worker
processes run at below-normal priority so the game copies keep their CPU.

runs.parquet columns: the descriptive ones of mkx/analysis/runinfo.py classify() (kind, tag, slot,
start, opponent, net, arm, setup, flags...), then step0/step1 (the net's update count in the first and
last stats row), time0/time1, curve (the stats rows' integer counters summed, JSON), frames, game_min,
decisions, picks (JSON macro -> count), bot_frac (online: share of frames the bot had the pad), dealt,
taken (bars; online only while the bot had the pad), rounds_w/rounds_l/rounds_q (virtual rounds on
copies, the bot's real rounds online), matches_w/matches_l (online), b_hits/b_combos/b_combo_dmg/
b_max_combo (the bot's true combos on the opponent) and o_* (the opponent's on the bot), sig, error.

rounds.parquet: name, i, place (online: 1-3 in the match), first/last raw row, start_s, dur_s,
result W/L/?, bot (online: the bot had the pad for half the round or more), bot_frac, dealt, taken, kind
(virtual / real).

tables/<table>_<MMDD>.npz (VERSION 2 on): one row per decision, per hit sequence and per move started, made in
the same pass (mkx/analysis/tables.py has the columns).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from . import fight, runinfo, tables
from .paths import HUMAN_RUNS, INDEX, RUNS

VERSION = 3          # bump when the summary or the tables change: every run is redone (2: tables, the chip rule;
                     # 3: drop classes, the env's combo rule, press openers, reflex, stuffed/punish)


def signature(d: Path) -> str:
    n, newest, size = 0, 0, 0
    try:
        for e in os.scandir(d):
            if e.is_file():
                st = e.stat()
                n += 1
                size += st.st_size
                newest = max(newest, int(st.st_mtime))
    except OSError:
        return ""
    return f"{VERSION}:{n}:{size}:{newest}"


def run_dirs() -> list[tuple[str, str, bool]]:
    out = []
    for base, human in ((RUNS, False), (HUMAN_RUNS, True)):
        if base.is_dir():
            out += [(e.name, e.path, human) for e in os.scandir(base) if e.is_dir()]
    return out


def _curve(d: Path) -> dict:
    sums, s0, s1, t0, t1, n = {}, None, None, "", "", 0
    p = d / "curve.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            n += 1
            s = r.get("step")
            if isinstance(s, (int, float)) and not isinstance(s, bool):
                s0 = s if s0 is None else s0
                s1 = s
            tt = r.get("time")
            if isinstance(tt, str):
                t0, t1 = t0 or tt, tt
            for k, v in r.items():
                if k != "step" and isinstance(v, (bool, int)):
                    sums[k] = sums.get(k, 0) + int(v)
    return {"step0": float(s0) if s0 is not None else np.nan, "step1": float(s1) if s1 is not None else np.nan,
            "time0": t0, "time1": t1, "curve_rows": n, "curve": json.dumps(sums, sort_keys=True)}


def summarize(name: str, path: str, human: bool = False) -> tuple[dict, list[dict], dict]:
    """one run's index row, its rounds and its tables (mkx/analysis/tables.py)"""
    d = Path(path)
    row = {"name": name, "folder": "human_runs" if human else "runs", "sig": signature(d), "error": ""}
    rounds: list[dict] = []
    try:
        meta = json.load(open(d / "meta.json", encoding="utf-8"))
    except Exception as e:                      # noqa: BLE001
        row.update(runinfo.classify(name, {}, human))
        row["error"] = f"meta.json: {e}"[:200]
        return row, rounds, {}
    row.update(runinfo.classify(name, meta, human))
    row.update(_curve(d))
    Rs, acts, nfrs = [], [], []
    presses: list | None = None
    for f in sorted(d.glob("chunk_*.npz")):
        try:
            with np.load(f, allow_pickle=False) as z:
                Rs.append(z["raw"])
                acts.append(z["action"].astype(np.int64))
                nfrs.append(z["frames"].astype(np.int64))
                if "presses" in z.files:
                    pz = z["presses"]
                    txt = pz.item() if pz.shape == () else "".join(pz.tolist())
                    presses = (presses or []) + json.loads(txt or "[]")
        except Exception as e:                  # noqa: BLE001  (a chunk being written)
            row["error"] = f"{f.name}: {e}"[:200]
    widths = {r.shape[1] for r in Rs}
    if len(widths) > 1:                         # a run that spans a recorder change: keep the common columns
        w = min(widths)
        Rs = [r[:, :w] for r in Rs]
    R = np.concatenate(Rs) if Rs else np.zeros((0, 19))
    act = np.concatenate(acts) if acts else np.zeros(0, np.int64)
    nfr = np.concatenate(nfrs) if nfrs else np.zeros(0, np.int64)
    macros = meta.get("macros") or []
    n = len(R)
    good = act[(act >= 0) & (act < max(len(macros), 1))] if len(macros) else act[act >= 0]
    counts = np.bincount(good, minlength=len(macros)) if len(good) else []
    row.update(frames=n, game_min=n / 3600.0, decisions=int(len(act)), raw_cols=int(R.shape[1]),
               picks=json.dumps({(macros[i] if i < len(macros) else str(i)): int(c)
                                 for i, c in enumerate(counts) if c}))
    zero = dict(bot_frac=np.nan, dealt=0.0, taken=0.0, rounds_w=0, rounds_l=0, rounds_q=0,
                matches_w=0, matches_l=0)
    if n < 2:
        row.update(zero)
        return row, rounds, {}
    b = int(row["player"])
    o = 1 - b
    me, op = R[:, fight.col("life", b)], R[:, fight.col("life", o)]
    real = row["kind"] in ("online", "human")
    if real:
        human_id = macros.index("human_control") if "human_control" in macros else -1
        mask = fight.pad_mask(n, act, nfr, human_id) if row["kind"] == "online" else np.ones(n, bool)
        dd, tt = fight.steady_drops(op), fight.steady_drops(me)
        rs = fight.real_rounds(me, op, R[:, 0], ko=0.01 if row["kind"] == "human" else 0.0)
        mw = ml = 0
        match: list[int] = []
        for i, (s, stop, place, res) in enumerate(rs):
            m = mask[s:stop + 1]
            bf = float(m.mean()) if len(m) else 0.0
            rounds.append({"name": name, "i": i, "place": place, "first": s, "last": stop, "start_s": s / fight.FPS,
                           "dur_s": (stop - s + 1) / fight.FPS, "result": res, "bot": bf >= 0.5, "bot_frac": bf,
                           "dealt": float(dd[s:stop + 1][m].sum()), "taken": float(tt[s:stop + 1][m].sum()),
                           "kind": "real"})
        # matches: a new one where place restarts at 1; the bot's if it had the pad for half its rows or more
        groups: list[list[int]] = []
        for i, r in enumerate(rounds):
            if r["place"] == 1 or not groups:
                groups.append([])
            groups[-1].append(i)
        for g in groups:
            lo, hi = rounds[g[0]]["first"], rounds[g[-1]]["last"]
            if mask[lo:hi + 1].mean() < 0.5:
                continue
            w = sum(rounds[i]["result"] == "W" for i in g)
            l_ = sum(rounds[i]["result"] == "L" for i in g)
            mw += w >= 2
            ml += l_ >= 2
        mine = [r for r in rounds if r["bot"]]
        row.update(bot_frac=float(mask.mean()), dealt=float(dd[mask].sum()), taken=float(tt[mask].sum()),
                   rounds_w=sum(r["result"] == "W" for r in mine), rounds_l=sum(r["result"] == "L" for r in mine),
                   rounds_q=sum(r["result"] == "?" for r in mine), matches_w=int(mw), matches_l=int(ml))
    else:
        mask = np.ones(n, bool)
        dd, tt = fight.raw_drops(op), fight.raw_drops(me)
        vr = fight.virtual_rounds(dd, tt)
        for i, (s, e, won, a, c) in enumerate(vr):
            rounds.append({"name": name, "i": i, "place": 0, "first": s, "last": e, "start_s": s / fight.FPS,
                           "dur_s": (e - s + 1) / fight.FPS, "result": "W" if won else "L", "bot": True,
                           "bot_frac": 1.0, "dealt": a, "taken": c, "kind": "virtual"})
        row.update(zero, bot_frac=1.0, dealt=float(dd.sum()), taken=float(tt.sum()),
                   rounds_w=sum(r["result"] == "W" for r in rounds), rounds_l=sum(r["result"] == "L" for r in rounds))
    if R.shape[1] >= 25:
        on_opp = fight.true_combos(dd, R[:, fight.col("action", o)], R[:, fight.can_block_col(o)])
        on_me = fight.true_combos(tt, R[:, fight.col("action", b)], R[:, fight.can_block_col(b)])
        for pre, seqs in (("b_", on_opp), ("o_", on_me)):
            row.update({pre + k: v for k, v in fight.combo_summary([s for s in seqs if mask[s[0]]]).items()})
    try:
        tabs = tables.build(name, R, act, nfr, macros, b, mask, dd, tt, rounds, str(meta.get("me") or ""),
                            str(meta.get("opp_char") or ""), presses=presses)
    except Exception as e:                      # noqa: BLE001
        tabs = {}
        row["error"] = (row["error"] + f"; tables: {type(e).__name__}: {e}")[:200]
    return row, rounds, tabs


def _low_priority():
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:                           # noqa: BLE001
        pass


def _read(name: str) -> pd.DataFrame:
    p = INDEX / name
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _save(runs: pd.DataFrame, rounds: pd.DataFrame) -> None:
    INDEX.mkdir(parents=True, exist_ok=True)
    for df, fn in ((runs, "runs.parquet"), (rounds, "rounds.parquet")):
        tmp = INDEX / (fn + ".tmp")
        df.reset_index(drop=True).to_parquet(tmp, index=False)
        os.replace(tmp, INDEX / fn)


def update(full: bool = False, workers: int = 4, verbose: bool = True, only: str = "",
           force: bool = False) -> tuple[int, int]:
    """index new and changed runs (all with full=True; only = a name prefix such as '1211'; force = redo the
    `only` runs even if unchanged, after a change to the definitions); returns (runs redone, runs in the index)"""
    runs, rounds = (pd.DataFrame(), pd.DataFrame()) if full else (_read("runs.parquet"), _read("rounds.parquet"))
    known = dict(zip(runs["name"], runs["sig"])) if len(runs) else {}
    dirs = run_dirs()
    present = {n for n, _, _ in dirs}
    todo = [(n, p, h) for n, p, h in dirs if (not only or n.startswith(only))
            and (force or known.get(n) != signature(Path(p)))]
    todo.sort(key=lambda t: t[0], reverse=True)          # newest first
    gone = set(known) - present
    if verbose:
        print(f"index: {len(todo)} runs to read, {len(known) - len(gone)} up to date, {len(gone)} gone", flush=True)
    if not todo and not gone:
        return 0, len(runs)
    redo = {t[0] for t in todo} | gone
    keep_runs = runs[~runs["name"].isin(redo)] if len(runs) else runs
    keep_rounds = rounds[~rounds["name"].isin(redo)] if len(rounds) else rounds
    new_rows: list[dict] = []
    new_rounds: list[dict] = []
    t0, done = time.time(), 0
    tw = tables.Writer(redo, fresh=full)

    def flush():
        r = pd.concat([keep_runs, pd.DataFrame(new_rows)], ignore_index=True)
        q = pd.concat([keep_rounds, pd.DataFrame(new_rounds)], ignore_index=True)
        tw.flush()
        _save(r, q)
        return r

    if todo:
        with ProcessPoolExecutor(max_workers=max(1, workers), initializer=_low_priority) as ex:
            futs = [ex.submit(summarize, *t) for t in todo]
            for fut in as_completed(futs):
                try:
                    row, rr, tabs = fut.result()
                except Exception as e:          # noqa: BLE001
                    print(f"index: a run failed: {e}", file=sys.stderr)
                    continue
                new_rows.append(row)
                new_rounds.extend(rr)
                tw.add(row["name"], tabs)
                done += 1
                if verbose and done % 250 == 0:
                    el = time.time() - t0
                    print(f"index: {done}/{len(todo)} runs, {el:.0f} s, about {el / done * (len(todo) - done):.0f} s to go",
                          flush=True)
                if done % 1500 == 0:
                    flush()
    final = flush()
    tw.finish(gone)
    try:
        export_view()
    except Exception as e:                      # noqa: BLE001
        print(f"index: the CSV view was not written: {e}", file=sys.stderr)
    if verbose:
        print(f"index: {done} runs read in {time.time() - t0:.0f} s; {len(final)} runs, "
              f"{len(keep_rounds) + len(new_rounds)} rounds in {INDEX}", flush=True)
    return done, len(final)


VIEW_COLS = ["name", "kind", "opp_kind", "level", "level_src", "opp_name", "opp", "opp_var", "person", "me", "my_var",
             "net", "tag", "slot", "start", "day", "game_min", "frames", "decisions", "raw_cols", "bot_frac", "dealt",
             "taken", "rounds_w", "rounds_l", "rounds_q", "matches_w", "matches_l", "b_hits", "b_combos", "b_combo_dmg",
             "b_max_combo", "o_hits", "o_combos", "o_combo_dmg", "o_max_combo", "step0", "step1", "excluded", "error"]


def export_view() -> None:
    """runs_view.csv and rounds_view.csv in data/index: the index as plain CSV for readers without pandas (the
    Sonnet agents' sandbox), with levels and exclusions applied, online A/B arms hidden and the copies' arm
    named 'variant'"""
    runs, rounds = load()
    if not len(runs):
        return
    v = runs[[c for c in VIEW_COLS if c in runs]].copy()
    if "arm" in runs:
        v["variant"] = np.where(runs["kind"] == "online", "", runs["arm"].fillna("").astype(str))
    for df, fn in ((v, "runs_view.csv"), (rounds, "rounds_view.csv")):
        tmp = INDEX / (fn + ".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, INDEX / fn)


def load(context: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """the index (runs, rounds), with CPU levels from the copies' logs and rules, and the exclude list
    applied as a column (context=False skips both); online A/B arms are always hidden (mkx/analysis/context.py)"""
    from . import context as ctx
    runs, rounds = _read("runs.parquet"), _read("rounds.parquet")
    if len(runs) and context:
        runs = ctx.apply(runs)
    return ctx.hide_ab(runs), rounds

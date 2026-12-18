"""What the runs' meta.json does not say, put back from the copies' logs and two rule files.

CPU level. Practice's own levels are in the opponent label (Very Hard = 15, and the game itself raises it
to 19 for 18-29% of the time, measured 12-11). tools/ai_level_set.py holds a copy's CPU at another level
and logs to data/copies/level_<pid>.out; data/copies/watchdog.log says which pid played in which slot,
every minute. A CPU run whose slot's pid was held when the run began gets the held level (level_src
'holder'). data/analysis/levels.json adds rules for stretches whose logs were not kept (level_src 'rule').
Both logs carry times without dates: the date is counted back from the file's last write.

Online A/B runs (hide_ab): the arm of an online match is never shown. The arm is
in arm_hidden; hide_ab also takes out of every per-run column what would give it away: the flags the arms set (from
data/ab/<name>.json, and any flag that differs between the A/B's runs), the net and its update count when the arms'
nets differ, and the stats-row counters. Only aggregate readouts (q.py online --ab) use the arm.

Excluded runs: data/analysis/exclude.txt, one run name per line (then a reason after #). They stay in the
index with excluded=True; queries leave them out unless asked.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import pandas as pd

from .paths import AB, COPIES, RULES

_T = re.compile(r"^\[(\d\d):(\d\d):(\d\d)\]")
_SLOT = re.compile(r"^\s+slot\s+(\d+)\s+pid\s+(\d+)")
_cache: dict = {}


def dated(times: list[dtime], end: datetime) -> list[datetime]:
    """dates for a log's times of day, walking back from its last write (a later time of day than the
    line after it = the day before)"""
    out: list[datetime] = [end] * len(times)
    day, nxt = end.date(), None
    for i in range(len(times) - 1, -1, -1):
        t = times[i]
        if nxt is None:
            if datetime.combine(day, t) > end + timedelta(minutes=5):
                day -= timedelta(days=1)
        elif t > nxt:
            day -= timedelta(days=1)
        out[i] = datetime.combine(day, t)
        nxt = t
    return out


def _mtime(p: Path) -> datetime:
    return datetime.fromtimestamp(p.stat().st_mtime)


def watchdog_slots(path: Path = COPIES / "watchdog.log") -> pd.DataFrame:
    """time, slot, pid, tag of every copy in every status block of the watchdog log"""
    if not path.exists():
        return pd.DataFrame(columns=["time", "slot", "pid", "tag"])
    key = ("wd", str(path), path.stat().st_mtime)
    if key in _cache:
        return _cache[key]
    T: list[dtime] = []
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        m = _T.match(line)
        if m:
            T.append(dtime(int(m[1]), int(m[2]), int(m[3])))
            continue
        m = _SLOT.match(line)
        if m and T:
            tg = re.search(r"\[([^\]]+)\]", line)
            rows.append((len(T) - 1, int(m[1]), int(m[2]), tg.group(1) if tg else ""))
    dts = dated(T, _mtime(path))
    df = pd.DataFrame([(dts[i], s, p, g) for i, s, p, g in rows], columns=["time", "slot", "pid", "tag"])
    _cache[key] = df
    return df


def holders(folder: Path = COPIES) -> pd.DataFrame:
    """pid, level, since, until, log of every level holder's log (tools/ai_level_set.py)"""
    rows = []
    for f in sorted(folder.glob("level_*.out")):
        m = re.search(r"^level_(\d+)(?:_\d{4}_\d{6})?\.out$", f.name)   # ops/level_hold.sh stamps a reused pid's log
        if not m:
            continue
        T: list[dtime] = []
        level = None
        for line in open(f, encoding="utf-8", errors="replace"):
            tm = _T.match(line)
            if tm:
                T.append(dtime(int(tm[1]), int(tm[2]), int(tm[3])))
            if level is None:
                lm = re.search(r"at level (\d+)", line)
                level = int(lm[1]) if lm else None
        if T and level is not None:
            dts = dated(T, _mtime(f))
            rows.append((int(m[1]), level, dts[0], dts[-1], f.name))
    return pd.DataFrame(rows, columns=["pid", "level", "since", "until", "log"])


def _stamp(s: str | None) -> datetime | None:
    if not s:
        return None
    from .runinfo import parse_name
    p = parse_name(s + "_x")
    return p["start"] if p else None


def rules() -> list[dict]:
    p = RULES / "levels.json"
    return json.load(open(p, encoding="utf-8")).get("rules", []) if p.exists() else []


def excluded() -> dict[str, str]:
    p = RULES / "exclude.txt"
    out = {}
    if p.exists():
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                name, _, why = line.partition("#")
                out[name.split()[0]] = why.strip()
    return out


def apply(runs: pd.DataFrame) -> pd.DataFrame:
    """levels from holders and rules, and the excluded column"""
    df = runs.copy()
    if "level" not in df:
        df["level"] = float("nan")
        df["level_src"] = ""
    cpu = (df["opp_kind"] == "cpu") & (df["kind"] == "copy")
    try:
        W, H = watchdog_slots(), holders()
    except Exception:                           # noqa: BLE001
        W, H = pd.DataFrame(), pd.DataFrame()
    if len(W) and len(H):
        for _, h in H.iterrows():
            # held = the run began at most 15 s before the holder's first write (a run begun earlier played at
            # least its first fight at the old level: 12-11 19:47, a p8 run 57 s before a hold was wrongly marked 19)
            sel = cpu & (df["start"] >= h["since"] - timedelta(seconds=15)) & (df["start"] <= h["until"])
            for i in df.index[sel]:
                s, t = df.at[i, "slot"], df.at[i, "start"]
                w = W[(W["slot"] == s) & (W["time"] >= t - timedelta(minutes=10)) & (W["time"] <= t + timedelta(minutes=10))]
                if len(w) and int(h["pid"]) in set(w["pid"].astype(int)):
                    df.at[i, "level"] = float(h["level"])
                    df.at[i, "level_src"] = "holder"
    for r in rules():
        sel = cpu & df["tag"].map(lambda t, pat=r.get("tag", "*"): fnmatch.fnmatch(t, pat))
        if r.get("slot") is not None:
            sel &= df["slot"] == int(r["slot"])
        a, b = _stamp(r.get("since")), _stamp(r.get("until"))
        if a:
            sel &= df["start"] >= a
        if b:
            sel &= df["start"] <= b
        df.loc[sel & (df["level_src"] != "holder"), "level_src"] = "rule"
        df.loc[sel & (df["level_src"] == "rule"), "level"] = float(r["level"])
    ex = excluded()
    df["excluded"] = df["name"].isin(ex.keys())
    return df


def copies_now(max_age_min: float = 5.0) -> tuple[datetime | None, pd.DataFrame]:
    """the last status block of the watchdog log (if written in the last max_age_min minutes) and the
    level holders that are still writing"""
    path = COPIES / "watchdog.log"
    if not path.exists():
        return None, pd.DataFrame()
    W = watchdog_slots(path)
    if not len(W):
        return None, W
    last = W["time"].max()
    cur = W[W["time"] == last].copy()
    H = holders()
    live = H[H["until"] >= datetime.now() - timedelta(minutes=max_age_min)] if len(H) else H
    cur["held_at"] = cur["pid"].map(lambda p: int(live[live["pid"] == p]["level"].iloc[0])
                                    if len(live) and (live["pid"] == p).any() else None)
    return last, cur


def _ab_keys(name: str) -> tuple[set, bool]:
    """meta keys the arms of an online A/B set, and whether an arm sets the net (an unknown A/B: hide the net)"""
    keys, net = set(), False
    try:
        for arm in json.load(open(AB / f"{name}.json", encoding="utf-8")).get("arms", []):
            for t in arm.get("args", []):
                if isinstance(t, str) and t.startswith("--"):
                    k = t[2:].replace("-", "_")
                    keys.add(k)
                    net |= k == "weights"
    except (OSError, ValueError):
        return set(), True
    return keys, net


def hide_ab(runs: pd.DataFrame) -> pd.DataFrame:
    """online A/B runs: nothing per run that shows the arm (see the top of this file)"""
    if not len(runs) or "ab" not in runs:
        return runs
    on = (runs["kind"] == "online") & (runs["ab"].fillna("") != "")
    if not on.any():
        return runs
    df = runs.copy()
    for ab, idx in df[on].groupby("ab").groups.items():
        keys, net = _ab_keys(ab)
        fl = {i: json.loads(df.at[i, "flags"] or "{}") for i in idx}
        for k in set().union(*[set(f) for f in fl.values()]):
            if len({json.dumps(f.get(k), sort_keys=True, default=str) for f in fl.values()}) > 1:
                keys.add(k)
        net = net or df.loc[idx, "weights"].nunique() > 1
        for i in idx:
            f = {k: v for k, v in fl[i].items() if k not in keys}
            df.at[i, "flags"] = json.dumps(f, sort_keys=True)
            df.at[i, "setup"] = "+".join(sorted(f))
            df.at[i, "curve"] = "{}"
            if net:
                df.at[i, "net"] = "A/B"
                df.at[i, "weights"] = ""
                df.at[i, "step0"] = float("nan")
                df.at[i, "step1"] = float("nan")
    return df

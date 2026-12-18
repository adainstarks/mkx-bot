"""q: questions about the recorded fights, answered from the cached index (mkx/analysis; guide docs/ANALYSIS.md).

  python tools/q.py index [--full] [--only 1211 [--force]]   update the cache (new and changed runs; ~9 min from nothing)
  python tools/q.py runs   [filters] [--last 30]     one line per run
  python tools/q.py sum    [filters] [--by opp,level]  rounds won (95% interval), even rate, damage share, per minute
  python tools/q.py trend  [filters] [--bin 30min] [--by tag]
  python tools/q.py pair   [filters] --split net|arm|tag|setup|level|flag:NAME [--groups A,B]
  python tools/q.py online [filters] [--by opp|place|day|session|none] [--ab NAME]
  python tools/q.py combos [filters] [--by opp]       true combos both ways (12-06 on)
         --list [--side bot|opp] [--top 25]          the biggest combos: opener, first move, corner
         --openers [--side bot|opp]                   which openers start hit sequences and how often they combo
  python tools/q.py picks  [filters] [--top 20]       what the bot picked, share of decisions
         --outcomes [--by pick,band] [--where op_state=attack startup] [--min 30] [--sort net]
                    [--window own|60] [--with-reflex] what each pick did over its own frames (or the 1 s after its
                                                      start): landed, got hit, damage; decisions where a reflex
                                                      pressed are left out unless --with-reflex
  python tools/q.py habits [filters] [--by opp] [--side opp|bot] [--top 15]
                                                      the moves each opponent starts (people by default), range,
                                                      how often they hit / are blocked / are stuffed / whiff,
                                                      punished in or after their recovery
  python tools/q.py counters [KEY,KEY] [filters] [--by tag]   the stats-row counters per game minute
  python tools/q.py lost   [filters]                  every lost online round, deeply (tools/analysis/lost_rounds.py)
  python tools/q.py levels                            CPU level holders and rules
  python tools/q.py copies                            what each copy is playing now
  python tools/q.py learners [--curve JOB [--every 1] [--plot FILE]]   the Hamilton learners: job, node,
                                                      updates, loss; --curve: one learner hour by hour
  python tools/q.py trend ... --plot FILE              also draws the trend (rounds won, 95% band) as a PNG
  python tools/q.py setup RUN [RUN2]                  a run's active rules; with two, what differs

Filters: --since / --until (1211_1800, 1211, 18:00, -2h, -3d, today, yesterday), --tag GLOB[,GLOB], --kind
copy|online|human, --vs cpu|standin|person|clone, --level 19, --opp TEXT, --person TEXT, --net NAME[,NAME],
--arm NAME (copies only), --flag NAME[=VALUE], --with-excluded, --update (index the new runs first).

Event tables (decisions, combos, moves: mkx/analysis/tables.py) count only rows where the bot had the pad.
Online A/B arms are never printed per run or per match (12-09); `online --ab NAME` gives the arms'
totals only. Rounds: virtual rounds on copies (a full bar taken), real rounds online, only those the bot
played. Damage in bars (1 = a full life bar).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

from mkx.analysis import context, index, stats   # noqa: E402
from mkx.analysis.paths import COPIES, DATA, INDEX   # noqa: E402

HSH = Path.home() / "OneDrive" / "Desktop" / "AGAI" / "_private" / "hsh"
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)


# ---------------------------------------------------------------- filters
def when(s: str | None) -> datetime | None:
    if not s:
        return None
    now = datetime.now()
    if s == "today":
        return datetime.combine(now.date(), dtime(0))
    if s == "yesterday":
        return datetime.combine(now.date() - timedelta(days=1), dtime(0))
    m = re.fullmatch(r"-(\d+(?:\.\d+)?)([mhd])", s)
    if m:
        return now - timedelta(**{{"m": "minutes", "h": "hours", "d": "days"}[m[2]]: float(m[1])})
    m = re.fullmatch(r"(\d{1,2}):(\d\d)", s)
    if m:
        return datetime.combine(now.date(), dtime(int(m[1]), int(m[2])))
    m = re.fullmatch(r"(\d\d)(\d\d)(?:_(\d\d)(\d\d)?(\d\d)?)?", s)
    if m:
        mo = int(m[1])
        return datetime(2026 if mo >= 6 else 2027, mo, int(m[2]), int(m[3] or 0), int(m[4] or 0), int(m[5] or 0))
    raise SystemExit(f"q: cannot read the time {s!r} (1211_1800, 1211, 18:00, -2h, today, yesterday)")


def add_filters(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("filters")
    g.add_argument("--since")
    g.add_argument("--until")
    g.add_argument("--tag", help="glob(s) on the run tag, comma-separated: 'p8,cpu19*'")
    g.add_argument("--kind", help="copy | online | human")
    g.add_argument("--vs", help="opponent kind: cpu | standin | person | clone | dummy")
    g.add_argument("--level", type=float, help="CPU level (19 = held at 19; 15 = Practice Very Hard)")
    g.add_argument("--opp", help="text in the opponent's name or id: 'sub-zero', 'kano (commando)'")
    g.add_argument("--person", help="stand-in id text: 'subzero_2'")
    g.add_argument("--net", help="net name(s), comma-separated: h6m,h7p")
    g.add_argument("--arm", help="copies' A/B arm (online arms are never selected here)")
    g.add_argument("--flag", action="append", default=[], help="active rule NAME or NAME=VALUE; repeatable")
    g.add_argument("--with-excluded", action="store_true")
    g.add_argument("--update", action="store_true", help="index new runs first")


def select(a, runs: pd.DataFrame) -> pd.DataFrame:
    df = runs
    if not a.with_excluded and "excluded" in df:
        df = df[~df["excluded"]]
    if a.since:
        df = df[df["start"] >= when(a.since)]
    if a.until:
        df = df[df["start"] <= when(a.until)]
    if a.tag:
        pats = a.tag.split(",")
        df = df[df["tag"].map(lambda t: any(fnmatch.fnmatch(t, p) for p in pats))]
    if a.kind:
        df = df[df["kind"] == a.kind]
    if a.vs:
        df = df[df["opp_kind"] == a.vs]
    if a.level is not None:
        df = df[df["level"] == a.level]
    if a.opp:
        t = a.opp.lower()
        df = df[df["opp_name"].str.lower().str.contains(t, regex=False) | df["opp"].str.lower().str.contains(t, regex=False)]
    if a.person:
        df = df[df["person"].str.contains(a.person, regex=False)]
    if a.net:
        df = df[df["net"].isin(a.net.split(","))]
    if a.arm:
        df = df[(df["kind"] != "online") & (df["arm"] == a.arm)]
    for f in a.flag:
        k, _, v = f.partition("=")
        fl = df["flags"].map(json.loads)
        df = df[fl.map(lambda d: k in d and (not v or str(d[k]).lower() == v.lower()))]
    return df


def load(a) -> tuple[pd.DataFrame, pd.DataFrame]:
    if getattr(a, "update", False):
        index.update(workers=4, verbose=False)
    runs, rounds = index.load()
    if not len(runs):
        raise SystemExit(f"q: no index yet in {INDEX}; run: python tools/q.py index")
    runs["hour"] = runs["start"].dt.strftime("%m%d %H:00")
    return runs, rounds


# ---------------------------------------------------------------- printing
def pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def show_table(t: pd.DataFrame, title: str = "") -> None:
    if title:
        print(title)
    if not len(t):
        print("  (nothing)")
        return
    out = pd.DataFrame(index=t.index)
    out["runs"] = t["runs"]
    out["game min"] = t["game_min"].round(0).astype(int)
    out["rounds"] = t["W"].astype(str) + "-" + t["L"].astype(str)
    out["won %"] = [f"{pct(w)} [{pct(lo)}-{pct(hi)}]" for w, lo, hi in zip(t["won"], t["lo"], t["hi"])]
    out["even %"] = t["even"].map(pct)
    out["share %"] = t["share"].map(pct)
    out["dealt/min"] = t["dealt_min"].map(lambda x: f"{x:.2f}")
    out["taken/min"] = t["taken_min"].map(lambda x: f"{x:.2f}")
    if "mW" in t:
        out["matches"] = [f"{int(w)}-{int(l)}" if w == w else "" for w, l in zip(t["mW"], t["mL"])]
    print(out.to_string())


# ---------------------------------------------------------------- event tables (mkx/analysis/tables.py)
TAB_RUN_COLS = ["name", "kind", "opp_name", "opp_kind", "level", "net", "tag", "day", "hour", "person", "slot"]
ALIAS = {"opp": "opp_name", "opponent": "opp_name", "vs": "opp_kind", "standin": "person"}


def _tab(table: str, df: pd.DataFrame, columns=None, bot_only: bool = True) -> pd.DataFrame:
    """a per-event table's rows for the selected runs, with the runs' descriptive columns joined in"""
    from mkx.analysis import tables
    if not len(df):
        return pd.DataFrame()
    if columns:
        columns = sorted(set(columns) | {"run", "pad"})
    t = tables.frame(table, days=sorted(set(df["day"])), runs=set(df["name"]), columns=columns)
    if not len(t):
        return t
    if bot_only and "pad" in t:
        t = t[t["pad"]]
    meta = df[[c for c in TAB_RUN_COLS if c in df]].rename(columns={"name": "run"})
    for c in t.columns:                           # float16/32 print with noise (45.099998): widen them
        if t[c].dtype in (np.float16, np.float32):
            t[c] = t[c].astype(np.float64)
    return t.assign(run=t["run"].astype(str)).merge(meta, on="run", how="left")


def _tab_by(a, default: list[str]) -> list[str]:
    by = [ALIAS.get(b, b) for b in (a.by or "").split(",") if b] or default
    if "arm" in by:
        raise SystemExit("q: arms are not in the event tables")
    return by


def _tab_cols(by: list[str], need: list[str]) -> list[str]:
    return sorted(set(need) | {b for b in by if b not in TAB_RUN_COLS})


def _where(a, t: pd.DataFrame) -> pd.DataFrame:
    for cond in [c for c in (getattr(a, "where", "") or "").split(",") if c]:
        k, _, v = cond.partition("=")
        k = ALIAS.get(k.strip(), k.strip())
        if k not in t:
            raise SystemExit(f"q: --where: no column {k!r}")
        col = t[k]
        if col.dtype == bool:
            t = t[col == (v.strip().lower() in ("1", "true", "yes"))]
        elif pd.api.types.is_numeric_dtype(col):
            t = t[col == float(v)]
        else:
            t = t[col.astype(str) == v.strip()]
    return t


def _check_by(t: pd.DataFrame, by: list[str]) -> None:
    for b in by:
        if b not in t:
            raise SystemExit(f"q: no column {b!r}; columns: {', '.join(c for c in t.columns if c not in ('run', 'pad'))}")


def _mmss(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


# ---------------------------------------------------------------- charts (palette: the dataviz skill's reference)
SERIES = ["#257de0", "#f47230", "#00b894"]          # slots 1-3: they pass the colour-blind checks as a set
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _axes(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=0)


def _plot_lines(series: list[tuple[str, pd.DataFrame]], ylabel: str, title: str, path: str, note: str = "",
                ylim=None, band: bool = True, gap: str | None = None) -> None:
    """series: (label, frame with x, y and optionally lo / hi); at most three, colours in fixed order"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    fig.patch.set_facecolor("white")
    for (label, x), c in zip(series[:3], SERIES):
        if gap is not None and len(x) > 1:          # no line across bins without data: put empty bins in
            full = pd.date_range(x["x"].min(), x["x"].max(), freq=gap)
            x = x.set_index("x").reindex(full).rename_axis("x").reset_index()
        if band and "lo" in x:
            ax.fill_between(x["x"], x["lo"], x["hi"], color=c, alpha=0.14, linewidth=0)
            y = x["y"].to_numpy(dtype=float)
            have = ~np.isnan(y)
            alone = have & ~np.r_[False, have[:-1]] & ~np.r_[have[1:], False]   # a point with no neighbours
            if alone.any():
                ax.vlines(x["x"][alone], x["lo"][alone], x["hi"][alone], color=c, alpha=0.3, linewidth=5)
        ax.plot(x["x"], x["y"], color=c, linewidth=2, marker="o", markersize=3.5, label=label)
        if len(series) > 1:
            last = x.dropna(subset=["y"]).iloc[-1]
            ax.annotate(label, (last["x"], last["y"]), xytext=(5, 0), textcoords="offset points",
                        fontsize=8, color=INK, va="center")
    _axes(ax)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    if note:
        fig.text(0.01, -0.02, note, fontsize=7, color=INK2, ha="left", va="top")
    fig.autofmt_xdate()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"chart: {path}")


# ---------------------------------------------------------------- commands
def cmd_index(a):
    index.update(full=a.full, workers=a.workers, only=a.only or "", force=a.force)


def cmd_runs(a):
    runs, _ = load(a)
    df = select(a, runs).sort_values("start").tail(a.last)
    if not len(df):
        print("(no runs)")
        return
    lvl = df["level"].map(lambda x: "" if x != x else f"@{int(x)}")
    out = pd.DataFrame({
        "run": df["name"], "kind": df["kind"], "vs": df["opp_kind"] + lvl, "opponent": df["opp_name"].str[:26],
        "stand-in": df["person"], "net": df["net"] + "@" + df["step1"].map(lambda s: "?" if s != s else f"{s / 1e6:.2f}M"),
        "arm": df["arm"], "min": df["game_min"].round(1),
        "rounds": df["rounds_w"].astype(int).astype(str) + "-" + df["rounds_l"].astype(int).astype(str),
        "share %": (df["dealt"] / (df["dealt"] + df["taken"])).map(pct),
        "bot %": df["bot_frac"].map(lambda x: "" if x != x else f"{100 * x:.0f}"),
    })
    print(out.to_string(index=False))


def _by(a, df) -> list[str]:
    by = [b for b in (a.by or "").split(",") if b]
    alias = {"opp": "opp_name", "opponent": "opp_name", "vs": "opp_kind", "standin": "person"}
    by = [alias.get(b, b) for b in by]
    for b in by:
        if b not in df:
            raise SystemExit(f"q: no column {b!r}; try opp, level, net, arm, tag, kind, vs, slot, day, hour, setup, person")
    if "arm" in by and (df["kind"] == "online").any():
        raise SystemExit("q: online arms stay hidden; use: q.py online --ab NAME")
    return by


def cmd_sum(a):
    runs, _ = load(a)
    df = select(a, runs)
    show_table(stats.table(df, _by(a, df)))


def cmd_trend(a):
    runs, _ = load(a)
    df = select(a, runs).copy()
    df["bin"] = df["start"].dt.floor(a.bin).dt.strftime("%m%d %H:%M")
    by = ["bin"] + _by(a, df)
    t = stats.table(df, by)
    show_table(t)
    if a.plot and len(t):
        t = t.reset_index()
        if len(by) == 1:                            # stats.table leaves a one-column index unnamed
            t = t.rename(columns={"index": "bin"})
        when_ = dict(zip(df["bin"], df["start"].dt.floor(a.bin)))
        t["x"] = t["bin"].map(when_)
        t = t[(t["W"] + t["L"]) >= a.plot_min].sort_values("x")
        t["y"], t["lo"], t["hi"] = 100 * t["won"], 100 * t["lo"], 100 * t["hi"]
        rest = by[1:]
        if rest:
            sizes = t.groupby(rest)["game_min"].sum().sort_values(ascending=False)
            keys = list(sizes.index[:3])
            series = [(" ".join(map(str, k)) if isinstance(k, tuple) else str(k),
                       t[t.set_index(rest).index.isin([k])]) for k in keys]
            dropped = len(sizes) - len(keys)
        else:
            series, dropped = [("all", t)], 0
        vs = {"cpu": "the CPU", "standin": "the stand-ins", "person": "people", "clone": "its clone"}.get(a.vs or "", a.vs)
        what = ", ".join(x for x in (vs and ("against " + vs + (f" held at level {a.level:g}" if a.level else "")),
                                     not vs and a.level and f"level {a.level:g}", a.kind == "online" and "online",
                                     a.tag and f"runs tagged {a.tag}", a.opp and f"opponent {a.opp}",
                                     a.net and f"net {a.net}") if x)
        per = {"1h": "hour", "60min": "hour", "30min": "30 minutes", "2h": "2 hours", "1d": "day"}.get(a.bin, a.bin)
        note = (f"Bins with fewer than {a.plot_min} rounds left out; gaps = no data. Shaded: 95% interval (Wilson)."
                + (f" {dropped} smaller groups left out." if dropped else ""))
        _plot_lines(series, "rounds won, %", f"Rounds won per {per}" + (f", {what}" if what else ""),
                    a.plot, note, ylim=(0, 100), gap=a.bin)


def cmd_pair(a):
    runs, _ = load(a)
    df = select(a, runs).copy()
    col = a.split
    if col.startswith("flag:"):
        k = col[5:]
        df["split"] = df["flags"].map(lambda s: str(json.loads(s).get(k, "-")))
        col = "split"
    elif col == "arm" and (df["kind"] == "online").any():
        raise SystemExit("q: online arms stay hidden; use: q.py online --ab NAME")
    groups = a.groups.split(",") if a.groups else sorted(df[col].astype(str).unique())
    if len(groups) != 2:
        print(f"q: {col} has {len(groups)} groups here: {groups[:20]}; pick two with --groups A,B")
        return
    df[col] = df[col].astype(str)
    A, B = df[df[col] == groups[0]], df[df[col] == groups[1]]
    per, res = stats.pair(A, B, n_boot=a.boot)
    print(f"A = {col} {groups[0]} ({len(A)} runs), B = {col} {groups[1]} ({len(B)} runs); "
          f"{res['opponents']} opponents both played, B ahead against {res['ahead_in']}")
    if len(per):
        show = per.copy()
        for c in ("A_won", "B_won", "A_share", "B_share"):
            show[c] = show[c].map(pct)
        show["diff"] = per["diff"].map(lambda x: f"{100 * x:+.1f}")
        print(show.to_string())
    for k, label in (("A", "A"), ("B", "B")):
        s = res[k]
        print(f"{label}: rounds {s['W']}-{s['L']} {pct(s['won'])}% [{pct(s['lo'])}-{pct(s['hi'])}], even {pct(s['even'])}%, "
              f"share {pct(s['share'])}%, dealt/taken a min {s['dealt_min']:.2f}/{s['taken_min']:.2f}, {s['game_min']:.0f} game min")
    for k in ("won", "even", "share"):
        if f"d_{k}" in res:
            d, lo, hi = res[f"d_{k}"]
            print(f"B - A {k:5s}: {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}] (bootstrap over runs within opponents)")


def _sessions(df: pd.DataFrame, gap_h: float = 2.0) -> pd.Series:
    """session labels: runs closer than gap_h hours belong together"""
    s = df.sort_values("start")
    new = s["start"].diff() > pd.Timedelta(hours=gap_h)
    sid = new.cumsum()
    first = s.groupby(sid)["start"].transform("min").dt.strftime("%m%d %H:%M")
    last = s.groupby(sid)["start"].transform("max").dt.strftime("%H:%M")
    return (first + "-" + last).reindex(df.index)


def cmd_online(a):
    runs, rounds = load(a)
    a.kind = "online"
    df = select(a, runs).copy()
    if a.ab:
        df = df[df["ab"] == a.ab]
    if not len(df):
        print("(no online runs)")
        return
    df["session"] = _sessions(df)
    if a.ab:
        # the arms' totals only, never per match (standing order)
        df["arm_total"] = df["arm_hidden"]
        show_table(stats.table(df, ["arm_total"]), f"A/B {a.ab}: totals per arm (rounds the bot played)")
        return
    if a.by == "place":
        r = rounds[rounds["name"].isin(df["name"]) & rounds["bot"] & (rounds["kind"] == "real")]
        t = r.groupby("place")["result"].agg(W=lambda x: (x == "W").sum(), L=lambda x: (x == "L").sum())
        t["won %"] = [f"{pct(w / (w + l) if w + l else np.nan)} [{pct(stats.wilson(w, w + l)[0])}-{pct(stats.wilson(w, w + l)[1])}]"
                      for w, l in zip(t["W"], t["L"])]
        print("rounds by their place in the match (only those the bot played):")
        print(t.to_string())
        return
    by = {"opp": ["opp_name"], "day": ["day"], "session": ["session"], "none": []}.get(a.by or "opp", None)
    if by is None:
        raise SystemExit("q: online --by opp | place | day | session | none")
    show_table(stats.table(df, by), "online, the bot's rounds and damage (it had the pad):")


def cmd_combos(a):
    runs, _ = load(a)
    df = select(a, runs)
    df = df[df["raw_cols"] >= 25] if "raw_cols" in df else df
    if a.list or a.openers:
        t = _tab("combos", df)
        if not len(t):
            print("(no hit sequences in the tables for this selection: q.py index)")
            return
        t = t[t["side"] == a.side].copy()
        op = t["opener"].astype(str).replace("", "(no press)")
        if "opener_kind" in t:                      # VERSION 3: the press that started it, a pick or a reflex
            kd = t["opener_kind"].astype(str)
            op = op.where(kd.isin(["pick", ""]), op + " [" + kd + "]")
        t["opener"] = op
        who = "the bot's" if a.side == "bot" else "the opponent's"
        if a.list:
            x = t[t["hits"] >= 2].sort_values("dmg", ascending=False).head(a.top)
            print(f"{who} biggest true combos ({int((t['hits'] >= 2).sum())} combos in {len(t)} hit sequences):")
            out = pd.DataFrame({"run": x["run"], "at": x["t"].map(_mmss), "hits": x["hits"],
                                "dmg %": (100 * x["dmg"]).round(1), "opener": x["opener"], "first move": x["move"],
                                "victim was": x["victim_state"], "dist": x["dist"],
                                "cornered": x["cornered"].map({True: "yes", False: ""}),
                                "opponent": x["opp_name"].astype(str).str[:24]})
            print(out.to_string(index=False))
        if a.openers:
            t = t.assign(combo=t["hits"] >= 2, cdmg=np.where(t["hits"] >= 2, t["dmg"], 0.0))
            g = t.groupby("opener", observed=True)
            r = g.agg(sequences=("hits", "size"), combos=("combo", "sum"), dmg=("dmg", "sum"), cdmg=("cdmg", "sum"),
                      biggest=("dmg", "max"))
            r = r[r["sequences"] >= a.min].sort_values("dmg", ascending=False).head(a.top)
            out = pd.DataFrame({"hit sequences": r["sequences"], "combos": r["combos"],
                                "combo %": (100 * r["combos"] / r["sequences"]).round(1),
                                "dmg per sequence %": (100 * r["dmg"] / r["sequences"]).round(2),
                                "mean combo %": (100 * r["cdmg"] / r["combos"].where(r["combos"] > 0)).round(1),
                                "biggest %": (100 * r["biggest"]).round(1), "all dmg (bars)": r["dmg"].round(2)})
            print(f"\n{who} openers (bot side: the press that started it, at most 2 s before the first hit; [kind] marks "
                  f"a reflex's press, no mark a pick's; opponent side: the opponent's move at the first hit), by all damage:")
            print(out.to_string())
        return
    by = _by(a, df)
    g = df.groupby(by) if by else [("all", df)]
    rows = {}
    for k, x in g:
        m = x["game_min"].sum()
        rows[k] = {"runs": len(x), "game min": round(m), "bot combos": int(x["b_combos"].sum()),
                   "per min": round(x["b_combos"].sum() / m, 2) if m else np.nan,
                   "dmg in combos/min": round(x["b_combo_dmg"].sum() / m, 3) if m else np.nan,
                   "biggest": round(x["b_max_combo"].max(), 3),
                   "opp combos": int(x["o_combos"].sum()), "opp per min": round(x["o_combos"].sum() / m, 2) if m else np.nan,
                   "opp dmg/min": round(x["o_combo_dmg"].sum() / m, 3) if m else np.nan,
                   "opp biggest": round(x["o_max_combo"].max(), 3)}
    print("true combos (2+ hits, the bot's own combo rule: fight.true_combos), damage in bars:")
    print(pd.DataFrame.from_dict(rows, orient="index").to_string())


def cmd_picks(a):
    runs, _ = load(a)
    df = select(a, runs)
    if a.outcomes:
        by = _tab_by(a, ["pick"])
        w = "60" if a.window == "60" else "own"
        need = ["pick", "nfr", "reflex", "t_hit", "t_taken", "op_guard60", f"dealt_{w}", f"taken_{w}", f"chip_d_{w}"]
        need += [w.partition("=")[0].strip() for w in (a.where or "").split(",") if w]
        t = _tab("decisions", df, columns=_tab_cols(by, need))
        if not len(t):
            print("(no decisions in the tables for this selection: q.py index)")
            return
        t = _where(a, t)
        _check_by(t, by)
        t = t.assign(rfx=t["reflex"].astype(str) != "")
        n_all = len(t)
        rshare = t.groupby(by, observed=True)["rfx"].mean()
        if not a.with_reflex:                       # a reflex's press inside the decision: not the pick's doing
            t = t[~t["rfx"]]
        lim = t["nfr"] if w == "own" else 60
        t = t.assign(lands=(t["t_hit"] >= 0) & (t["t_hit"] < lim), hurt=(t["t_taken"] >= 0) & (t["t_taken"] < lim),
                     net=t[f"dealt_{w}"] - t[f"taken_{w}"])
        g = t.groupby(by, observed=True)
        r = g.agg(n=("lands", "size"), lands=("lands", "mean"), hurt=("hurt", "mean"), guarded=("op_guard60", "mean"),
                  dealt=(f"dealt_{w}", "mean"), taken=(f"taken_{w}", "mean"), net=("net", "mean"),
                  chip=(f"chip_d_{w}", "mean"))
        r.insert(1, "share", r["n"] / max(len(t), 1))
        r.insert(2, "reflex", rshare.reindex(r.index))
        r = r[r["n"] >= a.min]
        key = {"n": "n", "net": "net", "lands": "lands", "hurt": "hurt", "dealt": "dealt", "taken": "taken"}.get(a.sort, "n")
        r = r.sort_values(key, ascending=a.asc).head(a.top)
        span = "the decision's own frames" if w == "own" else "the 1 s from each decision's start (it runs on into the next decisions: what followed, not what the pick did)"
        print(f"{len(t)} of {n_all} decisions in {t['run'].nunique()} runs (online: only while the bot had the pad)"
              f"{'' if a.with_reflex else '; decisions where a reflex pressed are left out (reflex % = how often that was, per pick; --with-reflex keeps them)'}. "
              f"Over {span}: lands = the bot landed a hit, hurt = it took one; guarded = the opponent blocked within 1 s; "
              f"dealt / taken / net = mean damage per decision, % of a life bar; chip = block chip dealt.")
        out = r.copy()
        for c in ("share", "reflex", "lands", "hurt", "guarded"):
            out[c + " %"] = (100 * r[c]).round(1)
        for c in ("dealt", "taken", "net", "chip"):
            out[c] = (100 * r[c]).round(2)
        print(out[["n", "share %", "reflex %", "lands %", "hurt %", "guarded %", "dealt", "taken", "net", "chip"]].to_string())
        return
    tot: dict = {}
    for s in df["picks"]:
        for k, v in json.loads(s).items():
            tot[k] = tot.get(k, 0) + v
    n = sum(tot.values())
    print(f"{n} decisions in {len(df)} runs")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:a.top]:
        print(f"  {k:28s} {v:8d}  {100 * v / max(n, 1):5.1f}%")


def cmd_habits(a):
    runs, _ = load(a)
    if not (a.kind or a.vs or a.tag):
        a.kind = "online"
    df = select(a, runs)
    by = _tab_by(a, ["opp_name"])
    t = _tab("moves", df)
    if not len(t):
        print("(no moves in the tables for this selection: q.py index)")
        return
    t = _where(a, t[t["side"] == a.side])
    if not a.parts and "follow" in t:              # outcome animations (SpearHit ...) are not attacks of their own
        t = t[~t["follow"].astype(bool)]
    if not a.in_combos:                             # a combo's later hits start new moves while the victim is in hitstun
        t = t[t["def_state"].astype(str) != "already in hitstun"]
    _check_by(t, by)
    if "stuffed" not in t:
        t = t.assign(stuffed=False)
    t = t.assign(punished=t["punish"] > 0, harm=t["dmg"])
    who = "the opponent" if a.side == "opp" else "the bot"
    other = "the bot" if a.side == "opp" else "the opponent"
    print(f"moves {who} started ({'outcome animations such as SpearHit too' if a.parts else 'attacks only, not outcome animations'}"
          f"{'' if a.in_combos else ', not the later hits of a combo'}; online: while the bot had the pad). "
          f"hit / blocked = what it did to {other}; stuffed = {other} hit it out of its start-up; whiff = none of those; "
          f"dmg = mean damage per use, % of a bar; punished = {other} hit back in its recovery or within 45 frames after "
          f"it; range = where it was used most (close < 150 <= mid < 300 <= far < 450).")
    for key, x in t.groupby(by, observed=True):
        if len(x) < a.min:
            continue
        g = x.groupby("move", observed=True)
        r = g.agg(n=("hit", "size"), hit=("hit", "mean"), blocked=("blocked", "mean"), stuffed=("stuffed", "mean"),
                  whiff=("whiff", "mean"), dmg=("dmg", "mean"), harm=("harm", "sum"), punished=("punished", "mean"))
        r = r[r["n"] > 0]
        rng = pd.crosstab(x["move"].astype(str), x["band"].astype(str))
        blk = x.groupby("move", observed=True)["blk"].agg(lambda s: s.astype(str).mode().iat[0] if len(s) else "")
        st = x.groupby("move", observed=True)["def_state"].agg(lambda s: s.astype(str).mode().iat[0] if len(s) else "")
        r = r.sort_values("harm" if a.sort == "dmg" else "n", ascending=False).head(a.top)
        out = pd.DataFrame({"n": r["n"], "share %": (100 * r["n"] / len(x)).round(1),
                            "block": blk.reindex(r.index), "range": rng.idxmax(axis=1).reindex(r.index.astype(str)).values,
                            "hit %": (100 * r["hit"]).round(0), "blocked %": (100 * r["blocked"]).round(0),
                            "stuffed %": (100 * r["stuffed"]).round(0),
                            "whiff %": (100 * r["whiff"]).round(0), "dmg %": (100 * r["dmg"]).round(2),
                            "all dmg": r["harm"].round(2), "punished %": (100 * r["punished"]).round(0),
                            f"{other} was": st.reindex(r.index)})
        label = " / ".join(map(str, key)) if isinstance(key, tuple) else str(key)
        nruns = x["run"].nunique()
        print(f"\n{label}: {len(x)} moves in {nruns} runs, {x['harm'].sum():.2f} bars of damage on {other}")
        print(out.to_string())


def cmd_counters(a):
    runs, _ = load(a)
    df = select(a, runs)
    cur = df["curve"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    m_all = df["game_min"].sum()
    if not a.keys:
        tot: dict = {}
        for d in cur:
            for k, v in d.items():
                tot[k] = tot.get(k, 0) + v
        print(f"{len(tot)} counters over {len(df)} runs, {m_all:.0f} game min (the stats rows' integer fields, summed; "
              f"online A/B runs carry none)")
        for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:a.top]:
            print(f"  {k:36s} {v:12d}  {v / m_all if m_all else 0:10.2f} a game min")
        return
    keys = [k for k in a.keys.split(",") if k]
    df = df.assign(**{"c_" + k: cur.map(lambda d, k=k: d.get(k, 0)) for k in keys})
    by = _by(a, df)
    rows = {}
    for kk, x in (df.groupby(by) if by else [("all", df)]):
        m = x["game_min"].sum()
        rows[kk] = {"runs": len(x), "game min": round(m),
                    **{f"{k} /min": round(x["c_" + k].sum() / m, 3) if m else np.nan for k in keys},
                    **{f"{k} total": int(x["c_" + k].sum()) for k in keys}}
    print(pd.DataFrame.from_dict(rows, orient="index").to_string())


def cmd_lost(a):
    runs, _ = load(a)
    a.kind = "online"
    df = select(a, runs).sort_values("start")
    names = [n for n, l in zip(df["name"], df["rounds_l"]) if l > 0]
    if not names:
        print("(no lost online rounds in the selection)")
        return
    live = DATA.parent
    script = live / "tools" / "analysis" / "lost_rounds.py"
    print(f"{len(names)} online runs with lost rounds; {script}", flush=True)
    subprocess.run([sys.executable, str(script), *names], cwd=str(live))


def cmd_levels(a):
    H = context.holders()
    print("level holders (data/copies/level_<pid>.out):")
    print(H.to_string(index=False) if len(H) else "  (none)")
    print("\nrules (data/analysis/levels.json):")
    for r in context.rules():
        print(f"  {r.get('tag', '*'):10s} level {r['level']}  {r.get('since', '')}-{r.get('until', '')}  {r.get('why', '')}")
    runs, _ = load(a)
    c = runs[(runs["opp_kind"] == "cpu") & (runs["kind"] == "copy")]
    c = c[c["level_src"].isin(["holder", "rule"])]
    if len(c):
        t = c.groupby(["day", "tag", "level", "level_src"]).agg(runs=("name", "size"), first=("start", "min"), last=("start", "max"))
        print("\nCPU runs at a held level, by tag:")
        print(t.to_string())


def cmd_copies(a):
    last, cur = context.copies_now()
    if last is None:
        print("no watchdog log")
        return
    age = (datetime.now() - last).total_seconds() / 60
    print(f"watchdog status at {last:%m-%d %H:%M:%S} ({age:.0f} min ago){'  <- STALE' if age > 5 else ''}")
    runs, _ = index.load()
    for _, r in cur.iterrows():
        lastrun = runs[runs["slot"] == r["slot"]].sort_values("start").tail(1) if len(runs) else pd.DataFrame()
        lr = ""
        if len(lastrun):
            x = lastrun.iloc[0]
            lr = (f"last indexed run {x['name']} vs {x['opp_name']} ({x['opp_kind']}"
                  f"{'' if x['level'] != x['level'] else ' @' + str(int(x['level']))}), net {x['net']}")
        held = f" HELD at {int(r['held_at'])}" if r["held_at"] == r["held_at"] and r["held_at"] is not None else ""
        tag = f" [{r['tag']}]" if r["tag"] else ""
        print(f"  slot {r['slot']} pid {r['pid']:>6}{tag}{held}  {lr}")


def _hsh(cmd: str) -> subprocess.CompletedProcess:
    """One command on Hamilton over the shared link, waited for however long it takes: never killed from
    this side (12-14: killing an hsh client while its remote command still runs can crash the shared
    link). cmd limits itself on Hamilton (timeout N ...)."""
    if not HSH.exists() or not GIT_BASH.exists():
        raise SystemExit(f"q: needs {HSH} and Git Bash")
    p = subprocess.Popen([str(GIT_BASH), str(HSH), cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    out, err = p.communicate()
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)


def learner_curve(job: str) -> pd.DataFrame:
    """a learner's stats rows ('learner: {...}' in its Hamilton log), cached in data/index/learners/<job>.csv"""
    import ast
    cache = INDEX / "learners" / f"{job}.csv"
    log = f"/projects/was4g/mkx/logs/learner_{job}.log"
    try:
        r = _hsh("timeout 90 bash -c " + shlex.quote(f"grep -h 'learner: {{' {log}"))
        text = r.stdout
    except Exception as e:                      # noqa: BLE001
        print(f"q: Hamilton not reached ({e}); using the cache")
        text = ""
    rows = []
    for line in text.splitlines():
        i = line.find("learner: {")
        if i < 0:
            continue
        try:
            d = ast.literal_eval(line[i + len("learner: "):].strip())
        except (ValueError, SyntaxError):
            continue
        if isinstance(d, dict):
            rows.append({k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    if rows:
        df = pd.DataFrame(rows)
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
        return df
    return pd.read_csv(cache) if cache.exists() else pd.DataFrame()


def cmd_learner_curve(a):
    df = learner_curve(a.curve)
    if not len(df) or "t" not in df:
        print(f"(no stats rows for job {a.curve})")
        return
    df["hour"] = (df["t"] // (3600 * a.every)) * a.every
    g = df.groupby("hour")
    agg = {"updates": ("updates", "last"), "loss": ("loss", "mean"), "q": ("q", "mean")}
    for k in ("data", "added", "online", "demos", "runs"):
        if k in df:
            agg[k] = (k, "last")
    t = g.agg(**agg)
    t.index = [f"{h:g} h" for h in t.index]
    print(f"learner job {a.curve}: {len(df)} stats rows; hours since it started (the first row comes after it loads, "
          f"about an hour); loss and q are means over each {a.every:g} h, the rest the last value")
    print(t.round({"loss": 4, "q": 4}).to_string())
    if a.plot:
        x = df.groupby("hour").agg(loss=("loss", "mean"), q=("q", "mean")).reset_index()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=200)
        for ax, k in zip(axs, ("loss", "q")):           # one learner: one colour in both panels
            ax.plot(x["hour"], x[k], color=SERIES[0], linewidth=2, marker="o", markersize=3)
            _axes(ax)
            ax.set_title(f"{k} (mean per {a.every:g} h)", color=INK, fontsize=9, loc="left")
            ax.set_xlabel("hours since the learner started", color=INK2, fontsize=8)
        fig.suptitle(f"Learner job {a.curve}", color=INK, fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(a.plot, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"chart: {a.plot}")


def cmd_learners(a):
    if a.curve:
        return cmd_learner_curve(a)
    script = ("squeue -u was4g -h -o '%i|%j|%T|%M|%N'; "
              "for j in $(squeue -u was4g -h -o %i); do f=/projects/was4g/mkx/logs/learner_$j.log; "
              "[ -f $f ] || continue; echo \"== job $j ($f)\"; "
              "r=$(tail -c 8000 $f | grep 'learner: {' | tail -1 | cut -c1-260); "
              "echo \"${r:-  (no stats row yet: a learner loads for about an hour first)}\"; done")
    r = _hsh("timeout 60 bash -c " + shlex.quote(script))
    print(r.stdout.strip() or "(no output)")
    if r.returncode and r.stderr.strip():
        print(r.stderr.strip()[-400:])


def cmd_setup(a):
    runs, _ = index.load(context=False)
    rows = [runs[runs["name"] == n] for n in a.runs]
    for n, r in zip(a.runs, rows):
        if not len(r):
            raise SystemExit(f"q: {n} is not in the index (q.py index)")
    fl = [json.loads(r.iloc[0]["flags"]) for r in rows]
    if len(fl) == 1:
        for k, v in sorted(fl[0].items()):
            print(f"  {k:24s} {v}")
        return
    A, B = fl
    for k in sorted(set(A) | set(B)):
        if A.get(k) != B.get(k):
            print(f"  {k:24s} {str(A.get(k, '-'))[:60]:60s} | {str(B.get(k, '-'))[:60]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--full", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", help="run name prefix, e.g. 1211")
    p.add_argument("--force", action="store_true", help="redo the --only runs even if unchanged")
    p.set_defaults(fn=cmd_index)
    for name, fn in (("runs", cmd_runs), ("sum", cmd_sum), ("trend", cmd_trend), ("pair", cmd_pair),
                     ("online", cmd_online), ("combos", cmd_combos), ("picks", cmd_picks), ("lost", cmd_lost),
                     ("levels", cmd_levels), ("habits", cmd_habits), ("counters", cmd_counters)):
        p = sub.add_parser(name)
        add_filters(p)
        p.set_defaults(fn=fn)
        if name in ("sum", "trend", "combos", "picks", "habits", "counters"):
            p.add_argument("--by", default="")
        if name in ("combos", "picks", "habits"):
            p.add_argument("--min", type=int, default=30, help="leave out groups with fewer rows")
        if name in ("picks", "habits"):
            p.add_argument("--where", default="", help="table column filters: band=close,op_state=attack startup")
        if name == "combos":
            p.add_argument("--list", action="store_true")
            p.add_argument("--openers", action="store_true")
            p.add_argument("--side", default="bot", choices=["bot", "opp"])
            p.add_argument("--top", type=int, default=25)
        if name == "habits":
            p.add_argument("--side", default="opp", choices=["opp", "bot"])
            p.add_argument("--top", type=int, default=15)
            p.add_argument("--sort", default="n", choices=["n", "dmg"])
            p.add_argument("--parts", action="store_true", help="count outcome animations (SpearHit, TakedownHit ...) too")
            p.add_argument("--in-combos", action="store_true", help="count moves started while the defender was in hitstun")
        if name == "counters":
            p.add_argument("keys", nargs="?", default="")
            p.add_argument("--top", type=int, default=60)
        if name == "runs":
            p.add_argument("--last", type=int, default=30)
        if name == "trend":
            p.add_argument("--bin", default="30min")
            p.add_argument("--plot", help="also draw it as a PNG at this path")
            p.add_argument("--plot-min", type=int, default=10, help="bins with fewer rounds are left out of the chart")
        if name == "pair":
            p.add_argument("--split", required=True)
            p.add_argument("--groups")
            p.add_argument("--boot", type=int, default=400)
        if name == "online":
            p.add_argument("--by", default="opp")
            p.add_argument("--ab")
        if name == "picks":
            p.add_argument("--top", type=int, default=40)
            p.add_argument("--outcomes", action="store_true")
            p.add_argument("--sort", default="n", choices=["n", "net", "lands", "hurt", "dealt", "taken"])
            p.add_argument("--asc", action="store_true", help="smallest first (e.g. --sort net --asc: the worst picks)")
            p.add_argument("--window", default="own", choices=["own", "60"],
                           help="--outcomes over the decision's own frames (default) or the 1 s from its start")
            p.add_argument("--with-reflex", action="store_true",
                           help="--outcomes: keep decisions where a reflex pressed (left out by default)")
    p = sub.add_parser("copies")
    p.set_defaults(fn=cmd_copies)
    p = sub.add_parser("learners")
    p.add_argument("--curve", help="a job id: its stats rows hour by hour")
    p.add_argument("--every", type=float, default=1.0, help="hours per row for --curve")
    p.add_argument("--plot", help="--curve: also draw loss and q as a PNG")
    p.set_defaults(fn=cmd_learners)
    p = sub.add_parser("setup")
    p.add_argument("runs", nargs="+")
    p.set_defaults(fn=cmd_setup)
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                           # noqa: BLE001
        pass
    a.fn(a)


if __name__ == "__main__":
    main()

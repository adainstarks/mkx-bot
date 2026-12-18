"""Numbers over groups of runs: rounds won with a confidence interval, the even rate (every opponent
weighted the same, so a different mix of opponents does not move it), damage share, per-minute rates,
and paired comparisons of two groups on the opponents both played.

All rates are the bot's: online, only rounds and frames it had the pad for (mkx/analysis/index.py).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MIN_EVEN = 5          # an opponent counts toward the even rate with at least this many rounds


def wilson(w: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a win rate (Wilson; rounds treated as independent, so it is a bit narrow)"""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def even_rate(g: pd.DataFrame, by: str = "opp_name") -> float:
    """mean over opponents (with MIN_EVEN+ rounds) of each one's win rate"""
    t = g.groupby(by)[["rounds_w", "rounds_l"]].sum()
    n = t["rounds_w"] + t["rounds_l"]
    t = t[n >= MIN_EVEN]
    return float((t["rounds_w"] / (t["rounds_w"] + t["rounds_l"])).mean()) if len(t) else float("nan")


def summary(g: pd.DataFrame) -> dict:
    """one group's numbers"""
    w, l = int(g["rounds_w"].sum()), int(g["rounds_l"].sum())
    lo, hi = wilson(w, w + l)
    dealt, taken = float(g["dealt"].sum()), float(g["taken"].sum())
    botmin = float((g["game_min"] * g["bot_frac"].fillna(1.0)).sum())
    out = {"runs": len(g), "game_min": float(g["game_min"].sum()), "W": w, "L": l,
           "won": w / (w + l) if w + l else float("nan"), "lo": lo, "hi": hi, "even": even_rate(g),
           "share": dealt / (dealt + taken) if dealt + taken > 0 else float("nan"),
           "dealt_min": dealt / botmin if botmin else float("nan"), "taken_min": taken / botmin if botmin else float("nan")}
    if "matches_w" in g and g["kind"].eq("online").any():
        out["mW"], out["mL"] = int(g["matches_w"].sum()), int(g["matches_l"].sum())
    return out


def table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """summary() per group of the `by` columns (an empty `by`: one row for everything)"""
    if not by:
        return pd.DataFrame([summary(df)], index=["all"])
    rows = {k if isinstance(k, tuple) else (k,): summary(g) for k, g in df.groupby(by, dropna=False, sort=True)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=by) if len(by) > 1 else [k[0] for k in out.index]
    return out


def _boot(A: pd.DataFrame, B: pd.DataFrame, strata: str, stat, n: int, seed: int) -> np.ndarray:
    """bootstrap of stat(B) - stat(A), runs resampled within each opponent"""
    rng = np.random.default_rng(seed)
    ga = {k: g for k, g in A.groupby(strata)}
    gb = {k: g for k, g in B.groupby(strata)}
    keys = sorted(set(ga) & set(gb))
    out = np.empty(n)
    for i in range(n):
        sa = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for k in keys for g in [ga[k]]])
        sb = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for k in keys for g in [gb[k]]])
        out[i] = stat(sb) - stat(sa)
    return out


def pair(A: pd.DataFrame, B: pd.DataFrame, strata: str = "opp_name", n_boot: int = 400,
         seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """per-opponent table of two groups on the opponents both played, and the overall differences
    (B minus A) with bootstrap intervals"""
    keys = sorted(set(A[strata]) & set(B[strata]))
    A, B = A[A[strata].isin(keys)], B[B[strata].isin(keys)]
    rows = []
    for k in keys:
        a, b = summary(A[A[strata] == k]), summary(B[B[strata] == k])
        rows.append({strata: k, "A_WL": f"{a['W']}-{a['L']}", "A_won": a["won"], "B_WL": f"{b['W']}-{b['L']}",
                     "B_won": b["won"], "diff": b["won"] - a["won"], "A_share": a["share"], "B_share": b["share"]})
    per = pd.DataFrame(rows).set_index(strata) if rows else pd.DataFrame()
    sa, sb = summary(A), summary(B)
    won = lambda g: g["rounds_w"].sum() / max(1, (g["rounds_w"] + g["rounds_l"]).sum())
    share = lambda g: g["dealt"].sum() / max(1e-9, (g["dealt"] + g["taken"]).sum())
    ev = lambda g: even_rate(g, strata)
    res = {"A": sa, "B": sb, "opponents": len(keys),
           "ahead_in": int((per["diff"] > 0).sum()) if len(per) else 0}
    if keys and n_boot:
        for name, f in (("won", won), ("share", share), ("even", ev)):
            d = _boot(A, B, strata, f, n_boot, seed)
            d = d[~np.isnan(d)]
            res[f"d_{name}"] = (float(f(B) - f(A)), float(np.percentile(d, 2.5)) if len(d) else float("nan"),
                                float(np.percentile(d, 97.5)) if len(d) else float("nan"))
    return per, res

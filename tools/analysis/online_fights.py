"""One line per online run (takeover runs; a run lasts until the fight
unloads, usually one match, sometimes several back to back in a lobby): who
it was against, how long, how much the bot played, rounds (lower case = the
person had the pad for most of it), damage while the bot had the pad, and
the stats rows' counters (curve.jsonl; every run has them since 12-04
evening, train.py --fight-stats). Totals per opponent and online-fix setting
at the end, the bot's rounds only.

  python tools/analysis/online_fights.py [--since 1204_170000] [run patterns...]

Damage is from the recording, not the rows: online the per-decision dealt /
taken count rollback flicker. Life is steadied (max of the next 10 frames)
and only its drops are summed, on frames where the bot had the pad.
Columns: fbc = ?b steps blocked / hit / neither / near steps short,
ready = waited / dropped, reach = out-of-reach picks blocked, thr = throws
escaped / seen, int = interrupts, pg = press guards.

12-07 --ab NAME: only the runs of that online A/B (mkx/ab.py, tools/takeover.py
--ab), then per arm: rounds won (the bot's rounds), damage share (dealt /
(dealt + taken) while the bot had the pad), dealt and taken per minute, each
with a 95% interval from redrawing the runs (bootstrap), the differences from
the first arm, a randomization test (the arms' labels swapped at random
inside the takeover's blocks, meta.json "ab_block"), and the same difference
day by day and per opponent. An arm's runs in the same block (a fight retried
after a crash) are merged into one first. A difference is only worth a
verdict once each arm has --min-runs runs with the bot on the pad a minute or
more, over --min-days days, its randomization p is under 0.05 and its
interval leaves out zero (docs/HISTORY.md, 12-07): the numbers of one session
swing by more than the effects being looked for.

12-09 matches: a run used to last a whole rematch set (one train.py per
fight; 11 and 12 matches against one player went to one net and counted as
one fight). The rounds column now shows each match apart (|), and with --ab
every arm's matches the bot played (the turns, as the player counts them) are
counted: a match is the bot's when it had the pad for half of it or more,
won or lost when one side took two rounds. The verdict's minimum counts
those matches (--min-runs). The intervals and the randomization test still
draw whole runs, since a run's matches shared one net by design until
tools/takeover.py --per-match (12-09: one train.py per match, so the nets
swap at each rematch and every run is one match).

12-07 --aa N: an A/A check of those judging numbers on the selected runs: N
times, consecutive runs are paired (as the takeover's blocks) and each pair
split between two fake arms at random; it prints how often the interval
leaves out zero and how often the randomization p is under 0.05. With no
real difference both should be near 5%."""
import os as _os, sys as _sys
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
import argparse, glob, json
from collections import defaultdict
import numpy as np
from mkx import movedata


def rounds(me, op, fr):
    """(start, stop, result) per round, as tools/analysis/online_losses.py"""
    jump = np.flatnonzero((np.diff(me) > 0.3) | (np.diff(op) > 0.3)) + 1
    out = []
    for s, e in zip([0, *jump.tolist()], [*(jump - 1).tolist(), len(me) - 1]):
        if e - s < 120 or me[s] < 0.95 or op[s] < 0.95:
            continue
        dead = (me[s:e + 1] <= 0) | (op[s:e + 1] <= 0)
        stop = e
        for i in np.flatnonzero(dead):
            if dead[i:i + 30].all():
                stop = s + int(i)
                break
        out.append((s, stop, "W" if op[stop] <= 0 < me[stop] else
                    "L" if me[stop] <= 0 < op[stop] else "?"))
    return out


def matches_of(rs, fr):
    """lists of round indexes, one per match: a new match after a reload (the
    fight tick drops by more than 600 between two rounds' starts) or once one
    side has two rounds (as tools/analysis/lost_rounds.py rounds())"""
    out, cur, w, l, prev = [], [], 0, 0, None
    for i, (s, stop, r) in enumerate(rs):
        new_load = prev is not None and bool(np.any(np.diff(fr[prev:s + 1]) < -600))
        if cur and (new_load or w >= 2 or l >= 2):
            out.append(cur)
            cur, w, l = [], 0, 0
        cur.append(i)
        w += r == "W"
        l += r == "L"
        prev = s
    if cur:
        out.append(cur)
    return out


def drops(life, mask):
    """steadied life: max of the next 10 frames; sum of its drops where mask"""
    n = len(life)
    if n < 2:
        return 0.0
    w = np.lib.stride_tricks.sliding_window_view(np.concatenate([life, np.repeat(life[-1], 9)]), 10)
    st = w.max(axis=1)[:n]
    d = np.clip(st[:-1] - st[1:], 0, None)
    d[d > 0.5] = 0                       # a new round's refill read backwards
    return float(d[mask[1:]].sum())


ap = argparse.ArgumentParser()
ap.add_argument("--since", default="", help="run stamp to start from, e.g. 1204_170000")
ap.add_argument("pats", nargs="*", default=["online"])
ap.add_argument("--runs", default="data/runs", help="the runs folder")
ap.add_argument("--ab", default="", help="only this online A/B's runs, judged per arm (12-07)")
ap.add_argument("--min-runs", type=int, default=40, help="runs per arm before a verdict (--ab)")
ap.add_argument("--min-days", type=int, default=3, help="days with runs of every arm before a verdict (--ab)")
ap.add_argument("--aa", type=int, default=0, metavar="N", help="A/A check of the judging numbers: N random splits")
a = ap.parse_args()

runs = sorted({d for p in a.pats for d in glob.glob(f"{a.runs}/*_{p}*")})
runs = [d for d in runs if _os.path.basename(d)[:11] >= a.since]
tot = defaultdict(lambda: defaultdict(float))
ab_runs = []
print(f"{'run':24s} {'opponent':26s} {'fix':3s} {'min':>5s} {'bot%':>4s} {'rounds':7s} {'dealt':>6s} "
      f"{'taken':>6s} | {'fbc':11s} {'ready':6s} {'reach':>5s} {'thr':5s} {'int':>3s} {'pg':>3s} rows")
for d in runs:
    try:
        meta = json.load(open(d + "/meta.json"))
    except (OSError, ValueError):
        continue
    if not meta.get("online"):
        continue
    if a.ab and meta.get("ab") != a.ab:
        continue
    zs = [np.load(f) for f in sorted(glob.glob(d + "/chunk_*.npz"))]
    if not zs:
        continue
    R = np.concatenate([z["raw"] for z in zs])
    act = np.concatenate([z["action"] for z in zs]).astype(int)
    nfr = np.concatenate([z["frames"] for z in zs]).astype(int)
    human = meta["macros"].index("human_control") if "human_control" in meta["macros"] else -1
    dec = np.repeat(np.arange(len(nfr)), nfr)[:len(R)]
    if len(dec) < len(R):
        dec = np.concatenate([dec, np.full(len(R) - len(dec), max(len(nfr) - 1, 0))])
    botctl = act[dec] != human if len(act) else np.zeros(len(R), bool)
    b0, o0 = (1, 9) if int(meta.get("player", 0)) == 0 else (9, 1)
    L, OL = R[:, b0], R[:, o0]
    rs = rounds(L, OL, R[:, 0])
    marks = [r if botctl[s:stop + 1].mean() >= 0.5 else r.lower() for s, stop, r in rs]
    res = "".join(marks)
    groups = matches_of(rs, R[:, 0])
    res_m = "|".join("".join(marks[i] for i in g) for g in groups)
    n_match, m_w, m_l = 0, 0, 0           # the bot's matches (it had the pad for half or more)
    for g in groups:
        lo, hi = rs[g[0]][0], rs[g[-1]][1]
        if botctl[lo:hi + 1].mean() < 0.5:
            continue
        n_match += 1
        w = sum(rs[i][2] == "W" for i in g)
        l = sum(rs[i][2] == "L" for i in g)
        m_w += w >= 2
        m_l += l >= 2
    dealt, taken = drops(OL, botctl), drops(L, botctl)
    rows = []
    if _os.path.exists(d + "/curve.jsonl"):
        rows = [json.loads(x) for x in open(d + "/curve.jsonl") if x.strip()]
    s = lambda k: sum(r.get(k, 0) for r in rows)
    sv = lambda k, n: [sum((r.get(k) or [0] * n)[i] for r in rows) for i in range(n)]
    opp = meta.get("opp_char", "?")
    var = movedata.variation_name(opp, meta.get("opp_trait")) or ""
    name = f"{(movedata.info(opp) or {}).get('name', opp)} ({var})" if var else (movedata.info(opp) or {}).get('name', opp)
    fix = "on" if (meta.get("online_fix") or {}).get("on") else "-"
    mins = len(R) / 3600.0
    fbc, ready = sv("fbc_confirms", 4), sv("ready", 2)
    print(f"{_os.path.basename(d)[:24]:24s} {name[:26]:26s} {fix:3s} {mins:5.1f} {100 * botctl.mean():4.0f} "
          f"{res_m or '-':7s} {100 * dealt:6.0f} {100 * taken:6.0f} | "
          f"{'/'.join(map(str, fbc)) if rows else '-':11s} {'/'.join(map(str, ready)) if rows else '-':6s} "
          f"{s('out_of_reach_picks') if rows else '-':>5} "
          f"{(str(s('throws_escaped')) + '/' + str(s('throws'))) if rows else '-':5s} "
          f"{s('interrupts') if rows else '-':>3} {s('press_guards') if rows else '-':>3} {len(rows)}")
    t = tot[(name, fix)]
    t["fights"] += 1
    t["min"] += mins
    t["botmin"] += botctl.sum() / 3600.0
    t["W"] += res.count("W")
    t["L"] += res.count("L")
    t["dealt"] += dealt
    t["taken"] += taken
    if a.ab or a.aa:
        ab_runs.append({"run": _os.path.basename(d), "arm": str(meta.get("arm") or "?"),
                        "block": str(meta.get("ab_block") or ""),
                        "day": _os.path.basename(d)[:4], "opp": name,
                        "weights": str(meta.get("weights", "?")),
                        "mixup": str(meta.get("mixup_margin", 0.0)),
                        "mix_free": s("mixup_free") if rows else 0, "mix_changed": s("mixup_changed") if rows else 0,
                        "W": res.count("W"), "L": res.count("L"), "dealt": dealt, "taken": taken,
                        "matches": n_match, "mW": m_w, "mL": m_l,
                        "botmin": botctl.sum() / 3600.0, "min": mins, "share": float(botctl.mean())})
print(f"\n{'opponent':26s} {'fix':3s} {'runs':>6s} {'min':>5s} {'rounds W-L':>10s} "
      f"{'dealt/min':>9s} {'taken/min':>9s}  (per minute the bot had the pad, % of a life bar)")
for (name, fix), t in sorted(tot.items()):
    bm = max(t["botmin"], 1e-9)
    print(f"{name[:26]:26s} {fix:3s} {int(t['fights']):6d} {t['min']:5.1f} "
          f"{int(t['W']):>6d}-{int(t['L']):<3d} {100 * t['dealt'] / bm:9.1f} {100 * t['taken'] / bm:9.1f}")


if a.ab or a.aa:
    from mkx.ab import aa_rates, block_permutation_p, bootstrap_ci, bootstrap_diff, ratio

    def cols(rs):
        return {k: np.array([r[k] for r in rs], float) for k in ("W", "L", "dealt", "taken", "botmin")}

    STATS = {"won %": lambda c: 100 * ratio(c["W"], c["W"] + c["L"]),
             "dmg share %": lambda c: 100 * ratio(c["dealt"], c["dealt"] + c["taken"]),
             "dealt/min": lambda c: 100 * ratio(c["dealt"], c["botmin"]),
             "taken/min": lambda c: 100 * ratio(c["taken"], c["botmin"])}
    fmt = lambda v: f"{v[0]:6.1f} [{v[1]:6.1f},{v[2]:6.1f}]"

if a.aa and ab_runs:
    rows_t = sorted(ab_runs, key=lambda r: r["run"])
    rates = aa_rates(rows_t, {k: STATS[k] for k in ("won %", "dmg share %")}, n_assign=a.aa)
    print(f"\nA/A check on these {len(rows_t)} runs ({a.aa} random splits into two fake arms, consecutive "
          f"runs paired as the takeover's blocks): with no real difference both columns should be near 5%")
    for k, (rb, rp) in rates.items():
        print(f"  {k:12s} interval leaves out zero {100 * rb:5.1f}%   randomization p < 0.05 {100 * rp:5.1f}%")

if a.ab:
    def units(rows):
        """an arm's runs in one block merged into one (a fight retried after a
        crash can put an arm twice in a block; the randomization test counts
        each arm once per block); a run with no block stays on its own"""
        out = {}
        for r in rows:
            key = (r["block"], r["arm"]) if r["block"] else (r["run"], r["arm"])
            if key not in out:
                out[key] = dict(r)
            else:
                for k in ("W", "L", "dealt", "taken", "botmin", "min", "matches", "mW", "mL"):
                    out[key][k] += r[k]
                for k in ("mix_free", "mix_changed"):
                    out[key][k] = out[key].get(k, 0) + r.get(k, 0)
        for u in out.values():
            u["share"] = u["botmin"] / max(u["min"], 1e-9)
        return list(out.values())

    ab_units = units(ab_runs)
    by_arm = defaultdict(list)
    for r in ab_units:
        by_arm[r["arm"]].append(r)
    arms_seen = list(dict.fromkeys(r["arm"] for r in ab_units))
    print(f"\nA/B {a.ab}: {len(ab_runs)} runs, {len(ab_units)} once an arm's runs in the same block are merged; "
          f"per arm, 95% intervals from redrawing them (damage in % of a life bar per minute the bot had the pad)")
    print(f"{'arm':10s} {'runs':>4s} {'mtch':>4s} {'mtch W-L':>8s} {'days':>4s} {'bot min':>7s} {'rnd W-L':>7s} "
          f"{'bot %':>5s} " + " ".join(f"{k:>21s}" for k in STATS))
    for arm in arms_seen:
        rs = by_arm[arm]
        c = cols(rs)
        days = len({r["day"] for r in rs})
        mw, ml = sum(r["mW"] for r in rs), sum(r["mL"] for r in rs)
        print(f"{arm[:10]:10s} {len(rs):4d} {sum(r['matches'] for r in rs):4d} {mw:>4d}-{ml:<3d} {days:4d} "
              f"{c['botmin'].sum():7.1f} "
              f"{int(c['W'].sum()):>3d}-{int(c['L'].sum()):<3d} {100 * np.mean([r['share'] for r in rs]):5.0f} "
              + " ".join(f"{fmt(bootstrap_ci(c, f)):>21s}" for f in STATS.values()))
    print("(runs = fights as the takeover started them; mtch = the matches the bot played in them, the turns)")
    for arm in arms_seen:                     # the near-tie mixup's arms (12-07): how much it changed
        rs = by_arm[arm]
        if any(float(r["mixup"]) for r in rs):
            fr, ch = sum(r.get("mix_free", 0) for r in rs), sum(r.get("mix_changed", 0) for r in rs)
            print(f"{arm[:10]:10s} near-tie mixup {rs[0]['mixup']}: changed {ch} of {fr} picks in free moments"
                  f" ({100 * ch / max(fr, 1):.0f}%)")
    if len(arms_seen) >= 2:
        ref = arms_seen[0]
        print(f"\ndifference from {ref} (arm minus {ref}), 95% intervals:")
        for arm in arms_seen[1:]:
            print(f"{arm[:10]:10s} " + " ".join(
                f"{k} {fmt(bootstrap_diff(cols(by_arm[ref]), cols(by_arm[arm]), f))}"
                for k, f in STATS.items()))
        print("randomization test (the two arms' labels swapped at random inside each block, 5000 times):")
        for arm in arms_seen[1:]:
            print(f"{arm[:10]:10s} " + "   ".join(
                f"{k} p = {block_permutation_p(ab_units, ref, arm, STATS[k]):.3f}" for k in ("won %", "dmg share %")))
        # the settings themselves (weights, mixup margin): when one varies over exactly
        # two values, its effect over all the runs (the other settings level by the blocks)
        for key, label in (("weights", "net"), ("mixup", "mixup margin")):
            lv = list(dict.fromkeys(r[key] for r in ab_units))
            if len(lv) == 2 and len(arms_seen) > 2:
                g0 = cols([r for r in ab_units if r[key] == lv[0]])
                g1 = cols([r for r in ab_units if r[key] == lv[1]])
                print(f"{label}: {lv[1]} minus {lv[0]}: " + " ".join(
                    f"{k} {fmt(bootstrap_diff(g0, g1, f))}" for k, f in list(STATS.items())[:2]))
        # the same damage-share difference day by day and per opponent: an effect that
        # is real shows up in most of them, not in one session
        share = STATS["dmg share %"]
        for title, key in (("day", "day"), ("opponent", "opp")):
            print(f"\ndamage share difference by {title} (arm minus {ref}; runs of each arm):")
            for arm in arms_seen[1:]:
                parts = []
                for g in sorted({r[key] for r in ab_units}):
                    ra = [r for r in by_arm[ref] if r[key] == g]
                    rb = [r for r in by_arm[arm] if r[key] == g]
                    if len(ra) >= 2 and len(rb) >= 2:
                        parts.append(f"{g[:18]} {share(cols(rb)) - share(cols(ra)):+.1f} ({len(rb)}/{len(ra)})")
                print(f"  {arm[:10]}: " + ("; ".join(parts) or "no group with 2+ runs of both arms"))
        # verdict gate: only runs where the bot had the pad a minute or more
        # count toward the minimums (a fight he mostly played himself says
        # little about the arm; in the sums above it weighs little anyway)
        # 12-09: counted in matches the bot played (the turns), not runs: a run
        # held a whole rematch set until tools/takeover.py --per-match
        full = {x: [r for r in by_arm[x] if r["botmin"] >= 1.0 and r["matches"]] for x in arms_seen}
        n_min = min(sum(r["matches"] for r in full[x]) for x in arms_seen)
        days_all = len(set.intersection(*[{r["day"] for r in full[x]} for x in arms_seen]))
        if n_min < a.min_runs or days_all < a.min_days:
            print(f"\nno verdict yet: {n_min} of {a.min_runs} matches in the smallest arm (matches the bot "
                  f"played), {days_all} of {a.min_days} days with such matches of every arm; "
                  f"the intervals above are still too wide to tell the arms apart")
        else:
            print(f"\nenough matches to judge ({n_min} per arm or more, {days_all} days): a difference counts "
                  f"only if its randomization p is under 0.05, its interval leaves out zero and the days "
                  f"and opponents mostly agree")
    else:
        print("only one arm has runs so far")

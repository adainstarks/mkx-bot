"""The exams of tools/train_copies.py --exam-every (12-07, the per-matchup
check): per net (the training run's name and slot), per matchup, the damage
share in each exam, oldest exam first, and the change from the first one.
Damage share = dealt / (dealt + taken) over the exam's game minutes against
that matchup, the net frozen for the exam and no exploration (curve.jsonl rows
with eps 0). Each exam plays a frozen copy of the net
(data/net_snaps/exam_<name>_s<slot>_<MMDD_HHMM>.npz), which names the exam.

    python tools/analysis/exam_report.py [--runs data/runs] [--last N] [--flags SERIES]

--flags SERIES (e.g. winpp_s2) prints one line, that net's flagged matchups,
and exits 2 if any is flagged, 0 if none: hamilton/exam_check.sh reads it.

One exam is 3 game minutes per matchup, and its share has an SD of about 7
points (12-07: resampling 20-45 s pieces of the first 56 exam blocks gives 6.4
to 7.1; the two nets' first exams differ by an SD of 11.4, so one exam's SD is
at most 8.1). A matchup is flagged when the mean of its last two exams is
--drop (20) points or more under the mean of its first two, so from its fourth
exam on (its own exams: one missing from an exam, as Cyber Sub-Zero was from
the first, is judged on the first two it has). With that noise a matchup that has not changed is flagged in about
one check in 17 over all 28 matchups, and a 30-point fall is caught 9 times in
10 (simulated; the first rule, 15 points under the first exam in each of the
last two, flagged about one check in two by chance). The matchups' total is
much steadier than any one of them (about 1.3 points, if the 28 matchups'
noise is independent)."""
import os as _os, sys as _sys
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)
import argparse, glob, json, re
from collections import defaultdict
from mkx import movedata

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="data/runs")
ap.add_argument("--last", type=int, default=6, help="show the last N exams of each net (the first is always kept)")
ap.add_argument("--drop", type=float, default=20.0,
                help="points of share the mean of the last two exams must be under the mean of the first two to flag")
ap.add_argument("--flags", default="", metavar="SERIES",
                help="print only this net's flagged matchups (e.g. winpp_s2); exit 2 if any is flagged, 0 if none")
a = ap.parse_args()

EXAM = re.compile(r"exam_(.+)_(\d{4}_\d{4})\.npz$")
cell = defaultdict(lambda: [0.0, 0.0, 0.0])      # (series, stamp, matchup) -> minutes, dealt, taken
steps = defaultdict(set)                          # (series, stamp) -> net steps seen
names = {}
for d in sorted(glob.glob(f"{a.runs}/*_exam_s*")):
    try:
        meta = json.load(open(d + "/meta.json"))
        rows = [json.loads(x) for x in open(d + "/curve.jsonl") if x.strip()]
    except (OSError, ValueError):
        continue
    m = EXAM.search(str(meta.get("weights", "")).replace("\\", "/"))
    if not m:
        continue
    series, stamp = m.group(1), m.group(2)
    oc, tr = str(meta.get("opp_char") or "?"), meta.get("opp_trait")
    key = f"{oc.rsplit('_', 1)[0]}:{tr}"
    var = movedata.variation_name(oc, tr) if tr else None
    names[key] = f"{(movedata.info(oc) or {}).get('name', oc)} {var or ''}".strip()
    for r in rows:
        if r.get("eps", 1) != 0 or not r.get("minutes"):
            continue
        c = cell[(series, stamp, key)]
        c[0] += r["minutes"]
        c[1] += r["dealt_per_min"] * r["minutes"]
        c[2] += r["taken_per_min"] * r["minutes"]
        steps[(series, stamp)].add(r.get("step"))

if not cell:
    raise SystemExit(f"no exam runs under {a.runs} (train_copies.py --exam-every)")


def share(c):
    return 100 * c[1] / (c[1] + c[2]) if c[1] + c[2] > 0 else float("nan")


show = (lambda *x, **k: None) if a.flags else print
result = {}
for series in sorted({s for s, _, _ in cell}):
    stamps = sorted({t for s, t, _ in cell if s == series})
    shown = stamps if len(stamps) <= a.last else [stamps[0]] + stamps[-(a.last - 1):]
    keys = sorted({k for s, _, k in cell if s == series}, key=lambda k: names.get(k, k))
    show(f"\nexams of {series} (net step per exam: " + ", ".join(
        f"{t} {'/'.join(str(x) for x in sorted(steps[(series, t)], key=str))}" for t in shown) + ")")
    show(f"{'matchup':28s} " + " ".join(f"{t:>14s}" for t in shown) + f" {'change':>7s}")
    flagged = []
    for k in keys:
        vals = [cell.get((series, t, k)) for t in shown]
        txt = [f"{share(v):5.0f}% ({v[0]:3.1f}gm)" if v else f"{'-':>14s}" for v in vals]
        first, last = vals[0], vals[-1]
        ch = f"{share(last) - share(first):+7.0f}" if first and last and len(shown) > 1 else f"{'':>7s}"
        show(f"{names.get(k, k)[:28]:28s} " + " ".join(f"{x:>14s}" for x in txt) + f" {ch}")
        have = [c for t in stamps if (c := cell.get((series, t, k)))]   # its own exams, oldest first
        if len(have) >= 4 and \
                (share(have[-1]) + share(have[-2])) / 2 <= (share(have[0]) + share(have[1])) / 2 - a.drop:
            flagged.append(names.get(k, k))
    tot = []
    for t in shown:
        cs = [cell[(series, t, k)] for k in keys if (series, t, k) in cell]
        tot.append([sum(c[i] for c in cs) for i in range(3)])
    show(f"{'all matchups':28s} " + " ".join(f"{share(v):5.0f}% ({v[0]:3.0f}gm)" for v in tot)
         + (f" {share(tot[-1]) - share(tot[0]):+7.0f}" if len(tot) > 1 else ""))
    show(f"flagged (the last two exams' mean {a.drop:g}+ points under the first two's): "
         + (", ".join(flagged) if flagged else "none" if len(stamps) >= 4 else f"none yet ({len(stamps)} exam(s))"))
    result[series] = (len(stamps), flagged)

if a.flags:
    if a.flags not in result:
        raise SystemExit(f"no exams of {a.flags} under {a.runs} (nets: {', '.join(sorted(result))})")
    n, fl = result[a.flags]
    print(f"{a.flags}: {n} exam(s); flagged: {', '.join(fl) if fl else 'none'}")
    raise SystemExit(2 if fl else 0)

"""Checks for learner --follow-runs (12-12, docs/PARTNERS.md), no game needed. Copies of three recorded
runs go into a temporary runs folder: a partner's run (meta 'follow', player 2 in step with the bot), a
bot's training run, and a human run. The learner runs once on them with each setting:
- all (the default): nothing is left out for --follow-runs and the log says nothing about it
- only: the bot run and the human run are left out (one count line, not a line per run), the
  partner's run is kept
- skip: the partner's run is left out, the others go on as before
- the decisions add up: all = only + skip (each run's decisions are its own)

    python tools/test_follow_runs.py [--runs DIR] [--human DIR]      (needs torch: it runs the learner)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.dataset import read_meta  # noqa: E402

LIVE = Path(os.environ.get("MKX_LIVE", "C:/Users/adain/mkx-bot"))
fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


def data_dir(sub: str) -> Path:
    """The live repo's data folder (the copies record there; the dev repo's runs stop at 12-10), else this repo's."""
    return LIVE / "data" / sub if (LIVE / "data" / sub).exists() else ROOT / "data" / sub


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=data_dir("runs"))
ap.add_argument("--human", type=Path, default=data_dir("human_runs"))
a = ap.parse_args()


def n_decisions(run: Path) -> int:
    return sum(len(np.load(f)["action"]) for f in sorted(run.glob("chunk_*.npz")))


def hellfire(meta: dict) -> bool:
    return meta.get("variation") == "Hellfire" and "scorpion" in str(meta.get("me", ""))


def pick(names, pred):
    """The smallest run (60-600 decisions) among `names` that passes `pred`."""
    best = None
    for r in names:
        meta = read_meta(r) or {}
        if not pred(r, meta):
            continue
        n = n_decisions(r)
        if 60 <= n <= 600 and (best is None or n < best[0]):
            best = (n, r)
    return None if best is None else best[1]


runs = sorted(p.parent for p in a.runs.glob("*/meta.json"))
follow_src = pick([r for r in runs if "_x_" in r.name],
                  lambda r, m: m.get("follow") and hellfire(m) and m.get("bot") == "policy")
train_src = pick(runs[-300:], lambda r, m: not m.get("follow") and not m.get("online") and hellfire(m)
                 and m.get("bot") == "policy" and not str(m.get("opp", "")).startswith("clone "))
humans = sorted(p.parent for p in a.human.glob("*/meta.json"))
human_src = min((h for h in humans if (read_meta(h) or {}).get("bot") == "human"
                 and "scorpion" not in str((read_meta(h) or {}).get("me", ""))),
                key=lambda h: sum(f.stat().st_size for f in h.iterdir()), default=None)
if follow_src is None or train_src is None or human_src is None:
    print(f"skip: no suitable runs (partner {follow_src}, training {train_src}, human {human_src})")
    raise SystemExit(0)
print(f"     partner source {follow_src.name} ({n_decisions(follow_src)} decisions), training source "
      f"{train_src.name} ({n_decisions(train_src)}), human source {human_src.name}")

FOLLOW, TRAIN, HUMAN = "1212_070000_t_x_s9", "1212_070000_t_s9", "1202_s9_test_human"


def learn(tmp: Path, tag: str, extra: list[str]) -> tuple[dict, str, int]:
    out = tmp / tag / "w.npz"
    out.parent.mkdir(parents=True)
    cmd = [sys.executable, "-m", "mkx.learner", "--runs", str(tmp / "runs"), "--out", str(out),
           "--character", "char_scorpion_a", "--variation", "Hellfire", "--extra-features",
           "--once", "--max-updates", "10", "--min-data", "50", "--capacity", "50000",
           "--device", "cpu", "--threads", "2", "--export-every", "1000", *extra]
    res = subprocess.run(cmd, cwd=out.parent, capture_output=True, text=True, timeout=900,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    text = res.stdout + res.stderr
    logf = out.parent / "learner_log.jsonl"
    log = json.loads(logf.read_text().strip().splitlines()[-1]) if logf.exists() else {}
    if res.returncode != 0:
        print("     " + "\n     ".join(text.strip().splitlines()[-5:]))
    return log, text, res.returncode


def left_out(text: str) -> list[int]:
    return [int(m.group(1)) for m in re.finditer(r"--follow-runs \w+: (\d+) runs left out", text)]


tmp = Path(tempfile.mkdtemp(prefix="fr_"))
try:
    shutil.copytree(follow_src, tmp / "runs" / FOLLOW)
    shutil.copytree(train_src, tmp / "runs" / TRAIN)
    shutil.copytree(human_src, tmp / "runs" / HUMAN)

    full, t0, rc0 = learn(tmp, "all", [])
    only, t1, rc1 = learn(tmp, "only", ["--follow-runs", "only"])
    skip, t2, rc2 = learn(tmp, "skip", ["--follow-runs", "skip"])
    check("all three learner runs finished", (rc0, rc1, rc2), (0, 0, 0))

    check("all: nothing said about --follow-runs", left_out(t0), [])
    check("all: the human run reached the character check", f"skipping {HUMAN}" in t0, True)
    check("only: one count line, the bot run and the human run", left_out(t1), [2])
    check("only: no per-run line for them", (f"skipping {TRAIN}" in t1, f"skipping {HUMAN}" in t1),
          (False, False))
    check("only: the partner's run loaded", f"skipping {FOLLOW}" in t1, False)
    check("skip: the partner's run left out", left_out(t2), [1])
    check("skip: the human run still reached the character check", f"skipping {HUMAN}" in t2, True)
    d_all, d_only, d_skip = full.get("data") or 0, only.get("data") or 0, skip.get("data") or 0
    check("only and skip both have data", (d_only > 0, d_skip > 0), (True, True))
    check("the decisions add up: all = only + skip", d_all, d_only + d_skip)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)

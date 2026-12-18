"""Checks for learner --online-since (12-07), no game needed. Copies of two recorded runs (an
online run since the input fixes and a training run) go into a temporary runs folder under
made-up names on both sides of the stamp, and the learner runs once on them:
- with no new option nothing changes: every run is loaded, no online share without
  --online-frac
- without --online-since every online copy is kept for the online share
- with --online-since 1205_0902 the online copies before the stamp are left out (and the log
  says so), the ones at or after it are kept, the training run is untouched
- the stamp compares like --since: 1205_090159 is before 1205_0902, 1205_090200 is not
- with --online-frac 0 the old online copies are still left out and the online count is 0

    python tools/test_online_since.py [--runs DIR]      (needs torch: it runs the learner)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.dataset import read_meta  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
a = ap.parse_args()


def n_decisions(run: Path) -> int:
    """The bot's own decisions: a takeover run's 'human_control' ones are skipped by the
    learner (12-09: the picker chose a run the player played by hand, 71 decisions, none
    the bot's, and the online share came out empty)."""
    macros = (read_meta(run) or {}).get("macros", [])
    human = macros.index("human_control") if "human_control" in macros else -1
    return sum(int((np.load(f)["action"] != human).sum()) for f in sorted(run.glob("chunk_*.npz")))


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
online_src = pick(runs, lambda r, m: m.get("online") and r.name >= "1205_0902" and hellfire(m)
                  and m.get("bot") == "policy")
train_src = pick(runs[-300:], lambda r, m: not m.get("online") and hellfire(m)
                 and m.get("bot") == "policy" and not str(m.get("opp", "")).startswith("clone "))
if online_src is None or train_src is None:
    print(f"skip: no suitable runs under {a.runs} (online {online_src}, training {train_src})")
    raise SystemExit(0)
print(f"     online source {online_src.name} ({n_decisions(online_src)} decisions), "
      f"training source {train_src.name} ({n_decisions(train_src)})")

OLD = ["1204_120000_online_old_s9", "1205_090159_online_edge_s9"]     # before 1205_0902
NEW = ["1205_090200_online_at_s9", "1206_120000_online_new_s9"]       # at or after it
TRAIN = "1206_130000_train_s1"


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


def skipped_online(text: str) -> list[str]:
    return sorted(line.split()[2] for line in text.splitlines()
                  if line.startswith("learner: skipping ") and "--online-since" in line)


tmp = Path(tempfile.mkdtemp(prefix="os_"))
try:
    for name in OLD + NEW:
        shutil.copytree(online_src, tmp / "runs" / name)
    shutil.copytree(train_src, tmp / "runs" / TRAIN)

    base, t0, rc0 = learn(tmp, "default", [])
    allon, t1, rc1 = learn(tmp, "share", ["--online-frac", "0.25"])
    cut, t2, rc2 = learn(tmp, "share_since", ["--online-frac", "0.25", "--online-since", "1205_0902"])
    nos, t3, rc3 = learn(tmp, "since_only", ["--online-since", "1205_0902"])
    check("all four learner runs finished", (rc0, rc1, rc2, rc3), (0, 0, 0, 0))

    check("default: no run left out for --online-since", skipped_online(t0), [])
    check("default: no online share", base.get("online"), 0)
    check("--online-frac alone: no run left out", skipped_online(t1), [])
    check("--online-frac alone: same data as the default", allon.get("data"), base.get("data"))
    m = (allon.get("online") or 0) // 4
    check("--online-frac alone: all four online copies in the share",
          (allon.get("online"), m > 0), (4 * m, True))
    check("--online-since: the two copies before the stamp left out", skipped_online(t2), sorted(OLD))
    check("--online-since: the two at or after it in the share", cut.get("online"), 2 * m)
    check("--online-since: data shrinks by exactly the left-out copies",
          (allon.get("data") or 0) - (cut.get("data") or 0), 2 * m)
    check("--online-since: the training run still loaded", f"skipping {TRAIN}" in t2, False)
    check("--online-since with --online-frac 0: same runs left out", skipped_online(t3), sorted(OLD))
    check("--online-since with --online-frac 0: no online share", nos.get("online"), 0)
    check("--online-since with --online-frac 0: same data as with the share",
          nos.get("data"), cut.get("data"))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)

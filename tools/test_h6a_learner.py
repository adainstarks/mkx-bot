"""Checks for the h6a learner's options (12-08, learner.py --hidden-only-since /
--no-catchup; the A + B + C tournament's arm A, docs/HISTORY.md), on recorded runs
copied to a temporary folder (torch: run with the venv's python):

- train.py: meta hide_regime is 'auto' for --hide-frames auto (whatever k the run
  drew), the number for a fixed one, 'off' for 0, online and in a takeover
- --hidden-only-since: from the stamp on, bot runs whose hide_regime is not 'auto'
  are left out (said in the log); earlier runs, 'auto' runs (k = 0 included) and
  human demonstrations load
- --no-catchup with --once and nothing new after the first load: says so, makes no
  update, and the net it publishes is the starting net (--init)
- without it (the old behaviour) the same runs give the catch-up budget: it trains
- --no-catchup while running: a hidden-frame run that arrives after the first load
  is trained on (utd per new decision), an ordinary one is left out

    python tools/test_h6a_learner.py [--runs DIR]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch  # noqa: F401  (the learner runs under this python: the suite moves to the venv)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
a = ap.parse_args()

# ---- train.py: the regime in meta ---------------------------------------------------------
sys.argv = ["train.py"]
import train  # noqa: E402

for argv, want in ((["--hide-frames", "auto"], "auto"), (["--hide-frames", "3"], "3"), ([], "off"),
                   (["--hide-frames", "0"], "off"), (["--hide-frames", "auto", "--online"], "off")):
    check(f"train: hide_regime for {argv}", train.hide_regime(train.parse_args(argv)), want)
src = (ROOT / "train.py").read_text(encoding="utf-8")
check("train: hide_regime saved beside hide_frames",
      'meta["hide_frames"], meta["hide_regime"] = hide, hide_regime(args)' in src, True)


# ---- the learner on recorded runs -----------------------------------------------------------
def set_meta(d: Path, **kv):
    m = json.loads((d / "meta.json").read_text())
    for k, v in kv.items():
        if v is None:
            m.pop(k, None)
        else:
            m[k] = v
    (d / "meta.json").write_text(json.dumps(m, indent=1))


def decisions(d: Path) -> int:
    return sum(len(np.load(f)["action"]) for f in d.glob("chunk_*.npz"))


def learner(tmp, *extra, once=True, timeout=900):
    cmd = [sys.executable, "-u", "-m", "mkx.learner", "--runs", str(tmp / "runs"), "--out", str(tmp / "w.npz"),
           "--extra-features", "--min-data", "50", "--capacity", "200000", "--device", "cpu", "--threads", "2",
           "--export-every", "1000", *(["--once"] if once else []), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)


def last_log(tmp):
    p = tmp / "learner_log.jsonl"
    return json.loads(p.read_text().splitlines()[-1]) if p.exists() else {}


def same_net(p, q) -> bool:
    x, y = dict(np.load(p)), dict(np.load(q))
    keys = [k for k in x if k.startswith("n") and k in y]
    return bool(keys) and all(np.array_equal(x[k], y[k]) for k in keys)


cand = sorted(p.parent for p in a.runs.glob("1207_0[45]*_win*_s*/meta.json"))
cand = [p for p in cand if any(p.glob("chunk_*.npz"))][:-3]
if len(cand) < 8:
    print(f"skip the learner checks: {len(cand)} runs from 12-07 04:00-05:59 under {a.runs}")
else:
    tmp = Path(tempfile.mkdtemp(prefix="h6a_"))
    try:
        pick, late, late_off = cand[:6], cand[6], cand[7]
        for p in pick:
            shutil.copytree(p, tmp / "runs" / p.name)
        names = [p.name for p in pick]
        stamp = names[3][:11]                        # runs 3-5 are 'new'
        old, auto0, human, off = names[:3], names[3], names[4], names[5]
        set_meta(tmp / "runs" / auto0, hide_regime="auto", hide_frames=0)
        set_meta(tmp / "runs" / human, hide_regime=None, bot="human")
        set_meta(tmp / "runs" / off, hide_regime="off")
        hint = "hidden-frame runs only"

        # the old behaviour: the catch-up budget, it trains (and gives the starting net)
        r = learner(tmp, "--max-updates", "20", "--hidden-only-since", stamp)
        skipped = sorted(n for n in names if f"skipping {n} (from {stamp} on, {hint}" in r.stdout)
        check("--hidden-only-since: only the new ordinary run is left out", (r.returncode, skipped), (0, [off]))
        check("without --no-catchup: the catch-up budget trains", last_log(tmp).get("updates"), 20)
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-1500:])
        init = tmp / "init.npz"
        shutil.copy(tmp / "w.npz", init)
        (tmp / "learner_log.jsonl").unlink(missing_ok=True)

        # --no-catchup, nothing new: no update, the published net is the starting net
        r = learner(tmp, "--hidden-only-since", stamp, "--no-catchup", "--init", str(init))
        lg = last_log(tmp)
        check("--no-catchup --once, nothing new: says so, 0 updates, publishes the starting net",
              (r.returncode, "no catch-up pass" in r.stdout, lg.get("updates"), same_net(tmp / "w.npz", init)),
              (0, True, 0, True))
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-1500:])
        (tmp / "learner_log.jsonl").unlink(missing_ok=True)

        # --no-catchup while running: a late hidden run is trained on, a late ordinary one is not
        late_dir, off_dir = tmp / "runs" / late.name, tmp / "runs" / late_off.name
        cmd = [sys.executable, "-u", "-m", "mkx.learner", "--runs", str(tmp / "runs"), "--out", str(tmp / "w.npz"),
               "--extra-features", "--min-data", "50", "--capacity", "200000", "--device", "cpu", "--threads", "2",
               "--export-every", "1000", "--hidden-only-since", stamp, "--no-catchup", "--init", str(init),
               "--max-updates", "40", "--stop-after", "6"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
        out, ready = [], threading.Event()

        def pump():
            for line in p.stdout:
                out.append(line)
                if "no catch-up pass" in line:
                    ready.set()
        th = threading.Thread(target=pump, daemon=True)
        th.start()
        got_ready = ready.wait(600)
        if got_ready:
            time.sleep(3)                                  # it has published the starting net
            first = last_log(tmp)
            for src_dir, dst, regime in ((late_off, off_dir, "off"), (late, late_dir, "auto")):
                stage = tmp / f"stage_{dst.name}"
                shutil.copytree(src_dir, stage)
                set_meta(stage, hide_regime=regime, hide_frames=2 if regime == "auto" else 0)
                stage.rename(dst)                          # appears whole, meta included
        try:
            p.wait(timeout=600)
        except subprocess.TimeoutExpired:
            p.kill()
        th.join(5)
        text = "".join(out)
        lg = last_log(tmp)
        added = (lg.get("added") or 0) - (first.get("added") or 0) if got_ready else None
        check("--no-catchup running: starting net published first (0 updates)",
              (got_ready, first.get("updates") if got_ready else None), (True, 0))
        check("--no-catchup running: the late ordinary run is left out",
              f"skipping {late_off.name} (from {stamp} on, {hint}" in text, True)
        check("--no-catchup running: the late hidden run is loaded and trained on (40 updates)",
              (p.returncode, lg.get("updates"), added is not None and added > 10, same_net(tmp / "w.npz", init)),
              (0, 40, True, False))
        print(f"     late hidden run {late.name}: {decisions(late)} decisions recorded, {added} added to the buffer")
        if p.returncode:
            print(text[-2000:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)

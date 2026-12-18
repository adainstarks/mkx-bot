"""Checks for the Hamilton scripts of a queued learner restart (12-07), run with
stand-ins for the cluster (bash, a fake python, squeue and scancel), so no
cluster is needed:
- hamilton/learner.sbatch: CODE picks the code folder; INIT_FROM copies the
  net to weights/NAME/init_<MMDD_HHMM>.npz and adds --init with that copy;
  without them, the old command (folder code, no --init); a missing INIT_FROM
  stops the job before the learner starts
- hamilton/exam_check.sh on exams dressed from recorded runs (as
  tools/test_exam.py): a flagged matchup with the restart waiting ends the old
  learner (scancel OLD); nothing flagged, the restart not waiting, or the
  report failing: nothing cancelled

    python tools/test_learner_sbatch.py [--runs DIR]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=Path, default=ROOT / "data" / "runs")
a = ap.parse_args()
BASH = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
tmp = Path(tempfile.mkdtemp(prefix="sbatch_"))


def posix(p: Path) -> str:
    """a path bash can take on Windows (Git Bash) and Linux alike"""
    return str(p).replace("\\", "/")


def script(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("#!/bin/bash\n" + body).encode())
    path.chmod(0o755)


def run(sh: Path, env: dict) -> subprocess.CompletedProcess:
    lf = tmp / (sh.name + ".lf")                 # the scripts as Hamilton gets them: LF only
    lf.write_bytes(sh.read_bytes().replace(b"\r\n", b"\n"))
    return subprocess.run([BASH, posix(lf)], env={**os.environ, **env}, capture_output=True, text=True, timeout=600)


try:
    # ---- learner.sbatch
    m = tmp / "m"
    for d in ("code", "code_f", "weights/h/x"):
        (m / d).mkdir(parents=True, exist_ok=True)
    (m / "weights" / "h" / "latest.npz").write_bytes(b"the old learner's net")
    calls = m / "calls.txt"
    script(m / "env" / "bin" / "python", f'echo "$(pwd)|$*" >> "{posix(calls)}"\n')
    sb = ROOT / "hamilton" / "learner.sbatch"
    base = {"MKX_ROOT": posix(m), "NAME": "h", "ARGS": "--variation Hellfire --opp-floor 20000"}
    r = run(sb, {**base, "CODE": "code_f", "INIT_FROM": posix(m / "weights" / "h" / "latest.npz")})
    line = calls.read_text().splitlines()[-1] if calls.exists() else ""
    cwd, _, args = line.partition("|")
    inits = sorted((m / "weights" / "h").glob("init_*.npz"))
    init_arg = args.split("--init ")[-1].split()[0] if "--init " in args else ""
    check("learner.sbatch: CODE runs in that folder", (r.returncode, cwd.endswith("/code_f")), (0, True))
    check("learner.sbatch: INIT_FROM copied to init_<MMDD_HHMM>.npz, passed as --init, its own args kept",
          (len(inits), inits[0].read_bytes() if inits else b"", init_arg.endswith("/" + inits[0].name) if inits else False,
           "--variation Hellfire --opp-floor 20000" in args, f"--out {posix(m)}/weights/h/latest.npz" in args),
          (1, b"the old learner's net", True, True, True))
    calls.unlink()
    r = run(sb, base)
    line = calls.read_text().splitlines()[-1] if calls.exists() else ""
    check("learner.sbatch: without CODE and INIT_FROM, the old command (folder code, no --init)",
          (r.returncode, line.partition("|")[0].endswith("/code"), "--init" in line), (0, True, False))
    calls.unlink()
    r = run(sb, {**base, "CODE": "code_f", "INIT_FROM": posix(m / "weights" / "h" / "missing.npz")})
    check("learner.sbatch: a missing INIT_FROM stops the job before the learner", (r.returncode != 0, calls.exists()),
          (True, False))

    # ---- exam_check.sh on dressed exams
    src = sorted(p.parent for p in a.runs.glob("1207_0[45]*_win*_s*/curve.jsonl"))
    by_opp = {}
    for p in src:
        mt = json.loads((p / "meta.json").read_text())
        by_opp.setdefault(mt.get("opp_char"), []).append(p)
    pairs = [(o, ps) for o, ps in by_opp.items() if len(ps) >= 4][:2]
    if len(pairs) < 2:
        print(f"skip the exam_check checks: need two opponents with 4+ runs from 12-07 04:00-05:59 under {a.runs}")
    else:
        e = tmp / "e"
        code = e / "code_f"
        (code / "tools" / "analysis").mkdir(parents=True)
        shutil.copy2(ROOT / "tools" / "analysis" / "exam_report.py", code / "tools" / "analysis")
        shutil.copytree(ROOT / "mkx", code / "mkx", ignore=shutil.ignore_patterns("__pycache__"))
        (code / "data" / "moves").mkdir(parents=True)
        shutil.copy2(ROOT / "data" / "moves" / "mkx_moves.json", code / "data" / "moves")
        runs = e / "data" / "runs"
        stamps = ["1207_0600", "1207_1800", "1208_0600", "1208_1800"]
        for oi, (o, ps) in enumerate(pairs):
            for k, (stamp, p) in enumerate(zip(stamps, ps)):
                q = runs / f"{stamp[:4]}_{stamp[5:]}{oi:02d}_t_exam_s2"
                shutil.copytree(p, q)
                mt = json.loads((q / "meta.json").read_text())
                mt["weights"] = f"data/net_snaps/exam_t_s2_{stamp}.npz"
                (q / "meta.json").write_text(json.dumps(mt))
                rows = [json.loads(x) for x in (q / "curve.jsonl").read_text().splitlines() if x.strip()]
                for row in rows:
                    row.update(eps=0, step=1000 * (k + 1), minutes=1.0, dealt_per_min=1.0, taken_per_min=1.0)
                    if oi == 0 and k > 1:      # the first opponent falls from 50% to 20% share in exams 3 and 4
                        row.update(dealt_per_min=0.25)
                (q / "curve.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        cancels = e / "scancel.txt"
        script(e / "env" / "bin" / "python", f'exec "{posix(Path(sys.executable))}" "$@"\n')
        script(e / "bin" / "squeue", 'echo "$FAKE_STATE"\n')
        script(e / "bin" / "scancel", f'echo "$*" >> "{posix(cancels)}"\n')
        ec = ROOT / "hamilton" / "exam_check.sh"
        path = str(e / "bin") + os.pathsep + os.environ.get("PATH", "")    # native form: Git Bash converts it
        env = {"MKX_ROOT": posix(e), "CODE": "code_f", "SERIES": "t_s2", "OLD": "111", "NEW": "222", "PATH": path}

        def check_run(name, state, want_cancel, want_said):
            cancels.unlink(missing_ok=True)
            r = run(ec, {**env, "FAKE_STATE": state})
            got = cancels.read_text().split() if cancels.exists() else []
            check(name, (r.returncode, got, want_said in r.stdout), (0, want_cancel, True))
            if want_said not in r.stdout:
                print(r.stdout[-1500:], r.stderr[-1500:])

        check_run("exam_check: a flagged matchup, the restart waiting -> the old learner ended", "PENDING", ["111"],
                  "flagged: ending learner 111, so restart 222 starts")
        check_run("exam_check: flagged, but the restart already running -> nothing cancelled", "RUNNING", [],
                  "restart 222 is not waiting (state: RUNNING): nothing cancelled")
        check_run("exam_check: flagged, the restart gone -> nothing cancelled", "", [],
                  "(state: not in the queue): nothing cancelled")
        for q in runs.glob("1208_18*"):               # three exams: nothing can be flagged yet
            shutil.rmtree(q)
        check_run("exam_check: nothing flagged -> nothing cancelled", "PENDING", [], "nothing flagged: nothing cancelled")
        env["SERIES"] = "nope"
        check_run("exam_check: the report fails (no such net) -> nothing cancelled", "PENDING", [],
                  "the report failed (exit 1): nothing cancelled")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)

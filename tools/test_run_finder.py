"""Checks for mkx.dataset.RunFinder (12-12): the learners' incremental replacement for find_runs' glob.

    python tools/test_run_finder.py"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx.dataset import RunFinder, find_runs  # noqa: E402

fails = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    fails += not ok


def run(root: Path, name: str, meta: bool = True) -> Path:
    d = root / name
    d.mkdir()
    if meta:
        (d / "meta.json").write_text("{}")
    return d


tmp = Path(tempfile.mkdtemp())
try:
    run(tmp, "1212_010000_a_s1")
    run(tmp, "1212_020000_b_s1")
    late = run(tmp, "1212_030000_c_s1", meta=False)          # meta.json not written yet
    (tmp / "notes.txt").write_text("not a run")
    f = RunFinder(tmp)
    got = f()
    check("finds the runs with meta.json, oldest first", [p.name for p in got] == ["1212_010000_a_s1", "1212_020000_b_s1"],
          str(got))
    check("same as find_runs", got == find_runs(tmp))
    (late / "meta.json").write_text("{}")
    got = f()
    check("a run picks up once its meta.json appears", [p.name for p in got][-1] == "1212_030000_c_s1", str(got))
    run(tmp, "1212_005959_early_s4")
    got = f()
    check("a new run lands in name order", got[0].name == "1212_005959_early_s4" and got == find_runs(tmp), str(got))
    check("a second call with nothing new returns the same list", f() == got)
    got.append(tmp / "x")
    check("the list returned is a copy", len(f()) == 4)
    check("a missing root gives an empty list", RunFinder(tmp / "missing")() == [])
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# on the real runs folder, when there is one: the same list, and the second call is cheap
real = Path(__file__).resolve().parents[1] / "data" / "runs"
if real.is_dir():
    f = RunFinder(real)
    t = time.time(); a = f(); t1 = time.time() - t
    t = time.time(); b = find_runs(real); t2 = time.time() - t
    t = time.time(); c = f(); t3 = time.time() - t
    check(f"data/runs: same {len(a)} runs as find_runs", a == b)
    check("data/runs: the next call is cheaper than a glob", t3 < t2,
          f"finder again {t3:.3f} s, glob {t2:.3f} s")
    print(f"     (first call {t1:.2f} s, glob {t2:.2f} s, next call {t3:.3f} s)")

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

"""12-10 --no-relaunch (his online game next to one copy: a copy launch takes the foreground from his game twice,
which pauses MKX): relaunch() closes the dead copy and leaves it dead instead of launching another; without the
flag it launches as before; the block loop stops on a copy left dead. No game needed.
    python tools/test_no_relaunch.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import train_copies as tc  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


class Launched(Exception):
    pass


killed, said = [], []
tc.kill_copy = lambda c: killed.append(c.pid)
tc.say = lambda m: said.append(m)
real_popen = tc.subprocess.Popen


def no_launch(*a, **k):
    raise Launched(a[0] if a else k)


tc.subprocess.Popen = no_launch
check("off by default", tc.NO_RELAUNCH is False)
c = tc.Copy(424242, 3, True)
check("a new copy is not left dead", c.left_dead is False)

tc.NO_RELAUNCH = True
r = tc.relaunch(c, "char_tremor_a")
check("--no-relaunch: relaunch() returns False", r is False)
check("--no-relaunch: the dead copy is closed once", killed == [424242], killed)
check("--no-relaunch: it is left dead", c.left_dead is True and c.state == "dead", (c.left_dead, c.state))
check("--no-relaunch: nothing launched, relaunch count unchanged", c.relaunches == 0)
check("--no-relaunch: it says so", any("not relaunching" in m for m in said), said)

tc.NO_RELAUNCH = False
killed.clear()
c2 = tc.Copy(434343, 99, True)          # slot 99: its launch log is a throwaway
try:
    tc.relaunch(c2, "char_tremor_a")
    launched = False
except Launched as e:
    launched = "launch_copy.py" in " ".join(map(str, e.args[0]))
check("without the flag: the copy is closed and launch_copy.py started as before",
      killed == [434343] and launched, (killed, launched))
check("without the flag: not marked left dead", c2.left_dead is False)
tc.subprocess.Popen = real_popen
(tc.COPIES / "launch_slot99.log").unlink(missing_ok=True)

src = (ROOT / "tools" / "train_copies.py").read_text(encoding="utf-8")
loop = src[src.index("    with open(COPIES / f\"train_slot{c.slot}.log\", \"a\") as log:"):]
check("the block loop stops on a copy left dead, before the relaunch limit",
      loop.index("if c.left_dead:\n                break") < loop.index("if c.relaunches > a.max_relaunches:"))
check("--no-relaunch flag sets NO_RELAUNCH in main",
      'ap.add_argument("--no-relaunch", action="store_true"' in src and "NO_RELAUNCH = a.no_relaunch" in src)
check("the check comes before anything is closed or launched",
      src.index("    if NO_RELAUNCH:\n") < src.index("    with _relaunch_lock:"))
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

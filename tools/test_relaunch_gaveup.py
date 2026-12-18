"""train_copies.relaunch stops waiting as soon as the launcher says it gave up (12-10).

The launcher (tools/launch_copy.py) stays alive after two dead fights, so the
controller used to wait out its full 300 s for every dead relaunch. A fake
launcher stands in for it here: no game, no Frida.

    python tools/test_relaunch_gaveup.py
"""
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import train_copies as T  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name + (f"  ({info})" if info and not ok else ""))
    fails += 0 if ok else 1


def run(fake_out: str, sleep_s: float = 60.0):
    """relaunch() with a fake launcher that prints FAKE_OUT and then stays alive."""
    calls = []
    real_popen = T.subprocess.Popen
    keep = (T.kill_copy, T.close_launched, T.attach_draw, T.say, T.COPIES)
    tmp = tempfile.mkdtemp()
    procs = []

    def fake_popen(args, **kw):
        code = f"import time; print({fake_out!r}, flush=True); time.sleep({sleep_s})"
        p = real_popen([sys.executable, "-c", code], **kw)
        procs.append(p)
        return p

    T.kill_copy = lambda c: calls.append(("kill", c.pid))
    T.close_launched = lambda text: calls.append(("close", text.strip()))
    T.attach_draw = lambda pid: calls.append(("draw", pid))
    T.say = lambda m: calls.append(("say", m))
    T.COPIES = Path(tmp)
    T.subprocess.Popen = fake_popen
    try:
        c = T.Copy(111, 7, True)
        t0 = time.time()
        ok = T.relaunch(c, "char_tremor_a:3")
        dt = time.time() - t0
    finally:
        T.subprocess.Popen = real_popen
        T.kill_copy, T.close_launched, T.attach_draw, T.say, T.COPIES = keep
        for p in procs:
            try:
                p.kill()
            except OSError:
                pass
    return ok, dt, c, calls, procs


# a dead launch: the launcher prints the give-up line and stays alive
ok, dt, c, calls, procs = run("[222] dead fight twice: giving up on this copy")
check("dead launch: relaunch returns False", ok is False)
check("dead launch: it stops within 10 s, not 300", dt < 10, f"{dt:.1f} s")
check("dead launch: the copy it started is closed", any(k == "close" for k, _ in calls))
check("dead launch: the launcher is killed", all(p.poll() is not None for p in procs))
check("dead launch: slot marked dead, pid unchanged", c.state == "dead" and c.pid == 111, f"{c.state} {c.pid}")
check("dead launch: no drawing control attached", not any(k == "draw" for k, _ in calls))

# a live launch: unchanged
ok, dt, c, calls, procs = run("[333] in the fight")
check("live launch: relaunch returns True", ok is True)
check("live launch: the new pid is taken", c.pid == 333, str(c.pid))
check("live launch: drawing control attached", ("draw", 333) in calls)
check("live launch: counted as a relaunch", c.relaunches == 1, str(c.relaunches))
check("live launch: the launcher is left running (it holds the hooks)", any(p.poll() is None for p in procs))

# the line it watches for is the launcher's own
src = (ROOT / "tools" / "launch_copy.py").read_text(encoding="utf-8")
check("the launcher prints the watched line", T.GAVE_UP in src)

print(f"\n{'all passed' if not fails else str(fails) + ' FAILED'}")
sys.exit(1 if fails else 0)

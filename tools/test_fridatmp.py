"""Checks for the full-disk fixes of 12-07 (C: filled with Frida's leftover agent
folders at 14:25 and 11 game copies piled up), no game needed:
- mkx/fridatmp.sweep: deletes frida-<32 hex> folders 10+ minutes old; leaves a
  folder whose x86_64\\frida-agent.dll is open or loaded by a live process (a real
  DLL loaded here) whole, a newer one, and anything not named exactly so; a
  partial folder (no agent) goes; a missing temp folder is no error
- tools/launch_copy.py: when Frida's setup fails after the game is spawned (attach
  or script load raising, as on the full disk), the spawned game is closed and
  'spawned: pid N' was logged first; when the setup works, nothing is closed and
  'copy started' follows
- tools/train_copies.py launched_pids / close_launched: both pid lines are read,
  and only processes named MK10.exe are closed

    python tools/test_fridatmp.py    (the venv python: tools/launch_copy.py needs frida)
"""
import contextlib
import ctypes
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mkx import fridatmp  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


def folder(tmp: Path, name: str, agent=True) -> Path:
    d = tmp / name
    for arch in ("x86", "x86_64", "arm64"):
        (d / arch).mkdir(parents=True)
        (d / arch / "dbghelp.dll").write_bytes(b"x" * 1000)
        if agent:
            (d / arch / "frida-agent.dll").write_bytes(b"x" * 5000)
    return d


H = "0123456789abcdef0123456789abcdef"
tmp = Path(tempfile.mkdtemp(prefix="fridatmp_"))
dummies = []
try:
    # ---- the sweep
    old = folder(tmp, "frida-" + H)
    partial = folder(tmp, "frida-" + H[::-1], agent=False)
    held = folder(tmp, "frida-" + "a" * 32)
    loaded = tmp / ("frida-" + "b" * 32)
    (loaded / "x86_64").mkdir(parents=True)
    shutil.copy2(r"C:\Windows\System32\version.dll", loaded / "x86_64" / "frida-agent.dll")
    odd = [folder(tmp, "frida-" + H[:31]), folder(tmp, "frida-" + "g" * 32), folder(tmp, "xfrida-" + H)]
    (tmp / ("frida-" + "c" * 32)).write_bytes(b"a file, not a folder")
    fh = open(held / "x86_64" / "frida-agent.dll", "rb")         # open without delete sharing
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.LoadLibraryW.restype = ctypes.c_void_p
    k32.FreeLibrary.argtypes = [ctypes.c_void_p]
    hmod = k32.LoadLibraryW(str(loaded / "x86_64" / "frida-agent.dll"))
    check("test setup: the DLL copy is loaded", bool(hmod), True)

    r = fridatmp.sweep(str(tmp))                                 # all made a moment ago
    check("sweep: folders newer than 10 minutes are left", (r["deleted"], r["young"], r["in_use"]), (0, 4, 0))
    r = fridatmp.sweep(str(tmp), now=time.time() + 3600)
    check("sweep an hour later: the old and the partial folder deleted, open + loaded left whole",
          (r["deleted"], r["in_use"], r["failed"], old.exists(), partial.exists()), (2, 2, 0, False, False))
    check("  bytes counted are the deleted folders'", r["bytes"], 3 * 6000 + 3 * 1000)
    check("  the in-use folders still have every file",
          (len(list(held.rglob("*.dll"))), (loaded / "x86_64" / "frida-agent.dll").exists()), (6, True))
    check("  names not exactly frida-<32 hex>, and a file, untouched",
          [p.exists() for p in odd] + [(tmp / ("frida-" + "c" * 32)).is_file()], [True, True, True, True])
    fh.close()
    k32.FreeLibrary(hmod)
    r = fridatmp.sweep(str(tmp), now=time.time() + 3600)
    check("once closed and unloaded, those two go too", (r["deleted"], r["in_use"], held.exists(), loaded.exists()),
          (2, 0, False, False))
    r = fridatmp.sweep(str(tmp / "missing"))
    check("a missing temp folder: nothing done, no error", (r["deleted"], r["failed"]), (0, 0))

    # ---- the launcher closes a game whose Frida setup failed
    import launch_copy as lc

    class Script:
        def __init__(self, fail):
            self.fail = fail

        def on(self, *a):
            pass

        def load(self):
            if self.fail == "load":
                raise RuntimeError("script load failed")

    class Session:
        def __init__(self, fail):
            self.fail = fail

        def create_script(self, src):
            return Script(self.fail)

        def on(self, what, cb):
            raise KeyboardInterrupt("stop the test here")       # the first thing after 'copy started'

    class Dev:
        def __init__(self, fail):
            self.fail, self.proc, self.killed = fail, None, []

        def spawn(self, argv, cwd=None):
            self.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            dummies.append(self.proc)
            return self.proc.pid

        def attach(self, pid):
            if self.fail == "attach":
                raise OSError(28, "No space left on device")
            return Session(self.fail)

        def resume(self, pid):
            pass

        def kill(self, pid):
            self.killed.append(pid)
            psutil.Process(pid).kill()

    def launch(fail):
        dev = Dev(fail)
        lc.frida.get_local_device = lambda: dev
        sys.argv = ["launch_copy.py", "--bare"]
        out = io.StringIO()
        err = None
        with contextlib.redirect_stdout(out):
            try:
                lc.main()
            except BaseException as e:      # noqa: BLE001  (the test stops main with KeyboardInterrupt)
                err = e
        try:
            dev.proc.wait(10)
        except subprocess.TimeoutExpired:
            pass
        return dev, out.getvalue(), err

    for fail in ("attach", "load"):
        dev, out, err = launch(fail)
        check(f"launcher, the {fail} fails: the error is raised, the spawned game closed, its pid logged first",
              (type(err).__name__ != "KeyboardInterrupt", dev.killed == [dev.proc.pid], dev.proc.poll() is not None,
               f"spawned: pid {dev.proc.pid}" in out, "copy started" in out), (True, True, True, True, False))
    dev, out, err = launch(None)
    alive = dev.proc.poll() is None
    check("launcher, setup works: nothing closed, 'spawned' then 'copy started' logged",
          (type(err).__name__, dev.killed, alive, out.find("spawned: pid") < out.find("copy started: pid") and
           out.find("spawned: pid") >= 0), ("KeyboardInterrupt", [], True, True))

    # ---- the watchdog reads both pid lines and closes only MK10.exe
    import train_copies as tc
    check("launched_pids: both lines, each pid once",
          (tc.launched_pids("spawned: pid 111\n[111] {'ready': 111}\ncopy started: pid 111; commands in x\n"),
           tc.launched_pids("spawned: pid 222\n"), tc.launched_pids("nothing\n")), ([111], [222], []))
    fake = tmp / "MK10.exe"
    shutil.copy2(r"C:\Windows\System32\PING.EXE", fake)
    game = subprocess.Popen([str(fake), "-n", "120", "127.0.0.1"], stdout=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    dummies += [game, other]
    closed = tc.close_launched(f"spawned: pid {game.pid}\nspawned: pid {other.pid}\n")
    try:
        game.wait(10)
    except subprocess.TimeoutExpired:
        pass
    check("close_launched: the MK10.exe closed, another process with a logged pid left alone",
          (closed, game.poll() is not None, other.poll() is None), ([game.pid], True, True))
finally:
    for p in dummies:
        with contextlib.suppress(Exception):
            p.kill()
    time.sleep(0.5)
    shutil.rmtree(tmp, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAILED")
raise SystemExit(1 if fails else 0)

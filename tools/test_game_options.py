"""Tests for mkx/game_options.py (12-06): a training copy's settings must not stay in the
player's options.ini. Temp files and a test-only lock name: the real
%APPDATA%\\MK10\\options.ini is never touched.
    "C:\\Program Files\\Python312\\python.exe" tools/test_game_options.py"""
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import game_options as go  # noqa: E402

fails = []


def ok(cond, what):
    print(("PASS  " if cond else "FAIL  ") + what)
    if not cond:
        fails.append(what)


def sub(text: str, key: str, val: str) -> str:
    """The ini text with one key's value changed (same layout)."""
    out = []
    for line in text.splitlines(keepends=True):
        k, eq, _ = line.partition("=")
        if eq and k.strip().lower() == key.lower():
            out.append(k + "=" + val + ("\n" if line.endswith("\n") else ""))
        else:
            out.append(line)
    return "".join(out)


def subs(text, **kv):
    for k, v in kv.items():
        text = sub(text, k, v)
    return text


big = (ROOT / "data" / "options_training.ini").read_text()
small = subs(big, ResolutionX="640", ResolutionY="360", ParticleDensity="0.000000", Antialiasing="OFF")
his = subs(small, ResolutionX="1280", ResolutionY="720")            # the player's settings since 12-06
ok(big != small != his and "ResolutionX" in big, "fixtures differ")

# 1. telling a copy's file ---------------------------------------------------------------
T = [big, small]
ok(go.looks_like_copy(big, T), "a training file is a copy's")
ok(go.looks_like_copy(subs(big, BenchmarkHash="12345", RefreshRate="60.000000"), T),
   "... also with the benchmark / refresh lines redone by the game")
ok(go.looks_like_copy(subs(small, ResolutionX="800", ResolutionY="600"), T),
   "640x360 written back as 800x600 is a copy's (seen 12-06)")
ok(not go.looks_like_copy(his, T), "his 1280x720 low file is not a copy's")
ok(not go.looks_like_copy(subs(big, MusicVolume="0.500000"), T), "a changed volume is not a copy's")
ok(not go.looks_like_copy(subs(big, WindowMode="VID_OPT_FULLSCREEN"), T), "fullscreen is not a copy's")
ok(not go.looks_like_copy(subs(small, ResolutionX="1024", ResolutionY="768"), T),
   "small quality at 1024x768 is not a copy's")

# 2. the guard -----------------------------------------------------------------------------
tmp = Path(tempfile.mkdtemp(prefix="mkx_opts_test_"))
data = tmp / "data"
data.mkdir()
(data / "options_training.ini").write_text(big)
(data / "options_training_small.ini").write_text(small)
opts, player = tmp / "MK10" / "options.ini", tmp / "copies" / "options_player.ini"
opts.parent.mkdir()
opts.write_text(his)
state = {"player": False}
logs = []
NAME = "Local\\mkx_options_test_" + uuid.uuid4().hex


def other_can_lock(timeout=0.1):
    """Can another thread (another launcher) take the lock? (takes it and frees it)"""
    import win32event
    got = []

    def run():
        h = win32event.CreateMutex(None, False, NAME)
        r = win32event.WaitForSingleObject(h, int(timeout * 1000))
        got.append(r in (win32event.WAIT_OBJECT_0, win32event.WAIT_ABANDONED))
        if got[0]:
            win32event.ReleaseMutex(h)
    t = threading.Thread(target=run)
    t.start()
    t.join()
    return got[0]


g = go.Guard(data / "options_training.ini", opts, player, data_dir=data,
             player_running=lambda: state["player"], mutex_name=NAME, log=logs.append)
g.before_launch()
ok(player.read_text() == his, "before the launch his settings are saved")
ok(opts.read_text() == big, "the training file is in place for the copy")
ok(not other_can_lock(), "the lock is held while the copy starts")
ok(g.check(now=1e9) is None and opts.read_text() == big, "no guard action before the copy has read it")
g.after_startup()
ok(opts.read_text() == his, "after the copy's start his settings are back")
ok(other_can_lock(), "the lock is free after the start")

now = [1000.0]


def check():
    now[0] += 3.0
    return g.check(now=now[0])


ok(check() is None and opts.read_text() == his, "nothing changed: nothing done")
opts.write_text(subs(small, ResolutionX="800", ResolutionY="600"))       # a copy writes it later
ok(check() is not None and opts.read_text() == his, "a copy's later write is undone")

state["player"] = True
check()                                                                  # his game seen running
mine = subs(his, ResolutionX="1600", ResolutionY="900")
opts.write_text(mine)                                                    # he changes it in his game
r = check()
ok(r is not None and "player" in r and player.read_text() == mine and opts.read_text() == mine,
   "his own change in his game is kept and saved as his")
his2 = mine
opts.write_text(big)                                                     # a copy writes while he plays
ok(check() is not None and opts.read_text() == his2, "a copy's write while he plays is undone")

state["player"] = False                                                  # he closes his game ...
check()
mine2 = subs(his2, MusicVolume="0.300000")
opts.write_text(mine2)                                                   # ... and it writes on the way out
ok(check() is not None and player.read_text() == mine2, "a write just after his game closed is his (grace)")
now[0] += 60.0
opts.write_text(subs(mine2, Bloom="true"))                               # nobody's game but copies now
ok(check() is not None and opts.read_text() == mine2, "with his game long closed, any write is undone")

# another launcher's copy is starting: hands off
import win32event  # noqa: E402
hold, held, free = win32event.CreateMutex(None, False, NAME), threading.Event(), threading.Event()


def holder():
    h = win32event.CreateMutex(None, False, NAME)
    win32event.WaitForSingleObject(h, 5000)
    held.set()
    free.wait(5)
    win32event.ReleaseMutex(h)


t = threading.Thread(target=holder)
t.start()
held.wait(5)
opts.write_text(big)                                                     # the other launcher's training file
ok(check() is None and opts.read_text() == big, "hands off while another launcher's copy starts")
free.set()
t.join()
ok(check() is not None and opts.read_text() == mine2, "after it, the guard puts his back")

# a launch over a copy's leftover file keeps his saved settings
opts.write_text(subs(small, ResolutionX="800", ResolutionY="600"))
g2 = go.Guard(data / "options_training.ini", opts, player, data_dir=data,
              player_running=lambda: False, mutex_name=NAME, log=logs.append)
g2.before_launch()
ok(player.read_text() == mine2, "a copy's leftover file is not saved as his")
g2.after_startup()
ok(opts.read_text() == mine2, "... and his comes back after the copy's start")
# a launcher that dies holding the lock leaves it free (abandoned)
dead = subprocess.run([sys.executable, "-c",
                       "import win32event,sys; h=win32event.CreateMutex(None,False,sys.argv[1]);"
                       "win32event.WaitForSingleObject(h,5000)", NAME], timeout=30)
ok(other_can_lock(1.0), "a launcher that died holding the lock leaves it free")

# 3. the full disk (12-07): a cut-short write left options.ini empty, the next launch saved
# the empty file as his, and every launch after it put the empty file back ---------------
ok(not go.usable(None) and not go.usable(b"") and not go.usable(b" \r\n\t")
   and not go.usable(b"garbage") and not go.usable(b"[Graphics]\nResolutionX=1280\n"),
   "missing, empty, blank, junk or half files are not usable")
ok(go.usable(his.encode()) and go.usable(big.encode()), "real settings files are usable")

f = tmp / "w" / "file.ini"
go._write(f, b"old")
ok(f.read_bytes() == b"old" and not list(f.parent.glob("*.tmp")), "_write writes, no temp file left")
real_fsync, real_replace, real_usage = go.os.fsync, go.os.replace, go.shutil.disk_usage


def full_disk(*a):
    raise OSError(28, "No space left on device")


go.os.fsync = full_disk
try:
    go._write(f, b"new")
    raised = False
except OSError:
    raised = True
go.os.fsync = real_fsync
ok(raised and f.read_bytes() == b"old" and not list(f.parent.glob("*.tmp")),
   "a write that fails on a full disk leaves the old file whole (and no temp file)")
go.os.replace = full_disk
try:
    go._write(f, b"new")
    raised = False
except OSError:
    raised = True
go.os.replace = real_replace
ok(raised and f.read_bytes() == b"old" and not list(f.parent.glob("*.tmp")),
   "... also when the swap itself fails")
tries = [0]


def held(*a):
    tries[0] += 1
    raise PermissionError(13, "in use")


real_sleep = go.time.sleep
go.os.replace, go.time.sleep = held, (lambda s: None)
go._write(f, b"held")
ok(tries[0] == 10 and f.read_bytes() == b"held" and not list(f.parent.glob("*.tmp")),
   "a file the game keeps open: 10 tries, then written in place (there is room)")
go.shutil.disk_usage = lambda p: type("U", (), {"free": 0})()
try:
    go._write(f, b"no room")
    raised = False
except OSError:
    raised = True
go.os.replace, go.shutil.disk_usage = real_replace, real_usage
go.time.sleep = real_sleep
ok(raised and f.read_bytes() == b"held", "... but not in place on a full disk")

opts.write_bytes(b"")                                                    # left empty by the full disk
player.write_text(mine2)
logs.clear()
g3 = go.Guard(data / "options_training.ini", opts, player, data_dir=data,
              player_running=lambda: False, mutex_name=NAME, log=logs.append)
g3.before_launch()
ok(player.read_text() == mine2 and any("empty or broken" in s for s in logs),
   "an empty options.ini is not saved as his (12-07)")
g3.after_startup()
ok(opts.read_text() == mine2, "... and his comes back after the copy's start")

player.write_bytes(b"")                                                  # his file already emptied
opts.write_text(big)                                                     # and a copy's file in place
logs.clear()
g4 = go.Guard(data / "options_training.ini", opts, player, data_dir=data,
              player_running=lambda: False, mutex_name=NAME, log=logs.append)
g4.before_launch()
ok(any("will not be put back" in s for s in logs), "an empty player file is reported at the launch")
g4.after_startup()
ok(opts.read_text() == big and any("empty or broken" in s for s in logs),
   "an empty player file is not put back: the training file stays (12-07 put an empty one back)")

player.write_text(mine2)
g4.startup_done, g4._last = True, None
opts.write_bytes(b"")
r = g4.check(now=5000.0)
ok(r is not None and "empty or broken" in r and opts.read_text() == mine2,
   "an options.ini emptied later gets his settings back")
player.write_bytes(b"")
opts.write_text(big)
ok(g4.check(now=5010.0) is None and opts.read_text() == big and player.read_bytes() == b"",
   "with his file empty, a copy's write is left alone (nothing good to put back)")
g4.player_running = lambda: True
g4.check(now=5020.0)                                                    # his game seen running
opts.write_text(mine)
r = g4.check(now=5030.0)
ok(r is not None and player.read_text() == mine, "... and a change he makes in his game repairs his file")

real_opts, real_player = go.OPTIONS, go.PLAYER
go.OPTIONS, go.PLAYER = tmp / "cli" / "options.ini", tmp / "cli" / "options_player.ini"
go.OPTIONS.parent.mkdir()
go.OPTIONS.write_text(his)
go.PLAYER.write_bytes(b"")
ok(go.main(["restore"]) == 1 and go.OPTIONS.read_text() == his, "'restore' refuses an empty player file")
go.OPTIONS.write_bytes(b"")
go.PLAYER.write_text(his)
ok(go.main(["save"]) == 1 and go.PLAYER.read_text() == his, "'save' refuses an empty options.ini")
go.OPTIONS, go.PLAYER = real_opts, real_player

# 4. the launcher still starts (argument parsing and imports only; no game is started)
r = subprocess.run([sys.executable, str(ROOT / "tools" / "launch_copy.py"), "--help"],
                   capture_output=True, text=True, timeout=60)
ok(r.returncode == 0 and "--options" in r.stdout, "launch_copy.py --help runs")
src = (ROOT / "tools" / "launch_copy.py").read_text()
ok("shutil.copy(ROOT / a.options" not in src and "guard.before_launch()" in src
   and "guard.after_startup()" in src and "guard.check()" in src, "the launcher uses the guard")

print("\n" + ("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)

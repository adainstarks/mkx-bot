"""The player's own MKX settings next to the training copies' (12-06).

Every MK10.exe on this PC reads and writes the same %APPDATA%\\MK10\\options.ini.
A training copy needs its settings there when it starts (tools/launch_copy.py
--options data/options_training.ini), and the game writes the file again later
in a run (12-06: his game rewrote it 2 minutes after start; a copy started at
640x360 had written back 800x600). Before this module every copy launch left
the player's own game starting with the copies' settings (its window came up at
800x600). Now the player's settings are kept in data/copies/options_player.ini and put
back:
  * once the copy has read its training file (its window is up),
  * after any later write a copy makes while its launcher runs,
  * by hand: python -m mkx.game_options restore   (e.g. before starting his game).
Changes he makes in his own game are kept: a write made while his game runs (or
just closed), that is not a copy's file, is copied into the player file.

12-07: every write swaps in a whole new file (a write cut short by the full disk had
left options.ini empty), and an empty or broken file is never saved as his or put back.

One launcher at a time holds the named mutex from putting its training file in
place until its copy has read it; the other launchers' guards do nothing while
it is held. A launcher that dies holding it leaves it abandoned, which counts
as free.
    python -m mkx.game_options status | save | restore
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = Path.home() / "AppData" / "Roaming" / "MK10" / "options.ini"
PLAYER = ROOT / "data" / "copies" / "options_player.ini"
MUTEX_NAME = "Local\\mkx_options_ini"
# lines the game redoes by itself (refresh rate, benchmark): left out when telling a copy's file
VOLATILE = {"refreshrate", "uratenumerator", "uratedenominator", "benchmarkresult", "benchmarkhash"}
RES = ("resolutionx", "resolutiony")
PLAYER_GRACE_S = 15.0       # a write this soon after his game was seen running may be his game's


def parse(text: str) -> dict:
    """options.ini -> {(section, key): value}, lower-case names."""
    out, sec = {}, ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("[") and s.endswith("]"):
            sec = s[1:-1].strip().lower()
            continue
        k, eq, v = s.partition("=")
        if eq:
            out[(sec, k.strip().lower())] = v.strip()
    return out


def looks_like_copy(text: str, trainings: list[str]) -> bool:
    """Is this a file a training copy left: one of the training files, maybe as the game
    wrote it back (refresh rate / benchmark lines redone, a resolution under 800x600 raised
    to 800x600 - seen 12-06 with 640x360)?"""
    a = parse(text)
    skip = {("graphics", k) for k in VOLATILE | set(RES)}
    ra = tuple(a.get(("graphics", k)) for k in RES)
    for t_text in trainings:
        t = parse(t_text)
        if any(a.get(k) != t.get(k) for k in (set(a) | set(t)) - skip):
            continue
        rt = tuple(t.get(("graphics", k)) for k in RES)
        if ra == rt:
            return True
        try:
            small = int(rt[0]) < 800 or int(rt[1]) < 600
        except (TypeError, ValueError):
            small = False
        if small and ra == ("800", "600"):
            return True
    return False


def training_texts(data_dir: Path = ROOT / "data", extra: Path | None = None) -> list[str]:
    paths = sorted(Path(data_dir).glob("options_training*.ini")) + ([Path(extra)] if extra else [])
    out = []
    for p in paths:
        try:
            t = p.read_bytes().decode("utf-8", "replace")
        except OSError:
            continue
        if t not in out:
            out.append(t)
    return out


def player_games(exclude=frozenset()) -> list[int]:
    """MK10.exe processes that are not training copies (the copies run with -nostartupmovies;
    his Steam game never has it)."""
    import psutil
    out = []
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() != "mk10.exe" or p.pid in exclude:
            continue
        try:
            cmd = " ".join(p.cmdline()).lower()
        except (psutil.Error, OSError):    # OSError: Wine's system processes (Hamilton)
            continue
        if "-nostartupmovies" not in cmd:
            out.append(p.pid)
    return out


def _read(p: Path) -> bytes | None:
    try:
        return Path(p).read_bytes()
    except OSError:
        return None


def usable(data: bytes | None) -> bool:
    """A real settings file: there, not empty, with its [Graphics] resolution. 12-07: on
    the full disk a write left options.ini empty, the next launch saved that empty file
    as his, and every launch after it put the empty file back. An unusable file is never
    saved as his and never put back."""
    if not data or not data.strip():
        return False
    p = parse(_text(data))
    return bool(p.get(("graphics", "resolutionx"))) and bool(p.get(("graphics", "resolutiony")))


def _write(p: Path, data: bytes) -> None:
    """Write a file next to it and swap it in (os.replace), so a write that fails part way
    (12-07: the disk was full) leaves the old file whole instead of empty. A few tries:
    the game may have the file open for a moment. If it stays open, write in place as
    before, but only with room on the disk for it."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for i in range(10):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                time.sleep(0.2)
        if shutil.disk_usage(p.parent).free < len(data) + 2**20:
            raise OSError(28, f"no room to write {p} in place")
        p.write_bytes(data)
    finally:
        try:
            tmp.unlink()            # still there only if the swap did not happen
        except OSError:
            pass


def _mtime(p: Path):
    try:
        return Path(p).stat().st_mtime_ns
    except OSError:
        return None


def _text(b: bytes | None) -> str:
    return (b or b"").decode("utf-8", "replace")


class Guard:
    """One launcher's side: before_launch() (training file in place, lock held),
    after_startup() (his file back, lock free), then check() every loop."""

    def __init__(self, training: Path, options: Path = OPTIONS, player: Path = PLAYER,
                 data_dir: Path | None = None, player_running=None, mutex_name: str = MUTEX_NAME,
                 log=print):
        self.training = Path(training)
        self.options, self.player = Path(options), Path(player)
        self.trainings = training_texts(data_dir or self.training.parent, self.training)
        self.exclude: set[int] = set()          # this launcher's own copy
        self.player_running = player_running or (lambda: bool(player_games(self.exclude)))
        self.mutex_name = mutex_name
        self.log = log
        self._mutex = None
        self._last = None                       # options.ini mtime last looked at
        self._player_seen = -1e18               # last time his game was seen running
        self._next = 0.0
        self.startup_done = False

    # the lock -------------------------------------------------------------------------
    def acquire(self, timeout_s: float) -> bool:
        import win32event
        if self._mutex is None:
            self._mutex = win32event.CreateMutex(None, False, self.mutex_name)
        r = win32event.WaitForSingleObject(self._mutex, int(timeout_s * 1000))
        return r in (win32event.WAIT_OBJECT_0, win32event.WAIT_ABANDONED)

    def release(self) -> None:
        import win32event
        try:
            win32event.ReleaseMutex(self._mutex)
        except Exception:
            pass

    def _is_copy(self, data: bytes) -> bool:
        return looks_like_copy(_text(data), self.trainings)

    # the launch -----------------------------------------------------------------------
    def before_launch(self, wait_s: float = 240.0) -> None:
        if not self.acquire(wait_s):
            self.log("options: another launcher kept the settings lock for 4 minutes; going on")
        cur, his = _read(self.options), _read(self.player)
        if cur is not None and cur != his:
            if not usable(cur):
                self.log("options: the settings file is empty or broken; not saved as the player's")
            elif self._is_copy(cur):
                self.log("options: the settings file is a copy's; the player's settings stay as saved")
            else:
                _write(self.player, cur)
                his = cur
                self.log(f"options: saved the player's settings to {self.player}")
        elif cur is None and his is None:
            self.log("options: no player settings known (no options.ini, nothing saved)")
        if his is not None and not usable(his):
            self.log(f"options: the saved player file {self.player} is empty or broken; it will not be put back")
        _write(self.options, self.training.read_bytes())
        self._last = _mtime(self.options)

    def after_startup(self) -> None:
        """The copy has read its training file: put his back and free the lock."""
        if self.startup_done:
            return
        try:
            his = _read(self.player)
            if usable(his):
                _write(self.options, his)
                self.log("options: the player's settings are back in place")
            elif his is not None:
                self.log(f"options: the saved player file {self.player} is empty or broken; "
                         "the training file stays in options.ini")
            else:
                self.log(f"options: nothing saved in {self.player}; the training file stays")
            self._last = _mtime(self.options)
        finally:
            self.startup_done = True
            self.release()

    def check(self, now: float | None = None, force: bool = False) -> str | None:
        """Put his settings back after a copy's write; keep a change he made in his game.
        At most every 2 s (force: now); does nothing while another launcher's copy is starting."""
        now = time.time() if now is None else now
        if not self.startup_done or (now < self._next and not force):
            return None
        self._next = now + 2.0
        try:
            if self.player_running():
                self._player_seen = now
        except Exception:
            pass
        m = _mtime(self.options)
        if m is None or m == self._last:
            return None
        if not self.acquire(0):
            return None
        try:
            cur, his = _read(self.options), _read(self.player)
            if cur is None or cur == his:
                self._last = _mtime(self.options)
                return None
            his_ok = usable(his)
            if not usable(cur):
                if not his_ok:
                    self._last = _mtime(self.options)
                    return None
                _write(self.options, his)
                what = "the settings file was empty or broken: the player's are back"
            elif self._is_copy(cur) or now - self._player_seen > PLAYER_GRACE_S:
                if not his_ok:          # nothing good to put back: leave it
                    self._last = _mtime(self.options)
                    return None
                _write(self.options, his)
                what = "a copy wrote the settings file: the player's are back"
            else:
                _write(self.player, cur)
                what = "the player changed his settings in his game: saved them as his"
            self._last = _mtime(self.options)
            self.log("options: " + what)
            return what
        finally:
            self.release()


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    trainings = training_texts()
    cur, his = _read(OPTIONS), _read(PLAYER)
    if cmd == "save":
        if cur is None:
            print("no options.ini to save")
            return 1
        if not usable(cur):
            print("options.ini is empty or broken; not saved")
            return 1
        if looks_like_copy(_text(cur), trainings):
            print("options.ini is a training copy's file; not saved (use 'save --force' to save it anyway)")
            if "--force" not in argv:
                return 1
        _write(PLAYER, cur)
        print(f"saved options.ini as the player's settings ({PLAYER})")
        return 0
    if cmd == "restore":
        if his is None:
            print(f"nothing saved in {PLAYER}")
            return 1
        if not usable(his):
            print(f"{PLAYER} is empty or broken; not put back (backups: data/backups/his_options_*)")
            return 1
        g = Guard(ROOT / "data" / "options_training.ini", log=print)
        if not g.acquire(60):
            print("a copy is starting and kept the lock for 60 s; try again")
            return 1
        try:
            if cur == his:
                print("options.ini already has the player's settings")
            else:
                _write(OPTIONS, his)
                print("put the player's settings back in options.ini")
        finally:
            g.release()
        return 0
    state = ("missing" if cur is None else "empty or broken" if not usable(cur)
             else "the player's settings" if cur == his
             else "a training copy's file" if looks_like_copy(_text(cur), trainings)
             else "not the saved player's file (his game may have changed it)")
    p = parse(_text(cur))
    pf = "missing" if his is None else "saved" if usable(his) else "EMPTY OR BROKEN"
    print(f"options.ini: {state}; {p.get(('graphics', 'resolutionx'))}x{p.get(('graphics', 'resolutiony'))} "
          f"{p.get(('graphics', 'windowmode'))}; player file {pf} ({PLAYER})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

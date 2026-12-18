"""Keep Hamilton's learners fed: upload new recordings (data/runs, data/human_runs) and bring the
learners' weights back, over the shared ssh connection (_private/hsh: no logins, ever; if the
connection is down he runs `hamilton-up`).

    python tools/hamilton_sync.py --name hellfire_h6m,hellfire_v2r,hellfire_x1   (loop: runs up, the nets back)
    python tools/hamilton_sync.py --name hellfire_v2r --pull-only                (nets back only)
    python tools/hamilton_sync.py --name ... --once [--dry-run]                  (one round; --dry-run sends nothing)
    stop it between two Hamilton commands: create data/copies/STOP_SYNC (removed as the tool exits)

Remote layout: /projects/was4g/mkx/data/{runs,human_runs}/<run>/<file> (flat run folders), weights in
/projects/was4g/mkx/weights/<name>/latest.npz -> local weights/<name>/latest.npz (train.py --weights
weights/<name>/latest.npz reloads it when it changes). Files changed in the last 3 s wait for the next
round; uploads land in a staging folder and are moved into place (a new run folder whole), so a learner
never reads half a file. Downloaded weights are loaded once before they replace the local file.

12-14 rewrite, after the shared link dropped at 12:24 following 20 minutes of sync timeouts:
- This tool never kills an hsh client. hsh's header: killing a client while its remote command still runs
  can crash the shared master. Every remote command limits itself (`timeout N` on Hamilton); a call that
  runs long is waited for, with a note every 5 minutes, and a slow round makes the next one wait as long.
- One process for every net, one Hamilton command at a time (it was three processes, each every 15 s).
- No full listing of the remote runs (it listed 16,500 folders, about 100,000 files, on NFS every round).
  At start: the run folder names (one listing) and the files of the folders that changed since the last
  good round (at least the last 24 h); after that the tool keeps its own record of what Hamilton holds and
  sends what changed here.
- Uploads in batches of at most --batch-mb; each net pulled at most once every --pull-min seconds, and
  at least 10 times its last pull's length apart (13:2x: data comes down the link at about 0.2 MB/s
  while it goes up at 3.4, so v2r's 20 MB takes 100 s; at 12:04 the old tool killed that pull at 150 s).
  A failed pull waits like a good one and does not fail the round.
- One copy at a time (data/copies/sync.lock).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HSH = r"C:\Users\adain\OneDrive\Desktop\AGAI\_private\hsh"
BASH = r"C:\Program Files\Git\bin\bash.exe"
REMOTE = "/projects/was4g/mkx"
FOLDERS = ("runs", "human_runs")
SUFFIXES = (".npz", ".json", ".jsonl")
STABLE_S = 3.0              # a file changed this recently is still being written: next round
ACTIVE_S = 2 * 3600         # a folder with a file this new is looked at every round
FULL_EVERY_S = 600.0        # every folder here is looked at this often (a late edit to an old run; Windows'
                            # folder times in a parent listing lag, so they are not relied on)
WINDOW_S = 24 * 3600        # at start, folders changed this recently (or since the last good round) are compared file by file
CHUNK = 200                 # run folders per remote size listing
NOTE_EVERY_S = 300.0
SAFE = re.compile(r"^[A-Za-z0-9_.@+-]+$")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def copies_dir() -> Path:
    return ROOT / "data" / "copies"


def client_argv(cmd: str) -> list[str]:
    return [BASH, HSH, cmd]


def hsh(cmd: str, data: bytes | None = None, what: str = "") -> bytes:
    """Run cmd on Hamilton and wait for it however long it takes: the client is never killed (module
    note). cmd must limit itself on the remote side (`timeout N ...`)."""
    p = subprocess.Popen(client_argv(cmd), stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    done = threading.Event()
    t0 = time.time()

    def note() -> None:
        while not done.wait(NOTE_EVERY_S):
            log(f"still waiting on Hamilton ({(time.time() - t0) / 60:.0f} min): {what or cmd[:80]}")

    threading.Thread(target=note, daemon=True).start()
    try:
        out, err = p.communicate(data)
    finally:
        done.set()
    if p.returncode != 0:
        raise RuntimeError(f"hsh failed ({p.returncode}) on {what or cmd[:60]}: "
                           f"{err.decode(errors='replace').strip()[:300]}")
    return out


# ---------------------------------------------------------------- Hamilton side (each one command)

def remote_folders(clean: bool = True) -> set[str]:
    """'runs/<run>' names on Hamilton: one readdir per root, nothing inside the folders is read. With
    clean, also clears staging folders that an interrupted upload left behind (older than an hour)."""
    tidy = "find .incoming -mindepth 1 -maxdepth 1 -mmin +60 -exec rm -rf {} + 2>/dev/null; " if clean else ""
    cmd = (f"timeout 120 bash -c 'cd {REMOTE}/data || exit 3; {tidy}"
           f"for d in {' '.join(FOLDERS)}; do ls -1 -f \"$d\" 2>/dev/null | sed \"s|^|$d/|\"; done; echo @@end'")
    text = hsh(cmd, what="run folder names").decode(errors="replace")
    if "@@end" not in text:
        raise RuntimeError("folder listing cut short")
    return {line for line in text.splitlines()
            if "/" in line and not line.endswith(("/.", "/.."))}


def remote_sizes(folders: list[str]) -> dict[str, dict[str, int]]:
    """{folder: {file: size}} on Hamilton for these folders only, CHUNK folders a command."""
    out: dict[str, dict[str, int]] = {f: {} for f in folders}
    folders = [f for f in folders if f]
    for i in range(0, len(folders), CHUNK):
        chunk = folders[i:i + CHUNK]
        cmd = (f"timeout 120 bash -c 'cd {REMOTE}/data || exit 3; "
               "find $(cat) -maxdepth 1 -type f -printf \"%p\\t%s\\n\" 2>/dev/null; echo @@end'")
        text = hsh(cmd, data=("\n".join(chunk) + "\n").encode(),
                   what=f"file sizes of {len(chunk)} run folders").decode(errors="replace")
        if "@@end" not in text:
            raise RuntimeError("size listing cut short")
        for line in text.splitlines():
            if "\t" in line:
                path, size = line.rsplit("\t", 1)
                folder, _, name = path.rpartition("/")
                if folder in out:
                    out[folder][name] = int(size)
    return out


def remote_status(names: list[str]) -> dict[str, tuple[float, str]]:
    """{name: (latest.npz mtime or 0, last learner_log line)} for every net, one command."""
    cmd = (f"timeout 60 bash -c 'cd {REMOTE}/weights || exit 3; for n in {' '.join(names)}; do "
           "stat -c %Y \"$n/latest.npz\" 2>/dev/null || echo 0; tail -n 1 \"$n/learner_log.jsonl\" 2>/dev/null; "
           "echo; echo @@; done'")
    text = hsh(cmd, what="weights status").decode(errors="replace")
    blocks = text.split("@@\n")
    if len(blocks) < len(names) + 1:
        raise RuntimeError("status cut short")
    out = {}
    for name, block in zip(names, blocks):
        lines = [ln for ln in block.splitlines() if ln.strip()]
        try:
            mtime = float(lines[0]) if lines else 0.0
        except ValueError:
            mtime = 0.0
        out[name] = (mtime, lines[1] if len(lines) > 1 else "")
    return out


def upload(paths: list[str]) -> int:
    """Send these files ('runs/<run>/<file>') in one tar; a run folder new to Hamilton is moved into
    place whole, files of a folder it has are moved in one by one. Raises unless Hamilton confirms."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for rel in paths:
            try:
                tar.add(ROOT / "data" / rel, arcname=rel)
            except FileNotFoundError:
                pass
    stage = f"{REMOTE}/data/.incoming/{os.getpid()}_{int(time.time() * 1000)}"
    dest = f"{REMOTE}/data"
    cmd = (f"timeout 600 bash -c 'mkdir -p {stage} && tar xf - -C {stage} && cd {stage} || exit 3; "
           "for d in */*; do [ -d \"$d\" ] || continue; "
           f"if [ ! -e \"{dest}/$d\" ]; then mkdir -p \"{dest}/$(dirname \"$d\")\" && mv \"$d\" \"{dest}/$d\" || exit 4; "
           f"else for f in \"$d\"/*; do [ -f \"$f\" ] || continue; mv -f \"$f\" \"{dest}/$f\" || exit 5; done; fi; done; "
           f"cd / && rm -rf {stage} && echo @@ok'")
    text = hsh(cmd, data=buf.getvalue(), what=f"upload of {len(paths)} files").decode(errors="replace")
    if "@@ok" not in text:
        raise RuntimeError("upload not confirmed")
    return len(buf.getvalue())


def download_weights(name: str) -> bool:
    data = hsh(f"timeout 600 cat {REMOTE}/weights/{name}/latest.npz", what=f"pull of {name}")
    try:
        with np.load(io.BytesIO(data)) as w:
            if "ensemble" not in w.files:
                return False
    except Exception:
        return False                     # caught mid-write: next round
    out = ROOT / "weights" / name / "latest.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".npz.part")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return True


# ---------------------------------------------------------------- this PC's side

def local_folders() -> dict[str, float]:
    """{'runs/<run>': folder mtime} for every run folder here (one directory listing per root)."""
    out = {}
    for root in FOLDERS:
        base = ROOT / "data" / root
        if not base.is_dir():
            continue
        with os.scandir(base) as it:
            for e in it:
                if e.is_dir():
                    out[f"{root}/{e.name}"] = e.stat().st_mtime
    return out


def scan_folder(folder: str, now: float) -> tuple[dict[str, int], float]:
    """({file: size} of the folder's settled files, newest mtime of any of its files)."""
    files: dict[str, int] = {}
    newest = 0.0
    try:
        with os.scandir(ROOT / "data" / folder) as it:
            for e in it:
                if not e.name.endswith(SUFFIXES) or not e.is_file():
                    continue
                st = e.stat()
                newest = max(newest, st.st_mtime)
                if now - st.st_mtime > STABLE_S:
                    files[e.name] = st.st_size
    except FileNotFoundError:
        pass
    return files, newest


def state_path() -> Path:
    return copies_dir() / "sync_state.json"


def load_state() -> dict:
    try:
        return json.loads(state_path().read_text())
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.part")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, p)


def single_instance():
    """Hold data/copies/sync.lock for the life of the process; a second copy of the tool exits."""
    p = copies_dir() / "sync.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_RDWR | os.O_CREAT)
    try:
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except ImportError:
        import fcntl
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise SystemExit("another hamilton_sync is running (data/copies/sync.lock): not starting")
    except OSError:
        os.close(fd)
        raise SystemExit("another hamilton_sync is running (data/copies/sync.lock): not starting")
    return fd


class Sync:
    def __init__(self, names: list[str], send: bool = True, pull_min: float = 300.0,
                 batch_bytes: int = 8_000_000, dry_run: bool = False):
        self.names = names
        self.send = send
        self.pull_min = pull_min
        self.batch_bytes = batch_bytes
        self.dry_run = dry_run
        self.known: dict[str, dict[str, int]] = {}         # what Hamilton holds: folder -> {file: size}
        self.watch: dict[str, tuple[float, float]] = {}    # folder -> (folder mtime, newest file) at its last look
        self.pending: set[str] = set()                    # folders to look at every round until they match
        self.last_full = 0.0
        self.ready = False
        self.sent_files = 0
        self.seen_mtime = {n: 0.0 for n in names}
        self.last_pull = {n: 0.0 for n in names}
        self.wait = {n: pull_min for n in names}         # seconds before the next pull of this net

    def start(self) -> None:
        """What does Hamilton hold? Folder names, and file sizes only for the folders that changed lately."""
        now = time.time()
        remote = remote_folders(clean=not self.dry_run)
        local = local_folders()
        since = min(now - WINDOW_S, float(load_state().get("last_ok", now)) - 3600.0)
        compare = []
        known: dict[str, dict[str, int]] = {}
        watch: dict[str, tuple[float, float]] = {}
        for folder, fmtime in local.items():
            files, newest = scan_folder(folder, now)
            watch[folder] = (fmtime, newest)
            if folder not in remote:
                known[folder] = {}                           # new to Hamilton: everything goes
            elif max(newest, fmtime) < since:
                known[folder] = dict(files)                  # settled long before the last good round
            elif SAFE.match(folder.split("/", 1)[1]):
                compare.append(folder)
            else:
                known[folder] = {}                           # odd name: send it again rather than list it
        known.update(remote_sizes(sorted(compare)))
        self.pending = {f for f in local if f not in remote} | set(compare)
        self.known, self.watch, self.ready = known, watch, True
        self.last_full = now
        log(f"start: {len(local)} run folders here, {len(remote)} on Hamilton, "
            f"{sum(1 for f in local if f not in remote)} new to it, {len(compare)} compared file by file")

    def changed(self, now: float) -> dict[str, dict[str, int]]:
        """{folder: {file: size}} that Hamilton lacks: new, pending, active or touched folders every round,
        every folder every FULL_EVERY_S."""
        full = now - self.last_full >= FULL_EVERY_S
        if full:
            self.last_full = now
        todo: dict[str, dict[str, int]] = {}
        for folder, fmtime in local_folders().items():
            prev = self.watch.get(folder)
            if not (full or folder not in self.known or folder in self.pending or prev is None
                    or fmtime != prev[0] or now - prev[1] < ACTIVE_S):
                continue
            files, newest = scan_folder(folder, now)
            self.watch[folder] = (fmtime, max(newest, prev[1] if prev else 0.0))
            have = self.known.setdefault(folder, {})
            diff = {name: size for name, size in files.items() if have.get(name) != size}
            if diff:
                todo[folder] = diff
            else:
                self.pending.discard(folder)
        return todo

    def push(self, todo: dict[str, dict[str, int]]) -> None:
        """Upload in batches of whole folders (a folder bigger than a batch goes alone)."""
        batches: list[dict[str, dict[str, int]]] = []
        cur: dict[str, dict[str, int]] = {}
        cur_bytes = 0
        for folder in sorted(todo):
            size = sum(todo[folder].values())
            if cur and cur_bytes + size > self.batch_bytes:
                batches.append(cur)
                cur, cur_bytes = {}, 0
            cur[folder] = todo[folder]
            cur_bytes += size
        if cur:
            batches.append(cur)
        for batch in batches:
            paths = [f"{folder}/{name}" for folder in batch for name in sorted(batch[folder])]
            if self.dry_run:
                log(f"would send {len(paths)} files ({sum(sum(v.values()) for v in batch.values()) / 1e6:.1f} MB)")
                continue
            t0 = time.time()
            n = upload(paths)
            for folder, files in batch.items():
                self.known.setdefault(folder, {}).update(files)
                self.pending.discard(folder)
            self.sent_files += len(paths)
            log(f"sent {len(paths)} files ({n / 1e6:.1f} MB in {time.time() - t0:.0f} s)")

    def pull(self, status: dict[str, tuple[float, str]], now: float) -> None:
        for name in self.names:
            mtime, last = status[name]
            if not mtime or mtime == self.seen_mtime[name] or now - self.last_pull[name] < self.wait[name]:
                continue
            if self.dry_run:
                log(f"would pull weights/{name}/latest.npz")
                self.seen_mtime[name] = mtime
                continue
            t0 = time.time()
            try:
                ok = download_weights(name)
            except Exception as e:           # the link or the remote time limit: wait like after a pull
                ok = False
                log(f"pull of {name} failed: {e}")
            took = time.time() - t0
            self.last_pull[name] = time.time()
            self.wait[name] = max(self.pull_min, 10.0 * took)
            if ok:
                self.seen_mtime[name] = mtime
                step = ""
                try:
                    rec = json.loads(last)
                    step = (f" (learner: {rec.get('updates')} updates, "
                            f"{rec.get('data', rec.get('decisions'))} decisions)")
                except ValueError:
                    pass
                log(f"weights/{name}/latest.npz updated{step} in {took:.0f} s")

    def round(self) -> None:
        now = time.time()
        if self.send and not self.ready:
            self.start()
        status = remote_status(self.names)
        if self.send:
            todo = self.changed(now)
            if todo:
                self.push(todo)
        self.pull(status, now)
        if not self.dry_run:
            save_state({"last_ok": now})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="weights name(s) under weights/, comma-separated")
    ap.add_argument("--every", type=float, default=60.0, help="seconds between rounds (a slow round waits as long)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="look, say what would move, send and pull nothing")
    ap.add_argument("--pull-only", action="store_true",
                    help="only bring the weights back; another sync uploads the runs")
    ap.add_argument("--pull-min", type=float, default=300.0, help="seconds between two pulls of one net")
    ap.add_argument("--batch-mb", type=float, default=8.0)
    a = ap.parse_args(argv)
    names = [n for n in a.name.split(",") if n]
    bad = [n for n in names if not SAFE.match(n)]
    if bad or not names:
        raise SystemExit(f"bad --name: {a.name}")
    lock = single_instance()
    stop = copies_dir() / "STOP_SYNC"
    sync = Sync(names, send=not a.pull_only, pull_min=a.pull_min,
                batch_bytes=int(a.batch_mb * 1e6), dry_run=a.dry_run)
    log(f"hamilton_sync: {','.join(names)}, {'pull only' if a.pull_only else 'runs up'}, every {a.every:.0f} s, "
        f"pulls at most every {a.pull_min:.0f} s, batches of {a.batch_mb:.0f} MB, never kills a client")
    down_since = None
    last_note = 0.0
    rounds, beat = 0, time.time()
    try:
        while True:
            if stop.exists():
                log("STOP_SYNC found: stopping")
                stop.unlink(missing_ok=True)
                break
            t0 = time.time()
            try:
                sync.round()
                rounds += 1
                if time.time() - beat >= 1800:
                    log(f"alive: {rounds} good rounds, {sync.sent_files} files sent since "
                        f"{time.strftime('%H:%M', time.localtime(beat))}")
                    rounds, beat, sync.sent_files = 0, time.time(), 0
                if down_since is not None:
                    log(f"Hamilton answers again (problems from {time.strftime('%H:%M:%S', time.localtime(down_since))})")
                    down_since = None
            except Exception as e:       # connection down etc.: say so (not every round) and keep trying
                if down_since is None:
                    down_since, last_note = t0, t0
                    log(f"sync problem: {e}")
                elif t0 - last_note >= 600:
                    last_note = t0
                    log(f"still failing since {time.strftime('%H:%M:%S', time.localtime(down_since))}: {e}")
            if a.once:
                break
            took = time.time() - t0
            end = time.time() + max(a.every - took, took, 1.0)
            while time.time() < end and not stop.exists():
                time.sleep(min(5.0, max(0.0, end - time.time())))
    finally:
        os.close(lock)


if __name__ == "__main__":
    main()

r"""What a copy looks like when its fight never starts (the loading-screen hang:
12-04, 12-06, 12-07 14:26-17:37 and 18:53; cause not found, see PLAN 'Fresh
copies hung on the loading screen'). Run on the copy before anything kills it.

    "C:\Program Files\Python312\python.exe" tools\hang_capture.py PID LABEL [--why TEXT]

Writes data/copies/hangs/<MMDD_HHMMSS>_pid<PID>_<LABEL>/:
  meta.json       the process (age, memory, bytes read, threads, handles), the
                  game's loader globals (GIsAsyncLoading, UObject::GObjAsyncPackages),
                  its frame counter a second apart, WHY (the jump's message), how
                  long each step took; fight_setup (12-08, mkx/loadwait.py): the
                  game state, whether the load screen is up, and the texture
                  streamer (switches, limits, the texture pool's free memory,
                  every texture still wanting mips; twice, a second apart) -
                  what SetupFight's WaitForXrayTextures (Practice only) and the
                  fatality loader wait on
  window.png      its window (PrintWindow, works unfocused)
  stacks_1..5.txt every thread's stack, half a second apart, game functions named
                  from the shipped PDB (as tools/thread_stacks.py)
  named.txt       its named kernel objects with their state: an event set or clear,
                  a mutex's count and whether it was abandoned, a semaphore's count
                  (as tools/named_objects.py, plus the state)
  peer_<pid>_named.txt  the same list from one healthy training copy at the same
                  moment, to compare (the oldest other copy started with
                  -nostartupmovies; his own game is never touched)
  system.json     every MK10.exe (age, memory, training copy or not, its launcher,
                  drawing control and bot), graphics memory (the card's total and
                  per process: the per-process figures count shared memory more than
                  once, 12-07), free disk and memory, CPU load
One Frida attach on the copy (stacks and names) and one on the peer.
Run by tools/launch_copy.py on each dead first fight (LABEL dead1, dead2) and by
tools/train_copies.py on a dead fight during training (jumpdead, fightdead).
At 60 folders the oldest move to data/copies/hangs_archive first (12-14: before that it
wrote nothing, and tonight's first dead launches left no capture).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
HANGS = ROOT / "data" / "copies" / "hangs"
MAX_FOLDERS = 60
# MK10.exe globals (shipped PDB, preferred base 0x140000000)
G_IS_ASYNC_LOADING = 0x1437B7264
G_OBJ_ASYNC_PACKAGES = 0x1438004E0      # TArray: data pointer, num, max
G_IS_RUNNING = 0x1437951CC
G_IS_REQUESTING_EXIT = 0x1437951E8
# bytes of graphics memory the game found at start; QLOC_NotEnoughVideoMemory is
# this < 0x79999999 (~1.9 GB): a fixed check, not the memory in use (12-07)
G_DEDICATED_VIDEO_MEMORY = 0x1433D4900

# named kernel objects and their state (tools/named_objects.py walks the handles the same way)
NAMED_JS = r"""
var nt = Process.getModuleByName('ntdll.dll');
function fn(n) { return new NativeFunction(nt.getExportByName(n), 'int', ['pointer', 'int', 'pointer', 'uint32', 'pointer']); }
var ntq = fn('NtQueryObject'), qe = fn('NtQueryEvent'), qm = fn('NtQueryMutant'), qs = fn('NtQuerySemaphore');
var buf = Memory.alloc(4096), ret = Memory.alloc(4), sb = Memory.alloc(16);
function q(h, cls) {
    var st = ntq(ptr(h), cls, buf, 4096, ret);
    if (st !== 0) return null;
    var len = buf.readU16();
    return len ? buf.add(8).readPointer().readUtf16String(len / 2) : '';
}
function hex(st) { return (st >>> 0).toString(16); }
function state(t, h) {
    var st;
    if (t === 'Event') {
        st = qe(ptr(h), 0, sb, 8, ret);
        if (st !== 0) return 'state not readable (' + hex(st) + ')';
        return (sb.readS32() ? 'auto-reset' : 'manual-reset') + (sb.add(4).readS32() ? ', set' : ', clear');
    }
    if (t === 'Mutant') {
        st = qm(ptr(h), 0, sb, 8, ret);
        if (st !== 0) return 'state not readable (' + hex(st) + ')';
        var c = sb.readS32();
        return 'count ' + c + (c > 0 ? ' (free)' : ' (held)') + (sb.add(4).readU8() ? ', held by this process' : '')
            + (sb.add(5).readU8() ? ', ABANDONED' : '');
    }
    if (t === 'Semaphore') {
        st = qs(ptr(h), 0, sb, 8, ret);
        if (st !== 0) return 'state not readable (' + hex(st) + ')';
        return 'count ' + sb.readS32() + ' of ' + sb.add(4).readS32();
    }
    return '';
}
var WANT = {Event: 1, Mutant: 1, Semaphore: 1, Section: 1, Timer: 1, IRTimer: 1};
var out = [];
for (var h = 4; h < 0x10000; h += 4) {
    var t = q(h, 2);
    if (t === null || !WANT[t]) continue;
    var n = q(h, 1);
    if (n) out.push([t, n, h, state(t, h)]);
}
send(out);
"""


def folder_count() -> int:
    return sum(1 for p in HANGS.iterdir() if p.is_dir()) if HANGS.exists() else 0


def make_room() -> bool:
    """Move the oldest captures (by name: MMDD_HHMMSS first) into hangs_archive next to HANGS until
    there is room for one more; False if there still is none."""
    arch = HANGS.parent / "hangs_archive"
    dirs = sorted(p for p in HANGS.iterdir() if p.is_dir()) if HANGS.exists() else []
    for p in dirs[:max(0, len(dirs) - MAX_FOLDERS + 1)]:
        try:
            arch.mkdir(parents=True, exist_ok=True)
            dst = arch / p.name
            while dst.exists():
                dst = arch / (dst.name + "_")
            shutil.move(str(p), str(dst))
        except Exception:
            pass
    return folder_count() < MAX_FOLDERS


def out_dir(pid: int, label: str, now: datetime | None = None) -> Path:
    now = now or datetime.now()
    return HANGS / f"{now:%m%d_%H%M%S}_pid{pid}_{label}"


def is_training_copy(cmdline: str) -> bool:
    """the copies run with -nostartupmovies; his Steam game never has it (mkx/game_options.py)"""
    return "-nostartupmovies" in cmdline.lower()


def proc_info(pid: int) -> dict:
    p = psutil.Process(pid)
    with p.oneshot():
        mi = p.memory_info()
        out = {"pid": pid, "name": p.name(),
               "started": datetime.fromtimestamp(p.create_time()).isoformat(timespec="seconds"),
               "age_s": round(time.time() - p.create_time(), 1), "rss_mb": round(mi.rss / 2**20),
               "private_mb": round(getattr(mi, "private", 0) / 2**20),
               "threads": p.num_threads(), "handles": p.num_handles(), "cmdline": " ".join(p.cmdline())}
        try:
            io = p.io_counters()
            out.update(read_mb=round(io.read_bytes / 2**20), reads=io.read_count,
                       write_mb=round(io.write_bytes / 2**20))
        except psutil.Error:
            pass
        ct = p.cpu_times()
        out.update(cpu_user_s=round(ct.user, 1), cpu_system_s=round(ct.system, 1))
    return out


def game_globals(pid: int) -> dict:
    """The loader's globals and the frame counter, by reading memory (no Frida)."""
    from mkx.mem import Process
    p = Process.attach(pid=pid)
    out: dict = {}

    def get(name, f):
        try:
            out[name] = f()
        except Exception as e:
            out[name] = f"error: {e!r}"

    try:
        get("GIsAsyncLoading", lambda: p.u32(p.rebase(G_IS_ASYNC_LOADING)))
        get("GObjAsyncPackages_num_max",
            lambda: list(struct.unpack("<ii", p.read(p.rebase(G_OBJ_ASYNC_PACKAGES) + 8, 8))))
        get("GIsRunning", lambda: p.u32(p.rebase(G_IS_RUNNING)))
        get("GIsRequestingExit", lambda: p.u32(p.rebase(G_IS_REQUESTING_EXIT)))
        get("dedicated_video_mb",
            lambda: struct.unpack("<Q", p.read(p.rebase(G_DEDICATED_VIDEO_MEMORY), 8))[0] / 2**20)

        def frames():
            from mkx.state import StateReader
            r = StateReader(p)
            f1 = r.frame()
            time.sleep(1.0)
            return [f1, r.frame()]
        get("frame_1s_apart", frames)
    finally:
        p.close()
    return out


def fight_setup_part(pid: int) -> dict:
    """What the fight setup is waiting on (mkx/loadwait.py, memory reads only): game
    state and load screen, then the texture streamer twice a second apart (12-08:
    WaitForXrayTextures waits, in Practice only, until no streaming texture wants
    more mips than it has; a dead copy's load screen sits with the bar full)."""
    from mkx import loadwait
    from mkx.mem import Process
    p = Process.attach(pid=pid)
    try:
        out = {"setup": loadwait.fight_setup(p), "streaming": loadwait.texture_streaming(p)}
        time.sleep(1.0)
        again = loadwait.texture_streaming(p, limit=5)
        out["streaming_1s_later"] = {k: again.get(k) for k in ("waiting_count", "active", "pause_in",
                                                                "suspend_ticks", "pool", "waiting", "error")}
    finally:
        p.close()
    return out

def window_png(pid: int, path: Path) -> str:
    """PrintWindow (client area, full content) of the copy's game window, unfocused."""
    import win32gui
    import win32process
    import win32ui
    from PIL import Image
    hw = []

    def cb(h, _):
        if (win32gui.IsWindowVisible(h) and win32process.GetWindowThreadProcessId(h)[1] == pid
                and win32gui.GetClassName(h).startswith("LaunchUnreal")):
            hw.append(h)
    win32gui.EnumWindows(cb, None)
    if not hw:
        return "no game window"
    h = hw[0]
    l, t, r, b = win32gui.GetClientRect(h)
    w, ht = r - l, b - t
    hdc = win32gui.GetWindowDC(h)
    dc = win32ui.CreateDCFromHandle(hdc)
    mem = dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    try:
        bmp.CreateCompatibleBitmap(dc, w, ht)
        mem.SelectObject(bmp)
        ok = ctypes.windll.user32.PrintWindow(h, mem.GetSafeHdc(), 3)    # PW_CLIENTONLY | PW_RENDERFULLCONTENT
        info = bmp.GetInfo()
        Image.frombuffer("RGB", (info["bmWidth"], info["bmHeight"]), bmp.GetBitmapBits(True),
                         "raw", "BGRX", 0, 1).save(path)
        return f"ok {w}x{ht} (PrintWindow {ok}), title {win32gui.GetWindowText(h)!r}"
    finally:
        mem.DeleteDC()
        dc.DeleteDC()
        win32gui.ReleaseDC(h, hdc)
        win32gui.DeleteObject(bmp.GetHandle())


def _run(session, js: str, wait_s: float = 10.0):
    """Load a script that send()s one payload; return it (None if none came)."""
    got = []
    sc = session.create_script(js)
    sc.on("message", lambda m, d: got.append(m.get("payload", m)))
    sc.load()
    t0 = time.time()
    while not got and time.time() - t0 < wait_s:
        time.sleep(0.05)
    try:
        sc.unload()
    except Exception:
        pass
    return got[0] if got else None


def named_lines(rows) -> str:
    rows = rows if isinstance(rows, list) else []
    return "".join(f"{t:10} {h:#6x}  {n}" + (f"  [{s}]" if s else "") + "\n"
                   for t, n, h, s in sorted(rows, key=lambda r: (r[0], r[1])))


def frida_part(pid: int, d: Path, samples: int = 5, frames: int = 24) -> str:
    """Stacks (SAMPLES, half a second apart) and named objects, in one attach."""
    import frida
    import thread_stacks as ts
    try:
        addrs, names = ts.load_symbols()
    except OSError:                          # no data/pdb/symbols.tsv: raw addresses
        addrs, names = [], []
    s = frida.attach(pid)
    try:
        for i in range(samples):
            if i:
                time.sleep(0.5)
            threads = _run(s, ts.JS.replace("%N%", str(frames))) or []
            lines = []
            for t in threads if isinstance(threads, list) else []:
                lines.append(f"thread {t['id']} ({t['state']}):")
                lines += ["     " + ts.name_frame(fr, addrs, names) for fr in t["frames"]]
            (d / f"stacks_{i + 1}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        rows = _run(s, NAMED_JS, 30.0)
        (d / "named.txt").write_text(named_lines(rows), encoding="utf-8")
        return f"ok: {samples} stack samples, {len(rows) if isinstance(rows, list) else 0} named objects"
    finally:
        try:
            s.detach()
        except Exception:
            pass


def peer_pid(pid: int) -> int | None:
    """The oldest other training copy (never his own game)."""
    best = None
    for p in psutil.process_iter(["name", "create_time"]):
        if (p.info["name"] or "").lower() != "mk10.exe" or p.pid == pid:
            continue
        try:
            if not is_training_copy(" ".join(p.cmdline())):
                continue
        except (psutil.Error, OSError):    # OSError: Wine's system processes (Hamilton)
            continue
        if best is None or p.info["create_time"] < best[0]:
            best = (p.info["create_time"], p.pid)
    return best[1] if best else None


def peer_part(pid: int, d: Path) -> str:
    import frida
    peer = peer_pid(pid)
    if peer is None:
        return "no other training copy running"
    s = frida.attach(peer)
    try:
        rows = _run(s, NAMED_JS, 30.0)
    finally:
        try:
            s.detach()
        except Exception:
            pass
    (d / f"peer_{peer}_named.txt").write_text(named_lines(rows), encoding="utf-8")
    return f"ok: peer {peer}, {len(rows) if isinstance(rows, list) else 0} named objects"


def gpu_memory() -> dict:
    """Dedicated graphics memory: the card's total and each process over 50 MB (MB)."""
    ps = ("$ErrorActionPreference='SilentlyContinue';"
          "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | "
          "% { 'A' + [char]9 + $_.InstanceName + [char]9 + [int64]$_.CookedValue };"
          "(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage').CounterSamples | "
          "? { $_.CookedValue -gt 50MB } | % { 'P' + [char]9 + $_.InstanceName + [char]9 + [int64]$_.CookedValue }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
    adapter, per = 0, {}
    for line in r.stdout.splitlines():
        k, _, rest = line.partition("\t")
        inst, _, v = rest.rpartition("\t")
        try:
            mb = int(v) / 2**20
        except ValueError:
            continue
        if k == "A":
            adapter += mb
        elif k == "P" and inst.startswith("pid_"):
            pid = int(inst.split("_")[1])
            per[pid] = per.get(pid, 0) + mb
    names = {}
    for pid in per:
        try:
            names[pid] = psutil.Process(pid).name()
        except psutil.Error:
            names[pid] = "?"
    return {"card_total_mb": round(adapter),
            "per_process_mb": {f"{pid} {names[pid]}": round(mb) for pid, mb in sorted(per.items(), key=lambda x: -x[1])},
            "note": "per-process figures count shared memory more than once; the card total does not"}


def system_info() -> dict:
    helpers = []
    for p in psutil.process_iter(["name", "cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if "python" in (p.info["name"] or "").lower() and any(
                k in cmd for k in ("launch_copy.py", "draw_throttle.py", "train.py", "train_copies.py", "jump_to_practice.py")):
            helpers.append(cmd)
    games = []
    for p in psutil.process_iter(["name", "create_time"]):
        if (p.info["name"] or "").lower() != "mk10.exe":
            continue
        try:
            cmd = " ".join(p.cmdline())
            rss = p.memory_info().rss
        except (psutil.Error, OSError):    # OSError: Wine's system processes (Hamilton)
            continue
        pid = p.pid
        games.append({"pid": pid, "age_s": round(time.time() - p.info["create_time"]), "rss_mb": round(rss / 2**20),
                      "training_copy": is_training_copy(cmd),
                      "draw_throttle": any("draw_throttle.py" in h and f" {pid} " in h + " " for h in helpers),
                      "bot": any("train.py" in h and f"--pid {pid} " in h + " " for h in helpers)})
    du = shutil.disk_usage("C:\\")
    vm = psutil.virtual_memory()
    out = {"time": datetime.now().isoformat(timespec="seconds"), "mk10": games,
           "launchers": [h for h in helpers if "launch_copy.py" in h],
           "disk_c_free_gb": round(du.free / 2**30, 1),
           "memory_available_gb": round(vm.available / 2**30, 1), "memory_total_gb": round(vm.total / 2**30, 1),
           "cpu_percent_1s": psutil.cpu_percent(interval=1.0)}
    try:
        out["gpu"] = gpu_memory()
    except Exception as e:
        out["gpu"] = f"error: {e!r}"
    return out


def capture(pid: int, label: str, why: str = "", d: Path | None = None) -> Path | None:
    """Everything above into D (default: a new folder in data/copies/hangs). None if
    the folder limit is reached."""
    if d is None:
        if folder_count() >= MAX_FOLDERS and not make_room():
            return None
        d = out_dir(pid, label)
    d.mkdir(parents=True, exist_ok=True)
    meta: dict = {"pid": pid, "label": label, "why": why, "time": datetime.now().isoformat(timespec="seconds")}
    took: dict = {}

    def step(name, f):
        t0 = time.time()
        try:
            meta[name] = f()
        except Exception as e:
            meta[name] = f"error: {e!r}"
        took[name] = round(time.time() - t0, 1)

    # the copy as it is first (picture, process, memory reads), then the attaches
    step("window", lambda: window_png(pid, d / "window.png"))
    step("process", lambda: proc_info(pid))
    step("globals", lambda: game_globals(pid))
    step("fight_setup", lambda: fight_setup_part(pid))
    step("stacks_and_names", lambda: frida_part(pid, d))
    step("peer", lambda: peer_part(pid, d))
    sysinfo: dict = {}
    step("system", lambda: sysinfo.update(system_info()) or "system.json")
    meta["seconds"] = took
    (d / "system.json").write_text(json.dumps(sysinfo, indent=1, default=str), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pid", type=int)
    ap.add_argument("label", help="dead1, dead2, jumpdead, fightdead, test ...")
    ap.add_argument("--why", default="", help="what found it (the jump's message)")
    ap.add_argument("--out", default=None, help="folder to write (default: a new one in data/copies/hangs)")
    a = ap.parse_args(argv)
    d = capture(a.pid, a.label, a.why, Path(a.out) if a.out else None)
    if d is None:
        print(f"hang capture: {MAX_FOLDERS} folders in {HANGS} and none could move to hangs_archive; nothing written")
    else:
        print(f"hang capture: {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

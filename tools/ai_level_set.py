"""Hold the game CPU at a set difficulty level on an offline training COPY (12-11; never the player's own game).

The CPU's level is AIDrone's float at +0xd0, 0..19 (tools/ai_level.py has the layout; Practice's Very Hard is 15,
AIDrone::SetDifficultyLevel refuses anything over 19). Practice sets the level again whenever it sets up a dummy, so
this re-writes it (+0xd0, and clears a temporary override at +0xd4) whenever it reads something else, every
--interval seconds, until the copy exits or --minutes run out. Prints each write.

Refuses any process whose command line lacks -nostartupmovies (the training copies' launch flag; his Steam game
has none).

    python tools/ai_level_set.py --pid PID --level 19 [--minutes 600] [--interval 0.5]
"""
import argparse
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ai_level as AL  # noqa: E402
from drone_settings import write  # noqa: E402
from mkx.mem import Process  # noqa: E402

FLT_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]


def command_line(pid: int) -> str:
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                              f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
                             capture_output=True, text=True, timeout=30)
        if out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass                    # no PowerShell: a copy on Hamilton, under Wine (docs/HEADLESS_HAMILTON.md)
    try:
        import psutil
        return " ".join(psutil.Process(pid).cmdline())
    except Exception:
        return ""


def drones(p: Process) -> list[tuple[int, int]]:
    """(player, AIDrone address) for each side the game AI plays now."""
    gi = p.u64(p.rebase(AL.GFG_GAME_INFO))
    out = []
    for player in (0, 1):
        pi = p.u64(gi + AL.PLAYER_INFO_AT + 8 * player)
        if not pi:
            continue
        d = p.u64(pi + AL.DRONE_AT)
        want = p.i32(pi + AL.DRONE_ID_AT)
        if not d or want == -1:
            continue
        have = p.u32(d + 8)
        if have & (1 << 30) or have != (want & 0xFFFFFFFF) or p.u64(d) != p.rebase(AL.AIDRONE_VTABLE):
            continue
        out.append((player, d))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--level", type=float, required=True)
    ap.add_argument("--minutes", type=float, default=600.0)
    ap.add_argument("--interval", type=float, default=0.5)
    a = ap.parse_args()
    if not 0.0 <= a.level <= 19.0:
        sys.exit("level must be 0..19 (AIDrone::SetDifficultyLevel refuses more)")
    cl = command_line(a.pid)
    if "-nostartupmovies" not in cl:
        sys.exit(f"refused: pid {a.pid} is not a training copy (no -nostartupmovies in: {cl[:120]!r})")
    p = Process.attach(pid=a.pid)
    end, writes, last = time.time() + 60 * a.minutes, 0, None
    print(f"[{time.strftime('%H:%M:%S')}] holding pid {a.pid}'s CPU at level {a.level:g}", flush=True)
    while time.time() < end and p.alive():
        try:
            for player, d in drones(p):
                lv, ov = p.f32(d + AL.LEVEL_AT), p.f32(d + AL.OVERRIDE_AT)
                if abs(lv - a.level) > 1e-3 or ov < 3.4e38:
                    write(a.pid, d + AL.LEVEL_AT, struct.pack("<f", a.level))
                    if ov < 3.4e38:
                        write(a.pid, d + AL.OVERRIDE_AT, struct.pack("<f", FLT_MAX))
                    writes += 1
                    if (player, round(lv, 2)) != last or writes <= 3 or writes % 50 == 0:
                        print(f"[{time.strftime('%H:%M:%S')}] p{player + 1} level {lv:g}"
                              f"{'' if ov > 3.4e38 else f' (override {ov:g})'} -> {a.level:g} (write {writes})",
                              flush=True)
                    last = (player, round(lv, 2))
        except Exception as e:      # a fight loading: pointers move; try again
            last = ("err", str(e)[:40])
        time.sleep(a.interval)
    print(f"[{time.strftime('%H:%M:%S')}] done: {writes} writes", flush=True)


if __name__ == "__main__":
    main()

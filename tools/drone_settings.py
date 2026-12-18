"""Read or set the practice dummy's options on a game copy (offline copies only).

PracticeDroneSettings, layout from the PDB (data/ghidra/types.txt): GPracticeInfo
(0x14331BCE0) + 0x20 holds Drone[2], 0x40 bytes each; Drone[ArePadsSwapped]
(+0xFC) is the dummy's (PRACTICE_INFO::ResetCurrentDroneSettings). These are
the Practice menu's dummy options: block, tech roll, breaker, wake-up attack,
delayed get-up. What each value means is the menu's (and the practice
script's), not in native code: check behaviour before trusting a value.

    python tools/drone_settings.py PID
    python tools/drone_settings.py PID BlockMode=1 RollMode=0
"""
import ctypes
import struct
import sys
from ctypes import wintypes as wt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.mem import Process  # noqa: E402

PRACTICE_INFO = 0x14331BCE0
PADS_SWAPPED = 0xFC
FIELDS = {"ShouldUsePracticeMesh": 0x04, "EnemyType": 0x05, "AIDifficulty": 0x06,
          "BlockMode": 0x07, "MovementMode": 0x08, "RollMode": 0x09, "ResetOnPlayback": 0x0A,
          "BreakerMode": 0x0B, "ThrowBreakMode": 0x0C, "ReversalMode": 0x0D,
          "ReversalAttack": 0x0E, "WakeupMode": 0x0F, "WakeupAttack": 0x10,
          "BlockEscape": 0x11, "DelayedGetup": 0x12}

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenProcess.restype = wt.HANDLE
k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
k32.WriteProcessMemory.argtypes = [wt.HANDLE, wt.LPVOID, wt.LPCVOID, ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_size_t)]
k32.WriteProcessMemory.restype = wt.BOOL
k32.CloseHandle.argtypes = [wt.HANDLE]


def drone_addr(proc: Process) -> int:
    info = proc.rebase(PRACTICE_INFO)
    return info + 0x20 + 0x40 * (1 if proc.u32(info + PADS_SWAPPED) else 0)


def read(proc: Process) -> dict:
    d = drone_addr(proc)
    out = {k: proc.u8(d + o) for k, o in FIELDS.items()}
    out["AutoBlockTimer"] = proc.u32(d)
    _, n_wake = struct.unpack("<Qi", proc.read(d + 0x18, 12))
    _, n_rev = struct.unpack("<Qi", proc.read(d + 0x28, 12))
    out["WakeupAttackCommands"], out["ReversalAttackCommands"] = n_wake, n_rev
    return out


def write(pid: int, addr: int, data: bytes) -> None:
    h = k32.OpenProcess(0x0008 | 0x0010 | 0x0020 | 0x0400, False, pid)
    if not h:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        n = ctypes.c_size_t()
        if not k32.WriteProcessMemory(h, addr, data, len(data), ctypes.byref(n)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        k32.CloseHandle(h)


def set_fields(proc: Process, **vals: int) -> dict:
    d = drone_addr(proc)
    for k, v in vals.items():
        write(proc.pid, d + FIELDS[k], bytes([int(v) & 0xFF]))
    return read(proc)


def main() -> None:
    pid = int(sys.argv[1])
    proc = Process.attach(pid=pid)
    vals = dict(a.split("=") for a in sys.argv[2:])
    bad = [k for k in vals if k not in FIELDS]
    if bad:
        sys.exit(f"unknown field(s) {bad}; known: {', '.join(FIELDS)}")
    print(set_fields(proc, **vals) if vals else read(proc))


if __name__ == "__main__":
    main()

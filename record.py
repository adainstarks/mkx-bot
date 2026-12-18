"""Record a match that people are playing (offline or online). Read-only.

    python record.py                  wait for fights and record every one
    python record.py --name gus_set1

It never presses anything and never loads the virtual-controller library: it
only reads the game's memory, the keyboard state and any real controllers.
Safe to leave running in the background while you play.

What is saved, 60 times a second while a fight is on (data/matches/<name>/):

    both fighters' full records as the game holds them (MKCharacter 16 KiB,
    PlayerInfo, the actor that carries the position) and the game-info block,
    so fields nobody has decoded yet can still be dug out later
    + the decoded basics (life, position, meter, action, phase)
    + which keys are down on this keyboard, only while Mortal Kombat X is the
      window in front (nothing typed elsewhere is recorded)
    + real controllers through XInput

Stop with Ctrl+C or by creating a file named STOP_RECORD in this folder.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import queue
import struct
import threading
import time
from pathlib import Path

import numpy as np

from mkx.mem import Process, ReadError, find_pid
from mkx.state import (GFG_GAME_INFO, GI_FIGHT_FRAME, GI_PLAYERS, GI_TICKS,
                       INFO_NAME_LEN, INFO_NAME_PTR, INFO_OBJ, OBJ_ACTOR)
from mkx.xinput import read_slot

ROOT = Path(__file__).resolve().parent
STOP = ROOT / "STOP_RECORD"

OBJ_BYTES = 0x4000
INFO_BYTES = 0x3C0
ACTOR_BYTES = 0x200
GI_BYTES = 0x2000
# The game's controller records (static data): one per device, 0x2E8 apart,
# button word of device i at INPUT_AREA + 0x30C + i * 0x2E8 with
# up 1, down 2, left 4, right 8, Y 0x10, A 0x20, X 0x40, B 0x80,
# LB 0x1000, RB 0x2000, LT 0x4000, RT 0x8000 (see docs/MEMORY_MAP.md).
INPUT_AREA = 0x33A4000
INPUT_BYTES = 0x1800
CHUNK_FRAMES = 600             # 10 s per file

_user32 = ctypes.windll.user32
_user32.GetForegroundWindow.restype = ctypes.c_void_p


def game_in_front(pid: int) -> bool:
    hwnd = _user32.GetForegroundWindow()
    if not hwnd:
        return False
    out = ctypes.c_ulong()
    _user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(out))
    return out.value == pid


def keyboard_bitmap() -> bytes:
    """256 keys -> 32 bytes, bit set = key is down right now."""
    bits = bytearray(32)
    get = _user32.GetAsyncKeyState
    for vk in range(1, 256):
        if get(vk) & 0x8000:
            bits[vk >> 3] |= 1 << (vk & 7)
    return bytes(bits)


_EMPTY = bytes([255, 255, 255, 255])
_plugged = [True, True, True, True]
_pad_calls = 0


def controllers() -> bytes:
    """4 x (buttons u16, LT u8, RT u8); ff ff ff ff for an empty slot. Asking
    about an empty slot is slow, so those are only re-checked every 2 s."""
    global _pad_calls
    recheck = _pad_calls % 120 == 0
    _pad_calls += 1
    out = b""
    for slot in range(4):
        if not (_plugged[slot] or recheck):
            out += _EMPTY
            continue
        s = read_slot(slot)
        _plugged[slot] = s is not None
        out += struct.pack("<HBB", *s) if s is not None else _EMPTY
    return out


class Writer(threading.Thread):
    """Compresses and writes chunks off the sampling thread."""

    def __init__(self, out_dir: Path):
        super().__init__(daemon=True)
        self.dir = out_dir
        self.q: queue.Queue = queue.Queue()
        self.written = 0
        self.bytes = 0

    def run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            idx, cols = item
            arrays = {}
            for k, rows in cols.items():
                if k in ("tick", "frame", "fight"):
                    arrays[k] = np.asarray(rows, dtype=np.int64)
                elif k == "t":
                    arrays[k] = np.asarray(rows, dtype=np.float64)
                else:
                    arrays[k] = np.frombuffer(b"".join(rows), dtype=np.uint8) \
                        .reshape(len(rows), -1)
            path = self.dir / f"chunk_{idx:05d}.npz"
            np.savez_compressed(path, **arrays)
            self.written += 1
            self.bytes += path.stat().st_size


COLS = ("tick", "frame", "fight", "t", "obj1", "obj2", "info1", "info2",
        "actor1", "actor2", "gi", "inputs", "keys", "pads")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="", help="label for this session's folder")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0 = until stopped)")
    ap.add_argument("--no-keys", action="store_true", help="do not record the keyboard")
    args = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    out_dir = ROOT / "data" / "matches" / (f"{stamp}_{args.name}" if args.name else stamp)
    out_dir.mkdir(parents=True, exist_ok=True)
    STOP.unlink(missing_ok=True)
    writer = Writer(out_dir)
    writer.start()
    fights: list[dict] = []
    meta = {"started": datetime.datetime.now().isoformat(timespec="seconds"),
            "sizes": {"obj": OBJ_BYTES, "info": INFO_BYTES, "actor": ACTOR_BYTES,
                      "gi": GI_BYTES}, "keys": not args.no_keys, "fights": fights}

    def save_meta() -> None:
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    save_meta()
    print(f"recording to {out_dir}", flush=True)
    cols: dict[str, list] = {k: [] for k in COLS}
    n_chunks = 0
    total = 0
    proc: Process | None = None
    gi = 0
    last_frame = last_tick = -1
    prev_frame = 0
    cur_names: list[str] = []
    t_frame = t_sample = 0.0
    last_o1 = last_o2 = b""
    cur_objs = (0, 0)
    t_end = time.time() + args.minutes * 60 if args.minutes else None
    t_report = time.time()
    no_keys = b"\0" * 32

    def flush() -> None:
        nonlocal cols, n_chunks
        if cols["tick"]:
            writer.q.put((n_chunks, cols))
            n_chunks += 1
            cols = {k: [] for k in COLS}

    try:
        while not STOP.exists() and (t_end is None or time.time() < t_end):
            if proc is None:
                if find_pid() is None:
                    time.sleep(2.0)
                    continue
                try:
                    proc = Process.attach()
                    gi = proc.ptr(proc.rebase(GFG_GAME_INFO))
                except Exception:
                    proc = None
                    time.sleep(2.0)
                    continue
                if not gi:
                    proc = None
                    time.sleep(2.0)
                    continue
                print(f"attached to the game (pid {proc.pid})", flush=True)
            try:
                tick, frame = struct.unpack("<II", proc.read(gi + GI_TICKS, 8))
                now = time.perf_counter()
                stalled = False
                if frame != last_frame:
                    last_frame, last_tick, t_frame = frame, tick, now
                elif now - t_frame > 0.25 and (tick != last_tick or now - t_sample >= 1 / 60):
                    # the fight counter is not moving: a pause, a menu with the
                    # last fight still in memory, or a mode that keeps time
                    # differently (online has not been checked). Sample on the
                    # game's tick, or failing that 60 times a second by the
                    # clock, and keep the sample only if a fighter changed.
                    last_tick, t_sample = tick, now
                    stalled = True
                else:
                    time.sleep(0.0005)
                    continue
                info1, info2 = struct.unpack("<QQ", proc.read(gi + GI_PLAYERS, 16))
                if not info1 or not info2:
                    continue
                obj1 = proc.ptr(info1 + INFO_OBJ)
                obj2 = proc.ptr(info2 + INFO_OBJ)
                if not obj1 or not obj2:
                    continue
                o1 = proc.read(obj1, OBJ_BYTES)
                o2 = proc.read(obj2, OBJ_BYTES)
                if stalled and o1 == last_o1 and o2 == last_o2:
                    time.sleep(0.002)
                    continue                      # nothing is happening
                last_o1, last_o2 = o1, o2
                a1p = struct.unpack_from("<Q", o1, OBJ_ACTOR)[0]
                a2p = struct.unpack_from("<Q", o2, OBJ_ACTOR)[0]
                if not a1p or not a2p:
                    continue
                a1 = proc.read(a1p, ACTOR_BYTES)
                a2 = proc.read(a2p, ACTOR_BYTES)
                y1 = struct.unpack_from("<f", a1, 0xE8 + 4)[0]
                y2 = struct.unpack_from("<f", a2, 0xE8 + 4)[0]
                if abs(y1) + abs(y2) < 1.0:
                    continue                      # character select / loading
                i1 = proc.read(info1, INFO_BYTES)
                i2 = proc.read(info2, INFO_BYTES)
                g = proc.read(gi, GI_BYTES)
                inp = proc.read(proc.base + INPUT_AREA, INPUT_BYTES)
                # A new fight: the fight counter started over, or the fighters
                # changed. The game reuses the same object addresses, so the
                # names are re-read every few seconds rather than trusted.
                restarted = frame + 120 < prev_frame
                prev_frame = frame
                if restarted or (obj1, obj2) != cur_objs or total % 300 == 0:
                    names = []
                    for info in (info1, info2):
                        nm = ""
                        if proc.i32(info + INFO_NAME_LEN):
                            nm = proc.cstr(proc.ptr(info + INFO_NAME_PTR))
                        names.append(nm)
                else:
                    names = cur_names
                if restarted or (obj1, obj2) != cur_objs or names != cur_names:
                    cur_objs, cur_names = (obj1, obj2), names
                    fights.append({"p1": names[0], "p2": names[1], "first_frame": total,
                                   "time": datetime.datetime.now().strftime("%H:%M:%S")})
                    save_meta()
                    print(f"fight {len(fights)}: {names[0]} vs {names[1]}", flush=True)
            except (ReadError, OSError, struct.error):
                if proc is not None and not proc.alive():
                    print("game closed; waiting for it to come back", flush=True)
                    proc = None
                    cur_objs = (0, 0)
                continue
            keys = no_keys
            if not args.no_keys and game_in_front(proc.pid):
                keys = keyboard_bitmap()
            cols["tick"].append(tick)
            cols["frame"].append(frame)
            cols["fight"].append(len(fights))
            cols["t"].append(time.time())
            cols["obj1"].append(o1)
            cols["obj2"].append(o2)
            cols["info1"].append(i1)
            cols["info2"].append(i2)
            cols["actor1"].append(a1)
            cols["actor2"].append(a2)
            cols["gi"].append(g)
            cols["inputs"].append(inp)
            cols["keys"].append(keys)
            cols["pads"].append(controllers())
            total += 1
            if len(cols["tick"]) >= CHUNK_FRAMES:
                flush()
            if time.time() - t_report > 60:
                t_report = time.time()
                print(f"  {total} frames ({total / 3600:.1f} min of fighting), "
                      f"{writer.written} files, {writer.bytes / 1e6:.0f} MB", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        flush()
        writer.q.put(None)
        writer.join(timeout=120)
        meta["frames"] = total
        meta["ended"] = datetime.datetime.now().isoformat(timespec="seconds")
        save_meta()
    print(f"done: {total} frames in {n_chunks} files, {writer.bytes / 1e6:.0f} MB "
          f"-> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

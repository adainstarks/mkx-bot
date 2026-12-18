"""Frida's leftover agent folders in %TEMP% (12-07).

Every process that attaches Frida to a game copy (tools/launch_copy.py, each
tools/jump_to_practice.py jump and pad bind, tools/draw_throttle.py) unpacks the
agent DLLs (x86, x86_64, arm64: 43.4 MB) into a new frida-<32 hex> folder in
%TEMP%, and nothing removes it: the agent stays loaded in the game, or the
process is killed. 12-02 to 12-07 left 5,318 of them (225 GB); C: ran out at
14:25 on 12-07 and the training copies' fight loads failed.

sweep() deletes the folders nothing uses: named exactly frida-<32 hex>, made
min_age seconds ago or more (a process may have just unpacked one and not loaded
it yet), and whose x86_64\\frida-agent.dll can be deleted (Windows refuses to
delete a DLL a live process has loaded, so a folder in use is left whole).
tools/train_copies.py runs it at the start and every 10 minutes.

    python -m mkx.fridatmp [--min-age SECONDS]
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import time

NAME = re.compile(r"frida-[0-9a-f]{32}")


def _size(path: str) -> int:
    n = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                n += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n


def sweep(tmp: str | None = None, min_age: float = 600.0, now: float | None = None) -> dict:
    """delete the unused leftover folders in tmp (default: this process's temp
    folder). Returns the counts: deleted, in_use, young, failed, bytes (of the
    deleted ones) and dir (the folder swept)."""
    tmp = tmp or tempfile.gettempdir()
    now = time.time() if now is None else now
    out = {"deleted": 0, "in_use": 0, "young": 0, "failed": 0, "bytes": 0, "dir": tmp}
    try:
        entries = list(os.scandir(tmp))
    except OSError:
        return out
    for e in entries:
        if not NAME.fullmatch(e.name):
            continue
        try:
            if not e.is_dir(follow_symlinks=False):
                continue
            st = e.stat(follow_symlinks=False)
        except OSError:
            continue
        made = getattr(st, "st_birthtime", st.st_ctime)      # creation time on Windows
        if now - made < min_age:
            out["young"] += 1
            continue
        size = _size(e.path)
        try:
            os.remove(os.path.join(e.path, "x86_64", "frida-agent.dll"))
        except FileNotFoundError:
            pass                        # a partial folder (unpacking failed, e.g. on a full disk)
        except OSError:
            out["in_use"] += 1          # loaded by a live process: leave the folder whole
            continue
        shutil.rmtree(e.path, ignore_errors=True)
        if os.path.exists(e.path):
            out["failed"] += 1
        else:
            out["deleted"] += 1
            out["bytes"] += size
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="delete Frida's unused leftover agent folders in %TEMP%")
    ap.add_argument("--min-age", type=float, default=600.0, help="leave folders newer than this (seconds)")
    a = ap.parse_args()
    r = sweep(min_age=a.min_age)
    print(f"{r['dir']}: deleted {r['deleted']} ({r['bytes'] / 2**30:.2f} GB), in use {r['in_use']}, "
          f"newer than {a.min_age:g} s {r['young']}, could not delete {r['failed']}")

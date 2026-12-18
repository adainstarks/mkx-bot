"""Command files between the tools (data/copies/<pid>.cmd / .draw / .clock).

Windows will not delete a file that another process has open, and on 12-03
copy C's launcher crashed that way: it deleted its .cmd file at the moment
train_copies.py was writing a speed command into it (PermissionError), and
the copy's hooks died with the launcher. So:

  * put() writes a temp file and renames it into place, so a writer never
    has the command file itself open; a rename that meets a reader retries.
  * take_lines() claims the file by renaming it first (that fails while
    anyone has it open: then it tries again on the next poll), then reads and
    deletes its own copy. A command written meanwhile lands in a new file.
"""
from __future__ import annotations

import os
import time
from pathlib import Path


def put(path: Path, text: str, tries: int = 200) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    for _ in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.01)
    tmp.unlink(missing_ok=True)
    raise PermissionError(f"could not write {path}")


def take_lines(path: Path) -> list[str]:
    """The command file's lines, and the file gone; [] if there is none (or
    it is busy, in which case the next call gets it)."""
    mine = path.with_name(f"{path.name}.taken")
    try:
        os.replace(path, mine)
    except (FileNotFoundError, PermissionError):
        return []
    try:
        return mine.read_text().split("\n")
    finally:
        mine.unlink(missing_ok=True)

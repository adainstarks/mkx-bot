"""A long-lived workbench: keeps the virtual controller plugged in and the game
attached, and runs Python snippets sent by tools/run.py.

Why: unplugging the pad between experiments makes the game complain about a
lost controller, and re-attaching for every snippet is slow.

    python tools/session.py            (leave running)
    python tools/run.py "tap('start'); shot('title')"

Listens on 127.0.0.1 only and wants the token in .session_token (written at
start, not in git), so other programs cannot feed it code.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import secrets
import socket
import struct
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mkx import screen  # noqa: E402
from mkx.mem import GameNotRunning, Process  # noqa: E402
from mkx.pad import Btn, Dir, Pad, xinput_slots  # noqa: E402
from mkx.state import StateReader  # noqa: E402

PORT = int(os.environ.get("MKX_SESSION_PORT", "47310"))
TOKEN_FILE = ROOT / ".session_token"
SHOTS = Path(os.environ.get("MKX_SHOTS", str(ROOT / "shots")))

NAMES = {
    "up": Dir.UP, "down": Dir.DOWN, "left": Dir.LEFT, "right": Dir.RIGHT,
    "x": Btn.FP, "y": Btn.BP, "a": Btn.FK, "b": Btn.BK,
    "fp": Btn.FP, "bp": Btn.BP, "fk": Btn.FK, "bk": Btn.BK,
    "1": Btn.FP, "2": Btn.BP, "3": Btn.FK, "4": Btn.BK,
    "rt": Btn.BLOCK, "block": Btn.BLOCK, "lb": Btn.THROW, "throw": Btn.THROW,
    "rb": Btn.INTERACT, "interact": Btn.INTERACT, "lt": Btn.STANCE,
    "stance": Btn.STANCE, "start": Btn.START, "back": Btn.BACK,
}


def parse(*names: str) -> tuple[Dir, Btn]:
    d, b = Dir.NONE, Btn.NONE
    for n in names:
        for part in n.lower().replace("+", " ").split():
            v = NAMES[part]
            if isinstance(v, Dir):
                d |= v
            else:
                b |= v
    return d, b


class Bench:
    def __init__(self) -> None:
        self.pad = Pad()
        self._proc: Process | None = None
        self._reader: StateReader | None = None

    # game ------------------------------------------------------------------
    def proc(self) -> Process:
        if self._proc is None or not self._proc.alive():
            self._proc = Process.attach()
            self._reader = StateReader(self._proc)
        return self._proc

    def reader(self) -> StateReader:
        self.proc()
        return self._reader

    def state(self):
        return self.reader().read()

    # hands -----------------------------------------------------------------
    def hold(self, *names: str) -> None:
        self.pad.set(*parse(*names))

    def release(self) -> None:
        self.pad.release()

    def tap(self, *names: str, hold: float = 0.07, gap: float = 0.15) -> None:
        self.pad.tap(*parse(*names), hold=hold, gap=gap)

    def taps(self, seq: str, hold: float = 0.07, gap: float = 0.25) -> None:
        """'down down a' -> three taps. 'w1.5' waits 1.5 s."""
        for tok in seq.split():
            if tok[0] == "w" and tok[1:].replace(".", "").isdigit():
                time.sleep(float(tok[1:]))
            else:
                self.tap(tok, hold=hold, gap=gap)

    # eyes ------------------------------------------------------------------
    def shot(self, name: str = "shot", scale: float = 0.5) -> str:
        p = screen.grab(SHOTS / f"{name}.png", scale=scale)
        print(f"shot: {p}")
        return str(p)

    def focus(self) -> bool:
        return screen.focus()


def serve() -> None:
    token = secrets.token_hex(16)
    TOKEN_FILE.write_text(token)
    bench = Bench()
    ns: dict = {
        "bench": bench, "pad": bench.pad, "Btn": Btn, "Dir": Dir, "time": time,
        "tap": bench.tap, "taps": bench.taps, "hold": bench.hold,
        "release": bench.release, "shot": bench.shot, "focus": bench.focus,
        "state": bench.state, "proc": bench.proc, "reader": bench.reader,
        "screen": screen, "xinput_slots": xinput_slots, "struct": struct,
        "GameNotRunning": GameNotRunning, "ROOT": ROOT, "SHOTS": SHOTS,
    }
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", PORT))
    srv.listen(4)
    print(f"session up on 127.0.0.1:{PORT}, pad slots {sorted(xinput_slots())}",
          flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                try:
                    n = struct.unpack("<I", _recvn(conn, 4))[0]
                    msg = json.loads(_recvn(conn, n).decode("utf-8"))
                except Exception:
                    continue
                if not secrets.compare_digest(msg.get("token", ""), token):
                    _send(conn, {"out": "", "err": "bad token"})
                    continue
                if msg.get("code") == "__quit__":
                    _send(conn, {"out": "bye", "err": ""})
                    break
                buf = io.StringIO()
                err = ""
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    try:
                        exec(compile(msg["code"], "<snippet>", "exec"), ns)
                    except BaseException:
                        err = traceback.format_exc()
                _send(conn, {"out": buf.getvalue(), "err": err})
    finally:
        bench.pad.close()
        with contextlib.suppress(OSError):
            TOKEN_FILE.unlink()
        srv.close()


def _recvn(conn: socket.socket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            raise ConnectionError("closed")
        data += chunk
    return data


def _send(conn: socket.socket, obj: dict) -> None:
    raw = json.dumps(obj).encode("utf-8")
    try:
        conn.sendall(struct.pack("<I", len(raw)) + raw)
    except OSError:
        # the caller went away (an interrupted tools/run.py): keep serving,
        # since exiting unplugs the bot's pad and pauses the game
        print("caller gone, output dropped:", obj.get("out", "")[-2000:], flush=True)


if __name__ == "__main__":
    serve()

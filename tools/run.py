"""Send Python to the running tools/session.py and print what it printed.

    python tools/run.py "tap('start'); shot('title')"
    python tools/run.py -f some_script.py
    python tools/run.py --quit
"""
from __future__ import annotations

import json
import os
import socket
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = int(os.environ.get("MKX_SESSION_PORT", "47310"))


def call(code: str, timeout: float = 600.0) -> dict:
    token = (ROOT / ".session_token").read_text().strip()
    raw = json.dumps({"token": token, "code": code}).encode("utf-8")
    with socket.create_connection(("127.0.0.1", PORT), timeout=timeout) as s:
        s.sendall(struct.pack("<I", len(raw)) + raw)
        n = struct.unpack("<I", _recvn(s, 4))[0]
        return json.loads(_recvn(s, n).decode("utf-8"))


def _recvn(s: socket.socket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = s.recv(n - len(data))
        if not chunk:
            raise ConnectionError("session closed the connection")
        data += chunk
    return data


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    if args[0] == "--quit":
        code = "__quit__"
    elif args[0] == "-f":
        code = Path(args[1]).read_text(encoding="utf-8")
    elif args[0] == "-":
        code = sys.stdin.read()
    else:
        code = "\n".join(args)
    res = call(code)
    if res["out"]:
        print(res["out"], end="" if res["out"].endswith("\n") else "\n")
    if res["err"]:
        print(res["err"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

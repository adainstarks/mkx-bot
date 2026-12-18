"""Checks for mkx/online_who.py (12-12): which person each online run was against, kept as a keyed hash.

A fake process lays the game's records out as the disassembly reads them (GFGOnline + 0xF8 -> MKOnlineGame,
+ 0xB0 -> the game mode, its small ids and its TMap of OnlineClientInfo). No game needed.
"""
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mkx.online_who as ow  # noqa: E402
from mkx.mem import ReadError  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, got=None) -> None:
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  (got {got!r})"))
    if not ok:
        fails.append(name)


BASE = 0x7FF600000000                     # where the exe is loaded (rebase)


class FakeProc:
    def __init__(self):
        self.mem: dict[int, bytes] = {}
        self.bad: set[int] = set()

    def rebase(self, va: int) -> int:
        return va - 0x140000000 + BASE

    def put(self, a: int, b: bytes) -> None:
        self.mem[a] = b

    def read(self, a: int, n: int) -> bytes:
        for base, data in self.mem.items():
            if base <= a and a + n <= base + len(data) and base not in self.bad:
                return data[a - base:a - base + n]
        raise ReadError(f"{a:#x}")

    def try_read(self, a: int, n: int):
        try:
            return self.read(a, n)
        except ReadError:
            return None

    def ptr(self, a: int) -> int:
        return struct.unpack("<Q", self.read(a, 8))[0]

    def i32(self, a: int) -> int:
        return struct.unpack("<i", self.read(a, 4))[0]


GAME, MODE, IDS, CLIENTS, DATA = 0x10000, 0x20000, 0x30000, 0x40000, 0x50000
ME_ID, HIM_ID = "76561198000000001", "76561198000000002"


def client(small: int, text: str) -> bytes:
    b = bytearray(1 + 0x40 + 16)
    b[0] = small
    t = text.encode()
    b[1:1 + len(t)] = t
    return bytes(b)


def online(vft=0x142671738, small=(3, 1), clients=((1, 0x61000, HIM_ID), (3, 0x62000, ME_ID)), extra=(), local=3):
    p = FakeProc()
    p.put(p.rebase(ow.GFG_ONLINE), bytes(ow.ONLINE_GAME) + struct.pack("<Q", GAME))
    game = bytearray(ow.GAME_MODE) + struct.pack("<Q", MODE)
    game[ow.LOCAL_ID] = local
    p.put(GAME, bytes(game))
    mode = bytearray(0x40)
    struct.pack_into("<Q", mode, 0, p.rebase(vft))
    struct.pack_into("<Q", mode, ow.MODE_CLIENTS, CLIENTS)
    struct.pack_into("<Qi", mode, ow.MODE_IDS, IDS, len(small))
    p.put(MODE, bytes(mode))
    p.put(IDS, bytes(small) + bytes(14))
    els = list(clients) + list(extra)
    p.put(CLIENTS, bytes(ow.CLIENT_MAP) + struct.pack("<Qi", DATA, len(els)))
    data = bytearray(ow.ELEMENT * len(els))
    for j, (key, at, text) in enumerate(els):
        data[ow.ELEMENT * j] = key
        struct.pack_into("<Q", data, ow.ELEMENT * j + 8, at)
        if text is not None:
            p.put(at, client(key if not text.startswith("!") else 99, text.lstrip("!")))
    p.put(DATA, bytes(data))
    return p


KEY = b"k" * 32
# 1. outside online play, or a mode that names players another way
p = online()
p.mem[p.rebase(ow.GFG_ONLINE)] = bytes(ow.ONLINE_GAME) + struct.pack("<Q", 0)
check("not online (no game) -> None", ow.read(p, KEY) is None)
check("ranked ladder's own GetPlayerName -> None", ow.read(online(vft=0x142671EB8), KEY) is None)
check("team battle -> None", ow.read(online(vft=0x142671AF8), KEY) is None)

# 2. a King of the Hill lobby: fighter 1 is client 3 (us), fighter 2 client 1
got = ow.read(online(), KEY)
check("koth: both fighters read", got is not None and got["ids"] == [ow.who_id(ME_ID, KEY), ow.who_id(HIM_ID, KEY)],
      got)
check("koth: mode and clients", got["mode"] == "koth" and got["clients"] == 2, got)
check("koth: the ids look like Steam IDs", got["steam_like"] == [True, True], got)
check("the raw id text is never in the result", ME_ID not in repr(got) and HIM_ID not in repr(got), got)
check("ids are 10 hex characters", all(len(i) == 10 and int(i, 16) >= 0 for i in got["ids"]), got)
check("koth: local is the fighter this PC plays (1st)", got["local"] == 0, got)
got1 = ow.read(online(vft=0x142671418, small=(1, 3)), KEY)
check("1v1, sides swapped: the ids follow the fighters", got1["mode"] == "1v1"
      and got1["ids"] == [ow.who_id(HIM_ID, KEY), ow.who_id(ME_ID, KEY)], got1)
check("1v1, sides swapped: local follows (2nd)", got1["local"] == 1, got1)
got2 = ow.read(online(small=(3, 1, 7), local=7, extra=((7, 0x64000, "76561198000000007"),)), KEY)
check("this PC waiting in the King of the Hill queue: local None, fighters still read", got2["local"] is None
      and got2["ids"] == [ow.who_id(ME_ID, KEY), ow.who_id(HIM_ID, KEY)], got2)
p = online()
blk = p.mem.pop(GAME)                            # a hole where the local id is; the mode pointer still there
p.put(GAME, blk[:ow.LOCAL_ID])
p.put(GAME + ow.LOCAL_ID + 8, blk[ow.LOCAL_ID + 8:])
got3 = ow.read(p, KEY)
check("local id unreadable -> local None, the rest read", got3 is not None and got3["local"] is None
      and got3["ids"] == [ow.who_id(ME_ID, KEY), ow.who_id(HIM_ID, KEY)], got3)

# 3. a lobby with a freed element and a third client (King of the Hill spectator)
got = ow.read(online(small=(3, 1, 7), clients=((1, 0x61000, HIM_ID), (5, 0x63000, "!76561198000000009"),
                                                (3, 0x62000, ME_ID), (7, 0x64000, "76561198000000007"))), KEY)
check("a freed element (record's small id differs) is skipped", got["clients"] == 3, got)
check("spectators do not move the fighters", got["ids"] == [ow.who_id(ME_ID, KEY), ow.who_id(HIM_ID, KEY)], got)

# 4. one client's record not there yet
got = ow.read(online(clients=((1, 0x61000, None), (3, 0x62000, ME_ID))), KEY)
check("a record not readable -> that fighter None", got is not None and got["ids"][1] is None
      and got["ids"][0] == ow.who_id(ME_ID, KEY), got)
got = ow.read(online(clients=((1, 0x61000, None), (3, 0x62000, None))), KEY)
check("no record readable -> None", got is None, got)

# 5. failed reads never raise
p = online()
p.bad.add(IDS)
check("an unreadable id array -> None", ow.read(p, KEY) is None)
p = online()
p.bad.add(DATA)
check("an unreadable client map -> None", ow.read(p, KEY) is None)
p = online(small=(3,))
check("fewer than 2 fighters -> None", ow.read(p, KEY) is None)
check("an empty process -> None", ow.read(FakeProc(), KEY) is None)

# 6. the key: made once, kept, and it changes every id
with tempfile.TemporaryDirectory() as d:
    old = ow.KEY_PATH
    ow.KEY_PATH = Path(d) / "sub" / "key.bin"
    try:
        a = ow.who_id(ME_ID)
        k = ow.KEY_PATH.read_bytes()
        b = ow.who_id(ME_ID)
        check("key: made on first use (32 random bytes) and kept", len(k) == 32 and a == b, (len(k), a, b))
        check("key: another key gives another id", ow.who_id(ME_ID, b"z" * 32) != a)
    finally:
        ow.KEY_PATH = old
check("different people, different ids", ow.who_id(ME_ID, KEY) != ow.who_id(HIM_ID, KEY))

print(f"\n{len(fails)} failed" if fails else "\nall passed")
sys.exit(1 if fails else 0)

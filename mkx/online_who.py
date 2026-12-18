"""Which person each online run was against (12-12), from the game's online client records.

Found by disassembly of MK10.exe with its PDB (tools/pdb_disasm.py); not yet read in an online match:
  - GFGOnline (a static FGOnline) + 0xF8 is the online game, MKOnlineGame (FGOnline::GetGame); 0 outside online.
  - The game's + 0xB0 is its game mode. Private 1v1 and King of the Hill lobbies (MKOnlineGameMode_1v1 / _KOTH,
    told apart by their vftables) answer GetPlayerName(i) with MKOnlineGameMode::GetPlayerName, which reads:
      the small id of the client playing fighter i: byte i of the TArray<uchar> at mode + 0x20 (count at + 0x28);
      the clients: a TMap<uchar small id, OnlineClientInfo*> at [mode + 0x18] + 0x40 (24-byte elements: the key
      byte at + 0, the value at + 8; element count at + 8).
  - OnlineClientInfo: the small id at + 0 and the player's Steam ID, as text, at + 1 (64 bytes)
    (OnlineClientInfo::OnlineClientInfo / GetSmallID / GetName). The fight HUD turns that text into the Steam
    profile name (FightHUD_SetOnlinePlayerName -> getSteamProfileName: convertFStringToUint64, SteamFriends).
  - MKOnlineGame + 0x38 is m_LocalSmallID, this PC's own small id: "local" is the fighter it plays, a check on
    the read (it must be the side the bot plays).
  Checked against Ghidra's decompile and the PDB's type dump on Hamilton (12-12 08:03, jobs 92579 / 92580): the
  offsets above, the 24-byte element, the value at + 8, OnlineClientInfo (m_SmallID + 0, m_Name char[64] + 1).

Only a keyed hash of that text is kept (who_id: 10 hex characters, HMAC-SHA256 with a random key made once on
this PC and kept outside the repo, ~/.mkx-who/key.bin), never the ID itself: enough to tell the same person
across runs, and nothing off this PC can turn it back into the account. Read-only; a failed read gives None.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct
from pathlib import Path

from .mem import ReadError

GFG_ONLINE = 0x143319030           # FGOnline, a static object (MKXHook-style address)
ONLINE_GAME = 0xF8                  # FGOnline::GetGame: the MKOnlineGame, 0 outside online play
GAME_MODE = 0xB0                    # MKOnlineGame -> its MKOnlineGameMode
LOCAL_ID = 0x38                     # MKOnlineGame.m_LocalSmallID: this PC's own small id
MODE_IDS = 0x20                     # TArray<uchar>: the small id of the client playing each fighter
MODE_CLIENTS = 0x18                 # -> an object whose + 0x40 is the TMap<uchar, OnlineClientInfo*>
CLIENT_MAP = 0x40
ELEMENT = 24                        # TMap element: key byte, padding, value pointer at + 8, hash link
NAME_LEN = 0x40                     # OnlineClientInfo + 1: 64 bytes of text
MODES = {0x142670BD8: "base", 0x142671418: "1v1", 0x142671738: "koth"}   # vftables that use GetPlayerName
KEY_PATH = Path.home() / ".mkx-who" / "key.bin"


def _key() -> bytes:
    try:
        k = KEY_PATH.read_bytes()
        if len(k) >= 16:
            return k
    except OSError:
        pass
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    k = os.urandom(32)
    KEY_PATH.write_bytes(k)
    return k


def who_id(text: str, key: bytes | None = None) -> str:
    """The keyed hash kept in place of an online player's id."""
    return hmac.new(key if key is not None else _key(), text.encode("utf-8", "replace"),
                    hashlib.sha256).hexdigest()[:10]


def read_texts(proc) -> dict | None:
    """{"texts": [fighter 1's id text or None, fighter 2's], "mode": "1v1" / "koth" / "base", "clients": n,
    "local": the fighter (0 / 1) this PC plays, None if neither or not read}, or None outside an online 1v1 / King of the Hill game or when any read fails. The texts are the raw ids:
    hash them (read) before they go anywhere."""
    try:
        game = proc.ptr(proc.rebase(GFG_ONLINE) + ONLINE_GAME)
        if not game:
            return None
        mode = proc.ptr(game + GAME_MODE)
        if not mode:
            return None
        vt = proc.ptr(mode)
        kind = next((name for va, name in MODES.items() if proc.rebase(va) == vt), None)
        if kind is None:
            return None
        ids_at, n_ids = proc.ptr(mode + MODE_IDS), proc.i32(mode + MODE_IDS + 8)
        if not ids_at or not 2 <= n_ids <= 16:
            return None
        small = list(proc.read(ids_at, 2))
        clients = proc.ptr(mode + MODE_CLIENTS)
        if not clients:
            return None
        data, num = proc.ptr(clients + CLIENT_MAP), proc.i32(clients + CLIENT_MAP + 8)
        if not data or not 0 < num <= 64:
            return None
        raw = proc.read(data, ELEMENT * num)
        texts: dict[int, str] = {}
        for j in range(num):
            key = raw[ELEMENT * j]
            info = struct.unpack_from("<Q", raw, ELEMENT * j + 8)[0]
            if not info or key in texts:
                continue
            rec = proc.try_read(info, 1 + NAME_LEN)
            if rec is None or rec[0] != key:         # a freed element, or not a client record
                continue
            text = rec[1:].split(b"\0", 1)[0].decode("utf-8", "replace").strip()
            if text and text.isprintable():
                texts[key] = text
        mine = proc.try_read(game + LOCAL_ID, 1)
        local = small.index(mine[0]) if mine and mine[0] in small else None
        return {"texts": [texts.get(s) for s in small], "mode": kind, "clients": len(texts), "local": local}
    except (ReadError, struct.error, IndexError):
        return None


def read(proc, key: bytes | None = None) -> dict | None:
    """{"ids": [who_id of fighter 1 or None, of fighter 2], "mode": ..., "clients": n, "local": 0 / 1 / None,
    "steam_like": [bool, bool] (the text was 17 digits, as a Steam ID is)} or None (see read_texts)."""
    got = read_texts(proc)
    if got is None or not any(got["texts"]):
        return None
    texts = got.pop("texts")
    got["ids"] = [who_id(t, key) if t else None for t in texts]
    got["steam_like"] = [bool(t and t.isdigit() and len(t) == 17) for t in texts]
    return got

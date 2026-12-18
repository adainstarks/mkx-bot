"""Checks for mkx/loadwait.py (12-08: what a dead first fight's setup waits on;
the game state, the load screen and the texture streamer, read from memory).

    "C:\\Program Files\\Python312\\python.exe" tools/test_loadwait.py

1. a fake game in memory: game state, load screen, streamer switches and
   limits, which textures count as waiting (the game's own rule:
   WantedMips > ResidentMips) and what is read from each
2. the offsets against the game file: the 53 bytes of
   FStreamingManagerTexture::AreThereTexturesWaitingToBeStreamedIn
   (0x141366A60) disassembled (skipped without capstone or the game)
3. a running training copy, read only (skipped when none is running)
"""
from __future__ import annotations

import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mkx import loadwait as L  # noqa: E402

FAILS: list[str] = []


def check(name, ok, detail=""):
    """check(name, bool[, detail]) or check(name, got, want): the second form compares."""
    if not isinstance(ok, bool):
        got, want = ok, detail
        ok = got == want
        detail = f"got {got!r}, want {want!r}"
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


IMAGE = 0x140000000
BASE = 0x7FF600000000            # where the fake game's image is "loaded"


class FakeGame:
    """Sparse memory: the image's globals at BASE + (va - IMAGE), heap objects elsewhere."""

    def __init__(self):
        self.mem: dict[int, int] = {}
        self.next = 0x10000000

    def rebase(self, va):
        return BASE + va - IMAGE

    def put(self, a, data: bytes):
        for i, b in enumerate(data):
            self.mem[a + i] = b

    def alloc(self, n):
        a, self.next = self.next, self.next + ((n + 0xFFF) & ~0xFFF) + 0x1000
        self.put(a, bytes(n))
        return a

    def read(self, a, n):
        try:
            return bytes(self.mem[a + i] for i in range(n))
        except KeyError:
            raise OSError(f"read {a:#x}+{n}") from None

    def ptr(self, a):
        return struct.unpack("<Q", self.read(a, 8))[0]

    def u64(self, a):
        return struct.unpack("<Q", self.read(a, 8))[0]

    def i32(self, a):
        return struct.unpack("<i", self.read(a, 4))[0]

    def u32(self, a):
        return struct.unpack("<I", self.read(a, 4))[0]

    def wstr(self, a, n):
        return self.read(a, n * 2).decode("utf-16-le").split("\0", 1)[0]


def fstring(g: FakeGame, s: str) -> bytes:
    if not s:
        return struct.pack("<Qii", 0, 0, 0)
    a = g.alloc(len(s) * 2 + 2)
    g.put(a, (s + "\0").encode("utf-16-le"))
    return struct.pack("<Qii", a, len(s) + 1, len(s) + 1)


def texture(g: FakeGame, resident, requested, pending, flags, tfc) -> int:
    t = g.alloc(0x1D8)
    g.put(t + L.TX_FLAGS, struct.pack("<I", flags))
    g.put(t + L.TX_REQUESTED, struct.pack("<ii", requested, resident))
    g.put(t + L.TX_TFC_NAME, fstring(g, tfc))
    g.put(t + L.TX_PENDING, struct.pack("<i", pending))
    return t


def record(tex, mips, resident, requested, wanted, lo, hi, status=0, group=0, ffl=0, flags=0) -> bytes:
    r = bytearray(L.ST_SIZE)
    struct.pack_into(L.ST_HEAD, r, 0, tex, mips, resident, requested, wanted, lo, hi)
    struct.pack_into("<i", r, L.ST_REQUEST_STATUS, status)
    struct.pack_into("<i", r, L.ST_LOD_GROUP, group)
    struct.pack_into("<i", r, L.ST_FORCE_FULLY_LOAD, ffl)
    struct.pack_into("<I", r, L.ST_FLAGS, flags)
    return bytes(r)


def make_game(state=1, item=True, item_id=7, records=None, count=None, streamer=True, pause_in=1,
              pool_mb=4096, used_mb=4080):
    g = FakeGame()
    gi = g.alloc(0x2708)
    g.put(g.rebase(L.GFG_GAME_INFO), struct.pack("<Q", gi))
    g.put(gi + L.FG_GAME_STATE, struct.pack("<ii", state, 2))
    g.put(gi + L.FG_LOAD_SCREEN_ITEM + 0x10, struct.pack("<Q", 0xABC000 if item else 0))
    g.put(gi + L.FG_LOAD_SCREEN_ITEM + 0x18, struct.pack("<I", item_id))
    rhi = g.alloc(0x100)
    g.put(g.rebase(L.G_D3D11_RHI), struct.pack("<Q", rhi))
    g.put(rhi + L.RHI_POOL_SIZE, struct.pack("<QQ", pool_mb << 20, used_mb << 20))
    if not streamer:
        g.put(g.rebase(L.G_STREAMING_MANAGER_TEXTURE), struct.pack("<Q", 0))
        return g
    st = g.alloc(0x88)
    g.put(g.rebase(L.G_STREAMING_MANAGER_TEXTURE), struct.pack("<Q", st))
    records = records if records is not None else []
    data = g.alloc(max(1, len(records)) * L.ST_SIZE)
    for i, r in enumerate(records):
        g.put(data + i * L.ST_SIZE, r)
    n = len(records) if count is None else count
    g.put(st + L.SM_TEXTURES, struct.pack("<Qii", data, n, n))
    g.put(st + L.SM_ACTIVE, struct.pack("<Qii", 0, 2, 2))
    g.put(st + L.SM_SUSPEND_TICKS, struct.pack("<i", 3))
    g.put(st + L.SM_USE_MIN_REQUEST, struct.pack("<i", 1))
    g.put(st + L.SM_LIMITS, struct.pack("<4Q", 100 << 20, 50 << 20, 30 << 20, 20 << 20))
    g.put(st + L.SM_MIN_REQUESTED_MIPS, struct.pack("<i", 7))
    g.put(st + L.SM_PAUSE_IN, struct.pack("<iii", pause_in, 0, 0))
    return g


# ---- 1. the fake game
print("1. a fake game in memory")
g = make_game()
check("game state 1 is GS_LOADING_FIGHT, mode 2, load screen up",
      L.fight_setup(g), {"game_state": "GS_LOADING_FIGHT", "game_mode": 2, "load_screen_up": True})
check("GS_PLAY (8) with no load screen (id 0xFFFFFFFF)",
      L.fight_setup(make_game(state=8, item_id=0xFFFFFFFF)),
      {"game_state": "GS_PLAY", "game_mode": 2, "load_screen_up": False})
check("a null screen object is no load screen", L.fight_setup(make_game(item=False))["load_screen_up"] is False)
check("an unknown state number is kept as the number", L.fight_setup(make_game(state=99))["game_state"], 99)

g = make_game(records=[])           # textures built in the same fake memory below
t1 = texture(g, resident=6, requested=6, pending=0, flags=1, tfc="CharTextures")
t2 = texture(g, resident=5, requested=8, pending=1, flags=3, tfc="")
recs = [record(0x1, 10, 10, 10, 10, 1, 10),                                   # complete
        record(t1, 11, 6, 6, 9, 1, 11, status=0, group=2, ffl=1, flags=0),      # waiting, not ready
        record(t2, 9, 5, 8, 8, 1, 9, status=2, group=6, ffl=0, flags=1 | 2),    # waiting, ready, in flight
        record(0x2, 12, 9, 9, 7, 1, 12)]                                       # streaming out: not waiting
st = g.ptr(g.rebase(L.G_STREAMING_MANAGER_TEXTURE))
data = g.alloc(len(recs) * L.ST_SIZE)
for i, r in enumerate(recs):
    g.put(data + i * L.ST_SIZE, r)
g.put(st + L.SM_TEXTURES, struct.pack("<Qii", data, len(recs), len(recs)))
ts = L.texture_streaming(g)
check("4 streaming textures, 2 active, 2 waiting (wanted > resident only)",
      (ts["textures"], ts["active"], ts["waiting_count"], [w["i"] for w in ts["waiting"]]), (4, 2, 2, [1, 2]))
check("the switches and limits",
      ({k: ts[k] for k in ("pause_in", "pause_out", "force_stream_in_all", "suspend_ticks",
                           "use_min_request_limit", "min_requested_mips")}, ts["limits_mb"]),
      ({"pause_in": 1, "pause_out": 0, "force_stream_in_all": 0, "suspend_ticks": 3, "use_min_request_limit": 1,
        "min_requested_mips": 7},
       {"hysteresis": 100.0, "drop_mips": 50.0, "stop_increasing": 30.0, "stop_streaming": 20.0}))
w1, w2 = ts["waiting"]
check("a waiting texture that is not ready: its record and its texture's own state",
      w1, {"i": 1, "mips": 11, "resident": 6, "requested": 6, "wanted": 9, "min": 1, "max": 11, "request_status": 0,
           "group": "Character", "force_fully_load": 1, "ready": False, "in_flight": False,
           "in_active_array": False, "cancel_pending": False, "tex_resident": 6, "tex_requested": 6,
           "tex_pending": 0, "tex_flags": 1, "tfc": "CharTextures"})
check("a waiting texture with a request in flight (no file name: empty FString)",
      {k: w2[k] for k in ("ready", "in_flight", "request_status", "group", "tex_pending", "tex_flags", "tfc")},
      {"ready": True, "in_flight": True, "request_status": 2, "group": "Effects", "tex_pending": 1, "tex_flags": 3,
       "tfc": ""})
lim = L.texture_streaming(g, limit=1)
check("limit 1: the count stays 2, one texture listed with its texture's state",
      (lim["waiting_count"], len(lim["waiting"]), "tfc" in lim["waiting"][0]), (2, 1, True))
bad = make_game(records=[record(0xDEAD0000, 9, 1, 1, 5, 1, 9, flags=1)])
bw = L.texture_streaming(bad)
check("a texture that cannot be read is noted, not raised",
      (bw["waiting_count"], "tex_error" in bw["waiting"][0]), (1, True))
for n in (-1, L.MAX_TEXTURES + 1):
    e = L.texture_streaming(make_game(records=[], count=n))
    check(f"a texture count of {n} is a bad read: error, no list", ("error" in e, "waiting" in e), (True, False))
check("no streamer: said so", L.texture_streaming(make_game(streamer=False)), {"streamer": None})
check("the pool: 4096 MB, 4080 used, 16 free (under the 18 MB stop-increasing limit of the copies)",
      ts["pool"], {"stats_on": True, "pool_mb": 4096.0, "used_mb": 4080.0, "free_mb": 16.0})
check("a pool size of 0: no figures (RHIGetTextureMemoryStats returns 0, the limits are off)",
      L.texture_pool(make_game(pool_mb=0, used_mb=700)), {"stats_on": False, "pool_mb": 0.0, "used_mb": 700.0})
check("summary: the pool's free memory, or 'stats off'",
      (L.summary(g)["pool_free_mb"], L.summary(make_game(pool_mb=0))["pool_free_mb"]), (16.0, "stats off"))
s = L.summary(g)
check("summary: state, load screen, 2 waiting, the pause switch, the first ones",
      (s["game_state"], s["load_screen_up"], s["textures_waiting"], s["pause_in"], s["suspend_ticks"],
       [x["tfc"] for x in s["waiting_first"]]),
      ("GS_LOADING_FIGHT", True, 2, 1, 3, ["CharTextures", ""]))


class Broken:
    def rebase(self, va):
        return va

    def __getattr__(self, name):
        def fail(*a, **k):
            raise OSError("no access")
        return fail


sb = L.summary(Broken())
check("summary on a process that cannot be read: errors noted, nothing raised",
      ("fight_setup_error" in sb, "streaming_error" in sb), (True, True))

# ---- 2. the offsets against the game's own code
print("2. the offsets against the game file")
EXE = r"C:\Program Files (x86)\Steam\steamapps\common\MK10\Binaries\Retail\MK10.exe"
try:
    import capstone
except ImportError:
    capstone = None
if capstone is None or not os.path.exists(EXE):
    print("skip  (capstone or the game file missing)")
else:
    raw = open(EXE, "rb").read()
    pe = struct.unpack_from("<I", raw, 0x3C)[0]
    nsec, optsz = struct.unpack_from("<H", raw, pe + 6)[0], struct.unpack_from("<H", raw, pe + 20)[0]

    def file_off(va):
        rva = va - IMAGE
        for i in range(nsec):
            o = pe + 24 + optsz + 40 * i
            vsize, sva, rsize, rptr = struct.unpack_from("<IIII", raw, o + 8)
            if sva <= rva < sva + max(vsize, rsize):
                return rptr + rva - sva
        raise ValueError(hex(va))

    fn = 0x141366A60
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    ins = [f"{i.mnemonic} {i.op_str}" for i in md.disasm(raw[file_off(fn):file_off(fn) + 53], fn)]
    text = " | ".join(ins)
    check("the count is read at streamer + 0x10 (the TArray's num after its data pointer at + 8)",
          f"dword ptr [rcx + {L.SM_TEXTURES + 8:#x}]" in text and f"qword ptr [r9 + {L.SM_TEXTURES}]" in text, text)
    check(f"records are {L.ST_SIZE:#x} bytes", f"imul rdx, rdx, {L.ST_SIZE:#x}" in text, text)
    check("waiting = [record + 0x14] (WantedMips) greater than [record + 0xc] (ResidentMips)",
          "mov ecx, dword ptr [rdx + 0xc]" in text and "cmp dword ptr [rdx + 0x14], ecx" in text and "jg " in text,
          text)
    fn2 = 0x141041120          # RHIGetTextureMemoryStats
    ins2 = list(md.disasm(raw[file_off(fn2):file_off(fn2) + 50], fn2))
    text2 = " | ".join(f"{i.mnemonic} {i.op_str}" for i in ins2)
    first = ins2[0]
    rip_target = first.address + first.size + int(first.op_str.split("+ ")[1].rstrip("]"), 16)
    check("the pool's free memory = [GD3D11RHI + 0xf0] - [+ 0xf8], none when [+ 0xf0] is 0",
          rip_target == L.G_D3D11_RHI and f"cmp qword ptr [r8 + {L.RHI_POOL_SIZE:#x}], 0" in text2
          and f"sub rax, qword ptr [r8 + {L.RHI_POOL_USED:#x}]" in text2, f"{rip_target:#x} {text2}")
    check("the module's record layout matches: ResidentMips 0xc, WantedMips 0x14",
          struct.calcsize(L.ST_HEAD) == 0x20 and struct.unpack_from(L.ST_HEAD, record(0, 1, 2, 3, 4, 5, 6))[2:5]
          == (2, 3, 4))

# ---- 3. a running training copy (read only)
print("3. a running training copy")
try:
    import psutil
    from mkx.mem import Process
    pids = [p.pid for p in psutil.process_iter(["name", "cmdline"])
            if p.info["name"] == "MK10.exe" and "-nostartupmovies" in " ".join(p.info["cmdline"] or [])]
except Exception as e:      # noqa: BLE001
    pids = []
    print(f"skip  ({e!r})")
if not pids:
    print("skip  (no training copy running)")
else:
    p = Process.attach(pid=pids[0])
    try:
        fs, tsr = L.fight_setup(p), L.texture_streaming(p)
    finally:
        p.close()
    check(f"copy {pids[0]}: game state and mode read ({fs})",
          isinstance(fs["game_state"], str) and fs["game_mode"] in range(0, 64))
    check(f"copy {pids[0]}: the streamer's list read ({tsr.get('textures')} textures, "
          f"{tsr.get('waiting_count')} waiting, pause_in {tsr.get('pause_in')})",
          "error" not in tsr and 0 < tsr.get("textures", 0) <= L.MAX_TEXTURES and tsr.get("pause_in") in (0, 1))
    check(f"copy {pids[0]}: the texture pool read ({tsr.get('pool')})",
          isinstance(tsr.get("pool"), dict) and tsr["pool"]["pool_mb"] > 0)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)

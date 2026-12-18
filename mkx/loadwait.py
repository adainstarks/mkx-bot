"""What a fight that never starts is waiting on (12-08: the dead first fights,
the loading-screen hang of 12-04, 12-06, 12-07 and 12-08; docs/HISTORY.md).
Memory reads only, no hooks.

After a practice jump the game runs SetupFight (0x14049D120) under the load
screen; the screen comes down when it returns (or when the script calls
HideLoadScreen). A dead copy shows the load screen with the bar full while the
main thread keeps ticking (UMK10GameEngine::Tick -> FGLoadScreen::SetProgressBar
in its stacks), so the setup is in one of its waits. Past the load bar,
WaitForXrayTextures (0x1404A7D50) waits only in Practice mode (every training
copy): it loops while FStreamingManagerTexture::
AreThereTexturesWaitingToBeStreamedIn (0x141366A60) finds a streaming texture
whose WantedMips > ResidentMips. LoadCharacterFatalitiesWatcher,
FinishTextureStreaming and IsLoading use the same check. The streamer holds a
texture back (FStreamingManagerTexture::StartStreaming 0x141384260) while
streaming-in is paused, while the pool's free memory is at or under
MemoryStopIncreasingLimit, under the min-request rule, while the texture is not
ready for streaming, or while a mip request is still pending
(UTexture2D::PendingMipChangeRequestStatus). This reads all of those, plus the
game state (GS_LOADING_FIGHT until SetupFight is done, then GS_PLAY) and
whether the load screen is up, and the pool's free memory those limits compare
against (RHIGetTextureMemoryStats: GD3D11RHI TexturePoolSize - CurrentTextureMemorySize).

Layouts from Ghidra on Hamilton (12-08): data/ghidra/types_texstream.txt,
types_padowner.txt, decomp_texstream/, decomp_loadscreen/. The check itself was
also read from the game file (capstone): data = streamer+0x08, count =
streamer+0x10, 0x70-byte records, waiting if [+0x14] > [+0x0C].
"""
from __future__ import annotations

import struct

GFG_GAME_INFO = 0x1430DBA00     # FG_GAME_INFO* GFGGameInfo
FG_GAME_STATE = 0x1988          # GAME_STATE
FG_GAME_MODE = 0x198C           # GAME_MODES (2 = Practice)
FG_LOAD_SCREEN_ITEM = 0x2080    # MKItem: the screen object at +0x10, its id at +0x18 (0xFFFFFFFF = none)
GAME_STATES = ("GS_INIT", "GS_LOADING_FIGHT", "GS_ATTRACT", "GS_MAINMENU", "GS_ONLINE", "GS_KOTH",
               "GS_PROFILES", "GS_PSELECT", "GS_PLAY", "GS_GAME_OVER", "GS_MOVIE", "GS_FATALITY",
               "GS_LADDER", "GS_INVALID")

G_STREAMING_MANAGER_TEXTURE = 0x14347ECB8   # FStreamingManagerTexture* GStreamingManagerTexture
# FStreamingManagerTexture (0x88 bytes)
SM_TEXTURES = 0x08              # TArray<FStreamingTexture>: data, num, max
SM_ACTIVE = 0x18                # TArray<int> ActiveStreamingTextures
SM_SUSPEND_TICKS = 0x38         # RemainingTicksToSuspendActivity (3 while free memory < stop-streaming limit)
SM_USE_MIN_REQUEST = 0x48       # bUseMinRequestLimit
SM_LIMITS = 0x50                # u64 x4: hysteresis, drop mip levels, stop increasing, stop streaming
SM_MIN_REQUESTED_MIPS = 0x70    # MinRequestedMipsToConsider
SM_PAUSE_IN, SM_PAUSE_OUT, SM_FORCE_ALL = 0x7C, 0x80, 0x84
# FStreamingTexture (0x70 bytes)
ST_SIZE = 0x70
ST_HEAD = "<Qiiiiii"            # Texture, MipCount, ResidentMips, RequestedMips, WantedMips, MinAllowed, MaxAllowed
ST_REQUEST_STATUS, ST_LOD_GROUP, ST_FORCE_FULLY_LOAD, ST_FLAGS = 0x58, 0x5C, 0x68, 0x6C
# ST_FLAGS bits: bReadyForStreaming 1, bInFlight 2, bIsInActiveArray 4, bHasCancelationPending 8
# UTexture2D
TX_FLAGS = 0x114                # bShouldBeProcessedByTextureStreaming 1, bHasCancelationPending 2,
#                                 bHasBeenLoadedFromPersistentArchive 4
TX_REQUESTED, TX_RESIDENT = 0x118, 0x11C
TX_TFC_NAME = 0x128             # FString TextureFileCacheName (the file its mips stream from)
TX_PENDING = 0x1D0              # PendingMipChangeRequestStatus (0 = no request in flight)
G_D3D11_RHI = 0x1433D4888       # FD3D11RHI* GD3D11RHI
RHI_POOL_SIZE, RHI_POOL_USED = 0xF0, 0xF8   # TexturePoolSize, CurrentTextureMemorySize (u64; RHIGetTextureMemoryStats:
#                                 free = size - used, and no figures at all, so no memory limits, when size is 0)
TEXTURE_GROUPS = ("World", "WorldNormalMap", "Character", "CharacterNormalMap", "Weapon", "WeaponNormalMap",
                  "Effects", "Skybox", "UI", "LightAndShadowMap", "RenderTarget", "Floor", "FullTesting",
                  "MobileFlattened", "Unassigned")
MAX_TEXTURES = 20000            # a count past this is a bad read, not a streamer


def fight_setup(p) -> dict:
    """Game state and mode, and whether the load screen is up."""
    gi = p.ptr(p.rebase(GFG_GAME_INFO))
    state = p.i32(gi + FG_GAME_STATE)
    item = p.ptr(gi + FG_LOAD_SCREEN_ITEM + 0x10)
    item_id = p.u32(gi + FG_LOAD_SCREEN_ITEM + 0x18)
    return {"game_state": GAME_STATES[state] if 0 <= state < len(GAME_STATES) else state,
            "game_mode": p.i32(gi + FG_GAME_MODE),
            "load_screen_up": bool(item) and item_id != 0xFFFFFFFF}


def texture_pool(p) -> dict:
    """The figure the streamer's memory limits compare against: the texture pool's
    free memory (12-08: 4,096 MB pools, ~0.7 GB used, on healthy copies)."""
    rhi = p.ptr(p.rebase(G_D3D11_RHI))
    size, used = p.u64(rhi + RHI_POOL_SIZE), p.u64(rhi + RHI_POOL_USED)
    out = {"stats_on": size != 0, "pool_mb": round(size / 2**20, 1), "used_mb": round(used / 2**20, 1)}
    if size:
        out["free_mb"] = round((size - used) / 2**20, 1)
    return out


def _fstring(p, a: int) -> str:
    data, num = p.ptr(a), p.i32(a + 8)
    if not data or not 0 < num <= 512:
        return ""
    return p.wstr(data, num)


def texture_streaming(p, limit: int = 30) -> dict:
    """The streamer's switches and limits, and every streaming texture that wants
    more mips than it has (the first `limit` with their texture's own state)."""
    st = p.ptr(p.rebase(G_STREAMING_MANAGER_TEXTURE))
    if not st:
        return {"streamer": None}
    data, n = p.ptr(st + SM_TEXTURES), p.i32(st + SM_TEXTURES + 8)
    limits = struct.unpack("<4Q", p.read(st + SM_LIMITS, 32))
    out: dict = {"textures": n, "active": p.i32(st + SM_ACTIVE + 8),
                 "pause_in": p.i32(st + SM_PAUSE_IN), "pause_out": p.i32(st + SM_PAUSE_OUT),
                 "force_stream_in_all": p.i32(st + SM_FORCE_ALL),
                 "suspend_ticks": p.i32(st + SM_SUSPEND_TICKS),
                 "use_min_request_limit": p.i32(st + SM_USE_MIN_REQUEST),
                 "min_requested_mips": p.i32(st + SM_MIN_REQUESTED_MIPS),
                 "limits_mb": dict(zip(("hysteresis", "drop_mips", "stop_increasing", "stop_streaming"),
                                       (round(v / 2**20, 1) for v in limits)))}
    try:
        out["pool"] = texture_pool(p)
    except Exception as e:
        out["pool"] = repr(e)
    if not 0 <= n <= MAX_TEXTURES or (n and not data):
        out["error"] = f"bad texture array: {n} at {data:#x}"
        return out
    raw = p.read(data, n * ST_SIZE) if n else b""
    waiting = []
    for i in range(n):
        o = i * ST_SIZE
        tex, mips, resident, requested, wanted, lo, hi = struct.unpack_from(ST_HEAD, raw, o)
        if wanted <= resident:
            continue
        (status,) = struct.unpack_from("<i", raw, o + ST_REQUEST_STATUS)
        (group,) = struct.unpack_from("<i", raw, o + ST_LOD_GROUP)
        (ffl,) = struct.unpack_from("<i", raw, o + ST_FORCE_FULLY_LOAD)
        (flags,) = struct.unpack_from("<I", raw, o + ST_FLAGS)
        w = {"i": i, "mips": mips, "resident": resident, "requested": requested, "wanted": wanted,
             "min": lo, "max": hi, "request_status": status,
             "group": TEXTURE_GROUPS[group] if 0 <= group < len(TEXTURE_GROUPS) else group,
             "force_fully_load": ffl, "ready": bool(flags & 1), "in_flight": bool(flags & 2),
             "in_active_array": bool(flags & 4), "cancel_pending": bool(flags & 8)}
        if len(waiting) < limit and tex:
            try:
                w.update(tex_resident=p.i32(tex + TX_RESIDENT), tex_requested=p.i32(tex + TX_REQUESTED),
                         tex_pending=p.i32(tex + TX_PENDING), tex_flags=p.u32(tex + TX_FLAGS) & 7,
                         tfc=_fstring(p, tex + TX_TFC_NAME))
            except Exception as e:      # a texture freed between the reads
                w["tex_error"] = repr(e)
        waiting.append(w)
    out["waiting_count"] = len(waiting)
    out["waiting"] = waiting[:limit]
    return out


def summary(p) -> dict:
    """The short form for a dead-fight message (never raises)."""
    out: dict = {}
    try:
        out.update(fight_setup(p))
    except Exception as e:
        out["fight_setup_error"] = repr(e)
    try:
        t = texture_streaming(p, limit=3)
        out["textures_waiting"] = t.get("waiting_count", t.get("error", t.get("streamer")))
        for k in ("pause_in", "suspend_ticks"):
            out[k] = t.get(k)
        pool = t.get("pool")
        out["pool_free_mb"] = pool.get("free_mb", "stats off") if isinstance(pool, dict) else pool
        out["waiting_first"] = [{k: w.get(k) for k in ("resident", "wanted", "ready", "in_flight", "tex_pending",
                                                        "group", "tfc")} for w in t.get("waiting", [])[:3]]
    except Exception as e:
        out["streaming_error"] = repr(e)
    return out

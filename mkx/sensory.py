"""The game AI's own knowledge of a fighter (found 12-03 with the PDB, checked
live on copy C): what move it last started and when, which attack last
reached it, and per-move frame data (MK10AISensoryInterface's AIAttackProps).
The bot uses it for exact recovery windows (whiff punishes).

Per fighter object: an MKProcItem-style handle at obj + 0xB020 (pointer) /
obj + 0xB028 (id), valid while the pointed object's own id (+8) equals it and
has bit 30 clear. In that sensory record:
  +0x38  TMap<uint, AIAttackProps>: data pointer, +0x40 count; entries of
         0xC8 bytes, key u32 at +0, the props at +8 (props +0 repeats the key)
  +0x10C last move hash (the props map key; not the proc's script-name hash)
  +0x124 tick that move started (game tick = GFGGameInfo + 0xD0, the fight frame)
  +0x15C / +0x160 / +0x164  the last attack that reached this fighter:
         move hash / tick / result (1 hit, 2 blocked)
AIAttackProps (0xB8): +0x10 first active tick, +0x14 last active tick,
+0x18 / +0x1C / +0x20 breakout tick on miss / hit / block (when the attacker
can act again), +0x24 / +0x28 the victim's hit / block stun, +0x68
damage, +0x6C block damage, +0x70 block requirement, +0x84 furthest reach.
Ticks count from the move's start, except the victim's two: those are stun
lengths counted from the contact tick (the victim's reached-by tick), so the
victim is free on reached tick + stun (12-07: block - victim_block - start
equals the move table's block advantage on 22 of 25 Raiden moves matched by
frame data, block - victim_block on none; the reached-by tick was the first
active tick in 6 of 7 blocked contacts, the 7th touched later). The props
key is not the script-name hash the move table uses. Frames the attacker
has left = breakout - (now - start), with the miss breakout unless the
victim's last reached-by record is this move (then hit or block).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from .mem import Process
from .state import GI_PLAYERS, INFO_OBJ, StateReader

OBJ_SENSORY = 0xB020
S_PROPS = 0x38
S_LAST_MOVE = 0x10C
S_LAST_START = 0x124
S_REACHED_BY = 0x15C
ENTRY = 0xC8
GLOBAL_PROPS = 0x14330AA68      # GFGAISensoryInterface + 0x88: the shared fallback map
RESULT_HIT, RESULT_BLOCKED = 1, 2
OBJ_LAUNCH_LAND = 0x630
VSTATE_AIRBORNE = 6

_PROPS_FMT = struct.Struct("<I12x7I")   # key, ..., start, end, miss, hit, block, victim hit, victim block


@dataclass(frozen=True)
class AttackProps:
    key: int
    start: int          # first active tick
    end: int            # last active tick
    miss: int           # attacker can act again at this tick if it touched nobody
    hit: int
    block: int
    victim_hit: int     # the victim's stun on hit / block, counted from the contact tick
    victim_block: int   # (not from the move's start like the others: see the header)
    damage: float
    block_damage: float
    block_req: int
    reach: float


def _parse(raw: bytes, off: int) -> AttackProps | None:
    key, start, end, miss, hit, block, vhit, vblock = _PROPS_FMT.unpack_from(raw, off + 8)
    if key != struct.unpack_from("<I", raw, off)[0]:
        return None
    dmg, bdmg = struct.unpack_from("<ff", raw, off + 8 + 0x68)
    req = struct.unpack_from("<I", raw, off + 8 + 0x70)[0]
    reach = struct.unpack_from("<f", raw, off + 8 + 0x84)[0]
    return AttackProps(key, start, end, miss, hit, block, vhit, vblock, dmg, bdmg, req, reach)


@dataclass(frozen=True)
class Recovery:
    """The opponent's current move as the game AI sees it."""
    move: int             # props key
    started: int          # tick
    props: AttackProps | None
    reached: int          # 0 = touched nobody yet, RESULT_HIT, RESULT_BLOCKED
    since: int            # ticks since it started
    left: int | None      # ticks until it can act again (None: no props)
    reached_tick: int | None = None   # the tick it touched the other fighter (with reached)

    @property
    def active_over(self) -> bool:
        return self.props is not None and self.since > self.props.end


class SensoryReader:
    def __init__(self, proc: Process, reader: StateReader):
        self.p = proc
        self.reader = reader
        self._maps: dict[int, tuple[tuple, dict[int, AttackProps]]] = {}
        self._global: tuple[tuple, dict[int, AttackProps]] | None = None

    def obj(self, idx: int) -> int:
        info = self.p.ptr(self.reader.game_info() + GI_PLAYERS + 8 * idx)
        return self.p.ptr(info + INFO_OBJ) if info else 0

    def record(self, idx: int) -> int:
        """The fighter's sensory record, 0 if there is none (yet)."""
        obj = self.obj(idx)
        if not obj:
            return 0
        raw = self.p.try_read(obj + OBJ_SENSORY, 12)
        if raw is None:
            return 0
        ptr, hid = struct.unpack("<QI", raw)
        if not ptr or hid == 0xFFFFFFFF or hid & 0x40000000:
            return 0
        raw = self.p.try_read(ptr + 8, 4)
        return ptr if raw is not None and struct.unpack("<I", raw)[0] == hid else 0

    def _read_map(self, data: int, num: int) -> dict[int, AttackProps]:
        out: dict[int, AttackProps] = {}
        if not data or not 0 < num < 5000:
            return out
        raw = self.p.try_read(data, num * ENTRY)
        if raw is None:
            return out
        for i in range(num):
            pr = _parse(raw, i * ENTRY)
            if pr is not None:
                out[pr.key] = pr
        return out

    def props_map(self, idx: int) -> dict[int, AttackProps]:
        """Fighter idx's move props, cached until the map moves or grows."""
        rec = self.record(idx)
        if not rec:
            return {}
        raw = self.p.try_read(rec + S_PROPS, 12)
        if raw is None:
            return {}
        data, num = struct.unpack("<QI", raw)
        sig = (rec, data, num)
        cached = self._maps.get(idx)
        if cached is None or cached[0] != sig:
            cached = (sig, self._read_map(data, num))
            self._maps[idx] = cached
        return cached[1]

    def props(self, idx: int, key: int) -> AttackProps | None:
        pr = self.props_map(idx).get(key)
        if pr is not None:
            return pr
        g = self.p.rebase(GLOBAL_PROPS)
        raw = self.p.try_read(g, 12)
        if raw is None:
            return None
        data, num = struct.unpack("<QI", raw)
        if self._global is None or self._global[0] != (data, num):
            self._global = ((data, num), self._read_map(data, num))
        return self._global[1].get(key)

    def land_in(self, idx: int) -> float | None:
        """Frames until fighter idx lands from a jump or launch, None when it
        is not in an arc. LaunchAndLandInfo at obj + 0x630: +0xB8 vertical
        state (1 take-off, 6 in the air, 8 landed), +0xC0 ticks the arc lasts
        (float), +0xD8 ticks into it (float). Checked 12-03 on a neutral jump:
        39 at take-off, landed 38-39 frames later."""
        obj = self.obj(idx)
        if not obj:
            return None
        raw = self.p.try_read(obj + OBJ_LAUNCH_LAND + 0xB8, 0x24)
        if raw is None:
            return None
        vstate = struct.unpack_from("<I", raw, 0)[0]
        total, into = struct.unpack_from("<f", raw, 8)[0], struct.unpack_from("<f", raw, 0x20)[0]
        return max(0.0, total - into) if vstate == VSTATE_AIRBORNE else None

    def recovery(self, idx: int, now: int) -> Recovery | None:
        """Fighter idx's latest move and how long until it can act again,
        judged against the other fighter's reached-by record."""
        rec, other = self.record(idx), self.record(1 - idx)
        if not rec:
            return None
        raw = self.p.try_read(rec + S_LAST_MOVE, S_LAST_START + 4 - S_LAST_MOVE)
        if raw is None:
            return None
        move = struct.unpack_from("<I", raw, 0)[0]
        started = struct.unpack_from("<I", raw, S_LAST_START - S_LAST_MOVE)[0]
        reached, reached_tick = 0, None
        if other:
            raw = self.p.try_read(other + S_REACHED_BY, 12)
            if raw is not None:
                h, tick, result = struct.unpack("<III", raw)
                if h == move and tick >= started:
                    reached, reached_tick = result, tick
        pr = self.props(idx, move)
        since = now - started
        left = None
        if pr is not None:
            out = pr.hit if reached == RESULT_HIT else pr.block if reached == RESULT_BLOCKED else pr.miss
            left = max(0, out - since)
        return Recovery(move, started, pr, reached, since, left, reached_tick)

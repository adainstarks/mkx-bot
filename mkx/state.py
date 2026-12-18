"""Fighter state read from game memory, once per game frame.

Where the numbers come from (Steam build 5780873, the one MKXHook 0.6.1
targets). The pointer chain is from that mod's source and from disassembling
the functions it calls; the rest was found by recording the records while the
virtual pad performed known moves (tools/recon.py). See docs/MEMORY_MAP.md.

    game_info = *(base + 0x30DBA00)                 FGGameInfo* (static)
      +0x00CC  u32  ticks since the game started (60 per second)
      +0x00D0  u32  ticks of this fight (stops while paused)
      +0x1964  i32  round timer
      +0x1968  PlayerInfo* [2]
    PlayerInfo
      +0x020  MKCharacter*
      +0x128  char* name      (when i32 +0x130 != 0)
      +0x244  f32 stamina     (0..100, run bar)
      +0x28C  f32 super meter (0..1 = three bars)
    MKCharacter
      +0x020  actor*; actor +0xE8 = position, 3 x f32 (x depth, y along the
              stage, z height)
      +0xA28  u32 flags       (FLAG_* below)
      +0xA2C  u32 action      (what the fighter is doing, see ACT_* below)
      +0xA38  f32 life        (0..1)      +0xA3C f32 max life
      +0xC78  u32 attack phase (0 none, 1 startup, 2 active, 3 recovery)
      +0x17D0 MKProcItem: the proc animating the fighter (+0x10 proc*, +0x18
              id); for a CharacterAttackProc, proc +0x200 = AttackPropsObj*
              (+0x208 its id), proc +0x220 = attacker; AttackProps = obj +
              0x18, and AttackProps +0x2D4 = block requirement (BLOCK_*)
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from .mem import Process, ReadError

GFG_GAME_INFO = 0x1430DBA00
GI_TICKS = 0xCC
GI_FIGHT_FRAME = 0xD0
GI_TIMER = 0x1964
GI_PLAYERS = 0x1968
INFO_OBJ = 0x20
INFO_NAME_PTR = 0x128
INFO_NAME_LEN = 0x130
INFO_MOVE_ID = 0x228       # normal being done: button << 16 | direction (see move_id_input)
INFO_STAMINA = 0x244
INFO_METER = 0x28C
OBJ_ACTOR = 0x20
OBJ_STATE = 0xA28          # flags, action, previous action, ?, life, max life
OBJ_PHASE = 0xC78
OBJ_REACTION = 0x11E8        # which throw is being done to this fighter (see Fighter.reaction)
# Could this fighter block a hit landing now (12-06, from tools/lab_core.py
# can_block, FGCharacterObj::CanIBeInABlockingState, PDB + Ghidra 12-03): not
# airborne (FLAG_AIRBORNE), not in st_throw_attempt / st_flip_stance /
# st_frozen_airborn (NOBLOCK_STATES), no bit 19 or 6 in mCharOverrideFlags[4]
# (OBJ_OVERRIDE), mNoBlockAttack and mNoBlockReact (OBJ_NOBLOCK) clear and
# their MKTimers not set (mIsSet at OBJ_NOBLOCK_TIMERS). A hit reaction sets
# mNoBlockReact and the reaction's script clears it, often long before the
# 0x46xx state ends (a jump-in 2: 16 frames after the hit, 27 frames of 0x4600
# still to go), so the 0x46 state is not the combo lock; this is.
OBJ_OVERRIDE = 0xF20
OBJ_NOBLOCK = 0x1098
OBJ_NOBLOCK_TIMERS = (0x10C8, 0x10F8)
NOBLOCK_STATES = (0x1201, 0x2013, 0x4605)
ACTOR_POS = 0xE8
OBJ_ATTACHED = 0x1AD8          # AttachedObjs (12-10, _ice_clone)
SZ_ICE_CLONE_NAME = 0x143304628  # FName SzIceCloneName (PDB)

# The height of the hit a fighter's attack is about to throw (found 12-03 from
# the PDB, checked live). The animating proc is an MKProcItem handle at
# OBJ_ANIM_PROC: +0x10 proc*, +0x18 id, valid while the proc's own id (proc +
# 8) equals it and has bit 30 clear (MKProcItemNoDestroy::CheckObj). For a
# CharacterAttackProc, proc + 0x200 is its AttackPropsObj, valid while that
# object's id (+8) equals proc + 0x208 (CharacterAttackProc::
# GetCurrentAttackProps), and proc + 0x220 is the attacker (GetAttacker); a
# grab's victim is animated by the grabber's proc, hence the attacker check.
# The AttackProps sit at +0x18 in the object; +0x2D4 is the block requirement
# (AttackProps::GetBlockRequirement). It is written on the first start-up
# frame of every hit, strings included: Very Hard Scorpion AI, 12-03: 2 read
# High, the 2,1 follow-up Mid 13 frames later (its listed start-up), d+3 Low,
# Takedown Low.
OBJ_ANIM_PROC = 0x17D0
# CharacterAttackProc + 0x140: FNV-1 hash of the move's script function name
# (ScriptNameHash), set from the move's first frame: hash('attack4towards') on
# f+4, hash('pFuncHellFireEX') on EX Hell Fire. movedata.by_hash() names it.
PROC_MOVE_HASH = 0x140
PROC_PROPS = 0x200           # AttackPropsObj*, u32 id, pad, MKProcItem attacker (ptr at +0x20, id +0x28)
PROPS_BLOCK = 0x18 + 0x2D4   # AttackPropsObj -> AttackProps -> block requirement
VT_CHARACTER_ATTACK_PROC = 0x1426065F8
_PROC_PROPS_FMT = struct.Struct("<QI20xQI")   # props obj, its id, attacker, attacker id

# Block requirement values, as named by the game's move list
# (AIAttackPropFinder::GetBlockReqString): 0 High, 1/5/6 Medium, 2/4 Low,
# 3 Overhead, 7-10 Unblockable, 11-18 Throw, 19 None. -1 = not attacking.
BLOCK_UNKNOWN = -1
_BLOCK_NAMES = (["high", "mid", "low", "overhead", "low", "mid", "mid"]
                + ["unblockable"] * 4 + ["throw"] * 8 + ["none"])


def block_name(req: int) -> str:
    """'high', 'mid', 'low', 'overhead', 'unblockable', 'throw', 'none', or '' (unknown)."""
    return _BLOCK_NAMES[req] if 0 <= req < len(_BLOCK_NAMES) else ""

# flags (+0xA28)
FLAG_AIRBORNE = 0x8
FLAG_SETTLED = 0x80000     # standing still with nothing queued

# action (+0xA2C): high byte = kind, low byte = sub-state
ACT_NEUTRAL = 0x0000
ACT_CROUCH = 0x0100        # 0x100 going down, 0x101 crouched
ACT_BLOCK_START = 0x0800
ACT_BLOCK_HIGH = 0x0A00    # 0xA01 standing block held
ACT_BLOCK_LOW = 0x0B00     # 0x901 going down, 0xB00 crouch block held
ACT_THROW = 0x1200
ACT_MOVE = 0x2000          # walk 0/1, jumps 4/5/9/0xE, dash/run 0x10/0x14
ACT_RISE = 0x2003          # rising after a knockdown's get-up (0x6202); can act (12-05)
ACT_HIT = 0x4600           # being hit: 00 hitstun, 04 juggled, 0D/10 knocked down
ACT_BLOCKSTUN_HIGH = 0x4A00
ACT_BLOCKSTUN_LOW = 0x4B00
ACT_ATTACK = 0x5200        # 0x52xx / 0x53xx: normals, specials, air attacks
ACT_ATTACK2 = 0x5300
ACT_GRABBED = 0x6200

PHASE_NONE, PHASE_STARTUP, PHASE_ACTIVE, PHASE_RECOVERY = 0, 1, 2, 3

_STATE_FMT = struct.Struct("<IIIIff")      # at OBJ_STATE
_INFO_FMT_OFF = INFO_MOVE_ID
_INFO_FMT_LEN = INFO_METER + 4 - INFO_MOVE_ID

# PlayerInfo + 0x228 (found 2026-12-02 by sampling the practice AI): set at
# or just before the first frame of a NORMAL; high word = button
# (0xF..0x12 = 1..4), low word = direction (0 none, 1 toward, 2 away, 4 down,
# 0x26 jumping). It keeps the starter's value through a string and is
# 0xFFFFFFFF for specials and throws.
_MOVE_BUTTON = {0xF: "1", 0x10: "2", 0x11: "3", 0x12: "4"}
_MOVE_DIR = {0: "", 1: "f+", 2: "b+", 4: "d+", 0x26: "j"}


def move_id_input(move_id: int) -> str | None:
    """0x00100002 -> 'b+2' (None for no normal / unknown codes)."""
    b = _MOVE_BUTTON.get(move_id >> 16)
    d = _MOVE_DIR.get(move_id & 0xFFFF)
    return None if b is None or d is None else d + b


# 12-06 landing recovery (worstmm audit, scratchpad land_presses.py / land_spans.py /
# land_block.py): after an air attack that did not hit, a fighter lands into one of
# these moves (move hash, the same for every character) while its action reads
# standing (0x0000): PadUpAfterLand (neutral jump) 8 frames, JumpForwardAfterLand 8,
# JumpBackwardAfterLand 10; after a hit PadUpAfterLand shows for 1 frame. Attack
# presses landing in it were dropped (1 of 49 came out), and on the first frame after
# it too (0 of 14); from the second frame after, 30 of 30 came out. No hit taken in it
# was blocked (0 of 19, one with block held through the hit): the game's own
# CanIBeInABlockingState has a "just landed" check (tools/lab_core.can_block notes).
# Value: its frames after a whiff (None: never seen, wait it out).
LANDING_LAG = {0x06C30F70: 8, 0x382CDC01: 8, 0x7858B7EB: 10, 0xFA549D0D: None}


@dataclass(frozen=True)
class Fighter:
    name: str
    life: float
    meter: float
    stamina: float
    x: float          # depth (stays ~0)
    y: float          # along the stage: this is the axis fights happen on
    z: float          # height above the floor
    action: int
    flags: int
    phase: int
    move_id: int = 0xFFFFFFFF   # PlayerInfo + 0x228, see move_id_input
    reaction: int = 0           # obj + 0x11E8: on the victim's first grabbed frame
                                # 0x40000006 = plain throw (TH), 0x40000007 = forward
                                # throw (F+TH) (Scorpion's throws, 12-02)
    block_req: int = BLOCK_UNKNOWN  # the hit its attack is about to throw (block_name)
    move_hash: int = 0          # which move it is doing (movedata.by_hash), 0 = none
    can_block: bool | None = None   # the game's own "could block a hit now" (OBJ_NOBLOCK
                                    # notes); None = not read (old recordings, tests)
    clone_y: float | None = None    # Sub-Zero's ice clone while it stands (StateReader._ice_clone,
                                    # 12-10): its position along the stage; None = none out / not read
    pad_word: int | None = None     # what this player is pressing (12-12, StateReader._pad_word): the word of
                                    # the input record the game binds to it, bits as in mkx/inputs.py; None =
                                    # no record or not read. Logged only (frame rows), not a feature

    @property
    def kind(self) -> int:
        return self.action & 0xFF00

    @property
    def airborne(self) -> bool:
        return bool(self.flags & FLAG_AIRBORNE)

    @property
    def attacking(self) -> bool:
        return self.kind in (ACT_ATTACK, ACT_ATTACK2, ACT_THROW)

    @property
    def hit_height(self) -> str:
        """Height of the hit this fighter's attack is about to throw, '' if none."""
        return block_name(self.block_req) if self.attacking else ""

    @property
    def in_hitstun(self) -> bool:
        return self.kind == ACT_HIT

    @property
    def in_blockstun(self) -> bool:
        return self.kind in (ACT_BLOCKSTUN_HIGH, ACT_BLOCKSTUN_LOW)

    @property
    def blocking(self) -> bool:
        return self.kind in (ACT_BLOCK_START, ACT_BLOCK_HIGH, ACT_BLOCK_LOW,
                             0x0900) or self.in_blockstun

    @property
    def crouching(self) -> bool:
        return self.kind in (ACT_CROUCH, ACT_BLOCK_LOW, 0x0900,
                             ACT_BLOCKSTUN_LOW)

    @property
    def free(self) -> bool:
        """Standing, crouching, walking, holding block or rising after a
        knockdown: can start a move.

        The rise (ACT_RISE, 38 frames after the get-up when nothing is
        pressed) was left out until 12-05. The wake lab (tools/wake_lab.py,
        gated copy, P2's throw) found every input pressed in it came out on
        the frame it landed, from rise+1 to rise+36: normals, specials (Hell
        Fire, spear, teleport), the throw, block, jump and walk. Presses during
        the knockdown (0x460D) and the get-up (0x6202) were dropped, not kept.
        Left out, the rise kept the bot waiting with nothing pressed: in
        diag3-diag8, 1,001 of 1,480 rises ended in a hit.

        Not in a landing recovery (LANDING_LAG, 12-06): it reads standing
        but presses are dropped and blocks do not work."""
        return ((self.kind in (ACT_NEUTRAL, ACT_CROUCH, ACT_BLOCK_START,
                               ACT_BLOCK_HIGH, ACT_BLOCK_LOW, 0x0900)
                 or self.action in (0x2000, 0x2001, ACT_RISE))
                and self.move_hash not in LANDING_LAG)


@dataclass(frozen=True)
class GameState:
    frame: int        # fight tick (60 per second, stops while paused)
    ticks: int        # ticks since the game started
    timer: int
    p1: Fighter
    p2: Fighter

    def fighter(self, idx: int) -> Fighter:
        return self.p1 if idx == 0 else self.p2

    def line(self) -> str:
        def f(p: Fighter) -> str:
            return (f"{p.name[5:] if p.name.startswith('char_') else p.name:<12s}"
                    f" hp {p.life:5.3f} m {p.meter:4.2f} st {p.stamina:5.1f}"
                    f" y {p.y:7.1f} z {p.z:6.1f} act {p.action:#06x}"
                    f" ph {p.phase} fl {p.flags:#x}")
        return f"f={self.frame:6d} | P1 {f(self.p1)} | P2 {f(self.p2)}"


class StateReader:
    def __init__(self, proc: Process):
        self.p = proc
        self._gi_addr = proc.rebase(GFG_GAME_INFO)
        self._gi = 0
        self._names: dict[int, tuple[int, str, int]] = {}
        self._vt_attack = proc.rebase(VT_CHARACTER_ATTACK_PROC)
        self._clone_name = -1                       # SzIceCloneName's FName index, read once
        self._clone_at: dict[int, tuple] = {}   # character obj -> (library data, actor, read no., handle id)
        self._clone_n = 0
        self._pad_at = [[0, 0, 0], [0, 0, 0]]     # per player: PlayerInfo, its input record, reads since looked up

    def game_info(self) -> int:
        if not self._gi:
            self._gi = self.p.ptr(self._gi_addr)
        return self._gi

    def frame(self) -> int:
        """Fight tick. Cheap (one read): poll this to wait for the next frame."""
        return self.p.u32(self.game_info() + GI_FIGHT_FRAME)

    def ticks(self) -> int:
        return self.p.u32(self.game_info() + GI_TICKS)

    def clock(self) -> tuple[int, int]:
        """(game ticks, fight frame) in one read: what Env's tick clock polls."""
        return struct.unpack("<II", self.p.read(self.game_info() + GI_TICKS, 8))

    def _name(self, info: int, obj: int) -> str:
        """Character name, re-read every two seconds: the game reuses the same
        object addresses for the next fight, so a cached name goes stale."""
        cached = self._names.get(info)
        if cached is not None and cached[0] == obj and cached[2] > 0:
            self._names[info] = (obj, cached[1], cached[2] - 1)
            return cached[1]
        name = ""
        if self.p.i32(info + INFO_NAME_LEN):
            name = self.p.cstr(self.p.ptr(info + INFO_NAME_PTR))
        self._names[info] = (obj, name, 120)
        return name

    def trait(self, idx: int) -> str:
        """Fighter idx's variation as the game names it, e.g. 'trait_scorpion2'
        (PLAYER_INFO + 0x128 CharacterDefinition: first trait's name FString at
        +0x20; 8-bit, count includes the null). movedata.variation_name()
        turns it into 'Hellfire'."""
        info = self.p.ptr(self.game_info() + GI_PLAYERS + 8 * idx)
        if not info:
            return ""
        n = self.p.i32(info + INFO_NAME_PTR + 0x28)
        return self.p.cstr(self.p.ptr(info + INFO_NAME_PTR + 0x20), n - 1) if 1 < n < 200 else ""

    def _attack(self, obj: int) -> tuple[int, int]:
        """(block requirement, move hash) of the attack this fighter is doing
        (see OBJ_ANIM_PROC), (BLOCK_UNKNOWN, 0) when it is not attacking. Four
        short reads; any that fails (a proc freed mid-read) gives unknown."""
        none = (BLOCK_UNKNOWN, 0)
        p = self.p
        raw = p.try_read(obj + OBJ_ANIM_PROC + 0x10, 12)
        if raw is None:
            return none
        proc, hid = struct.unpack("<QI", raw)
        if not proc or hid == 0xFFFFFFFF or hid & 0x40000000:
            return none
        raw = p.try_read(proc, PROC_PROPS + _PROC_PROPS_FMT.size)
        if raw is None:
            return none
        vt, pid = struct.unpack_from("<QI", raw, 0)
        if vt != self._vt_attack or pid != hid:
            return none
        move_hash = struct.unpack_from("<I", raw, PROC_MOVE_HASH)[0]
        props, aid, attacker, _ = _PROC_PROPS_FMT.unpack_from(raw, PROC_PROPS)
        if attacker != obj:
            return none          # a grab's victim, animated by the grabber's proc
        if not props or aid == 0xFFFFFFFF or aid & 0x40000000:
            return BLOCK_UNKNOWN, move_hash
        raw = p.try_read(props + 8, 4)
        if raw is None or struct.unpack("<I", raw)[0] != aid:
            return BLOCK_UNKNOWN, move_hash
        raw = p.try_read(props + PROPS_BLOCK, 4)
        return (BLOCK_UNKNOWN if raw is None else struct.unpack("<I", raw)[0]), move_hash

    def _fighter(self, gi: int, idx: int) -> Fighter | None:
        p = self.p
        info = p.ptr(gi + GI_PLAYERS + 8 * idx)
        if not info:
            return None
        obj = p.ptr(info + INFO_OBJ)
        if not obj:
            return None
        flags, action, _prev, _x, life, _max = _STATE_FMT.unpack(
            p.read(obj + OBJ_STATE, _STATE_FMT.size))
        phase = p.u32(obj + OBJ_PHASE)
        reaction = p.u32(obj + OBJ_REACTION)
        actor = p.ptr(obj + OBJ_ACTOR)
        x = y = z = 0.0
        if actor:
            x, y, z = p.vec3(actor + ACTOR_POS)
        block_req, move_hash = self._attack(obj)
        raw = p.read(info + _INFO_FMT_OFF, _INFO_FMT_LEN)
        move_id = struct.unpack_from("<I", raw, 0)[0]
        stamina = struct.unpack_from("<f", raw, INFO_STAMINA - INFO_MOVE_ID)[0]
        meter = struct.unpack_from("<f", raw, INFO_METER - INFO_MOVE_ID)[0]
        name = self._name(info, obj)
        return Fighter(name=name, life=life, meter=meter,
                       stamina=stamina, x=x, y=y, z=z, action=action,
                       flags=flags, phase=phase, move_id=move_id, reaction=reaction,
                       block_req=block_req, move_hash=move_hash,
                       can_block=self._can_block(obj, flags, action),
                       clone_y=self._ice_clone(obj) if name.startswith("char_subzero") else None,
                       pad_word=self._pad_word(info, idx))

    def _pad_word(self, info: int, idx: int) -> int | None:
        """What player `idx` is pressing (12-12): the u32 at record + PAD_WORD of the input record that
        PlayerInfo + INFO_PAD points at (mkx/side.py; bits: mkx/inputs.py, screen directions and buttons).
        Online both fighters sit on network records, so the other side's word is the person's own presses.
        The record's address is looked up again every PAD_EVERY reads and whenever the PlayerInfo changes (a
        new fight binds new records): one read a frame otherwise. A failed read gives None and never costs
        the rest of the state."""
        at = self._pad_at[idx]
        try:
            if at[0] != info or not at[1] or at[2] >= PAD_EVERY:
                at[0], at[1], at[2] = info, self.p.ptr(info + INFO_PAD), 0
            at[2] += 1
            return self.p.u32(at[1] + PAD_WORD) if at[1] else None
        except ReadError:
            at[1] = 0
            return None

    def _clone_entry(self, obj: int) -> int:
        """The AttachedObjLibraryData of the character's SzIceCloneName entry, or 0 (_ice_clone)."""
        p = self.p
        if self._clone_name < 0:
            self._clone_name = struct.unpack("<i", p.read(p.rebase(SZ_ICE_CLONE_NAME), 4))[0]
        ao = obj + OBJ_ATTACHED
        data, n = p.ptr(ao), p.i32(ao + 8)
        if not data or not 0 < n < 256:
            return 0
        raw = p.read(data, 24 * n)
        for i in range(n):
            key, _num, v = struct.unpack_from("<iiQ", raw, 24 * i)
            if key == self._clone_name and v:
                return v
        return 0

    def _ice_clone(self, obj: int) -> float | None:
        """Sub-Zero's ice clone (12-10, from SubZeroCharIsIcecloneAllowed and AttachedObjs::
        IsAttachedObjInUse in the PDB): the character's attached objects sit at obj + OBJ_ATTACHED
        (TMap<FName, AttachedObjLibraryData*>, 24-byte elements: FName, value); the entry named
        SzIceCloneName has the clone (a GameplaySkeletalObj) at +0x10 (its id at +0x18, checked
        against the object's own at +8) and +0x20 nonzero while it is out. The object is pooled
        (it keeps its last position after it is gone), so only the in-use flag says it stands.
        Its actor and position as a fighter's (obj + OBJ_ACTOR, actor + ACTOR_POS). Checked on a
        copy against the Very Hard CPU (scratchpad iceclone/probe1.txt): in use 7 frames into
        pFuncIceClone, standing where he was, gone 116-150 frames later or when he threw it
        (pFuncCloneToss: it flew at the bot). One read a frame while none is out."""
        p = self.p
        try:
            self._clone_n += 1
            n = self._clone_n
            got = self._clone_at.get(obj)
            if got is None or (not got[1] and n - got[2] >= 120):
                # look the entry up (again every 120 reads while none is out: a later fight's
                # character object can have an older one's address; 0 = no such entry)
                if len(self._clone_at) > 64:
                    self._clone_at.clear()
                got = (self._clone_entry(obj), 0, n, 0)
                self._clone_at[obj] = got
            val, actor = got[0], got[1]
            if not val:
                return None
            if not p.i32(val + 0x20):
                if actor:
                    self._clone_at[obj] = (val, 0, n, 0)   # a new clone may be another pooled object
                return None
            if actor and p.u32(val + 0x18) != got[3]:
                actor = 0                               # another clone since the last read: resolve it again
            if not actor:
                # a clone just came out: look the entry up again before trusting the cached one
                val = self._clone_entry(obj)
                if not val or not p.i32(val + 0x20):
                    self._clone_at[obj] = (val, 0, n, 0)
                    return None
                h, hid = p.ptr(val + 0x10), p.u32(val + 0x18)
                if not h or hid == 0xFFFFFFFF:
                    return None
                oid = p.u32(h + 8)
                if oid & 0x40000000 or oid != hid:
                    return None
                actor = p.ptr(h + OBJ_ACTOR)
                if not actor:
                    return None
                self._clone_at[obj] = (val, actor, n, hid)
            return p.vec3(actor + ACTOR_POS)[1]
        except Exception:                   # a failed read: no clone (never in the way)
            return None

    def _can_block(self, obj: int, flags: int, action: int) -> bool | None:
        """Fighter.can_block (see OBJ_NOBLOCK): two reads; None if they fail."""
        if flags & FLAG_AIRBORNE or action in NOBLOCK_STATES:
            return False
        p = self.p
        over = p.try_read(obj + OBJ_OVERRIDE, 32)
        nob = p.try_read(obj + OBJ_NOBLOCK, OBJ_NOBLOCK_TIMERS[1] + 4 - OBJ_NOBLOCK)
        if over is None or nob is None:
            return None
        if any(f & ((1 << 19) | (1 << 6)) for f in struct.unpack("<4Q", over)):
            return False
        nba, nbr = struct.unpack_from("<II", nob, 0)
        t1 = struct.unpack_from("<I", nob, OBJ_NOBLOCK_TIMERS[0] - OBJ_NOBLOCK)[0]
        t2 = struct.unpack_from("<I", nob, OBJ_NOBLOCK_TIMERS[1] - OBJ_NOBLOCK)[0]
        return not (nba or nbr or t1 or t2)

    def read(self) -> GameState | None:
        """Current state, or None when no fight is loaded."""
        try:
            gi = self.game_info()
            if not gi:
                return None
            a = self._fighter(gi, 0)
            b = self._fighter(gi, 1)
            if a is None or b is None:
                return None
            raw = self.p.read(gi + GI_TICKS, 8)
            ticks, frame = struct.unpack("<II", raw)
            return GameState(frame=frame, ticks=ticks,
                             timer=self.p.i32(gi + GI_TIMER), p1=a, p2=b)
        except ReadError:
            return None


INFO_PAD = 0x50            # PLAYER_INFO -> the GAMEPAD bound to that player (jump_to_practice.bind_pad)
PAD_WORD = 0x1C            # GAMEPAD + 0x1C: u32, what is pressed (mkx/side.py WORD0; bits in mkx/inputs.py)
PAD_EVERY = 60             # StateReader._pad_word looks the GAMEPAD up again every 60 reads
PAD_TABLE = 0x78           # GAMEPAD + 0x78: 25 u32, the physical switch feeding each input slot


class PadTable:
    """The first `n` entries of player `idx`'s GAMEPAD button table (12-06,
    see pad.RemapPad), for RemapPad's table_fn. The GAMEPAD pointer is looked
    up again every `every` calls (a jump can bind another pad)."""

    def __init__(self, reader: StateReader, idx: int, n: int = 8, every: int = 120):
        self.reader, self.idx, self.n, self.every = reader, int(idx), int(n), int(every)
        self._pad, self._calls = 0, 0
        self._fmt = struct.Struct(f"<{self.n}I")

    def pad_addr(self) -> int:
        p = self.reader.p
        gi = self.reader.game_info()
        info = p.ptr(gi + GI_PLAYERS + 8 * self.idx) if gi else 0
        return p.ptr(info + INFO_PAD) if info else 0

    def __call__(self) -> tuple[int, ...] | None:
        if not self._pad or self._calls >= self.every:
            self._pad, self._calls = self.pad_addr(), 0
        self._calls += 1
        if not self._pad:
            return None
        return self._fmt.unpack(self.reader.p.read(self._pad + PAD_TABLE, 4 * self.n))


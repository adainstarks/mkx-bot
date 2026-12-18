# Game memory map

What the bot reads from Mortal Kombat X (Steam app 307780, build 5780873,
`MK10.exe`), where each value lives, and how it was found. All values are
read with `ReadProcessMemory` from outside the game; reading writes nothing
to the game and injects nothing into it. The reader is `mkx/state.py`, whose
module docstring sums up the same layout.

Addresses written like `0x1430DBA00` assume the exe's preferred base
`0x140000000`; `Process.rebase()` (`mkx/mem.py`) moves them to where Windows
loaded it. `base` below is the loaded module base.

How a value was confirmed:

- **scripted**: the virtual pad performed exactly that input in Practice and
  the value appeared;
- **log**: read off recordings of sparring with the practice AI, so the
  meaning is a guess.

Several first readings turned out wrong when tested. The tables keep a note
of each, so the same mistake is not made twice.

## Pointer chain

[MKXHook](https://github.com/ermaccer/MKXHook) (ermaccer, v0.6.1) is a public
mod for this exact build. Its source names the functions; disassembling them
in the running game gives the offsets.

| What | Where | Source |
|---|---|---|
| `FGGameInfo*` (`game_info`) | `*(base + 0x30DBA00)` | `GFG_GAME_INFO` in `mk10.h` |
| `PlayerInfo*` for player p (0, 1) | `*(game_info + 0x1968 + 8*p)` | `FGGameInfo::GetInfo` at `0x140485F80` |
| `MKCharacter*` (the fighter object, `obj`) | `*(info + 0x20)` | `GetObj` at `0x1405BBF60` |
| life (0..1), max life | `obj + 0xA38`, `obj + 0xA3C` (f32) | `MKCharacter::SetLife` at `0x140200770` |
| position x, y, z (f32) | `*(obj + 0x20) + 0xE8` | `0x140CAEF00`, called by `GetCharacterPosition` |
| super meter (0..1 = three bars) | `info + 0x28C` (f32) | `PlayerInfo::SetMeter` at `0x14055EC40`; checked: an X-ray takes 1.0 to 0.0 (3 bars), a breaker 1.0 to 0.33 (2 bars) |
| stamina (0..100) | `info + 0x244` (f32) | `PlayerInfo::SetEnergy` at `0x14055DC50`; checked: a back dash takes 50, running drains it, a breaker empties it |
| character name | `char* *(info + 0x128)` when `i32 info + 0x130 != 0` | `PlayerInfo::GetName` at `0x140553FF0` |
| round timer | `game_info + 0x1964` (i32) | MKXHook's "stop timer" writes it |

Fights happen along **y** (+y is screen right); z is height; x stays near 0.
The Training Room runs from about y = -1300 to +1300, and fighters start at
about -124 and +124. A fighter pinned in a corner sits at y = -1300 or
+1293. The camera keeps the fighters within about 600 of each other, so a
full-screen gap is about 600.

## Fields found by recording

The virtual pad performed a labelled list of moves in Practice while both
fighter records were copied about 120 times a second; fields were then
matched to the labels and checked against 75 s of sparring with the practice
AI.

| What | Where | Notes |
|---|---|---|
| ticks since game start | `game_info + 0xCC` (u32) | exactly 60 per second |
| fight frame | `game_info + 0xD0` (u32) | 60 per second, stops while paused; the bot waits on this. Online it steps backwards when the netcode rolls back: when reading an online recording, keep the last sample of each frame number |
| per-fighter copies of the fight frame | `obj + 0x5E8`, `obj + 0x7A0` | |
| flags | `obj + 0xA28` (u32) | `0x8` airborne (jumps, juggles, teleport; scripted). `0x80000` settled: idle a while, but also lying knocked down and getting up (scripted), so not only "standing still" |
| **action** | `obj + 0xA2C` (u32) | what the fighter is doing; see the next table |
| previous action | `obj + 0xA30` (u32) | |
| **attack phase** | `obj + 0xC78` (u32) | 0 none, 1 start-up, 2 active, 3 recovery; stays 3 after the move. Scripted: 1 turned active on frame 9, 4 on frame 10, d+1 on 6, d+4 on 8, exactly the move table's start-ups. Specials can sit at 1 the whole time (fireball, Flame Aura) |
| last attack button | `obj + 0xF44` (u32) | 0 FP, 1 BP, 2 FK, 3 BK, 5 none |
| hitting limb | `obj + 0xCA0` (char[]) | "LeftHand", "RightFoot", ... |
| current move object | `obj + 0x1800` (pointer) | differs per move; not stable between sessions |
| **throw being done to this fighter** | `obj + 0x11E8` (u32; a copy at `+0x1274`) | `0x40000006` plain throw (throw alone; escaped with 1 or 3), `0x40000007` forward throw (forward + throw; escaped with 2 or 4). Found by diffing memory over 6 + 6 throws from a second pad in a local versus (Scorpion's throws; other characters not checked). On the first grabbed frame it can still hold the previous throw's value (2 of 5); from frame 3 on it was right 10 of 10 |
| throw animation | `obj + 0x600` (pointer, on the thrower) | differs between plain and forward throw; a pointer, so not stable between sessions |

### Action word (`obj + 0xA2C`)

High byte = kind, low byte = sub-state. Bits above 16 are extra flags.

| Value | Meaning | Basis |
|---|---|---|
| `0x0000` | neutral | scripted |
| `0x0100`, `0x0101` | crouching down, crouched | scripted |
| `0x0800` | starting to block | scripted |
| `0x0A01` | standing block held | scripted |
| `0x0901`, `0x0B00` | going into crouch block, crouch block held | scripted |
| `0x1201` | throwing (a connected throw; whiffs not checked). The throw's start-up shows as `0x5200` for 10 frames first | scripted: the bot threw the dummy; `0x1201` for ~127 frames, the dummy `0x4610` then `0x4600`, 12% damage in all. An escaped throw ends after ~58 frames (2%). (A first reading as "throw attempt, whiffed" was wrong.) |
| `0x2000`, `0x2001` | walking forward, back | scripted |
| `0x2004`, `0x2005` | forward jump | scripted |
| `0x2006`, `0x2007` | back jump (take-off, air) | scripted |
| `0x2009`, `0x200E` | neutral jump (`0x200E` take-off, `0x2009` air) | scripted |
| `0x2010`, `0x2011` | forward dash, back dash (a back dash costs 50 stamina) | scripted |
| `0x2013` | stance switch | scripted |
| `0x2014` | running (drains stamina, 100 to 0 in ~75 frames) | scripted |
| `0x5200` | attacking: standing normals, specials (spear, teleport, fireball, Flame Aura), air attacks (with the airborne flag), throw start-up, X-ray start-up | scripted |
| `0x5300` | crouching attacks (d+1, d+4) | scripted |
| `0x4600` | hitstun; with the airborne flag it is a juggle (b+2 and d+2 launch into `0x4600` + air) | scripted (jab, lows, teleport, Hell Fire, Flame Aura, fireball, launchers) |
| `0x4A00`, `0x4B00` | blockstun standing, crouching (subs 01/02 at the end) | scripted with the dummy blocking. A blocked hit can show `0x4600` for exactly one frame first |
| `+0x10000` (`0x14200`, `0x14201`) | cinematic: both fighters locked in an X-ray | scripted: the bot X-rayed the dummy: `0x5200` start-up, `0x5208` after the first hit, then both `+0x10000`; meter 1.0 to 0.0 |
| `0x4208`, `0x420B` and `+0x20000` (`0x24202`) | a breaker: `0x4208` on the side breaking the combo, `+0x20000` on the side being knocked off | scripted: the bot's breaker (forward + block held when the next hit lands) gave exactly this. (A first reading from sparring logs as "performing a throw / being thrown" was wrong: throws are `0x1201`.) |
| `0x5208` | X-ray after its first hit, before the cinematic | scripted |
| `0x5204` | an attack of Sub-Zero's (not an air attack: those are `0x5200`) | log: which one is unknown |
| `0x4609` | spear stun | scripted |
| `0x460D` | lying knocked down | scripted (after b+2, d+2, f+2, takedown, throw) |
| `0x4610` | held in a grab: thrown, or tackled by the takedown | scripted. (First guessed as "getting up", then "burning": both wrong. Hell Fire on a standing dummy is plain `0x4600`.) |
| `0x4604`, `0x4605`, `0x4611` | hit reactions seen only in Sub-Zero fights | log: meaning unknown. `0x4605` is one of the no-block states of the can-block check (below) |
| `0x6202` | getting up from a knockdown | scripted |
| `0x2003` | rising, right after `0x6202` (~40 frames) | scripted. (First guessed as running: wrong.) |

Blocking rules the guard relies on (scripted, dummy on Block Mode STANCE /
DUCK, which holds a crouch block without switching): a high (1) whiffs over
it, a mid (b+1) and a low (d+4) are blocked crouching, and an overhead (f+4)
hits. On Block Mode ALWAYS the dummy switches stance by itself (standing for
mids and overheads, crouching for lows); AUTO starts blocking only after the
first hit.

## Can-block flags

Whether a fighter could block a hit landing now (`Fighter.can_block` in
`mkx/state.py`; the lab version is `can_block` in `tools/lab_core.py`). The
rule follows the game's `FGCharacterObj::CanIBeInABlockingState`, read from
the game's debug symbols (PDB) with Ghidra. A fighter can block when all of
these hold:

- it is not airborne (flag `0x8`);
- its action is not one of `NOBLOCK_STATES` (`0x1201`, `0x2013`, `0x4605`);
  the game names its three no-block states st_throw_attempt,
  st_flip_stance and st_frozen_airborn;
- bits 19 and 6 are clear in all four u64 of `mCharOverrideFlags[4]`
  (`obj + 0xF20`, 32 bytes);
- `mNoBlockAttack` and `mNoBlockReact` (two u32 at `obj + 0x1098`) are
  clear, and their timers are not set (`mIsSet`, u32 at `obj + 0x10C8` and
  `obj + 0x10F8`).

A hit reaction sets `mNoBlockReact`, and the reaction's own script clears
it, often long before the `0x46xx` state ends: after a jump-in 2 the
opponent could block again 16 frames after the hit, with 27 frames of
`0x4600` still to go. So the `0x46` state is not the combo lock; this check
is. [HELLFIRE.md](HELLFIRE.md) uses it to measure which combo routes are
true combos. The game also has a "just landed" check: no hit taken in the
landing recovery after a whiffed air attack was blocked
([INPUTS.md](INPUTS.md), cause AF).

## The attack in progress: its height and which move it is

Found from the PDB and checked live on the Very Hard Scorpion AI
(`mkx/state.py`: `_attack`, `Fighter.block_req`, `Fighter.move_hash`):

    obj + 0x17D0   MKProcItem: the proc animating the fighter
                   +0x10 proc*, +0x18 id; valid while proc+8 == id and bit 30
                   of it is clear (MKProcItemNoDestroy::CheckObj)
    proc + 0x000   vtable: CharacterAttackProc::`vftable' (0x1426065F8) for attacks,
                   CharacterReactionProc while being hit, CharacterProc otherwise
    proc + 0x140   u32 FNV-1 hash of the move's script function name
                   (ScriptNameHash 0x140CBC520), from the move's first frame
    proc + 0x200   AttackPropsObj*, +0x208 its id (valid while obj+8 == id)
    proc + 0x220   the attacker (a grab's victim is animated by the grabber's proc)
    AttackPropsObj + 0x18 = AttackProps; AttackProps + 0x2D4 = block requirement

**Block requirement** values, named by the game's move list
(`AIAttackPropFinder::GetBlockReqString`): 0 High, 1/5/6 Medium, 2/4 Low,
3 Overhead, 7-10 Unblockable, 11-18 Throw, 19 None. The value is written on
the first start-up frame of every hit, strings included (2 reads High; the
2,1 follow-up reads Mid 13 frames later, its listed start-up). Specials read
None until their hit is set up, and a projectile's hit is not in the
character's props.

**The move hash** names any script function: `attack1`, `attack4towards`
(f+4), `attack1_2_3` (strings), `pFuncHellFireEX`, and follow-up states such
as `SpearHit` or `HellFireHit`. `tools/build_move_hashes.py` hashes every
identifier in each character's scripts and joins the attack functions to the
move table (`data/moves/hashes/<Name>.json`, read by `movedata.by_hash`).

The move table's own hit level uses another numbering (1 high, 2 mid, 3 low,
5 throw, 6 overhead, 7 n/a). EX Hell Fire's level 4 is the one left over; it
got through both standing and crouching blocks (28 of 28 in a guard test),
so it is taken to be unblockable. Reading the block requirement and the hash
costs about 30 µs per frame read.

Sampling the fighter object (0x4000 bytes) and PlayerInfo (0x400 bytes)
found no byte or pointer that tracks the attack's hit level; it is reached
only through the proc, as above.

## The normal being done (`PlayerInfo + 0x228`)

A u32 that names the **normal** a fighter is doing (checked on the practice
AI over 130 attack starts). High word = button (0xF = 1, 0x10 = 2, 0x11 = 3,
0x12 = 4); low word = direction (0 none, 1 toward, 2 away, 4 down, 0x26
jumping). It is set on the move's first frame or 1-5 frames before it, so the
normal is known from its start. It keeps the starter's value through a whole
string (1,1,4 reads as "1" on all three hits) and reads 0xFFFFFFFF for
specials and throws. `state.move_id_input()` decodes it; `Fighter.move_id`
carries it.

## The move table

The pause menu's Move List shows each move's input, type (high, mid, low,
overhead), damage and frame data (start-up, active, recover, block and hit
advantage, cancel). It is drawn from a table of 0x68-byte records, one per
move, loaded from `MKScript/CHAR_<Name>_A.mko`. The table was found by
searching memory for one move's six on-screen frame numbers as consecutive
int32s, then finding the same bytes in the file. Layout and parser:
`tools/parse_mko_moves.py`; merged dataset and digests:
[MOVES.md](MOVES.md).

## Controller input records

Found by a whole-memory scan. The game keeps one record per input slot in
its static data, 0x2E8 bytes apart. The button word of device `i` is a u32
at

    base + 0x33A430C + i * 0x2E8        (a second copy 0x10 later, a third at +0x1B4)

| Bit | Button | Bit | Button |
|---|---|---|---|
| 0x0001 | up | 0x0010 | Y (back punch) |
| 0x0002 | down | 0x0020 | A (front kick) |
| 0x0004 | left | 0x0040 | X (front punch) |
| 0x0008 | right | 0x0080 | B (back kick) |
| 0x1000 | LB (throw) | 0x4000 | LT (flip stance) |
| 0x2000 | RB (interact) | 0x8000 | RT (block) |

Checked with two virtual pads: device 0 was XInput pad 0, device 1 was
XInput pad 1. This is the device layer, so it holds the local controllers.
Keyboard presses do not appear in these words (the record at index 4 reacts
to some keys with a different encoding, not decoded). `record.py` saves the
whole area (`base + 0x33A4000`, 0x1800 bytes) every frame.

`mkx/side.py` numbers the same records as slots counted from slot 0's button
word at `base + 0x33A376C` (the word sits at record + 0x1C): device `i` is
slot `i + 4`, and records 4 and 5 below are slots 8 and 9.

Controller slots are the game's own XInput indices. With Steam Input a
PlayStation pad takes slot 0 and keeps it for the whole game session, even
when unplugged, so a virtual pad plugged in later lands on slot 1 or 2 and
is ignored for player 1. To let the bot play player 1, start the game with
the bot's pad as the only controller.

### Player records

Records 4 and 5 (slots 8 and 9) hold what **player 1 and player 2** are
pressing:

    player 1:  base + 0x33A430C + 4 * 0x2E8        player 2:  ... + 5 * 0x2E8

They showed presses from a local controller, the title screen's demo fights
and the other side of an online match. In a recorded online session,
record 4 matched the local controller's record bit for bit on every button,
and record 5 carried the remote player. Results for the practice AI differ:
in a Practice test record 5 stayed still while the AI fought, while on the
training copies the record the game binds to the CPU fighter (through
`PlayerInfo + 0x50`, below) carries the CPU's presses: its attack buttons
line up with its own move starts (67-69% within 3 frames, against 4% at
random frames).

Buttons use the same bits as the device records, plus Start (0x100).
Directions are screen directions, not relative to facing, and each diagonal
has its own bit (`mkx/inputs.py`):

| Bit | Direction | Bit | Direction |
|---|---|---|---|
| 0x1 | up | 0x20000 | up-left |
| 0x2 | down | 0x40000 | up-right |
| 0x4 | left | 0x80000 | down-left |
| 0x8 | right | 0x100000 | down-right |

Checked against a controller on every frame of an online session: the
direction bits matched 97-100%, facing either way.

### What each fighter is pressing (`PlayerInfo + 0x50`)

`PlayerInfo + 0x50` points at the input record bound to that fighter (0x2E8
bytes; its first u32 is the slot, see `mkx/side.py`). Its u32 at +0x1C is
what that fighter is pressing, with the player-record bits above.
`StateReader._pad_word` reads it for both fighters every frame
(`Fighter.pad_word`, frame-row columns 27 and 28). On the training copies
the bot's word equalled the pad it set 3 frames earlier on 100% of 6,115
frames, and the second pad's (the practice partner's) on 95-100%. Online
both fighters sit on network slots (8 and 9), so the other side's word is
the person's own presses.

At +0x78 the same record holds 25 u32 that name the physical switch feeding
each input slot (`PAD_TABLE`, read by `PadTable` in `mkx/state.py`). Jason's
EX Pursuit rewrites it to scramble the victim's controls
([INPUTS.md](INPUTS.md), cause AE).

## Who is playing each fighter online

Found from the disassembly; not verified in an online match. `GFGOnline`
(the static FGOnline at 0x143319030) + 0xF8 is the MKOnlineGame
(`FGOnline::GetGame`); outside online play it is set, but its game mode
(+0xB0) is 0. Private 1v1 and King of the Hill lobbies use
`MKOnlineGameMode::GetPlayerName` (checked in the vftables of
MKOnlineGameMode, _1v1 and _KOTH; TeamBattle and CompetitiveLadder have
their own), which reads:

- the small id of the client playing fighter i: byte i of the
  `TArray<uchar>` at mode + 0x20 (count at + 0x28);
- the clients: a `TMap<uchar small id, OnlineClientInfo*>` at
  [mode + 0x18] + 0x40 (24-byte elements: key byte at + 0, value at + 8;
  element count at + 8).

`OnlineClientInfo` holds the small id at + 0 and the player's Steam ID, as
text, at + 1 (64 bytes) (its constructor, `GetSmallID`, `GetName`). The
fight HUD turns that text into the Steam profile name
(`FightHUD_SetOnlinePlayerName` -> `getSteamProfileName`:
`convertFStringToUint64`, then SteamFriends). `mkx/online_who.py` reads it
and keeps only a keyed hash.

## Not mapped

- Projectile objects: the spear and the ice ball are separate objects, and
  their block requirement is in the projectile's attack spec.
- Facing direction: derived from the fighters' positions instead.
- Keyboard input (see Controller input records).

## If the game updates

MKXHook checks the game name and refuses to load on other builds; the same
addresses would break here. To re-check, disassemble the functions named in
the pointer-chain table (for example `FGGameInfo::GetInfo` at
`0x140485F80`, `GetObj` at `0x1405BBF60`, `MKCharacter::SetLife` at
`0x140200770`) and compare their offsets with the table. The game has not
been patched since 2020.

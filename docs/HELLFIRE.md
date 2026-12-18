# Hellfire Scorpion

This page covers the Hellfire variation of Scorpion as strong players use it:
the frame data that matters, the core tech, the published combo routes, and
how each piece is built into the bot's macros. The route specs live in
`mkx/actions.py` (`ROUTES`, `CONVERT`, `ESCAPE_ROUTES`), and `route_steps`
there documents the full route grammar.

The bot's demonstration data is Gus's Hellfire play, which uses little of
the variation's signature tech: fireball run cancels, run cancels and the
long combo routes. This page collects that tech so the bot has it as
macros.

Damage is in percent of a full life bar. Unless noted, measurements were
taken in Practice (Training Room) against a standing Grandmaster Sub-Zero
dummy, with the routes timed by `tools/combo_lab.py`.

## Terms

| Term | Meaning |
|---|---|
| frame | 1/60 s; all timings are in frames |
| start-up | frames from the press to the first active frame |
| on block, on hit | the attacker's frame advantage after the move is blocked or hits; negative means the defender acts first |
| hitstun, blockstun | frames a fighter cannot act after being hit, or after blocking a hit |
| chip | damage dealt through a block |
| cancel (`~`) | a special input during a normal or string, which cuts its recovery short; the normal must connect (hit or block) |
| link | the next attack pressed after Scorpion recovers, landing while the opponent is still in hitstun |
| hit-confirm | checking that a hit landed before going on with the combo; on block or whiff the macro stops |
| true combo | a combo with no frame between the first hit and the last in which the opponent could block |
| run | forward, forward, then block held (`f, f+bl`); costs stamina |
| FBC | fireball run cancel: the fireball's motion cancelled into a run before the fireball comes out |
| EX | the enhanced version of a special, pressed with block; costs one bar of meter (a third of the super meter) |
| X-ray | the super move; costs three bars |
| Flame Aura | d,b,4 (the game's name is Burner). It stuns like a spear in a combo and keeps burning the opponent through the rest of it |
| Flameport | the EX teleport |
| Hell Fire | d,b,2: a pillar of fire at the opponent's position; unblockable |
| takedown, Takeout | b,f,4, a tackle that ends in a knockdown; Takeout is its EX version |
| jump-over 2 | a forward jump over the falling opponent with 2 (back punch) pressed in the air |
| oki | pressure on a knocked-down opponent as they get up |
| meaty | an attack timed so its active frames meet the opponent's first frames after getting up |
| vortex, reset | ending a combo early into a fresh mixup; the combo counter and damage scaling start over |
| AUTO dummy | the Practice dummy on Block AUTO: after the first hit it blocks everything the game lets it block |
| copy | a training copy of the game that waits for the bot's input every frame, so lab patterns are frame-exact |

## Sources

- The game's move tables (`data/moves/mkx_moves.json`, read from the game's
  `MKScript` files; see [MOVES.md](MOVES.md)): start-up, active, recovery,
  block and hit advantage, cancel frame.
- The post-patch combo guide video "Mortal Kombat X: SCORPION (Hellfire) NEW
  Combo Guide" (13 October 2016); its description is saved in
  `data/moves/raw/yt_descriptions.json`.
- Prima Games, "Mortal Kombat X – How to Play Scorpion: Combos and
  Strategies" (Bryan Dawson): the fireball run cancel input, the 2,1
  pressure loop, uses of Hell Fire and Flame Aura, the vortex.
- The SuperCombo wiki's MKX Movement-Canceling page and Scorpion's specials
  (`data/moves/raw/supercombo/`): how runs and dashes cancel.
- Test Your Might forum threads on fireball cancels, read through
  search-result snippets only: hold 1 the whole time, do not dash before the
  fireball animation starts, and `f, f+bl` gives an instant run.

Tournament matches could not be used as data: match videos carry no input
record.

## Game plan

Hellfire is a pressure and vortex variation. Up close it keeps the turn with
strings that are plus on block (1, 3, 4, 1,1, 2,1 and 2,1,4 are +1 or +2)
and with fireball run cancels: a string is cancelled into the fireball, 1 is
held, and Scorpion dashes into a run before the fireball comes out, so he is
next to the opponent again with the advantage. From there: another 2,1, a
low (b+3), an overhead (f+4, f+2) or a throw. Any hit turns into a 30-40%
combo through Flame Aura, the teleport and the spear. On a knockdown, Hell
Fire is unblockable and stops a tech roll. At range, Hell Fire catches
opponents who sit and block, and the teleport punishes projectiles. The raw
specials lose badly on block (spear and teleport -23, takedown -32), so they
belong in combos, not in neutral.

## Frame data

From the game's move tables.

| Move | Start-up | On block | Note |
|---|---|---|---|
| 1 | 9 | +2 | |
| 3 | 7 | +2 | fastest high, +26 on hit |
| 4 | 10 | +2 | |
| 1,1 | 7 | +1 | |
| 2,1 | 13 | +2 | the pressure string; cancel from frame 18 |
| 2,1,4 | 22 | +2 | |
| 1,2,3 | 9 | -2 | |
| b+1,2,1 | 16 | -1 | |
| d+1 | 6 | -7 | fastest poke |
| d+3 / d+4 | 7 / 8 | -4 / -7 | lows |
| b+3 | 11 | -11 | low; cancels into the spear |
| f+4 | 25 | -8 | overhead; cancel from frame 39 |
| f+2 | 17 | -6 | overhead; knocks down |
| b+2 | 17 | -2 | launches on hit (+44) |
| Fire Ball | 35 | -11 | EX: +8 on block |
| Hell Fire | 27 | unblockable | |
| Flame Aura | 18 | -11 | |
| Spear / Teleport | 23 / 21 | -23 | combo tools only |
| Takedown | 11 | -32 | EX has armor (a wake-up option) |

## Core tech

- **Run**: `f, f+bl`, with block held to keep running. It costs stamina. A
  run can be cancelled into any attack or special, but not into a neutral
  or back jump. Measured in the game, a run keeps going by itself after the
  inputs stop (about 17 units a frame, draining about 1 stamina a frame);
  down stops it on the next frame, after about 30 units of slide, while
  back, block and back+block do not.
- **Fireball run cancel (FBC)**: `d, b, 1`, keep 1 held, wait until the
  fireball animation starts, then `f, f+bl`. The fireball never comes out
  and Scorpion runs in with the advantage. Stamina rules and timing are in
  "Fireball run cancel as pressure" below.
- **Pressure loop**: `2,1 ~ FBC, 2,1 ~ FBC, ...`, mixing in b+3 (low), f+4
  (overhead) and throws after the run. Guides call it uninterruptible when
  done fast; measured, the opponent gets 5-8 free frames before the next
  2,1, so it is a frame trap, not a true blockstring.
- **Special cancels**: grounded normals cancel into specials only when they
  connect (hit or block). In the routes, `~` means the special is input at
  once.

### Route notation

Macros are written as space-separated tokens. The tokens used on this page:

| Token | Meaning |
|---|---|
| `2,1`, `f+4` | a normal or string, each hit tapped |
| `~d,b,4`, `~d,b,4+bl` | a special's motion, the last button with the last direction; `+bl` makes it EX |
| `w20` | 20 frames of nothing |
| `?24` | hit-confirm: wait up to 24 frames for hitstun, else stop |
| `?+60` | wait up to 60 frames for a new hit (one that landed after this step began), else stop |
| `?b24[spec]` | block-confirm: wait up to 24 frames for the opponent to block and go on; if the attack hits instead, play `spec` and end there |
| `~b,f,?1` | the motion, then hold its last direction (up to 6 frames) until the starter hits, then the button |
| `~b,?f,1` | hold the motion's first direction while the hit is checked; on a hit, the last direction with the button. Blocked or whiffed, the motion is never finished, so no special comes out |
| `!20` | wait up to 20 frames for the opponent to be in a hit state a combo can continue from (such as a landed spear), else stop |
| `down` | go on only if the opponent is down or still being hit (`0x46xx`), else stop at once |
| `r`, `r-2` | wait until Scorpion can act again, at most 160 frames (a link); `r-2` lets go 2 frames sooner |
| `ready` | wait until Scorpion can act (up to 60 frames); stop if he is knocked down, getting up or being hit |
| `run8`, `fbc6.8` | a run of 8 frames; an FBC that holds 1 for 6 frames, then runs 8 |
| `near180` | let a run-in close to 180 units (up to 30 frames); if the run ends short, stop it and stop |
| `jf`, `ju`, `jb`, `j1`..`j4` | jump forward, up, back; a button in the air |
| `a2a110`, `a2a110p` | in the bot's jump, wait until the opponent will be within 110, then the air attack; `p` times it for the neutral-jump punch |
| `af22` | in a jump, wait until 22 frames in the air, then the air attack |
| `land60` | in the air, wait until 60 units high or lower |
| `[a\|b]` | one of these at random |
| `{@c a\|b}` | the first alternative whose conditions hold: `@c` / `@mid` opponent cornered / not, `@bc` bot cornered, `@g150` gap at most 150, `@far140` gap at least 140, `@m1` at least one bar of meter, `@s75` at least 75 stamina, `@aura` Flame Aura available, `@h11` opponent's life above 11% |

## Published combo routes

### Post-patch combo guide (2016)

| Route | Damage |
|---|---|
| [2,1 / b+1,2 / f+4] ~ Flame Aura, 2,1,4 ~ teleport, 2,1 ~ spear, jump-over 2, f+4 ~ takedown | 37-40% |
| 2,1 ~ FBC, b+1,2 ~ Flame Aura, 2,1,4 ~ teleport, 2,1 ~ spear, jump-over 2, f+4 ~ [teleport / takedown] | 34-36% |
| 1,2,3 ~ teleport, run, 4 ~ spear, jump-over 2, f+4 ~ Flame Aura, [3 / 4] ~ [teleport / takedown] | 34-37% |
| b+2, run, 2,1,4 ~ teleport, d+2 | 27% |
| corner: f+4 ~ Flame Aura, 1,2,3 ~ teleport, 4 ~ spear, jump-over 2, 4 ~ takedown | 40% |
| X-ray: f+4 ~ Flame Aura, 2,1,4 ~ teleport, [2,1 / 4] ~ X-ray | 50-52% |
| 1 bar: [b+3 / f+3] ~ EX teleport, jump 3 ~ teleport, 2,1 ~ spear, jump-over 2, f+4 ~ Flame Aura, 3 ~ takedown | 30-31% |

**Vortex:** end a combo early after the last f+4 and go straight into
another f+4 (overhead) or b+3 (low) instead of the takedown, which the
opponent expects.

### Big combos (survey, 3 December 2026)

Sources: about 45 YouTube combo videos (titles, descriptions and comments
only; most give only a damage figure in the title, no inputs), the
MadDoggGames complete combo guide (April 2016, with a damage figure for
every route), WonderChefCooks' advanced guide (May 2015), Prima Games and
GamePressure, and Test Your Might through search snippets.

Published "huge" Hellfire combos are of three kinds:

1. **True combos on the final patch: about 50-56%.** `R_aura_f4` measured
   52-53% meterless with the aura's burn (by the game's own can-block flags,
   only about 33% of it is a true combo: see "Holes in the routes,
   measured"). The only video marked as XL-patch (Jetstream Play, "41% -
   56%", patch 1.14, December 2016) tops out at 56%. "Biggest Hellfire Combo
   58%" (March 2017) needs an f+4 link that one commenter had landed only
   five times (their best: 56%). 60% in the corner (Dalpha, April
   2016) and 61-77% (CHECK, January 2017, labelled MKX; unclear whether pre-
   or post-patch) give no inputs.
2. **Resets: 66% and up.** 66% meterless (2022, XL on PS4), 69% with a
   double reset, 73% with an X-ray, 84% (2 bars), 90%, 104%, 110%, 115%
   (full meter, 2026), 135% (CHECK, 2015), and an "infinite" (2023). A
   reset drops the combo on purpose into a stun or knockdown setup and
   starts again, so the combo counter and damage scaling start over. Every
   restart is a gap the opponent can block, jump, wake-up attack or break:
   the 69% video's double reset works only if the opponent jumps and then
   blocks. These pile up on a dummy or a passive AI, not on a person who
   knows them.
3. **Patched out:** two Flame Auras in one combo (2015 videos: 53% with 3
   bars, 46% with 1), and a 2015 corner combo built on the second aura.

MadDogg's routes (April 2016, before XL; the guide's own figures, which run
lower than the bot's measurements because those include the burn):

| Route | Bars | Where | Damage |
|---|---|---|---|
| f+4 ~ Flame Aura, 2,1,4 ~ teleport, b+1,2 ~ spear, jump 2, f+4 ~ takedown | 0 | mid | 40% |
| f+4 ~ Flame Aura, 2,1,4 ~ teleport, 2,1,4 ~ Flameport, run, 2,1 ~ spear, jump 2, 4 ~ takedown | 1 | mid | 45% |
| Flame Aura (anti-air), 2,1,4 ~ teleport, 2,1,4 ~ Flameport, run, 2,1 ~ spear, jump 2, 4 ~ takedown | 1 | mid | 40% |
| f+4 ~ Flame Aura, 1,2,3 ~ teleport, 4 ~ spear, jump 2, f+4 ~ takedown | 0 | corner | 40% |
| f+4 ~ Flame Aura, 1,2,3 ~ teleport, 2,1,4 ~ Flameport, run, 2,1 ~ spear, 2,1,4 ~ takedown | 1 | corner | 44% |
| f+4 ~ Flame Aura, 2,1,4 ~ teleport, 2,1 ~ X-ray | 3 | mid | 50% |

One bar of Flameport adds about 5 points over the meterless route from the
same starter. In the guide the X-ray adds 10 for three bars, but on 2
December the bot's X-ray route measured below its meterless route (43%
against 52%). The true-combo X-ray ending of 6 December is in "Later route
changes".

Add-ons that raise any combo:

- **Hell Fire on the knockdown** (d,b,2; hit level "type4" in the move
  table, unblockable; 6 damage, EX 9). A 2015 3-bar video credits 9 of its
  53% to an EX Hell Fire after the knockdown and says it was tested against
  tech rolls and back dashes. Every bot route ends in a takedown (a
  knockdown), so a Hell Fire timed for the wake-up adds to every one. A Test
  Your Might guide says only a wake-up attack avoids it after a throw (that
  thread may be about MK9, where Scorpion also had a Hell Fire).
- **Takeout** (EX takedown, 15 damage against 11) as the ender: one bar.
- Unverified, from a video comment: 1,2,3 ~ teleport, run to switch sides,
  2,1, up to three times, the last one 2,1,4 ~ Flame Aura, reportedly up to
  50% meterless.

Expected gains for the bot, in order: Hell Fire timed for the wake-up after
each route's takedown (it applies to every combo); the 1-bar Flameport
route (the X-ray mask keeps bars for EX moves and breakers, and this is an
EX move); the corner routes. Resets are not used: each restart is a gap a
person can block.

## First routes in the bot (2 December 2026)

The first batch added 17 moves to Hellfire's list (`ROUTES` in
`mkx/actions.py`, 51 to 68 moves), measured from point blank:

| Move | What it does | Damage |
|---|---|---|
| `R_aura_f4` | f+4 (overhead) ~ Flame Aura, 2,1,4 ~ teleport, 2,1 ~ spear, jump-over 2, f+4 ~ takedown | 52-53% |
| `R_aura_b12` | the same from b+1,2 | 50% |
| `R_aura_21` | the same from 2,1 | 50% |
| `R_b3` | b+3 (low) ~ spear, jump-over 2, f+4 ~ Flame Aura, 2,1,4 ~ teleport | 34% |
| `R_aura_21_open` | the 2,1 route stopped after the jump-over 2, for an f+4 / b+3 reset | 32% |
| `R_123` | 1,2,3 ~ teleport, run, d+2 | 25% |
| `2,1~aura`, `b+1,2~aura`, `f+4~aura` | the cancel alone | 12-14% |
| `2,1,4~tele`, `1,2,3~tele` | the cancel alone | 14% |
| `2,1~spear`, `b+3~spear`, `f+4~spear` | the cancel alone | 6-10% |
| `run`, `fbc`, `2,1~fbc` | a run; a fireball run cancel; 2,1 into it (pressure on block) | - |

The damage is above the guide's 37-40% because Flame Aura keeps burning
through the rest of the combo. Past the jump-in these are not true combos
(see "Holes in the routes, measured").

Every combo and cancel except the three pressure moves is hit-confirmed:
after the starter it waits for the opponent to be in hitstun and drops the
rest if not. Against the dummy set to block, the routes stopped after the
blocked starter (1.2% chip) and never threw the unsafe special.

**Fresh-hit confirm.** In the first in-game run against the Hard AI (26 game
minutes), the routes got past the confirm 15-29% of the time but then dealt
only 9-14%, at every spacing. Frame traces showed why: the bot often started
a route while the opponent was already in a hit state it could not combo
from (`0x4610`, held in a grab such as the takedown's tackle, or `0x460D`,
knocked down). The confirm passed on that old state, the starter knocked him
down and the rest whiffed. The confirm now needs a fresh hit from the move
itself (damage dealt since it started) and rejects those two states. A route
started on a knocked-down dummy now stops after the starter; a fresh one
still does 50%.

**Timing:**

- A special input too early cancels the string before its last hit lands
  (2,1 ~ Flame Aura input right after the taps cancelled the 1). The cancel
  waits until after the last hit: 14 frames after 2,1's taps, 24 after
  2,1,4, 20 after f+4. The buffer is wide: 2,1,4 into the teleport works
  from 16 to 32.
- Links are timed from the moment Scorpion can act again (`r`), not by fixed
  delays: after Flame Aura he is free at frame ~76 and the stun ends at ~87.
- FBC from neutral: Scorpion dashes into the run at frame ~19 however early
  `f, f` comes. Cancelled from 2,1 the fireball starts later, so 1 must be
  held about 16 frames before `f, f+bl`.

**Not used:** the guide's fireball-cancel combo (timing not solved, and it
does less than the aura route), the b+2 launcher route (12%), the X-ray
route (43%, less than meterless at the time), and 1,2,3 ~ teleport, run,
4 ~ spear (the spear is too slow to catch the falling opponent).

## Spear follow-ups and guarding (2 December 2026)

Two weaknesses showed in play: after landing a spear the bot often threw
another spear instead of the follow-up combo, and on defense it was weak to
mixups. Four moves were added (72 in all):

| Move | What it does | Measured |
|---|---|---|
| `R_spear` | spear; if it lands: jump-over 2, f+4 ~ Flame Aura, 2,1,4 ~ teleport | 31% from gaps 170-250 |
| `R_tele` | teleport; if it lands: 2,1 ~ spear, jump-over 2, f+4 ~ takedown | 34% |
| `after_spear` | for a spear that already landed: waits up to 20 frames for the spear stun, then the same follow-up as `R_spear` | 31% in all after a spear from 130-300; stops after 20 frames if nothing landed |
| `guard` | crouch-blocks (stops lows and mids; highs whiff over it) and stands only while an overhead is coming: a jump-in, or a normal whose move-table level is overhead, named from `PlayerInfo + 0x228` on its first frame (Grandmaster Sub-Zero: b+2) | against the Hard AI, guarding only: 0.48-0.59 life bars lost per game minute; crouch-blocking only: 1.41; standing block only: 1.65 |

The policy rarely picked the new `guard` (29 times in 29 game minutes) and
kept its old plain blocks, so the old moves were changed instead: `block`
and `block_low` now guard for their 6 frames, and `wait`, `walk_f`, `walk_b`
and `crouch` block on reflex on any frame where the opponent is attacking
within 360 units (`Step.reflex`, `Env.attack_coming`). Against the Hard AI,
doing only that move for 40 s: `wait` 0.72, `walk_f` 0.87, `block` 0.81 life
bars lost per game minute (plain standing block: 1.65). The move names and
order stayed the same, so the network and the learner carried on unchanged.

What still got through the guard was mostly throws (there was no throw
escape yet) and, against other characters, overheads in the middle of
strings (the move id keeps the string's first button).

## Defense (2 December 2026)

Problems seen in play: the AI threw the bot while it blocked (crouching
does not avoid throws in MKX); breakers are worth spending only when
trapped in a long combo or when life cannot afford another combo; and at
full-screen range the bot used close attacks where a teleport, spear or
fireball fits.

A 200-minute training run showed:

- 51% of all decisions were made while the bot was in hitstun, where no
  input comes out (about 20 per combo), and 28% during its own attack.
- Of the route attempts only 2-8% were blocked; 18-40% were hit out of their
  start-up and 41-66% never touched the opponent (out of range, or the
  opponent moved). So stopping the confirm on block barely matters.
- Sub-Zero's throws: the thrower in `0x1201` for ~70 frames, about 8%
  damage each, about two per game minute, some on a blocking bot: 8-11% of
  all damage taken. The guard reflex read the throw's start-up (`0x5200`) as
  an attack and blocked, which a throw beats.

Changes, each tested in Practice or a local versus:

| Change | Test |
|---|---|
| A move ends when the bot can act again: if the bot is hit, blocks or is grabbed while a move plays, the move stops and the bot guards until free (`Env.helpless`, `_Interrupted`) | offline replay; in the game: 0 decisions started while helpless in 2 minutes |
| Throw escape: the bot reads which throw it is from its own `obj + 0x11E8` on grab frame 3 and presses 1 (plain throw) or 2 (forward throw) | a second virtual pad threw the bot in a local Two Player versus. 1+2 together escaped only forward throws, 1 only plain ones; 1-then-2 and 2-then-1 escaped only the kind of the first button (only the first press counts); the right button anywhere from grab frame 2 to 12 escaped 22 of 22. Final rule: 10 of 10 escaped (2% damage instead of 12%) |
| Breaker (forward + block, held when the next hit lands; a short press between hits does nothing; costs 2 bars and empties stamina) only when cornered (back to the wall, within 60 of \|y\| = 1300) with 15%+ of the combo taken, or when life is at or below the 75th percentile of the combos taken this session (15% against Hard AI Sub-Zero, whose combos on the bot ran median 11%, 90th percentile 19%) | breaker input tested in the game (2 bars spent, opponent knocked off) |
| Moves out of reach are not picked (`move_reach`, `PolicyBot.allowed`): reach per attack is measured against the standing dummy (`tools/measure_reach.py` writes `data/moves/reach.json`); routes take their starter's reach; 40 units of slack | - |

### How new moves enter the network

When moves are added, every old move keeps its network output, and each new
move's output starts as a copy of its starter's (`STARTER` in
`mkx/actions.py`: `R_aura_21` starts from 2,1), plus 0.3 for hit-confirmed
moves. The learner's large-margin loss on demonstrations treats a move and
the moves that extend it as compatible, so a demonstration of the plain 2,1
does not count against `R_aura_21`.

## Holes in the routes, measured (3 December 2026)

Measured on a training copy (Practice, Training Room, Hellfire Scorpion
against a Grandmaster Sub-Zero dummy, start gap 110). Two judges:

1. **The game's own "could block now" check**, read every frame (`can_block`
   in `tools/lab_core.py`, after the game's
   `FGCharacterObj::CanIBeInABlockingState`, read from the game's debug
   symbols with Ghidra): `mMoveLimitors.mNoBlockReact` / `mNoBlockAttack` and
   their timers, the airborne flag, two override-flag bits, and three
   states. Offsets: [MEMORY_MAP.md](MEMORY_MAP.md), "Can-block flags".
2. **The Practice dummy on Block AUTO** (`python tools/drone_settings.py PID
   BlockMode=1`). The first hit lands; then it blocks everything it can,
   with the right stance, as soon as the game lets it.

**The 0x46xx hit state is not the lock.** A hit reaction turns blocking off
(`ReactionBlockFlagHandler`, by the attack's reaction flags), and the
reaction's own script turns it back on partway through
(`EnableBlockingInReaction`). Example: a jump-in 2 on a standing opponent
let him block again 16 frames after the hit, with 27 more frames of
`0x4600` still to go. The AI's breakout count (`AIAttackProps` victim-hit
breakout) marks the end of the animation, not the end of the lock.

So every route ending "spear, jump 2, f+4 ~ takedown" is a true combo only
up to the jump-in. That covers all of the first bot routes and all of
MadDogg's. The meterless one is 33.0% true. After the jump-in the opponent
has 22-23 frames in which holding standing block stops the f+4 ~ takedown
(f+4 is an overhead), so that ender's 18.6% lands only on a dummy. Deeper
jump-ins (wait 20-24) followed by 3 or 1 (start-up 7 and 9) still left 2-8
frames to block. On the AUTO dummy every follow-up after the jump-in was
blocked: f+4, 4 and 2,1. (On 7 December a way to make the jump-over a true
combo was found: see "Later route changes".)

**Airtight replacement: no jump-in.** The spear stun keeps blocking off for
about 110 frames, so f+4 ~ takedown goes in right after it:

| Bars | Route | True damage |
|---|---|---|
| 0 | f+4 ~ aura, 2,1,4 ~ tele, 2,1 ~ spear, f+4 ~ takedown | 38.0 |
| 0 | the same, ending b+1,2 ~ takedown | 37.4 |
| 0 | the same, ending 2,1,4 ~ takedown | 35.4 |
| 1 | EX aura start, then as the 38.0 route | 40.5-41.1 |
| 1 | ... spear, 2,1,4 ~ EX teleport, run, 2,1 ~ takedown | 39.2-40.8 |
| 1 | ... spear, f+4 ~ EX takedown | 38.7 |
| 2 | EX aura start and f+4 ~ EX takedown | 42.5 |
| 3 | ... spear, f+4 ~ X-ray | 41.3-42.0 (in 1 trial of 2 the X-ray did not come out) |

The AUTO dummy blocked nothing in these routes (2 trials each, the X-ray
excepted). The earlier figures (meterless 52.8, EX aura 56.8, EX teleport
after the spear 56.3) were true only by the old test, which used the 0x46
state; by the game's flags they hold about 33. In these routes three bars
bought no more than two.

**Knockdowns.** While the opponent lies in `0x460D` and through the get-up,
the flags read "can block" from the first frame, but the AUTO dummy reached
block only about 10 frames into the get-up. For knockdown holes the dummy is
the judge; the flags over-count. A Hell Fire after the takedown adds 6.0:
it hits during the rise (`0x2003`) with no free frame, and it is
unblockable anyway. Wake-up options (tech rolls, wake-up attacks) were not
tested: the dummy's RollMode and WakeupMode values were unknown, and its
wake-up attack list is empty until the menu fills it.

## Airtight routes in the bot (3 December 2026)

Every changed or new route below was re-run exactly as the bot plays it,
2 trials each, on the AUTO dummy. "True" damage counts until the opponent
could first have blocked, by the game's flags. The move list grew to 78.

**Openers fixed:**

- `b+3~spear`, `R_b3`: the `?24` confirm waited for b+3's hit to register,
  which put the spear 24 frames late. By then the opponent could block for
  24 frames and act for 19, so the spear was always blockable (old `R_b3`:
  3.0 true). New input `~b,f,?1`: b,f during b+3, hold forward until b+3
  hits, then 1 on the next frame (any wait of 1-4 after b+3 works). `R_b3`
  became b+3 ~ spear, then f+4 ~ aura and the airtight tail: 25.9 true,
  nothing blocked.
- `R_spear`: a raw spear (hit-confirmed), then f+4 ~ aura and the airtight
  tail: 24.3 true, nothing blocked (6.3 true with the old jump-in).
- `after_spear` (used after a spear has landed): the same tail, no jump-in.
- `R_tele`: the jump-in is gone from it, but a raw teleport still leaves the
  opponent 11-12 frames to block before anything can link (3, 1 and d+1
  were all blocked). On the AUTO dummy the teleport hit (5.0) and the 2,1
  after it was blocked. It stays: the rest lands only on someone who does
  not block, and a blocked 2,1 is +2 for Scorpion.

**Added** (hit-confirmed after the starter; the AUTO dummy blocked nothing
in any of them):

| Move | Bars | Route | True damage |
|---|---|---|---|
| `R_aura_f4_tight` | 0 | f+4 ~ aura, 2,1,4 ~ tele, 2,1 ~ spear, f+4 ~ takedown | 38.0 |
| `R_aura_21_tight` | 0 | 2,1 ~ aura, then the same | 34.6-35.3 |
| `R_aura_b12_tight` | 0 | b+1,2 ~ aura, then the same | 35.3 |
| `R_aura_f4_ex` | 1 | f+4 ~ EX aura, then the same | 40.0 |
| `R_aura_f4_ex2` | 2 | f+4 ~ EX aura, ..., f+4 ~ EX takedown | 41.4-42.5 |

One trial each of the f+4 and b+1,2 routes returned "never settled": the
dummy was not back at idle and full life in time, so the route never ran.
With no meter an EX input comes out as the plain special (38.0 measured).
Since the input audit of 5 December, the meter mask allows a move with EX
presses only with the bars for them ([INPUTS.md](INPUTS.md), cause B).

The old aura routes (with the jump-in) stay in the move list for the
learner to weigh: past the jump-in they pay only against someone who does
not block. Whiff punishes try the tight routes first (same starters, so the
same reach and timing).

### Hell Fire on the knockdown (`oki_hf`)

Hell Fire is unblockable but takes 27 frames to come out, so the question is
when the opponent can act before it lands. After the 38.0 route, AUTO dummy,
2 trials each:

| Hell Fire pressed | Normal get-up | Delayed get-up (dummy DelayedGetup 1) |
|---|---|---|
| the moment the bot can act after the takedown | +6.0; the opponent can act 2-3 frames before it hits | misses |
| 8 frames later | +6.0; 11 frames | misses |
| on the opponent's get-up frame (`0x6202`) | +6.0; 22 frames | +6.0; 20-21 frames |

The get-up is short, so pressing on the opponent's get-up frame is too late
by most of the 27 frames, and no single timing covers both get-ups.
`oki_hf` is `down ~d,b,2 r`: pressed at once, only if the opponent is down
or still in a hit reaction (`0x46xx`; standing, it stops after 1 frame). It
is a near-meaty on a normal get-up, and a delayed get-up beats it. An
earlier trial that gave the opponent 0 frames at the 8-frame delay came from
a run where the opponent rose later.

The Hell Fire ground rule of 5 December restricts plain Hell Fire and
`oki_hf` further: plain Hell Fire never hit an opponent still lying down
(0 damage in 787 of 787), while EX Hell Fire hit 95% ([INPUTS.md](INPUTS.md),
cause Z).

## Fireball run cancel as pressure (4 December 2026)

The FBC is meant to keep pressure on at little risk: attack, cancel, run in,
attack again. In online matches it did little of that:

- 69-74% of the FBCs came from neutral;
- `2,1~fbc` got the bot hit in 43% of its uses (its 2,1 had whiffed or been
  stuffed 78% of the time);
- after a neutral `fbc` the bot attacked within 12 frames only 58% of the
  time;
- a raw fireball from closer than 150 got the bot hit within 60 frames 53%
  of the time (150-300: 9%; offline against the AI: 49%).

**Measured on training copies** (per-frame traces):

- Stamina: the cancel spends 25 on a dash (`0x2010`), then starts the run
  (`0x2014`, another 25) only if a full bar (50) is left after the dash. 74
  at the cancel point gave a dash, 78 a run. A dash cannot be cancelled: the
  attack after it is eaten and Scorpion is free 13+ frames later. Under
  about 25 the full fireball comes out.
- Regeneration: flat for ~105-120 frames after any use, then slow, then ~1
  a frame; full from 47 at ~225 frames, from 0 at ~270. So about one FBC
  per 3-4 s.
- The run keeps going by itself after the inputs stop, at ~17 units a
  frame, draining ~1 stamina a frame to 0 (it pushes against the opponent at
  gap ~60). Down stops it on the next frame (~30 units of slide); back,
  block and back+block do not.
- The FBC holds 1 to the end. A follow-up starting with 1 (d+1) right after
  it is no new press: only the down comes through, as a crouch that stops
  the run. d+1 whiffed every time from 150-200 until one frame with nothing
  pressed was put before the follow-up.

**Rules:**

1. `fbc` and `2,1~fbc` only with 78+ stamina (`PolicyBot.FBC_STAMINA`).
   Regeneration is not counted, since it stands still for ~2 s after any
   use.
2. No raw fireball (`fireball`, `ex_fireball`) from closer than 150 unless
   the opponent is in hitstun or blockstun (`PolicyBot.FIREBALL_CLOSE`).
3. `2,1~fbc` is `ready 2,1 w10 ?b24[aura route] fbc16.6 near180 [mix]`: the
   cancel only if the 2,1 was blocked (`?b24`, a block-confirm). On a hit it
   plays the airtight 2,1 ~ aura route instead (35.3%, as
   `R_aura_21_tight`); on a whiff it stops (no fireball, stamina kept).
4. The run-in always ends in an attack: `near180` waits for the run to close
   to 180 (up to 30 frames; it stops the run with down and drops the rest if
   the run ends short), then `[2,1|2,1|th|d+1]` picks one at random. With
   `train.py --fbc-read on` (`FBC_READ`), when the opponent is holding block
   as the run-in closes, the finisher is the throw three times in four and
   2,1 otherwise.
5. `run`, `fbc` and `2,1~fbc` start with `ready`: press nothing until
   Scorpion can act (up to 60 frames), and drop the move if he is knocked
   down, getting up or being hit.

**Why most FBCs never came out.** With enough stamina (75+), `fbc` ran only
28% of the time offline and 11% online, `2,1~fbc` 40% / 5%, and plain `run`
12% / 11%. Over half of the FBC picks (offline 345 of 677, online 52 of 84)
came while Scorpion was still in his previous special: a macro then ended on
its last input, not when he could act, so the next pick's inputs landed
inside the old move and the timed hold broke. Others came while he was
knocked down, crouching or blocking, where the run's `f, f` is lost (lab:
`run` right after `guard`, `block_low` or `crouch` failed 3 of 3; `fbc`
survived those). With `ready`: 3 of 3 for all of those, and `fbc` right
after his own fireball or teleport 3 of 3 (after a spear that lands he stays
busy past 60 frames, so it is dropped). Dashes are double taps too and
failed the same way (offline: from standing `dash_f` came out ~67% and
`dash_b` ~73%, but 35-41% of their picks came inside his previous special,
where they came out ~5%). The input audit of 5 December later made every
macro wait until Scorpion can act ([INPUTS.md](INPUTS.md), causes A, F and
M).

Lab results after the fixes (standing Grandmaster Sub-Zero on block, 1-2
trials each):

| Move | From (gap) | Result |
|---|---|---|
| `2,1~fbc`, then 2,1 | point blank (110) | both blocked; the opponent has 8 free frames before the second 2,1 |
| `2,1~fbc`, then d+1 | 110 | blocked; 5-6 free frames |
| `2,1~fbc`, then throw | 110 | the throw lands |
| `2,1~fbc` | 300 (the 2,1 whiffs) | stops; no fireball, stamina 100 |
| `2,1~fbc` | 110, dummy not blocking | 35.3% (the hit branch) |
| `fbc`, then 2,1 / d+1 / throw | 150, 200, 250 | every follow-up blocked or landed, at gap 106-141 |

The hole after a blocked 2,1 (5-8 frames) is the FBC's own: the run starts
at a fixed point in the fireball. It is a frame trap, not a true
blockstring. Tests: `python tools/test_fbc_rules.py` (fake game states; no
game needed).

## Jump attacks and one-frame confirms (6 December 2026)

Labs on a training copy, with a simulated input delay of 3 frames.

- **Neutral-jump punch (j1), by frames in the air when it starts.** Against
  a standing dummy it hits from 21 to 28 frames up (gaps 97-112). Against a
  crouching dummy (Block AUTO, so the first hit lands whatever its height)
  it hits from 22-23 to 27, passes over sooner and whiffs at 28. The game's
  AttackProps for it read mid at 21 and overhead from 22; it was not tried
  against a dummy that crouch-blocks everything. The jump kick (j3) hit the
  crouching dummy at 21, 25 and 27.
- **Overhead from 22 frames up, checked in fights.** The Practice dummy
  cannot test it: on Block Mode 3 (always) it changes stance for each attack
  and blocked every jump attack and the f+4 overhead while set to crouch. In
  training fights against the Hard and Very Hard AI (258 jump-attack
  contacts), every jump attack that started 22 or more frames after take-off
  and was blocked was blocked standing (36 of 36: j1 and j2 forward, j1 and
  j3 up, j3 back); started earlier, 11 of 14 blocks were crouching. f+4 was
  never blocked crouching (blocked standing 551 times, 72 of them by an
  opponent crouching or just crouched; 7 hits on a crouching opponent). So
  the jump-in's air attack at 22 frames (`af22`) and the neutral jump's
  punch at 25 are overheads; air-to-air presses can start earlier, where the
  height does not matter.
- **The plain jump** (`jump`): `ju a2a110p j1 ?+40 land60 {@far140 ~b,f,1
  ...}`. An air-to-air punch when the opponent comes into reach (10 frames
  ahead); otherwise the punch at 25 frames up if he is in reach then (to 27),
  never later than 33 up (the bot lands near 37: [INPUTS.md](INPUTS.md),
  cause AG). Air-to-air: 7 of 8 hit, 5 converted into the 35.96 spear route;
  the ground punch hit 7 of 7 on the standing and crouching dummies. A spear
  on landing hit a jumping opponent still 165-177 away (6 of 6) but passed
  under him from 87-93 (3 of 3), hence `@far140`. Nothing links after the
  punch on the ground: the landing recovery eats presses (cause AF).
  `jump_b` keeps the air-to-air kick (`jb a2a110 j3`).
- **b+1 ~ spear (`b1`).** b+1 hits 10 frames into the move, and the spear
  button must land within 4 frames of contact (`b+1 wN ~b,f,1`: the spear
  for N 0-5, nothing from 6). The string's 2 came out at +3, not at +5 (+4
  not tried). The hit-confirm needed two frames of hit reaction, so the
  button landed at +5 and nothing came out (0 of 7). The game's can-block
  flag tells a hit from a block on the first frame (on in all 32 blocked
  cases, off on the first frame of the hits of 11 starters), so the confirm
  now takes one frame when the flag is off ([INPUTS.md](INPUTS.md), cause
  AH).
- **Every hit-confirmed conversion**, true combos on the AUTO dummy (one
  trial each unless noted): b1 37.39 (3 of 3), 2 46.31, 3 39.39, 4 41.39, b3
  37.39, f3 39.39, 1,1 and 1,2 37.52, 2,1 ~ spear 38.52, b+1,2 ~ aura 46.99,
  f+4 ~ aura 50.31, 2,1,4 ~ teleport 47.43 (with an X-ray), 1,2,3 ~ teleport
  25.05 (twice). Against a dummy that blocks everything, all 13 stopped after
  the blocked hit with nothing else out.

## Later route changes (6-7 December 2026)

The routes in `mkx/actions.py` changed after the measurements above; the
code comments there hold the lab figures. The main changes:

- **Hit-confirm conversions** (`CONVERT`). After every plain normal and the
  teleport, the opponent can block on the very frame Scorpion recovers, so
  the only combos are special cancels, juggles and the spear's stun (51
  frames). Each normal and string that can convert holds the special's first
  direction while the hit is checked (`~b,?f,1`): a blocked or whiffed
  starter stays the plain normal, and a hit plays the special and then the
  best tail the spot allows.
- **Ending by position** (`_POS_TAIL`). The teleport always comes out behind
  the opponent, even with him flat against the wall, so a teleport route in
  the corner swaps sides and carries him about 560 out of it. With the
  opponent cornered the routes take the slam ending (spear, slam, air hit,
  no teleport), which keeps him at the wall (f+4 start: 36.71 true);
  otherwise the teleport route (f+4 start: 38.35).
- **X-ray ending.** At three bars the teleport route ends 2,1 ~ X-ray
  instead of 2,1 ~ spear and the usual ending. True combos, delay 3: f+4 ~
  aura 50.31 (38.35 without), 2,1 or b+1,2 ~ aura 46.99, 2,1,4 ~ teleport
  47.43, spear then f+4 ~ aura 39.39 (27.6), spear then 2,1,4 ~ teleport
  37.59 (22.3). Before this the bars only ever went into EX moves (EX Hell
  Fire 82% of them, about +3% damage a bar, against +4-9% a bar for the
  X-ray). The bars are kept when the normal ending already kills (`@h11`:
  the X-ray only with the opponent's life above 11%).
- **Spear tails.** After a spear the combo already holds, the airtight
  tail's second spear knocks the opponent down about 300 away, so the f+4 ~
  takedown after it always whiffed. Spear routes now end on that spear
  (27.6 from a 3; with 2,1 or 2,1,4 into the takedown instead, 26.8 and
  27.3); in the corner a second 2,1,4 ~ teleport keeps him in the air
  (29.4).
- **Jump-over string** (`J2_STRING`, 7 December). An f+4 pressed in the air
  after the jump-over j2 hits comes out on the landing frame as the jump
  string `attack2jumpforward_4towards`, with no landing recovery, and the
  opponent cannot block it. It comes out when the f+4 lands 1 to about 13
  frames after the j2 hits. True combos (AUTO dummy, 0 blocks, 2 of 2 each):
  f+4 start 38.8 (39.5 at delay 3), b+1,2 start 36.1 (36.8 at delay 3).
- **Teleport route endings** (`_FBRC_END`). With the opponent not cornered,
  the teleport route ends with the jump-over and this string (f+4 start,
  delay 3: 39.5 true). Otherwise, with 75 stamina, it ends 2,1 ~ FBC,
  1,1,4 ~ takedown (39.1 from the same start; 1.2 more than f+4 ~
  takedown), and without the stamina f+4 ~ takedown. The jump-over was not
  measured with the opponent cornered (back within 220 of the wall).

## Practice mode notes

- The AI difficulty list ends at VERY HARD; one more step right wraps to
  VERY EASY.
- Practice ignores a second controller by default (player 2 stays the AI or
  dummy); a local Two Player versus takes it as player 2. The lab tools
  drive player 2 from a second pad with the dummy's Enemy Type set to 2.
- The dummy's options (block, tech roll, breaker, wake-up attack, delayed
  get-up) are read and set by `tools/drone_settings.py` on offline copies.
  BlockMode values: 0 none, 1 AUTO, 2 standing block only, 3 always (with
  stance), 4 and 5 partial (4 blocked only the overhead; 5 blocked the low
  crouching and let the overhead and the mid hit). The combo-disable mode
  stayed 0 in the 3 December labs. DelayedGetup 1 gives a delayed get-up. The AI's
  "force next reaction to be blocked" flag can only be set from scripts.
- The pause menu has RECORD / PLAYBACK; the bot does not use it.

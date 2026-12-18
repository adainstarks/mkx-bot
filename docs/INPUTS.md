# Inputs: what the bot presses and what the game does

The bot plays through a virtual Xbox pad (`mkx/pad.py`, `mkx/hookpad.py`).
This page records what the game does with those presses, and the input
audit of 5-6 December 2026, which looked for every place where a move the
bot picked did not come out as meant. Training stayed stopped until each
problem found was measured, fixed and checked in the game. Each problem has
a letter (A to AO); code comments cite them as "cause X" or "INPUTS.md row
AA".

## Terms

| Term | Meaning |
|---|---|
| pick | one decision of the network: one move (macro) from the move list |
| macro | the inputs a pick plays, frame by frame (`mkx/actions.py`) |
| set, lands | a press is *set* on the pad when the bot decides it, and *lands* on the frame the game reads it. Online it lands about 3 frames later (`net_delay`); training simulates this with `train.py --sim-delay 3` |
| gated copy, lockstep | a training copy of the game that waits for the bot's input every frame, so a pattern lands on exactly the frame meant (`tools/launch_copy.py`; `HookPad.ack`, `polled`, `lockstep`; `Env(lockstep=True)`). Online play has no gate |
| on time, late, never came out | the audit's classes for a press: the move started on the frame the press landed; the game kept the press and started the move once the move before it allowed; no move came from it |
| actionable wait | after a macro, press nothing until the bot can act (`Env._act_wait`) |
| stun wait | while the bot is in hitstun or blockstun, block (or break) until it ends (`Env._stun_wait`) |
| in flight | a press of the bot's that is set but has not shown in the game yet (`Env.in_flight`) |
| `link_lead` | how many frames before the bot can act a link's press is let go, so that it lands on time; `net_delay - 1` by default |
| release gap | free frames after block is let go before an attack or throw press (`Env.release_gap`) |
| action word | the fighter's state as read from memory: `0x46xx` hitstun, `0x4A`/`0x4B` blockstun, `0x460D` knocked down, `0x6202` getting up, `0x2003` rising, `0x2014` running. Full table in [MEMORY_MAP.md](MEMORY_MAP.md) |
| row | one frame of a run's per-frame record |

## How the problems were found

- **Press audit.** Every press in the press log (`Env.press_log`, saved per
  chunk as `presses`) is matched to the move the game started for it
  (`mkx/intent.py`). The first audit, before the press log existed, worked
  from the raw rows of the training runs.
- **Labs on a gated copy.** Each pattern ran at least twice, with positions
  reset each trial:
  - raw pad patterns, one frame at a time;
  - the bot's own macros through the env, at simulated delays 0 and 3 as in
    training (with the jump and Flame Aura rules switched off as the
    before-the-fix controls);
  - `tools/cancel_lab.py`: a string and its cancel, frame by frame, with the
    wait before the cancel varied. It reports where the cancel's button
    landed against the contact of the move it cancels, and whether that move
    hit or was blocked (`--p2-block stand|crouch` makes P2 hold a guard on
    the second pad);
  - facing: P2 on the second pad jumps over the bot;
  - wake-up: P2's throw puts the bot on its back, then a P1 pattern plays,
    timed from the knockdown, the get-up, the rise or the first free frame,
    with a per-frame trace of both fighters;
  - teleport: the bot's teleport and a pick after it, through the env as in
    training, with the game AI's recovery record of the teleport,
    `Env._free_in()` and the bot's state on every frame;
  - for X-ray and EX trials, positions are reset before each trial until the
    meter is full (Practice refills the meter on a position reset, not while
    standing still).

  Shared lab helpers are in `tools/lab_core.py`.
- **Tests without the game:** `tools/test_input_fixes.py` and the other
  `tools/test_*.py` scripts named under each cause below.
- **Decisions by state:** the bot's state on the row each decision was
  made. (In a chunk, a decision's `frame` is where it ends, so where the
  next decision is made.)
- **Reading hits from the raw rows:** a blocked hit shows one row of
  `0x4600`, then blockstun (`0x4A`/`0x4B`); a hit stays `0x46`. Counting hits
  from the rows needs two `0x46` rows, or blockstun to rule one out; with one
  row, blocked teleports and blocked wake-up hits count as hits. A kill
  refills the opponent's life for the next round, so a life change either
  way marks a hit.

## Audit runs

All audit runs use a simulated input delay of 3 frames. diag to diag5 are 15
game minutes per copy against the Hard AI. diag6 to diag10 rotate through
the training opponents (the Hard and Very Hard AI and clones of people's
play); diag8 to diag10 cover all 22, 44 game minutes per copy.

| Run | Setup | Presses | On time | Late | Never came out | A pick's first press came out |
|---|---|---|---|---|---|---|
| diag | before any fix: old pad hook with no gate, copies 2 and 3 | 4,050 | 24.7% | 22.0% | 49.8% | 31.0% |
| diag3 | gate, fixes A-L, dashes, runs | 919 | 49.1% | 35.3% | 9.8% | 95.2% |
| diag4 | + release gap 1, throws held | 916 | 49.6% | 36.2% | 8.0% | 95.9% |
| diag5 | + jumps, Flame Aura | 875 | 47.1% | 38.7% | 7.7% | 95.2% |
| diag6 | + act-wait cap 900; Liu Kang, Kitana clone, Predator, Kotal, Kung Lao clone, Cassie; 20 game minutes per copy | 3,933 | 53.1% | 39.8% | 6.5% | 95.7% |
| diag7 | + every hit waited out (N), EX bar threshold (see EX meter); the other 15 opponents, 26 game minutes per copy | 4,758 | 50.9% | 41.2% | 6.4% | 98.3% |
| diag8 | + hit frames' own cap (P), the forced frame before the wait (O); all 22 opponents | 8,338 | 51.2% | 41.7% | 5.9% | 97.8% |
| diag9 | + the rise counts as free (R) | 9,518 | 52.5% | 39.8% | 6.8% | 97.9% |
| diag10 | + start wait (S), dashes (T), cancel windows measured again, late checks (U); copy 1 with the wake-up guard | 9,721 | 51.4% | 41.6% | 6.1% | 98.3% |

- "Late" means the game kept the press and started the move once the one
  before it allowed. A string's later buttons go in before the hit before
  them is over, so most of them count here.
- In diag, 1.2% of the presses were EX moves that came out plain.
- Picks whose first press came out: 95.7% in diag6, 97.8-98.3% from diag7
  on. The first presses that did not are among the counts below.

Presses that never came out:

| Run | Never came out | Why |
|---|---|---|
| diag4 | 73 | 69: the bot was hit within 30 frames of the press landing (a string cannot go on while the bot is being hit). 1: a pick pressed while a jump had not shown yet (fixed, see Jumps). 1: a Burner cancel 5.5 s after the last Flame Aura (fixed, see Flame Aura). 2: teleport cancels off a 3 that whiffed (the game's rule, see Cancels) |
| diag5 | 67 | 65: the bot was hit within 30 frames of the press landing. 1: an EX Hell Fire pressed 24 frames before the bot's own throw ended (fixed, see Long moves of its own). 1: a teleport cancel off a 3 that whiffed |
| diag6 | 257 | 142: the bot was hit out of its string before the next hit could start (138 of them before the earliest frame that hit ever started in the run). 34: hit between the press being set and landing (the 3-frame delay). 71: pressed while the bot was already in hitstun, because the pick was made during a hit (fixed, see Hit while waiting). 10: cancels with nothing after them: 9 whose cancelled hit whiffed after the hits before it connected, 1 b+3~spear whose b+3 connected late (see Cancels) |
| diag9 | 648 | 402: the bot was hit before its own move ended, so the string could not go on (half within 3 frames of the press landing). 149: hit between the press being set and landing. 67: set on the row a hit first showed; the decision was made on the row before, with the bot not yet hit, so it could not have known. 30: cancels whose cancelled move whiffed (its active rows played, `phase` 2: the game's rule), cancels set too late after a late confirm (fixed, cause U), and combo breakers (the bot knocked out of its string, `0x14200` / `0x24202`) |
| diag10 | 597 | 390: the bot was hit before its own move ended. 146: hit between the press being set and landing. 36: set on the row a hit first showed (all 36 had one hit row). 25: cancels whose cancelled move whiffed, combo breakers, presses let go early into the bot's teleport recovery against Reptile (fixed after diag10, cause V; 7 presses across these classes), and a b+3,2,f+2 whose b+3 came out as f+3 when the sides switched (see Sides) |

Other findings:

- One diag5 press was marked "crouching instead": a d+2 pressed while the
  bot was coming down from a back jump. The d+2 came out on the frame its
  press landed, as the macro meant. The press log had marked the press as
  airborne (the game's landing estimate was a frame or two long), so the
  audit expected a jump punch. That is a label, not an input problem.
- diag6 moves that came out wrong:
  - 1: a b+1 came out as 1. A Kung Lao clone teleported to the other side
    between the press being set and landing, so back became forward
    (Scorpion has no f+1). The bot could not have known.
  - 2: EX Hell Fires came out plain at meter 0.3327 and 0.3332 (fixed, see
    EX meter).
  - 12 were press-log labels. In a run (`0x2014`) the bot bobs up to z 7.3,
    and the log called those presses air attacks; the fireball run cancel's
    2,1 and d+1 came out as meant. One more was a jump landing a frame after
    the press was set. The label now needs a jump state.

## Causes and fixes

Each cause was measured first, then checked in the game after the fix.

### A to W

| | Cause | Fix |
|---|---|---|
| A, F, M | Picks pressed while the bot could not act: in its own move, a dash, a hit, knocked down, getting up, in the air or mid-throw (action kind 0x12 is its own throw, not the air). The press was lost or came out as something else. | **Actionable wait** (`Env._act_wait`): after each macro, press nothing until the bot can act and none of its own presses is still on the way (`in_flight`), for at most `ACT_WAIT_MAX` frames (900 since diag5; see Long moves of its own). Online it lets go `link_lead` frames early out of its own attack or the air, never out of a dash. |
| B | An EX input without the bar: the plain special came out. | **Meter mask** (`PolicyBot.meter_mask`, `ex_presses`): a move with n EX presses only with n bars; a bar counts from 0.33332 (`EX_BAR`; see EX meter). |
| C | A special whose first direction was already held: the game needs that direction *pressed* inside the motion window. Crouch 30 frames, then d,b,b+1 with down held on = b+1; with one neutral frame first = Fire Ball. | **Fresh direction** (`_fresh_motion`): one neutral frame first. |
| E | Motion window: the button must come at most 17 frames after the motion's first direction is pressed; 18 fails. | The motion hold keeps 1 frame of margin (`MOTION_MARGIN`). |
| G | A confirm off the very hit being cancelled came too late for the cancel's window. The stray motion came out later as another move. | **Doomed cancels** (`CANCEL_WINDOW`, `_cancel_doomed`): drop the rest of the macro. Windows (the last frame the button may land, counted from contact): 1,2,3 5; 2,1 5; b+1,2 5; f+4 14; b+3 6; b+1 4 (cause AH); 2,1,4 none (cause X). On block (`CANCEL_WINDOW_BLOCK`): 2,1 6 (see Cancels). |
| H | The press log's air flag: action kind 0x12 is the bot's own throw. Online a press lands after the jump has landed. | Fixed flag; the landing is counted with `net_delay`. |
| K | The fight frame counter moves before the fighters are written, and without a gate inputs landed on the wrong frame. | **Lockstep gate** (`tools/launch_copy.py`, `HookPad.ack` / `polled` / `lockstep`, `Env(lockstep=True)`). Without a gate (online, 1x speed) each read waits `READ_DELAY` (4 ms). |
| L | `DelayedPad.release()` queued an extra input, which pushed the next one out. | `release()` makes the newest queued input neutral. |
| N | A second hit during the actionable wait (a meaty hit as the bot rose from a knockdown, a hit after its punish) handed the pick back while the bot was still in hitstun. The press was lost, and the rest of that combo's damage was charged to that pick. diag6: 106 of 4,246 decisions. | Every hit is waited out (`_stun_wait`), at the start of the wait too (see Hit while waiting). |
| O | Every decision takes at least one frame. That frame came after the actionable wait, so a hit landing on it was not waited out (diag7: after an `oki_hf` with nobody down, the next pick was made on the first frame of a hit). | The frame comes before the actionable wait. |
| P | diag7's build counted hit frames against `ACT_WAIT_MAX`. Long air juggles with a knockdown and a meaty hit ran it out 1-2 times a run, and each time the pick was made while the bot was hit or down. | Hit frames have their own cap, `STUN_WAIT_MAX` (3,600 frames, a minute). |
| R | The rise after a knockdown (`0x2003`, up to 38 frames) counted as busy, so the bot pressed nothing there. Every input comes out on the rise (see Getting up). | `0x2003` is in `Fighter.free`. |
| S | A training run's first decision was made at once, with no actionable wait before it. 75 of 120 diag6-diag8 runs began with the bot hit (49), knocked down (24) or getting up (2): the AI plays on while `train.py` starts after the jump to the next opponent. That pick's presses were lost (diag8: a spear pressed on a bot lying down, twice). | `Env.start_wait()` before the first decision (`runner.run_bot`): the stun wait and the actionable wait, with nothing recorded. |
| T | A dash shows 2 frames after its second tap lands, in a few cases 3 (9 of 247 in diag7-diag9; 7 of them after a long pause between the taps). `in_flight()` covered 2, so a pick right after such a dash pressed into it (diag9: `dash_b`, then the 2 of `R_aura_21_open`, lost). | `DASH_SHOWS` is 4 (`net_delay` + 4 frames from the second tap being set). |
| U | A block-confirmed cancel (`2,1~fbc`) and a hit branch's cancel never checked the window. When the confirm came from the later hit (the 2 whiffed, the 1 was blocked), the fireball's button landed past the window and the game dropped it (diag9). | `_cancel_doomed` also runs on the block confirm and before a hit branch: the macro stops there (`confirm_late`). |
| V | The bot's teleport: the game AI's record gives it a fixed length from its start (free at 35 frames on a hit, 64 on block, 53 on a whiff). Against Reptile it made contact 30-32 frames in and was free 14-15 frames after that, and 2 whiffs took 80. The record let the next press go early and the game dropped it (7 of about 1,600 teleports in diag7-diag10, 12 presses). | After a teleport hit, free counts from the contact the env saw (`TELE_HIT_FREE`, 14). A teleport with no contact seen (whiff, block, armor) is waited out to `free()` (see Teleport). |
| W | The X-ray (stance + block) pressed out of a held block: block was never let go, so only stance was a new press and no X-ray came out (3 of 3 such presses in diag6-diag10). | The X-ray press waits until block has been let go for `release_gap` frames, like attacks and the throw (see X-ray). |

### X: the 2,1,4 cancel window

**Problem.** Found on 5 December when the bot played much weaker than
before. Cause G's table had 2,1,4 at 1 frame, so every confirm after 2,1,4
was called late and the route stopped there, before its teleport. Every
aura route (and the spear tail of `R_b3` and `R_spear`) ended after 2,1,4:
in diag10 and the training that followed it, 1 of 112 aura routes that hit
got past it, and a landed `R_aura_b12_tight` dealt 0.16 of a life bar (its
top tenth 0.195) instead of 0.24 (0.353). The lab's 1 frame counts from the
4's second hit, which lands 19 frames after its first; `_contact` is the
first hit, and in real fights most 4s register only that one. In the
training runs before the check existed, the teleport started 19-20 frames
after the 4's first contact (2,330 times), and 98.8% of the 1,573 inside
routes hit.

**Fix.** 2,1,4 has no `CANCEL_WINDOW` entry.

**Checked.** In training after the fix: 2,1,4 then the teleport 14 of 14
(all hit, 20 frames after the 4's first contact), then 2,1~spear 14 of 14
and f+4~takedown 12 of 12. `R_aura_b12_tight` dealt 0.237 per landed route
(top tenth 0.353). Late cancels dropped: 141 in 6,271 decisions before, 4 in
809 after.

### Y: dead picks (`oki_hf`, `after_spear`)

**Problem.** Found on 5 December while checking state labels. `oki_hf`
stops at once unless the opponent is in a hit reaction (its `down` step),
and `after_spear` stops unless the opponent is in hitstun or a move of the
bot's is still out (its `!20` step), yet the network picked them anyway. In
23 training runs, `oki_hf` with nobody down was 6.9% of all 49,219 picks,
99% of them 1 frame long and half followed by `oki_hf` again: a 1-frame
pass under a move's name. `after_spear` with no hitstun was 0.7%. Replayed
on 60 training runs, none of the 5,474 `oki_hf` picks and 1,179
`after_spear` picks the mask rules out did anything of its own (the longer
ones were the passive block reflex every passive pick has, or a Hell Fire
still out from the pick before).

**Fix.** **Dead-pick mask** (`PolicyBot.dead_pick_mask`, on by default;
`train.py --no-dead-pick-mask` turns it off): `oki_hf` only while the
opponent is in `0x46xx`, `after_spear` only while he is in hitstun or the
bot is not free; otherwise the network's next choice is taken. The 288 real
`oki_hf` and 49 real `after_spear` picks in those runs stay allowed. Stats
rows count `dead_picks_blocked`; meta.json has `dead_pick_mask`. Test:
`tools/test_dead_pick_mask.py`. Cause AK later narrowed the `after_spear`
case.

**Checked.** `oki_hf` fell to 0.2% of picks, from 13.2% in the 26 minutes
before the fix and 22-30% in the three runs before that (an earlier training
run had 4-17% an hour: the learner kept coming back to it). Evaluation
phases made 82-108 decisions instead of 176-336 in the same game time: the
1-frame loops are gone.

### Z: Hell Fire on an opponent lying down

**Problem.** Plain Hell Fire was seen to whiff often in matches, for zero
damage, on opponents still lying on the ground, while EX Hell Fire hit them.
Measured on the 5 December training runs (11,929 Hell Fires, each found by
its move hash and credited to the pick that threw it): with the opponent
still lying (`0x460D`) on the frame before the pillar's first active frame,
plain Hell Fire did zero damage 787 times of 787, while EX hit 95% (it hits
a lying opponent: median 17 frames into a knockdown that lasts at least 23).

- Zero-damage Hell Fires picked with the opponent lying or falling: 2,002
  (17% of all Hell Fires): `oki_hf` (which presses the plain one) 952, plain
  `hellfire` 318, EX 728. EX lands 81-94% from those states, so its 728 are
  its normal misses.
- From those states the plain one lands only when the opponent is up before
  the pillar comes (12% when picked with him falling, 31% lying).
- With the opponent in the air when the pillar comes, either version misses
  60-95%.
- The bot's own inputs were not the problem: after fix Y, Hell Fire came out
  for 1,316 of 1,317 picks, 7-8 frames after the pick.
- Online (12 matches on 4 December, before the input fixes): 61 such
  whiffs, 24 of them against a hovering Ermac.
- Against a standing opponent either version misses about half the time,
  all of it the opponent walking or attacking out of the pillar (it hit
  every blocking opponent: it is unblockable). That is left to the network
  to learn.

**Fix.** **Hell Fire ground rule** (`PolicyBot.HF_GROUND_RULE` in
`hellfire_mask`, on by default; `train.py --no-hf-ground-rule` turns it
off): plain Hell Fire and `oki_hf` only with the opponent on the ground and
not lying or held in a grab (`0x4610`); EX in any hit reaction, as before;
Hell Fire at a projectile thrower only when the thrower is on the ground.
Replayed with the bot's own mask code on the same runs, the rule rules out
1,360 of the 2,527 zero-damage Hell Fires, and 345 that landed (3.3% of the
Hell Fire damage, mostly `oki_hf` meeting a get-up). Stats rows count
`hf_ground_blocked`; meta.json has `hf_ground_rule`. Test:
`tools/test_hellfire_rule.py`.

**Checked.** In 16 training runs after the fix (36,835 picks), no plain
Hell Fire or `oki_hf` was picked with the opponent lying or falling (earlier
the same day: 1,286 in 404,788 picks, 0.32%, every one zero damage).
Zero-damage Hell Fires at a down or falling opponent fell to 0.13% of picks
from 0.51%, all of them EX (its normal misses: 94% of EX Hell Fires with the
opponent lying at the pillar landed). The rule overrode the network's first
choice 11 times in 39,005 decisions. Hell Fires landed per 1,000 picks on
two copies, by opponent:

| Opponent | After the fix | Before |
|---|---|---|
| Ermac | 23.3 | 23.3 |
| Kitana | 20.2 | 19.3 |
| Sonya | 20.7 | 19.8 |
| Scorpion | 20.0 | 23.0 |
| Jacqui (rarely a Hell Fire target) | 0.6 | 4.2 |
| all opponents | 16.3 | 21.4 |

The drop over all opponents is the opponent mix: the first runs after the
fix met none of the opponents the bot uses Hell Fire on most.

### AA: Jacqui's machine gun

**Problem.** Found on 5 December checking zoning by opponent. The Very Hard
AI Jacqui's machine gun (`JJ_MachineGun_TRAIT2`, 2.9 shots from range per
game minute) was followed by damage to the bot 85% of the time, the most
damage from zoning of any opponent (0.156 of a life bar per game minute).
Of 1,218 ranged machine-gun shots: hit 56%, blocked 31% (every block from a
crouch: the guard's crouch-block), no contact 13%. The hits: 38% in the
bot's own teleport, 35% while it attacked, 16% in a jump, 10% standing or
walking.

The teleports were the projectile dodge (`Env._proj_dodge`) turning the pick
(a crouch, 95% of the time) into `R_tele`: 288 dodge teleports through the
machine gun, in which the bot was hit first 98.6% of the time and lost 0.071
of a life bar in the next 60 frames. The gun fires a stream, a bullet about
every 6 frames, still coming when Scorpion reappears. Against every other
projectile the dodge met in those runs (fans, hats, fireballs, plasma shots,
spears, soul balls, sword tosses), the opponent was hit first 87-100% of the
time and no life was lost. Crouch-blocking the machine gun cost 0.047 of a
life bar in 90 frames, against 0.087 for a teleport that was hit, and the bot
landed the next hit 37% of the time against 9%. Attacking or jumping into
the gun (51% of the hits) is left to the network.

**Fix.** **No dodge against projectiles the teleport loses to**
(`projectiles.NO_DODGE`, by move-name prefix: Jacqui's machine gun; its EX
version is covered by the name but was not measured): the dodge is left out
and the pick plays (a passive pick guards with the crouch-block). Stats rows
count `projectile_dodge_skips`; meta.json has `anti_zoning.no_dodge`. Test:
`tools/test_projectiles.py`.

### AB: route waits after a seen event

**Problem.** Found on 6 December testing the corner slam route with a
simulated delay of 3, the dummy at the wall. A route's `w` wait counts from
what the bot sees, but after a wait for something seen (`r`, `?`, `!`, `up`,
`ready`, `near`, `?b`), the press set after it reaches the game `net_delay`
frames later than offline. In `?+40 r w12 2,1` (after the air-to-air) the 2
hit the opponent 4 frames lower in his fall (height 26; offline 98), the
juggle shifted, and the last 2,1,4 whiffed its second hit: no takedown
(33.21 against 36.71, the opponent 6 from the wall).

A second, smaller lateness: `r` lets go `link_lead` = `net_delay - 1` frames
early (a link landing a frame early is dropped), so with the delay, links
land a frame later than offline. With the full `net_delay` as the lead, the
2,1,4 corner route did 37.17 with the delay, as offline; with `net_delay -
1`, 34.02. The free-frame prediction itself was exact (real minus predicted
0 for 2,1, 2,1,4, f+4, 1,1,4, b+1,2 and Flame Aura, delay 0).

**Fix.** Route waits after a seen event (`Step.obs_wait`, token `w`; not the
neutral frames inside a run or a motion) are cut online by `net_delay`, less
what the wait already let go early (`Env._obs_late`, counted in
`wait_cuts`); offline they are unchanged. The one route spot affected was
the corner slam tail. `link_lead` stays `net_delay - 1` (the online delay
varies), and the two corner juggles with 3+ hits before the aura (the 2,1,4
starter and the far corner jump-in) end one string shorter
(`_SLAM_TAIL_SHORT`), so they still combo with the link a frame late.

**Checked.** In the lab every corner route did the same damage at delay 0
and delay 3, and at delay 4 with lead 2 (two frames late) all but the plain
2 starter (its confirm). Test: `tools/test_input_fixes.py` (the 2 of `r w12
2` is set 3 frames sooner at delay 3).

### AC: a cancel inside a choice step

**Problem.** Found on 6 December in a press audit. The 2,1 / b+1,2 / f+4 /
2 conversions confirm into `{@aura ~d,b,4 ... | ~b,f,1 ...}`, and the
doomed-cancel check (G) stopped at the `{`. An aura off the 1's own hit (the
2 had whiffed over a crouch) was pressed 9 frames past contact; it never
came out, and with the stray d,b the route's next 2 came out as Hell Fire
(4 times in about 60 game minutes, plus 30 cancels after a hit that never
came out).

**Fix.** `_cancel_lead` resolves a `{...}` step as `_play` will (`_best_ok`,
same frame) and a `[...]` choice by its quickest branch. A special a route
pressed (`Step.special`) that has not started by the route's next `r` or
`ready` drops the rest (`cancel_fails`).

**Checked.** Press audit, specials that came out instead of the move
pressed: 11 in 22,678 presses before the fix, then 4 in 37,711 and 0 in the
23,500 after those.

### AD: dead fights

**Problem.** Two copies came up from their first jump to Practice with no
fighters in the world (both at y 0, the dummy idle, the bot and the clone
opponent moving nobody) and recorded 6 blocks of nothing.

**Fix.** `fight_alive` in `tools/jump_to_practice.py` runs after every jump
(both fighters at y 0 for 2 s while the clock runs) and raises "dead fight";
`tools/launch_copy.py` retries the first jump once, then gives up on that
copy; `tools/train_copies.py` relaunches a copy that failed; the learner
leaves out decisions in a dead fight (`RunLoader.dead` in
`mkx/dataset.py`). Tests: `tools/test_dead_fight.py`,
`tools/test_dead_rows.py`.

### AE: Jason's EX Pursuit scrambles the controls

**Problem.** Found on 6 December in training runs against Jason. Jason's
EX Pursuit scrambles the victim's controls for 43-378 frames. For each logical
input the game presses `table[slot]` from a table at GAMEPAD
(`PlayerInfo + 0x50`) + 0x78, with slots 0 up, 1 down, 2 left, 3 right,
4 back punch (0x10), 5 front kick (0x20), 6 front punch (0x40), 7 back kick
(0x80). The tables read during a scramble reversed every direction and
swapped two face-button pairs. In the scramble the move the bot meant came
out 4.7% of the time, and a wrong move 47%.

**Fix.** **RemapPad** (`mkx/pad.py`; the pad chain is `DelayedPad` ->
`RemapPad` -> `HookPad`) reads the table (`PadTable` in `mkx/state.py`) and
presses what makes the game see the input meant. Stats rows count
`swapped_sets` and `remapped`. Test: `tools/test_remap_pad.py`.

**Checked.** After the fix: 94.4% right, 0% wrong; 1,324 presses remapped
in one block of training data.

### AF: landing recovery

**Problem.** After an air attack that did not hit, the fighter lands into
a landing move while its action reads `0x0000` (standing). The moves have
the same hashes for every character:

| Landing move | Hash | Frames after a whiff |
|---|---|---|
| PadUpAfterLand (neutral jump) | 0x06C30F70 | 8 (after a hit: 1) |
| JumpForwardAfterLand | 0x382CDC01 | 8 |
| JumpBackwardAfterLand | 0x7858B7EB | 10 |
| PadUpAfterPlatformLand | 0xFA549D0D | never seen |

Attack presses landing in it: 1 of 49 came out; on the first row after it,
0 of 14; from the second row after it, 30 of 30. Hits taken in it were
never blocked (0 of 19, one with block held through the hit): the game's
`CanIBeInABlockingState` has a "just landed" check. The bot read standing
there, so its next pick was made and lost.

**Fix.** **Landing recovery** (`state.LANDING_LAG`): `Fighter.free` and
`Env.free()` are false in it, `_free_in` counts it down, and the early link
waits it out; the press guard is unchanged there.

**Checked.** Lab (a whiffed air attack, then 3): the 3 came out 0 of 6
before the fix, 6 of 6 after.

### AG: late air-to-air presses

**Problem.** The air-to-air press (`a2a`) was made whenever the opponent
came into reach, also when the air attack could only start after about
frame 33 of the jump (the bot lands near frame 37): it came out on the
landing or not at all.

**Fix.** No press when it would land past `A2A_AIR_LAST` (33 frames up);
the jump is ridden to the landing and counted (`a2a_late`, the 10th
`combos` value). Tests cover the boundary at delays 0 and 3.

### AH: one-frame hit-confirm

**Problem.** Found in a route audit of `b1` (b+1 ~ spear: 21 hits against
the Very Hard AI, 1 spear). b+1's cancel window ends 4 frames after contact
(lab, delay 3: `b+1 wN ~b,f,1` threw the spear with its button landing up to
+4, never at +5; the string's 2 came out at +3, not at +5). The held confirm
needed two frames of hit reaction to believe a hit (`opponent_in_hitstun`,
because a blocked attack shows one `0x4600` frame), so the button landed at
+5: 0 of 7 in the lab, 0 of 13 in training. b+1 had no `CANCEL_WINDOW`
entry to drop it.

**Fix.** **One-frame confirm:** the first `0x46` frame is enough when the
game's can-block flag is off on it (`Fighter.can_block` False). Flag lab,
16 starters, dummy blocking standing and crouching: the one `0x4600` frame
had the flag on in all 32 blocked cases; the first frame of a hit had it
off for 1, 2, 3, 4, b+1, b+3, f+4, f+3, 1,1, 2,1 and 1,2. The lows d+1, d+3
and d+4, and b+2 and f+2, keep it on there and still take two frames; a
failed read takes two. b+1 has window 4 in `CANCEL_WINDOW`. Every other
confirm gains a frame of margin.

**Checked.** True combos on the AUTO dummy: b1 37.39 (3 of 3), 2 46.31,
3 39.39, 4 41.39, b3 37.39, f3 39.39, 1,1 and 1,2 37.52, 2,1~spear 38.52,
b+1,2~aura 46.99, f+4~aura 50.31, 2,1,4~tele 47.43, 1,2,3~tele 25.05. On an
always-blocking dummy all 13 stopped after the blocked hit with nothing more
out.

### AI: wake-up guard left off in training

**Problem.** Found on 6 December comparing run settings: four training runs
over about 5 hours had the wake-up guard off, because their commands left
out `--wake-guard`, while the earlier training runs and the online runs had
it on. So training got hit on get-ups where online play did not (see
Getting up: hit first 29.8% without the guard, 5.4% with it).

**Fix.** `train.py --wake-guard` is on by default (`--no-wake-guard` turns
it off); meta.json records it as `reflexes.wake_guard`. Test:
`tools/test_online_fix.py`.

### AJ: meter written between decisions

**Problem.** Press audit: "EX came out plain" rose from 0.1% to 0.2% of
presses. On offline training copies MeterMatch (`mkx/meter_match.py`) sets
both fighters' meters from online meter histograms, and it writes them
between decisions. The next pick (its meter mask and its observation) was
made from the row read before the write. A write that took the bot under a
bar made it pick an EX it could not pay for: 68 EX spears came out plain
after a meter drop at the decision boundary, and 46 more stayed EX.

**Fix.** `MeterMatch.written` holds what went in (as float32); `train.py`
hands it to `Env.patch_meter`, which puts it in the last row before the next
pick (a gated copy does not move between decisions). Tests:
`tools/test_meter_match.py`, `tools/test_input_fixes.py`.

### AK: `after_spear` without a spear

**Problem.** Pick audit: `after_spear` was picked 125 times against the
Very Hard AI with no hit. The dead-pick mask (Y) let `after_spear` through
whenever the bot was not free, meant for its own spear still on its way,
but `free()` is false in a block, a crouch-block and a crouch too. Of 931
`after_spear` picks none came after a spear: mostly after `guard`,
`walk_f`, `crouch` or `block`, with the bot holding a block. Its `!20` step
presses nothing, so it let go of block and handed the pick back once the bot
stood. Picked while the opponent attacked, the bot was hit within 30 frames
29% of the time, 0.0104 of a bar per pick (`guard` in the same spot: 19%,
0.0036).

**Fix.** **Spear-out rule** (`PolicyBot.spear_out`): `after_spear` only
while the opponent is in hitstun, or while the bot's own move is the spear
(`SC_Spear`, `SC_SpearEX`, `SC_SpearEXMB`) and the opponent is not blocking
it. Replayed on that day's runs: 1,661 picks masked; 1,649 of them did
nothing and 12 dealt 0.56 of a bar in all (Flame Aura burn ticks and
reflexes inside long waits). The 54 that dealt 6.87 bars stay allowed.
Test: `tools/test_dead_pick_mask.py`.

### AL: Goro's stomp escape timed per move instead of per stomp

**Problem.** Training against the Very Hard AI Goro: 179 of 194 far Jump
Stomps hit the bot. The stomp's unblockable flag shows too late, so its
escape (the teleport) fires at a fixed frame of the stomp (`Env.EARLY_UB`:
plain 40, EX 31, less the net delay). That start time was kept per move
hash, so from a run's second stomp on, the escape fired the moment the stomp
was seen (8-9 frames in) and the stomp landed after the teleport. "Already
escaped" was kept per hash too, so a second stomp got no escape unless the
bot had looked while Goro was out of a move.

**Fix.** Both go by the occurrence (`Env._opp_seen_move`, kept every frame
in `_push`). Test: `tools/test_early_ub.py`.

**Checked.** After the fix, far stomps whose escape played: 47 of 47
dodged.

### AM: picks played while an escape was pending

**Problem.** Of the stomps from 200+ away after fix AL, 22 got no escape,
because the policy picked a move after the bot could see the stomp and
before the escape was due (EX Hell Fire at +27, d+4 at +29, a fireball
cancel's next press at +31); 16 of them hit.

**Fix.** **Hold** (`Env._ub_hold`): while a timed escape is pending, a pick
is not played. The bot stands until the escape plays, and a pick's macro
stops at its next step (`_play`). Moves begun before the stomp could be
seen still play out (8 such stomps, 6 hit). Counted as `ub_holds` and
`ub_aborts` in the heartbeat. Test: `tools/test_early_ub.py`.

### AN: the meter escape's spear came too late

**Problem.** The meter escape (with a bar: the EX teleport, then the spear
as the opponent comes down, then the spear route) dodged 5 of 5 stomps in
training, and its spear landed in none. Its link `r ~b,f,1` started the
spear's motion when the bot could act; with input delay 3 the spear came
out 6 frames after the bot was free, when the opponent had landed and could
block (lab with the delay: 9.8 true, 2 of 2; without it, the spear came 4
frames after free and landed).

**Fix.** Route token `r-N` (`Step.lead`): `r` lets go N frames sooner, so a
special's motion goes in during the recovery. The meter escape uses `r-2`:
with delay 3 the spear comes out 3 frames after free.

**Checked.** True combo of 24.0-24.3 in every lab run: delays 0 and 3, the
EX stomp from 250 and 400 away, the plain stomp. With the delay 1 under what
the env assumes: 24.0; 1 over: 22.1 (the spear landed and a later link
dropped). The EX teleport's free frame is known only 4 frames ahead, so with
delay 3, `r-2` to `r-10` all press on the same frame.

### AO: dash escape from the stomp

**Problem.** With no bar the stomp escape was the plain teleport, whose
punch does 5% and leaves the opponent free to block the moment Scorpion
recovers, so nothing links off it.

**Fix.** **Dash escape** (`Env.ub_escape_dash`, `actions.ESCAPE_ROUTES`
"stomp_dash"): with the bot on the ground, bar or not, a forward dash under
the opponent 10 frames before the teleport would start (EX 21, plain 30:
`Env.UB_DASH_EARLIER`), the spear as he lands (`w20`), then a spear route
that starts with f+4: f+4 ~ Flame Aura, 2,1,4 ~ teleport, 2,1,4 ~ takedown,
with the X-ray ending at three bars. In the air at that moment, or more
than `UB_DASH_LATE` (2) frames past it, the bot escapes with the teleport or
the meter escape at `EARLY_UB` as before. `train.py --no-dash-escape` turns
it off. Test: `tools/test_early_ub.py`.

**Checked.** Lab (input delay 3, Practice meter on normal): the dash dodged
in all 54 runs (the EX stomp from 165, 250 and 400 away, the plain stomp,
from standing and from walking either way). The spear landed before the
opponent could block (EX stomp: on its frame 73-76, Goro free at 79; plain:
84-87, free at 88). The route is a true 24.0 with 0 and 1 bars (EX and plain
stomp) and 36.2 with 3. The same route with 2,1,4 instead of f+4 after the
spear does 9.8: the 4 of 2,1,4 knocks the opponent about 450 away, and the
aura comes out and misses. Hell Fire does not cancel out of 2,1, f+4 or
2,1,4 at all (plain or EX).

## Dashes

Measured on Hellfire Scorpion on a gated copy, 2 of 2 each.

- A dash happens when a side is pressed with no button at most 13 frames
  after the *start* of the last press of the same side (`DASH_WINDOW`). 14
  frames gives no dash.
  - Forward and back work the same way.
  - A walk counts from its start: walk 6, gap 7, walk = a dash.
  - A 1-frame second tap is enough.
- From standing, the dash shows 2 frames after the press lands, where other
  inputs show on the frame they land. Out of down it shows 3 frames after;
  out of a walk, sooner. Another direction or a button on its third frame
  calls it off. Taps past the second make no second dash.
- The game reads stick **positions**: a press is the stick going to one side
  alone (no up or down) from anything else.
  - First tap: only out of neutral. A button held (block) is fine, and so is
    block with the tap. Out of down, a crouch, crouch-block, down-forward,
    walking either way, or the run stop's down tap, it is no tap. Walk
    forward 20, then b2 n2 b2 = no dash; one neutral frame first = the back
    dash.
  - Second tap: works out of neutral, down, down-forward or down-back. With
    down held it is none.
  - Between the taps, the other side pressed in any form (alone, d+b,
    b+block) calls the dash off; down or block alone does not.
- A press with a button is no tap (f+4, then walk forward: no dash). A
  special's motion after a walk is not affected.
- In diag7-diag9, the bot's own dashes showed 2 frames after the second tap
  landed in 238 of 247, and 3 frames after in 9 (7 of those 9 after a long
  pause between the taps).
- Fixes:
  - `in_flight()` covers a coming dash (`DASH_SHOWS` = 4: up to 4 frames
    after the second tap would land, so the late ones too; cause T).
  - A dash or run begun with any direction held gets one neutral frame
    first (`_fresh_dash`).
  - A walk that would be a second tap of a press from before its macro is
    held until the window is past (`_walk_guard`).
- Checked: every dash and run pick after a crouch, a guard, walking either
  way, or a run came out at delays 0 and 3 (macro lab, 40 of 40). Run then
  back dash used to give walk-back steps.

## Runs and stamina

- A run (`0x2014`) is ended only by down, attacks, throws or specials.
  Nothing pressed, walking, block or up do not end it.
  - Spear, takedown, teleport and b+3 work straight out of it.
  - A down tap, then b+3 = teleport, so attacks never get a down tap first.
  - Fix: picks that would run on (wait, walks, jumps, dashes) tap down until
    the run is over first (`_ends_run`, `stop_run`).
- Stamina is 0-100, two bars of 50. All values exact, 2 of 2 each:

  | Move | Needs | Costs | Below the floor |
  |---|---|---|---|
  | Run (f2 n2 f+bl) | 50 at its second tap | 25 at once, then ~1 a frame | 49: a step forward, then a standing block |
  | Back dash | 50 | the whole 50, as it shows | 49: two steps back |
  | Forward dash | nothing | nothing | works at 0 |

- Fix: `PolicyBot.stamina_mask` rules out `run`, `dash_b` and `R_123` (its
  run after the teleport) without 50. `Env` drops a run or back dash that
  still falls short at its start (`stamina_drops`).
- Checked in the game: `dash_b`, `dash_b`, then `dash_b` or `run` on empty
  stamina = dropped (no steps, no block); a forward dash still comes out.
- The FBC's cancel is a dash that costs 25 (`FBC_STAMINA` = 78; see
  [HELLFIRE.md](HELLFIRE.md), "Fireball run cancel as pressure").

## Sides

- The game turns the bot within a frame of the positions crossing (P2
  jumping over it, 2 reps x 12 timings). A press decided from the read that
  first shows the cross is already read the new way. So with no delay,
  `facing_right()` from positions is exact.
- The bot's own cross-up jump: turned by the first ground frame.
- With `net_delay`, a stick frame decided before a cross can land after it,
  mirrored. Counted as `facing_flips` and `facing_stale`.
- Measured (null result): in diag3 (15 game minutes against the Hard AI,
  delay 3) the sides changed 98 times and no stick frame landed the wrong way
  (`facing_stale` 0). So no delay-aware side prediction was added. The
  counters stay in the stats rows.
- diag10 (66 runs, about 133 game minutes, delay 3): 32 stick frames landed
  after the sides switched, in about 9 places: 16 frames after the opponent
  teleported, 7 after he jumped over, 5 with the bot in the air, 4 with both
  on the ground. Most were stick or block frames only, or came after the
  move had already started. Three moves came out wrong:
  - a spear came out as b+1: a Kung Lao clone teleported to the other side 3
    frames before the button landed;
  - an interrupt's teleport came out as f+3: Ermac teleported to the other
    side during its motion (the audit's one normal-instead);
  - a b+3 came out as f+3: the bot's own jump came down on a knocked-down
    Kotal clone, 0.5 units from him, and landed on his other side. Its 2 and
    f+2 then had no string to go on.
- diag7 had one more of the same kind: Kitana jumped over the bot as it
  pressed b+3, which came out as f+3, so its spear cancel had nothing to
  cancel.
- In all of them the press was right for the sides the bot could see when
  it was set. The switch came from the opponent's teleport or jump, or a
  landing within a unit of him. A guess at those would mirror presses that
  were right whenever it was wrong, so no prediction was added (near-null:
  3 of 9,721 diag10 presses).

## Checked and found fine (null results)

- The punish (after a blocked unsafe move) runs with the hit check off, so a
  hit does not stop it. In diag6 none of its presses was set after a hit:
  its 4 lost presses were set before the bot was hit out of the string.
- A press set just before the opponent teleports behind the bot lands with
  the sides switched (diag6 once: b+1 became 1; diag10 twice, see Sides).
- b+3,2 strings (diag7-diag10): every b+3 that hit (676), was blocked (318)
  or whiffed (701) got its 2. The 175 without one were all the bot hit,
  thrown or broken out of its b+3 first. Strings go on after a whiff, unlike
  cancels.
- EX specials that landed while the opponent attacked (diag7-diag10): 113
  came out, 7 had the bot hit on the landing frame, and 1 is unexplained
  (see Known gaps).
- First presses after a guarded get-up (diag10): 8 of 83 were not seen
  starting. 2 were throws that started on time (the throw's move,
  `0xfb5f2494`, has no name in the move table, so the check missed it). In
  the other 6 the opponent's next attack landed first (hit or blockstun)
  before the press did.
- Crouch, then a standing normal: standing at once.
- Normals right after walking either way come out plain on the first frame
  (b, then 1 = 1, not b+1). The throw button gives the same throw after
  walking either way.
- Jumps (straight, forward, back, a 1-frame up) out of a crouch, a block, a
  crouch-block, either walk or a dash all come out the right way.
  - Out of a crouch-block, lift-off comes 6 frames after the press instead
    of 3. The pre-jump state `0x2004` counts as busy, and the jump macros
    last until the bot is airborne.

## Letting go of block

- The game drops an attack or throw pressed on the frame block is let go.
  One frame later it comes out. Gated copy, standing dummy, out of a
  standing and a crouching block:
  - 1, 3 and b+3: nothing at 0 frames between; 16 of 16 at 1 or 2.
  - The throw and the forward throw: nothing at 0; 2 of 2 at 1, 2 or 3.
- The first release gap (`RELEASE_GAP`, two free frames, from 4 December)
  came from ungated training data, where a press could land a frame early.
  It covered attacks only. In diag3, both throw picks out of a crouch-block
  were pressed on the release frame and nothing came out.
- Fix: `Env.release_gap` is 1 on a lockstep copy (`RELEASE_GAP_LOCKSTEP`)
  and 2 without the gate (online, 1x speed). The throw button is held back
  the same way. A throw escape is never held. `train.py --release-gap` sets
  it. The training copies use 2, online's value, so the bot trains with the
  timing it plays with (with 1, its attacks out of block came a frame sooner
  than online).
- Checked in the game: block or crouch-block, then the throw, the forward
  throw, 1, 3, b+3 and d+1, at delays 0 and 3: 28 of 28 came out (macro lab,
  gated).

## X-ray

- The X-ray is stance + block pressed together (`xray`, three bars). The
  game needs block pressed with stance. Gated copy, full meter, 2 of 2 each:
  - from neutral: the X-ray;
  - crouch-block or standing block held 20 frames, then stance + block with
    block still held (with or without down): nothing;
  - block let go 1 or 2 frames first: the X-ray.
- diag6-diag10 had 10 X-ray presses. The 3 pressed right after a held block
  (diag7 twice, diag8 once) gave nothing (once 16 frames of `0x2013`, which
  is what stance + block gives with no X-ray: the lab's empty-meter trials
  show it too). Of the other 7, 5 came out and 2 were set on the row a hit
  first showed.
- Fix (cause W): `frame()` holds the X-ray press back until block has been
  let go for `release_gap` frames, as for attacks and the throw. Only the
  tap's first frame waits (the tap itself holds block).
- Checked in the game (macro lab, full meter, 2 reps): block, then the
  X-ray, and crouch-block, then the X-ray, at delays 3 and 0: 8 of 8 came out
  (4 of 4 from neutral). Test: `tools/test_release_gap.py`.
- EX specials are not affected: every EX macro and route cancel does its
  motion (d, b or b, f) with no block before the button, so block is pressed
  fresh with the button.

## Jumps

- Out of standing, a crouch or a walk, a jump shows on the frame its press
  lands (a back jump 1 frame later). Out of a block, a crouch-block or right
  after d+1 or d+3 it shows 1 to 3 frames later. Gated copy, frames after
  the press lands:

  | | straight | forward | back |
  |---|---|---|---|
  | standing | 0 | 0 | 1 |
  | crouch | - | 0 | 1 |
  | walk | - | 0 | 1 |
  | block | 1 | 1 | 2 |
  | crouch-block | 2 | 2 | 3 |
  | after d+1 / d+3 | - | 1 | 2 |

- `in_flight()` only covered the frames until a press lands. After that the
  bot still looked free for a few frames, so the next pick went out, and
  with delay 3 it landed in the air. Block or crouch-block, a back jump,
  then b+2 gave the jump kick (`attack2jumpbackward`) instead of the ground
  b+2: 4 of 4 before the fix.
- Fix: `in_flight()` also waits until the jump shows (`0x200E` / `0x2009`
  straight, `0x2004` / `0x2005` forward, `0x2006` / `0x2007` back, or off the
  ground), at most `JUMP_SHOWS` = 4 frames past the landing of the press
  (`jump_waits`).
- Checked in the game (macro lab, gated, 2 reps): a guard, a crouching guard
  or d+1, then a straight, forward or back jump, then b+2: the ground b+2
  every time at delays 0 and 3 (20 of 20).

## Flame Aura (Hellfire)

- The rule (gated copy, 2 of 2 each):
  - A Burner (d,b,4; EX d,b,4+block) cannot start while the last Flame Aura
    burns. A button landing 438 frames after the last Burner's start (the
    first frame its move shows) gives the plain b+4. An EX press gives
    nothing, and so does a Burner cancel. At 439 frames or more the Burner
    comes out. Plain and EX work the same both ways.
  - Being hit ends the aura (`0x46` for 23 frames), and so does being thrown
    (`0x4600`, then `0x4610` while held). A throw the bot breaks ends it too:
    the grab is a hit (2% damage, then `0x4610`). A blocked hit (one frame
    of `0x4600`, then blockstun `0x4A00`) does not end it.
  - Practice's reset (Back) ends it as well, and the fight frame does not go
    back on it. Training never resets; `lab_core.reset_positions` clears the
    env's aura.
  - No aura timer was found in the bot's PlayerInfo (0x1000 bytes) or its
    fighter object (0x6000 bytes). So the env counts the frames itself from
    the Burner's move hash: pFuncBurner `0x299A6C5B`, EX `0xC5AF6F14`. A
    script function named SC_Burner_TRAIT2 has another hash (`0xDACF9F85`).
    The game never showed that one: all 76 Burners in diag, diag3 and diag4
    showed `0x299A6C5B`.
- The problem: in diag4, an `R_aura_b12` pick 5.5 s after an aura gave
  nothing where its Burner cancel should be. Control in the game without the
  rule (delay 3): a second Burner gave b+4, an EX one gave nothing, and the
  Burner cancels after b+1,2 and f+4 gave nothing.
- Fix:
  - The env tracks the aura (`aura_left`).
  - `PolicyBot.aura_mask` rules out picks whose earliest Burner button
    would land inside it (`Env.aura_offsets`: `flame_aura` and
    `ex_flame_aura` 4 frames in, `2,1~fbc` 24, b+1,2~aura routes 26,
    2,1~aura routes 28, f+4~aura routes and `after_spear` 29, `R_spear` 36,
    `R_b3` 44).
  - Reflexes pass over such routes (`aura_blocked`, `aura_skips`).
  - The env drops a macro at a Burner motion that would still land inside
    the aura (`aura_drops`). The string before it still comes out.
- Checked in the game (macro lab, gated, delays 0 and 3, 2 reps):
  - `flame_aura`, then `flame_aura`; EX then plain; plain then EX: the
    second one was dropped and nothing was pressed. b+1,2~aura and f+4~aura
    after an aura: the string came out, its cancel was dropped, and nothing
    stray came out. 20 of 20.
  - The edge: `flame_aura`, a wait of 385 to 389 frames, `flame_aura`. Picks
    whose Burner button would land 1 to 3 frames early were dropped (the
    game would have given b+4). With 0 frames to spare the Burner came out
    exactly 439 frames after the last one, at both delays.

## Long moves of its own

- The actionable wait used to give up after 150 frames. Some of the bot's
  own moves last longer (diag runs, frames from the start of the move to
  free):
  - its landed throw, front or back: 181 (10 of start-up, then 171 in 0x12);
  - its X-ray: 592 to 640 (0x52, then 514 frames of 0x42);
  - a 2,1~spear that pulls: up to 173 in diag (138 with the actionable
    wait).
- The pick made when the wait gave up was pressed into the move and lost
  (diag5: an EX Hell Fire 24 frames before the throw ended). Control in the
  game, with the old cap at delay 3: after the throw, the forward throw and
  the X-ray, a 1 pressed 156 frames in never came out (3 of 3).
- Fix: `ACT_WAIT_MAX` is 900. A wait that still runs out is counted
  (`act_wait_caps`). Being hit has its own caps: a single stun wait stops
  after 600 frames, and the hit frames inside one actionable wait stop at
  `STUN_WAIT_MAX` (3,600; cause P). The longest hit or blockstun stretch in
  the diag runs was 273 frames.
- Checked in the game (macro lab, gated, 2 reps): throw, forward throw and
  X-ray, then 1, at delays 0 and 3: the 1 came out on the frame its press
  landed every time (12 of 12), 182 frames after a throw and 596 after the
  X-ray.

## Teleport

- The game AI keeps a record of each move's result and when the mover is
  free again (`sensory.recovery`, `mkx/sensory.py`). `Env._free_in()` uses
  it to let the next press go `link_lead` frames early. For the plain
  teleport the record assumes a fixed length from its start: 35 frames on a
  hit, 64 on block, 53 on a whiff. In the teleport lab (P2 standing,
  blocking and jumping, 2 reps each) that was exact.
- diag7-diag10, plain teleports that ended free:

  | Result | Teleports | At the record's length | The others |
  |---|---|---|---|
  | Hit | 1,297 | 1,290 at 35 | 3 against Reptile: contact 30-32 frames in, free 14-15 frames after it (45-46); 1 on an armored Jason (no hitstun): 65; 3 whiffs where his life fell 1.2% from something else: 53 |
  | Whiff | 127 | 125 at 53 | 2 against Reptile: 80 |
  | Blocked | 12 | 12 at 64 | none |

  Reptile's teleports ran about 10 frames late (active at 30, not 20).
- 7 teleports had the next press let go by the record and lost in the
  recovery (12 presses: `R_tele`'s 2,1 three times, picks after a whiff): 6
  against Reptile, 1 against the armored Jason, 4 of them in diag10.
- Fix (cause V): after a teleport hit, free counts from the contact the env
  saw (contact + `TELE_HIT_FREE`, 14). A teleport with no contact seen
  (whiff, block, armor) is waited out to `free()`. Blocked ones matched the
  record in all 12, but none against Reptile was seen, so they wait too. The
  wait costs 2 frames. The EX teleport matched its record (no press lost)
  and is left as it was.
- Checked in the game (gated copy, 2 reps each): teleport, then 3. After a
  hit the 3 started 2 frames after free, as before the fix; after a block and
  a whiff, 4 frames after free (2 later than the record's early release,
  which is right only when the record is). `R_tele` after a hit played
  through: 2,1, spear, f+4, takedown, 17.7%. Test:
  `tools/test_input_fixes.py`.
- The fix came after diag10, so no audit run includes it.

## Hit while waiting

- Example from a diag6 run, from frame 2207: the punish b+3,2,f+2 pressed its
  last button. The bot was hit at 2229 and blocked it out until it was
  knocked down at 2301. It lay down, got up (`0x6202`) and rose (`0x2003`).
  A meaty hit landed at 2353, and the next pick (b+3~spear) was made on that
  frame and pressed at 2354, in hitstun. It was lost.
- The old actionable wait blocked out one hit and left a second one, or one
  already there when it started, to the next pick.
- diag6 decisions by the bot's state on the row they were made:

  | State | Decisions |
  |---|---|
  | able to act | 2,930 (69.0%) |
  | its own attack (let go early, `link_lead`: the press lands as it ends) | 1,159 (27.3%) |
  | in the air (the same, for landing) | 51 (1.2%) |
  | hitstun or blockstun | 106 (2.5%) |

  71 presses of those 106 picks never came out. 16 of the 27 1,1 picks were
  among them.
- Fix: the actionable wait blocks out every hit (`_stun_wait`), at its start
  too. The hit frames have their own cap (`STUN_WAIT_MAX`, cause P), so a
  hit that never ends still stops it. `act_stun_waits` counts these.
- Tests: its own move, a hit, knocked down, rising, then a meaty hit: both
  hits are blocked out and the next pick comes when the bot is free. Control
  with the old code: the pick came on the meaty hit's first frame.
- Decisions made in hitstun or blockstun, by run:

  | Run | Decisions | In hitstun or blockstun | Knocked down or getting up |
  |---|---|---|---|
  | diag6 | 4,246 | 106 (2.5%) | - |
  | diag7 (N) | 5,211 | 9 (0.2%) | 4 |
  | diag8 (+ O, P) | 8,658 | 0 | 0 |
  | diag9 (+ R) | 10,209 | 0 | 0 |
  | diag10 (+ S, T, U) | 10,362 | 0 | 0 |

  diag7's 13 came from the two leaks O and P.

## Getting up

- diag3-diag7: of 754 rises after a knockdown, 501 ended in a hit, and 45
  more were hit 1-7 frames after the bot was free. The bot held nothing
  through them: the rise (`0x2003`) was not in `free()`.
- Wake-up lab (P2's throw puts the bot down; one trial per timing, the
  specials twice):
  - Knocked down (`0x460D`) 19 frames, getting up (`0x6202`) 9, then the
    rise, 38 frames if nothing is pressed.
  - Presses while knocked down or getting up are dropped: a 1 at 1 or 15
    frames into the knockdown, or 1 to 9 frames into the get-up, gave
    nothing.
  - On the rise everything comes out on the frame it lands: 1 at every
    timing from rise+1 to rise+36, block, jumps, walks, d+1, b+3, f+4, the
    throw. Specials take their motion's 4 frames, the same as when free
    (Hell Fire pressed at rise+1 starts at rise+5).
  - Block held through the get-up: one rise frame, then block. Down+block
    held: no rise at all; the get-up goes straight to a crouch-block.
- Fix (cause R): the rise is free. diag9 made 621 decisions on it (6.1%).
- A small timing detail, left as is: in about 14% of rises the bot's first
  rise rows read |z| >= 1, and the pick comes 2 frames later.
- **Wake-up guard** (`train.py --wake-guard`): diag9 had 612 rises after a
  knockdown, and 48 were hit on rise+1 to rise+3, before any pick could land
  (the pick is made on the first rise row; with the 3-frame delay its press
  lands on rise+4). In all 48 the opponent was already attacking within
  reach as the bot got up. With nobody attacking (354 rises) none was hit
  there. A press while down is dropped, but a guard held through the get-up
  takes effect. So while the bot is knocked down or getting up with an
  attack coming (`attack_coming()`, as the passive moves guard), the
  actionable wait holds the guard the stun wait would: down+block, or a
  standing block against an overhead (`wake_guards`, `wake_guard_frames`).
- Wake-up guard A/B in diag10 (copy 1 with it, copies 2 and 3 without, all
  22 opponents). Get-ups with the opponent attacking:

  | | Get-ups | Hit first | Blocked first | Life lost in the next 30 rows |
  |---|---|---|---|---|
  | guard | 112 | 6 (5.4%) | 47 (42.0%) | 1.03% per get-up |
  | no guard | 208 | 62 (29.8%) | 33 (15.9%) | 1.30% per get-up |

  With nobody attacking, the guard was held in 1 of 92 get-ups, so those
  are the same with and without it (hit first 0 of 92 / 2 of 177; life lost
  0.77% / 0.53%, from the fights after, not the guard). The guard is on by
  default (cause AI).

## EX meter

- One bar reads 0.333329 in memory, and EX came out at it (2 of 2). At
  0.333205 and 0.332667 the plain Hell Fire came out (diag6). The mask had
  allowed EX from 1/3 - 0.001 = 0.33233, so those two got through.
- Fix: a bar counts from 0.33332 (`PolicyBot.EX_BAR`). Two bars read
  0.666663.

## Cancels

- The late edge is `CANCEL_WINDOW` (see cause G, counted from contact). It
  was measured again at every frame (`tools/cancel_lab.py`, 3 trials at the
  last frame that works and at the one after it). Each window is one frame
  longer than in the first table, which had stepped 2 frames at a time: 2,1
  came out at +4 and +5 and not at +6, with the fireball and the Burner
  alike.
- 2,1,4 has no window (cause X). Its 4 can hit twice, 19 frames apart, and
  its cancel comes at the second hit: the lab's 1 frame was counted from
  that hit. The env counts from the first, and most 4s in fights register
  one hit. In the runs the teleport starts 19-20 frames after the first
  contact whether one or two hits registered (training runs before the
  audit: 1,734 one-hit and 596 two-hit 4s followed by it). A new window
  should be checked against the outcomes in recorded runs before it is
  used.
- On block (`cancel_lab.py --p2-block`), 2,1 into the fireball came out up
  to +6, one frame more than on hit (+7: nothing). Only 2,1 is
  block-confirmed (`2,1~fbc`), so only it has a block window; the rest use
  their hit window.
- The early edge: b+1,2~Burner came out with its button landing from 11
  frames before the 2's contact to 3 after, also against a jumping opponent.
- A special cancel needs the move it cancels to touch the opponent (hit or
  block). 1,2,3~d,b,3 at distance 300, where everything whiffs: no teleport
  at any wait from 0 to 16 frames (0 of 9), and nothing came out later
  either. At 60: 9 of 9, with the button from 8 frames before the 3's
  contact to 0 after. diag4's two teleport presses that gave nothing were 3s
  that whiffed. This is the game's rule, so nothing was changed (null
  result).
- diag6: 243 cancel presses landed inside a normal or a string, and 231 came
  out. 172 of those were set before the hit they cancel had connected: the
  game keeps the button until contact, and the routes rely on that (their
  confirm is the string's earlier hits). 11 gave nothing: the hit being
  cancelled whiffed after the ones before it connected, mostly on a juggled
  opponent. A confirm on the cancelled hit itself would set the button after
  contact, 4 frames late with the delay, past most windows. So nothing was
  changed (null result).
- One b+3~spear gave nothing: the b+3 connected 16 frames in, and the spear
  button, set on the confirm, landed 5 frames after contact, after its
  window.
- diag9, the cancels that never came out, checked one by one with `phase` (a
  move that connects goes from start-up straight to recovery; one that
  whiffs plays its active frames): most had their cancelled move whiff (the
  game's rule). The rest were late confirms (cause U, fixed) and combo
  breakers.

## Counters

Stats rows carry `input_fixes`, 34 values (`train._infix_counts`), each a
count for the phase:

1. actionable waits
2. actionable-wait frames
3. of which let go early (`link_lead`)
4. frames `r` / `ready` waited for a press still on its way
5. fresh-direction frames (`_fresh_motion` and `_fresh_dash`)
6. late cancels dropped (`confirm_late`)
7. EX picks without the bars
8. lockstep reads that waited for the copy's poll
9. poll timeouts
10. read delays (no gate)
11. walk holds
12. walk-hold frames
13. dash second taps
14. run stops (picks made while running that tapped down first)
15. run / back dash picks without the stamina
16. runs / back dashes dropped at their start (`stamina_drops`)
17. side changes seen (`facing_flips`)
18. stick frames whose side changed before they landed (`facing_stale`)
19. frames waited for a jump to show (`jump_waits`)
20. picks ruled out by the Flame Aura (`masked_aura`)
21. macros dropped at a Burner motion inside the aura (`aura_drops`)
22. reflex routes passed over for the aura (`aura_skips`)
23. actionable waits that ran out (`act_wait_caps`)
24. stun waits inside actionable waits (`act_stun_waits`)
25. run starts that had to wait (`start_waits`)
26. frames waited at run starts (`start_wait_frames`)
27. knockdown / get-up stretches guarded (`wake_guards`)
28. frames guarded there (`wake_guard_frames`)
29. route specials that never came out, the rest dropped (`cancel_fails`,
    cause AC)
30. frames pressed while the game had the bot's inputs swapped
    (`swapped_sets`, cause AE)
31. of those, frames RemapPad changed (`remapped`)
32. dash / run picks masked while Jason's Pursuit was on (`masked_pursuit`)
33. dashes / runs dropped at their start for it (`pursuit_drops`)
34. `{...}` route alternatives passed over for it (`pursuit_skips`)

and `combos`, 10 values: combos ended at 20%+, 30%+ and 40%+; combo bonuses
paid; jump-in air attacks pressed; jump-ins dropped with the air attack
never in range (`air_drops`); air-to-air presses; air-to-air jumps with no
press (`a2a_empty`); route X-rays; air-to-air presses held back as late
(`a2a_late`, cause AG).

## Known gaps

- **Online one-frame confirm.** The one-frame confirm (AH) trusts the
  can-block flag on the first hit frame. Online, rollback re-simulates
  frames, and the reads can show a hit that later becomes a block: in the
  72 online runs of 3-5 December the frame counter went back on 24,537
  rows, and the opponent flipped between `0x4600` and blockstun with his
  life going back up. Those runs did not record the flag. Hit stretches of
  2-4 rows that settled into a block (which fooled the old two-frame confirm
  too): 29 in about 7 hours. One-row hit frames that settled into a block:
  2,186, of which 91 (4.2%) had a rollback within 12 rows, below the 11.5%
  for any 12 rows. So most are the plain block's first frame (flag on;
  offline, 5,263 of 5,263), not fake hits. Runs recorded since 6 December
  carry the flag (raw columns 23 and 24), so one-row hit frames with the
  flag off that settle into a block can be counted in them.
- **Round intros (online only).** Inputs during a round's intro are ignored
  by the game until FIGHT. Practice training has no rounds.
- **Flame Aura across rounds (online only, not measured).** Whether a new
  round ends a Flame Aura is unknown. The env forgets the aura when the
  fight frame goes back more than 60 frames.
- **EX teleport out as a block.** One EX teleport came out as a block
  (diag8): its motion landed, and on the frame b+3+block landed the bot went
  into block (`0x0800`) while an Ermac clone was attacking. It is 1 of 121
  EX presses that landed into an attack (113 came out, 7 were hit on the
  landing frame). Not reproduced.
- **Wake-up specials (not measured).** Whether a special input during the
  get-up comes out as the bot rises. The lab tried normals only there, and
  the bot never presses during the get-up: the actionable wait holds every
  pick until the rise.
- **Machine-gun hits while standing or walking** (cause AA, 10% of the
  hits): not analysed.

# Sparring partners and exploiters

Training copies normally fight the game's CPU. This document describes the opponents that learn instead:

- **Partner:** a second network playing player 2 on a training copy, through the copy's second pad, in step with
  the bot.
- **Exploiter:** a partner that trains only to beat the bot as it is now.
- **Humanlike partner:** an exploiter of another character, started from people's recorded online play.

## Why

- The copies train mostly against the CPU: 51% of v2's data was the level-15 CPU and 1.9% was people
  ([BRAIN_V2.md](BRAIN_V2.md)).
- The CPU does not play like people:
  - After a blocked hit it never went on into another move after the bot's decision frame (0 of 11,826 blockstuns
    at level 19). People did in 6.8% online.
  - It does not counter-poke or space.
- The stand-in (`mkx/person.py`) replays people's recorded inputs but does not learn. The bot won 95-99% of rounds
  against the stand-ins and 45% against the people themselves.
- An exploiter learns from its own fights against the current bot. Whatever the bot does predictably, the
  exploiter learns to punish, so the bot has to stop doing it.

## Design

- **The partner is the bot's own program on player 2's side:** a second `train.py` process on the same copy
  (`--follow`). That gives it:
  - the same flags, so the full body: reflexes, exact punish, stun pick, guard, the macro language;
  - the same 78 Hellfire macros and the same view of the fight, from player 2's side (`Featurizer` with `me=1`).
- The first partner plays a mirror match (Hellfire Scorpion against Hellfire Scorpion), so it can start from the
  main net (h6m) and be trained by the same learner code.
- **Its pad** is the copy's second pad block (`mkx_pad_<slot>_p2`), under the same 3-frame delay (`DelayedPad`) as
  the bot's.
- **In step with the bot** (`mkx/tick.py`, shared memory `mkx_tick_<slot>`). The copy runs in lockstep: it waits
  at its pad poll until the bot acknowledges the frame, so the fight's memory holds still there. Each frame:
  1. The bot's `Env` (`env.p2 = TickHost`) publishes the frame, then waits up to 20 ms for the partner.
  2. The partner's `Env` (`follow=TickFollower`) reads the same frame, decides, sets its pad, and says done.
  3. Only then does the bot set its own input and acknowledge the frame.

  Both inputs are in place when the copy moves on. The partner never acknowledges frames, never jumps to Practice
  and never unpauses. If the partner is late or gone, the bot goes on without it and counts the late frames. The
  partner stops once the bot has published nothing for `--follow-timeout` seconds (default 10).
- **Its fights are a run of its own** (`<name>_x_s<slot>`, meta `follow`, player 2), in the bot's format. So:
  - the main learners can use it like any other run (`mkx.learner --follow-runs all|only|skip`);
  - the exploiter's learner trains on these runs alone (`--follow-runs only`);
  - the copy reloads the exploiter's newest net between fights, like any other net
    (`--weights weights/hellfire_x1/latest.npz`).
- **Training:**
  - the bot's side of those fights goes into the main learners with everything else;
  - the exploiter learns only to beat the bot as it is now (its own learner);
  - over hours it finds the bot's habits, and the bot then has to play around them.
- **Judging:**
  - the exploiter's share of rounds against the bot over time (rising means it found something);
  - then the main net at level 19 and online, by trend, as with every change.

## Running a partner

`tools/train_copies.py` treats `@partner` in an opponent spec as a partner: the opponent
`char_scorpion_a:Hellfire@partner` starts the partner with each block and stops it with the block. The partner
gets the main's arguments, then `--weights`, `--meter-match 0`, then `--partner-args`, then `--follow
--fight-stats`; the bot runs with `--partner on`. For the first exploiter, x1, on one copy:

```
python tools/train_copies.py --name x1 --copies PID:SLOT:cmd --speed 8 --draw 20 \
    --opponents char_scorpion_a:Hellfire@partner --block-minutes 6 \
    --partner-weights weights/hellfire_x1/latest.npz --partner-args="--eps 0.05" \
    -- $(cat ops/common_args.txt)
```

`python tools/q.py copies` shows each copy's PID and slot. `--partner-weights` defaults to h6m's file. The copy
needs its second pad (`tools/launch_copy.py --p2-pad`); copies that `train_copies.py` relaunches get it when any
opponent is a partner.

- `--eps 0.05` makes the exploiter pick a random move 5% of the time while exploring (4 of every 5 game minutes),
  so it can find what the bot does not punish.
- The exploiter's learner: `mkx.learner --follow-runs only` (the partner's runs and nothing else), started from
  h6m, with `--no-catchup`. The first lab's partner runs were left out (`--skip-runs`): their specials were the wrong
  moves (below).

Tests: `tools/test_tick.py` (two processes, no game: every frame handed over once and in order, the time a frame
takes, a partner that is gone is noticed) and `tools/test_follow.py` (`Env(follow=...)` and `train.py --follow`).

## Labs (12 December 2026)

### First lab: the partner made no special moves

A copy relaunched with the second pad, the partner on h6m like the bot:

- The hand-over works. The copy ran at 193-200 frames a second with both bots (one bot: about 217). The bot met the
  partner on 86,736 frames, was late on 41, and was never alone. Both players' records are complete (block
  requests, move hashes, can-block flags, recoveries), and the partner's presses move its fighter on the same frame
  as the bot's.
- But the bot won every round: 23-0 in Practice's virtual rounds over 24 game minutes, dealing 1.10 life bars a
  minute against 0.43.
- Cause: **the partner never made a special move.** Its specials came out 0% of the time in every macro; its EX
  Hell Fire came out 0 of 41 times, the bot's 31 of 31.

### Why: the second pad reads special motions differently

Both pads driven on the same copy, 3 tries each:

| Input | First pad (player 1) | Second pad (player 2) |
|---|---|---|
| d, b, b+2 | Hell Fire | the back normal (b+2) |
| d, db, b, b+2 / d, db, b+2 | Hell Fire | Hell Fire |
| d, b, b+3 | Teleport | the back normal |
| d, db, b, b+3 | Teleport | Teleport |
| b, f, f+1 / b, n, f, f+1 / b, n3, f2, f+1 | Spear | jab |
| b, d, f+1 / b, db, f, f+1 | Spear | jab |
| b, db, df, f+1 / b, db, d, f+1 / b, d, df, f+1 | jab or Spear | jab |
| b, db, d, df, f+1 (also after b held 12 frames, or f held 6 before the button) | jab | Spear |
| dash f2 n2 f2, dash b2 n2 b2, walk f6 | same distance | same distance |

So on the second pad a quarter circle needs its diagonal, and back-to-forward needs the full roll through down; on
the first pad that roll gives the jab.

This was known for other characters: measured on 4 December on player-2 Kitana and Kung Lao (`roll()` in
`tools/p2_clone.py`, which the stand-in's inputs have used since 11 December), and seen again in later labs. The
partner's first version did not apply it. New here: Scorpion's motions, and that the first pad gives the jab for
the roll.

### The fix

`second_pad_frames` in `mkx/actions.py`, `Env.second_pad`, and `train.py --second-pad-motions on` (the default
with `--follow`):

- Every change of direction gets the same roll as `roll()`: d then b gets d+b between them; b then f gets d+b, d,
  d+f. The frames come out of the two steps' own, so every macro keeps its timing: d 2, b 2, b+2 is played as d, d,
  db, b, b+2, and b 2, f 2, f+1 as b, db, d, df, f+1.
- One difference is left. The hit-confirmed spear cancels (`~b,?f,1` after 3, 4, b+1, b+3, f+3, 1,1 and 1,2) hold
  back until the hit, and the roll can only start then, so the partner's spear comes 3 frames after the bot's.
  b+3's spear combos only when the 1 comes at most a frame after the hit, so that one cancel drops for the partner.
- The bot's own pad is untouched.
- `tools/test_second_pad.py`: the plan for every macro, the anti-air aura's short motion, and the `Env`'s frames
  with and without it.

### Second lab: the fix on

The same copy and nets:

- 18.2 game minutes in 6 blocks: the bot won 9 rounds and the partner 6 (60% the bot's). Damage a minute: the bot
  0.92, the partner 0.72 life bars (first lab: 1.10 and 0.43).
- The partner's EX Hell Fire came out 21 of 21, and specials inside its combos show up as in the bot's.
- Hand-over: met on 65,680 frames, late on 18, never alone.
- One block stalled: both sides picked crouch on 98% of their picks (1,612 and 1,607 picks in 3 minutes) at a
  median distance of 169, and dealt 0.14 and 0.04 a minute. The same net on both sides can lock up; an exploiter
  that learns should break that.

### Side check: online specials (a null result)

With round intros and knockouts left out, the bot's specials online came out at about the copies' rates, as player
1 and as player 2: EX Hell Fire 16 of 16 and 28 of 29, EX teleport 6 of 6 and 23 of 26. The low rates seen at first
(EX spear 8%) were picks made during round transitions.

## Trained partners

| Partner | Character (variation) | Final weights | Updates | Decisions learned from |
|---|---|---|---|---|
| x1, the mirror exploiter | Scorpion (Hellfire) | `weights/hellfire_x1/final_1218.npz` | 2,735,036 | 2,000,000 |
| Bo' Rai Cho | Bo' Rai Cho (Dragon Breath) | `weights/borai_x1/final_1218.npz` | 7,027,144 | 1,908,809 |
| Reptile | Reptile (Nimble) | `weights/reptile_x1/final_1218.npz` | 545,144 | 154,719 |
| Tremor | Tremor (Crystalline) | `weights/tremor_x1/final_1218.npz` | 589,340 | 149,431 |

Against x1 the bot's stun pick lost: the exploiter learned to block right after its own blocked string
([BRAIN_V2.md](BRAIN_V2.md)).

## Humanlike partners (from 15 December 2026)

The Bo' Rai Cho, Reptile and Tremor partners are modelled on how people play those characters online.

### How they are made

- **The start net.** The Bo' Rai Cho partner started from x1's net with its move list remapped to Bo' Rai Cho's 80
  moves, keeping the hidden layers.
- **Demonstrations.** Online runs record the opponent's pad word every frame. People's play as that character is
  turned into demonstration runs in the bot's format, labelled in the character's own move list and identified only
  by keyed hashes. The partner's learner reads them with `mkx.learner --follow-runs only
  --follow-demos --demo-frac 0.2 --pretrain 30000`: 30,000 updates on the demonstrations alone first. How well
  each net predicted people's picks in held-out runs after pretraining:

  | Partner | Demonstrations | Top-1 | Top-3 | The most common pick alone |
  |---|---|---|---|---|
  | Bo' Rai Cho | about 8,000 decisions, 8 online runs | 72.6% | 85.2% | 47% |
  | Reptile (at 14,000 pretraining updates) | 26,179 decisions, 19 runs | 64.2% | 77.8% | 34% |
  | Tremor | 9,622 decisions, 4 fights | 80.3% | | about 66% (always block) |

  The Reptile and Tremor nets were also remapped from x1's.
- **Variation names with a space** take underscores in arguments (`Dragon_Breath`); `train.py` and the learner turn
  them back.

### Settings a humanlike partner needs

- **The main's attacking reflexes off.** A partner gets the main's arguments, so its `--partner-args` must turn
  those reflexes off with `--no-punish --no-whiff --no-antiair`. With them on, the Bo' Rai Cho partner pressed the
  bot's frame-perfect punishes (b+2,3,4 on every blocked unsafe move) inside its own wait and block decisions, the
  learner credited that damage to the waits, and the net turned 93% passive.
- **Probability picks** (`--soft-tau`; the Bo' Rai Cho partner ran `--soft-tau 0.05 --eps 0`). A net taught by
  people's demonstrations ranks wait or block first in nearly every state, because people's attacks are spread over
  many moves; always taking the top pick lost 516 rounds to 0.
- **Its meter left alone.** The main's meter match (`--meter-match 12 --meter-match-opp 3`, which sets both meters
  to levels drawn from online play, made for the CPU) must not write a learning partner's meter. At first it did:
  every 3 game seconds the partner's meter was redrawn from the online table, so each bar it spent came back, and
  the Bo' Rai Cho partner learned to spend at once (EX Tumble Kicks on 20% of its picks, about 16 EX moves a game
  minute). `train.py --partner on` now writes the bot's own meter only (run meta: `meter_match_opp` 0.0). A learner
  fed partner fights from before that fix should be restarted without them.
- **An approach rule where needed** (`train.py --approach on`): from `--approach-gap` (300) or more away, free on
  the ground and with no attack of the bot's coming, the partner may only move forward or use the long-range moves
  listed in `data/moves/approach.json`. The people playing Bo' Rai Cho online spent 3% of their fights at full
  screen; the first Bo' Rai Cho partner spent 31%. Its fights taught the bot far spears (blocked 85% of the time,
  punished 1%), so they were left out of the main learner (`mkx/r2d3.py --skip-tags`) and the partner went on with
  the approach rule. The Reptile and Tremor partners also run it, with their people's far moves online (for
  example Reptile's Elbow Dash, Acid Spit, Slow Forceball, Slide and Klaw Pounce) allowed.

### Audit a new partner's inputs first

Before scaling a new partner up, check what it pressed against what came out. Bo' Rai Cho's Sumo Stomp (d, d, 4)
came out as d4 on 28% of picks (the EX version: nothing on 34%): out of a crouch or crouch-block, its first d was
not a fresh press. `Env._motion_start` now counts the down double tap, so one neutral frame goes first; after
that, 99% (plain) and 94% (EX) came out.

### Partners on the cluster

`hamilton/headless/ham_exploit.sh` turns data copies on the cluster ([HEADLESS_HAMILTON.md](HEADLESS_HAMILTON.md))
into partner fights: the bot on player 1 as on the PC, the partner on the second hooked pad (`launch_copy.py
--p2-pad`).

- `take N` claims copy N from the data copies; the partner, opponent spec, run tag and partner arguments come from
  the environment (`XW`, `XOPP`, `XTAG`, `XPARTNER_ARGS`) and are kept with the copy.
- `runs N check` sends its runs to a check folder no learner reads; `runs N learners` sends them to the learners'
  folder once the inputs are checked.
- `watch N...` keeps the partner copies working; `give N` hands a copy back to the data copies.
- The second pad under Wine passed the check against the PC's (per move, holds, recorded rows).

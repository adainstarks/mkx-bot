# Architecture

How the bot is put together, as of 7 December 2026. It plays Hellfire Scorpion
in Mortal Kombat X (PC, Steam build 5780873). It reads the fight out of the
game's memory, picks one of 78 short input scripts with a trained network,
presses them on a controller the game cannot tell from a real one, and learns
from every fight it records. This page is the map. The details, with the
measurements behind each choice, are in the other docs (table at the end) and
in the module docstrings.

## The loop

```
MK10.exe ──ReadProcessMemory──> mkx/mem.py
                                   │
            mkx/state.py  StateReader: both fighters, every fight frame
            mkx/sensory.py SensoryReader: the game AI's own record of each move
                                   │
                                   v
            mkx/env.py  Env: waits on the fight frame, plays one macro frame by
                        frame, runs the reflexes (punish, anti-air, breakers, ...)
                 │                                   ^
     obs (244 numbers, mkx/features.py)              │ macro (1 of 78, mkx/actions.py)
                 v                                   │
            mkx/bots.py  PolicyBot: Q-values (mkx/policy.py, numpy) under masks
                                   │
                                   v
            pad: mkx/pad.py (ViGEm virtual Xbox pad)
                 mkx/hookpad.py (shared memory read by a hooked XInputGetState
                                 in a training copy, or in the player's own game for
                                 the takeover)
                                   │
                                   v
                                MK10.exe

mkx/runner.py Recorder ──> data/runs/<run>/ (every decision and every frame)
      tools/hamilton_sync.py ──upload──> mkx/learner.py on a Hamilton GPU
      weights/<name>/latest.npz <──checked every 15 s── (train.py reloads it)
```

One decision, start to end: `runner.run_bot` asks `PolicyBot.act(env)` for a
move. The bot builds the observation, gets the network's Q-values, rules out
what its masks forbid right now, and takes the best of the rest. `Env.run`
plays that macro frame by frame, in step with the game's own frame counter,
and returns the damage dealt and taken. Along the way the reflexes can take
over: block and break while hit, escape a throw, punish a blocked move,
anti-air a jump. The recorder keeps the decision and every frame's raw
numbers; the learner reads those files.

## 1. Reading the game

Reading is read-only: `mkx/mem.py` opens the game with `PROCESS_VM_READ`.
Only two things change a game. The takeover puts one input hook in it
(section 9), and training copies, and only copies, get the hooks and meter
writes of section 8.

- **`mkx/state.py`** follows a static pointer (`game_info`) to both fighter
  records once per fight frame: life, meter, stamina, position (`y` along
  the stage, `z` height), the action word, the attack phase (1 start-up,
  2 active, 3 recovery), the move hash, the block requirement of the hit
  coming, and whether the fighter can block right now (`can_block`). Kinds of
  action (high byte of the action word): 0x46 hit reaction, 0x4A/0x4B
  blockstun, 0x52/0x53 attack, 0x12 throw, 0x20 movement (walks, jumps,
  dashes, runs). Where each number lives and how it was found:
  [MEMORY_MAP.md](MEMORY_MAP.md).
- **The move hash** is the FNV-1 hash of the move's script function name
  (`tools/build_move_hashes.py`), so `mkx/movedata.by_hash(character, hash)`
  names any move either fighter is doing, with its frame data.
- **`mkx/sensory.py`** reads the game AI's own knowledge of each fighter: the
  last move it started and on which tick, which attack last reached it (tick
  and result: hit or blocked), and per-move frame data (`AttackProps`: first
  and last active tick, when the attacker can act again on a miss, hit or
  block, and the victim's hit and block stun, counted from the contact tick).
  This gives exact recovery and punish windows, including for specials the
  move table has no row for.
- **`mkx/side.py`** works out which fighter is ours online (both sides sit on
  network slots there) from the per-player input records (`mkx/inputs.py`).
- Tables built from recorded fights: `mkx/jumps.py` (every character's forward
  jump path, for the anti-air), `mkx/projectiles.py` (when each projectile
  reaches the bot, for the dodge).

## 2. Move data

`data/moves/mkx_moves.json` holds every character's moves with hit level,
damage and frame data, read from the game's own `.mko` script files, plus
special inputs and combo routes from the web (`tools/parse_mko_moves.py`,
`tools/build_movedata.py`; see [MOVES.md](MOVES.md)). Next to it, all built by
tools from Practice measurements or recorded fights:

| File | What | Built by |
|---|---|---|
| `hashes/<name>.json` | move hash -> move, one file per character (the game's own names: `Alien`, `Aztec`, ...) | `tools/build_move_hashes.py` |
| `reach.json` | how far each of Scorpion's attacks reaches | `tools/measure_reach.py` |
| `block_slide.json` | how far a blocked move carries him after the bot is free | `tools/block_slide.py` |
| `proj_arrival.json` | when each projectile arrives, by gap | `tools/proj_arrival.py` |
| `jump_paths.json` | forward-jump paths per character | `tools/build_jump_paths.py` |
| `zoner_range.json` | per-opponent range limits for long strings | measured |

## 3. What the bot can pick: macros

The unit of choice is a **macro** (`mkx/actions.py`): a short script of steps,
each a number of frames with a direction written relative to the fighter
(f = toward him, b = away) and buttons. Directions become left or right only
when a step is sent, so one macro works from either side. Hellfire Scorpion
has 78:

- movement, blocks and waits (`walk_f`, `dash_b`, `block_low`, `guard`, `run`, ...)
- every normal, both throws, X-ray
- specials (spear, teleport, takedown, fireball, Hell Fire, Flame Aura), and
  the EX versions of all but the takedown
- strings and cancels (`2,1,4`, `b+3,2,f+2`, `2,1~aura`, `1,2,3~tele`, `fbc`, ...)
- **routes** (`R_aura_21`, `R_aura_b12`, `R_aura_f4_ex2`, ...): hit-confirmed
  combos of up to ~53%, written in a small grammar (`actions.route_steps`; the
  full list is in its docstring). Some of its tokens:
  - `?24` hit-confirm (else stop); `?+60` wait for a new hit
  - `r` wait until the bot can act (a link); `r-2` lets go 2 frames early
  - `~d,b,4` a special's motion; `jf` and `j2` a jump and an air button
  - `[a|b]` one of them at random
  - `{@c a|@g150 b|c}` the first one whose conditions hold (cornered, gap,
    meter, stamina, ...)

  Their timing gaps are tuned in the lab (`tools/combo_lab.py`). Routes and their true damage:
  [HELLFIRE.md](HELLFIRE.md).
- two set pieces, `after_spear` and `oki_hf`

`actions.py` also builds the option lists the reflexes use: punishers and
whiff punishers (strongest first, with start-up and reach), interrupters, the
anti-air, and each move's frames to its first hit and its first hit's reach.

## 4. The frame loop and the reflexes (`mkx/env.py`)

The game cannot be stepped, so `Env` is a real-time loop: `next_frame` blocks
until the fight frame moves on, and `run(macro)` plays the steps on exact
frames. Online it steps on the game tick (rollback rewinds the fight frame).
On training copies the copy waits for the bot's input every frame (lockstep,
through the hooked pad), so nothing lands late at 8x speed.

What happens between a press and the game seeing it is modelled, because it
decides whether combos and punishes come out: online input delay
(`net_delay`, about 3 frames; `--sim-delay` reproduces it offline), the
release gap after letting go of block, motion holds for specials, dashes
eating presses, and links let go a frame or two early. Each input problem that
was found, measured and fixed has a letter in [INPUTS.md](INPUTS.md).

Reflexes are hand-written and play inside or between the policy's macros:

| Reflex | What it does |
|---|---|
| stun wait | block while hit or in blockstun; a breaker (bars and stamina allowing) when cornered in a long combo or low on life |
| throw escape | presses 1 or 2, picked from the thrower's move hash (back or front throw) |
| punish | a blocked move with a table row (his variation's own row when the function has one per variation, capped by the frames left in it): the strongest punisher that fits the window, from the free frame |
| predictive punish | (opt-in, `--predict-punish`) the same, timed during blockstun from the game AI's record so the press lands on the free frame |
| punish by recovery | blocked moves without a table row, from the game AI's recovery record and the block-slide table |
| blocked projectile punish | Dragon's Fire Liu Kang's fireballs (`PROJ_MOVES`): his measured frames to can-block minus his frames in the move; the strongest whiff punisher that lands in time and reaches |
| whiff and free punish | his move touched nothing, or he is in a move that cannot hit (e.g. Pursuit, Fire Fists) |
| anti-air | d2 timed with his jump path (`aa_box`) |
| interrupts, press guard | his attack is coming: a faster hit if one beats it, else block |
| wake guard | block while down or getting up when an attack is coming (low, unless an overhead) |
| projectile dodge | teleport through a projectile thrown from range |
| unblockable escapes | Goro's stomp: timed dodge, dash under, or the meter escape into the spear route |
| combo counter | true combo damage by the game's can-block flag (a combo ends the first frame he could block) |

## 5. Choosing (`mkx/bots.py`, `mkx/policy.py`)

`PolicyBot` runs the network in plain numpy (`mkx/policy.py`, well under a
millisecond): an ensemble of two dueling Q-networks, averaged, gives one value
per macro. Before taking the best, masks rule out what must not be picked now:

| Mask | Rule |
|---|---|
| reach | a move only from within its reach (+40 offline, +0 online) |
| X-ray | only with three bars, within 150, his life at most 26%, not while he jumps or is down |
| stuff gate | (online) no attack, and no throw, whose first hit would come out after his already-started attack |
| fireball, Hell Fire | no raw fireball from within 150, the fireball-cancel rules, Hell Fire only while he is being hit |
| meter, stamina | EX moves need the bars; runs and back dashes need the stamina |
| Pursuit, Flame Aura, dead picks | moves that cannot work in the current state |
| zoner range, online caps | long strings from too far vs zoners; online, d1 / b3 / R_b3 / 1,2 / b+1,2,1 past their caps |
| adaptation | (online) a move that got the bot hit first in 2 of its last 3 uses this fight (within 60 s) is left out, in close neutral only |

Each mask counts the picks it changed, and those counts go into the run's
logs. `RuleBot` (hand-written) and `RandomBot` are baselines.

Near-tie mixup (`train.py --mixup-margin M`, 12-07, off unless set): in a
free moment (the bot free on the ground, the opponent not in hitstun) the bot
picks at random among the allowed moves whose Q is within M of the best one's,
so it is harder to read. It has its own random stream, so exploration is
unchanged; meta.json records `mixup_margin` and the stats rows count the free
picks, those with a near move and those changed. Meant as an arm of the online
A/B.

## 6. What the network sees (`mkx/features.py`)

244 numbers, all from the bot's side (me and him, forward = toward him), so
one network plays either player on either side:

- 13 scalars: both fighters' life, meter and stamina, the gap, both heights,
  how near the bot's back is to the wall, and three speeds
- 47 per fighter: action kind and sub-kind one-hots, attack phase, flags
  (airborne, settled, cinematic, grabbed), how long the current action has run
- the bot's last macro (78-way one-hot)
- the "extra" block (59): his move (hit height, start-up, active, recovery,
  advantage, damage, how far in), the bot's own move (how minus, frames until
  it can act), and who he is (character and variation)

The opponent's half can be read a set number of frames late
(`reaction_delay`). Runs keep the raw per-frame numbers next to the vectors.
The learner rebuilds the vectors with the current code (`mkx/dataset.py`), so
old recordings stay usable when the features change.

## 7. Recording and learning

**Recording** (`mkx/runner.py`). A run folder per stretch of play,
`data/runs/<stamp>_<name>_s<slot>/`:

- `chunk_NNNN.npz`: per decision (obs, action, reward, dealt, taken, frames,
  ko, frame) and per frame (25 raw columns: frame, both fighters' life, meter,
  stamina, y, z, action, flags, phase, the pad's direction and buttons, both
  move hashes and block requirements, both can-block flags)
- `meta.json`: characters, variation, the macro list, every flag the run used
- `curve.jsonl`: per-phase totals and the reflexes' logs (punishes, the
  predictive punish's `ahead_log`, mask counts, ...)

In a takeover, any decision a person played even one frame of is recorded as
the extra action `human_control`. The learner skips those and cuts multi-step
returns there. Whole runs of people's play are the learner's demonstrations:
`data/human_runs/`, with `"bot": "human"` in meta.json.

**Learning** (`mkx/learner.py`). Double DQN over macro decisions: dueling
heads, 5-step returns discounted per game frame (0.996), LayerNorm, and an
ensemble of 2 whose minimum is the target. Reward is damage dealt minus damage
taken. The replay keeps the newest 2,000,000 decisions; updates are capped at
4 per decision. Options in use or built:

- masked targets (`mkx/target_mask.py`): the target's best next move is
  one the bot could pick in that state
- recordings of people as demonstrations (margin loss)
- `--skip-clones`: no P2-clone fights
- `--online-frac`: give online games a fixed share of each batch; their slots
  are never overwritten. Used by the second learner (h6o, 12-07, 5%)
- `--online-since STAMP`: leave out online runs recorded before it. The runs
  before the 12-05 input fixes and the tick clock recorded presses the game
  dropped and rollback flicker as damage, so the online share starts at
  1205_0902
- `--opp-floor N --floor-since STAMP` (12-07; built, not yet in a running
  learner): while a matchup (opponent character and variation) holds N
  decisions or fewer, other matchups' decisions skip its slots. A matchup the
  copies stop playing then keeps its newest N decisions from STAMP on, instead
  of leaving the ring in about 3 days

It runs on a Hamilton GPU node (`hamilton/learner.sbatch`). Since 12-07 two
learners run side by side: h6m (the main one) and h6o (started 12-07 from
h6m's net, with h6m's settings plus the online share), each with its own code folder on Hamilton
and its own net on the copies (copies 1-2 play h6m, copy 3 plays h6o), so
each learns from its own net's play as well as the other's. A restart can be
queued behind a running learner: `learner.sbatch` with `CODE=<code folder>`
and `INIT_FROM=<its latest.npz>` under `sbatch --dependency=afterany:JOB`
starts from the net that learner published last, and `hamilton/exam_check.sh`
(run at set times) ends the running learner early when the exams flag a
matchup (12-07: h6m's restart with the matchup floor, `tools/test_learner_sbatch.py`).
`tools/hamilton_sync.py` uploads new runs and checks for new weights once a
minute, one process for every net (`--name hellfire_h6m,hellfire_v2r,hellfire_x1`,
log `data/copies/sync_all.out`, stop it with `data/copies/STOP_SYNC`). Since
12-14 it never kills an hsh client (that can crash the shared link) and never
lists all the runs on Hamilton: it keeps its own record of what is there.
New weights replace the old file in one step, so a half-written file
is never read. `train.py` loads a new `latest.npz` every 50 decisions. The
final net, `weights/hellfire_v2r/final_1218.npz`, is the memory net of
[BRAIN_V2.md](BRAIN_V2.md) (a GRU, 512 wide, 78 actions): 3,265,591 updates
on 11,978,492 decisions.

## 8. The training rig: game copies

Training runs on extra copies of the game on one PC, offline only, never
online. They are sped up and drive themselves:

- **`tools/launch_copy.py`** starts a copy and keeps Frida hooks inside it:
  - `XInputGetState` reads the bot's pad from shared memory (`mkx/hookpad.py`,
    block `mkx_pad_<slot>`), with the lockstep gate
  - a native clock hook for speed (`tools/clock_native.js`)
  - the window always looks focused, and the game's focus pause is turned off
  - drawing 1 frame in N (`tools/draw_throttle.py`; drawing nothing leaks
    memory)
- **`mkx/game_options.py`** keeps the player's own `options.ini` apart from the
  copies' low-resolution settings (every MK10.exe shares the file).
- **`tools/jump_to_practice.py`** puts a copy straight into a Practice fight
  with chosen fighters and variations through the game's own debug jump, no
  menus, and binds the bot's pad.
- **`tools/drone_settings.py`** sets the Practice dummy's options (block, tech
  roll, breaker, wake-up attack, delayed get-up). The CPU opponent's level
  (0 Very Easy to 4 Very Hard) is chosen in the jump
  (`train_copies.py --difficulty`).
- **`tools/train_copies.py`** runs everything:
  - one `train.py` per copy per block (6 game minutes), so code changes are
    picked up at the next block
  - opponent rotation (`--opponents char:variation`)
  - A/B arms on chosen copies (`--ab-slots`, `--ab-args`)
  - exams, the per-matchup check (`--exam-every HOURS --exam-slots`, 12-07):
    every HOURS after the copy's last exam (its frozen net in `data/net_snaps`,
    so a restarted controller keeps the rhythm), the copy's net, frozen, plays
    every matchup of `data/exam/matchups.json` for a few game minutes with no
    exploration;
    `tools/analysis/exam_report.py` lines the exams up per matchup to show
    one being forgotten
  - a watchdog that replays, relaunches and rebinds dead copies; a relaunch
    that reaches no fight closes every game its launcher logged
    (`spawned: pid N`, `copy started: pid N`), and `launch_copy.py` closes
    its game itself when Frida's setup fails (12-07: 11 copies piled up on a
    full disk)
  - a sweep of Frida's leftover agent folders in `%TEMP%` at the start and
    every 10 minutes (`mkx/fridatmp.py`): every process that attaches Frida
    (each jump, pad bind, drawing control and launch) leaves a 43 MB
    `frida-<32 hex>` folder; on 12-07, 5,318 of them (225 GB) filled C:. A
    folder whose agent DLL is loaded, or newer than 10 minutes, is left alone
  - speed and draw commands through `data/copies/<pid>.cmd` (`mkx/cmdfile.py`)
- **`mkx/meter_match.py`** sets both meters to levels drawn from online play,
  so the CPU holds breaker meter as often as people do.
- **`tools/p2_clone.py`** has P2 play
  like a recorded online opponent (behaviour cloning). It has been out of
  training since 12-06.

Three copies run at about 1,300 fight frames a second together, about 22x real
time ([FASTER_AND_UNFAIR.md](FASTER_AND_UNFAIR.md)).

## 9. Online: the takeover

**`tools/takeover.py`** hooks one function, `XInputGetState`, in the game
the player plays. Their controller passes straight through until they hand over
(L3+R3 or F8); then the game reads the bot's pad instead. For every fight it
starts `train.py --takeover --online`, which finds the bot's side by itself
and records the fight. Online play adds:

- `--online-fix`:
  - the tick clock
  - input delay 3 in every reflex's timing
  - the stuff gate, with throws
  - reach slack 0
  - links let go early
- in-fight adaptation, on by default online (`--adapt`)
- online reach caps (`--no-online-caps` turns them off)
- a stats row per fight when it ends (`--fight-stats`,
  `tools/analysis/online_fights.py`)
- no play without a network: with `--online`, `train.py` exits (code 5)
  instead of playing random moves when its weights do not load

**Online A/B tests** (`--ab data/ab/<name>.json`, `mkx/ab.py`, 12-07). Each
fight is played by the next arm of a shuffled block (every arm once per block,
random order). The arm goes into the run's `meta.json` (`ab`, `arm`,
`ab_block`), not onto the screen, so whoever holds the controller does not know
which arm plays. All arms' networks must load before it starts, and their age
is shown. Then an arm playing a learner's `latest.npz` gets a copy taken at
that moment (`ab_<stamp>.npz`, same folder) and plays that copy all session.
A fight that never got going is played again by the same arm.
`tools/analysis/online_fights.py --ab NAME` judges it: per-arm results with
bootstrap intervals, a randomization test inside the blocks, the difference
by day and by opponent, and a verdict gate. By default the gate needs 40 runs
per arm with the bot on the pad a minute or more, over 3 days; an arm's runs
in one block count as one. `--aa N` checks the judging numbers on fights where
no difference can exist.

Private matches only, with everyone told it is a bot; recordings only with the
other player's OK.

## 9b. The thinking overlay (`mkx/overlay.py`)

`train.py --overlay PORT` shows what the bot is thinking on
http://127.0.0.1:PORT/, for an OBS Browser source (1920x1080) or any browser:
what it sees of the opponent (his move, named from the move hash through
movedata, with its height, startup, block advantage and phase), the network's
top five moves with their values, which of them the rules took away and why
(the first mask that did, in `PolicyBot.allowed`'s order), the pick and why it
won, the reflexes as they fire, and the pad. It only reads: `Overlay.attach`
wraps `bot.act`, the `on_frame` of `env.run`, the six reflexes and
`_wake_guard`, and hands every call through unchanged; `PolicyBot._act` keeps
the network's values in `_last_q` for it. The bot's thread fills a dict under a
lock; a server thread sends it as Server-Sent Events, at most 30 a second. A
busy port only skips it. Layouts: `?layout=studio` (the game 1280x720 at the top
left, panels right and below; `&game=1440` for a bigger game) and
`?layout=overlay` (one strip under the health bars, over a full-size game).

## 10. Labs, analysis, tests

- **Labs** measure things in Practice before they go into the bot:
  - `tools/lab_core.py` with `combo_lab.py` (the workbench): a route's true
    combo damage by the can-block flag, the dummy's blocks, the gaps
  - `cancel_lab.py`, `punish_lab.py`
- **Analysis** of the recorded runs: `tools/q.py` and `mkx/analysis/`
  ([ANALYSIS.md](ANALYSIS.md)), plus a few scripts in `tools/analysis/`
  ([README](../tools/analysis/README.md)).
- **Tests**: `tools/test_*.py`, 134 files. Most run on fake game states or
  copies of recorded runs, so no game is needed. The learner's tests (among
  them `test_masked_targets.py`, `test_online_since.py`, `test_opp_floor.py`)
  also need PyTorch; `test_ab.py`, `test_exam.py`, `test_mixup.py`,
  `test_learner_sbatch.py`, `test_online_since.py` and `test_opp_floor.py`
  take `--runs` (a folder of recorded runs). Each one
  runs on its own:
  ```
  python tools/test_predict_punish.py
  ```

How changes are made: build in a dev copy, test there, check the change
against outcomes in recorded fights (not just a count of what it would
change), then copy it into the live folder with a backup. Anything that drives
the fighter goes live between online sessions, never during one.

## 11. Folders

| Folder | What | In git |
|---|---|---|
| `mkx/` | the package: reading, env, actions, bots, features, learner | yes |
| `train.py` | the bot plays and records; the copies and the takeover run it | yes |
| `play.py` | a bot on the virtual pad | yes |
| `record.py` | records people's matches (read-only) | yes |
| `tools/` | copies, labs, builders, sync, takeover, tests | yes |
| `tools/analysis/` | scripts that read the runs | yes |
| `hamilton/` | the learner's job script and the exams' check for a queued restart; Ghidra job scripts and query lists (their output goes to `data/ghidra/`, not in git); `headless/`: MKX copies on Hamilton under Proton (docs/HEADLESS_HAMILTON.md) | yes |
| `data/moves/` | the move tables the bot reads | yes |
| `data/human_runs/`, `data/p2_models/`, `data/opponent_runs/` | people's play as runs, P2 clone models | no (other people's play stays private) |
| `data/online_meter.json`, `online_breaks.json`, `stale_moves.json` | small tables the code reads | yes |
| `weights/<name>/` | the final networks and the small models the code loads | yes |
| `data/runs/` | the bot's recordings | no (too big; synced to Hamilton) |
| `data/matches/` | raw recordings of people | no |
| `data/copies/`, `data/backups/` | copy logs and command files; pre-change backups | no |

## Docs

| File | What |
|---|---|
| [README.md](../README.md) | what the bot is and how to run it |
| [HISTORY.md](HISTORY.md) | how the project went, from the first memory reads to the final network |
| [MEMORY_MAP.md](MEMORY_MAP.md) | where every number lives in game memory and how it was found |
| [INPUTS.md](INPUTS.md) | every input problem found and fixed (causes A-AO) |
| [MOVES.md](MOVES.md) | the move data |
| [HELLFIRE.md](HELLFIRE.md) | the character: game plan, frame data, routes, which are true combos |
| [TIERS.md](TIERS.md) | tournament tiers by variation |
| [ANALYSIS.md](ANALYSIS.md) | how the fights are measured: definitions and pitfalls |
| [BRAIN_V2.md](BRAIN_V2.md) | the final network: a recurrent memory net trained on all the recorded play |
| [BOLT_ONS.md](BOLT_ONS.md) | the upgrades added to the final network, each with its evidence |
| [PARTNERS.md](PARTNERS.md) | the sparring partners: exploiters and people-like opponents |
| [FASTER_AND_UNFAIR.md](FASTER_AND_UNFAIR.md) | game copies and speed |
| [HEADLESS_HAMILTON.md](HEADLESS_HAMILTON.md) | game copies on the GPU cluster under Wine/Proton |

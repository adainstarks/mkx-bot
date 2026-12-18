# mkx-bot

A bot that plays Mortal Kombat X (PC, Steam) as Hellfire Scorpion. It reads
the fight straight out of the game's memory, decides what to do, and presses
buttons on a virtual Xbox controller. A small neural network learns from every
fight it plays. Goal: beat William or Gus.

**Goal reached (18 December 2026): the Hellfire bot beats both William and Gus.** The
project is finished from William's side. The bot that plays is `weights/hellfire_v2r/final_1218.npz`;
every final network is listed with its SHA-256 in `weights/FINAL_1218.sha256`.
How it got there: [docs/HISTORY.md](docs/HISTORY.md).

For fun. Online it plays only in private matches, with everyone told it is a
bot, never in ranked or public matches.

Gus's attempts (a Smoke rules bot, Tremor with PPO and a GRU, and Tremor on this repo's
learner code), and what went wrong with them, are written up in [gus/](gus/README.md).

## How it works

The full map, module by module (the loop, reflexes, masks, features, learner,
game copies, the online takeover): [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
The short version:

    game memory --> state (60/s) --> features --> policy --> macro --> virtual pad --> game
                         |                                     |
                         +------------ recorded to data/runs --+--> learner --> weights

- **Eyes** (`mkx/mem.py`, `mkx/state.py`): read-only `ReadProcessMemory`.
  Life, position, meter, stamina, what each fighter is doing (walking,
  blocking, attacking, hit, thrown, ...) and the attack phase (startup,
  active, recovery), every game frame. Where each number lives and how it was
  found: [docs/MEMORY_MAP.md](docs/MEMORY_MAP.md).
- **Hands** (`mkx/pad.py`): a virtual Xbox 360 controller through ViGEmBus.
  The game sees a normal controller.
- **Moves** (`mkx/actions.py`): the bot picks from a list of short input
  scripts ("macros"): walk, dash, jump, block, each normal, throws, and the
  character's specials. Add a character's specials to `SPECIALS`. Hellfire
  Scorpion also has pro tech: runs, fireball run cancels and hit-confirmed
  combo routes of up to 53% (`ROUTES`, written up in
  [docs/HELLFIRE.md](docs/HELLFIRE.md), timed in Practice with
  `tools/combo_lab.py`).
- **Loop** (`mkx/env.py`): waits on the game's own frame counter, so inputs
  land on exact frames.
- **Brains** (`mkx/bots.py`): `RandomBot`, a hand-written `RuleBot`, and
  `PolicyBot` (the trained network, run in plain numpy by `mkx/policy.py`).
- **Move data** (`mkx/movedata.py`, `data/moves/mkx_moves.json`): every
  character's moves with hit level (high / mid / low / overhead), damage and
  frame data, read from the game's own script files, plus display names,
  special inputs and about 2,200 combo routes from the web. The bot's kombo
  strings come from here. Digest and sources: [docs/MOVES.md](docs/MOVES.md).
  Rebuild with `tools/parse_mko_moves.py`, `tools/build_movedata.py`,
  `tools/make_moves_doc.py`.
- **Learning** (`mkx/learner.py`, `mkx/r2d3.py`): Double DQN over macros,
  trained on the recordings; the final network adds a recurrent memory
  ([docs/BRAIN_V2.md](docs/BRAIN_V2.md)). Reward = damage dealt minus damage
  taken. It only needs the files in `data/runs`, so it can run next to the
  game or on a GPU cluster.

Training at scale ran on sped-up offline copies of the game
(`tools/train_copies.py`, [ops/](ops/README.md)) and on a GPU cluster
([hamilton/](hamilton/headless/README.md)). Online matches ran through
`tools/takeover.py`, which hands the player's own controller over to the bot
and back (L3+R3 or F8).

## Use

Windows, Python 3.11 with vgamepad, numpy, torch (CPU), mss, pywin32, psutil
and capstone, and the ViGEmBus driver for the virtual controller. Game: Steam
build 5780873 (other builds keep their numbers at other memory addresses).

Train. Load Practice (One Player > Training > Practice), pause, AI Options >
Enemy Type: AI, then with the game in front, in two terminals:

    python -m mkx.learner
    python train.py --minutes 30

Every few minutes it plays a stretch with exploration off and prints dealt and
taken life bars per minute: that is the learning curve, also saved in
`data/runs/<run>/curve.jsonl`.

Fight it or watch it:

    python play.py --player 2 --delay 12

`--delay 12` makes it see you 200 ms late, about human reaction time; 0 is
frame-perfect. In menus the bot's controller is driven from the keyboard
(numpad or F5-F11, see the top of `play.py`) so you can pick its character.

Record matches that people play (offline or online). Read-only: it presses
nothing and does not load the virtual controller:

    python record.py --name set1

It waits for fights and saves every frame of each one to `data/matches/`
(both fighters' full records, the controller-input area, real controllers,
and which keys are down while the game is the window in front). About
160 MB per hour of fighting. `tools/check_recording.py` summarises a session.

Turn a recorded session into training data (both players' play as decisions
in the bot's format):

    python tools\human_clean.py SESSION
    python tools\human_runs.py SESSION

(`labels.json` in the session folder says who played what.) Recordings of
people's play are not part of this repository.

Stop any of the scripts with Ctrl+C or by creating an empty file here:
`STOP` (train/play), `STOP_LEARNER`, `STOP_RECORD`.

## Folders

    mkx/         the package: game reading, actions, env, features, bots, learner;
                 mkx/analysis/ reads the recorded runs
    train.py     one bot run: play, explore, record, reload the learner's weights
    play.py      run a bot as player 1 or 2
    record.py    read-only recorder for matches people play
    tools/       game copies, labs, table builders, the cluster sync, the online takeover, tests
    ops/         scripts that start, hold and stop the copies and the online sessions
    hamilton/    cluster jobs: the learner, Ghidra, the game under Proton
    docs/        ARCHITECTURE.md (start here), HISTORY.md, MEMORY_MAP.md, ...
    gus/         Gus's side: write-ups of the Smoke rules bot, Tremor with PPO and a GRU,
                 and Tremor on this stack (what failed, why, where it stands)
    data/moves/  the move tables the bot reads
    weights/     the final networks
    data/runs/   the bot's recordings (not in git)

## Limits

- Scorpion only has his specials listed; other characters get the universal
  moves.
- Training runs in Practice on game copies. Real matches are played through
  the takeover in the player's own game (docs/ARCHITECTURE.md, section 9).
- Whichever device presses the button on the title screen becomes player 1.
  If the virtual pad does that, the keyboard stops working in menus and the
  game asks for the controller when it is unplugged, until the game is
  restarted. For bot-vs-person, the person presses Enter on the title screen
  first.

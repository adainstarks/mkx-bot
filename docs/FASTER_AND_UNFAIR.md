# Faster training and an "unfair" bot (survey, 3 December 2026)

This survey was written on 3 December 2026, early in the project. It measures how fast the bot could train on the
PC, and lists ways to train faster and to make the bot stronger than a person can be ("unfair"). Later outcomes
are noted in each section:

| Topic | Outcome |
|---|---|
| Lockstep between a copy and its bot | Needed after all (5 December): every copy waits for the bot each frame ([INPUTS.md](INPUTS.md)) |
| Copies on the university's GPU cluster | Built 14 December ([HEADLESS_HAMILTON.md](HEADLESS_HAMILTON.md)) |
| Straight into Practice with no menus | Built 3 December (`tools/jump_to_practice.py`) |
| Self-play through the copy's second pad | Built 12 December ([PARTNERS.md](PARTNERS.md)) |
| Punish, whiff-punish and anti-air reflexes | Built; on by default (`train.py --no-punish`, `--no-whiff`, `--no-antiair` turn them off) |
| The learner off the PC | The learners ran on cluster GPUs (`hamilton/learner.sbatch`, `tools/hamilton_sync.py`) |
| The opponent's habits as network inputs | Built and turned on ([BOLT_ONS.md](BOLT_ONS.md), part 4) |

Terms: a **copy** is an extra, offline instance of the game used for training. **Speed N** means the copy's clock
runs N times real time. **Drawing 1 in N** means the copy renders only every Nth frame.

## Measured on 3 December

All on the PC (Ryzen 5 3600, 6 cores / 12 threads, 16 GB, GTX 1660 Super), against Very Hard Hellfire Scorpion
in Practice.

| Setup | Fight frames/s | Against real time |
|---|---|---|
| 1 copy, 2x clock (JavaScript hook), 2 December | 120 | 2x |
| 1 copy, JavaScript clock at its best | ~360 | 6x |
| 1 copy, native clock, drawing every frame | ~540 | 9x |
| 3 copies, drawing 1 frame in 20, no bot | ~1,350 | 22x |
| **3 copies, drawing 1 in 20, a bot on each** | **382 + 451 + 470 = ~1,300** | **~22x** |

- With a bot on every copy the CPU sat at 74% (sampled every second).
- That is about 22 game hours of fighting per wall-clock hour, roughly 250,000 decisions. The 5-game-hour run of
  2 December (2.5 hours at 2x) would take about 15 minutes.
- **The bot keeps up.** Cost per call:

  | Call | Cost |
  |---|---|
  | Reading the whole state | 114 µs |
  | Features | 7 µs |
  | Network (2-net ensemble) | 229 µs |
  | Reach mask plus network | 266 µs |

  Its own work per frame is 0.05 ms at the median and 0.6 ms at the 95th percentile (decision frames), against
  2.2 ms a frame at 450 frames/s. At 10x it missed at most 0.2% of frames and set at most 0.5% of inputs a frame
  late.
- **Lockstep.** The survey concluded that a lockstep gate (the game waits for the bot every frame) was not worth
  its cost in speed. That was wrong, as the input audit of 5 December showed. Keeping up was not the problem:
  - the fight frame counter moves before the game has written the fighters, so a read taken right after it moved
    can mix two frames;
  - with no gate, the frame an input landed on was not the frame the bot meant.

  Now `tools/launch_copy.py` gates every copy: the copy writes the frame it is polling to the pad block and waits
  up to 25 ms for the bot's acknowledgement. `Env(lockstep=True)`, on by default in `train.py` (`--no-lockstep`
  turns it off), reads frame f only once the copy has polled at f, and its input lands on f+1. The gate costs about
  a fifth of the frame rate. Online and at 1x there is no gate, so each read waits `READ_DELAY` (4 ms, at most
  10 ms) instead. The full audit is in [INPUTS.md](INPUTS.md).
- **Training on copies works.** `train.py --pid P --slot S` drives one copy's own pad (no virtual controller, no
  window focus). `tools/train_copies.py` runs one trainer per copy and sets each copy's speed and drawing.
  - Smoke test: two copies at 8x, 2 game minutes each of exploring and evaluating, 3 to 22 missed frames per 7,200.
  - The network of the day (step 371,614) dealt 0.3 to 0.4 bars a minute and took 1.8 to 2.0 against Very Hard
    Hellfire.

## 1. Training time

Each copy is limited by its own game thread (about 450 to 550 frames/s), and the whole machine by its 6 cores. In
rough order of payoff for the effort:

1. **Turn on XMP/DOCP in the BIOS.** Windows reported the RAM at 2133 MT/s, while the sticks are rated 3000. Ryzen
   3000 CPUs run their internal fabric off the memory clock, so a CPU-bound game usually gains 5 to 15%.
2. **A fourth copy.** It fits in memory: with three copies running, 5.1 GB of RAM and 12.5 GB of commit were free,
   and a copy needs about 4 GB committed and 1.1 to 1.6 GB resident. With the CPU at 74%, the expected gain was
   +15 to 25%, not +33%. Measured on 14 December, a fourth copy slowed every copy: the total fell from 31.7 to 22.2
   decisions a second.
3. **The learner off the PC.** It only needs files: recordings go up and `weights/latest.npz` comes back. On a
   cluster GPU it also stops competing with the copies for the 6 cores, and can afford bigger networks and
   ensembles.
4. **`-nosound`.** The executable contains the words NoSound/nosound, which may be the engine's switch to turn
   audio off. Audio mixing costs CPU in every copy. Untested.
5. **Replace Frida with a small DLL the game loads itself** (for example a stand-in `xinput1_3.dll`), carrying the
   clock, the pad, the drawing throttle and the event rename. Not built: Frida costs the main game thread about
   0.5% of a frame at full speed (measured 3 December), so the DLL is no speed lever, and Frida works inside Wine
   (Frida 17.7.3 in Wine 11, measured 14 December), so it is not needed for Linux copies either.
6. **Sample efficiency.** In the long run the bigger lever is learning more from each frame. Higher update-to-data
   ratios, ensembles and resets need compute, which the cluster has. So does self-play (section 8).

## 2. Distributed game copies

- **On the PC.** `tools/launch_copy.py` starts each copy with:
  - its own pad in shared memory;
  - outside connections blocked;
  - its own copy of the loader's wake-up event (the fix that made extra copies load a fight in 7 s instead of
    hanging);
  - the native clock and the 1-in-N drawing throttle.

  Each copy can have a different opponent, which helps the bot generalize: for example Very Hard Grandmaster
  Sub-Zero (William's character) on one and Very Hard Hellfire Scorpion (Gus's) on another.
- **Other Windows PCs** could each run copies plus `train.py` and send recordings to the one learner. Each machine
  needs its own copy of the game.
- **The cluster:** section 6.

## 3. Headless

What the game's own code says (found with the shipped PDB, which names every function):

- **The 60 fps cap is one function.** `HVS_FrameStall` (0x140026500) sleeps and spins until the next frame is due.
- **The word `BENCHMARK` on the command line removes the cap.** It sets `GIsBenchmarking`: frame-locked and
  uncapped, about 450 frames/s. Clearing that flag later leaves the copy far ahead of its schedule, and it freezes.
- **Skipping drawing leaks memory.** Skipping it completely leaks 13 to 36 MB/s, because the engine frees each
  frame's data only on frames it draws. Drawing 1 frame in 10 or 20 keeps nearly all the gain and leaks nothing
  (`tools/draw_throttle.py`).
- **No null renderer.** This build has none (no nullrhi, no NullDrv), and runs on D3D11 only.

So on Windows "headless" means a window drawing 1 frame in 20, minimized or covered. Running with no GPU at all
would need a fake D3D11 device: a big job for a small gain, now that drawing costs little. On Linux, gamescope's
headless mode later gave the game a screen that exists only on the GPU ([HEADLESS_HAMILTON.md](HEADLESS_HAMILTON.md)).

## 4. Ghidra

Mostly not needed. The game ships its full PDB (352 MB), so every function and global has its real name. A
PDB-aware disassembler that labels calls and globals, and a cross-reference finder, covered most needs.

Ghidra earns its keep for reading big functions as C, such as the fight loader and the debug jump in section 7. A
full analysis of the 56 MB executable with that PDB is a long CPU job: fine overnight on the PC, or as a cluster
batch job (`hamilton/ghidra_analyze.sbatch`). The cluster route puts the game's executable on university storage.

## 5. Spare RAM (2 x 8 GB)

- **Worth putting in**, but not the limit. Three copies leave 5 GB free, and a fourth fits already. With 32 GB,
  five or six copies fit by memory, but the 6 cores run out first, at about four copies.
- What the extra RAM buys:
  - room for a fourth or fifth copy;
  - the learner's replay data, if it stays on the PC;
  - using the PC while training runs.
- Match the new sticks to the installed pair. With four sticks, turn XMP on; if it is unstable at 3000, use 2933 or
  2800.

## 6. The cluster: Vulkan, Proton/Wine, Steam

**Outcome.** Built on 14 December 2026 ([HEADLESS_HAMILTON.md](HEADLESS_HAMILTON.md)). The three obstacles below
were resolved like this:

1. **Steam:** a second Steam account that owns the game runs on the cluster, and the main account owns the game
   too, so cluster copies add to the PC's instead of replacing them. No DRM bypass is involved.
2. **The hooks:** Frida works inside Wine (measured).
3. **Permission:** running the game on the cluster was approved on 14 December 2026.

The cluster's GPU nodes have 10 cores / 20 threads and 62 GB each.

**The survey's reasoning (3 December).**

- **Possible in principle:**
  - Proton is Wine plus DXVK, which turns D3D11 into Vulkan, and the RTX 5000 Ada nodes do Vulkan without a
    monitor.
  - A virtual display (gamescope's headless mode or a virtual X server) gives the game a window.
  - An apptainer container avoids needing root.
  - Each node has about 60 GB of RAM, so about 10 copies by memory. If the CPU count is similar, one node could
    match or beat the PC several times over.
- **The obstacles, in order:**
  1. **Steam.** The game needs the Steam client running and signed in, and only the account owner can sign in
     there. Steam lets one account play on only one computer at a time, so cluster copies would replace the PC's
     copies rather than add to them, unless there is a second license. No DRM bypasses or Steam emulators.
  2. **The hooks.** They run on Frida, which was not expected to work inside Wine; the native DLL (section 1, item
     5) would have come first.
  3. **Permission.** Running a commercial game on a university research cluster for a personal project needs
     approval under the university's acceptable-use policy.
- **Verdict then:** the biggest possible speed-up, but also the most work and the most permission. Better first
  jobs for the cluster: the learner, plus sweeps of learner settings on the same recordings; the Ghidra batch; a
  learned model of the game. A software Vulkan driver (lavapipe) on the CPU-only nodes was conceivable because the
  copies barely draw, but unproven.

## 7. Straight into Practice, no menus

What the game contains:

- **Intro.** The studio logos are one movie, `Movies/MKX_StudioLogos.bk2`. The copies are started with the game
  argument `-nostartupmovies`.
- **The developers' own shortcut is still in the game.**
  - `JumpToDebugStart` (0x14048EF10) reads a session record that NRS's internal tool (the "ArtTool") would send. The
    record hangs off `GFGGameInfo` + 0x100, then + 8.
  - It sets the game mode (`FG_GAME_INFO::SetGameMode`), loads the slot files, and runs a script function by name:
    `PracticeModeFromDebugJump`, `VersusModeFromDebugJump`, `MainMenuFromDebugJump`, `TrainingModeFromDebugJump`,
    `AIComboFinderModeFromDebugJump`, and about 15 more.
  - Those scripts ship in `MK10\MKScript` (`Practice.mko` and others). Retail copies never get that record, so the
    shortcut never fires.
- **The loader.** `SetupFight` (0x14049D120) reads the fighters and stage from `GFGGameInfo`, loads them and
  creates both fighters.
- **The survey's plan:** fill in the record (mode Practice, both characters, variations, stage), then call the
  jump at the title screen. Known of the record's layout: +0 is the jump mode, +0x50 a value up to 4, +0x70 a
  script-function hash.
- **Side find.** The scripts folder also holds NRS's internal AI tools: AI_Training, AIComboFinder,
  AIAttackPropFinder and AIBrutalityTester. The same jump reaches some of them.

**Built the same day, another way** (`tools/jump_to_practice.py`):

- It calls `GamelogicJump` (0x140C1E660) with `Practice.mko` and the hash of `PracticeModeFromDebugJump` from
  `FEngineLoop::Tick` (0x140029D40: the main thread, once a frame). `GamelogicJump` only records the target; the
  engine jumps at its next safe point.
- Before the jump it sets each side's character, variation and palette with the game's own setters
  (`FG_GAME_INFO::SetSelectedPlayer`, `SetSelectedPlayerTrait`, `PLAYER_INFO::UseAltPalette`). A fresh copy has no
  stage selected, so it selects `bgnd_TrainingRoom` first.
- After the jump the practice script resets the dummy's settings more than once while the fight starts, so the
  tool re-applies the enemy type (AI) and difficulty until the opponent has been moving for a second and at least
  4 s have passed.
- `tools/launch_copy.py ... --game-args=-nostartupmovies --practice char_scorpion_a:Hellfire,char_scorpion_a:Hellfire`
  jumps as soon as the title screen is up: a fresh copy was fighting 14 s after its process started, instead of 2.5
  minutes of intro plus menus. A line `practice FIGHTERS` in the copy's command file (`data/copies/<pid>.cmd`)
  jumps again later, which is what changing opponents with no menus needs.

## 8. Making it unfair

**Unfair things the bot already did on 3 December:**

- sees the opponent's move on its first frame (reaction delay 0);
- blocks attacks within range on reflex;
- blocks overhead normals and jump-ins standing;
- escapes throws with the right button (22 of 22 in the 2 December tests);
- breaks combos by a fixed rule;
- hit-confirms 17 combo and cancel moves.

**Ideas, roughly by impact:**

1. **Block every mixup on its first frame.** Then only a string's starter was known, so an overhead or low later in
   a string was missed. The move tables have each hit's level, so the bot can block 50/50s that people can only
   guess.
2. **Punish everything punishable.** On every blocked move the frame data says how far minus the opponent is. Take
   the most damaging punish that is fast enough, as a reflex the network can override, instead of waiting for the
   network to find it by trial. Built as the punish reflex; `--punish-exact on` takes the opponent's free frame from
   the game's own attack table and the recordings.
3. **Whiff-punish** with recovery frames, the same way. Built (`--whiff-exact on` uses the same table).
4. **Anti-air every jump.** A jump shows on its first frame. Built as the anti-air reflex.
5. **Decide more often in neutral.** Movement and guard macros ran to their end. Re-deciding every few frames
   removes the dead time a person can exploit.
6. **Learn the person during the match.** Count each opponent's habits (what they do on wake-up, after a blocked
   string, how often they jump) and feed the counts to the network. Built later as the habit inputs
   ([BOLT_ONS.md](BOLT_ONS.md), part 4).
7. **Train against more than one opponent.** The Very Hard AI has fixed weaknesses; beating people takes varied
   opponents: other characters' Very Hard AI, and the bot itself. Self-play needs a second pad per copy for player
   2, and fast opponent changes need section 7. Built later: the whole roster on the copies, and the partners
   ([PARTNERS.md](PARTNERS.md)).
8. **Save states through the netcode.** The game's rollback netcode can snapshot and restore the whole fight
   (`RollbackSerializer::SaveObjects` / `RestoreObjects` in the PDB). If that works offline, the bot can drill one
   exact situation thousands of times, and even look ahead: try each option, rewind, keep the best, the
   fighting-game version of a chess engine. As a training tool it is very strong; in live play, time per frame
   limits how far it can look. Tested on 3 December: the game's state tracker can be turned on in an offline
   fight. Saving costs about 216 µs a frame (about 10% at full speed). Rolling back 5 frames put the fight back
   exactly, and with a 300-frame ring a restore 119 frames (2 s) back worked across a round change. Two crashes were
   found: a Practice jump with tracking on, and turning tracking on again after a jump.

`--delay N` (frames of delay on what the bot sees of the opponent) gives a fair version of the bot: `--delay 12`
is about 200 ms, close to human reaction time; 0 is the unfair one.

## 9. What people can add

- **Play the bot to find what it does wrong.** Every repeatable exploit becomes a reflex, a training scenario or a
  feature.
- **Write down what a top player knows**, the way the combo-breaker rule was written. Rules like these work well:
  - Hellfire Scorpion's punish list (which move punishes what, from how minus);
  - bread-and-butter combos with and without meter;
  - the best anti-air;
  - wake-up options;
  - safe pressure;
  - what beats Grandmaster Sub-Zero, and what Sub-Zero does that a bot should never fall for.
- **Record matches between people** with both players' inputs logged. They give demonstrations for the bot and the
  data to model each player.
- **Leave the PC alone while it trains.** Whatever runs competes with the copies for the 6 cores.

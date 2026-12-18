# MKX copies on the cluster (headless, under Proton)

Hamilton is the university's GPU cluster. From 14 December 2026, training copies of MKX also ran there, headless:

- Steam's Linux client runs in a bubblewrap container on one node, signed in to a second Steam account that owns
  the game.
- Each copy runs under Proton inside its own headless gamescope, drawing on the node's RTX 5000 Ada.
- The PC's launcher (`tools/launch_copy.py`) and the bot (`train.py`) run unchanged inside the game's Wine prefix,
  in Windows Python, with every copy hook.
- With the game's per-frame "am I online?" check cached, a copy runs at speed 8 (480 fight frames a second) on
  about 2 cores; with its bot, about 2.35.
- Seven copies on one node gave about 30 decisions a second, next to the PC's 25 from three copies: about double
  the data. Before any cluster run reached the learners, its inputs were checked against the PC's.

The scripts are in `hamilton/headless/`; [its README](../hamilton/headless/README.md) lists each file. On the
cluster they live in `/projects/<user>/mkx/headless`, where `<user>` is the cluster account.

## Terms

- **Wine:** runs Windows programs on Linux by implementing the Windows API. A *prefix* is one Wine installation (a
  Windows drive and registry); its *wineserver* process coordinates the programs inside it.
- **Proton:** Valve's Wine with DXVK and Steam's glue. Steam picks it for Windows games on Linux.
- **DXVK:** the part of Proton that turns the game's Direct3D 11 into Vulkan.
- **WineD3D:** Wine's own Direct3D.
- **gamescope:** Valve's small compositor (the Steam Deck's). Its headless mode gives the game a screen that exists
  only on the GPU.
- **Xvfb:** an X server that keeps its screen in ordinary memory, so the CPU copies every frame into it.
- **Steam Linux Runtime (pressure-vessel):** the container Steam starts Proton games in.
- **bwrap (bubblewrap):** the small sandbox tool Steam runs its parts in. It needs no root.
- **apptainer:** the cluster's container tool. `.sif` files are its images.
- **Slurm:** the cluster's job scheduler (`sbatch`, `srun`).
- **Frida:** the instrumentation toolkit every copy hook runs on (clock, pad, draw throttle, focus).
- **SELinux:** the nodes' access-control layer; among other things it decides which files may be mapped as
  executable code.

## Hardware

| Item | Value |
|---|---|
| GPU nodes c3 to c8 | listed with an i9-9820X (10 cores / 20 threads), 62 GB and one RTX 5000 Ada each |
| Node c4, where the game is installed | i9-10900X (10 cores / 20 threads, about 4.1 GHz with every core busy) |
| NVIDIA driver | 580.142 |
| c4's local disk (`/scratch`) | a 500 GB consumer QLC NVMe (Crucial P1): expect slow sustained writes. 5 GB of the game's download was still unwritten 4 minutes after it ended, and anything that forces writeback waits behind it |
| Network | 1 GbE (the game downloaded at 860-940 Mbps) |
| Single-thread speed | a Python loop takes 1.56 s on c8, 1.86 s on the login node and 2.46 s on the PC with four copies running |

## Building blocks (measured on node c3)

| Piece | Result |
|---|---|
| Containers without root | `apptainer build --fakeroot` works (user namespaces are on) |
| `mkx-wine.sif` (Ubuntu 24.04, 0.9 GB; `mkx-wine.def`, `build.sbatch`) | Wine 9.0, Xvfb, Vulkan, MinGW. Ubuntu 24.04 has no gamescope package |
| `mkx-gs.sif` (Arch, 1.3 GB; `mkx-gs.def`, `build_gs.sbatch`) | gamescope 3.17.1, Wine 11.23, Mesa 26.3, Xwayland 24.1 |
| `mkx-steam.sif` (1.5 GB; `mkx-steam.def`, `build_steam.sbatch`) | the gamescope image plus Steam's Linux bootstrap (1.0.0.87) and 32-bit Mesa |
| Will MKX run? | Yes, on Xvfb and in gamescope headless ("First launches" below). Valve rates Mortal Kombat X (app 307780) "Steam Deck Verified", and the Deck uses the same Proton + gamescope stack |
| A real X server on the GPU | fails without root: Xorg cannot open /dev/tty0 |
| Steam's Linux client | runs in a bwrap container on the unpacked image, not inside apptainer ("Steam on the cluster" below) |
| NVIDIA Vulkan in a container | works (`--nv` plus the node's `nvidia_icd.json`) |
| Frida 17.7.3 (the Windows build, the PC's version) in Wine 11 | works (below) |

**Frida in Wine:**

- It attaches in 1.4 s.
- `Interceptor.attach` on `ntdll!RtlQueryPerformanceCounter` ran a test program's clock at exactly 4x (20.00 s in
  5 real seconds).
- A CModule compiles.
- `Interceptor.replace` on `KERNEL32!GetTickCount64` ran that clock at exactly 2x (10.01 s in 5 s). The same
  replace on KERNELBASE's export had no effect (4.99 s): Wine's kernel32 has its own copy. `tools/clock_native.js`
  (the launcher's `--native-clock`, which the cluster copies use) hooks both modules; the launcher's built-in
  JavaScript clock hooks only KERNELBASE's tick functions.

**Drawing test.** A small D3D11 program: 1280x720, one full-screen triangle, a pixel shader with 64 iterations of
sin and cos.

| Display | Who draws | Frames/s | CPU a frame |
|---|---|---|---|
| Xvfb | Mesa llvmpipe (the CPU) | 33 | 226 ms (7.4 cores) |
| Xvfb | NVIDIA (WineD3D on Vulkan) | 66 | 15 ms in the program, 19 ms for the whole job (copying each frame into Xvfb) |
| gamescope headless | NVIDIA (WineD3D on Vulkan) | 10,360 | 0.1 ms in the program; 0.30 ms for the whole job, start-up included |
| gamescope headless | NVIDIA (DXVK 3.2.1) | 8,780 | 0.1 ms in the program; 0.35 ms for the whole job, start-up included |
| gamescope with nothing to show | | | 0.08 to 0.09 cores |

DXVK reports the card as AMD (vendor 0x1002), which shows that DXVK is drawing: it hides NVIDIA cards by default.
The first DXVK run failed without an error in its summary (see "Where native DLLs can load from" under Gotchas), so
check the `D3D11InternalCreateDevice` line in DXVK's log before trusting a number.

So under gamescope headless, drawing and showing cost the CPU almost nothing. A copy's CPU goes to the game's own
simulation and the bot.

## Steam on the cluster

### Why bwrap and not apptainer

Steam's Linux client requires its own sandbox (bwrap) for its interface process. Inside every apptainer mode
(`--userns`, `--pid`, `--fakeroot`, `--writable-tmpfs`) bwrap fails with "Can't bind mount / on /: Invalid
argument", and Steam then shows "Steam now requires user namespaces to be enabled". On the node itself bwrap works,
even bwrap inside bwrap.

So the job unpacks `mkx-steam.sif` into a folder on the node's local disk (`apptainer build --sandbox`, 3.0 GB in
16 s) and runs Steam in a bwrap container with that folder as its root. Steam itself shows on an Xvfb display
inside the container. A copy of the image's passwd file gets the cluster account appended, because cluster accounts
come from the campus directory.

### Steam's home

Steam's home is on the node's own disk, because file locks on /projects (NFSv3 without a lock service) hang
forever. A loop saves Steam's settings (not the program files or games) to `/projects/<user>/mkx/steamhome`, and
the next job copies them back.

Restore only `config/`, `userdata/` and `local.vdf`. A restored home that carries part of Steam's runtime stops
Steam with "Unpack runtime failed"; with only those files, Steam reinstalls itself and signs itself back in.
`ham_setup.sh` seeds only those files. The node folder that holds the Steam home and its sign-in files
(`/scratch/<user>/mkx`) and the scripts' folder on /projects are private to the account (chmod 700).

The first job, `steam_bw.sbatch` (with `steam_inside.sh`, saving every 2 minutes), only signed Steam in. The game
job, `mkx_ham.sbatch` (with `ham_inside.sh`, saving every 10 minutes), replaced it.

### Signing in

The sign-in window shows a QR code that changes about every 50 s. A screenshot taken straight from the node
(`srun --jobid <job> --overlap ... import`) and scanned right away worked. `steam_signin.sh` is a fallback that was
built but not needed: the account holder types the account name and password into a terminal, and xdotool types
them into Steam's window; the password never appears on a command line, in a file or in a log.

### Ownership and account settings

- **One account, one computer.** Steam lets one account play on one computer at a time, so all of the second
  account's copies share one node. Several copies on one computer work, as on the PC.
- **Both accounts own the game.** The second account bought MKX (the PC's `appmanifest_307780.acf` names it as
  `LastOwner`). The main account, used on the PC, had been borrowing it through Steam Families, so while the PC's
  copies ran, the second account's library said "In use by your Steam Family member": a shared copy plays on one
  account at a time, and the owner playing kicks the borrower. With a Mortal Kombat XL license on the main account
  as well, both accounts can play at the same time, and the cluster copies add to the PC's.
- **Steam Cloud is off for MKX** on the second account (Properties > General). Otherwise several copies would write
  the account's cloud save at once. Steam stores the setting as `"cloudenabled" "0"` under 307780 in
  `userdata/<id>/7/remote/sharedconfig.vdf`, Steam's own cloud file, so it follows the account to any PC. What was
  already in the cloud (8.32 MB) stays there untouched.
- **Selected Launch Option** is "Play Mortal Kombat X" (otherwise Steam asks: Play or Configure).
- **Friends.** While copies play, the account shows as playing MKX to its Steam friends; setting the account to
  Invisible hides that.

## The game job

`mkx_ham.sbatch`: partition research-gpu, pinned to c4 (where the install is), the whole node (20 cores, 59 GB,
1 GPU), 4 days.

1. `ham_setup.sh` (safe to rerun):
   - unpacks `mkx-steam.sif` into `/scratch/<user>/mkx/root` once;
   - relabels the folder for SELinux (`chcon -t textrel_shlib_t`; see Gotchas);
   - copies the node's NVIDIA files into the root (the driver's libraries from apptainer's own list, 67 files for
     580.142, plus the GBM, EGL and Vulkan files that `--nv` leaves out) and runs ldconfig there;
   - seeds Steam's sign-in files.
2. A bwrap container rooted there runs `ham_inside.sh`: an Xvfb display, Steam, a screenshot and process list
   every 15 s (`shots/`), the settings backup every 10 minutes, and the command queue.

Layout on c4's local disk, `/scratch/<user>/mkx`: `root/` (the unpacked image, 3.0 GB), `steamhome/` (Steam and the
game), `tmp/`, `logs/`. Later jobs must run on c4 to use the install.

**Command queue.** A script dropped into `/projects/<user>/mkx/headless/cmdq/` runs inside the container beside
Steam within 5 s; its output lands in `cmdq/done/`. Clicks (xdotool), screenshots and `steam://` links go in that
way, and so does everything that starts copies.

**Running it:**

- start: `sbatch /projects/<user>/mkx/headless/mkx_ham.sbatch` (`ham_setup.sh` keeps the root, Steam and the game,
  and refreshes the NVIDIA files);
- watch: `shots/screen.png` and `shots/ps.txt` every 15 s; Steam's output in `/scratch/<user>/mkx/logs/`;
  downloads in Steam's `logs/content_log.txt`;
- stop: exit Steam first (Steam > Exit; `steam -shutdown` through the queue should do the same, untested), then
  `touch shots/STOP`: the settings are saved and the job ends.

The job holds all of c4 (20 cores, 59 GB and the GPU) for 4 days, even while it only downloads; nobody else can
use c4 meanwhile.

## Installing the game

- `steam steam://install/307780` through the queue opens the Install dialog (Local Drive, 294 GB free). The game's
  EULA is accepted there.
- 39.4 GB to fetch (the appmanifest's `BytesToDownload`), at 860-940 Mbps according to Steam's content log: the
  node's whole 1 GbE link. Steam queued Proton Experimental, Steam Linux Runtime 4.0 and the Steamworks Common
  Redistributables with it.
- Installed: `StateFlags` 4, 46.4 GB on disk (the dialog's 77.35 GB is the space it asks for). The same build
  (5780873) and the same 21 depots as the PC, 17 of them DLC, compared from both appmanifests.
- **Validation** (`steam://validate/307780`). A request sent while the install script still ran sat at
  "UpdatingAppInfo" and was dropped. Sent again after all 3,855 files (46.4 GB) were pushed out of the node's page
  cache (`posix_fadvise`; 2 s once nothing was left to write), it read c4's disk: 76 s, "No Error", nothing
  re-downloaded. Node c5's /scratch silently corrupted files in October 2026; c4 showed no sign of it.
- **Proton starts inside the container.** Steam runs Windows programs through Steam Linux Runtime 4
  (pressure-vessel, which makes its own bwrap container inside the job's) and Proton Experimental. The first start
  was slow: Steam's GPU query tool (`d3ddriverquery64.exe`) timed out twice (Steam waits about a minute each time)
  before the game's Proton prefix (`compatdata/307780`) appeared.
- Steam counts the install script as a launch ("Last played: Today"). The PC's copies were not affected.

## First launches

Launch options (Properties > General on the second account):

```
PROTON_LOG=1 gamescope --backend headless -W 1280 -H 720 -w 1280 -h 720 -- env DISABLE_GAMESCOPE_WSI=1 %command% -nostartupmovies
```

Proton's log goes to `/scratch/<user>/mkx/steamhome/steam-307780.log`, rewritten at each launch.

| Display | What happened |
|---|---|
| Xvfb (`PROTON_LOG=1 %command% -nostartupmovies`) | MK10.exe started about 30 s after Play, under Proton Experimental 11.0 (20261209) with DXVK 3.2.1 on the RTX 5000 Ada (DXVK also lists llvmpipe and does not use it). The first start compiled shaders on many cores for about a minute. Then the title scene drew: 80% of one core for the game, 2.9 GB of RAM, 1.3-1.9 GB of GPU memory |
| gamescope, its Vulkan WSI layer on | DXVK made its swap chain through "[Gamescope WSI]", then the game's main thread blocked for good (1-2% CPU, GPU 0%). gamescope's screenshot request (`GAMESCOPECTRL_REQUEST_SCREENSHOT` on its root window) produced no file. The drawing test never used that layer: `cw` strips gamescope's variables, so it reached gamescope through plain X11 |
| gamescope, the layer off (`DISABLE_GAMESCOPE_WSI=1`) | Runs; DXVK presents through gamescope's Xwayland. At the idle title screen all processes together took 181% of one core: the game 141%, `winedevice.exe` 25%, wineserver 5%, Steam 5%, gamescope 1%. GPU 36%, 1.6 GB |

- SIGTERM to MK10.exe ends the game, Proton and gamescope within 2 s; Steam logs "Game process removed".
- The PC's copies kept playing through all the launches.
- The 25% in `winedevice.exe` was Wine's network driver answering the game's per-frame online check (fixed below).

## Copies without the Play button

### Starting a copy

- **Steam's launch, copied.** The environment of a Play launch was saved from the running game into a private file
  on the cluster. It contains the Steam account name, so it is never printed or committed. `ham_env.sh` keeps
  Steam's own variables from it (app id, compat paths, `STEAM_COMPAT_MOUNTS`, shader caches and the like) and adds
  the logs folder and the shared data and weights folders to `STEAM_COMPAT_MOUNTS`.
- **`ham_copy.sh NAME COMPATDATA EXE [ARGS]`** runs Steam's own chain with it: gamescope headless (1280x720), the
  Steam Linux Runtime 4 entry point, `proton waitforexitandrun`. MK10.exe started this way signs in to Steam (the
  game folder ships `steam_appid.txt`), and Steam shows MKX as running, with a STOP button. Steam must be running.
- **Never start copies with Play.** Each Play launch made the Steam client start its overlay (`gameoverlayui`)
  hundreds of times within seconds, and Steam never reaps them: 791 dead processes from a few Play launches, none
  from copies started without Play. They hold only process slots, and go when the Steam client exits.

### The launcher inside the prefix

- `ham_copy.sh` runs `tools/launch_copy.py` in Windows Python 3.12.10 (the embeddable build, with frida 17.7.3,
  psutil 7.2.2 and pywin32 306, the PC's versions) inside the game's prefix.
- Proton maps the Steam library as drive S:, so `MKX_GAME_DIR=S:\steamapps\common\MK10\Binaries\Retail` tells the
  launcher where the game is. That is its only change; the PC default stays. Linux paths are `Z:\...`.
- `src/ham_run.py` runs a script with its output in a log file, since nothing outside reads a program's console
  inside the runtime container.
- **Frida under Proton:** spawn 0.05 s, attach 0.10 s. MK10.exe loads at 0x140000000 as on the PC, so the
  launcher's fixed addresses hold. The single-instance mutex call reaches both the KERNEL32 and the KERNELBASE hook.
  Wine's XINPUT9_1_0 exports `XInputGetState` and `XInputGetCapabilities`. The focus patch's bytes are the expected
  ones.
- **A copy:**

  ```
  launch_copy.py --offline --native-clock --net-cache --game-args=-nostartupmovies --slot 1 \
      --practice char_scorpion_a:Hellfire,char_scorpion_a:Hellfire
  ```

  It was in its Practice fight 17-30 s after launch, with every hook reporting in: no focus pause, outside
  connections blocked, the pad hooked on slot 1, the export event renamed, Practice set up (Very Hard, the training
  room, the Scorpion mirror), the focus hooks and the native clock in. The launcher's own `quit` command closes a
  copy, all of it within 1 s.

### Programs beside a copy

`ham_exec.sh NAME COMPATDATA EXE [ARGS]` uses Proton's `runinprefix`, not `run`: `run` goes through Proton's
steam.exe helper, and a second helper in a prefix whose game is running waits forever. Such a program joins the
running copy's runtime container, so it sees what that copy's launch shared: the Steam home, the library, and the
folders that were in `STEAM_COMPAT_MOUNTS` when the copy started. A folder added to `STEAM_COMPAT_MOUNTS` later is
not shared with that copy: programs beside the first copy could not write to log folders added after it started.

### Clock, pad, and the speed cap

- **Clock and pad.** A probe inside the prefix read the fight frame counter and drove the hooked pad. Speed 1: 60.0
  fight frames a second. Holding right, then left, moved player 1 both ways; player 1's recorded input words were
  0x8 and 0x4, and the pad block's poll stamp followed the fight frame.
- **The cap.** Speeds 4 and 8 both gave 176.6 frames a second. Drawing only 1 frame in 20 (`tools/draw_throttle.py`,
  which works under Wine too) did not lift it: speeds 8 and 16 gave 180 and 173.
- **The cause: the game's "am I online?" check.** Counting ntdll calls in the copy found about 20
  `NtDeviceIoControlFile` calls on the game thread per frame, all from WinINet's `InternetGetConnectedStateExW`
  through iphlpapi and nsi, called once a frame by `OnlineWin32Platform::DoWork` (named by the PDB; return address
  0x140B4E641). Under Wine each one is a request to the network driver in `winedevice.exe`, about 4.5 ms of its time
  per frame (27% of a core at 60 frames a second, 77% at 180), and the game thread waits for every answer.
- **The fix: `tools/net_cache.js`** (launcher option `--net-cache`, loaded with the late hooks). The answer is
  cached for 2 s of real time; the real call still runs every 2 s, and a call that asks for the connection's name
  always goes through. Loaded into a running copy at speed 8, drawing 1 frame in 20, it went from 180.7 to 480.3
  fight frames a second (60 x 8); speed 16 reached 815, and `winedevice.exe` dropped out of the busy list. In a
  copy started with it, the cache saw 60 calls in its first second (one a frame) and the answer "online".

One copy with the cache, in a Practice fight, 10 s each, all processes counted:

| Clock speed | Drawing | Fight frames/s | CPU (cores) |
|---|---|---|---|
| 1 | every frame | 60.0 | 0.72 |
| 8 | every frame | 479.7 | 3.35 |
| 8 | 1 frame in 20 | 480.1 | 2.03 (the game 1.80) |

Without the cache, speed 1 took 1.09 cores, and speed 8 drawing 1 in 20 took 1.69 cores at 180 frames a second.
The game holds about 2 GB of memory.

### Also found

- **Windows process ids repeat between prefixes.** Each fresh wineserver gives its first game process the same pid.
  The launcher's command file is `data/copies/<pid>.cmd`, so copies in separate prefixes need separate
  `data/copies` folders (the data copies below each have their own bot folder), or all copies must share one prefix.
- **Frida's agent folders.** Every attach leaves a `frida-<32 hex>` folder in the prefix's
  `users/steamuser/AppData/Local/Temp`, as on the PC: 10 folders, 436 MB after the first tests. On the PC
  `mkx/fridatmp.py` sweeps unused ones (`tools/train_copies.py` runs the sweep at start and every 10 minutes).

## The bot inside the prefix

- **What `train.py` needs there:** beyond the standard library, numpy (the nets run on numpy from `.npz` weights,
  no torch), mss (`mkx/screen.py` imports it at start), Pillow (used inside one function), psutil and pywin32.
  The wheels from PyPI are unpacked into the embeddable Python's `Lib/site-packages`.
- **Files it reads:** `data/moves`, `data/persons/skill.json` and `bot_moves.json`, `data/online_meter.json`,
  `data/online_breaks.json`, the two fixed nets `weights/pick_value/latest.npz` (the value gate) and
  `weights/slide/latest.npz` (the takedown read), and the net it plays. `src/ham_run.py` runs it in the repo folder
  (`HAM_CWD`), so the shared arguments (`ops/common_args.txt`) find their files as on the PC.
- **A test run:** `train.py --pid <pid> --slot 1 --name <name> --minutes N` plus the PC's shared arguments, on a
  copy's pad, against the Practice fight it was in (Very Hard, the Scorpion mirror). `--minutes` counts game
  minutes, so at speed 8 a 2-minute run lasts 17 s. Test runs stayed on the node; none reached the learners.
- **3 minutes at speed 8, drawing 1 frame in 20:** 1,368 decisions and 86,405 fight frames in 185 s = 7.4 decisions
  a second at a true 7.78x game speed (467.8 fight frames a second while the bot played: the lockstep waits now and
  then). Its 20-30 s status windows: dealt 1.22-1.86 bars a minute, took 0.40-0.83, ahead in every window; no
  missed inputs. CPU over 30 s of it: 2.35 threads in all (the game 1.84, the bot's Python 0.24, wineserver 0.12).
- **The PC for comparison** (three copies, the same day): the side-by-side test copies made 5.6 and 5.8 decisions a
  second at game speeds 4.37x and 4.22x; the exploiter copy 10.4 (and its partner 10.0) at 2.86x, 31.7 in all. The
  PC's copies never reach speed 8: its CPU is the limit. Decisions per game second depend on the fight (0.95 in this
  mirror, 1.3 in whole-roster blocks), so the cluster figure is for that fight only.
- **Capacity estimate.** On the PC a copy plus its bot takes about 2.5 threads, some of it drawing. On c4, at 2.35
  threads a copy, about 7 copies fit in 20 threads: about 52 decisions a second at the test fight's rate.

## Data copies (the production setup)

### The input check

The cluster is a new input path (Wine's XInput), so its runs were checked against the PC's before any reached the
learners: combo routes landing, late and held inputs. The first check copy ran at Practice Very Hard's own level
15 while the PC's copies hold 19 (`ops/level_hold.sh`), and its fight numbers moved the way a weaker CPU moves
them. At level 19 (13 cluster runs against 65 PC runs, the same 13 opponents, the same net and rules on both):

| Measure | Cluster | PC |
|---|---|---|
| Presses that came out on time | 55.4% | 54.7% |
| Late | 35.2% | 35.5% |
| Never came out | 6.3% | 6.9% |
| An air attack instead | 2.2% | 2.2% |
| Held 3 frames | 98.6% | 98.4% |
| Recorded rows 1 frame apart | always | 66 gaps of 2-3 frames |
| Combos a minute | 3.86 | 4.07 |
| Bars a minute in combos | 0.93 | 0.94 |
| Pad reach (median) | 85% | 87% |

Paired by opponent: missed decisions 0.44 against 4.45 per 1,000 (fewer on the cluster); decisions per game minute
+7.2 [+1.9, +13.3] on the cluster (not explained; 13 runs). Pad gate with one copy: 2.1 timeouts per 10,000 polls
(the PC 4.1-4.2). Nothing was flagged, and the check passed.

### `ham_data.sh`

Usage is at the top of the script: `setup`, `code`, `runs`, `launch`, `level`, `train`, `halt`, `stop`, `move`,
`status`.

- Copy N has its own Wine prefix (its own wineserver, so a crash or a busy wineserver stays its own), its own bot
  folder and its own logs (`/scratch/<user>/mkx/logs/cN`).
- Each copy plays v2r's net (a link to the learner's `latest.npz` on /projects) with the PC's shared arguments
  (`ops/common_args.txt`) plus the wake guard and the far jump-in gate, against the whole roster (the roster turned
  14 opponents per copy, so the copies meet different opponents), the CPU held at level 19, speed 8 drawing 1 frame
  in 20, run tag `hamN`. Numpy runs on one math-library thread.
- `runs N local|learners` sets where copy N's runs go: its own `data/runs_local`, or straight into
  `/projects/<user>/mkx/data/runs`, where `tools/hamilton_sync.py` also puts the PC's runs for the learners, with no
  upload. A program beside a copy sees that folder because `ham_env.sh` lists it in `STEAM_COMPAT_MOUNTS`.
- **Dead fights: wait 8 s on the title screen.** With `launch_copy.py`'s default 2 s wait before the jump into
  Practice, 2 of 10 tries came up live (one copy failed 6 times in a row); with `MKX_JUMP_DELAY=8`, 7 of 7 came up
  on the first try. A likely cause: the fight's setup waits on sound that the title screen is still loading.
  `ham_data.sh` uses 8 s, and closes a dead fight (one whose load never ends) and launches again, up to 6 tries; the
  PC's launcher keeps 2 s.

### Throughput

Decisions a second, from the run chunks written in 5 minutes:

| Copies | Decisions/s | Note |
|---|---|---|
| 5 | 22.1 | |
| 7 | 28.0 | |
| 9 | 28.6 | |
| 7, with the Wine sleep fix (below) | 30.0 | all seven playing |
| 9, with the Wine sleep fix | 32.5 | the last 90 s with 7 |

Without the sleep fix, going from 7 to 9 copies took the CPU from 82% to 90% busy, with each copy at 2.2-2.7x game
speed.

The PC (Ryzen 5 3600, 6 cores / 12 threads; three copies, one with bots on both sides) made 25.2 in the same 5
minutes (24.2 over 30). In all about 55 decisions a second, about double the PC alone. Nothing is gained past 7
copies a node, so 7 is the working setting.

### Why a copy is slower here than on the PC

Per core the two CPUs are about even. Under Wine the bot's memory reads (`ReadProcessMemory`) are wineserver
requests, served by ptrace-stopping the game (game threads were often seen stopped, `t` in top), and each copy's
wineserver used about a quarter of a core. CPython's `time.sleep` also creates, sets, waits on and closes a timer
for every sleep: four more requests per 0.4 ms wait.

- **Fixed:** `mkx/env.py` sleeps with ntdll's `NtDelayExecution` under Wine, where it is a plain `select()`. Wine is
  detected by ntdll's `wine_get_version`; the PC keeps `time.sleep`; `MKX_WINE_SLEEP=0` turns the fix off.
- **Not possible as set up:** reading `/proc/<pid>/mem` directly (permission denied; the bot and the game run in
  separate pressure-vessel containers, the likely reason). Running the bot inside its game's own container is a
  possible way around that; it was not tried.
- **Built, not tried:** `MKX_GATE_YIELD=1` lets the game's pad-gate wait give up its time slice after a short spin.
  Without it the gate spins a core while it waits for the bot.
- **Load.** The gate's wait per poll grows with copies: 1.3 ms with one, 1.9-3.2 ms with 7, 2.7-4.3 ms with 9.
  Timeouts: 3.5-6.3 per 10,000 polls with 7 to 9 copies (the PC 4.1-4.2).

### Backups and the copies

`ham_inside.sh` copies the Steam home to /projects every 10 minutes (`save()`). At first the copies' prefixes and
bot folders were inside it: 15 GB on /projects, and the command queue stalled while each copy ran. They now live in
`steamapps/mkx-prefixes` and `steamapps/mkx-roots`, which `save()` skips, with links at the old paths
`steamhome/prefixes` and `steamhome/roots`. The 15 GB already copied to /projects was deleted.

### Keeping the copies working

`ham_watch.sh 1 2 3 4 5 6 7` checks every minute. A copy whose trainer ended (a failed jump to the next opponent
closes the copy under `--no-relaunch`) is launched again if its game is gone, held at level 19 and trained again.

- Log: `/scratch/<user>/mkx/logs/watch.txt`.
- Stop: `touch /projects/<user>/mkx/headless/STOP_WATCH`.
- `ham_data.sh halt` and `stop` create `roots/cN/NOWATCH`, and the watcher leaves that copy alone; `train` removes
  it.

Partner fights on the cluster use `ham_exploit.sh` ([PARTNERS.md](PARTNERS.md)).

## Gotchas

Problems met during the setup, with their fixes. Most of them cost a failed run.

- **Wine needs a clean environment.** Wine 9 and 11 abort ("free(): invalid pointer") under a Slurm job's full
  environment. A clean one works, so `cw` runs every Wine command with `env -i` plus the few variables needed.
- **gamescope needs a private /tmp.** Its Xwayland refuses the node's `/tmp/.X11-unix`, which another user owns.
  Give the container its own /tmp (`-B $T/tmp:/tmp`).
- **apptainer's `--nv` leaves out some NVIDIA files:** the GBM backend (`nvidia-drm_gbm.so`, `libnvidia-allocator`),
  the EGL platform files, and the Vulkan ICD file at the path the container looks in. Under apptainer, copy them
  from the node at job start and point `GBM_BACKENDS_PATH`, `__EGL_EXTERNAL_PLATFORM_CONFIG_DIRS` and
  `VK_ICD_FILENAMES` at the copies; for the bwrap root, `ham_setup.sh` copies them into the root.
- **Where native DLLs can load from (SELinux, enforcing on the nodes).** Wine relocates a DLL's code in place and
  then makes it executable, which SELinux allows only under some file labels. This covers DXVK and the game itself.
  - The node's /tmp: fails ("failed to set ... protection ... noexec filesystem?"). Most likely the same cause; not
    relabelled to check.
  - The node's /scratch: fails under its default label (`public_content_rw_t`) and works after `chcon -t
    textrel_shlib_t` on the folder; new files inside inherit the label. `ham_setup.sh` does this. Tested: DXVK
    created a D3D11 device from /scratch after the relabel.
  - /projects (NFS): works.
- **Leftover wineservers break the next run.** A wineserver left over from an earlier `apptainer exec` makes the
  next one fail with "failed to load ntdll.dll c0000001". End every exec with `wineserver -k`, or run everything in
  one `apptainer instance`.
- **Steam's sandbox fails inside apptainer** (every mode), so Steam runs in bwrap on the node.
- **File locks on /projects hang forever** (NFSv3 without a lock service), so Steam's home goes on the node's disk.
- **A restored Steam home must not carry Steam's runtime** ("Unpack runtime failed"): restore only `config/`,
  `userdata/` and `local.vdf`, and let Steam reinstall itself.
- **The container's programs do not run on the node directly:** the image's glibc is newer ("GLIBC_ABI_DT_RELR not
  found"). Run them through the command queue or `apptainer exec`.
- **Play launches leave zombie overlay processes;** start copies with `ham_copy.sh`.
- **The wrong gamescope WSI setting hangs the game;** launch with `DISABLE_GAMESCOPE_WSI=1`.
- **Node clocks.** c4 prints local times an hour ahead of the cluster's time zone (CST), though its UTC is right.
  Compare times in UTC.
- **`srun` reads stdin.** Inside a script that is itself fed to bash over stdin, give it `< /dev/null`.
- **Scripts written on Windows** need `tr -d '\r'`.

## Third-party software

Downloaded into `/projects/<user>/mkx/headless` unless noted:

- the Ubuntu 24.04 and Arch base images and their packages, from the distributions' own mirrors;
- DXVK 3.2.1 (github.com/doitsujin/dxvk, 18.7 MB);
- Python 3.12.10 embeddable (python.org, 11.1 MB);
- the Windows wheels the bot needs, the PC's versions (PyPI): numpy 2.4.6 (12.3 MB), mss 10.2.0 (67 KB), Pillow
  12.2.0 (7.1 MB), psutil 7.2.2 and pywin32 306;
- the Frida 17.7.3 Windows wheel (PyPI, 41.8 MB);
- Steam's Linux client, and what Steam itself fetched from Valve for the game: MKX, Proton Experimental, Steam Linux
  Runtime 4.0 and the Steamworks Common Redistributables (onto c4's /scratch, not /projects).

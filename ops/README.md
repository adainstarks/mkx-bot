# ops: starting, holding and stopping the copies and the online sessions

The scripts that run the training copies (offline `MK10.exe -nostartupmovies` games on the same PC) and the
online sessions. They act on the live checkout (`~/mkx-bot`; `MKX_LIVE` and `MKX_DEV` override the two paths).
`python tools/q.py copies` shows each copy's pid and slot.

| Script | What it does |
|---|---|
| `launch_copy_slot.sh SLOT [--p2-pad]` | start one training copy on a slot (BelowNormal priority); refuses while the player's own game runs; up to 3 tries. It then waits on the launcher: the copy's hooks live in that launcher's Frida session, so leave it running while the copy trains |
| `level_hold.sh PID LEVEL [MIN]` | hold a copy's CPU at a level (`tools/ai_level_set.py`; 19 is the top, Practice's Very Hard is 15). Its log `data/copies/level_<pid>.out` is how the analysis index learns the level of that copy's runs |
| `queue.sh PID:SLOT FILE` | one copy plays the lines of a queue file one after another (`NAME\|BLOCK\|TOTAL\|opponents\|args`) |
| `soft_stop.sh` | every copy run of the live checkout ends at a safe point (the STOP file); the copies stay up |
| `stop_copies_for_online.ps1 [-DryRun]` | stop every copy run and close every copy; the player's game, the takeover and the cluster syncs are left alone |
| `start_takeover_1216a.ps1` | the online launcher: waits for the player's Steam game, closes the copies, then starts the bot with the A/B file `data/ab/v2r_1216.json` (both arms play the final network) |

Files:
- `common_args.txt`: the main setup, the train.py flags every copy plays unless an arm says otherwise.
- `opponents.txt`: named opponent lists (`standins`, `cpu`); the scripts take a name or a list.

## Making a new online launcher

Copy `start_takeover_1216a.ps1` to `start_takeover_<MMDD>.ps1`. Change `--name`, `--ab` and the flags, and test
the flags with the launcher's parser. Run it in the background
(`powershell.exe -NoProfile -ExecutionPolicy Bypass -File ops\start_takeover_<MMDD>.ps1`), not in a terminal tab.

## Rules

- Never edit a bash script while it runs (bash reads it as it goes): copy it and edit the copy.
- Don't kill `train.py` or `train_copies.py` in the middle of a block: use `soft_stop.sh`.
- During an online session:
  - nothing else runs (the launcher closes the copies);
  - nothing new drives the bot's fighter mid-session, and new flags default off;
  - no memory scans, kills or detaches on the game.
- Copies are only the `-nostartupmovies` games. Never write the game's Difficulty option, and never write into the
  game folder.
- The cluster is reached only through one shared ssh connection, with no keepalives. Scans go in their own short
  sbatch jobs, never inside or next to a learner.

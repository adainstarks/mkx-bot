# hamilton/headless: MKX on Hamilton

Copies of the files in `/projects/was4g/mkx/headless` on Hamilton (chmod 700 there). What was measured, the
gotchas and what is left: `docs/HEADLESS_HAMILTON.md`. The paths are one cluster account's.

## In use

| File | What |
|---|---|
| `mkx_ham.sbatch` | the job that runs Steam and the game: research-gpu, pinned to c4 (where the install is), whole node, 4 days |
| `ham_setup.sh` | run by that job: unpacks `mkx-steam.sif` into `/scratch/was4g/mkx/root` once, relabels the folder for SELinux, copies the node's NVIDIA files into the root, seeds Steam's sign-in files from `/projects/was4g/mkx/steamhome` |
| `ham_inside.sh` | runs inside the bwrap container: Xvfb :5, Steam, a screenshot and process list every 15 s (`shots/`), the settings backup every 10 min, the command queue (`cmdq/*.sh` run beside Steam within 5 s; output in `cmdq/done/`), stops on `shots/STOP` |
| `cw` | runs a command with a clean environment (Wine aborts under a Slurm job's full one) |
| `ham_env.sh` | sourced by the two below: Steam's own launch variables (from a saved Play launch), the game folder, Proton and the Steam Linux Runtime paths; adds the logs folder and `/projects/was4g/mkx/data` to the folders the runtime container shares |
| `ham_copy.sh` | `NAME COMPATDATA EXE [ARGS]`: a copy without Steam's Play button (gamescope headless, the runtime, `proton waitforexitandrun`); prints gamescope's pid |
| `ham_exec.sh` | `NAME COMPATDATA EXE [ARGS]`: a program beside a running copy, in its prefix (`proton runinprefix`; joins that copy's runtime container) |
| `src/ham_run.py` | `LOGFILE SCRIPT [ARGS]`: runs a Python script with its output in a log file (Windows Python in the prefix) |
| `mkx-gs.def`, `mkx-steam.def` | the container recipes: gamescope + Wine 11 (Arch), then Steam's Linux bootstrap and 32-bit Mesa on top |

## Earlier steps, kept for the record

| File | What |
|---|---|
| `steam_bw.sbatch`, `steam_inside.sh` | the first Steam job: Steam home on the node's /tmp; signed in by QR code there |
| `steam_signin.sh` | fallback sign-in (name and password typed into a terminal; xdotool types them into Steam). Not used |
| `mkx-wine.def`, `build.sbatch`, `build_gs.sbatch`, `build_steam.sbatch` | the Ubuntu Wine image (no gamescope there) and the three image builds |

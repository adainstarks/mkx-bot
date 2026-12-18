#!/bin/bash
# ham_copy.sh NAME COMPATDATA EXE [ARGS...]: start a Windows program under MKX's Proton, in its own gamescope
# (headless, 1280x720), without Steam's Play button, the way Steam starts the game (docs/HEADLESS_HAMILTON.md,
# "Copies without the Play button"). Runs inside the c4 container (the command queue). Steam must be running:
# the game signs in through it. Prints the gamescope pid; the output goes to $L/NAME.out, Proton's log to $L/NAME/.
#   COMPATDATA: a Proton compatdata folder (pfx inside). The game's own is $ST/steamapps/compatdata/307780.
#   EXE: a Linux path (MK10.exe, or a python.exe in the Steam home). It starts in the game's folder, where the
#        game's own steam_appid.txt tells it its app id.
#   MKX_ENV: extra VAR=value words for the program's environment (e.g. MKX_GAME_DIR for tools/launch_copy.py).
#   PROTON_LOG: 1 (default) writes Proton's debug log to $L/NAME/; 0 for long runs (ham_data.sh).
set -u
NAME=$1; CD=$2; EXE=$3; shift 3
source /projects/was4g/mkx/headless/ham_env.sh
mkdir -p $L/$NAME
cd "$GAME" || exit 2
env -i "${BASE_ENV[@]}" STEAM_COMPAT_DATA_PATH="$CD" PROTON_LOG=${PROTON_LOG:-1} PROTON_LOG_DIR=$L/$NAME ${MKX_ENV:-} \
  gamescope --backend headless -W 1280 -H 720 -w 1280 -h 720 -- env DISABLE_GAMESCOPE_WSI=1 \
  "$SLR" --verb=waitforexitandrun -- "$PROTON" waitforexitandrun "$EXE" "$@" > $L/$NAME.out 2>&1 &
echo $!

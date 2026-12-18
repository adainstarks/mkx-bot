#!/bin/bash
# ham_exec.sh NAME COMPATDATA EXE [ARGS...]: run a Windows program inside a prefix where a copy already runs, with no
# gamescope of its own, and wait for it (docs/HEADLESS_HAMILTON.md). Same prefix = same Wine server, so the copy's
# process and its named shared memory (the hooked pad) are visible to it. Output in $L/NAME.out.
set -u
NAME=$1; CD=$2; EXE=$3; shift 3
source /projects/was4g/mkx/headless/ham_env.sh
mkdir -p $L/$NAME
cd "$GAME" || exit 2
# Proton's `runinprefix`, not `run`: `run` goes through Proton's steam.exe helper, and a second helper in a prefix
# whose game is running waits forever (12-14 20:49, the first probe)
env -i "${BASE_ENV[@]}" STEAM_COMPAT_DATA_PATH="$CD" ${MKX_ENV:-} \
  "$SLR" --verb=run -- "$PROTON" runinprefix "$EXE" "$@" > $L/$NAME.out 2>&1

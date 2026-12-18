#!/bin/bash
# ham_data.sh COMMAND N [...]: the data copies on c4 (12-14 night, docs/HEADLESS_HAMILTON.md "Data copies").
# Copy N has its own Wine prefix (its own wineserver: a crash or a busy wineserver stays its own) and its own bot
# folder (each fresh wineserver gives its first MK10 Windows pid 424, and the bot's per-copy files are named by pid).
# Runs inside the c4 container (the command queue), like ham_copy.sh.
#   setup N               prefix $SH/prefixes/cN (the game's prefix without its Temp) and bot folder $SH/roots/cN
#                         (the code in $SH/mkx-bot; weights/hellfire_{v2r,h6m} link to the learners' /projects files)
#   code N                copy the staged code ($H/code: tools, mkx, train.py, ops, hamilton, the game options
#                         file data/options_training.ini) into the bot folder
#   runs N local|learners where copy N's runs go: its own data/runs_local, or the learners' /projects/was4g/mkx/data/runs
#                         (switch only while its trainer is stopped: a run's folder is looked up at every chunk)
#   launch N              start copy N's game (Practice, the Scorpion Hellfire mirror, --net-cache); waits for the fight;
#                         a dead fight (the load never ends) is closed and launched again, up to 6 tries
#   level N [LEVEL]       hold copy N's CPU at LEVEL (default 19, as the PC copies: ops/level_hold.sh) with
#                         tools/ai_level_set.py; its log is the bot folder's data/copies/level_<pid>.out
#   train N [ARGS]        start copy N's trainer (tools/train_copies.py --name hamN): v2r's net vs the whole roster,
#                         the roster turned so copy N starts (N-1)*14 opponents in; ARGS go to train.py after the rest
#   halt N                stop the trainer only (its STOP file, which train.py sees too); the game stays up;
#                         halt and stop also keep ham_watch.sh off the copy until train
#   stop N                halt, then close the game
#   move N                copy copy N's finished local runs into the learners' folder (once each; the local
#                         ones stay, listed in data/runs_moved.txt)
#   status N              trainer's last status, the game's pid, the runs folder
# Environment: PROTON_LOG (default 0 here: Proton's log is for debugging), HAM_NET (default hellfire_v2r),
# MKX_JUMP_DELAY (seconds on the title screen before the jump into Practice; default 8 here: 12-15 seven of seven
# launches came up first try with 8 s, two of ten tries with launch_copy.py's 2 s),
# MKX_GATE_YIELD (1: the pad gate gives up its time slice while it waits for the bot; launch_copy.py).
set -u
source /projects/was4g/mkx/headless/ham_env.sh
cmd=${1:?command}; N=${2:?copy number}; shift 2
CDN=$SH/prefixes/c$N
RN=$SH/roots/c$N
LN=$L/c$N
WR="Z:${RN//\//\\}"
WL="Z:${LN//\//\\}"
PYW=$SH/winpy/python.exe
GAMEW='S:\steamapps\common\MK10\Binaries\Retail'
NET=${HAM_NET:-hellfire_v2r}
game_pid() { grep -a -o -m1 "^\[[0-9]*\]" $LN/launch.txt 2>/dev/null | tr -d '[]'; }
# the trainer itself: the Wine python running ham_run.py -> train_copies.py (its ham_exec wrapper can stay up after it
# ends, while something it started, such as the drawing control, still runs in that container)
trainer_up() { pgrep -f "^Z:.*python.exe .*roots.c$N.tools.train_copies" > /dev/null; }
close_game() {      # copy N's game: quit through its launcher, then end its prefix (wineserver -k) if still up
  local G PID t
  G=$(cat $LN/gamescope.pid 2>/dev/null); PID=$(game_pid)
  [ -n "$G" ] && kill -0 $G 2>/dev/null || return 0
  [ -n "$PID" ] && echo quit >> $RN/data/copies/$PID.cmd
  t=0; while kill -0 $G 2>/dev/null && [ $t -lt 30 ]; do sleep 1; t=$((t+1)); done
  if kill -0 $G 2>/dev/null; then
    WINEPREFIX=$CDN/pfx "$(dirname "$PROTON")/files/bin/wineserver" -k
    t=0; while kill -0 $G 2>/dev/null && [ $t -lt 30 ]; do sleep 1; t=$((t+1)); done
  fi
  kill -0 $G 2>/dev/null && echo "c$N: gamescope $G still up after quit and wineserver -k"
  return 0
}

case $cmd in
setup)
  if [ -d $CDN/pfx ]; then echo "c$N: prefix there already"; else
    mkdir -p $CDN
    tar -C $ST/steamapps/compatdata/307780 --exclude='./pfx/drive_c/users/steamuser/AppData/Local/Temp/*' -cf - . \
      | tar -C $CDN -xf -
    echo "c$N: prefix $(du -sh $CDN | cut -f1)"
  fi
  mkdir -p $RN $LN
  tar -C $SH/mkx-bot --exclude=./data/runs --exclude=./data/copies --exclude=./STOP --exclude=./STOP.old \
    --exclude=./weights/hellfire_v2r --exclude=./weights/hellfire_h6m -cf - . | tar -C $RN -xf -
  mkdir -p $RN/data/copies $RN/data/runs_local $RN/weights
  for w in hellfire_v2r hellfire_h6m; do ln -sfn /projects/was4g/mkx/weights/$w $RN/weights/$w; done
  [ -e $RN/data/runs ] || ln -sfn runs_local $RN/data/runs
  echo "c$N: bot folder $(du -sh $RN | cut -f1), runs -> $(readlink $RN/data/runs)"
  ;;
code)
  tar -C $H/code --exclude=__pycache__ -cf - tools mkx train.py ops hamilton data/options_training.ini | tar -C $RN -xf -
  echo "c$N: code copied ($(ls $RN/tools/*.py | wc -l) tools)"
  ;;
runs)
  case ${1:-} in
    local) ln -sfn runs_local $RN/data/runs ;;
    learners) ln -sfn /projects/was4g/mkx/data/runs $RN/data/runs ;;
    *) echo "runs N local|learners"; exit 2 ;;
  esac
  echo "c$N: runs -> $(readlink $RN/data/runs)"
  ;;
launch)
  # A launch can come up as a dead fight (the fight's load never ends; 12-14 data/agents/1214_0438_deadfights: about
  # one PC launch in four at times, and only a new game process ever came up live): close it and start again.
  mkdir -p $LN
  export MKX_ENV="MKX_GAME_DIR=$GAMEW HAM_CWD=$WR MKX_JUMP_DELAY=${MKX_JUMP_DELAY:-8} MKX_GATE_YIELD=${MKX_GATE_YIELD:-0}"
  export PROTON_LOG=${PROTON_LOG:-0}
  ok=0
  for try in 1 2 3 4 5 6; do
    close_game
    : > $LN/launch.txt
    G=$(bash $H/ham_copy.sh c$N $CDN $PYW "$WR\\hamilton\\headless\\src\\ham_run.py" "$WL\\launch.txt" \
        "$WR\\tools\\launch_copy.py" --options data/options_training.ini --offline --native-clock --net-cache \
        --game-args=-nostartupmovies --slot 1 --practice char_scorpion_a:Hellfire,char_scorpion_a:Hellfire)
    echo $G > $LN/gamescope.pid; T0=$(date +%s)
    t=0; until grep -a -q -E "in the fight|giving up on this copy" $LN/launch.txt 2>/dev/null || [ $t -ge 240 ]; do
      sleep 2; t=$((t+2)); done
    if grep -a -q "in the fight" $LN/launch.txt; then
      echo "c$N: in the fight after $(( $(date +%s) - T0 )) s (try $try), game pid $(game_pid), gamescope $G"
      ok=1; break
    fi
    echo "c$N: try $try: no fight after $(( $(date +%s) - T0 )) s: $(grep -a -o -m1 'dead fight: [a-z ]*' $LN/launch.txt)"
  done
  [ $ok = 1 ] || { close_game; exit 1; }
  ;;
level)
  PID=$(game_pid); [ -n "$PID" ] || { echo "c$N: no game pid in $LN/launch.txt"; exit 1; }
  LV=${1:-19}
  [ -e $RN/data/copies/level_$PID.out ] && mv -f $RN/data/copies/level_$PID.out $RN/data/copies/level_$PID.out.old
  export MKX_ENV="HAM_CWD=$WR"
  nohup bash $H/ham_exec.sh c${N}_level $CDN $PYW "$WR\\hamilton\\headless\\src\\ham_run.py" \
    "$WR\\data\\copies\\level_$PID.out" "$WR\\tools\\ai_level_set.py" --pid $PID --level $LV --minutes 11520 \
    > /dev/null 2>&1 &
  t=0; until grep -a -q "write 1)" $RN/data/copies/level_$PID.out 2>/dev/null || [ $t -ge 60 ]; do sleep 2; t=$((t+2)); done
  echo "c$N: level hold: $(grep -a -v '^\s*$' $RN/data/copies/level_$PID.out 2>/dev/null | tail -n 2 | tr '\n' ' ' | cut -c1-200)"
  ;;
train)
  PID=$(game_pid); [ -n "$PID" ] || { echo "c$N: no game pid in $LN/launch.txt"; exit 1; }
  trainer_up && { echo "c$N: a trainer is running already"; exit 1; }
  rm -f $RN/NOWATCH
  [ -e $RN/STOP ] && mv $RN/STOP $RN/STOP.old
  read -r -a ALL <<< "$(grep "^all|" $RN/ops/opponents.txt | cut -d'|' -f2)"
  k=$(( (N - 1) * 14 % ${#ALL[@]} ))
  ROT=("${ALL[@]:k}" "${ALL[@]:0:k}")
  export MKX_ENV="HAM_CWD=$WR MKX_LAUNCH_EXTRA=--net-cache MKX_GAME_DIR=$GAMEW OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1"
  nohup bash $H/ham_exec.sh c${N}_train $CDN $PYW "$WR\\hamilton\\headless\\src\\ham_run.py" "$WL\\train.txt" \
    "$WR\\tools\\train_copies.py" --name ham$N --copies $PID:1:cmd --speed 8 --draw 20 --opponents "${ROT[@]}" \
    --block-minutes 6 --total-minutes 11520 --no-relaunch -- $(cat $RN/ops/common_args.txt) \
    --weights weights/$NET/latest.npz --wake-guard --far-jumpin on "$@" > /dev/null 2>&1 &
  echo "c$N: trainer started on game pid $PID ($NET, first opponent ${ROT[0]}), log $LN/train.txt"
  ;;
halt|stop)
  touch $RN/NOWATCH                     # ham_watch.sh leaves the copy alone until train
  touch $RN/STOP
  t=0; while trainer_up && [ $t -lt 180 ]; do sleep 2; t=$((t+2)); done
  if [ $cmd = halt ]; then
    mv $RN/STOP $RN/STOP.old
    echo "c$N: trainer $(trainer_up && echo 'still running' || echo 'stopped after '$t' s'), game left up"
    exit 0
  fi
  close_game
  G=$(cat $LN/gamescope.pid 2>/dev/null)
  echo "c$N: trainer $(trainer_up && echo 'still running' || echo stopped)," \
       "game $( [ -n "$G" ] && kill -0 $G 2>/dev/null && echo 'still up' || echo closed)"
  ;;
move)
  touch $RN/data/runs_moved.txt
  newest=$(ls -d $RN/data/runs_local/*_s[0-9]* 2>/dev/null | sort | tail -n 1)
  n=0
  for d in $(ls -d $RN/data/runs_local/*_s[0-9]* 2>/dev/null | sort); do
    b=$(basename $d)
    [ "$d" = "$newest" ] && trainer_up && continue   # still being written
    grep -qx "$b" $RN/data/runs_moved.txt && continue
    [ -e /projects/was4g/mkx/data/runs/$b ] || cp -r $d /projects/was4g/mkx/data/runs/$b
    echo $b >> $RN/data/runs_moved.txt; n=$((n+1))
  done
  echo "c$N: $n runs copied to the learners' folder"
  ;;
status)
  echo "c$N: game pid $(game_pid), runs -> $(readlink $RN/data/runs)"
  grep -a -A1 "status" $LN/train.txt 2>/dev/null | tail -n 1 | cut -c1-220
  ;;
*) echo "unknown command $cmd"; exit 2 ;;
esac

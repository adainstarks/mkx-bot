#!/bin/bash
# ham_watch.sh N...: keeps data copies N... working (12-15, docs/HEADLESS_HAMILTON.md "Data copies on c4"). Every
# minute a copy with no trainer is started again, and its game first if that is gone: a failed jump to the next
# opponent makes train_copies.py close the copy and end (--no-relaunch: its own relaunch cannot start a game here).
# A copy with roots/cN/NOWATCH is left alone (ham_data.sh stop and halt make it, train removes it).
# Runs inside the c4 container (the command queue). Stop: touch /projects/was4g/mkx/headless/STOP_WATCH.
H=/projects/was4g/mkx/headless; SH=/scratch/was4g/mkx/steamhome; L=/scratch/was4g/mkx/logs
rm -f $H/STOP_WATCH
up() { pgrep -f "^Z:.*python.exe .*roots.c$1.tools.train_copies" > /dev/null; }
echo "[$(date -u +%H:%M:%S)] watching copies $*"
while [ ! -e $H/STOP_WATCH ]; do
  for n in "$@"; do
    RN=$SH/roots/c$n
    [ -e $RN/NOWATCH ] && continue
    up $n && continue
    sleep 20                                   # look twice: a trainer may be just starting
    { [ -e $RN/NOWATCH ] || up $n; } && continue
    G=$(cat $L/c$n/gamescope.pid 2>/dev/null)
    if [ -n "$G" ] && kill -0 $G 2>/dev/null; then
      echo "[$(date -u +%H:%M:%S)] c$n: no trainer, game up: training again"
    else
      echo "[$(date -u +%H:%M:%S)] c$n: no trainer, game gone: launching again"
      bash $H/ham_data.sh launch $n && bash $H/ham_data.sh level $n 19 || continue
    fi
    bash $H/ham_data.sh train $n
  done
  sleep 60
done
echo "[$(date -u +%H:%M:%S)] watch ended"

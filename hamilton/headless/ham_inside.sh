#!/bin/bash
# Inside the bwrap container on c3: Xvfb :5, Steam, screenshots, settings backup, and a command queue
# (scripts dropped into $Q run here, beside Steam, output in $Q/done). Times inside are UTC.
B=/scratch/was4g/mkx; SH=$B/steamhome; H=/projects/was4g/mkx/headless; P=/projects/was4g/mkx/steamhome; Q=$H/cmdq; OUT=$H/shots
export XDG_RUNTIME_DIR=/tmp
mkdir -p $Q/done $Q/running $B/logs
save() { tar -C $SH --exclude='./.local/share/Steam/steamapps' --exclude='./.local/share/Steam/ubuntu12_32' \
  --exclude='./.local/share/Steam/ubuntu12_64' --exclude='./.local/share/Steam/package' --exclude='./.local/share/Steam/appcache' \
  --exclude='./.local/share/Steam/depotcache' --exclude='./.local/share/Steam/config/htmlcache' --exclude='./.local/share/Steam/logs' \
  --exclude='./.local/share/Steam/steamrt64' --exclude='./.local/share/Steam/compatibilitytools.d' -cf - . 2>/dev/null | tar -C $P -xf - 2>/dev/null; }
Xvfb :5 -screen 0 1280x800x24 -nolisten tcp > $B/logs/xvfb.log 2>&1 &
sleep 2
( HOME=$SH DISPLAY=:5 $H/cw dbus-run-session -- steam > $B/logs/steam.out 2>&1; echo "steam exited $? $(date +%H:%M:%S)" >> $B/logs/steam.out ) &
i=0
while [ ! -e $OUT/STOP ]; do
  sleep 5; i=$((i+1))
  for f in $(ls $Q/*.sh 2>/dev/null | sort); do
    n=$(basename $f .sh); mv $f $Q/running/$n.sh
    ( bash $Q/running/$n.sh > $Q/done/$n.out 2>&1; echo "[exit $? at $(date +%H:%M:%S) UTC]" >> $Q/done/$n.out; mv $Q/running/$n.sh $Q/done/$n.sh ) &
  done
  [ $((i % 3)) -eq 0 ] && { DISPLAY=:5 import -window root $OUT/screen.png 2>/dev/null; ps -eo pid,etime,pcpu,rss,args --sort=-pcpu | head -n 16 | cut -c1-170 > $OUT/ps.txt; }
  [ $((i % 120)) -eq 0 ] && save
done
save; echo "inside loop ended $(date +%H:%M:%S) UTC"

#!/bin/bash
# inside mkx-steam.sif: Steam on a virtual screen (Xvfb :5), screenshots to $OUT, Steam's settings saved to $P
H=/projects/was4g/mkx/headless; SH=$1; OUT=$2; P=$3
export XDG_RUNTIME_DIR=/tmp
save() { tar -C $SH --exclude='./.local/share/Steam/steamapps' --exclude='./.local/share/Steam/ubuntu12_32' \
  --exclude='./.local/share/Steam/ubuntu12_64' --exclude='./.local/share/Steam/package' --exclude='./.local/share/Steam/appcache' \
  --exclude='./.local/share/Steam/depotcache' --exclude='./.local/share/Steam/config/htmlcache' --exclude='./.local/share/Steam/logs' \
  --exclude='./.local/share/Steam/steamrt64' -cf - . 2>/dev/null | tar -C $P -xf - 2>/dev/null; }
Xvfb :5 -screen 0 1280x800x24 -nolisten tcp > $OUT/xvfb.log 2>&1 &
sleep 2
echo "user namespaces inside the container: $(unshare -U -r true 2>&1 && echo ok)"
echo "bwrap: $(command -v bwrap) | dbus-run-session: $(command -v dbus-run-session) | steam: $(command -v steam)"
DB=""; command -v dbus-run-session >/dev/null && DB="dbus-run-session --"
( HOME=$SH DISPLAY=:5 $H/cw $DB steam > $OUT/steam_stdout.log 2>&1; echo "steam exited $? at $(date +%H:%M:%S)" >> $OUT/steam_stdout.log ) &
for i in $(seq 1 950); do
  sleep 15
  DISPLAY=:5 import -window root $OUT/screen.png 2>/dev/null
  [ $((i % 4)) -eq 1 ] && cp $OUT/screen.png $OUT/screen_$(date +%H%M%S).png
  DISPLAY=:5 xdotool search --onlyvisible --name '.' 2>/dev/null | while read w; do echo "$w $(DISPLAY=:5 xdotool getwindowname $w 2>/dev/null)"; done > $OUT/windows.txt
  ps -eo pid,etime,pcpu,rss,args --sort=-pcpu | head -n 14 | cut -c1-160 > $OUT/ps.txt
  [ $((i % 8)) -eq 0 ] && save
  [ -e $OUT/STOP ] && break
done
save; echo "inside loop ended $(date +%H:%M:%S)"

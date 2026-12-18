#!/bin/bash
#SBATCH -p research
#SBATCH -w c3
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 04:00:00
#SBATCH -J mkx-steam-login
#SBATCH -o /projects/was4g/mkx/headless/steam_login_%j.out
# Steam in a bwrap container whose root is the unpacked mkx-steam image (apptainer's root breaks Steam's own bwrap)
H=/projects/was4g/mkx/headless; P=/projects/was4g/mkx/steamhome; OUT=$H/shots
mkdir -p $P $OUT; chmod 700 $P $OUT; rm -f $OUT/*.png $OUT/STOP $OUT/*.txt $OUT/*.log
T=/tmp/was4g_steam; rm -rf $T; mkdir -p $T/tmp $T/home && chmod 700 $T $T/tmp $T/home
[ -n "$(ls -A $P 2>/dev/null)" ] && cp -a $P/. $T/home/
echo "node $(hostname) start $(date +%H:%M:%S)"
apptainer build -F --sandbox $T/root $H/mkx-steam.sif > $T/build.log 2>&1; echo "rootfs unpacked $(date +%H:%M:%S): $(du -sh $T/root | cut -f1), exit $?"
cp $T/root/etc/passwd $T/passwd; cp $T/root/etc/group $T/group
echo "$USER:x:$(id -u):$(id -g)::$T/home:/bin/bash" >> $T/passwd; echo "$(id -gn | tr ' ' '_'):x:$(id -g):" >> $T/group
bwrap --unshare-user --unshare-pid --unshare-ipc --die-with-parent \
  --bind $T/root / --dev-bind /dev /dev --proc /proc --ro-bind /sys /sys \
  --bind $T/tmp /tmp --bind $T/home $T/home --bind /projects /projects \
  --ro-bind /etc/resolv.conf /etc/resolv.conf --ro-bind /etc/hosts /etc/hosts \
  --ro-bind $T/passwd /etc/passwd --ro-bind $T/group /etc/group --chdir / \
  /usr/bin/bash $H/steam_inside.sh $T/home $OUT $P
echo "job end $(date +%H:%M:%S)"; rm -rf $T

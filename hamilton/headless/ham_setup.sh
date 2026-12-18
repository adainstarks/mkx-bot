#!/bin/bash
# One-time (idempotent) setup of the MKX-on-Hamilton container on this node's local disk; NVIDIA files refreshed each start.
H=/projects/was4g/mkx/headless; B=/scratch/was4g/mkx; ROOT=$B/root; P=/projects/was4g/mkx/steamhome
mkdir -p $B; chcon -t textrel_shlib_t $B 2>/dev/null   # SELinux: lets Wine make relocated PE code executable on local disk
[ -x $ROOT/usr/bin/steam ] || { apptainer build -F --sandbox $ROOT $H/mkx-steam.sif > $B/rootfs_build.log 2>&1; echo "rootfs unpacked: $(du -sh $ROOT | cut -f1)"; }
NV=$ROOT/usr/lib; mkdir -p $NV/gbm $ROOT/usr/share/vulkan/icd.d $ROOT/usr/share/egl/egl_external_platform.d $ROOT/usr/share/glvnd/egl_vendor.d
n=0; for name in $(grep -v '^#' /etc/apptainer/nvliblist.conf | grep '\.so'); do
  for p in $(ldconfig -p | awk -v n="$name" 'index($1, n) == 1 && $2 ~ /x86-64/ {print $NF}'); do cp -L "$p" "$NV/$(basename "$p")" && n=$((n+1)); done
done
for f in libnvidia-allocator.so.1 libnvidia-egl-gbm.so.1 libnvidia-egl-wayland.so.1 libnvidia-egl-xcb.so.1 libnvidia-egl-xlib.so.1; do cp -L /usr/lib64/$f $NV/ 2>/dev/null && n=$((n+1)); done
cp -L /usr/lib64/gbm/nvidia-drm_gbm.so $NV/gbm/
cp /etc/vulkan/icd.d/nvidia_icd.json $ROOT/usr/share/vulkan/icd.d/ 2>/dev/null || cp /usr/share/vulkan/icd.d/nvidia_icd*.json $ROOT/usr/share/vulkan/icd.d/
cp /usr/share/egl/egl_external_platform.d/*nvidia*.json $ROOT/usr/share/egl/egl_external_platform.d/ 2>/dev/null
cp /usr/share/glvnd/egl_vendor.d/*nvidia*.json $ROOT/usr/share/glvnd/egl_vendor.d/ 2>/dev/null
bwrap --unshare-user --bind $ROOT / --dev /dev --proc /proc /usr/bin/ldconfig 2>&1 | tail -n 2
echo "NVIDIA files copied: $n libs, driver $(ls $NV/libnvidia-glcore.so.* 2>/dev/null | sed 's/.*so\.//'); in the cache: $(bwrap --unshare-user --bind $ROOT / --dev /dev --proc /proc /usr/bin/ldconfig -p | grep -c -E 'GLX_nvidia|nvidia-glcore')"
cp $ROOT/etc/passwd $B/passwd; cp $ROOT/etc/group $B/group
echo "$USER:x:$(id -u):$(id -g)::$B/steamhome:/bin/bash" >> $B/passwd; echo "$(id -gn | tr ' ' '_'):x:$(id -g):" >> $B/group
ST=$B/steamhome/.local/share/Steam; [ -d $ST ] || { mkdir -p $ST; for f in config userdata local.vdf; do [ -e $P/.local/share/Steam/$f ] && cp -a $P/.local/share/Steam/$f $ST/; done; rm -rf $ST/config/htmlcache; echo "Steam home seeded from $P (sign-in files only; Steam installs itself fresh)"; }
chmod 700 $B

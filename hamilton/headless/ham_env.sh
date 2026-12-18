# ham_env.sh (sourced by ham_copy.sh and ham_exec.sh): paths, and the part of Steam's launch environment that
# Proton needs when the game starts without Steam's Play button (docs/HEADLESS_HAMILTON.md).
SH=/scratch/was4g/mkx/steamhome; ST=$SH/.local/share/Steam; H=/projects/was4g/mkx/headless; L=/scratch/was4g/mkx/logs
GAME=$ST/steamapps/common/MK10/Binaries/Retail
SLR="$ST/steamapps/common/SteamLinuxRuntime_4/_v2-entry-point"
PROTON="$ST/steamapps/common/Proton - Experimental/proton"
E=$H/env_reaper.txt    # the environment Steam gave the game (captured 12-14 20:35 from a Play launch)
KEEP='SteamAppId|SteamGameId|SteamOverlayGameId|STEAM_COMPAT_APP_ID|STEAM_COMPAT_CLIENT_INSTALL_PATH|STEAM_COMPAT_INSTALL_PATH'
KEEP+='|STEAM_COMPAT_LIBRARY_PATHS|STEAM_COMPAT_TOOL_PATHS|STEAM_COMPAT_MOUNTS|STEAM_COMPAT_FLAGS|STEAM_COMPAT_PROTON'
KEEP+='|STEAM_COMPAT_SHADER_PATH|STEAM_COMPAT_MEDIA_PATH|STEAM_COMPAT_TRANSCODED_MEDIA_PATH|SteamClientLaunch|SteamEnv'
KEEP+='|STEAM_CLIENT_CONFIG_FILE|SteamUser|SteamAppUser|Steam3Master|DXVK_STATE_CACHE_PATH|__GL_SHADER_DISK_CACHE[A-Z_]*'
mapfile -t VARS < <(grep -a -E "^($KEEP)=" $E)
# Steam's runtime container shows the program only some host folders (the Steam home, the library, Proton's log
# folder). STEAM_COMPAT_MOUNTS adds more: the logs, the runs folder the learners read and the nets they publish
# (the data copies' weights links; 12-14: a log written
# outside these went into the container's own file system and was lost)
for i in "${!VARS[@]}"; do
  case "${VARS[$i]}" in STEAM_COMPAT_MOUNTS=*) VARS[$i]="${VARS[$i]}:$L:/projects/was4g/mkx/data:/projects/was4g/mkx/weights";; esac
done
BASE_ENV=(HOME=$SH USER=$USER PATH=/usr/bin:/bin LANG=C.UTF-8 XDG_RUNTIME_DIR=/tmp "${VARS[@]}")

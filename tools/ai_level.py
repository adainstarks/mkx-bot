"""Read what difficulty the game's CPU is playing at, in a running MK10, with plain memory reads
(no hooks, nothing written).

The CPU's level is AIDrone's float at +0xd0, 0..19 (AIDrone::SetDifficultyLevel refuses anything over
19.0). A temporary override at +0xd4 wins while it is set (FLT_MAX = not set; AIDrone::GetDifficultyLevel).
Practice's five settings set the level to 2 / 4 / 7 / 10 / 15 for Very Easy .. Very Hard
(PRACTICE_INFO::SetDroneSetting). A fight that SetupAI starts gives each CPU its MissionInfo's level
(MissionInfo+0x2b8 + 4*player), or 3.0 when there is no MissionInfo. The game's own difficulty setting
(0..4) is FG_GAME_INFO+0x19e4. Found 12-11 from the PDB and the disassembly (hamilton/decompile_difficulty.txt
has the Ghidra list).

    python tools/ai_level.py --pid PID [--seconds 5]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mkx.mem import Process  # noqa: E402

GFG_GAME_INFO = 0x1430DBA00          # the FG_GAME_INFO pointer
PLAYER_INFO_AT = 0x1968              # FG_GAME_INFO + 0x1968 + 8 * player -> PLAYER_INFO*
DRONE_AT, DRONE_ID_AT = 0x2D8, 0x2E0  # PLAYER_INFO::GetAIDrone: the object, and the id it must carry at +8
AIDRONE_VTABLE = 0x1425E9F28
LEVEL_AT, OVERRIDE_AT = 0xD0, 0xD4
GAME_DIFFICULTY_AT = 0x19E4
SETTINGS = ["Very Easy", "Easy", "Medium", "Hard", "Very Hard"]
PRACTICE_LEVELS = {2.0: "Very Easy", 4.0: "Easy", 7.0: "Medium", 10.0: "Hard", 15.0: "Very Hard"}


def drone(p: Process, gi: int, player: int) -> dict | None:
    pi = p.u64(gi + PLAYER_INFO_AT + 8 * player)
    if not pi:
        return None
    d = p.u64(pi + DRONE_AT)
    want = p.i32(pi + DRONE_ID_AT)
    if not d or want == -1:
        return None
    have = p.u32(d + 8)
    if have & (1 << 30) or have != (want & 0xFFFFFFFF):
        return None
    level, override = p.f32(d + LEVEL_AT), p.f32(d + OVERRIDE_AT)
    override = None if override > 3.4e38 else override
    return {"drone": hex(d), "aidrone_vtable": p.u64(d) == p.rebase(AIDRONE_VTABLE),
            "level": round(level, 3), "override": None if override is None else round(override, 3),
            "plays_at": round(level if override is None else override, 3)}


def read(p: Process) -> dict:
    gi = p.u64(p.rebase(GFG_GAME_INFO))
    setting = p.i32(gi + GAME_DIFFICULTY_AT)
    out = {"game_setting": f"{setting} ({SETTINGS[setting]})" if 0 <= setting < 5 else setting}
    for player in (0, 1):
        r = drone(p, gi, player)
        if r is not None:
            r["practice_name"] = PRACTICE_LEVELS.get(r["plays_at"], "between Practice's settings")
        out[f"p{player + 1}"] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--seconds", type=float, default=5.0, help="sample twice a second this long; print changes")
    a = ap.parse_args()
    p = Process.attach(pid=a.pid)
    last, t0 = None, time.time()
    while True:
        r = read(p)
        if r != last:
            print(f"[{time.time() - t0:5.1f} s] {r}", flush=True)
            last = r
        if time.time() - t0 >= a.seconds:
            return 0
        time.sleep(0.5)


if __name__ == "__main__":
    raise SystemExit(main())

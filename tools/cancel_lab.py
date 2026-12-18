"""Cancel lab (12-05): how EARLY may a cancel's button land before the
contact of the move it cancels and still fire? (The late edge is
Env.CANCEL_WINDOW.) diag4: route R_aura_b12 (b+1,2 w12 ?30 ~d,b,4) had its
Burner button land 3 frames before the 2's contact once (Burner) and 4 frames
before once (nothing; that time b+1 had hit the opponent out of a jump and
the 2 hit him at height 184).

Plays a route's own steps (mkx.actions.route_steps) frame by frame on a gated
copy (lockstep, delay 0), with the wait before the cancel varied, and reports
per trial: the row the cancelled move made contact (the opponent losing life
after that move started), his height then, the row the cancel's button first
landed, and whether the special came out. --p2-jump K: P2 (Practice EnemyType
2, the copy's second pad) jumps forward K frames after the route starts.
--p2-block stand|crouch: P2 holds block (or down+block) all through each trial,
so the windows on block can be measured (12-05: the hit windows were applied to
block-confirmed cancels too).

    python tools/cancel_lab.py --pid 25800 --slot 1 --string "b+1,2" --cancel "~d,b,4" \
        --special SC_Burner --waits 4,6,8,10,12,14,16 [--dist 120] [--reps 2] [--p2-jump 3]
        [--p2-block stand]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import movedata  # noqa: E402
from mkx.actions import route_steps  # noqa: E402
from mkx.hookpad import HookPad  # noqa: E402
from mkx.mem import Process  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import StateReader  # noqa: E402

SC = "char_scorpion_a"
ATTACK = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)


def name_of(h):
    m = movedata.by_hash(SC, h)
    return (m.get("key") or m.get("func")) if m else (hex(h) if h else "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--string", required=True, help="the route's string, e.g. 'b+1,2'")
    ap.add_argument("--cancel", required=True, help="the cancel token, e.g. '~d,b,4'")
    ap.add_argument("--special", required=True, help="move key prefix that counts, e.g. SC_Burner")
    ap.add_argument("--cancelled", default="", help="key of the move being cancelled (default: the "
                    "last move the string starts)")
    ap.add_argument("--waits", default="4,6,8,10,12,14,16")
    ap.add_argument("--dist", type=float, default=120.0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--p2-jump", type=int, default=-1, help="P2 (second pad, Practice EnemyType 2) "
                    "jumps forward (u+f, 3 frames) this many frames after the route starts (-1: stands)")
    ap.add_argument("--p2-block", choices=("", "stand", "crouch"), default="",
                    help="P2 (second pad) holds block (stand) or down+block (crouch) through each trial")
    a = ap.parse_args()
    proc = Process.attach(pid=a.pid)
    rd = StateReader(proc)
    hp = HookPad(a.slot)
    hp2 = HookPad(a.slot, name=f"mkx_pad_{a.slot}_p2") if a.p2_jump >= 0 or a.p2_block else None
    p2_guard = (Dir.DOWN if a.p2_block == "crouch" else Dir.NONE, Btn.BLOCK) if a.p2_block else (Dir.NONE, Btn.NONE)
    ns = {"reader": lambda: rd, "pad": hp, "ROOT": ROOT, "__name__": "lab", "env_pad": hp,
          "ENV_KW": {"lockstep": True}}
    exec(open(ROOT / "tools" / "lab_core.py", encoding="utf-8").read(), ns)
    lab_env, settle, reset_positions, approach = ns["lab_env"], ns["settle"], ns["reset_positions"], ns["approach"]
    res = defaultdict(list)
    try:
        for rep in range(a.reps):
            for w in [int(x) for x in a.waits.split(",")]:
                steps = route_steps(f"{a.string} w{w} {a.cancel}")
                if hp2 is not None:
                    hp2.set(*p2_guard)
                reset_positions()
                e = lab_env()
                settle(max_frames=300, calm=12)
                approach(a.dist)
                settle(max_frames=120, calm=8)
                e.sync()
                fr = e.facing_right()
                frames = []
                for st in steps:
                    for _ in range(st.frames):
                        frames.append((st.direction(fr), st.buttons))
                cancel_from = sum(st.frames for st in route_steps(f"{a.string} w{w}"))
                frames += [(Dir.NONE, Btn.NONE)] * 70
                p2_f = Dir.LEFT if fr else Dir.RIGHT      # P2's forward: toward the bot
                rows = []
                for k, (d, b) in enumerate(frames):
                    if hp2 is not None:
                        if a.p2_jump >= 0 and a.p2_jump <= k < a.p2_jump + 3:
                            hp2.set(Dir.UP | p2_f, Btn.NONE)
                        else:
                            hp2.set(*p2_guard)
                    hp.set(d, b)
                    hp.ack(e.state.frame)
                    s = e.next_frame()
                    rows.append((int(d), int(b), s.p1.action, s.p1.move_hash, s.p2.life, s.p2.action, s.p2.z,
                                 s.p1.phase))
                hp.set(Dir.NONE, Btn.NONE)
                if hp2 is not None:
                    hp2.set(Dir.NONE, Btn.NONE)
                hp.lockstep(False)
                # moves started
                moves, prev = [], 0
                for i, r in enumerate(rows):
                    if r[3] and r[3] != prev:
                        moves.append((i, name_of(r[3])))
                    prev = r[3]
                # the cancelled move: the last string move started before the cancel's button
                btn = next((i for i in range(cancel_from, len(rows)) if rows[i][1] & ATTACK), None)
                cand = [(i, m) for i, m in moves if btn is not None and i <= btn
                        and not m.startswith(a.special)]
                if a.cancelled:
                    cand = [(i, m) for i, m in cand if m == a.cancelled]
                mv = cand[-1] if cand else None
                contact = None
                if mv is not None:
                    for i in range(mv[0] + 1, len(rows)):
                        if rows[i][4] < rows[i - 1][4] - 1e-6:
                            contact = i
                            break
                hits = [(i, round(rows[i][6])) for i in range(1, len(rows)) if rows[i][4] < rows[i - 1][4] - 1e-6]
                sp = next((i for i, m in moves if m.startswith(a.special)), None)
                rel = None if (btn is None or contact is None) else btn - contact
                guard = ""
                if contact is not None and contact + 1 < len(rows):
                    k2 = (rows[contact + 1][5] >> 8) & 0xFF
                    guard = " BLOCKED" if k2 in (0x4A, 0x4B) else (" hit" if k2 == 0x46 else f" p2 {rows[contact + 1][5]:#x}")
                zc = f" (p2 z {rows[contact][6]:.0f})" if contact is not None else ""
                line = (f"w{w:2d}: cancelled {mv[1] if mv else '?'} @{mv[0] if mv else '?'} contact @{contact}{zc}{guard} "
                        f"button @{btn} (button - contact {rel}) -> "
                        f"{'SPECIAL @' + str(sp) if sp is not None else 'no special'}  hits(row,z) {hits[:4]}  "
                        f"moves {moves[:6]}")
                print(line, flush=True)
                res[w].append((rel, sp is not None, None if contact is None else round(rows[contact][6])))
    finally:
        hp.set(Dir.NONE, Btn.NONE)
        if hp2 is not None:
            hp2.set(Dir.NONE, Btn.NONE)
    print()
    print("summary (wait: button - contact, p2 height at contact -> special?):")
    for w, v in sorted(res.items()):
        print(f"  w{w:2d}: " + ", ".join(
            (f"{rel:+d} z{z} {'YES' if ok else 'no'}" if rel is not None else f"? {'YES' if ok else 'no'}")
            for rel, ok, z in v))


if __name__ == "__main__":
    main()

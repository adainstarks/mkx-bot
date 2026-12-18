"""Punish lab (12-09, question 12): the predictive punish under online settings.

The order for the predictive punish: lab, copies, online. The copies' A/B (slot 1 with it, slot 2 without,
12-07..09) runs lockstep at 8x; online runs on the tick clock at 1x, where a press a frame early lands
inside the blockstun. This puts it there: P2 (Practice EnemyType 2 on the copy's second pad:
tools/jump_to_practice.py --enemy 2 --p2 CHAR) stands at a set gap, does one move, and holds block once
his move is over (a late punish gets blocked, as by a person). The bot holds its guard through the env
(Env.run(guard)); its punish reflexes fire as in a fight: the plain punish after the blockstun
(Env._punish) and, in arm 'predict', the predictive punish from the blockstun (Env._punish_ahead).
Arm 'routes' (12-10, train.py --punish-routes on): the predictive punish with the combo routes tried first
(actions.ROUTE_PUNISH) and highs passed over on his crouching moves (Env.punish_crouch).
The interrupt and press-guard reflexes are left off (they act when the bot is attacking).

--clock tick (default): as online, the copy at 1x (speed 1, every frame drawn), Env tick_clock, no
lockstep, DelayedPad 3 standing in for the online delay, net_delay 3, link_lead 2 (the online runs' meta:
tick_clock, net_delay 3, link_lead 2). --clock lockstep: as the copies (any speed).

P2 moves (--moves): DIR BUTTON, DIR f / b / d / n (toward the bot, away, down, none), BUTTON 1-4:
f4 = f+4, b1 = b+1, d4 = d+4, n3 = 3. Liu Kang: b1 (-8), f4 (-10, low), b2 (-11, overhead);
Tremor: d4 (-11, low), b3 (-11, low), b2 (-11, mid) (block advantage by the move data).

Per trial: his move as the game names it, whether the bot blocked it, which punish went out (ahead /
plain / none: the env's counters) and the ahead log's entry, the frames from the bot's first free
frame after the blockstun to the first frame of its attack (0 = on the first free frame), who was hit
first after the block (clean hits only), the true combo (as tools/jumpin_lab.py), dealt / taken / net
(% of a life bar) over the trial.

    python tools/punish_lab.py --pid 20620 --slot 3 --moves b1,f4,b2 --arms predict,plain --gaps 115,150 --reps 4
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import attack_props, movedata  # noqa: E402
from mkx.actions import action_set, first_hit_reach, high_first, punish_options, whiff_options, with_routes  # noqa: E402
from mkx.cmdfile import put  # noqa: E402
from mkx.hookpad import HookPad  # noqa: E402
from mkx.mem import Process  # noqa: E402
from mkx.pad import Btn, DelayedPad, Dir  # noqa: E402
from mkx.punish_table import PunishTable  # noqa: E402
from mkx.state import StateReader  # noqa: E402

SC, VAR = "char_scorpion_a", "Hellfire"
BLOCKED = (0x4A, 0x4B, 0x08, 0x09, 0x0A, 0x0B)
STUN = (0x4A, 0x4B)
ATTACK = (0x52, 0x53)
BTN = {"1": Btn.FP, "2": Btn.BP, "3": Btn.FK, "4": Btn.BK}


def parse_move(s):
    """P2's program: [(first frame, frames, direction letter, buttons)]. `f4`; a special's directions first (`bf4` =
    b, then f+4; X after it adds block: the EX version); a string's parts joined by + with the frame each goes in
    after @ (`n1+n2@8+n4@18`)."""
    prog, at = [], 2
    for i, part in enumerate(s.split("+")):
        part, _, when = part.partition("@")
        at = int(when) if when else at
        ex = part.endswith("X")
        part = part[:-1] if ex else part
        if len(part) < 2 or part[-1] not in BTN or any(c not in "fbdnBF" for c in part[:-1]):
            raise SystemExit(f"--moves {s!r}: DIR(s) (f/b/d/n, B = down-back, F = down-forward: the second pad"
                             " needs the diagonal, 12-12) and BUTTON (1-4), e.g. f4, bf4, dBb3, n1+n2@8")
        for c in part[:-1] if len(part) > 2 else "":      # a special: each direction alone, then the last one + button
            prog.append((at, 2, c, Btn.NONE))
            at += 2
        prog.append((at, 3, part[-2], BTN[part[-1]]))
        if ex:
            prog.append((at + 1, 3, part[-2], BTN[part[-1]] | Btn.BLOCK))
        at += 4
    return prog


def key_of(fighter):
    m = movedata.by_hash(fighter.name, fighter.move_hash) if fighter.move_hash else None
    return (m or {}).get("key") or (m or {}).get("func") or "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--moves", default="b1,f4,b2", help="P2 moves (see the docstring)")
    ap.add_argument("--arms", default="predict,plain",
                    help="predict (the predictive punish on) / plain (off) / routes (on, with --punish-routes on) / exact "
                         "(Env.punish_exact, 12-11)")
    ap.add_argument("--gaps", default="115,150", help="start gaps (the closest is ~114)")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--clock", choices=("tick", "lockstep"), default="tick")
    ap.add_argument("--tail", type=int, default=70, help="frames after his move is over")
    ap.add_argument("--trace", action="store_true", help="print each trial's frames")
    ap.add_argument("--every", default="", help="FROM:TO, with --trace: print every frame from FROM to TO (frames from the start)")
    ap.add_argument("--out", default="", help="also append the trial lines to this file")
    ap.add_argument("--record", action="store_true", help="print the game's own record of his move next to the one shown")
    ap.add_argument("--lab-hits", action="store_true", help="the exact punish also reads the labs' last hits"
                    " (data/moves/block_lab.json; train.py --exact-lab-hits on)")
    a = ap.parse_args()
    attack_props.LAB_HITS = bool(a.lab_hits)

    proc = Process.attach(pid=a.pid)
    rd = StateReader(proc)
    hp = HookPad(a.slot)
    hp2 = HookPad(a.slot, name=f"mkx_pad_{a.slot}_p2")
    ep = DelayedPad(hp, 3)
    tick = a.clock == "tick"
    if tick:
        hp.lockstep(False)       # a killed bot can leave the copy's gate on
        put(ROOT / "data" / "copies" / f"{a.pid}.cmd", "speed 1.0\n")
        put(ROOT / "data" / "copies" / f"{a.pid}.draw", "every 1\n")
    kw = {"net_delay": 3, "link_lead": 2, "lockstep": not tick, "tick_clock": tick}
    ns = {"reader": lambda: rd, "pad": hp, "ROOT": ROOT, "__name__": "lab", "env_pad": ep, "ENV_KW": kw}
    exec(open(ROOT / "tools" / "lab_core.py", encoding="utf-8").read(), ns)
    lab_env, settle, reset_positions, can_block = ns["lab_env"], ns["settle"], ns["reset_positions"], ns["can_block"]
    macros = action_set(SC, VAR)
    guard = next(m for m in macros if m.name == "guard")
    punishers = punish_options(SC, VAR, macros)
    whiffs = whiff_options(SC, VAR, macros)
    routed = with_routes(SC, VAR, macros, punishers)
    reach = first_hit_reach(SC, VAR, [m.name for m, _, _ in whiffs + routed])
    highs = high_first(SC, VAR, [m.name for m, _, _ in whiffs + routed])
    table = PunishTable(SC, VAR, macros)
    print("punishers:", [(m.name, s, r) for m, s, r in punishers], flush=True)
    moves = [(s, parse_move(s)) for s in a.moves.split(",")]
    arms = a.arms.split(",")
    for arm in arms:
        if arm not in ("predict", "plain", "routes", "exact"):
            raise SystemExit(f"--arms {arm!r}: predict, plain, routes or exact")
    out_f = open(a.out, "a", encoding="utf-8") if a.out else None

    def space(e, dist, tol=6, max_frames=400):
        for _ in range(max_frames):
            s = e.state
            gap = abs(s.p1.y - s.p2.y)
            if abs(gap - dist) <= tol:
                break
            fwd, back = (Dir.RIGHT, Dir.LEFT) if e.facing_right() else (Dir.LEFT, Dir.RIGHT)
            hp.set(fwd if gap > dist else back, Btn.NONE)
            e.next_frame()
        hp.set(Dir.NONE, Btn.NONE)
        for _ in range(8):
            e.next_frame()
        return abs(e.state.p1.y - e.state.p2.y)

    results = []
    try:
        for label, prog in moves:
            prog_end = max(t + n for t, n, _, _ in prog)
            for arm in arms:
                for dist in [float(x) for x in a.gaps.split(",")]:
                    for rep in range(a.reps):
                        hp2.set(Dir.NONE, Btn.NONE)
                        reset_positions()
                        e = lab_env()
                        e.variation = VAR
                        e.punishers = routed if arm == "routes" else punishers
                        e.whiff_punishers, e.first_reach = whiffs, reach
                        e.punish_crouch, e.high_first = arm == "routes", highs
                        e.free_punish = True
                        e.predict_punish = arm in ("predict", "routes")
                        e.punish_exact, e.punish_table = arm == "exact", table if arm == "exact" else None
                        e.antiair, e.aa_box = None, False
                        settle(max_frames=400, calm=12)
                        gap0 = space(e, dist)
                        e.sync()
                        fr0 = e.state.frame
                        p0, a0, l0 = e.punishes, e.ahead_punishes + e.exact_punishes, len(e.ahead_log)
                        x0 = len(e.exact_log)
                        cs0, w0 = e.crouch_skips, e.whiff_punishes
                        st = {"att": None, "over": None, "his_key": None, "rc": []}
                        if a.record and e._sensory is None:
                            e._sensory = e._new_sensory()
                        rows = []

                        def watch(s, d, b):
                            k = s.frame - fr0
                            me, him = s.p1, s.p2
                            toward = Dir.LEFT if him.y > me.y else Dir.RIGHT
                            away = Dir.RIGHT if toward == Dir.LEFT else Dir.LEFT
                            hk = (him.action >> 8) & 0xFF
                            on = [(c, b_) for t, nf, c, b_ in prog if t <= k < t + nf]
                            if on:
                                c, b_ = on[-1]
                                hp2.set({"f": toward, "b": away, "d": Dir.DOWN, "n": Dir.NONE,
                                         "B": Dir.DOWN | away, "F": Dir.DOWN | toward}[c], b_)
                            elif k <= prog_end:
                                hp2.set(Dir.NONE, Btn.NONE)
                            if a.record:
                                rc = e._sensory.recovery(1, s.frame) if e._sensory else None
                                st["rc"].append((k, None if rc is None else (
                                    hex(int(rc.move)), rc.started - fr0, rc.reached,
                                    None if rc.reached_tick is None else rc.reached_tick - fr0,
                                    None if rc.props is None else (rc.props.start, rc.props.end, rc.props.miss, rc.props.hit,
                                                                   rc.props.block, rc.props.victim_block)),
                                    key_of(him), hex(him.move_hash), hex(him.action), him.phase, round(him.z)))
                            if st["att"] is None and hk in ATTACK:
                                st["att"], st["his_key"] = k, key_of(him)
                            if st["att"] is not None and st["over"] is None and k > prog_end and hk not in ATTACK:
                                st["over"] = k
                                hp2.set(Dir.NONE, Btn.BLOCK)
                            rows.append((k, me.action, key_of(me), him.action, key_of(him), me.life, him.life,
                                         bool(can_block(1)), round(abs(him.y - me.y)), d, b,
                                         me.phase, him.phase, round(me.y, 1), round(him.y, 1)))

                        getattr(ep, "reset", lambda: None)()
                        while True:
                            k = e.state.frame - fr0
                            if k > 420:
                                break
                            if st["over"] is not None and k >= st["over"] + a.tail:
                                break
                            if st["att"] is None and k > 40:
                                break                     # his move never came out
                            e.run(guard, on_frame=watch)
                        hp2.set(Dir.NONE, Btn.NONE)
                        hp.set(Dir.NONE, Btn.NONE)

                        n = len(rows)

                        def contacts(li, ki):
                            out, prev = [], rows[0][li] if rows else 1.0
                            for j, r in enumerate(rows):
                                if r[li] < prev - 1e-4:
                                    blk = any((rows[m][ki] >> 8) & 0xFF in BLOCKED for m in range(j, min(j + 3, n)))
                                    out.append((j, blk, round(100 * (prev - r[li]), 2)))
                                prev = min(prev, r[li])
                            return out

                        bk = [(r[1] >> 8) & 0xFF for r in rows]
                        j_stun = next((j for j in range(n) if bk[j] in STUN), None)
                        # free: past the blockstun and the one-frame 0x46 a chip shows (12-09: b+1's 2nd hit)
                        j_free = next((j for j in range(j_stun, n) if bk[j] not in STUN + (0x46, 0x42)), None) if j_stun is not None else None
                        j_att = next((j for j in range(j_stun, n) if bk[j] in ATTACK), None) if j_stun is not None else None
                        on_him, on_bot = contacts(6, 3), contacts(5, 1)
                        hit_before = next((c for c in on_bot if not c[1] and (j_stun is None or c[0] <= j_stun)), None)
                        blocked = j_stun is not None and hit_before is None
                        after = j_stun if j_stun is not None else 0
                        ch = next((c for c in on_him if not c[1] and c[0] > after), None)
                        cb = next((c for c in on_bot if not c[1] and c[0] > after), None)
                        if ch and cb and abs(ch[0] - cb[0]) <= 2:
                            first = "trade"
                        elif ch and (not cb or ch[0] < cb[0]):
                            first = "bot"
                        elif cb:
                            first = "him"
                        else:
                            first = "none"
                        combo = 0.0
                        if ch is not None:
                            j0, j = ch[0], ch[0] + 1
                            while j < n and (not rows[j][7] or rows[j][6] < rows[j - 1][6] - 1e-4):
                                j += 1
                            combo = round(100 * (rows[j0 - 1][6] - rows[min(j, n) - 1][6]), 1) if j0 > 0 else 0.0
                        dealt = round(100 * (rows[0][6] - min(r[6] for r in rows)), 1) if rows else 0.0
                        taken = round(100 * (rows[0][5] - min(r[5] for r in rows)), 1) if rows else 0.0
                        ahead = e.ahead_punishes + e.exact_punishes - a0
                        plain = e.punishes - p0 - ahead
                        res = {"move": label, "his_key": st["his_key"], "arm": arm, "clock": a.clock, "dist": dist,
                               "gap0": round(gap0), "rep": rep, "blocked": blocked,
                               "stun_k": rows[j_stun][0] if j_stun is not None else None,
                               "free_k": rows[j_free][0] if j_free is not None else None,
                               "att_k": rows[j_att][0] if j_att is not None else None,
                               "lag": (rows[j_att][0] - rows[j_free][0]) if (j_att is not None and j_free is not None) else None,
                               "bot_move": rows[j_att][2] if j_att is not None else None,
                               "gap_free": rows[j_free][8] if j_free is not None else None,
                               "punish": "ahead" if ahead else ("plain" if plain else "none"),
                               "macro": e.last_punish if (ahead or plain) else None,
                               "crouch_skips": e.crouch_skips - cs0,
                               "whiff": e.whiff_punishes - w0, "whiff_macro": e.last_whiff if e.whiff_punishes > w0 else None,
                               "ahead_log": [[hex(x[0]) if isinstance(x[0], int) else x[0], *x[1:]] for x in e.ahead_log[l0:]][:2],
                               "exact_log": [[hex(x[0]) if isinstance(x[0], int) else x[0], *x[1:]] for x in e.exact_log[x0:]][:4],
                               "first": first, "combo": combo, "dealt": dealt, "taken": taken,
                               "net": round(dealt - taken, 1),
                               "hits_on_him": [(rows[c[0]][0], "B" if c[1] else "H", rows[c[0]][2], c[2]) for c in on_him][:8],
                               "hits_on_bot": [(rows[c[0]][0], "B" if c[1] else "H", rows[c[0]][4], c[2]) for c in on_bot][:6]}
                        results.append(res)
                        line = json.dumps(res)
                        print(line, flush=True)
                        if out_f:
                            out_f.write(line + "\n")
                            out_f.flush()
                        if a.record:
                            prev = None
                            for k, rc, kn, hh, ac, ph, zz in st["rc"]:
                                if (rc, kn, ac, ph) != prev:
                                    print(f"   rec {k:+4d} {rc} | shown {kn} {hh} {ac} ph {ph} z {zz}")
                                prev = (rc, kn, ac, ph)
                        if a.trace:
                            prevk = None
                            lo, _, hi = a.every.partition(":")
                            for r in rows:
                                if a.every and int(lo) <= r[0] <= int(hi):
                                    print(f"   {r[0]:+4d} p1 {r[1]:#07x} ph {r[11]} {r[2]:16s} y {r[13]:7.1f} | p2 {r[3]:#07x} ph {r[12]} "
                                          f"{r[4]:16s} y {r[14]:7.1f} gap {r[8]:4d} life {r[5]:.3f}/{r[6]:.3f} cb {int(r[7])} | pad {r[9]}/{r[10]}")
                                    prevk = None
                                    continue
                                key = (r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[9], r[10])   # life changes print too
                                if key != prevk:
                                    print(f"   {r[0]:+4d} p1 {r[1]:#07x} {r[2]:20s} | p2 {r[3]:#07x} {r[4]:20s} "
                                          f"gap {r[8]:4d} life {r[5]:.3f}/{r[6]:.3f} cb {int(r[7])} | pad {r[9]}/{r[10]}")
                                prevk = key
    finally:
        hp.set(Dir.NONE, Btn.NONE)
        hp2.set(Dir.NONE, Btn.NONE)
        if out_f:
            out_f.close()

    print("\nsummary (move, arm, start gap): trials | blocked | punish ahead / plain / none | lag from free "
          "(median, range) | first bot / him / trade / none | mean true combo when the bot hit first | "
          "mean dealt, taken, net")
    g = defaultdict(list)
    for r in results:
        g[(r["move"], r["arm"], r["dist"])].append(r)
    for (mv, arm, dist), rs in g.items():
        bl = [r for r in rs if r["blocked"]]
        lags = [r["lag"] for r in bl if r["lag"] is not None]
        fb = [r for r in bl if r["first"] == "bot"]
        cnt = {w: sum(r["first"] == w for r in bl) for w in ("bot", "him", "trade", "none")}
        pun = {w: sum(r["punish"] == w for r in bl) for w in ("ahead", "plain", "none")}
        lag_s = f"{statistics.median(lags):+.0f} ({min(lags):+d}..{max(lags):+d})" if lags else "-"
        print(f"  {mv:3s} {arm:8s} {dist:4.0f}: {len(rs)} | {len(bl)} | {pun['ahead']} / {pun['plain']} / {pun['none']} | "
              f"{lag_s:14s} | {cnt['bot']} / {cnt['him']} / {cnt['trade']} / {cnt['none']} | "
              f"{sum(r['combo'] for r in fb) / max(len(fb), 1):5.1f} | "
              f"{sum(r['dealt'] for r in bl) / max(len(bl), 1):5.1f} {sum(r['taken'] for r in bl) / max(len(bl), 1):5.1f} "
              f"{sum(r['net'] for r in bl) / max(len(bl), 1):+5.1f} | "
              + " ".join(f"{k} x{v}" for k, v in sorted(
                  defaultdict(int, {m: sum(r["macro"] == m for r in bl) for m in {r["macro"] for r in bl if r["macro"]}}).items()))
              + (f" | highs passed over {sum(r['crouch_skips'] > 0 for r in bl)}" if arm == "routes" else ""))
        wh = [r for r in rs if not r["blocked"] and r.get("whiff")]
        if wh:
            print(f"      not blocked: whiff punishes {len(wh)}: "
                  + " ".join(f"{m} x{sum(r['whiff_macro'] == m for r in wh)}" for m in sorted({r['whiff_macro'] for r in wh}))
                  + f" | first bot {sum(r['first'] == 'bot' for r in wh)}, true combo "
                  f"{sum(r['combo'] for r in wh if r['first'] == 'bot') / max(sum(r['first'] == 'bot' for r in wh), 1):.1f}"
                  + (f" | highs passed over {sum(r['crouch_skips'] > 0 for r in wh)}" if arm == "routes" else ""))


if __name__ == "__main__":
    main()

"""Checks for the zoner (mkx/zoner.py, train.py --p2-zoner on): its Full Auto Jacqui moves, what it does by
distance and by what the bot is doing, its facing, its guard, EX only with meter, and the copies' '@zoner' spec.

    python tools/test_1217_zoner.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.torment import B_, D_, F_  # noqa: E402
from mkx.zoner import ZonerDriver  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(': ' + str(info)) if info else ''}")
    if not ok:
        FAILS.append(name)


class Pad:
    def __init__(self):
        self.log = []

    def set(self, d, b):
        self.log.append((d, b))


def fighter(y, action=0x2000, meter=0.0, airborne=False, hit_height="", move_hash=0, name="char_scorpion_a",
            phase=None):
    return SimpleNamespace(y=y, action=action, meter=meter, airborne=airborne, hit_height=hit_height,
                           move_hash=move_hash, name=name, phase=phase)


def state(frame, bot, him):
    return SimpleNamespace(frame=frame, p1=bot, p2=him)


def run(z, frames, bot_y, him_y, **bot_kw):
    """Play frames frames with the bot and him standing still; the pad's (dir, btn) per frame."""
    pad = z.pad
    pad.log = []
    f0 = (z.frame_no or 1000) + 1
    for i in range(frames):
        z.frame(state(f0 + i, fighter(bot_y, **bot_kw), fighter(him_y, meter=z._meter)))
    return list(pad.log)


def new(seed=1, meter=0.0):
    z = ZonerDriver(Pad(), "char_jaxjr_a", "Full Auto", me=1, seed=seed)
    z._meter = meter
    return z


# 1. the style: every move built, the specials' buttons in place
z = new()
names = set(z.moves)
check("Full Auto Jacqui's moves", {"Hand Cannon", "Low Rocket", "Up Rocket", "backdash", "Rising Steel"} <= names, sorted(names))
hc = next(f for w, n, f, ex in z.style["far"] if n == "Hand Cannon")
check("Hand Cannon presses back punch (2) after a down-forward roll",
      any(b & int(Btn.BP) for _, b in hc) and hc[0][0] & D_ and any(d & F_ for d, _ in hc), hc[:8])
from mkx.zoner import _special  # noqa: E402
lrh = _special("d,b,3", hold=18)     # v3 has no held rocket in its style; the helper still builds one
check("Low Rocket held keeps front kick (3) down 18 frames", sum(1 for _, b in lrh if b & int(Btn.FK)) == 18,
      sum(1 for _, b in lrh if b & int(Btn.FK)))
exh = next(f for w, n, f, ex in z.style["far"] if n == "EX Hand Cannon")
check("EX Hand Cannon adds block to the press", any((b & int(Btn.BP)) and (b & int(Btn.BLOCK)) for _, b in exh))
hch = _special("d,f,2", hold=150)    # v5 has no held gun in its style; the helper still builds one
check("Hand Cannon held 150 keeps back punch (2) down 150 frames", sum(1 for _, b in hch if b & int(Btn.BP)) == 150,
      sum(1 for _, b in hch if b & int(Btn.BP)))
far_w = {n: w for w, n, f, ex in z.style["far"]}
check("v5: from range the tapped gun is 3 in 4 or more, no held gun", far_w.get("Hand Cannon", 0) / sum(far_w.values())
      >= 0.75 and not any("held" in n for n in far_w), far_w)
check("v5: no Low Rocket at mid range", "Low Rocket" not in {n for w, n, f, ex in z.style["mid"]})
check("v5: chained 0-3 frames apart", ZonerDriver.WAIT == (0, 3), ZonerDriver.WAIT)
try:
    ZonerDriver(Pad(), "char_kitana_a", "Mournful", me=1)
    check("no style: a clear stop", False)
except SystemExit as e:
    check("no style: a clear stop", "no style" in str(e), e)

# 2. by distance: far fires, mid mixes, close gets out or pokes
for gap, why, allowed in ((420, "far", {"Hand Cannon", "Hand Cannon held 60", "Hand Cannon held 150", "Low Rocket",
                                         "Up Rocket", "walk back"}),
                          (180, "mid", {"Low Rocket", "Hand Cannon", "backdash", "walk back", "Up Rocket"}),
                          (100, "close", {"block", "backdash", "d+1", "1,1"})):
    got = []
    for sd in range(40):
        z = new(seed=sd)
        run(z, 1, 0.0, float(gap))
        got += [e["name"] for e in z.events]
    check(f"gap {gap}: {why} moves only", set(got) <= allowed and len(got) == 40, sorted(set(got)))
z = new(seed=3)
got = set()
for sd in range(60):
    z = new(seed=sd)
    run(z, 1, 0.0, 60.0)
    got |= {e["name"] for e in z.events}
check("throws only from close (60 away)", "throw" in got, sorted(got))
got = set()
for sd in range(60):
    z = new(seed=sd)
    run(z, 1, 0.0, 100.0)
    got |= {e["name"] for e in z.events}
check("no throw from 100 away", "throw" not in got, sorted(got))

# 3. EX only with meter
ex_none = set()
for sd in range(200):
    z = new(seed=sd, meter=0.1)
    run(z, 1, 0.0, 420.0)
    ex_none |= {e["name"] for e in z.events}
ex_some = set()
for sd in range(200):
    z = new(seed=sd, meter=1.0)
    run(z, 1, 0.0, 420.0)
    ex_some |= {e["name"] for e in z.events}
check("no EX without meter", not ({"EX Hand Cannon", "Rocket Crater"} & ex_none), sorted(ex_none))
check("EX with a full meter", {"EX Hand Cannon", "Rocket Crater"} <= ex_some, sorted(ex_some))

# 4. the bot jumps: Rising Steel or block near, Up Rocket / Hand Cannon / walk back far
near, far = set(), set()
for sd in range(40):
    z = new(seed=sd)
    run(z, 1, 0.0, 120.0, airborne=True)
    near |= {e["why"] + ":" + e["name"] for e in z.events}
    z = new(seed=sd)
    run(z, 1, 0.0, 400.0, airborne=True)
    far |= {e["why"] + ":" + e["name"] for e in z.events}
check("a near jump: Rising Steel or block", near <= {"air_near:Rising Steel", "air_near:block"} and near, sorted(near))
check("a far jump: Up Rocket, Hand Cannon or walk back", far <= {"air_far:Up Rocket", "air_far:Hand Cannon",
                                                               "air_far:walk back"} and "air_far:Up Rocket" in far, sorted(far))

# 5. the bot attacks close: block held (crouching, standing only against an overhead), nothing started
from mkx.state import PHASE_ACTIVE, PHASE_RECOVERY, PHASE_STARTUP  # noqa: E402
z = new()
log = run(z, 5, 0.0, 120.0, action=0x5200, hit_height="mid", phase=PHASE_STARTUP)
check("crouch guard against a close mid", all(b == Btn.BLOCK and d == Dir.DOWN for d, b in log) and not z.events, log)
z = new()
log = run(z, 5, 0.0, 120.0, action=0x5200, hit_height="low", phase=PHASE_ACTIVE)
check("crouch guard against a low", all(b == Btn.BLOCK and d == Dir.DOWN for d, b in log), log)
z = new()
log = run(z, 5, 0.0, 120.0, action=0x5200, hit_height="overhead", phase=PHASE_STARTUP)
check("stand guard against an overhead", all(b == Btn.BLOCK and d == Dir.NONE for d, b in log), log)
z = new()
log = run(z, 2, 0.0, 400.0, action=0x5200, hit_height="mid")
check("a far attack does not stop the fire", len(z.events) == 1, z.events)

# 6. facing: back is away from the bot on either side
for him_y, away in ((300.0, Dir.RIGHT), (-300.0, Dir.LEFT)):
    z = new(seed=5)
    z.wait = 3
    log = run(z, 2, 0.0, him_y)
    check(f"walks back away from the bot (he at {him_y:+.0f})", log[0][0] == away, log)

# 7. blockstun keeps the guard; hit / knockdown ends the plan
z = new()
log = run(z, 3, 0.0, 300.0)
pad = z.pad
pad.log = []
f = z.frame_no
for i in range(3):
    z.frame(state(f + 1 + i, fighter(0.0), fighter(300.0, action=0x4600)))
check("hit ends the plan", z.plan is None)
pad.log = []
z.frame(state(f + 10, fighter(0.0, hit_height="low"), fighter(300.0, action=0x4A00)))
check("blockstun holds the guard", pad.log[-1][1] == Btn.BLOCK, pad.log[-1])

# 8. a new round (frame jump) resets
z = new()
run(z, 2, 0.0, 400.0)
z.frame(state(z.frame_no + 500, fighter(0.0), fighter(400.0)))
check("a frame jump starts over", z.k <= 1, z.k)

# 9. spam: from range it starts again within WAIT frames of finishing
z = new(seed=11)
run(z, 600, 0.0, 450.0)
starts = [e["frame"] for e in z.events]
check("fires again and again from range (10 s)", len(starts) >= 6, len(starts))


# 11. v2: answers to the bot's specials, 10 frames after they start
from mkx import movedata  # noqa: E402
SCH = movedata._hashes("char_scorpion_a")
TELE = next(h for h, e in SCH.items() if e.get("func") == "pFuncTeleport")
SPEAR = next(h for h, e in SCH.items() if e.get("key") == "SC_Spear")
HF = next(h for h, e in SCH.items() if e.get("key") == "SC_HellFire_TRAIT2")
for nm, hsh, want in (("teleport", TELE, (Dir.NONE, Btn.BLOCK)), ("spear", SPEAR, (Dir.DOWN, Btn.BLOCK))):
    z = new()
    z.wait = 60
    log = run(z, 50, 0.0, 400.0, move_hash=hsh)
    check(f"{nm}: no answer before 10 frames", all(x != want for x in log[:10]), log[:10])
    check(f"{nm}: answered from frame 10 to its end", all(x == want for x in log[10:46]), log[10:46])
z = new()
z.wait = 60
log = run(z, 40, 0.0, 400.0, move_hash=HF)
hfs = [e for e in z.events if e["why"] == "hellfire"]
check("Hell Fire: one backdash, at frame 10", len(hfs) == 1 and hfs[0]["name"] == "backdash"
      and hfs[0]["frame"] - (z.frame_no - 39) == 10, z.events)
BURNER = next(h for h, e in SCH.items() if e.get("key") == "SC_Burner_TRAIT2")
z = new()
z.wait = 60
log = run(z, 40, 0.0, 400.0, move_hash=BURNER)
hfs = [e for e in z.events if e["why"] == "hellfire"]
check("v5.1: the Flame Aura (SC_Burner_TRAIT2) is not taken for Hell Fire: no answer", not hfs, z.events)

# 12. v3: punish the bot's attack in its recovery close by; its start-up is guarded, not punished
got = set()
for sd in range(30):
    z = new(seed=sd)
    f = 5000
    z.frame(state(f, fighter(0.0, action=0x5200, phase=PHASE_ACTIVE), fighter(60.0, action=0x4A00)))
    z.frame(state(f + 1, fighter(0.0, action=0x5300, phase=PHASE_RECOVERY), fighter(60.0)))
    got |= {(e["why"], e["name"]) for e in z.events}
check("punish a recovery (60 away): 1,1,4 or throw", got <= {("punish", "1,1,4"), ("punish", "throw")}
      and ("punish", "1,1,4") in got and ("punish", "throw") in got, sorted(got))
got = set()
for sd in range(30):
    z = new(seed=sd)
    f = 5000
    z.frame(state(f, fighter(0.0, action=0x5300, phase=PHASE_RECOVERY), fighter(140.0, action=0x4A00)))
    z.frame(state(f + 1, fighter(0.0, action=0x5300, phase=PHASE_RECOVERY), fighter(140.0)))
    got |= {(e["why"], e["name"]) for e in z.events}
check("punish from 140 away: no throw", got == {("punish", "1,1,4")}, sorted(got))
z = new()
f = 5000
z.frame(state(f, fighter(0.0, action=0x5200, phase=PHASE_ACTIVE), fighter(60.0, action=0x4A00)))
z.frame(state(f + 1, fighter(0.0, action=0x5200, phase=PHASE_STARTUP, hit_height="mid"), fighter(60.0)))
check("the bot's next attack starting (a +2 string): guard, no punish", not z.events
      and z.pad.log[-1] == (Dir.DOWN, Btn.BLOCK), (z.events, z.pad.log[-1:]))
z = new(seed=4)
z.frame(state(6000, fighter(0.0, action=0x2000), fighter(100.0)))
check("the bot free close by: she starts something of her own", len(z.events) == 1
      and z.events[0]["why"] == "close", z.events)

# 13. v2: a teleport cuts a walk back short
z = new()
z._start(SimpleNamespace(frame=7000), "mid", "walk back", [(B_, 0)] * 40, 200.0)
z.frame_no = 7000
log = run(z, 20, 0.0, 200.0, move_hash=TELE)
check("a walk back gives way to the teleport guard", log[-1] == (Dir.NONE, Btn.BLOCK) and z.plan is None, log[-3:])


# 11. v6: after a gun, READ_WAIT of the time she waits READ_FRAMES, and a teleport seen then gets her standing guard
check("v6 read off by default", ZonerDriver.READ_WAIT == 0.0)


def gun_end(read, name="Hand Cannon", seed=3):
    z = new(seed=seed)
    z.READ_WAIT = read
    z._start(SimpleNamespace(frame=8000), "far", name, [(0, 0)] * 3, 400.0)
    z.frame_no = 8000
    run(z, 3, 0.0, 400.0)                 # the plan's last 2 frames, then it ends
    return z


z = gun_end(1.0)
check("v6 read 1.0: after a gun she waits 10-25 frames", z.plan is None and 10 <= z.wait <= 25 and z.reads == 1,
      (z.plan, z.wait, z.reads))
z = gun_end(0.0)
check("v6 read 0: after a gun 0-3 frames (v5)", z.plan is None and 0 <= z.wait <= 3 and z.reads == 0, (z.wait, z.reads))
z = gun_end(1.0, name="Low Rocket")
check("v6 read 1.0: after a rocket 0-3 frames", 0 <= z.wait <= 3 and z.reads == 0, (z.wait, z.reads))
z = gun_end(1.0)
log = run(z, 14, 0.0, 400.0, move_hash=TELE)
check("v6: waiting after her gun, the bot's teleport gets her standing guard and no new shot",
      log[-1] == (Dir.NONE, Btn.BLOCK) and len(z.events) == 1, (log[-4:], z.events))
z = gun_end(0.0)
log = run(z, 14, 0.0, 400.0, move_hash=TELE)
check("v5 (read 0): she fires again before she sees the teleport", len(z.events) == 2 and z.events[-1]["why"] == "far",
      z.events)
check("v6 stats count the reads", gun_end(1.0).stats()["reads"] == 1)

# 10. the copies' spec (split_opp alone: tools/train_copies.py imports Windows-only parts)
import ast  # noqa: E402
_src = (Path(__file__).resolve().parents[1] / "tools" / "train_copies.py").read_text(encoding="utf-8")
_fn = next(n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name == "split_opp")
_ns: dict = {}
exec(compile(ast.Module(body=[_fn], type_ignores=[]), "split_opp", "exec"), _ns)
split_opp = _ns["split_opp"]
check("'@zoner' spec", split_opp("char_jaxjr_a:2@zoner", 4) == ("char_jaxjr_a:2", -5),
      split_opp("char_jaxjr_a:2@zoner", 4))

print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)

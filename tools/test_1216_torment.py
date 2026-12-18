"""12-16 tormentor (mkx/torment.py; train.py --p2-torment on; train_copies '@torment'). Run with the torch venv:
python tools/test_1216_torment.py"""
import os as _os
import sys as _sys
from types import SimpleNamespace as _NS
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_sys.path.insert(0, _os.path.join(_ROOT, "tools"))
_os.chdir(_ROOT)
from mkx import movedata, torment  # noqa: E402
from mkx.actions import SPECIALS  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402

FAILS = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


class FakePad:
    def __init__(self):
        self.log = []

    def set(self, d=Dir.NONE, b=Btn.NONE):
        self.log.append((d, b))

    def release(self):
        pass


# the hand-made Bo' Rai Cho specials (tried on both pads 12-15) and the generic builder give the same frames
bor = {m.name: m for m in SPECIALS["char_boraichodlc_a"]}
same = all(torment.frames_of(torment.special_steps(inp), True) == torment.frames_of(bor[n].steps, True)
           for n, inp in (("tumble_kicks", "d,b,3"), ("ex_tumble_kicks", "d,b,3+bl"), ("belly_bash", "b,f,4"),
                          ("gas", "d,b,4")))
check("generic specials = the lab-tried Bo' Rai Cho macros on the second pad (d,b,3 / d,b,3+bl / b,f,4 / d,b,4)", same)
st = torment.frames_of(torment.special_steps("d,d,4"), True)
check("d,d,4: down, neutral, down, then down+4", [x[0] for x in st[:6]] == [2, 2, 0, 0, 2, 2] and st[-3] == (2, int(Btn.BK)))
st = torment.frames_of(torment.special_steps("d,f,4,f"), True)
check("d,f,4,f (God Ray - Far): the button, then forward after it", (4, int(Btn.BK)) in st and st.index((4, int(Btn.BK))) < len(st) - 3
      and st[st.index((4, int(Btn.BK))) + 3][0] == 4)
check("an input with an unknown token is left out", torment.special_steps("d,x,1") is None)

for ch, var in (("char_johnnycage_a", "Stunt Double"), ("char_scorpion_a", "Ninjitsu"), ("char_kunglaojr_a", "Bojutsu"),
                ("char_goro_a", "Dragon King"), ("char_boraichodlc_a", "Dragon Breath"), ("char_kitana_a", "Mournful")):
    ms = torment.build_moves(ch, var, 95.0, (150.0, 240.0))
    names = {m["name"] for m in ms}
    kinds = {m["kind"] for m in ms}
    lows, ovs = movedata.lows_and_overheads(ch, var)
    have = {m["name"].split(" (")[-1].rstrip(")") if m["kind"] != "string" else m["name"] for m in ms}
    miss = sorted(o for o in ovs if o not in have and o.split(",")[0] not in ("xray",))
    check(f"{ch} {var}: {len(ms)} attacks, strings + specials + jump-ins; overheads of the move list missing: {miss}",
          {"string", "special", "jump"} <= kinds and not miss)
sd = torment.build_moves("char_johnnycage_a", "Stunt Double", 95.0, (150.0, 240.0))
check("Stunt Double has Shadow Dropkick (d,b,1+bl) and Rising Shadow (d,b,1)",
      any("d,b,1+bl" in m["name"] for m in sd) and any(m["name"].endswith("(d,b,1)") for m in sd))
_ninj = torment.build_moves("char_scorpion_a", "Ninjitsu", 95.0, (150.0, 240.0))
check("Ninjitsu's f+2 (the sword overhead, mid in the move list) is in, as an overhead (the late table)",
      any(m["name"] == "f+2" and m["level"] == "overhead" for m in _ninj))


_jc = torment.build_moves("char_johnnycage_a", "Stunt Double", 95.0, (150.0, 240.0))
_jn = {m["name"] for m in _jc if m["kind"] == "jump"}
check("forward jump-ins at four timings (+9 +15 deep +27 +33), every button",
      all(f"jump-in {b} at +{w}" in _jn for b in "1234" for w in (9, 15, 27, 33)))
check("neutral jumps at four timings (+7 +13 +19 +25), every button",
      all(f"neutral jump {b} at +{w}" in _jn for b in "1234" for w in (7, 13, 19, 25)))
check("back jumps at +5 +11, every button, from close",
      all(f"back jump {b} at +{w}" in _jn for b in "1234" for w in (5, 11))
      and all(m["gap"] == (0.0, 95.0) for m in _jc if m["name"].startswith("back jump")))
_bj = [m for m in _jc if m["name"] == "back jump 1 at +5"][0]["frames"]
check("a back jump starts up + away (up 1 | back 8) for 3 frames, then the button at +5",
      [x[0] for x in _bj[:3]] == [9, 9, 9] and _bj[5][1] != 0 and all(x[1] == 0 for x in _bj[:5]))
_dj = [m for m in _jc if m["name"] == "jump-in 1 at +27"][0]["frames"]
check("a deep jump-in: up + towards 3 frames, nothing to +27, then 1", [x[0] for x in _dj[:3]] == [5, 5, 5]
      and all(x == (0, 0) for x in _dj[3:27]) and _dj[27][1] != 0)
_tj = torment.TormentDriver(FakePad(), "char_johnnycage_a", "Stunt Double", me=1, seed=3, only="jumps")
check("--torment-only jumps: only jump attacks and air specials, all of them",
      {m["kind"] for m in _tj.moves} <= {"jump", "air special"} and len([m for m in _tj.moves if m["kind"] == "jump"]) == 40)
check("the default keeps everything but the throws", len(torment.TormentDriver(FakePad(), "char_johnnycage_a", "Stunt Double", seed=3).moves)
      == len([m for m in _jc if m["kind"] != "throw"]) and all(m["kind"] != "throw" for m in
      torment.TormentDriver(FakePad(), "char_johnnycage_a", "Stunt Double", seed=3).moves))
_tt = torment.TormentDriver(FakePad(), "char_johnnycage_a", "Stunt Double", me=1, seed=3, only="throws")
_th = {m["name"]: m for m in _tt.moves}
check("--torment-only throws: the six throws only (plain, forward, back, three tick throws), from 70 or closer",
      len(_tt.moves) == 6 and {m["kind"] for m in _tt.moves} == {"throw"} and all(m["gap"] == (0.0, 70.0) for m in _tt.moves))
_fth = _th["forward throw (f+th)"]["frames"]
_tk = _th["tick throw (1, f+th)"]["frames"]
check("forward throw: towards (4) + throw button on its first frame; tick throw: 1 first, the throw 12 frames later",
      _fth[0] == (4, int(Btn.THROW)) and _tk[0][1] == int(Btn.FP) and _tk[12] == (4, int(Btn.THROW)))
print("   ", _fth[:3], _tk[:14])


def state(fr, him_y, bot_y, him_act=0x0A01, me=1):
    him = _NS(action=him_act, y=him_y, z=0.0)
    bot = _NS(action=0x0A01, y=bot_y, z=0.0)
    return _NS(frame=fr, p1=bot if me == 1 else him, p2=him if me == 1 else bot)


pad = FakePad()
t = torment.TormentDriver(pad, "char_johnnycage_a", "Stunt Double", me=1, seed=1)
t.WAIT = (0, 0)
t.deck = [dict(m) for m in t.moves if m["name"] == "f+2"]
t.FAR_SHARE = 0.0
t.frame(state(100, 600.0, 300.0))                 # he is on the right, 300 away: walk in = LEFT
check("far: walks towards the bot (left when he is on the right)", pad.log[-1][0] == Dir.LEFT)
for i in range(1, 5):
    t.frame(state(100 + i, 600.0 - 20 * i, 300.0))
t.frame(state(105, 390.0, 300.0))               # 90 away: in range, f+2 starts
check("in range: the move starts (forward + 2 pressed)", pad.log[-1] == (Dir.LEFT, Btn.BP) and t.plan is not None)
n0 = len(t.events)
t.frame(state(106, 390.0, 300.0, him_act=0x4600))  # he is hit: the plan is dropped
check("hit: the plan is dropped, nothing pressed", t.plan is None and pad.log[-1] == (Dir.NONE, Btn.NONE) and n0 == 1)
t2 = torment.TormentDriver(FakePad(), "char_johnnycage_a", "Stunt Double", me=0, seed=2)
t2.WAIT = (0, 0)
t2.deck = [dict(m) for m in t2.moves if m["kind"] == "jump"][:1]
t2.frame(state(10, 100.0, 180.0, me=0))           # bot P2 on the right, he P1 80 away; a jump-in wants 150+: back off
check("jump-in too close: backs off (left when he is on the left)", t2.pad.log[-1][0] == Dir.LEFT)
st = t2.stats()
check("stats", st["moves"] == len(t2.moves) and st["starts"] == 0)
# 12-16 15:xx: the overheads the jump pass never threw (never_why.py): Triborg's specials (his variation names lack the
# move list's model suffix), stance / teleport follow-ups, air specials whose input is also a ground normal
def _names(ch, v):
    return [m["name"] for m in torment.build_moves(ch, v, 95.0, (150.0, 240.0))]
_tb = _names("char_triborg_a", "Smoke")
check("Triborg (Smoke): Fade-Port and Smoke-Port, on the ground and in the air",
      all(n in _tb for n in ("Fade-Port (d,b,4)", "Fade-Port (d,b,4) in the air", "Smoke-Port (d,b,4+bl)")))
_cz = _names("char_triborg_a", "Cyber Sub-Zero")
check("Triborg (Cyber Sub-Zero): both Dive Kicks in the air, and strings from his other variations",
      "Air Far Dive Kick (d+4) in the air" in _cz and "Air Close Dive Kick (d+3) in the air" in _cz
      and any(n == "1,1" or n.startswith("1,") for n in _cz))
_so = _names("char_sonya_a", "Covert Ops")
check("Sonya (Covert Ops): Military Stance and each button out of it at +8 and +16",
      "Military Stance (d,b,2)" in _so and all(f"Military Stance (d,b,2) then {b} at +{w}" in _so for b in "1234" for w in (8, 16)))
_lf = _names("char_leatherface_a", "Killer")
check("Leatherface (Killer): Berserker Stance follow-ups", "Berserker Stance (d,b,3) then 3 at +16" in _lf)
_ta = _names("char_tanyadlc_a", "Dragon Naginata")
check("Tanya (Dragon Naginata): Air Staff Stance in the air (its input d+2 is also her uppercut) and its follow-ups",
      "Air Staff Stance (d+2) in the air" in _ta and "Air Staff Stance (d+2) in the air then 1 at +4" in _ta
      and "Air Staff Stance (d+2)" not in _ta)
check("no passive ability rows (Jason's 'Damned')", not any("Passive" in n for n in _names("char_jason_a", "Relentless")))
check("Johnny Cage (Stunt Double) unchanged: no follow-ups", not any("then" in n for n in _names("char_johnnycage_a", "Stunt Double")))
print("FAILS:", len(FAILS))
_sys.exit(1 if FAILS else 0)

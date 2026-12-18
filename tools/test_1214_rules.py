"""Checks for the 12-14 rules with fake game states (no game needed):

    python tools/test_1214_rules.py

Env.return_hold + PolicyBot.RETURN_HOLD (train.py --return-hold) now also cover a hazard that lingers
(projectiles.LINGERS): Bo' Rai Cho's EX Gas Blast cloud is tracked from any gap and guarded to its first
contact with the bot or 263 frames from his start, unless his cast ends before 20 frames (no cloud); the
teleport dodge stays. Liu Kang's dark ball MB (no frame data) is held 45 frames. His plain Gas Blast is
not one. PolicyBot.TD_BLOCK (train.py --td-block): no takedown pick while he holds block or is in
blockstun; it stays allowed when he is neutral or attacking. PolicyBot.NEUTRAL_LOW (train.py --neutral-low):
no high-first move (but d2 and the specials) while he is free 100-200 away. Everything off: nothing changes.
"""
import os as _os
import sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), ".."))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import numpy as np  # noqa: E402

from mkx import movedata, projectiles  # noqa: E402
from mkx.actions import action_set, high_first  # noqa: E402
from mkx.bots import PolicyBot  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import Fighter, GameState  # noqa: E402

FAILS = []
SC, BO = "char_scorpion_a", "char_boraichodlc_a"
macros = action_set(SC, "Hellfire")
names = [m.name for m in macros]


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def fighter(name, y, action=0x0000, phase=0, move_hash=0):
    return Fighter(name=name, life=1.0, meter=1.0, stamina=100.0, x=0.0, y=y, z=0.0,
                   action=action, flags=0, phase=phase, move_hash=move_hash)


class Script:
    """me_at(k) / opp_at(k): the bot and him at script frame k (k = 0 on the env's first frame)."""

    def __init__(self, me_at, opp_at, n=600):
        self.me_at, self.opp_at = me_at, opp_at
        self.f, self.f0, self.end = 499, 500, 500 + n

    def frame(self):
        if self.f >= self.end:
            raise RuntimeError("end of script")
        self.f += 1
        return self.f

    def clock(self):
        f = self.frame()
        return f, f

    def read(self):
        k = self.f - self.f0
        return GameState(frame=self.f, ticks=self.f, timer=99, p1=self.me_at(k), p2=self.opp_at(k))


class RecPad:
    kind = "test"

    def __init__(self):
        self.sets = []

    def set(self, direction=Dir.NONE, buttons=Btn.NONE):
        self.sets.append((int(direction), int(buttons)))

    def release(self):
        self.set(Dir.NONE, Btn.NONE)

    def tap(self, *a, **k):
        pass


class Prefers:
    """A fake network: `name` best, then guard."""

    def __init__(self, name):
        self.i = names.index(name)

    def q(self, obs):
        q = np.zeros(len(names))
        q[self.i] = 5.0
        q[names.index("guard")] = 1.0
        return q


def new_env(me_at, opp_at, return_hold=False):
    r = Script(me_at, opp_at)
    env = Env(r, RecPad())
    env.return_hold = return_hold
    env.sync()
    env.next_frame()
    return env, r


def to(env, r, k):
    while r.f - r.f0 < k:
        env.next_frame()


def new_bot(policy=None, **flags):
    bot = PolicyBot(macros, policy=policy, epsilon=0.0)
    for name, v in flags.items():
        setattr(bot, name, v)
    return bot


# ---- the lingering gas cloud (projectiles.LINGERS under --return-hold)
hs = movedata._hashes(BO)
EXG = [h for h, e in hs.items() if projectiles.move_name(e) == "BO_GasBlastEX"]
PLAIN = [h for h, e in hs.items() if projectiles.move_name(e) == "BO_GasBlast"]
check("Bo' Rai Cho's EX and plain Gas Blast hashes found", bool(EXG) and bool(PLAIN), (len(EXG), len(PLAIN)))
EX, PL = (EXG or [0])[0], (PLAIN or [0])[0]
check("the EX Gas Blast is a tracked projectile held 263 frames, none if his cast ends before 20",
      projectiles.table(BO).get(EX) is not None and projectiles.linger(BO, EX) == (263, 20),
      (projectiles.table(BO).get(EX), projectiles.linger(BO, EX)))
GAME_EX = 2673604541    # the hash the game shows for the EX gas (pFuncGasBlastEX), 140 of 140 recorded casts
check("the hash the game shows (pFuncGasBlastEX) is tracked with the frame data and lingers (263, 20)",
      projectiles.table(BO).get(GAME_EX) is not None and projectiles.linger(BO, GAME_EX) == (263, 20),
      (projectiles.table(BO).get(GAME_EX), projectiles.linger(BO, GAME_EX)))
check("the plain Gas Blast does not linger and does not come back",
      projectiles.linger_frames(BO, PL) == 0 and not projectiles.returns(BO, PL))
check("Kitana's EX glaive is not a lingering hazard (it comes back instead)",
      all(projectiles.linger_frames("char_kitana_m", h) == 0 for h, e in movedata._hashes("char_kitana_m").items()
          if projectiles.move_name(e).startswith("pFuncGlaiveTossEX")))
GAS, ANIM = 10, 41      # his EX Gas Blast at k=10 for 41 frames (the recorded animation), then neutral


def bo(y0, h, start=GAS):
    return lambda k: fighter(BO, y0, 0x5200 if start <= k < start + ANIM else 0x0000,
                             1 if start <= k < start + ANIM else 0, h if start <= k < start + ANIM else 0)


def bot_side(contact=None):
    return lambda k: fighter(SC, 0.0, 0x4A00 if contact and contact[0] <= k < contact[1] else 0x0000)


def run(y0, h, hold, ks, contact=None):
    env, r = new_env(bot_side(contact), bo(y0, h), return_hold=hold)
    out = {}
    for k in ks:
        to(env, r, k)
        out[k] = (env.linger_due(), env.projectile_out(), env.attack_coming())
    return env, out


env, o = run(300.0, EX, True, (60, 110, 150, 250, 280))
check("hold on, EX gas from 300: still due ~100 frames from his start (k=110, the usual hit time) and at k=150",
      o[60][0] and o[110][0] and o[150][0], o)
check("hold on: k=110, he is idle and the bot free: passive moves guard (attack_coming)", o[110][2], o[110])
check("hold on, no contact: due to 263 frames from his start (k=250 yes, k=280 no)",
      o[250][0] and not o[280][0] and not o[280][1], (o[250], o[280]))
check("hold on: counted 1 lingering hazard tracked; the teleport dodge stays (it beats his cast)",
      env.linger_tracked == 1 and not env._proj_nododge, (env.linger_tracked, env._proj_nododge))
env, o = run(300.0, GAME_EX, True, (60, 150, 250, 280))
check("hold on, the game's own hash from 300: due at k=60/150/250, over by k=280",
      o[60][0] and o[150][0] and o[250][0] and not o[280][0], o)
env, o = run(100.0, EX, True, (60, 140))
check("hold on, EX gas from 100 (under MIN_GAP): tracked anyway, due at k=140", o[60][0] and o[140][0], o)


def bo_cut(y0, h, cut, start=GAS):
    """his cast stopped after `cut` frames (hit out of it): a hit reaction with no move after"""
    return lambda k: fighter(BO, y0, 0x5200 if start <= k < start + cut else (0x4600 if start + cut <= k < start + cut + 30
                                                                               else 0x0000),
                             1 if start <= k < start + cut else 0, h if start <= k < start + cut else 0)


for cut, want, hh in ((15, False, EX), (28, True, EX), (17, False, GAME_EX), (25, True, GAME_EX)):
    env, r = new_env(bot_side(), bo_cut(300.0, hh, cut), return_hold=True)
    to(env, r, 100)
    check(f"hold on, his cast cut after {cut} frames: {'still due' if want else 'dropped (no cloud)'} at k=100",
          env.linger_due() == want and env.linger_cut == (0 if want else 1), (env.linger_due(), env.linger_cut))
env, o = run(300.0, EX, True, (105, 125), contact=(110, 120))
check("hold on: the cloud's contact (blocked at k=110) ends it", o[105][0] and not o[125][0] and not o[125][1], o)
check("hold on: counted 1 contact", env.linger_contacts == 1, env.linger_contacts)
env, o = run(300.0, EX, False, (150,))
check("hold off, EX gas from 300: nothing guards at k=150 (the 12-14 cloud hits: the flight guard let go)",
      not o[150][0] and not o[150][1] and not o[150][2], o)
env, o = run(100.0, EX, False, (60,))
check("hold off, from 100: not tracked at all (as before)", not o[60][1], o)
env, o = run(300.0, PL, True, (150,))
check("hold on, plain Gas Blast from 300: no lingering guard at k=150", not o[150][0] and not o[150][1], o)

env, r = new_env(bot_side(), bo(300.0, EX), return_hold=True)
to(env, r, 150)
ok = new_bot(RETURN_HOLD=True).allowed(env)
allowed = set() if ok is None else {n for n, a in zip(names, ok) if a}
check("RETURN_HOLD on, cloud due: only the hold picks allowed",
      ok is not None and allowed <= set(PolicyBot.RETURN_HOLD_PICKS) and "guard" in allowed, sorted(allowed))
for want_pick in ("2", "ex_teleport", "walk_f", "takedown"):
    env, r = new_env(bot_side(), bo(300.0, EX), return_hold=True)
    to(env, r, 150)
    bot = new_bot(Prefers(want_pick), RETURN_HOLD=True)
    got = names[bot.act(env)]
    check(f"act(): the network wants {want_pick} while the cloud is out -> guard, counted",
          got == "guard" and bot.masked_return_hold == 1, (got, bot.masked_return_hold))
env, r = new_env(bot_side(), bo(300.0, EX), return_hold=True)
to(env, r, 290)
check("act(), after the cloud's 263 frames: the network's 2 goes through",
      names[new_bot(Prefers("2"), RETURN_HOLD=True).act(env)] == "2")

# ---- Liu Kang's dark ball MB (no frame data, not in projectiles.table)
LK = "char_liukang_a"
DB = [h for h, e in movedata._hashes(LK).items() if projectiles.move_name(e) == "pFuncDarkBallMB"]
check("Liu Kang's dark ball MB hash found, not in the projectile table, held 45 frames",
      bool(DB) and projectiles.table(LK).get(DB[0]) is None and projectiles.linger(LK, DB[0]) == (45, 0),
      (len(DB), DB and projectiles.linger(LK, DB[0])))
DBH = (DB or [0])[0]


def lk(y0, h, start=GAS, anim=40):
    return lambda k: fighter(LK, y0, 0x5200 if start <= k < start + anim else 0x0000,
                             1 if start <= k < start + anim else 0, h if start <= k < start + anim else 0)


env, r = new_env(bot_side(), lk(130.0, DBH), return_hold=True)
out = {}
for k in (35, 45, 70):
    to(env, r, k)
    out[k] = env.linger_due()
check("hold on, dark ball MB from 130: due at k=35 and 45 (contacts come 31-34 from his start), over by k=70",
      out[35] and out[45] and not out[70], out)
env, r = new_env(bot_side(), lk(130.0, DBH), return_hold=False)
to(env, r, 35)
check("hold off, dark ball MB from 130: not tracked (as before)", not env.projectile_out())

# ---- the takedown into his block
check("TD_BLOCK off by default (class)", PolicyBot.TD_BLOCK is False)
check("the takedown is in the Hellfire set", "takedown" in names)
TD = names.index("takedown")
for act, want in ((0x0A00, False), (0x0A01, False), (0x0901, False), (0x0B00, False), (0x0800, False),
                  (0x4A00, False), (0x4B00, False), (0x0000, True), (0x0100, True), (0x5200, True), (0x4600, True)):
    env, r = new_env(lambda k: fighter(SC, 0.0), lambda k, a=act: fighter(BO, 100.0, a, 1 if a >> 8 == 0x52 else 0))
    ok = new_bot(TD_BLOCK=True).allowed(env)
    got = ok is None or bool(ok[TD])
    check(f"rule on, his action {act:#06x}: takedown {'allowed' if want else 'not allowed'}", got == want)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 100.0, 0x0A00))
ok = new_bot().allowed(env)
check("rule off, him blocking: takedown allowed (nothing else rules it out here)", ok is None or bool(ok[TD]))
bot = new_bot(Prefers("takedown"), TD_BLOCK=True)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 100.0, 0x0A00))
got = names[bot.act(env)]
check("act(): the network wants the takedown while he blocks -> guard, counted",
      got == "guard" and bot.masked_td_block == 1 and bot.td_block_applied >= 1,
      (got, bot.masked_td_block, bot.td_block_applied))
bot = new_bot(Prefers("takedown"), TD_BLOCK=True)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 100.0, 0x0000))
check("act(), rule on, him neutral: the takedown goes through", names[bot.act(env)] == "takedown")
bot = new_bot(Prefers("takedown"))
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 100.0, 0x0A00))
check("act(), rule off, him blocking: the takedown goes through", names[bot.act(env)] == "takedown")

# ---- the neutral zone: no high-first move while he is free 100-200 away
check("NEUTRAL_LOW off by default (class)", PolicyBot.NEUTRAL_LOW is False)
HF = high_first(SC, "Hellfire", names)


def nl_bot(policy=None, **flags):
    bot = new_bot(policy, **flags)
    bot.set_high_first(HF)
    return bot


b = nl_bot()
nl_names = {names[i] for i in b._nl_i}
check("the rule's moves: the high-first ones without d2 and the specials",
      {"3", "R_123", "1,2,3", "1", "2,1", "4"} <= nl_names and not nl_names & {"d2", "fbc", "fireball", "spear"}
      and not nl_names & {"d1", "d3", "d4", "b4", "guard", "walk_f"}, sorted(nl_names))
I3, ID1, ID2 = names.index("3"), names.index("d1"), names.index("d2")
for act, gap, want in ((0x0000, 150.0, True), (0x0101, 150.0, True), (0x2000, 150.0, True), (0x2001, 150.0, True),
                       (0x2003, 150.0, True), (0x2004, 150.0, False), (0x5200, 150.0, False), (0x0A00, 150.0, False),
                       (0x4600, 150.0, False), (0x0000, 90.0, False), (0x0000, 100.0, True), (0x0000, 199.0, True),
                       (0x0000, 200.0, False)):
    env, r = new_env(lambda k: fighter(SC, 0.0), lambda k, a=act, g=gap: fighter(BO, g, a, 1 if a >> 8 == 0x52 else 0))
    m = nl_bot(NEUTRAL_LOW=True).neutral_low_mask(env)
    got = m is not None and not m[I3]
    check(f"rule on, him {act:#06x} at {gap:.0f}: 3 {'ruled out' if want else 'left alone'}"
          + (" (d1 and d2 still in)" if want else ""), got == want and (not want or (m[ID1] and m[ID2])))
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 150.0))
check("rule off: no mask", nl_bot().neutral_low_mask(env) is None)
bot = nl_bot(Prefers("3"), NEUTRAL_LOW=True)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 150.0))
got = names[bot.act(env)]
check("act(): the network wants 3 with him neutral at 150 -> its next best (guard), counted",
      got == "guard" and bot.masked_neutral_low == 1 and bot.neutral_low_applied >= 1,
      (got, bot.masked_neutral_low, bot.neutral_low_applied))
bot = nl_bot(Prefers("d1"), NEUTRAL_LOW=True)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 150.0))
check("act(), rule on: d1 goes through", names[bot.act(env)] == "d1" and bot.masked_neutral_low == 0)
bot = nl_bot(Prefers("3"), NEUTRAL_LOW=True)
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 250.0))
check("act(), rule on, him at 250: 3 goes through", names[bot.act(env)] == "3")
bot = nl_bot(Prefers("3"))
env, r = new_env(lambda k: fighter(SC, 0.0), lambda k: fighter(BO, 150.0))
check("act(), rule off, him neutral at 150: 3 goes through", names[bot.act(env)] == "3")

print(f"\n{len(FAILS)} failed" if FAILS else "\nall ok")
_sys.exit(1 if FAILS else 0)

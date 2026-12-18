"""What the bot can choose to do: a short list of moves, each a few frames long.

A policy that had to press raw buttons every frame would spend forever
discovering that back, forward, punch is a spear. So the unit of choice is a
"macro": a tiny script of (frames, direction, buttons) steps. Directions are
written relative to the fighter (f = toward the opponent, b = away), and are
turned into left/right at the moment each step is sent.

Universal MKX inputs are in BASE. Per-character specials are added by name
from SPECIALS (only inputs taken from the in-game move list go there).
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

from .pad import Btn, Dir

_BTN = {
    "1": Btn.FP, "2": Btn.BP, "3": Btn.FK, "4": Btn.BK,
    "bl": Btn.BLOCK, "th": Btn.THROW, "in": Btn.INTERACT, "st": Btn.STANCE,
}


@dataclass(frozen=True)
class Step:
    frames: int
    up: bool = False
    down: bool = False
    fwd: bool = False
    back: bool = False
    buttons: Btn = Btn.NONE
    # hit-confirm: press nothing and wait up to `frames` frames for the
    # opponent to be in hitstun; if that never happens the rest of the macro
    # is dropped (the starter was blocked or whiffed)
    until_hit: bool = False
    # with until_hit: hold this step's direction while waiting instead of
    # nothing, so a special's motion entered blind stays live until the
    # button (route token "~b,f,?1": confirm on the very frame the starter
    # hits, then the button the next frame; 12-03, b+3 ~ spear is only a
    # true combo when 1 comes at most a frame after b+3 connects)
    hold: bool = False
    # press nothing until the bot can act again (back to neutral), at most
    # `frames` frames; links in combos are timed from this
    until_free: bool = False
    # with until_free (route token "r-4"): let go this many frames sooner than
    # `r` would, so a special's motion after the link is entered during the
    # recovery and its button lands where a plain link's would (12-06)
    lead: int = 0
    # wait up to `frames` frames for the opponent to be in a comboable hit
    # state from any source (a landed spear, say), else drop the rest
    now_hit: bool = False
    # wait up to `frames` frames for the opponent to start getting up from a
    # knockdown (action 0x6202), else drop the rest: oki timed off his real
    # get-up (12-03: a Hell Fire on a fixed delay whiffs on a delayed get-up)
    until_getup: bool = False
    # go on only if the opponent is down or still being hit (0x46xx), else
    # drop the rest; no waiting (oki pressed the moment the bot can act)
    if_down: bool = False
    # block for up to `frames` frames: crouching (stops lows and mids, highs
    # whiff), standing only while an overhead is coming; ends early once the
    # opponent has stopped attacking
    guard: bool = False
    # with guard (route token "guard24.24"): the frames he must have been calm (not attacking, no projectile out)
    # before the guard ends early, 6 guard frames at least; 3 as before (12-16: the b+3 FBC's guard let go after
    # 3 calm frames and his delayed press, 5-14 frames after his blockstun, hit the mix 7 times in 18)
    guard_calm: int = 3
    # a passive step (wait, walk, crouch): on any frame where an opponent's
    # attack is starting or active within reach, guard instead (reflex)
    reflex: bool = False
    # block-confirm (route token "?b24"): wait up to `frames` frames for the
    # opponent to block this macro's attack (blockstun he was not in when the
    # macro began, or blockstun plus this macro's chip), then go on. If it
    # hits instead, play `on_hit` (token "?b24[...]") and end the macro there;
    # if neither (whiffed, or the bot is back in neutral), drop the rest.
    # 12-04: the fireball cancel as pressure off a blocked 2,1, and
    # never after a whiff
    until_block: bool = False
    on_hit: tuple = ()
    # with until_hit (token "~d,?b,1[spec]", 12-15): if the starter does not hit (blocked, whiffed, the
    # wait runs out), play `on_miss` instead of dropping the rest, and end the macro there: a low string
    # whose first hit confirms into a combo and goes on as the string when it does not
    on_miss: tuple = ()
    # one of these step lists, picked at random each time (token
    # "[2,1|th|d+1]"): the mixup after a run-in
    choice: tuple = ()
    # press nothing until the bot can act (standing or walking, on the
    # ground), at most `frames` frames, then go on; if it is knocked down,
    # getting up or being hit, or the time runs out, drop the rest (token
    # "ready"). For inputs that need a clean start: a run's f,f, the FBC's
    # timed hold (12-04: half the FBCs offline, 62% online, were picked while
    # Scorpion was still in his previous special, and those almost never ran)
    until_ready: bool = False
    # wait up to `frames` frames for a run-in to bring the gap down to this
    # (token "near180"), then go on; if the run or dash ends short or the
    # time runs out, stop the run (Env.stop_run) and drop the rest
    if_near: float = 0.0
    # the first of these alternatives whose conditions hold now, as
    # ((conditions, steps), ...) best first (token "{@c a|@g150 b|c}": the
    # corner route, else one that needs him within 150, else the fallback;
    # Env._best_ok). None holds: drop the rest. 12-06: go for the
    # most damage the spot allows, and adapt
    best: tuple = ()
    # with until_hit (token "?+60"): only a hit landed after this step began
    # counts (the special a conversion cancelled into, not the starter whose
    # hitstun is still showing); the bot back in neutral (it whiffed) stops
    fresh: bool = False
    # 12-06 jump-ins. Token
    # "air180": in the air, wait (up to `frames`) until the gap, as it will be
    # when the next input lands (net delay), is at most this and the bot is no
    # longer rising, then go on (the air attack); landed first: drop the rest.
    # His jump-in (12-06 recording): jumped from 333 away, j1 pressed at the
    # top of the jump 177 away, hit 131 away at height 125
    air_gap: float = 0.0
    # token "land60": in the air, wait until the bot's height, as it will be
    # when the next input lands, is at most this, then go on: a ground attack
    # pressed just before touchdown comes out on the first ground frame (his
    # 2 after the j1, pressed at height 66, came out the frame he landed)
    land_z: float = 0.0
    # token "af22.110": in a jump, wait until the bot has been in the air 22
    # frames when the next input lands (net delay counted), then go on (the
    # air attack) if he is within 110 then; not yet within it, wait up to 5
    # more frames for the gap to close; landed, or never in reach: stop (an
    # empty jump lands clean instead of in a whiffed attack's recovery).
    # 12-06 sweep (forward jumps, standing dummy): j1 and j2 pressed 21-26
    # frames into the jump hit from 243 away (in front) and from 170 (as a
    # cross-up, and the follow-up still combos); 11 frames in was out of
    # reach, 31 had landed
    air_frame: int = 0
    air_reach: float = 0.0
    # token "uhold" / "ufhold": hold up (up-forward) through the bot's own
    # recovery until it is in the air (at most `frames`, 160): the jump comes
    # out on its first free frame whatever the net delay (the slam after
    # the spear, 12-06 recording: up held from +231, the jump came out at +278,
    # the first free frame). "r ju" set the jump only once `r` saw the bot
    # free, so online it came out late and the slam, timed to about the last
    # frame of the spear's stun, was blocked (lab, net delay 3)
    hold_jump: str = ""
    # a route's `w` wait (not the neutral frames inside a run or a motion). Right
    # after a step that waits for something to be seen (r ? ! up ready near ?b
    # uhold), online it is cut by the net delay, so the next press reaches the
    # game on the frame it does offline (12-06 lab, delay 3: `r w12 2,1` in the
    # corner slam landed 4 frames late, hit him at height 26 not 98, and the
    # 2,1,4 after it whiffed its last hit, so the takedown never came out)
    obs_wait: bool = False
    # token "jin" ("jin.mid"): a forward jump-in whose air attack and press
    # frame are picked from Env.JUMP_IN[name] by the gap when it starts; where
    # no air attack hits (the jump carries the bot over his head) it does not
    # jump and the rest is dropped (12-06 lab sweeps, standing dummy)
    jump_in: str = ""
    # token "a2a110" (12-06: jump-in punches give the bot more
    # overhead options and anti-airs): in the bot's own jump, wait until he will
    # be within this (the gap when the next input lands plus the kick's
    # start-up, Env.A2A_LEAD) while he is in his own jump (air-to-air), or on
    # the ground once the bot has been up Env.A2A_GROUND_FROM frames (it comes
    # down on him: an overhead), then go on (the air attack); landed first or
    # never in reach: stop (an empty jump, as the plain jump was)
    a2a: float = 0.0
    # token "a2a110p" (12-06): the same for the neutral-jump PUNCH (start-up
    # ~10, not the kick's 7; a grounded target is punched 25 frames up, an
    # overhead that hits standing and crouching): Env.A2A_LEAD_PUNCH,
    # A2A_GROUND_FROM_PUNCH, A2A_GROUND_LAST_PUNCH
    a2a_punch: bool = False
    # the button that ends a special's motion (route token "~d,b,4", "~b,?f,1"):
    # the route goes on past its next `r` / `ready` only if a special has
    # started since this press (Env._special_mono); else the cancel never came
    # out and the rest is dropped (cause AC, 12-06 worstmm: after a 2,1 ~ aura
    # pressed too late, the route's next 2 read the aura's d,b as Hell Fire)
    special: bool = False

    def direction(self, facing_right: bool) -> Dir:
        d = Dir.NONE
        if self.up:
            d |= Dir.UP
        if self.down:
            d |= Dir.DOWN
        if self.fwd:
            d |= Dir.RIGHT if facing_right else Dir.LEFT
        if self.back:
            d |= Dir.LEFT if facing_right else Dir.RIGHT
        return d


@dataclass(frozen=True)
class Macro:
    name: str
    steps: tuple[Step, ...]

    @property
    def frames(self) -> int:
        return sum(s.frames for s in self.steps)


def step(spec: str, frames: int) -> Step:
    """'d+b+3' -> Step. Tokens: u d f b, 1 2 3 4, bl th in st, n (nothing)."""
    kw: dict = {}
    btn = Btn.NONE
    for tok in spec.split("+"):
        if tok == "u":
            kw["up"] = True
        elif tok == "d":
            kw["down"] = True
        elif tok == "f":
            kw["fwd"] = True
        elif tok == "b":
            kw["back"] = True
        elif tok == "n":
            pass
        else:
            btn |= _BTN[tok]
    return Step(frames=frames, buttons=btn, **kw)


def macro(name: str, *steps: tuple[str, int]) -> Macro:
    return Macro(name, tuple(step(s, n) for s, n in steps))


# 12-12 (docs/PARTNERS.md): a copy's SECOND pad (player 2 on XInput index 1, the practice partner) reads a
# special's motion differently from the first: the stick has to roll through the directions in between (found
# 12-04 on P2 Kitana and Kung Lao, tools/p2_clone.py roll(), which the stand-in's inputs use). Scorpion,
# tools/p2_motion_lab.py on copy 4, 3 of 3 each: on the second pad d,b,b+2 comes out as the back normal and
# d,db,b,b+2 or d,db,b+2 as Hell Fire (the teleport the same); from back to forward only the full roll
# b,db,d,df,f+1 gives the spear (b,f / b,n,f / b,d,f / b,db,f / b,db,d,f / b,d,df,f: the jab), also after the
# back held 12 frames or with the forward held 6 frames before the button. The first pad is the other way round
# (the roll gives the jab, b,f the spear), so the bot's own macros stay as written. Dashes and walks come out
# the same on both pads.
_BARE = Step(frames=1)
_RING = ("f", "d+f", "d", "d+b", "b", "u+b", "u", "u+f")
_P2_WORD = {w: step(w, 1) for w in _RING}


def _word(st: Step) -> str:
    return "+".join(w for w, on in (("u", st.up), ("d", st.down), ("f", st.fwd), ("b", st.back)) if on) or "n"


def _roll(a: str, b: str) -> list:
    """Directions the second pad's stick passes through from a to b (tools/p2_clone.py roll): none when b has no
    forward or back in it, when they are next to each other or one is not a direction; opposite ones go round
    through down."""
    if a not in _RING or b not in _RING or not ({"f", "b"} & set(b.split("+"))):
        return []
    pa, pb = _RING.index(a), _RING.index(b)
    up, down = (pb - pa) % 8, (pa - pb) % 8
    if min(up, down) <= 1:
        return []
    if up == down:
        way = [_RING[(pa + k) % 8] for k in range(1, 4)]
        return way if "d" in way else [_RING[(pa - k) % 8] for k in range(1, 4)]
    if up < down:
        return [_RING[(pa + k) % 8] for k in range(1, up)]
    return [_RING[(pa - k) % 8] for k in range(1, down)]


def _plain(st: Step) -> bool:
    """A step of directions only, played as written (no button, no waiting, guarding or branching)."""
    return dataclasses.replace(st, frames=1, up=False, down=False, fwd=False, back=False) == _BARE


def second_pad_frames(steps) -> tuple:
    """The steps' motions as a copy's second pad needs them: per step None (as written) or (pre, own): one-frame
    direction steps played before it (no buttons), and one per frame of its own in place of its direction (its
    buttons kept). d then b gets d+b between, b then f the roll d+b, d, d+f, taken from the frames the two steps
    already have; every step keeps its frame count, so only a forward press right after a held back (the
    hit-confirm hold of ~b,?f,1) comes 3 frames later than on the first pad. A single direction in between goes on
    the second step's first frame (d, d, db, b, b+2), a longer roll starts on the first step's last frame (b, db,
    d, df, f+1): the forms the lab tried."""
    n = len(steps)
    pre: list = [[] for _ in range(n)]
    head: list = [[] for _ in range(n)]        # words for a step's first frames
    tail: list = [None] * n                    # word for a step's last frame
    for i in range(n - 1):
        a, b = steps[i], steps[i + 1]
        need = _roll(_word(a), _word(b))
        if not need:
            continue
        free_tail = _plain(a) and a.frames >= 2 and tail[i] is None and len(head[i]) < a.frames
        free_head = _plain(b) and not head[i + 1]
        if len(need) == 1 and free_head and b.frames >= 2:
            head[i + 1] = need
            continue
        if free_tail and (len(need) > 1 or not free_head):
            tail[i] = need.pop(0)
            if not need:
                continue
        if free_head:
            k = b.frames
            if k >= len(need):
                head[i + 1] = need
            else:
                pre[i + 1], head[i + 1] = need[:len(need) - k], need[len(need) - k:]
        else:
            pre[i + 1] = need
    out = []
    for i, st in enumerate(steps):
        if not pre[i] and not head[i] and tail[i] is None:
            out.append(None)
            continue
        own = [st] * st.frames
        for j, w in enumerate(head[i][:st.frames]):
            own[j] = _P2_WORD[w]
        if tail[i] is not None and st.frames:
            own[-1] = _P2_WORD[tail[i]]
        out.append((tuple(_P2_WORD[w] for w in pre[i]), tuple(own)))
    return tuple(out)


HOLD = 6      # frames a held state lasts before the bot chooses again
TAP = 3       # frames a button is held for a normal
FIRST_HOLD = 12   # ~b,?f,1: frames the first direction may be held waiting for the hit

def passive(name: str, spec: str) -> Macro:
    """A wait/walk/crouch that blocks on reflex when an attack comes (since
    2 December 2026: the bot was weak to mixups despite
    its inhuman reaction times."""
    s = step(spec, HOLD)
    return Macro(name, (Step(frames=s.frames, up=s.up, down=s.down, fwd=s.fwd,
                             back=s.back, buttons=s.buttons, reflex=True),))


BASE: list[Macro] = [
    passive("wait", "n"),
    passive("walk_f", "f"),
    passive("walk_b", "b"),
    passive("crouch", "d"),
    macro("jump", ("u", 3), ("n", 3)),
    macro("jump_f", ("u+f", 3), ("n", 3)),
    macro("jump_b", ("u+b", 3), ("n", 3)),
    macro("dash_f", ("f", 2), ("n", 2), ("f", 2)),
    macro("dash_b", ("b", 2), ("n", 2), ("b", 2)),
    # both blocks guard: crouching by default, standing for overheads (the
    # plain standing / crouching blocks lost to lows / overheads)
    Macro("block", (Step(frames=HOLD, guard=True),)),
    Macro("block_low", (Step(frames=HOLD, guard=True),)),
    macro("1", ("1", TAP), ("n", 3)),
    macro("2", ("2", TAP), ("n", 3)),
    macro("3", ("3", TAP), ("n", 3)),
    macro("4", ("4", TAP), ("n", 3)),
    macro("d1", ("d+1", TAP), ("d", 3)),
    macro("d2", ("d+2", TAP), ("n", 3)),          # uppercut
    macro("d3", ("d+3", TAP), ("d", 3)),
    macro("d4", ("d+4", TAP), ("d", 3)),
    macro("f1", ("f+1", TAP), ("n", 3)),
    macro("f2", ("f+2", TAP), ("n", 3)),
    macro("f3", ("f+3", TAP), ("n", 3)),
    macro("f4", ("f+4", TAP), ("n", 3)),
    macro("b1", ("b+1", TAP), ("n", 3)),
    macro("b2", ("b+2", TAP), ("n", 3)),
    macro("b3", ("b+3", TAP), ("n", 3)),
    macro("b4", ("b+4", TAP), ("n", 3)),          # sweep on most of the cast
    macro("throw", ("th", TAP), ("n", 3)),
    macro("throw_f", ("f+th", TAP), ("n", 3)),
    macro("xray", ("st+bl", TAP), ("n", 3)),      # needs three bars of meter
]

# name -> list of macros. Inputs read off the in-game move list.
SPECIALS: dict[str, list[Macro]] = {
    "char_scorpion_a": [
        macro("spear", ("b", 2), ("f", 2), ("f+1", TAP), ("n", 2)),
        macro("teleport", ("d", 2), ("b", 2), ("b+3", TAP), ("n", 2)),
        macro("takedown", ("b", 2), ("f", 2), ("f+4", TAP), ("n", 2)),
        macro("ex_spear", ("b", 2), ("f", 2), ("f+1+bl", TAP), ("n", 2)),
        macro("ex_teleport", ("d", 2), ("b", 2), ("b+3+bl", TAP), ("n", 2)),
    ],
    # 12-15 lab (tools/borai_lab.py inputs, both pads; the second pad gets d,db,b / b,db,d,df,f from
    # second_pad_frames, written d,b / b,f gives the normal there). Script names: pFuncTumbleKicks, pFuncComboAttack,
    # pFuncGasBlast, pFuncSumoStomp, pFuncBellyBust, all in CHAR_BoRaiChoDLC_A.
    "char_boraichodlc_a": [
        macro("tumble_kicks", ("d", 2), ("b", 2), ("b+3", TAP), ("n", 2)),       # overhead, 2 hits, -11 on block
        macro("ex_tumble_kicks", ("d", 2), ("b", 2), ("b+3+bl", TAP), ("n", 2)),  # 3 hits, -12
        macro("drunken_fist", ("d", 2), ("b", 2), ("b+2", TAP), ("n", 2)),       # high, -7
        macro("ex_drunken_fist", ("d", 2), ("b", 2), ("b+2+bl", TAP), ("n", 2)),
        macro("gas", ("d", 2), ("b", 2), ("b+4", TAP), ("n", 2)),                # the gas cloud: +1 on block, stun on hit
        macro("ex_gas", ("d", 2), ("b", 2), ("b+4+bl", TAP), ("n", 2)),          # -2 on block
        macro("sumo_stomp", ("d", 2), ("n", 2), ("d+4", TAP), ("n", 2)),         # unblockable, +6
        macro("ex_sumo_stomp", ("d", 2), ("n", 2), ("d+4+bl", TAP), ("n", 2)),   # unblockable, +16
        macro("belly_bash", ("b", 2), ("f", 2), ("f+4", TAP), ("n", 2)),         # -18
        macro("ex_belly_bash", ("b", 2), ("f", 2), ("f+4+bl", TAP), ("n", 2)),   # -15
    ],
    # 12-17, the Reptile partner (docs/PARTNERS.md): inputs from the move data (site lists, the same in all three
    # variations), not labbed yet: the partner's own runs are audited first (tools/analysis/press_log_audit.py)
    # before they reach a learner. The second pad gets the rolls from second_pad_frames, as Bo' Rai Cho's.
    "char_reptile_a": [
        macro("forceball", ("d", 2), ("f", 2), ("f+3", TAP), ("n", 2)),
        macro("ex_forceball", ("d", 2), ("f", 2), ("f+3+bl", TAP), ("n", 2)),        # Fast Slimeball
        macro("slow_forceball", ("d", 2), ("b", 2), ("b+3", TAP), ("n", 2)),
        macro("ex_slow_forceball", ("d", 2), ("b", 2), ("b+3+bl", TAP), ("n", 2)),   # Creeping Slimeball
        macro("slide", ("b", 2), ("f", 2), ("f+4", TAP), ("n", 2)),                  # low
        macro("ex_slide", ("b", 2), ("f", 2), ("f+4+bl", TAP), ("n", 2)),            # Slippery Slide
        macro("acid_spit", ("d", 2), ("f", 2), ("f+1", TAP), ("n", 2)),
        macro("ex_acid_spit", ("d", 2), ("f", 2), ("f+1+bl", TAP), ("n", 2)),        # Acid Puddle
        macro("klaw_pounce", ("d", 2), ("b", 2), ("b+4", TAP), ("n", 2)),
        macro("ex_klaw_pounce", ("d", 2), ("b", 2), ("b+4+bl", TAP), ("n", 2)),      # Klaw Bounce
        macro("klaw_swipe", ("d", 2), ("b", 2), ("b+2", TAP), ("n", 2)),
        macro("ex_klaw_swipe", ("d", 2), ("b", 2), ("b+2+bl", TAP), ("n", 2)),       # Klaw Slash
        macro("reptilian_dash", ("b", 2), ("f", 2), ("f+2", TAP), ("n", 2)),
        macro("ex_reptilian_dash", ("b", 2), ("f", 2), ("f+2+bl", TAP), ("n", 2)),   # Reptilian Smash
    ],
    # 12-17, the Raiden partner: the move data's site lists (the same 10 in every variation), not labbed (audited
    # on the partner's own runs first, as Reptile's)
    "char_raiden_a": [
        macro("electric_fly", ("b", 2), ("f", 2), ("f+3", TAP), ("n", 2)),
        macro("ex_electric_fly", ("b", 2), ("f", 2), ("f+3+bl", TAP), ("n", 2)),     # Thunder Fly
        macro("lightning", ("d", 2), ("b", 2), ("b+1", TAP), ("n", 2)),
        macro("ex_lightning", ("d", 2), ("b", 2), ("b+1+bl", TAP), ("n", 2)),        # Bolt
        macro("vicinity_blast", ("d", 2), ("b", 2), ("b+2", TAP), ("n", 2)),
        macro("ex_vicinity_blast", ("d", 2), ("b", 2), ("b+2+bl", TAP), ("n", 2)),   # Vicinity Burst
        macro("electrocute", ("d", 2), ("f", 2), ("f+2", TAP), ("n", 2)),
        macro("ex_electrocute", ("d", 2), ("f", 2), ("f+2+bl", TAP), ("n", 2)),      # Shocker
        macro("rising_thunder", ("d", 2), ("b", 2), ("b+3", TAP), ("n", 2)),
        macro("ex_rising_thunder", ("d", 2), ("b", 2), ("b+3+bl", TAP), ("n", 2)),   # Thunder Strike
    ],
    # 12-17, the Tremor partner (Crystalline first): the move data's site lists. The b,f / d,b moves keep their inputs
    # in every variation under other names (Crystalline: Krystal Toss, Rolling Krystal, Krystal Punch, Krystal
    # Shatter), so they sit here under the default names; not labbed (audited on the partner's own runs first)
    "char_tremor_a": [
        macro("rock_drop", ("d", 2), ("b", 2), ("b+3", TAP), ("n", 2)),
        macro("ex_rock_drop", ("d", 2), ("b", 2), ("b+3+bl", TAP), ("n", 2)),        # Rock Shower
        macro("ground_pulse", ("d", 2), ("n", 2), ("d+4", TAP), ("n", 2)),
        macro("ex_ground_pulse", ("d", 2), ("n", 2), ("d+4+bl", TAP), ("n", 2)),     # Ground Quake
        macro("rock_toss", ("b", 2), ("f", 2), ("f+2", TAP), ("n", 2)),              # Krystal Toss
        macro("ex_rock_toss", ("b", 2), ("f", 2), ("f+2+bl", TAP), ("n", 2)),
        macro("rolling_stone", ("b", 2), ("f", 2), ("f+4", TAP), ("n", 2)),          # Rolling Krystal
        macro("ex_rolling_stone", ("b", 2), ("f", 2), ("f+4+bl", TAP), ("n", 2)),
        macro("stone_punch", ("d", 2), ("b", 2), ("b+2", TAP), ("n", 2)),            # Krystal Punch
        macro("ex_stone_punch", ("d", 2), ("b", 2), ("b+2+bl", TAP), ("n", 2)),
        macro("stone_shatter", ("d", 2), ("b", 2), ("b+1", TAP), ("n", 2)),          # Krystal Shatter
        macro("ex_stone_shatter", ("d", 2), ("b", 2), ("b+1+bl", TAP), ("n", 2)),
    ],
}


# (character, variation) -> macros only that variation has
VARIATION_SPECIALS: dict[tuple[str, str], list[Macro]] = {
    ("char_scorpion_a", "Hellfire"): [
        macro("fireball", ("d", 2), ("b", 2), ("b+1", TAP), ("n", 2)),
        macro("ex_fireball", ("d", 2), ("b", 2), ("b+1+bl", TAP), ("n", 2)),
        macro("hellfire", ("d", 2), ("b", 2), ("b+2", TAP), ("n", 2)),
        macro("ex_hellfire", ("d", 2), ("b", 2), ("b+2+bl", TAP), ("n", 2)),
        macro("flame_aura", ("d", 2), ("b", 2), ("b+4", TAP), ("n", 2)),
        macro("ex_flame_aura", ("d", 2), ("b", 2), ("b+4+bl", TAP), ("n", 2)),
    ],
    # 12-15 lab, Dragon Breath's own (TRAIT_BoRaiChoDLC1): pFuncFireSprayUp, pFuncGroundFlame, pFuncFireSpray
    ("char_boraichodlc_a", "Dragon Breath"): [
        macro("up_fire_spit", ("d", 2), ("b", 2), ("b+1", TAP), ("n", 2)),       # -2 on block
        macro("ex_up_fire_spit", ("d", 2), ("b", 2), ("b+1+bl", TAP), ("n", 2)),  # 2 hits, -6
        macro("ground_fire", ("d", 2), ("f", 2), ("f+1", TAP), ("n", 2)),        # pays on his gas cloud only
        macro("ex_ground_fire", ("d", 2), ("f", 2), ("f+1+bl", TAP), ("n", 2)),  # unblockable while in it
        macro("fire_spit", ("d", 2), ("f", 2), ("f+2", TAP), ("n", 2)),          # high, -4, misses a crouch
        macro("ex_fire_spit", ("d", 2), ("f", 2), ("f+2+bl", TAP), ("n", 2)),    # mid, +5
    ],
    # 12-17 Nimble's own (TRAIT_Reptile2): Basilisk (speeds him up, slows the opponent) and its EX, Basilisk Runner;
    # the down double tap as Bo' Rai Cho's Sumo Stomp (Env._motion_start puts a neutral frame first)
    ("char_reptile_a", "Nimble"): [
        macro("basilisk", ("d", 2), ("n", 2), ("d+3", TAP), ("n", 2)),
        macro("ex_basilisk", ("d", 2), ("n", 2), ("d+3+bl", TAP), ("n", 2)),
    ],
    # 12-17 Displacer's own (TRAIT_Raiden2): Teleport is d,u with no button, Sparkport d,u+block; the up is held 2
    # frames only (3 is a jump's)
    ("char_raiden_a", "Displacer"): [
        macro("teleport", ("d", 2), ("u", 2), ("n", 3)),
        macro("ex_teleport", ("d", 2), ("u+bl", 2), ("n", 3)),                       # Sparkport
    ],
    # 12-17 Crystalline's own (TRAIT_Tremor3): Krystallization and Summon Krystal, with their EX
    ("char_tremor_a", "Crystalline"): [
        macro("krystallization", ("d", 2), ("n", 2), ("d+1", TAP), ("n", 2)),
        macro("ex_krystallization", ("d", 2), ("n", 2), ("d+1+bl", TAP), ("n", 2)),  # Dark Krystal
        macro("summon_krystal", ("d", 2), ("f", 2), ("f+3", TAP), ("n", 2)),
        macro("ex_summon_krystal", ("d", 2), ("f", 2), ("f+3+bl", TAP), ("n", 2)),   # Summon Boulder
    ],
}
# input notation of each named special, for labelling human play the same way
SPECIAL_INPUTS: dict[tuple[str, str], dict[str, str]] = {
    ("char_scorpion_a", "*"): {"b,f,1": "spear", "d,b,3": "teleport", "b,f,4": "takedown",
                               "b,f,1+bl": "ex_spear", "d,b,3+bl": "ex_teleport"},
    ("char_scorpion_a", "Hellfire"): {"d,b,1": "fireball", "d,b,1+bl": "ex_fireball",
                                      "d,b,2": "hellfire", "d,b,2+bl": "ex_hellfire",
                                      "d,b,4": "flame_aura", "d,b,4+bl": "ex_flame_aura"},
    ("char_boraichodlc_a", "*"): {"d,b,3": "tumble_kicks", "d,b,3+bl": "ex_tumble_kicks",
                                  "d,b,2": "drunken_fist", "d,b,2+bl": "ex_drunken_fist",
                                  "d,b,4": "gas", "d,b,4+bl": "ex_gas", "d,d,4": "sumo_stomp",
                                  "d,d,4+bl": "ex_sumo_stomp", "b,f,4": "belly_bash", "b,f,4+bl": "ex_belly_bash"},
    ("char_boraichodlc_a", "Dragon Breath"): {"d,b,1": "up_fire_spit", "d,b,1+bl": "ex_up_fire_spit",
                                              "d,f,1": "ground_fire", "d,f,1+bl": "ex_ground_fire",
                                              "d,f,2": "fire_spit", "d,f,2+bl": "ex_fire_spit"},
    ("char_reptile_a", "*"): {"d,f,3": "forceball", "d,f,3+bl": "ex_forceball",
                              "d,b,3": "slow_forceball", "d,b,3+bl": "ex_slow_forceball",
                              "b,f,4": "slide", "b,f,4+bl": "ex_slide", "d,f,1": "acid_spit",
                              "d,f,1+bl": "ex_acid_spit", "d,b,4": "klaw_pounce", "d,b,4+bl": "ex_klaw_pounce",
                              "d,b,2": "klaw_swipe", "d,b,2+bl": "ex_klaw_swipe",
                              "b,f,2": "reptilian_dash", "b,f,2+bl": "ex_reptilian_dash"},
    ("char_reptile_a", "Nimble"): {"d,d,3": "basilisk", "d,d,3+bl": "ex_basilisk"},
    ("char_raiden_a", "*"): {"b,f,3": "electric_fly", "b,f,3+bl": "ex_electric_fly", "d,b,1": "lightning",
                             "d,b,1+bl": "ex_lightning", "d,b,2": "vicinity_blast", "d,b,2+bl": "ex_vicinity_blast",
                             "d,f,2": "electrocute", "d,f,2+bl": "ex_electrocute", "d,b,3": "rising_thunder",
                             "d,b,3+bl": "ex_rising_thunder"},
    ("char_raiden_a", "Displacer"): {"d,u": "teleport", "d,u+bl": "ex_teleport"},
    ("char_tremor_a", "*"): {"d,b,3": "rock_drop", "d,b,3+bl": "ex_rock_drop", "d,d,4": "ground_pulse",
                             "d,d,4+bl": "ex_ground_pulse", "b,f,2": "rock_toss", "b,f,2+bl": "ex_rock_toss",
                             "b,f,4": "rolling_stone", "b,f,4+bl": "ex_rolling_stone", "d,b,2": "stone_punch",
                             "d,b,2+bl": "ex_stone_punch", "d,b,1": "stone_shatter", "d,b,1+bl": "ex_stone_shatter"},
    ("char_tremor_a", "Crystalline"): {"d,d,1": "krystallization", "d,d,1+bl": "ex_krystallization",
                                       "d,f,3": "summon_krystal", "d,f,3+bl": "ex_summon_krystal"},
}


def special_name(character: str, variation: str | None, notation: str) -> str | None:
    """'d,b,1' for Hellfire Scorpion -> 'fireball' (None if the bot has no such macro)."""
    base = character[:-1] + "a" if character.startswith("char_") else character
    return (SPECIAL_INPUTS.get((base, variation or ""), {}).get(notation)
            or SPECIAL_INPUTS.get((base, "*"), {}).get(notation))


DEFAULT_VARIATION = {"char_scorpion_a": "Ninjitsu", "char_subzero_a": "Grandmaster"}


def string_macro(inp: str) -> Macro:
    """A kombo string from the move data, e.g. 'b+1,2,1': each hit is tapped
    in turn, quickly, which the game buffers into the string."""
    steps = []
    for hit in inp.split(","):
        steps.append((hit, TAP))
        steps.append(("n", 2))
    return macro(inp, *steps)


# -- pro tech: cancels, runs and full combo routes (docs/HELLFIRE.md) ---------

def route_steps(spec: str) -> tuple[Step, ...]:
    """A combo route written as space-separated tokens:

        2,1  f+4  b+1,2   a normal or string, each hit tapped (like string_macro)
        ~d,b,4            special motion, last button with the last direction
        ~b,f,?1           the motion, then hold its last direction up to 6 frames
                          until the starter hits (else stop), then the button
        ?24               hit-confirm: wait up to 24 frames for hitstun, else stop
        ?3[spec]          12-18 hit-confirm (3 frames), and if he is not hit play spec
                          instead and end there (the raw-4 branch, RAW4)
        ?+60              wait up to 60 frames for a NEW hit (one landed after this
                          step began: the special a conversion cancelled into),
                          else stop; the bot back in neutral (a whiff) stops
        !20               wait up to 20 frames for the opponent to be in a comboable
                          hit state (a landed spear, any source), else stop
        up90              wait up to 90 frames for him to start getting up from a
                          knockdown, else stop (oki off his real get-up)
        down              go on only if he is down or still being hit (0x46xx),
                          else stop at once
        guard30          block up to 30 frames, crouching unless an overhead comes
        guard24.24        the same, ending early only after 24 calm frames (Step.guard_calm, 3 by default)
        r                 wait until the bot can act again (at most 160 frames)
        r-4               the same, let go 4 frames sooner (Step.lead): for a special's
                          motion after a link, entered during the recovery (12-06)
        w20               20 frames of nothing
        walk8 bwalk8      walk forward / back 8 frames
        air180            in the air: wait until the gap (when the next input
                          lands) is at most 180 and the bot is not rising; landed
                          first: stop (the jump-in's air attack)
        land60            in the air: wait until the bot (when the next input
                          lands) is at most 60 high, then go on (a ground attack
                          just before touchdown comes out on landing)
        af22.110          in a jump: wait until the bot has been in the air 22
                          frames (when the next input lands), then go on if he
                          is within 110 (else up to 5 frames more for it);
                          landed or out of reach: stop (an empty jump)
        uhold ufhold      hold up (up-forward) until the bot is in the air: the
                          jump comes out on its first free frame (at most 160)
        run8              f, then f+block held 8 frames (a run)
        fbc6.8            fireball run cancel: d,b,1, hold 1 for 6 frames, then
                          f, f+block (1 still held) and run 8 frames
        fbt6.8            the same after a hit-confirmed fireball cancel
                          (`3 ~d,?b,1 fbt6.8`): hold 1, f, f+block, run (12-15)
        a2a110            in the bot's jump: wait until he will be within 110 (in
                          his jump, or on the ground once the bot comes down),
                          then go on (the air attack); landed first, or too late
                          for an air attack to come out (Env.A2A_AIR_LAST): stop
        a2a110p           the same timed for the neutral-jump punch (12-06)
        jf ju jb          jump forward / up / back
        j1 .. j4          button in the air
        xray              X-ray (needs three bars)
        ?b24              block-confirm: wait up to 24 frames for him to block
                          this macro's attack and go on; else stop
        ?b24[spec]        the same, and if it hits instead play spec and end there
        [2,1|th|d+1]      one of these, at random each time (each may be a spec)
        ready             wait until the bot can act (up to 60 frames; ready40: 40);
                          knocked down, getting up or being hit: stop
        near180           let a run-in close to 180 (up to 30 frames; near180.40:
                          40), then go on; if the run ends short, stop it and stop
        ~b,?f,1[w1 2]     12-15 the same, and if the starter does not hit play w1 2 instead
                          (the rest of a string) and end there
        ~b,?f,1           12-06 hit-confirm cancel: the motion's first direction
                          (2 frames), then hold it up to FIRST_HOLD frames (~b,?f9,1:
                          9) until the starter hits (else stop), then the last
                          direction WITH the button. Blocked or whiffed, the motion
                          is never finished, so no special comes out (the game
                          counts a button pressed up to ~12 frames BEFORE the
                          motion: b+1 then b,f threw a blocked spear, 4 then b,f a
                          Takedown); a hit cancels 2 frames sooner than ~b,f,?1
        {@c a|@g150 b|c}  the first alternative whose @-conditions all hold now
                          (Env._best_ok: @c he is cornered, @mid he is not, @g150
                          gap at most 150, @far140 gap at least 140, @s50 stamina,
                          @m1 bars of meter, @aura Flame Aura free, @h11 his life
                          above 11%, @k7.5 his life at most 7.5%); none: stop
    """
    out: list[Step] = []
    for tok in _route_tokens(spec):
        if tok.startswith("{") and tok.endswith("}"):
            alts = []
            for alt in _route_alts(tok[1:-1]):
                parts = alt.split(None, 1)
                conds = []
                while parts and parts[0].startswith("@"):   # leading @-conditions only
                    conds.append(parts[0][1:])
                    parts = parts[1].split(None, 1) if len(parts) > 1 else []
                alts.append((tuple(conds), route_steps(parts[0] + (" " + parts[1] if len(parts) > 1 else ""))
                             if parts else ()))
            out.append(Step(frames=0, best=tuple(alts)))
            continue
        if tok.startswith("?b"):
            m = re.fullmatch(r"\?b(\d*)(?:\[(.*)\])?", tok, re.S)
            if m is None:
                raise ValueError(f"bad block-confirm token {tok!r}")
            out.append(Step(frames=int(m.group(1) or 24), until_block=True,
                            on_hit=route_steps(m.group(2)) if m.group(2) else ()))
            continue
        if tok.startswith("[") and tok.endswith("]"):
            out.append(Step(frames=0, choice=tuple(route_steps(a) for a in _route_alts(tok[1:-1]))))
            continue
        m = re.fullmatch(r"ready(\d*)", tok)
        if m:
            out.append(Step(frames=int(m.group(1) or 60), until_ready=True))
            continue
        m = re.fullmatch(r"near(\d+)(?:\.(\d+))?", tok)
        if m:
            out.append(Step(frames=int(m.group(2) or 30), if_near=float(m.group(1))))
            continue
        if tok.startswith("~"):
            miss = ()
            mm = re.fullmatch(r"(~[^\[]*)\[(.*)\]", tok, re.S)
            if mm:                                     # ~d,?b,1[spec] (12-15): spec when it does not hit
                tok, miss = mm.group(1), route_steps(mm.group(2))
            parts = tok[1:].split(",")
            dirs, last = parts[:-1], parts[-1]
            q = [k for k, d in enumerate(dirs) if d.startswith("?")]
            if q:
                # ~d,?+b,1 (12-15): hold until a NEW hit (the starter's own, inside a combo where earlier
                # hits would pass the plain confirm at once)
                m = re.fullmatch(r"\?(\+?)([udfb](?:\+[udfb])*)(\d*)", dirs[q[0]])
                if m is None or q[0] != len(dirs) - 1 or q[0] == 0 or last.startswith("?"):
                    raise ValueError(f"bad first-direction confirm {tok!r} (want ~b,?f,1)")
                head, fin = dirs[:-1], m.group(2)
                out += [step(d, 2) for d in head]
                out.append(dataclasses.replace(step(head[-1], int(m.group(3) or FIRST_HOLD)),
                                               until_hit=True, hold=True, fresh=bool(m.group(1)), on_miss=miss))
                out.append(dataclasses.replace(step(f"{fin}+{last}", TAP), special=fin != head[-1]))
                continue
            if miss:
                raise ValueError(f"a [miss] branch needs a first-direction confirm (~d,?b,1[...]): {tok!r}")
            out += [step(d, 2) for d in dirs]
            if last.startswith("?") and dirs:
                last = last[1:]
                out.append(dataclasses.replace(step(dirs[-1], 6), until_hit=True, hold=True))
            out.append(dataclasses.replace(step(f"{dirs[-1]}+{last}" if dirs else last, TAP),
                                           special=len(set(dirs)) >= 2))
        elif re.fullmatch(r"\?\d+\[.*\]", tok, re.S):
            # ?3[spec] (12-18): hit-confirm, and if he is not hit (blocked, whiffed, the wait runs out) play spec
            # instead of dropping the rest, and end the macro there (Step.on_miss, as ~d,?b,1[spec])
            m = re.fullmatch(r"\?(\d+)\[(.*)\]", tok, re.S)
            out.append(Step(frames=int(m.group(1)), until_hit=True, on_miss=route_steps(m.group(2))))
        elif tok.startswith("?+"):
            out.append(Step(frames=int(tok[2:] or 60), until_hit=True, fresh=True))
        elif tok.startswith("?"):
            out.append(Step(frames=int(tok[1:] or 24), until_hit=True))
        elif tok == "!" or re.fullmatch(r"!\d+", tok):
            out.append(Step(frames=int(tok[1:] or 20), now_hit=True))
        elif tok == "up" or re.fullmatch(r"up\d+", tok):
            out.append(Step(frames=int(tok[2:] or 90), until_getup=True))
        elif tok == "down":
            out.append(Step(frames=0, if_down=True))
        elif tok.startswith("guard"):
            n_, _, c_ = tok[5:].partition(".")
            out.append(Step(frames=int(n_ or 30), guard=True, guard_calm=int(c_ or 3)))
        elif tok == "r" or re.fullmatch(r"r\d+", tok):
            out.append(Step(frames=int(tok[1:] or 160), until_free=True))
        elif re.fullmatch(r"r-\d+", tok):
            out.append(Step(frames=160, until_free=True, lead=int(tok[2:])))
        elif re.fullmatch(r"air\d+", tok):
            out.append(Step(frames=60, air_gap=float(tok[3:])))
        elif re.fullmatch(r"af\d+(?:\.\d+)?", tok):
            t, _, g = tok[2:].partition(".")
            out.append(Step(frames=60, air_frame=int(t), air_reach=float(g or 0)))
        elif tok in ("uhold", "ufhold"):
            out.append(Step(frames=160, hold_jump="u" if tok == "uhold" else "u+f"))
        elif re.fullmatch(r"land\d+", tok):
            out.append(Step(frames=60, land_z=float(tok[4:])))
        elif re.fullmatch(r"b?walk\d+", tok):   # walk forward (walk8) / back (bwalk8) N frames
            out.append(step("b" if tok[0] == "b" else "f", int(tok.lstrip("b")[4:])))
        elif tok.startswith("w"):
            out.append(Step(frames=int(tok[1:]), obs_wait=True))
        elif tok.startswith("run"):
            out += [step("f", 2), step("n", 2), step("f+bl", int(tok[3:] or 8))]
        elif tok.startswith("fbc"):
            hold, _, run = (tok[3:] or "6").partition(".")
            out += [step("d", 2), step("b", 2), step("b+1", TAP), step("1", int(hold)),
                    step("f+1", 2), step("1", 2), step("f+1+bl", int(run or 6))]
        elif re.fullmatch(r"fbt\d+(?:\.\d+)?", tok):
            # 12-15 the FBC's tail after a hit-confirmed fireball cancel (`~d,?b,1 fbt6.8`): 1 held,
            # then the run with 1 still held, as fbcH.R after its d,b,1
            hold, _, run = tok[3:].partition(".")
            out += [step("1", int(hold)), step("f+1", 2), step("1", 2), step("f+1+bl", int(run or 6))]
        elif re.fullmatch(r"a2a\d+p?", tok):
            out.append(Step(frames=50, a2a=float(tok[3:].rstrip("p")), a2a_punch=tok.endswith("p")))
        elif re.fullmatch(r"jin(?:\.\w+)?", tok):
            out.append(Step(frames=40, jump_in=tok[4:] or "mid"))
        elif tok in ("jf", "ju", "jb"):
            out.append(step({"jf": "u+f", "ju": "u", "jb": "u+b"}[tok], 3))
        elif re.fullmatch(r"j[1-4]", tok):
            out.append(step(tok[1], TAP))
        elif tok == "xray":
            out.append(step("st+bl", TAP))
        else:
            for hit in tok.split(","):
                out += [step(hit, TAP), step("n", 2)]
    return tuple(out)


def _route_tokens(spec: str) -> list[str]:
    """Split a route on spaces, keeping each [...] group whole."""
    out, buf, depth = [], "", 0
    for ch in spec:
        depth += (ch in "[{") - (ch in "]}")
        if ch.isspace() and depth == 0:
            if buf:
                out.append(buf)
            buf = ""
        else:
            buf += ch
    if depth:
        raise ValueError(f"unbalanced [ ] or {{ }} in route {spec!r}")
    if buf:
        out.append(buf)
    return out


def _route_alts(body: str) -> list[str]:
    """'2,1|th|d+1' -> its alternatives (| inside a nested [...] or {...} stays)."""
    out, buf, depth = [], "", 0
    for ch in body:
        depth += (ch in "[{") - (ch in "]}")
        if ch == "|" and depth == 0:
            out.append(buf)
            buf = ""
        else:
            buf += ch
    out.append(buf)
    return [a.strip() for a in out if a.strip()]


# 12-09 (Env.string_watch): with the watch on, the
# two-hit starters enter their cancel's motion first and hold its first direction
# for the 2nd hit (the 12-06 first-direction confirm `~d,?b,4`) instead of
# `?24 ~d,b,4`, so a 2nd hit landing after a blocked 1st still makes the cancel
# (the old form is doomed then: the motion's 3 inputs after the hit, net delay 3).
# Lab (tools/late_link_lab.py, delay 3): on a clean hit and on a full block the
# same as the old form (36.8%; stops, no special on block). train.py
# --string-watch on sets WATCH_FORMS before it builds the action set.
WATCH_FORMS = False
_WATCH_STARTS = (("2,1 w14 ?24 ~d,b,4", "2,1 w14 ~d,?b,4"),
                 ("b+1,2 w12 ?30 ~d,b,4", "b+1,2 w12 ~d,?b,4"),
                 ("2,1 w14 ?24 ~b,f,1", "2,1 w14 ~b,?f,1"))


def watch_form(spec: str) -> str:
    """A route spec with its two-hit starter's cancel as a first-direction
    confirm (WATCH_FORMS); any other spec unchanged."""
    for old, new in _WATCH_STARTS:
        if spec.startswith(old):
            return new + spec[len(old):]
    return spec


def route(name: str, spec: str) -> Macro:
    return Macro(name, route_steps(watch_form(spec) if WATCH_FORMS else spec))


# Timings measured in Practice on 2026-12-02 (tools/combo_lab.py, Training
# Room, from point blank, vs the standing Grandmaster Sub-Zero dummy). The
# wait before a special cancel puts the special input after the string's last
# hit lands (earlier, the special cancels the string before it hits);
# `r` times each link from the moment Scorpion can act again. Damage per
# route is what the dummy lost, Flame Aura's burn included.
# 12-07 (an overhead air attack into the Forward + 4 takedown cannot be
# blocked when the frames are perfect; a Hellfire Scorpion did it to the bot
# online for 35.8 and 40.2): f+4 pressed in the air after the jump-over j2 hits
# comes out as the string attack2jumpforward_4towards on the landing frame (no
# landing recovery), and he cannot block it. Lab 12-07 (AUTO dummy, can-block
# flags, Training Room): the string comes out when the f+4 lands 1 to ~13
# frames after the j2 hits (`w{e} f+4` after the j2's press: e 11-24 offline;
# 10 or less = nothing, 26+ = the ground f+4 after landing, blocked); here it
# is hit-confirmed (?+20: a whiffed j2 stops the route) and pressed 4 frames
# after, which also lands inside at the online delay. 0 frames he could block
# from the first hit to the takedown, 0 AUTO blocks, 2 of 2 each: f+4 start 38.8
# (delay 3: 39.5 with _POS_TAIL's string ending), b+1,2 start 36.1 (delay 3:
# 36.8). The old tail (`j2 r f+4`, below) pressed f+4 after landing.
J2_STRING = "j2 ?+20 w4 f+4 ?+50 ~b,f,4 r"
_AURA_TAIL = ("r 2,1,4 w24 ?24 ~d,b,3 r 2,1 w14 ?24 ~b,f,1 r jf w{d} " + J2_STRING)
# 12-03, measured with the game's own can-block flags (tools/lab_core.py
# can_block) and the Practice dummy on AUTO block (blocks everything it is
# allowed to): after the jump-over j2 in the old _AURA_TAIL (`jf w{d} j2 r
# f+4 w22 ?24 ~b,f,4 r`) he has 22-23 frames to block the f+4~takedown (an
# overhead), so the old routes' damage past it (the 49-53% below) only lands
# on someone who does not block; true combo ~33%. _TIGHT_TAIL links the spear
# straight into f+4~takedown: no frame from the first hit to the last where
# he could block (AUTO dummy: 0 blocks).
_TIGHT_TAIL = ("r 2,1,4 w24 ?24 ~d,b,3 r 2,1 w14 ?24 ~b,f,1 r "
               "f+4 w22 ?24 ~b,f,4 r")
_SPEAR_TAIL = "r f+4 w20 ?24 ~d,b,4 " + _TIGHT_TAIL    # after a spear lands
# 12-06 (routes from the lab, AUTO dummy): where a route leaves him
# decides the tail ("pick the best corner combos that leaves the enemy player
# still in the corner"). The teleport always comes out behind him, even with
# him flat against the wall (bot at y 1299, him 1207 right after it), so a
# teleport route in the corner swaps sides and carries him out (~560 from the
# wall at the end, the bot nearer it); his slam route (spear, slam, air hit,
# no teleport) ends with him still at the wall; from the bot's own corner the
# teleport route swaps him into it.
# His ending, 2,1 ~ fireball run cancel, 1,1,4 ~ takedown (+1.2 over f+4 ~
# takedown); the run needs ~75 stamina (bots.FBC_STAMINA), else the old ending.
# 12-07: first, with him not cornered, the jump-over j2 and the f+4 string ~
# takedown (J2_STRING; no stamina needed): lab, delay 3, no meter, f+4 start,
# 39.5 true vs 39.1 with the run ending (2 of 2 each, 0 AUTO blocks). Cornered
# (his back within 220 of the wall) the jump-over is not measured: as before.
_FBRC_END = ("{@mid jf w17 " + J2_STRING + "|@s75 2,1 w14 ?24 fbc6.8 near180 1,1,4 w24 ?24 ~b,f,4 r"
             "|f+4 w22 ?24 ~b,f,4 r}")
# 12-06 meter audit: at three bars the teleport route ends 2,1 ~ X-ray instead
# of 2,1 ~ spear and his ending. Lab, delay 3, the dummy blocking whenever it
# could (all true combos): f+4 ~ aura 50.31 (38.35 without), 2,1 / b+1,2 ~ aura
# 46.99, 2,1,4 ~ teleport 47.43, a spear then f+4 ~ aura 39.39 (27.6), a spear
# then 2,1,4 ~ teleport 37.59 (22.3); the guide's 50-52% route (f4~db4,
# 214~db3, 21~X-ray). From the corner too: the teleport swaps sides and the
# X-ray throws him back (50.31, him 202 from the wall after it); the slam route
# with an X-ray swapped him out (41-42). Before this the bars only ever went into
# EX moves (EX Hell Fire 82% of them, +3% damage a bar; the X-ray is +4-9% a bar).
# The bars are kept when the normal ending already kills: @h11, his life above
# 11% when the X-ray would be pressed (the spear and his ending deal 9.3 from
# there; the spear routes' second spear 1.5-2.3: @h3).
_TELE_END = "{@m3 @h11 xray r|~b,f,1 ?+60 r " + _FBRC_END + "}"
_TELE_REST = "~d,b,3 ?+50 r 2,1 w14 ?24 " + _TELE_END      # a string's teleport cancel on
# after f+4 ~ aura: 38.35 (his route; a j2 jump-in first 39.52, with an EX aura 42.08)
_TELE_TAIL = "r 2,1,4 w24 ?24 " + _TELE_REST
# The teleport and the X-ray each swap sides (lab 12-06: a jump-in crossing
# over him in the corner, then the teleport route and the X-ray, left the bot
# in the corner and him 748 out; with no teleport, f+4 ~ aura, 2,1,4 ~ X-ray,
# 46.61 and him back on the wall side). So with the bot cornered (it crossed
# over him, or he has it pinned) the X-ray goes without the teleport, and its
# swap puts him in the corner; the X-ray from after the 2,1,4 only when the
# teleport route would not kill from there (~16%): @h17.
_BC_XRAY = "r 2,1,4 w24 ?24 {@h17 xray r|" + _TELE_REST + "}"
# after 2,1,4 ~ aura, him cornered: 37.17, him still at the wall (a j1
# jump-in first 38.45, with an EX aura 41.16 / 40.18 without the jump-in)
_SLAM_HEAD = "r 2,1,4 w24 ?24 ~b,f,1 ?+60 uhold af23 j1 ?+40 r jf w12 j1 ?+40 r w12 "
_SLAM_TAIL = _SLAM_HEAD + "2,1 ?+30 r 2,1,4 w24 ?24 ~b,f,4 r"
# 12-06: after 3+ hits before the aura (a 2,1,4 starter, a jump-in) the juggle
# falls faster: online (links land a frame late, link_lead = net_delay - 1)
# the last 2,1,4 of _SLAM_TAIL whiffed its last hit and lost the takedown
# (2,1,4: 37.17 offline / 34.02 delay 3; jump-in 41.16 / 38.32). One string
# fewer lands at both (2,1,4: 36.2 / 36.2)
_SLAM_TAIL_SHORT = _SLAM_HEAD + "2,1,4 w24 ?24 ~b,f,4 r"
_POS_TAIL = ("{@m3 @bc " + _BC_XRAY + "|@m3 @h11 " + _TELE_TAIL      # X-ray at 3 bars, corner or not
             + "|@c " + _SLAM_TAIL + "|" + _TELE_TAIL + "}")
_POS_TAIL_EX = _POS_TAIL.replace("~b,f,4 r", "~b,f,4+bl r")             # EX takedown ender
# 12-04 (the fireball cancel is pressure, 2,1 ~ FBC ... attack
# attack attack; in real matches it was often useless: 69-74% of the FBCs
# came from neutral, the run-in was followed by an attack within 12 frames
# only 58% of the time). The run-in now always ends in an attack, picked at
# random: 2,1 twice as often (+2 on block, so the turn stays ours), a throw
# (beats a blocker), d+1 (6 frames, the fastest), pressed once the run has
# closed to 180 (near180: the run covers ~17 units a frame; measured reach
# 180-230). The run needs ~75 stamina (bots.py FBC_STAMINA), so back to back
# it turns into a dash.
_FBC_MIX = "[2,1|2,1|th|d+1]"
# 12-17 (online, FBCs work well, into throws most of all; so more throwing
# more at people who block after an FBC). On-record online (12-03..12-16, the index of 12-16 01:43): the run-in's
# finisher met a blocker (block stance or blockstun at its start) 16 times: the throw landed 8 of 8, 2,1 and d+1
# were blocked 15 of 15. All the bot's throws on a blocker landed 37 of 50; into his attack start-up 7 of 48 (29
# hit out of it), so the throw goes where he is blocking, not everywhere. FBC_READ (train.py --fbc-read): when he
# holds block as the bot sees him (Env._best_ok @guard, his state reaction_delay frames ago) once the run-in has
# closed, the finisher is the throw 3 times in 4 and 2,1 the 4th (not a throw every time for him to learn to
# escape); otherwise the mix as before. Every FBC finisher at once: the fbc and 2,1~fbc picks, the blocked 1,2,3's
# FBC (FBC_BLOCK) and the b+3 FBC (FBC_B3), in pro_macros and convert_routes.
FBC_READ = False
_FBC_MIX_READ = "{@guard [th|th|th|2,1]|" + _FBC_MIX + "}"


def fbc_read_spec(spec: str) -> str:
    """A spec with each FBC run-in's finisher read off his guard (FBC_READ); unchanged while it is off, and
    a finisher already read is left as it is."""
    if not FBC_READ:
        return spec
    keep = "\x00"
    return spec.replace(_FBC_MIX_READ, keep).replace(_FBC_MIX, _FBC_MIX_READ).replace(keep, _FBC_MIX_READ)


ROUTES: dict[tuple[str, str], dict[str, str]] = {
    ("char_scorpion_a", "Hellfire"): {
        # movement and pressure
        # `ready` first: from a crouch or block the f,f is lost (lab: run after
        # guard / block_low / crouch failed 3 of 3), and inside the previous
        # special the FBC's timed hold is (offline: run picked at 75+ stamina
        # ran 12%, fbc 28%)
        "run": "ready run8",
        "fbc": "ready fbc6.8 near180 " + _FBC_MIX,     # neutral: runs from frame ~19
        # block pressure (2,1 is +2) only off a blocked 2,1: a whiff stops,
        # a hit goes into the airtight aura route
        "2,1~fbc": "ready 2,1 w10 ?b24[~d,b,4 " + _TIGHT_TAIL + "] fbc16.6 near180 " + _FBC_MIX,
        # single cancels, hit-confirmed (the policy can chain these itself);
        # with --string-watch on, the two-hit ones play as watch_form (12-09)
        "2,1~aura": "2,1 w14 ?24 ~d,b,4",
        "b+1,2~aura": "b+1,2 w12 ?30 ~d,b,4",
        "f+4~aura": "f+4 w20 ?30 ~d,b,4",
        "2,1,4~tele": "2,1,4 w24 ?24 ~d,b,3",
        "1,2,3~tele": "1,2,3 w14 ?24 ~d,b,3",
        "2,1~spear": "2,1 w14 ?24 ~b,f,1",
        # b+3 is too short for a ?24 confirm (the spear came 24 frames late,
        # always blockable): motion first, hold f until b+3 hits, 1 next frame
        "b+3~spear": "b+3 w3 ~b,f,?1",
        "f+4~spear": "f+4 w20 ?30 ~b,f,1",
        # full routes (post-patch guide), hit-confirmed after the starter
        "R_aura_21": "2,1 w14 ?24 ~d,b,4 " + _AURA_TAIL,       # 49.6%
        "R_aura_b12": "b+1,2 w12 ?30 ~d,b,4 " + _AURA_TAIL,    # 50.3%
        "R_aura_f4": "f+4 w20 ?30 ~d,b,4 " + _AURA_TAIL,       # 52-53%, overhead
        "R_b3": "b+3 w3 ~b,f,?1 " + _SPEAR_TAIL,               # 25.6-25.8% true, low (old 3.0)
        "R_123": "1,2,3 w14 ?24 ~d,b,3 r run6 d+2 r",           # 25.1%
        # the aura route stopped before its ender, for a vortex reset (f+4 / b+3)
        "R_aura_21_open": "2,1 w14 ?24 ~d,b,4 r 2,1,4 w24 ?24 ~d,b,3 r 2,1 w14 ?24 ~b,f,1 r jf w{d} j2 r",
        # added after watching it play (2 December 2026): it would land a
        # spear and then just do another spear, and it was weak to mixups
        "guard": "guard30",
        "after_spear": "!20 " + _SPEAR_TAIL,
        "R_spear": "~b,f,1 ?60 " + _SPEAR_TAIL,                # 24.1% true (old 6.3)
        # a raw teleport still leaves him 11-12 frames to block the 2,1
        # (nothing links after it: 3, 1, d+1 all blocked, 12-03)
        "R_tele": "~d,b,3 ?50 r 2,1 w14 ?24 ~b,f,1 r f+4 w22 ?24 ~b,f,4 r",
        # 12-03 airtight routes, true combo damage (AUTO dummy blocked none)
        # 12-06: the ending by where he is (_POS_TAIL): corner, the slam route
        # (f+4 start 36.71, him at the wall); else the teleport route with his
        # fireball-run-cancel ending (f+4 start 38.35)
        "R_aura_f4_tight": "f+4 w20 ?30 ~d,b,4 " + _POS_TAIL,         # 38.0% before 12-06, overhead
        "R_aura_21_tight": "2,1 w14 ?24 ~d,b,4 " + _POS_TAIL,         # 35.0% before 12-06
        "R_aura_b12_tight": "b+1,2 w12 ?30 ~d,b,4 " + _POS_TAIL,      # 35.3% before 12-06
        # EX aura (1 bar, 40.5-41.1%); EX aura + EX takedown (2 bars, 42.5%).
        # With no meter an EX input comes out as the plain special (38.0%).
        "R_aura_f4_ex": "f+4 w20 ?30 ~d,b,4+bl " + _POS_TAIL,
        "R_aura_f4_ex2": "f+4 w20 ?30 ~d,b,4+bl " + _POS_TAIL_EX,
        # Hell Fire (unblockable, 27 f start-up) pressed the moment the bot
        # can act while he is down. 12-03 17:05, after the 38.0 route, AUTO
        # dummy: normal get-up +6.0, he could act 2 frames before it hit;
        # a delayed get-up makes it miss. Pressed on his get-up frame instead
        # (`up120 ~d,b,2`) it hits both but gives him 20-22 frames; 8 frames
        # after recovery, 11. Stops at once if he is not down.
        "oki_hf": "down ~d,b,2 r",
    },
    # 12-15: Bo' Rai Cho (Dragon Breath), the first superexploiter (docs/HISTORY.md 12-15 14:xx). The loop he
    # landed on the bot online (15 hits, 41.1%, a true combo; data/agents/1215_borai_lab/online_combos.json),
    # its waits taken from his presses timed against the hits in 8 of his loops: after the gas cloud hits
    # he jumps 36-57 frames later, j.2 23-26 frames after the jump press, b+2 on landing 9-12 after the j.2
    # hit; the Up Fire Spit pressed about 26 frames after the string's last press (the game holds it until
    # the last 3 has hit); 3 at +26-31 after an Up Fire Spit hit with the next Up Fire Spit rolled right
    # behind it (a cancel); f+1 at +24-28 after the last Up Fire Spit hit, Tumble Kicks pressed about 31
    # after the f+1. Not yet labbed as routes: the timings are his, the route waits are first guesses.
    ("char_boraichodlc_a", "Dragon Breath"): {
        # 12-15 (people run in on a blocked spear and hit the bot before it recovers; online 11 of
        # the 32 punished blocked spears were run or dash in): the run-in. Dash, run, then nothing pressed while
        # the run goes on (near: up to 40 frames) until 170 away, f+1 out of the run (its contacts: 129 away
        # median, 195 at most; the second pad lands its presses 3 frames late, ~33 units of his 11 a frame run)
        # into the f+1 gas route. Its slot was the plain 8-frame run: the exploiter never picked it (0 in 24
        # fights) and the people's demos never labelled it (their runs were labelled block, tools/human_runs.py)
        "run": "ready run4 near170.40 f+1 w20 ?24 {@m1 ~d,b,4+bl|~d,b,4} ?+60 w30 r {loop}",
        # 12-15: Bo' Rai Cho runs into the downed or gas-stunned bot and carries it to the corner
        # (online: 126 units a push on average, up to about 440; the run eats 25 stamina, then 1 a frame)
        "run_push": "down ready run60",
        "guard": "guard30",
        "R_f1_ufs": "f+1 w20 ?24 ~d,b,1",                    # his short conversion (7 online, 18.7%)
        "R_f1_tumble": "f+1 w21 ?24 ~d,b,3",                 # the loop's ender on its own (w21: the cancel)
        "R_gas_loop": "~d,b,4 ?+70 w36 r " + "{loop}",
        "R_exgas_loop": "~d,b,4+bl ?+70 w36 r " + "{loop}",
        "R_loop": "!20 r {loop}",                            # after a gas cloud that already hit
        # his f+1 ~ gas start: EX gas (14 of his 15 hits); the plain gas after f+1 leaves a 7-frame block gap,
        # the EX a true combo (lab 12-15, gap 100 and cornered): plain only without a bar
        "R_f1_gas": "f+1 w20 ?24 {@m1 ~d,b,4+bl|~d,b,4} ?+60 w30 r {loop}",
    },
    # 12-17 the Reptile partner: the plain run (the people's demos label it; 167 runs in their 26k decisions)
    ("char_reptile_a", "Nimble"): {
        "run": "ready run8",
    },
    ("char_raiden_a", "Displacer"): {
        "run": "ready run8",
    },
    ("char_tremor_a", "Crystalline"): {
        "run": "ready run8",
    },
}
# 12-15 lab (copy, P1 Bo' Rai Cho on a standing Scorpion): 3 then d, b, b+1 came out as Tumble Kicks: the game
# takes a button pressed up to ~12 frames before a motion, so the lone b frames finish d,b with the 3 still
# counted (d,b,3). He presses 1 on the same frame as back (online frames: 3 at +0, d +2-5, b+1 +8-10): the
# first-direction confirm ~d,?b,1 does that (d held until the 3 hits, then b+1), 3 of 3 Up Fire Spits;
# inside the loop it has to be ~d,?+b,1 (wait for the 3's own hit: the earlier hits passed ?b at once, b+1
# landed 5 frames after the 3 and Tumble Kicks came out).
# The waits for each Up Fire Spit's hit (?+) start 10 frames after its motion: right after the motion the
# hit before it (the 3,3, or the 3 it cancels) was still arriving and counted as the new one, so the next 3
# went in during the Up Fire Spit's recovery and was eaten (lab: the loop stopped after the first one). The
# 3 goes on the first free frame (r): his come 26-31 frames after the hit, and the first free frame is ~25.
# f+1 ~ Tumble Kicks is a cancel off the f+1's later hits (his: b+3 lands +31-35, Tumble Kicks +34-35);
# w27 put the b+3 at +37 and Tumble Kicks came out after the f+1 (+53), not as a cancel. The f+1 goes 5
# frames before the first free frame (r-5; it comes out +27 after the last Up Fire Spit's hit, his +26):
# with r it came out +29, its first hit missed the falling dummy and he could block 38 frames before the
# Tumble Kicks. Lab (corner, standing Scorpion): the whole loop a true combo, 41.1% (gas start).
# Midscreen the first Up Fire Spit carries him out of reach: the 3 after it whiffed (and an f+1 too), 25.5%
# to there. The rest only when he is cornered (@c, his back within Env.CORNER of the wall), else stop.
# 12-15 21:2x: in the partner fights (P2, the second pad, sim_delay 3) `3 ~d,?+b,1` never cancelled: the 3's hit
# was confirmed and its b+1 reached the game +5 after the hit (the person's +2, his Up Fire Spit out +4), nothing
# came out, and every corner loop stopped there at 10 hits, 30.7% (his: 15 hits 41.1%, docs/HISTORY.md 12-15 21:1x).
# He does not confirm the 3 (a juggle in the corner; it always reaches): `3 w3 ~d,?b,1` plays it on a count: 3
# frames of 3, 2 free (the token's own), w3, d 2, db 1, b+1 at +11 from the 3's press (its hit at +9 in the
# exploiter's fights, so +2 after it: his), d then db then b+1 with no lone b
# (a lone b frame made Tumble Kicks in the lab). ?b passes at once inside the juggle.
_BRC_LOOP = ("jf af20.130 j2 ?+40 land60 b+2,3,3 w24 ~d,b,1 w10 ?+60 "
             "{@c r 3 w3 ~d,?b,1 w10 ?+40 r 3 w3 ~d,?b,1 w10 ?+40 r-5 f+1 w21 ~d,b,3 r}")
ROUTES[("char_boraichodlc_a", "Dragon Breath")] = {
    n: s.replace("{loop}", _BRC_LOOP) for n, s in ROUTES[("char_boraichodlc_a", "Dragon Breath")].items()}
# Which older move each pro move begins with. A new move's network output
# starts as a copy of its starter's (tools/grow_net.py), and a demonstration
# of the plain starter does not count against the moves that extend it.
STARTER: dict[str, str] = {
    "run": "dash_f", "fbc": "fireball", "2,1~fbc": "2,1",
    "2,1~aura": "2,1", "b+1,2~aura": "b+1,2", "f+4~aura": "f4",
    "2,1,4~tele": "2,1,4", "1,2,3~tele": "1,2,3", "2,1~spear": "2,1",
    "b+3~spear": "b3", "f+4~spear": "f4",
    "R_aura_21": "2,1", "R_aura_b12": "b+1,2", "R_aura_f4": "f4", "R_b3": "b3",
    "R_123": "1,2,3", "R_aura_21_open": "2,1",
    "guard": "block_low", "after_spear": "spear", "R_spear": "spear", "R_tele": "teleport",
    "R_aura_f4_tight": "f4", "R_aura_21_tight": "2,1", "R_aura_b12_tight": "b+1,2",
    "R_aura_f4_ex": "f4", "R_aura_f4_ex2": "f4", "oki_hf": "hellfire",
    # 12-15 Bo' Rai Cho (Dragon Breath)
    "run_push": "dash_f", "R_f1_ufs": "f1", "R_f1_tumble": "f1", "R_gas_loop": "gas",
    "R_exgas_loop": "ex_gas", "R_loop": "jump_f", "R_f1_gas": "f1",
}
# hit-confirmed: same as the starter when blocked, more damage when it hits
# (guard: a block that also stops overheads)
CONFIRMED = {n for n in STARTER if "~aura" in n or "~tele" in n or "~spear" in n
             or n.startswith("R_")} | {"guard", "after_spear"}

# -- hit-confirm conversions (12-06) ------------------------------------------
# Chain any hit-confirmed move into something, the most
# damage the spot allows, and drop it when it is not connecting. The game's own
# can-block flag (12-06 lab): after every plain normal and the teleport he can
# block on the very frame Scorpion recovers (no links), so the only combos are
# special cancels, juggles and the spear's stun (51 frames). Cancel timing,
# AUTO-block dummy (true combo = he could not block the spear; scratchpad
# window sweep): 2, 3 cancel up to ~5-6 frames after contact (b+1 only up to
# 4, 12-06 b1 lab: Env.CANCEL_WINDOW, the one-frame confirm), 4 and
# 1,1 / 1,2 (after the second hit) much longer; 1, d+1, d+4 into the spear are
# blocked (too little hitstun), d+3 then b reads as a Teleport. Conversions hold
# the special's first direction while the hit is checked (route token
# "~b,?f,1"): blocked or whiffed, the motion never finishes and it stays the
# plain normal; on a hit the special, then a fresh-hit confirm (?+60), then the
# best tail the spot allows ({...}, Env._best_ok).
# After a spear the combo already holds, its second spear (in _TIGHT_TAIL)
# knocks him down ~300 away (lab 12-06, AUTO dummy: 0x460D at gap 307), so the
# f+4~Takedown after it always whiffed (every spear route "aborted" there).
# Ending on that spear: 27.6% from a 3 (2,1 or 2,1,4 into the Takedown instead:
# 26.8 / 27.3). In the corner a second 2,1,4~Teleport keeps him in the air
# (29.4%, the juggle search extends it: _CORNER_SPEAR).
# 22.3 from a 3; X-ray 37.59, with the bot cornered (no teleport, see _BC_XRAY) 34.83
_SPEAR_END = "r 2,1,4 w24 ?24 {@m3 @bc @h8 xray r|~d,b,3 r 2,1 w14 ?24 {@m3 @h3 xray r|~b,f,1 r}}"
_SPEAR_AURA_END = "r f+4 w20 ?24 ~d,b,4 " + _SPEAR_END                    # 27.6
_CORNER_SPEAR = ("r f+4 w20 ?24 ~d,b,4 r 2,1,4 w24 ?24 ~d,b,3 ?+50 "
                 "r 2,1,4 w24 ?24 ~d,b,3 ?+50 r")                         # 29.4, corner
_AFTER_SPEAR = ("{@m3 @h3 @aura " + _SPEAR_AURA_END + "|@c @aura " + _CORNER_SPEAR   # X-ray: 39.39
                + "|@aura " + _SPEAR_AURA_END + "|" + _SPEAR_END + "}")
_SPEAR_ANY = "?+60 " + _AFTER_SPEAR                                        # a spear just pressed
_AURA_OR_SPEAR_HELD = "{@aura ~d,?b,4 " + _POS_TAIL + "|~b,?f,1 " + _SPEAR_ANY + "}"
_AURA_OR_SPEAR = "{@aura ~d,b,4 " + _POS_TAIL + "|~b,f,1 " + _SPEAR_ANY + "}"
# 12-06 jump-ins (the bot needs to jump in without
# getting punished). Before this, jump_f was the jump alone and the
# bot's next pick waited for the landing: every jump-in was an empty jump.
# The air attack goes out 22 frames into the jump (af22; sweeps 12-06, AUTO
# dummy: 21-25 frames in hit from 113 to ~330 away midscreen, in front or as a
# cross-up, and in the corner from ~100 and ~200); further than 200 then, it
# is held and the empty jump lands clean. A hit converts by where he is: in
# the corner from ~200, j1 into his slam route keeps him at the wall (38.45,
# EX aura 41.16); from close in the corner the jump crosses over him, so j2
# into the teleport route, whose teleport swaps him back into the corner
# (39.52, EX aura 42.08); midscreen j2 into f+4 ~ aura and the teleport route
# (39.52 / 42.08). A bar of meter goes into the EX aura when there is one.
# Blocked or whiffed, the pick ends on landing and the policy picks next.
# At three bars the plain aura, so the bars are still there for the X-ray ender.
_AURA_TELE = ("{@aura @m3 @bc ~d,b,4 " + _BC_XRAY + "|@aura @m3 @h11 ~d,b,4 " + _TELE_TAIL
              + "|@aura @m1 ~d,b,4+bl " + _TELE_TAIL + "|@aura ~d,b,4 " + _TELE_TAIL
              + "|~b,f,1 " + _SPEAR_ANY + "}")
_AURA_SLAM = ("{@m3 @h11 " + _TELE_REST
              + "|@aura @m1 ~d,b,4+bl " + _SLAM_TAIL_SHORT + "|@aura ~d,b,4 " + _SLAM_TAIL_SHORT
              + "|~b,f,1 " + _SPEAR_ANY + "}")
# 12-06 (jump-ins = hit confirms = combos): the corner j1 row
# is picked at take-off, but the Very Hard CPU walks or attacks forward under
# the jump and the bot crosses over him: 6 of the 7 corner j1 hits (07:00-13:30)
# landed with the bot cornered and him outside. The slam ending's aura then threw
# him across the open screen (~390 away), its 2,1,4 whiffed and he punished (the 5
# with the aura free all ended at 14.3%; the lab's midscreen j1, 2,1,4 ~ aura gave
# 14.33). So the ending is picked after the 2,1,4, from where both are then (as
# the 2,1,4 conversion picks it): him still at the wall, the slam route as before;
# else 2,1,4 ~ teleport, whose swap puts him back on the wall side.
_AURA_SLAM_X = ("{@m3 @bc @h17 xray r|@m3 @h11 " + _TELE_REST
                + "|@c @aura @m1 ~d,b,4+bl " + _SLAM_TAIL_SHORT + "|@c @aura ~d,b,4 " + _SLAM_TAIL_SHORT
                + "|@c ~b,f,1 " + _SPEAR_ANY + "|" + _TELE_REST + "}")
_JUMP_IN = ("{@c @g150 jf af22.200 j2 ?+40 land60 f+4 w20 ?24 " + _AURA_TELE
            # (both corner rows only from where an air attack reaches: Env.JUMP_REACH)
            + "|@c @g356 jf af22.200 j1 ?+40 land60 2,1,4 w24 ?24 " + _AURA_SLAM_X
            # 12-06: from 203-237 the j1 hits high (height ~160) and what is pressed
            # as it lands is its jump string (j1~2, j1~f+4), which pushes him away
            # midscreen (f+4: 6.4%, 2,1,4 -> aura: 14.33). j1~2 cancels into the
            # spear 0-6 frames after it (delay 3: 2 and 4 linked, 6 did not): 28.0
            + "|@g202 jin ?+40 land60 f+4 w20 ?24 " + _AURA_TELE
            # 12-06 14:10 lab (AUTO dummy, delay 3): j1 then 2,1,4 ~ teleport and its
            # route: 33.15 true (j1~2 ~ spear: 28.45), with him put back on the wall side
            + "|@g237 jin ?+40 land60 2,1,4 w24 ?24 " + _AURA_SLAM_X
            + "|jin ?+40 land60 f+4 w20 ?24 " + _AURA_TELE + "}")
CONVERT: dict[tuple[str, str], dict[str, str]] = {
    ("char_scorpion_a", "Hellfire"): {
        "2": "2 " + _AURA_OR_SPEAR_HELD,                          # 34.0 (aura) / 26.1
        "3": "3 ~b,?f,1 " + _SPEAR_ANY,                            # 28.1
        "4": "4 ~b,?f,1 " + _SPEAR_ANY,                            # 30.1
        "b1": "b+1 ~b,?f,1 " + _SPEAR_ANY,                         # 37.39 (12-06 lab, true
        # combo 3 of 3 with the one-frame confirm; before it 0 of 7 in the lab and 0 of 13 hits
        # live: the spear button landed 1 frame past b+1's window, Env.CANCEL_WINDOW)
        "b3": "b+3 ~b,?f,1 " + _SPEAR_ANY,                         # 25.6 (R_b3)
        "1,1": "1,1 w4 ~b,?f,1 " + _SPEAR_ANY,                     # 26.8
        "1,2": "1,2 w4 ~b,?f,1 " + _SPEAR_ANY,                     # 26.8
        "f4": "f+4 w20 ?30 " + _AURA_OR_SPEAR,                     # 38.0 (R_aura_f4_tight)
        "2,1": "2,1 w14 ?24 " + _AURA_OR_SPEAR,                    # 35.0
        "b+1,2": "b+1,2 w12 ?30 " + _AURA_OR_SPEAR,                # 35.3
        # 12-06: him cornered and the aura free, 2,1,4 ~ aura into the slam
        # route (37.17, him still at the wall); else 2,1,4 ~ tele and on
        # 3 bars: X-ray 47.43; with the bot cornered straight from the 2,1,4 (42.39,
        # its swap puts him in the corner; 1,1,4 into the X-ray drops: 9.36)
        "2,1,4": ("2,1,4 w24 ?24 {@m3 @bc @h17 xray r|@m3 @h11 " + _TELE_REST
                  + "|@c @aura ~d,b,4 " + _SLAM_TAIL_SHORT + "|" + _TELE_REST + "}"),
        "jump_f": _JUMP_IN,                                        # 12-06 jump-in
        # 12-06 jump attacks off the plain jumps (jump-in punches give
        # the bot more overhead options and anti-airs), only when they reach (a2a):
        # lab, delay 3, a forward-jumping dummy taking off 90-140 away: the
        # neutral-jump kick (start-up 7, 12 active) hit 9 of 9 from 4-14 frames
        # into the jump and 0-10 frames after his take-off, in front and as he
        # crossed over (hit 36-118 out, him 37-270 up); the back-jump kick hit 3
        # of 4. Both 7%, and he lands knocked down ~250 away (a spear after it
        # whiffed: nothing combos), so the policy picks the oki next. On a
        # standing dummy 95-115 away the neutral-jump kick hit 20-30 frames in
        # (a 7% overhead knockdown; nothing linked after it either). Out of
        # reach the jump stays empty (jumping a fireball as before)
        # 12-06 08:00 the neutral jump's air attack is the PUNCH (j1 and j2 give the same
        # UP_AIR_ATTACK_PUNCH). Lab, delay 3, dummy jumping forward from 91-134 away:
        # the punch hit 16 of 16 pressed at his take-off or 4 frames after (the kick 2 of
        # 4), 7%; and when he was still far when the bot landed (gap 165-177, 6 of 6) a
        # spear on landing hit him in the air and the whole spear route followed: 35.96
        # true on the AUTO dummy (2 of 2). Closer (87-93 at landing, 3 of 3) the spear
        # passed under him: so the spear only from 140 out (@far140). On a grounded dummy
        # 97-112 away (njump_lab4, frames up when the punch starts): standing hit 21-28,
        # crouching 22/23-27 (it passes over his head before, whiffs at 28), an overhead
        # from 22 on; the env aims at 25 (lab with the macro: 7 of 7 hit, standing and
        # crouch-blocking, 7% each). Nothing links after it on the ground (it lands into
        # a recovery, state.LANDING_LAG)
        "jump": "ju a2a110p j1 ?+40 land60 {@far140 ~b,f,1 " + _SPEAR_ANY + "}",
        "jump_b": "jb a2a110 j3",
        # 12-06 hit-confirm audit (a hit confirm that can combo, even just
        # for 20-30%, should be comboed). Lab, delay 3, dummy blocking whenever
        # it could (true combos): f+3 ~ spear and its route 28.05 (f3 had no
        # conversion: 24 hits vs Hard ~4% each); 1,1,4 ~ teleport, 2,1 ~ spear and
        # the teleport route's ending 26.97 (~d,b,3 then a run-in d+2 whiffed:
        # 12.97; d+2 with no run 22.58). Tried and left alone: b+3,2,f+2 and b+3,2
        # (the spear never came out), b+1,2,1 ~ teleport (its follow-up blocked),
        # d+1 / d+3 / d+4 / 1 ~ spear (always blocked: too little hitstun),
        # b+2 into a run and 2,1,4 (blocked), 1,2,3 ~ teleport into 2,1 (blocked)
        "f3": "f+3 ~b,?f,1 " + _SPEAR_ANY,                         # 28.05
        "1,1,4": "1,1,4 w14 ?24 " + _TELE_REST,                     # 26.97
        # the single cancels (ROUTES: "the policy can chain these itself") stopped
        # at the special even when it hit; vs Hard 12-06 they started 1-8 combos
        # each in 13 runs, mostly ending there, as the next pick was rarely the
        # follow-up. Hit-confirmed, they now play it (lab, as above): 2,1 ~ spear
        # 27.75, b+3 ~ spear 26.05, f+4 ~ spear 30.05, the ~ aura ones as the
        # tight routes (2,1 and b+1,2 36.34, f+4 39.1), 2,1,4 ~ teleport as the
        # 2,1,4 conversion's teleport branch, 1,2,3 ~ teleport as the 1,2,3 one
        "2,1~spear": "2,1 w14 ?24 ~b,f,1 " + _SPEAR_ANY,
        "b+3~spear": "b+3 w3 ~b,f,?1 " + _SPEAR_ANY,
        "f+4~spear": "f+4 w20 ?30 ~b,f,1 " + _SPEAR_ANY,
        "2,1~aura": "2,1 w14 ?24 ~d,b,4 " + _POS_TAIL,
        "b+1,2~aura": "b+1,2 w12 ?30 ~d,b,4 " + _POS_TAIL,
        "f+4~aura": "f+4 w20 ?30 ~d,b,4 " + _POS_TAIL,
        "2,1,4~tele": "2,1,4 w24 ?24 {@m3 @bc @h17 xray r|" + _TELE_REST + "}",
        "1,2,3~tele": "1,2,3 w14 ?24 ~d,b,3 {@s50 r run6 d+2 r|r}",
        # the run after the teleport only with the stamina for it (else the plain
        # string was masked below 50 stamina, as R_123 is): else end at the teleport
        "1,2,3": "1,2,3 w14 ?24 ~d,b,3 {@s50 r run6 d+2 r|r}",     # 25.1 (R_123)
        "spear": "~b,f,1 " + _SPEAR_ANY,
        "ex_spear": "~b,f,1+bl " + _SPEAR_ANY,
        "after_spear": "!20 " + _AFTER_SPEAR,
        "R_spear": "~b,f,1 " + _SPEAR_ANY,
        "R_b3": "b+3 ~b,?f,1 " + _SPEAR_ANY,
    },
}

# Gaps left as fields ("*" = every route); d = when the jump-over 2 is pressed
# (14-20 all land). tools/combo_lab.py can re-measure them and saves to
# data/moves/pro_gaps.json.
GAPS: dict[tuple[str, str], dict[str, dict[str, int]]] = {
    ("char_scorpion_a", "Hellfire"): {"*": dict(d=17)},
}
GAPS_FILE = "pro_gaps.json"


def _load_tuned_gaps() -> None:
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "moves" / GAPS_FILE
    if not p.exists():
        return
    for k, per_route in json.loads(p.read_text()).items():
        char, var = k.split("/")
        table = GAPS.setdefault((char, var), {"*": {}})
        for name, gaps in per_route.items():
            table.setdefault(name, {}).update({g: int(x) for g, x in gaps.items()})


_load_tuned_gaps()


def costume_a(character: str) -> str:
    """12-10: the route tables are keyed by costume a ('char_scorpion_a'); the player's
    fighter online is costume j (also m, v, p, b, n, c), and the lookups that took his
    fighter's name as it is found nothing: the aura anti-air and the Goro stomp escapes
    were off in every online fight in another costume. Costumes share the moves."""
    return character[:-1] + "a" if character.startswith("char_") and character[-2:-1] == "_" else character


def route_gaps(character: str, variation: str | None, name: str) -> dict[str, int]:
    character = costume_a(character)
    table = GAPS.get((character, variation or ""), {})
    g = dict(table.get("*", {}))
    g.update(table.get(name, {}))
    return g


def fill_gaps(spec: str, gaps: dict[str, int]) -> str:
    """A route's gap fields ({d}) filled in; {...} best-of groups left alone
    (12-06: str.format read their braces as fields)."""
    return re.sub(r"\{(\w+)\}", lambda m: str(gaps[m.group(1)]) if m.group(1) in gaps else m.group(0), spec)


# 12-10 meter close-out (only when it wins a round for
# the bot; 12-10, after a mirror lost both rounds with him at 17% and 15% and the
# bot's 3 bars unspent). A route's takedown ender is thrown EX only when the EX one kills
# and the plain one would not: one bar held, his life above the plain takedown's damage
# there and at most the EX one's. Unscaled (move table) 11 and 15; at a route's end the
# combo scaling cuts both, by how much depends on what came before, so each ender takes the
# window measured for its lead-in (CLOSEOUT_CTX: the text right before it in its
# alternative); an ender with an unmeasured lead-in stays plain. Lab 12-10 06:2x-06:4x (copy
# slot 3, delay 3, standing Raiden, AUTO block, true combos, 0 blocked): after the spear's
# jump-in, R_aura_f4 plain 3.9 / EX 5.1, R_aura_21 and R_aura_b12 3.7 / 4.9; the corner
# slam's 2,1,4 ender 2.4 / 3.3. Each window is 0.1 inside both (an EX that surely kills).
# Not measured yet: the FBC ending (near180 1,1,4), the bare f+4 ending (f+4 w22 ?24), the
# short corner slam (w12 2,1,4). (12-10 07:xx correction: the lab's "R_spear / R_b3: the
# takedown did not land at all" was their ROUTES text, which CONVERT replaces; the live
# R_spear, R_b3 and after_spear end at the second spear, _SPEAR_END, with no takedown.)
# Off (CLOSEOUT False) until lab, copies, online; train.py --closeout on.
CLOSEOUT = False
CLOSEOUT_CTX = (
    ("j2 ?+20 w4 f+4 ?+50", (3.6, 4.8)),          # after the spear's jump-in (56 enders)
    ("?+30 r 2,1,4 w24 ?24", (2.3, 3.2)),         # the corner slam (_SLAM_TAIL, 11)
)
CLOSEOUT_ROUTES = ("char_scorpion_a", "Hellfire")


def closeout_spec(spec: str, td: tuple[float, float] | None = None) -> str:
    """The spec with each plain takedown ender ('~b,f,4 r', not inside a [...] pick) whose
    lead-in is in CLOSEOUT_CTX as {@m1 @hP @kM ~b,f,4+bl r|~b,f,4 r} with that window; the
    others left plain. td: every ender with that window (tests)."""
    out, depth, i, pat = [], 0, 0, "~b,f,4 r"
    while i < len(spec):
        ch = spec[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if depth == 0 and spec.startswith(pat, i) and not spec.startswith(pat + "+", i):
            w = td
            if w is None:
                pre = spec[:i].rstrip()
                w = next((v for suf, v in CLOSEOUT_CTX if pre.endswith(suf)), None)
            if w is not None:
                out.append("{@m1 @h%g @k%g ~b,f,4+bl r|~b,f,4 r}" % w)
                i += len(pat)
                continue
        out.append(ch)
        i += 1
    return "".join(out)


# 12-10 EX flame aura (an EX flame aura at the start of the 37% routes makes them 40% or more, for one bar of
# meter). The 12-07 lab: the EX aura took the j2 jump-in route from 39.52
# to 42.08 and the cornered 2,1,4 ~ aura route from 37.17 to 40.18; online 12-09 R_aura_f4_ex did 42.84 true twice.
# Each plain aura cancel of a route goes EX with a bar held; where an X-ray branch follows it in the route, three
# full bars keep the plain aura for the X-ray (13-22% at a combo's end), as _AURA_TELE already does; alternatives
# reserved for the X-ray (@m3) keep theirs. Off (EX_AURA False) until lab, copies, online; train.py --ex-aura on.
EX_AURA = False
# 12-10: keep 2 bars, but when the match gets tight and the bot
# needs damage to close it out, it goes all out on offense. EX_RESERVE bars stay for a combo breaker: an EX
# aura only with a bar above them, or with any bar once the bot is closing (@all, Env.all_out). 0 = the 04:5x build.
EX_RESERVE = 2
_AURA_TOKS = ("~d,b,4", "~d,?b,4")
# 12-11: no EX route when the normal route kills. The close-out rule
# (CLOSEOUT) covers the takedown ender only; the EX aura groups went EX at any life once the bot was closing (12-11
# match 21: the conversion after 1,1 into an EX aura at his 5.6%). PLAIN_KILLS: an EX aura (the groups _ex_alts and
# reserve_written_ex build, and the bare one in the network's own EX routes) also needs his life above what the
# plain aura's combo deals from there (@hP), so the bar stays when the plain route kills. P per macro
# (AURA_PLAIN_REST): the online runs to 12-11 03:00, damage from the bot's plain Burner (pFuncBurner) to his first
# can-block frame; the median of the ones that went on (5% or more after the aura: the rest dropped at once, where an
# EX aura would not have killed either), floored. The EX aura adds about 3 to a finished route (12-07 lab: 39.52 to
# 42.08, 37.17 to 40.18), so with his life above P the bar can still decide the round. Macros with fewer than 8
# such: AURA_PLAIN_DEFAULT, the lowest median measured (f+4~spear, f3). train.py --plain-kills (auto = on online).
PLAIN_KILLS = False
AURA_PLAIN_REST = {
    "R_aura_b12_tight": 28.0, "R_aura_b12": 25.0, "b+1,2~aura": 30.0, "R_aura_21_tight": 30.0,  # n 122, 54, 42, 40
    "R_spear": 16.0, "f+4~spear": 9.0, "R_aura_f4_tight": 30.0, "R_b3": 15.0, "2,1~aura": 17.0,  # 39, 40, 23, 20, 11
    "2,1~spear": 14.0, "R_aura_21_open": 14.0, "R_aura_21": 30.0, "b+3~spear": 15.0, "2,1~fbc": 15.0,  # 11, 11, 9, 9, 8
    "3": 15.0, "b+1,2": 28.0, "2": 16.0, "4": 15.0, "b3": 15.0, "1,1": 14.0, "f3": 9.0,  # 103, 74, 17, 11, 13, 9, 9
    "ex_spear": 16.0,                                                                  # 29
    # the network's own EX routes: the plain tail of R_aura_f4_tight (the same f+4 into the aura)
    "R_aura_f4_ex": 30.0, "R_aura_f4_ex2": 30.0,
}
AURA_PLAIN_DEFAULT = 9.0


def plain_rest(name):
    """P for macro `name` (AURA_PLAIN_REST, else AURA_PLAIN_DEFAULT)."""
    return float(AURA_PLAIN_REST.get(name, AURA_PLAIN_DEFAULT)) if name is not None else AURA_PLAIN_DEFAULT


def _continuation(spec: str, i: int) -> str:
    """The text a route plays after position i: the rest of its alternative, then (its sibling alternatives
    skipped) whatever follows each enclosing {...} group."""
    out, depth, j, n = [], 0, i, len(spec)
    while j < n:
        ch = spec[j]
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            if depth == 0:                       # the end of the group around i: go on after it
                j += 1
                continue
            depth -= 1
        elif ch == "|" and depth == 0:           # the end of i's alternative: skip its siblings
            d, j = 0, j + 1
            while j < n and not (spec[j] in "]}" and d == 0):
                d += (spec[j] in "[{") - (spec[j] in "]}")
                j += 1
            j += 1
            continue
        out.append(ch)
        j += 1
    return "".join(out)


def _ex_alts(tok: str, xray: bool, pk: float | None = None) -> str:
    """The group an aura token becomes: three bars kept plain where an X-ray follows in the combo; EX with a bar above
    EX_RESERVE; EX with any bar when the bot is closing (@all); else plain. EX_RESERVE 0: {@m1 EX|plain} as built.
    pk (12-11 PLAIN_KILLS): each EX alternative also needs his life above pk% (@hP)."""
    ex, alts, need = tok + "+bl", [], EX_RESERVE + 1
    h = f"@h{pk:g} " if pk else ""
    if xray:
        alts.append("@m3 " + tok)                  # the bars are for the X-ray later in the combo
    if need <= 1:
        alts.append("@m1 " + h + ex)
    else:
        if not (xray and need >= 3):
            alts.append(f"@m{need} " + h + ex)     # a bar above the breaker reserve
        alts.append("@all @m1 " + h + ex)          # closing: no reserve
    alts.append(tok)
    return "{" + "|".join(alts) + "}"


def ex_aura_spec(spec: str, pk: float | None = None) -> str:
    """The spec with each plain aura cancel (~d,b,4 or ~d,?b,4, outside [...] picks and outside alternatives
    holding @m3) as the group _ex_alts builds: with EX_RESERVE 2, {@m3 X+bl|@all @m1 X+bl|X}, or {@m3 X|@all @m1
    X+bl|X} when an X-ray follows it in the route (EX_RESERVE 0: {@m1 X+bl|X} / {@m3 X|@m1 X+bl|X})."""
    n = len(spec)

    def keeps(j):                                # the alternative starting at j: @m3 among its leading conditions?
        conds = []
        while True:
            while j < n and spec[j] == " ":
                j += 1
            if j < n and spec[j] == "@":
                e = j
                while e < n and spec[e] not in " |}":
                    e += 1
                conds.append(spec[j:e])
                j = e
            else:
                return "@m3" in conds
    out, i, stack, kinds, pick = [], 0, [False], [], 0
    while i < n:
        ch = spec[i]
        if ch == "{":
            kinds.append(ch)
            stack.append(stack[-1] or keeps(i + 1))
        elif ch == "[":
            kinds.append(ch)
            pick += 1
        elif ch == "}":
            kinds.pop()
            stack.pop()
        elif ch == "]":
            kinds.pop()
            pick -= 1
        elif ch == "|" and kinds and kinds[-1] == "{":
            stack[-1] = stack[-2] or keeps(i + 1)
        elif pick == 0 and not stack[-1] and (i == 0 or spec[i - 1] in " {|"):
            tok = next((t for t in _AURA_TOKS if spec.startswith(t, i)
                        and (i + len(t) == n or spec[i + len(t)] in " |}")), None)
            if tok:
                e = i + len(tok)
                out.append(_ex_alts(tok, "xray" in _continuation(spec, e), pk))
                i = e
                continue
        out.append(ch)
        i += 1
    return "".join(out)


_EX_AURA_TOKS = tuple(t + "+bl" for t in _AURA_TOKS)


def reserve_written_ex(spec: str, pk: float | None = None) -> str:
    """12-10 pm: an alternative a route already writes as a one-bar EX aura (the jump-in conversions' {...|@aura @m1
    ~d,b,4+bl TAIL|...}) keeps the breaker reserve like the rest (EX_RESERVE, 2 bars): EX with a bar
    above the reserve (left out where an X-ray follows, so three bars stay for it), or with any bar once the bot is
    closing (@all). Slot 3, 08:41-16:00: the jump-ins' were the only combo EX auras under the reserve while not closing
    (6). Run after ex_aura_spec, so the alternative's own plain auras are already in their groups; alternatives
    holding @all (those groups) are left alone, and so is an EX aura outside any alternative (R_aura_f4_ex: the
    network's own pick of an EX route). EX_RESERVE 0: as written."""
    if EX_RESERVE < 1:
        return spec
    need = EX_RESERVE + 1
    out, i, n, kinds = [], 0, len(spec), []
    while i < n:
        ch = spec[i]
        if ch in "{[":
            kinds.append(ch)
        elif ch in "}]":
            if kinds:
                kinds.pop()
        if ch == "{" or (ch == "|" and kinds and kinds[-1] == "{"):
            j, conds = i + 1, []
            while True:                                  # the alternative's leading @-conditions
                while j < n and spec[j] == " ":
                    j += 1
                if j < n and spec[j] == "@":
                    e = j
                    while e < n and spec[e] not in " |}":
                        e += 1
                    conds.append(spec[j:e])
                    j = e
                else:
                    break
            tok = next((t for t in _EX_AURA_TOKS if spec.startswith(t, j)
                        and (j + len(t) == n or spec[j + len(t)] in " |}")), None)
            if tok and "@m1" in conds and "@all" not in conds:
                d, e = 0, j                              # the alternative ends at the next | or } of its group
                while e < n:
                    c = spec[e]
                    if c in "{[":
                        d += 1
                    elif c in "}]":
                        if d == 0:
                            break
                        d -= 1
                    elif c == "|" and d == 0:
                        break
                    e += 1
                body, others = spec[j:e], [c for c in conds if c != "@m1"]
                hk = [f"@h{pk:g}"] if pk and not any(c.startswith("@h") for c in others) else []   # 12-11 PLAIN_KILLS
                alts = []
                if not (need >= 3 and "xray" in _continuation(spec, j + len(tok))):
                    alts.append(" ".join(others + [f"@m{need}"] + hk + [body]))
                alts.append(" ".join(others + ["@all", "@m1"] + hk + [body]))
                out.append(ch + "|".join(alts))
                i = e
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def plain_kills_bare(spec: str, pk: float) -> str:
    """12-11 PLAIN_KILLS: each EX aura outside any {...} group or [...] pick (in the network's own EX routes,
    R_aura_f4_ex) as {@hP X+bl|X}: plain when his life is at most pk%."""
    out, i, n, depth = [], 0, len(spec), 0
    while i < n:
        ch = spec[i]
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif depth == 0 and (i == 0 or spec[i - 1] == " "):
            tok = next((t for t in _EX_AURA_TOKS if spec.startswith(t, i)
                        and (i + len(t) == n or spec[i + len(t)] == " ")), None)
            if tok:
                out.append("{@h%g %s|%s}" % (pk, tok, tok[:-3]))
                i += len(tok)
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def meter_spec(spec: str, name: str | None = None) -> str:
    """12-10: a route spec as the meter switches play it (EX_AURA, then CLOSEOUT); the string-watch form first,
    as route() would put it (route() leaves the result alone). name: the macro, for PLAIN_KILLS (12-11)."""
    if WATCH_FORMS:
        spec = watch_form(spec)
    if EX_AURA:
        pk = plain_rest(name) if PLAIN_KILLS else None
        spec = reserve_written_ex(ex_aura_spec(spec, pk), pk)
        if pk:
            spec = plain_kills_bare(spec, pk)
    if CLOSEOUT:
        spec = closeout_spec(spec)
    return spec


# 12-15 FBC on block (FBC pressure sprinkled in, the way human Hellfire
# Scorpions play; the bar: nothing lost). Online since 12-06 the Hellfire people who fought
# the bot cancelled a blocked 1,2,3 into the fireball run cancel 24 of 28 times (86%; 3 more threw the
# fireball without the run); b+3 36%, b+1,2 24%, 1,1,4 17%, 2,1 8%. Theirs after 1,2,3: the fireball 8
# frames after the 3's blocked contact, the run 15 after the fireball, 3-5 frames of run, then 3 / 1 /
# throw / 2, him still 8 frames in blockstun as the run starts; 5.1% dealt, 1.7% taken in the 2 s after
# (all 52 on-block FBCs). The bot's 1,2,3 routes stop on block, so it never did; its 2,1~fbc already has
# their 2,1 timing (fireball 6 after contact, run 15 after the fireball). On block the bot's 1,2,3 lands
# its last hit 41 frames after the 1's first frame (on hit 35; 2,1's last 26.5), so the fbc token starts
# w6 after the hit route's confirm: 2,1~fbc's 11.5 frames from the token to the contact. FBC_BLOCK (train.py
# --fbc-block RATE, default 0 = off) is the share of the 1,2,3 routes that play it, with the run's
# stamina (@s78, bots.PolicyBot.FBC_STAMINA); else the route as before. A hit plays the hit route either way.
FBC_BLOCK = 0.0
FBC_BLOCK_ROUTES = ("char_scorpion_a", "Hellfire")
FBC_BLOCK_NAMES = ("1,2,3", "1,2,3~tele", "R_123")
_FBC_BLOCK_START = "1,2,3 w14 ?24 "


def fbc_block_spec(spec: str, rate: float | None = None) -> str:
    """A 1,2,3 route (`1,2,3 w14 ?24 <hit route>`) with the fireball run cancel on block for `rate`
    of its plays (FBC_BLOCK), in 20ths; any other spec, or rate 0, unchanged."""
    rate = FBC_BLOCK if rate is None else rate
    if rate <= 0 or not spec.startswith(_FBC_BLOCK_START):
        return spec
    rest = spec[len(_FBC_BLOCK_START):]
    hit = "?24 " + rest
    blk = "?b24[" + rest + "] w6 fbc16.6 near180 " + _FBC_MIX
    k = max(1, min(20, round(rate * 20)))
    body = blk if k == 20 else "[" + "|".join([blk] * k + [hit] * (20 - k)) + "]"
    return "1,2,3 w14 {@s78 " + body + "|" + hit + "}"


# 12-15 22:3x FBC in a combo: people FBC after 38% of their b+3s that hit (8 of 21; after 1,2,3 4 of 12,
# after 3 2 of 49, b+1,2 2 of 22, 2,1 and 1,1,4 none). Lab (copy 4, Practice, a Hellfire dummy on AUTO block,
# sim and net delay 3, true combo): b+3 ~ fireball, run, 2,1,4 ~ teleport, 2,1 ~ spear 21.5% with the hold at
# 3 to 8 frames (9 and 10 drop), the spear route's plain branch 20.3%. The fireball never comes out: the run
# cancels it and only cuts b+3's recovery. From 1,2,3 22.8% at hold 8 only (4-6 drop) against R_123's 25.1%,
# from 3 and b+1,2 the 2,1,4 does not connect (5.0%, 5.8%): not used. FBC_COMBO (train.py --fbc-combo RATE,
# default 0 = off) is the share of the b3 conversion's plays that take it, with the run's stamina (@s78) and the
# Flame Aura not free (its routes are bigger); the X-ray branches after the 2,1,4 are the spear route's.
FBC_COMBO = 0.0
_FBC_COMBO_START = "b+3 ~b,?f,1 "
_FBC_COMBO_B3 = ("~d,?b,1 fbt5.8 near180 2,1,4 w24 ?24 {@m3 @bc @h8 xray r|~d,b,3 r 2,1 w14 ?24 "
                 "{@m3 @h3 xray r|~b,f,1 r}}")


def fbc_combo_spec(spec: str, rate: float | None = None) -> str:
    """The b3 conversion (`b+3 ~b,?f,1 ...`) with b+3 ~ FBC ~ 2,1,4 for `rate` of its plays (FBC_COMBO),
    in 20ths; any other spec, or rate 0, unchanged."""
    rate = FBC_COMBO if rate is None else rate
    if rate <= 0 or not spec.startswith(_FBC_COMBO_START):
        return spec
    old = spec[len("b+3 "):]
    k = max(1, min(20, round(rate * 20)))
    body = _FBC_COMBO_B3 if k == 20 else "[" + "|".join([_FBC_COMBO_B3] * k + [old] * (20 - k)) + "]"
    return "b+3 {@aura " + old + "|@s78 " + body + "|" + old + "}"


# 12-15: the bigger gain is a combo starter from a low, which the bot had almost nothing
# for (possibly with the FBC). Online (1,237 game min) the bot's b+3s came from b+3,2,f+2 922 times
# (216 clean hits, then the string: 11.0% a hit pick) and b+3,2 173 (39 hits, 6.2%); the b3 conversions (b3,
# R_b3, b+3~spear) 241 (69 hits, 14-20%). LOW_CONVERT (train.py --low-convert on): those two strings confirm
# their b+3 like the b3 conversion does (its route as built, so with FBC_COMBO the FBC) and, when it does not
# hit, play the rest of the string (w1: the held direction let go a frame first, so 2 is not d+2 / b+2).
# Lab (copy 4, Practice, delay 3): a b+3 that hits converts (spear route with the aura 37.4% true, FBC 25.3%;
# the plain string 13.7%); blocked, the 2 and f+2 land on the plain string's frames (38-39, 57-59). Whiffed,
# the rest never comes out (the miss is seen past the chain window), and online the string's 2,f+2 often
# travels in and hits after a b+3 that whiffed far out: from 240+ away its b+3 whiffed 305 of 364 times, the
# 2,f+2 hitting 81 (3-4% a pick); within 240, b+3 hit 143 blocked 182 whiffed 138 (the rest hitting 24,
# 0.4-3.1% a pick). So the conversion only within 240 (@g240), the plain string past it.
LOW_CONVERT = False
LOW_STRINGS = {"b+3,2,f+2": "2,f+2", "b+3,2": "2"}
LOW_GAP = 240
_CONFIRM_TOK = re.compile(r"(~[udfb],\?[udfb],[1-4])(?= )")


# 12-16 FBC on a blocked b+3 (more FBCs online).
# Online since 12-06 the Hellfire people (63 game min) followed a b+3 the bot blocked with the fireball 12 of 27
# times, the run cancel 10 (37%; b+3,2 the other 12): the fireball 9 frames after the blocked contact (7-9), the run
# 15 after it, 5 frames of run, the bot still 3 frames in blockstun as the run starts (after 1,2,3: 8). The bot's b+3
# was blocked 287 times in 1,012 online game min (0.28 a minute). FBC_B3 (train.py --fbc-b3 RATE, default 0 = off):
# with --low-convert, a low string's b+3 confirm that misses with him in blockstun (@blk) and the run's stamina
# (@s78) goes into the FBC for RATE of those plays, in 20ths; else the string's own rest, as before. FBC_B3_FORM
# "full": the whole fbc token (d, b, b+1, then the hold and run); "short": after a d-held confirm (~d,?b,1) only b+1
# then the FBC's tail (fbt), 4 frames sooner (a b-held confirm, the spear's, plays the full form either way).
# 12-16 01:1x: the first Hamilton read (07:00-07:05 UTC) had 0 FBCs after 9 blocked b+3s: all 9 came from the
# punishes (decided as walks: the whiff punish's and punish's R_b3 and b3 conversion, whose confirm stopped the
# route when blocked), none from the low strings. So FBC_B3 also puts the FBC on block as those routes' miss branch
# (fbc_b3_route, FBC_B3_ROUTES); any other miss (a whiff, the wait running out, stamina) stops them as before.
FBC_B3 = 0.0
FBC_B3_FORM = "full"
FBC_B3_ROUTES = ("b3", "R_b3")
# 12-16 18:4x UTC, the Hamilton A/B (c4 / c7, 64 runs with it): of 27 blocked b+3s with the run's stamina the FBC
# came out 12 times, and the bot was hit after 11 of them (taken 0.112, dealt 0.010 in the 2 s after the contact; the
# b+3s without it 0.039 / 0.040). Two causes, both in the frames: (1) the fireball cancel came out on every b+3 that
# connected on its 10th frame (its first active one, 12 of 12) and on none that connected on the 11th or 12th (0 of
# 15): after the b-held confirm sees the block (contact +2) the full fbc token presses b+1 at +6, past the cancel
# window at the later contacts, and the bot then stands in the b+3's recovery without the string's rest; (2) the run
# came 23 frames after the fireball (contact +32), 5 frames after his blockstun ended (+27; he pressed at +29),
# where the people run 15 after it (+24, 3 frames of his blockstun left) and the hit FBC combo holds 5 (fbt5.8).
# FBC_B3_HOLD (train.py --fbc-b3-hold N, default 16 = as tested): the frames 1 is held after b+1 before the run.
# FBC_B3_GATE (train.py --fbc-b3-gate N, default 0 = off): the FBC only when his hit / block reaction began within
# N frames of the b+3's start (@ckN, Env._best_ok), else the miss branch's other alternative as before.
FBC_B3_HOLD = 16
FBC_B3_GATE = 0
# 12-16 20:1x UTC, the gated A/B (hg4-hg7, 1.5 h): the gate works (the FBC on all 14 b+3s that connected on their
# 10th frame, none on the 11th-14th) and the run starts at contact +24 at hold 5 and hold 8 alike (the fireball's
# first cancel frame, the people's +24), yet the bot was hit after 12 of the 14 (taken 0.076, dealt 0.025 in the
# 2 s after; the blocked b+3s without it 0.039 / 0.036). His blockstun ends at +27 and the CPU presses on its first
# free frame (+29-30); the run lasts 5-7 frames (8 at hold 8), so the mix comes at +29-32 and loses the race (2,1
# and the throw every time, d+1 won its one try). A b+3 FBC leaves Scorpion about 2 frames behind: an attack right
# after it only works on someone who waits. FBC_B3_AFTER (train.py --fbc-b3-after, default "mix" = as tested):
# "guard" stops the run once it shows (the guard's down) and blocks (guard24: crouching, standing for overheads,
# the defensive reflexes on; his hit or blockstun ends the route as in any guard; it ends once he has not attacked
# for 3 frames, 7 at least), then lets go of block 2 frames and plays the mix.
# 12-16 22:1x UTC, that A/B (hk4-hk7, 2 h): the guard blocked his press in 9 of 18 FBCs (he pressed on his first
# free frames), but in 7 he walked or stood 5-14 frames first (the CPU's delayed press), the guard let go after its
# 3 calm frames, and the mix was hit (2,1 and the throw). "fullguard" (guard24.24) holds the block for all 24
# frames unless he attacks into it (the route ends on the bot's blockstun) or a reflex fires, then the mix.
FBC_B3_AFTER = "mix"
_FBC_B3_TAILS = {"guard": " near180 guard24 w2 ", "fullguard": " near180 guard24.24 w2 "}
_NEVER = "{@s101 w1}"     # stamina never reaches 101: no alternative holds, so the route stops there (Env._Aborted)


def fbc_b3_miss(confirm_tok: str, rest: str | None, rate: float | None = None) -> str:
    """The miss branch of a b+3 confirm with the FBC on block: `rest` (a low string's own miss branch,
    "w1 2,f+2"; None = stop the route, as a confirm without a miss branch does) unless he is in blockstun and the
    run's stamina is there, then the FBC for `rate` of the plays."""
    rate = FBC_B3 if rate is None else rate
    if rate <= 0:
        return rest if rest is not None else _NEVER
    h = max(1, int(FBC_B3_HOLD))
    tail = _FBC_B3_TAILS.get(FBC_B3_AFTER, " near180 ") + _FBC_MIX
    fb = (f"b+1 fbt{h}.6" if FBC_B3_FORM == "short" and confirm_tok.startswith("~d,") else f"fbc{h}.6") + tail
    k = max(1, min(20, round(rate * 20)))
    other = rest if rest is not None else _NEVER
    body = fb if k == 20 else "[" + "|".join([fb] * k + [other] * (20 - k)) + "]"
    cond = "@blk @s78" + (f" @ck{int(FBC_B3_GATE)}" if FBC_B3_GATE > 0 else "")
    return "{" + cond + " " + body + ("|" + rest if rest is not None else "") + "}"


def fbc_b3_route(spec: str, rate: float | None = None) -> str:
    """A punish's b+3 route (R_b3, the b3 conversion: `b+3 ~b,?f,1 ...`) with fbc_b3_miss(None) on each of its
    starter confirms: the FBC when he blocked it, else it stops as before. Rate 0 or another spec: unchanged."""
    rate = FBC_B3 if rate is None else rate
    if rate <= 0 or not spec.startswith("b+3 "):
        return spec
    body, n = _CONFIRM_TOK.subn(lambda m: m.group(1) + "[" + fbc_b3_miss(m.group(1), None, rate) + "]", spec[4:])
    return "b+3 " + body if n else spec


def low_convert_spec(b3_spec: str, rest: str) -> str:
    """b+3, then within LOW_GAP the b3 conversion's route (`b+3 <confirm> ...`) with `[w1 rest]` on each of its
    starter confirms (with FBC_B3, the FBC on block first: fbc_b3_miss), past it `rest` (the plain string)."""
    assert b3_spec.startswith("b+3 "), b3_spec
    body, n = _CONFIRM_TOK.subn(lambda m: m.group(1) + "[" + fbc_b3_miss(m.group(1), "w1 " + rest) + "]",
                                b3_spec[4:])
    assert n >= 1, b3_spec
    return "b+3 {@g" + str(LOW_GAP) + " " + body + "|" + rest + "}"


# 12-18 (after an X-ray in round one: never X-ray where a combo with 0 or 1 bar does the same
# damage; X-ray only for 50% or more; train.py --xray-min, default
# 50): a route keeps an X-ray only where its lab total (12-06 meter audit: delay 3, true combos) reaches XRAY_MIN.
# Measured: f+4 ~ aura, 2,1,4 ~ teleport, 2,1 ~ X-ray 50.31 (from the corner too: the teleport swaps sides); every
# other X-ray ending less: 2,1 / b+1,2 ~ aura 46.99, 2,1,4 ~ teleport 47.43, f+4 ~ aura, 2,1,4 ~ X-ray in the corner
# 46.61, a spear then f+4 ~ aura 39.39, a spear then 2,1,4 ~ teleport 37.59, the slam route 41-42. Tonight's three
# (all vs Jason): a spear, f+4 ~ aura, 2,1,4 ~ X-ray (round one, 10:15 PM); 2,1 ~ aura, 2,1,4 ~ teleport, 2,1 ~ X-ray;
# a spear, f+4 ~ aura, 2,1,4 ~ teleport, 2,1 ~ X-ray: none was 50. The plain X-ray pick (~27% when it lands) goes too
# (PolicyBot.XRAY_NEVER). Without the X-ray each route plays its next alternative (the spear and its ending).
XRAY_MIN = 0.0
XRAY_F4_TOTAL = 50.31
_XRAY_F4_ALT = ("@m3", "@h11")                  # that route's X-ray: after the teleport (_TELE_END)
_ATTACK_TOK = re.compile(r"(?:[bfud]\+)?[1-4](?:,[1-4])*|j[1-4]|~.*")


def _xray_path_ok(path) -> bool:
    """The route so far opens with f+4 (a jump-in's air attack may come first), then the aura, then the teleport."""
    atk = [t for t in path if _ATTACK_TOK.fullmatch(t)]
    if atk and atk[0] in ("j1", "j2", "j3", "j4"):
        atk = atk[1:]
    if not atk or atk[0] != "f+4":
        return False
    a = next((i for i, t in enumerate(atk) if t.startswith(("~d,b,4", "~d,?b,4"))), None)
    return a is not None and any(t.startswith("~d,b,3") for t in atk[a + 1:])


def xray_spec(spec: str, path=()) -> str:
    """spec with its X-ray alternatives under XRAY_MIN taken out: every `{... @m3 ... xray r|...}` alternative goes,
    but the f+4 ~ aura ~ teleport route's (`@m3 @h11 xray r` on that path) while XRAY_F4_TOTAL >= XRAY_MIN."""
    path = list(path)
    out = []
    for tok in _route_tokens(spec):
        if tok.startswith("{") and tok.endswith("}"):
            alts = []
            for alt in _route_alts(tok[1:-1]):
                ts = _route_tokens(alt)
                n = 0
                while n < len(ts) and ts[n].startswith("@"):
                    n += 1
                conds, body = ts[:n], ts[n:]
                if body and body[0] == "xray":
                    if tuple(conds) == _XRAY_F4_ALT and XRAY_F4_TOTAL >= XRAY_MIN and _xray_path_ok(path):
                        alts.append(alt)
                    continue
                rest = xray_spec(" ".join(body), path) if body else ""
                alts.append(" ".join(conds + ([rest] if rest else [])))
            tok = "{" + "|".join(alts) + "}"
        elif tok.startswith("[") and tok.endswith("]"):
            tok = "[" + "|".join(xray_spec(a, path) for a in _route_alts(tok[1:-1])) + "]"
        else:
            m = re.fullmatch(r"(\?b\d*|~[^\[]*)\[(.*)\]", tok, re.S)
            if m:
                tok = m.group(1) + "[" + xray_spec(m.group(2), path) + "]"
        out.append(tok)
        path.append(tok)
    return " ".join(out)


# 12-18 (the 4 of 2,1,4 as a hit-confirm combo route; train.py --confirm-214):
# every route that opens with a blind 2,1,4 (`2,1,4 w24 ?24 REST`: the 2,1,4 pick, 2,1,4~tele; never a 2,1,4 inside a
# combo) becomes 2,1 with its 4 and REST only after a hit, the block-confirm 2,1~fbc uses (`?b24[...]`, live since
# 12-15): the 4 is pressed when the 2 (or, the 2 whiffing over a crouch, the 1) hits; blocked, it ends at 2,1 (+2)
# instead of the 4 (22 frames to start, a gap he can press in). C214_AFTER = the wait after the 4 before its confirm
# (the blind string's 24 counted from a 4 tapped ~5 frames sooner: the lab picks it, docs/HISTORY.md 12-18).
CONFIRM_214 = False
C214_AFTER = 24
_C214_HEAD = "2,1,4 w24 ?24 "


# 12-18 RAW 4 (the 4 as a hit confirm for a combo). Lab 12-18 (PC copy, Practice,
# the dummy on the copy's second pad holding block through the 2,1 and letting go before the 4; scratchpad raw4lab):
# the teleport's input window closes at the 4's contact: its 3 pressed 20 to 0 frames before the contact threw it
# on a hit AND on a block, pressed 2, 4 or 6 after never (also in the full combo), so the routes' confirm, which on a
# raw 4 (the 2,1 blocked or whiffed, the 4 hits) only passes on the 4's own hit and lands the 3 ~5 frames late, never
# threw it (0 teleports after raw 4s in 12,561 runs since 12-12, the CPU's included). A hit 4 sends him ~540 away,
# down 28 frames after the contact, getting up at +70 by default (online after the 4: 50-106, mostly 69-72). After
# the bot recovers: Hell Fire does not reach him, EX Hell Fire hits him down (+8.6%, one bar), the spear catches his
# get-up and pulls him in (spear stun): R_spear's tail after it +26.2% (online timing, delay 3; a blocked 4 plays
# nothing, the full 2,1,4 its teleport as before). RAW4: a route opening with the blind 2,1,4 ("2,1,4 w24 ?24 ...":
# the 2,1,4~tele pick, the 2,1,4 conversion) confirms off the 2,1 only (?3, he is in its hitstun when the 2,1 hit)
# and otherwise plays _RAW4_TAIL: wait for the 4's own hit (?+20; blocked or whiffed: nothing), then the spear and
# its tail. No EX: the free spear out-damaged the EX Hell Fire three times over. train.py --raw4.
RAW4 = False
_RAW4_HEAD = "2,1,4 w24 ?24 "
_RAW4_TAIL = "?+20 r ~b,f,1 ?60 " + _SPEAR_TAIL


def raw4_spec(spec: str) -> str:
    """The raw-4 branch on a route opening with a blind 2,1,4 (RAW4); others as they are."""
    if not spec.startswith(_RAW4_HEAD):
        return spec
    return "2,1,4 w24 ?3[" + _RAW4_TAIL + "] " + spec[len(_RAW4_HEAD):]


# 12-18 (after a flame aura the bot still sometimes attacked empty air).
# A route's aura cancel (~d,b,4) is followed by "r 2,1,4 ..." (100 of 112) or by a {...} group whose
# alternatives start with it: the tail goes out whether the aura caught him or not. Online 12-12..12-17, 630 auras
# cancelled in a combo: the aura's own hit came 17 frames in (p99 22) in 603; of the 27 it missed, 16 were followed by
# nothing that touched (the tail's 2 thrown at 243-286 apart into empty air) and 10 still caught him
# getting up (87-153 apart). The tails that touched started their 2 within 182 of him in 99% (936). So once the bot
# can act after the aura ("r"), the rest goes on only while he is within AURA_TAIL_GAP (an @g group, Env._best_ok:
# none holds = drop the rest, the network picks again); 0 = off. Applied last, to the routes as they are played.
AURA_TAIL_GAP = 0.0
_AURA_CANCEL_RE = re.compile(r"~d,\??b,4(?:\+bl)?(?=[ |}\]]|$)")


def _seq_end(spec: str, p: int) -> int:
    """End of the step sequence starting at p: the |, } or ] closing its alternative, or the end."""
    depth = 0
    for i in range(p, len(spec)):
        ch = spec[i]
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            if depth == 0:
                return i
            depth -= 1
        elif ch == "|" and depth == 0:
            return i
    return len(spec)


def _group_close(spec: str, p: int) -> int:
    """From p (just after the |/} that ended an alternative's last step, or at that |/}): the index of the } closing
    that {...} group, -1 if there is none."""
    i = p
    while i < len(spec):
        if spec[i] == "}":
            return i
        if spec[i] != "|":
            return -1
        i = _seq_end(spec, i + 1)
    return -1


def _tail_from(spec: str, j: int, out: set, depth: int = 0) -> None:
    """The tail that follows position j (just after an aura cancel or the } of a group whose alternatives end with one):
    "r X" there, "r X" first in each alternative of a {...} group there, or, at the |/} ending an alternative, the same
    after the group's closing }. The EX aura forms write the cancel as {@m3 ~d,b,4+bl|@all @m1 ~d,b,4+bl|~d,b,4} r ..."""
    if depth > 8:
        return
    while j < len(spec) and spec[j] == " ":
        j += 1
    if spec.startswith("r ", j):
        out.add(j + 2)
    elif j < len(spec) and spec[j] == "{":
        k = j + 1
        while k < len(spec):
            a = k
            while spec.startswith("@", a) and " " in spec[a:]:
                a = spec.index(" ", a) + 1
            if spec.startswith("r ", a):
                out.add(a + 2)
            e = _seq_end(spec, k)
            if e >= len(spec) or spec[e] != "|":
                break
            k = e + 1
    elif j < len(spec) and spec[j] in "|}":
        g = _group_close(spec, j)
        if g >= 0:
            _tail_from(spec, g + 1, out, depth + 1)


def _aura_tail_starts(spec: str) -> list[int]:
    """Where an aura cancel's tail begins: just after its "r " (see _tail_from)."""
    out: set = set()
    for m in _AURA_CANCEL_RE.finditer(spec):
        _tail_from(spec, m.end(), out)
    return sorted(out)


def aura_tail_spec(spec: str, gap: float | None = None) -> str:
    """Every aura cancel's tail "r X ..." as "r {@gGAP X ...}" (AURA_TAIL_GAP)."""
    gap = AURA_TAIL_GAP if gap is None else gap
    if gap <= 0:
        return spec
    tag = "{@g%d " % int(gap)
    for _ in range(1000):
        todo = [s for s in _aura_tail_starts(spec) if not spec.startswith("{@g", s)]
        if not todo:
            break
        s = todo[0]
        e = _seq_end(spec, s)
        body = spec[s:e].rstrip()
        if not body:
            spec = spec[:s] + "{@g0 }" + spec[s:]    # nothing to guard: mark it seen (an empty group is never played)
            continue
        spec = spec[:s] + tag + body + "}" + spec[s + len(body):]
    return spec.replace("r {@g0 }", "r ")


def confirm_214_spec(spec: str) -> str:
    """`2,1,4 w24 ?24 REST` -> `2,1 w10 ?b24[4 w<C214_AFTER> ?24 REST]`; any other spec unchanged."""
    if not spec.startswith(_C214_HEAD):
        return spec
    return "2,1 w10 ?b24[4 w" + str(int(C214_AFTER)) + " ?24 " + spec[len(_C214_HEAD):] + "]"


def pro_macros(character: str, variation: str | None) -> list[Macro]:
    character = costume_a(character)
    specs = ROUTES.get((character, variation or ""), {})
    if RAW4 and not CONFIRM_214 and (character, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 the raw-4 branch
        specs = {n: raw4_spec(sp) for n, sp in specs.items()}
    if XRAY_MIN > 0 and (character, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 X-rays only at 50+
        specs = {n: xray_spec(sp) for n, sp in specs.items()}
    if (CLOSEOUT or EX_AURA) and (character, variation or "") == CLOSEOUT_ROUTES:
        specs = {n: meter_spec(fill_gaps(s, route_gaps(character, variation, n)), n) for n, s in specs.items()}
    if FBC_BLOCK > 0 and (character, variation or "") == FBC_BLOCK_ROUTES:
        specs = {n: fbc_block_spec(s) if n in FBC_BLOCK_NAMES else s for n, s in specs.items()}
    if CONFIRM_214 and (character, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 the 4 of 2,1,4 on a hit only
        specs = {n: confirm_214_spec(sp) for n, sp in specs.items()}
    if XRAY_MIN > 0 and (character, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 again after the FBC forms
        specs = {n: xray_spec(fill_gaps(sp, route_gaps(character, variation, n))) for n, sp in specs.items()}
    if AURA_TAIL_GAP > 0 and (character, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 no tail after a missed aura
        specs = {n: aura_tail_spec(fill_gaps(sp, route_gaps(character, variation, n))) for n, sp in specs.items()}
    return [route(name, fbc_read_spec(fill_gaps(spec, route_gaps(character, variation, name))))   # 12-17 FBC_READ
            for name, spec in specs.items()]


REACH_FILE = "reach.json"
NO_LIMIT = float("inf")


def move_reach(character: str, variation: str | None, macros: list[Macro]) -> list[float]:
    """Per macro: the largest gap it was measured to connect from against a
    standing dummy (tools/measure_reach.py -> data/moves/reach.json); pro
    moves take their starter's, unmeasured moves (movement, guard, X-ray)
    have no limit. Seen 2 December: it would throw a punch from
    across the screen where a teleport, spear or fireball reaches."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "moves" / REACH_FILE
    base = character[:-1] + "a" if character.startswith("char_") else character
    table = {}
    if p.exists():
        table = json.loads(p.read_text()).get(f"{base}/{variation or ''}", {})
    out = []
    for m in macros:
        name = m.name if m.name in table else STARTER.get(m.name, m.name)
        out.append(float(table[name]) if name in table else NO_LIMIT)
    return out


def punish_options(character: str, variation: str | None,
                   macros: list[Macro]) -> list[tuple[Macro, int, float]]:
    """What to punish with (12-03): every normal and kombo string in the macro
    set as (macro, start-up of its first hit, reach), most damaging first.
    Damage is the move table's, summed over a string's hits (its starter and
    each follow-up row); reach is from data/moves/reach.json (move_reach)."""
    import re

    from . import movedata
    rows = {}
    for section in ("Basic Attacks", "Combo Attacks"):
        for m in movedata.moves(character, variation, section):
            rows[m["input"]] = m
    out = []
    for m, reach in zip(macros, move_reach(character, variation, macros)):
        inp = f"{m.name[0]}+{m.name[1]}" if re.fullmatch(r"[dfb][1-4]", m.name) else m.name
        parts = inp.split(",")
        prefixes = [",".join(parts[:i + 1]) for i in range(len(parts))]
        if not all(x in rows for x in prefixes):
            continue
        damage = sum(rows[x]["damage"] for x in prefixes)
        out.append((m, int(rows[prefixes[0]]["startup"]), reach, damage))
    out.sort(key=lambda t: -t[3])
    return [(m, s, r) for m, s, r, _ in out]


# Whiff punishes (12-03), strongest first: the hit-confirmed routes (damage
# measured 12-02 in tools/combo_lab.py, see ROUTES), the long-range starters
# (spear / teleport routes, takedown), then every punish_options move.
WHIFF_FIRST: dict[tuple[str, str], list[str]] = {
    # 12-03: the airtight versions (same starters, so same reach and timing)
    ("char_scorpion_a", "Hellfire"): ["R_aura_f4_tight", "R_aura_b12_tight", "R_aura_21_tight",
                                      "R_b3", "R_spear", "R_tele", "R_123", "takedown"],
}
PUNISH_PRE = 1    # frames of the first direction alone before a normal's button (Env.PUNISH_PRE)


def starter_startup(character: str, variation: str | None, name: str) -> int | None:
    """Start-up of the first hit a macro throws: a route goes to its starter
    (STARTER), a string to its first hit, a special to the move table's first
    (non-EX) row for its input."""
    from . import movedata
    seen = set()
    while name in STARTER and name not in seen:
        seen.add(name)
        name = STARTER[name]
    base = character[:-1] + "a" if character.startswith("char_") else character
    specials = {**SPECIAL_INPUTS.get((base, "*"), {}), **SPECIAL_INPUTS.get((base, variation or ""), {})}
    notation = {v: k for k, v in specials.items()}.get(name)
    if notation is not None:
        rows = [m for m in movedata.moves(character, variation, "Special Moves") if m["input"] == notation]
        return int(rows[0]["startup"]) if rows and rows[0].get("startup") else None
    first = name.split(",")[0]
    if re.fullmatch(r"[dfb][1-4]", first):
        first = f"{first[0]}+{first[1]}"
    for section in ("Basic Attacks", "Combo Attacks"):
        for m in movedata.moves(character, variation, section):
            if m["input"] == first and m.get("startup"):
                return int(m["startup"])
    return None


def frames_to_hit(m: Macro, startup: int) -> int:
    """Frames from the decision until the first hit can be active: the motion
    before the first button (a special's b,f: 4), or PUNISH_PRE frames of the
    direction alone when the first step presses a button, plus start-up."""
    lead = 0
    for s in m.steps:
        if s.until_ready:
            continue              # no frames when the bot can already act
        if s.buttons or s.guard or s.until_hit or s.until_free or s.now_hit:
            break
        lead += s.frames
    return (lead if lead else PUNISH_PRE) + startup


def press_lead(m: Macro) -> int:
    """Frames of a macro's motion before its first button press (a special's
    b,f: 4), 0 when its first step presses one: frames_to_hit's lead without
    PUNISH_PRE. A pick that goes on read frame R lands its first hit on
    R + input delay + press_lead + start-up (12-08: the reaction picks of
    1,2,3, start-up 9, read the get-up's first frame G and hit at G + 12)."""
    lead = 0
    for s in m.steps:
        if s.until_ready:
            continue
        if s.buttons or s.guard or s.until_hit or s.until_free or s.now_hit:
            break
        lead += s.frames
    return lead


def whiff_options(character: str, variation: str | None,
                  macros: list[Macro]) -> list[tuple[Macro, int, float]]:
    """(macro, frames until its first hit can land, reach), strongest first,
    for punishing a move that touched nobody (Env.whiff_punishers)."""
    reach = dict(zip((m.name for m in macros), move_reach(character, variation, macros)))
    by_name = {m.name: m for m in macros}
    base = character[:-1] + "a" if character.startswith("char_") else character
    first = WHIFF_FIRST.get((base, variation or ""), [])
    out = []
    for n in first:
        m, su = by_name.get(n), starter_startup(character, variation, n)
        if m is not None and su is not None:
            out.append((m, frames_to_hit(m, su), reach[n]))
    for m, su, r in punish_options(character, variation, macros):
        if m.name not in first:
            out.append((m, frames_to_hit(m, su), r))
    return out


def first_hit_reach(character: str, variation: str | None, names) -> dict[str, float]:
    """Per macro name: the reach of its FIRST hit (data/moves/reach.json), for
    punishing a move that is still recovering, where that hit has to land
    (Env.first_reach, used by punish by recovery). A string's reach counts
    its later hits (b+1,2 = 230; b+1 alone = 180), and 12-04 night blocked
    Air Strikes showed it: the bot's b+1 hit Sonya 7 of 7 times when she was
    <= 120 away at the bot's free frame and missed 8 of 8 from 132 on (she
    slides ~85 back meanwhile: b+1 reaches ~210, not 230). Names whose first
    hit has no reach in the table are left out."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "moves" / REACH_FILE
    base = character[:-1] + "a" if character.startswith("char_") else character
    table = json.loads(p.read_text()).get(f"{base}/{variation or ''}", {}) if p.exists() else {}
    out = {}
    for n in names:
        name, seen = n, set()
        while name in STARTER and name not in seen:
            seen.add(name)
            name = STARTER[name]
        first = re.sub(r"^([udfb])\+([1-4])$", r"\1\2", name.split(",")[0])
        if first in table:
            out[n] = float(table[first])
    return out


# Blocked-move punish routes (12-10, train.py --punish-routes, Env.punishers): the combo
# routes, strongest first, put ahead of the plain punish_options moves. The plain moves'
# best is a lone hit: d2 (14%, start-up 8) sends him full screen and nothing follows. Lab
# true combos with P2 never blocking (12-09, tools/late_link_lab.py): R_aura_21 and
# R_aura_b12 36.8%, R_123 24.3%; R_b3 (its b+3 a low: start-up 11, reach 230) not measured
# there. The airtight forms, as the whiff punish throws them (WHIFF_FIRST). Each is held to
# its first hit's start-up and reach (route_punish_options), so the plain moves stay where
# no route fits (a -9; a -10 or -11 from past 180).
ROUTE_PUNISH: dict[tuple[str, str], list[str]] = {
    ("char_scorpion_a", "Hellfire"): ["R_aura_21_tight", "R_aura_b12_tight", "R_b3", "R_123"],
}


def route_punish_options(character: str, variation: str | None,
                         macros: list[Macro]) -> list[tuple[Macro, int, float]]:
    """(macro, start-up of its first hit, reach of its first hit) for the ROUTE_PUNISH
    routes in the macro set, in that order: the form punish_options gives Env.punishers.
    The first hit's reach (first_hit_reach), not the route's: that hit has to land while
    he recovers."""
    by_name = {m.name: m for m in macros}
    base = character[:-1] + "a" if character.startswith("char_") else character
    names = [n for n in ROUTE_PUNISH.get((base, variation or ""), []) if n in by_name]
    reach = first_hit_reach(character, variation, names)
    out = []
    for n in names:
        su = starter_startup(character, variation, n)
        if su is not None and n in reach:
            out.append((by_name[n], su, reach[n]))
    return out


def with_routes(character: str, variation: str | None, macros: list[Macro],
                punishers: list[tuple[Macro, int, float]]) -> list[tuple[Macro, int, float]]:
    """punishers (punish_options) with the ROUTE_PUNISH routes put first (train.py
    --punish-routes on)."""
    routes = route_punish_options(character, variation, macros)
    have = {m.name for m, _, _ in routes}
    return routes + [p for p in punishers if p[0].name not in have]


def first_hit_level(character: str, variation: str | None, name: str) -> str | None:
    """The move table's hit level (high, mid, low, overhead) of the first hit a macro
    throws: a route goes to its starter (STARTER), a string to its first hit, a special to
    its row (as starter_startup). None when the table gives none."""
    from . import movedata
    seen = set()
    while name in STARTER and name not in seen:
        seen.add(name)
        name = STARTER[name]
    base = character[:-1] + "a" if character.startswith("char_") else character
    specials = {**SPECIAL_INPUTS.get((base, "*"), {}), **SPECIAL_INPUTS.get((base, variation or ""), {})}
    notation = {v: k for k, v in specials.items()}.get(name)
    if notation is not None:
        rows = [m for m in movedata.moves(character, variation, "Special Moves") if m["input"] == notation]
        return rows[0].get("level") if rows else None
    first = name.split(",")[0]
    if re.fullmatch(r"[dfb][1-4]", first):
        first = f"{first[0]}+{first[1]}"
    for section in ("Basic Attacks", "Combo Attacks"):
        for m in movedata.moves(character, variation, section):
            if m["input"] == first:
                return m.get("level")
    return None


def high_first(character: str, variation: str | None, names) -> frozenset[str]:
    """The macro names whose first hit is a high (Env.high_first: passed over when his
    blocked move is a crouching one, with --punish-routes on)."""
    return frozenset(n for n in names if first_hit_level(character, variation, n) == "high")


ANTIAIR = "d2"      # the uppercut (Env.antiair; timing tested 12-03, Env.AA_LEAD)

# Interrupts (12-03 evening, Env.interrupters): our fastest hits, tried in
# this order. 3: 7 frames, a high, +2 on block, +26 on hit; d1: 6 frames, a
# mid (hits crouchers), -7 / +11.
INTERRUPT_FIRST: dict[tuple[str, str], list[str]] = {
    ("char_scorpion_a", "Hellfire"): ["3", "d1"],
}
PASSIVE = {"wait", "walk_f", "walk_b", "crouch", "block", "block_low", "guard", "jump", "jump_f",
           "jump_b", "dash_f", "dash_b", "run", "throw", "throw_f", "xray", "oki_hf", "after_spear"}


def interrupt_options(character: str, variation: str | None,
                      macros: list[Macro]) -> list[tuple[Macro, int, float, bool]]:
    """(macro, frames until its first hit, reach, is a high) for Env.interrupters."""
    from . import movedata
    reach = dict(zip((m.name for m in macros), move_reach(character, variation, macros)))
    by_name = {m.name: m for m in macros}
    base = character[:-1] + "a" if character.startswith("char_") else character
    levels = {}
    for section in ("Basic Attacks", "Combo Attacks"):
        for mv in movedata.moves(character, variation, section):
            levels[mv["input"]] = mv.get("level")
    out = []
    for n in INTERRUPT_FIRST.get((base, variation or ""), []):
        m, su = by_name.get(n), starter_startup(character, variation, n)
        if m is None or su is None:
            continue
        first = STARTER.get(n, n)
        inp = f"{first[0]}+{first[1]}" if re.fullmatch(r"[dfb][1-4]", first) else first
        out.append((m, frames_to_hit(m, su), reach[n], levels.get(inp.split(",")[0]) == "high"))
    return out


# Teleport dodge (12-03 evening, 69 samples vs the Very Hard Grandmaster
# Sub-Zero AI in Practice: the bot guarded, and when he started an attack
# close by it entered ~d,b,3 after 0-6 frames). The teleport's first frame
# (0x5200) comes 5-6 frames after the decision; his hits due on teleport
# frames 0-3 hit Scorpion every time (~28), hits due on frames 5-11 were all
# dodged (5 of 5: b+3 three times, b+4, Ice Blast) and the teleport punch
# landed from behind (Scorpion moves back off his spot from about frame 3-7
# and reappears behind him by ~15-20). Frame 4 was not sampled. So when his
# hit is at least DODGE_FROM frames away (6 to the teleport + 6) and his move
# lasts at least DODGE_BUSY more frames (the punch lands 26-33 frames after
# the decision), the teleport route beats it from any distance, low or high.
DODGE_FIRST: dict[tuple[str, str], list[str]] = {
    ("char_scorpion_a", "Hellfire"): ["R_tele"],
}


def dodge_options(character: str, variation: str | None, macros: list[Macro]) -> list[Macro]:
    """The dodging interrupters (Env.dodgers), best first."""
    base = character[:-1] + "a" if character.startswith("char_") else character
    by_name = {m.name: m for m in macros}
    return [by_name[n] for n in DODGE_FIRST.get((base, variation or ""), []) if n in by_name]


def attack_first_hits(character: str, variation: str | None, macros: list[Macro]) -> dict[str, int]:
    """{macro name: frames until its first hit} for every attack the policy
    can pick (Env.first_hit, the press guard); movement, blocks, throws and
    waits are left out."""
    out = {}
    for m in macros:
        if m.name in PASSIVE:
            continue
        su = starter_startup(character, variation, m.name)
        if su is not None:
            out[m.name] = frames_to_hit(m, su)
    return out


def throw_first_hits(character: str, variation: str | None, macros: list[Macro]) -> dict[str, int]:
    """{throw macro: frames until it can grab} from the move table's Throws rows ('th' for
    throw, 'f+th' for throw_f; Scorpion: start-up 10, so 11 with PUNISH_PRE), for the stuff
    gate's throws (PolicyBot.gate_throws, 12-07)."""
    from . import movedata
    rows = {m["input"]: m for m in movedata.moves(character, variation, "Throws") if m.get("startup")}
    out = {}
    for m in macros:
        r = rows.get({"throw": "th", "throw_f": "f+th"}.get(m.name, ""))
        if r is not None:
            out[m.name] = frames_to_hit(m, int(r["startup"]))
    return out


def antiair_option(character: str, variation: str | None,
                   macros: list[Macro]) -> tuple[Macro, int, float] | None:
    """(macro, frames until its first hit, reach) for Env.antiair, None if
    the macro set has no uppercut."""
    return next((o for o in whiff_options(character, variation, macros) if o[0].name == ANTIAIR), None)


# 12-09 Flame Aura anti-air (Env.antiair_aura, train.py --aa-aura on): the aura, a
# hit check over its start-up and active frames, then R_aura_21's tail after its
# aura (2,1,4 ~ teleport, 2,1 ~ spear, jump 2, f+4 ~ hellfire). Its first hit is 22
# frames after the first input (motion 4 + start-up 18). AURA_AA_REACH: the gap
# when it is pressed (near his take-off) up to which it met him (tools/jumpin_lab.py).
AURA_AA_STARTUP = 18
AURA_AA_REACH = 300.0


def aura_antiair(character: str, variation: str | None, motion: int = 0) -> tuple[Macro, int, float] | None:
    """(macro, frames until its first hit, reach) for Env.antiair_aura; None
    without a flame aura route (Hellfire Scorpion only). motion K > 0 (12-11): the
    aura's motion as d for K frames, then b+4 together (the button 3 frames sooner
    than ~d,b,4's d 2, b 2, b+4 with K = 1, 2 sooner with K = 2)."""
    character = costume_a(character)
    spec = ROUTES.get((character, variation), {}).get("R_aura_21")
    if spec is None:
        return None
    spec = fill_gaps(spec, route_gaps(character, variation, "R_aura_21"))
    i = spec.find("~d,b,4")
    if i < 0:
        return None
    steps = route_steps("~d,b,4 ?50 " + spec[i + len("~d,b,4"):].strip())
    if motion > 0:
        steps = (step("d", motion), dataclasses.replace(step("b+4", TAP), special=True)) + tuple(steps[3:])
    m = Macro("aa_aura", steps)
    return m, frames_to_hit(m, AURA_AA_STARTUP), AURA_AA_REACH


# 12-06 (pressure can be applied when Goro lands after his jump stomp):
# the escape from a far Jump Stomp (Env.UB_ESCAPE_METER) when the bot has a bar,
# played instead of the plain teleport. Lab 12-06 (tools/stomp_lab.py, P2 Goro on
# the copy's second pad, lockstep): the EX teleport, its first input showing at
# stomp frame 29-33 (31 = Env.EARLY_UB), dodged every far stomp (EX from 250 and
# 400 away, the plain stomp at 37 and 40) and hit him twice as he landed (9.8%; the
# second hit launches him); the spear, pressed the frame the bot was free, caught
# him 180-250 out as he came down, and the spear route made it a true 24.0 (all
# runs; the plain teleport's punch: 5%, both neutral after). He jumps to the bot's
# spot, so what follows is the same from any start gap. A jump-in instead lands
# only on his last recovery frame (a missed stomp leaves him 30 frames after he
# lands: the 91 seen in the runs are stomps that connected). Not in ROUTES: the
# policy's actions stay as they are.
# 12-06 17:00: in training (input delay 3, train.py --sim-delay 3 --net-delay 3) the
# teleport dodged 5 of 5 and the spear landed in none: with `r` its button was set
# when the bot could act and came out 6 frames after it was free, and he was down
# and blocking by the time it arrived (lab with the delay: 9.8, 2 of 2). `r-2` enters
# the spear's motion during the teleport's recovery: out 3 frames after free with
# the delay (4 without), and the route a true 24.0-24.3 in every lab run (delay 0,
# 3; EX stomp from 250 and 400, the plain one; delay 1 less than assumed 24.0, 1
# more 22.1: the spear landed, a later link dropped).
# 12-06: evade, perfect spear->214->flame aura->214->teleport->214->
# takedown. The evade is a
# forward dash under him: the plain teleport's punch lands on him and he can block
# the moment the bot recovers, so nothing links off it. Lab (tools/stomp_lab.py,
# input delay 3, P2 Goro on the copy's second pad): the dash, its first tap set at
# stomp frame 19-23 (EX; 30-42 against the plain stomp), took the bot under him and
# behind where he landed in every run (37, from standing and from walking either
# way, all from ~250 away); the spear after `w18`-`w21` (`w17`: its back taps fall in
# the dash and a plain 1 comes out) hit on his frame 73-76 (EX; he can act at 79) /
# 84-87 (plain; 88), before he could block. Tails after it, true combo: his route
# with f+4 in place of the first 2,1,4 (_F4_SPEAR) 24.0; with 2,1 22.4; as
# written 9.8 (the 4 of 2,1,4 knocks him ~450 away, the aura comes out and misses,
# the next 2,1,4 whiffs); the spear routes' own ending (2,1 ~ spear, then f+4 ~
# takedown) 23.3. Hell Fire does not cancel out of 2,1, f+4 or 2,1,4 at all (plain
# or EX, motions landing from 7 frames before the hit to 12 after), the teleport does.
_F4_SPEAR = ("r f+4 w20 ?24 ~d,b,4 r 2,1,4 w24 ?24 ~d,b,3 ?+50 "
                  "r 2,1,4 w24 ?24 ~b,f,4 r")                               # 24.0 after the dash
_AFTER_DASH_SPEAR = ("{@m3 @h3 @aura " + _SPEAR_AURA_END + "|@c @aura " + _CORNER_SPEAR
                     + "|@aura " + _F4_SPEAR + "|" + _SPEAR_END + "}")
ESCAPE_ROUTES: dict[tuple[str, str], dict[str, str]] = {
    ("char_scorpion_a", "Hellfire"): {
        "stomp_ex": "~d,b,3+bl ?+50 r-2 ~b,f,1 " + _SPEAR_ANY,
        # Env.ub_escape_dash: played Env.UB_DASH_EARLIER frames before the teleport would be
        "stomp_dash": "walk2 w2 walk2 w20 ~b,f,1 ?+60 " + _AFTER_DASH_SPEAR,
    },
}


def meter_escape(character: str, variation: str | None) -> Macro | None:
    """The escape played from Env.UB_ESCAPE_METER moves with a bar (None: none)."""
    character = costume_a(character)
    spec = ESCAPE_ROUTES.get((character, variation or ""), {}).get("stomp_ex")
    return route("stomp_ex", spec) if spec else None


def dash_escape(character: str, variation: str | None) -> Macro | None:
    """The escape played from Env.UB_ESCAPE_METER moves with the bot on the ground,
    bar or not (Env.ub_escape_dash; None: none)."""
    character = costume_a(character)
    spec = ESCAPE_ROUTES.get((character, variation or ""), {}).get("stomp_dash")
    return route("stomp_dash", spec) if spec else None


def action_set(character: str, variation: str | None = None) -> list[Macro]:
    """Universal inputs, then the character's specials, then its kombo strings
    (the ones the chosen variation has) straight from the game's move table.
    New moves are only ever appended, so recordings made with a shorter list
    still line up by name."""
    from . import movedata

    base = character[:-1] + "a" if character.startswith("char_") else character
    variation = variation or DEFAULT_VARIATION.get(base)
    out = BASE + SPECIALS.get(base, []) + VARIATION_SPECIALS.get((base, variation or ""), [])
    have = {m.name for m in out}
    for mv in movedata.kombos(character, variation):
        if mv["input"] not in have and all(
                re.fullmatch(r"(?:[bfud]\+)?[1-4](?:\+[1-4])?", s) for s in mv["input"].split(",")):
            out.append(string_macro(mv["input"]))
            have.add(mv["input"])
    # pro tech last, so every older move keeps its index
    out += [m for m in pro_macros(base, variation) if m.name not in have]
    # hit-confirm conversions in place: same names, same places (CONVERT)
    conv = convert_routes(base, variation)
    return [conv.get(m.name, m) for m in out]


def convert_routes(character: str, variation: str | None) -> dict[str, Macro]:
    """{macro name: its hit-confirm conversion} (CONVERT), gaps filled in."""
    base = character[:-1] + "a" if character.startswith("char_") else character
    specs = CONVERT.get((base, variation or ""), {})
    if RAW4 and not CONFIRM_214 and (base, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 the raw-4 branch
        specs = {n: raw4_spec(sp) for n, sp in specs.items()}
    if XRAY_MIN > 0 and (base, variation or "") == FBC_BLOCK_ROUTES:       # 12-18 X-rays only at 50+
        specs = {n: xray_spec(sp) for n, sp in specs.items()}
    if (CLOSEOUT or EX_AURA) and (base, variation or "") == CLOSEOUT_ROUTES:     # 12-10 meter rules, as pro_macros
        specs = {n: meter_spec(fill_gaps(sp, route_gaps(base, variation, n)), n) for n, sp in specs.items()}
    if FBC_BLOCK > 0 and (base, variation or "") == FBC_BLOCK_ROUTES:     # 12-15 FBC on block, as pro_macros
        specs = {n: fbc_block_spec(sp) if n in FBC_BLOCK_NAMES else sp for n, sp in specs.items()}
    if FBC_COMBO > 0 and (base, variation or "") == FBC_BLOCK_ROUTES:     # 12-15 b+3 ~ FBC in a combo
        specs = {n: fbc_combo_spec(sp) if n == "b3" else sp for n, sp in specs.items()}
    if LOW_CONVERT and (base, variation or "") == FBC_BLOCK_ROUTES and "b3" in specs:   # 12-15 the low strings
        b3 = fill_gaps(specs["b3"], route_gaps(base, variation, "b3"))
        specs = dict(specs, **{n: low_convert_spec(b3, rest) for n, rest in LOW_STRINGS.items()})
    if FBC_B3 > 0 and (base, variation or "") == FBC_BLOCK_ROUTES:   # 12-16 the punishes' b+3: the FBC on block
        specs = {n: fbc_b3_route(sp) if n in FBC_B3_ROUTES else sp for n, sp in specs.items()}   # (after the low
    if CONFIRM_214 and (base, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 the 4 of 2,1,4 on a hit only
        specs = {n: confirm_214_spec(sp) for n, sp in specs.items()}
    if XRAY_MIN > 0 and (base, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 again after the FBC forms
        specs = {n: xray_spec(fill_gaps(sp, route_gaps(base, variation, n))) for n, sp in specs.items()}
    if AURA_TAIL_GAP > 0 and (base, variation or "") == FBC_BLOCK_ROUTES:   # 12-18 no tail after a missed aura
        specs = {n: aura_tail_spec(fill_gaps(sp, route_gaps(base, variation, n))) for n, sp in specs.items()}
    return {name: route(name, fbc_read_spec(fill_gaps(spec, route_gaps(base, variation, name))))   # strings: built
            # from b3 as was); 12-17 FBC_READ
            for name, spec in specs.items()}

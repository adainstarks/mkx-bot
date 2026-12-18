"""Bots that pick a macro given the environment.

    RandomBot    presses things. A floor to compare against.
    RuleBot      a hand-written fighter: block what is coming, punish what
                 missed, anti-air jumps, otherwise walk in and poke. It reads
                 the opponent's move phase, so with reaction_delay=0 it reacts
                 on the first frame of an attack, which no person can.
    PolicyBot    a trained network (mkx/policy.py).
"""
from __future__ import annotations

import random

import numpy as np

from .actions import Macro
from .env import Env
from .pad import Btn
from . import movedata, poke_rule, projectiles
from .state import PHASE_ACTIVE, PHASE_RECOVERY, PHASE_STARTUP


class Bot:
    def __init__(self, macros: list[Macro]):
        self.macros = macros
        self.index = {m.name: i for i, m in enumerate(macros)}

    def act(self, env: Env) -> int:
        raise NotImplementedError


class RandomBot(Bot):
    def __init__(self, macros, seed: int = 0):
        super().__init__(macros)
        self.rng = random.Random(seed)

    def act(self, env: Env) -> int:
        return self.rng.randrange(len(self.macros))


class RuleBot(Bot):
    """Works for any character; uses spear/teleport when the set has them."""

    CLOSE = 130.0      # normals reach
    MID = 260.0        # a step or two away
    FAR = 420.0

    def __init__(self, macros, seed: int = 0, aggression: float = 0.75):
        super().__init__(macros)
        self.rng = random.Random(seed)
        self.aggression = aggression
        self._combo: list[str] = []

    def _pick(self, *names: str) -> int:
        have = [n for n in names if n in self.index]
        return self.index[self.rng.choice(have)] if have else self.index["wait"]

    def act(self, env: Env) -> int:
        me, opp = env.seen()          # opponent as of reaction_delay frames ago
        dist = abs(opp.y - me.y)
        r = self.rng.random()

        # mid-combo: keep the string going while it is hitting
        if self._combo:
            if opp.in_hitstun or me.attacking:
                return self.index[self._combo.pop(0)]
            self._combo.clear()

        if not me.free and not me.attacking:
            # being hit, knocked down, in the air: hold block for when it ends
            return self.index["block_low"] if dist < self.MID else self.index["wait"]

        threat = opp.attacking and opp.phase in (PHASE_STARTUP, PHASE_ACTIVE)
        if threat and dist < self.MID + 60:
            if opp.airborne:
                return self._pick("block", "d2") if dist < self.CLOSE else self.index["block"]
            return self.index["block_low"] if r < 0.8 else self.index["block"]

        if opp.airborne and not opp.in_hitstun and dist < self.CLOSE + 40 and opp.z > 40:
            return self.index["d2"]

        punish = (opp.phase == PHASE_RECOVERY and opp.attacking) or opp.in_hitstun
        if punish and not opp.airborne:
            if dist < self.CLOSE:
                self._combo = ["1", "1"] if r < 0.5 else ["2"]
                return self.index["1"] if r < 0.5 else self.index["2"]
            if dist < self.FAR + 200:
                return self._pick("spear", "walk_f")

        if opp.kind == 0x46 and (opp.action & 0xFF) in (0x0D, 0x10):
            # knocked down: walk up and wait for the wake-up
            return self.index["walk_f"] if dist > self.CLOSE else self.index["block_low"]

        if dist > self.FAR:
            if r < 0.25:
                return self._pick("spear")
            if r < 0.35:
                return self._pick("teleport", "dash_f")
            return self.index["walk_f"] if r < 0.85 else self.index["jump_f"]
        if dist > self.CLOSE:
            if r < 0.12:
                return self._pick("spear")
            if r < 0.20:
                return self.index["jump_f"]
            if r < 0.30:
                return self.index["block_low"]
            return self.index["walk_f"] if r < 0.9 else self.index["dash_f"]

        # in range
        if opp.blocking and r < 0.45:
            return self._pick("throw", "throw_f")
        if r < self.aggression:
            return self._pick("1", "2", "f4", "d4", "d1", "b4", "d3", "takedown")
        return self.index["block_low"]


class PolicyBot(Bot):
    # a move is allowed while the gap is at most its measured reach plus
    # this much (the opponent may step in during the start-up). Online
    # (12-04, train.py --online-fix / --reach-slack) 0: in the online_h4
    # fights the bot's attacks started from 250-360 apart whiffed 51% of
    # the time (150-250: 17%, closer: 3%), and the input delay gives the
    # other player 3 more frames to step out first.
    REACH_SLACK = 40.0
    # X-ray (12-03). In competitive play the three bars go to EX
    # moves and breakers; X-ray is for closing out a round, a combo ender,
    # armor, or a punish. On REFILL meter the network had learned to throw it
    # on ~7% of decisions. Measured on those games (6,804 of the bot's X-rays
    # vs Hard AI): it lands 26% (46% from within 150 of an opponent who is
    # not blocking, jumping or knocked down; 16% from past 300), does ~0.27
    # when it lands, and keeps going through hits in its start-up (854 landed
    # after the bot was hit). So it is allowed only with three bars, when a
    # landed X-ray finishes the round, from close, and not into a block, a
    # jump or a knocked-down opponent. Without the bars the press is only a
    # stance flip.
    XRAY_METER = 1.0 - 1e-3
    XRAY_KILL = 0.26          # opponent life at most this
    XRAY_GAP = 150.0
    _XRAY_NO_KINDS = (0x08, 0x09, 0x0A, 0x0B, 0x4A, 0x4B)       # blocking, blockstun
    _JUMPS = (0x04, 0x05, 0x06, 0x07, 0x09, 0x0E)               # ACT_MOVE subs

    # Stuff gate (12-04, train.py --stuff-gate). Tonight's online fights:
    # 49% of the bot's attacks touched nothing, and after one it took 7.5% of
    # a bar in the next 2 s (1.7% after contact); 57% of those misses (80% vs
    # Hard AI) were the bot hit in its own start-up, three in four of them
    # by an attack of his that had already started. So while his attack is
    # coming (his start-up or active frames) and would reach, no attack of
    # ours whose first hit comes out after his: the game AI's exact frames to
    # his first active frame (Env._incoming, the press guard's test) when it
    # knows his move, else only moves out within STUFF_FAST frames. The
    # teleport stays allowed when his hit is DODGE_FROM+ frames away (the
    # dodge). Blocks, movement and X-ray are never gated (throws were not either
    # until 12-07: gate_throws); combos,
    # oki and punishes are not touched (he cannot attack from hitstun,
    # knockdown or recovery). A throw of his is not gated (a block does not
    # stop it). EX specials count as their plain version.
    STUFF_FAST = 10
    STUFF_RANGE = 300.0
    STUFF_REACH_SLACK = 20.0

    # Post-stun guard (12-09, train.py --post-stun-guard on). Online since 12-05
    # 09:02, when the bot left a standing hit reaction close to an opponent who
    # was already free: an attack pick got it hit first 61% of the time (202
    # picks, net -3.0% of a bar over the next 90 frames), a passive pick 19% (78,
    # +1.2%); his attack started a median 3 frames after the bot was free (90%
    # within 10). Frame traps after plus-on-hit pokes, from most opponents
    # (Quan Chi's d1 five times in one round, 1209_032057). The stuff gate and
    # the press guard cannot see them: he presses after the bot has picked. The
    # CPU seldom does it (offline the same attack picks netted +1.0%). So for
    # that one pick only the block moves are allowed: their guard step blocks
    # his next hit (escapes a throw, anti-airs a jump) and ends once he is calm.
    POST_STUN_GUARD = False
    POST_STUN_GAP = 260.0
    POST_STUN_WITHIN = 3
    _POST_STUN_MOVES = ("block", "block_low", "guard")
    _POST_STUN_FREE = (0x00, 0x01, 0x20)      # his kind: standing, crouching, walking
    _DODGES = ("teleport", "ex_teleport", "R_tele")

    # Jump-in rule (12-09, train.py --jumpin-rule on).
    # Online since 12-04 (tools/analysis/scratch_1209/jumpin_gate_check2.py), while he
    # was in the air in his own forward-jump arc (0x2004 / 0x2005) or attacking in the
    # air within 330 (Env.jumpin_threat): the bot's attack, hop, jump, dash, run,
    # forward-walk, throw and X-ray picks (959) netted -0.97% of a bar over the next 90
    # frames (he hit first 32%); its block, wait, crouch, back-walk, d2, flame aura and
    # teleport picks (2,087) +1.86 (the d2 alone +7.09; without it +1.18); kept above
    # taken away on each of the 6 days (+0.5 to +4.6). Kung Lao's dive kicks hit the
    # bot 21 of 36 times, mostly while it attacked or moved in (dive2.py). So while he
    # comes in only the kept moves are allowed (the anti-air reflex still fires from
    # their steps); Env.jumpin_stand makes the guard stand meanwhile.
    JUMPIN_RULE = False

    # Jump gate (12-09, train.py --jump-gate on).
    # Online since 12-04 (tools/analysis/scratch_1209/own_jumps2.py), the bot's jump
    # picks while his attack was in start-up or active frames on the ground (the stuff
    # gate's own trigger): he hit first 50%, net -4.65% of a bar over the next 90 frames
    # (157 picks; 22 more during a projectile's throw, -4.28) against -1.17 for its other
    # picks there, worse on 5 of 6 days. The stuff gate takes the attacks away there and
    # the network's next favourite was often a jump. And the neutral jump in neutral from
    # past its punch's reach (110): -1.2 a pick (91, worse at every distance and on every
    # day) against +0.3; plain neutral jumps with no attacks are rare to none in
    # online matches, where there are better evasion choices. So no jump moves while his
    # attack starts or is active, and no neutral jump while he is on the ground and free
    # (not attacking, blocking or hit) farther than its reach, unless a projectile of his
    # is out (the projectile guard's own record). His jumps at the bot: JUMPIN_RULE.
    JUMP_GATE = False
    JUMP_GATE_NJ_REACH = 110.0
    _JUMP_GATE_MOVES = ("jump", "jump_f", "jump_b")
    # 12-12: the jump-in attack had to be fixed (its jump
    # trajectories and the timing of its actual hit were off). The bot's own forward jumps
    # online 12-05..12-12 (his own jumps left out; raw frames, take-off gap to him):
    # from under 165 away 206 jump-ins, +3.00% of a bar each (the j2 cross-up hit 91%,
    # +5.85 each); from 165 on 166 of them, -2.13 each (-3.5 bars over 94 runs): the air
    # attack comes out ~21 frames up wherever the jump started, so from far it is out
    # while he is still out of reach, lands in front of him and is blocked, or sails over
    # him; and the 78 empty jumps (no air attack) lost 4.48 each, hit out of the air half
    # the time. The gap shrinks ~26 between the pick and the take-off (median; 6 frames):
    # jump_f picked from 180 on took off from past 165 in 108 of 121. So no forward jump
    # picked FAR_JUMPIN_GAP or more away, unless a projectile of his is out (jumping it,
    # as the jump gate). Timing the air attack off the real flight is the next step.
    FAR_JUMPIN = False
    FAR_JUMPIN_GAP = 180.0
    # 12-17 (train.py --approach; a sparring partner's rule, off by default). b1 (the Bo' Rai Cho
    # exploiter) sat at full screen blocking spears: since 12-15 the bot threw 8,325 far / full-screen spears at it,
    # the far ones blocked 85% and answered 1%. The Bo' Rai Cho people online spent 3% of their fights at full
    # screen (b1 31%) and 11% far, closed the gap themselves (a jump in 64% of the closes) and hit 80% of their
    # far sumo stomps. So from APPROACH_GAP away, free on the ground, with his attack not coming (not in its
    # start-up or active frames, no projectile of his out, not in the air): only APPROACH_MOVES (forward movement
    # and the character's long-range moves, data/moves/approach.json); the net picks among them.
    # 12-18 (train.py --neutral-start; his 12-17 "sits and waits for something to react to instead of actually
    # playing", plan agreed 9:4x PM CST: "yes go go"). Online 12-15..12-17 (102 runs): out of neutral (both free on
    # the ground) the bot started 48% of the exchanges, the people 47%; in his 12-17 evening 39 / 55, at 150-300 apart
    # 40 / 54, at 300-500 21 / 76. Through quiet spells of 1 s+ at mid range its pad held down 34%, block 20%. What an
    # opener was worth to the one who started (his life lost minus the starter's, to the next neutral or 3 s): at mid
    # range the bot's +2.0% a start (b+4 +3.9 over 90, b+3 +2.4 / 82, 2 +4.1 / 26, f+2 +7.0 / 25; the jab -2.9 / 47),
    # the people's -2.5 for them; at far range the people's -2.3, the bot's (walking / dashing in) about 0. So after
    # NS_AFTER frames of quiet (Env.quiet_frames), him on the ground and not attacking: at NS_MID apart only
    # NS_OPENERS (the net picks among them), at NS_FAR only NS_APPROACH (walk in to mid range). Like every narrowing
    # rule it gives way when nothing else would be left. On in a share of the matches (train.py
    # --neutral-start-share); the others log the same spells (Env.ns_log) to compare against.
    # 12-18 night (his 12-17 10 PM CST: "The bot is still a reactionary little waiting ... I dont care how much safer it
    # is it plays like a sitting duck"): on in every quiet spell online (no coin), after 12 quiet frames (train.py
    # --neutral-start-after), and in two more bands: NS_CLOSE (under 150: the openers too) and the far band out to full
    # screen (walk / dash / run in from anywhere past 300; it stopped at 500).
    NEUTRAL_START = False
    NS_AFTER = 30
    NS_CLOSE = (0.0, 150.0)
    NS_MID = (150.0, 300.0)
    NS_FAR = (300.0, 10000.0)
    NS_OPENERS: tuple = ("b4", "b3", "b+3,2", "b+3,2,f+2", "b+3~spear", "2", "2,1", "2,1,4", "2,1~fbc", "2,1~aura",
                         "2,1,4~tele", "2,1~spear", "f2")
    NS_APPROACH: tuple = ("walk_f", "dash_f", "run")
    # an opener counts as reaching while its first hit does too (reach.json + REACH_SLACK): a whiffed first hit
    # is a free punish, the thing the waiting was avoiding
    NS_FIRST = {"b4": "b4", "b3": "b3", "b+3,2": "b3", "b+3,2,f+2": "b3", "b+3~spear": "b3", "2": "2", "2,1": "2",
                "2,1,4": "2", "2,1~fbc": "2", "2,1~aura": "2", "2,1,4~tele": "2", "2,1~spear": "2", "f2": "f2"}
    APPROACH = False
    APPROACH_GAP = 300.0
    APPROACH_MOVES: tuple = ("walk_f", "dash_f", "run", "jump_f")
    # 12-13 evening (train.py --tele-close; off until a copy test). The bot's teleport picks online
    # 12-06..12-13 (its pad, no reflex; raw frames): picked under TELE_CLOSE_GAP from him while his
    # attack was in its start-up or active frames, the EX teleport was hit before it came out 26 times
    # in 29, the teleport 10 in 16, R_tele 6 in 12. The input is down, back, then the button; the
    # teleport showed on the bot's 7th frame after the pick (median), his hit came on its 4th. From
    # TELE_CLOSE_GAP on: 6 in 90, 7 in 41, 4 in 77. Blocking picks in the same spots lost less. So no
    # ex_teleport, teleport or R_tele while his attack is in its start-up or active frames under
    # TELE_CLOSE_GAP (TELE_RULE already covers him able to block).
    TELE_CLOSE = False
    TELE_CLOSE_GAP = 200.0
    # 12-17 (train.py --gun-guard; off until a copy test). Jacqui Full Auto torture copies (scripted zoner,
    # 1217_05xx): picks made while her machine gun was out and the bot 300+ away: teleport 188, out 2 (the next
    # bullet came first), -0.049 bars a pick; R_tele 45, -0.050; ex_teleport 10, -0.072; walk_b 11, -0.023;
    # dash_b and run 3, -0.07; crouch 520, -0.002 (8 frames); walk_f 52, -0.001. Per 60 frames: teleport
    # -0.044, crouch -0.014, walk_f -0.008. Those teleports were about 94% of all the damage the zoner did.
    # So no teleport, back walk, back dash or run while his gun is out from Env.GUN_GUARD_GAP (Env.gun_out).
    # 12-17 06:5x, zoner v5 (her guns chained 0-3 frames apart): those teleports were held as a block (the
    # projectile guard never pressed them: chip only); the loss was Hell Fire (SC_HellFire_TRAIT2, start-up 27).
    # Picked as her gun ends (the bot leaves blockstun at her frame ~73 of 77), it starts a frame or two before
    # her next gun, and her first bullet hits it at her frame 18, some 20 frames into its start-up: all 4 bullets
    # then land as hits (0.074) instead of chip (0.048). 7 such picks: dealt 0.017, taken 0.053 each. So Hell
    # Fire and EX Hell Fire join them.
    GUN_GUARD = False
    _GUN_OUT = ("ex_teleport", "teleport", "R_tele", "walk_b", "dash_b", "run", "hellfire", "ex_hellfire")
    # 12-17 07:2x (zoner v5, gun guard v2 on: 90% of what she still did was chip, 1.5-1.7 bars a minute while the bot
    # was 300+ away, each blocked gun pushing it back 50-90). Her 4 bullets reach the bot by her frame ~53; 300+ away it
    # is free again at her frame 70-73 (p10/p50, 1,386 guns) and her next gun's first bullet lands at ~100. Run picks
    # from her frame 71 on (gun guard off): 19, none hit, +102 closer each; crouch there 746, -1. So the gun guard lets
    # `run` through once her gun is GUN_LATE frames in (Env.gun_into), and GUN_RUNIN (train.py --gun-runin; off until
    # a copy test) makes the pick `run` then, the bot free on the ground GUN_RUNIN_GAP or more away.
    GUN_LATE = 55
    GUN_RUNIN = False
    GUN_RUNIN_GAP = 300.0
    # 12-17 (train.py --tele-table; off until a copy test). The far teleport into his move, next to guarding the
    # same move (tools/analysis/tele_vs_guard.py over the copies 12-14..12-17, picks 250+ away while he was in
    # an attack): 22 moves where the teleport family lost (net < 0 a pick) and did 0.015+ a bar per 60 frames
    # worse than guarding, data/moves/tele_table.json (Ermac's hover, Kung Jin's arrows, Tanya's teleport and
    # flips, Sub-Zero's EX clone, Kung Lao's hat orbit, Jacqui's gun, ...). With the rule on: no ex_teleport,
    # teleport or R_tele while he is in one of them TELE_TABLE_GAP or more away.
    TELE_TABLE = False
    TELE_TABLE_GAP = 250.0
    TELE_TABLE_FILE = "data/moves/tele_table.json"
    _tele_table: set | None = None
    # 12-14 (train.py --td-block; off until a copy test). The net's takedown pick (b,f,4: -32 on block, a
    # 58-frame recovery) while he holds block or is in blockstun (the tables' 'blocking': GUARD_ACTIONS or
    # 0x4A/0x4B), online 12-06..12-14, 113 picks: life traded in the 180 frames from the pick -0.035 bars a
    # pick (240 frames: -0.048), against +0.019 (+0.022) for every other pick he was blocking at; tonight
    # 61 of them against one Bo' Rai Cho, -0.055 a pick. Its 60-frame numbers look even (+0.015): the punish
    # comes after the recovery, which is also why mkx/adapt.py never stopped it. Of the takedowns that came
    # out into his block tonight (37), they dealt 1.05 bars and took 4.46. So no takedown pick while he
    # blocks, as the bot sees him; it stays everywhere else (from under 120 away it hit 440 of 457).
    TD_BLOCK = False
    # 12-15 (train.py --try-run P; the superexploiter partner only, off by default). People run
    # in on a blocked spear and hit the bot before it recovers, and the exploiter never learned it: right after
    # a blocked spear its net scored `run` 3.8 under its best pick (0.0% of the draws at tau 0.05; the people's
    # runs were labelled block in its demos, so the margin loss held run down). While the bot is still in a
    # spear (TRY_RUN_HASHES, his move hashes) more than TRY_RUN_GAP away (beyond f+1) and this bot is free on
    # the ground, it picks `run` (Bo' Rai Cho's run-in, mkx/actions.py) with probability TRY_RUN: a tryout, so
    # the learner sees what the run-in pays; the pick's recorded probability includes it
    # 21:5x: only within TRY_RUN_RECENT frames of its own blockstun (Env.last_blockstun): his spear blocked just
    # now, not one still coming (the first tryout ran into an EX spear's startup and took 0.32 of a bar)
    # 12-16 (after its sweep put Raiden on the floor, the bot stayed in its own corner; train.py
    # --corner-flip RATE, off by default). With its own back CF_BACK or less from its wall and him lying (0x460D)
    # CF_GAP_MIN..CF_GAP_MAX away, the pick is jump_f with probability CORNER_FLIP: the forward jump crosses him and
    # puts him in the corner. Copies 12-05..12-15, 1,129 jump_f picks with him lying within 240: crossed 97% at a gap
    # of 120-160, 88% at 80-120, 79% at 160-200, 50% at 200-240; ~46 frames from the pick to landing, ~250 forward;
    # 0.001 of a bar taken in the 60 frames after the landing when it crossed and landed after he got up (808),
    # 0.014 when it landed before (151). Online since 12-06 the bot made 456 picks there and none was jump_f.
    # 12-16 14:5x, the coin's own A/B (Hamilton corner_tim3.py, runs hp5/hp6 since 12:42, one row a knockdown): flipped
    # 26, net +1.5% of a bar a knockdown in the 5 s after he is up (+-3.7), stayed 29, +10.9 (+-2.9). The jump takes
    # 45-52 frames from the pick to landing and his get-up 9 more after his lying ends; flips with 30+ frames of his
    # lying left at the pick netted +12.8 (9), under 30 -4.6 (17, the bot hit in the air or on landing). His lying
    # after the bot's sweep (b+4) is his choice (26 or 41 frames on the copies; people rise early), so the flip waits
    # for CF_RISE_MIN frames of lying left by the get-up tables (OkiTables.rise_left: his earliest rise after that
    # cause; takedown 41 and b+3,2,f+2 38 at 9 frames lain, the sweep 24): no flip without the tables.
    CORNER_FLIP = 0.0
    CF_BACK = 160.0
    CF_GAP_MIN = 60.0
    CF_GAP_MAX = 190.0
    CF_RISE_MIN = 30.0
    TRY_RUN = 0.0
    TRY_RUN_GAP = 170.0
    TRY_RUN_RECENT = 4
    TRY_RUN_HASHES: frozenset = frozenset()
    # 12-15 (train.py --jumpb-wall; off unless turned on). The net's back jump (jump_b) with its own back
    # JUMPB_WALL_GAP or less from its wall. Online 12-06..12-15 (life traded from the pick, chip included), 78 such
    # picks; with him neither blocking nor in a hit reaction (69) they traded -4.0% of a bar a pick over 300 frames
    # (-2.4 over 150) against +0.7 (+0.2) for every other pick made there, and 120 frames later its back was a median
    # 23 from its wall (cornered). Away from the wall, same state of his (149): -1.5 against +1.9 over 300 frames, so
    # the corner is where it costs most (in his hit reactions, 42 picks, it did not lose). On 12-15
    # the bot kept jumping backwards into its own corner. Online 12-15 the memory net v2r picked jump_b 16.2 times a 1,000 picks, the main net h6m 0.2.
    # So no jump_b there; it stays everywhere else. The walls are at |y| 1300 on every stage (analysis/fight.WALL).
    JUMPB_WALL = False
    JUMPB_WALL_GAP = 450.0
    _WALL_Y = 1300.0
    # 12-14 (train.py --speedster on, with Env.speedster): while Reptile (Nimble)'s Speedster slows the bot's start-ups
    # (Env.slowed), only guards, d2, the EX teleport and the X-ray are picked. Copies, in the slowed window: spear -3.3%
    # of a bar a pick over the next second, EX spear -6.1, R_123 and 1,2,3 -4.3, d3 -4.1, 1,1,4 -5.6, 3 -4.8 (73% of
    # attack picks hit in their own start-up, 15% outside it); d2 +1.6, guard +1.1, the EX teleport about 0. Online
    # even the idle picks lose there (walking 4-5% a pick taken), so the rest go to guards, not walks
    # (data/agents/1214_0453_speedster_cost; replay about +0.03 bars a round online against him). d2 stays under
    # D2_BAN as everywhere (allowed only as an anti-air online).
    SPEEDSTER = False
    _SPD_KEEP = ("guard", "block", "block_low", "d2", "ex_teleport", "xray")
    _TD_BLOCK_GUARDS = (0x0800, 0x0A00, 0x0A01, 0x0901, 0x0B00)   # mkx/analysis/fight.GUARD_ACTIONS
    # 12-14 (train.py --neutral-low; off until a copy test). The into-attacks agent (data/agents/
    # 1214_0356_into_attacks): online since 12-06, picks pressed from 100-200 away with him free (standing,
    # crouching, walking; not attacking): the standing high-first starters (1, 2, 3, 4 strings, R_123, the
    # 2,1 routes) netted -0.047 bars a pick (n=561; 12-12..14 -0.064, n=108), the crouching starters d1 d3 d4
    # b4 -0.012 (n=250; -0.009). Against his highs a crouching attack was hit 1 time in 122, a standing one
    # 63% of 426 (his high passes over it); against his mids and lows both lose alike. So none of the
    # high-first moves (set_high_first, without d2, which has its own ban, and the specials) there; the net
    # picks the best of the rest. A ranking of the net's own picks, not a measured effect: copies first.
    # 04:4x, the neutral_passive agent (every decision there, 1,790, the bot's own combos counted whole):
    # no gain (-0.004 a replaced pick over 120 frames, -0.026 over 240); not for online on that evidence.
    NEUTRAL_LOW = False
    NEUTRAL_LOW_RANGE = (100.0, 200.0)
    _NL_SKIP = frozenset({"d2", "fbc", "fireball", "spear"})
    _NL_MOVES = (0x2000, 0x2001, 0x2003, 0x2010, 0x2014)   # walk, rise, dash/run (not his jumps)
    # 12-13: the bot got hit on the glaive's return, not the initial throw (train.py
    # --return-hold; off until a copy test). Kitana's EX glaive comes back (projectiles.RETURNS): 12 of
    # its 13 hits on 12-13 came after her throw animation, 11 after the bot had blocked it on the way
    # out, 10 of those as the bot pressed a move. While such a throw is out (Env.return_due: tracked
    # from any gap, projectiles.RETURN_HOLD frames from the throw or to its return), only
    # RETURN_HOLD_PICKS; the projectile guard keeps those blocking (attack_coming, guard's busy check).
    RETURN_HOLD = False
    RETURN_HOLD_PICKS = ("guard", "block", "block_low", "wait", "crouch")
    # 12-12: d2 banned online except inside combo routes (the bot
    # sat blocking under pressure and pressed d+2 out of it). train.py --d2-ban: the d2 pick is never
    # allowed (last in allowed(), so no other rule can bring it back; nothing else left = guard). The
    # routes that end in d+2 are other picks and stay. Env.d2_ban does the anti-air and get-up side.
    D2_BAN = False
    GUARD_TEST = False      # 12-16 torture test (train.py --guard-test): every pick is guard
    # 12-13: d2 allowed back as an anti-air only (that night the anti-air d2 hit 81%, 26 times).
    # D2_BAN_AIR_OK (train.py --d2-antiair, on by default): with D2_BAN on, the d2 pick stays
    # allowed while he is off the ground (abs z > 1 as the bot sees him, the jump gate's test); the ground d2
    # (out of block, into his pressure, as a poke) stays banned.
    D2_BAN_AIR_OK = False
    # 12-18 (the jump-ups). D2_BAN_AIR_OK held for any jump. Online 12-13..12-17 the d2 the network picked against his
    # straight and back jumps (Env.aa_early sends it 11 frames after his take-off; a back jump's at once) went out
    # under a jump that was not coming in: of 17, it hit him 3 times and was hit 12 (net -3.1% of life a d2 against
    # straight jumps, -5.2 against back jumps; the bot's block in the same jumps +1.6 / +1.2), while the 43 against
    # his forward jumps netted +7.4 each (scratchpad raw4lab/jumpups3.py, jumpups5.py). D2_AIR_FWD (train.py
    # --d2-air-fwd, on by default): the air exception holds only in his forward jump (Env._jump, tracked from its
    # take-off); against the others the d2 pick is banned as on the ground. The reflex anti-air (timed to his
    # landing) is not touched.
    D2_AIR_FWD = False
    # 12-10: the bot
    # starts 1,2,3 while he is still lying flat (0x460D), the whole string swings over
    # him, and he gets up into its recovery. Online since 12-07 the family picked while
    # he lay: he hit first 48-50% (other attacks 34%). LIE_HOLD: none of it while he
    # lies; it can go once his get-up (0x6202) shows. train.py --lie-hold (on online).
    LIE_HOLD = False
    LYING = 0x460D
    _LIE_HOLD_MOVES = ("1,2,3", "1,2,3~tele", "R_123")
    # 12-11: the bot kept spearing opponents who were blocking right in front of it.
    # CLOSE_SPEAR: no raw spear, EX spear or R_spear while he is within CLOSE_SPEAR_GAP, whatever he is doing.
    # 12-11 (strong players) 17 raw spears from under 250: none landed, 14 of 17 lost the trade, 17% taken and 3%
    # dealt on average in the 5 s after; he was already blocking at the pick in only 2 (the rest he blocked or jumped
    # on reaction), so a "he is blocking" rule would have missed them. Online 12-07..12-11, 136 spears from under
    # 250: about even (-0.2% a spear over 5 s, no state of his where they paid reliably); from 250+ +2.8 a spear
    # (497). train.py --close-spear (auto = on online).
    CLOSE_SPEAR = False
    CLOSE_SPEAR_GAP = 250.0
    _CLOSE_SPEAR_MOVES = ("spear", "ex_spear", "R_spear")
    # 12-11 (the online losses to Kano, Reptile, Johnny Cage: the bot's starter stuffed by
    # his faster poke pressed at the same moment). NEUTRAL_B1: no b+1 starter (12 frames to its first hit) while he
    # stands, crouches or walks free on the ground within NEUTRAL_B1_GAP. Every online run 12-06..12-11 03:20, the bot's fresh picks with him
    # standing, crouching or walking within 250, the first exchange in the next 90 frames: the four b+1 starters netted -2.1 a pick
    # (248 picks: R_aura_b12 -4.4, b+1,2 -2.5, R_aura_b12_tight -1.4, b+1,2~aura -0.8; his hit first in 45-63%),
    # the bot's other attacks from the same spots +1.0 (1512); below them on each of the six days and at both
    # <=150 and 150-250. Punishes, whiff punishes and picks with him in any other state keep them. auto = on online.
    NEUTRAL_B1 = False
    NEUTRAL_B1_GAP = 250.0
    # 12-11 (no EX route when the normal route kills; the plain-kills rule
    # covered the routes' EX auras, not the network's own EX specials: an EX Hell Fire at his 0.5%). EX_KILL_SWAP: the
    # network's EX special (ex_hellfire, ex_teleport, ex_fireball, ex_spear, ex_flame_aura) becomes its plain twin when
    # his life is at most EX_KILL_FRAC of the plain move's hit (the move table, mkx/movedata, the lower of its two
    # rows: Hell Fire 6, Teleport 5, Fire Ball 7, Spear 3, Burner 6), so the plain hit alone kills and the bar stays.
    # Online 12-05..12-11 with both alive: EX Hell Fire 27 of 522 picks there (22 killed within 2 s), EX Teleport 3,
    # EX Fire Ball 1, EX Spear 1. Only when the plain twin is allowed now (the masks). auto = on online.
    EX_KILL_SWAP = False
    EX_KILL_FRAC = 0.9
    EX_TWINS = {"ex_hellfire": "hellfire", "ex_teleport": "teleport", "ex_fireball": "fireball",
                "ex_spear": "spear", "ex_flame_aura": "flame_aura"}
    PLAIN_HIT = {"hellfire": 6.0, "teleport": 5.0, "fireball": 7.0, "spear": 3.0, "flame_aura": 6.0}
    _NEUTRAL_B1_MOVES = ("b+1,2", "b+1,2~aura", "R_aura_b12", "R_aura_b12_tight")
    _NEUTRAL_ACTS = (0x0000, 0x0100, 0x0101, 0x2000, 0x2001, 0x2013)   # standing, crouching, walking (lost_rounds)
    # 12-11: Sub-Zero Unbreakable's Ice Parry trap caught the bot every time. PARRY_HOLD:
    # while his parry stance can still catch (PARRY_ACTIVE: frames from when the bot first sees the move, measured as
    # in Env.FREE_MOVES), only moves that do not attack. Tonight 12 of the 30 Ice Parries that froze the bot (with a
    # press of the bot's to blame) came from a press made after the stance showed. Env.FREE_FROM punishes its end.
    # train.py --parry-hold (auto = on online).
    PARRY_HOLD = False
    PARRY_ACTIVE = {("char_subzero_a", "pFuncIceParry"): 36, ("char_subzero_a", "pFuncIceParryEX"): 36,
                    ("char_kano_a", "pFuncHighParry"): 30, ("char_kano_a", "pFuncLowParry"): 22}
    _PARRY_KEEP = ("block", "block_low", "guard", "crouch", "wait", "walk_b", "walk_f", "dash_b")
    # 12-10: the network's own picks whose first hit
    # is a high while he crouches as the bot sees him (Fighter.crouching, or a 0x53 crouching move: the
    # punish rule's test). Measured on the recorded runs (scratchpad highs/highs_env_rule.py; outcome from
    # the frame the move went active, net = his life lost minus mine in the 90 frames from there): copies
    # since 12-09 12:00 (1,465 runs) highs +2.55 (5,150 that came out; highs were 62% of the picks against
    # a croucher) against mids +6.28, lows +3.69, overheads +3.85; up close (<130) +1.67 against lows +3.97
    # and mids +6.16, at mid range (130-250) +3.32 against +3.61 and +6.40. Online since 12-08 (32 runs):
    # +2.17 against mids +6.96 and lows +4.22. CROUCH_HIGHS: none of them while he crouches; the punish
    # reflexes already pass highs over a crouching move (Env.punish_crouch). train.py --crouch-highs.
    CROUCH_HIGHS = False
    _JG_BUSY = (0x52, 0x53, 0x46, 0x42, 0x4A, 0x4B, 0x08, 0x09, 0x0A, 0x0B)
    _JUMPIN_KEEP = ("block", "block_low", "guard", "wait", "crouch", "walk_b", "d2",
                    "flame_aura", "ex_flame_aura", "teleport", "ex_teleport", "R_tele")

    # Fireball rules (12-04; train.py --no-fireball-rules turns them off).
    # The fireball cancel in real matches is often useless, and the
    # full fireball "can sometimes be a free punish unless the bots farther
    # off or chaining it". Measured on game copies (tools/lab_pressure.py and
    # per-frame traces, 12-04): the cancel spends 25 on a dash (0x2010), then
    # starts the run (0x2014, another 25) only if a full bar (50) is left
    # after the dash: 74 at the cancel point gave a dash, 78 a run (100 ->
    # 75 -> 49 from full). A dash cannot be cancelled: the attack after it is
    # eaten and he is free 13+ frames; with under ~25 a FULL fireball comes
    # out. Stamina can climb up to ~1 a frame between the pick and the cancel
    # (~20 frames) but stands still for ~2 s after any use, so the pick
    # itself needs FBC_STAMINA (75 + a margin), no regen counted.
    # Online 12-04 (tools/analysis/online_fbc_use.py) a raw
    # fireball from closer than 150 got the bot hit within 60 frames 53% of
    # the time (150-300: 9%): so none from closer than FIREBALL_CLOSE unless
    # he is in hitstun or blockstun (off the bot's own string).
    FIREBALL_RULES = True
    FBC_STAMINA = 78.0
    # FBC push (12-09, train.py --fbc-push on). FBCs are block pressure,
    # "2 1 fbc 2 1 pressure on block for through block damage"; push them only
    # "if an a/b shows it increases the amount of damage dealt to enemies through
    # their blocks". Recorded vs the CPU since 12-05 09:02, blocked: 2,1~fbc with
    # the run out dealt 0.65% chip in 137 frames, a plain 2,1 0.35% in 60 (0.28 vs
    # 0.35 a second), the bot took 3.9% in the run-in against 0.9%; the network
    # picks 2,1~fbc in 0.06% of decisions. For that A/B a pick of 2,1 becomes
    # 2,1~fbc whenever the masks allow it (the run's stamina): the same 2,1 first,
    # on block the fireball run cancel and an attack, on hit the airtight aura route.
    FBC_PUSH = False
    FIREBALL_CLOSE = 150.0
    _FBC = ("fbc", "2,1~fbc")
    _RAW_FIREBALLS = ("fireball", "ex_fireball")
    _CHAIN_KINDS = (0x46, 0x42, 0x4A, 0x4B)       # hit, knocked about, blockstun

    # Hell Fire rule (12-04 evening; train.py --no-hellfire-rule turns it off).
    # Hell Fire whiffs were costing the bot a lot. Online vs
    # a hovering and teleporting Ermac (runs from 1204_165941_online_fix_s9)
    # the bot pressed Hell Fire 207 times (154 of them EX) and 39 hit: 53%
    # while he was being hit or knocked down (0x46xx), 9% with him in the air
    # (hover, teleport, disappear, jumps), 6% on the ground in neutral. The
    # network learned it against the AI and had never seen a hover. So plain
    # and EX Hell Fire only while he is in a hit reaction; oki_hf checks that
    # itself (its `down` step).
    HELLFIRE_RULE = True
    _HELLFIRES = ("hellfire", "ex_hellfire")
    # ... and against zoning (12-04: ranged fireball spam beat the bot
    # easily): also while he is throwing a
    # projectile (mkx/projectiles.py) from HF_THROW_GAP or more away. Hell
    # Fire is unblockable and reaches full screen (start-up 27); whether it
    # beats his recovery, or trades, is the network's to learn.
    HELLFIRE_ON_THROWS = True
    HF_THROW_GAP = 200.0
    # Hell Fire needs the enemy on the ground (12-05: EX Hell Fire
    # hits anyone on the ground, but plain
    # Hell Fire misses an opponent lying down who has not got up).
    # Measured on the training fights since the 12-05 input fixes (11,929 Hell
    # Fires, each found by its move hash and credited to the pick that threw
    # it; tools/analysis/hellfire_outcomes.py): with the enemy still lying
    # (0x460D) on the frame before the pillar's first active frame, the plain
    # one did zero damage 787 times of 787 and EX hit 95%. Picked with the
    # enemy juggled or falling, the plain one did zero damage 88% of the time
    # (EX 6%); lying, 69% (EX 19%: the plain one lands only if the enemy is up
    # before the pillar comes). With the enemy in the air when the pillar
    # comes, either one misses 60-95%. So plain Hell Fire (hellfire, and
    # oki_hf, which presses it) only with the enemy on the ground and not lying
    # or held in a grab (0x4610); EX in any hit reaction, as before; at a
    # projectile thrower (HELLFIRE_ON_THROWS) only when the thrower is on the
    # ground. Replayed on those fights: 1,350 of the 2,483 zero-damage Hell
    # Fires ruled out, and 343 that landed (3.4% of the Hell Fire damage,
    # mostly oki_hf meeting a get-up). train.py --no-hf-ground-rule turns it off.
    HF_GROUND_RULE = True
    _HF_PLAIN = ("hellfire", "oki_hf")
    _HF_DOWN = (0x460D, 0x4610)       # lying knocked down, held in a grab
    # Teleport rule (12-09 evening; train.py --no-tele-rule turns it off).
    # The bot had to stop EX-teleporting into blockers (the online stats
    # showed it). The bot's own teleport picks online (ex_teleport, teleport and
    # R_tele, which opens with the plain teleport), his combos left out, split
    # by his can-block flag at the pick (Fighter.can_block, recorded since
    # 12-06; scratchpad permatch/tele2.py, data/analysis/lost_rounds_1209b.txt).
    # Net = his life its combos took minus its own life lost to the end of his
    # punish, in % of a bar. He could block: 232 picks, -1058% (12-09 alone: 63,
    # -358%; 10 blocked teleports punished by his jab cost 244% in one Triborg
    # fight). He could not: 147 picks, +363% (12-09: 43, +93%). So no teleport
    # while he could block a hit now; in his moves and hit reactions (the flag
    # off) they stay. An unread flag (None) rules nothing out. Not covered: he
    # is in the air coming down from a jump-in (the flag is off, then he blocks
    # on landing): 12-09 12 picks -35%, since 12-06 34 picks +128%.
    TELE_RULE = True
    _TELES = ("ex_teleport", "teleport", "R_tele")
    # Dead picks (12-05, found checking labels for the CPU-mirror data):
    # oki_hf stops at once unless he is in a hit reaction (its `down` step),
    # after_spear unless he is in hitstun or a move of ours is still out (its
    # `!20` step). The network picked them anyway: oki_hf was 6.9% of all
    # picks in the h6 runs, 99% of those 1 frame long and half followed by
    # oki_hf again (a 1-frame pass under a move's name); after_spear 0.7%.
    # Replayed on 60 runs, every pick this rules out did nothing of its own
    # (the 288 real oki_hf and 49 real after_spear picks stay allowed).
    # train.py --no-dead-pick-mask turns it off.
    # 12-06 (worstmm audit): "a move of ours is still out" was free() False,
    # and free() is False in a block, a crouch-block and a crouch as well. Of
    # 931 after_spear picks since 07:22 none came after a spear: mostly after
    # guard / walk_f / crouch / block, the bot holding a block. Its first step
    # presses nothing, so the bot let go of block (picked while he attacked:
    # hit within 30 frames 29%, 0.0104 of a bar a pick; guard in the same spot
    # 19%, 0.0036). Now it needs him in hitstun, or the bot's own spear out
    # (its move SC_Spear / SC_SpearEX / SC_SpearEXMB) and him not blocking.
    DEAD_PICK_MASK = True
    _SPEAR_FUNCS = ("SC_Spear", "SC_SpearEX", "SC_SpearEXMB")
    # EX meter (12-05, press audit cause B): an EX input without the bar
    # comes out as the plain special (1.2% of all presses, ex-came-out-plain),
    # so the bot picked one move and played another. A move with n EX presses
    # (route branches: the most any one takes) is allowed only with n bars.
    # One bar reads 0.333329 (EX came out, twice); 0.333205 and 0.332667 gave
    # the plain Hell Fire (diag6): the old 1/3 - 0.001 let those two through.
    EX_BAR = 0.33332
    def __init__(self, macros, policy, epsilon: float = 0.0, seed: int = 0,
                 reach: list[float] | None = None, first_hit: dict[str, int] | None = None):
        super().__init__(macros)
        self.policy = policy
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.mixup_margin = 0.0               # train.py --mixup-margin (12-07): see _mixup
        self.mix_rng = np.random.default_rng()   # its own stream, new each run: exploration is unchanged
        self.mixup_free = 0      # greedy picks in a free moment (the ones a margin may change)
        self.mixup_near = 0      # of those, with another allowed move within the margin
        self.mixup_changed = 0   # of those, picks that were not the best move
        # probability picks (brain v2, 12-12; mkx/r2d3.py): draw among the allowed moves with
        # probabilities softmax(Q / tau). tau is the net's own (its weights file) unless
        # soft_tau overrides it (train.py --soft-tau); 0 = always the best move, as before
        self.soft_tau: float | None = None
        self.soft_rng = np.random.default_rng()   # its own stream: exploration is unchanged
        self.soft_picks = 0      # picks drawn this way
        self.soft_changed = 0    # ... that were not the best allowed move
        self.last_prob = float("nan")   # the drawn pick's probability (recorded per decision)
        self.reach = None if reach is None else np.asarray(reach, dtype=np.float64)
        self.xray = self.index.get("xray", -1)
        self.masked_top = 0      # times the network's first choice was not allowed
        self.masked_xray = 0     # ... of which: X-ray outside the rule above
        self.masked_stuff = 0    # ... of which: turned away by the stuff gate
        self.masked_post_stun = 0    # ... of which: an attack right out of a hit reaction (post-stun guard)
        self.fbc_pushed = 0          # 2,1 picks played as 2,1~fbc (FBC_PUSH)
        self._push_from, self._push_to = self.index.get("2,1", -1), self.index.get("2,1~fbc", -1)
        self._last_ok: np.ndarray | None = None
        self.post_stun_applied = 0   # decisions the post-stun guard applied to
        self._ps_i = [self.index[n] for n in self._POST_STUN_MOVES if n in self.index]
        self._ps_ok: np.ndarray | None = None
        self.wake_calls: dict = {}   # picks the get-up rule made (12-11, Env.wake_call): {"d2": n, "block": n}
        self.d2_ban_applied = 0      # decisions where the d2 pick would have been allowed but for D2_BAN (12-12)
        self.masked_d2 = 0           # ... of which: the network's pick was the d2
        self.d2_air_allowed = 0      # decisions where the d2 stayed allowed because he was in the air (12-13)
        self.d2_air_fwd_masked = 0   # ... not allowed: he was in the air in a straight or back jump (12-18 D2_AIR_FWD)
        self._d2b_now = False        # the ban took the d2 away on this decision
        self.jumpin_applied = 0      # decisions the jump-in rule applied to (12-09)
        self.masked_jumpin = 0       # ... of which: the network's pick was taken away
        self._ji_i = [self.index[n] for n in self._JUMPIN_KEEP if n in self.index]
        self._ji_ok: np.ndarray | None = None
        self.jump_gate_applied = 0   # decisions the jump gate applied to (12-09)
        self.masked_jump_gate = 0    # ... of which: the network's pick was taken away
        self._jg_i = [self.index[n] for n in self._JUMP_GATE_MOVES if n in self.index]
        self._jg_nj = self.index.get("jump", -1)
        self.far_jumpin_applied = 0  # decisions the far jump-in gate applied to (12-12)
        self.masked_far_jumpin = 0   # ... of which: the network's pick was taken away
        self._fj_i = self.index.get("jump_f", -1)
        self._fj_ok: np.ndarray | None = None
        self.approach_applied = 0    # decisions the approach rule applied to (12-17)
        self.masked_approach = 0     # ... of which: the network's pick was taken away
        self._ap_ok: np.ndarray | None = None
        self._ap_cache: tuple | None = None
        self.lie_hold_applied = 0    # decisions taken while he lay, with the 1,2,3 family held (12-10)
        self.masked_lie_hold = 0     # ... of which: the network's pick was taken away
        self._lh_i = [self.index[n] for n in self._LIE_HOLD_MOVES if n in self.index]
        self._lh_ok: np.ndarray | None = None
        self.parry_hold_applied = 0   # decisions taken in his parry stance, attacks held (12-11)
        self.masked_parry_hold = 0    # ... of which: the network's pick was taken away
        self._ph_keep = [self.index[n] for n in self._PARRY_KEEP if n in self.index]
        self._ph_ok: np.ndarray | None = None
        self.ex_kill_swaps = 0        # EX specials turned into their plain twin, the plain hit killing (12-11)
        self._exk = {self.index[e]: self.index[p] for e, p in self.EX_TWINS.items()
                     if e in self.index and p in self.index}
        self.neutral_b1_applied = 0   # decisions taken with him free close, the b+1 starters held (12-11)
        self.masked_neutral_b1 = 0    # ... of which: the network's pick was taken away
        self._nb_i = [self.index[n] for n in self._NEUTRAL_B1_MOVES if n in self.index]
        self.neutral_start_mid = 0    # 12-18 decisions NEUTRAL_START narrowed to the openers (mid range)
        self.neutral_start_far = 0    # ... to walking in (far range, or no opener reaching)
        self.masked_neutral_start = 0  # ... of which: the network's pick was taken away
        self._ns_open_i = [self.index[n] for n in self.NS_OPENERS if n in self.index]
        self._ns_first_i = [self.index.get(self.NS_FIRST.get(n, n), self.index[n]) for n in self.NS_OPENERS
                            if n in self.index]
        self._ns_app_i = [self.index[n] for n in self.NS_APPROACH if n in self.index]
        self._ns_ok: np.ndarray | None = None
        self._nb_ok: np.ndarray | None = None
        self.close_spear_applied = 0  # decisions taken with him close, the raw spears held (12-11)
        self.masked_close_spear = 0   # ... of which: the network's pick was taken away
        self._cs_i = [self.index[n] for n in self._CLOSE_SPEAR_MOVES if n in self.index]
        self._cs_ok: np.ndarray | None = None
        self.crouch_highs_applied = 0   # decisions taken while he crouched, with the highs held (12-10)
        self.masked_crouch_highs = 0    # ... of which: the network's pick was taken away
        self._ch_i: list[int] = []      # set_high_first
        self._ch_ok: np.ndarray | None = None
        self.clone_tele_applied = 0     # decisions with his ice clone where a teleport comes out (Env.CLONE_RULE, 12-10)
        self.masked_clone_tele = 0      # ... of which: the network's pick (one opening with a teleport) was taken away
        self._co_i: list[int] | None = None
        self._co_ok: np.ndarray | None = None
        self._jg_ok: np.ndarray | None = None
        self.stuff_applied = 0   # decisions the stuff gate applied to
        self.masked_fbc = 0      # ... of which: an FBC move without the stamina
        self.masked_fireball = 0 # ... of which: a raw fireball from close
        self.masked_hellfire = 0 # ... of which: Hell Fire with him not in a hit reaction
        self.hellfire_throw_ok = 0   # decisions Hell Fire was allowed against a throw from range
        self._fbc_i = [self.index[n] for n in self._FBC if n in self.index]
        self._fb_i = [self.index[n] for n in self._RAW_FIREBALLS if n in self.index]
        self._hf_i = [self.index[n] for n in self._HELLFIRES if n in self.index]
        self._fire_ok: np.ndarray | None = None
        self._hf_ok: np.ndarray | None = None
        self.masked_tele = 0     # ... of which: a teleport while he could block (TELE_RULE)
        self._tele_i = [self.index[n] for n in self._TELES if n in self.index]
        self._tele_ok: np.ndarray | None = None
        self.tele_close_applied = 0  # decisions the close teleport rule applied to (12-13)
        self.masked_tele_close = 0   # ... of which: the network's pick was taken away
        self._tc_ok: np.ndarray | None = None
        self.gun_guard_applied = 0   # decisions the gun guard applied to (12-17)
        self.masked_gun_guard = 0    # ... of which: the network's pick was taken away
        self._gg_i = [self.index[n] for n in self._GUN_OUT if n in self.index]
        self._gg_ok: np.ndarray | None = None
        self.gun_late = 0            # gun guard decisions late in his gun: run let through (GUN_LATE)
        self.gun_runin_applied = 0   # decisions in the gun run-in's moment (GUN_RUNIN)
        self.gun_runins = 0          # ... of which: the pick was something else and became run
        self.tele_table_applied = 0  # decisions the teleport table applied to (12-17)
        self.masked_tele_table = 0   # ... of which: the network's pick was taken away
        self.far_tele_masks = 0      # 12-18 decisions with far teleports off (Env.FAR_TELE_STOP)
        self._tt_ok: np.ndarray | None = None
        self.td_block_applied = 0    # decisions the takedown-into-block rule applied to (12-14)
        self.try_run_applied = 0     # decisions in the run-in tryout's moment (12-15, TRY_RUN)
        self.corner_flip_applied = 0  # decisions in the corner flip's moment (12-16, CORNER_FLIP)
        self.corner_flip_picks = 0   # ... of which: the flip picked jump_f
        self.corner_flip_masked = 0  # ... moments where a rule had taken jump_f away (no flip)
        self.corner_flip_draws = 0   # knockdowns the flip's coin was drawn for
        self.corner_flip_notready = 0  # moments in place but the bot not able to act by the press (_cf_ready)
        self.corner_flip_early = 0   # moments in place but his get-up too soon for the jump (CF_RISE_MIN, 12-16)
        self._cf_kd = None
        self._cf_on = False
        self.try_run_picks = 0       # ... of which: the tryout picked `run`
        self.speedster_applied = 0   # decisions made while his Speedster slowed the bot (12-14, SPEEDSTER)
        self.masked_speedster = 0    # ... of which: the network's pick was taken away
        self._spd_ok = None
        self.masked_td_block = 0     # ... of which: the network's pick (the takedown) was taken away
        self._tdb_ok: np.ndarray | None = None
        self.jumpb_wall_applied = 0  # decisions the back-jump-into-its-corner rule applied to (12-15)
        self.masked_jumpb_wall = 0   # ... of which: the network's pick (jump_b) was taken away
        self._jbw_ok: np.ndarray | None = None
        self._jb_i = self.index.get("jump_b")
        self.neutral_low_applied = 0   # decisions the neutral-zone rule applied to (12-14)
        self.masked_neutral_low = 0    # ... of which: the network's pick (a high-first move) was taken away
        self._nl_ok: np.ndarray | None = None
        self._nl_i: list[int] = []      # set_high_first
        self._td_i = self.index.get("takedown")
        self._run_i = self.index.get("run")
        self._spd_i = [self.index[n] for n in self._SPD_KEEP if n in self.index]
        self.return_hold_applied = 0 # decisions while a throw of his that comes back was out (12-13)
        self.masked_return_hold = 0  # ... of which: the network's pick was taken away
        self._rh_ok: np.ndarray | None = None
        self._rh_allow = np.array([m.name in self.RETURN_HOLD_PICKS for m in self.macros], dtype=bool)
        self._gate: list[tuple[int, int, bool]] = []
        if first_hit:
            times = dict(first_hit)
            for m in macros:     # EX specials / flame aura: their plain version's time
                if m.name not in times:
                    plain = m.name[3:] if m.name.startswith("ex_") else ("ex_" + m.name)
                    if plain in first_hit:
                        times[m.name] = first_hit[plain]
            self._gate = [(self.index[n], int(t), n in self._DODGES)
                          for n, t in times.items() if n in self.index and n != "xray"]
        self._gate_ok: np.ndarray | None = None
        self.masked_meter = 0     # ... of which: an EX move without the bars
        self._ex_bars = [(i, n) for i, m in enumerate(macros) if (n := self.ex_presses(m.steps))]
        self._meter_ok: np.ndarray | None = None
        self.masked_stamina = 0   # ... of which: a run / back dash without the stamina (Env.RUN_STAMINA)
        self._stamina_i = [i for i, m in enumerate(macros) if Env.needs_stamina(m.steps)]
        self._stamina_ok: np.ndarray | None = None
        self.masked_pursuit = 0   # ... of which: a dash or run while Jason's Pursuit is on (Env.pursuit_on, 12-06)
        self._dash_i = [i for i, m in enumerate(macros) if Env.neutral_dash(m.steps)]
        self._pursuit_ok: np.ndarray | None = None
        self.masked_aura = 0      # ... of which: a Flame Aura while the last one burns (Env.AURA_FRAMES)
        self._aura_i = [(i, min(ks)) for i, m in enumerate(macros) if (ks := Env.aura_offsets(m.steps))]
        self._aura_ok: np.ndarray | None = None
        self.masked_dead = 0      # ... of which: oki_hf / after_spear that would stop at once
        self._oki_i = self.index.get("oki_hf", -1)
        self._aspear_i = self.index.get("after_spear", -1)
        self._d2_i = self.index.get("d2", -1)
        self._dead_ok: np.ndarray | None = None
        self.oki_gate = None      # mkx.oki_gate.OkiGate with train.py --oki-gate (12-08); reads env.oki (LieTracker)
        # 12-08 the mid-range poke rule (train.py --poke-rule, mkx/poke_rule.py; reads env.pokes)
        self._poke_table: list[tuple[int, int]] = []   # (move index, frames to its first hit)
        self._poke_ok: np.ndarray | None = None
        self.poke_applied = 0     # decisions the poke rule acted on
        self.masked_poke = 0      # ... and turned the first choice away
        self._ctr_ok: np.ndarray | None = None   # 12-08 counters (train.py --counters; env.counters)
        self.masked_oki = 0       # ... of which: an attack over before he can get up (knockdown timing)
        self._oki_ok: np.ndarray | None = None
        self._oki_key = None      # (knockdown number, cause hash) that _oki_cause is for
        self._oki_cause = "-"
        self.oki_share = 1.0      # share of knockdowns the gate is on for (train.py --oki-gate-share: per-knockdown A/B)
        self._oki_rng = np.random.default_rng()   # its own coin (the exploration stream stays as it was)
        self._oki_kd = None       # (knockdown number, first down frame) the coin was flipped for
        self._oki_on = True
        self.rise_share = 0.0     # 12-08 share of knockdowns the rise-timed rule is on for (train.py --rise-time; Env._rise_hold)
        self.predict_share = 0.0  # 12-08 share of knockdowns the predicted timing is on for (train.py --predict-time; Env._predict_hold)
        self._oki_arm = "none"    # this knockdown's arm: rise (the rule) / gate / none
        self.oki_seen = 0         # oki_log entries made
        self.oki_log: list = []   # ('kd', his first down frame, gate on) / ('held', first down frame, lain, move)
        self.masked_hf_ground = 0  # ... of which: plain Hell Fire / oki_hf with the enemy down or in the air, any Hell Fire at an air throw
        self._hfp_i = [self.index[n] for n in self._HF_PLAIN if n in self.index]
        self._hf_ground_ok: np.ndarray | None = None
        self.masked_zoner = 0     # picks the zoner range limits changed (the best move the other rules allow was limited; mkx/zoner_range.py, 12-06)
        self.zoner_range: list[tuple[int, float]] = []   # (macro index, farthest start gap), this fight's
        self._zr_ok: np.ndarray | None = None
        self._pre_zr: np.ndarray | None = None   # allowed() before the limits
        # in-fight adaptation (mkx/adapt.py FightAdapt, 12-07): moves that keep getting
        # the bot hit first in this fight are left out for a while; None = off
        self.adapt = None
        self.masked_adapt = 0     # picks the adaptation changed
        self._ad_ok: np.ndarray | None = None
        self._pre_ad: np.ndarray | None = None   # allowed() before it

    @staticmethod
    def ex_presses(steps) -> int:
        """EX presses a step list may make (an attack button pressed fresh
        with block; the FBC's run, f+1+block with the 1 still held from the
        fireball, is none): its own plus the most any one branch (on_hit,
        choice) adds."""
        atk = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)
        n, held = 0, 0
        for k, st in enumerate(steps):
            b = int(st.buttons)
            if b & atk & ~held and b & int(Btn.BLOCK):
                n += 1
            held = b & atk
            if st.on_hit:        # a hit plays on_hit and ends the macro there
                return n + max(PolicyBot.ex_presses(st.on_hit), PolicyBot.ex_presses(steps[k + 1:]))
            if st.choice:
                n += max(PolicyBot.ex_presses(c) for c in st.choice)
            if st.best:          # an @m alternative is only played with its bars (Env._best_ok)
                n += max((PolicyBot.ex_presses(alt) for conds, alt in st.best
                          if not any(c[0] == "m" for c in conds)), default=0)
        return n

    def stamina_mask(self, me) -> np.ndarray | None:
        """Runs and back dashes the bot has the stamina for (None = nothing
        ruled out). Stamina only climbs between the pick and the run or dash
        in these macros, so no margin; Env drops one that still falls short."""
        if not self._stamina_i or me.stamina >= Env.RUN_STAMINA:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._stamina_i] = False
        return ok

    def pursuit_mask(self, env) -> np.ndarray | None:
        """12-06: while Jason's Pursuit is on (Env.pursuit_on) no dash or run
        comes out, so moves that begin with one (Env.neutral_dash: dash_f,
        dash_b, run and the like) are ruled out (None = nothing ruled out);
        Env drops one that still reaches a dash then."""
        on = getattr(env, "pursuit_on", None)
        if not self._dash_i or on is None or not on():
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._dash_i] = False
        return ok

    def aura_mask(self, env: Env) -> np.ndarray | None:
        """Macros whose earliest Burner button would land while the last
        Flame Aura still burns are ruled out (None = nothing ruled out); Env
        drops one whose Burner still would."""
        if not self._aura_i:
            return None
        left = env.aura_left(env.net_delay + 1)
        if left <= 0:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        for i, k in self._aura_i:
            if k < left:
                ok[i] = False
        return None if ok.all() else ok

    def meter_mask(self, me) -> np.ndarray | None:
        """EX moves the bot has the bars for now (None = nothing ruled out)."""
        if not self._ex_bars:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        for i, n in self._ex_bars:
            if me.meter < n * self.EX_BAR:
                ok[i] = False
        return None if ok.all() else ok

    # 12-18 (X-ray only for 50% or more; train.py --xray-min): the plain X-ray pick
    # (~27% when it lands, above) never reaches it, so it is never allowed (route X-rays: actions.xray_spec).
    XRAY_NEVER = False

    def xray_ok(self, me, opp) -> bool:
        if self.XRAY_NEVER:
            return False
        if me.meter < self.XRAY_METER or opp.life > self.XRAY_KILL:
            return False
        if abs(me.y - opp.y) > self.XRAY_GAP:
            return False
        kind, sub = (int(opp.action) >> 8) & 0xFF, int(opp.action) & 0xFF
        if kind in self._XRAY_NO_KINDS:
            return False
        if kind == 0x20 and sub in self._JUMPS:
            return False
        if kind == 0x46 and sub in (0x0D, 0x10):    # knocked down
            return False
        return True

    def set_poke_rule(self, times: dict[str, int]) -> None:
        """Turn the mid-range poke rule on (12-08, train.py --poke-rule). times: {macro:
        frames to its first hit} for the attacks and throws (attack_first_hits,
        throw_first_hits); EX specials and the flame aura take their plain version's
        time, as in the stuff gate; the X-ray is left out (armour)."""
        t = dict(times)
        for m in self.macros:
            if m.name not in t:
                plain = m.name[3:] if m.name.startswith("ex_") else ("ex_" + m.name)
                if plain in times:
                    t[m.name] = times[plain]
        self._poke_table = [(self.index[n], int(v)) for n, v in t.items()
                            if n in self.index and n != "xray"]

    def poke_mask(self, env: Env, me, opp) -> np.ndarray | None:
        """Moves the poke rule allows now (None = it does not act): once his fast pokes
        have reached the bot (env.pokes armed), while he is free on the ground within
        their range, no move whose first hit comes later than his fastest poke plus
        the input delay."""
        pr = getattr(env, "pokes", None)
        if not self._poke_table or pr is None:
            return None
        arm = pr.armed()
        if not poke_rule.applies(arm, me, opp):
            return None
        limit = arm[1] + int(getattr(env, "net_delay", 0) or 0)
        ok = np.ones(len(self.macros), dtype=bool)
        for i, need in self._poke_table:
            if need > limit:
                ok[i] = False
        if ok.all():
            return None
        self.poke_applied += 1
        return ok

    def counters_mask(self, env: Env, me, opp) -> np.ndarray | None:
        """Moves the counters for the loss study's players allow now (12-08,
        mkx/counters.py; None = none acts)."""
        c = getattr(env, "counters", None)
        return None if c is None else c.mask(me, opp)

    def gate_throws(self, times: dict[str, int]) -> None:
        """Put the bot's throws in the stuff gate (only when the gate is on), timed
        like the attacks (actions.throw_first_hits). 12-07, to make the bot
        foolproof: in the online fights 12-04 evening .. 12-07 the bot's throws
        picked while his attack was starting or active lost 5.8% a pick (110 picks,
        -6.4 bars; hit within 30 frames 76% of the time), while its throws at a
        blocking or recovering opponent broke even or won. A throw only beats a
        block; the gate with the throws' times would have ruled out 108 of those
        110 (-6.6 bars) and kept 2 whose throw came out first (+9.1%)."""
        if not self._gate:
            return
        have = {i for i, _, _ in self._gate}
        for n, t in times.items():
            if n in self.index and self.index[n] not in have:
                self._gate.append((self.index[n], int(t), False))

    def stuff_mask(self, env: Env) -> np.ndarray | None:
        """Moves the stuff gate allows now (None = it does not apply)."""
        if not self._gate:
            return None
        me, opp = env.seen()
        if (opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.phase not in (1, 2):
            return None
        if 11 <= opp.block_req <= 18:
            return None
        inc = env._incoming()
        if inc is not None:
            his_in, gap, his_reach, _ = inc
            if gap > his_reach + self.STUFF_REACH_SLACK:
                return None
            limit, dodge_ok = his_in - env.INT_LAG, his_in >= env.DODGE_FROM
        else:
            if abs(me.y - opp.y) > self.STUFF_RANGE:
                return None
            # online our moves come out env.net_delay frames later (Env.__init__;
            # the branch above gets it through env.INT_LAG)
            limit, dodge_ok = self.STUFF_FAST - getattr(env, "net_delay", 0), False
        self.stuff_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        for i, need, dodge in self._gate:
            if need > limit and not (dodge and dodge_ok):
                ok[i] = False
        return ok

    def jumpin_mask(self, env: Env) -> np.ndarray | None:
        """Only the kept moves while he comes in through the air (JUMPIN_RULE,
        Env.jumpin_threat); None = it does not apply."""
        if not self.JUMPIN_RULE or not self._ji_i:
            return None
        threat = getattr(env, "jumpin_threat", None)
        if threat is None or not threat():
            return None
        self.jumpin_applied += 1
        ok = np.zeros(len(self.macros), dtype=bool)
        ok[self._ji_i] = True
        return ok

    def wake_mask(self, env: Env) -> np.ndarray | None:
        """Getting up with him in the air over the bot (Env.wake_call): only d+2, or only a standing block."""
        call = getattr(env, "wake_call", None)
        want = call() if call is not None else None
        i = self.index.get(want) if want else None
        if i is None:
            return None
        self.wake_calls[want] = self.wake_calls.get(want, 0) + 1
        ok = np.zeros(len(self.macros), dtype=bool)
        ok[i] = True
        return ok

    def jump_gate_mask(self, env: Env) -> np.ndarray | None:
        """Moves the jump gate allows now (JUMP_GATE); None = it does not apply."""
        if not self.JUMP_GATE or not self._jg_i:
            return None
        me, opp = env.seen()
        k = (int(opp.action) >> 8) & 0xFF
        grounded = abs(float(opp.z)) <= 1
        if grounded and k in (0x52, 0x53) and opp.phase in (1, 2):
            off = self._jg_i
        elif (self._jg_nj >= 0 and grounded and k not in self._JG_BUSY
              and abs(me.y - opp.y) > self.JUMP_GATE_NJ_REACH):
            proj_out = getattr(env, "projectile_out", None)
            if proj_out is not None and proj_out():
                return None
            off = [self._jg_nj]
        else:
            return None
        self.jump_gate_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[off] = False
        return ok

    def far_jumpin_mask(self, env: Env) -> np.ndarray | None:
        """Moves the far jump-in gate allows now (FAR_JUMPIN): no forward jump picked
        FAR_JUMPIN_GAP or more away from him, unless a projectile of his is out; None =
        it does not apply."""
        if not self.FAR_JUMPIN or self._fj_i < 0:
            return None
        me, opp = env.seen()
        if abs(me.y - opp.y) < self.FAR_JUMPIN_GAP:
            return None
        proj_out = getattr(env, "projectile_out", None)
        if proj_out is not None and proj_out():
            return None
        self.far_jumpin_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._fj_i] = False
        return ok

    def approach_mask(self, env: Env) -> np.ndarray | None:
        """Moves the approach rule allows now (APPROACH): APPROACH_MOVES only, from APPROACH_GAP or more away,
        the bot free on the ground and his attack not coming (his recovery is fine); None = it does not apply."""
        if not self.APPROACH:
            return None
        moves = tuple(self.APPROACH_MOVES)
        if self._ap_cache is None or self._ap_cache[0] != moves:
            self._ap_cache = (moves, [self.index[n] for n in moves if n in self.index])
        idx = self._ap_cache[1]
        if not idx:
            return None
        me, opp = env.seen()
        if abs(me.y - opp.y) < self.APPROACH_GAP or abs(me.z) >= 1 or not me.free:
            return None
        if opp.airborne or (opp.attacking and opp.phase != PHASE_RECOVERY):
            return None
        proj_out = getattr(env, "projectile_out", None)
        if proj_out is not None and proj_out():
            return None
        self.approach_applied += 1
        ok = np.zeros(len(self.macros), dtype=bool)
        ok[idx] = True
        return ok

    def neutral_start_mask(self, env: Env) -> np.ndarray | None:
        """NEUTRAL_START: after NS_AFTER quiet frames (Env.quiet_frames), him on the ground and not attacking, on a
        spell whose coin is on (Env.ns_spell): at NS_MID apart the openers that reach (none reaches: walk in), at
        NS_FAR walking in; None = it does not apply."""
        if not self.NEUTRAL_START:
            return None
        qf = getattr(env, "quiet_frames", None)
        if qf is None or not getattr(env, "NS_TRACK", False) or qf() < self.NS_AFTER:
            return None
        me, opp = env.seen()
        if not me.free or abs(me.z) >= 1 or opp.airborne or opp.attacking:
            return None
        gap = abs(float(me.y) - float(opp.y))
        if self.NS_MID[0] <= gap < self.NS_MID[1]:
            band = "mid"
        elif self.NS_CLOSE[0] <= gap < self.NS_CLOSE[1]:
            band = "close"
        elif self.NS_FAR[0] <= gap < self.NS_FAR[1]:
            band = "far"
        else:
            return None
        if not env.ns_spell(band):
            return None
        idx = []
        if band in ("mid", "close"):
            idx = [i for i, f in zip(self._ns_open_i, self._ns_first_i)
                   if self.reach is None or min(self.reach[i], self.reach[f]) + self.REACH_SLACK >= gap]
        if idx:
            self.neutral_start_mid += 1
        else:
            idx = self._ns_app_i
            self.neutral_start_far += 1
        if not idx:
            return None
        ok = np.zeros(len(self.macros), dtype=bool)
        ok[idx] = True
        return ok

    def td_block_mask(self, env: Env) -> np.ndarray | None:
        """Moves the takedown-into-block rule allows now (TD_BLOCK): no takedown while he holds block or
        is in blockstun, as the bot sees him; None = it does not apply."""
        if not self.TD_BLOCK or self._td_i is None:
            return None
        _me, opp = env.seen()
        a = int(opp.action) & 0xFFFF
        if a not in self._TD_BLOCK_GUARDS and (a >> 8) & 0xFF not in (0x4A, 0x4B):
            return None
        self.td_block_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._td_i] = False
        return ok

    def try_run(self, env: Env, ok, pick: int) -> int:
        """The run-in tryout (TRY_RUN): `pick`, or `run` with probability TRY_RUN while the bot is still in
        a spear beyond f+1 reach and this bot is free on the ground."""
        i = self._run_i
        if not self.TRY_RUN or i is None or not self.TRY_RUN_HASHES or (ok is not None and not ok[i]):
            return pick
        me, opp = env.seen()
        if (int(opp.move_hash) & 0xFFFFFFFF) not in self.TRY_RUN_HASHES or abs(me.y - opp.y) <= self.TRY_RUN_GAP:
            return pick
        if abs(me.z) >= 1 or not env.free():
            return pick
        if env.frames - getattr(env, "last_blockstun", -10 ** 9) > self.TRY_RUN_RECENT:
            return pick
        self.try_run_applied += 1
        p = float(getattr(self, "last_prob", 1.0) or 0.0)
        if self.soft_rng.random() >= self.TRY_RUN:
            self.last_prob = (1.0 - self.TRY_RUN) * p + (self.TRY_RUN if pick == i else 0.0)
            return pick
        self.try_run_picks += 1
        self.last_prob = self.TRY_RUN + ((1.0 - self.TRY_RUN) * p if pick == i else 0.0)
        return i

    def corner_flip(self, env: Env, ok, pick: int) -> int:
        """The corner flip (CORNER_FLIP): `pick`, or jump_f with probability CORNER_FLIP while the bot is free on the
        ground with its back to its wall and him lying in front of it within jump-over range."""
        i = self._fj_i
        if not self.CORNER_FLIP or i is None or i < 0:
            return pick
        me, opp = env.seen()
        if int(opp.action) != 0x460D or abs(me.z) >= 1 or abs(float(opp.z)) > 1:
            return pick
        if not self.CF_GAP_MIN <= abs(me.y - opp.y) <= self.CF_GAP_MAX:
            return pick
        back = me.y + self._WALL_Y if me.y <= opp.y else self._WALL_Y - me.y
        if back > self.CF_BACK:
            return pick
        if not self._cf_ready(env, me):
            self.corner_flip_notready += 1
            return pick
        left = self._cf_lie_left(env, me)
        if left is None or left < self.CF_RISE_MIN:
            self.corner_flip_early += 1
            return pick
        if ok is not None and not ok[i]:
            self.corner_flip_masked += 1
            return pick
        self.corner_flip_applied += 1
        # one coin per knockdown (Env.oki: knockdown count and start), so a knockdown is flipped or left whole
        # and the two can be compared; without the tracker, a coin per decision
        tr = getattr(env, "oki", None)
        kd = (getattr(tr, "knockdowns", None), getattr(tr, "start", None)) if tr is not None else None
        if kd is None or kd != self._cf_kd:
            self._cf_kd = kd
            self._cf_on = bool(self.CORNER_FLIP >= 1.0 or self.soft_rng.random() < self.CORNER_FLIP)
            self.corner_flip_draws += 1
        p = float(getattr(self, "last_prob", 1.0) or 0.0)
        if not self._cf_on:
            self.last_prob = (1.0 - self.CORNER_FLIP) * p + (self.CORNER_FLIP if pick == i else 0.0)
            return pick
        self.corner_flip_picks += 1
        self.last_prob = self.CORNER_FLIP + ((1.0 - self.CORNER_FLIP) * p if pick == i else 0.0)
        return i

    def _cf_lie_left(self, env: Env, me) -> float | None:
        """Frames he must still lie by the get-up tables (OkiTables.rise_left: his earliest rise after the bot's move
        that knocked him down, given the frames he has lain); None without the tables or the knockdown tracker
        (train.py --predict-time / --rise-time / --oki-gate load them)."""
        gate, tr = self.oki_gate, getattr(env, "oki", None)
        if gate is None or tr is None or not getattr(tr, "down", False):
            return None
        name = getattr(me, "name", "") or ""
        e = movedata.by_hash(name, tr.cause) if tr.cause and name else None
        cause = (e or {}).get("func") or ("-" if not tr.cause else "?")
        return gate.tables.rise_left(cause, int(tr.lain))

    @staticmethod
    def _cf_ready(env: Env, me) -> bool:
        """The corner flip's 'free': the bot can act now, or will by the time this pick's first press lands. 12-16
        12:4x: in the package A/B (hp4-6) the flip drew no coin in 23 corner knockdowns: the pick after the bot's own
        knockdown move is made link_lead frames before that move ends (Env._act_wait's early break, act_early), with
        the bot still in it (0x52), and Env.free() said no; the next pick came after he was up."""
        if env.free() or env.actionable():
            return True
        if (int(me.action) >> 8) & 0xFF in (0x52, 0x53):
            left = env._free_in()
            return left is not None and left <= max(int(getattr(env, "link_lead", 0) or 0), 1)
        return False

    def jumpb_wall_mask(self, env: Env) -> np.ndarray | None:
        """Moves the back-jump-into-its-corner rule allows now (JUMPB_WALL): no jump_b with its own back
        JUMPB_WALL_GAP or less from its wall; None = it does not apply."""
        if not self.JUMPB_WALL or self._jb_i is None:
            return None
        me, opp = env.seen()
        back = me.y + self._WALL_Y if me.y <= opp.y else self._WALL_Y - me.y
        if back > self.JUMPB_WALL_GAP:
            return None
        self.jumpb_wall_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._jb_i] = False
        return ok

    def speedster_mask(self, env: Env) -> np.ndarray | None:
        """Moves allowed while his Speedster slows the bot (SPEEDSTER; Env.slowed, SPD_LEAD ahead): guards, d2,
        the EX teleport and the X-ray; None = it does not apply."""
        if not self.SPEEDSTER or not self._spd_i or not getattr(env, "speedster", False):
            return None
        if not env.slowed(env.SPD_LEAD):
            return None
        self.speedster_applied += 1
        ok = np.zeros(len(self.macros), dtype=bool)
        ok[self._spd_i] = True
        return ok

    def neutral_low_mask(self, env: Env) -> np.ndarray | None:
        """Everything but the high-first moves while he is free 100-200 away (NEUTRAL_LOW): standing,
        crouching, walking, dashing or rising, not attacking, as the bot sees him; None = it does not apply."""
        if not self.NEUTRAL_LOW or not self._nl_i:
            return None
        me, opp = env.seen()
        a = int(opp.action) & 0xFFFF
        if opp.attacking or not ((a >> 8) in (0x00, 0x01) or a in self._NL_MOVES):
            return None
        lo, hi = self.NEUTRAL_LOW_RANGE
        if not lo <= abs(float(opp.y) - float(me.y)) < hi:
            return None
        self.neutral_low_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._nl_i] = False
        return ok

    def tele_close_mask(self, env: Env) -> np.ndarray | None:
        """Moves the close teleport rule allows now (TELE_CLOSE): no ex_teleport, teleport or R_tele
        while his attack is in its start-up or active frames under TELE_CLOSE_GAP; None = it does
        not apply."""
        if not self.TELE_CLOSE or not self._tele_i:
            return None
        me, opp = env.seen()
        if (int(opp.action) >> 8) & 0xFF not in (0x52, 0x53) or opp.phase not in (PHASE_STARTUP, PHASE_ACTIVE):
            return None
        if abs(me.y - opp.y) >= self.TELE_CLOSE_GAP:
            return None
        self.tele_close_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._tele_i] = False
        return ok

    def gun_guard_mask(self, env: Env) -> np.ndarray | None:
        """Moves the gun guard allows now (GUN_GUARD): none of _GUN_OUT while his machine gun is out
        (Env.gun_out); None = it does not apply."""
        if not self.GUN_GUARD or not self._gg_i:
            return None
        out = getattr(env, "gun_out", None)
        if out is None or not out():
            return None
        self.gun_guard_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._gg_i] = False
        into = getattr(env, "gun_into", None)
        t = into() if into is not None and self._run_i is not None else None
        if t is not None and t >= self.GUN_LATE:
            ok[self._run_i] = True       # its bullets are all out: the run-in window (GUN_LATE)
            self.gun_late += 1
        return ok

    def gun_runin(self, env: Env, ok, pick: int) -> int:
        """The gun run-in (GUN_RUNIN): `run` while his machine gun is GUN_LATE or more frames in as the bot sees
        it (its bullets are all out) and the bot is free on the ground GUN_RUNIN_GAP or more away; else `pick`."""
        i = self._run_i
        if not self.GUN_RUNIN or i is None or (ok is not None and not ok[i]):
            return pick
        into = getattr(env, "gun_into", None)
        t = into() if into is not None else None
        if t is None or t < self.GUN_LATE:
            return pick
        me, opp = env.seen()
        # Fighter.free (crouch and held block count: 61 of 83 late-gun decisions of the first run-in runs found the
        # bot holding crouch block, which Env.free() leaves out)
        if abs(me.y - opp.y) < self.GUN_RUNIN_GAP or abs(me.z) >= 1 or not me.free:
            return pick
        self.gun_runin_applied += 1
        if pick != i:
            self.gun_runins += 1
        self.last_prob = 1.0
        return i

    @classmethod
    def tele_table(cls) -> set:
        """(his character, move func) pairs the far teleport loses to (TELE_TABLE_FILE, read once)."""
        if cls._tele_table is None:
            import json
            from pathlib import Path
            p = Path(__file__).resolve().parents[1] / cls.TELE_TABLE_FILE
            with open(p) as f:
                cls._tele_table = {(m["opp"], m["func"]) for m in json.load(f)["moves"]}
        return cls._tele_table

    def tele_table_mask(self, env: Env) -> np.ndarray | None:
        """Moves the teleport table allows now (TELE_TABLE): no ex_teleport, teleport or R_tele while he is in a
        move of the table TELE_TABLE_GAP or more away; None = it does not apply."""
        if not self.TELE_TABLE or not self._tele_i:
            return None
        me, opp = env.seen()
        off = getattr(env, "far_tele_off", None)
        if abs(me.y - opp.y) >= self.TELE_TABLE_GAP and off is not None and off():
            self.tele_table_applied += 1         # 12-18 Env.FAR_TELE_STOP: he has blocked them; none from range
            self.far_tele_masks += 1
            ok = np.ones(len(self.macros), dtype=bool)
            ok[self._tele_i] = False
            return ok
        if (int(opp.action) >> 8) & 0xFF not in (0x52, 0x53) or abs(me.y - opp.y) < self.TELE_TABLE_GAP:
            return None
        h = int(getattr(opp, "move_hash", 0) or 0)
        e = movedata.by_hash(opp.name, h) if h else None
        if not e or (opp.name, e.get("func")) not in self.tele_table():
            return None
        self.tele_table_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._tele_i] = False
        return ok

    def return_hold_mask(self, env: Env) -> np.ndarray | None:
        """Moves the return hold allows now (RETURN_HOLD): only RETURN_HOLD_PICKS while a throw of
        his that comes back (Env.return_due) or a hazard that lingers (Env.linger_due, 12-14: Bo' Rai
        Cho's EX gas cloud) is still out; None = it does not apply."""
        if not self.RETURN_HOLD or not self._rh_allow.any():
            return None
        due, lg = getattr(env, "return_due", None), getattr(env, "linger_due", None)
        if not ((due is not None and due()) or (lg is not None and lg())):
            return None
        self.return_hold_applied += 1
        return self._rh_allow

    def set_high_first(self, names) -> None:
        """The macros whose first hit is a high (actions.high_first over every macro): CROUCH_HIGHS holds them."""
        self._ch_i = sorted({self.index[n] for n in names if n in self.index})
        self._nl_i = sorted({self.index[n] for n in names if n in self.index and n not in self._NL_SKIP})

    def clone_tele_mask(self, env: Env) -> np.ndarray | None:
        """Everything but the moves that open with a teleport while his ice clone stands where it would
        come out (Env.CLONE_RULE, Env.clone_trap); None = it does not apply. A route with a teleport
        further in still starts: Env._play stops it before the teleport."""
        if not getattr(env, "CLONE_RULE", False) or not env.clone_trap():
            return None
        if self._co_i is None:
            self._co_i = [i for i, m in enumerate(self.macros) if 0 in env._tele_starts(m.steps)]
        if not self._co_i:
            return None
        self.clone_tele_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._co_i] = False
        return ok

    def crouch_high_mask(self, env: Env) -> np.ndarray | None:
        """Everything but the high-first moves while he crouches as seen (CROUCH_HIGHS); None = it does not apply."""
        if not self.CROUCH_HIGHS or not self._ch_i:
            return None
        opp = env.seen()[1]
        if not (opp.crouching or (int(opp.action) >> 8) & 0xFF == 0x53):
            return None
        self.crouch_highs_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._ch_i] = False
        return ok

    def lie_hold_mask(self, env: Env) -> np.ndarray | None:
        """Everything but the 1,2,3 family while he lies flat (LIE_HOLD); None = it does not apply."""
        if not self.LIE_HOLD or not self._lh_i:
            return None
        if int(env.seen()[1].action) != self.LYING:
            return None
        self.lie_hold_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._lh_i] = False
        return ok

    def parry_hold_mask(self, env: Env) -> np.ndarray | None:
        """Only the moves that do not attack while his parry stance can still catch (PARRY_HOLD); None = it does not
        apply."""
        if not self.PARRY_HOLD or not self._ph_keep:
            return None
        me, opp = env.seen()
        h = int(getattr(opp, "move_hash", 0) or 0)
        if not h:
            return None
        name = str(getattr(opp, "name", "") or "")
        e = movedata.by_hash(name, h) or {}
        base = name[:-1] + "a" if name.startswith("char_") else name
        end = self.PARRY_ACTIVE.get((base, e.get("func", "")))
        if end is None:
            return None
        om = getattr(env, "_opp_move", (0, 0))
        age = (env._mono - om[1]) if om[0] == h else 0
        if age >= end:
            return None
        self.parry_hold_applied += 1
        ok = np.zeros(len(self.macros), dtype=bool)
        ok[self._ph_keep] = True
        return ok

    def ex_kill_swap(self, env: Env, ok, pick: int) -> int:
        """The plain twin of an EX special pick when the plain hit kills (EX_KILL_SWAP), else the pick."""
        if not self.EX_KILL_SWAP or pick not in self._exk:
            return pick
        twin = self._exk[pick]
        if ok is not None and not ok[twin]:
            return pick
        _, opp = env.seen()
        life = float(opp.life) * 100.0
        if not 0.0 < life <= self.EX_KILL_FRAC * self.PLAIN_HIT[self.macros[twin].name]:
            return pick
        self.ex_kill_swaps += 1
        return twin

    def neutral_b1_mask(self, env: Env) -> np.ndarray | None:
        """Everything but the b+1 starters while he stands, crouches or walks free within NEUTRAL_B1_GAP (NEUTRAL_B1);
        None = it does not apply."""
        if not self.NEUTRAL_B1 or not self._nb_i:
            return None
        me, opp = env.seen()
        if abs(me.y - opp.y) > self.NEUTRAL_B1_GAP:
            return None
        if (int(opp.action) & 0xFFFF) not in self._NEUTRAL_ACTS or int(getattr(opp, "flags", 0) or 0) & 8:
            return None
        self.neutral_b1_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._nb_i] = False
        return ok

    def close_spear_mask(self, env: Env) -> np.ndarray | None:
        """Everything but the raw spears while he is within CLOSE_SPEAR_GAP (CLOSE_SPEAR); None = it does not apply."""
        if not self.CLOSE_SPEAR or not self._cs_i:
            return None
        me, opp = env.seen()
        if abs(me.y - opp.y) >= self.CLOSE_SPEAR_GAP:
            return None
        self.close_spear_applied += 1
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._cs_i] = False
        return ok

    def post_stun_mask(self, env: Env) -> np.ndarray | None:
        """Only the block moves, for the first pick after a standing hit reaction
        with him free and close (POST_STUN_GUARD); None = it does not apply."""
        if not self.POST_STUN_GUARD or not self._ps_i:
            return None
        if not env.out_of_stun(self.POST_STUN_WITHIN):
            return None
        me, opp = env.seen()
        if ((int(opp.action) >> 8) & 0xFF not in self._POST_STUN_FREE
                or abs(me.y - opp.y) > self.POST_STUN_GAP):
            return None
        self.post_stun_applied += 1
        ok = np.zeros(len(self.macros), dtype=bool)
        ok[self._ps_i] = True
        return ok

    def fireball_mask(self, me, opp) -> np.ndarray | None:
        """Moves the fireball rules allow now (None = nothing ruled out)."""
        if not self.FIREBALL_RULES or not (self._fbc_i or self._fb_i):
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        if me.stamina < self.FBC_STAMINA:
            ok[self._fbc_i] = False
        if (abs(me.y - opp.y) < self.FIREBALL_CLOSE
                and (int(opp.action) >> 8) & 0xFF not in self._CHAIN_KINDS):
            ok[self._fb_i] = False
        return None if ok.all() else ok

    def hellfire_mask(self, opp, me=None) -> np.ndarray | None:
        """Moves the Hell Fire rule allows now (None = nothing ruled out)."""
        self._hf_ground_ok = None
        if not self.HELLFIRE_RULE or not self._hf_i:
            return None
        act = int(opp.action)
        kind = (act >> 8) & 0xFF
        ground = self.HF_GROUND_RULE
        grounded = abs(float(getattr(opp, "z", 0.0) or 0.0)) < 1
        if kind == 0x46:
            if not ground or not self._hfp_i or (grounded and act not in self._HF_DOWN):
                return None
            # lying, held or in the air: EX only (HF_GROUND_RULE)
            ok = np.ones(len(self.macros), dtype=bool)
            ok[self._hfp_i] = False
            self._hf_ground_ok = ok
            return ok.copy()
        if (self.HELLFIRE_ON_THROWS and me is not None
                and abs(me.y - opp.y) >= self.HF_THROW_GAP
                and kind in (0x52, 0x53)
                and projectiles.is_projectile(getattr(opp, "name", "") or "",
                                              int(getattr(opp, "move_hash", 0) or 0))):
            if not ground or grounded:
                self.hellfire_throw_ok += 1
                return None
            ok = np.ones(len(self.macros), dtype=bool)    # thrown from the air (HF_GROUND_RULE)
            ok[self._hf_i] = False
            self._hf_ground_ok = ok
            return ok.copy()
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._hf_i] = False
        return ok

    def teleport_mask(self, opp) -> np.ndarray | None:
        """Moves the teleport rule allows now (None = nothing ruled out): no
        ex_teleport, teleport or R_tele while he could block a hit (TELE_RULE)."""
        if not self.TELE_RULE or not self._tele_i:
            return None
        if getattr(opp, "can_block", None) is not True:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        ok[self._tele_i] = False
        return ok

    @classmethod
    def spear_out(cls, me, opp) -> bool:
        """The bot's own spear is out (its move is the spear) and he is not
        blocking it: after_spear's `!20` can still see it land."""
        if (int(opp.action) >> 8) & 0xFF in (0x4A, 0x4B):
            return False
        h, name = int(getattr(me, "move_hash", 0) or 0), getattr(me, "name", "") or ""
        e = movedata.by_hash(name, h) if h and name else None
        return bool(e) and e.get("func") in cls._SPEAR_FUNCS

    def dead_pick_mask(self, env, opp) -> np.ndarray | None:
        """Moves that would do something now (None = nothing ruled out):
        oki_hf only while he is in a hit reaction, after_spear only while he
        is in hitstun or the bot's spear is out and not blocked (spear_out).
        Picked otherwise, their first step stops them at once, or (after_spear
        out of a block) lets go of block (DEAD_PICK_MASK)."""
        if not self.DEAD_PICK_MASK:
            return None
        dead = []
        if self._oki_i >= 0 and (int(opp.action) >> 8) & 0xFF != 0x46:
            dead.append(self._oki_i)
        free, hit = getattr(env, "free", None), getattr(env, "opponent_in_hitstun", None)
        if self._aspear_i >= 0 and free is not None and hit is not None and not hit():
            me = (env.fighters() if hasattr(env, "fighters") else env.seen())[0]
            if not self.spear_out(me, opp):
                dead.append(self._aspear_i)
        # 12-06 d2 audit (it pressed d2 a lot and whiffed it): the
        # uppercut on him lying knocked down (0x460D) passes over him and leaves
        # Scorpion 35 frames of recovery as he gets up; the one clean losing case
        if self._d2_i >= 0 and int(opp.action) == 0x460D:
            dead.append(self._d2_i)
        if not dead:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        ok[dead] = False
        return ok

    def set_zoner_range(self, limits: dict) -> None:
        """This fight's range limits (move name -> the farthest gap from which
        it may start; mkx/zoner_range.py). Names not in the move list are skipped."""
        self.zoner_range = [(self.index[n], float(g)) for n, g in (limits or {}).items()
                            if n in self.index]

    def zoner_range_mask(self, me, opp) -> np.ndarray | None:
        """Moves the zoner range limits allow from this gap (None = nothing
        ruled out): a listed move only from closer than its limit (12-06: vs
        Kitana, long strings started from farther were hit first by her fan)."""
        if not self.zoner_range:
            return None
        gap = abs(me.y - opp.y)
        out = [i for i, g in self.zoner_range if gap >= g]
        if not out:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        ok[out] = False
        return ok

    def adapt_mask(self) -> np.ndarray | None:
        """Moves the in-fight adaptation allows (None = nothing left out): not one
        that got the bot hit first in 2 of its last 3 scored uses this fight, and
        only up close with both able to act, where that was checked (mkx/adapt.py)."""
        if self.adapt is None:
            return None
        out = [self.index[n] for n in self.adapt.stopped_now() if n in self.index]
        if not out:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        ok[out] = False
        return ok

    def _oki_note(self, entry: tuple) -> None:
        self.oki_seen += 1
        self.oki_log.append(entry)
        del self.oki_log[:-300]

    def oki_timing_mask(self, env, me, opp) -> np.ndarray | None:
        """12-08 knockdown timing (mkx/oki_gate.py; the rule: attack a
        downed opponent only with active frames that land as he gets up, else
        wait or block): the attacks that would be over before his earliest
        rise. None when off, when env has no tracker (the learner's ReplayEnv)
        or when nothing is held back."""
        gate, tr = self.oki_gate, getattr(env, "oki", None)
        if gate is None or tr is None or not tr.down:
            return None
        key = (tr.knockdowns, tr.cause)
        if key != self._oki_key:
            name = getattr(me, "name", "") or ""
            e = movedata.by_hash(name, tr.cause) if tr.cause and name else None
            self._oki_cause = (e or {}).get("func") or ("-" if not tr.cause else "?")
            self._oki_key = key
        kd = (tr.knockdowns, tr.start)
        if kd != self._oki_kd:
            # one draw per knockdown: the predicted timing (predict_share),
            # else the rise-timed rule (rise_share of the rest), else the gate
            # (oki_share of the rest), else neither; the two timings need the
            # attack picked (Env._predict_hold / _rise_hold time it), so the
            # gate is off with them. predict_share 0 draws nothing for it (the
            # other arms' coins as before)
            self._oki_kd = kd
            predict = self.predict_share > 0 and (
                self.predict_share >= 1.0 or bool(self._oki_rng.random() < self.predict_share))
            rise = not predict and self.rise_share > 0 and (
                self.rise_share >= 1.0 or bool(self._oki_rng.random() < self.rise_share))
            self._oki_on = not predict and not rise and self.oki_share > 0 and (
                self.oki_share >= 1.0 or bool(self._oki_rng.random() < self.oki_share))
            self._oki_arm = "predict" if predict else "rise" if rise else "gate" if self._oki_on else "none"
            if hasattr(env, "rise_arm"):
                env.rise_arm = kd if rise else None
            if hasattr(env, "predict_arm"):
                env.predict_arm = kd if predict else None
                env.predict_cause = self._oki_cause
            self._oki_note(("kd", int(tr.start or 0), self._oki_on, self._oki_arm))
        if not self._oki_on:
            return None
        held = gate.held_back(int(opp.action), int(me.action), tr.lain, self._oki_cause)
        if not held:
            return None
        ok = np.ones(len(self.macros), dtype=bool)
        ok[held] = False
        return ok

    def allowed(self, env: Env) -> np.ndarray | None:
        me, opp = env.seen()
        ok = None if self.reach is None else self.reach + self.REACH_SLACK >= abs(me.y - opp.y)
        if self.xray >= 0 and not self.xray_ok(me, opp):
            ok = np.ones(len(self.macros), dtype=bool) if ok is None else ok.copy()
            ok[self.xray] = False
        self._gate_ok = self.stuff_mask(env)
        if self._gate_ok is not None:
            ok = self._gate_ok.copy() if ok is None else ok & self._gate_ok
        self._fire_ok = self.fireball_mask(me, opp)
        if self._fire_ok is not None:
            ok = self._fire_ok.copy() if ok is None else ok & self._fire_ok
        self._hf_ok = self.hellfire_mask(opp, me)
        if self._hf_ok is not None:
            ok = self._hf_ok.copy() if ok is None else ok & self._hf_ok
        self._tele_ok = self.teleport_mask(opp)
        if self._tele_ok is not None:
            ok = self._tele_ok.copy() if ok is None else ok & self._tele_ok
        self._meter_ok = self.meter_mask(me)
        if self._meter_ok is not None:
            ok = self._meter_ok.copy() if ok is None else ok & self._meter_ok
        self._stamina_ok = self.stamina_mask(me)
        if self._stamina_ok is not None:
            ok = self._stamina_ok.copy() if ok is None else ok & self._stamina_ok
        self._pursuit_ok = self.pursuit_mask(env)
        if self._pursuit_ok is not None:
            ok = self._pursuit_ok.copy() if ok is None else ok & self._pursuit_ok
        self._aura_ok = self.aura_mask(env)
        if self._aura_ok is not None:
            ok = self._aura_ok.copy() if ok is None else ok & self._aura_ok
        self._dead_ok = self.dead_pick_mask(env, opp)
        if self._dead_ok is not None:
            ok = self._dead_ok.copy() if ok is None else ok & self._dead_ok
        self._oki_ok = self.oki_timing_mask(env, me, opp)
        if self._oki_ok is not None:
            both = self._oki_ok if ok is None else ok & self._oki_ok
            if both.any():            # never everything
                ok = both.copy()
            else:
                self._oki_ok = None
        self._pre_zr = ok
        self._zr_ok = self.zoner_range_mask(me, opp)
        if self._zr_ok is not None:
            ok = self._zr_ok.copy() if ok is None else ok & self._zr_ok
        self._pre_ad = ok
        self._ad_ok = self.adapt_mask()
        if self._ad_ok is not None:
            both = self._ad_ok if ok is None else ok & self._ad_ok
            if both.any():            # never everything (the adaptation only narrows)
                ok = both.copy()
            else:
                self._ad_ok = None
        # last, so that its own check sees every other mask (12-08 poke rule)
        self._poke_ok = self.poke_mask(env, me, opp)
        if self._poke_ok is not None:
            both = self._poke_ok if ok is None else ok & self._poke_ok
            if both.any():            # never everything (it only narrows)
                ok = both.copy()
            else:
                self._poke_ok = None
        self._ctr_ok = self.counters_mask(env, me, opp)     # 12-08 counters, the same way
        if self._ctr_ok is not None:
            both = self._ctr_ok if ok is None else ok & self._ctr_ok
            if both.any():
                ok = both.copy()
            else:
                self._ctr_ok = None
        self._jg_ok = self.jump_gate_mask(env)              # 12-09 jump gate, the same way
        if self._jg_ok is not None:
            both = self._jg_ok if ok is None else ok & self._jg_ok
            if both.any():
                ok = both.copy()
            else:
                self._jg_ok = None
        self._fj_ok = self.far_jumpin_mask(env)             # 12-12 far jump-in gate, the same way
        if self._fj_ok is not None:
            both = self._fj_ok if ok is None else ok & self._fj_ok
            if both.any():
                ok = both.copy()
            else:
                self._fj_ok = None
        self._ap_ok = self.approach_mask(env)               # 12-17 approach rule (a partner's), the same way
        if self._ap_ok is not None:
            both = self._ap_ok if ok is None else ok & self._ap_ok
            if both.any():
                ok = both.copy()
            else:
                self._ap_ok = None
        self._tc_ok = self.tele_close_mask(env)             # 12-13 close teleport rule, the same way
        if self._tc_ok is not None:
            both = self._tc_ok if ok is None else ok & self._tc_ok
            if both.any():
                ok = both.copy()
            else:
                self._tc_ok = None
        self._gg_ok = self.gun_guard_mask(env)              # 12-17 gun guard, the same way
        if self._gg_ok is not None:
            both = self._gg_ok if ok is None else ok & self._gg_ok
            if both.any():
                ok = both.copy()
            else:
                self._gg_ok = None
        self._tt_ok = self.tele_table_mask(env)             # 12-17 teleport table, the same way
        if self._tt_ok is not None:
            both = self._tt_ok if ok is None else ok & self._tt_ok
            if both.any():
                ok = both.copy()
            else:
                self._tt_ok = None
        self._tdb_ok = self.td_block_mask(env)              # 12-14 takedown into his block, the same way
        if self._tdb_ok is not None:
            both = self._tdb_ok if ok is None else ok & self._tdb_ok
            if both.any():
                ok = both.copy()
            else:
                self._tdb_ok = None
        self._jbw_ok = self.jumpb_wall_mask(env)            # 12-15 no back jump into its own corner, the same way
        if self._jbw_ok is not None:
            both = self._jbw_ok if ok is None else ok & self._jbw_ok
            if both.any():
                ok = both.copy()
            else:
                self._jbw_ok = None
        self._nl_ok = self.neutral_low_mask(env)            # 12-14 no high-first move in the neutral zone
        if self._nl_ok is not None:
            both = self._nl_ok if ok is None else ok & self._nl_ok
            if both.any():
                ok = both.copy()
            else:
                self._nl_ok = None
        self._rh_ok = self.return_hold_mask(env)            # 12-13 return hold, the same way
        if self._rh_ok is not None:
            both = self._rh_ok if ok is None else ok & self._rh_ok
            if both.any():
                ok = both.copy()
            else:
                self._rh_ok = None
        self._ji_ok = self.jumpin_mask(env)                 # 12-09 jump-in rule, the same way
        if self._ji_ok is not None:
            both = self._ji_ok if ok is None else ok & self._ji_ok
            if both.any():
                ok = both.copy()
            else:
                self._ji_ok = None
        self._lh_ok = self.lie_hold_mask(env)               # 12-10 no 1,2,3 family on a lying opponent
        if self._lh_ok is not None:
            both = self._lh_ok if ok is None else ok & self._lh_ok
            if both.any():
                ok = both.copy()
            else:
                self._lh_ok = None
        self._ph_ok = self.parry_hold_mask(env)             # 12-11 no attack into his parry stance
        if self._ph_ok is not None:
            both = self._ph_ok if ok is None else ok & self._ph_ok
            if both.any():
                ok = both.copy()
            else:
                self._ph_ok = None
        self._nb_ok = self.neutral_b1_mask(env)             # 12-11 no b+1 starter into him free and close
        if self._nb_ok is not None:
            both = self._nb_ok if ok is None else ok & self._nb_ok
            if both.any():
                ok = both.copy()
            else:
                self._nb_ok = None
        self._cs_ok = self.close_spear_mask(env)            # 12-11 no raw spear from close
        if self._cs_ok is not None:
            both = self._cs_ok if ok is None else ok & self._cs_ok
            if both.any():
                ok = both.copy()
            else:
                self._cs_ok = None
        self._ch_ok = self.crouch_high_mask(env)            # 12-10 no highs into a croucher
        if self._ch_ok is not None:
            both = self._ch_ok if ok is None else ok & self._ch_ok
            if both.any():
                ok = both.copy()
            else:
                self._ch_ok = None
        self._co_ok = self.clone_tele_mask(env)             # 12-10 no teleport into his ice clone
        if self._co_ok is not None:
            both = self._co_ok if ok is None else ok & self._co_ok
            if both.any():
                ok = both.copy()
            else:
                self._co_ok = None
        self._spd_ok = self.speedster_mask(env)             # 12-14 slowed by his Speedster: guards, d2, EX teleport, X-ray
        if self._spd_ok is not None:
            both = self._spd_ok if ok is None else ok & self._spd_ok
            if both.any():
                ok = both.copy()
            else:
                self._spd_ok = None
        self._ns_ok = self.neutral_start_mask(env)          # 12-18 start from mid range / walk in, the same way
        if self._ns_ok is not None:
            both = self._ns_ok if ok is None else ok & self._ns_ok
            if both.any():
                ok = both.copy()
            else:
                self._ns_ok = None
        wk = self.wake_mask(env)                            # 12-11 getting up under his jump: d+2 or a block
        if wk is not None:
            ok = wk.copy()
        self._ps_ok = self.post_stun_mask(env)              # 12-09, last: only blocks right out of a hit
        if self._ps_ok is not None:
            both = self._ps_ok if ok is None else ok & self._ps_ok
            if both.any():
                ok = both.copy()
            else:
                self._ps_ok = None
        self._d2b_now = False
        if self.D2_BAN and self._d2_i >= 0 and (ok is None or ok[self._d2_i]):
            air = self.D2_BAN_AIR_OK and self._his_air(env)
            if air and (not self.D2_AIR_FWD or self._his_jump_in(env)):
                self.d2_air_allowed += 1                    # 12-13: d2 is fine as an anti-air
            else:
                self.d2_air_fwd_masked += bool(air)         # 12-18 his straight / back jump (D2_AIR_FWD)
                ok = np.ones(len(self.macros), dtype=bool) if ok is None else ok.copy()
                ok[self._d2_i] = False                      # 12-12: no d2 outside combo routes
                self.d2_ban_applied += 1
                self._d2b_now = True
                if not ok.any():
                    ok[self.index.get("guard", self.index.get("block", 0))] = True
        if self.GUARD_TEST:
            ok = np.zeros(len(self.macros), dtype=bool)
            ok[self.index.get("guard", self.index.get("block", 0))] = True
        return ok

    @staticmethod
    def _his_jump_in(env: Env) -> bool:
        """He is in his own forward jump, at the bot (Env._jump, set at its take-off as the bot sees him)."""
        return getattr(env, "_jump", None) is not None

    @staticmethod
    def _his_air(env: Env) -> bool:
        """He is off the ground as the bot sees him (abs z > 1, the jump gate's test)."""
        try:
            _me, opp = env.seen()
            return abs(float(opp.z)) > 1
        except Exception:
            return False

    def act(self, env: Env) -> int:
        """The pick (_act), with 2,1 played as 2,1~fbc under FBC_PUSH when allowed (and the gun run-in)."""
        pick = self._act(env)
        pick = self.gun_runin(env, self._last_ok, pick)
        if (self.FBC_PUSH and pick == self._push_from >= 0 and self._push_to >= 0
                and (self._last_ok is None or self._last_ok[self._push_to])):
            self.fbc_pushed += 1
            return self._push_to
        return pick

    def _act(self, env: Env) -> int:
        """Random with probability epsilon (always, until a policy is loaded),
        among the moves that can reach from here."""
        ok = self.allowed(env)
        self._last_ok = ok
        self._last_q = None               # the network's values for this pick (mkx/overlay.py shows them)
        self.last_prob = float("nan")
        # brain v2 (12-12): its memory moves on at every decision the bot makes, random ones
        # too, as the learner unrolls every recorded decision
        q_mem = self.policy.advance(env.obs()) if getattr(self.policy, "recurrent", False) else None
        if self.policy is None or (self.epsilon and self.rng.random() < self.epsilon):
            if ok is None:
                return int(self.rng.integers(len(self.macros)))
            return int(self.rng.choice(np.flatnonzero(ok)))
        q = q_mem if q_mem is not None else self.policy.q(env.obs())
        self._last_q = q
        # 12-16: the corner flip on every pick of the net's (it was on the masked-top path only: 9 tries in 83 corner
        # knockdowns of the full bot on Hamilton, 08:23-09:10 UTC)
        if ok is None:
            return self.corner_flip(env, ok, self._final(env, q, ok, self._soft(q, ok, int(np.argmax(q)))))
        best = int(np.argmax(q))
        if ok[best]:
            return self.corner_flip(env, ok, self._final(env, q, ok, self._soft(q, ok, best)))
        self.masked_top += 1
        if best == self.xray:
            self.masked_xray += 1
        if self._gate_ok is not None and not self._gate_ok[best]:
            self.masked_stuff += 1
        if self._ps_ok is not None and not self._ps_ok[best]:
            self.masked_post_stun += 1
        if self._ji_ok is not None and not self._ji_ok[best]:
            self.masked_jumpin += 1
        if self._jg_ok is not None and not self._jg_ok[best]:
            self.masked_jump_gate += 1
        if self._fj_ok is not None and not self._fj_ok[best]:
            self.masked_far_jumpin += 1
        if self._ap_ok is not None and not self._ap_ok[best]:
            self.masked_approach += 1
        if self._tc_ok is not None and not self._tc_ok[best]:
            self.masked_tele_close += 1
        if self._gg_ok is not None and not self._gg_ok[best]:
            self.masked_gun_guard += 1
        if self._tt_ok is not None and not self._tt_ok[best]:
            self.masked_tele_table += 1
        if self._tdb_ok is not None and not self._tdb_ok[best]:
            self.masked_td_block += 1
        if self._jbw_ok is not None and not self._jbw_ok[best]:
            self.masked_jumpb_wall += 1
        if self._spd_ok is not None and not self._spd_ok[best]:
            self.masked_speedster += 1
        if self._nl_ok is not None and not self._nl_ok[best]:
            self.masked_neutral_low += 1
        if self._rh_ok is not None and not self._rh_ok[best]:
            self.masked_return_hold += 1
        if self.D2_BAN and best == self._d2_i and self._d2b_now:
            self.masked_d2 += 1
        if self._lh_ok is not None and not self._lh_ok[best]:
            self.masked_lie_hold += 1
        if self._cs_ok is not None and not self._cs_ok[best]:
            self.masked_close_spear += 1
        if self._nb_ok is not None and not self._nb_ok[best]:
            self.masked_neutral_b1 += 1
        if self._ns_ok is not None and not self._ns_ok[best]:
            self.masked_neutral_start += 1
        if self._ph_ok is not None and not self._ph_ok[best]:
            self.masked_parry_hold += 1
        if self._ch_ok is not None and not self._ch_ok[best]:
            self.masked_crouch_highs += 1
        if self._co_ok is not None and not self._co_ok[best]:
            self.masked_clone_tele += 1
        if self._poke_ok is not None and not self._poke_ok[best]:
            self.masked_poke += 1
        if self._ctr_ok is not None and not self._ctr_ok[best]:
            c = getattr(env, "counters", None)
            if c is not None and c.last:
                c.masked[c.last] += 1
        if self._fire_ok is not None and not self._fire_ok[best]:
            if best in self._fbc_i:
                self.masked_fbc += 1
            else:
                self.masked_fireball += 1
        if self._hf_ok is not None and not self._hf_ok[best]:
            self.masked_hellfire += 1
        if self._tele_ok is not None and not self._tele_ok[best]:
            self.masked_tele += 1
        if self._hf_ground_ok is not None and not self._hf_ground_ok[best]:
            self.masked_hf_ground += 1
        if self._meter_ok is not None and not self._meter_ok[best]:
            self.masked_meter += 1
        if self._stamina_ok is not None and not self._stamina_ok[best]:
            self.masked_stamina += 1
        if self._pursuit_ok is not None and not self._pursuit_ok[best]:
            self.masked_pursuit += 1
        if self._aura_ok is not None and not self._aura_ok[best]:
            self.masked_aura += 1
        if self._dead_ok is not None and not self._dead_ok[best]:
            self.masked_dead += 1
        if self._oki_ok is not None and not self._oki_ok[best]:
            self.masked_oki += 1
            tr = getattr(env, "oki", None)
            if tr is not None:
                self._oki_note(("held", int(tr.start or 0), int(tr.lain), self.macros[best].name))
        if self._zr_ok is not None:      # the pick the limits changed (the first choice is usually X-ray)
            pre = self._pre_zr
            if not self._zr_ok[int(np.argmax(q if pre is None else np.where(pre, q, -np.inf)))]:
                self.masked_zoner += 1
        if self._ad_ok is not None:      # the pick the adaptation changed
            pre = self._pre_ad
            if not self._ad_ok[int(np.argmax(q if pre is None else np.where(pre, q, -np.inf)))]:
                self.masked_adapt += 1
        greedy = int(np.argmax(np.where(ok, q, -np.inf)))
        return self.corner_flip(env, ok, self.try_run(env, ok, self._final(env, q, ok, self._soft(q, ok, greedy))))

    def soft_temperature(self) -> float:
        """The temperature of the probability picks: --soft-tau, else the net's own, else 0."""
        t = self.soft_tau if self.soft_tau is not None else getattr(self.policy, "tau", 0.0)
        return float(t or 0.0)

    def _soft(self, q: np.ndarray, ok, greedy: int) -> int:
        """Probability picks (brain v2, 12-12): one draw among the allowed moves with
        probabilities softmax(Q / tau), the policy the net was trained to value
        (mkx/r2d3.py). tau 0: `greedy`, the best allowed move, as before."""
        tau = self.soft_temperature()
        if tau <= 0:
            self.last_prob = 1.0
            return greedy
        z = np.asarray(q, dtype=np.float64) / tau
        if ok is not None and np.any(ok):
            z = np.where(ok, z, -np.inf)
        z = np.exp(z - z.max())
        p = z / z.sum()
        pick = int(self.soft_rng.choice(len(p), p=p))
        self.last_prob = float(p[pick])
        self.soft_picks += 1
        self.soft_changed += pick != greedy
        return pick

    # 12-11 (train.py --value-gate on): what each kind of pick was worth against people in states like this one
    # (mkx/pick_value.ValueGate, with the fight's memory, mkx/memory.FightMemory, which run_bot feeds every frame).
    # It has the last word over the network's pick and the near-tie mixup; an EX special can still become plain.
    value_gate = None
    memory = None

    def _final(self, env, q: np.ndarray, ok, pick: int) -> int:
        """The network's pick as it is played: the mixup, the value gate, then EX to plain when plain kills."""
        pick = self._mixup(env, q, ok, pick)
        if self.value_gate is not None:
            x = env.obs()
            if self.memory is not None and self.value_gate.model.size > len(x):
                x = np.concatenate([x, self.memory.vector()])
            if len(x) == self.value_gate.model.size:
                pick = self.value_gate.pick(x, q, ok, pick)
        return self.ex_kill_swap(env, ok, pick)

    def _mixup(self, env, q: np.ndarray, ok, pick: int) -> int:
        """--mixup-margin M (12-07): in a free moment (the bot free on the
        ground, the opponent not in hitstun, no combo on the bot) a random pick
        among the allowed moves whose Q is within M of the best allowed move's,
        so the bot is harder to read. `pick` is that best move; with M = 0 it is
        what comes back, as before. The mask counters above count the best
        move, never this pick. Measured on h6m 12-07 (free moments, allowed
        moves): M 0.05 changes 22% of the picks in training runs and 44% on the
        states of his online games, giving up 0.007 / 0.014 of Q a pick (the
        mean best Q is about 0.9-1.0); the near moves are mostly walk forward,
        crouch and the blocks."""
        m = self.mixup_margin
        if not m or self.soft_temperature() > 0:      # probability picks mix already
            return pick
        free = getattr(env, "free", None)
        hit = getattr(env, "opponent_in_hitstun", None)
        if (free is not None and not free()) or (hit is not None and hit()) or getattr(env, "combo_taken", 0):
            return pick
        self.mixup_free += 1
        near = q >= q[pick] - m
        if ok is not None:
            near &= np.asarray(ok, dtype=bool)
        cand = np.flatnonzero(near)
        if len(cand) < 2:
            return pick
        self.mixup_near += 1
        c = int(cand[self.mix_rng.integers(len(cand))])
        self.mixup_changed += c != pick
        return c

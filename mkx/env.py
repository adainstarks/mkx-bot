"""The bot's loop against the live game: wait for a frame, look, press.

The game ticks 60 times a second and cannot be stepped, so this is a real-time
environment: `Env.run(macro)` plays one macro (a few frames of held inputs,
see actions.py) in step with the game's own frame counter and returns what
happened. If the caller is slow, frames go by without us and are counted in
`Env.missed`.
"""
from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass

import numpy as np

from collections import Counter, deque

from . import intent as intent_mod
from . import air_read, attack_props, jumps, movedata, projectiles
if sys.platform == "win32":
    from . import screen
else:      # Linux: the learner's target masks on Hamilton (mkx/target_mask.py, 12-05); no game window
    screen = None
from .actions import Macro, second_pad_frames


def _wine_short_sleep():
    """The frame waits' 0.4 ms sleep. Under Wine (the copies on Hamilton, docs/HEADLESS_HAMILTON.md)
    time.sleep costs four Wine-server requests (CPython makes, sets, waits on and closes a timer for
    every sleep): thousands a second per copy, a quarter of a core of wineserver each (12-15). There
    ntdll's NtDelayExecution, not alertable, is a plain select(). Elsewhere time.sleep stays (Windows'
    NtDelayExecution waits whole timer ticks). MKX_WINE_SLEEP=0 turns it off."""
    if sys.platform != "win32" or os.environ.get("MKX_WINE_SLEEP", "1") == "0":
        return time.sleep
    try:
        import ctypes
        nt = ctypes.WinDLL("ntdll")
        nt.wine_get_version                     # only Wine's ntdll has it
    except (OSError, AttributeError):
        return time.sleep
    delay = nt.NtDelayExecution
    delay.argtypes = [ctypes.c_ubyte, ctypes.POINTER(ctypes.c_longlong)]
    delay.restype = ctypes.c_long

    def sleep(seconds: float) -> None:
        delay(0, ctypes.byref(ctypes.c_longlong(-max(1, int(seconds * 1e7)))))   # relative, 100 ns units
    return sleep


_short_sleep = _wine_short_sleep()
from .features import Featurizer
from .hide import Hider
from .pad import Btn, Dir, Pad
from .sensory import RESULT_BLOCKED, RESULT_HIT, SensoryReader
from .state import LANDING_LAG, Fighter, GameState, StateReader, block_name, move_id_input


class NoFight(RuntimeError):
    """No fight is loaded (menus, loading screen, game closed)."""


class _Interrupted(Exception):
    """The bot got hit, blocked or grabbed while a macro's steps were playing."""


class _Aborted(Exception):
    """A hit-confirm in the macro failed; the rest is dropped."""


class _PickDone(Exception):
    """The stun pick's macro was played (or called off) from the blockstun (Env._stun_pick_go): nothing more of it."""


class _LateGuard(Exception):
    """Late press guard (12-11, Env.late_guard): his attack showed between the pick and
    its first attack press and lands first; the pick is dropped for the press guard's
    counter-hit or block."""


@dataclass
class Outcome:
    """What one macro did."""
    reward: float
    dealt: float          # opponent life removed (fraction of a bar)
    taken: float          # own life removed
    frames: int
    state: GameState      # state after the last frame
    ko: int               # +1 opponent reached 0 life, -1 we did, 0 neither
    aborted: bool = False  # a hit-confirm failed and the rest was dropped


class _HiddenSensory:
    """SensoryReader for --hide-frames (12-08): what the game AI's records say about
    the opponent is unknown (None) while one of his starts is held back; the bot's
    own records are untouched. Every caller already treats None as unknown."""

    def __init__(self, inner: SensoryReader, env: "Env"):
        self._inner, self._env = inner, env

    def recovery(self, idx: int, *a, **kw):
        if idx != self._env.me and self._env.opp_hidden():
            return None
        return self._inner.recovery(idx, *a, **kw)

    def land_in(self, idx: int, *a, **kw):
        if idx != self._env.me and self._env.opp_hidden():
            return None
        return self._inner.land_in(idx, *a, **kw)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class Env:
    def __init__(self, reader: StateReader, pad: Pad, me: int = 0,
                 n_actions: int = 0, reaction_delay: int = 0,
                 stall_seconds: float = 0.25, stall_timeout: float = 0.0,
                 auto_unpause: bool = False, extra_features: bool = False,
                 opp_trait: str | None = None, tick_clock: bool = False,
                 net_delay: int = 0, link_lead: int | None = None,
                 projectile_guard: bool = True, lockstep: bool = False, read_delay: bool = True,
                 hide_frames: int = 0, follow=None, release_gap: int | None = None,
                 habit_features: bool = False):
        self.reader = reader
        # 12-12 partner (docs/PARTNERS.md, mkx/tick.py TickFollower): this Env plays player 2 of a copy the bot's Env
        # is on, frame by frame as the bot's Env publishes them. Its input lands on the frame it is set for, as in
        # lockstep (the copy waits for the bot's ack, which comes after this Env is done), but it never acks itself.
        self._follow = follow
        self.pad = pad
        self.me = me
        self.n_actions = n_actions
        self.reaction_delay = reaction_delay
        self.stall_seconds = stall_seconds     # let go of the buttons after this
        self.stall_timeout = stall_timeout     # give up waiting after this (0 = never)
        self.auto_unpause = auto_unpause       # press Start if the fight stays frozen
        self.unpauses = 0
        self.feat = Featurizer(me, n_actions, reaction_delay, extra=extra_features,
                               opp_trait=opp_trait, habits=habit_features)   # habits: 12-16 BOLT_ONS part 4
        self.missed = 0
        self.frames = 0
        self.stalls = 0
        self.breakers = 0
        # proof the pad reaches the fighter (tools/train_copies.py watchdog):
        # frames with block held, and frames the bot's fighter is blocking.
        # Bound: ~10% of held frames show a block (12-03 runs), 0% when not held
        self.block_frames = 0
        self.blocking_frames = 0
        self.escapes = 0           # unblockable escapes played
        self.escapes_meter = 0     # ... of them the meter escape (ub_escape_meter, 12-06)
        self.escapes_dash = 0      # ... of them the dash escape (ub_escape_dash, 12-06 17:40)
        self.ub_holds = 0          # picks replaced by a hold for a pending timed escape (12-06)
        self.ub_aborts = 0         # pick macros stopped at a step once one was pending (12-06)
        self.punishes = 0          # punishers played after a blocked unsafe move
        self.last_punish = ""
        self.recovery_punishes = 0  # ... of a move with no table row, by the game's recovery count
        self.block_move_seen = 0    # 12-11: blocked slides judged for a punish (BLOCK_MOVES)
        # predictive punish (12-07, predict_punish): played ahead of the free frame / called off
        # before the press / per blocked move what it found (_punish_ahead)
        self.ahead_punishes = 0
        self.ahead_aborts = 0
        self.ahead_log: list[tuple] = []
        self.crouch_skips = 0      # blocked moves where a high punisher was passed over (punish_crouch)
        self._duck_key = None
        self.ahead_seen = 0
        self._ahead_key = None
        self._ahead_gap: tuple | None = None    # (frame, gap) of the last stun-wait look
        self.exact_punishes = 0                 # 12-11 exact punish (_punish_exact): played, called off, and per
        self.exact_aborts = 0                   # blocked move what it decided
        self.exact_log: list[tuple] = []
        self.stun_pick_log: list[tuple] = []   # 12-12 stun pick: (row picked, his move hash, rows to free, window, what said so, what happened)
        self.exact_seen = 0
        self._exact_key = None
        self._exact_gap: tuple | None = None
        # (his move, frames left, gap (where she will be when the chosen hit comes out),
        #  choice or None, frames to his landing)
        self.rpunish_log: list = []
        self.rpunish_seen = 0        # entries ever added to rpunish_log (it keeps the last 300)
        self._blocked: tuple[int, int | None] | None = None   # (move hash, block adv or None) of the last block
        self._escaped = 0          # move hash of the opponent move already escaped
        self.whiff_punishes = 0    # whiff punishers played
        self.last_whiff = ""
        self.whiffs_seen = 0       # opponent moves that touched nobody, seen while free
        self.whiff_would: Counter = Counter()   # option chosen per whiff (dry run too)
        self._whiffed: tuple[int, int] | None = None   # (move, start tick) already handled
        self._whiff_gap: tuple[int, float] | None = None   # (frame, gap) when _whiff_exact last looked
        self.whiff_log: list = []  # (opponent move name, frames left, gap, choice or None)
        self.antiairs = 0          # anti-airs played
        self.aa_seen = 0           # jumps that reached the firing moment while the bot was free
        self.aa_would: Counter = Counter()      # what each such jump got (dry run too)
        self.aa_log: list = []     # (frames to landing, gap now, predicted gap at landing, z, action, choice)
        self._aa_done: int | None = None        # landing frame of the jump already handled
        # aa_box (12-05): his own forward jump as seen, (_mono he left the ground, his
        # spot then, the way he jumped), and what timing by his spot did
        self._jump: tuple[int, float, float] | None = None
        self._opp_air_prev: bool | None = None
        self._opp_act_prev: int | None = None   # 12-11 squat: his seen action a frame ago
        self._squat: int | None = None          # _mono his forward-jump squat was first seen (on the ground)
        self._squat_fired: int | None = None    # _mono an aura was fired from a squat
        self.aa_squat_fired = 0    # flame aura anti-airs fired from his jump squat (AA_AURA_SQUAT)
        self._air_cur: dict | None = None       # his forward jump being watched (air, 12-11)
        self._slide_check = None   # frame(): the takedown read's last word, asked as its button goes in (_slide_play)
        self._slide_pend: dict | None = None    # a takedown on its way (_slide_watch)
        self._slide_key = None     # the blocked move / own move the read last looked at (one look each)
        self._slide_wake: int | None = None     # the get-up it last looked at
        self._slide_last = -999    # _mono of the last neutral look
        self._slide_m = None
        self._td_cache: dict = {}
        self._exact_due_at = -1    # state frame on which the exact punish had an option still to come
        self.slide_n: Counter = Counter()
        self.wake_armor_n: Counter = Counter()   # 12-18 WAKE_ARMOR: looks, outcomes, why not
        self._slide_strict = False   # 12-18: WAKE_ARMOR's takedown is under way: no motion hold at all
        self.ns_log: list = []     # 12-18 NEUTRAL_START: (fight frame, band, rule on) once per quiet spell it looked at
        self.ns_seen = 0           # entries ever added to ns_log (it keeps the last 300)
        self._ns_rng = random.Random()
        self.slide_log: list = []  # (_mono, src, which, worth, chances, outcome, came out, dealt, taken, gap, his move)
        self.slide_seen = 0        # entries ever added to slide_log (it keeps the last 300)
        self._slide_rng = random.Random()        # 12-17: the get-up coin (slide_wake_share), its own stream
        self.wake_td_log: list = []  # 12-17: (fight frame of the get-up's first look, coin 1 / 0), the last 300
        self.wake_td_seen = 0      # entries ever added to wake_td_log
        self._getup: int | None = None          # _mono of the first frame of the bot's get-up (0x6202), None out of it
        self._off_ground: int | None = None     # _mono the seen opponent left the ground (any jump), None on it
        self.wake_early = 0        # get-ups the pick was made before the first free frame (wake_lead)
        self.air_log: list = []    # (_mono, take-off gap, answer, his kind, its frame, the aura went out)
        self.air_seen = 0          # entries ever added to air_log (it keeps the last 300)
        self.air_d2_rule = 0       # 12-14 his jumps answered with the d2 by the gap rule (air_d2_under)
        self.jump_blocks = 0       # frames a wait, crouch or back-walk blocked his jump coming down (jumpin_block)
        self.aa_box_fires = 0      # reflex anti-airs fired by his spot (before the old timing)
        self.aa_aura_fired = 0     # flame aura anti-airs fired (antiair_aura, 12-09)
        self.aa_holds = 0          # policy anti-air picks held until his spot came
        self.aa_hold_fired = 0     # ... and pressed then
        self.aa_hold_dropped = 0   # ... and dropped: his jump ended or was cut, or the bot was hit / blocked
        self._up_t0: int | None = None          # aa_early: _mono he left the ground in a jump of his own
        self._up_air_prev = False
        self._sensory: SensoryReader | None = None
        # 12-08 hidden frames (train.py --hide-frames, mkx/hide.py): his own starts show
        # hide_frames late, as online; the recorder gets the true state (_true_state)
        self.hide_frames = max(0, int(hide_frames))
        self._hider = Hider(me, self.hide_frames) if self.hide_frames else None
        self._true_state: GameState | None = None
        # 12-08 the poke rule's tracker of his pokes (train.py --poke-rule sets it; mkx/poke_rule.py)
        self.pokes = None
        self.counters = None       # 12-08 counters (train.py --counters; mkx/counters.py)
        self.interrupts = 0        # counter-hits out of his start-up played (12-03 evening)
        self.press_guards = 0      # attack picks turned into a block: his hit was landing first
        self._interrupted: tuple[int, int] | None = None   # (move, start tick) already handled
        self.int_log: list = []    # (his move, frames to his first active frame, gap, his reach, what we did)
        # release gap (12-04 22:40, RELEASE_GAP): frames set on the pad since
        # the last one holding block, and attack presses frame() held back
        self._free_rows = 99
        self.release_gaps = 0
        self.dash_holds = 0        # attack presses held until the bot's dash was over (DASHES)
        # motion hold (12-05, MOTION_WINDOW): game frames counted on (_mono),
        # stick changes set on the pad as (_mono, direction), the last
        # direction set, macro tags (_steps) and the tag that last held each
        # direction in its own steps, presses held and the frames they waited
        self._mono = 0
        self._dir_events: list[tuple[int, int]] = []
        self._prev_d = 0
        self._tag = None
        self._tags = 0
        self._own: dict[int, int] = {}
        self._motions: tuple = ("", {})
        self.motion_holds = 0
        self.motion_hold_frames = 0
        # press log (12-05): every attack, throw or X-ray button the bot sets
        # on the pad, as (fight frame of the row it shows in, source = the pick
        # or the reflex that pressed it, macro name, press number in it, the
        # move it means by the macro's own inputs (mkx/intent.py), its kind,
        # pad direction, pad buttons); the runner moves it into the run's
        # chunks (Recorder.presses). _ctx: one entry per macro playing (_steps)
        self.press_log: list[tuple] = []
        self._ctx: list[dict] = []
        self._last_btn = 0
        self.variation: str | None = None     # train.py sets it: the move keys of traits
        self.throw_log: list = []  # (front/back, bot's action before the grab, its phase, escaped)
        self.combo_taken = 0.0     # life lost in the hit sequence the bot is in
        self.combo_hist: list[float] = []   # finished combos (>2%) taken this session
        self._state: GameState | None = None
        self._last_macro = -1
        # Online fixes (12-04, train.py --online-fix; all off in training).
        # tick_clock: see next_frame. net_delay: the online input delay, ~3
        # frames (12-04 online_h4 runs: from the step the bot first held an
        # attack button to the step its attack showed, median 3 steps / 4
        # fight frames online, 0 / 1 offline), so everything it does lands
        # that much later than what it reacted to. Added to every reflex's
        # timing below; the stuff gate (bots.py) reads INT_LAG and DODGE_FROM
        # from here. link_lead: a route's `r` (links) lets go this many
        # frames before the bot can act again, so the next input lands when
        # it can (see _free_in). Default net_delay - 1: offline with a
        # simulated delay (12-04, standing dummy, 9 routes x 3), a link that
        # lands 1 frame early is dropped (delay 3 + lead 4, delay 2 + lead 3:
        # the tight routes fall to ~11% true combo) while 1-2 frames late
        # still links (delay 3 + lead 2, delay 4 + lead 2: full damage), and
        # the online delay varies around 3.
        self.tick_clock = tick_clock
        # lockstep (12-05): a game copy waits for the bot's input every frame
        # (tools/launch_copy.py gate; HookPad.ack after each frame's set), so
        # at 8x speed no input reaches the game a frame late (a quarter did)
        self.lockstep = bool(lockstep)
        self._ack = getattr(pad, "ack", None) if lockstep else None
        # frames without block an attack or throw press needs (RELEASE_GAP). 12-12: release_gap sets it; the copies
        # use online's 2 (train.py --release-gap): with 1 their attacks out of block came a frame sooner than online
        # (pick to attack start 4 frames vs 5 online, block held the frame before; PLAN 12-12 09:xx)
        self.release_gap = (int(release_gap) if release_gap is not None else
                            self.RELEASE_GAP_LOCKSTEP if self.lockstep or follow is not None else self.RELEASE_GAP)
        # ...and the bot reads a new frame only once the copy has polled the
        # pad at it (HookPad.polled): the fight frame counter moves before the
        # fighters are written, so reading on its change saw half a frame now
        # and then (12-05 poll trace: all the 'late' presses at 8x)
        self._polled = getattr(pad, "polled", None) if lockstep else None
        self.torn_waits = 0          # frames whose read waited for the copy's poll
        self.poll_timeouts = 0       # ...and gave up after POLL_WAIT
        # no gate (online, the bot on the live game): read each new frame only
        # once the game has finished writing it (READ_DELAY, see next_frame)
        self.read_delay = bool(read_delay) and not self.lockstep and follow is None
        self.read_delays = 0
        # s per game frame, smoothed; 0 until measured, so the read delay starts
        # ~9 frames in at 1x and never with frames that come faster (8x, or
        # the fake readers of the tests, whose frame counter moves when read)
        self._period = 0.0
        self._t_frame = None
        self.net_delay = int(net_delay)
        self.link_lead = max(self.net_delay - 1, 0) if link_lead is None else int(link_lead)
        if self.net_delay:
            cls = type(self)
            self.WHIFF_LAG = cls.WHIFF_LAG + self.net_delay
            self.PUNISH_LAG = cls.PUNISH_LAG + self.net_delay
            self.AA_LEAD = cls.AA_LEAD + self.net_delay
            self.AA_AURA_LEAD = cls.AA_AURA_LEAD + self.net_delay
            self.INT_LAG = cls.INT_LAG + self.net_delay
            self.DODGE_FROM = cls.DODGE_FROM + self.net_delay
            self.DODGE_BUSY = cls.DODGE_BUSY + self.net_delay
        self._clock_tick: int | None = None
        self._my_hash: int | None = None   # the bot's move hash, and the frame it began
        self._my_move_at = 0
        self._opp_react_at = -10 ** 9     # 12-16 the frame his hit / block reaction last began (@ck, FBC_B3_GATE)
        self._opp_react_prev = False
        self._my_move_mono = 0       # the same, in _mono frames
        self.early_links = 0       # `r` waits let go early (link_lead)
        # frames a route's next `w` is cut by online (Step.obs_wait): net_delay
        # after a step that waited for something to be seen, less how early it
        # let go; wait_cuts counts the frames cut
        self._obs_late = 0
        self.wait_cuts = 0
        self.jump_skips = 0        # jump-ins not jumped (Step.jump_in: no air attack hits from there)
        # 12-05 input audit fixes (see in_flight, actionable, _act_wait,
        # _fresh_motion, _cancel_doomed): decisions that waited for the bot to
        # be able to act / frames waited / of which let go early (link_lead);
        # `r`/`ready` frames waited for a press still on its way; neutral
        # frames put before a motion whose first direction was held; cancels
        # dropped because their button would land past the cancel window
        self.act_waits = 0
        self.act_wait_frames = 0
        self.act_early = 0
        self.inflight_waits = 0
        self.fresh_dirs = 0
        self.confirm_late = 0
        # string_watch (12-09): string picks whose first contact was blocked and that
        # kept watching the string; later hits of those that landed and confirmed
        self.late_watches = 0
        self.late_hits = 0
        # cause AC (12-06): a special pressed by a route (Step.special) that had
        # not started by the route's next `r` / `ready`: the rest dropped
        self.cancel_fails = 0
        self._special_press: int | None = None   # _mono of the route's last special press, until seen
        self._special_mono = -10 ** 9            # _mono the bot last started a special
        self._special_hashes: dict = {}
        self.walk_holds = 0        # walks held back so they would not be a dash's second tap
        self.stamina_drops = 0     # runs / back dashes dropped at their start: under RUN_STAMINA
        # Flame Aura (AURA_FRAMES): _mono of the bot's last Burner start while it burns
        self._aura_from = None
        self._hit_run = 0          # frames in a row the bot has been in a hit reaction (0x46)
        self._stun_run = 0         # 12-09: frames in a row of a standing hit reaction (0x4600 on the ground)
        self._stun_exit = None     # (mono, frames) when the bot last left one of 8+ frames (out_of_stun)
        self._aura_hashes = None   # the bot's Burner move hashes (plain, EX), found on first use
        self.aura_drops = 0        # macros dropped at a Burner motion that would land inside the aura
        self.aura_skips = 0        # reflex routes passed over for that (the next one that fits is used)
        self._aura_k = {}          # macro name -> frames from its start to its earliest Burner button (-1: none)
        # sides (12-05 lab): the game turns the bot within a frame of the
        # positions crossing, so with no delay facing_right() is exact; with
        # net_delay a stick frame decided before a cross can land after it
        self.facing_flips = 0      # the bot's side changed between reads
        self.facing_stale = 0      # stick frames (a side held) whose side changed before the game read them
        self._face_due = []        # (_mono the game reads its side at, facing_right used)
        self._face_prev = None
        self.walk_hold_frames = 0
        self.dash_taps = 0         # second taps set (a dash coming)
        self.run_stops = 0         # picks made while running that tapped down first (_ends_run)
        self._tap_at = {}          # Dir bit -> (_mono, macro tag) of its last plain press (no button)
        self._t_dash = -10 ** 9    # _mono of the last dash's second tap
        self._t_jump = -10 ** 9    # _mono of the last up press (a jump coming: JUMP_SHOWS)
        self.jump_waits = 0        # frames in_flight() held for a jump not shown yet, past the usual frame
        self._t_press = -10 ** 9   # _mono of the last press (attack button or stick direction) set
        self._contact = None       # (_mono, the bot's move hash) when the opponent last lost life to an attack of ours
        self._rng = random.Random()  # route mixups ([a|b|c] steps)
        self.block_confirms = 0    # ?b steps: blocked (went on) / hit (on_hit) / neither
        self.hit_branches = 0
        self.miss_branches = 0     # 12-15 ~d,?b,1[spec]: the starter did not hit, its miss branch played
        self.best_counts = {}      # {...} steps: "macro:alternative index" -> times played ("macro:-" none held)
        self.air_drops = 0         # jump-ins whose air attack never got in range before landing
        self.air_attacks = 0       # jump-in air attacks pressed (token air180)
        self.air_down = 0          # 12-06 jump-in air attacks held back: he was down (WAKE_STATES)
        self.rise_log = []         # 12-08 rise-timed picks (_rise_hold): (first down frame, lain, move, fired/dropped, waited, his state)
        self.predict_log = []      # 12-08 predicted-timing picks (_predict_hold), see _predict_note
        self.a2a_presses = 0       # 12-06 jump attacks off the plain jumps (token a2a110): pressed
        self.a2a_empty = 0         # ... and jumps that landed with him never in reach
        self.a2a_late = 0          # 12-06 ... and jumps whose air attack would have come too late (A2A_AIR_LAST)
        self.route_xrays = 0       # 12-06 X-ray enders a route played ({@m3 @h.. xray r|...})
        self.pursuit_drops = 0     # 12-06 dashes / runs dropped at their start: Jason's Pursuit was on (pursuit_on)
        self.pursuit_skips = 0     # 12-06 {...} alternatives passed over for one (a dash or run before any hit)
        self._pursuit_at = (-1, False)   # (_mono, pursuit_on()) read once a frame
        self._neutral_dash_memo: dict = {}
        # 12-06 combo bonus (a big reward for landing
        # a 40%+ combo): the damage of the combo in progress, kept across decisions
        # while he cannot block (Fighter.can_block, _combo_count); the decision that
        # takes it to combo_bonus_at gets combo_bonus added to its reward, once
        # per combo (off at 0.0; train.py --combo-bonus)
        self.combo_bonus = 0.0
        self.combo_bonus_at = 0.40
        self._combo_dmg = 0.0
        self._combo_paid = False
        self._opp_could_block = True   # his can-block flag on the last frame (_combo_count)
        self.combo_bonuses = 0     # combos that reached combo_bonus_at (bonus paid)
        self.combos_dealt = [0, 0, 0]  # combos the bot dealt that ended at 20% / 30% / 40% or more (combo_hist is taken)
        self._opp_seen_move = (0, 0)   # 12-06 (his move as the bot sees it, _mono first seen; _push):
                                       # EARLY_UB timing and the escape's once-per-move memory
        self._opp_move = (0, 0)    # 12-06 (his live move hash, _mono it started): free-move timing (FREE_MOVES)
        self._gun_tele_at = None   # 12-17 the start (_opp_move[1]) of the gun the gun-end teleport went on
        self._free_done = None     # (move hash, start) of the free move last judged: one punish each
        self._free_cache: dict = {}
        self.free_punish = True    # 12-06 punish his free moves (FREE_MOVES; train.py --no-free-punish)
        self.free_punishes = 0     # free moves punished
        self.free_seen = 0         # free moves judged (punished or not)
        self.free_log: list = []   # (his move, frames left, gap, choice or None, frames waited first)
        # 12-07 his variation for the move table (_opp_trait_now; movedata.trait_entry)
        self._opp_trait = opp_trait
        self._opp_trait_at = -1e9
        self.trait_punishes = 0    # blocked moves punished on a variation's own row
        self.trait_seen = 0        # ... judged (punished or not)
        self.trait_log: list = []  # (his move, the row's window, the window used, gap, choice or None)
        self._bproj_cache: dict = {}
        self._bproj_done = None    # (move hash, start) of the blocked projectile last judged
        self.bproj_punishes = 0    # 12-07 blocked projectiles punished (PROJ_MOVES)
        self.bproj_seen = 0        # ... judged (punished or not)
        self.bproj_log: list = []  # (his move, frames left, gap, choice or None)
        self.confirm_misses = 0
        self.near_misses = 0       # near steps: the run-in ended short, run stopped
        self.ready_waits = 0       # ready steps that had to wait for the bot to be able to act
        self.ready_drops = 0       # ready steps dropped (knocked down / getting up / too long)
        self.rewinds = 0          # fight frame seen going back (rollback), tick clock only
        # Projectile guard (12-04 evening, mkx/projectiles.py; train.py
        # --no-anti-zoning turns it off): from the moment the opponent (as the
        # bot may see him) starts a throw from MIN_GAP or more away, passive
        # steps and `guard` keep blocking until it reaches the bot (hit or
        # blocked) or its flight time is up, instead of walking into it once
        # his throwing animation ends.
        self.projectile_guard = projectile_guard
        # 12-09: the guard lasts at least a throw's measured latest arrival (projectiles.guard_frames;
        # Predator's discs); train.py --proj-guard-until on, off until an A/B says otherwise
        self.proj_guard_until = False
        self._proj_left = 0        # frames the current projectile may still be out
        self._proj_hash = 0        # his move hash last looked at
        self._proj_stand = False   # the projectile is an overhead: stand to block it
        self._proj_contact = False # the bot was already hit/blocking when it was thrown
        self.projectiles_seen = 0  # throws from range tracked
        self.projectile_contacts = 0   # ... that reached the bot while tracked
        self.projectile_guards = 0     # passive-step frames turned into a block by one
        self.proj_log: list = []   # (his move name, gap, frames given, frames to contact or -1)
        self._proj_t = 0           # frames since the current one was thrown
        self._proj_seq = 0         # projectiles tracked so far (one dodge each)
        self._proj_dodged = 0      # ... the one last dodged
        self._proj_off = -3.0      # its arrival offset (projectiles.arrival_offset)
        self._proj_who = None      # (his character, its move hash): projectiles.arrival_frames (12-06)
        self.proj_dodges = 0       # teleports played through a projectile (_proj_dodge)
        self._proj_nododge = False # one of the projectiles out is one the teleport loses to
        self.proj_dodge_skips = 0  # dodges left out for those (projectiles.NO_DODGE, 12-05)
        # 12-13 (projectiles.RETURNS, train.py --return-hold): a throw that comes back is tracked from any
        # gap and guarded past its first contact with the bot, to its return (projectiles.RETURN_HOLD)
        self.return_hold = False
        self._proj_ret = False     # the throw tracked now comes back
        self._proj_ret_met = False # ... and its way out has met the bot
        self.return_tracked = 0    # returning throws tracked
        self.return_contacts = 0   # ... whose second contact came while still tracked
        # 12-14 (projectiles.LINGERS, same flag): a hazard that lingers (Bo' Rai Cho's EX gas cloud) is tracked from
        # any gap and guarded to its first contact with the bot or its LINGERS frames; the teleport dodge stays
        # (it beats his cast). 'Contact' is any fresh hit or block, his own follow-up attack included (review agent)
        self._proj_linger = False  # the projectile tracked now is a lingering hazard
        self._linger_hash = 0      # ... its move, when it started (self._mono), and the least animation that
        self._linger_t0 = 0        # ... leaves the hazard out (projectiles.LINGERS MIN_ANIM)
        self._linger_min = 0
        self.linger_tracked = 0    # lingering hazards tracked
        self.linger_contacts = 0   # ... that reached the bot while still tracked (blocked or not)
        self.linger_cut = 0        # ... dropped because his move ended before MIN_ANIM (nothing came out)
        # 12-14 (train.py --speedster on, SPEEDSTER): Reptile (Nimble)'s Speedster slows the bot's start-ups
        self.speedster = False
        self._spd_t0 = -10**9      # his cast's start (self._mono, as the bot saw it, less the reaction delay)
        self._spd_on = -10**9      # ... the slow's onset and its end (his hit reaction ends it early)
        self._spd_end = -10**9
        self.speedster_casts = 0   # casts seen
        self.speedster_hit = 0     # ... whose slow (or cast) his hit reaction ended before the timeout
        self.speedster_aura_skips = 0   # flame-aura anti-airs left out while slowed (the d2 or a block instead)
        self._spd_aa_jump = None   # ... the jump last counted there
        self.clone_aborts = 0      # 12-10 routes stopped (or a {...} alternative passed over) before a teleport into his ice clone (CLONE_RULE)
        self.clone_dodge_skips = 0 # projectile dodges (a teleport) left out for it
        self.clone_int_skips = 0   # 12-10 pm: his attacks the interrupt's teleport-dodge sat out while his clone stood
        self._clone_int_seen = None
        self._tele_cache: dict[int, tuple] = {}
        self._p2_cache: dict[int, tuple] = {}
        self._opp_ys: deque = deque(maxlen=6)   # his y as the bot sees him, last frames (clone_trap)
        # 12-15 the run-in tryout (PolicyBot.TRY_RUN): the last of `frames` the bot was in blockstun, as it sees
        # itself (only kept while track_blockstun is on)
        self.track_blockstun = False
        self.last_blockstun = -10 ** 9

    # -- frames ---------------------------------------------------------------
    def sync(self) -> GameState:
        """Read the current state without waiting (start of a session, or
        after a pause: what was seen before the gap is forgotten)."""
        if self._follow is not None:             # a partner starts on a frame the bot's Env published
            self._follow.done()
            self._follow.wait(self.FOLLOW_FIRST if self._state is None else self.FOLLOW_SYNC)
        s = self.reader.read()
        if s is None:
            raise NoFight("no fight loaded")
        if self.lockstep:
            # Hold the copy at its next pad poll (ack one short of the frame:
            # nothing answered yet), then start from the frame it waits at.
            # Acking the frame read here released the copy with the old input
            # before the bot's first set (12-05: a lab pattern's first row never
            # reached the game, so every motion looked a frame shorter).
            if self._ack is not None:
                self._ack(max(s.frame - 1, 0))
            lk = getattr(self.pad, "lockstep", None)
            if lk is not None:
                lk(True)
            if self._polled is not None:
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < self.POLL_WAIT:
                    p = self._polled()
                    if not p or p >= self.reader.frame():
                        break
                    _short_sleep(0.0004)
                s2 = self.reader.read()
                if s2 is not None:
                    s = s2
        self.feat.reset()
        self._pick_pending = self._pick_virtual = None   # 12-12 stun pick: what was seen before the gap is gone
        self._wake_pending = None      # 12-12 wake pick: a pick made in a get-up that is gone
        self._last_macro = -1
        self._t_frame = None           # (a pause is not a frame period)
        self._clock_tick = s.ticks
        self._dir_events.clear()       # stick history from before the gap is gone
        self._prev_d = 0
        self._contact = None           # (cancel windows: a hit from before the gap)
        self._tap_at = {}              # (dash taps: likewise)
        self._t_dash = -10 ** 9
        self._t_jump = -10 ** 9
        self._face_due = []            # (sides: likewise)
        self._face_prev = None
        if self.oki is not None:
            self.oki.reset()
        self.rise_arm = None
        self.predict_arm = None
        s = self._seen_state(s)
        self._push(s)
        return s

    # Tick clock (12-04, online). Online the fight frame (GameInfo +0xD0)
    # goes back 1-5 frames when a rollback re-simulates (~3 times a second)
    # and then forward again, often through several values inside one game
    # tick: in a 25 s live sample (tick_probe, read-only) 82 of 1,497 ticks
    # showed 2-8 changes. Stepping on every change, the bot took up to 8
    # steps in one tick while the game reads the pad once a tick, so those
    # steps' inputs never reached the game and fixed waits (w14, TAP) ran
    # short. With tick_clock a step needs the game tick (+0xCC, +1 every
    # 16.67 ms, never goes back) to have moved on AND the fight frame to be
    # past the last step's (a re-simulation has finished; a tick where the
    # fight did not move is no step), so one step per frame the fight
    # advances, at most one per tick. A drop of CLOCK_RESET+ frames is a new
    # round or match (the counter restarts near 0).
    CLOCK_RESET = 30
    POLL_WAIT = 0.03     # s: lockstep read waits at most this for the copy's poll (its gate gives up at 25 ms)
    # Read delay (12-05, no gate): the fight frame counter moves first and the
    # fighters are written up to ~2.8 ms later (tear_timing at 1x, both fighters
    # moving: x/z late in ~40% of frames, action/phase/move now and then), so a
    # read on the counter change saw half a frame. Without the copy's poll
    # signal a new frame is read READ_DELAY after it showed up and once the
    # counter has held still READ_SETTLE (online re-simulations), at most
    # READ_DELAY_MAX; only when frames come game-paced (>= READ_PACED apart: 1x,
    # the game's own 16.7 ms), never on a sped-up copy.
    READ_DELAY = 0.004
    READ_SETTLE = 0.001
    READ_DELAY_MAX = 0.010
    READ_PACED = 0.010

    FOLLOW_SYNC = 2.0         # s a partner's sync waits for the bot's Env to publish a frame
    FOLLOW_FIRST = 120.0      # ...the first time (the bot's train.py may still be starting)

    def _next_followed(self) -> GameState:
        """next_frame of a partner (Env(follow=...)): the next frame the bot's Env publishes. Done with the last one
        first (its input is set), as the bot acks; a long gap lets go of the pad, as a stall does."""
        last = self._state.frame if self._state else 0
        self._follow.done()
        t0 = time.perf_counter()
        released = False
        while True:
            f = self._follow.wait(0.1)
            if f is not None:
                break
            waited = time.perf_counter() - t0
            if not released and waited > self.stall_seconds:
                getattr(self.pad, "release_now", self.pad.release)()
                self._prev_d = 0
                released = True
                self.stalls += 1
            if self.stall_timeout and waited > self.stall_timeout:
                raise NoFight("the bot's Env published no new frame")
        s = self.reader.read()
        if s is None:
            self.release()
            raise NoFight("fight unloaded")
        now = time.perf_counter()
        if self._t_frame is not None and 1 <= s.frame - last < 1000:
            self._period += 0.1 * (min((now - self._t_frame) / (s.frame - last), 0.05) - self._period)
        self._t_frame = now
        if 1 < s.frame - last < 1000:
            self.missed += s.frame - last - 1
        s = self._seen_state(s)
        self._push(s)
        return s

    def next_frame(self) -> GameState:
        """Block until the game has advanced at least one frame."""
        if self._follow is not None:
            return self._next_followed()
        last = self._state.frame if self._state else self.reader.frame()
        if self._ack is not None:
            # lockstep: moving on from `last` means its input is in (frame() acks
            # after its set; a bare wait must too, or the copy's gate holds every
            # frame for its 25 ms limit: 12-05 lab, ~160 timeouts per 10 s)
            self._ack(last)
        last_tick = self._clock_tick
        t0 = time.perf_counter()
        released = False
        next_unpause = 3.0
        tick, back = None, False
        t_new = None
        while True:
            try:
                if self.tick_clock:
                    tick, f = self.reader.clock()
                else:
                    f = self.reader.frame()
            except Exception as e:  # game closed
                self.release()
                raise NoFight(str(e)) from e
            if not self.tick_clock:
                if f != last:
                    if self._polled is None:
                        break
                    # lockstep: frame f is finished once the copy polls the pad at it
                    p = self._polled()
                    if p is None or p == 0 or p >= f:
                        break
                    if t_new is None:
                        t_new = time.perf_counter()
                        self.torn_waits += 1
                    elif time.perf_counter() - t_new > self.POLL_WAIT:
                        self.poll_timeouts += 1
                        break
            elif tick != last_tick and (f > last or f < last - self.CLOCK_RESET):
                break
            elif last - self.CLOCK_RESET <= f < last and not back:
                back = True        # a rollback rewound the fight frame (counted once per step)
                self.rewinds += 1
            waited = time.perf_counter() - t0
            if not released and waited > self.stall_seconds:
                # paused, alt-tabbed or loading: let go of everything and wait
                getattr(self.pad, "release_now", self.pad.release)()
                self._prev_d = 0
                released = True
                self.stalls += 1
            if self.stall_timeout and waited > self.stall_timeout:
                raise NoFight("no new frame (paused or in a menu)")
            if self.auto_unpause and waited > next_unpause:
                # Something paused the fight (a stray focus change does it).
                # Press Start, but only while the game is the window in front,
                # so a person using the PC is never interrupted.
                next_unpause = waited + 3.0
                # (a copy's hooked pad works without focus: tools/launch_copy.py)
                if getattr(self.pad, "kind", "") == "hook" or screen.is_focused():
                    self.pad.tap(buttons=Btn.START, hold=0.12, gap=0.3)
                    self.unpauses += 1
            _short_sleep(0.0004)
        if self._polled is None and self.read_delay and self._period >= self.READ_PACED:
            t_new = time.perf_counter()
            f_seen, t_still = self.reader.frame(), t_new
            while True:
                now = time.perf_counter()
                if now - t_new >= self.READ_DELAY_MAX or (
                        now - t_new >= self.READ_DELAY and now - t_still >= self.READ_SETTLE):
                    break
                _short_sleep(0.0004)
                f2 = self.reader.frame()
                if f2 != f_seen:
                    f_seen, t_still = f2, time.perf_counter()
            self.read_delays += 1
        s = self.reader.read()
        if s is None:
            self.release()
            raise NoFight("fight unloaded")
        now = time.perf_counter()
        if self._t_frame is not None and 1 <= s.frame - last < 1000:
            # seconds per frame, smoothed (the read delay is only for game-paced frames)
            self._period += 0.1 * (min((now - self._t_frame) / (s.frame - last), 0.05) - self._period)
        self._t_frame = now
        if 1 < s.frame - last < 1000:
            self.missed += s.frame - last - 1
        if self.tick_clock:
            self._clock_tick = tick
        s = self._seen_state(s)
        self._push(s)
        if self.p2 is not None:
            self.p2.frame(self._true_state)      # P2's input for this frame, before the bot's ack lets the copy go on
        return s

    p2 = None         # mkx/person.py PersonDriver on the copy's second pad (train.py --p2-person, 12-11)

    def _seen_state(self, s: GameState) -> GameState:
        """The state the bot works from. With --hide-frames (12-08, mkx/hide.py) his
        own starts show hide_frames late, as online; the true state stays in
        _true_state for the recorder (run's on_frame)."""
        self._true_state = s
        return self._hider.apply(s) if self._hider is not None else s

    def opp_hidden(self) -> bool:
        """A start of his has not shown yet (--hide-frames)."""
        return self._hider is not None and self._hider.holding

    def _new_sensory(self):
        """The game AI's records (SensoryReader); with --hide-frames, his are unknown
        (None) while a start of his is held back: they would show it early."""
        sr = SensoryReader(self.reader.p, self.reader)
        return sr if self._hider is None else _HiddenSensory(sr, self)

    def _push(self, s: GameState) -> None:
        prev = self._state
        self.feat.push(s)
        self._state = s
        if self.CLONE_RULE:
            self._opp_ys.append(self.fighters(self.feat.delayed())[1].y)
        if self.track_blockstun and (int(self.fighters(self.feat.delayed())[0].action) >> 8) & 0xFF in (0x4A, 0x4B):
            self.last_blockstun = self.frames
        if self.pokes is not None or self.counters is not None:   # from the state the bot sees
            me, opp = (s.p1, s.p2) if self.me == 0 else (s.p2, s.p1)
            if self.pokes is not None:
                self.pokes.frame(me, opp, s.frame)
            if self.counters is not None:
                self.counters.frame(me, opp, s.frame)
        self.frames += 1
        # game frames, never going back (motion hold): the fight frame's step,
        # 1 when it went back or jumped (rollback, new round)
        step = s.frame - prev.frame if prev is not None else 1
        self._mono += step if 0 < step < 1000 else 1
        if self.FAR_TELE_STOP:
            self._watch_far_tele(s)              # 12-18 FAR_TELE_STOP
        # 12-06: his move as the bot sees it (reaction delay) and the frame it
        # was first seen, per occurrence. The early escape (EARLY_UB) timed
        # each stomp from the first time that move hash was seen in the run,
        # so from the second stomp on it fired the moment he was seen in it,
        # 8-9 frames in, and the teleport was over before he came down
        # (worstmm vs Very Hard Goro 13:00-15:20, EX stomps after a run's
        # first: escape early 194, hit 179; on time 15, dodged 12). The same
        # stomp never follows itself without a frame of another move between
        # (880 of 880 lasted 140-159 frames).
        _, sopp = self.fighters(self.feat.delayed())
        sh = int(getattr(sopp, "move_hash", 0) or 0)
        if sh != self._opp_seen_move[0]:
            self._opp_seen_move = (sh, self._mono)
        if self.speedster:
            self._track_speedster(sopp)
        if self.oki is not None:
            # 12-08 knockdown timing (mkx/oki_gate.py): his down states as the bot
            # sees him (the reaction delay, as PolicyBot.allowed), its own move now
            sme, _ = self.fighters(s)
            self.oki.update_me(s.frame, int(getattr(sme, "move_hash", 0) or 0))
            self.oki.update_opp(s.frame, int(sopp.action), sopp.life > 0 and sme.life > 0)
        if (self.aa_box or self.antiair_aura is not None or self.air is not None or self.jumpin_block
                or self.track_jumps):
            self._track_jump()
            if self.air is not None:
                self._air_watch()
        if self.aa_early:
            self._track_up()
        if self.wake_lead or self.wake_air or self.wake_pick or self.slide is not None or self.WAKE_ARMOR:
            self._track_wake(self.fighters(s)[0], self.fighters(self.feat.delayed())[1])
        if self.slide is not None:
            sme = self.fighters(s)[0]
            self.slide.opponent(sopp.name, self._opp_trait_now(sopp.name))
            self.slide.frame(sme, sopp)
        if self._slide_pend is not None:             # 12-18: WAKE_ARMOR's takedowns too (no read needed)
            self._slide_watch(self.fighters(s)[0], sopp)
        if self.NS_TRACK:                            # 12-18 NEUTRAL_START: how long both have been free (as seen)
            self._track_quiet(*self.fighters(self.feat.delayed()))
        fr = self.facing_right(s)
        if self._face_prev is not None and fr != self._face_prev:
            self.facing_flips += 1
        self._face_prev = fr
        if self._face_due:
            keep = []
            for due, used in self._face_due:
                if due > self._mono:
                    keep.append((due, used))
                elif used != fr:
                    self.facing_stale += 1
            self._face_due = keep
        if self.projectile_guard:
            self._track_projectile()
        if self.EFFECT_GUARD:
            self._track_effect()
        if self._t_jump + self.net_delay + 1 <= self._mono and self._jump_pending():
            self.jump_waits += 1
        me, opp = self.fighters(s)
        if opp.move_hash != self._opp_move[0]:
            self._opp_move = (opp.move_hash, self._mono)
        _rk = (opp.action >> 8) & 0xFF in (0x46, 0x4A, 0x4B)
        if _rk and not self._opp_react_prev:
            self._opp_react_at = s.frame           # 12-16: his hit / block reaction began (the @ck gate)
        self._opp_react_prev = _rk
        if me.move_hash != self._my_hash:
            self._my_hash, self._my_move_at, self._my_move_mono = me.move_hash, s.frame, self._mono
            if me.move_hash and me.move_hash in self._burners(me.name):
                self._aura_from = self._mono         # a Flame Aura starts burning
            if me.move_hash and me.move_hash in self._specials(me.name):
                self._special_mono = self._mono      # a special starts (cause AC)
        # hit or thrown (0x46 two frames in a row; a blocked hit shows one, then
        # blockstun) ends the aura; so does a new fight (the frame far back)
        self._hit_run = self._hit_run + 1 if (me.action >> 8) & 0xFF == 0x46 else 0
        # 12-09 post-stun guard (PolicyBot.post_stun_mask): the bot leaving a standing hit
        # reaction (0x4600 on the ground for 8+ frames: not the one 0x46 frame a block opens
        # with, not a knockdown or its get-up, which are other 0x46 states)
        if me.action == 0x4600 and abs(me.z) < 1:
            self._stun_run += 1
        else:
            if self._stun_run >= 8 and (me.action >> 8) & 0xFF != 0x46:
                self._stun_exit = (self._mono, self._stun_run)
            self._stun_run = 0
        if self._hit_run >= 2 or (prev is not None and s.frame < prev.frame - 60):
            self._aura_from = None
        if (prev is not None and (me.action >> 8) & 0xFF in (0x52, 0x53)
                and opp.life < self.fighters(prev)[1].life):
            self._contact = (self._mono, me.move_hash)      # cancel windows count from here
        if (me.action >> 8) & 0xFF in (0x46, 0x62):
            if prev is not None:
                lost = self.fighters(prev)[0].life - me.life
                if lost > 0:
                    self.combo_taken += lost
        else:
            if self.combo_taken > 0.02:
                self.combo_hist.append(self.combo_taken)
                del self.combo_hist[:-400]
            self.combo_taken = 0.0

    _CONTACT_KINDS = (0x46, 0x4A, 0x4B)    # hit reaction, blockstun

    def _track_projectile(self) -> None:
        """Count down the flight of a projectile thrown at the bot (see
        projectiles.py and attack_coming). Starts when the opponent, as the
        bot may see him, begins a throw MIN_GAP or more away; ends when the
        bot is hit or blocks (a fresh contact), or after flight() frames."""
        me, opp = self.seen()
        h = int(opp.move_hash or 0)
        contact = (me.action >> 8) & 0xFF in self._CONTACT_KINDS
        if h != self._proj_hash:
            if (self._proj_linger and self._proj_left > 0 and self._proj_hash == self._linger_hash
                    and self._mono - self._linger_t0 < self._linger_min):
                self.linger_cut += 1           # 12-14: his cast was cut before the hazard came out
                self._proj_left = 0
                self._proj_ret = self._proj_ret_met = False
                self._proj_linger = False
            self._proj_hash = h
            info = projectiles.table(opp.name).get(h) if h and opp.name else None
            gap = abs(opp.y - me.y)
            ret = bool(self.return_hold and info is not None and projectiles.returns(opp.name, h))
            lg, lg_min = projectiles.linger(opp.name, h) if self.return_hold and h and opp.name else (0, 0)
            if info is None and lg:
                info = (None, None)            # a lingering hazard with no frame data (Liu Kang's dark ball)
            if info is not None and (gap >= projectiles.MIN_GAP or ret or lg):
                left = (projectiles.guard_frames(opp.name, h, gap, info[0]) if self.proj_guard_until
                        else projectiles.flight(gap, info[0]))
                if self._proj_left <= 0:
                    self.projectiles_seen += 1
                    self._proj_seq += 1
                    self._proj_t = 0
                    e = movedata._hashes(opp.name).get(h, {})
                    self.proj_log.append([projectiles.move_name(e) or hex(h), round(gap), left, -1])
                    del self.proj_log[:-300]
                    self._proj_off = projectiles.arrival_offset(opp.name, h)
                    self._proj_who = (opp.name, h)
                    self._proj_nododge = False
                    self._proj_ret = self._proj_ret_met = False
                    self._proj_linger = False
                if ret:                    # 12-13: it comes back: guard to its return
                    left = max(left, projectiles.RETURN_HOLD)
                    if not self._proj_ret:
                        self.return_tracked += 1
                    self._proj_ret = True
                if lg:                     # 12-14: it lingers (a cloud): guard to its first contact or its end
                    left = max(left, lg)
                    if not self._proj_linger:
                        self.linger_tracked += 1
                    self._proj_linger = True
                    self._linger_hash, self._linger_t0, self._linger_min = h, self._mono, lg_min
                self._proj_left = max(self._proj_left, left)
                self._proj_nododge = self._proj_nododge or projectiles.dodge_fails(opp.name, h)
                self._proj_stand = info[1] == "overhead"
                self._proj_contact = contact
                return
        if self._proj_left > 0:
            self._proj_t += 1
            if contact and not self._proj_contact:
                self.projectile_contacts += 1
                if self.proj_log:
                    self.proj_log[-1][3] = self._proj_t
                if self._proj_ret and not self._proj_ret_met:
                    self._proj_ret_met = True      # its way out met the bot; the way back is still to come
                    self._proj_contact = contact
                    self._proj_left -= 1
                else:
                    if self._proj_ret_met:
                        self.return_contacts += 1
                    if self._proj_linger:
                        self.linger_contacts += 1
                    self._proj_left = 0
                    self._proj_ret = self._proj_ret_met = False
                    self._proj_linger = False
            else:
                self._proj_contact = contact
                self._proj_left -= 1
                if self._proj_left <= 0:
                    self._proj_ret = self._proj_ret_met = False
                    self._proj_linger = False

    def projectile_out(self) -> bool:
        return self.projectile_guard and self._proj_left > 0

    def return_due(self) -> bool:
        """A throw of his that comes back is still out (projectiles.RETURNS; return_hold on)."""
        return self.return_hold and self.projectile_out() and self._proj_ret

    def linger_due(self) -> bool:
        """A hazard of his that lingers is still out (projectiles.LINGERS; return_hold on)."""
        return self.return_hold and self.projectile_out() and self._proj_linger

    def out_of_stun(self, within: int = 3) -> bool:
        """The bot left a standing hit reaction (8+ frames) at most `within` frames ago."""
        return self._stun_exit is not None and self._mono - self._stun_exit[0] <= within

    # Projectile dodge (12-04 night). The guard above hardly ever got to act:
    # vs CPU zoners the bot was in a passive move for 0-55 frames of a phase
    # when a projectile came; it was hit mostly in the middle of its own
    # approach (spear, b+3, aura routes) 12-15 frames after a fast low
    # fireball left. Scorpion's answer is the teleport (actions.DODGE_FIRST,
    # measured 12-03: it vanishes from about its 5th frame, so a hit due 12+
    # frames after the decision misses, and the punch lands from behind 26-33
    # frames after it). So when he has thrown from range, the bot is free,
    # the projectile is DODGE_FROM+ frames away and he stays busy
    # DODGE_BUSY+ more frames (the game AI's own record of his move), the
    # teleport route plays instead of the pick and inside passive moves and
    # `guard`. Arrival = gap / 22 + a per-move offset - frames since the
    # throw was seen (projectiles.arrival_offset: the 5th percentile of
    # 8,027 recorded throws, minus 1; the move table's start-up was 10-30
    # frames too late). Once per projectile; needs dodgers (train.py
    # --interrupt) and the projectile guard on.
    NO_DODGE_PICKS = ("R_tele", "teleport", "ex_teleport", "hellfire", "ex_hellfire")
    # 12-10: a human player only teleports if the ice clone is in front of
    # Sub-Zero; a clone behind Sub-Zero is the trap for a teleport. Lab (copy 3, Sub-Zero
    # held still on the P2 pad, scratchpad iceclone/lab2.txt): the clone behind him, 11 to 302 away,
    # froze the teleport 8 of 8 times (117-142 frames, nobody hurt, the clone used up); on him or in
    # front (67-284, cornered or not) 0 of 11, the teleport hit (5.0, EX 9.8). What counts is where it
    # stands when the teleport comes down, 13-21 frames after it starts: old runs with the clone rebuilt
    # from his moves (iceclone/clone_replay.py), clone in front of him or on him then: 3 of 1,271
    # copies teleports froze; behind him then: 235 of 716 (online 0 of 13 against 6 of 7). He walks
    # ~3.9 a frame, so a clone close in front is behind him by then if he walks in. CLONE_RULE: no
    # teleport (the network's picks, a route's teleport, a {...} alternative opening with one, the
    # projectile dodge and the other reflexes) while his clone (Fighter.clone_y, read from memory)
    # would be behind him, or less than CLONE_MARGIN in front, where he will be CLONE_LEAD (+ net_delay)
    # frames on at his speed in over the last 4 frames. On the old runs (taken at the teleport's start,
    # lead 25 there; 7 more for the motion here) it held 701 of 1,987 copies teleports with a clone out
    # and 220 of their 238 freezes (online: 11 of 25, all 7 freezes; the 4 others held were worth +5.9
    # each, the freezes cost the bot 8-19 each). train.py --clone-rule.
    CLONE_RULE = False
    CLONE_LEAD = 32.0
    CLONE_MARGIN = 20.0

    def clone_trap(self, me=None, opp=None) -> bool:
        """His ice clone would stand where the teleport comes down (CLONE_RULE): behind him, or less than
        CLONE_MARGIN in front of him, where he will be by then."""
        if not self.CLONE_RULE:
            return False
        if me is None or opp is None:
            me, opp = self.seen()
        c = getattr(opp, "clone_y", None)
        if c is None:
            return False
        side = 1.0 if opp.y >= me.y else -1.0      # from the bot towards him
        rel = (c - opp.y) * side                    # + = behind him
        ys = self._opp_ys
        v_in = max(0.0, -(ys[-1] - ys[-5]) * side / 4.0) if len(ys) >= 5 else 0.0
        return rel + (self.CLONE_LEAD + self.net_delay) * v_in > -self.CLONE_MARGIN

    @staticmethod
    def _tele_press(st) -> bool:
        """A teleport's button: back + 3 (+ block for the EX one) and no other attack button. Only a
        teleport after its d, b steps (_tele_starts): b+3 alone is the low kick."""
        b = int(st.buttons)
        return bool(st.back and not st.fwd and not st.down and b & int(Btn.FK)
                    and not b & (int(Btn.FP) | int(Btn.BP) | int(Btn.BK)))

    def _tele_starts(self, steps) -> frozenset:
        """Indices where a teleport's motion (a plain down step, a plain back step, then back + 3)
        begins in these steps (route text ~d,b,3 and the named teleport / ex_teleport alike)."""
        key = id(steps)
        got = self._tele_cache.get(key)
        if got is None or got[0] is not steps:
            out = set()
            for j in range(2, len(steps)):
                d, bk, st = steps[j - 2], steps[j - 1], steps[j]
                if (self._tele_press(st) and not int(bk.buttons) and bk.back and not bk.down and not bk.fwd
                        and not int(d.buttons) and d.down and not d.back and not d.fwd):
                    out.add(j - 2)
            got = (steps, frozenset(out))
            self._tele_cache[key] = got
        return got[1]


    # 12-17 gun guard (train.py --gun-guard; off until a copy test): see PolicyBot.GUN_GUARD. Here: no dodge
    # teleport (_interrupt) while his machine gun is out from GUN_GUARD_GAP (gun_out).
    GUN_GUARD = False
    GUN_GUARD_GAP = 150.0
    GUN_FUNCS = ("pFuncMachineGun", "pFuncMachineGunMB")     # Jacqui's Hand Cannon (Full Auto), its EX
    gun_dodge_skips = 0
    # 12-17 07:5x gun-end teleport (train.py --gun-tele; off until a copy test). Zoner copies 05:00-07:45 (all arms,
    # 150+ away): the 4 teleports picked 65+ frames into her gun all landed (+0.197 a pick), 3 of them 10-24 frames
    # into her next gun; the guard there (crouch) -0.040 a pick (2,025); picked in her gun's first 30 frames they lost
    # (-0.075 to -0.106, 686). The teleport vanishes from about its 5th frame and hits from behind 26-33 frames after
    # the press, and 300+ away the bot is free again at her frame 70-73 with her next gun's first bullet at ~100: a
    # chained gun is hit in its start-up. So (_proj_dodge, every place the dodge is checked): on the first frame the
    # bot is free with her gun GUN_TELE_FROM+ frames in as it sees her (gun_into, GUN_GUARD_GAP+ away), the dodge's
    # teleport route plays, once per gun. Against a Jacqui who does not chain the next gun it can be blocked (-23).
    # 12-17 08:4x A/B 1217_075553 on the zoner copies (gun guard in both arms): without 20 runs, the bot's life lost
    # 0.02-0.65 a game minute (taken 0.211, share 91.7%, 300+ away 12% of the time); with 17 runs, 0.01-0.04 each
    # (0.019, 99.2%, 4%). 36 gun-end teleports, pressed at her frame 75-77 of the gun, 354-528 away: 34 hit (her life
    # -0.136 in 150 frames, the bot's -0.000), 2 blocked (the bot -0.064). A person can stop chaining guns and block
    # it: once she has blocked GUN_TELE_BLOCK_MAX or more (her blockstun before any hitstun, GUN_TELE_WATCH frames
    # from the press) and at least as many as hit, it stops for the run (one match online): about where a blocked
    # one (a person's punish, ~0.3) cancels a hit (-0.136 her life, and the fight back in close).
    # 12-18 (FAR_TELE_STOP, train.py --far-tele-stop; auto = on online, off on the copies). His report mid-match
    # 12-17 evening: "WHY ... DOES DOING A PUNCH AT FULL SCREEN MAKE THE AI DO NONSTOP TELEPORTS": Liu Kang's far
    # fireball (his move 0xfb5f2494, unnamed in the move table) and his throw whiff got the projectile dodge's teleport
    # and the net's own far teleports; in his 1217_202403 match the first far teleport hit, the next three were blocked
    # and punished for 26.8%, 28.1% and 28.1%. Online since 12-04 (486 runs, 1018 far teleports begun with him free or
    # attacking), whole combos charged (the bot's combo starting within 60 frames, his within 150): hit 636 (net
    # +0.070 a teleport), blocked 127 (-0.173), neither 255 (-0.064), all +0.006; while he held block -0.103. (A first
    # replay read life only 2 s after each teleport began, cut his punish combos short and said far teleports win:
    # wrong.) The stop: a teleport the bot begins FAR_TELE_GAP+ away with him free or attacking is watched
    # FAR_TELE_WATCH frames (his blockstun before any hit = blocked; one 0x46 frame then blockstun is the chip blip, a
    # block), and from FAR_TELE_BLOCK_MAX blocked in a match the projectile dodge, the interrupt's teleports and the
    # net's teleport picks FAR_TELE_GAP+ away (PolicyBot.tele_table_mask) stop until the match ends (train.py calls
    # far_tele_new_match(); online each match is its own train.py anyway). On the 486 matches, 2 blocked stops in 21
    # matches and cuts 103 teleports worth -4.78 bars (-3.34 counting only his hits before the bot's next move); the
    # first build (2 blocked and blocked >= hits) only -2.04 / -0.76. The unblockable escape and the exact punishes are
    # left as they are.
    FAR_TELE_STOP = False
    FAR_TELE_GAP = 250.0
    FAR_TELE_WATCH = 50
    FAR_TELE_BLOCK_MAX = 2
    FAR_TELE_FUNCS = frozenset({"pFuncTeleport", "pFuncTeleportEX"})
    far_tele_seen = 0
    far_tele_blocked = 0
    far_tele_hits = 0
    far_tele_skips = 0
    _far_tele = None             # [frames since the bot's far teleport began] while it is watched
    _far_tele_h = 0              # the bot's move hash on the last frame
    _far_skip_key = None
    _ftm_b = 0                   # far teleports he blocked this match (the stop reads this; far_tele_blocked is the run's)

    def far_tele_off(self) -> bool:
        """FAR_TELE_STOP: he has blocked FAR_TELE_BLOCK_MAX of the bot's far teleports this match."""
        return self.FAR_TELE_STOP and self._ftm_b >= self.FAR_TELE_BLOCK_MAX

    def far_tele_new_match(self) -> None:
        """A match ended (train.py): the stop's count starts again; the run's counters stay for the stats rows."""
        self._ftm_b = 0
        self._far_tele = None

    def _watch_far_tele(self, s) -> None:
        """Per frame: a teleport of the bot's begun FAR_TELE_GAP+ away, and his answer (blocked or hit)."""
        me, opp = (s.p1, s.p2) if self.me == 0 else (s.p2, s.p1)
        w = self._far_tele
        if w is not None:
            w[0] += 1
            k = (int(opp.action) >> 8) & 0xFF
            if k in (0x4A, 0x4B):                # blocked (a chip blip's one 0x46 frame before it is still a block)
                self.far_tele_blocked += 1
                self._ftm_b += 1
                self._far_tele = None
            elif k == 0x42 or (k == 0x46 and w[1] >= 1):
                self.far_tele_hits += 1          # a hit: 0x46 two frames running (one alone can be the chip blip)
                self._far_tele = None
            elif w[0] > self.FAR_TELE_WATCH:
                self._far_tele = None
            else:
                w[1] = w[1] + 1 if k == 0x46 else 0
        h = int(getattr(me, "move_hash", 0) or 0)
        if h != self._far_tele_h:
            self._far_tele_h = h
            if (h and self._far_tele is None and abs(float(me.y) - float(opp.y)) >= self.FAR_TELE_GAP
                    and ((int(opp.action) >> 8) & 0xFF) not in (0x46, 0x42, 0x4A, 0x4B, 0x62)):   # him free or attacking
                e = movedata.by_hash(me.name, h & 0xFFFFFFFF)
                if e and e.get("func") in self.FAR_TELE_FUNCS:
                    self._far_tele = [0, 0]           # [frames watched, 0x46 frames running]
                    self.far_tele_seen += 1

    def _far_tele_skip(self, key) -> None:
        if key != self._far_skip_key:
            self._far_skip_key = key
            self.far_tele_skips += 1

    GUN_TELE = False
    GUN_TELE_FROM = 55
    GUN_TELE_BLOCK_MAX = 2
    GUN_TELE_WATCH = 50
    gun_teles = 0
    gun_tele_blocked = 0
    gun_tele_hits = 0

    def gun_out(self) -> bool:
        """His machine gun (GUN_FUNCS) is out as the bot sees him, GUN_GUARD_GAP or more away: a stream of
        bullets (tapped: 4, 11-12 frames apart, his move 77 frames) that a teleport's motion or a step back
        walks into."""
        me, opp = self.seen()
        if (int(opp.action) >> 8) & 0xFF not in (0x52, 0x53) or abs(me.y - opp.y) < self.GUN_GUARD_GAP:
            return False
        h = int(getattr(opp, "move_hash", 0) or 0)
        e = movedata.by_hash(opp.name, h) if h else None
        return bool(e) and e.get("func") in self.GUN_FUNCS

    def gun_into(self) -> int | None:
        """Frames into his machine gun as the bot sees him (gun_out), or None (12-17, PolicyBot.GUN_LATE)."""
        if not self.gun_out():
            return None
        _, opp = self.seen()
        if int(getattr(opp, "move_hash", 0) or 0) != int(self._opp_move[0] or 0):
            return None
        return int(self._mono - self._opp_move[1] - self.reaction_delay)

    def _gun_tele(self, frame, acc: dict, old_block: list) -> bool:
        """The gun-end teleport (GUN_TELE). True if it played."""
        t = self.gun_into()
        if (t is None or t < self.GUN_TELE_FROM or self._gun_tele_at == self._opp_move[1]
                or self.gun_tele_blocked >= max(self.GUN_TELE_BLOCK_MAX, self.gun_tele_hits)):
            return False
        me, opp = self.seen()
        if not me.free or abs(me.z) >= 1 or self.clone_trap(me, opp):
            return False
        self._gun_tele_at = self._opp_move[1]
        self.gun_teles += 1
        macro = self.dodgers[0]
        self.int_log.append(("gun_tele", int(t), round(abs(opp.y - me.y)), 0, macro.name))
        seen = [0, None]          # frames since the press, her first answer: hit or blocked

        def watch(*a, **k):
            r = frame(*a, **k)
            seen[0] += 1
            if seen[1] is None and seen[0] <= self.GUN_TELE_WATCH:
                if self.opponent_in_hitstun():
                    seen[1] = "hit"
                elif self.starter_failed():
                    seen[1] = "blocked"
            return r
        try:
            self._steps(macro, watch, acc, old_block, src="dodge")
        except _Aborted:
            self.release()
        if seen[1] == "blocked":
            self.gun_tele_blocked += 1
        elif seen[1] == "hit":
            self.gun_tele_hits += 1
        return True

    def _proj_dodge(self, frame, acc: dict, old_block: list) -> bool:
        """Teleport through a projectile thrown from range (and the gun-end teleport, GUN_TELE). True if it
        played."""
        if self.GUN_TELE and self.dodgers and not self.far_tele_off() and self._gun_tele(frame, acc, old_block):
            return True
        if not (self.projectile_guard and self.dodgers and self._proj_left > 0
                and self._proj_dodged != self._proj_seq):
            return False
        if self.far_tele_off():                  # 12-18 FAR_TELE_STOP: he blocks them; the projectile guard stays
            self._far_tele_skip(("proj", self._proj_seq))
            return False
        me, opp = self.seen()
        if not me.free:
            return False
        gap = abs(opp.y - me.y)
        if self._proj_who is not None:       # constant speed per move (12-06)
            arrive = projectiles.arrival_frames(self._proj_who[0], self._proj_who[1], gap) - self._proj_t
        else:
            arrive = gap / projectiles.arrival_speed() + self._proj_off - self._proj_t
        if arrive < self.DODGE_FROM:
            return False
        if self._sensory is None:
            self._sensory = self._new_sensory()
        rc = self._sensory.recovery(1 - self.me, self._state.frame)
        busy = rc.left if rc is not None and rc.left is not None and rc.since < 240 else None
        if busy is None or busy < self.DODGE_BUSY:
            return False
        if self.clone_trap(me, opp):       # 12-10: the dodge's teleport would come out in his ice clone
            self.clone_dodge_skips += 1
            return False
        self._proj_dodged = self._proj_seq
        if self._proj_nododge:      # the teleport loses to this one (Jacqui's machine gun): the pick stays
            self.proj_dodge_skips += 1
            return False
        self.proj_dodges += 1
        macro = self.dodgers[0]
        self.int_log.append(("projectile", round(arrive), round(gap), int(busy), macro.name))
        try:
            self._steps(macro, frame, acc, old_block, src="dodge")
        except _Aborted:
            self.release()
        return True

    # -- views ----------------------------------------------------------------
    @property
    def state(self) -> GameState:
        return self._state

    def fighters(self, s: GameState | None = None) -> tuple[Fighter, Fighter]:
        s = s or self._state
        return (s.p1, s.p2) if self.me == 0 else (s.p2, s.p1)

    def patch_meter(self, values: dict) -> None:
        """12-06: MeterMatch writes the meters between decisions (train.py
        on_decision), and the next pick (its meter mask, the observation) is
        made from the row read before that write. A write that took the bot
        below a bar made it pick an EX it could not pay for and the plain move
        came out (worstmm 07:17-08:57: 68 EX spears came out plain after a drop
        at the decision boundary, before any press could land; 46 more stayed
        EX). The game does not move between decisions on a gated copy, so the
        last row with the written meters is what the game holds. values:
        player index (0 = P1) -> the meter written."""
        s = self._state
        if s is None or not values:
            return
        from dataclasses import replace
        p1 = replace(s.p1, meter=float(values[0])) if 0 in values else s.p1
        p2 = replace(s.p2, meter=float(values[1])) if 1 in values else s.p2
        ns = replace(s, p1=p1, p2=p2)
        h = self.feat.hist
        if h and h[-1] is s:
            h[-1] = ns
        self._state = ns
        self.meter_patches += 1
        if self._pick_pending is not None:      # 12-12: the stun pick's view is made from the patched row
            self._pick_virtual = self._virtual_feat(self._pick_pending["left"])

    meter_patches = 0

    def seen(self) -> tuple[Fighter, Fighter]:
        """Me now, and the opponent as of `reaction_delay` frames ago."""
        me, _ = self.fighters()
        _, opp = self.fighters(self.feat.delayed())
        return me, opp

    def facing_right(self, s: GameState | None = None) -> bool:
        me, opp = self.fighters(s)
        return me.y <= opp.y

    @property
    def obs_size(self) -> int:
        return self.feat.size

    def obs(self) -> np.ndarray:
        # 12-12 stun pick: while that pick is being made, the view of the bot's first free row (_virtual_feat)
        f = self._pick_virtual if self._pick_virtual is not None else self.feat
        return f.obs(self._last_macro)

    def free(self) -> bool:
        """The bot is back in neutral (standing or walking) and can act (not
        in a landing recovery, LANDING_LAG: it reads standing there)."""
        me, _ = self.fighters()
        return (me.action >> 8) & 0xFF in (0x00, 0x20) and abs(me.z) < 1 and me.move_hash not in LANDING_LAG

    def in_flight(self) -> bool:
        """A press the bot set has not shown in the state yet: it reaches the
        game net_delay frames after it is set and shows the frame after, and
        until then free() still shows the state from before it (12-05 audit:
        `r` let go while the teleport was on its way and the run after it was
        lost; reflexes fired into a dash just pressed). A dash's second tap
        shows DASH_SHOWS frames after it lands, not one, and a jump up to
        JUMP_SHOWS frames after it lands, until it is seen (_jump_pending)."""
        return (self._mono < self._t_press + self.net_delay + 1
                or self._mono < self._t_dash + self.net_delay + self.DASH_SHOWS
                or self._jump_pending())

    # Jumps (12-05 lab, gated, standing dummy, 2 of 2 each): the first row a
    # jump's state shows, after the up press lands:
    #               straight 0x200E   forward 0x2004   back 0x2006
    #   standing          0                0               1
    #   crouch            -                0               1
    #   walking           -                0 (fwd)         1 (back)
    #   block             1                1               2
    #   crouch-block      2                2               3
    #   after d1 / d3     -                1               2
    # (in the air: 0x2009 / 0x2005 / 0x2007). Out of a block the bot passes
    # through crouch-out (0x0100) and standing first, so it looked free with
    # nothing in flight and its next pick went into the jump (diag4: a back
    # jump out of a crouch-block, then b+2: nothing came out).
    JUMP_STATES = frozenset((0x200E, 0x2009, 0x2004, 0x2005, 0x2006, 0x2007))
    # Forward jump-ins (Step.jump_in): (largest gap at the jump, air attack, press
    # frame counted as Step.air_frame). 12-06 lab sweeps, standing dummy, delay 0
    # (af frames 13-28 x start gaps 100-250): j2 hits at 21-27 from 160 (as a
    # cross-up) and at 17-27 from 240 (in front); from ~180-200 no air attack hits
    # at any frame (the bot passes over his head: j1/j2/j3 at 190 all missed 15-27);
    # j3 hits at 25-28 from 210, 24-27 from 220, 21-27 from 230. "" = no jump
    # j3 hits but knocks him away (7%, no follow-up) and missed from 206/226:
    # j1 at 19-22 from 210, 18-24 from 220 (the route follows it with j1~2 ~
    # spear); from 166-178 j2 at 26 (25 and 27 hit from 170), its j2~f+4
    # string combos where j1~f+4 pushes him away
    # 12-06 reach (lab, standing dummy): j2 at 22 hit from 351-356 (at height
    # ~94), missed from 386 (at 25 it still hit from 392, at height 52) and both
    # missed from 424 on; the whole route (jump_f, delay 3) is a true 43.08 from
    # 280, 321 and 347. Further than JUMP_REACH: no jump (lockhard 12-06: the last
    # row was 9999 and the bot jumped from 348 and 420 and was hit both times)
    JUMP_REACH = 356
    JUMP_IN = {"mid": ((165, "j2", 24), (178, "j2", 26), (202, "", 0),
                       (237, "j1", 21), (JUMP_REACH, "j2", 22))}
    JUMP_SHOWS = 4        # frames past landing a jump is waited for at most (3 measured)
    # Step.a2a (12-06): the reach is checked where he will be on the kick's first
    # active frame (neutral-jump kick start-up 7: contact seen 6 frames after the
    # press shows), and a grounded target only once the bot has been up 18 frames
    # (lab: the neutral-jump kick hit a standing dummy when pressed 20-30 frames in)
    A2A_LEAD = 6
    A2A_GROUND_FROM = 18
    # 12-06 the neutral-jump punch (token a2a110p): contact 10-15 frames after the
    # press shows (lab, a dummy jumping in). On a grounded target (lab njump_lab4,
    # sim delay 3, gaps 97-112; "frame" = frames up when the punch starts = k +
    # net_delay here): a standing dummy was hit from 21 to 28, a crouching one only
    # from 22-23 to 27 (it passes over him before, whiffs at 28); from 22 on it is an
    # overhead (block_req). Aimed at 25 (the middle of the crouch window), never past
    # 26. Any air attack must land by 33 frames up (the neutral jump is 37 frames
    # up): worstmm 12-06, two jump picks' kicks pressed as the bot touched down (its
    # view of itself is a frame old, the press lands net_delay later) came out as
    # standing 3s
    A2A_LEAD_PUNCH = 10
    A2A_GROUND_FROM_PUNCH = 25
    A2A_GROUND_LAST_PUNCH = 27
    A2A_AIR_LAST = 33

    def _jump_pending(self) -> bool:
        """An up press is on its way and its jump has not shown yet (at most
        JUMP_SHOWS frames past the frame it lands)."""
        if self._mono >= self._t_jump + self.net_delay + 1 + self.JUMP_SHOWS:
            return False
        me = self.fighters()[0]
        return not (me.action in self.JUMP_STATES or abs(me.z) >= 1)

    def actionable(self) -> bool:
        """The bot can start something new: standing, crouching, walking or
        holding block (Fighter.free) or running (attacks cancel a run), on the
        ground, with nothing it pressed still on its way. Not in a dash (no
        press cancels one), its own move, a hit reaction, knocked down,
        getting up or in the air: presses there were lost (audit: 62-100%)."""
        me, _ = self.fighters()
        return (me.free or me.action == self.RUN) and abs(me.z) < 1 and not self.in_flight()

    # a fireball run cancel goes fireball -> dash (0x2010, cannot be cancelled)
    # -> run (0x2014); measured on a game copy 12-04
    DASH = 0x2010
    RUN = 0x2014

    # Run stop (12-05 lab, frame-exact): once running (0x2014) only down, an
    # attack, a throw or a special ends the run; nothing pressed, back,
    # forward, block alone and up (no jump comes out) all run on. From a run
    # b,f,1 = Spear, b,f,4 = Takedown, d,b,3 = Teleport, b+3 = b+3 (the button
    # ends it); after a down tap a jump forward or a walk comes out at once,
    # but down then b+3 = Teleport, so only picks that cannot end the run by
    # themselves get the tap.
    RUN_LEAD = 4          # frames of directions alone before a button that still count (b2 f2 f+1)

    @staticmethod
    def _ends_run(steps) -> bool:
        """steps' first inputs end a run by themselves: an attack, throw or
        X-ray button or down within RUN_LEAD frames of directions alone, a
        guard (crouching block), or a run of its own (forward + block: runs
        on, as picked). A wait, walk, jump, dash or standing block runs on."""
        if any(st.fwd and int(st.buttons) & int(Btn.BLOCK) for st in steps[:6]):
            return True
        stop = Env.ATTACK_BTNS | int(Btn.THROW) | int(Btn.STANCE)
        lead = 0
        for st in steps:
            if st.choice:
                return all(Env._ends_run(c) for c in st.choice)
            if st.best:
                return all(Env._ends_run(alt) for _, alt in st.best)
            if st.guard or st.down or int(st.buttons) & stop:
                return True
            if st.up or st.fwd or st.back or st.buttons:
                lead += st.frames
                if lead > Env.RUN_LEAD:
                    return False
                continue
            if st.frames > 0 and not (st.until_hit or st.now_hit or st.until_getup or st.until_block
                                      or st.until_ready or st.until_free or st.if_near or st.if_down):
                return False         # nothing pressed: the run goes on meanwhile
        return False

    def stop_run(self, frame) -> None:
        """Tap down until the bot is out of a run (12-04: down stops it the
        next frame, ~30 units of slide; nothing pressed, a run goes on by
        itself until stamina is 0, and back or block do not stop it)."""
        for _ in range(4):
            me, _ = self.fighters()
            if me.action != self.RUN:
                return
            frame(Dir.DOWN, 0)

    # The bot's teleport (12-05, diag7-diag10, tools/tele_lab.py): the game AI's record of it
    # assumes a fixed length (free 35 frames from its start on a hit, 64 on block, 53 on a whiff;
    # exact in the lab against a still dummy, standing, blocking, jumping or cornered). In the runs
    # (plain teleports that ended free): hits 1,290 at 35, but 3 against Reptile made contact
    # 30-32 frames in and were free 14-15 frames after it, and one on an armored Jason (no
    # hitstun) took 65; whiffs 125 at 53, but 2 against Reptile took 80; blocked 12 of 12 at 64.
    # 7 of about 1,600 teleports had the next press let go by the record, landing in the recovery
    # and lost (12 presses: R_tele's 2,1 three times, picks after a whiff). So after a teleport
    # hit the bot counts from the contact it saw, and a teleport with no contact seen (whiff,
    # block, armor) is waited out to free(). Blocked ones matched the record here, but none
    # against Reptile, whose teleports run about 10 frames late, was seen; the wait costs them
    # 2 frames. The EX teleport matched its record (no press lost) and is left.
    TELE_HIT_FREE = 14
    _tele_cache: dict = {}
    _p2_cache: dict = {}
    # 12-12 (docs/PARTNERS.md): this Env plays player 2 on a copy's second pad (the practice partner, train.py
    # --follow), which reads special motions differently: they are played as actions.second_pad_frames rolls them
    second_pad = False

    def _p2_plan(self, steps) -> tuple:
        """actions.second_pad_frames(steps), cached per steps tuple."""
        key = id(steps)
        got = self._p2_cache.get(key)
        if got is None or got[0] is not steps:
            got = (steps, second_pad_frames(steps))
            self._p2_cache[key] = got
        return got[1]

    def _teleport_hashes(self, name: str) -> frozenset:
        hs = Env._tele_cache.get(name)
        if hs is None:
            hs = frozenset(h for h, m in movedata._hashes(name).items() if m.get("key") == "SC_Teleport")
            Env._tele_cache[name] = hs
        return hs

    _air_cache: dict = {}

    def _air_attack(self, f) -> bool:
        """f is in a jump attack (AIR_ATTACK*, UP_AIR_ATTACK*: lands into a
        landing recovery unless it hit, LANDING_LAG)."""
        hs = Env._air_cache.get(f.name)
        if hs is None:
            try:
                hs = frozenset(h for h, m in movedata._hashes(f.name).items()
                               if (m.get("key") or m.get("func") or "").startswith(("AIR_ATTACK", "UP_AIR_ATTACK")))
            except Exception:
                hs = frozenset()
            Env._air_cache[f.name] = hs
        return f.move_hash in hs

    def _free_in(self) -> int | None:
        """Frames until the bot can act again, None when unknown. In an
        attack: the game AI's record of the bot's own latest attack
        (sensory.recovery: breakout - ticks since it started), used only if
        that record began after the move the bot is in now did (the record
        is keyed by the props hash, not Fighter.move_hash, so the start tick
        is the check). In the air: frames to landing (sensory.land_in), or
        the attack's frames left if that is more."""
        me, _ = self.fighters()
        kind = (me.action >> 8) & 0xFF
        airborne = abs(me.z) >= 1
        if not airborne and me.move_hash in LANDING_LAG:
            # 12-06 a landing recovery (LANDING_LAG): its frames left after the row
            # seen now, counted from its first row (after a hit it ends sooner, and
            # free() shows that)
            n = LANDING_LAG[me.move_hash]
            if n is None:
                return None
            return max(0, n - 1 - (self._mono - self._my_move_mono))
        if not airborne and kind in (0x00, 0x20):
            return 0
        if airborne and kind in (0x52, 0x53) and self._air_attack(me):
            # 12-06 an air attack lands into a landing recovery unless it hit (8-10
            # frames, LANDING_LAG): no early press at the landing, wait for free()
            return None
        if kind not in (0x52, 0x53, 0x20):
            return None
        if self._sensory is None:
            self._sensory = self._new_sensory()
        left = 0
        if kind in (0x52, 0x53):
            rc = self._sensory.recovery(self.me, self._state.frame)
            if rc is None or rc.left is None or rc.started + 2 < self._my_move_at:
                return None        # no record of the move it is in (e.g. Flame Aura): wait for free()
            left = rc.left
            if me.move_hash in self._teleport_hashes(me.name):
                c = self._contact
                if (rc.reached != RESULT_HIT or c is None or c[1] != me.move_hash
                        or c[0] < self._my_move_mono):
                    return None    # a teleport that whiffed, was blocked or traded: wait for free()
                left = max(left, c[0] + self.TELE_HIT_FREE - self._mono)
        if not airborne:
            return left
        land = self._sensory.land_in(self.me)
        if land is None:
            return None
        return max(round(land), left)

    # hit reactions a combo cannot continue from (scripted 12-02, the dummy
    # hit by known moves): 0x460D lying knocked down (after b+2, d+2, f+2,
    # takedown, throw), 0x4610 held in a grab (throw, takedown). Juggles are
    # 0x4600 with the airborne flag and stay comboable; 0x4609 is spear stun.
    NOT_COMBOABLE = (0x0D, 0x10)

    def _comboable(self, f) -> bool:
        return (f.action >> 8) & 0xFF == 0x46 and f.action & 0xFF not in self.NOT_COMBOABLE

    def opponent_in_hitstun(self) -> bool:
        """What a hit-confirm looks at: the opponent as the bot may see them
        (reaction delay applies), in a hit reaction (action kind 0x46) that a
        combo can continue from, on two frames running. A blocked attack can
        show 0x4600 for exactly one frame before the blockstun (seen 12-02 on
        a blocked 1, d+4 and b+1, with chip damage), which would fool a
        one-frame check.
        One frame is enough when the game's own can-block flag is off on it
        (Fighter.can_block False; 12-06 flag lab, 16 starters, dummy blocking
        standing and crouching: that one 0x4600 frame had the flag ON in all
        32 blocked cases; the first frame of a hit had it OFF for 1, 2, 3, 4,
        b+1, b+3, f+4, f+3, 1,1, 2,1, 1,2; the lows d+1 / d+3 / d+4 and b+2 /
        f+2 keep it on there, so they still take two frames). The frame
        matters: b+1's cancel window ends 4 frames after contact (b1 lab:
        0 of 7 held b+1 ~ spear confirms threw the spear); a button set the
        frame after contact lands at +4 with delay 3, one set a frame later
        at +5 (CANCEL_WINDOW). A flag read that failed (None) = two frames."""
        h = self.feat.hist
        d = self.reaction_delay
        if len(h) < d + 1:
            return False
        a = self.fighters(h[-1 - d])[1]
        if not self._comboable(a):
            return False
        if a.can_block is False:
            return True
        if len(h) < d + 2:
            return False
        return self._comboable(self.fighters(h[-2 - d])[1])

    throw_escape = True
    # Tested 12-02 in a local versus, a second pad throwing the bot (plain
    # throw TH and forward throw F+TH, 4 each per variant): 1+2 escaped every
    # F+TH and no TH; 1 alone escaped TH only; 1-then-2 escaped TH only and
    # 2-then-1 F+TH only, so the first button decides. The right button
    # escaped 22 of 22, pressed anywhere from grab frame 2 to 12.
    # ESCAPE_SEQ None = pick 1 or 2 from the grab (escape_button); a tuple =
    # fixed buttons per frame (tests).
    ESCAPE_SEQ = None
    THROW_PLAIN, THROW_FORWARD = 0x40000006, 0x40000007   # Fighter.reaction
    # On the first grabbed frame the field can still hold the previous
    # throw's value (2 of 5 in the 12-02 check), so it is read on grab frame
    # 3, well inside the 12+ frame window
    ESCAPE_READ_FRAME = 3
    _thrown_frames = 0
    _escape_btn = 0
    throws_seen = 0
    throws_escaped = 0
    unknown_reactions: set = set()

    # Which throw it is, from the thrower's move hash on the first grab
    # frame (12-03 evening, a read-only watch of the training copies, 46
    # grabs): the AI's throws start with hash fb5f2494 (both kinds) and turn
    # into d78d242f or be213703 by the first grab frame, the same for a
    # Scorpion or a Sub-Zero thrower. Button 1 escaped every d78d242f throw
    # when the bot was not in an attack (4 of 4) and no be213703 throw (0 of
    # ~20, from wake-up, blocking, dashing too): d78d242f is the back throw
    # (1/3 escape it), be213703 the front throw (2/4). The bot's reaction
    # field (below) held something else on most AI throws, so the bot pressed
    # 1 by default and lost every front throw. Grabs with any other hash are
    # not throws (Sub-Zero's b+4,2 string ends in one, 'attack4towards_2_
    # throw') and are not counted.
    THROW_BACK_HASH, THROW_FRONT_HASH = 0xD78D242F, 0xBE213703
    # 12-16 throw guard (THROW_GUARD, train.py --throw-guard): online 12-04 to 12-16 his throw start-ups (hash
    # fb5f2494 in class 0x52, 10 frames before the grab) met a bot that was not in an attack or a jump 372 times. When
    # the bot pressed no attack button during the start-up it escaped 52% and was thrown 34%; when it pressed one,
    # 21% and 61%, and those presses never stuffed the throw (0 of 154; tools/analysis/throw_startup.py). So a new
    # attack press of a free bot while his throw start-up is seen is held back, block held, until the start-up is
    # over: the grab then meets a bot with no button pressed, which escapes it; after a whiffed throw the press goes.
    THROW_GUARD = False
    THROW_START_HASH = 0xFB5F2494
    THROW_GUARD_MAX = 14          # frames at most (his start-up is 10)
    throw_guards = 0
    throw_guard_frames = 0
    # 12-16 escape timing (ESCAPE_AT, train.py --escape-at): the escape press went in on held frame 3 of the bot's own
    # count (ESCAPE_READ_FRAME). The thrower's hash names the throw on the first held frame (411 of 420 online throws),
    # and the 12-02 test escaped with the press from frame 2 to 12. ESCAPE_AT < 3 presses that much sooner when the
    # hash names the throw (online the bot escaped 52% of the throws it met idle, the copies 82%); the field read
    # (no hash) keeps frame 3. Frames 0 and 1 are untested: the throw tormentor measures them (--torment-only throws).
    ESCAPE_AT = 3
    _grab_kind = ""
    _pre_grab = (0, 0)
    throw_log: list = []

    def his_throw_startup(self) -> bool:
        """He is in a throw's start-up (THROW_GUARD): class 0x52 with the throw's opening hash, as seen."""
        _, opp = self.seen()
        return (opp.action >> 8) & 0xFF == 0x52 and (opp.move_hash & 0xFFFFFFFF) == self.THROW_START_HASH

    def grab_kind(self) -> str:
        """'back' / 'front' from the thrower's move hash, '' if neither."""
        _, opp = self.seen()
        return {self.THROW_BACK_HASH: "back", self.THROW_FRONT_HASH: "front"}.get(opp.move_hash, "")

    def escape_button(self, final: bool = False) -> int:
        """1 for a back throw, 2 for a front throw: from the thrower's move
        hash (grab_kind, read on the first grab frames), else from the bot's
        own obj + 0x11E8 (the 12-02 test: constant over 5+ throws of each
        kind from a second pad; the AI's throws mostly show other values).
        0 = not known yet (wait; the window is 12+ frames)."""
        if self._grab_kind == "back":
            return int(Btn.FP)
        if self._grab_kind == "front":
            return int(Btn.BP)
        me, _ = self.fighters()
        if me.reaction == self.THROW_PLAIN:
            return int(Btn.FP)
        if me.reaction == self.THROW_FORWARD:
            return int(Btn.BP)
        if final:
            self.unknown_reactions.add(me.reaction)
            return int(Btn.FP)
        return 0

    def being_thrown(self) -> bool:
        """The thrower is in 0x12xx (after 10 frames of 0x5200 start-up) and
        the victim in a hit state (0x4610 while held) - scripted 12-02 (the
        bot threw the dummy; a second pad threw the bot). The takedown also
        holds its victim in 0x4610, but its user is in 0x52 (a special), so
        it is not mistaken for a throw. (The +0x20000 flag I used first marks
        the side knocked off by a breaker, not a throw.)"""
        me, _ = self.fighters()
        _, opp = self.seen()
        return (opp.action >> 8) & 0xFF == 0x12 and (me.action >> 8) & 0xFF == 0x46

    def starter_failed(self) -> bool:
        """During a hit-confirm: the opponent is in blockstun, so it blocked
        and no combo is coming. (Not 'the opponent is attacking': a teleport
        or spear is meant to hit it in the middle of its own attack.)"""
        _, opp = self.seen()
        return (opp.action >> 8) & 0xFF in (0x4A, 0x4B)

    # A move ends only when the bot can act again. While it is being hit (but
    # not knocked down), in blockstun or being thrown nothing it picks can
    # come out, yet in the 12-02 runs 55% of all decisions were taken in
    # those states (about 20 per combo), which spread the blame for walking
    # into a combo over the blind choices inside it. Now the move that got
    # hit keeps guarding until the bot is free and owns the whole combo.
    wait_out_stun = True
    # every hit reaction (kind 0x46) except lying knocked down (0x0D), which
    # stays a decision point for wake-up options; getting up shows as 0x6202
    # then 0x2003 (scripted 12-02) and is not a hit state. Subs 0x04, 0x05,
    # 0x11 only appeared in Sub-Zero fights, meaning unknown.
    KNOCKED_DOWN = 0x0D
    # Breaker (SuperCombo, MKX Defense): forward + block while being hit by a
    # combo, 2 meter stocks; measured 12-02 it also empties the stamina bar
    # (100 -> 0), so it waits for a full one. The rule (12-02): only
    # when trapped and getting hammered - cornered with 15%+ of the combo
    # taken - or when its life cannot afford a combo.
    breaker = True
    BREAK_METER = 2.0 / 3.0 - 1e-3
    BREAK_STAMINA = 99.0
    WALL = 1300.0            # |y| where fighters pile up at the walls (Training Room,
                             # 12-02 runs; other stages not measured)
    CORNER = 60.0            # back to the wall within this = cornered
    BREAK_CORNER_TAKEN = 0.15
    # "can't afford a combo": life at or below what this opponent's combos
    # do - the 75th percentile of the combos the bot has taken this session
    # (so 1 in 4 of them would finish it), once 20 are in. Until then 0.15,
    # which is that figure for Hard AI Grandmaster Sub-Zero (3,971 combos in
    # the 12-02 runs: median 11%, 75th 15%, 90th 19%); heavier hitters
    # (e.g. a max-difficulty Hellfire Scorpion) raise it by themselves.
    BREAK_LOW_LIFE = 0.15
    LOW_LIFE_PCT = 75

    def low_life_line(self) -> float:
        if len(self.combo_hist) < 20:
            return self.BREAK_LOW_LIFE
        return float(np.percentile(self.combo_hist, self.LOW_LIFE_PCT))

    def helpless(self) -> bool:
        me, _ = self.fighters()
        k = (me.action >> 8) & 0xFF
        if k in (0x4A, 0x4B) or self.being_thrown():
            return True
        return k == 0x46 and me.action & 0xFF != self.KNOCKED_DOWN

    def can_break(self) -> bool:
        me, _ = self.fighters()
        return (self.breaker and (me.action >> 8) & 0xFF == 0x46
                and me.meter >= self.BREAK_METER and me.stamina >= self.BREAK_STAMINA)

    def cornered(self) -> bool:
        me, opp = self.fighters()
        back_to_wall = (me.y > 0 and opp.y < me.y) or (me.y < 0 and opp.y > me.y)
        return back_to_wall and abs(me.y) >= self.WALL - self.CORNER

    def want_break(self) -> bool:
        if self.combo_taken <= 0 or not self.can_break():
            return False
        me, _ = self.fighters()
        return ((self.cornered() and self.combo_taken >= self.BREAK_CORNER_TAKEN)
                or me.life <= self.low_life_line())

    REFLEX_RANGE = 360.0   # gap within which a starting attack is blocked on reflex

    def attack_coming(self) -> bool:
        """The opponent (as the bot may see it) is in an attack within reach;
        passive moves (wait, walk, crouch) guard while this holds."""
        me, opp = self.seen()
        if ((opp.action >> 8) & 0xFF in (0x52, 0x53) and abs(opp.y - me.y) < self.REFLEX_RANGE
                and not self.free_move(opp)):      # 12-06: not a move that cannot hit (FREE_MOVES)
            return True
        if self.projectile_out():
            self.projectile_guards += 1
            return True
        if self.effect_due():
            return True               # 12-16: an effect overhead of his is out (EFFECT_GUARD)
        return False

    _overheads: dict = {}
    _table_levels: dict = {}     # (name, move hash) -> the move table's level is overhead (12-10)

    LOW_AIR_CROUCH = False     # 12-11, train.py --low-air-crouch (overhead_threat)
    # 12-16 late overheads (Ninjutsu Scorpion's sword spam beat the bot every time: it kept
    # crouch-blocking). Online since 12-06 Ninjutsu Scorpion's f+2 (SC_ATTACK2TOWARDS_TRAIT1) was his
    # most used move (61 of 276) and hit 61%: his label (block_req) read mid for its first 17-19 frames online and
    # overhead only 2-4 before contact, so the guard crouched and stood too late (5 of 5 such hits; the copies see the
    # label from its first frame). LATE_OVERHEAD (train.py --late-overhead on): stand from the first frame of every move
    # the recordings saw labelled overhead and never low (data/moves/late_overheads.json, tools/build_late_overheads.py).
    LATE_OVERHEAD = False
    LATE_OVERHEAD_FILE = "late_overheads.json"
    _late_oh: dict = {}          # base character -> set of move hashes

    def _late_overhead(self, opp) -> bool:
        if not self.LATE_OVERHEAD or not getattr(opp, "move_hash", 0) or not getattr(opp, "name", ""):
            return False
        base = opp.name[:-1] + "a" if opp.name.startswith("char_") else opp.name
        s = Env._late_oh.get(base)
        if s is None:
            s = set()
            try:
                import json
                from pathlib import Path
                p = Path(__file__).resolve().parents[1] / "data" / "moves" / self.LATE_OVERHEAD_FILE
                s = {int(h, 16) for h in json.loads(p.read_text()).get(base, {})}
            except Exception:
                s = set()
            Env._late_oh[base] = s
        return (int(opp.move_hash) & 0xFFFFFFFF) in s

    # String guard (12-16, train.py --string-guard). Inside his strings the next hit's label shows only a few
    # frames before it lands: Ninjutsu's b+3,2,f+2 shows overhead 2-4 frames before contact (the bot, crouch-
    # blocking the b+3,2, let go of down 1 frame before the hit and was hit: copies 247 of 264 f+2s on a
    # blocking bot, online 15 of 21). A stance change during blockstun takes effect for the next hit when it
    # comes 3+ frames before it (12-16: crouch blockstun, down let go, the next hit blocked standing). So while
    # the bot blocks his move A, its stance for A's next move comes from what followed A in the recordings
    # (tools/build_string_guard.py -> data/moves/string_guard.json): A's next moves that showed at most
    # FAST_LEAD frames before contact ("fast") decide. Stand when fast overheads are at least SG_SHARE of the
    # blocked A's and fast lows at most SG_LOW_RATIO of them; crouch when fast lows dominate the same way;
    # otherwise no say (the label rules decide, as before).
    STRING_GUARD = False
    STRING_GUARD_FILE = "string_guard.json"
    SG_MIN_N = 6                 # blocked A's needed before the table has a say
    SG_SHARE = 0.12              # fast overheads (or lows) per blocked A
    SG_LOW_RATIO = 0.25          # the other height's fast share must stay under this fraction of it
    string_stands = 0            # frames the string guard stood the bot up (curve counter)
    string_crouches = 0
    _sg_tab: dict = {}           # (base, trait) -> {A hash: True stand / False crouch}

    def _sg_decide(self, nodes: list) -> bool | None:
        n = sum(int(v.get("n", 0)) for v in nodes)
        if n < self.SG_MIN_N:
            return None
        ov = lo = 0
        for v in nodes:
            for c in v.get("cont", {}).values():
                if c[1] == "overhead":
                    ov += int(c[3])
                elif c[1] == "low":
                    lo += int(c[3])
        if ov >= self.SG_SHARE * n and lo <= self.SG_LOW_RATIO * ov:
            return True
        if lo >= self.SG_SHARE * n and ov <= self.SG_LOW_RATIO * lo:
            return False
        return None

    def _sg_load(self, base: str, trait: str | None) -> dict:
        k = (base, trait or "*")
        tab = Env._sg_tab.get(k)
        if tab is not None:
            return tab
        tab = {}
        try:
            import json
            from pathlib import Path
            p = Path(__file__).resolve().parents[1] / "data" / "moves" / self.STRING_GUARD_FILE
            ch = json.loads(p.read_text()).get(base, {})
            per: dict = {}
            for t, nodes in ch.items():
                if trait and t != trait:
                    continue
                for h, v in nodes.items():
                    per.setdefault(int(h, 16), []).append(v)
            for h, vs in per.items():
                d = self._sg_decide(vs)
                if d is not None:
                    tab[h] = d
        except Exception:
            tab = {}
        Env._sg_tab[k] = tab
        return tab

    def _string_stance(self, me, opp) -> bool | None:
        """String guard: True stand / False crouch while the bot blocks his move A, None = no say."""
        if not self.STRING_GUARD or (me.action >> 8) & 0xFF not in (0x4A, 0x4B) or opp.phase != 3:
            return None                  # only in A's recovery: A's own hits are over (its labels rule before)
        h = int(getattr(opp, "move_hash", 0) or 0) & 0xFFFFFFFF
        name = getattr(opp, "name", "") or ""
        if not h or not name:
            return None
        base = name[:-1] + "a" if name.startswith("char_") else name
        try:
            trait = self._opp_trait_now(name)
        except Exception:
            trait = None
        d = self._sg_load(base, trait).get(h)
        if d is None and trait:
            d = self._sg_load(base, None).get(h)
        if d is True:
            self.string_stands += 1
        elif d is False:
            self.string_crouches += 1
        return d
    # 12-11 (THROW_HOLD, train.py --throw-hold): the press guard treats a throw's start-up like any
    # attack: our press is held (guard, then the throw escape) when his grab comes before our first
    # hit. Online since 12-05, the bot's picks pressed into a visible throw start-up (133): grabbed
    # 78%, escaped 10 of 104; the free bot that pressed nothing (51): grabbed 65%, escaped 15 of 33
    # (45%). Any attack button pressed in the 12 rows before the grab: 16 of 128 escaped, none: 42
    # of 82 (thrower's 0x12 run under 100 frames = escaped).
    THROW_HOLD = False
    throw_holds = 0
    _throw_hold_seen = None
    # 12-16 (ARMOR_GUARD, train.py --armor-guard): his armored EX specials go through the bot's hit, so the press
    # guard's "our hit lands first" does not hold for them: block instead (no interrupt either). Online
    # 12-05..12-16, his EX specials started while the bot was free or blocking and the bot then pressed an attack
    # within 30 frames: 179, his move hit 41% (5.7 bars) and was stuffed 24%; where the bot pressed nothing: 503,
    # hit 11%. Online his EX specials that met the bot's attack start-up hit 67.5% (302, 17.9 bars), stuffed 16%;
    # the other specials 28%, stuffed 40%. The armored set (data/moves/armored_ex.json, keyed 'base char|move
    # function'): EX specials stuffed under 10% of the times the bot pressed into them (6+ uses, online since 12-05
    # and the copies since 12-15), and Johnny Cage's Shadow Dropkick (12-16).
    ARMOR_GUARD = False
    ARMOR_FILE = "armored_ex.json"
    armor_guards = 0
    _armor_seen = None
    _armor_now = False
    _armored_set: set | None = None

    def _armored(self, opp) -> bool:
        if not self.ARMOR_GUARD or not getattr(opp, "name", ""):
            return False
        if Env._armored_set is None:
            try:
                import json
                from pathlib import Path
                p = Path(__file__).resolve().parents[1] / "data" / "moves" / self.ARMOR_FILE
                Env._armored_set = {k for k in json.loads(p.read_text()) if "|" in k}
            except Exception:
                Env._armored_set = set()
        e = movedata.by_hash(opp.name, int(opp.move_hash) & 0xFFFFFFFF) if opp.move_hash else None
        base = opp.name[:-1] + "a" if opp.name.startswith("char_") else opp.name
        return bool(e) and f"{base}|{e.get('func', '')}" in Env._armored_set

    def _low_now(self, opp) -> bool:
        """12-11: his current hit is a low: the game's label (block_req), or the move
        table's level for his move when the label says nothing ('none' or unknown)."""
        if self.read_block_height and opp.block_req >= 0:
            bn = block_name(opp.block_req)
            if bn == "low":
                return True
            if bn not in ("none", ""):
                return False
        h = int(getattr(opp, "move_hash", 0) or 0)
        if not h:
            return False
        if self.AIR_LOW and (opp.name or "").startswith("char_") and \
                (h & 0xFFFFFFFF) in self._air_low_set(opp.name[:-1] + "a"):
            self.air_low_calls += 1
            return True               # 12-16: a low from the air with no label and no table height (AIR_LOW)
        key = ("low", opp.name, h)
        if key not in self._table_levels:
            try:
                self._table_levels[key] = movedata._hashes(opp.name).get(h, {}).get("level") == "low"
            except Exception:
                self._table_levels[key] = False
        return self._table_levels[key]

    # 12-16 AIR_LOW (train.py --air-low on): lows thrown from the air whose label reads none up to the contact and that
    # the move table has no height for (data/moves/air_lows.json). Jacqui's Air Ground Smash (d,d,4 in the air): she
    # drops from z ~230 and hits low as she lands, ~32 frames after the move's first frame. Without a height the air
    # rule stood the guard until she landed (+27); the crouch showed at +30, the hit came at +32. Tormentor 12-16 with
    # the block held throughout (the wait guard on): blocked 29, hit 3 (EX 16 / 0), every block a crouch block. With
    # the table LOW_AIR_CROUCH crouches from her move's first frame.
    AIR_LOW = False
    AIR_LOW_FILE = "air_lows.json"
    _air_low_tab: dict = {}      # base char -> set of move hashes
    air_low_calls = 0            # _low_now answers the table gave (curve counter)

    def _air_low_set(self, base: str) -> set:
        tab = Env._air_low_tab.get(base)
        if tab is None:
            tab = set()
            try:
                import json
                from pathlib import Path
                p = Path(__file__).resolve().parents[1] / "data" / "moves" / self.AIR_LOW_FILE
                tab = {int(h, 16) for h in json.loads(p.read_text()).get(base, {})}
            except Exception:
                tab = set()
            Env._air_low_tab[base] = tab
        return tab

    # Effect overheads (12-16: Johnny Cage's Stunt Double EX overhead kept hitting the bot). Some hits come from
    # an object his move leaves behind, not from his body, so his label (block_req) says nothing when they land and
    # the stance rules crouch. Measured on every recording with a guarding bot (online, copies, tormentor; contacts
    # by frames from his move's first frame): Stunt Double Johnny Cage's EX Rising Elbow (both Mimic versions) is
    # blocked crouching at 20-24 (his own elbow), then his shadow's elbow lands at 50-54, after his move has ended:
    # crouch guard hit 27 of 27, stand guard blocked 3 of 3 (the plain versions' shadow, at 45-49, was blocked
    # crouching 8 of 8). Tremor's Rock Shower and its EX land at 65-74: crouch guard hit 15, stand guard blocked 14,
    # often after his move ended (the projectile guard tracks them only from 150 out). EFFECT_GUARD (train.py
    # --effect-guard on): from the first frame of a move in data/moves/effect_overheads.json to its "until" frame,
    # the guard stands (overhead_threat) and passive moves guard (attack_coming), unless his live label is low.
    EFFECT_GUARD = False
    EFFECT_FILE = "effect_overheads.json"
    _eff_tab: dict = {}          # base char -> {move hash: until (frames from its first frame)}
    _eff_seen_h = 0              # his move hash last looked at
    _eff_t0 = 0                  # self._mono at the first frame of the effect move tracked now
    _eff_until = 0               # ... and its window (0: none)
    effect_moves = 0             # effect moves seen (curve counter)
    effect_stands = 0            # overhead_threat calls the effect guard stood the bot up in

    def _effect_table(self, base: str) -> dict:
        tab = Env._eff_tab.get(base)
        if tab is None:
            tab = {}
            try:
                import json
                from pathlib import Path
                p = Path(__file__).resolve().parents[1] / "data" / "moves" / self.EFFECT_FILE
                for h, v in json.loads(p.read_text()).get(base, {}).items():
                    tab[int(h, 16)] = int(v.get("until", 0))
            except Exception:
                tab = {}
            Env._eff_tab[base] = tab
        return tab

    def _track_effect(self) -> None:
        _, opp = self.seen()
        h = int(getattr(opp, "move_hash", 0) or 0) & 0xFFFFFFFF
        if h == self._eff_seen_h:
            return
        self._eff_seen_h = h
        name = getattr(opp, "name", "") or ""
        if not h or not name.startswith("char_"):
            return
        until = self._effect_table(name[:-1] + "a").get(h, 0)
        if until > 0:
            self._eff_t0, self._eff_until = self._mono, until
            self.effect_moves += 1

    def effect_due(self) -> bool:
        """An effect overhead of his may be about to land (EFFECT_GUARD, data/moves/effect_overheads.json)."""
        return bool(self.EFFECT_GUARD and self._eff_until and self._mono - self._eff_t0 <= self._eff_until)

    # Rush guard (12-16: the bot did not react to moves rushing toward it, e.g. Ninjutsu's teleports). The press
    # guard times his attack by the game's own start-up record and is off beyond REFLEX_RANGE (360), so against moves
    # that cover ground it let the bot's attack go. Online runs since 12-05 + the 6,000 newest copy runs (Hamilton
    # rush_press.py, every use of a move that reached the bot from 300+ away): the bot started an attack 4+ frames into
    # Scorpion's Teleport 1,084 times and was hit 93% (it hit him first 7%), into the EX one 584 times, hit 97%; when it
    # held instead (free, no attack) it blocked 81% and 70%. data/moves/rush_guard.json keeps the moves where a press
    # was hit 60%+ of the time and at least twice as often as it hit him first, while holding blocked 60%+ (30+ presses,
    # 10+ holds): 13 moves (Scorpion's teleports, Cassie's EX Fly Kick and b+1, Jacqui's Machine Gun, Goro's EX low
    # blade, Takeda's d+3, D'Vorah's d+1 and d+3, ...); "until" is the 90th percentile of his start-to-contact frames
    # + 4. Moves the bot's press beats stay out (Ermac's teleport: pressed 311, it hit him first 79%). RUSH_GUARD
    # (train.py --rush-guard on): from the frame his move shows until its "until" frame, while he is in its start-up
    # or active part, the press guard blocks the bot's attack pick out (no interrupt).
    RUSH_GUARD = False
    RUSH_FILE = "rush_guard.json"
    RUSH_SEEN = 1                # frames his move must have been out
    _rush_tab: dict = {}         # base char -> {move hash: until (frames from its first frame)}
    _rush_seen = None            # (his move hash, _mono it started) last counted
    rush_guards = 0              # his rush moves the press guard blocked a pick out for (curve counter)

    def _rush_table(self, base: str) -> dict:
        tab = Env._rush_tab.get(base)
        if tab is None:
            tab = {}
            try:
                import json
                from pathlib import Path
                p = Path(__file__).resolve().parents[1] / "data" / "moves" / self.RUSH_FILE
                for h, v in json.loads(p.read_text()).get(base, {}).items():
                    tab[int(h, 16)] = int(v.get("until", 0))
            except Exception:
                tab = {}
            Env._rush_tab[base] = tab
        return tab

    def rush_due(self) -> bool:
        """His seen move is one the bot's attacks lose to while it comes (RUSH_GUARD), within its window."""
        if not self.RUSH_GUARD:
            return False
        _, opp = self.seen()
        h = int(getattr(opp, "move_hash", 0) or 0) & 0xFFFFFFFF
        name = getattr(opp, "name", "") or ""
        if not h or not name.startswith("char_") or (self._opp_move[0] & 0xFFFFFFFF) != h:
            return False
        until = self._rush_table(name[:-1] + "a").get(h, 0)
        if until <= 0:
            return False
        if not self.RUSH_SEEN <= self._mono - self._opp_move[1] <= until:
            return False
        return (opp.action >> 8) & 0xFF in (0x52, 0x53) and opp.phase != 3

    def _table_overhead(self, opp) -> bool:
        """12-10: Inferno Scorpion's Minion Drop hit the
        crouch-blocking bot 9 times in one round, 9% each: the game labels the move
        'none' through its start-up (the minion is a projectile), so the guard never
        stood. The move table's level for his current move (by hash) says overhead."""
        h = int(getattr(opp, "move_hash", 0) or 0)
        if not h:
            return False
        key = (opp.name, h)
        if key not in self._table_levels:
            try:
                self._table_levels[key] = movedata._hashes(opp.name).get(h, {}).get("level") == "overhead"
            except Exception:
                self._table_levels[key] = False
        return self._table_levels[key]

    # stand for overheads read from the game's own attack data (Fighter.
    # block_req); False = only jump-ins and the move table's overhead
    # starters, as before 12-03
    read_block_height = True

    # Jump-in rule (12-09, PolicyBot.JUMPIN_RULE, train.py --jumpin-rule on). He comes
    # in through the air: his own forward-jump arc (0x2004 on take-off, 0x2005 later
    # in it; back jumps are 0x2006 / 0x2007) or an attack in the air, within
    # JUMPIN_GAP (Kung Lao's dive kicks started 160-321 out), not in a hit reaction,
    # with the bot on the ground. jumpin_stand: the guard stands while he is in the
    # air near, whatever his state (air attacks cannot be lows; a dive kick can show
    # as an attack only 1-3 frames before it lands, under the 3 frames an online
    # stance change takes: two dive kicks hit the crouching guard, dive3.py).
    JUMPIN_GAP = 330.0
    jumpin_stand = False

    def jumpin_threat(self, gap: float | None = None) -> bool:
        me, opp = self.seen()
        if opp.z <= 1 or abs(me.z) >= 1:
            return False
        k = (int(opp.action) >> 8) & 0xFF
        if not (int(opp.action) in (0x2004, 0x2005) or (k in (0x52, 0x53) and opp.z > 20)):
            return False
        return abs(me.y - opp.y) <= (self.JUMPIN_GAP if gap is None else gap)

    def overhead_threat(self) -> bool:
        """An attack that hits crouching blockers is coming: the opponent is
        attacking in the air (jump-ins; air attacks cannot be lows, so standing
        blocks all of them), or the hit its attack is about to throw is an
        overhead. That comes from the game's AttackProps (Fighter.block_req),
        written on each hit's first start-up frame, so overheads inside strings
        and overhead specials count too. When the props cannot be read it falls
        back to the move table, which knows only starters (PlayerInfo + 0x228
        names the normal from its first frame; strings keep the starter's id)."""
        me, opp = self.seen()
        if self.effect_due() and not self._low_now(opp):
            self.effect_stands += 1
            return True               # 12-16: an effect overhead of his is out (EFFECT_GUARD)
        # 12-11 (LOW_AIR_CROUCH): an attack the game labels low keeps the crouch however high he is.
        # Nomad's slide leaps (his z reaches 43) and both stand rules below took it for an air attack:
        # online since 12-05, 75 slides, every crouching block held (8 of 8, 2.3% chip) and every
        # standing block was hit (9 of 9, ~10.7% each); 7 of the 14 that hit the free bot were it
        # standing up out of a crouch-block 2-5 frames before contact. Every move seen above 20 and
        # low (all online runs + 1 in 10 others): Nomad's slides, Tanya's drills and splits, Kenshi's
        # Demon Beam, Predator's air trap EX; no jump attack.
        low_air = (self.LOW_AIR_CROUCH and opp.z > 20 and (opp.action >> 8) & 0xFF in (0x52, 0x53)
                   and self._low_now(opp))
        if (self.jumpin_stand and opp.z > 20 and (int(opp.action) >> 8) & 0xFF in (0x20, 0x52, 0x53)
                and abs(me.z) < 1 and abs(me.y - opp.y) <= self.JUMPIN_GAP and not low_air):
            return True               # 12-09 jump-in rule: stand while he is in the air near
        if (opp.action >> 8) & 0xFF not in (0x52, 0x53):
            # his animation is over but an overhead projectile of his is still out
            return self.projectile_out() and self._proj_stand
        if opp.z > 20:
            return not low_air
        if self._late_overhead(opp):
            return True               # 12-16: a move the game labels overhead, from its first frame (LATE_OVERHEAD)
        sg = self._string_stance(me, opp)
        if sg is not None:
            return sg                 # 12-16: his move's hits are over, the stance for its next move (STRING_GUARD)
        if self.read_block_height and opp.block_req >= 0:
            bn = block_name(opp.block_req)
            if bn == "overhead":
                return True
            # 12-10: the game's label says nothing of the hit ('none', or no name): the move table's level
            return bn in ("none", "") and self._table_overhead(opp)
        inp = move_id_input(opp.move_id)
        if inp is None:
            return False
        if opp.name not in self._overheads:
            try:
                self._overheads[opp.name] = movedata.lows_and_overheads(opp.name, None)[1]
            except Exception:
                self._overheads[opp.name] = set()
        return inp in self._overheads[opp.name]

    # Unblockables (12-03): the Very Hard Hellfire Scorpion AI's EX Hell Fire
    # (move table hit level 4; standing and crouching blocks both failed, 52
    # hits in 1,200 game s of pure guarding, ~10% each) was the only thing
    # getting through the guard. When the opponent starts a move the table
    # lists at level 4 or whose hit reads Unblockable (block_req 7-10), a
    # guard or passive step plays this macro instead, once per opponent move
    # (e.g. the teleport: 21 frames to come out, inside Hell Fire's 27).
    # None = keep guarding, as before.
    unblockable_escape: Macro | None = None

    # Early unblockables (12-06 audit of every unblockable hit in the runs):
    # moves whose Unblockable flag (block_req 7) shows only ~5 frames before
    # they hit, too late for the teleport (21 frames; it dodges hits due on its
    # frames 5-11). Goro's JumpStomp: flag at move frame ~44, hit ~49 (14 of 19
    # hit the bot, the worst unblockable per minute vs Goro); EX: flag ~35, hit
    # ~40. The escape fires at this move frame instead, so the stomp lands on
    # the teleport's frame ~9: counted from the frame the bot first sees the
    # move, less the online input delay (fixed 12-05).
    EARLY_UB = {("char_goro_a", 0x096B16A4): 40, ("char_goro_a", 0xA7FED113): 31}
    # 12-16: Necromancer Shinnok's Skeletal Smash (and EX) carries no flag and no move table level, and no guard
    # blocks it (tormentor 12-16: the standing guard hit 8 of 8 at move frames 50-54; online and copies: the crouching
    # guard hit 4 of 4 at 55-59). His move runs ~85 frames, so the teleport's punch lands before he is free. The
    # escape at move frame 43 puts the hit on the teleport's frames ~7-11. Joins EARLY_UB only with the effect guard
    # on (train.py --effect-guard on), off by default like every new rule.
    EARLY_UB_EFFECT = {("char_shinnok_a", 0xA43B89EC): 43, ("char_shinnok_a", 0x14FE698B): 43}

    # 12-06: with a bar, the escape from these moves is ub_escape_meter
    # (actions.ESCAPE_ROUTES: the EX teleport into the spear route, a true 24.0 off a
    # far stomp in the lab, where the plain teleport's punch does 5% and leaves both
    # neutral). Measured 12-06 (1,436 EX stomps in the runs, stomp_lab): he lands on
    # the bot's spot of his frame ~31 (+-5), the hit comes at ~44 and reaches ~100-130
    # out, in the air too; from within ~170 his EX stomp's first hit lands on frame
    # 12, unblockable (48 of 48 blocking bots were hit), before any escape can.
    ub_escape_meter: Macro | None = None
    UB_ESCAPE_METER = frozenset({("char_goro_a", 0x096B16A4), ("char_goro_a", 0xA7FED113)})

    # 12-06 (a lab route): from the same moves, with the bot on the ground
    # (bar or not), ub_escape_dash: a forward dash under him, UB_DASH_EARLIER frames
    # before the teleport would start (EX 21, plain 30), then the spear as he lands
    # and the spear route (actions.ESCAPE_ROUTES "stomp_dash": a true 24.0 in the lab
    # with no bar, the meter escape's 24.0 without spending one; the plain teleport 5).
    # In the air at that time, or more than UB_DASH_LATE frames past it, the teleport
    # (or the meter escape) at EARLY_UB as before.
    ub_escape_dash: Macro | None = None
    UB_DASH_EARLIER = 10
    UB_DASH_LATE = 2

    def _ub_due(self) -> str | None:
        """Which escape is due now: 'dash' (ub_escape_dash), 'timed' (an EARLY_UB move at
        its frame: the teleport or the meter escape), 'flag' (an unblockable shown by its
        flag or the move table), None (none)."""
        me, opp = self.seen()
        if (opp.action >> 8) & 0xFF not in (0x52, 0x53):
            self._escaped = 0
            return None
        occ = self._opp_seen_move
        if self._escaped and self._escaped == occ:
            return None                  # already escaped this one (this occurrence of the move)
        base = opp.name[:-1] + "a" if (opp.name or "").startswith("char_") else (opp.name or "")
        key = (base, int(opp.move_hash))
        start = self.EARLY_UB.get(key)
        if start is not None:
            # from when this occurrence was first seen (_push, 12-06 fix)
            if int(occ[0]) != int(opp.move_hash):
                return None
            el = self._mono - occ[1]
            if self.ub_escape_dash is not None and key in self.UB_ESCAPE_METER \
                    and abs(me.z) < 1 and not me.airborne:
                d0 = start - self.UB_DASH_EARLIER - self.net_delay
                if d0 <= el <= d0 + self.UB_DASH_LATE:
                    return "dash"
            return "timed" if el >= start - self.net_delay else None
        if 7 <= opp.block_req <= 10:
            return "flag"
        e = movedata.by_hash(opp.name, opp.move_hash)
        # a row from a build_move_hashes link (12-05) is not acted on until checked
        return "flag" if bool(e) and not e.get("link") and e.get("level_id") == 4 else None

    def unblockable_coming(self) -> bool:
        return self._ub_due() is not None

    # 12-18 (GRAB_JUMP, train.py --grab-jump; on by default since 12-17):
    # Jason's Bear Hug (plain and EX) is a command grab: 17 frames to connect, block req 16/17 and move-table level 5,
    # so the unblockable escape never saw it, and the guard (the wake guard, the press guard, the stun wait's block)
    # is what it grabs. In his 12-17 session it took about a bar a fight, out of the bot's blockstun and through its
    # attacks (the EX's armour). 3,694 of his grabs in the indexed fights (copies and online), the bot's state 3
    # frames before the usual connect: in the air and free, 1 of 15 landed (Bear Hug and EX); on the ground and
    # free, 365 of 377. So while one is coming the bot holds up and nothing else: in blockstun (_stun_wait), in its
    # get-up or its own move's recovery (_act_wait), so the jump comes on its first free frame with the press already
    # through the online delay, and in a guard or reflex step (_escape) until it is in the air or his move is over.
    # Hitstun is left alone (a grab off a hit is a true combo there, and the breaker stays). Back Breaker is not in
    # it: 6 seen in the air, 2 landed, not shown to work.
    GRAB_JUMP = True
    GRAB_JUMP_MOVES = {"char_jason_a": frozenset({"pFuncBearHug", "pFuncBearHugEX"})}
    GRAB_JUMP_MAX = 30
    grab_jumps = 0
    grab_jump_frames = 0
    _grab_occ = None

    def _grab_coming(self) -> bool:
        """GRAB_JUMP: one of his GRAB_JUMP_MOVES is under way and the bot is on the ground."""
        if not self.GRAB_JUMP:
            return False
        me, opp = self.fighters()
        if me.airborne or (opp.action >> 8) & 0xFF not in (0x52, 0x53) or not opp.move_hash:
            return False
        name = opp.name or ""
        base = name[:-1] + "a" if name.startswith("char_") else name
        funcs = self.GRAB_JUMP_MOVES.get(base)
        if not funcs:
            return False
        e = movedata.by_hash(name, int(opp.move_hash) & 0xFFFFFFFF)
        return bool(e) and e.get("func") in funcs

    def _grab_up(self, frame) -> None:
        """One frame of the grab jump: up, no buttons (block let go); counted once per occurrence of his move."""
        occ = self._opp_seen_move
        if occ != self._grab_occ:
            self._grab_occ = occ
            self.grab_jumps += 1
        self.grab_jump_frames += 1
        frame(Dir.UP, 0)

    # 12-16 (STOMP_STUFF, train.py --stomp-stuff on): Bo' Rai Cho's Sumo Stomp (d,d,4; unblockable, out on his
    # frame ~30, and it reaches across the screen) beats the teleport escape: copies 12-15/16, the bot free when he
    # started it and the teleport next: 602 stomps, 560 hit (93%); from a block 158, 142 hit. A press into his 30
    # start-up frames stuffs it: under 300 away the takedown 1-8% hit (122), pokes and strings 0-6% (129); 300-450
    # the spear 12% (40, the teleport 90% of 309). Past 450 nothing the bot did reached (the spear 70% hit, nothing
    # 67%): a neutral jump, in the air across his frame 30. So for these moves the escape is the route for the
    # distance (STOMP_ROUTE: up to that many units, that macro), the teleport for every other unblockable.
    STOMP_STUFF = False
    STOMP_MOVES = {"char_boraichodlc_a": frozenset({"pFuncSumoStomp", "pFuncSumoStompEX"})}
    STOMP_ROUTE = ((300.0, "takedown"), (450.0, "spear"), (1e9, "jump"))
    stomp_macros: dict = {}
    stomp_stuffs = 0

    def _stomp_route(self) -> "Macro | None":
        """STOMP_STUFF: the macro for his stomp at this distance (None: not a stomp, or the macro is missing)."""
        if not self.STOMP_STUFF or not self.stomp_macros:
            return None
        me, opp = self.seen()
        name = opp.name or ""
        base = name[:-1] + "a" if name.startswith("char_") else name
        funcs = self.STOMP_MOVES.get(base)
        if not funcs or not opp.move_hash:
            return None
        e = movedata.by_hash(name, int(opp.move_hash) & 0xFFFFFFFF)
        if not e or e.get("func") not in funcs:
            return None
        gap = abs(float(me.y) - float(opp.y))
        return self.stomp_macros.get(next(n for lim, n in self.STOMP_ROUTE if gap < lim))

    def _escape(self, frame, acc: dict, old_block: list) -> bool:
        """Play the unblockable escape if one is due. True if it played."""
        if self._grab_coming():                  # 12-18 GRAB_JUMP: up until in the air or his grab is over
            for _ in range(self.GRAB_JUMP_MAX):
                self._grab_up(frame)
                if not self._grab_coming():
                    break
            return True
        if self.unblockable_escape is None:
            return False
        due = self._ub_due()
        if due is None:
            return False
        stomp = self._stomp_route() if due == "flag" else None
        if stomp is not None:                    # 12-16: Bo' Rai Cho's stomp: stuff it (or jump it), no teleport
            self._escaped = self._opp_seen_move
            self.escapes += 1
            self.stomp_stuffs += 1
            self._steps(stomp, frame, acc, old_block, src="ub_escape")
            return True
        # this occurrence (12-06: was the move hash, so the same move again was
        # "already escaped" unless he had been seen out of a move in between)
        self._escaped = self._opp_seen_move
        self.escapes += 1
        macro = self.unblockable_escape
        if due == "dash":
            macro = self.ub_escape_dash          # 12-06 17:40: the dash, the spear, his route
            self.escapes_dash += 1
        elif self.ub_escape_meter is not None:
            me, opp = self.seen()
            base = opp.name[:-1] + "a" if (opp.name or "").startswith("char_") else (opp.name or "")
            if (base, int(opp.move_hash)) in self.UB_ESCAPE_METER and me.meter >= self.EX_BAR - 1e-6:
                macro = self.ub_escape_meter     # 12-06: a bar: the EX teleport and the spear route
                self.escapes_meter += 1
        self._steps(macro, frame, acc, old_block, src="ub_escape")
        return True

    # 12-06: a timed escape (EARLY_UB) waits for a move frame, and a pick made
    # in between kept the bot busy past it. worstmm vs Very Hard Goro after the
    # 15:34 timing fix, stomps from 200+ away: the escape, when it played,
    # dodged 47 of 47; 22 got none because the policy picked a move after the
    # bot could see the stomp and before the escape was due (EX Hell Fire at
    # +27, d+4 at +29, a fireball cancel's next press at +31), and 16 of those
    # hit. So while one is pending a pick is not played: the bot stands until
    # the escape plays (_ub_hold), and a pick's macro stops at its next step
    # (_play). Moves begun before the stomp could be seen still play out.
    UB_HOLD_MAX = 60

    def _ub_pending(self) -> bool:
        """A timed escape (EARLY_UB) is set for his move as seen and has not played."""
        if self.unblockable_escape is None:
            return False
        _, opp = self.seen()
        if (opp.action >> 8) & 0xFF not in (0x52, 0x53):
            return False
        occ = self._opp_seen_move
        if self._escaped and self._escaped == occ:
            return False
        base = opp.name[:-1] + "a" if (opp.name or "").startswith("char_") else (opp.name or "")
        return (base, int(opp.move_hash)) in self.EARLY_UB and int(occ[0]) == int(opp.move_hash)

    def _ub_hold(self, frame, acc: dict, old_block: list) -> bool:
        """Instead of a pick: stand (nothing pressed) until the pending timed escape
        plays, at most UB_HOLD_MAX frames. True if it held (the pick is not played)."""
        if not self._ub_pending():
            return False
        self.ub_holds += 1
        for _ in range(self.UB_HOLD_MAX):
            if self._escape(frame, acc, old_block) or not self._ub_pending():
                break
            frame(0, 0)
        return True

    # Punish (12-03): after blocking a hit whose move-table block advantage
    # leaves a window (the Very Hard Scorpion AI's f+4 Flame Heel is -8 and
    # was blocked 33 times a minute), play the most damaging punisher that
    # comes out in time and reaches, on the first free frame, if the opponent
    # is still recovering from that move. (macro, start-up, reach), strongest
    # first (actions.punish_options); empty = off.
    punishers: list = []
    # Timing, measured 12-03 on f+4 (-8) at 4x: a button pressed on the first
    # free frame after blockstun is dropped (d+2 came out 0 times in 147), so
    # the punisher's direction is held alone for PUNISH_PRE frames first; and
    # with that, 6-frame d+1 hit 59% while 7-frame 3 hit 25% and 8-frame d+2
    # 26%, so a punisher needs start-up + PRE + LAG <= the window.
    PUNISH_LAG = 1
    PUNISH_PRE = 1
    # Release gap (12-04 22:40): the same drop for every attack press, and one
    # free frame is not always enough. On the h5mix runs 21:30-22:25 (3
    # copies, each press counted where the game got it, 3 frames after the
    # pad), presses that landed while the bot was still in a block state
    # (0x0A / 0x0B) started an attack within 6 frames 12-26% of the time when
    # block was let go on the press's own frame (1,780 presses: the policy's
    # attack picks right after a block, attacks after a guard step) and
    # 84-85% with one frame between (310: the punishes above); from neutral
    # 99%. Two blocked Air Strikes at 22:20 got R_b3's b+3 pressed exactly
    # like one that landed and nothing came out. So an attack press needs
    # RELEASE_GAP frames without block before it: frame() holds the press
    # back that long (the press's direction held, no buttons), and the timed
    # options (punish, recovery punish, whiff punish, anti-air, interrupt,
    # press guard) count those frames.
    # 12-05 lab on a gated copy (inputs land on the frame meant, standing
    # dummy, 2 of 2 each): one frame is enough. Pressed on the frame block
    # is let go = nothing (1, 3, b+3, the throw TH and F+TH, out of a standing
    # or a crouching block); one frame between = the move, every time. The
    # 84-85% above was ungated, where a press could land a frame early. So
    # Env.release_gap is RELEASE_GAP_LOCKSTEP on a lockstep copy and
    # RELEASE_GAP (a frame of margin) without the gate (online, 1x), and the
    # throw button gets it too (diag3: both throw picks out of a crouch-block
    # pressed it on the release frame; nothing came out).
    RELEASE_GAP = 2
    RELEASE_GAP_LOCKSTEP = 1
    ATTACK_BTNS = int(Btn.FP | Btn.BP | Btn.FK | Btn.BK)
    LOGGED_BTNS = ATTACK_BTNS | int(Btn.THROW) | int(Btn.STANCE)

    def _rel(self, d: int) -> str:
        """A pad direction relative to the bot's facing: 'u' 'd' 'b' 'f'."""
        fr = self.facing_right()
        back, fwd = (Dir.LEFT, Dir.RIGHT) if fr else (Dir.RIGHT, Dir.LEFT)
        return (("u" if d & Dir.UP else "") + ("d" if d & Dir.DOWN else "")
                + ("b" if d & back else "") + ("f" if d & fwd else ""))

    def _fresh_segment(self) -> None:
        """Press log: the macro's next press starts a move of its own (after
        a link wait, a run-in), not the next hit of its string or a motion."""
        if self._ctx:
            c = self._ctx[-1]
            c["last"], c["dirs"], c["pd"] = None, [], None

    def _log_press(self, s: GameState, d: int, buttons: int, rise: int, t_set: int,
                   air: bool, escaping: bool) -> None:
        """Press log entry for buttons that went down this frame (see
        press_log)."""
        if escaping or not self._ctx:
            self.press_log.append((int(s.frame), "escape" if escaping else "env", "", 0,
                                   "", "escape" if escaping else "?", int(d), int(buttons)))
        else:
            c = self._ctx[-1]
            n = c["n"]
            c["n"] += 1
            rel = self._rel(d)
            me = self.fighters()[0]
            tab = intent_mod.table(me.name, self.variation)
            att = rise & self.ATTACK_BTNS
            if rise & Btn.THROW:
                kind, key = "throw", "THROWTOWARDS" if "f" in rel else "THROWAWAY"
            elif rise & Btn.STANCE and buttons & Btn.BLOCK:
                kind, key = "xray", f"{tab['prefix']}_SUPERMOVE"
            elif att in intent_mod.NUM:
                kind, key = intent_mod.intent(tab, c["dirs"], t_set, rel, intent_mod.NUM[att],
                                              bool(buttons & Btn.BLOCK), c["last"], air)
            else:
                kind, key = "multi", None
            c["last"] = key if kind in ("normal", "string") else None
            self.press_log.append((int(s.frame), c["src"], c["name"], n, key or "", kind,
                                   int(d), int(buttons)))
        del self.press_log[:-20000]
    # Dash hold (12-04 23:00): a dash cannot be cancelled, and a press that
    # lands during one is mostly lost. h5mix runs 21:30-22:55: of 403 presses
    # that landed in the bot's forward dash (0x2010, ~18 frames) or back dash
    # (0x2011, ~29 frames) 244 never started an attack (not even 8 frames
    # after the dash ended) and most of the rest came out late from a later
    # button of the move (a string's second hit, say); pressed while walking,
    # 97-100% start. These are the policy's attack picks made while the
    # dash it picked before is still playing (a dash is not `free`, so the
    # reflexes do not fire in one). frame() holds such a press (nothing
    # pressed) while the bot is seen in a dash, at most DASH_HOLD_MAX frames.
    DASHES = (0x2010, 0x2011)
    DASH_HOLD_MAX = 40
    # Motion hold (12-05 00:10). b+1 / b+3 picks came out as Fire Ball /
    # Teleport, mostly right after a crouching block. Lab on a copy (Practice,
    # standing dummy, every pattern twice, tools/misread_lab.py): the game
    # reads d,b,X when X is pressed at most MOTION_WINDOW frames after down
    # was PRESSED, with back pressed at any time after the down: crouch-block
    # 4 frames, neutral 13, b+3 = Teleport, neutral 14 = Shin Strike; a
    # 40-frame crouch-block then b+3 2 frames later = Shin Strike. Back held
    # instead of neutral, or a forward tap in between, changes nothing; the
    # press's own direction does not matter either (d, b, neutral, plain 3 =
    # Teleport; d, b, d+2 = Hell Fire). All four buttons: b+2 = Hell Fire, b+4
    # = Burner. The same window for b,f,1 / b,f,4 from back: walking back,
    # then f+4 4 frames later = Takedown, 8 later = Flame Heel; f+1 = Spear.
    # Jumping (u+b) after a crouch, then 3 in the air = the jump kick, no air
    # Teleport. So a press whose motion would begin with a direction left over
    # from before its macro (the guard's down, a crouch or d+X pick, walking
    # back) is held, its direction held alone, until the window is past; a
    # direction the macro's own steps hold is a motion it means (Teleport,
    # routes, the FBC). Motions per fighter from the move table
    # (movedata.motions). Times are game frames (_mono).
    MOTION_WINDOW = 17
    # 12-05: re-measured frame-exact (lockstep gate, every input traced into
    # the copy): all five specials come out with the button 17 frames after
    # the first direction and not at 18, at 1x and 8x. One frame of margin
    # for online, where the delay is not always 3.
    MOTION_MARGIN = 1

    def _motion_need(self, d: int, buttons: int, tag=None, own: int = 0) -> int:
        """Frames to hold a press of (d, buttons) set now so the game does not
        read it as a two-direction special begun by a direction left over from
        before macro `tag` (see MOTION_WINDOW); 0 = press now. own: directions
        its macro still presses before it (_press_need)."""
        if not buttons & self.ATTACK_BTNS or not self._dir_events:
            return 0
        me = self.fighters()[0]
        if self._motions[0] != me.name:
            self._motions = (me.name, movedata.motions(me.name))
        if not self._motions[1]:
            return 0
        fr = self.facing_right()
        rel = {"d": int(Dir.DOWN), "b": int(Dir.LEFT if fr else Dir.RIGHT),
               "f": int(Dir.RIGHT if fr else Dir.LEFT)}
        t_now, d = self._mono, int(d)
        # the press's own stick change counts as a direction pressed now
        now = d if d != self._prev_d and not d & Dir.UP else 0
        need = 0
        for (first, second), mask in self._motions[1].items():
            if not buttons & mask:
                continue
            fb, sb = rel[first], rel[second]
            if tag is not None and self._own.get(fb) == tag or own & fb:
                continue          # the macro's own steps hold it: its own motion
            seen_second = bool((now | own) & sb)
            for t, ev in reversed(self._dir_events):
                if t_now - t > self.MOTION_WINDOW + self.MOTION_MARGIN:
                    break
                if ev & Dir.UP:   # a jump starts no ground motion
                    continue
                if ev & fb and seen_second:
                    need = max(need, t + self.MOTION_WINDOW + 1 + self.MOTION_MARGIN - t_now)
                    break
                if ev & sb:
                    seen_second = True
        return need

    def _exit_gap(self, first=None) -> int:
        """Frames frame() would hold an attack press back now: block let go
        too late (RELEASE_GAP) or, for `first` (the Step it would press), a
        motion left over (MOTION_WINDOW)."""
        g = max(0, self.release_gap - self._free_rows)
        if first is not None and first.buttons:
            g = max(g, self._motion_need(first.direction(self.facing_right()), first.buttons))
        return g

    def _press_need(self, m) -> tuple[int, int]:
        """(frames to wait before macro m begins so that its first attack press counts as written, the frames of its
        own directions before that press): block let go RELEASE_GAP frames before it and no special begun by a
        direction left over (MOTION_WINDOW), the directions the macro presses itself counted in (12-11: a takedown's
        b,f after a crouching block was held back 3 frames at its button)."""
        fr, lead, own = self.facing_right(), 0, 0
        for st in m.steps:
            if st.buttons:
                g = 0 if int(st.buttons) & int(Btn.BLOCK) else max(0, self.release_gap - self._free_rows)
                g = max(g, self._motion_need(st.direction(fr), st.buttons, own=own))
                return (max(0, g - lead) if lead else max(self.PUNISH_PRE, g)), lead
            if st.until_hit or st.until_free or st.guard:
                break
            if not st.until_ready:
                own |= int(st.direction(fr))
                lead += st.frames
        return 0, lead

    def _press_pre(self, first=None) -> int:
        """Frames of a timed option's direction alone before its first press."""
        return max(self.PUNISH_PRE, self._exit_gap(first))

    def _ducks(self, opp, macro, key) -> bool:
        """punish_crouch: macro's first hit is a high and his move is a crouching one
        (0x53), so it would pass over him. Counted once per blocked move (key)."""
        if not (self.punish_crouch and macro.name in self.high_first
                and (opp.action >> 8) & 0xFF == 0x53):
            return False
        if key != self._duck_key:
            self._duck_key = key
            self.crouch_skips += 1
        return True

    # 12-11 (the bot did not punish blocked slides): a blocked slide turns into a move of its own
    # (BlockSlide / BlockSlideEX: Sub-Zero, Reptile, Triborg) that keeps his attack phase at 1 to its end, so the phase-3
    # check in _punish passed over it. Online since 12-0x: 57 blocked slides, the bot free with 22 frames of his left
    # (EX Reptile 25), none punished; the 2 hits that happened to land inside one (Triborg) hit him. Frames in the move
    # from when the bot first sees it (online: 42-43, EX 43-46; shorter ones were cut by a hit).
    BLOCK_MOVES = {"BlockSlide": 42, "BlockSlideEX": 43}

    def block_move_left(self, opp, move_hash) -> int | None:
        """Frames left in his blocked-version move (BLOCK_MOVES), None if his move is not one."""
        if not move_hash or opp.move_hash != move_hash or (opp.action >> 8) & 0xFF not in (0x52, 0x53):
            return None
        total = self.BLOCK_MOVES.get((movedata.by_hash(opp.name, move_hash) or {}).get("func", ""))
        if not total:
            return None
        if self._opp_move[0] != move_hash:
            return 0             # over by now (the bot sees him late)
        return total - (self._mono - self._opp_move[1])

    def _punish(self, frame, acc: dict, old_block: list) -> None:
        blocked, self._blocked = self._blocked, None
        if not self.punishers or blocked is None:
            return
        move_hash, adv = blocked
        me, opp = self.seen()
        if not me.free:          # neutral, crouching, walking or holding block
            return
        if opp.move_hash == move_hash and self.proj_move(opp):
            self._proj_punish(frame, acc, old_block)     # 12-07: he stays in phase 1 (PROJ_MOVES)
            return
        blk_left = self.block_move_left(opp, move_hash)     # 12-11: a blocked slide's own move (BLOCK_MOVES)
        if blk_left is None and ((opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.move_hash != move_hash
                                 or opp.phase != 3):
            return           # it went on into something else (a string, a cancel)
        if blk_left is not None:
            self.block_move_seen += 1
            if blk_left <= 0:
                return
            adv = -blk_left      # the frames left in his blocked move are the window
        if adv is None:
            self._punish_by_recovery(frame, acc, old_block, opp, abs(opp.y - me.y))
            return
        window, gap = -adv, abs(opp.y - me.y)
        e = movedata.by_hash(opp.name, move_hash, trait=self._opp_trait_now(opp.name))
        trait_row = bool(e and e.get("trait_row"))
        if trait_row:
            # 12-07, a variation's own row (movedata.trait_entry): the window is also
            # capped by the frames left in the row (start-up + active + recover +
            # TRAIT_CB_LAG - his frames in the move so far). Measured on the offline
            # runs (scratchpad trait_windows): the rows matched within a frame (Jason
            # Slasher b+2 8 of 8, f+2 10 of 11, d+2 20 of 20, 1,1,2 vs Thunder God
            # Raiden 16 = 16) except the 1,1,2 he holds longer: in it 63 or 52 frames
            # at the bot's free frame (35 normally) and can block 10 frames later.
            # The cap gives 16 at 35, 11 at 40 (measured 14) and nothing past 51.
            # He must still be in it on the live frame.
            if self._opp_move[0] != move_hash:
                return
            total = sum(int(e.get(k) or 0) for k in ("startup", "active", "recover"))
            window = min(window, total + self.TRAIT_CB_LAG - (self._mono - self._opp_move[1]))
            self.trait_seen += 1
        for macro, startup, reach in self.punishers:
            if self.punish_crouch:   # version 3: its first hit has to reach (PUNISH_CROUCH_V)
                reach = min(reach, self.first_reach.get(macro.name, reach))
            first = macro.steps[0]
            # 2 while block is still held (RELEASE_GAP), more while the guard's
            # down could still make its button a special (MOTION_WINDOW)
            pre = self._press_pre(first)
            if self._spd(startup) + self.PUNISH_LAG + pre <= window and gap <= reach:
                if self._ducks(opp, macro, ("plain", move_hash, self._state.frame)):
                    continue
                if self.aura_blocked(macro, pre):
                    self.aura_skips += 1     # its Flame Aura would not come out: the next one
                    continue
                self.punishes += 1
                self.last_punish = macro.name
                if trait_row:
                    self.trait_punishes += 1
                    self._trait_note(e, adv, window, gap, macro.name)
                for _ in range(pre):     # the direction alone first
                    frame(first.direction(self.facing_right()), 0)
                try:
                    self._steps(macro, frame, acc, old_block, src="punish")
                except _Aborted:
                    self.release()
                return
        if trait_row:
            self._trait_note(e, adv, window, gap, None)

    TRAIT_CB_LAG = 2           # his can-block comes 2 frames after the row's last frame (see _punish)
    OPP_TRAIT_EVERY = 2.0      # seconds between live reads of his variation

    def _trait_note(self, e: dict, adv: int, window: int, gap: float, choice) -> None:
        self.trait_log.append((e.get("func"), -adv, window, round(gap), choice))
        del self.trait_log[:-300]

    def _opp_trait_now(self, name: str) -> str | None:
        """His variation as the game names it ('trait_raiden1'), read live at most every
        OPP_TRAIT_EVERY seconds (12-07: online runs meet several opponents, and the
        constructor's opp_trait is the first fight's); a Triborg whose trait does not
        name him is 'trait_triborg4', as train.py names him."""
        now = time.monotonic()
        if now - self._opp_trait_at >= self.OPP_TRAIT_EVERY:
            self._opp_trait_at = now
            try:
                t = self.reader.trait(1 - self.me) or None
            except Exception:
                t = None
            if t is not None and str(name).startswith("char_triborg") and not t.startswith("trait_triborg"):
                t = "trait_triborg4"
            if t is not None:
                self._opp_trait = t
        return self._opp_trait

    # Predictive punish (12-07, opt-in: predict_punish, train.py --predict-punish). The
    # punish above starts when the bot SEES itself free; online its press then waits
    # out the release gap and lands net_delay frames later, so it needs start-up +
    # PUNISH_LAG (1 + net_delay) + pre (2) <= the window: d1 (6 f) only punished moves
    # at -12 or worse online, and the 12-07 online fights had many blocked moves at -8
    # to -11 that went unpunished (docs/HISTORY.md, Online pressure losses). The game AI's
    # record of his move (sensory AttackProps) has the bot's blockstun (victim_block,
    # counted from the contact tick, the bot's reached-by tick: 12-07 fix, it was read as
    # a tick from his move's start, so no record ever agreed with the table and nothing
    # fired in training), so the bot is free on reached tick + victim_block. Here,
    # still in the blockstun, block is let go `pre` frames before the press (harmless:
    # the blockstun holds the bot anyway) and the press is set to apply PREDICT_MARGIN
    # frames after the bot's first free frame (a press set after reading frame x
    # applies on x + 1 + net_delay, as PUNISH_LAG counts). Its attack then starts on
    # free + MARGIN, so a punisher needs start-up + MARGIN (+ frames it is late) <=
    # the window, the offline punish's own margin. Only when the record's window with
    # contact on the first active tick (block - victim_block - start) agrees with the move
    # table's within a frame (so the record is about the move the bot blocked: its keys
    # are not the table's hashes) and he is still in that move (phase 3). The window used
    # is the record's with the real contact tick (his free tick - the bot's), smaller than
    # the table's when it touched late (a later active frame, a projectile). In the
    # pre frames (before the press is set) it is called off when he starts something
    # else, and block is held again. Not lab-tested yet (12-07 night): PREDICT_MARGIN
    # and PREDICT_SHIFT (frames added to the record's free tick) are first guesses
    # for a lab check on -7..-11 blocked moves (--online-fix --sim-delay 3).
    predict_punish = False
    PREDICT_MARGIN = 1
    PREDICT_SHIFT = 0
    # 12-10 (train.py --punish-routes): the blocked-move punishes pass over a punisher whose
    # first hit is a high (high_first) when his blocked move is a crouching one (action kind
    # 0x53; the interrupts already pass over highs on it). Copies 12-07..09 (winpp, 3,516
    # runs; tools/analysis/scratch_1210/punish_level_copies.py): the bot's first attack after
    # his blocked move landed 23% of the time with a high after a crouching move (451 cases),
    # 67% after a standing one (7,289); lows 68% / 71%. The d2 after Tremor's d+4 0 of 25
    # there and 0 of 11 in the lab (12-10 trace: active at a gap of 105-109, no contact).
    # 12-10 (a universal rule), version 2: the whiff, free-move and projectile
    # punishes pass over them too. Copies, every attack the bot started into his recovery
    # (tools/analysis/scratch_1210/crouch_universal.py): its highs hit 1% of the time when he
    # was in a crouching move on the frame the hit was due (153) or crouched (302), 68% in a
    # standing move (1,080); after a high over his crouching move he hit first 61% of the time.
    punish_crouch = False
    high_first: frozenset = frozenset()
    # Version 3 (12-10 ~01:30): the plain punish judges reach by a punisher's first hit, as the
    # predictive punish and the punish by recovery do, not its whole string's (b+3,2,f+2: 450,
    # its b+3 230). Copies, the bot's first attack 0-8 frames after its free frame: first hits of
    # reach 230 landed 67-80% from inside it, 3% from 20-50 past it (152), 1% from 50+ (328); lab
    # 12-10, Tremor's blocked uppercut: b+3,2,f+2 from past 230, touched nothing in 8 of 8.
    PUNISH_CROUCH_V = 3        # 1: blocked-move punishes (ed57cec); 2: every punish reflex; 3: + plain first-hit reach

    def _stun_left(self) -> tuple | None:
        """(frames until the bot can act, the record's window on block with contact on the
        first active tick (to match the table's), the window with the real contact tick, his
        move's start tick) from the game AI's record of the move the bot is blocking, None
        without one."""
        if self._sensory is None:
            self._sensory = self._new_sensory()
        now = self._state.frame
        rc = self._sensory.recovery(1 - self.me, now)
        if (rc is None or rc.props is None or rc.reached != RESULT_BLOCKED
                or getattr(rc, "reached_tick", None) is None):
            return None
        pr = rc.props
        free = rc.reached_tick + pr.victim_block           # the bot's first free tick
        return (free + self.PREDICT_SHIFT - now, pr.block - pr.victim_block - pr.start,
                rc.started + pr.block - free, rc.started)

    def _ahead_note(self, key, entry: tuple) -> None:
        """One ahead_log entry per blocked move (key: his move hash and start tick)."""
        if key != self._ahead_key:
            self._ahead_key = key
            self.ahead_log.append(entry)
            self.ahead_seen += 1
            del self.ahead_log[:-300]

    def _punish_ahead(self, frame, acc: dict, old_block: list) -> bool:
        """The predictive punish (see above), called on each stun-wait frame. True once a
        punisher went out (the blocked move is then used up)."""
        if not self.punishers or self._blocked is None:
            return False
        move_hash, adv = self._blocked
        if adv is None:
            return False                         # no table row: the recovery punish decides later
        me, opp = self.seen()
        if (me.action >> 8) & 0xFF not in (0x4A, 0x4B):
            return False                         # only from the blockstun itself
        if ((opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.move_hash != move_hash
                or opp.phase != 3):
            return False
        st = self._stun_left()
        if st is None:
            self._ahead_note((move_hash, None), (move_hash, "no record", None, None, -adv))
            return False
        left, win_rec, win_now, started = st
        key, window = (move_hash, started), -adv
        if abs(win_rec - window) > 1:
            self._ahead_note(key, (move_hash, "record differs", left, win_rec, window))
            return False
        window = min(window, win_now)            # it touched late: less time
        if left < 1:
            return False                         # free by the record: the plain punish's turn
        gap = abs(opp.y - me.y)
        # still in blockstun the bot is sliding back: where its speed on the last frame
        # puts it at the free frame (12-07: the gap grew a median 4, p90 10-14, in the last
        # 4-6 stun frames of 483 blocks; this errs ~2 short)
        prev, self._ahead_gap = self._ahead_gap, (self._state.frame, gap)
        if prev is not None and prev[0] == self._state.frame - 1 and gap > prev[1]:
            gap += (gap - prev[1]) * left
        waiting = False
        for macro, startup, reach in self.punishers:
            # its FIRST hit has to land while he recovers (as in the punish by recovery):
            # 12-07 slot 1 A/B, 2,1,4 (string reach 230, standing 2 ~180) fired from 203-223
            # and missed 8 of 16 there; after blocked -10..-12 moves the copy netted -1.6%
            # a block against +1.4% / +0.2% on the copies without it
            reach = min(reach, self.first_reach.get(macro.name, reach))
            if gap > reach or self._spd(startup) + self.PREDICT_MARGIN > window:
                continue
            if self._ducks(opp, macro, key):
                continue                         # a high over his crouching move: the next one
            first = macro.steps[0]
            pre = self._press_pre(first)
            due = pre + self.net_delay + 1 - self.PREDICT_MARGIN    # frames before the free one it starts
            if left > due:
                waiting = True                   # the strongest that fits waits for its moment
                break
            late = due - left
            if startup + self.PREDICT_MARGIN + late > window:
                continue
            if self.aura_blocked(macro, pre):
                self.aura_skips += 1
                continue
            d = first.direction(self.facing_right())
            for _ in range(pre):                 # block let go, the direction alone
                frame(d, 0)
                _, o = self.seen()
                if (o.action >> 8) & 0xFF not in (0x52, 0x53) or o.move_hash != move_hash:
                    self.ahead_aborts += 1
                    self._ahead_note(key, (move_hash, "called off", left, win_rec, window))
                    return False                 # he went on into something else: block again
            self._ahead_note(key, (move_hash, macro.name, left, win_rec, window))
            self.punishes += 1
            self.ahead_punishes += 1
            self.last_punish = macro.name
            try:
                self._steps(macro, frame, acc, old_block, src="punish_ahead")
            except _Aborted:
                self.release()
            finally:
                # the blockstun's last frames (in the steps) noted the same block again:
                # it is used up, so the plain punish after the decision leaves it
                self._blocked = None
            return True
        if not waiting:
            self._ahead_note(key, (move_hash, "nothing fits", left, win_rec, window))
        return False

    # Exact punish (12-11: no move missing from the table; train.py --punish-exact). What the
    # predictive punish above still missed, from its log (48 online runs, 12-10/11): blocked moves without a move-table
    # row (slides, the states a blocked special turns into, most specials), "record differs" (38), presses on the 6th
    # free frame by the plain reflex (44), and a lone b+4 (7%) where a 3 into the spear route earns 20%. Here the
    # window comes from the game's own attack table with what the recordings add to it (mkx/attack_props.py: all but 4
    # of 466,278 recorded blocked hits have a row; his free frame right within one for 97%), a move's later hits are
    # waited out, and the pick is the one that earns the most of those that touch him at least a row before he is free
    # (mkx/punish_table.py). Pressed as the predictive punish, to start EXACT_MARGIN rows after the bot's first free
    # row; a special's motion is entered while the blockstun still holds the bot. Its verdict is final for the block:
    # nothing guaranteed, no punish (except where his rule is only a short guess, then the plain punish may follow).
    punish_exact = False
    punish_table = None
    EXACT_MARGIN = 1
    EXACT_SURE = ("game", "start", "contact")
    # The blockstun pushes the bot back, fast at first and then slower: the gap still to come L frames before its free
    # frame is its growth on the last frame times this (9,923 recorded blockstuns, 12-11: off by 3 in the median 5
    # frames out, 10% by more than 12; growth x L, as the predictive punish has it, put the gap at 571 from 350).
    EXACT_SLIDE = (0.0, 1.0, 1.7, 2.3, 2.8, 3.6, 4.1, 4.7, 5.2, 4.8, 4.5, 4.1, 3.8, 3.4, 3.0, 2.7, 2.6, 2.5, 2.5, 2.4,
                   2.3, 2.2)

    def _exact_note(self, key, entry: tuple) -> None:
        """One exact_log entry per blocked hit, the last verdict on it."""
        if key != self._exact_key or not self.exact_log:
            self._exact_key = key
            self.exact_log.append(entry)
            self.exact_seen += 1
            del self.exact_log[:-300]
        else:
            self.exact_log[-1] = entry

    def exact_window(self, opp) -> tuple | None:
        """(frames until the bot can act, his first free frame minus the bot's, what says so, the contact's tick) for
        the move the bot is blocking; None without a record or a rule; (None, ...) while that move has hits to come."""
        if self._sensory is None:
            self._sensory = self._new_sensory()
        now = self._state.frame
        rc = self._sensory.recovery(1 - self.me, now)
        if (rc is None or rc.props is None or rc.reached != RESULT_BLOCKED
                or getattr(rc, "reached_tick", None) is None):
            return None
        trait, h = self._opp_trait_now(opp.name), opp.move_hash
        contact = rc.reached_tick + 1            # the first blockstun row, what the measured rules count from
        started = rc.started
        stun = None
        if (int(rc.move) & 0xFFFFF) == int(attack_props.fold(h), 16):
            if attack_props.more_hits(opp.name, trait, h, contact - started):
                return None, None, "more hits", rc.reached_tick
        elif attack_props.row(opp.name, trait, h) is not None or self._opp_move[0] != h:
            return None                          # another attack than the one the bot blocked: its own record is to come
        else:                                    # what a blocked special turns into (BlockSlide, FlyBlock): the game's
            started = now - (self._mono - self._opp_move[1])     # record keeps the special, so from this state's start
            stun = rc.props.victim_block - 1     # (a slide and its EX end in the same state with their own stuns)
        rule = attack_props.free_after_block(opp.name, trait, h, started, contact)
        if stun is None or stun <= 0:            # the recordings' blockstun where the game's number is not what happens
            stun = attack_props.stun_after_block(opp.name, trait, h, contact - started)
            if stun is None and rc.props.victim_block > 0:
                stun = rc.props.victim_block - 1
        if rule is None or stun is None:
            return None
        free = contact + stun
        return free + self.PREDICT_SHIFT - now, rule[0] - free, rule[1], rc.reached_tick

    def _punish_exact(self, frame, acc: dict, old_block: list) -> bool:
        """The exact punish, called on each stun-wait frame. True once a punisher went out."""
        if not self.punish_table:
            return False
        me, opp = self.seen()
        if ((me.action >> 8) & 0xFF not in (0x4A, 0x4B) or not opp.move_hash
                or (opp.action >> 8) & 0xFF not in (0x52, 0x53)):
            return False
        ew = self.exact_window(opp)
        if ew is None:
            self._exact_note((opp.move_hash, None), (opp.move_hash, "no rule", None, None, None, None))
            return False
        left, window, src, tick = ew
        if left is None or left < 1:
            return False
        key, h = (opp.move_hash, tick), opp.move_hash
        gap = abs(opp.y - me.y)
        prev, self._exact_gap = self._exact_gap, (self._state.frame, gap)
        if prev is not None and prev[0] == self._state.frame - 1 and gap > prev[1]:
            gap += min(gap - prev[1], 25.0) * self.EXACT_SLIDE[min(left, len(self.EXACT_SLIDE) - 1)]
        land = self._exact_land(opp, left)
        opts, need = self._exact_options(me, opp, h, left, window, gap, land)
        if not opts:
            self._exact_note(key, (h, "nothing fits", left, window, round(gap), src))
            if src in self.EXACT_SURE and left <= self.net_delay + 1:
                self._blocked = None             # final: no late press that he can answer
            return False
        if left > self._exact_due(opts[0], need):
            if left > 1 or not land:
                self._exact_due_at = self._state.frame
                return False                     # its moment is still to come
            opts, need = self._exact_hold(frame, h, self._state.frame + left + window)
            if not opts:                         # he came down and was free, or went on
                self._exact_note(key, (h, "called off", left, window, round(gap), src))
                return False
        return self._exact_go(frame, acc, old_block, opts[0], need, key, (h, left, window, round(gap), src))

    def _exact_options(self, me, opp, h: int, left: int, window: int, gap: float, land: int) -> tuple[list, dict]:
        """What PunishTable.ranked gives for a bot that is free in `left` frames (0: now) and has `window` frames more
        than he has from then on, and {macro: (frames before it begins, its directions before the press)}."""
        need = {}

        def late(m, start: int) -> int:          # rows its attack comes later than `start` when it is begun now
            pre, lead = need[m.name] = need.get(m.name) or self._press_need(m)
            return max(0, pre + lead + self.net_delay + 1 - start - left)

        aura = not any(self.aura_blocked(m, 1) for o, m, *_ in self.punish_table.options if o.aura and o.bare <= 0.0)
        return self.punish_table.ranked(
            window, gap, lead=self.EXACT_MARGIN, crouching=(opp.action >> 8) & 0xFF == 0x53, life=opp.life, aura=aura,
            meter=me.meter, lead_of=late, land=land,
            highs=attack_props.high_share(opp.name, self._opp_trait_now(opp.name), h), his=(opp.name, h)), need

    def _exact_due(self, opt: tuple, need: dict) -> int:
        """Frames before the bot's first free one at which this option has to begin."""
        pre, lead = need[opt[2].name]
        return pre + lead + self.net_delay + 1 - opt[5]

    def _exact_land(self, opp, left: int) -> int:
        """The row he comes down on, counted from the bot's first free one; 0 when he is down by then (a special blocked
        in the air throws him back up: 12-11, 65 of those online since 12-05, and Triborg's b+3,4,u lands 22 rows after
        the bot is free). From the game's own count of his arc."""
        if not opp.airborne:
            return 0
        if self._sensory is None:
            self._sensory = self._new_sensory()
        t = self._sensory.land_in(1 - self.me)
        return 99 if t is None else max(0, int(np.ceil(t)) - left)

    def _exact_hold(self, frame, h: int, free_at: int) -> tuple[list, dict]:
        """The bot is free, he is still coming down in his move `h` until free_at: block until the best punish for his
        landing is due. ([], {}) when none is left."""
        for _ in range(45):
            frame(Dir.NONE, Btn.BLOCK)
            me, opp = self.seen()
            if (opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.move_hash != h:
                return [], {}
            opts, need = self._exact_options(me, opp, h, 0, free_at - self._state.frame, abs(opp.y - me.y),
                                             self._exact_land(opp, 0))
            if not opts or self._exact_due(opts[0], need) >= 0:
                return opts, need
        return [], {}

    def _exact_go(self, frame, acc: dict, old_block: list, opt: tuple, need: dict, key, note: tuple) -> bool:
        """Play this option of the punish table, called off when he leaves his move `note[0]` before the press."""
        h, macro = note[0], opt[2]
        pre, lead = need[macro.name]
        # block is let go RELEASE_GAP frames before the press; a longer wait (a direction left over) keeps it up
        d = Dir.NONE if lead else macro.steps[0].direction(self.facing_right())
        for k in range(pre):
            frame(d, Btn.BLOCK if lead or pre - k > max(self.release_gap, self.PUNISH_PRE) else 0)
            _, live = self.seen()
            if (live.action >> 8) & 0xFF not in (0x52, 0x53) or live.move_hash != h:
                self.exact_aborts += 1
                self._exact_note(key, (h, "called off") + note[1:])
                return False                     # he went on into something else: block again
        self._exact_note(key, (h, macro.name) + note[1:])
        if note[-1] == "missed":
            self.whiff_punishes += 1
            self.exact_whiffs += 1
            self.last_whiff = macro.name
        else:
            self.punishes += 1
            self.exact_punishes += 1
            self.last_punish = macro.name
        try:
            self._steps(macro, frame, acc, old_block, src="whiff_exact" if note[-1] == "missed" else "punish_exact")
        except _Aborted:
            self.release()
        finally:
            self._blocked = None
        return True

    # Stun pick (12-12, train.py --stun-pick; it was slow to act after a blocked hit). After a blocked hit online the bot decided on its
    # first free row, pressed 3 rows later (release gap 2 + 1) and its attack showed 3 rows after that (net delay):
    # 6 rows from free (tools/analysis/reaction_1212/after_stun_gap.py: decide +0 80%, press +3 68%, show +3 89%).
    # The game takes no normal pressed before the bot is free (any press begun in the stun is lost, even held on) and
    # every special pressed up to 12 rows before (it comes out on the free row), and a press on the free row shows
    # the row after (tools/blockstun_lab.py, Practice, 12-12). So with no punish to come and him not plus (the exact
    # window: his free row minus the bot's >= 0, a rule the exact punish trusts), the stun wait stops STUN_PICK_LEAD
    # rows before the bot is free and the pick is made then, from the view of the free row (_virtual_feat: the
    # rows to come pushed as nothing but the blockstun ending; him as the bot sees him now). The pick plays as the
    # exact punish does: block on until its first press is due (EXACT_MARGIN: it lands on free + 1), let go
    # RELEASE_GAP rows before, a special's motion entered in the stun. Moves that are not pressed from the stun
    # (_stun_early: blocks, walks, dashes, jumps, the X-ray, throws) wait out the stun and run as usual. If he goes
    # on into another move before the press, the pick is called off and the bot blocks on. Measured before
    # (stun_pick_risk.py / stun_pick_value.py, 284 online runs since 12-05): the bot gets the turn this way 3.4
    # times a run (window 0..5); he went on after the pick's row in 6.8% of those and touched unseen in 0.4%; and
    # its attacks that started 4-6 rows after free beat his to the first hit far more often than later ones.
    # stun_pick_ab (train.py --stun-pick ab): one coin per blockstun the pick could be made in; tails, the pick is
    # held back and the stun runs as before, noted "held back (A/B)" (tools/analysis/stun_pick_ab.py compares the two).
    stun_pick = False
    stun_pick_ab = False
    stun_pick_held = 0           # blockstuns the A/B coin held the pick back in
    _pick_draw = None            # (his move hash, the bot's free row, the coin) of the blockstun the coin was for
    _pick_rng = None             # random.Random of the A/B (train.py seeds it from the run's name)
    STUN_PICK_LEAD = 10          # rows before the bot is free the pick is made (a normal after a crouch block: 5-10)
    STUN_PICK_MIN_WINDOW = 0     # his free row minus the bot's at least this
    STUN_PICK_SRC = ("game", "start", "contact")
    STUN_MOTION_MAX = 4          # a special's own motion rows before its button, at most
    STUN_FREE_WORD = {0x4A: 0x0A01, 0x4B: 0x0B00}   # the guard the bot holds on its first free row (recorded)
    stun_pick_tries = 0          # picks made before the bot was free
    stun_picks = 0               # ... whose first press went in from the stun
    stun_pick_waits = 0          # ... of a move that waits for the free row
    stun_pick_aborts = 0         # ... called off (he went on, hit, more hits)
    stun_pick_seen = 0
    last_stun_pick = ""
    _pick_pending = None
    _pick_virtual = None

    def _stun_pick_ready(self) -> bool:
        """The stun wait's row on which the next pick is made (stun_pick); sets _pick_pending and its view."""
        me, opp = self.seen()
        if (me.action >> 8) & 0xFF not in (0x4A, 0x4B) or self._exact_due_at == self._state.frame:
            return False                         # not in blockstun, or an exact punish is still to come
        if (not opp.move_hash or (opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.airborne
                or self.proj_move(opp) or self.block_move_left(opp, opp.move_hash) is not None):
            return False                         # projectiles and blocked slides keep their own punishes
        ew = self.exact_window(opp)
        if ew is None or ew[0] is None:
            return False
        left, window, src, tick = ew
        if (left < 1 or left > self.STUN_PICK_LEAD or window < self.STUN_PICK_MIN_WINDOW
                or src not in self.STUN_PICK_SRC or self._punish_could(me, opp, window)):
            return False
        if self.stun_pick_ab:                    # one coin per blockstun: same move, about the same free row
            h, free_at, d = int(opp.move_hash), int(self._state.frame) + int(left), self._pick_draw
            if d is None or d[0] != h or abs(d[1] - free_at) > 3:
                d = self._pick_draw = (h, free_at, (self._pick_rng or random).random() < 0.5)
                if not d[2]:
                    self.stun_pick_held += 1
                    self._stun_pick_note({"at": int(self._state.frame), "h": h, "left": int(left),
                                          "window": int(window), "src": src}, "held back (A/B)")
            if not d[2]:
                return False
        self._pick_pending = {"h": int(opp.move_hash), "tick": tick, "left": int(left), "window": int(window),
                              "src": src, "at": int(self._state.frame)}
        self._pick_virtual = self._virtual_feat(int(left))
        self._blocked = None                     # no punish fits: the old reflex has nothing to do after it
        self.stun_pick_tries += 1
        return True

    def _punish_could(self, me, opp, window: int) -> bool:
        """A punish reflex would still go for the move the bot is blocking: a punisher fits the exact window or the
        move table's when larger (_punish's rule)."""
        w = window
        b = self._blocked
        if b is not None and b[0] == opp.move_hash and b[1] is not None:
            w = max(w, -int(b[1]))
        gap = abs(opp.y - me.y)
        return any(self._spd(startup) + self.PUNISH_LAG + self._press_pre(m.steps[0]) <= w and gap <= reach
                   for m, startup, reach in (self.punishers or ()))

    def _virtual_feat(self, left: int):
        """A copy of the featurizer moved on `left` rows as if nothing changes but the bot's blockstun ending on its
        first free row into the guard it holds (STUN_FREE_WORD): what the network sees for a pick made on that row.
        Him as the bot sees him now (the delayed row), so the pick knows nothing the reaction delay hides."""
        import copy
        from dataclasses import replace
        f = self.feat
        v = copy.copy(f)
        v.hist = deque(f.hist, maxlen=f.hist.maxlen)
        v._since, v._last_action = list(f._since), list(f._last_action)
        v._hash, v._into = list(f._hash), list(f._into)
        if not f.hist:
            return v
        s, d = f.hist[-1], f.delayed()
        mine, his = (s.p1, d.p2) if self.me == 0 else (s.p2, d.p1)
        word = self.STUN_FREE_WORD.get((mine.action >> 8) & 0xFF)
        free = mine if word is None else replace(mine, action=(int(mine.action) & ~0xFFFF) | word)
        for j in range(1, left + 1):
            m = free if j == left else mine
            p1, p2 = (m, his) if self.me == 0 else (his, m)
            v.push(replace(s, frame=s.frame + j, ticks=s.ticks + j, p1=p1, p2=p2))
        return v

    def _stun_early(self, macro) -> bool:
        """Its first attack press can go in from the blockstun: pressed first (a normal or a string), or after the
        special's own motion only (directions, STUN_MOTION_MAX rows at most)."""
        rows = 0
        for st in macro.steps:
            if int(st.buttons) & self.ATTACK_BTNS:
                return True
            if (st.buttons or st.lead or any(getattr(st, k, False) for k in (
                    "until_hit", "hold", "until_free", "now_hit", "until_getup", "if_down", "guard", "reflex",
                    "until_block"))):
                return False
            rows += st.frames
            if rows > self.STUN_MOTION_MAX:
                return False
        return False

    def _stun_pick_note(self, pend: dict, what: str) -> None:
        self.stun_pick_log.append((pend["at"], pend["h"], pend["left"], pend["window"], pend["src"], what))
        if len(self.stun_pick_log) > 300:
            del self.stun_pick_log[:-300]
        self.stun_pick_seen += 1

    def _stun_pick_go(self, frame, acc: dict, old_block: list, macro, pend: dict, stepping: list) -> bool | None:
        """Play a pick made before the bot was free (stun_pick). True: its steps went from the stun; False: called
        off before its press (he went on, the bot was hit, his move has more hits): the bot blocks on; None: a move
        that is not pressed from the stun (_stun_early): the stun is waited out here and the pick runs as usual."""
        h, early = pend["h"], self._stun_early(macro)
        if not early:
            self.stun_pick_waits += 1
        stepping[0] = False                      # the guard rows below are in the stun: no interruption by it
        n = 0
        while self.helpless() and n < self.STUN_PICK_LEAD + 60:
            me, opp = self.seen()
            if (me.action >> 8) & 0xFF not in (0x4A, 0x4B):
                why = "hit"
            elif (opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.move_hash != h:
                why = "he went on"
            else:
                why = None
                if early:
                    ew = self.exact_window(opp)
                    if ew is None or ew[0] is None:
                        why = "more hits"
                    else:
                        pre, lead = self._press_need(macro)
                        if ew[0] <= pre + lead + self.net_delay + 1 - self.EXACT_MARGIN:
                            break                # its moment
            if why is not None:
                self.stun_pick_aborts += 1
                self._stun_pick_note(pend, f"{macro.name}: called off, {why}")
                return False
            frame(Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)    # the stun wait's guard
            n += 1
        if not early:
            self._stun_pick_note(pend, f"{macro.name}: waited")
            stepping[0] = self.wait_out_stun
            return None
        pre, lead = self._press_need(macro)
        d = Dir.NONE if lead else macro.steps[0].direction(self.facing_right())
        for k in range(pre):
            frame(d, Btn.BLOCK if lead or pre - k > max(self.release_gap, self.PUNISH_PRE) else 0)
            _, live = self.seen()
            if self.helpless() and ((live.action >> 8) & 0xFF not in (0x52, 0x53) or live.move_hash != h):
                self.stun_pick_aborts += 1
                self._stun_pick_note(pend, f"{macro.name}: called off at the press, he went on")
                return False
        self.stun_picks += 1
        self.last_stun_pick = macro.name
        self._stun_pick_note(pend, macro.name)
        stepping[0] = "stun"
        self._steps(macro, frame, acc, old_block, src="stun_pick")
        return True

    # The same for an attack that touched nobody (12-11, train.py --whiff-exact). Online since 12-05: 532 of his misses
    # left 7+ frames with the bot free and in reach of a punish worth 15.7% on average; the old whiff reflex and the
    # network's own picks hit him in 35% of them and made 3.1%. His length comes from the game's row and the recordings
    # (attack_props.miss_window: 238 of 334 moves exactly the row's), and it waits until he hardly ever goes on: a
    # string's next hit comes 1 to 6 frames after the last active one (at end + 5 44% still go on, at end + 6 14%).
    whiff_exact = False
    exact_whiffs = 0

    # 12-11 the takedown read (train.py --slide on; mkx/slide.py has the measurements and the model). Looked at as its
    # motion would begin (b+block 2, f 2) and again as its button goes in (frame(): _slide_check); the button goes in
    # only if it still pays then. Out of blockstun its press lands 2 rows before the bot's first free one (lab 12-11:
    # pressed 5 to 0 rows early it comes out on that row); in the get-up its motion starts on the first get-up row and
    # the press lands on the last (it comes out at once there); in the bot's own recovery the press lands on its first
    # free row + 1 (lab: -2 -> +1, -1 -> +2, 0 -> +3, +1 -> +1, -3 and earlier never).
    slide = None                 # mkx.slide.SlideRead
    SLIDE_GO = 6.0               # % of a bar it has to be worth when its button goes in
    SLIDE_LOOK = 4.0             # ... and when its motion begins
    SLIDE_GAP = 330.0
    # Lab 12-11 13:0x (tools/reversal_lab.py --dir-frames, lab copy, EX takedown): with 1-frame directions it comes
    # out on the row its press lands on from 6 rows before the get-up's end to 1 before (2-frame: 5 to 1), and a press
    # landing on the first free row gives a PLAIN takedown 3 rows late; the 2-frame motion begun on the get-up's first
    # row landed its press 1 row before the end, on that edge (sl1: 2 of 3 get-up takedowns hit first). Out of
    # blockstun 1-frame: pressed 7 rows early to 0, out on row 0. In its own recovery +1 -> +1 every time.
    SLIDE_DIR = 1                # frames each direction of its motion is held (b + block, then f)
    SLIDE_MOTION = 2             # = 2 * SLIDE_DIR
    SLIDE_STUN_ROW = -3
    SLIDE_OWN_ROW = 1
    SLIDE_EVERY = 2              # neutral: a look every 2nd frame
    SLIDE_WATCH = 45             # frames after its button that decide what it did
    # 12-17 (wake-up EX takedown): the spots it may look
    # at (train.py --slide-spots; the online test runs the get-up alone) and, in the get-up, a coin per get-up: the
    # takedown may look at that get-up only when it comes up on (train.py --slide-wake-share; 1 = every get-up, no
    # coin). Each coin goes into wake_td_log (the stats rows' "wake_td"), so the get-ups with and without it compare
    # inside the same matches (tools/analysis/wake_td_ab.py).
    slide_spots = frozenset(("block", "getup", "own", "neutral"))
    slide_wake_share = 1.0

    # 12-18 (NEUTRAL_START, train.py --neutral-start; his 12-17 "my biggest problem w the bot so far is how much it
    # sits and waits for something to react to instead of actually playing", the plan agreed "yes go go"): quiet =
    # both on the ground and free (standing, crouching, a block stance, walking; no dash or run), as the bot sees
    # them, nothing of his flying. quiet_frames(): for how long. PolicyBot.neutral_start_mask asks ns_spell() once a
    # spell is long enough: a coin per quiet spell (NS_SHARE heads), drawn once and logged (ns_log: fight frame,
    # 1 mid / 2 far at the first look, coin), so the spells with and without the rule compare one by one.
    NS_FREE_KINDS = frozenset({0x00, 0x01, 0x02, 0x03, 0x08, 0x09, 0x0A, 0x0B, 0x20})
    NS_TRACK = False
    NS_SHARE = 1.0
    _quiet_t0 = None
    _ns_spell = None
    _ns_on = False

    def _ns_free(self, f) -> bool:
        a = int(f.action) & 0xFFFF
        return (a >> 8) in self.NS_FREE_KINDS and not f.airborne and a != 0x2014 and a not in self.DASHES

    def _track_quiet(self, me, opp) -> None:
        if self._ns_free(me) and self._ns_free(opp) and not self.projectile_out():
            if self._quiet_t0 is None:
                self._quiet_t0 = self._mono
        else:
            self._quiet_t0 = None

    def quiet_frames(self) -> int:
        """Frames both have been free on the ground with nothing going on (NS_TRACK); 0 when not quiet."""
        return 0 if self._quiet_t0 is None else self._mono - self._quiet_t0

    def ns_spell(self, band: str) -> bool:
        """The rule's coin for this quiet spell: drawn and logged at its first look, the same after."""
        if self._quiet_t0 is None:
            return False
        if self._ns_spell != self._quiet_t0:
            self._ns_spell = self._quiet_t0
            self._ns_on = self.NS_SHARE >= 1.0 or self._ns_rng.random() < self.NS_SHARE
            self.ns_log.append((int(self._state.frame), {"mid": 1, "far": 2, "close": 3}.get(band, 2), int(self._ns_on)))
            self.ns_seen += 1
            del self.ns_log[:-300]
        return self._ns_on

    # 12-18 (WAKE_ARMOR, train.py --wake-armor): Jason's get-up loop. A Bear Hug knocks the bot down, his b+1 or 1 is timed to hit as it gets
    # up, the wake guard blocks it and the Bear Hug follows 0-2 free frames after the blockstun (38 of 38 begun in
    # the bot's blockstun grabbed; its jump needs 3 frames to leave the ground): blocking there loses for sure, about
    # half of what the bot lost to him that night. The EX takedown has armor from its first frame (armor_lab 12-11:
    # every hit tried, b+1's both hits and a throw attempt among them, went into it and it still connected) and,
    # pressed 1 to 6 rows before the get-up's end, comes out on that row: through his timed hit, 15%, long before a
    # Bear Hug (17 frames) can start. Online 12-17 it did so once against him (1217_200923: out on get-up row 6, his
    # b+1 into its armor, 15%); his other two get-ups with it were spoilt by the motion hold (frame(): fixed).
    # So against WAKE_ARMOR_CHARS, while his attack (no throw) is due from the row its press lands on to
    # WAKE_ARMOR_LATE frames after the get-up, with a bar it may spend (WAKE_ARMOR_ANY: any bar; else as every EX,
    # the bars above the 2-bar reserve, or all of them while closing): the EX takedown, no read and no coin. While
    # one may come, the wake guard blocks standing: a fresh down from the guard and the takedown's own b read as
    # d,b (the motion hold's case), and the hold would spoil it.
    WAKE_ARMOR = False
    WAKE_ARMOR_ANY = False
    WAKE_ARMOR_CHARS = frozenset({"char_jason_a"})
    WAKE_ARMOR_LATE = 8          # frames after the get-up's end his first active frame may come
    WAKE_ARMOR_WINDOW = (1, 6)   # rows before the get-up's end its press may land on (lab 12-11: out on that row)
    _wa_done = -1                # the get-up (its _getup) it last decided on: one look-out per get-up

    def _wake_armor_base(self, opp) -> bool:
        name = opp.name or ""
        return (name[:-1] + "a" if name.startswith("char_") else name) in self.WAKE_ARMOR_CHARS

    def _wake_armor_bar(self, me, opp) -> bool:
        """A bar the get-up armor may spend: any (WAKE_ARMOR_ANY), else as every EX (_slide_ex_meter)."""
        m = float(me.meter) if self.WAKE_ARMOR_ANY else self._slide_ex_meter(me, opp)
        return m >= 1 / 3 - 1e-6

    def wake_armor_ready(self) -> bool:
        """WAKE_ARMOR may still come at this knockdown / get-up (the wake guard then blocks standing)."""
        if not self.WAKE_ARMOR:
            return False
        me, opp = self.seen()
        if me.action not in self.WAKE_STATES or (self._getup is not None and self._getup == self._wa_done):
            return False
        return self._wake_armor_base(opp) and self._wake_armor_bar(me, opp)

    def _wake_armor(self, frame, acc: dict, old_block: list) -> bool:
        """WAKE_ARMOR in the get-up (act wait): the EX takedown through his timed attack. True if anything was
        played (its motion, even if its button was then held back)."""
        left = self.getup_left()
        if left is None or not self.wake_armor_ready():
            return False
        lands = self.SLIDE_MOTION + int(self.net_delay)      # frames from now to the row its press lands on
        lo, hi = self.WAKE_ARMOR_WINDOW
        if left - lands > hi:
            return False                 # pressed now it would land too early in the get-up: look again
        if left - lands < lo:
            self._wa_done = self._getup  # it would come out after the get-up (a plain one, 3 rows late)
            self.wake_armor_n["late"] += 1 if self.attack_coming() else 0
            return False
        inc = self._incoming()
        if inc is None or inc[0] > left + self.WAKE_ARMOR_LATE:
            return False                 # no attack of his timed on the get-up (yet): look again
        me, opp = self.seen()
        e = movedata.by_hash(opp.name, int(opp.move_hash) & 0xFFFFFFFF) if opp.move_hash else None
        if (e or {}).get("level") == "throw" or self._grab_coming():
            return False                 # a grab beats armor (GRAB_JUMP jumps the Bear Hug)
        if not self._slide_ok(me, opp) or opp.airborne:
            self.wake_armor_n["spot"] += 1
            self._wa_done = self._getup
            return False
        if inc[0] < lands + 1:
            self.wake_armor_n["early"] += 1      # his hit lands before the armor: the guard
            self._wa_done = self._getup
            return False
        self._wa_done = self._getup
        self.wake_armor_n["look"] += 1
        if self._prev_d & int(Dir.LEFT if self.facing_right() else Dir.RIGHT):
            frame(Dir.NONE, Btn.BLOCK)   # back held already: its b would not be a fresh press
            lands += 1

        def check() -> bool:
            me2, opp2 = self.seen()
            left2 = self.getup_left()
            inc2 = self._incoming()
            d = int(self.net_delay)
            if (left2 is None or left2 - d < lo or not self._wake_armor_bar(me2, opp2)
                    or (inc2 is not None and inc2[0] < d + 1)):
                self.wake_armor_n["off"] += 1
                return False
            self.wake_armor_n["ex"] += 1
            if self._slide_pend is not None:
                self._slide_end(*self.fighters())
            self._slide_pend = {"t0": self._mono, "src": "wake_armor", "ex": True, "q": None, "w": 0.0,
                                "his": opp2.life, "my": me2.life, "came": False, "out": None,
                                "gap": round(abs(me2.y - opp2.y)), "his_move": int(opp2.move_hash or 0)}
            return True

        self._slide_check, self._slide_strict = check, True
        try:
            self._steps(self._slide_macros()[1], frame, acc, old_block, src="slide")
        except _Aborted:
            self.release()
        finally:
            self._slide_check, self._slide_strict = None, False
        return True

    def _slide_macros(self) -> tuple:
        if self._slide_m is None:
            from .actions import TAP, macro
            k = self.SLIDE_DIR
            self._slide_m = (macro("slide", ("b+bl", k), ("f", k), ("f+4", TAP), ("n", 2)),
                             macro("slide_ex", ("b+bl", k), ("f", k), ("f+4+bl", TAP), ("n", 2)))
        return self._slide_m

    def _is_takedown(self, name: str, h: int) -> bool:
        k = (name, int(h))
        if k not in self._td_cache:
            self._td_cache[k] = (movedata.by_hash(name, int(h)) or {}).get("func") in ("pFuncTakedown", "pFuncTakedownEX")
        return self._td_cache[k]

    def _slide_ex_meter(self, me, opp) -> float:
        """12-17: the meter the EX takedown may spend. Like every other EX (actions.EX_RESERVE: keep 2
        bars for a combo breaker, all out when closing): the bars above the reserve, or all of them while the bot is
        closing (all_out). Before 12-17 it spent any bar."""
        from . import actions as _actions
        if _actions.EX_RESERVE < 1 or self.all_out(opp):
            return float(me.meter)
        return float(me.meter) - _actions.EX_RESERVE / 3.0

    def _slide_ok(self, me, opp) -> bool:
        """The spots the read was fitted on: both on the ground, him in reach and neither hit, down, thrown nor rising;
        not into a move that is no attack (FREE_MOVES: Ice Parry and Kano's parries catch it, sl1 12-11: 3 of 3
        takedowns into an Ice Parry came to nothing) nor into his ice clone."""
        return (abs(me.z) < 2 and abs(opp.z) < 40 and abs(me.y - opp.y) <= self.SLIDE_GAP
                and (opp.action >> 8) & 0xFF not in (0x46, 0x42, 0x62, 0x12) and opp.action != 0x2003
                and not self.free_move(opp) and not self._slide_clone(me, opp))

    def _slide_clone(self, me, opp) -> bool:
        """His ice clone stands in the takedown's way (in front of him or at him), or he is making one."""
        c = getattr(opp, "clone_y", None)
        if c is not None and (c - opp.y) * (1.0 if opp.y >= me.y else -1.0) < 40.0:
            return True
        return bool(opp.move_hash) and "Clone" in str((movedata.by_hash(opp.name, opp.move_hash) or {}).get("func", ""))

    def _slide_play(self, frame, acc: dict, old_block: list, kind: int, src: str) -> bool:
        """Look; if a takedown pays, play its motion now and its button if a look on that frame still says so. True if
        anything was played."""
        me, opp = self.seen()
        if not self._slide_ok(me, opp):
            return False
        p = self.slide.look(kind)
        if p is None:
            return False
        self.slide_n["look"] += 1
        worth, which = self.slide.worth(p, self._slide_ex_meter(me, opp))
        if worth < self.SLIDE_LOOK:
            return False
        if self._slide_hit_due(self.SLIDE_MOTION + self.net_delay + 1):
            self.slide_n["guarded"] += 1
            return False                 # his hit lands before it begins (sl1 12-11: 3 hit in the motion; the read is
                                         # fitted on spots where the bot was free on the takedown's first frame)
        ex = which == "ex"
        fr = self.facing_right()
        if self._prev_d & int(Dir.LEFT if fr else Dir.RIGHT):
            frame(Dir.NONE, Btn.BLOCK)   # back held already (walking back, a back-block): its b would not be a fresh press
            self.slide_n["fresh"] += 1

        def check() -> bool:
            me2, opp2 = self.seen()
            q = self.slide.look(kind) if self._slide_ok(me2, opp2) else None
            w2 = self.slide.both(q)[ex] if q is not None else -99.0
            if (w2 < self.SLIDE_GO or (ex and self._slide_ex_meter(me2, opp2) < 1 / 3 - 1e-6)
                    or self._slide_hit_due(self.net_delay + 1)):
                self.slide_n["off"] += 1
                return False
            self.slide_n["ex" if ex else "plain"] += 1
            self.slide_n[src] += 1
            if self._slide_pend is not None:
                self._slide_end(*self.fighters())
            self._slide_pend = {"t0": self._mono, "src": src, "ex": ex, "q": q, "w": w2, "his": opp2.life, "my": me2.life,
                                "came": False, "out": None, "gap": round(abs(me2.y - opp2.y)), "his_move": int(opp2.move_hash or 0)}
            return True

        self._slide_check = check
        try:
            self._steps(self._slide_macros()[ex], frame, acc, old_block, src="slide")
        except _Aborted:
            self.release()
        finally:
            self._slide_check = None
        return True

    def _slide_hit_due(self, need: int) -> bool:
        """His hit lands before the takedown's first frame (need = frames to it). Unlike _press_guard_due this also
        looks while the bot is getting up, in blockstun or in its own recovery: p4/sl2 (12-11 13:0x) had 11 of 30 get-up
        takedowns hit on the get-up's first rows by an attack already on its way (Sub-Zero's b+1,2 active while the bot
        still lay; the bot can be hit from the first 0x6202 row), and the guard only looked while the bot was free."""
        inc = self._incoming()
        return inc is not None and inc[0] < need + self.INT_LAG

    def _slide_neutral(self, frame, acc: dict, old_block: list) -> bool:
        if ("neutral" not in self.slide_spots or not self.free() or self.in_flight()
                or self._mono - self._slide_last < self.SLIDE_EVERY):
            return False
        self._slide_last = self._mono
        from .slide import NEUTRAL
        return self._slide_play(frame, acc, old_block, NEUTRAL, "neutral")

    def _slide_stun(self, frame, acc: dict, old_block: list) -> bool:
        """Out of blockstun, once per blocked move, unless the exact punish has an option still to come."""
        if "block" not in self.slide_spots:
            return False
        me, opp = self.seen()
        if ((me.action >> 8) & 0xFF not in (0x4A, 0x4B) or not opp.move_hash
                or self._exact_due_at == self._state.frame):
            return False
        ew = self.exact_window(opp)
        if ew is None or ew[0] is None:
            return False                 # no rule for his move, or it has hits to come
        left, key = ew[0], ("block", opp.move_hash, ew[3])
        if key == self._slide_key or left > self.SLIDE_MOTION + self.net_delay + 1 - self.SLIDE_STUN_ROW:
            return False
        self._slide_key = key
        from .slide import BLOCKED
        return self._slide_play(frame, acc, old_block, BLOCKED, "block")

    def _slide_wait(self, frame, acc: dict, old_block: list) -> bool:
        """In the act wait: out of the bot's get-up or its own move's recovery."""
        from .slide import OWN, RISING
        left = self.getup_left()
        if left is not None:
            if self._getup == self._slide_wake or "getup" not in self.slide_spots:
                return False
            self._slide_wake = self._getup
            if self.slide_wake_share < 1.0:          # 12-17: the get-up coin, drawn once per get-up, logged
                on = self._slide_rng.random() < self.slide_wake_share
                self.wake_td_log.append((int(self._state.frame), int(on)))
                self.wake_td_seen += 1
                del self.wake_td_log[:-300]
                if not on:
                    self.slide_n["coin_off"] += 1
                    return False
            return left >= self.GETUP - 1 and self._slide_play(frame, acc, old_block, RISING, "getup")
        if "own" not in self.slide_spots:
            return False
        me, _ = self.fighters()
        if (me.action >> 8) & 0xFF not in (0x52, 0x53) or abs(me.z) >= 1 or not me.move_hash:
            return False
        key = ("own", me.move_hash, self._my_move_mono)
        if key == self._slide_key:
            return False
        left = self._free_in()
        if left is None or left > self.SLIDE_MOTION + self.net_delay + 1 - self.SLIDE_OWN_ROW:
            return False
        self._slide_key = key
        return self._slide_play(frame, acc, old_block, OWN, "own")

    def _slide_watch(self, me, opp) -> None:
        """What the takedown on its way did: hit (his life went down), blocked (he went into blockstun: a low is only
        blocked crouching), stuffed (the bot was hit out of it), hit_first (hit before it came out) or missed / lost
        (never came out); its damage both ways over SLIDE_WATCH frames."""
        pd = self._slide_pend
        pd["came"] = pd["came"] or (bool(me.move_hash) and self._is_takedown(me.name, me.move_hash))
        came, age = pd["came"], self._mono - pd["t0"]
        if pd["out"] is None:
            if opp.life < pd["his"] - 0.005 and came:
                pd["out"] = "hit"
            elif (opp.action >> 8) & 0xFF in (0x4A, 0x4B) and came:
                pd["out"] = "blocked"
            elif me.life < pd["my"] - 0.005 and (me.action >> 8) & 0xFF == 0x46:
                pd["out"] = "stuffed" if came else "hit_first"
        if age > self.SLIDE_WATCH or opp.life > pd["his"] + 0.05 or me.life > pd["my"] + 0.05:
            self._slide_end(me, opp)

    def _slide_end(self, me, opp) -> None:
        pd, self._slide_pend = self._slide_pend, None
        out = pd["out"] or ("missed" if pd["came"] else "lost")
        self.slide_n[out] += 1
        if pd["src"] == "wake_armor":
            self.wake_armor_n[out] += 1
        q = pd["q"]
        if pd["came"] and q is not None:
            self.slide.note(float(q[1]), out == "blocked")
        self.slide_log.append((pd["t0"], pd["src"], "ex" if pd["ex"] else "plain", round(pd["w"], 1),
                               None if q is None else [round(float(v), 3) for v in q], out, pd["came"],
                               round(max(0.0, 100 * (pd["his"] - opp.life)), 1),
                               round(max(0.0, 100 * (pd["my"] - me.life)), 1), pd["gap"], pd["his_move"]))
        self.slide_seen += 1
        del self.slide_log[:-300]

    def _whiff_exact(self, frame, acc: dict, old_block: list) -> bool:
        """Punish his missed attack when the table has something that touches him before he is free. True if played."""
        me, opp = self.seen()
        if (not me.free or (opp.action >> 8) & 0xFF not in (0x52, 0x53) or not opp.move_hash
                or opp.airborne or opp.block_req == 19):
            return False                         # 19: no hit of its own, a projectile is still out
        if self._sensory is None:
            self._sensory = self._new_sensory()
        now, h = self._state.frame, opp.move_hash
        rc = self._sensory.recovery(1 - self.me, now)
        if (rc is None or rc.reached or (int(rc.move) & 0xFFFFF) != int(attack_props.fold(h), 16)
                or (h, rc.started) == self._whiffed):
            return False
        mw = attack_props.miss_window(opp.name, self._opp_trait_now(opp.name), h)
        since = now - rc.started
        if mw is None or since - self.reaction_delay < mw[1]:
            return False                         # no known length, or he may still go on
        key, window, gap = (h, rc.started), mw[0] - since, abs(opp.y - me.y)
        prev = self._whiff_gap
        self._whiff_gap = (now, gap)
        if prev is not None and prev[0] == now - 1:
            gap += max(-10.0, min(10.0, gap - prev[1])) * 2.5      # off by 6.5 in the median 5 frames on
        opts, need = self._exact_options(me, opp, h, 0, window, gap, 0)
        if not opts:
            if window <= 8:
                self._whiffed = key
                self._exact_note(key, (h, "nothing fits", 0, window, round(gap), "missed"))
            return False
        self._whiffed = key
        self.whiffs_seen += 1
        return self._exact_go(frame, acc, old_block, opts[0], need, key, (h, 0, window, round(gap), "missed"))

    # Punish by recovery (12-04 night): a blocked move with no move-table row
    # (most specials are recorded under a script function's name) gets its
    # window from the game AI's own record instead: frames until he can act
    # again after a hit that was blocked (sensory.recovery: block breakout -
    # ticks since it started; only when the bot's reached-by record says it
    # blocked that move), with the whiff punishers' options (routes and the
    # long-range starters first: these moves often leave him far away).
    # Online 12-04, Sonya's Air Strike (-26 on block in the table, as
    # SO_Airstrike) was blocked 66 times and never punished: she lands
    # 120-190 away, out of every normal's reach, and stays in
    # AirStrikes_Block 13-60 rows (median 23) after the bot is free.
    # 12-04 20:45: a blocked Air Strike bounces her back up. At the bot's
    # first free frame she was still in the air in 6 of 7 blocks in training
    # (lands 2-8 frames later, then ~17 frames of AirStrikes_Block on the
    # ground), and the old airborne check skipped every one. Now, while she is
    # in the air, a punisher's first hit has to come out after she lands
    # (frames to landing from her arc, sensory.land_in; block is held first if
    # it would be early). With no arc to read the bot holds block until she
    # is down (up to AIR_WAIT frames) and judges as on the ground; a punisher
    # that would have to wait longer than that for her landing is skipped. The
    # reach check (20:58) is against where her drift or slide puts her when
    # the punisher's first hit comes out.
    # 12-04 22:00: that slide now comes from the recorded blocks of the same
    # move (movedata.block_slide: median distance she has moved away t frames
    # after the bot is free, data/moves/block_slide.json from
    # tools/block_slide.py), not her speed on the last frame: at the bot's
    # first free frame a blocked Air Strike has her nearly still (in the air
    # or just down) and then carries her ~82 away over the next 16 frames,
    # so the one-frame speed said 0 and punishes started at 135-148 whiffed
    # at ~220. Moves with fewer than 3 recorded blocks keep the one-frame
    # speed. (Online, with the +3 reflex delay, the bot sees the free frame
    # late; the table is still counted from the call, which errs long.)
    # 12-04 22:10: and the reach it is held to is the option's FIRST hit's
    # (first_reach, actions.first_hit_reach, set by train.py), since that hit
    # has to land while he recovers: a string's reach counts later hits (the
    # route R_aura_b12_tight had b+1,2's 230; its b+1 reaches ~210, and from
    # 132+ at the free frame it missed blocked Air Strikes 8 of 8).
    AIR_WAIT = 12
    first_reach: dict = {}

    def _rlog(self, entry: tuple) -> None:
        self.rpunish_log.append(entry)
        self.rpunish_seen += 1
        del self.rpunish_log[:-300]

    def _punish_by_recovery(self, frame, acc: dict, old_block: list, opp, gap: float) -> bool:
        if not (self.whiff_punishers or self.punishers):
            return False
        if self._sensory is None:
            self._sensory = self._new_sensory()
        what = (movedata.by_hash(opp.name, opp.move_hash) or {}).get("func", f"{opp.move_hash:08x}")
        _, live = self.fighters()
        land = 0.0
        waited = 0
        if opp.airborne or live.airborne:
            land = self._sensory.land_in(1 - self.me) if live.airborne else 0.0
            while land is None and waited < self.AIR_WAIT:
                frame(Dir.NONE, Btn.BLOCK)        # no arc to read: block until she is down
                waited += 1
                _, live = self.fighters()
                if (live.action >> 8) & 0xFF not in (0x52, 0x53) or live.move_hash != opp.move_hash:
                    return False                  # she went on into something else
                if not live.airborne:
                    land = 0.0
            if land is None:
                self._rlog((what, None, round(gap), None, None))
                return False
        rc = self._sensory.recovery(1 - self.me, self._state.frame)
        if rc is None or rc.left is None or rc.reached != RESULT_BLOCKED or rc.since > 240:
            return False
        # her speed away from the bot now (a blocked Air Strike slides her back
        # 5-10 a frame: two punishes at 20:55 whiffed at 190-240 that had
        # started at 136 and 187); the reach check uses where that puts her
        # when the hit comes out (slides slow down, so this errs long)
        me_now, live = self.fighters()
        h, vy = self.feat.hist, 0.0
        if len(h) >= 2:
            vy = self.fighters(h[-1])[1].y - self.fighters(h[-2])[1].y
        away = max(0.0, vy if live.y >= me_now.y else -vy)
        gap = max(gap, abs(live.y - me_now.y))
        slide = movedata.block_slide(opp.name, what)    # from the bot's free frame on
        for macro, need, reach in (self.whiff_punishers or self.punishers):
            first = macro.steps[0]
            pre = self._press_pre(first) if first.buttons else 0
            wait = max(0, int(np.ceil(land)) + 1 - (pre + need))   # first hit after she lands
            if wait and first.buttons:
                # the wait holds block, so the press needs the whole gap after
                # it; a motion hold runs down during the wait (no new direction)
                mn = self._motion_need(first.direction(self.facing_right()), first.buttons)
                p2 = max(self.PUNISH_PRE, self.release_gap, mn - wait)
                if p2 != pre:
                    pre = p2
                    wait = max(0, int(np.ceil(land)) + 1 - (pre + need))
            extra = max(0, pre - self.PUNISH_PRE)    # frames the release gap / motion hold add
            if wait > self.AIR_WAIT:
                continue         # a long float (a hover): not on the recovery count alone
            t = wait + pre + self.WHIFF_LAG + need
            if slide:            # never credit for coming closer
                last = len(slide) - 1
                drift = max(0.0, slide[min(waited + t, last)] - slide[min(waited, last)])
            else:
                drift = away * t
            at_hit = gap + drift
            reach = min(reach, self.first_reach.get(macro.name, reach))
            if wait + extra + need + self.WHIFF_LAG <= rc.left and at_hit <= reach:
                if self._ducks(live, macro, ("rec", rc.move, rc.started)):
                    continue
                if self.aura_blocked(macro, wait + pre):
                    self.aura_skips += 1
                    continue
                self.recovery_punishes += 1
                self.last_punish = macro.name
                self._rlog((what, rc.left, round(at_hit), macro.name, round(land)))
                for _ in range(wait):
                    frame(Dir.NONE, Btn.BLOCK)
                for _ in range(pre):                 # the direction alone first
                    frame(first.direction(self.facing_right()), 0)
                try:
                    self._steps(macro, frame, acc, old_block, src="rpunish")
                except _Aborted:
                    self.release()
                return True
        self._rlog((what, rc.left, round(gap), None, round(land)))
        return False

    # Free moves (12-06: Jason's Pursuit was a bot-killing move):
    # moves of his that cannot hit and leave him unable to block until they
    # end, by move-table function -> frames in the move. Measured 12-06
    # (worstmm vs Very Hard Jason 07:54-14:29, 723 Pursuits): plain Pursuit
    # 106 frames (its move-table row: damage 0, active 0, recover 106, -106 on
    # hit and on block), EX Pursuit 54 (no row); his can-block flag was 0 on
    # all 47,522 of those frames and his block_req 19 (no hit of its own);
    # hits on him landed from frame 15 of the move on (none earlier, though
    # nothing was started early enough to tell). The press guard and the
    # passive steps' reflex block read the move as an attack in start-up (it
    # stays in phase 1): the bot blocked through it (int_log "guard" 348
    # times) and started an attack in 2% of the 315 Pursuits begun within 150
    # (51% of the 283 from 300+, mostly spears; EX spear 79 of 93 hit).
    # 15:1x, the same check on every special in the move tables with damage 0
    # and active 0 that the worstmm opponents used (07:54-14:44): exact
    # lengths unhit, can-block 0 throughout, and the bot's attacks begun in
    # them hit: Kitana's Sharpen (54 f, 1,046 of 1,048; 73 of 151 attacks hit,
    # 0 blocked) and EX (30 f, 359 of 359; 9 of 12), Kotal's Sacrifice (63 f,
    # 272 of 275; 41 of 84), Triborg's Stealth (61 f, 193 of 193; 15 of 31)
    # and EX (41 f, 43 of 43), Predator's Stealth (49 f, 271 of 271; 10 of 17)
    # and EX (49 f, 37 of 37). Left out: Jason's Unstoppable (armor: 7 of 56
    # attacks did damage with no hit reaction, 13 hit for none), teleports and
    # Ermac's hover (they move or act). Most Sharpens come while the bot is
    # knocked down, so only some leave time: the bot was free with 30+ frames
    # of his move left in 82 Sharpens, 53 Sacrifices, 32 + 18 Stealths,
    # against 376 EX and 227 plain Pursuits.
    # Now these moves are not attacks to the guards (free_move), and the
    # strongest whiff punisher whose first hit lands by FREE_MARGIN frames
    # before the move ends is played (one per move), from the decision start,
    # passive steps and guard steps. Never one that dashes or runs first:
    # Pursuit stops those (pursuit_on, from its 25th-29th frame).
    FREE_MOVES = {("char_jason_a", "pFuncPursuit"): 106, ("char_jason_a", "pFuncPursuitEX"): 54,
                  ("char_kitana_a", "pFuncSharpen"): 54, ("char_kitana_a", "pFuncSharpenEX"): 30,
                  ("char_aztec_a", "pFuncSacrifice"): 63,
                  ("char_triborg_a", "pFuncStealth"): 61, ("char_triborg_a", "pFuncStealthEX"): 41,
                  ("char_predator_a", "pFuncStealth"): 49, ("char_predator_a", "pFuncStealthEX"): 49,
                  ("char_liukang_a", "pFuncFireFists"): 19, ("char_liukang_a", "pFuncFireFistsEX"): 18}
    # 12-07, Liu Kang's Fire Fists (Flame Fist; Flame Fist users spam the
    # Windmill Punch, which takes big chip through block with the buff on, and the
    # bot "gets too defensive"). A buff (move table: damage 0, active 0; 34 frames,
    # EX 19), and its row lets it be cancelled from frame 15 (cancel 15; the online
    # Fire Fists ran 34 frames 9 times, 15 into a Windmill 5 times, EX 19 or 18).
    # His fastest Flame Fist special from that cancel starts up in 4 (Dragon
    # Pounce), so its frames here are 15 + 4 = 19 (EX 18, its own end): the punish
    # lands before anything from the cancel can. After a blocked Windmill the bot
    # was free with 30 frames of a Fire Fists left 10 times and pressed nothing.
    # 12-11 (Sub-Zero Unbreakable): the Ice Parry trap caught the bot every
    # time. A parry stance catches any attack in its active frames (tonight 59 Ice Parries; the bot was frozen,
    # action 0x142, in 43, about 15% each; caught: strings, specials, EX Hell Fire, a forward throw) and leaves him
    # stuck after them. Counted from the frame the bot first sees the move (online recordings 12-0x..12-11): a whiffed
    # Ice Parry runs 52-55 frames and its catches came at 1-33 (EX: catches at 1-32, no whiffed one recorded; the move
    # table gives it 10 frames less than the plain one); Kano's High Parry 40-44, catches at 3-24; Low Parry 32-35
    # (move table 37, active to 20). FREE_FROM: no punish lands before this frame of the move (the stance can still
    # catch until then); PolicyBot.PARRY_HOLD holds the network's attacks until then too.
    FREE_MOVES.update({("char_subzero_a", "pFuncIceParry"): 54, ("char_subzero_a", "pFuncIceParryEX"): 44,
                       ("char_kano_a", "pFuncHighParry"): 40, ("char_kano_a", "pFuncLowParry"): 32})
    FREE_FROM = {("char_subzero_a", "pFuncIceParry"): 36, ("char_subzero_a", "pFuncIceParryEX"): 36,
                 ("char_kano_a", "pFuncHighParry"): 30, ("char_kano_a", "pFuncLowParry"): 22}
    FREE_FIRST_HIT = 15
    FREE_MARGIN = 2

    def free_move(self, opp) -> int:
        """Frames in his current move if it is one of FREE_MOVES (by his
        character and the move's function), else 0."""
        h = int(getattr(opp, "move_hash", 0) or 0)
        if not h:
            return 0
        key = (opp.name, h)
        n = self._free_cache.get(key)
        if n is None:
            e = movedata.by_hash(opp.name, h) or {}
            base = opp.name[:-1] + "a" if str(opp.name).startswith("char_") else opp.name
            n = self._free_cache[key] = int(self.FREE_MOVES.get((base, e.get("func", "")), 0))
        return n

    def free_from(self, opp) -> int:
        """The first frame of his free move a punish may land on (FREE_FROM: a parry stance still catches before it;
        else FREE_FIRST_HIT)."""
        h = int(getattr(opp, "move_hash", 0) or 0)
        e = (movedata.by_hash(opp.name, h) or {}) if h else {}
        base = opp.name[:-1] + "a" if str(opp.name).startswith("char_") else opp.name
        return int(self.FREE_FROM.get((base, e.get("func", "")), self.FREE_FIRST_HIT))

    def _free_punish(self, frame, acc: dict, old_block: list) -> bool:
        """Play the strongest whiff punisher that lands while he is in a free
        move (FREE_MOVES). True if it played."""
        if not self.free_punish or not self.whiff_punishers:
            return False
        me, opp = self.seen()
        total = self.free_move(opp)
        if not total or not me.free:
            return False
        _, live = self.fighters()
        if live.move_hash != opp.move_hash or self._opp_move[0] != live.move_hash:
            return False             # over by now (the bot sees him late)
        start = self._opp_move[1]
        if self._free_done == (live.move_hash, start):
            return False
        self._free_done = (live.move_hash, start)
        self.free_seen += 1
        elapsed = self._mono - start
        gap = abs(live.y - me.y)
        first_from = self.free_from(live)        # 12-11: a parry's stance catches until then
        what = (movedata.by_hash(live.name, live.move_hash) or {}).get("func", f"{live.move_hash:08x}")
        for macro, need, reach in self.whiff_punishers:
            if self._neutral_dash_cached(macro.steps):
                continue
            first = macro.steps[0]
            pre = self._press_pre(first) if first.buttons else 0
            t_hit = pre + self.net_delay + self.WHIFF_LAG + need     # frames from now to its first hit
            if elapsed + t_hit > total - self.FREE_MARGIN:
                continue
            if gap > min(reach, self.first_reach.get(macro.name, reach)):
                continue
            if self._ducks(live, macro, ("free", live.move_hash, start)):
                continue             # a high over his crouching move (punish_crouch)
            wait = max(0, first_from - (elapsed + t_hit))
            if self.aura_blocked(macro, wait + pre):
                self.aura_skips += 1
                continue
            self.free_punishes += 1
            self.last_punish = macro.name
            self.free_log.append((what, total - elapsed, round(gap), macro.name, wait))
            del self.free_log[:-300]
            for _ in range(wait):
                frame(Dir.NONE, 0)
            for _ in range(pre):     # the direction alone first (block let go in time)
                frame(first.direction(self.facing_right()), 0)
            try:
                self._steps(macro, frame, acc, old_block, src="free")
            except _Aborted:
                self.release()
            return True
        self.free_log.append((what, total - elapsed, round(gap), None, 0))
        del self.free_log[:-300]
        return False

    # Blocked projectiles (12-07): his projectile specials keep him in phase 1 after
    # the bot blocks the projectile, so _punish's phase-3 check passed over them, and
    # the window the move table gives (block advantage) is right only when it touches
    # on its first active frame; from range it touches later and leaves less. His
    # frames in the move to his first can-block frame are fixed, by function, measured
    # on the offline runs vs Dragon's Fire Liu Kang (scratchpad totals.py; blocked and
    # still in it on the bot's free frame): Low Dragon Fire 47 (516 of 517), Dragon
    # Fire 62 or 59 (133 and 43 of 192; 10 at 73, 4 at 76), EX 57 or 58 (143 and 68
    # of 213; one 54). The smaller is used. Windows on the bot's free frame: 20, 25
    # and 10 frames at the median; gaps 163-184 (p90 264). The strongest whiff
    # punisher whose first hit lands by FREE_MARGIN before then, in first-hit
    # reach (spear and teleport reach anything but need 25+), one per projectile.
    PROJ_MOVES = {("char_liukang_a", "pFuncDragonFireLow"): 47, ("char_liukang_a", "pFuncDragonFire"): 59,
                  ("char_liukang_a", "pFuncDragonFireEX"): 57}

    def proj_move(self, opp) -> int:
        """His frames to can-block in his current move if it is one of PROJ_MOVES, else 0."""
        h = int(getattr(opp, "move_hash", 0) or 0)
        if not h:
            return 0
        key = (opp.name, h)
        n = self._bproj_cache.get(key)
        if n is None:
            e = movedata.by_hash(opp.name, h) or {}
            base = opp.name[:-1] + "a" if str(opp.name).startswith("char_") else opp.name
            n = self._bproj_cache[key] = int(self.PROJ_MOVES.get((base, e.get("func", "")), 0))
        return n

    def _proj_punish(self, frame, acc: dict, old_block: list) -> bool:
        """After a blocked projectile (PROJ_MOVES), play the strongest whiff punisher
        that lands before he can block. True if it played."""
        if not self.whiff_punishers:
            return False
        me, opp = self.seen()
        total = self.proj_move(opp)
        _, live = self.fighters()
        if (not total or not me.free or live.move_hash != opp.move_hash
                or self._opp_move[0] != live.move_hash):
            return False             # over by now (the bot sees him late)
        start = self._opp_move[1]
        if self._bproj_done == (live.move_hash, start):
            return False
        self._bproj_done = (live.move_hash, start)
        self.bproj_seen += 1
        elapsed = self._mono - start
        gap = abs(live.y - me.y)
        what = (movedata.by_hash(live.name, live.move_hash) or {}).get("func", f"{live.move_hash:08x}")
        for macro, need, reach in self.whiff_punishers:
            if self._neutral_dash_cached(macro.steps):
                continue
            first = macro.steps[0]
            pre = self._press_pre(first) if first.buttons else 0
            t_hit = pre + self.net_delay + self.WHIFF_LAG + need     # frames from now to its first hit
            if elapsed + t_hit > total - self.FREE_MARGIN:
                continue
            if gap > min(reach, self.first_reach.get(macro.name, reach)):
                continue
            if self._ducks(live, macro, ("proj", live.move_hash, start)):
                continue             # a high over his crouching move (punish_crouch)
            if self.aura_blocked(macro, pre):
                self.aura_skips += 1
                continue
            self.bproj_punishes += 1
            self.last_punish = macro.name
            self.bproj_log.append((what, total - elapsed, round(gap), macro.name))
            del self.bproj_log[:-300]
            for _ in range(pre):     # the direction alone first (block let go in time)
                frame(first.direction(self.facing_right()), 0)
            try:
                self._steps(macro, frame, acc, old_block, src="proj")
            except _Aborted:
                self.release()
            return True
        self.bproj_log.append((what, total - elapsed, round(gap), None))
        del self.bproj_log[:-300]
        return False

    # Whiff punish (12-03): the opponent's move is past its active frames,
    # touched nobody, and leaves it frames of recovery: play the strongest
    # option whose first hit can be out in time and reaches. Exact numbers
    # from the game AI's own record of that move (mkx/sensory.py: frames left
    # = miss breakout - ticks since it started; "touched nobody" = the bot's
    # reached-by record is not this move). (macro, frames to its first hit,
    # reach), strongest first (actions.whiff_options); empty = off.
    whiff_punishers: list = []
    whiff_dry_run = False      # count what would be played, play nothing
    WHIFF_LAG = 1

    def _whiff(self, frame, acc: dict, old_block: list) -> bool:
        """Play a whiff punisher if one is due. True if it played."""
        if self.whiff_exact and self.punish_table:
            return self._whiff_exact(frame, acc, old_block)
        if not self.whiff_punishers:
            return False
        me, opp = self.seen()
        if (not me.free or (opp.action >> 8) & 0xFF not in (0x52, 0x53)
                or opp.airborne or opp.block_req == 19):
            return False       # 19 = no hit of its own: a projectile is still out
        if self._sensory is None:
            self._sensory = self._new_sensory()
        rc = self._sensory.recovery(1 - self.me, self._state.frame)
        if (rc is None or rc.left is None or rc.reached
                or rc.since - self.reaction_delay <= rc.props.end
                or (rc.move, rc.started) == self._whiffed):
            return False
        self._whiffed = (rc.move, rc.started)
        self.whiffs_seen += 1
        gap = abs(opp.y - me.y)
        what = (movedata.by_hash(opp.name, opp.move_hash) or {}).get("func", f"{rc.move:08x}")
        for macro, need, reach in self.whiff_punishers:
            first = macro.steps[0]
            pre = self._press_pre(first) if first.buttons else 0
            if need + self.WHIFF_LAG + max(0, pre - self.PUNISH_PRE) <= rc.left and gap <= reach:
                if self._ducks(opp, macro, ("whiff", rc.move, rc.started)):
                    continue         # a high over his crouching move (punish_crouch)
                if self.aura_blocked(macro, pre):
                    self.aura_skips += 1
                    continue
                self.whiff_log.append((what, rc.left, round(gap), macro.name))
                self.whiff_would[macro.name] += 1
                if self.whiff_dry_run:
                    return False
                self.whiff_punishes += 1
                self.last_whiff = macro.name
                for _ in range(pre):     # the direction alone first (block let go in time)
                    frame(first.direction(self.facing_right()), 0)
                try:
                    self._steps(macro, frame, acc, old_block, src="whiff")
                except _Aborted:
                    self.release()
                return True
        self.whiff_would["(none fits)"] += 1
        self.whiff_log.append((what, rc.left, round(gap), None))
        return False

    # Anti-air (12-03): the opponent is in a jump arc that comes down within
    # reach: start the anti-air so its first hit is out AA_LEAD frames before
    # they land. Frames to landing come from the arc's own countdown
    # (sensory.land_in: LaunchAndLandInfo, one per frame, 40 for a forward or
    # back jump, 39 straight up, measured 12-03). Only a jump the bot has seen
    # counts (the delayed opponent is already in the air); back jumps do not.
    # Tested 12-03 with d2 vs the Very Hard Hellfire Scorpion AI (it jumps in
    # ~6 times a minute, all forward jumps): first hit out 2 / 4 / 6 / 8
    # frames before they land hit 33 / 39 / 56 / 80% (too late, their jump
    # attack lands first), 10 hit 48 of 49, 12 / 14 / 16 hit 86 / 85 / 85%
    # (the misses mostly cross-ups); at 10 the bot fires near the top of the
    # arc, 19 frames before landing, at gaps of 0-141 (the predicted landing
    # spot was noisy, so the reach check uses the gap at that moment).
    # Final check at 10 (two copies, 15 game minutes each, half on): 81 of 90
    # hit; life dealt per minute 81-83% with, 18% without; taken 90-97% with,
    # 95-101% without.
    # (macro, frames to its first hit, reach); None = off.
    antiair: tuple | None = None
    antiair_dry_run = False
    AA_LEAD = 10
    AA_LATE = 2        # still fire up to this many frames after the ideal moment

    def set_aa_lead(self, lead: int) -> None:
        """12-14 (train.py --aa-lead): the anti-air's lead before his landing, the net delay added as in __init__.
        Online since 12-06 (data/agents/1214_0609_d2_timing) the reflex d2 shows a median 21-23 frames after his
        take-off and wins while it shows by about 1 frame after his air attack starts (his start a median 21 online):
        firing it 3-4 frames earlier (13-14 here) replays at +1.9 to +2.5% of a bar a d2 [+0.8, +4.4 at 4], 6 or
        more earlier loses (it whiffs before he is in reach). The CPU's air attack is set off by the bot's own
        press, so copies cannot show it (the lab test of 12-03 above was against the CPU)."""
        self.AA_LEAD = int(lead) + self.net_delay

    # Anti-air by his spot (12-05, --aa-box). In the h6 runs a d2 against a
    # forward jump hit 75-92% when he was 40-80 units in front of the bot and
    # 120+ up on its first active frame (2,776 hits), 31-59% at 100-140 out and
    # ~50% or less once over or past the bot; the policy's d2 picks 22-26 frames
    # before his landing netted +0.13-0.16 a press (life dealt - taken over 90
    # frames), 27-36 frames before +0.06, and the reflex (AA_LEAD 10) hit
    # 39-74%. Every character's forward jump follows the same path
    # (mkx/jumps.py), so from where he left the ground and the frames since, the
    # env knows where he will be when a d2 pressed now comes out (_aa_spot)
    # and presses it once he will be
    # inside AA_BOX_NEAR..AA_BOX_FAR in front and AA_BOX_LOW up: the reflex
    # fires then (no reach check: the box is the reach), and a d2 the policy
    # picks earlier is held (block) until then. Juggles are not his jump (a hit
    # ends the tracking), so combo-ender d2s are untouched. A jump that never
    # comes into the box (lands short) keeps the old timing.
    aa_box = False
    # Early anti-air hold (12-12, train.py --aa-early; the anti-air was too predictable; that
    # night 8 of 9 policy d2s into his jump missed and ate it, all pressed 0-12 frames after he left the ground).
    # Online 12-05..12-12 (true-combo scoring: the first hit within 45 frames of the press decides, then that
    # side's whole combo), the policy's d2 with him in his own jump, by frames since he left the ground at the
    # press: 0-5 landed 47.5% / punished 47.5%, net -0.6% of a bar a press (40); 6-10 +5.7 (38); 11-15 89% / 9%,
    # +10.6 (55); 16-20 +7.5 (49); 21-30 -0.4 (31). The 12-10..12 runs alone have the same shape (0-5 +0.1,
    # 6-10 +2.4, 11-15 +12.5). aa_early = N (frames): a d2 the policy picks fewer than N frames after his
    # take-off (a jump of his own: not a juggle, not a back jump) waits, blocking, and goes out N frames after it
    # (press log 'pick_aa'; counted in aa_holds / aa_hold_fired / aa_hold_dropped as for aa_box, which is off
    # online). Dropped when he lands or is hit, or the bot is hit or blocks meanwhile. Not in the bot's get-up
    # (the wake rules time that d2). 0 = off.
    aa_early = 0
    AA_EARLY = 11
    # Flame Aura anti-air (12-09, train.py --aa-aura on; the flame aura as an
    # anti-air leads to a free combo, unlike a simple d2). The aura's first hit is 22
    # frames after its first input (the d2's 9), so it goes near his take-off:
    # AA_AURA_LEAD frames before he lands (the net delay added as for AA_LEAD), only
    # against his own forward jump seen from its take-off (_track_jump: 0x2004; a
    # straight-up or back jump would leave the bot -11 in an aura he blocks), with
    # no aura burning (aura_left) and him within its reach then; on a hit the aura
    # routes' tail follows (the macro, actions). Otherwise the d2 keeps its own
    # timing later in the jump. (macro, frames to its first hit, reach); None = off.
    # Lab (tools/jumpin_lab.py, 12-09): lead 12 met every forward-jump script but the
    # kick 14 frames up 8 of 8; pressed later it is still starting when a kick 22 up
    # arrives, but up to lead 8 it still beat the d2 (online-weighted net +23.3 against
    # +9.2), so a jump seen late still gets it: AA_AURA_LATE. The jump is tracked from
    # its first frame over 1 up, when his landing is 38 away: leads over 13 never fire.
    antiair_aura: tuple | None = None
    AA_AURA_LEAD = 12
    AA_AURA_LATE = 4
    # 12-11 (the aura anti-air has a big upside when it lands, but its first version was
    # wrong): online 12-05..12-11 its first hit came 26-32 frames after his take-off (the d,b,4 motion
    # alone is 4 frames before its button), after most air attacks (811 jump-in attacks: start p25 18,
    # median 23 frames after take-off); when it hit first the true combo was 34.3% in 12 of 25 (the
    # rest: his breakers), the d2's 14.0. AA_AURA_SQUAT fires it from his forward jump's squat: 0x2004
    # while still on the ground, seen 2-4 frames before he leaves it in most online jumps (the airborne
    # timing above stays for a jump first seen in the air). Only within AA_SQUAT_FRESH frames of the
    # squat's first frame (the bot busy then: the airborne timing takes it).
    AA_AURA_SQUAT = False
    AA_SQUAT_FRESH = 3
    AA_BOX_FAR = 80
    AA_BOX_NEAR = -20
    AA_BOX_LOW = 120
    AA_HOLD_MAX = 45

    def _track_jump(self) -> None:
        """aa_box: follow the seen opponent's own forward jump (0x2004 on the
        first frame he is off the ground); drop it once he lands or is hit."""
        me_s, opp = self.fighters(self.feat.delayed())
        air = opp.z > 1
        if not air and opp.action == jumps.FORWARD_JUMP:
            if self._opp_act_prev is not None and self._opp_act_prev != jumps.FORWARD_JUMP:
                self._squat = self._mono         # 12-11: his forward jump's squat, still on the ground
        else:
            self._squat = None
        self._opp_act_prev = opp.action
        if not air or (opp.action >> 8) & 0xFF not in (0x20, 0x52, 0x53):
            self._jump = None
        elif self._jump is None and self._opp_air_prev is False and opp.action == jumps.FORWARD_JUMP:
            self._jump = (self._mono, opp.y, 1.0 if me_s.y > opp.y else -1.0)
        self._opp_air_prev = air

    # 12-11, the aura anti-air fixed (mkx/air_read.py, train.py --air-read on): each of his forward
    # jumps at a bot able to act is watched from its take-off (_air_watch), AirRead keeps what he does in
    # them, and the answer to the next one is the one worth most at that distance: the aura (only when it
    # can start by AIR_AURA_BY frames after he leaves the ground: its flames are up 16 frames after it
    # starts and he lands on the 38th), the d2 at its own time, or nothing (the guard). None = off, the
    # aura and the d2 as before.
    air = None
    AIR_AURA_BY = 2
    # 12-14 (train.py --air-d2-under 300): the d2, not the aura, when his take-off gap is from AIR_D2_FROM to under
    # air_d2_under; past it the air read chooses as before. Online since 12-06 (data/agents/1214_0530_aa_chooser, free
    # forward jumps from 100-350): the aura goes in a median 6 frames after his take-off, so his air attacks that start
    # within 21 frames hit first (the aura -4.7 and -11.6% of a bar a jump there, the d2 +6.5 and +9.7); d2 under 300,
    # the aura from 300: +6.3% of a bar a jump over always the aura [+1.9, +10.8] (426 jumps; held-out days +13.4
    # [+6.1, +20.0] on 13 d2 answers), about +1.4% of a bar a round, half of it against Reptile players. The CPU's
    # jump-ins follow a script per character (the aura wins there), so copies cannot decide it. Needs --air-read.
    air_d2_under = 0.0
    AIR_D2_FROM = 100.0

    def _air_watch(self) -> None:
        """Follow his forward jump as the bot sees it: his first air attack, its kind and its frame."""
        me, opp = self.fighters(self.feat.delayed())
        cur = self._air_cur
        if self._jump is not None and (cur is None or cur["t0"] != self._jump[0]):
            # a jump inside his own combo is no jump-in: 371 of the 958 forward jumps online met a bot in
            # hitstun, most with a move at once (they had made the aura look far worse than it is)
            free = (me.action >> 8) & 0xFF not in (0x46, 0x4A, 0x4B) and me.life > 0
            self.air.opponent(opp.name)
            self._air_cur = cur = {"t0": self._jump[0], "gap": abs(opp.y - me.y), "free": free, "kind": None,
                                   "a": None, "pick": None, "aura": False, "done": False}
        if cur is None or cur["done"]:
            return
        t = self._mono - cur["t0"]
        k = (opp.action >> 8) & 0xFF
        if k in (0x52, 0x53) and opp.z > 1:
            if cur["a"] is None:
                cur["a"] = t
            if cur["kind"] is None and int(getattr(opp, "move_hash", 0) or 0):
                cur["kind"] = air_read.kind_of((movedata.by_hash(opp.name, opp.move_hash) or {}).get("func"))
        landed, hit = opp.z <= 1 and t > 3, k == 0x46
        if not (landed or hit or t > 75):
            return
        cur["done"] = True
        kind = cur["kind"] or ("special" if cur["a"] is not None else "empty" if landed and not hit else None)
        if cur["free"] and kind is not None:
            self.air.add(kind, cur["gap"], cur["a"])
        self.air_log.append((cur["t0"], round(cur["gap"]), cur["pick"], kind, cur["a"], cur["aura"]))
        self.air_seen += 1
        del self.air_log[:-300]

    def _air_pick(self) -> str | None:
        """AirRead's answer to the jump he is in (None: no jump watched); settled the first time it is asked,
        the aura only while it can still start in time with none burning."""
        cur = self._air_cur
        if cur is None or cur["done"] or self._jump is None or cur["t0"] != self._jump[0]:
            return None
        in_time = (self._mono - cur["t0"] <= self.AIR_AURA_BY and self.aura_left(self.net_delay + 4) == 0
                   and not self.slowed(self.SPD_LEAD))     # 12-14: the aura is stuffed while slowed (Speedster)
        if cur["pick"] is None or (cur["pick"] == "aura" and not cur["aura"] and not in_time):
            answers = ("aura", "d2", "guard") if in_time and self.antiair_aura is not None else ("d2", "guard")
            if self.d2_ban and not self.d2_antiair:
                answers = tuple(a for a in answers if a != "d2")
            if self.air_d2_under and "d2" in answers and self.AIR_D2_FROM <= cur["gap"] < self.air_d2_under:
                cur["pick"] = "d2"                     # 12-14 the gap rule (air_d2_under)
                self.air_d2_rule += 1
            else:
                cur["pick"] = self.air.pick(cur["gap"], answers)
        return cur["pick"]

    # 12-11 (train.py --jumpin-block on): his forward jump comes down within reach and the bot waits,
    # crouches or walks back: it stands and blocks from JB_FROM frames after his take-off on. These moves
    # blocked only once his attack showed (attack_coming), 3 frames and more too late online (his air attack
    # lands a median 5 frames after the bot first sees it, the bot's block takes 3 to reach the game): of 43
    # real jump-ins online that hit the bot clean while it pressed nothing, 18 hit it in the air phase, 8
    # of them in a wait or crouch it had picked with him in the air, 17% of a bar each.
    jumpin_block = False
    track_jumps = False      # 12-18: follow his forward jumps (_track_jump) for PolicyBot.D2_AIR_FWD too
    JB_FROM = 13
    JB_REACH = 190.0

    def jump_landing(self) -> tuple[int, float] | None:
        """(frames since he left the ground as they will be when an input set now shows, how far from the
        bot he comes down) for the forward jump he is in; None without one."""
        if self._jump is None:
            return None
        t0, y0, way = self._jump
        me, opp = self.seen()
        end = jumps.at(opp.name, jumps.frames(opp.name) - 1)
        if end is None:
            return None
        return self._mono - t0 + self.reaction_delay + self.net_delay, abs(y0 + way * end[0] - me.y)

    # 12-11 getting up (train.py --wake-air on). Online, 2,168 get-ups in 644 minutes: the get-up (0x6202) is 9 frames
    # long every time, what is pressed in it is lost and the next frame takes any input. The pick used to be made once
    # that frame was seen, so its input landed net_delay frames into the rise (64 times he hit first, -2.5% of a bar);
    # with wake_lead it is made with link_lead frames of the get-up left.
    # And 375 of them had him in the air within 330 units. d+2 on the first frame: +11.6% of a bar (se 1.5) when he had
    # left the ground 10-19 frames before, +6.0 (2.4) at 20-29, -1.8 later; a block +2.3, -2.3, -2.2; every other
    # attack -3.5 to -6. So: the uppercut up to WA_LAST frames after his take-off, then a standing block, nothing else.
    wake_lead = False
    wake_air = False
    # 12-12: d2 spam under pressure was losing matches, so d2 is banned except inside
    # combo routes (train.py --d2-ban). Here: no d+2 anti-air (the aura where AirRead or the
    # aura's own timing has it, else the bot just blocks), AirRead chooses between the aura and the
    # guard only, and the get-up call under his jump is the standing block. PolicyBot.D2_BAN takes the
    # d2 pick away; routes that end in d+2 (R_123, 1,2,3's run-in d+2) are combos and stay.
    d2_ban = False
    aa_d2_banned = 0       # frames the d+2 anti-air was reached and skipped (d2_ban on)
    # 12-13: d2 allowed back as an anti-air (train.py --d2-antiair, on by default): with d2_ban on, the
    # d+2 anti-air, AirRead's d2 and the get-up call's d2 under his jump stay; only ban_d2()'s ground lists go.
    d2_antiair = False

    def ban_d2(self) -> int:
        """d2_ban on (12-12), and the standalone d2 out of every list the env picks moves from by itself:
        punishers (the predictive and free punishes), whiff_punishers, interrupters, dodgers and the exact
        punish table's options (it had the d2 at 13.1). Routes that end in d+2 are other macros and stay.
        Returns how many entries went."""
        self.d2_ban = True

        def is_d2(x) -> bool:
            m = x[0] if isinstance(x, tuple) else x
            return getattr(m, "name", None) == "d2"
        gone = 0
        for attr in ("punishers", "whiff_punishers", "interrupters", "dodgers"):
            v = getattr(self, attr, None)
            if isinstance(v, list):
                keep = [x for x in v if not is_d2(x)]
                gone += len(v) - len(keep)
                setattr(self, attr, keep)
        pt = getattr(self, "punish_table", None)
        if pt is not None and getattr(pt, "options", None):
            keep = [o for o in pt.options if getattr(o[1], "name", None) != "d2"]
            gone += len(pt.options) - len(keep)
            pt.options = keep
        return gone
    # 12-12 10:2x (train.py --wake-pick N): the first pick after a knockdown is made with N rows of the get-up left.
    # Measured (PLAN 12-12 10:2x): block held from 3+ rows before the get-up ends stops meaty attacks (people: 2 of
    # 31 hit through a standing guard, copies 0 of 105); held 1-2 rows, 64-97% hit. wake_lead lets go with link_lead
    # (2) rows left, one short for a guard. A guard pick (its first step a guard) holds block from that row to the
    # end of the get-up, then plays as usual; any other pick waits, with the wake-up guard's frames, until link_lead
    # rows are left, where wake_lead lets go, then plays as usual. No rule picks: the network sees the get-up
    # (kind 0x62 and its frames). 0 = off.
    wake_pick = 0
    wake_picks = 0               # picks made in the get-up (wake_pick)
    wake_pick_guards = 0         # ... that were guards, held from there
    wake_pick_waits = 0          # frames those picks spent in the get-up before playing
    _wake_pending = None
    GETUP = 9
    WA_GAP, WA_LAST = 330.0, 24

    # 12-14 (train.py --speedster on): Reptile (Nimble)'s Speedster (pFuncSpeedster, a 61-frame cast; pFuncSpeedsterEX,
    # 31) makes the bot's start-ups about 1.5x as long (7 -> 11, 20 -> 30) from about 50 frames into his cast (EX 30)
    # until he is hit or 287 frames from its start (EX 262): 979 of 981 bot moves in that window slowed, 3 of 3,995
    # after he was hit; no other character or move does it (data/agents/1214_0356_slowdown). It costs the bot about
    # 0.18 bars a round online against him: damage taken triples in the window and 66% of the bot's moves are hit in
    # their own start-up (1214_0453_speedster_cost). So, while slowed: the bot's start-ups count 1.5x in the punish,
    # interrupt and d2 anti-air timing (_spd), no flame-aura anti-air (stuffed 85% there; _air_pick, _antiair), and
    # PolicyBot.SPEEDSTER keeps only guards, d2, the EX teleport and the X-ray as picks.
    SPEEDSTER = {0x6094831A: (50, 287), 0x0297C069: (30, 262)}   # his cast's hash: (onset, end), frames from his start
    SPD_LEAD = 6           # a pick or reflex this close before the onset already counts as slowed (press to start)

    def _track_speedster(self, opp) -> None:
        """Watch for his Speedster cast (as the bot sees him) and end the slow at his hit reaction."""
        h, seen = self._opp_seen_move
        win = self.SPEEDSTER.get(h)
        if win is not None and seen - self.reaction_delay != self._spd_t0:
            self._spd_t0 = seen - self.reaction_delay
            self._spd_on, self._spd_end = self._spd_t0 + win[0], self._spd_t0 + win[1]
            self.speedster_casts += 1
            return
        if self._spd_t0 < self._mono < self._spd_end and (int(opp.action) >> 8) & 0xFF in (0x46, 0x42):
            self._spd_end = self._mono          # hit before the onset: no slow; hit in the window: it is over
            self.speedster_hit += 1

    def slowed(self, lead: int = 0) -> bool:
        """His Speedster slows the bot's start-ups now, or will within `lead` frames (Env.speedster on)."""
        return self.speedster and self._spd_on - lead <= self._mono < self._spd_end

    def _spd(self, frames: int) -> int:
        """One of the bot's start-ups as it is now: 1.5x, rounded up, while slowed (SPD_LEAD ahead)."""
        return -(-int(frames) * 3 // 2) if self.slowed(self.SPD_LEAD) else frames

    def _track_wake(self, me, opp_seen) -> None:
        if me.action != self.RISE:
            self._getup = None
        elif self._getup is None:
            self._getup = self._mono
        if abs(opp_seen.z) <= 1:
            self._off_ground = None
        elif self._off_ground is None:
            self._off_ground = self._mono

    def getup_left(self) -> int | None:
        """Frames until the bot's first free one while it gets up (0x6202); None otherwise."""
        if self._getup is None:
            return None
        return max(0, self.GETUP - (self._mono - self._getup))

    def wake_call(self) -> str | None:
        """'d2' or 'block' for a pick that will land on the first frames of the bot's rise with him in the air near it
        (wake_air); None when the rule says nothing."""
        if not self.wake_air or self._off_ground is None:
            return None
        me, opp = self.seen()
        left = self.getup_left()
        if left is None or abs(me.y - opp.y) > self.WA_GAP or (opp.action >> 8) & 0xFF not in (0x20, 0x52, 0x53):
            return None
        up = self._mono - self._off_ground + self.reaction_delay + max(left, self.net_delay)
        return "d2" if up <= self.WA_LAST and not (self.d2_ban and not self.d2_antiair) else "block"

    def jump_block_due(self) -> bool:
        if not self.jumpin_block or abs(self.seen()[0].z) >= 1:
            return False
        got = self.jump_landing()
        return got is not None and got[0] >= self.JB_FROM and got[1] <= self.JB_REACH

    def _aa_spot(self, pre: int, later: int = 0) -> tuple[float, float] | None:
        """aa_box: (units in front of the bot, height) of the tracked jumper on
        the first active frame of the anti-air pressed `later` frames from now
        after `pre` frames of its direction alone; None without a tracked jump."""
        if self._jump is None or self.antiair is None:
            return None
        t0, y0, way = self._jump
        _, opp = self.seen()
        # the press shows net_delay frames after it is set (12-05: 1,217 of 1,231 d2
        # presses 3 frames later at net delay 3) and its first hit start-up - 1 after
        # that (d2: start-up 8, contact first seen 7 frames after its first frame);
        # antiair[1] = PUNISH_PRE + start-up
        f = ((self._mono - t0) + self.reaction_delay + later + pre + self.net_delay
             + self.antiair[1] - self.PUNISH_PRE - 1)
        got = jumps.at(opp.name, f)
        if got is None:
            return None
        me, _ = self.fighters()
        face = 1.0 if self.facing_right() else -1.0
        return face * (y0 + way * got[0] - me.y), got[1]

    def _aa_due(self, pre: int) -> str | None:
        """aa_box: 'fire' (a press now meets him in the box), 'ahead' (it will
        later in his jump), 'late' (he is past the box's near edge), 'short' (he
        will not come into it: lands short), None (no tracked jump)."""
        spot = self._aa_spot(pre)
        if spot is None:
            return None
        rx, z = spot
        if rx < self.AA_BOX_NEAR:
            return "late"
        if rx <= self.AA_BOX_FAR and z >= self.AA_BOX_LOW:
            return "fire"
        _, opp = self.seen()
        for later in range(1, jumps.frames(opp.name)):
            rx2, z2 = self._aa_spot(pre, later)
            if rx2 < self.AA_BOX_NEAR:
                break
            if rx2 <= self.AA_BOX_FAR and z2 >= self.AA_BOX_LOW:
                return "ahead"
        return "short"

    def _track_up(self) -> None:
        """aa_early: _mono of his take-off in a jump of his own (a jump action other than the back jump on his
        first frame over 1 up, as the bot sees him); None on the ground, in a hit (a juggle) or in anything but a
        jump or an air attack."""
        _, opp = self.fighters(self.feat.delayed())
        air = opp.z > 1
        k = (int(opp.action) >> 8) & 0xFF
        if not air or k not in (0x20, 0x52, 0x53):
            self._up_t0 = None
        elif (self._up_t0 is None and not self._up_air_prev and k == 0x20
              and int(opp.action) not in (0x2006, 0x2007)):
            self._up_t0 = self._mono
        self._up_air_prev = air

    def _aa_early_hold(self, frame, acc: dict, old_block: list) -> bool:
        """aa_early: the policy picked the anti-air fewer than aa_early frames after his take-off: block until
        its press would come aa_early frames after it, then play it (press log 'pick_aa'). True when handled that
        way, also when dropped (he landed or was hit, or the bot was hit or blocked meanwhile); False = play the
        pick now as before (no jump of his followed, late enough already, or the bot not free / getting up)."""
        if self._up_t0 is None or self._mono - self._up_t0 >= self.aa_early:
            return False
        me, _ = self.seen()
        if not me.free or self._getup is not None:
            return False
        macro = self.antiair[0]
        first = macro.steps[0]
        self.aa_holds += 1
        for _ in range(self.aa_early + 4):
            me, _ = self.seen()
            if not me.free or self._up_t0 is None:
                break
            pre = self._press_pre(first) if first.buttons else 0
            # a press goes down on the frame after the last one seen (the press log has that frame)
            if self._mono - self._up_t0 + pre + 1 >= self.aa_early:
                self.aa_hold_fired += 1
                for _ in range(pre):     # the direction alone first (block let go in time)
                    frame(first.direction(self.facing_right()), 0)
                self._steps(macro, frame, acc, old_block, src="pick_aa")
                return True
            frame(Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)
        self.aa_hold_dropped += 1
        return True

    def _aa_pick(self, frame, acc: dict, old_block: list) -> bool:
        """aa_box, the policy picked the anti-air: against his own forward jump
        whose box is still ahead (or that lands short), guard until a press
        would meet him (or, short, until the old timing) and play it then (press
        log 'pick_aa'). True when handled that way, also when it was dropped:
        his jump ended or was cut, or the bot was hit / blocked meanwhile.
        False = play the pick now as before (no tracked jump, or time already)."""
        macro, need, reach = self.antiair
        first = macro.steps[0]
        pre = self._press_pre(first) if first.buttons else 0
        if self._aa_due(pre) not in ("ahead", "short"):
            return False
        if self._sensory is None:
            self._sensory = self._new_sensory()
        self.aa_holds += 1
        for _ in range(self.AA_HOLD_MAX):
            me, opp = self.seen()
            if not me.free:
                break
            pre = self._press_pre(first) if first.buttons else 0
            st = self._aa_due(pre)
            land = self._sensory.land_in(1 - self.me)
            fire_at = self._spd(need) + self.AA_LEAD + max(0, pre - self.PUNISH_PRE)
            if st in ("fire", "late") or (st == "short" and land is not None and land <= fire_at):
                self.aa_hold_fired += 1
                if land is not None:
                    self._aa_done = self._state.frame + round(land)
                for _ in range(pre):     # the direction alone first (block let go in time)
                    frame(first.direction(self.facing_right()), 0)
                self._steps(macro, frame, acc, old_block, src="pick_aa")
                return True
            if st is None:
                break                    # his jump ended or was cut
            frame(Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)
        self.aa_hold_dropped += 1
        return True

    def _antiair(self, frame, acc: dict, old_block: list) -> bool:
        """Play the anti-air if one is due. True if it played."""
        if self.antiair is None:
            return False
        me, opp = self.seen()
        # on the ground by height: the game sets the airborne flag from the squat's first frame (12-11,
        # 121 of 121 squat rows online had it), so `not opp.airborne` never let the squat fire (lab 12-11)
        if (self.AA_AURA_SQUAT and self.antiair_aura is not None and self._squat is not None and me.free
                and abs(opp.z) <= 1 and self._mono - self._squat <= self.AA_SQUAT_FRESH
                and not self.slowed(self.SPD_LEAD)):
            am, aneed, areach = self.antiair_aura
            if abs(opp.y - me.y) <= areach and self.aura_left(self.net_delay + 4) == 0:
                self._squat, self._squat_fired = None, self._mono
                self.aa_seen += 1
                self.aa_aura_fired += 1
                self.aa_squat_fired += 1
                self.aa_log.append((-1, round(abs(opp.y - me.y)), -1, round(opp.z), opp.action, am.name + "@squat"))
                self.aa_would[am.name] += 1
                if self.antiair_dry_run:
                    return False
                try:
                    self._steps(am, frame, acc, old_block, src="antiair")
                except _Aborted:
                    self.release()
                return True
        if self._squat_fired is not None and self._mono - self._squat_fired <= 50:
            return False       # this jump already got the aura from its squat
        if (not me.free or not opp.airborne or opp.action in (0x2006, 0x2007)
                or (opp.action >> 8) & 0xFF not in (0x20, 0x52, 0x53)):
            return False       # not in a jump toward the bot (a juggle is 0x46; 0x2006/7 = back jump)
        if self._sensory is None:
            self._sensory = self._new_sensory()
        land = self._sensory.land_in(1 - self.me)
        if land is None:
            return False
        lands_at = self._state.frame + round(land)
        if self._aa_done is not None and abs(self._aa_done - lands_at) <= 2:
            return False
        pick = self._air_pick() if self.air is not None else None
        if pick == "guard":
            return False           # neither pays against what he does in the air (air_read): block it
        if self.antiair_aura is not None and self._jump is not None and pick != "d2" and self.slowed(self.SPD_LEAD):
            if self._spd_aa_jump != self._jump[0]:   # 12-14: no aura while slowed (85% stuffed): the d2 below, or a block
                self._spd_aa_jump = self._jump[0]
                self.speedster_aura_skips += 1
        elif self.antiair_aura is not None and self._jump is not None and pick != "d2":
            am, aneed, areach = self.antiair_aura
            afire = aneed + self.AA_AURA_LEAD
            if (pick == "aura" or (pick is None and afire - self.AA_AURA_LATE <= land <= afire
                                   and abs(opp.y - me.y) <= areach and self.aura_left(self.net_delay + 4) == 0)):
                if pick == "aura":
                    self._air_cur["aura"] = True
                self._aa_done = lands_at
                self.aa_seen += 1
                self.aa_aura_fired += 1
                self.aa_log.append((round(land), round(abs(opp.y - me.y)), -1, round(opp.z), opp.action, am.name))
                self.aa_would[am.name] += 1
                if self.antiair_dry_run:
                    return False
                try:
                    self._steps(am, frame, acc, old_block, src="antiair")
                except _Aborted:
                    self.release()
                return True
        if self.d2_ban and not self.d2_antiair:
            self.aa_d2_banned += 1
            return False           # no d+2 anti-air (12-12): the aura above, or the bot blocks
        macro, need, reach = self.antiair
        first = macro.steps[0]
        pre = self._press_pre(first) if first.buttons else 0
        # from block, the release gap makes the hit that much later: fire earlier
        fire_at = self._spd(need) + self.AA_LEAD + max(0, pre - self.PUNISH_PRE)
        box = self._aa_due(pre) if self.aa_box else None
        if box == "ahead":
            return False         # he comes into the box later in his jump (aa_box)
        if box != "fire" and not fire_at - self.AA_LATE <= land <= fire_at:
            return False
        self._aa_done = lands_at
        self.aa_seen += 1
        h, d = self.feat.hist, self.reaction_delay
        vy = 0.0
        if len(h) >= d + 2:
            vy = self.fighters(h[-1 - d])[1].y - self.fighters(h[-2 - d])[1].y
        gap_now = abs(opp.y - me.y)
        gap = abs(opp.y + vy * (land + d) - me.y)
        choice = macro.name if (box == "fire" or gap_now <= reach) else None
        self.aa_box_fires += box == "fire" and choice is not None and not self.antiair_dry_run
        self.aa_log.append((round(land), round(gap_now), round(gap), round(opp.z), opp.action, choice))
        self.aa_would[choice or "(too far)"] += 1
        if choice is None or self.antiair_dry_run:
            return False
        self.antiairs += 1
        for _ in range(pre):     # the direction alone first (block let go in time)
            frame(first.direction(self.facing_right()), 0)
        try:
            self._steps(macro, frame, acc, old_block, src="antiair")
        except _Aborted:
            self.release()
        return True

    # Interrupt and press guard (12-03). Defense is huge:
    # evasion, and a teleport on the first attack frames to punish. Damage taken in
    # the h3mix/h4mix runs vs Very Hard: ~36% landed in the start-up of the
    # bot's own attack (12-14% with his attack already starting when ours
    # began), ~1% while it was blocking. From the game AI's record of his
    # current move (sensory: first active tick - ticks since it started) the
    # bot knows how many frames his hit is away.
    # Interrupt: he is in start-up and one of ours lands first (frames to
    # its first hit + INT_LAG + INT_MARGIN <= his frames to active): play it,
    # a counter-hit out of his start-up. (macro, frames to its first hit,
    # reach, is a high) fastest first; highs are skipped when his attack is
    # a crouching one. Empty = off.
    interrupters: list = []
    INT_LAG = 1
    INT_MARGIN = 1
    # Late press guard (12-11). The press guard (_press_guard_due) runs once, at the pick.
    # Online 12-05..12-11, 819 policy attack picks went out with the bot free at the pick
    # and his attack on screen at the press; 398 were hit in their start-up. His attack
    # began after the pick's row in 354 of them (270 while the bot let go of block: the
    # release gap holds the press 2 frames) and on the pick's row or the one before in 229
    # (scratchpad guard_miss2). Pressing into his attack cost 4-7% of a bar each time
    # against holding block (his start-up <= 8: pick pressed into it n 420, hit clean in 40
    # rows 86%, net -4.60 over 120 rows; holding block n 403, 23%, -0.54. Start-up 9-12:
    # n 328, 85%, -7.89 against n 300, 13%, -0.76; 13-18 about even; 19+ the pick wins,
    # scratchpad nat_exp). With late_guard on, the pick's first attack press runs the
    # press guard again after its holds (release gap, motion, dash) with the frames still
    # to its first hit (first_hit less the pick's own frames already played): when his hit
    # lands first, the pick is dropped and the bot counter-hits or blocks it out as the
    # press guard does (late_guards counts these). train.py --late-guard.
    # 12-11 05:3x: the check also runs on every frame the press is held back (release gap,
    # motion hold), and block is held through a motion hold (late_block_frames counts those).
    # 12-11 22:2x (the stuffed audit, data/agents/1211_2145_stuffed_audit, replayed on 7 days online): the late
    # check counts the held frames, so it also turned back picks that the press guard had already let go against
    # an attack he was in at the pick. Those picks did better going ahead (in reach n 78: stuffed 28%, net +2.8%
    # of a bar against about -1.8 for a block; out of reach n 163, +1.7): about 9 bars over 7 days. Against
    # attacks that began after the pick it fired 232 times, 181 of them stuffed, net -7.25 against -1.4 to -1.8
    # passive: +12.6 to +13.5 bars, positive on all 7 days, against +4.6 for both together. So the late check
    # only answers an attack that began after the pick (_late_key: the one he was in at the pick, skipped).
    late_guard = False
    late_guards = 0
    late_block_frames = 0
    late_skips = 0               # late checks that skipped the attack he was already in at the pick
    _late = None                 # [first_hit, the pick's own frames played] until its first attack press
    _late_key = None             # (move, start) of the attack he was in at the pick, None if none
    _late_skip_seen = None
    # Dodge (12-03 evening, see actions.DODGE_FIRST): the teleport route when
    # his hit is DODGE_FROM+ frames away and his move lasts DODGE_BUSY+ more
    # (it vanishes from about its 5th frame and punches from behind), tried
    # before the interrupters; any distance in REFLEX_RANGE, lows too. Empty = off.
    dodgers: list = []
    DODGE_FROM = 12
    DODGE_BUSY = 30
    # Press guard: the policy picked an attack, but his hit lands before
    # ours would: interrupt if one fits, else block until his attack is
    # over (then punish if it was unsafe) and skip the pick. Throws are let
    # through (a block does not stop them). {macro name: frames to its
    # first hit}; empty = off.
    first_hit: dict = {}

    def _incoming(self):
        """(frames until his attack's first active frame, gap, his reach,
        sensory record) while he is in the start-up or active part of an
        attack within REFLEX_RANGE; None otherwise or if unknown."""
        me, opp = self.seen()
        if (opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.phase not in (1, 2):
            return None
        if self.free_move(opp):
            return None          # 12-06: a move that cannot hit (FREE_MOVES)
        gap = abs(opp.y - me.y)
        if gap >= self.REFLEX_RANGE:
            return None
        if self._sensory is None:
            self._sensory = self._new_sensory()
        rc = self._sensory.recovery(1 - self.me, self._state.frame)
        if rc is None or rc.props is None or rc.since > 120:
            return None
        return rc.props.start - rc.since, gap, rc.props.reach, rc

    def _interrupt(self, frame, acc: dict, old_block: list) -> bool:
        """Play a dodge or an interrupter if one beats his attack. True if it played."""
        if self._armor_now:
            self._armor_now = False      # 12-16: the press guard saw his armored EX: block, nothing else
            return False
        if not self.interrupters and not self.dodgers:
            return False
        me, opp = self.seen()
        if not me.free:
            return False
        inc = self._incoming()
        if inc is None:
            return False
        his_in, gap, his_reach, rc = inc
        if (rc.move, rc.started) == self._interrupted:
            return False
        crouching = (opp.action >> 8) & 0xFF == 0x53
        what = (movedata.by_hash(opp.name, opp.move_hash) or {}).get("func", f"{rc.move:08x}")
        busy = rc.left if rc.left is not None else 0
        options = [(m, 0, self.REFLEX_RANGE, False) for m in self.dodgers
                   if his_in >= self.DODGE_FROM and busy >= self.DODGE_BUSY
                   and not self.clone_trap(me, opp)]       # 12-10: not into his ice clone
        if options and self.GUN_GUARD and self.gun_out():
            self.gun_dodge_skips += 1    # 12-17: no teleport into his gun's stream (GUN_GUARD)
            options = []
        # 12-10 pm: no teleport-dodge at all while his clone stands (thrown at the bot is fine): his attack
        # carries him past it before the teleport comes down. Grandmaster's clone then b+2 (an overhead
        # that lunges ~10 a frame) froze the bot in 20 of these 27 dodges on slot 3 (08:41-16:00), 98 of
        # 127 in the old copies runs and 6 of 7 online; tossed: 0 of 106. clone_trap's guess of where
        # he will be goes by his speed as the bot sees it, still about 0 when his attack has just begun.
        if options and self.CLONE_RULE and getattr(opp, "clone_y", None) is not None and what != "pFuncCloneToss":
            kept = [o for o in options if 0 not in self._tele_starts(o[0].steps)]
            if len(kept) < len(options) and self._clone_int_seen != (rc.move, rc.started):
                self._clone_int_seen = (rc.move, rc.started)
                self.clone_int_skips += 1
            options = kept
        cands = options + list(self.interrupters)
        if gap >= self.FAR_TELE_GAP and self.far_tele_off():    # 12-18 FAR_TELE_STOP
            kept = [o for o in cands if not self._tele_starts(o[0].steps)]
            if len(kept) < len(cands):
                self._far_tele_skip(("int", rc.move, rc.started))
            cands = kept
        for macro, need, reach, high in cands:
            if high and crouching:
                continue
            # from block, frame() holds the press back (RELEASE_GAP): count it
            eg = self._exit_gap(macro.steps[0]) if macro.steps and macro.steps[0].buttons else 0
            if gap <= reach and self._spd(need) + self.INT_LAG + self.INT_MARGIN + eg <= his_in:
                self._interrupted = (rc.move, rc.started)
                self.interrupts += 1
                self.int_log.append((what, his_in, round(gap), round(his_reach), macro.name))
                try:
                    self._steps(macro, frame, acc, old_block, src="interrupt")
                except _Aborted:
                    self.release()
                return True
        return False

    def _his_attack_key(self):
        """(move, start) of the attack he is in now (start-up or active), None if he is not attacking."""
        _, opp = self.seen()
        if (opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.phase not in (1, 2):
            return None
        if self._sensory is None:
            self._sensory = self._new_sensory()
        rc = self._sensory.recovery(1 - self.me, self._state.frame)
        return None if rc is None else (rc.move, rc.started)

    def _press_guard_due(self, need: int, skip=None) -> bool:
        """His hit lands before ours (need = frames to our first hit) and a
        block would stop it. skip: (move, start) of an attack not to answer
        (the late check: the one he was already in at the pick)."""
        self._armor_now = False
        me, opp = self.seen()
        if not (me.free or me.move_hash in LANDING_LAG):    # as before 12-06 in a landing recovery
            return False
        if self.RUSH_GUARD and self.rush_due():
            self._armor_now = True       # 12-16: a rush move of his beats our attacks while it comes: block it out
            if self._rush_seen != self._opp_move:
                self._rush_seen = self._opp_move
                self.rush_guards += 1
            return True
        inc = self._incoming()
        if inc is None:
            return False
        his_in, gap, his_reach, rc = inc
        if skip is not None and (rc.move, rc.started) == skip:
            if self._late_skip_seen != skip:
                self._late_skip_seen = skip
                self.late_skips += 1
            return False
        if 11 <= opp.block_req <= 18:    # a throw: blocking loses to it
            if not self.THROW_HOLD:
                return False             # as before 12-11: let ours go
            due = his_in < need + self.INT_LAG
            if due and self._throw_hold_seen != (rc.move, rc.started):
                self._throw_hold_seen = (rc.move, rc.started)
                self.throw_holds += 1
            return due
        if self.ARMOR_GUARD and self._armored(opp):
            self._armor_now = True       # 12-16: his armor takes our hit: block it (no interrupt)
            if self._armor_seen != (rc.move, rc.started):
                self._armor_seen = (rc.move, rc.started)
                self.armor_guards += 1
            return True
        return his_in < need + self.INT_LAG

    def _guard_out(self, frame, acc: dict, old_block: list) -> None:
        """Block (stance by the hit coming) until his attack is over, at most
        60 frames; unblockables go to the escape, jump-ins to the anti-air."""
        self.press_guards += 1
        _, opp = self.seen()
        what = (movedata.by_hash(opp.name, opp.move_hash) or {}).get("func", f"{opp.move_hash:08x}")
        self.int_log.append((what, None, None, None, "guard"))
        for _ in range(60):
            if self._escape(frame, acc, old_block) or self._antiair(frame, acc, old_block):
                return
            frame(Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)
            _, opp = self.seen()
            if (opp.action >> 8) & 0xFF not in (0x52, 0x53) or opp.phase == 3 or self.free_move(opp):
                return

    # -- acting ---------------------------------------------------------------
    # Before a run's first decision (12-05): every later decision is made after
    # the actionable wait (run() ends with it), but the first one was made at
    # once. 75 of 120 diag6-diag8 runs began with the bot hit (49), knocked down
    # (24) or getting up (2): the AI keeps playing while train.py starts after a
    # jump to the next opponent, and that pick's presses were lost (diag8: a
    # spear pressed on a bot lying down, twice). start_wait() plays no macro, only
    # what follows one: the stun wait (block, breaker, throw escape) and the
    # actionable wait. Nothing is recorded: no decision owns these frames.
    START_WAIT = Macro("start_wait", ())
    start_waits = 0              # start_wait() calls that had to wait
    start_wait_frames = 0

    def start_wait(self) -> int:
        """Before a run's first decision: wait until the bot can act; frames
        waited (0 if it already can)."""
        if self._state is None:
            self.sync()
        if self.actionable() and not self.helpless():
            return 0
        t0 = self._mono
        self.run(self.START_WAIT)
        self.press_log.clear()
        self.start_waits += 1
        self.start_wait_frames += self._mono - t0
        return self._mono - t0

    def run(self, macro: Macro, index: int = -1, on_frame=None) -> Outcome:
        """Play one macro frame by frame. Returns damage dealt/taken meanwhile.
        `on_frame(state, dir, buttons)` is called after every frame (recording).
        A hit-confirm step (Step.until_hit) waits for the opponent to be hit
        and drops the rest of the macro if they are not."""
        if self._state is None:
            self.sync()
        # 12-12 stun pick: this macro was picked before the bot was free (_stun_wait early); the true view is back
        pend, self._pick_pending, self._pick_virtual = self._pick_pending, None, None
        wake, self._wake_pending = self._wake_pending, None     # 12-12 wake pick: picked in the get-up
        acc = {"dealt": 0.0, "taken": 0.0, "ko": 0, "frames": 0}
        me0, opp0 = self.fighters()
        life = [me0.life, opp0.life]
        # blockstun the opponent was already in when this macro started (from
        # the previous move) is not this macro's starter being blocked
        old_block = [self.starter_failed()]
        # while the macro's own steps play, getting hit / blocking / being
        # thrown ends them at once (a long route used to keep inputting blind
        # through the opponent's combo) and the bot guards it out below
        stepping = [self.wait_out_stun]
        hit_rows = [0]           # rows running the bot has been in a hit reaction (stun pick steps)
        # frames this pick may still spend holding for a dash (both holds share it)
        dash_left = [self.DASH_HOLD_MAX]

        def frame(d: int, buttons: int, tag=None) -> None:
            # tag: the macro (_steps) whose own step this frame is, None for
            # guard, reflex, hold and wait frames (motion hold)
            if self._slide_check is not None and tag is not None and buttons & self.ATTACK_BTNS:
                chk, self._slide_check = self._slide_check, None
                # 12-18: a takedown whose button the motion hold would hold back (the guard's fresh down and its
                # own b read as d,b) held f alone for up to 17 frames: online 12-17 the bot walked forward, guard
                # down, into Jason's b+1 and Bear Hug on 2 of its 3 get-up takedowns. A hold that lands its press
                # after the get-up's window, or past 2 frames elsewhere (any, for WAKE_ARMOR's timed one): back to
                # the guard instead (_Aborted).
                mot = self._motion_need(d, buttons, tag)
                if mot > 0:
                    gl = self.getup_left()
                    if (self._slide_strict or (gl - mot - int(self.net_delay) < 1 if gl is not None else mot > 2)):
                        self.slide_n["held"] += 1
                        raise _Aborted
                if not chk():
                    raise _Aborted       # the takedown read changed its mind: no button
            if self._late is not None and tag is not None and not buttons & self.ATTACK_BTNS:
                self._late[1] += 1       # a step of the pick before its first attack press (motion, dash)
            if buttons & self.ATTACK_BTNS and not (self.throw_escape and self.being_thrown()):
                if (self.THROW_GUARD and buttons & self.ATTACK_BTNS & ~self._last_btn and self.his_throw_startup()
                        and (self.fighters()[0].action >> 8) & 0xFF not in (0x52, 0x53, 0x20)):
                    # throw guard (12-16, THROW_GUARD): no new attack press into his throw start-up; block held
                    # until it is over (the grab ends the pick as any hit does, and the escape runs)
                    self.throw_guards += 1
                    n = 0
                    while n < self.THROW_GUARD_MAX and self.his_throw_startup():
                        frame(Dir.NONE, int(Btn.BLOCK))
                        n += 1
                    self.throw_guard_frames += n
                # dash hold (12-04 23:00, see DASHES): the bot is in a dash,
                # which a press cannot cancel; hold it (nothing pressed) until
                # the dash is over, so it lands net_delay frames after it ends
                # instead of being lost
                held = 0
                while dash_left[0] > 0 and self.fighters()[0].action in self.DASHES:
                    frame(Dir.NONE, 0)
                    held += 1
                    dash_left[0] -= 1
                self.dash_holds += held > 0
                # release gap (12-04 22:40, see RELEASE_GAP): block was let go
                # too late for this press to count; motion hold (12-05, see
                # MOTION_WINDOW): a direction left over from before this macro
                # would make its button a special. Hold the press back until
                # neither applies (its direction held alone, as the punishes'
                # PRE frames). Getting hit meanwhile ends the macro as usual
                # (_Interrupted).
                gap = 0 if buttons & Btn.BLOCK else self.release_gap - self._free_rows
                mot = self._motion_need(d, buttons, tag)
                self.release_gaps += gap > 0
                self.motion_holds += mot > 0
                n = 0
                late = self._late if (self._late is not None and tag is not None) else None
                while (gap > 0 or mot > 0) and n < self.MOTION_WINDOW + self.MOTION_MARGIN + self.release_gap:
                    # late guard in the held frames (12-11 05:3x): the motion hold waits up to 15
                    # frames with the direction alone and no block, and his attack can start meanwhile
                    # (late_guard_lab trace 12-11: his jab came out on the frame after the pick and hit
                    # 9 frames into a 15-frame hold; the check after the hold never ran). With
                    # late_guard on: the press guard every held frame, with the frames still to wait
                    # added to ours, and block held (standing, the press's direction) while more than
                    # the release gap is left.
                    if late is not None and self._press_guard_due(max(0, late[0] - late[1]) + max(gap, mot),
                                                                  skip=self._late_key):
                        self._late = None
                        raise _LateGuard
                    self.motion_hold_frames += mot > 0
                    blk = late is not None and mot > self.release_gap and not buttons & Btn.BLOCK
                    self.late_block_frames += blk
                    frame(d, int(Btn.BLOCK) if blk else 0)
                    n += 1
                    gap = 0 if buttons & Btn.BLOCK else self.release_gap - self._free_rows
                    mot = self._motion_need(d, buttons, tag)
                if self._late is not None and tag is not None:
                    need0, done = self._late
                    self._late = None    # the pick's first attack press only
                    if self._press_guard_due(max(0, need0 - done), skip=self._late_key):
                        raise _LateGuard
            elif buttons & int(Btn.THROW) and not (self.throw_escape and self.being_thrown()):
                # the throw button needs the release gap too (12-05 lab), not
                # the dash or motion holds (no throw follows a dash in a macro,
                # and no motion ends in it)
                gap = self.release_gap - self._free_rows
                self.release_gaps += gap > 0
                n = 0
                while gap > 0 and n < self.release_gap:
                    frame(d, 0)
                    n += 1
                    gap = self.release_gap - self._free_rows
            elif (buttons & int(Btn.STANCE) and buttons & int(Btn.BLOCK)
                  and not self._last_btn & int(Btn.STANCE)):
                # the X-ray (stance + block) needs block pressed with stance (12-05 lab, gated, full
                # meter, 2 of 2 each): out of a held block or crouch-block, stance + block with block
                # never let go = no X-ray (diag7 and diag8: both X-ray picks out of a guard came to
                # nothing); block let go 1 or 2 frames first = the X-ray. Same gap as the throw, on
                # the tap's first frame only (its own frames hold block).
                gap = self.release_gap - self._free_rows
                self.release_gaps += gap > 0
                n = 0
                while gap > 0 and n < self.release_gap:
                    frame(d, 0)
                    n += 1
                    gap = self.release_gap - self._free_rows
            escaping = False
            if self.throw_escape and self.being_thrown():
                # throw escape: 1/3 breaks a plain throw, 2/4 a forward throw
                # (SuperCombo, MKX Defense); only the first button pressed
                # counts, so nothing is pressed until the throw is known
                if self._thrown_frames <= 3 and not self._grab_kind:
                    self._grab_kind = self.grab_kind()
                seq = self.ESCAPE_SEQ
                if seq is not None:
                    buttons = int(seq[min(self._thrown_frames, len(seq) - 1)])
                else:
                    read_at = min(self.ESCAPE_AT, self.ESCAPE_READ_FRAME) if self._grab_kind else self.ESCAPE_READ_FRAME
                    if not self._escape_btn and self._thrown_frames >= read_at:
                        self._escape_btn = self.escape_button(final=self._thrown_frames >= 8)
                    buttons = self._escape_btn
                d = 0
                self._thrown_frames += 1
                escaping = True
            else:
                if self._thrown_frames and self._grab_kind:
                    # an escaped throw ends after ~58 frames (Sub-Zero's ~70),
                    # a full one ~113 (Sub-Zero) to ~172 (Scorpion)
                    esc = self._thrown_frames < 100
                    self.throws_seen += 1
                    self.throws_escaped += esc
                    self.throw_log.append((self._grab_kind, hex(self._pre_grab[0]),
                                           self._pre_grab[1], int(esc)))
                    del self.throw_log[:-500]
                if not self._thrown_frames:
                    me_now, _ = self.fighters()
                    self._pre_grab = (me_now.action, me_now.phase)
                self._thrown_frames = 0
                self._escape_btn = 0
                self._grab_kind = ""
            self.pad.set(d, buttons)
            if self.net_delay > 0 and int(d) & int(Dir.LEFT | Dir.RIGHT):
                # the game reads its side net_delay reads from now (_push checks)
                self._face_due.append((self._mono + self.net_delay, self.facing_right()))
            if self._ack is not None:
                self._ack(self._state.frame)     # lockstep: this frame's input is in
            elif self._follow is not None:
                self._follow.done()              # a partner: likewise (the bot's Env waits for it)
            self._free_rows = 0 if buttons & Btn.BLOCK else min(self._free_rows + 1, 99)
            di = int(d)
            if (int(buttons) & self.ATTACK_BTNS & ~self._last_btn) or (di & ~self._prev_d):
                self._t_press = self._mono       # in_flight(): on its way until it shows
            if di & int(Dir.UP) and not self._prev_d & int(Dir.UP):
                self._t_jump = self._mono        # a jump: in_flight() until it shows (JUMP_SHOWS)
            # dash taps (see DASH_WINDOW): the game reads stick positions
            for bit in (int(Dir.LEFT), int(Dir.RIGHT)):
                if di & bit and not self._prev_d & bit:      # that side pressed (alone, with down
                    self._tap_at.pop(bit ^ int(Dir.LEFT | Dir.RIGHT), None)  # or block): the other's tap is off
            if di in (int(Dir.LEFT), int(Dir.RIGHT)) and di != self._prev_d:   # to one side alone
                if int(buttons) & self.ATTACK_BTNS:
                    self._tap_at.pop(di, None)   # a press with a button is no tap (f+4, walk: no dash)
                else:
                    tap = self._tap_at.get(di)
                    if tap is not None and self._mono - tap[0] <= self.DASH_WINDOW:
                        self._t_dash = self._mono    # a dash's second tap: out of anything but the other side
                        self.dash_taps += 1
                        self._tap_at[di] = (self._mono, tag)
                    elif self._prev_d == 0:
                        self._tap_at[di] = (self._mono, tag)     # a first tap: out of neutral only
            if di != self._prev_d:       # a stick change: the motion hold's history
                self._dir_events.append((self._mono, di))
                del self._dir_events[:-24]
                self._prev_d = di
            if tag is not None:          # directions the macro's own steps hold
                for bit in (int(Dir.DOWN), int(Dir.LEFT), int(Dir.RIGHT)):
                    if di & bit:
                        self._own[bit] = tag
                if self._ctx and di != self._ctx[-1]["pd"]:
                    c = self._ctx[-1]
                    c["dirs"].append((self._mono, self._rel(di)))
                    del c["dirs"][:-16]
                    c["pd"] = di
            rise = int(buttons) & self.LOGGED_BTNS & ~self._last_btn
            self._last_btn = int(buttons)
            t_set = self._mono
            # in a jump (by state: Scorpion's teleport is an attack with z up to
            # 125; 0x12xx is his own throw, not the air) when the press lands
            # (online it lands net_delay frames later: after landing, a ground move)
            # (a jump state: a run bobs up to z 7 and the rise after a
            # knockdown to 1.7, and presses there were logged as air attacks;
            # diag6, labels only)
            me_k = self.fighters()[0]
            air = bool(rise) and me_k.action in self.JUMP_STATES and abs(me_k.z) >= 1.0
            if air and self.net_delay > 0:
                land = self._free_in()
                air = land is None or land > self.net_delay
            s = self.next_frame()
            if rise:
                self._log_press(s, di, int(buttons), rise, t_set, air, escaping)
            if old_block[0] and not self.starter_failed():
                old_block[0] = False
            if on_frame is not None:     # the true state (--hide-frames: not the one the bot saw)
                on_frame(self._true_state if self._true_state is not None else s, int(d), int(buttons))
            acc["frames"] += 1
            me, opp = self.fighters(s)
            if buttons & Btn.BLOCK:
                self.block_frames += 1
            if (me.action >> 8) & 0xFF in (0x09, 0x0A, 0x0B, 0x4A, 0x4B):   # blocking, blockstun
                self.blocking_frames += 1
            # life going *up* is practice-mode refill or a new round: ignore
            landed = life[1] - opp.life if opp.life < life[1] else 0.0
            if landed:
                acc["dealt"] += landed
                if opp.life <= 0.0 < life[1]:
                    acc["ko"] = 1
            if me.life < life[0]:
                acc["taken"] += life[0] - me.life
                if me.life <= 0.0 < life[0]:
                    acc["ko"] = -1
            self._combo_count(opp, landed, acc)
            life[0], life[1] = me.life, opp.life
            if self.punishers and (me.action >> 8) & 0xFF in (0x4A, 0x4B):
                # remember the last hit blocked and its block advantage
                _, seen_opp = self.seen()
                # 12-07: his variation's own row when the function has one per variation
                e = movedata.by_hash(seen_opp.name, seen_opp.move_hash, trait=self._opp_trait_now(seen_opp.name))
                adv = e.get("block_adv") if e and not e.get("link") else None
                if adv is None:          # no table row (or a linked one, 12-05): _punish_by_recovery decides
                    self._blocked = (seen_opp.move_hash, None) if seen_opp.move_hash else None
                else:
                    self._blocked = (seen_opp.move_hash, adv) if adv < 0 else None
            if stepping[0] == "stun":
                # 12-12 the stun pick's own steps begin in the blockstun: once the bot is free a hit or a block ends
                # them as any pick's; before that a hit does (0x46 two rows running: one row is a blocked hit) or a
                # throw
                kind = (me.action >> 8) & 0xFF
                if not self.helpless():
                    stepping[0] = self.wait_out_stun
                elif (kind == 0x46 and hit_rows[0] >= 1) or self.being_thrown():
                    raise _Interrupted
                hit_rows[0] = hit_rows[0] + 1 if kind == 0x46 else 0
            elif stepping[0] and self.helpless():
                raise _Interrupted

        aborted = False
        try:
            if pend is not None and self._stun_pick_go(frame, acc, old_block, macro, pend, stepping) is not None:
                raise _PickDone          # played (or called off) from the blockstun
            if wake is not None:
                self._wake_pick_go(frame, macro)
            if self.fighters()[0].action == self.RUN and not self._ends_run(macro.steps):
                # a pick that would run on as a run (see RUN_LEAD): tap down first
                self.run_stops += 1
                self.stop_run(frame)
            if any(st.buttons & self.ATTACK_BTNS for st in macro.steps):
                # dash hold, at the start (12-04 23:00, see DASHES): a pick
                # with an attack made while the bot's dash is still playing
                # waits for the dash to end before any of its steps, so a
                # special's motion is not entered during it and gone stale
                # by the button (frame() still holds presses that meet a dash
                # later in a macro)
                held = 0
                while dash_left[0] > 0 and self.fighters()[0].action in self.DASHES:
                    frame(Dir.NONE, 0)
                    held += 1
                    dash_left[0] -= 1
                self.dash_holds += held > 0
                self._rise_hold(macro, frame)    # 12-08: he lies, the rule is on: wait for his get-up
                self._predict_hold(macro, frame)  # 12-08: ... or for the predicted moment
            need = self.first_hit.get(macro.name) if self.first_hit else None
            if need is not None and macro.steps and macro.steps[0].buttons:
                need += self._exit_gap(macro.steps[0])     # frame() holds the press back (block, motion)
            if self._ub_hold(frame, acc, old_block):
                pass                     # 12-06: a timed escape is pending (his far stomp): stand for it
            elif self._free_punish(frame, acc, old_block):
                pass                     # 12-06: he was in a move that can neither hit nor block (FREE_MOVES)
            elif macro.name not in self.NO_DODGE_PICKS and self._proj_dodge(frame, acc, old_block):
                pass                     # teleported through his projectile instead of the pick
            elif self.slide is not None and self._slide_neutral(frame, acc, old_block):
                pass                     # 12-11: the takedown read said it pays more than any pick
            elif need is not None and self._press_guard_due(need):
                # his hit lands first: counter-hit him if one of ours is fast
                # enough, else block it out (and punish below if it was unsafe)
                if not self._interrupt(frame, acc, old_block):
                    self._guard_out(frame, acc, old_block)
            elif (self.aa_early and self.antiair is not None and macro.name == self.antiair[0].name
                  and self._aa_early_hold(frame, acc, old_block)):
                pass                     # 12-12: the d2 waited until his jump came to it (aa_early)
            elif (self.aa_box and self.antiair is not None and macro.name == self.antiair[0].name
                  and self._aa_pick(frame, acc, old_block)):
                pass                     # the anti-air went out when it would meet him (aa_box)
            else:
                if self.late_guard and self.first_hit.get(macro.name) is not None:
                    self._late = [int(self.first_hit[macro.name]), 0]
                    self._late_key = self._his_attack_key()
                try:
                    self._steps(macro, frame, acc, old_block)
                except _LateGuard:
                    self.late_guards += 1
                    self._late = None
                    if not self._interrupt(frame, acc, old_block):
                        self._guard_out(frame, acc, old_block)
                finally:
                    self._late = None
                    self._late_key = None
        except (_Interrupted, _PickDone):
            pass
        except _Aborted:
            aborted = True
            self.release()
        stepping[0] = False
        if self.wait_out_stun and self._stun_wait(frame, acc=acc, old_block=old_block, early=self.stun_pick):
            # 12-12 stun pick: the next pick is made now, STUN_PICK_LEAD rows before the bot is free (no punish fits)
            self._last_macro = index
            return Outcome(reward=acc["dealt"] - acc["taken"] + acc.get("bonus", 0.0), dealt=acc["dealt"],
                           taken=acc["taken"], frames=acc["frames"], state=self._state,
                           ko=acc["ko"], aborted=aborted)
        if self._blocked is not None and not aborted:
            self._punish(frame, acc, old_block)
        if acc["frames"] == 0:
            # every decision takes at least a frame, so a policy that keeps
            # picking a move that stops at once cannot spin in place; before
            # the act wait, so a hit landing on that frame is waited out too
            # (diag7: after an oki Hell Fire with nobody down, the next pick
            # was made on the first frame of a hit)
            frame(0, 0)
        if self.slide is not None or self.WAKE_ARMOR:    # 12-18: WAKE_ARMOR plays from the act wait too
            self._act_wait(frame, acc, old_block)
        else:
            self._act_wait(frame)
        self._last_macro = index
        return Outcome(reward=acc["dealt"] - acc["taken"] + acc.get("bonus", 0.0), dealt=acc["dealt"],
                       taken=acc["taken"], frames=acc["frames"], state=self._state,
                       ko=acc["ko"], aborted=aborted)

    def _combo_count(self, opp, landed: float, acc: dict) -> None:
        """Combo damage for the combo bonus (12-06): every hit after the first
        lands while he could not have blocked it, by the game's own flag
        (Fighter.can_block, see state.OBJ_NOBLOCK) on the frame before. A hit
        landing right after a frame he could block is a reset: the combo ends
        and a new one starts. Out of his hit reaction (action kind 0x46,
        lying and grabbed included) and able to block, with nothing landing:
        the combo is over. Still in the reaction with the flag clear and
        nothing landing is not an end: the corner slam's up-air j1 leaves him
        12 frames of 'could block' before his own reaction launches him again
        (lab 12-06, AUTO dummy, 0 blocks), and only a hit in such a window
        could be blocked. (First version held the combo for the whole 0x46
        animation; he can block up to 27 frames before it ends, so resets the
        AI failed to block counted: a '57%' was a mid-30s combo plus a reset.)
        Out of the reaction with nothing landing ends it whatever the flag
        says: the flag is also clear while he does his own thing (a wake-up
        attack off a knockdown, his breaker, a jump), and the second version
        (flag only) merged a knockdown, his wake-up attack and the bot's punish
        of it into one '60%' (lockhard 12-06; every non-0x46 'can't block'
        state inside such merged combos was his own action: 0x52/0x53
        attacks, the 0x42 breaker, a 0x20 jump).
        His 0x42 state counts as the reaction too: it is the X-ray's (both
        fighters sit in 0x14201 through the cinematic while its hits land: lab
        12-06, f+4 ~ aura, 2,1,4 ~ X-ray 46.23 was cut into 29.02 and seven
        X-ray hits) as well as a breaker's, and a breaker lands nothing, so the
        combo still ends when he is out of it.
        Without the flag (tests, old recordings) the 0x46 rule stays."""
        in_hit = (opp.action >> 8) & 0xFF in (0x46, 0x42)
        cb = getattr(opp, "can_block", None)
        if cb is None:
            cb = not in_hit
        could = self._opp_could_block      # going into this frame
        self._opp_could_block = cb
        if landed and could and self._combo_dmg > 0.0:
            self._combo_end()              # he could have blocked this one
        if not landed:
            if not in_hit:
                self._combo_end()          # out of his reaction: free, whatever the flag
            return
        self._combo_dmg += landed
        if not self._combo_paid and self._combo_dmg >= self.combo_bonus_at - 1e-6:
            self._combo_paid = True
            self.combo_bonuses += 1
            acc["bonus"] = acc.get("bonus", 0.0) + self.combo_bonus

    def _combo_end(self) -> None:
        if self._combo_dmg > 0.0:
            for i, at in enumerate((0.2, 0.3, 0.4)):
                if self._combo_dmg >= at - 1e-6:
                    self.combos_dealt[i] += 1
        self._combo_dmg, self._combo_paid = 0.0, False

    def _stun_wait(self, frame, limit: int = 600, acc=None, old_block=None, punish: bool = True,
                   early: bool = False) -> bool | None:
        """Block (or break) while hit or in blockstun, at most `limit` frames. With
        acc (the decision's own wait) a predictive punish can go out from the blockstun
        (_punish_ahead, predict_punish); punish=False: only the takedown read (the act wait's).
        early (run()'s own wait, with stun_pick on): True when it stopped STUN_PICK_LEAD rows before the bot is free
        so that the next pick is made now (_stun_pick_ready)."""
        waited, holding = 0, False
        while waited < limit and self.helpless():
            if (self.fighters()[0].action >> 8) & 0xFF in (0x4A, 0x4B) and self._grab_coming():
                self._grab_up(frame)             # 12-18 GRAB_JUMP: blockstun: up, so it jumps on its first free frame
                waited += 1
                continue
            if acc is not None and punish and self.punish_exact:
                if self._punish_exact(frame, acc, old_block):
                    return
                if early and acc["frames"] > 0 and self._stun_pick_ready():
                    return True
            elif acc is not None and punish and self.predict_punish and self._punish_ahead(frame, acc, old_block):
                return
            if acc is not None and self.slide is not None and self._slide_stun(frame, acc, old_block):
                return
            if self.want_break():
                # forward + block has to be HELD when the next hit lands
                # (tested 12-02: a 4-frame press between hits did nothing)
                if not holding:
                    frame(0, 0)      # fresh press: block may be held already
                    holding = True
                frame(Dir.RIGHT if self.facing_right() else Dir.LEFT, Btn.BLOCK)
            else:
                frame(Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)
            waited += 1
        me, _ = self.fighters()
        if holding and (me.action >> 8) & 0xFF == 0x42:
            self.breakers += 1   # the breaker plays as 0x42xx (the opponent
                                 # gets the 0x20000 flag)

    # Actionable wait (12-05, press audit cause A): 64% of the picks' first
    # presses never came out, most made while the bot could not act (in its
    # own move 62% lost, hit/down/air/getting up 86-100%; standing, walking,
    # crouching 79-97% fine). Before the policy decides again, the bot waits
    # (nothing pressed) until it can act (actionable) or, online/with an
    # input delay, until it will be able to when the next press lands: the
    # same link_lead rule as `r` (a press landing on the first free frame is
    # lost, 12-05 lab: link_lead = net_delay - 1 lands it a frame or two
    # after). Being hit meanwhile goes back to the stun wait.
    # The cap was 150 frames until diag5 (12-05): the bot's own landed throw
    # keeps it busy 181 frames (10 of start-up, 171 of 0x12, diag/diag4/diag5),
    # its own X-ray 592-640 (0x52, then 514 frames of 0x42; diag), a 2,1~spear
    # pull up to 173 (diag); a pick made when the cap ran out was pressed into
    # the move and lost (diag5: an EX Hell Fire 24 frames before the throw
    # ended). The stun wait has its own cap (600; the longest hit/blockstun
    # stretch in the diag runs is 273). act_wait_caps counts waits that still
    # run out.
    # Hit while waiting (diag6, 12-05): every hit is waited out (_stun_wait),
    # at the start too. The old rule waited out one and left a second (a
    # meaty hit as the bot rose from a knockdown, a hit right after its
    # punish) to the next pick: 106 of 4,246 diag6 decisions were made in
    # hitstun, 71 of their presses were lost and the rest of that combo's
    # damage went on a move that never came out. The hit frames have their
    # own cap, STUN_WAIT_MAX (a minute; diag7's first build counted them
    # against ACT_WAIT_MAX, and long air juggles with a knockdown and a
    # meaty hit ran it out 1-2 times a run, every one a pick made while hit
    # or down). act_stun_waits counts the stun waits run here.
    ACT_WAIT_MAX = 900
    STUN_WAIT_MAX = 3600
    act_wait_caps = 0
    act_stun_waits = 0

    # Wake-up guard (12-05, diag9): of 612 rises after a knockdown, 48 were hit
    # on rise+1..+3, before any pick could land (the pick is made on the first
    # rise row and, with the 3-frame delay, its press lands on rise+4). In all
    # 48 the opponent was already attacking within reach as the bot got up;
    # with nobody attacking (354 rises) none was. A guard held through the
    # get-up takes effect (wake lab: down+block skips the rise into a
    # crouch-block, block alone gives one rise frame, then block), while any
    # press there is dropped. So while knocked down or getting up, with his
    # attack coming (attack_coming(), as the passive moves guard), hold the
    # guard the stun wait would (standing against an overhead). Off unless
    # train.py --wake-guard (an A/B decides).
    WAKE_STATES = (0x460D, 0x6202)
    wake_guard = False
    wake_guards = 0              # stretches of knockdown / get-up guarded
    wake_guard_frames = 0
    oki = None                   # mkx.oki_gate.LieTracker with train.py --oki-gate (12-08): his knockdown as the bot sees it; fed in _push, reset in sync
    _wg_prev = False

    def _wake_pick_go(self, frame, macro) -> None:
        """A pick made in the get-up (wake_pick). A guard holds block from here to the end of the get-up, so it is in
        place when the bot is first free, then plays as usual; anything else waits, with the wake-up guard's frames,
        until link_lead rows of the get-up are left (where wake_lead lets go), then plays as usual. Reflexes and the
        pick's own steps start where they did before."""
        guard = bool(macro.steps) and bool(getattr(macro.steps[0], "guard", False))
        if guard:
            self.wake_pick_guards += 1
        n = 0
        while n < 2 * self.GETUP:
            left = self.getup_left()
            if left is None or (not guard and left <= self.link_lead):
                break
            frame(*((Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK) if guard else self._wake_guard()))
            n += 1
        self.wake_pick_waits += n

    # 12-16 (WAIT_GUARD, train.py --wait-guard on): the act wait after a pick played nothing while a press of the
    # bot's was still on its way (in_flight), and a guard's stance change is such a press (a new stick direction).
    # So a guard pick that went from a standing to a crouching block in its last frames let go of block for
    # net_delay + 1 frames before the next pick. Tormentor 12-16: Jacqui's Air Ground Smash (a low that hits as she
    # lands) got through 12 of 43 times, every one in that gap (pad 0/0 for 3 frames, block back on the frame before
    # the hit; the 31 blocked ones had no gap). With the rule on, the wait keeps the guard up (stance by the hit
    # coming) while the bot was blocking, can block, and he is still busy (the guard step's own test: an attack, a
    # throw, a breaker or a projectile out). An attack picked next still gets its release gap (frame()).
    WAIT_GUARD = False
    wait_guards = 0              # act-wait frames that kept the guard up

    def _wait_pad(self) -> tuple:
        """The pad for one act-wait frame: the wake guard, else (WAIT_GUARD) the guard kept up while the bot was
        blocking and he is busy, else nothing."""
        pad = self._wake_guard()
        if not self.WAIT_GUARD or pad != (0, 0) or not self._last_btn & int(Btn.BLOCK):
            return pad
        me, _ = self.fighters()
        _, opp = self.seen()
        if not me.free or not ((opp.action >> 8) & 0xFF in (0x52, 0x53, 0x42, 0x12) or self.projectile_out()):
            return pad
        self.wait_guards += 1
        return (Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)

    def _wake_guard(self) -> tuple:
        """The pad for one act-wait frame: the guard while knocked down or
        getting up with an attack coming (wake_guard on), else nothing."""
        me, _ = self.fighters()
        if self.wake_guard and me.action in self.WAKE_STATES and self.attack_coming():
            if not self._wg_prev:
                self.wake_guards += 1
            self._wg_prev = True
            self.wake_guard_frames += 1
            if self.WAKE_ARMOR and self.wake_armor_ready():
                self.wake_armor_n["stand"] += 1      # 12-18: no fresh down before the get-up armor (motion hold)
                return (Dir.NONE, Btn.BLOCK)
            return (Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)
        self._wg_prev = False
        return (0, 0)

    # Rise-timed picks (12-08: a string
    # timed for the frame the enemy goes from lying flat to rising would
    # hit every time, as a rule; online players are not predictable). Measured
    # first (scratchpad wake study, 500 training runs + 94 online): nothing the
    # bot presses hits him while he lies (0x460D) or gets up (0x6202, 9 frames;
    # free on the next, 0x2003). Its normals with the first active frame 7-11
    # frames into the get-up hit the CPU 55-77%, earlier ones 0-17%, and 3 of 4
    # first attacks after a knockdown came before and whiffed. When he gets up
    # cannot be told in advance (after the takedown 51 frames or the long lie,
    # 66 / 81; no recorded column tells them apart), so with the rule on for
    # this knockdown (rise_arm, set by the PolicyBot coin) an attack picked
    # while he lies presses nothing until his get-up shows and goes then: its
    # first active frame lands at get-up + its press-to-active time (9-12
    # frames for d3, 3, d2, 1,2,3), as he becomes free. Hell Fire and the
    # moves that can hit him on the ground (OTG table) are not held
    # (rise_hold_names = OkiGate.hold_names). If his lying ends any other way
    # (a wake-up attack, straight into a block, a hit) or the wait runs out,
    # the pick is dropped and the bot picks again. Online, about half of the
    # players' full get-ups go straight into a crouch or crouch-block, which
    # the CPU never does: the timing cannot beat that, only the move choice.
    RISE = 0x6202
    RISE_WAIT_MAX = 100          # frames waited at most (the long lie is 81)
    rise_arm = None              # (knockdown number, first down frame) the rule is on for (PolicyBot.oki_timing_mask)
    rise_hold_names = frozenset()  # macros held (OkiGate.hold_names; empty = the rule is off)
    rise_holds = 0               # picks held for his get-up
    rise_fired = 0               # ... that went when it showed
    rise_dropped = 0             # ... dropped (he got up another way, or the wait ran out)
    rise_seen = 0                # rise_log entries made

    def _rise_note(self, entry: tuple) -> None:
        self.rise_seen += 1
        self.rise_log.append(entry)
        del self.rise_log[:-300]

    def _rise_hold(self, macro, frame) -> None:
        """Before an attack pick's first step: with the rule on for this
        knockdown and him lying, press nothing until his get-up (0x6202) is
        seen, then return (the pick goes at once); drop the pick (_Aborted)
        if his lying ends any other way or the wait runs out."""
        tr = self.oki
        if (tr is None or self.rise_arm is None or macro.name not in self.rise_hold_names
                or not tr.down or (tr.knockdowns, tr.start) != self.rise_arm
                or int(self.seen()[1].action) != 0x460D):
            return
        self.rise_holds += 1
        start, lain, waited = int(tr.start or 0), int(tr.lain), 0
        while True:
            frame(Dir.NONE, 0)
            waited += 1
            a = int(self.seen()[1].action)
            if a == self.RISE:
                self.rise_fired += 1
                self._rise_note((start, lain, macro.name, "fired", waited, a))
                return
            if a != 0x460D or waited >= self.RISE_WAIT_MAX:
                self.rise_dropped += 1
                self._rise_note((start, lain, macro.name, "dropped", waited, a))
                raise _Aborted

    # Predicted-timing picks (12-08, after the
    # rise-timed rule's first look: reacting to the get-up, the 1 of 1,2,3 hits
    # at G+12 (the read, 3 frames of input delay, start-up 9), three frames
    # after he is free, and the CPU blocks the rest). He can be hit from his
    # get-up start G + 9. A pick that goes on read frame R lands its first hit
    # on R + input delay + plan[0] (actions.press_lead + start-up), so to land
    # it on G + a (plan[1], measured per macro by tools/build_meaty_targets.py:
    # 1,2,3~tele did best with its first hit at G-2, its second hit then
    # meeting G+9; 9 for macros without data) it goes on R* = G + lead,
    # lead = a - delay - plan[0]. G is predicted from how long he lies after
    # this kind of knockdown (OkiTables.predict_lie: the most common length
    # still possible, in this population: 'training' = the CPU, 'online')
    # until his get-up shows; from then on it is known. With the predicted
    # timing on for the knockdown (predict_arm, the PolicyBot coin), an attack
    # picked while he lies waits, standing, and goes:
    #   'planned'  before his get-up shows, on the prediction (only when
    #              lead < 0; if he lies longer than predicted it meets nothing,
    #              as a human's meaty would);
    #   'rise'     after it shows (he got up earlier than predicted, the
    #              target is at or after G, or there was no prediction);
    #   'now'      at once (R* had passed when it was picked).
    # If his lying ends any other way (a wake-up attack, a block, a hit), he is
    # free (0x2003) before his get-up was seen, or 100 frames pass, the pick is
    # dropped. No prediction left (he lay longer than nearly every knockdown of
    # the kind): it waits for the get-up, like the rise-timed rule.
    PREDICT_STATES = (0x460D, 0x6202, 0x2003)
    predict_arm = None           # (knockdown number, first down frame) the predicted timing is on for
    predict_cause = None         # that knockdown's cause (movedata func; PolicyBot._oki_cause)
    predict_plan: dict = {}      # {macro: (press_lead + start-up, target a)} (oki_gate.predict_plan; empty = off)
    predict_tables = None        # OkiTables (the lying lengths)
    predict_pop = "training"     # whose lying lengths: 'training' (the CPU) / 'online'
    predict_delay = 0            # frames from a press to the game (input delay)
    predict_picks = 0            # picks timed
    predict_planned = 0          # ... gone before his get-up showed
    predict_rise = 0             # ... gone after it showed
    predict_now = 0              # ... gone at once
    predict_dropped = 0          # ... dropped
    predict_seen = 0             # predict_log entries made

    def _predict_note(self, entry: tuple) -> None:
        """predict_log: (first down frame, lain at the pick, cause, predicted
        length or -1, its share, move, target a, lead, how, frames waited,
        his state when it went / was dropped)."""
        self.predict_seen += 1
        self.predict_log.append(entry)
        del self.predict_log[:-300]

    def _predict_hold(self, macro, frame) -> None:
        """Before an attack pick's first step: with the predicted timing on
        for this knockdown and him lying, wait for the frame that lands the
        pick's first hit on his get-up start + its target, then return (the
        pick goes); drop it (_Aborted) if his lying ends another way."""
        tr = self.oki
        plan = self.predict_plan.get(macro.name) if self.predict_plan else None
        if (tr is None or self.predict_arm is None or plan is None or self.predict_tables is None
                or not tr.down or (tr.knockdowns, tr.start) != self.predict_arm
                or int(self.seen()[1].action) != 0x460D):
            return
        k, a = int(plan[0]), int(plan[1])
        lead = a - int(self.predict_delay) - k
        start, lain0 = int(tr.start or 0), int(tr.lain)
        pred = self.predict_tables.predict_lie(self.predict_pop, self.predict_cause, lain0)
        length, share = pred if pred is not None else (None, 0.0)
        self.predict_picks += 1
        waited, rose = 0, None       # rose: `waited` when his get-up's first frame was read

        def note(how, state):
            self._predict_note((start, lain0, self.predict_cause, -1 if length is None else int(length),
                                round(float(share), 3), macro.name, a, lead, how, waited, int(state)))

        while True:
            if rose is not None:
                left = rose + lead - waited
            elif length is not None and lead < 0:
                left = (int(length) - int(tr.lain)) + 1 + lead
            else:
                left = 1             # wait for his get-up (no prediction, or the target is not before it)
            if left <= 0:
                how = "now" if waited == 0 else "rise" if rose is not None else "planned"
                if how == "now":
                    self.predict_now += 1
                elif how == "rise":
                    self.predict_rise += 1
                else:
                    self.predict_planned += 1
                note(how, self.seen()[1].action)
                return
            frame(Dir.NONE, 0)
            waited += 1
            st = int(self.seen()[1].action)
            if st == self.RISE and rose is None:
                rose = waited
            if (st not in self.PREDICT_STATES or (st == 0x2003 and rose is None)
                    or waited >= self.RISE_WAIT_MAX):
                self.predict_dropped += 1
                note("dropped", st)
                raise _Aborted

    def _act_wait(self, frame, acc=None, old_block=None) -> None:
        n = stun = 0                 # frames waited, frames blocked out while hit
        capped = False
        while True:
            if n >= self.ACT_WAIT_MAX:
                capped = True
                break
            if not self.helpless() and self._grab_coming():
                self._grab_up(frame)             # 12-18 GRAB_JUMP (get-up, its own move, free)
                n += 1
                continue
            if acc is not None and self.WAKE_ARMOR and self._wake_armor(frame, acc, old_block):
                n += 1                           # 12-18 WAKE_ARMOR (get-up, against WAKE_ARMOR_CHARS)
                continue
            if acc is not None and self.slide is not None and self._slide_wait(frame, acc, old_block):
                n += 1
                continue
            if not self.in_flight():
                if self.actionable():
                    break
                me, _ = self.fighters()
                # early only out of its own attack or a jump, where _free_in
                # counts real frames (on the ground it says 0 for any 0x20
                # state, a dash included, which no press cancels)
                if self.link_lead > 0 and ((me.action >> 8) & 0xFF in (0x52, 0x53) or abs(me.z) >= 1
                                           or me.move_hash in LANDING_LAG):
                    left = self._free_in()
                    if left is not None and left <= self.link_lead:
                        self.act_early += 1
                        break
                if self.wake_pick > self.link_lead:
                    left = self.getup_left()
                    if left is not None and left <= self.wake_pick:
                        self.wake_picks += 1
                        self._wake_pending = int(left)
                        break
                if self.wake_lead and self.link_lead > 0:
                    left = self.getup_left()
                    if left is not None and left <= self.link_lead:
                        self.wake_early += 1
                        break
            if self.helpless():
                # hit while waiting: wait it out, every time (see above)
                if not self.wait_out_stun:
                    break
                if stun >= self.STUN_WAIT_MAX:
                    capped = True
                    break
                t0 = self._mono
                self._stun_wait(frame, min(600, self.STUN_WAIT_MAX - stun), acc=acc, old_block=old_block, punish=False)
                self.act_stun_waits += 1
                stun += max(1, self._mono - t0)
                continue
            frame(*self._wait_pad())
            n += 1
        if capped:
            self.act_wait_caps += 1
        if n or stun:
            self.act_waits += 1
            self.act_wait_frames += n + stun

    @staticmethod
    def _motion_start(steps, i: int) -> bool:
        """steps[i] begins a special's motion: a short stick-only step, then a
        step with ANOTHER direction (b then b+3 is a plain normal), and a
        button within the next three (the ~b,f,?1 form holds f until the hit
        first); or the down double tap: d, a short neutral, then d with a
        button (Sumo Stomp)."""
        st = steps[i]
        if st.buttons or st.up or not (st.down or st.fwd or st.back) or st.frames > 2 or i + 1 >= len(steps):
            return False
        nx = steps[i + 1]
        if (st.down and not (st.fwd or st.back) and i + 2 < len(steps)
                and not (nx.buttons or nx.up or nx.down or nx.fwd or nx.back) and 1 <= nx.frames <= 2
                and not any(getattr(nx, k) for k in Env._CONTROL)):
            # 12-15: the down double tap d, n, d+button (Bo' Rai Cho's Sumo Stomp, d,d,4). Its first d is a press
            # only out of something else: out of a crouch or crouch-block the game read one d and gave d+4
            # (128 of 458 stomp picks on the PC copies 18:00-18:35; nothing at all for 108 of 317 EX stomps)
            b = steps[i + 2]
            return bool(b.down and not (b.up or b.fwd or b.back) and b.buttons & Env.ATTACK_BTNS)
        if not (nx.down or nx.fwd or nx.back) or (nx.down, nx.fwd, nx.back) == (st.down, st.fwd, st.back):
            return False
        return any(x.buttons & Env.ATTACK_BTNS for x in steps[i + 1:i + 4])

    def _fresh_motion(self, steps, i: int, frame) -> None:
        """Cause C (12-05): a motion whose first direction is already held
        (crouching, crouch-blocking, walking back) has no press of it, so the
        game does not read the special. One frame of nothing first."""
        if not self._motion_start(steps, i):
            return
        d0 = int(steps[i].direction(self.facing_right()))
        if d0 & self._prev_d & int(Dir.DOWN | Dir.LEFT | Dir.RIGHT):
            frame(0, 0)
            self.fresh_dirs += 1

    # Dash taps (12-05 lab, frame-exact, positions reset each trial, 2 of 2
    # each): the game dashes when a horizontal direction is pressed with no
    # button at most DASH_WINDOW frames after the START of the last press of
    # the same direction, forward and back alike (13 dashes, 14 does not; a
    # walk counts from its start: walk 6, gap 7, walk = dash; a 1-frame
    # second tap is enough). The dash shows two frames after that press lands
    # (any other input: the frame it lands) and is called off by another
    # direction or a button on its third frame. A press with a button is no
    # tap (f+4, then walk forward: no dash); a special's motion after a walk
    # is unaffected (walk forward, then the spear: Spear). Taps past the
    # second make no second dash (f2 n2 f2 n2 f2 = one dash, same distance).
    # The game reads stick POSITIONS (12-05, 2 of 2 each): a press is the
    # stick going to one side alone (no up/down) from anything else.
    #   first tap: only out of neutral (no direction the frame before; a
    #     button such as block held is fine, and block with the tap too).
    #     Out of down, a crouch, crouch-block, down-forward, walking either
    #     way or the run stop's down tap it is no tap: walk forward 20, then
    #     b2 n2 b2 = no dash; with one neutral frame first = the back dash
    #   second tap: out of neutral, down, down-forward / down-back (f2 n2 d1
    #     f8, f2 d2 f8, f2 n2 d+f1 f8, b2 n2 d+b1 b8 all dash; out of down it
    #     shows a frame later); with down held it is none (f2 n2 d+f8)
    #   between the taps: the other side pressed in any form (alone, d+b,
    #     b+block) calls it off; down or block alone does not
    DASH_WINDOW = 13
    # A dash shows 2 frames after its second tap lands (diag7-diag9, the bot's own dashes:
    # 238 of 247), in a few 3 (9 of 247; 7 of them after a long pause between the taps).
    # in_flight() covers the 3: one short, the next pick's press went into the dash
    # (diag9: dash_b, then the 2 of R_aura_21_open, lost). No cost when it shows at 2:
    # the bot waits out a dash it can see anyway.
    DASH_SHOWS = 4        # a dash shows net_delay + 3 (in a few + 4) frames after its second tap is set

    _CONTROL = ("until_hit", "now_hit", "until_getup", "until_block", "until_ready", "until_free",
                "if_near", "if_down", "guard", "reflex")

    # Stamina (12-05 lab, 2 of 2 each, values exact; stamina is 0-100, two
    # bars of 50): a run (f2 n2 f+bl) starts only with RUN_STAMINA or more at
    # its second tap (49: a step forward, then a standing block) and costs 25
    # at once, then ~1 a frame; a back dash only with RUN_STAMINA or more (49:
    # two steps back) and costs the 50 as it shows; a forward dash needs none
    # (it works at 0). (The FBC's cancel is a dash that costs 25: bots.)
    RUN_STAMINA = 50.0

    # Flame Aura (12-05 lab, gated, 2 of 2 each): a Burner (d,b,4; EX
    # d,b,4+block) cannot start while the last one burns. Its button landing
    # 438 frames after the last Burner's start (the first frame its move
    # shows) gives the plain b+4 (an EX press nothing; inside a cancel
    # nothing: diag4, R_aura_b12 5.5 s after an aura), 439 frames or more the
    # Burner, plain and EX alike both ways. Being hit or thrown ends the aura
    # (a Burner 250 / 380 frames on came out); a blocked hit does not.
    AURA_FRAMES = 439
    AURA_KEYS = ("SC_Burner",)       # move key prefixes of the aura specials
    AURA_BUTTON = 4                  # frames from the motion's first step (d 2, b 2) to its button

    def _specials(self, name: str) -> frozenset:
        """Move hashes of the fighter's specials: the move table's script
        moves (func pFunc...) with an input key (Spear, Teleport, Fire Ball,
        Hell Fire, Flame Aura, Takedown, their EX and air forms)."""
        hs = self._special_hashes.get(name)
        if hs is None:
            try:
                hs = frozenset(h for h, e in movedata._hashes(name).items()
                               if e.get("key") and (e.get("func") or "").startswith("pFunc"))
            except Exception:
                hs = frozenset()
            self._special_hashes[name] = hs
        return hs

    def _special_failed(self) -> bool:
        """Cause AC: the route pressed a special's button (Step.special) and,
        now that the press has landed and the bot can act again, no special
        has started since. The motion is still in the game's buffer: a button
        pressed now would read it as another special (2,1 ~ aura pressed past
        its window, then the route's 2: Hell Fire). Clears the press."""
        t = self._special_press
        if t is None:
            return False
        if self._special_mono >= t or not self._specials(self.fighters()[0].name):
            self._special_press = None
            return False
        if self._mono < t + self.net_delay + 1:
            return False             # not shown yet (cannot happen after in_flight)
        self._special_press = None
        self.cancel_fails += 1
        return True

    def _burners(self, name: str) -> frozenset:
        if self._aura_hashes is None:
            try:
                self._aura_hashes = frozenset(h for h, e in movedata._hashes(name).items()
                                              if (e.get("key") or "").startswith(self.AURA_KEYS))
            except Exception:
                self._aura_hashes = frozenset()
        return self._aura_hashes

    def aura_left(self, lead: int = 0) -> int:
        """Frames until a Burner button landing `lead` frames from now could
        start one (0: no aura burning)."""
        if self._aura_from is None:
            return 0
        return max(0, self._aura_from + self.AURA_FRAMES - (self._mono + lead))

    # Walls (12-06, 350 recorded runs: both fighters plateau at |y| = 1300 on
    # every stage seen; rare overshoots to ~1330). Cornered = the back within
    # CORNER of the wall behind
    WALL = 1300.0
    CORNER = 220.0

    def wall_gaps(self) -> tuple[float, float]:
        """(the bot's back to its wall, the opponent's back to his wall),
        game units, from the fighters as the bot sees them."""
        me, opp = self.seen()
        if me.y <= opp.y:                 # the bot on the low side: his wall is the high one
            return me.y + self.WALL, self.WALL - opp.y
        return self.WALL - me.y, opp.y + self.WALL

    def _best_ok(self, conds, alt) -> bool:
        """Do all of a {...} alternative's @-conditions hold now? c / mid: he
        is / is not cornered; bc: the bot is; g150: gap at most 150; s50:
        stamina at least 50; far140: gap at least 140 (12-06); m1: one bar of meter (EX_BAR); aura: no Flame Aura
        burning when the alternative's first Burner button would land; h11:
        his life above 11% (an X-ray ender is kept for when the normal
        ending would not kill); k7.5: his life at most 7.5% (12-10 meter
        close-out: the metered ending kills); blk: he is in blockstun (12-16); all: the bot is closing, his
        life at most ALL_OUT_LIFE (12-10: meter without the breaker reserve); ck10: his hit / block reaction began within 10
        frames of the start of the bot's move now (12-16, FBC_B3_GATE); guard: he holds block or is in blockstun, as
        the bot sees him (12-17, FBC_READ). Whatever the conditions, an alternative that
        dashes or runs before anything hits him does not hold while Jason's
        Pursuit is on (pursuit_on, 12-06)."""
        if self._neutral_dash_cached(alt) and self.pursuit_on():
            self.pursuit_skips += 1
            return False
        if self.CLONE_RULE and 0 in self._tele_starts(alt) and self.clone_trap():
            self.clone_aborts += 1     # 12-10: not a teleport into his ice clone: the next alternative, or stop
            return False
        if not conds:
            return True
        me, opp = self.seen()
        mine, his = self.wall_gaps()
        for c in conds:
            if c == "c":
                ok = his <= self.CORNER
            elif c == "mid":
                ok = his > self.CORNER
            elif c == "bc":
                ok = mine <= self.CORNER
            elif c == "aura":
                offs = self.aura_offsets(alt)
                ok = not offs or self.aura_left(min(offs) + self.net_delay + 1) == 0
            elif c == "all":
                ok = self.all_out(opp)                        # 12-10: closing, meter without the breaker reserve
            elif c == "blk":
                ok = (opp.action >> 8) & 0xFF in (0x4A, 0x4B)   # 12-16: he is in blockstun (the FBC on a blocked b+3)
            elif c == "guard":
                # 12-17: he holds block or is in blockstun, as the bot sees him (FBC_READ's finisher read; tested
                # before the gap condition g150, which would take 'guard' for a gap)
                a = int(opp.action) & 0xFFFF
                ok = a in self.GUARD_WORDS or (a >> 8) & 0xFF in (0x4A, 0x4B)
            elif c.startswith("ck"):
                # 12-16 18:4x: his hit / block reaction began within N frames of the start of the bot's move now
                # (FBC_B3_GATE: the b+3 FBC's fireball cancel came out on every contact at the b+3's 10th frame,
                # on none at the 11th / 12th)
                k = self._opp_react_at - self._my_move_at
                ok = 0 <= k <= int(c[2:])
            elif c[0] == "g":
                ok = abs(me.y - opp.y) <= float(c[1:])
            elif c.startswith("far"):
                ok = abs(me.y - opp.y) >= float(c[3:])
            elif c[0] == "s":
                ok = me.stamina >= float(c[1:])
            elif c[0] == "m":
                ok = me.meter >= int(c[1:]) * self.EX_BAR - 1e-6
            elif c[0] == "h":
                ok = opp.life > float(c[1:]) / 100.0
            elif c[0] == "k":
                ok = opp.life <= float(c[1:]) / 100.0     # 12-10 close-out: the metered ending kills
            else:
                raise ValueError(f"unknown route condition @{c}")
            if not ok:
                return False
        return True

    # 12-17 @guard (FBC_READ): his block stance as the tables' 'blocking' reads it (mkx/analysis/fight.GUARD_ACTIONS:
    # block start, standing and crouching block; with blockstun 0x4A / 0x4B), as bots.PolicyBot._TD_BLOCK_GUARDS
    GUARD_WORDS = (0x0800, 0x0A00, 0x0A01, 0x0901, 0x0B00)
    EX_BAR = 0.33332                 # one bar of meter (bots.PolicyBot.EX_BAR)
    # 12-10: keep 2 bars, but when the match gets tight and the bot needs to land
    # damage to close it out, it goes all out on offense. Closing = his life at most this (one metered aura combo,
    # 37-43% in the 12-10 lab, ends the round): the @all condition (actions.EX_RESERVE). train.py --all-out-life
    ALL_OUT_LIFE = 0.40
    # 12-10: save breakers, but close out the rounds that win the match: a round
    # whose win wins the match is closing too. train.py sets it on the instance (never on the class: a
    # function there would bind as a method): () -> bool from its own MatchEnd count (--all-out-round).
    # Replayed on the recorded runs 12-10: right in all 746 online rounds, no KO counted in 392 Practice runs.
    match_point = None

    def all_out(self, opp=None) -> bool:
        """The bot is closing (route condition @all): his life is at most ALL_OUT_LIFE, or the round
        wins the match (match_point)."""
        if opp is None:
            opp = self.seen()[1]
        if opp.life <= self.ALL_OUT_LIFE + 1e-9:
            return True
        mp = self.match_point
        if mp is None:
            return False
        try:
            return bool(mp())
        except Exception:                 # never in the way of playing: no count, no closing
            return False
    _XRAY_BTNS = int(Btn.STANCE) | int(Btn.BLOCK)    # the X-ray press (route token xray)

    def aura_blocked(self, macro, lead: int = 0) -> bool:
        """macro, started `lead` frames from now, would land its earliest
        Burner button while the last Flame Aura still burns."""
        if self._aura_from is None:
            return False
        k = self._aura_k.get(macro.name)
        if k is None:
            k = self._aura_k[macro.name] = min(self.aura_offsets(macro.steps), default=-1)
        return k >= 0 and self.aura_left(lead + self.net_delay + 1) > k

    @staticmethod
    def _aura_button(steps, i: int) -> int | None:
        """steps[i] begins a Burner motion: the earliest frames from it to the
        button, else None. d alone, b alone, then b+4 (with or without block):
        AURA_BUTTON; or (12-09, the first-direction confirm `~d,?b,4`) d alone,
        d held until the hit (it may end at once), then b+4: d's own frames."""
        if i + 2 >= len(steps):
            return None
        a, b, c = steps[i], steps[i + 1], steps[i + 2]
        if not (a.down and not (a.fwd or a.back or a.up or a.buttons) and a.frames <= 2
                and c.back and not (c.down or c.fwd or c.up) and bool(int(c.buttons) & int(Btn.BK))):
            return None
        if b.back and not (b.down or b.fwd or b.up or b.buttons):
            return Env.AURA_BUTTON
        if b.down and b.until_hit and b.hold and not (b.fwd or b.back or b.up or b.buttons):
            return a.frames
        return None

    @staticmethod
    def _aura_start(steps, i: int) -> bool:
        """steps[i] begins a Burner motion (_aura_button)."""
        return Env._aura_button(steps, i) is not None

    @staticmethod
    def aura_offsets(steps, t: int = 0) -> list:
        """Earliest frames from the macro's start to each Burner button in the
        steps (waits that can end early, confirms and the like, count 0), hit
        branches and choices included."""
        out = []
        for i, st in enumerate(steps):
            k = Env._aura_button(steps, i)
            if k is not None:
                out.append(t + k)
            if st.on_hit:
                out += Env.aura_offsets(st.on_hit, t)
            for c in st.choice or ():
                out += Env.aura_offsets(c, t)
            for conds, alt in st.best or ():
                if "aura" not in conds:      # an @aura alternative is only played with the aura free
                    out += Env.aura_offsets(alt, t)
            plain = (not any(getattr(st, k) for k in Env._CONTROL) and not st.on_hit and not st.choice
                     and not st.best)
            t += st.frames if plain else 0
        return out

    @staticmethod
    def _stamina_start(steps, i: int) -> bool:
        """steps[i] begins a run (second tap with block) or a back dash."""
        return Env._dash_start(steps, i) and (steps[i].back or bool(int(steps[i + 2].buttons) & int(Btn.BLOCK)))

    # steps that go on only once something has hit him (or he is down); not
    # until_block: past it he blocked, and only its on_hit branch follows a hit
    _CONFIRMS = ("until_hit", "now_hit", "if_down")

    @staticmethod
    def _held_dash_start(steps, i: int) -> bool:
        """steps[i] begins the run of a fireball run cancel: _dash_start's
        taps with an attack button held through them from the step before
        (f+1, 1, f+1+block after b+1, 1)."""
        if i < 1 or i + 2 >= len(steps):
            return False
        held = int(steps[i - 1].buttons)
        a, n, b = steps[i], steps[i + 1], steps[i + 2]
        if not held or int(a.buttons) != held or int(n.buttons) != held:
            return False
        if a.up or a.down or a.fwd == a.back or a.frames > 2:
            return False
        if n.up or n.down or n.fwd or n.back or n.frames < 1 or any(getattr(n, k) for k in Env._CONTROL):
            return False
        return (b.fwd == a.fwd and b.back == a.back and not b.up and not b.down
                and int(b.buttons) & held == held and bool(int(b.buttons) & int(Btn.BLOCK)))

    @staticmethod
    def neutral_dash(steps) -> bool:
        """A dash, run or back dash (_dash_start), or a fireball run cancel's
        run (_held_dash_start), the steps play before anything has hit him:
        before the first confirm (_CONFIRMS); a choice
        or a {...} list there counts only when every branch has one (the
        others are still played: pursuit_on drops the branch that dashes).
        Hit branches (on_hit) come after a hit and never count."""
        for i, st in enumerate(steps):
            if Env._dash_start(steps, i) or Env._held_dash_start(steps, i):
                return True
            if st.choice and all(Env.neutral_dash(c) for c in st.choice):
                return True
            if st.best and all(Env.neutral_dash(alt) for _, alt in st.best):
                return True
            if any(getattr(st, k) for k in Env._CONFIRMS):
                return False
        return False

    def _neutral_dash_cached(self, steps) -> bool:
        k = id(steps)
        hit = self._neutral_dash_memo.get(k)
        if hit is None or hit[0] is not steps:
            hit = self._neutral_dash_memo[k] = (steps, self.neutral_dash(steps))
        return hit[1]

    def _remap(self):
        """The RemapPad in the pad chain (DelayedPad -> RemapPad -> ...), or None."""
        p = getattr(self, "pad", None)
        for _ in range(5):
            if p is None:
                return None
            if "scrambled" in type(p).__dict__:
                return p
            p = getattr(p, "__dict__", {}).get("pad")
        return None

    def pursuit_on(self) -> bool:
        """12-06 (Jason's Pursuit was a bot-killing move): his
        Pursuit (Relentless, plain or EX) is on the bot. The game swaps the
        bot's inputs (RemapPad presses through that) and none of its dashes or
        runs come out: worstmm 07:54-14:20 vs Very Hard Jason, 693 Pursuits
        (220 plain, 473 EX), before he was hit: forward dash 0 of 33 picks,
        run 1 of 49, back dash 1 of 25; after the first hit on him 21 of 21,
        31 of 36, 4 of 6; at other times 97%. The swap table is the debuff:
        it flips 25-29 frames into his Pursuit (7 of 7) and back as he is hit
        (4 of 4, within the 3 frames a watcher poll takes) or after ~370
        frames. So: the table is not the identity, and he is not in a hit
        reaction right now (a hit ends it; the table may show the end a
        frame or two late, and a combo's run must not be dropped for that).
        The table is read at most once a frame."""
        _, opp = self.fighters()
        if ((int(opp.action) >> 8) & 0xFF) in (0x46, 0x42):
            return False
        if self._pursuit_at[0] == self._mono:
            return self._pursuit_at[1]
        rp = self._remap()
        on = bool(rp is not None and rp.scrambled())
        self._pursuit_at = (self._mono, on)
        return on

    @staticmethod
    def needs_stamina(steps) -> bool:
        """A run or a back dash anywhere in the steps (hit branches, choices)."""
        return any(Env._stamina_start(steps, i)
                   or (st.on_hit and Env.needs_stamina(st.on_hit))
                   or any(Env.needs_stamina(c) for c in (st.choice or ()))
                   # an @s alternative is only played with the stamina for it
                   or any(Env.needs_stamina(alt) for conds, alt in (st.best or ())
                          if not any(c.startswith("s") for c in conds))
                   for i, st in enumerate(steps))

    @staticmethod
    def _dash_start(steps, i: int) -> bool:
        """steps[i] begins a dash or a run: a horizontal tap (2 frames or
        less, nothing else), nothing pressed, then the same direction again."""
        if i + 2 >= len(steps):
            return False
        a, n, b = steps[i], steps[i + 1], steps[i + 2]
        if a.buttons or a.up or a.down or a.fwd == a.back or a.frames > 2:
            return False
        if (n.buttons or n.up or n.down or n.fwd or n.back or n.frames < 1
                or any(getattr(n, k) for k in Env._CONTROL)):
            return False
        return b.fwd == a.fwd and b.back == a.back and not b.up and not b.down

    def _fresh_dash(self, steps, i: int, frame) -> None:
        """12-05 lab (2 of 2 each): a dash's first tap counts only out of
        neutral (DASH_WINDOW). Out of down (d1 n0 b2 n2 b2, a crouch, the run
        stop's down tap), crouch-block, down-forward or a walk either way it
        is no tap and the dash never comes; one neutral frame first and it
        does. So a dash or run begun with any direction still held gets one
        frame of nothing first (a held button such as block needs none)."""
        if self._prev_d and self._dash_start(steps, i):
            frame(0, 0)
            self.fresh_dirs += 1

    def _walk_guard(self, steps, i: int, frame) -> None:
        """A walk (one horizontal direction alone, 3+ frames) that would be a
        dash's second tap after a press of the same direction from before
        this macro: hold it back (nothing pressed, or a block if an attack
        is coming and the step guards) until the window is past."""
        st = steps[i]
        if st.buttons or st.up or st.down or st.fwd == st.back or st.frames < 3:
            return
        bit = int(st.direction(self.facing_right()))
        if self._prev_d == bit:
            return                       # held already: no new press (out of d+f it is one)
        tap = self._tap_at.get(bit)
        if tap is None or (tap[1] is not None and tap[1] == self._tag):
            return
        n = 0
        while self._mono - tap[0] <= self.DASH_WINDOW and n <= self.DASH_WINDOW:
            if st.reflex and self.attack_coming():
                frame(Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)
            else:
                frame(0, 0)
            n += 1
        if n:
            self.walk_holds += 1
            self.walk_hold_frames += n

    # Cancel windows (12-05 lab, frame-exact): the last frame, counted from
    # the contact of the move being cancelled (the opponent losing life), on
    # which the special's button may land; later presses are dropped. Earlier
    # ones are held and fire on contact. Keys: the game's move keys for
    # Hellfire Scorpion. Re-measured at every frame (tools/cancel_lab.py, 3
    # trials at the edge, 1 frame past it): each is one more than the first
    # table, which had stepped two frames at a time (2,1: +4 and +5 both came
    # out, +6 not, with the fireball and the Burner alike).
    CANCEL_WINDOW = {"SC_ATTACK1_2_3": 5, "SC_ATTACK2_1": 5, "SC_ATTACK1AWAY_2": 5,
                     "SC_ATTACK4TOWARDS": 14, "SC_ATTACK3AWAY": 6, "SC_ATTACK1AWAY": 4}
    # b+1 (12-06 b1 lab, delay 3, standing dummy): b+1 wN ~b,f,1 threw the spear with its
    # button landing up to 4 frames after contact (N 0-5, 2 of 2 each), not at +5 (N 6-10).
    # Its string's 2 came out at +3 (b+1 w8 2), not at +5 (w10; +4 not tried). The held
    # confirm needs the one-frame confirm (opponent_in_hitstun) to make +4; without it the
    # button landed at +5 and nothing came out (0 of 10 b1 hits vs VH in the worstmm run).
    # 2,1,4 has no entry (cause X, 12-05 09:00). The lab's window, 1 frame, counts from the
    # 4's SECOND hit, which lands 19 frames after its first; _contact is the first hit, and in
    # real fights most 4s register only that one. The teleport after it starts 19-20 frames
    # after the first contact (h5mix, no check: 2,330 times; 98.8% of the 1,573 inside routes
    # hit). With the entry every confirm after 2,1,4 was called late and every aura route
    # stopped there (diag10 + h6base: 1 of 112 aura routes that hit got past it).
    # On block (cancel_lab.py --p2-block): 2,1 into the fireball came out to
    # +6, one more than on hit (+7 not). Only 2,1 is block-confirmed (2,1~fbc);
    # other moves use their hit window.
    CANCEL_WINDOW_BLOCK = {"SC_ATTACK2_1": 6}

    # String watch (12-09: the first attack blocked
    # and the second not, so the string confirms, but the bot dropped it). Online
    # 12-07..12-09, 885 string picks had their first contact blocked (he was in
    # blockstun 2 frames after it) and a later hit of the same string landed in
    # 113 (12.8%; offline copies 1,041 of 58,361, 1.8%: the CPU rarely lets go of
    # block inside a string). Those later hits land on the move's usual first
    # active frame and show up on time online too (2,1's 1: 12 frames after the
    # move shows, as on a clean 2,1; tools/analysis/scratch_1209/late_view.py),
    # so he let go of block (or pressed) during the blockstun and the next hit
    # met him the frame it ended. The confirm stopped at his first block
    # (starter_failed), so nothing followed. With string_watch on, after a
    # blocked first contact the confirm keeps watching while the bot's string is
    # still out (_string_out), and stops where _act_wait would let the next pick
    # go: a string he blocks all the way leaves the bot where it was before.
    # A later hit then confirms as a hit on the starter would:
    #   * a route whose cancel is off a later hit (1,2,3~d,b,3 with the 1 blocked
    #     and the 2 hitting) goes on as usual;
    #   * a cancel off the very hit that landed late only makes its window with
    #     the motion entered first and the last direction held for the hit
    #     (`~d,?b,4`: the 12-06 first-direction confirm), which the 2,1 / b+1,2
    #     routes use with the watch on (actions.watch_form, set by train.py);
    #     the old `?24 ~d,b,4` is doomed then (_cancel_doomed: the motion's 3
    #     inputs after the hit, net delay 3) and stops as before.
    # Lab 12-09 (tools/late_link_lab.py, copy, DelayedPad 3, P2 blocks the 2 and
    # lets go 2-14 frames into his blockstun): 2,1 then the aura route, 35.6%
    # true combo after the late 1 (3.0% off). The 12-09 first try, a b+1,2 link
    # off the late hit (move table: 2,1's 1 is +24 on hit), was no combo: he can
    # block again 17 frames after that hit (the reaction script's
    # EnableBlockingInReaction, see tools/lab_core.can_block), as soon as the
    # bot is free, so the table's hit advantage is the animation, not a link.
    string_watch = False

    def _string_out(self) -> bool:
        """string_watch: the bot's string is still out, so a later hit of it may
        land: not hit itself, and not yet where _act_wait lets the next pick go
        (actionable, or link_lead frames before free out of its own attack)."""
        if self.helpless():
            return False
        if self.in_flight():
            return True
        if self.actionable():
            return False
        me, _ = self.fighters()
        if self.link_lead > 0 and ((me.action >> 8) & 0xFF in (0x52, 0x53) or abs(me.z) >= 1
                                   or me.move_hash in LANDING_LAG):
            left = self._free_in()
            if left is not None and left <= self.link_lead:
                return False
        return True

    def _cancel_doomed(self, steps, i: int, st, blocked: bool = False) -> bool:
        """Cause G (12-05): after a hit-confirm (steps[i]) that saw the hit of
        the very move the cancel is for, would the cancel's button land past
        that move's window? (Old diag: 1,2,3~tele confirmed off the last hit
        pressed its button at +8/+9; the teleport never came and the stray
        d,b,3 came out later as something else.) A confirm off an earlier hit
        of the string is fine: the button is then held until contact.
        blocked: the confirm saw a block (CANCEL_WINDOW_BLOCK). Also asked for
        a block-confirm and the hit branch it plays instead (diag9: 2,1~fbc
        off a 2 that whiffed over a crouch confirmed on the 1's block and set
        the fireball's button 9 frames past contact: no fireball, and the run
        cancel after it came out alone, a raw run-in nobody picked)."""
        if self._contact is None:
            return False
        t_c, h = self._contact
        me, _ = self.fighters()
        if not h or h != me.move_hash:
            return False
        m = movedata.by_hash(me.name, me.move_hash) or {}
        key = m.get("key") or m.get("func") or ""
        win = self.CANCEL_WINDOW_BLOCK.get(key) if blocked else None
        if win is None:
            win = self.CANCEL_WINDOW.get(key)
        if win is None:
            return False
        k = 0
        if not st.hold:
            k = self._cancel_lead(tuple(steps[i + 1:]))
            if k is None:
                return False             # no motion and button next: not a cancel
        return self._mono + k + self.net_delay + 1 > t_c + win

    def _cancel_lead(self, seq) -> int | None:
        """Frames from now to the attack button of the cancel `seq` begins
        with (its motion's directions), None if it does not begin with one.
        A {...} step is resolved as _play will resolve it (Env._best_ok, on the
        same frame), a [...] choice by its quickest branch, and only when every
        branch is a cancel (cause AC, 12-06: the 2,1 / b+1,2 / f+4 / 2
        conversions confirm into {@aura ~d,b,4 ...|~b,f,1 ...}; the check
        stopped at the {, so a cancel past the window was still pressed and
        its stray motion came out later as Hell Fire)."""
        k = 0
        for j, nx in enumerate(seq):
            if nx.best:
                alt = next((alt for conds, alt in nx.best if self._best_ok(conds, alt)), None)
                sub = None if alt is None else self._cancel_lead(tuple(alt) + tuple(seq[j + 1:]))
                return None if sub is None else k + sub
            if nx.choice:
                subs = [self._cancel_lead(tuple(c) + tuple(seq[j + 1:])) for c in nx.choice]
                return None if any(s is None for s in subs) or not subs else k + min(subs)
            if nx.buttons & self.ATTACK_BTNS:
                return k
            if not (nx.down or nx.fwd or nx.back) or nx.until_hit or nx.frames > 6:
                return None
            k += nx.frames
        return None

    def _steps(self, macro: Macro, frame, acc: dict, old_block: list, src: str = "pick") -> None:
        """The macro's own steps (_play) under a new tag: directions its
        plain steps hold are its own for the motion hold (MOTION_WINDOW); a
        reflex macro played meanwhile gets its own tag, and the outer one is
        back after it. Raises _Aborted when a confirm fails."""
        self._tags += 1
        outer, self._tag = self._tag, self._tags
        self._ctx.append({"name": macro.name, "src": src, "dirs": [], "pd": None,
                          "last": None, "n": 0})
        outer_sp, self._special_press = self._special_press, None
        try:
            self._obs_late = 0
            self._play(macro, frame, acc, old_block)
        finally:
            self._tag = outer
            self._ctx.pop()
            self._special_press = outer_sp

    def _play(self, macro: Macro, frame, acc: dict, old_block: list) -> None:
        """The steps of _steps (hit branches and mixup picks stay in the
        macro's tag)."""
        for i, st in enumerate(macro.steps):
            if self._ctx and self._ctx[-1]["src"] == "pick" and self._ub_pending():
                self.ub_aborts += 1      # 12-06: a timed escape is pending: the next pick holds for it
                raise _Aborted
            if self.CLONE_RULE and i in self._tele_starts(macro.steps) and self.clone_trap():
                self.clone_aborts += 1   # 12-10: the teleport would come out in his ice clone: stop before its motion
                raise _Aborted
            if st.until_block:
                # 12-04: on with the rest (the fireball cancel) only once he has
                # blocked this macro's attack: blockstun he was not in when the
                # macro began, or blockstun with this macro's chip (blocked
                # normals chip 0.4-0.6%), so a pressure loop's old blockstun
                # does not count. A hit plays on_hit instead and ends the macro.
                waited = 0
                while True:
                    if acc["dealt"] > 1e-4 and self.opponent_in_hitstun():
                        if not st.on_hit:
                            self.confirm_misses += 1
                            raise _Aborted
                        if self._cancel_doomed(st.on_hit, -1, st):
                            self.confirm_late += 1   # its cancel would land past the window
                            raise _Aborted
                        self.hit_branches += 1
                        self._obs_late = self.net_delay
                        self._play(Macro(macro.name, st.on_hit), frame, acc, old_block)
                        return
                    if self.starter_failed() and (not old_block[0] or acc["dealt"] > 1e-4):
                        if self._cancel_doomed(macro.steps, i, st, blocked=True):
                            self.confirm_late += 1   # the fireball would land past the window
                            raise _Aborted
                        self.block_confirms += 1
                        self._obs_late = self.net_delay
                        break
                    # back in neutral = nothing of ours is out (a whiff): stop
                    if waited >= st.frames or self.free():
                        self.confirm_misses += 1
                        raise _Aborted
                    frame(0, 0)
                    waited += 1
                continue
            if st.jump_in:
                # Step.jump_in: the air attack and its frame by the gap now
                me, opp = self.fighters()
                g = abs(me.y - opp.y)
                atk, t_ = next(((a_, t2) for top, a_, t2 in self.JUMP_IN[st.jump_in] if g <= top), ("", 0))
                if not atk:
                    self.jump_skips += 1     # nothing hits from here: no jump
                    raise _Aborted
                from .actions import route_steps as _rs
                self._play(Macro(macro.name, _rs(f"jf af{t_} {atk}")), frame, acc, old_block)
                continue
            if st.choice:
                pick = st.choice[self._rng.randrange(len(st.choice))]
                self._play(Macro(macro.name, pick), frame, acc, old_block)
                continue
            if st.best:
                # 12-06: the most damaging alternative this spot allows (corner,
                # gap, stamina, meter, Flame Aura), checked the moment it is reached
                for k, (conds, alt) in enumerate(st.best):
                    if self._best_ok(conds, alt):
                        key = f"{macro.name}:{k}"
                        self.best_counts[key] = self.best_counts.get(key, 0) + 1
                        if alt and int(alt[0].buttons) & self._XRAY_BTNS == self._XRAY_BTNS:
                            self.route_xrays += 1
                        self._play(Macro(macro.name, alt), frame, acc, old_block)
                        break
                else:
                    key = f"{macro.name}:-"
                    self.best_counts[key] = self.best_counts.get(key, 0) + 1
                    raise _Aborted
                continue
            if st.if_near:
                self._fresh_segment()
                # 12-04: let the run-in close the gap before the follow-up (the
                # run goes on by itself at ~17 units a frame; checked at once,
                # a neutral FBC from 250 was still 210 away and always dropped
                # it). Go on once close and the bot is running (attacks cancel
                # a run) or back in neutral; never during a dash (0x2010 cannot
                # be cancelled: an attack pressed then is lost). If the run or
                # dash ends short, or `frames` pass, stop the run and drop the
                # rest (left alone it runs on, ~1 stamina a frame, down to 0).
                # At least one frame with nothing pressed first: the FBC holds
                # 1 to the end, so a follow-up starting with 1 (d+1) was no new
                # press and only the down came through, a crouch that stops the
                # run (lab 12-04: d+1 whiffed every time from 150-200)
                waited = 0
                while True:
                    me, opp = self.fighters()
                    moving = me.action in (self.DASH, self.RUN)
                    close = abs(me.y - opp.y) <= st.if_near
                    if waited and close and (me.action == self.RUN or (self.free() and not moving)):
                        self._obs_late = self.net_delay
                        break
                    if waited >= st.frames or (self.free() and not moving and not close):
                        self.near_misses += 1
                        self.stop_run(frame)
                        raise _Aborted
                    frame(0, 0)
                    waited += 1
                continue
            if st.now_hit:
                waited = 0
                while not self.opponent_in_hitstun():
                    # back in neutral = nothing of ours is out (the spear keeps
                    # Scorpion in his move until it lands): stop at once, not
                    # stand for up to 20 frames (12-03: after_spear was the top
                    # spot for getting hit in neutral vs Very Hard)
                    if waited >= st.frames or self.free():
                        raise _Aborted
                    frame(0, 0)
                    waited += 1
                self._obs_late = self.net_delay
                continue
            if st.guard:
                calm = 0
                for n in range(st.frames):
                    if (self._escape(frame, acc, old_block) or self._free_punish(frame, acc, old_block)
                            or self._proj_dodge(frame, acc, old_block)
                            or self._antiair(frame, acc, old_block)
                            or self._interrupt(frame, acc, old_block)
                            or self._whiff(frame, acc, old_block)
                            or (self.slide is not None and self._slide_neutral(frame, acc, old_block))):
                        break
                    d = Dir.NONE if self.overhead_threat() else Dir.DOWN
                    frame(d, Btn.BLOCK)
                    _, opp = self.seen()
                    busy = ((opp.action >> 8) & 0xFF in (0x52, 0x53, 0x42, 0x12)
                            or self.projectile_out())
                    calm = 0 if busy else calm + 1
                    if n >= 6 and calm >= st.guard_calm:
                        break
                self._obs_late = 0
                continue
            if st.until_ready:
                self._fresh_segment()
                # 12-04: inputs that need a clean start (a run's f,f; the FBC's
                # timed hold) wait until the bot can act. Knocked down, getting
                # up or knocked about: drop them (no wake-up FBC); being hit or
                # in blockstun ends the macro anyway (frame() -> _Interrupted).
                # Online (link_lead) they start link_lead frames early, as `r`.
                waited, lead = 0, 0
                while self.in_flight() or not self.free():
                    me, _ = self.fighters()
                    if (me.action >> 8) & 0xFF in (0x46, 0x42, 0x62) or waited >= st.frames:
                        self.ready_drops += 1
                        raise _Aborted
                    if self.link_lead > 0 and not self.in_flight():
                        left = self._free_in()
                        if left is not None and left <= self.link_lead:
                            self.early_links += 1
                            lead = left
                            break
                    self.inflight_waits += self.in_flight()
                    frame(0, 0)
                    waited += 1
                if waited:
                    self.ready_waits += 1
                if self._special_failed():
                    raise _Aborted
                self._obs_late = max(0, self.net_delay - lead)
                continue
            if st.until_free:
                self._fresh_segment()
                waited, lead = 0, 0
                early = self.link_lead + st.lead     # Step.lead (r-4): a special's motion next
                while (self.in_flight() or not self.free()) and waited < st.frames:
                    if early > 0 and not self.in_flight():
                        # online the next input lands net_delay frames after it is
                        # set, so set it that much before the bot can act
                        left = self._free_in()
                        if left is not None and left <= early:
                            self.early_links += 1
                            lead = left
                            break
                    self.inflight_waits += self.in_flight()
                    frame(0, 0)
                    waited += 1
                if self._special_failed():
                    raise _Aborted
                self._obs_late = max(0, self.net_delay - lead)
                continue
            if st.air_gap or st.land_z:
                # 12-06 jump-ins: time the air attack (air_gap) or the attack
                # just before touchdown (land_z) off the real flight, as it will
                # be when the next input lands (net_delay frames on)
                waited, prev, was_air = 0, None, False
                while True:
                    me, opp = self.fighters()
                    z, gap = float(me.z), abs(me.y - opp.y)
                    vz = 0.0 if prev is None else z - prev[0]
                    vg = 0.0 if prev is None else gap - prev[1]
                    airborne = z > 0.5
                    was_air = was_air or airborne
                    if st.land_z:
                        if was_air and not airborne:
                            break                    # down already: press now
                        if prev is not None and vz < 0 and z + vz * self.net_delay <= st.land_z:
                            break
                    else:
                        if (was_air and not airborne) or (not was_air and waited > 10):
                            self.air_drops += 1      # never in range before landing (or never jumped)
                            raise _Aborted
                        if airborne and prev is not None and vz <= 0.5 and gap + vg * self.net_delay <= st.air_gap:
                            self.air_attacks += 1
                            break
                    if waited >= st.frames:
                        if st.air_gap:
                            self.air_drops += 1
                        raise _Aborted
                    frame(0, 0)
                    waited += 1
                    prev = (z, gap)
                self._obs_late = 0
                continue
            if st.a2a:
                # 12-06 jump attacks off the plain jumps (Step.a2a): frames up are
                # counted from the first one off the ground (|z| >= 1), as af is
                waited, prev, was_air, k, late = 0, None, False, 0, False
                while True:
                    me, opp = self.fighters()
                    gap = abs(me.y - opp.y)
                    vg = 0.0 if prev is None else gap - prev
                    up = me.action in self.JUMP_STATES or abs(me.z) >= 1.0
                    if up:
                        was_air = True
                        if k or abs(me.z) >= 1.0:
                            k += 1
                    elif was_air or waited > 10:
                        # landed (or never jumped): an empty jump, or one that had him
                        # in reach only too late for an air attack
                        if late:
                            self.a2a_late += 1
                        else:
                            self.a2a_empty += 1
                        raise _Aborted
                    his_jump = abs(opp.z) >= 1.0 and (opp.action >> 8) & 0xFF in (0x20, 0x52, 0x53)
                    punch = st.a2a_punch
                    lands = k + 1 + self.net_delay      # frames after take-off the press would land
                    lead = self.A2A_LEAD_PUNCH if punch else self.A2A_LEAD
                    ground = (k + self.net_delay >= (self.A2A_GROUND_FROM_PUNCH if punch else self.A2A_GROUND_FROM)
                              and (not punch or lands <= self.A2A_GROUND_LAST_PUNCH))
                    if (k and gap + vg * (self.net_delay + lead) <= st.a2a
                            and (his_jump or ground)):
                        if lands <= self.A2A_AIR_LAST:
                            self.a2a_presses += 1
                            break
                        # past A2A_AIR_LAST it would come out on the ground (a standing
                        # 3 off the kick): no press, ride the jump out to the landing
                        late = True
                    if waited >= st.frames:
                        if late:
                            self.a2a_late += 1
                        else:
                            self.a2a_empty += 1
                        raise _Aborted
                    frame(0, 0)
                    waited += 1
                    prev = gap
                self._obs_late = 0
                continue
            if st.air_frame:
                # 12-06 jump-ins by time in the air (see Step.air_frame), counted
                # from the first frame up (|z| >= 1), as the 12-06 sweeps were.
                # In the air = a jump state or off the ground: at take-off the
                # height reads 2.4 then 0.0 for a frame (0x200E -> 0x2009, lab
                # 12-06) before it rises, and that 0 is not a landing
                def up_(f):
                    return f.action in self.JUMP_STATES or abs(f.z) >= 1.0
                k = 0
                for s_ in reversed(self.feat.hist):
                    f_ = self.fighters(s_)[0]
                    if not up_(f_):
                        break
                    k = k + 1 if (k or abs(f_.z) >= 1.0) else 0
                if k:                    # frames since the first one off the ground
                    k = 0
                    for s_ in reversed(self.feat.hist):
                        f_ = self.fighters(s_)[0]
                        if not up_(f_):
                            break
                        k += 1
                    first = 0
                    for i_, s_ in enumerate(reversed(list(self.feat.hist)[-k:])):
                        if abs(self.fighters(s_)[0].z) >= 1.0:
                            first = i_
                    k = first + 1
                waited = 0
                while True:
                    me, opp = self.fighters()
                    if not up_(me) and (k > 0 or waited > 10):
                        self.air_drops += 1          # landed (or never jumped): empty jump
                        raise _Aborted
                    if k > 0 and k + self.net_delay >= st.air_frame:
                        # 12-06 14:00: not at him lying knocked down or getting up
                        # (WAKE_STATES): there it cannot hit (0 of 62 pressed so in
                        # the 07:00-13:30 worstmm fights) and only adds the landing
                        # recovery (LANDING_LAG: no block) as he rises; the bot was
                        # hit within 90 frames of landing in 62% of the 112 jumps
                        # at a downed enemy. Held while he is down; still down 5
                        # frames on, the jump lands empty (as out of reach)
                        down = opp.action in self.WAKE_STATES
                        if not down and (not st.air_reach or abs(me.y - opp.y) <= st.air_reach):
                            self.air_attacks += 1
                            break
                        if k + self.net_delay >= st.air_frame + 5:
                            self.air_drops += 1      # never in reach (or he stayed down)
                            self.air_down += down
                            raise _Aborted
                    if waited >= st.frames:
                        self.air_drops += 1
                        raise _Aborted
                    frame(0, 0)
                    waited += 1
                    f_ = self.fighters()[0]
                    if k:
                        k += 1
                    elif abs(f_.z) >= 1.0:
                        k = 1
                self._obs_late = 0
                continue
            if st.hold_jump:
                # 12-06 (Step.hold_jump): up held through the bot's own recovery
                # until it is in the air, so the jump comes out on its first free
                # frame whatever the net delay
                from .actions import step as _mkstep
                hs = _mkstep(st.hold_jump, 1)
                waited = 0
                while abs(self.fighters()[0].z) < 1.0:
                    if waited >= st.frames:
                        raise _Aborted
                    frame(hs.direction(self.facing_right()), 0)
                    waited += 1
                self._obs_late = self.net_delay
                continue
            if st.if_down:
                if (self.seen()[1].action >> 8) & 0xFF != 0x46:
                    raise _Aborted
                continue
            if st.until_getup:
                # only while he is down or still being hit (0x46xx: grabbed,
                # lying, juggled); standing or blocking -> stop at once
                waited = 0
                while True:
                    a = self.seen()[1].action
                    if a == 0x6202:
                        break
                    if waited >= st.frames or (a >> 8) & 0xFF != 0x46:
                        raise _Aborted
                    frame(0, 0)
                    waited += 1
                self._obs_late = self.net_delay
                continue
            if st.until_hit:
                # confirmed = this macro has hurt them (a fresh hit, not an
                # earlier one still showing) and they are still comboable.
                # Stop at once when they are seen blocking it instead of
                # waiting out the window idle (vs Hard AI only 2-8% of the
                # pro-move starters were blocked in the 12-02 runs; most were
                # stuffed or whiffed)
                waited = 0
                hold = st.direction(self.facing_right()) if st.hold else 0
                # ?+60 (12-06): only a hit after this step began (the special a
                # conversion cancelled into, not the starter still showing)
                d0 = acc["dealt"] if st.fresh else 0.0
                watching = False         # string_watch: blocked, still watching the string
                missed = False           # 12-15: the starter did not hit (Step.on_miss)
                while not (acc["dealt"] > d0 + 1e-4 and self.opponent_in_hitstun()):
                    if waited >= st.frames:
                        missed = True
                        break
                    if not watching and self.starter_failed() and not old_block[0]:
                        if st.on_miss or not (self.string_watch and self._string_out()):
                            missed = True
                            break
                        watching = True
                        self.late_watches += 1
                    if watching and not self._string_out():
                        raise _Aborted       # he blocked it all: over where it was before
                    if st.fresh and waited > self.net_delay + 3 and self.free():
                        missed = True        # nothing of ours out any more: it whiffed
                        break
                    frame(hold, 0)
                    waited += 1
                if missed:
                    if not st.on_miss:
                        raise _Aborted
                    self.miss_branches += 1  # the rest of the string instead of the combo (12-15)
                    # 12-18: the branch is a new plan from here: blockstun he is already in (the starter's, a
                    # blocked 2,1 before a raw 4) is old for its own confirms, as at a macro's start; with the
                    # macro's old_block a branch's ?+ wait stopped at once on the 2,1's blockstun (raw4lab)
                    self._play(Macro(macro.name, st.on_miss), frame, acc, [self.starter_failed()])
                    return
                if watching:
                    self.late_hits += 1
                if self._cancel_doomed(macro.steps, i, st):
                    self.confirm_late += 1
                    raise _Aborted
                self._obs_late = self.net_delay
                continue
            if self._stamina_start(macro.steps, i) and self.fighters()[0].stamina < self.RUN_STAMINA:
                self.stamina_drops += 1      # it would come out as steps (and a block): not the pick
                raise _Aborted
            if ((self._dash_start(macro.steps, i) or self._held_dash_start(macro.steps, i))
                    and self.pursuit_on()):
                self.pursuit_drops += 1      # Jason's Pursuit: no dash or run comes out (pursuit_on)
                raise _Aborted
            k_aura = self._aura_button(macro.steps, i)
            if k_aura is not None and self.aura_left(k_aura + self.net_delay + 1) > 0:
                self.aura_drops += 1         # it would come out as b+4 (or nothing): not the pick
                raise _Aborted
            self._fresh_motion(macro.steps, i, frame)
            self._fresh_dash(macro.steps, i, frame)
            self._walk_guard(macro.steps, i, frame)
            n_frames = st.frames
            if st.obs_wait:
                # a `w` right after a wait for something seen: online the next
                # press lands net_delay frames after it is set, so cut the wait
                # by that (less what the wait let go early): same game frame as
                # offline (Step.obs_wait)
                cut = min(st.frames, self._obs_late)
                n_frames -= cut
                self._obs_late -= cut
                self.wait_cuts += cut
            else:
                self._obs_late = 0
            if st.special and n_frames > 0:
                self._special_press = self._mono     # cause AC: checked at the next r / ready
            p2 = self._p2_plan(macro.steps)[i] if self.second_pad else None
            if p2 is not None:
                for w in p2[0]:                      # the second pad's roll before a forward press (12-12)
                    frame(w.direction(self.facing_right()), 0, self._tag)
            for j in range(n_frames):
                if st.reflex and (self._escape(frame, acc, old_block)
                                  or self._free_punish(frame, acc, old_block)
                                  or self._proj_dodge(frame, acc, old_block)
                                  or self._antiair(frame, acc, old_block)
                                  or self._interrupt(frame, acc, old_block)
                                  or self._whiff(frame, acc, old_block)
                                  or (self.slide is not None and self._slide_neutral(frame, acc, old_block))):
                    break
                if st.reflex and self.attack_coming():
                    frame(Dir.NONE if self.overhead_threat() else Dir.DOWN, Btn.BLOCK)
                elif st.reflex and self.jump_block_due():
                    self.jump_blocks += 1
                    frame(Dir.NONE, Btn.BLOCK)         # stand: an air attack is never a low (but LOW_AIR_CROUCH's)
                else:
                    w = p2[1][j] if p2 is not None and j < len(p2[1]) else st
                    frame(w.direction(self.facing_right()), st.buttons, self._tag)

    def release(self) -> None:
        self.pad.release()
        self._prev_d = 0

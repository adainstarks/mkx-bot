"""Play the loaded fight with the current network, exploring, and record it.

Run the learner next to it and the bot improves while it plays:

    python -m mkx.learner            (terminal 1: trains on data/runs)
    python train.py --minutes 30     (terminal 2: plays, with the game in front)

Load a fight first (Practice with the enemy set to AI works best: no loading
screens). Every few minutes the bot plays a stretch with exploration off;
those stretches are the learning curve (data/runs/<run>/curve.jsonl).

Online (--online: tools/takeover.py) a run lasts until the fight unloads,
usually one match, sometimes several back to back in a lobby, so it ends
inside a phase. --fight-stats (on with --online) therefore also writes the
row of the phase a stop cuts off ("partial": true, "end": why) and of phases
under 10 s. Before 12-04 evening those counts were lost: 18 of that day's 26
online runs had no row at all.

Stop it with Ctrl+C or by creating a file named STOP in this folder.
"""
from __future__ import annotations

import os as _os

# 12-17 (docs/BOLT_ONS.md part 5): one math-library thread, set before numpy loads. numpy's OpenBLAS otherwise
# splits each of the net's matrix-vector products over every core (24 on the PC); with three bots and their games
# sharing the CPU the threads wait on each other (tools/bench_play_net.py on Hamilton, 4 cores, three at once:
# 162 ms a decision by default, 1.4-1.7 ms with one thread; alone 0.99 vs 1.25 ms). The Hamilton copies already
# ran with one (ham_data.sh). Set OPENBLAS_NUM_THREADS before starting to choose otherwise.
# 12-17 06:4x: not under the takeover (his online games: one bot alone with his game). On the PC one bot alone
# took a median 2.20 ms a decision with one thread and 1.50 with the default; three at once 4.88 against 5.35.
import sys as _sys

if "--takeover" not in _sys.argv:
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        _os.environ.setdefault(_v, "1")

import argparse
import datetime
import json
import random
import shutil
import sys
import time
import zipfile
import zlib
from pathlib import Path

from mkx import screen
from mkx import movedata
from mkx import attack_props
from mkx import projectiles
from mkx import zoner_range
from mkx import ab as _ab                 # 12-16: the A/B switch file (ab_switch)
from mkx.adapt import FightAdapt
from mkx.poke_rule import PokeTracker
from mkx import counters as counters_mod
from mkx.counters import Counters
from mkx.actions import (action_set, antiair_option, aura_antiair, attack_first_hits, dodge_options, first_hit_reach,
                         interrupt_options, meter_escape, dash_escape, move_reach, punish_options,
                         throw_first_hits, whiff_options, with_routes, high_first)
from mkx.cmdfile import put
from mkx.bots import PolicyBot
from mkx.env import Env, NoFight
from mkx.features import layout_of
from mkx.hookpad import HookPad
from mkx.takeover import Takeover
from mkx.match_end import MatchEnd
from mkx import online_who
from mkx.mem import GameNotRunning, Process
from mkx.oki_gate import LieTracker, OkiGate, OkiTables, load_meaty, predict_plan
from mkx.pad import Btn, DelayedPad, Pad, RemapPad
from mkx.policy import QPolicy
from mkx.runner import Recorder, Tally, run_bot
from mkx.side import SideFinder, intro_quiet, probe_side
from mkx.state import PadTable, StateReader

ROOT = Path(__file__).resolve().parent
STOP = ROOT / "STOP"
RESTART_OTHER_SIDE = 3        # exit code: tools/takeover.py starts us again at once
NO_NETWORK = 5                # exit code: --online and no network loaded (12-07), nothing played
SAT_OUT = 6                   # exit code: sat the whole fight out, never took the pad (12-08)
MATCH_DONE = 7                # exit code: --one-match and the match is over (12-09): tools/takeover.py
                              # gives the next match to the next A/B arm
NO_ROUND = 8                  # exit code: --one-match and the fight unloaded before a round was played
                              # (started after the last match of a set): not a turn
# 12-04 01:00: the block-tap gate spammed block on the player's own fighter instead
# of confirming his side (his controller's record did not change); off until
# that is understood. The side check during play still corrects a wrong side.
# Understood 12-09: block is a trigger (RT), and the side finder watches only
# the button word (mkx/side.py BUTTONS), so its own taps were never evidence.
# Replaced by the intro probe (mkx/side.py probe_side, --no-side-probe).
CONFIRM_BEFORE_PLAYING = False
# frames of input delay online (12-04 online_h4 runs: median 3 more steps
# from a press to the attack showing than offline); --online-fix uses it
ONLINE_DELAY = 3


def read_side_hint(path: Path, pid: int, reader, names: list | None = None, rematch_ok: bool = True) -> int | None:
    """The side a bot that just exited found for this same fight, if any.
    12-09 --one-match: a bot that stopped at the end of a match leaves a hint
    marked rematch, with both fighters' names; it also holds across the
    rematch reload (the fight tick starts again) for REMATCH_HINT_S while the
    same two fighters are on the same sides (the rematch sets of 12-09, up
    to 12 matches in one train.py, never changed sides)."""
    try:
        h = json.loads(path.read_text())
        if h["pid"] != pid:
            return None
        age = time.time() - h["time"]
        if age < 20 and reader.frame() >= h["frame"]:
            return int(h["side"])
        if rematch_ok and h.get("rematch") and age < REMATCH_HINT_S and names is not None and list(names) == h.get("names"):
            return int(h["side"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


REMATCH_HINT_S = 180.0


def costume_side(path: Path, pid: int, names: list, candidates: list) -> tuple[int | None, str]:
    """12-10, a Scorpion mirror: both fighters were Hellfire Scorpion, so 'the only
    Hellfire fighter' could not tell, and the bot played player 1 on --player 1 while he was
    player 2 (his costume char_scorpion_j in every match that night, the opponent's
    char_scorpion_a). His fighter's name, costume included, from data/copies/costume_<slot>.json
    (written at a match's end only when the side was not a coin flip; costume_note), for this
    same game, and the one candidate side whose fighter has that name. (side, name), or
    (None, '') when no note names his fighter or both or neither candidate has it."""
    try:
        h = json.loads(path.read_text())
        if h["pid"] != pid or not h.get("name"):
            return None, ""
        own = str(h["name"])
    except (OSError, ValueError, KeyError, TypeError):
        return None, ""
    same = [i for i in candidates if i in (0, 1) and names[i] == own]
    return (same[0], own) if len(same) == 1 else (None, "")


def costume_note(side_how: str, finder_side: int | None, me: int) -> bool:
    """Whether a finished match may write his costume: the side was not a coin flip
    ('a guess: --player'), or the input records confirmed it."""
    return not side_how.startswith("a guess: --player") or finder_side == me


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="train")
    ap.add_argument("--keep-stop", action="store_true",
                    help="do not clear an old STOP file at start (tools/train_copies.py rotation)")
    ap.add_argument("--partner", choices=("on", "off"), default="off",
                    help="12-12 (docs/PARTNERS.md, mkx/tick.py): a partner (train.py --follow on the same --slot) plays"
                         " player 2 of this copy; every frame waits up to 20 ms for its input before the bot's own")
    ap.add_argument("--follow", action="store_true",
                    help="12-12 (docs/PARTNERS.md): be the partner: player 2 of the copy --slot, on its second pad,"
                         " frame by frame as the bot's train.py (--partner on) publishes them. No acks, Start presses,"
                         " STOP removal or memory writes; stops once the bot has published nothing for --follow-timeout s")
    ap.add_argument("--follow-timeout", type=float, default=10.0)
    ap.add_argument("--second-pad-motions", choices=("on", "off"), default="on",
                    help="12-12: with --follow, play special motions rolled as the copy's second pad reads them"
                         " (actions.second_pad_frames: d,db,b and b,db,d,df,f); off = as written (they mostly fail)")
    ap.add_argument("--minutes", type=float, default=30.0, help="game time to play")
    ap.add_argument("--player", type=int, default=1, choices=(1, 2))
    ap.add_argument("--weights", default="weights/latest.npz")
    ap.add_argument("--eps", type=float, default=0.15,
                    help="share of decisions that are random while exploring")
    ap.add_argument("--explore-minutes", type=float, default=4.0)
    ap.add_argument("--eval-minutes", type=float, default=1.0)
    ap.add_argument("--delay", type=int, default=0,
                    help="frames of delay on what the bot sees of the opponent")
    ap.add_argument("--variation", default="",
                    help="the bot's variation, e.g. Ninjitsu (decides which kombos it has)")
    ap.add_argument("--opponent", default="practice AI", help="note for the record")
    ap.add_argument("--beat", default="",
                    help="heartbeat file, rewritten about once a second (tools/train_copies.py watches it)")
    ap.add_argument("--no-focus", action="store_true")
    ap.add_argument("--pid", type=int, default=0,
                    help="play this game copy (default: the only/first MK10.exe)")
    ap.add_argument("--slot", type=int, default=-1,
                    help="copy started by tools/launch_copy.py --slot N: drive its hooked"
                         " pad (no virtual controller, no window focus needed)")
    ap.add_argument("--escape", default="teleport",
                    help="macro played on reflex when an unblockable starts ('' = keep guarding)")
    ap.add_argument("--no-meter-escape", action="store_true",
                    help="no meter escape (Env.UB_ESCAPE_METER, Goro's far Jump Stomp with a bar: EX "
                         "teleport into the spear route); the plain --escape macro always")
    ap.add_argument("--no-dash-escape", action="store_true",
                    help="no dash escape (Env.ub_escape_dash: Goro's far Jump Stomp, the bot on the "
                         "ground: a dash under him, the spear as he lands, the spear route)")
    ap.add_argument("--no-punish", action="store_true",
                    help="no punish reflex after blocking an unsafe move")
    ap.add_argument("--predict-punish", action="store_true",
                    help="12-07 predictive punish (Env._punish_ahead): from the blockstun, the press set to land"
                         " a frame after the bot's free frame by the game AI's record. Copies A/B 12-07..09 (slot 1"
                         " on, 2 off, delay 3): after blocked -7..-12 moves punished 43%% vs 10%%, +3.65%% of a bar a"
                         " block. Held back online since 12-09 23:59 (tools/takeover.py: '-- --predict-punish' turns"
                         " it on): in the lab its d2 touched nothing after Tremor's d+4")
    ap.add_argument("--punish-routes", choices=("on", "off"), default="off",
                    help="12-10: the blocked-move punishes (plain, predictive, by recovery) try the combo routes"
                         " first (actions.ROUTE_PUNISH: 2,1 and b+1,2 into Flame Aura, b+3 into the spear, 1,2,3"
                         " into the teleport; each held to its first hit's start-up and reach); and every punish"
                         " (blocked move, whiff, free move, projectile) passes over punishers whose first hit is a"
                         " high when his move is a crouching one (Env.punish_crouch, PUNISH_CROUCH_V). Default off")
    ap.add_argument("--punish-exact", choices=("on", "off"), default="off",
                    help="12-11: the exact punish (Env.punish_exact) in place of the predictive one: his free frame from"
                         " the game's own attack table and the recordings (mkx/attack_props.py, every character and"
                         " variation), a move's later hits waited out, and of the attacks that touch him before he is"
                         " free the one that earns the most (mkx/punish_table.py). Default off")
    ap.add_argument("--no-predict-punish", action="store_true",
                    help="12-09: the predictive punish off, over the --predict-punish takeover passes")
    ap.add_argument("--no-free-punish", action="store_true",
                    help="no punish of his moves that can neither hit nor block (Env.FREE_MOVES: Jason's Pursuit)")
    ap.add_argument("--no-whiff", action="store_true",
                    help="no whiff punish reflex (opponent move that touched nobody)")
    ap.add_argument("--no-antiair", action="store_true", help="no anti-air reflex (d2 on jump-ins)")
    ap.add_argument("--aa-aura", choices=("on", "off"), default="off",
                    help="12-09: the anti-air reflex plays the flame aura near his forward jump's take-off"
                         " (and the aura routes' tail on a hit) when no aura is burning; the d2 keeps its"
                         " own timing otherwise (Env.antiair_aura). Off until the lab and copies say on")
    ap.add_argument("--aa-aura-online", choices=("on", "off"), default="off",
                    help="12-11: with --online the flame aura anti-air (--aa-aura on) stays off unless this is on."
                         " Online since 12-10 (every online run to 12-11 03:30): the aura anti-air hit first 49%% of"
                         " the time and the bot was hit first 49%%, net -0.5%% of a bar a press (51); the d2 anti-air"
                         " hit first 69%%, net +7.9 (111), above the aura at every distance (<=120: +8.1 / +3.5;"
                         " 120-220: +7.7 / -1.3). The d2 then takes every forward jump on its own timing."
                         " Correction 12-11 04:3x: those nets were over 90 frames and cut the aura's combo short"
                         " (it runs ~385 frames): by true combo the aura's hits did 21.8%% on average (34.3%% in 12"
                         " of 25; the short ones were his breakers), the d2's 13.0%%; the aura's fault is its"
                         " timing: it hit first 51%%, the d2 73%%")
    ap.add_argument("--aa-lead", type=int, default=Env.AA_LEAD,
                    help="12-14: frames before his landing the reflex anti-air's first hit is aimed at (the net delay"
                         " is added; default 10, the 12-03 lab value against the CPU). Online the d2 replayed best"
                         " 3-4 frames earlier (13-14): +2.5%% of a bar a d2 [+0.8, +4.4]; copies cannot show it")
    ap.add_argument("--air-d2-under", type=float, default=None,
                    help="12-14: with --air-read, the anti-air answer to his forward jump is the d2 when his take-off"
                         " gap is from 100 to under this (300 measured), the air read's choice past it; 0 = off."
                         " Default (12-18: after a flame aura the bot sometimes attacked empty air)"
                         ": 300 online / takeover, 0 on copies. It had never been switched on:"
                         " online 12-10..12-17 the aura anti-air touched nothing in 86 of 274 jumps, 67 of them from"
                         " take-off gaps under 300."
                         " Online since 12-06 d2 under 300 / aura from 300 beat always the aura by +6.3%% of a bar a"
                         " jump [+1.9, +10.8]; copies cannot decide it (the CPU's jumps follow a script per character)")
    ap.add_argument("--air-read", choices=("on", "off"), default="off",
                    help="12-11: against each forward jump the anti-air worth most against what this opponent has done"
                         " in his jumps so far (mkx/air_read.py): the flame aura against punches and empty jumps"
                         " (34%% true combo), the d2 against kicks and when the aura cannot start in time, the guard"
                         " when neither pays. Lifts --aa-aura-online's hold: the hold was for an aura that went out"
                         " against every jump")
    ap.add_argument("--jumpin-block", choices=("on", "off"), default="off",
                    help="12-11: a wait, crouch or back-walk stands and blocks while his forward jump comes down within"
                         " reach (Env.jumpin_block), not only once his air attack shows")
    ap.add_argument("--slide", choices=("on", "off"), default="off",
                    help="12-11: the takedown read (mkx/slide.py, weights/slide/latest.npz): the takedown, or the EX one"
                         " (armored from its first frame), whenever the read of the recorded online fights says it pays"
                         " (out of blockstun, the get-up, the bot's own recovery, neutral)")
    ap.add_argument("--slide-go", type=float, default=6.0, help="--slide: %% of a bar it has to be worth at its button")
    ap.add_argument("--slide-look", type=float, default=4.0, help="--slide: ... and when its motion begins")
    ap.add_argument("--slide-spots", default="block,getup,own,neutral",
                    help="12-17: the spots --slide may look at, any of block (out of blockstun), getup (the bot's"
                         " get-up), own (its own move's recovery), neutral. 12-17:"
                         " the online test runs getup alone")
    ap.add_argument("--slide-wake-share", type=float, default=1.0,
                    help="12-17: with --slide and the getup spot, a coin per get-up of the bot: the takedown may look"
                         " at that get-up only when it comes up on (this share). Every coin goes into the stats rows"
                         " ('wake_td': [fight frame, 1 / 0]) for tools/analysis/wake_td_ab.py. 1 = every get-up, no coin")
    ap.add_argument("--wake-air", choices=("on", "off"), default="off",
                    help="12-11, getting up: the pick is made before the first free frame (the get-up is 9 frames every"
                         " time), and with him in the air near the bot it is d+2 or a standing block (Env.wake_call)")
    ap.add_argument("--wake-pick", type=int, default=0,
                    help="12-12 10:2x: the first pick after a knockdown is made with this many rows of the get-up left;"
                         " a guard pick holds block from there (it needs 3+ rows), any other is pressed where --wake-air"
                         "'s early pick presses it (Env.wake_pick). 0 = off")
    ap.add_argument("--whiff-exact", choices=("on", "off"), default="off",
                    help="12-11: his attacks that touch nobody are punished from the same table as the blocked ones"
                         " (Env._whiff_exact; needs --punish-exact on), in place of the whiff reflex")
    ap.add_argument("--stun-pick", choices=("on", "off", "ab"), default="off",
                    help="12-12: after a blocked hit with no punish and him not plus, the next pick is made 10 rows"
                         " before the bot is free, from the view of its free row, and its attack goes in from the"
                         " blockstun to show on free + 1 (Env.stun_pick; needs --punish-exact on). ab: a coin per"
                         " blockstun it could be made in, tails holds it back (tools/analysis/stun_pick_ab.py)."
                         " Default off")
    ap.add_argument("--p2-params", default="",
                    help="the stand-in's settings, e.g. REACT=13,skill=0.7 (mkx/person.py); default: data/persons/skill.json's")
    ap.add_argument("--p2-person", default="", metavar="FILE",
                    help="12-11 (mkx/person.py): play the copy's second pad from this file (tools/build_person_db.py): P2"
                         " does what recorded opponents did in the same spot. Needs a copy with --p2-pad and Practice's"
                         " dummy on the second pad (tools/train_copies.py: char_subzero_a:2@person)")
    ap.add_argument("--p2-torment", choices=("on", "off"), default="off",
                    help="12-16 (mkx/torment.py): play the copy's second pad as the tormentor: it walks in and throws"
                         " every attack of its character and variation in turn, overheads most (the guard's test)."
                         " Needs a copy with --p2-pad (tools/train_copies.py: char_johnnycage_a:Stunt_Double@torment)")
    ap.add_argument("--zoner-read", type=float, default=0.0,
                    help="12-17 v6 (mkx/zoner.py READ_WAIT): with --p2-zoner, how often (0-1) she waits 10-25 frames"
                         " after a gun instead of chaining the next, and blocks a teleport she sees then")
    ap.add_argument("--p2-zoner", choices=("on", "off"), default="off",
                    help="12-17 (mkx/zoner.py): play the copy's second pad as a zoning spammer (Full Auto Jacqui: Hand"
                         " Cannon, Low Rocket, Up Rocket from range, backdash and pokes up close). Needs a copy with"
                         " --p2-pad (tools/train_copies.py: char_jaxjr_a:2@zoner)")
    ap.add_argument("--throw-guard", choices=("on", "off"), default="off",
                    help="12-16 (mkx/env.py THROW_GUARD): no new attack press of a free bot into his throw start-up"
                         " (hash fb5f2494); block held until it is over, so the grab meets an idle bot that escapes it."
                         " Online 12-04 to 12-16: idle 52%% escaped / 34%% thrown, pressing 21%% / 61%%, 0 of 154"
                         " presses stuffed the throw")
    ap.add_argument("--escape-at", type=int, choices=(0, 1, 2, 3), default=3,
                    help="12-16 (mkx/env.py ESCAPE_AT): the held frame (the bot's own count) the throw escape press"
                         " goes in on when the thrower's hash names the throw; 3 = as before, 2 = the 12-02 test's"
                         " earliest, 0 and 1 untested")
    ap.add_argument("--torment-only", choices=("all", "jumps", "throws"), default="all",
                    help="12-16: with --p2-torment on, 'jumps' throws only the tormentor's jump attacks (forward, neutral and"
                         " back jumps at four timings, the air specials) to test the guard against every fighter's jumps;"
                         " 'throws' only throws (plain, forward, back, tick throws) to test the throw escape")
    ap.add_argument("--value-gate", choices=("on", "off"), default="off",
                    help="12-11: a pick becomes the network's best move of another kind when that kind is worth more"
                         " against people in a state like this one (mkx/pick_value.py: trained on the copies' picks,"
                         " then on the online ones, judged on online sessions left out)")
    ap.add_argument("--value-margin", type=float, default=None,
                    help="how many %% of a bar more the other kind must be worth (default: ValueGate.MARGIN)")
    ap.add_argument("--value-file", default=None, help="the model's weights (default: weights/pick_value/latest.npz)")
    ap.add_argument("--aa-aura-squat", choices=("on", "off"), default="off",
                    help="12-11: fire the flame aura anti-air from his forward jump's squat (0x2004 seen on the"
                         " ground, 2-4 frames before take-off) instead of only after he leaves the ground"
                         " (Env.AA_AURA_SQUAT)")
    ap.add_argument("--aa-aura-motion", type=int, default=0,
                    help="12-11: the aura anti-air's motion as d for N frames then b+4 together (0 = ~d,b,4:"
                         " d 2, b 2, b+4; 1 = the button 3 frames sooner, 2 = 2 sooner)")
    ap.add_argument("--aa-box", action="store_true",
                    help="time the anti-air by where the jumper will be (12-05, Env.aa_box): the reflex "
                         "fires then, and a d2 the policy picks earlier against his jump is held until then")
    ap.add_argument("--aa-early", choices=("on", "off", "auto"), default="auto",
                    help="12-12 (the anti-air was too predictable): a d2 the policy picks fewer than"
                         " Env.AA_EARLY frames after he left the ground in his own jump waits, blocking, and goes out"
                         " then (Env.aa_early; online 12-05..12-12 the policy's d2 pressed 0-5 frames into his jump"
                         " netted -0.6%% of a bar a press, 11-15 frames in +10.6). auto = on with --online")
    ap.add_argument("--combo-bonus", type=float, default=0.4,
                    help="12-06 (a big reward for a 40%% combo): life bars added to the reward of the "
                         "decision that takes a combo to --combo-bonus-at (once per combo; 0 = off)")
    ap.add_argument("--combo-bonus-at", type=float, default=0.40,
                    help="combo damage (fraction of a life bar) that earns --combo-bonus")
    ap.add_argument("--interrupt", action="store_true",
                    help="counter-hit out of his start-up when one of ours lands first (12-03 evening)")
    ap.add_argument("--press-guard", action="store_true",
                    help="block instead of an attack pick when his hit would land first (12-03 evening)")
    ap.add_argument("--wake-guard", action=argparse.BooleanOptionalAction, default=True,
                    help="hold block through a knockdown and get-up while his attack is coming (12-05, "
                         "Env.wake_guard). On by default since 12-06: the lockin/lockhard/worstmm commands "
                         "left the flag out by mistake (04:08-09:10, every get-up unguarded in training "
                         "while online had it); --no-wake-guard turns it off")
    ap.add_argument("--stuff-gate", action="store_true",
                    help="while his attack is coming and reaches, no attack of ours that comes out"
                         " after his (12-04, mkx/bots.py PolicyBot.stuff_mask)")
    ap.add_argument("--no-reach", action="store_true",
                    help="let the bot pick moves that cannot reach from where it stands")
    ap.add_argument("--no-fireball-rules", action="store_true",
                    help="drop the 12-04 fireball rules (no FBC under 78 stamina, no raw fireball"
                         " from closer than 150 unless he is in hitstun/blockstun; mkx/bots.py)")
    ap.add_argument("--no-hellfire-rule", action="store_true",
                    help="drop the 12-04 evening Hell Fire rule (plain and EX Hell Fire only while"
                         " he is being hit or knocked down; mkx/bots.py)")
    ap.add_argument("--no-tele-rule", action="store_true",
                    help="drop the 12-09 teleport rule (no ex_teleport, teleport or R_tele while he"
                         " could block a hit; mkx/bots.py)")
    ap.add_argument("--no-dead-pick-mask", action="store_true",
                    help="let the bot pick oki_hf / after_spear when their first step would stop"
                         " them at once (the 12-05 dead-pick mask; mkx/bots.py)")
    ap.add_argument("--oki-gate", action="store_true",
                    help="knockdown timing (12-08, mkx/oki_gate.py): no attack on a downed opponent"
                         " that would be over before his earliest rise (data/moves/oki_tables.json from"
                         " tools/build_oki_tables.py); off until its A/B")
    ap.add_argument("--oki-gate-share", type=float, default=1.0,
                    help="with --oki-gate: the share of knockdowns the gate is on for, a coin per knockdown"
                         " (0.5 = A/B inside every run; tools/analysis/oki_ab.py reads it)")
    ap.add_argument("--rise-time", action="store_true",
                    help="rise-timed picks (12-08; Env._rise_hold): an attack picked while the"
                         " enemy lies presses nothing until his get-up (0x6202) shows and goes then; Hell Fire"
                         " and the moves that hit him on the ground (the oki tables' OTG list) are not held."
                         " Needs data/moves/oki_tables.json; off until its A/B")
    ap.add_argument("--rise-time-share", type=float, default=1.0,
                    help="with --rise-time: the share of knockdowns the rule is on for, a coin per knockdown"
                         " (with --oki-gate the gate gets its share of the rest; tools/analysis/oki_ab.py reads it)")
    ap.add_argument("--predict-time", action="store_true",
                    help="predicted-timing picks (12-08; Env._predict_hold): an"
                         " attack picked while the enemy lies waits for the frame that lands its first hit on his"
                         " get-up start + the macro's target (data/moves/meaty_targets.json from"
                         " tools/build_meaty_targets.py; else +9, his first hittable frame), the get-up predicted"
                         " from how long he lies after that knockdown (the oki tables' lying lengths)")
    ap.add_argument("--predict-time-share", type=float, default=1.0,
                    help="with --predict-time: the share of knockdowns it is on for, a coin per knockdown drawn"
                         " first (then --rise-time-share of the rest, then --oki-gate-share of the rest)")
    ap.add_argument("--zoner-range", choices=("auto", "on", "off"), default="auto",
                    help="12-06 range limits for long strings vs zoners (data/moves/zoner_range.json,"
                         " mkx/zoner_range.py): auto = on for the copies the file's 'slots' lists"
                         " (never online or in a takeover), on, off")
    ap.add_argument("--no-throw-gate", action="store_true",
                    help="leave the bot's throws out of the stuff gate (12-07 PolicyBot.gate_throws:"
                         " with the gate on, no throw of ours while his attack is coming and would"
                         " come out first)")
    ap.add_argument("--no-online-caps", action="store_true",
                    help="leave off the 12-07 online reach caps (mkx/zoner_range.ONLINE_CAPS: d1 only"
                         " from closer than 160, b3 / R_b3 / plain 1,2 than 150, b+1,2,1 than 260),"
                         " which are on online and in a takeover")
    ap.add_argument("--poke-rule", action="store_true",
                    help="12-08 (mkx/poke_rule.py): once his fast pokes (start-up 10 or less) have"
                         " reached the bot 3 times in 30 s, while he is free on the ground within"
                         " their range, no move whose first hit comes later than his fastest poke"
                         " plus the input delay (meta poke_rule)")
    ap.add_argument("--counters", action="store_true",
                    help="12-08 (mkx/counters.py): counters for the loss study's players: no standing"
                         " idle or walking forward inside Tremor's f+1 range; against Shinnok no forward"
                         " dash or run from 150 out, and only blocking while his Air Teleport is on"
                         " (meta counters)")
    ap.add_argument("--hide-frames", default="0",
                    help="12-08 (mkx/hide.py): the opponent's own starts (attacks, throws, jumps,"
                         " dashes) show this many frames late, as rollback shows them online;"
                         " 'auto' = drawn per run from the online runs' spread (0 in about half)."
                         " Training copies only, never online (meta hide_frames)")
    ap.add_argument("--adapt", choices=("auto", "on", "off"), default="auto",
                    help="12-07 in-fight adaptation (mkx/adapt.py): leave out for a while a move that"
                         " got the bot hit first in 2 of its last 3 uses this fight; auto = on online"
                         " and in a takeover, off in training")
    ap.add_argument("--no-hf-ground-rule", action="store_true",
                    help="let the bot pick plain Hell Fire / oki_hf with the enemy lying, held or in"
                         " the air, and Hell Fire at a projectile thrown from the air (the 12-05"
                         " Hell Fire ground rule; mkx/bots.py)")
    ap.add_argument("--fbc-push", choices=("on", "off"), default="off",
                    help="12-09 A/B: a pick of 2,1 is played as 2,1~fbc (on block the fireball run"
                         " cancel and an attack) whenever the run's stamina allows it")
    ap.add_argument("--fbc-block", type=float, default=0.0,
                    help="12-15: the share (0-1, in 20ths) of the Hellfire 1,2,3 routes that cancel a blocked"
                         " 1,2,3 into the fireball run cancel and an attack, as the people do (86%% of their"
                         " blocked 1,2,3s); needs the run's stamina. 0 = off (the routes stop on block)")
    ap.add_argument("--fbc-combo", type=float, default=0.0,
                    help="12-15: the share (0-1, in 20ths) of the Hellfire b3 conversion's plays that cancel"
                         " b+3's hit into the fireball run cancel and 2,1,4 ~ teleport (people: 38%% of their"
                         " b+3 hits; lab 21.5%% true vs 20.3%%), when the aura is not free; 0 = off")
    ap.add_argument("--fbc-b3", type=float, default=0.0,
                    help="12-16: with --low-convert, a low string's b+3 that he blocks goes into the fireball run "
                         "cancel (FBC) for this share of those plays, with the run's stamina (mkx/actions.py FBC_B3; "
                         "people 37%%); 0 = off")
    ap.add_argument("--fbc-b3-form", choices=("full", "short"), default="full",
                    help="12-16: the FBC after a blocked b+3: the whole fbc token, or after a d-held confirm only "
                         "b+1 then its tail (4 frames sooner)")
    ap.add_argument("--fbc-b3-hold", type=int, default=16,
                    help="12-16 18:4x: frames 1 is held after the b+3 FBC's fireball press before the run (16 = as "
                         "tested first: the run came 5 frames after his blockstun ended, hit after 11 of 12)")
    ap.add_argument("--fbc-b3-gate", type=int, default=0,
                    help="12-16 18:4x: the b+3 FBC only when his reaction began within N frames of the b+3's start "
                         "(the fireball cancel came out on every contact at its 10th frame, none at the 11th-12th); "
                         "0 = off")
    ap.add_argument("--fbc-b3-after", choices=("mix", "guard", "fullguard"), default="mix",
                    help="12-16 20:1x: after the b+3 FBC's run, the run-in's mix at once (as tested: hit after 12 of "
                         "14, the CPU presses on its first free frame) or guard first (stop the run and block until "
                         "he has stopped attacking), then the mix; 12-16 22:1x fullguard: the guard holds all 24 "
                         "frames unless he attacks into it (his delayed press hit the mix after guard's 3 calm "
                         "frames 7 times in 18)")
    ap.add_argument("--raw4", choices=["on", "off"], default="on",
                    help="12-18 (the 4 as a hit confirm for a combo): a route opening with the "
                         "blind 2,1,4 confirms off the 2,1 only; on a raw 4 (the 2,1 blocked or whiffed, the 4 hits) "
                         "it waits for the 4's hit, then the spear and its tail (lab: +26%% at delay 3; the "
                         "teleport cannot come out once the 4 has hit). mkx/actions.py RAW4")
    ap.add_argument("--aura-tail-gap", type=float, default=230.0,
                    help="12-18 (the bot attacked empty air after a flame aura): after a route's"
                         " aura cancel the rest goes on only while he is within this once the bot can act (online the"
                         " tails that whiffed were thrown from 243-286, those that touched from under 182 in 99%%); 0 = off")
    ap.add_argument("--xray-min", type=float, default=50.0,
                    help="12-18 (X-ray only for 50%% or more): a route keeps an"
                         " X-ray only where its lab total is at least this %% (only f+4 ~ aura ~ teleport ~ X-ray,"
                         " 50.31, does); the plain X-ray pick never. 0 = the X-rays as before")
    ap.add_argument("--confirm-214", choices=("on", "off"), default="off",
                    help="12-18 (the 4 of 2,1,4 as a hit-confirm combo route): routes opening"
                         " with a blind 2,1,4 play 2,1 and the 4 (and the rest) only after a hit, ending at 2,1 (+2)"
                         " on block (mkx/actions.py confirm_214_spec). Off until the lab (docs/HISTORY.md 12-18)")
    ap.add_argument("--c214-after", type=int, default=24,
                    help="12-18 --confirm-214: frames after the confirmed 4 before its own confirm (lab-picked)")
    ap.add_argument("--fbc-after-online", choices=("mix", "asis"), default="mix",
                    help="12-18 (after an FBC the bot often just sat and blocked"
                         "): online (--online / --takeover) the b+3 FBC's finisher comes at once"
                         " (--fbc-b3-after mix), whatever --fbc-b3-after says; asis = as given. Online 12-03..12-17, 142"
                         " FBCs: the bot attacking within 14 frames of the run's end 119 times, +3.74%% of a bar each"
                         " over 2 s, hitting first 85%%; the guard first (fullguard, 12-17) 8 times, -1.52, hit first by"
                         " him 75%% (Jason's grabs and overheads into the crouch block). The guard was tuned on the"
                         " level-19 CPU, which presses on its first free frame; people mostly do not (72%% no press in"
                         " the 60 frames after the attack-at-once FBCs)")
    ap.add_argument("--fbc-read", choices=("on", "off"), default="off",
                    help="12-17 (FBCs into throws work online, so throw more at people who block "
                         "after an FBC): when he holds block as the bot sees him once an FBC's run-in has closed, the "
                         "finisher is the throw 3 times in 4 (2,1 the 4th), else the usual mix (mkx/actions.py FBC_READ; "
                         "on-record online the FBC throw on a blocker landed 8 of 8, 2,1 and d+1 were blocked 15 of 15)")
    ap.add_argument("--low-convert", choices=("on", "off"), default="off",
                    help="12-15 (a combo starter from a low): b+3,2,f+2 and b+3,2 confirm their b+3"
                         " into the b3 conversion's route (with --fbc-combo, its FBC) and play the rest of the"
                         " string when it does not hit")
    ap.add_argument("--string-watch", choices=("on", "off"), default="off",
                    help="12-09: after a blocked first hit a string's confirm"
                         " keeps watching while the string is out, and a later hit that lands confirms the"
                         " route (Env.string_watch). Off until the copies say on")
    ap.add_argument("--post-stun-guard", choices=("on", "off"), default="off",
                    help="12-09: the first pick after a standing hit reaction, close to an opponent"
                         " already free, may only be a block move (online frame traps: attack picks"
                         " there were hit first 61%%, net -3.0%% of a bar). Off until an A/B says on")
    ap.add_argument("--jumpin-rule", choices=("on", "off"), default="off",
                    help="12-09: while he comes in through the air (his forward-jump arc or an air attack,"
                         " within 330) the pick may only be a block move, wait, crouch, walk back, d2,"
                         " flame aura or a teleport, and the guard stands (PolicyBot.JUMPIN_RULE,"
                         " Env.jumpin_stand). Off until the lab and copies say on")
    ap.add_argument("--closeout", choices=("on", "off"), default="off",
                    help="12-10 meter close-out (only when it wins a round for the bot):"
                         " a route's takedown ender goes EX when the EX one kills and the plain one would not"
                         " (actions.CLOSEOUT, CLOSEOUT_CTX: a window per lead-in, measured in the 12-10 lab). Off until lab, copies, online")
    ap.add_argument("--plain-kills", choices=("on", "off", "auto"), default="auto",
                    help="12-11: no EX aura (route groups, the network's EX routes) when the plain aura's"
                         " combo kills: his life above the measured plain damage from the aura on (actions.PLAIN_KILLS,"
                         " AURA_PLAIN_REST). Works with --ex-aura on. auto = on with --online")
    ap.add_argument("--ex-aura", choices=("on", "off"), default="off",
                    help="12-10 (one bar of meter for an EX flame aura): a route's flame aura goes EX with a bar"
                         " held (three bars keep it plain where an X-ray follows; actions.EX_AURA). Off until lab,"
                         " copies, online")
    ap.add_argument("--ex-reserve", type=int, default=2,
                    help="12-10 (keep 2 bars, but go all out on offense when the bot needs damage to close it"
                         " out): bars --ex-aura keeps for a combo breaker; it spends only a bar"
                         " above them, or any bar once the bot is closing (--all-out-life). 0 = no reserve")
    ap.add_argument("--all-out-round", choices=("match", "decider", "off"), default="match",
                    help="12-10 (save breakers, but close out the rounds that win the"
                         " match): also closing (@all) in a round whose win wins the match, by the bot's own"
                         " round count (mkx/match_end.py): match = the bot has won a round (1-0, 1-1),"
                         " decider = 1-1 only, off = his life only")
    ap.add_argument("--all-out-life", type=float, default=40.0,
                    help="12-10: the bot is closing (route condition @all: meter without the breaker reserve) when his"
                         " life is at most this, in %% of a bar (Env.ALL_OUT_LIFE)")
    ap.add_argument("--late-guard", choices=("on", "off", "auto"), default="off",
                    help="12-11: the press guard again at a pick's first attack press, after its holds"
                         " (Env.late_guard): online a pick pressed into his attack that began in the"
                         " release gap was hit clean 86%% of the time. auto = on with --online. 12-11 05:3x: also on"
                         " every frame the press is held back (release gap, motion hold: up to 15 frames with the"
                         " direction alone after a crouch-block, no block; lab trace: his jab hit 9 frames into"
                         " one), and block is held through the motion hold")
    ap.add_argument("--throw-hold", choices=("on", "off"), default="off",
                    help="12-11: the press guard holds a press into his visible throw start-up when his grab"
                         " lands first (Env.THROW_HOLD): online, picks pressed into one escaped 10 of 104 grabs,"
                         " the free bot pressing nothing 15 of 33")
    ap.add_argument("--low-air-crouch", choices=("on", "off"), default="off",
                    help="12-11: an attack the game labels low keeps the crouch however high he is"
                         " (Env.LOW_AIR_CROUCH): Nomad's slide leaps to z 43 and the stand rules took it for"
                         " an air attack (online: crouching blocks held 8 of 8, standing blocks were hit 9 of 9)")
    ap.add_argument("--late-overhead", choices=("on", "off"), default="off",
                    help="12-16 (Ninjutsu Scorpion's sword spam): the guard stands from the first frame of every"
                         " move the recordings saw labelled overhead and never low (Env.LATE_OVERHEAD,"
                         " data/moves/late_overheads.json): online his f+2 read mid for 17-19 frames and overhead only"
                         " 2-4 before it hit, too late to stand. Off by default")
    ap.add_argument("--armor-guard", choices=("on", "off"), default="off",
                    help="12-16: his armored EX specials (data/moves/armored_ex.json) go through the bot's hit: the"
                         " press guard blocks them instead of pressing first (Env.ARMOR_GUARD). Online his EX specials"
                         " met by the bot's press hit 41%% (179), with no press 11%%. Off by default")
    ap.add_argument("--effect-guard", choices=("on", "off"), default="off",
                    help="12-16: hits that come from an object his move leaves behind (Stunt Double Johnny Cage's"
                         " EX Rising Elbow shadow at 50-54 frames, Tremor's Rock Showers at 65-74) carry no height"
                         " label when they land: stand through each move's window in data/moves/effect_overheads.json"
                         " (Env.EFFECT_GUARD). Crouch guard hit 27 of 27 by the shadow, stand guard blocked 3 of 3."
                         " Off by default")
    ap.add_argument("--rush-guard", choices=("on", "off"), default="off",
                    help="12-16: moves the bot's attacks lose to while they come (data/moves/rush_guard.json: Scorpion's"
                         " teleports, Cassie's EX Fly Kick, Jacqui's Machine Gun, ...): from the frame his move shows to"
                         " its 'until' frame the press guard blocks the attack pick out (Env.RUSH_GUARD). Copies +"
                         " online: pressed into Scorpion's Teleport 1,084 times, hit 93%%; held, blocked 81%%.")
    ap.add_argument("--air-low", choices=("on", "off"), default="off",
                    help="12-16: lows thrown from the air with no height label and no move-table height"
                         " (data/moves/air_lows.json: Jacqui's Air Ground Smash and its EX): the guard crouches from the"
                         " move's first frame instead of standing until she lands (Env.AIR_LOW; works through"
                         " --low-air-crouch on). Tormentor: the late crouch was hit 3 of 32. Off by default")
    ap.add_argument("--wait-guard", choices=("on", "off"), default="off",
                    help="12-16: the wait after a pick keeps the guard up while the bot was blocking and he is still"
                         " busy (Env.WAIT_GUARD); it let go of block for net_delay + 1 frames after a guard's stance"
                         " change (Jacqui's Air Ground Smash got through 12 of 43 times in that gap). Off by default")
    ap.add_argument("--stomp-stuff", choices=("on", "off"), default="off",
                    help="12-16: Bo' Rai Cho's Sumo Stomp: the unblockable escape stuffs it (takedown under 300 away,"
                         " spear to 450) or jumps it (further) instead of the teleport, which it hit 93%% of the time"
                         " (Env.STOMP_STUFF). Off by default")
    ap.add_argument("--far-tele-stop", choices=("on", "off", "auto"), default="auto",
                    help="12-18: once he has blocked 2 of the bot's teleports begun 250+ away in a match, no more"
                         " teleports from range that match: the projectile dodge, the interrupt's teleports and the net's"
                         " far teleport picks (Env.FAR_TELE_STOP; his 12-17 Liu Kang match: 3 blocked, punished for 83%%"
                         " of a bar). Online since 12-04 a blocked far teleport nets -0.173 a teleport with his punish"
                         " combo counted; the stop would have cut 103 worth -4.78 bars. auto (default): on with --online"
                         " or --takeover, off on the copies")
    ap.add_argument("--wake-armor", choices=("on", "off"), default="on",
                    help="12-18: against Jason (Env.WAKE_ARMOR_CHARS), his attack timed on the bot's get-up (his 12-17"
                         " loop: b+1 or 1 blocked, then the Bear Hug 0-2 free frames later): the EX takedown, armored"
                         " from its first frame, pressed in the get-up so it comes out there, through his hit. ON by"
                         " default so the running launcher gets it")
    ap.add_argument("--wake-armor-bar", choices=("reserve", "any"), default="any",
                    help="12-18: --wake-armor's bar: reserve = as every EX (the bars above the 2-bar reserve, all of"
                         " them while closing), any = any bar (default since 12-17: a bar out of the reserve may"
                         " be spent against Jason's get-up loop)")
    ap.add_argument("--neutral-start", choices=("auto", "on", "ab", "off"), default="auto",
                    help="12-18 (the bot sat and waited for something to react to instead of playing"
                         "): after --neutral-start-after quiet frames (both free on the ground, nothing"
                         " flying), him not attacking: at 150-300 apart only the openers that paid from there online"
                         " (b+4, b+3 and its strings, 2 and its strings, f+2; first hit in reach, else walk in), at"
                         " 300-500 walk in (PolicyBot.NEUTRAL_START, Scorpion only). ab = a coin per quiet spell, half"
                         " on, logged (stats 'ns'); auto = ab online, off on the copies")
    ap.add_argument("--neutral-start-after", type=int, default=12,
                    help="quiet frames before the rule acts (30 until 12-18)")
    ap.add_argument("--grab-jump", choices=("on", "off"), default="on",
                    help="12-18: Jason's Bear Hug (plain and EX, a command grab): the bot holds up while it is coming, in"
                         " blockstun, get-up and guard too, instead of the block it grabs (Env.GRAB_JUMP; 3,694 of his"
                         " grabs: in the air 3 frames before the connect 1 of 15 landed, on the ground 365 of 377)."
                         " on by default since 12-17")
    ap.add_argument("--string-guard", choices=("on", "off"), default="off",
                    help="12-16 (overheads): while the bot blocks his move, its stance for the move's next hit"
                         " comes from what followed that move in the recordings (Env.STRING_GUARD,"
                         " data/moves/string_guard.json, tools/build_string_guard.py): inside strings the next hit's"
                         " label shows 2-4 frames before it lands (Ninjutsu b+3,2,f+2), too late to stand. Off by default")
    ap.add_argument("--guard-test", choices=("on", "off"), default="off",
                    help="12-16 torture test: the bot only guards (every pick is guard; no punish, whiff punish,"
                         " anti-air, interrupt or dodge), so every hit it takes is a hole in the guard. Copies only")
    ap.add_argument("--lie-hold", choices=("on", "off", "auto"), default="auto",
                    help="12-10: no 1,2,3 / 1,2,3~tele / R_123 while the enemy lies flat (0x460D):"
                         " started there the string swings over him and he gets up into its recovery"
                         " (PolicyBot.LIE_HOLD). auto = on with --online")
    ap.add_argument("--parry-hold", choices=("on", "off", "auto"), default="auto",
                    help="12-11 (Sub-Zero Unbreakable's Ice Parry): no attack picks while his parry stance can"
                         " still catch (Ice Parry, Kano's High / Low Parry; PolicyBot.PARRY_HOLD); the stance's end is"
                         " punished (Env.FREE_FROM). auto = on with --online")
    ap.add_argument("--ex-kill-swap", choices=("on", "off", "auto"), default="auto",
                    help="12-11: the network's EX special becomes its plain twin when the plain hit kills (his life at"
                         " most 0.9 x the plain hit: Hell Fire 6, Teleport 5, Fire Ball 7, Spear 3, Burner 6;"
                         " no EX when the normal one kills; PolicyBot.EX_KILL_SWAP). auto = on with --online")
    ap.add_argument("--neutral-b1", choices=("on", "off", "auto"), default="auto",
                    help="12-11: no b+1 starter (b+1,2, b+1,2~aura, R_aura_b12, R_aura_b12_tight) while he stands,"
                         " crouches or walks free within 250 (PolicyBot.NEUTRAL_B1; online 12-06..12-11: -2.1 a pick there, the"
                         " other attacks +1.0). auto = on with --online")
    ap.add_argument("--close-spear", choices=("on", "off", "auto"), default="auto",
                    help="12-11 (spears into a blocker right in front of it): no spear / EX spear / R_spear"
                         " while he is within 250, whatever he is doing (PolicyBot.CLOSE_SPEAR). 12-11 17 of them,"
                         " none landed, -14%% a spear over 5 s; online 12-07..12-11 about even (-0.2, 136), from 250+"
                         " +2.8. auto = on with --online (as --lie-hold)")
    ap.add_argument("--clone-rule", choices=("on", "off"), default="off",
                    help="12-10 (a teleport only with Sub-Zero's ice clone in front of him): no"
                         " teleport (picks, a route's teleport, the dodge, reflexes) while his clone would be behind him,"
                         " or under 20 in front, when it lands (Env.CLONE_RULE, clone_trap; the clone read from memory),"
                         " and no interrupt teleport-dodge while it stands (12-10 pm: his b+2 lunges past it)."
                         " Off until lab, copies, online")
    ap.add_argument("--crouch-highs", choices=("on", "off"), default="off",
                    help="12-10: none of the network's picks whose first hit is a"
                         " high while he crouches as the bot sees him (PolicyBot.CROUCH_HIGHS; on the recorded runs"
                         " they netted +2.55%% against +3.7-6.3%% for the other levels). Off until copies, online")
    ap.add_argument("--jump-gate", choices=("on", "off"), default="off",
                    help="12-09: no jump moves while his attack starts or is active (online: he hit first 50%%,"
                         " -4.65%% of a bar a pick against -1.17 for the other picks), and no neutral jump"
                         " while he is free on the ground past its punch's reach, 110 (PolicyBot.JUMP_GATE)."
                         " Off until the copies say on")
    ap.add_argument("--far-jumpin", choices=("on", "off"), default="off",
                    help="12-12: no forward jump picked from 180 or more away from him (PolicyBot.FAR_JUMPIN),"
                         " unless his projectile is out: online 12-05..12-12 the bot's jump-ins from 165 on at"
                         " take-off lost 2.13%% of a bar each (166), from under 165 they won 3.00 (206)."
                         " Off until the copies say on")
    ap.add_argument("--approach", choices=("on", "off"), default="off",
                    help="12-17, a sparring partner's rule (b1): from --approach-gap or more away, free on the ground"
                         " and his attack not coming, only forward movement and the long-range moves of"
                         " data/moves/approach.json (PolicyBot.APPROACH). The Bo' Rai Cho people online spent 3%%"
                         " of their fights at full screen, b1 31%%")
    ap.add_argument("--approach-gap", type=float, default=300.0)
    ap.add_argument("--exact-lab-hits", choices=("on", "off"), default="off",
                    help="12-15: the exact punish also keeps block up until the last hit of the multi-hit moves"
                         " measured in the labs (data/moves/block_lab.json: Bo' Rai Cho's f+1 and Tumble Kicks),"
                         " where the recordings have no last hit (attack_props.LAB_HITS). Since 12-12 the copies'"
                         " exact punishes against his f+1 lost 99%% of 620. Off until the copies say on")
    ap.add_argument("--exact-late-hits", choices=("on", "off"), default="off",
                    help="12-16: the exact punish keeps block up until a move's last hit by the rules rebuilt with the"
                         " later hits that landed counted (data/moves/block_last.json, tools/build_block_measured.py"
                         " --landed; attack_props.LATE_HITS): the old table learned from blocked hits only, so moves"
                         " the punish lets go into (Mileena's EX Ball Roll, her EX Sai shots) had no last hit")
    ap.add_argument("--tele-close", choices=("on", "off"), default="off",
                    help="12-13: no ex_teleport / teleport / R_tele picked while his attack is in its start-up or"
                         " active frames under 200 away (PolicyBot.TELE_CLOSE): online 12-06..12-13 the EX teleport"
                         " picked there was hit before it came out 26 times in 29. Off until the copies say on")
    ap.add_argument("--gun-guard", choices=("on", "off"), default="off",
                    help="12-17: no teleport, back walk, back dash, run or Hell Fire picked (and no dodge teleport)"
                         " while his machine gun (Jacqui Full Auto) is out from 150 away (PolicyBot.GUN_GUARD,"
                         " Env.gun_out): against chained guns a Hell Fire as her gun ends is shot by the next one"
                         " (all 4 bullets as hits). Off until the copies say on")
    ap.add_argument("--gun-tele", choices=("on", "off"), default="off",
                    help="12-17: the dodge's teleport route on the first frame the bot is free with his machine gun"
                         " (Jacqui Full Auto) 55+ frames in, 150+ away, once a gun (Env.GUN_TELE): it vanishes"
                         " before her next gun's first bullet and hits her in its start-up (zoner copies: 4 of 4"
                         " such teleports landed, +0.197 a pick; the guard there -0.040). Off until the copies say on")
    ap.add_argument("--gun-runin", choices=("on", "off"), default="off",
                    help="12-17: run in once his machine gun (Jacqui Full Auto) is 55+ frames in (its 4 bullets are"
                         " out; 300+ away the bot is free again at her frame ~73 and her next gun's first bullet"
                         " lands at ~100), the bot free on the ground 300+ away (PolicyBot.GUN_RUNIN): blocking her"
                         " guns from full screen cost the bot 1.5 bars a minute in chip. Off until the copies say on")
    ap.add_argument("--tele-table", choices=("on", "off"), default="off",
                    help="12-17: no ex_teleport / teleport / R_tele picked 250+ away while he is in a move the far"
                         " teleport measured worse than guarding (data/moves/tele_table.json, 22 moves: Ermac's"
                         " hover, Kung Jin's arrows, Tanya's teleport, Sub-Zero's EX clone, Jacqui's gun, ...;"
                         " PolicyBot.TELE_TABLE). Off until the copies say on")
    ap.add_argument("--corner-flip", type=float, default=0.0,
                    help="12-16 (after its sweep the bot stayed in its own corner): with its back 160 or less"
                         " from its wall and him lying 60-190 in front, pick jump_f (it crosses him: 88-97%% of the"
                         " copies' jumps there) on this share of knockdowns (one coin per knockdown;"
                         " PolicyBot.CORNER_FLIP). 0 = off")
    ap.add_argument("--try-run", type=float, default=0.0,
                    help="12-15: the superexploiter partner only (PolicyBot.TRY_RUN): while the bot is still in a"
                         " spear more than 170 away and this bot is free, pick `run` (Bo' Rai Cho's run-in) with"
                         " this probability, so its learner sees what running in on a blocked spear pays (its net"
                         " never tried it: the people's runs were labelled block). 0 = off")
    ap.add_argument("--td-block", choices=("on", "off"), default="off",
                    help="12-14: no takedown picked while he holds block or is in blockstun (PolicyBot.TD_BLOCK):"
                         " online 12-06..12-14 those 113 picks traded -0.035 bars each over 180 frames against"
                         " +0.019 for the other picks there (12-15: 128 picks, -6.7%% of a bar each). Off by default;"
                         " the copies cannot judge it (the CPU at 19 does not punish it on block); on in the 12-15b"
                         " online launcher")
    ap.add_argument("--jumpb-wall", choices=("on", "off"), default="off",
                    help="12-15: no back jump (jump_b) picked with its own back 450 or less from its wall"
                         " (PolicyBot.JUMPB_WALL): online 12-06..12-15, with him neither blocking nor in a hit"
                         " reaction, those 69 picks traded -4.0%% of a bar each over 300 frames against +0.7 for the"
                         " other picks there and left it cornered. Off by default; on in the 12-15b online launcher")
    ap.add_argument("--speedster", choices=("on", "off"), default="off",
                    help="12-14: while Reptile (Nimble)'s Speedster slows the bot (from about 50 frames into his cast, EX"
                         " 30, until he is hit or 287 frames, EX 262): only guards, d2, the EX teleport and the X-ray"
                         " picked, no flame-aura anti-air, start-ups 1.5x in the punish, interrupt and anti-air timing"
                         " (Env.speedster, PolicyBot.SPEEDSTER). The window costs about 0.18 bars a round online"
                         " against him. Off until the copies say on")
    ap.add_argument("--neutral-low", choices=("on", "off"), default="off",
                    help="12-14: no high-first move (1, 2, 3, 4 strings, R_123, the 2,1 routes) picked while he is"
                         " free 100-200 away (PolicyBot.NEUTRAL_LOW): online those netted -0.047 bars a pick against"
                         " -0.012 for the crouching starters (his highs pass over a crouching attack). A second, fuller"
                         " replay (every decision there, combos counted whole) found no gain (-0.026 a pick over 240"
                         " frames): copies only, not for online on that evidence")
    ap.add_argument("--return-hold", choices=("on", "off"), default="off",
                    help="12-13: the bot got hit by Kitana's EX glaive on its way back. While a throw of his"
                         " that comes back is out (projectiles.RETURNS; from any gap, 70 frames from the throw or to"
                         " its return) only guard / block / block_low / wait / crouch, kept blocking"
                         " (PolicyBot.RETURN_HOLD, Env.return_hold). 12-14: also a hazard that lingers"
                         " (projectiles.LINGERS: Bo' Rai Cho's EX gas cloud, to its first contact or 263 frames from"
                         " his start unless his cast was cut before 20; Liu Kang's dark ball MB, 45 frames)."
                         " Off until the copies say on")
    ap.add_argument("--d2-ban", choices=("on", "off", "online"), default="online",
                    help="12-12: no d2 pick,"
                         " no d+2 anti-air (the aura or a block), the get-up call under his jump blocks;"
                         " routes ending in d+2 stay (PolicyBot.D2_BAN, Env.d2_ban). online (default) = on"
                         " with --online only")
    ap.add_argument("--d2-antiair", choices=("on", "off"), default="on",
                    help="12-13 (d2 as an anti-air only): with the d2 ban on, d2 stays allowed against"
                         " him in the air (the d+2 anti-air, AirRead, the get-up call, the d2 pick while he is off"
                         " the ground); off = the full 12-12 ban")
    ap.add_argument("--d2-air-fwd", choices=("on", "off"), default="on",
                    help="12-18 (the jump-ups): with --d2-antiair, the d2 pick stays allowed in the air only while he is"
                         " in a forward jump at the bot; against his straight and back jumps it went out under him"
                         " (online 12-13..12-17: hit 3 of 17, -3.1 / -5.2%% of life each; forward jumps +7.4).")
    ap.add_argument("--proj-guard-until", choices=("on", "off"), default="off",
                    help="12-09: the projectile guard lasts at least the measured latest arrival of the"
                         " throws in data/moves/proj_arrival.json 'guard_until' (Predator's discs: 80"
                         " frames + 6; flight() ended it at 41-64 under 450). Off until an A/B says on")
    ap.add_argument("--no-anti-zoning", action="store_true",
                    help="drop the 12-04 night anti-zoning rules: keep blocking until a projectile"
                         " thrown from range reaches the bot (mkx/env.py), Hell Fire allowed"
                         " against a throw from 200+ away (mkx/bots.py)")
    ap.add_argument("--takeover", action="store_true",
                    help="tools/takeover.py session (needs --slot): the person can take the controller"
                         " at any time; decisions they played are recorded as 'human_control'")
    ap.add_argument("--online", action="store_true",
                    help="never press Start (online it opens a menu instead of pausing); also refuses to"
                         " play without a loaded network (12-07: with none it used to play random moves)")
    ap.add_argument("--no-side-probe", action="store_true",
                    help="with --takeover: when the side is only a guess, do not tap a face button during the"
                         " round intro to let the input records confirm it (12-09, mkx/side.py probe_side)")
    ap.add_argument("--mixup-margin", type=float, default=0.0,
                    help="12-07 near-tie mixup: in a free moment (the bot free on the ground, the opponent"
                         " not in hitstun) pick at random among the allowed moves whose Q is within this"
                         " of the best one's (mkx/bots.py PolicyBot._mixup); 0 = always the best move."
                         " Recorded in meta.json as mixup_margin")
    ap.add_argument("--fused-net", choices=("on", "off"), default="off",
                    help="12-17 (docs/BOLT_ONS.md part 5): brain v2's nets run together (mkx/policy.py "
                         "FusedRecurrentQPolicy: half the numpy calls, the same values to float32 rounding)")
    ap.add_argument("--soft-tau", type=float, default=None,
                    help="12-12 brain v2: the temperature of the probability picks (PolicyBot._soft: one draw among"
                         " the allowed moves with probabilities softmax(Q / tau)); default: the net's own (a v2"
                         " weights file carries the tau it was trained for; h6m's files have none: best move)."
                         " 0 = always the best move. Recorded in meta.json as soft_tau")
    ap.add_argument("--ab", default="", help="the online A/B test this run belongs to (mkx/ab.py; set by"
                    " tools/takeover.py --ab), recorded in meta.json")
    ap.add_argument("--arm", default="", help="the A/B arm that plays this run, recorded in meta.json")
    ap.add_argument("--ab-block", default="", help="the takeover's block (seed:number) this run's arm came"
                    " from, recorded in meta.json for the randomization test (mkx/ab.py)")
    ap.add_argument("--ab-cross", default="", help="12-09: the A/B's crossed factor and its state in this"
                    " run (name:on or name:off, set by tools/takeover.py --ab), recorded in meta.json")
    ap.add_argument("--ab-cross-block", default="", help="the crossed factor's block (seed:number) for this"
                    " arm, recorded in meta.json")
    ap.add_argument("--one-match", action="store_true",
                    help="12-09: stop at the end of the match (mkx/match_end.py: one side has two rounds, or"
                         " the fight reloads for a rematch) with exit code MATCH_DONE, so tools/takeover.py"
                         " --ab gives the next match to the next arm (a rematch set had gone to one net"
                         " and counted as one fight)")
    ap.add_argument("--overlay", type=int, default=0, metavar="PORT",
                    help="show the bot's thinking on http://127.0.0.1:PORT/ (mkx/overlay.py; an OBS"
                         " Browser source or any browser): what it sees, the network's top moves, the"
                         " rules that took moves away, the pick, the reflexes and the pad. Read-only;"
                         " a busy port only skips it")
    ap.add_argument("--fight-stats", action="store_true",
                    help="also write the stats row of a phase under 10 s and of the phase a stop"
                         " cuts off: online a run lasts until the fight unloads, so it ends"
                         " inside a phase (on with --online)")
    ap.add_argument("--meter-match", type=float, default=0.0, metavar="SECONDS",
                    help="training copies only (writes the game's memory): every SECONDS of game"
                         " time set both fighters' meter to a level drawn from online play"
                         " (data/online_meter.json, mkx/meter_match.py), so the CPU holds breaker"
                         " meter as often as people do and the bot its X-ray meter; 0 = off (12-06)")
    ap.add_argument("--meter-match-opp", type=float, default=0.0, metavar="SECONDS",
                    help="the enemy's own period for --meter-match (0 = the same; 12-06: 3, as the"
                         " CPU spends its meter at once and people hold it). Not with --partner on (12-15):"
                         " a partner's meter is never written")
    # online fixes (12-04, see mkx/env.py Env.__init__ and next_frame)
    ap.add_argument("--online-fix", action="store_true",
                    help=f"online play: --tick-clock --net-delay {ONLINE_DELAY} --stuff-gate"
                         " --reach-slack 0 (each can still be set on its own)")
    ap.add_argument("--tick-clock", action="store_true",
                    help="step on the game tick, once per frame the fight advances (rollback"
                         " rewinds the fight frame online)")
    ap.add_argument("--net-delay", type=int, default=None,
                    help="frames of online input delay, added to the reflexes' timing")
    ap.add_argument("--link-lead", type=int, default=None,
                    help="a route's links (r) let go this many frames before the bot can act"
                         " (default: --net-delay minus 1; early by one frame drops the link)")
    ap.add_argument("--reach-slack", type=float, default=None,
                    help="a move may start this far past its reach (default 40)")
    ap.add_argument("--release-gap", type=int, default=None,
                    help="12-12: frames without block before an attack or throw press (default 1 on a lockstep"
                         " copy, 2 online). The copies use 2, online's, so the bot trains with the timing it"
                         " plays with: with 1 its attacks out of block came a frame sooner than online")
    ap.add_argument("--sim-delay", type=int, default=0,
                    help="offline test: every input reaches the game this many frames late,"
                         " like online")
    ap.add_argument("--no-lockstep", action="store_true",
                    help="a game copy (--slot) does not wait for the bot's input each frame"
                         " (without the wait, at 8x a quarter of inputs land a frame late)")
    args = ap.parse_args(argv)
    if args.online_fix:
        args.tick_clock = args.stuff_gate = True
        if args.net_delay is None:
            args.net_delay = ONLINE_DELAY
        if args.reach_slack is None:
            args.reach_slack = 0.0
    args.net_delay = args.net_delay or 0
    args.fight_stats = args.fight_stats or args.online
    return args


def hide_frames_for(args, run_name: str) -> int:
    """--hide-frames (12-08): a number, or 'auto' = drawn for this run from the online
    runs' spread (mkx/hide.py ONLINE_SPREAD, seeded by the run's name). Never online or
    in a takeover: there rollback does it for real."""
    v = str(args.hide_frames or "0").strip().lower()
    if args.online or args.takeover:
        if v not in ("0", ""):
            print("--hide-frames ignored: online, rollback hides his starts for real")
        return 0
    if v == "person":
        # as late as that fighter's people were online (data/persons/*.npz "lag", tools/online_lag.py), drawn for this
        # run by minutes played; without a stand-in, or from a file without the lags, as 'auto'
        import random
        import numpy as np
        if getattr(args, "p2_person", ""):
            with np.load(args.p2_person) as z:
                if "lag" in z.files and len(z["lag"]):
                    return int(random.Random(run_name).choices(z["lag"].tolist(), weights=(z["lag_n"] + 1).tolist())[0])
        v = "auto"
    if v == "auto":
        from mkx.hide import draw
        return draw(run_name)
    k = int(v)
    if not 0 <= k <= 10:
        raise SystemExit(f"--hide-frames {k}: 0 to 10, or auto")
    return k


def hide_regime(args) -> str:
    """What --hide-frames asked for, saved as meta "hide_regime" (12-08): 'auto', a number,
    or 'off' (0, online, a takeover). The h6a learner takes new data only from 'auto' runs,
    the k = 0 draws included (learner.py --hidden-only-since)."""
    v = str(args.hide_frames or "0").strip().lower()
    if args.online or args.takeover or v in ("0", ""):
        return "off"
    return v


def adapt_wanted(args) -> bool:
    """--adapt (12-07, mkx/adapt.py): auto = on online and in a takeover, off in training."""
    return args.adapt == "on" or (args.adapt == "auto" and bool(args.online or args.takeover))


def adapt_scored(character: str, variation: str | None, macros, first_hits=None) -> set[str]:
    """The picks the in-fight adaptation scores: the attacks (attack_first_hits) and throws."""
    scored = set(first_hits or attack_first_hits(character, variation, macros))
    return scored | {m.name for m in macros if "throw" in m.name}


def _counter_cols(env: Env, c0: dict) -> dict:
    """12-08 --counters: per counter, decisions it acted on and first choices it turned away,
    and his Air Teleports seen, since the phase began."""
    c = getattr(env, "counters", None)
    if c is None:
        return {}
    out = {"air_teleports_seen": c.teleports - c0.get("tele", 0)}
    for k in ("c1", "c2", "c3"):
        out[f"counter_{k}_on"] = c.applied.get(k, 0) - c0.get("ctr", {}).get(k, 0)
        out[f"counter_{k}_picks"] = c.masked.get(k, 0) - c0.get("ctrm", {}).get(k, 0)
    return out


def phase_counters(env: Env, bot: PolicyBot) -> dict:
    """The running counts a stats row reports as differences (taken at the
    start of each phase)."""
    return {"missed": env.missed, "early": env.early_links, "rewinds": env.rewinds,
            "breakers": env.breakers, "ints": env.interrupts, "guards": env.press_guards, "late": getattr(env, "late_guards", 0),
            "late_bf": getattr(env, "late_block_frames", 0), "late_sk": getattr(env, "late_skips", 0),
            "thold": getattr(env, "throw_holds", 0), "armg": getattr(env, "armor_guards", 0),
            "effm": getattr(env, "effect_moves", 0), "effst": getattr(env, "effect_stands", 0),
            "rushg": getattr(env, "rush_guards", 0),
            "waitg": getattr(env, "wait_guards", 0), "airlow": getattr(env, "air_low_calls", 0),
            "thrg": getattr(env, "throw_guards", 0), "thrgf": getattr(env, "throw_guard_frames", 0),
            "stomp": getattr(env, "stomp_stuffs", 0),
            "gjump": getattr(env, "grab_jumps", 0), "gjumpf": getattr(env, "grab_jump_frames", 0),
            "ftel": getattr(env, "far_tele_seen", 0), "ftelb": getattr(env, "far_tele_blocked", 0),
            "ftelh": getattr(env, "far_tele_hits", 0), "ftels": getattr(env, "far_tele_skips", 0),
            "ftelm": getattr(bot, "far_tele_masks", 0),
            "sg_st": getattr(env, "string_stands", 0), "sg_cr": getattr(env, "string_crouches", 0),
            "ilog": len(env.int_log), "throws": env.throws_seen, "escaped": env.throws_escaped,
            "masked": bot.masked_top, "xray": bot.masked_xray, "stuff": bot.masked_stuff,
            "gate": bot.stuff_applied, "fbc": bot.masked_fbc, "fb": bot.masked_fireball,
            "hf": getattr(bot, "masked_hellfire", 0),
            "telem": getattr(bot, "masked_tele", 0),
            "swatch": getattr(env, "late_watches", 0), "shits": getattr(env, "late_hits", 0),
            "dead": getattr(bot, "masked_dead", 0),
            "oki": getattr(bot, "masked_oki", 0),
            "poke": getattr(bot, "poke_applied", 0), "pokem": getattr(bot, "masked_poke", 0),
            "pstun": getattr(bot, "post_stun_applied", 0), "pstunm": getattr(bot, "masked_post_stun", 0),
            "jumpin": getattr(bot, "jumpin_applied", 0), "jumpinm": getattr(bot, "masked_jumpin", 0),
            "wake_d2": getattr(bot, "wake_calls", {}).get("d2", 0), "wake_bl": getattr(bot, "wake_calls", {}).get("block", 0),
            "wake_early": getattr(env, "wake_early", 0),
            "wake_pick": getattr(env, "wake_picks", 0), "wake_pick_g": getattr(env, "wake_pick_guards", 0),
            **{"sl_" + k: v for k, v in getattr(env, "slide_n", {}).items()},
            **{"wa_" + k: v for k, v in getattr(env, "wake_armor_n", {}).items()},
            "slide_seen": getattr(env, "slide_seen", 0),
            "wake_td_seen": getattr(env, "wake_td_seen", 0),
            "jumpg": getattr(bot, "jump_gate_applied", 0), "jumpgm": getattr(bot, "masked_jump_gate", 0),
            "farj": getattr(bot, "far_jumpin_applied", 0), "farjm": getattr(bot, "masked_far_jumpin", 0),
            "appr": getattr(bot, "approach_applied", 0), "apprm": getattr(bot, "masked_approach", 0),
            "nsm": getattr(bot, "neutral_start_mid", 0), "nsf": getattr(bot, "neutral_start_far", 0),
            "nsk": getattr(bot, "masked_neutral_start", 0), "ns_seen": getattr(env, "ns_seen", 0),
            "d2b": getattr(bot, "d2_ban_applied", 0), "d2bm": getattr(bot, "masked_d2", 0),
            "telc": getattr(bot, "tele_close_applied", 0), "telcm": getattr(bot, "masked_tele_close", 0),
            "gung": getattr(bot, "gun_guard_applied", 0), "gungm": getattr(bot, "masked_gun_guard", 0),
            "gund": getattr(env, "gun_dodge_skips", 0),
            "gunl": getattr(bot, "gun_late", 0), "gunr": getattr(bot, "gun_runin_applied", 0),
            "gunrp": getattr(bot, "gun_runins", 0), "gunt": getattr(env, "gun_teles", 0),
            "guntb": getattr(env, "gun_tele_blocked", 0), "gunth": getattr(env, "gun_tele_hits", 0),
            "telt": getattr(bot, "tele_table_applied", 0), "teltm": getattr(bot, "masked_tele_table", 0),
            "tdb": getattr(bot, "td_block_applied", 0), "tdbm": getattr(bot, "masked_td_block", 0),
            "trr": getattr(bot, "try_run_applied", 0), "trrp": getattr(bot, "try_run_picks", 0),
            "cfl": getattr(bot, "corner_flip_applied", 0), "cflp": getattr(bot, "corner_flip_picks", 0),
            "cflm": getattr(bot, "corner_flip_masked", 0), "cfld": getattr(bot, "corner_flip_draws", 0),
            "cfnr": getattr(bot, "corner_flip_notready", 0), "cfe": getattr(bot, "corner_flip_early", 0),
            "jbw": getattr(bot, "jumpb_wall_applied", 0), "jbwm": getattr(bot, "masked_jumpb_wall", 0),
            "spd": getattr(bot, "speedster_applied", 0), "spdm": getattr(bot, "masked_speedster", 0),
            "spdc": getattr(env, "speedster_casts", 0), "spdh": getattr(env, "speedster_hit", 0),
            "spda": getattr(env, "speedster_aura_skips", 0), "aad2": getattr(env, "air_d2_rule", 0),
            "nlo": getattr(bot, "neutral_low_applied", 0), "nlom": getattr(bot, "masked_neutral_low", 0),
            "reth": getattr(bot, "return_hold_applied", 0), "rethm": getattr(bot, "masked_return_hold", 0),
            "rett": getattr(env, "return_tracked", 0), "retc": getattr(env, "return_contacts", 0),
            "lint": getattr(env, "linger_tracked", 0), "linc": getattr(env, "linger_contacts", 0),
            "lincut": getattr(env, "linger_cut", 0),
            "d2baa": getattr(env, "aa_d2_banned", 0), "d2air": getattr(bot, "d2_air_allowed", 0),
            "d2fwd": getattr(bot, "d2_air_fwd_masked", 0),
            "lieh": getattr(bot, "lie_hold_applied", 0), "liehm": getattr(bot, "masked_lie_hold", 0),
            "csp": getattr(bot, "close_spear_applied", 0), "cspm": getattr(bot, "masked_close_spear", 0),
            "nb1": getattr(bot, "neutral_b1_applied", 0), "nb1m": getattr(bot, "masked_neutral_b1", 0),
            "exk": getattr(bot, "ex_kill_swaps", 0),
            "phd": getattr(bot, "parry_hold_applied", 0), "phdm": getattr(bot, "masked_parry_hold", 0),
            "bmv": getattr(env, "block_move_seen", 0), "pun": getattr(env, "punishes", 0),
            "crh": getattr(bot, "crouch_highs_applied", 0), "crhm": getattr(bot, "masked_crouch_highs", 0),
            "clt": getattr(bot, "clone_tele_applied", 0), "cltm": getattr(bot, "masked_clone_tele", 0),
            "clab": getattr(env, "clone_aborts", 0), "clds": getattr(env, "clone_dodge_skips", 0),
            "clis": getattr(env, "clone_int_skips", 0),
            "fbcpush": getattr(bot, "fbc_pushed", 0),
            "vgate": (getattr(getattr(bot, "value_gate", None), "picks", 0),
                      getattr(getattr(bot, "value_gate", None), "changed", 0)),
            "hispokes": getattr(getattr(env, "pokes", None), "pokes", 0),
            "hisreach": getattr(getattr(env, "pokes", None), "reached", 0),
            "ctr": dict(getattr(getattr(env, "counters", None), "applied", {}) or {}),
            "ctrm": dict(getattr(getattr(env, "counters", None), "masked", {}) or {}),
            "tele": getattr(getattr(env, "counters", None), "teleports", 0),
            "okiseen": getattr(bot, "oki_seen", 0),
            "riseheld": getattr(env, "rise_holds", 0), "risefired": getattr(env, "rise_fired", 0),
            "risedropped": getattr(env, "rise_dropped", 0), "riseseen": getattr(env, "rise_seen", 0),
            "predpicks": getattr(env, "predict_picks", 0), "predplanned": getattr(env, "predict_planned", 0),
            "predrise": getattr(env, "predict_rise", 0), "prednow": getattr(env, "predict_now", 0),
            "preddropped": getattr(env, "predict_dropped", 0), "predseen": getattr(env, "predict_seen", 0),
            "zoner": getattr(bot, "masked_zoner", 0),
            "adapt": getattr(bot, "masked_adapt", 0),
            "mix": (getattr(bot, "mixup_free", 0), getattr(bot, "mixup_near", 0), getattr(bot, "mixup_changed", 0)),
            "soft": (getattr(bot, "soft_picks", 0), getattr(bot, "soft_changed", 0)),
            "adstops": bot.adapt.stops if getattr(bot, "adapt", None) is not None else 0,
            "hfg": getattr(bot, "masked_hf_ground", 0),
            "proj": _proj_counts(env, bot),
            "rp": getattr(env, "recovery_punishes", 0), "rseen": getattr(env, "rpunish_seen", 0),
            "fp": getattr(env, "free_punishes", 0), "fseen": getattr(env, "free_seen", 0),
            "bpp": getattr(env, "bproj_punishes", 0), "bpseen": getattr(env, "bproj_seen", 0),
            "tp": getattr(env, "trait_punishes", 0), "tseen": getattr(env, "trait_seen", 0),
            "ap": getattr(env, "ahead_punishes", 0), "aab": getattr(env, "ahead_aborts", 0),
            "cs": getattr(env, "crouch_skips", 0),
            "aseen": getattr(env, "ahead_seen", 0),
            "xp": getattr(env, "exact_punishes", 0), "xab": getattr(env, "exact_aborts", 0),
            "sp": (getattr(env, "stun_pick_tries", 0), getattr(env, "stun_picks", 0),
                   getattr(env, "stun_pick_waits", 0), getattr(env, "stun_pick_aborts", 0),
                   getattr(env, "stun_pick_held", 0)),
            "spseen": getattr(env, "stun_pick_seen", 0),
            "xwh": getattr(env, "exact_whiffs", 0),
            "xseen": getattr(env, "exact_seen", 0),
            "holds": _hold_counts(env),
            "aa": _aa_counts(env),
            "air": getattr(env, "air_seen", 0), "jblocks": getattr(env, "jump_blocks", 0),
            "infix": _infix_counts(env, bot),
            "combo": (*getattr(env, "combos_dealt", (0, 0, 0)), getattr(env, "combo_bonuses", 0),
                      getattr(env, "air_attacks", 0), getattr(env, "air_drops", 0),
                      getattr(env, "a2a_presses", 0), getattr(env, "a2a_empty", 0),
                      getattr(env, "route_xrays", 0), getattr(env, "a2a_late", 0)),
            "conf": (env.block_confirms, env.hit_branches, env.confirm_misses, env.near_misses,
                     env.ready_waits, env.ready_drops, getattr(env, "miss_branches", 0))}


def _aa_counts(env) -> tuple:
    """anti-airs (12-05): played by the reflex, fired by his spot (aa_box), policy
    picks held for his spot, pressed then, dropped"""
    return tuple(getattr(env, k, 0) for k in ("antiairs", "aa_box_fires", "aa_holds", "aa_hold_fired",
                                              "aa_hold_dropped", "aa_aura_fired"))


def _hold_counts(env) -> tuple:
    """presses frame() held back (12-04/05): release gaps, dash holds,
    motion holds and the frames those waited"""
    return tuple(getattr(env, k, 0) for k in ("release_gaps", "dash_holds", "motion_holds",
                                              "motion_hold_frames"))


def _infix_counts(env, bot) -> tuple:
    """12-05 input-audit fixes: decisions that waited for the bot to be able
    to act, frames waited, of which let go early (link_lead); `r`/`ready`
    frames waited for a press on its way; neutral frames before a motion
    whose direction was held; cancels dropped (button past the window); EX
    picks without the bars; lockstep reads that waited for the copy's poll
    and that gave up; read delays (no gate); walks held back so they were no
    dash's second tap, frames held; dash second taps; picks made while
    running that tapped down first; run / back dash picks without the
    stamina; runs / back dashes dropped at their start (stamina); side
    changes seen; stick frames whose side changed before they landed; frames
    waited for a jump to show (Env.JUMP_SHOWS); Flame Aura picks while the
    last aura burned; macros dropped at a Burner inside it; reflex routes
    passed over for it (Env.AURA_FRAMES); act waits that ran out
    (Env.ACT_WAIT_MAX); stun waits run inside act waits (Env.act_stun_waits);
    waits before a run's first decision and their frames (Env.start_wait);
    knockdown / get-up stretches guarded and their frames (Env.wake_guard);
    specials a route pressed that never came out, the rest dropped (cause AC);
    frames pressed while the game had the bot's inputs swapped and of them
    the ones whose input RemapPad changed (12-06, Jason's Pursuit); dash / run
    picks masked while his Pursuit was on, dashes / runs dropped at their
    start for it, {...} alternatives passed over for it (12-06 14:3x)"""
    rp = _remap_pad(env)
    return tuple(getattr(env, k, 0) for k in ("act_waits", "act_wait_frames", "act_early",
                                              "inflight_waits", "fresh_dirs", "confirm_late")) + (
        getattr(bot, "masked_meter", 0),) + tuple(getattr(env, k, 0) for k in (
            "torn_waits", "poll_timeouts", "read_delays", "walk_holds", "walk_hold_frames", "dash_taps",
            "run_stops")) + (getattr(bot, "masked_stamina", 0), getattr(env, "stamina_drops", 0),
                             getattr(env, "facing_flips", 0), getattr(env, "facing_stale", 0),
                             getattr(env, "jump_waits", 0), getattr(bot, "masked_aura", 0),
                             getattr(env, "aura_drops", 0), getattr(env, "aura_skips", 0),
                             getattr(env, "act_wait_caps", 0), getattr(env, "act_stun_waits", 0),
                             getattr(env, "start_waits", 0), getattr(env, "start_wait_frames", 0),
                             getattr(env, "wake_guards", 0), getattr(env, "wake_guard_frames", 0),
                             getattr(env, "cancel_fails", 0),
                             getattr(rp, "swapped_sets", 0), getattr(rp, "remapped", 0),
                             getattr(bot, "masked_pursuit", 0), getattr(env, "pursuit_drops", 0),
                             getattr(env, "pursuit_skips", 0))


def _remap_pad(env):
    """The RemapPad in env's pad chain (DelayedPad -> RemapPad -> HookPad), or None."""
    p = getattr(env, "pad", None)
    for _ in range(4):
        if p is None or isinstance(p, RemapPad):
            return p
        p = p.__dict__.get("pad")
    return None


def _new_tail(log: list, n: int, cap: int = 100) -> list:
    """The entries a capped log gained in this phase (its last n), at most cap."""
    return log[-n:][-cap:] if n > 0 else []


def _proj_counts(env, bot) -> tuple:
    """anti-zoning counters (12-04 night): throws tracked, contacts, guard
    frames, log length, Hell Fire allowed against a throw"""
    return (getattr(env, "projectiles_seen", 0), getattr(env, "projectile_contacts", 0),
            getattr(env, "projectile_guards", 0), len(getattr(env, "proj_log", [])),
            getattr(bot, "hellfire_throw_ok", 0), getattr(env, "proj_dodges", 0),
            getattr(env, "proj_dodge_skips", 0))


def stats_row(phase: str, t: Tally, c0: dict, env: Env, bot: PolicyBot,
              person: bool = False) -> dict:
    """One curve.jsonl row: what happened in a phase (t: its totals, c0:
    phase_counters at its start). person: a takeover run, so also how much
    of it the person played (those decisions are in the totals too)."""
    step = bot.policy.step if bot.policy is not None else 0
    gm = max(t.frames / 3600.0, 1e-9)
    conf = c0["conf"]
    throws = env.throws_seen - c0["throws"]
    row = {"phase": phase, "eps": round(bot.epsilon, 3), "step": step,
           "minutes": round(gm, 2), "frames": t.frames,
           "dealt_per_min": round(t.dealt / gm, 3),
           "taken_per_min": round(t.taken / gm, 3),
           "missed": env.missed - c0["missed"],
           "early_links": env.early_links - c0["early"],
           "rewinds": env.rewinds - c0["rewinds"],
           "breakers": env.breakers - c0["breakers"],
           "interrupts": env.interrupts - c0["ints"],
           "press_guards": env.press_guards - c0["guards"],
           "late_guards": getattr(env, "late_guards", 0) - c0.get("late", 0),
           "late_block_frames": getattr(env, "late_block_frames", 0) - c0.get("late_bf", 0),
           "late_skips": getattr(env, "late_skips", 0) - c0.get("late_sk", 0),
           "throw_holds": getattr(env, "throw_holds", 0) - c0.get("thold", 0),
           "armor_guards": getattr(env, "armor_guards", 0) - c0.get("armg", 0),
           "effect_moves": getattr(env, "effect_moves", 0) - c0.get("effm", 0),
           "effect_stands": getattr(env, "effect_stands", 0) - c0.get("effst", 0),
           "rush_guards": getattr(env, "rush_guards", 0) - c0.get("rushg", 0),
           "wait_guards": getattr(env, "wait_guards", 0) - c0.get("waitg", 0),
           "air_low_calls": getattr(env, "air_low_calls", 0) - c0.get("airlow", 0),
           "throw_guards": getattr(env, "throw_guards", 0) - c0.get("thrg", 0),
           "throw_guard_frames": getattr(env, "throw_guard_frames", 0) - c0.get("thrgf", 0),
           "stomp_stuffs": getattr(env, "stomp_stuffs", 0) - c0.get("stomp", 0),
           "grab_jumps": getattr(env, "grab_jumps", 0) - c0.get("gjump", 0),
           "grab_jump_frames": getattr(env, "grab_jump_frames", 0) - c0.get("gjumpf", 0),
           "far_teles": getattr(env, "far_tele_seen", 0) - c0.get("ftel", 0),
           "far_teles_blocked": getattr(env, "far_tele_blocked", 0) - c0.get("ftelb", 0),
           "far_teles_hit": getattr(env, "far_tele_hits", 0) - c0.get("ftelh", 0),
           "far_tele_skips": getattr(env, "far_tele_skips", 0) - c0.get("ftels", 0),
           "far_tele_masks": getattr(bot, "far_tele_masks", 0) - c0.get("ftelm", 0),
           "string_stands": getattr(env, "string_stands", 0) - c0.get("sg_st", 0),
           "string_crouches": getattr(env, "string_crouches", 0) - c0.get("sg_cr", 0),
           "low_life_line": round(env.low_life_line(), 3),
           "combos_seen": len(env.combo_hist),
           "throws": throws,
           "throws_escaped": env.throws_escaped - c0["escaped"],
           # (front/back, bot's action before the grab, its phase, escaped)
           "throw_log": env.throw_log[-throws:] if 0 < throws <= len(env.throw_log) else [],
           "int_log": env.int_log[c0["ilog"]:][-200:],
           "out_of_reach_picks": bot.masked_top - c0["masked"],
           "xray_not_allowed_picks": bot.masked_xray - c0["xray"],
           "stuff_gate_on": bot.stuff_applied - c0["gate"],
           "stuff_gate_picks": bot.masked_stuff - c0["stuff"],
           "fbc_low_stamina_picks": bot.masked_fbc - c0["fbc"],
           "close_fireball_picks": bot.masked_fireball - c0["fb"],
           "hellfire_picks_blocked": getattr(bot, "masked_hellfire", 0) - c0.get("hf", 0),
           "tele_picks_blocked": getattr(bot, "masked_tele", 0) - c0.get("telem", 0),
           # 12-09 --string-watch: blocked string starters watched on, later hits of them that confirmed
           "late_watches": getattr(env, "late_watches", 0) - c0.get("swatch", 0),
           "late_hits": getattr(env, "late_hits", 0) - c0.get("shits", 0),
           "dead_picks_blocked": getattr(bot, "masked_dead", 0) - c0.get("dead", 0),
           "oki_picks_held": getattr(bot, "masked_oki", 0) - c0.get("oki", 0),
           "fbc_pushed": getattr(bot, "fbc_pushed", 0) - c0.get("fbcpush", 0),
           "post_stun_on": getattr(bot, "post_stun_applied", 0) - c0.get("pstun", 0),
           "post_stun_picks": getattr(bot, "masked_post_stun", 0) - c0.get("pstunm", 0),
           "jumpin_on": getattr(bot, "jumpin_applied", 0) - c0.get("jumpin", 0),
           "wake_d2": getattr(bot, "wake_calls", {}).get("d2", 0) - c0.get("wake_d2", 0),
           "wake_block": getattr(bot, "wake_calls", {}).get("block", 0) - c0.get("wake_bl", 0),
           "wake_early": getattr(env, "wake_early", 0) - c0.get("wake_early", 0),
           "wake_picks": getattr(env, "wake_picks", 0) - c0.get("wake_pick", 0),
           "wake_pick_guards": getattr(env, "wake_pick_guards", 0) - c0.get("wake_pick_g", 0),
           **{"slide_" + k: v - c0.get("sl_" + k, 0) for k, v in getattr(env, "slide_n", {}).items()},
           **{"wake_armor_" + k: v - c0.get("wa_" + k, 0) for k, v in getattr(env, "wake_armor_n", {}).items()},
           "jumpin_picks": getattr(bot, "masked_jumpin", 0) - c0.get("jumpinm", 0),
           "jump_gate_on": getattr(bot, "jump_gate_applied", 0) - c0.get("jumpg", 0),
           "jump_gate_picks": getattr(bot, "masked_jump_gate", 0) - c0.get("jumpgm", 0),
           "far_jumpin_on": getattr(bot, "far_jumpin_applied", 0) - c0.get("farj", 0),
           "far_jumpin_picks": getattr(bot, "masked_far_jumpin", 0) - c0.get("farjm", 0),
           "approach_on": getattr(bot, "approach_applied", 0) - c0.get("appr", 0),
           "approach_picks": getattr(bot, "masked_approach", 0) - c0.get("apprm", 0),
           "neutral_start_mid": getattr(bot, "neutral_start_mid", 0) - c0.get("nsm", 0),
           "neutral_start_far": getattr(bot, "neutral_start_far", 0) - c0.get("nsf", 0),
           "neutral_start_picks": getattr(bot, "masked_neutral_start", 0) - c0.get("nsk", 0),
           "tele_close_on": getattr(bot, "tele_close_applied", 0) - c0.get("telc", 0),
           "tele_close_picks": getattr(bot, "masked_tele_close", 0) - c0.get("telcm", 0),
           "gun_guard_on": getattr(bot, "gun_guard_applied", 0) - c0.get("gung", 0),
           "gun_guard_picks": getattr(bot, "masked_gun_guard", 0) - c0.get("gungm", 0),
           "gun_dodge_skips": getattr(env, "gun_dodge_skips", 0) - c0.get("gund", 0),
           "gun_late": getattr(bot, "gun_late", 0) - c0.get("gunl", 0),
           "gun_runin_on": getattr(bot, "gun_runin_applied", 0) - c0.get("gunr", 0),
           "gun_runin_picks": getattr(bot, "gun_runins", 0) - c0.get("gunrp", 0),
           "gun_teles": getattr(env, "gun_teles", 0) - c0.get("gunt", 0),
           "gun_tele_blocked": getattr(env, "gun_tele_blocked", 0) - c0.get("guntb", 0),
           "gun_tele_hits": getattr(env, "gun_tele_hits", 0) - c0.get("gunth", 0),
           "tele_table_on": getattr(bot, "tele_table_applied", 0) - c0.get("telt", 0),
           "tele_table_picks": getattr(bot, "masked_tele_table", 0) - c0.get("teltm", 0),
           "td_block_on": getattr(bot, "td_block_applied", 0) - c0.get("tdb", 0),
           "td_block_picks": getattr(bot, "masked_td_block", 0) - c0.get("tdbm", 0),
           "try_run_on": getattr(bot, "try_run_applied", 0) - c0.get("trr", 0),
           "corner_flip_on": getattr(bot, "corner_flip_applied", 0) - c0.get("cfl", 0),
           "corner_flip_picks": getattr(bot, "corner_flip_picks", 0) - c0.get("cflp", 0),
           "corner_flip_masked": getattr(bot, "corner_flip_masked", 0) - c0.get("cflm", 0),
           "corner_flip_draws": getattr(bot, "corner_flip_draws", 0) - c0.get("cfld", 0),
           "corner_flip_notready": getattr(bot, "corner_flip_notready", 0) - c0.get("cfnr", 0),
           "corner_flip_early": getattr(bot, "corner_flip_early", 0) - c0.get("cfe", 0),
           "try_run_picks": getattr(bot, "try_run_picks", 0) - c0.get("trrp", 0),
           "jumpb_wall_on": getattr(bot, "jumpb_wall_applied", 0) - c0.get("jbw", 0),
           "jumpb_wall_picks": getattr(bot, "masked_jumpb_wall", 0) - c0.get("jbwm", 0),
           "speedster_on": getattr(bot, "speedster_applied", 0) - c0.get("spd", 0),
           "speedster_picks": getattr(bot, "masked_speedster", 0) - c0.get("spdm", 0),
           "speedster_casts": getattr(env, "speedster_casts", 0) - c0.get("spdc", 0),
           "speedster_hit": getattr(env, "speedster_hit", 0) - c0.get("spdh", 0),
           "speedster_aura_skips": getattr(env, "speedster_aura_skips", 0) - c0.get("spda", 0),
           "air_d2_rule": getattr(env, "air_d2_rule", 0) - c0.get("aad2", 0),
           "neutral_low_on": getattr(bot, "neutral_low_applied", 0) - c0.get("nlo", 0),
           "neutral_low_picks": getattr(bot, "masked_neutral_low", 0) - c0.get("nlom", 0),
           "return_hold_on": getattr(bot, "return_hold_applied", 0) - c0.get("reth", 0),
           "return_hold_picks": getattr(bot, "masked_return_hold", 0) - c0.get("rethm", 0),
           "returns_tracked": getattr(env, "return_tracked", 0) - c0.get("rett", 0),
           "returns_met": getattr(env, "return_contacts", 0) - c0.get("retc", 0),
           "lingers_tracked": getattr(env, "linger_tracked", 0) - c0.get("lint", 0),
           "lingers_met": getattr(env, "linger_contacts", 0) - c0.get("linc", 0),
           "lingers_cut": getattr(env, "linger_cut", 0) - c0.get("lincut", 0),
           "d2_ban_on": getattr(bot, "d2_ban_applied", 0) - c0.get("d2b", 0),
           "d2_ban_picks": getattr(bot, "masked_d2", 0) - c0.get("d2bm", 0),
           "d2_ban_antiairs": getattr(env, "aa_d2_banned", 0) - c0.get("d2baa", 0),
           "d2_ban_air_ok": getattr(bot, "d2_air_allowed", 0) - c0.get("d2air", 0),
           "d2_air_fwd_masked": getattr(bot, "d2_air_fwd_masked", 0) - c0.get("d2fwd", 0),   # 12-18
           "lie_hold_on": getattr(bot, "lie_hold_applied", 0) - c0.get("lieh", 0),
           "lie_hold_picks": getattr(bot, "masked_lie_hold", 0) - c0.get("liehm", 0),
           "close_spear_on": getattr(bot, "close_spear_applied", 0) - c0.get("csp", 0),
           "close_spear_picks": getattr(bot, "masked_close_spear", 0) - c0.get("cspm", 0),
           "neutral_b1_on": getattr(bot, "neutral_b1_applied", 0) - c0.get("nb1", 0),
           "neutral_b1_picks": getattr(bot, "masked_neutral_b1", 0) - c0.get("nb1m", 0),
           "ex_kill_swaps": getattr(bot, "ex_kill_swaps", 0) - c0.get("exk", 0),
           "parry_hold_on": getattr(bot, "parry_hold_applied", 0) - c0.get("phd", 0),
           "parry_hold_picks": getattr(bot, "masked_parry_hold", 0) - c0.get("phdm", 0),
           "blocked_slides_judged": getattr(env, "block_move_seen", 0) - c0.get("bmv", 0),
           "block_punishes": getattr(env, "punishes", 0) - c0.get("pun", 0),
           "crouch_highs_on": getattr(bot, "crouch_highs_applied", 0) - c0.get("crh", 0),
           "crouch_highs_picks": getattr(bot, "masked_crouch_highs", 0) - c0.get("crhm", 0),
           "clone_rule_on": getattr(bot, "clone_tele_applied", 0) - c0.get("clt", 0),
           "clone_rule_picks": getattr(bot, "masked_clone_tele", 0) - c0.get("cltm", 0),
           "clone_rule_aborts": getattr(env, "clone_aborts", 0) - c0.get("clab", 0),
           "clone_rule_dodges": getattr(env, "clone_dodge_skips", 0) - c0.get("clds", 0),
           "clone_rule_int_skips": getattr(env, "clone_int_skips", 0) - c0.get("clis", 0),
           "poke_rule_on": getattr(bot, "poke_applied", 0) - c0.get("poke", 0),
           "poke_rule_picks": getattr(bot, "masked_poke", 0) - c0.get("pokem", 0),
           "his_pokes": getattr(getattr(env, "pokes", None), "pokes", 0) - c0.get("hispokes", 0),
           "his_pokes_reached": getattr(getattr(env, "pokes", None), "reached", 0) - c0.get("hisreach", 0),
           **_counter_cols(env, c0),
           "oki_log": _new_tail(getattr(bot, "oki_log", []), getattr(bot, "oki_seen", 0) - c0.get("okiseen", 0), 300),
           # 12-08 rise-timed picks (--rise-time, Env._rise_hold): picks held for his get-up, those that
           # went when it showed, those dropped; rise_log entries (first down frame, lain, move,
           # fired/dropped, frames waited, his state that ended the wait)
           "rise_held": getattr(env, "rise_holds", 0) - c0.get("riseheld", 0),
           "rise_fired": getattr(env, "rise_fired", 0) - c0.get("risefired", 0),
           "rise_dropped": getattr(env, "rise_dropped", 0) - c0.get("risedropped", 0),
           "rise_log": _new_tail(getattr(env, "rise_log", []), getattr(env, "rise_seen", 0) - c0.get("riseseen", 0), 300),
           # 12-08 predicted-timing picks (Env._predict_hold): timed, gone before his get-up showed /
           # after / at once, dropped; predict_log entries (Env._predict_note)
           "predict_picks": getattr(env, "predict_picks", 0) - c0.get("predpicks", 0),
           "predict_planned": getattr(env, "predict_planned", 0) - c0.get("predplanned", 0),
           "predict_rise": getattr(env, "predict_rise", 0) - c0.get("predrise", 0),
           "predict_now": getattr(env, "predict_now", 0) - c0.get("prednow", 0),
           "predict_dropped": getattr(env, "predict_dropped", 0) - c0.get("preddropped", 0),
           "predict_log": _new_tail(getattr(env, "predict_log", []), getattr(env, "predict_seen", 0) - c0.get("predseen", 0), 300),
           "zoner_range_picks": getattr(bot, "masked_zoner", 0) - c0.get("zoner", 0),
           "adapt_picks": getattr(bot, "masked_adapt", 0) - c0.get("adapt", 0),
           # 12-11 the value gate (--value-gate): picks it looked at, picks it changed, from what into what
           "value_picks": getattr(getattr(bot, "value_gate", None), "picks", 0) - c0.get("vgate", (0, 0))[0],
           "value_changed": getattr(getattr(bot, "value_gate", None), "changed", 0) - c0.get("vgate", (0, 0))[1],
           "value_by": {" > ".join(k): n for k, n in
                        (getattr(getattr(bot, "value_gate", None), "by", None) or {}).items()},
           # near-tie mixup (12-07, --mixup-margin): greedy picks in free moments, those with
           # another allowed move within the margin, and those it changed
           "mixup_free": getattr(bot, "mixup_free", 0) - c0.get("mix", (0, 0, 0))[0],
           "mixup_near": getattr(bot, "mixup_near", 0) - c0.get("mix", (0, 0, 0))[1],
           "mixup_changed": getattr(bot, "mixup_changed", 0) - c0.get("mix", (0, 0, 0))[2],
           # 12-12 brain v2's probability picks (PolicyBot._soft): drawn picks, and those not the best allowed move
           "soft_picks": getattr(bot, "soft_picks", 0) - c0.get("soft", (0, 0))[0],
           "soft_changed": getattr(bot, "soft_changed", 0) - c0.get("soft", (0, 0))[1],
           "adapt_stops": (bot.adapt.stops if getattr(bot, "adapt", None) is not None else 0) - c0.get("adstops", 0),
           "adapt_log": [list(x) for x in bot.adapt.log[-20:]] if getattr(bot, "adapt", None) is not None else [],
           "adapt_outcomes": dict(bot.adapt.outcomes) if getattr(bot, "adapt", None) is not None else {},
           "hf_ground_blocked": getattr(bot, "masked_hf_ground", 0) - c0.get("hfg", 0),
           "projectiles_seen": _proj_counts(env, bot)[0] - c0["proj"][0],
           "projectile_contacts": _proj_counts(env, bot)[1] - c0["proj"][1],
           "projectile_guard_frames": _proj_counts(env, bot)[2] - c0["proj"][2],
           # (his move, gap, frames given, frames to contact or -1)
           "proj_log": getattr(env, "proj_log", [])[-(_proj_counts(env, bot)[0] - c0["proj"][0]):][-100:]
                       if _proj_counts(env, bot)[0] > c0["proj"][0] else [],
           "hellfire_throw_ok": _proj_counts(env, bot)[4] - c0["proj"][4],
           "projectile_dodges": _proj_counts(env, bot)[5] - c0["proj"][5],
           # dodges left out: the teleport loses to that projectile (projectiles.NO_DODGE, 12-05)
           "projectile_dodge_skips": _proj_counts(env, bot)[6] - c0["proj"][6],
           # punish by recovery (12-04): played, and (his move, frames left, gap,
           # choice or None, frames to his landing or None)
           "recovery_punishes": getattr(env, "recovery_punishes", 0) - c0.get("rp", 0),
           "rpunish_log": _new_tail(getattr(env, "rpunish_log", []),
                                    getattr(env, "rpunish_seen", 0) - c0.get("rseen", 0)),
           # 12-06 free moves (Env.FREE_MOVES, Jason's Pursuit): punished, judged, and
           # (his move, frames left, gap, choice or None, frames waited first)
           # 12-07 predictive punish (--predict-punish): played ahead, called off, and per blocked
           # move (his move hash, choice or what stopped it, frames to free, record's window, table's)
           "ahead_punishes": getattr(env, "ahead_punishes", 0) - c0.get("ap", 0),
           "ahead_aborts": getattr(env, "ahead_aborts", 0) - c0.get("aab", 0),
           # 12-10 (--punish-routes): blocked moves where a high punisher was passed over
           "crouch_skips": getattr(env, "crouch_skips", 0) - c0.get("cs", 0),
           "ahead_log": _new_tail(getattr(env, "ahead_log", []),
                                  getattr(env, "ahead_seen", 0) - c0.get("aseen", 0)),
           # 12-11 exact punish (--punish-exact): played, called off, and per blocked hit (his move hash, choice or
           # what stopped it, frames to the bot's free one, his free frame minus the bot's, gap, what said so)
           "exact_punishes": getattr(env, "exact_punishes", 0) - c0.get("xp", 0),
           "exact_whiffs": getattr(env, "exact_whiffs", 0) - c0.get("xwh", 0),
           "exact_aborts": getattr(env, "exact_aborts", 0) - c0.get("xab", 0),
           # 12-11 the replayed opponent (--p2-person): look-ups by reason, his starts and how many came out, spot distance
           "p2": env.p2.stats() if getattr(env, "p2", None) is not None else None,
           # 12-12 a partner's frames: publishes of the bot's it missed (docs/PARTNERS.md)
           "follow_skipped": env._follow.skipped if getattr(env, "_follow", None) is not None else None,
           "exact_log": _new_tail(getattr(env, "exact_log", []),
                                  getattr(env, "exact_seen", 0) - c0.get("xseen", 0)),
           # 12-12 stun pick (--stun-pick): picks made before the bot was free, pressed from the stun, waited for the
           # free row, called off; and per pick (row, his move hash, rows to free, window, what said so, what happened)
           "stun_pick_tries": getattr(env, "stun_pick_tries", 0) - c0.get("sp", (0, 0, 0, 0))[0],
           "stun_picks": getattr(env, "stun_picks", 0) - c0.get("sp", (0, 0, 0, 0))[1],
           "stun_pick_waits": getattr(env, "stun_pick_waits", 0) - c0.get("sp", (0, 0, 0, 0))[2],
           "stun_pick_aborts": getattr(env, "stun_pick_aborts", 0) - c0.get("sp", (0, 0, 0, 0))[3],
           "stun_pick_held": getattr(env, "stun_pick_held", 0) - (c0.get("sp", ()) + (0,) * 5)[4],
           "stun_pick_log": _new_tail(getattr(env, "stun_pick_log", []),
                                      getattr(env, "stun_pick_seen", 0) - c0.get("spseen", 0)),
           "free_punishes": getattr(env, "free_punishes", 0) - c0.get("fp", 0),
           "free_seen": getattr(env, "free_seen", 0) - c0.get("fseen", 0),
           "free_log": _new_tail(getattr(env, "free_log", []), getattr(env, "free_seen", 0) - c0.get("fseen", 0)),
           # 12-07 blocked projectiles (Env.PROJ_MOVES) and punishes on a variation's own row
           "bproj_punishes": getattr(env, "bproj_punishes", 0) - c0.get("bpp", 0),
           "bproj_seen": getattr(env, "bproj_seen", 0) - c0.get("bpseen", 0),
           "bproj_log": _new_tail(getattr(env, "bproj_log", []), getattr(env, "bproj_seen", 0) - c0.get("bpseen", 0)),
           "trait_punishes": getattr(env, "trait_punishes", 0) - c0.get("tp", 0),
           "trait_seen": getattr(env, "trait_seen", 0) - c0.get("tseen", 0),
           "trait_log": _new_tail(getattr(env, "trait_log", []), getattr(env, "trait_seen", 0) - c0.get("tseen", 0)),
           # ?b steps blocked / hit / neither, near steps that ran short
           "fbc_confirms": [env.block_confirms - conf[0], env.hit_branches - conf[1],
                            env.confirm_misses - conf[2], env.near_misses - conf[3]],
           # ready steps (run / fbc / 2,1~fbc) that waited, and that were dropped
           "ready": [env.ready_waits - conf[4], env.ready_drops - conf[5]],
           # 12-15 ~?[spec] miss branches played (--low-convert: the rest of a low string, its b+3 not hitting)
           "miss_branches": getattr(env, "miss_branches", 0) - (conf[6] if len(conf) > 6 else 0),
           # presses held back: release gaps, dash holds, motion holds, motion-hold frames
           "press_holds": [a - b for a, b in zip(_hold_counts(env), c0.get("holds", (0, 0, 0, 0)))],
           # anti-airs: reflex played, fired by his spot, picks held for it, pressed, dropped (aa_box)
           "antiair": [a - b for a, b in zip(_aa_counts(env), c0.get("aa", (0,) * 6))],
           # 12-11 his forward jumps watched (--air-read): [his jump, gap, answer, his kind, its frame, aura out]
           "air": [list(x) for x in _new_tail(getattr(env, "air_log", []),
                                              getattr(env, "air_seen", 0) - c0.get("air", 0))],
           "jump_blocks": getattr(env, "jump_blocks", 0) - c0.get("jblocks", 0),
           # 12-11 takedowns played (--slide): [_mono, from, which, worth, chances, outcome, came out, dealt, taken]
           "slide": [list(x) for x in _new_tail(getattr(env, "slide_log", []),
                                                getattr(env, "slide_seen", 0) - c0.get("slide_seen", 0))],
           # 12-17 the get-up coin (--slide-wake-share): [fight frame of the get-up's first look, 1 on / 0 off]
           "wake_td": [list(x) for x in _new_tail(getattr(env, "wake_td_log", []),
                                                  getattr(env, "wake_td_seen", 0) - c0.get("wake_td_seen", 0))],
           # 12-18 the quiet-spell coin (--neutral-start ab): [fight frame of the first look, 1 mid / 2 far, 1 on / 0 off]
           "ns": [list(x) for x in _new_tail(getattr(env, "ns_log", []),
                                             getattr(env, "ns_seen", 0) - c0.get("ns_seen", 0))],
           # 12-05 input fixes (train._infix_counts): act waits, act-wait frames, act early,
           # in-flight frames, fresh-direction frames, late cancels dropped, EX picks without
           # meter, lockstep poll waits, poll timeouts, read delays, walk holds, walk-hold
           # frames, dash second taps, run stops, run / back dash picks without the stamina,
           # runs / back dashes dropped at their start, side changes seen, stick frames whose
           # side changed before they landed, frames waited for a jump to show, aura picks
           # masked, aura drops, reflex aura skips, act waits that ran out, stun waits inside
           # act waits, start waits, wake guards and their frames, route specials that never
           # came out (cause AC), frames pressed while the game had the bot's inputs swapped and
           # those RemapPad changed (Jason's EX Pursuit) (docs/INPUTS.md, Counters)
           "input_fixes": [a - b for a, b in zip(_infix_counts(env, bot), c0.get("infix", (0,) * 31))],
           # 12-06 combos ended at 20% / 30% / 40%+, combo bonuses paid, jump-in air
           # attacks pressed, jump-ins dropped (air attack never in range)
           "combos": [a - b for a, b in zip(phase_counters(env, bot)["combo"], c0.get("combo", (0,) * 10))],
           "decisions": t.decisions,
           "time": datetime.datetime.now().strftime("%H:%M:%S")}
    if person:
        row["person"] = {"decisions": t.person, "minutes": round(t.person_frames / 3600.0, 2),
                         "dealt": round(t.person_dealt, 3), "taken": round(t.person_taken, 3)}
    return row


def write_stats_row(curve: Path, row: dict, gate: bool) -> None:
    with open(curve, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{row['time']}] {row['phase']:7s} eps {row['eps']:.2f} net step {row['step']:>7d}: "
          f"dealt {row['dealt_per_min']:5.2f} taken {row['taken_per_min']:5.2f} "
          f"bars/min  (net {row['dealt_per_min'] - row['taken_per_min']:+.2f}), "
          f"missed {row['missed']}, breakers {row['breakers']}, "
          f"throws escaped {row['throws_escaped']}/{row['throws']}, "
          f"out-of-reach picks blocked {row['out_of_reach_picks']}"
          + (f", stuff gate on {row['stuff_gate_on']} turned {row['stuff_gate_picks']}"
             if gate else "")
          + (f", Hell Fire picks blocked {row['hellfire_picks_blocked']}"
             if row.get("hellfire_picks_blocked") else "")
          + (f", teleport picks blocked {row['tele_picks_blocked']}"
             if row.get("tele_picks_blocked") else "")
          + (f", string watch: {row['late_watches']} blocked starters watched, {row['late_hits']} later hits"
             if row.get("late_watches") else "")
          + (f", adapted {row['adapt_picks']} picks ({row['adapt_stops']} moves stopped)"
             if row.get("adapt_picks") or row.get("adapt_stops") else "")
          + (f" | cut short after {row['frames'] / 60:.1f} s: {row['end']}"
             if row.get("partial") else ""), flush=True)


def main() -> None:
    args = parse_args()
    live = _ab.live_args(args, ROOT)          # 12-16: options added mid-session (mkx/ab.py live_args)
    if live:
        try:
            args = parse_args(sys.argv[1:] + live)
        except SystemExit:
            print("live args: not valid train.py options, this run plays without them", flush=True)
            live, args = [], parse_args()
    ab_switched = _ab.ab_switch(args, ROOT)   # 12-16: the A/B's switch file (mkx/ab.py ab_switch)
    import mkx.policy as _policy_mod
    _policy_mod.FUSED = args.fused_net == "on"   # 12-17 part 5: QPolicy.load gives the fused brain-v2 net
    args.variation = args.variation.replace("_", " ")   # 12-15: "Dragon_Breath" through train_copies' --partner-args
    if args.takeover and args.slot < 0:
        raise SystemExit("--takeover needs --slot (the block tools/takeover.py created)")
    if args.meter_match > 0 and (args.online or args.takeover):
        raise SystemExit("--meter-match writes the game's memory: training copies only")
    if args.follow and (args.slot < 0 or args.online or args.takeover or args.meter_match > 0
                        or args.partner == "on" or args.p2_person or args.p2_torment == "on" or args.p2_zoner == "on"):
        raise SystemExit("--follow plays a training copy's second pad (--slot) next to the bot's train.py: nothing"
                         " online, no --meter-match, --partner or --p2-person")
    if args.follow:
        args.player = 2                   # the bot is player 1 of every copy

    try:
        proc = Process.attach(pid=args.pid) if args.pid else Process.attach()
    except GameNotRunning as e:
        raise SystemExit(f"{e}: start Mortal Kombat X and load a fight first")
    reader = StateReader(proc)
    s = reader.read()
    if s is None:
        raise SystemExit("no fight loaded: go into Practice (or any fight) first")
    me = args.player - 1
    finder, side_how = None, f"--player {args.player}"
    hint_path = ROOT / "data" / "copies" / f"side_{args.slot}.json"
    costume_path = ROOT / "data" / "copies" / f"costume_{args.slot}.json"   # 12-10: his fighter's name (mirrors)
    if args.takeover:
        # Which side is ours (12-04): online the person can be on either side
        # (king of the hill: the person was player 2 and the bot only looked at
        # player 1), and a mirror match has two of the bot's fighter. The side
        # whose input record copies our controller's presses is ours
        # (mkx/side.py). A bot restarted after a correction reads the answer
        # from hint_path. Until one of those says, guess from the characters;
        # a wrong guess is corrected (restart_on_other_side) as soon as the
        # person or the bot presses enough buttons.
        finder = SideFinder(proc.pid)
        fnames = [s.fighter(0).name, s.fighter(1).name]
        found = [i for i in (0, 1) if args.variation and
                 movedata.variation_name(s.fighter(i).name, reader.trait(i)) == args.variation]
        if len(found) == 2:
            # 12-10, a mirror (both fighters ours): a rematch hint is not trusted (a bot that only
            # guessed leaves one too; the rematch after his mirror would have followed the wrong
            # one), only a correction just made; then his presses, then his costume.
            side, side_how = read_side_hint(hint_path, proc.pid, reader, fnames, rematch_ok=False),                 "the previous bot's answer"
            if side is None:
                side, side_how = finder.wait(1.0), "your controller's presses"
            if side is None:
                side, own = costume_side(costume_path, proc.pid, fnames, found)
                side_how = f"a guess: your costume ({own}) from an earlier match"
            if side is None:
                side, side_how = me, f"a guess: --player {args.player} (mirror)"
        else:
            side, side_how = read_side_hint(hint_path, proc.pid, reader, fnames), "the previous bot's answer"
            if side is None:
                side, side_how = finder.wait(1.0), "your controller's presses"
            if side is None:
                if len(found) == 1:
                    side, side_how = found[0], f"a guess: the only {args.variation} fighter"
                else:
                    side = me
                    side_how = f"a guess: --player {args.player}"
        me = side
        args.player = me + 1
        print(f"side: player {args.player}, from {side_how} | {finder.summary()}", flush=True)
    mine, theirs = s.fighter(me), s.fighter(1 - me)   # both paths (12-04: offline copies need it too)

    game_local: list = [None]      # 12-16 18:3x: the game's own local player (note_who's read), once read

    def wrong_side() -> bool:
        """The input records say the other side is ours. The game's own local player (online_who) outranks them:
        in 135 online runs to 12-16 it agreed with the end-of-match press check 132 of 132 times (1 unread), and
        on 12-16 the press check read the person's presses as the other side's 3 s into a koth match, moved the
        bot onto his opponent's Sub-Zero, and the bot sat his match out."""
        if finder is None:
            return False
        if game_local[0] is not None and game_local[0] == me:
            return False
        other = finder.side()
        return other is not None and other != me

    def restart_on_other_side() -> None:
        put(hint_path, json.dumps({"pid": proc.pid, "side": 1 - me, "frame": reader.frame(),
                                   "time": time.time()}))
        print(f"wrong side: {finder.summary()}; restarting as player {2 - me}", flush=True)
        raise SystemExit(RESTART_OTHER_SIDE)

    names = [s.fighter(0).name, s.fighter(1).name]

    def is_bot_fighter(i: int) -> bool:
        return movedata.variation_name(names[i], reader.trait(i)) == args.variation

    def sit_out(why: str, recheck: bool) -> None:
        """Stay out of this fight until it unloads, instead of exiting, so
        tools/takeover.py does not restart us every few seconds; the next
        fight is checked again. recheck: our side was only a guess, so if the
        input records show the other side is ours and it is the bot's fighter,
        start again on it. Ends the process with SAT_OUT (12-08): the online A/B
        counted these fights as the arm's turn (his own Sub-Zero fights and
        spectated ones took 7 of 11 turns 00:26-00:56), tools/takeover.py does not."""
        print(f"not taking the pad: {why}; sitting out this fight", flush=True)
        last, seen = None, time.time()
        while time.time() - seen < 5.0:
            if recheck and wrong_side() and (not args.variation or is_bot_fighter(1 - me)):
                restart_on_other_side()
            try:
                f = reader.frame() if reader.read() is not None else None
            except Exception:
                f = None
            if f is None:
                break
            if f != last:
                last, seen = f, time.time()
            time.sleep(0.5)
        print("stopped: fight unloaded" + (f" | {finder.summary()}" if finder else ""), flush=True)
        raise SystemExit(SAT_OUT)

    if args.follow and args.variation and not is_bot_fighter(me):
        raise SystemExit(f"player 2 is {mine.name} ({reader.trait(me)}), the partner plays {args.variation}")
    if args.takeover and args.variation and not is_bot_fighter(me):
        # The network plays one character and variation. In a takeover session
        # the person picks the fighter, so never take the pad as anything else
        # (12-03: the person switched to Kenshi between matches).
        have = movedata.variation_name(mine.name, reader.trait(me))
        sit_out(f"player {args.player} is {mine.name} ({have or reader.trait(me)}), "
                f"the bot plays {args.variation}", recheck=True)
        return
    # 12-09 --string-watch: the two-hit starter routes as first-direction confirms (actions.watch_form)
    import mkx.actions as actions_mod
    actions_mod.WATCH_FORMS = args.string_watch == "on"
    import mkx.actions as _actions
    _actions.CLOSEOUT = args.closeout == "on"            # 12-10 meter close-out (before the routes are built)
    _actions.EX_AURA = args.ex_aura == "on"              # 12-10 EX flame aura, same
    _actions.FBC_BLOCK = max(0.0, float(args.fbc_block))  # 12-15 FBC on a blocked 1,2,3, same
    _actions.FBC_COMBO = max(0.0, float(args.fbc_combo))  # 12-15 b+3 ~ FBC in a combo, same
    _actions.LOW_CONVERT = args.low_convert == "on"      # 12-15 the low strings confirm their b+3, same
    _actions.FBC_B3 = max(0.0, float(args.fbc_b3))        # 12-16 the FBC on a blocked b+3, same
    _actions.FBC_B3_FORM = args.fbc_b3_form
    _actions.FBC_B3_HOLD = max(1, int(args.fbc_b3_hold))   # 12-16 18:4x the b+3 FBC's hold before the run
    _actions.FBC_B3_GATE = max(0, int(args.fbc_b3_gate))   # 12-16 18:4x its contact-frame gate (@ck)
    _actions.FBC_B3_AFTER = args.fbc_b3_after              # 12-16 20:1x guard after its run, or the mix
    if args.fbc_after_online == "mix" and (args.online or args.takeover):
        _actions.FBC_B3_AFTER = "mix"                       # 12-18: online the finisher at once (below)
    _actions.FBC_READ = args.fbc_read == "on"              # 12-17 the FBC finisher: the throw on his guard
    _actions.XRAY_MIN = max(0.0, float(args.xray_min))      # 12-18 X-rays only at 50+ (before the routes are built)
    _actions.AURA_TAIL_GAP = max(0.0, float(args.aura_tail_gap))   # 12-18 no aura tail into empty air
    _actions.RAW4 = args.raw4 == "on"                     # 12-18 the raw-4 branch (before the routes are built)
    _actions.CONFIRM_214 = args.confirm_214 == "on"        # 12-18 the 4 of 2,1,4 on a hit only
    _actions.C214_AFTER = max(0, int(args.c214_after))
    _actions.PLAIN_KILLS = args.plain_kills == "on" or (args.plain_kills == "auto" and bool(args.online))   # 12-11
    Env.CLONE_RULE = args.clone_rule == "on"            # 12-10 no teleport into Sub-Zero's ice clone
    _actions.EX_RESERVE = max(0, int(args.ex_reserve))   # 12-10 breaker reserve, same
    Env.ALL_OUT_LIFE = float(args.all_out_life) / 100.0  # 12-10 closing: @all
    macros = action_set(mine.name, args.variation or None)
    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
    tag = f"_s{args.slot}" if args.slot >= 0 else ""
    run_dir = ROOT / "data" / "runs" / f"{stamp}_{args.name}{tag}"
    meta = {"bot": "policy", "opp": args.opponent, "me": mine.name,
            "opp_char": theirs.name, "macros": [m.name for m in macros],
            "reaction_delay": args.delay, "player": me, "eps": args.eps,
            "variation": args.variation, "side_from": side_how}
    tk = None
    if args.takeover:
        tk = Takeover(args.slot)          # before HookPad: the block is 32 bytes, not 20
        meta["macros"] = meta["macros"] + ["human_control"]   # recorded as len(macros): skipped
        meta["takeover"], meta["online"] = True, args.online
    weights = ROOT / args.weights
    if not args.keep_stop and not args.follow:
        STOP.unlink(missing_ok=True)

    if args.slot >= 0:
        from mkx.hookpad import block_name
        pad = HookPad(args.slot, name=block_name(args.slot) + "_p2") if args.follow else HookPad(args.slot)
    else:
        pad = Pad()
        time.sleep(1.0)                   # let the game notice the controller
    # 12-06: presses stay what the bot means while the game has its inputs
    # swapped (Jason's EX Pursuit: directions reversed and two attack-button
    # swaps for ~200 frames); under DelayedPad, so the table at landing counts
    pad = RemapPad(pad, PadTable(reader, me))
    if args.sim_delay > 0:
        pad = DelayedPad(pad, args.sim_delay)
    if not args.no_focus and args.slot < 0:
        screen.focus()
    if args.online:                       # wait for frames; Start would open the online menu
        f0, t0 = reader.frame(), time.time()
        while reader.frame() == f0 and time.time() - t0 < 15:
            time.sleep(0.05)
        if reader.frame() == f0:
            pad.close()
            raise SystemExit("the fight is not running")
    elif not args.follow:                 # (a partner never presses Start: on P2's pad it pauses the copy)
        for _ in range(4):                # paused? press Start until frames move
            f0 = reader.frame()
            time.sleep(0.4)
            if reader.frame() != f0:
                break
            pad.tap(buttons=Btn.START, hold=0.12, gap=1.2)
        else:
            pad.close()
            raise SystemExit("the fight is not running (paused, or the game is not in front)")
    if CONFIRM_BEFORE_PLAYING and finder is not None and tk is not None:
        # Never act or record as the bot before the input records confirm our
        # side (12-04): in a king of the hill lobby half the fights are other
        # people's, and then neither side copies our controller.
        def confirm_side() -> int | None:
            """Our side once the records show it; None when this is not our
            fight, no press of ours reaches the game, or the fight ended.
            While the person has the pad their presses are the evidence; while
            the bot has it, it taps block (harmless) so our record changes."""
            tk.set_alive(True)            # the hook gives the game our pad only while alive
            last, seen = None, time.time()
            tapping_since, on = None, False
            try:
                while True:
                    found = finder.side()
                    if found is not None or finder.spectating():
                        return found
                    try:
                        f = reader.frame()
                    except Exception:
                        f = last
                    now = time.time()
                    if f != last:
                        last, seen = f, now
                    elif now - seen > 5.0:
                        return None       # the fight is over
                    if tk.human():
                        tapping_since = None
                        if on:
                            pad.release()
                            on = False
                        time.sleep(0.02)
                        continue
                    if tapping_since is None:
                        tapping_since, events0 = now, finder.events
                    elif now - tapping_since > 1.5 and finder.events == events0:
                        # 12-04: in a fight we only watch, the game does not
                        # update our controller's record at all
                        print("our controller's record does not change while the bot taps: "
                              "not our fight", flush=True)
                        return None
                    on = not on
                    if on:
                        pad.set(buttons=Btn.BLOCK)
                    else:
                        pad.release()
                    time.sleep(4 / 60)
            finally:
                pad.release()

        side = confirm_side()
        if side is None:
            tk.set_alive(False)
            pad.close()
            sit_out("this is not our fight (your controller drives neither side)", recheck=False)
            return
        if side != me:
            me = side
            args.player = me + 1
            mine, theirs = s.fighter(me), s.fighter(1 - me)
        side_how = ("the binding" if finder.bound_side() is not None
                    else "your controller's presses") + " (confirmed before playing)"
        meta.update(player=me, me=mine.name, opp_char=theirs.name, side_from=side_how)
        print(f"side confirmed: player {args.player} ({mine.name}) | {finder.summary()}", flush=True)
        if args.variation and not is_bot_fighter(me):
            tk.set_alive(False)
            pad.close()
            sit_out(f"player {args.player} is {mine.name}, the bot plays {args.variation}",
                    recheck=False)
            return
    # The extra features (12-04, mkx/features.py): on when the network was
    # trained with them, i.e. its input is that much wider. The same for the
    # habit counts (12-16, docs/BOLT_ONS.md part 4), after them.
    extra = habits = False
    try:
        import numpy as np
        with np.load(weights) as wz:
            extra, habits = layout_of(int(wz["n0_w0"].shape[1]), len(macros))
    except (OSError, KeyError, ValueError):
        pass
    opp_trait = reader.trait(1 - me)
    # Triborg's Cyber Sub-Zero has no trait of its own (its moves are the base
    # file's _NoTRAIT rows): the game loads it when P2's trait name is not one
    # of Triborg's, and that name is left over from another fighter (12-04:
    # 'trait_scorpion2', his moves were slide / ice ball / ice bomb / dive
    # kick). Label it variation 4, as the extra features count Triborg's four.
    if theirs.name.startswith("char_triborg") and not opp_trait.startswith("trait_triborg"):
        opp_trait = "trait_triborg4"
    meta["opp_trait"], meta["extra_features"], meta["habit_features"] = opp_trait, extra, habits
    hide = hide_frames_for(args, run_dir.name)
    meta["hide_frames"], meta["hide_regime"] = hide, hide_regime(args)
    follow = None
    if args.follow:                       # 12-12 partner: frames as the bot's train.py publishes them
        from mkx.tick import TickFollower, tick_name
        follow = TickFollower(tick_name(args.slot))
        meta["follow"] = tick_name(args.slot)
    env = Env(reader, pad, me=me, n_actions=len(macros), reaction_delay=args.delay,
              auto_unpause=not args.online and not args.follow, extra_features=extra, opp_trait=opp_trait,
              tick_clock=args.tick_clock, net_delay=args.net_delay, link_lead=args.link_lead,
              projectile_guard=not args.no_anti_zoning,
              lockstep=args.slot >= 0 and not args.online and not args.no_lockstep and not args.follow,
              hide_frames=hide, follow=follow, stall_timeout=args.follow_timeout if args.follow else 0.0,
              release_gap=args.release_gap, habit_features=habits)
    env.second_pad = bool(args.follow) and args.second_pad_motions == "on"     # 12-12 (docs/PARTNERS.md)
    meta["second_pad_motions"] = env.second_pad
    meta["online_fix"] = {"on": bool(args.online_fix), "tick_clock": bool(args.tick_clock),
                          "net_delay": env.net_delay, "link_lead": env.link_lead,
                          "reach_slack": args.reach_slack, "sim_delay": args.sim_delay,
                          "lockstep": env.lockstep, "release_gap": env.release_gap}
    # reflexes (12-03): escape unblockables, punish blocked unsafe moves
    env.unblockable_escape = next((m for m in macros if m.name == args.escape), None)
    if not args.no_punish:
        env.punishers = punish_options(mine.name, args.variation or None, macros)
    # whiff punish and anti-air (12-03); the variation only picks the options
    # (the macro set, and so the policy's actions, stay as given)
    variation = args.variation or movedata.variation_name(mine.name, reader.trait(me))
    env.variation = variation
    if env.unblockable_escape is not None and not args.no_meter_escape:
        env.ub_escape_meter = meter_escape(mine.name, variation)     # 12-06 (Env.UB_ESCAPE_METER)
    if env.unblockable_escape is not None and not args.no_dash_escape:
        env.ub_escape_dash = dash_escape(mine.name, variation)       # 12-06 17:40 (Env.ub_escape_dash)
    if not args.no_whiff:
        env.whiff_punishers = whiff_options(mine.name, variation, macros)
    if args.punish_routes == "on" and env.punishers:
        env.punishers = with_routes(mine.name, variation, macros, env.punishers)    # 12-10
        env.punish_crouch = True
    env.free_punish = not args.no_free_punish
    env.predict_punish = bool(args.predict_punish and not args.no_predict_punish and env.punishers)
    if args.punish_exact == "on" and env.punishers:
        from mkx.punish_table import PunishTable
        env.punish_table = PunishTable(mine.name, variation, macros)
        env.punish_exact = bool(env.punish_table)
    meta["punish_exact"] = [o.name for o, *_ in env.punish_table.options] if env.punish_exact else False
    env.whiff_exact = args.whiff_exact == "on" and env.punish_exact
    meta["whiff_exact"] = bool(env.whiff_exact)
    env.stun_pick = args.stun_pick in ("on", "ab") and env.punish_exact
    env.stun_pick_ab = env.stun_pick and args.stun_pick == "ab"
    if env.stun_pick_ab:
        env._pick_rng = random.Random(zlib.crc32(run_dir.name.encode()))
    meta["stun_pick"] = "ab" if env.stun_pick_ab else bool(env.stun_pick)
    # punish by recovery judges range by an option's first hit (12-04 22:10)
    env.first_reach = first_hit_reach(mine.name, variation,
                                      [m.name for m, _, _ in env.whiff_punishers + env.punishers])
    env.high_first = high_first(mine.name, variation,
                                [m.name for m, _, _ in env.whiff_punishers + env.punishers])
    if not args.no_antiair:
        env.antiair = antiair_option(mine.name, variation, macros)
    env.aa_box = bool(args.aa_box) and env.antiair is not None
    env.set_aa_lead(args.aa_lead)          # 12-14 (--aa-lead; 10 = as before)
    aa_early_on = args.aa_early == "on" or (args.aa_early == "auto" and bool(args.online))
    env.aa_early = Env.AA_EARLY if aa_early_on and env.antiair is not None else 0
    aa_aura_held = (args.aa_aura == "on" and bool(args.online) and args.aa_aura_online != "on"   # 12-11
                    and args.air_read != "on")
    if args.aa_aura == "on" and env.antiair is not None and not aa_aura_held:
        env.antiair_aura = aura_antiair(mine.name, variation, motion=args.aa_aura_motion)
        env.AA_AURA_SQUAT = args.aa_aura_squat == "on"
    if args.air_read == "on" and env.antiair is not None:
        from mkx.air_read import AirRead
        env.air = AirRead()
    _d2u = args.air_d2_under
    if _d2u is None:                                       # 12-18: on by default online (the 12-14 measurement)
        _d2u = 300.0 if (args.online or args.takeover) else 0.0
    env.air_d2_under = float(_d2u) if env.air is not None else 0.0
    meta["air_d2_under"] = env.air_d2_under
    env.jumpin_block = args.jumpin_block == "on"
    env.wake_lead = env.wake_air = args.wake_air == "on"
    meta["wake_air"] = bool(env.wake_air)
    env.wake_pick = max(0, int(args.wake_pick))
    meta["wake_pick"] = env.wake_pick
    if args.slide == "on":
        from mkx.slide import SlideModel, SlideRead
        env.slide = SlideRead(SlideModel())
        env.SLIDE_GO, env.SLIDE_LOOK = float(args.slide_go), float(args.slide_look)
        spots = frozenset(s.strip() for s in str(args.slide_spots).split(",") if s.strip())
        bad = spots - {"block", "getup", "own", "neutral"}
        if bad or not spots:
            raise SystemExit(f"--slide-spots: unknown spot(s) {sorted(bad)} (block, getup, own, neutral)")
        if not 0.0 < float(args.slide_wake_share) <= 1.0:
            raise SystemExit("--slide-wake-share must be above 0 and at most 1")
        env.slide_spots = spots
        env.slide_wake_share = float(args.slide_wake_share)
    meta["slide"], meta["slide_go"], meta["slide_look"] = env.slide is not None, float(args.slide_go), float(args.slide_look)
    meta["slide_spots"] = sorted(env.slide_spots) if env.slide is not None else None
    meta["slide_wake_share"] = float(env.slide_wake_share) if env.slide is not None else None
    meta["air_read"], meta["jumpin_block"] = env.air is not None, bool(env.jumpin_block)
    meta["aa_early"] = int(env.aa_early)
    meta["aa_aura_online_held"] = bool(aa_aura_held)
    meta["aa_aura_squat"], meta["aa_aura_motion"] = args.aa_aura_squat == "on", int(args.aa_aura_motion)
    if args.interrupt:
        env.interrupters = interrupt_options(mine.name, variation, macros)
        env.dodgers = dodge_options(mine.name, variation, macros)
    if args.press_guard:
        env.first_hit = attack_first_hits(mine.name, variation, macros)
    env.wake_guard = bool(args.wake_guard)
    env.combo_bonus, env.combo_bonus_at = float(args.combo_bonus), float(args.combo_bonus_at)
    meta["combo_bonus"] = [env.combo_bonus, env.combo_bonus_at]
    mm = None
    if args.meter_match > 0:
        from mkx.meter_match import MeterMatch
        # 12-15 20:0x: in a partner fight the enemy's meter is the game's (mkx/meter_match.py): a learning P2
        # got each bar it spent back within the 3-s period and learned to spend at once (EX spam)
        mm = MeterMatch(reader, me, args.meter_match, opp_period=args.meter_match_opp or None,
                        opp=args.partner != "on")
    meta["meter_match"] = float(args.meter_match)
    meta["meter_match_opp"] = (0.0 if args.partner == "on" and args.meter_match > 0     # 0 = the enemy's not written
                               else float(args.meter_match_opp or args.meter_match))
    meta["reflexes"] = {"escape": env.unblockable_escape.name if env.unblockable_escape else "",
                        "escape_meter": env.ub_escape_meter.name if env.ub_escape_meter else "",
                        "escape_dash": env.ub_escape_dash.name if env.ub_escape_dash else "",
                        "interrupt": [m.name for m, *_ in env.interrupters],
                        "dodge": [m.name for m in env.dodgers],
                        "press_guard": bool(env.first_hit),
                        "wake_guard": env.wake_guard,
                        "punish": bool(env.punishers), "punish_lag": env.PUNISH_LAG,
                        "punish_pre": env.PUNISH_PRE,
                        "predict_punish": env.predict_punish,
                        "punish_routes": bool(env.punish_crouch),
                        "punish_crouch_v": env.PUNISH_CROUCH_V if env.punish_crouch else 0,
                        "predict_margin": env.PREDICT_MARGIN, "predict_shift": env.PREDICT_SHIFT,
                        "whiff": [m.name for m, _, _ in env.whiff_punishers],
                        "antiair": env.antiair[0].name if env.antiair else "",
                        "antiair_lead": env.AA_LEAD,
                        "aa_box": env.aa_box,
                        "aa_aura": env.antiair_aura is not None,
                        "aa_aura_lead": env.AA_AURA_LEAD}
    rec = Recorder(run_dir, meta)
    reach = None if args.no_reach else move_reach(mine.name, args.variation or None, macros)
    meta["reach"] = None if reach is None else [r if r != float("inf") else -1 for r in reach]
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    gate_times = attack_first_hits(mine.name, variation, macros) if args.stuff_gate else None
    meta["stuff_gate"] = bool(gate_times)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    bot = PolicyBot(macros, policy=None, epsilon=1.0, reach=reach, first_hit=gate_times)
    if gate_times and not args.no_throw_gate:
        bot.gate_throws(throw_first_hits(mine.name, variation, macros))
    meta["throw_gate"] = bool(gate_times) and not args.no_throw_gate
    if args.poke_rule:
        bot.set_poke_rule({**throw_first_hits(mine.name, variation, macros),
                           **attack_first_hits(mine.name, variation, macros)})
        env.pokes = PokeTracker()
    if args.counters:
        env.counters = Counters(macros)
    meta["counters"] = ({"on": True, "c1_range": counters_mod.C1_RANGE, "c2_near": counters_mod.C2_NEAR,
                         "tele_max": counters_mod.TELE_MAX}
                        if args.counters else {"on": False})
    meta["poke_rule"] = ({"on": True, "fast": PokeTracker.FAST, "need": PokeTracker.NEED,
                          "window": PokeTracker.WINDOW, "slack": PokeTracker.SLACK,
                          "contact": PokeTracker.CONTACT, "net_delay": env.net_delay}
                         if args.poke_rule else {"on": False})
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    if args.reach_slack is not None:
        bot.REACH_SLACK = float(args.reach_slack)
    if args.no_fireball_rules:
        bot.FIREBALL_RULES = False
    meta["fireball_rules"] = bool(bot.FIREBALL_RULES)
    if args.no_hellfire_rule:
        bot.HELLFIRE_RULE = False
    meta["hellfire_rule"] = bool(bot.HELLFIRE_RULE)
    if args.no_tele_rule:
        bot.TELE_RULE = False
    meta["tele_rule"] = bool(bot.TELE_RULE)
    if args.no_dead_pick_mask:
        bot.DEAD_PICK_MASK = False
    meta["dead_pick_mask"] = bool(bot.DEAD_PICK_MASK)
    if args.oki_gate or args.rise_time or args.predict_time:
        tables = OkiTables.load()
        if tables is None:
            raise SystemExit("--oki-gate / --rise-time / --predict-time: data/moves/oki_tables.json is missing"
                             " (python tools/build_oki_tables.py)")
        env.oki = LieTracker()
        bot.oki_gate = OkiGate.for_macros(tables, bot.macros)
        bot.oki_share = float(args.oki_gate_share) if args.oki_gate else 0.0
        bot.rise_share = float(args.rise_time_share) if args.rise_time else 0.0
        if args.rise_time:
            env.rise_hold_names = bot.oki_gate.hold_names
        bot.predict_share = float(args.predict_time_share) if args.predict_time else 0.0
        if args.predict_time:
            meaty = load_meaty()
            if meaty is None:
                raise SystemExit("--predict-time: data/moves/meaty_targets.json is missing"
                                 " (python tools/build_meaty_targets.py)")
            env.predict_tables = tables
            env.predict_plan = predict_plan(mine.name, variation, bot.macros, bot.oki_gate.hold_names, meaty)
            env.predict_pop = "online" if (args.online or args.takeover) else "training"
            env.predict_delay = int(args.sim_delay or args.net_delay or 0)
            meta["meaty_targets"] = meaty.get("built")
            meta["predict_pop"] = env.predict_pop
            meta["predict_delay"] = env.predict_delay
            meta["predict_plan"] = {k: list(v) for k, v in env.predict_plan.items()}
        meta["oki_tables"] = tables.data.get("built")
        meta["oki_gate_share"] = bot.oki_share
        meta["rise_time_share"] = bot.rise_share
        meta["predict_time_share"] = bot.predict_share
    meta["oki_gate"] = bool(args.oki_gate)
    meta["rise_time"] = bool(args.rise_time)
    meta["predict_time"] = bool(args.predict_time)
    zr_on = args.zoner_range == "on" or (args.zoner_range == "auto" and not args.online
                                         and not args.takeover and zoner_range.slot_on(args.slot))
    zr_lim = zoner_range.limits_for(theirs.name) if zr_on else {}
    oc_on = bool((args.online or args.takeover) and not args.no_online_caps)
    if oc_on:
        zr_lim = zoner_range.with_online_caps(zr_lim)
    bot.set_zoner_range(zr_lim)
    meta["zoner_range_on"] = bool(zr_on)
    meta["online_caps_on"] = oc_on
    meta["zoner_range"] = {bot.macros[i].name: g for i, g in bot.zoner_range}
    ad_on = adapt_wanted(args)
    if ad_on:
        bot.adapt = FightAdapt(adapt_scored(mine.name, variation, macros, gate_times))
    meta["adapt_on"] = bool(ad_on)
    meta["value_gate"] = False
    if args.value_gate == "on":
        from mkx.memory import FightMemory
        from mkx.pick_value import FILE, PickValue, ValueGate
        bot.value_gate = ValueGate(PickValue(args.value_file or FILE), [m.name for m in macros],
                                   margin=args.value_margin)
        bot.memory = FightMemory(meta.get("opp_char") or "", meta.get("opp_trait"))
        g = bot.value_gate
        meta["value_gate"] = {"margin": g.margin, "min_p": g.min_p, "pess": g.pess, "step": g.model.step}
        print(f"value gate: a pick changes when another kind is worth {g.margin:g}% of a bar more", flush=True)
    meta["p2_person"] = None
    if args.p2_person:
        if args.online or args.slot < 0:
            raise SystemExit("--p2-person plays a training copy's second pad (--slot)")
        from mkx.hookpad import block_name
        from mkx.person import PersonDB, PersonDriver
        env.p2 = PersonDriver(PersonDB(args.p2_person), HookPad(args.slot, name=block_name(args.slot) + "_p2"), me=1 - me,
                              breaks=json.loads((ROOT / "data" / "online_breaks.json").read_text())["taken"],
                              params={k: float(v) for k, v in (x.split("=") for x in args.p2_params.split(","))} if args.p2_params else None)
        meta["p2_person"], meta["p2_params"] = env.p2.db.path.stem, env.p2.params
        print(f"P2 replays recorded opponents: {env.p2.db.path.name}, {int(env.p2.db.ok.sum()) / 3600:.1f} min of play", flush=True)
    meta["p2_torment"] = None
    if args.p2_torment == "on":
        if args.online or args.slot < 0 or args.p2_person or args.partner == "on":
            raise SystemExit("--p2-torment plays a training copy's second pad (--slot), alone (no --p2-person or --partner)")
        from mkx.hookpad import block_name
        from mkx.torment import TormentDriver
        t_char = meta.get("opp_char") or ""
        t_var = movedata.variation_name(t_char, meta.get("opp_trait") or "") if meta.get("opp_trait") else None
        env.p2 = TormentDriver(HookPad(args.slot, name=block_name(args.slot) + "_p2"), t_char, t_var, me=1 - me,
                               only=args.torment_only)
        meta["p2_torment"] = {"char": t_char, "variation": t_var, "moves": len(env.p2.moves), "only": args.torment_only,
                              "by_level": dict(__import__("collections").Counter(m["level"] for m in env.p2.moves))}
        print(f"P2 is the tormentor: {t_char} {t_var}, {len(env.p2.moves)} attacks "
              f"({meta['p2_torment']['by_level']})", flush=True)
    meta["p2_zoner"] = None
    if args.p2_zoner == "on":
        if args.online or args.slot < 0 or args.p2_person or args.partner == "on" or args.p2_torment == "on":
            raise SystemExit("--p2-zoner plays a training copy's second pad (--slot), alone (no --p2-person, --partner"
                             " or --p2-torment)")
        from mkx.hookpad import block_name
        from mkx.zoner import ZonerDriver
        z_char = meta.get("opp_char") or ""
        z_var = movedata.variation_name(z_char, meta.get("opp_trait") or "") if meta.get("opp_trait") else None
        ZonerDriver.READ_WAIT = float(args.zoner_read)
        env.p2 = ZonerDriver(HookPad(args.slot, name=block_name(args.slot) + "_p2"), z_char, z_var, me=1 - me)
        meta["p2_zoner"] = {"char": z_char, "variation": z_var, "moves": sorted(set(env.p2.moves)),
                            "read_wait": float(args.zoner_read)}
        print(f"P2 is the zoner: {z_char} {z_var}", flush=True)
    meta["partner"] = None
    if args.partner == "on":
        if args.online or args.slot < 0 or args.p2_person:
            raise SystemExit("--partner plays a training copy's second pad (--slot), not with --p2-person")
        from mkx.tick import TickHost, tick_name
        env.p2 = TickHost(tick_name(args.slot))
        meta["partner"] = tick_name(args.slot)
        print(f"P2 is a partner (train.py --follow --slot {args.slot}): each frame waits up to "
              f"{TickHost.WAIT * 1000:g} ms for its input", flush=True)
    bot.POST_STUN_GUARD = args.post_stun_guard == "on"
    bot.FBC_PUSH = args.fbc_push == "on"
    meta["fbc_push"] = bool(bot.FBC_PUSH)
    meta["fbc_block"] = float(getattr(args, "fbc_block", 0.0) or 0.0)
    meta["fbc_combo"] = float(getattr(args, "fbc_combo", 0.0) or 0.0)
    meta["low_convert"] = getattr(args, "low_convert", "off") == "on"
    meta["fbc_b3"] = float(getattr(args, "fbc_b3", 0.0) or 0.0)
    meta["fbc_b3_form"] = getattr(args, "fbc_b3_form", "full")
    meta["fbc_b3_hold"] = int(getattr(args, "fbc_b3_hold", 16) or 16)
    meta["fbc_b3_gate"] = int(getattr(args, "fbc_b3_gate", 0) or 0)
    meta["fbc_b3_after"] = str(_actions.FBC_B3_AFTER)       # 12-18: the one in force (online: --fbc-after-online)
    meta["fbc_after_online"] = getattr(args, "fbc_after_online", "asis")
    meta["confirm_214"] = {"on": bool(_actions.CONFIRM_214), "after": int(_actions.C214_AFTER)}
    meta["xray_min"] = float(_actions.XRAY_MIN)
    meta["aura_tail_gap"] = float(_actions.AURA_TAIL_GAP)
    meta["raw4"] = args.raw4
    meta["fbc_read"] = getattr(args, "fbc_read", "off") == "on"
    env.string_watch = args.string_watch == "on"
    meta["string_watch"] = bool(env.string_watch)
    meta["post_stun_guard"] = bool(bot.POST_STUN_GUARD)
    bot.JUMPIN_RULE = args.jumpin_rule == "on"
    env.jumpin_stand = args.jumpin_rule == "on"
    meta["jumpin_rule"] = bool(bot.JUMPIN_RULE)
    bot.JUMP_GATE = args.jump_gate == "on"
    meta["jump_gate"] = bool(bot.JUMP_GATE)
    bot.FAR_JUMPIN = args.far_jumpin == "on"
    meta["far_jumpin"] = bool(bot.FAR_JUMPIN)
    bot.APPROACH = args.approach == "on"
    if bot.APPROACH:
        bot.APPROACH_GAP = float(args.approach_gap)
        _apj = json.loads((ROOT / "data" / "moves" / "approach.json").read_text())
        bot.APPROACH_MOVES = tuple(_apj.get(mine.name, _apj["default"]))
    meta["approach"] = ({"gap": bot.APPROACH_GAP, "moves": list(bot.APPROACH_MOVES)} if bot.APPROACH else False)
    attack_props.LAB_HITS = args.exact_lab_hits == "on"
    meta["exact_lab_hits"] = bool(attack_props.LAB_HITS)
    attack_props.LATE_HITS = args.exact_late_hits == "on"
    if attack_props.LATE_HITS and not attack_props._late():
        raise SystemExit(f"--exact-late-hits on needs data/moves/{attack_props.LATE_FILE}")
    meta["exact_late_hits"] = bool(attack_props.LATE_HITS)
    bot.TELE_CLOSE = args.tele_close == "on"
    meta["tele_close"] = bool(bot.TELE_CLOSE)
    bot.GUN_GUARD = env.GUN_GUARD = args.gun_guard == "on"     # 12-17
    meta["gun_guard"] = bool(bot.GUN_GUARD)
    bot.GUN_RUNIN = args.gun_runin == "on"     # 12-17
    meta["gun_runin"] = bool(bot.GUN_RUNIN)
    env.GUN_TELE = args.gun_tele == "on"     # 12-17
    meta["gun_tele"] = bool(env.GUN_TELE)
    bot.TELE_TABLE = args.tele_table == "on"     # 12-17
    if bot.TELE_TABLE:
        meta["tele_table"] = len(bot.tele_table())
    bot.TD_BLOCK = args.td_block == "on"
    meta["td_block"] = bool(bot.TD_BLOCK)
    bot.CORNER_FLIP = float(args.corner_flip or 0.0)        # 12-16
    if bot.CORNER_FLIP > 0 and getattr(bot, "oki_gate", None) is None:
        raise SystemExit("--corner-flip needs the get-up tables (12-16 14:5x: no flip unless he lies long enough"
                         " for the jump to land): add --predict-time (or --rise-time / --oki-gate)")
    meta["corner_flip"] = bot.CORNER_FLIP
    bot.TRY_RUN = float(args.try_run or 0.0)
    if bot.TRY_RUN:
        bot.TRY_RUN_HASHES = frozenset(h for h, e in movedata._hashes(theirs.name).items()
                                       if "Spear" in str(e.get("key")))
    meta["try_run"] = bot.TRY_RUN
    env.track_blockstun = bool(bot.TRY_RUN)
    bot.JUMPB_WALL = args.jumpb_wall == "on"
    meta["jumpb_wall"] = bool(bot.JUMPB_WALL)
    bot.SPEEDSTER = env.speedster = args.speedster == "on"
    meta["speedster"] = bool(bot.SPEEDSTER)
    bot.NEUTRAL_LOW = args.neutral_low == "on"
    meta["neutral_low"] = bool(bot.NEUTRAL_LOW)
    bot.RETURN_HOLD = env.return_hold = args.return_hold == "on"
    meta["return_hold"] = bool(bot.RETURN_HOLD)
    d2_ban = args.d2_ban == "on" or (args.d2_ban == "online" and bool(args.online))
    bot.D2_BAN = env.d2_ban = d2_ban
    bot.XRAY_NEVER = float(args.xray_min) > 0               # 12-18 the plain X-ray pick never reaches 50
    meta["d2_ban"] = bool(d2_ban)
    bot.D2_BAN_AIR_OK = env.d2_antiair = bool(d2_ban and args.d2_antiair == "on")
    meta["d2_antiair"] = bool(bot.D2_BAN_AIR_OK)
    bot.D2_AIR_FWD = bool(bot.D2_BAN_AIR_OK and args.d2_air_fwd == "on")   # 12-18 no air d2 under his straight jump
    env.track_jumps = env.track_jumps or bot.D2_AIR_FWD
    meta["d2_air_fwd"] = bool(bot.D2_AIR_FWD)
    if d2_ban:
        meta["d2_ban_removed"] = env.ban_d2()       # the d2 out of the punish / whiff / interrupt / dodge lists
    bot.LIE_HOLD = args.lie_hold == "on" or (args.lie_hold == "auto" and bool(args.online))
    meta["lie_hold"] = bool(bot.LIE_HOLD)
    env.late_guard = args.late_guard == "on" or (args.late_guard == "auto" and bool(args.online))
    meta["late_guard"] = bool(env.late_guard)
    env.LOW_AIR_CROUCH = args.low_air_crouch == "on"      # 12-11
    meta["low_air_crouch"] = bool(env.LOW_AIR_CROUCH)
    env.LATE_OVERHEAD = args.late_overhead == "on"        # 12-16
    meta["late_overhead"] = bool(env.LATE_OVERHEAD)
    env.ARMOR_GUARD = args.armor_guard == "on"            # 12-16
    meta["armor_guard"] = bool(env.ARMOR_GUARD)
    env.STOMP_STUFF = args.stomp_stuff == "on"            # 12-16: Bo' Rai Cho's stomp: stuff or jump it
    env.stomp_macros = {m.name: m for m in macros if m.name in {n for _, n in Env.STOMP_ROUTE}}
    meta["stomp_stuff"] = bool(env.STOMP_STUFF) and len(env.stomp_macros) == len(Env.STOMP_ROUTE)
    env.GRAB_JUMP = args.grab_jump == "on"                # 12-18: Jason's Bear Hug: jump it
    env.FAR_TELE_STOP = args.far_tele_stop == "on" or (args.far_tele_stop == "auto" and bool(args.online or args.takeover))
    meta["far_tele_stop"] = bool(env.FAR_TELE_STOP)
    meta["grab_jump"] = bool(env.GRAB_JUMP)
    env.WAKE_ARMOR = args.wake_armor == "on"              # 12-18: Jason's get-up loop: the armored takedown
    env.WAKE_ARMOR_ANY = args.wake_armor_bar == "any"
    meta["wake_armor"], meta["wake_armor_bar"] = bool(env.WAKE_ARMOR), str(args.wake_armor_bar)
    _ns = args.neutral_start                              # 12-18: start from mid range instead of waiting
    if _ns == "auto":                                     # 12-18 night: every spell online ("sitting duck")
        _ns = "on" if (args.online or args.takeover) else "off"
    if not mine.name.startswith("char_scorpion"):
        _ns = "off"                                       # the openers are Scorpion's (measured online)
    bot.NEUTRAL_START = _ns != "off"
    bot.NS_AFTER = int(args.neutral_start_after)
    env.NS_TRACK = bot.NEUTRAL_START
    env.NS_SHARE = 1.0 if _ns == "on" else 0.5
    meta["neutral_start"] = ({"mode": _ns, "after": bot.NS_AFTER, "openers": list(bot.NS_OPENERS)}
                             if bot.NEUTRAL_START else False)
    env.STRING_GUARD = args.string_guard == "on"          # 12-16
    meta["string_guard"] = bool(env.STRING_GUARD)
    env.EFFECT_GUARD = args.effect_guard == "on"          # 12-16: shadow / rock hits with no label
    if env.EFFECT_GUARD:                                   # 12-16: Skeletal Smash's early escape comes with it
        env.EARLY_UB = {**type(env).EARLY_UB, **type(env).EARLY_UB_EFFECT}
    meta["effect_guard"] = bool(env.EFFECT_GUARD)
    env.AIR_LOW = args.air_low == "on"                    # 12-16: Jacqui's Air Ground Smash
    meta["air_low"] = bool(env.AIR_LOW)
    env.THROW_GUARD = args.throw_guard == "on"
    env.ESCAPE_AT = args.escape_at
    meta["throw_guard"], meta["escape_at"] = bool(env.THROW_GUARD), int(env.ESCAPE_AT)
    env.RUSH_GUARD = args.rush_guard == "on"              # 12-16: teleports and other moves that come at it
    meta["rush_guard"] = bool(env.RUSH_GUARD)
    env.WAIT_GUARD = args.wait_guard == "on"              # 12-16: no block let go in the wait after a guard
    meta["wait_guard"] = bool(env.WAIT_GUARD)
    if args.guard_test == "on":                           # 12-16 torture test: guard only
        if args.online:
            raise SystemExit("--guard-test is for copies only")
        bot.GUARD_TEST = True
        env.interrupters, env.dodgers = [], []
    meta["guard_test"] = args.guard_test == "on"
    env.THROW_HOLD = args.throw_hold == "on"              # 12-11
    meta["throw_hold"] = bool(env.THROW_HOLD)
    bot.CLOSE_SPEAR = args.close_spear == "on" or (args.close_spear == "auto" and bool(args.online))
    meta["close_spear"] = bool(bot.CLOSE_SPEAR)
    bot.NEUTRAL_B1 = args.neutral_b1 == "on" or (args.neutral_b1 == "auto" and bool(args.online))
    meta["neutral_b1"] = bool(bot.NEUTRAL_B1)
    bot.EX_KILL_SWAP = args.ex_kill_swap == "on" or (args.ex_kill_swap == "auto" and bool(args.online))
    meta["ex_kill_swap"] = bool(bot.EX_KILL_SWAP)
    bot.PARRY_HOLD = args.parry_hold == "on" or (args.parry_hold == "auto" and bool(args.online))
    meta["parry_hold"] = bool(bot.PARRY_HOLD)
    bot.CROUCH_HIGHS = args.crouch_highs == "on"
    bot.set_high_first(high_first(mine.name, variation, [m.name for m in macros]))
    meta["crouch_highs"] = bool(bot.CROUCH_HIGHS)
    meta["clone_rule"] = bool(Env.CLONE_RULE)
    meta["closeout"] = [list(c) for c in _actions.CLOSEOUT_CTX] if _actions.CLOSEOUT else False
    meta["ex_aura"] = bool(_actions.EX_AURA)
    meta["plain_kills"] = bool(_actions.PLAIN_KILLS and _actions.EX_AURA)
    meta["ex_reserve"] = int(_actions.EX_RESERVE) if _actions.EX_AURA else None
    meta["all_out_life"] = float(Env.ALL_OUT_LIFE)
    meta["all_out_round"] = args.all_out_round
    if args.no_hf_ground_rule:
        bot.HF_GROUND_RULE = False
    meta["hf_ground_rule"] = bool(bot.HF_GROUND_RULE and bot.HELLFIRE_RULE)
    meta["weights"] = str(args.weights)      # which net played (12-05: two learners' nets on different slots)
    if args.mixup_margin < 0:
        raise SystemExit("--mixup-margin must be 0 or more")
    bot.mixup_margin = float(args.mixup_margin)
    meta["mixup_margin"] = bot.mixup_margin  # the A/B readers' factor (tools/analysis/online_fights.py)
    bot.soft_tau = args.soft_tau
    meta["soft_tau"] = args.soft_tau          # None: the net's own (brain v2's file), else this
    meta["fused_net"] = args.fused_net == "on"  # 12-17 part 5
    meta["blas_threads"] = _os.environ.get("OPENBLAS_NUM_THREADS")
    try:                                      # 12-12: which kind of brain the weights file holds now
        with np.load(weights) as wz:
            meta["brain"] = str(wz["kind"]) if "kind" in wz.files else "dqn"
            if "tau" in wz.files:
                meta["net_tau"] = float(wz["tau"])
    except Exception:                         # not there yet: the first load decides
        meta["brain"] = None
    if bot.mixup_margin:
        print(f"near-tie mixup: in free moments, a random pick among the allowed moves within "
              f"{bot.mixup_margin:g} of the best one's Q", flush=True)
    if args.ab or args.arm:                   # 12-07 online A/B (mkx/ab.py)
        meta["ab"], meta["arm"], meta["ab_block"] = args.ab, args.arm, args.ab_block
    if args.ab_cross:                         # 12-09: the factor crossed over the arms (mkx/ab.py)
        meta["ab_cross"], meta["ab_cross_block"] = args.ab_cross, args.ab_cross_block
    if ab_switched:                           # 12-16: the A/B had ended, this run played the switch's net
        meta["ab_switched"] = ab_switched
    if live:                                  # 12-16: options added mid-session (data/ab/live_args.json)
        meta["live_args"] = live
    if args.no_anti_zoning:
        bot.HELLFIRE_ON_THROWS = False
    env.proj_guard_until = args.proj_guard_until == "on"
    meta["anti_zoning"] = {"projectile_guard": bool(env.projectile_guard),
                           "guard_until": bool(env.proj_guard_until),
                           "hellfire_on_throws": bool(bot.HELLFIRE_ON_THROWS and bot.HELLFIRE_RULE),
                           "no_dodge": list(projectiles.NO_DODGE)}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    state = {"mtime": 0.0, "n": 0}

    def maybe_reload(*_) -> None:
        state["n"] += 1
        if state["n"] % 50:
            return
        try:
            m = weights.stat().st_mtime
            if m != state["mtime"]:
                pol = QPolicy.load(weights)
                if pol.obs_size == env.obs_size and pol.n_actions == len(macros):
                    if getattr(pol, "recurrent", False):
                        pol.carry_from(bot.policy)    # brain v2: the fight's memory survives newer weights
                    bot.policy = pol
                    state["mtime"] = m
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass                          # not there yet, or mid-write (12-07: a cut-off file too)

    # heartbeat for tools/train_copies.py's watchdog (12-03): decisions made,
    # game frames played, damage, and the reflex counters, about once a second
    beat_path = Path(args.beat) if args.beat else None
    beat = {"decisions": 0, "played": 0, "dealt": 0.0, "taken": 0.0, "phase": "", "done": False}
    beat_t = [0.0]

    def heartbeat(force: bool = False) -> None:
        if beat_path is None:
            return
        now = time.monotonic()
        if not force and now - beat_t[0] < 1.0:
            return
        beat_t[0] = now
        st = env._state
        info = dict(beat, t=time.time(), frame=st.frame if st is not None else -1,
                    minutes=args.minutes, opp=theirs.name, run=run_dir.name)
        for k in ("breakers", "antiairs", "whiff_punishes", "punishes", "escapes", "escapes_meter",
                  "escapes_dash", "ub_holds",
                  "ub_aborts", "interrupts",
                  "press_guards", "late_guards", "throws_seen",
                  "throws_escaped", "stalls", "unpauses", "missed", "block_frames", "blocking_frames",
                  "early_links", "rewinds", "projectiles_seen", "projectile_contacts",
                  "projectile_guards", "proj_dodges", "proj_dodge_skips", "recovery_punishes",
                  "ahead_punishes", "ahead_aborts", "crouch_skips", "exact_punishes", "exact_aborts", "exact_whiffs",
                  "stun_pick_tries", "stun_picks", "stun_pick_aborts"):
            info[k] = getattr(env, k, 0)
        try:
            put(beat_path, json.dumps(info))
        except OSError:
            pass

    match_end = MatchEnd() if args.one_match else None
    # 12-10 all out in a round that wins the match (--all-out-round): a count of its own, a fresh one after
    # each finished match, so it keeps counting in a run of many matches (match_end above stops the run).
    score = [MatchEnd()]

    def match_point() -> bool:
        d = score[0]
        if not d.in_round:
            return False
        if args.all_out_round == "decider":
            return d.wins >= 1 and d.losses >= 1
        return d.wins >= 1

    if args.all_out_round != "off":
        env.match_point = match_point

    # 12-11: both counts also read every recorded frame. Fed only per decision they missed the bot's own KOs (it
    # makes no decision while it lies KO'd until the next round), so a 0-2 never ended the turn and the next match
    # went to the same arm (1211_020629: two matches in one run). The per-decision feed below stays as it was.
    _rec_frame = rec.frame

    def _frame_and_count(s, d, b, _f=_rec_frame) -> None:
        _f(s, d, b)
        try:
            mine, theirs = s.fighter(me).life, s.fighter(1 - me).life
            if score[0].step(s.frame, mine, theirs):
                score[0] = MatchEnd()
                getattr(env, "far_tele_new_match", lambda: None)()   # 12-18: the far-teleport stop is per match
            if match_end is not None:
                match_end.step(s.frame, mine, theirs)
        except Exception:                 # never in the way of playing
            pass

    rec.frame = _frame_and_count

    def one_match_over() -> bool:
        return match_end is not None and match_end.done

    who = {"tries": 0, "t": 0.0, "done": not (args.online or args.takeover)}

    def note_who() -> None:
        """12-12: which person this online run is against (mkx/online_who.py: a keyed hash of each fighter's
        online id, never the id). Tried every 2 s until read (at most 30 times), then written into meta.json
        as online_who (player 1's, player 2's) with the side that is ours and the side the game says this PC
        plays (local; the two must agree, a check on the read)."""
        if who["done"]:
            return
        now = time.monotonic()
        if now - who["t"] < 2.0:
            return
        who["t"], who["tries"] = now, who["tries"] + 1
        try:
            got = online_who.read(proc)
            if got is not None and all(got["ids"]):
                who["done"] = True
                game_local[0] = got.get("local")      # wrong_side() trusts it over the presses
                meta["online_who"] = {**got, "ours": me, "read_at": (out_frame[0] if out_frame else -1)}
                (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
                print(f"online players: player 1 {got['ids'][0]}, player 2 {got['ids'][1]} ({got['mode']}, "
                      f"{got['clients']} clients, Steam-like {got['steam_like']}); ours is player {me + 1}, "
                      f"the game's local player {'?' if got.get('local') is None else got['local'] + 1}"
                      f"{' (DIFFERENT)' if got.get('local') not in (None, me) else ''}", flush=True)
            elif who["tries"] >= 30:
                who["done"] = True
                print(f"online players: not read in {who['tries']} tries ({got!r})", flush=True)
        except Exception as e:            # never in the way of playing
            who["done"] = who["tries"] >= 30
            print(f"online players: read failed: {e!r}", flush=True)

    out_frame: list[int] = []

    def on_decision(obs, a, out, *_) -> None:
        try:
            st = out.state
            out_frame[:] = [st.frame]
            if score[0].step(st.frame, st.fighter(me).life, st.fighter(1 - me).life):
                score[0] = MatchEnd()
        except Exception:                 # never in the way of playing
            pass
        note_who()
        if match_end is not None:
            try:
                st = out.state
                match_end.step(st.frame, st.fighter(me).life, st.fighter(1 - me).life)
            except Exception:             # never in the way of playing
                pass
        if finder is not None and finder.settled() and not wrong_side():
            finder.halt()                 # sure of our side: no more reading
        beat["decisions"] += 1
        beat["played"] += out.frames
        if mm is not None:
            mm.step(out.state.frame, busy=mm.busy(out.state, env.combo_taken))
            env.patch_meter(mm.written)   # 12-06: the next pick sees the meter just written
            mm.written = {}
            beat["meter_sets"] = mm.sets
            beat["meter_waits"] = mm.deferred
        beat["dealt"] += out.dealt
        beat["taken"] += out.taken
        heartbeat()
        maybe_reload()

    print(f"{mine.name} (player {args.player}) vs {theirs.name}, {len(macros)} macros, "
          f"recording to {run_dir.name}", flush=True)
    heartbeat(force=True)
    if args.online:
        # 12-07: never play online without the network. With none loaded (the
        # file missing, mid-replace or not this bot's size) the bot played
        # random moves: epsilon is 1 until a policy loads, whatever --eps says.
        for _ in range(3):
            state["n"] = 49
            maybe_reload()
            if bot.policy is not None:
                break
            time.sleep(0.5)
        if bot.policy is None:
            print(f"no network loaded from {args.weights} (missing, unreadable or not this bot's "
                  f"size): not playing online", flush=True)
            if not any(run_dir.glob("chunk_*.npz")):      # nothing recorded: no empty run left behind
                shutil.rmtree(run_dir, ignore_errors=True)
            raise SystemExit(NO_NETWORK)

    def wait_for_round() -> bool:
        """--one-match: until a round is under way (MatchEnd.in_round: both lives
        full, or both alive at the first reading), wait without the pad and
        without recording. 12-09 copy test: tools/takeover.py starts a bot 2 s
        after the last one stopped whenever the fight ticks, and it ticks
        through the fatality and post-match screens, so after every match a
        bot started there, recorded 1-20 decisions in which nothing can happen
        (the learner would get them, its protected online share included) and
        held the pad through the post-match menus until the rematch reload
        stopped it (exit 8). False when the fight reloads or unloads first,
        or on STOP."""
        last_f, seen, waited = None, time.time(), False
        while not STOP.exists():
            now = time.time()
            try:
                st_, f_ = reader.read(), reader.frame()
            except Exception:
                st_, f_ = None, None
            if st_ is None or f_ is None:
                if now - seen > 3.0:
                    return False              # no fight to read any more
                time.sleep(0.02)
                continue
            if last_f is not None and f_ <= last_f - MatchEnd.RELOAD_DROP:
                return False                  # the fight reloaded (a rematch): the next bot plays it
            if f_ != last_f:
                last_f, seen = f_, now
            elif now - seen > 3.0:
                return False                  # the fight stopped ticking: it is gone
            match_end.step(f_, st_.fighter(me).life, st_.fighter(1 - me).life)
            if match_end.in_round:
                if waited:
                    print(f"a round is under way (fight frame {f_}): playing", flush=True)
                return True
            if not waited:
                waited = True
                print(f"between matches (fight frame {f_}, no round under way): waiting without the "
                      f"pad and without recording", flush=True)
            heartbeat()
            time.sleep(0.008)
        return False

    if match_end is not None and not wait_for_round():
        print(f"no round under way before the fight reloaded or unloaded (started between matches); "
              f"exit {NO_ROUND}, not a turn", flush=True)
        if not any(run_dir.glob("chunk_*.npz")):          # nothing recorded: no empty run left behind
            shutil.rmtree(run_dir, ignore_errors=True)
        raise SystemExit(NO_ROUND)
    if tk is not None:
        tk.set_alive(True)                # from now on the hook may give the game our pad
    # 12-09: a side that is only a guess is confirmed before the bot picks
    # anything, if the round has not started: face-button taps in the intro are
    # ignored by the game but copied by the input records (mkx/side.py
    # probe_side). Here when the bot has the pad from the start, and before the
    # bot's first pick after the person hands it over (run_bot before_pick: in
    # 148 of 151 guessed online runs up to 12-09 the person had it first).
    probes = {"n": 0}

    def side_probe(where: str):
        """(pressed, side found or None, why); pressed False when not eligible."""
        nonlocal side_how
        if (tk is None or finder is None or args.no_side_probe or not side_how.startswith("a guess")
                or finder.side() is not None or probes["n"] >= 2 or tk.human()
                or intro_quiet(reader.read())):
            return False, None, ""
        probes["n"] += 1
        side_found, why = probe_side(finder, pad, reader.read, tk.human)
        print(f"intro probe ({where}): {why}; side "
              f"{'player ' + str(side_found + 1) if side_found is not None else 'not told'}"
              f" | {finder.summary()}", flush=True)
        if side_found == me:
            side_how += " (confirmed in the round intro)"
            meta["side_from"] = side_how
            (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
        return True, side_found, why

    pressed, side_found, why = side_probe("start")
    if pressed and side_found is not None and side_found != me:
        tk.set_alive(False)
        pad.close()
        if not any(run_dir.glob("chunk_*.npz")):          # nothing recorded on the wrong side
            shutil.rmtree(run_dir, ignore_errors=True)
        restart_on_other_side()
    if pressed and side_found is None and why == "not our fight" and side_how.startswith("a guess: your costume"):
        # 12-10: in his mirror the intro taps showed on neither side and the bot sat out a fight
        # that was his; his costume on this side outweighs that (a wrong side is still corrected)
        print("intro probe: the taps showed on neither side, but your costume is on this side: playing it",
              flush=True)
    elif pressed and side_found is None and why == "not our fight":
        tk.set_alive(False)
        pad.close()
        if not any(run_dir.glob("chunk_*.npz")):
            shutil.rmtree(run_dir, ignore_errors=True)
        sit_out("this is not our fight (the intro taps show on neither side)", recheck=False)
        return

    def before_pick() -> bool:
        """run_bot: True if the probe pressed (the env then resyncs). A wrong
        side found here stops run_bot through wrong_side(), as in play."""
        return side_probe("hand-over")[0]

    overlay = None
    if args.overlay:
        from mkx.overlay import Overlay
        overlay = Overlay(args.overlay, [m.name for m in macros], mine.name, theirs.name, variation,
                          opp_trait, net_line=f"Neural network · {env.obs_size} game readings in ·"
                                              f" {len(macros)} moves out",
                          net_name=Path(args.weights).parent.name.removeprefix("hellfire_") if args.weights else "")
        overlay.attach(env, bot)
        if not overlay.dead:
            print(f"overlay: http://127.0.0.1:{args.overlay}/ (?layout=overlay for the strip)", flush=True)

    left = args.minutes
    curve = run_dir / "curve.jsonl"
    cur = None        # (phase, totals, counts at its start) while a phase is being played
    stopped_by = ""
    try:
        # Stop with under half a game second left. A remainder of less than a
        # frame used to ask run_bot for int(...) = 0 frames forever: copy B
        # stood idle from 07:25 on 12-03 while its trainer spun here.
        while left > 0.5 / 60 and not STOP.exists() and not wrong_side() and not one_match_over():
            state["n"] = 49
            maybe_reload()
            for phase, mins in (("explore", args.explore_minutes),
                                ("eval", args.eval_minutes)):
                if phase == "eval" and bot.policy is None:
                    continue              # nothing to evaluate yet
                mins = min(mins, left)
                if mins <= 0.5 / 60:
                    break
                bot.epsilon = (args.eps if bot.policy is not None else 1.0) \
                    if phase == "explore" else 0.0
                t, c0 = Tally(), phase_counters(env, bot)
                cur = (phase, t, c0)      # if the run stops inside it, `finally` writes its row
                beat["phase"] = phase
                run_bot(env, bot, mins * 60, rec, report_every=1e9,
                        on_decision=on_decision, stop=lambda: STOP.exists() or wrong_side() or one_match_over(),
                        human=tk.human if tk is not None else None, tally=t,
                        before_pick=before_pick if tk is not None else None)
                cur = None
                left -= t.frames / 3600.0
                if t.frames < 600 and not (args.fight_stats and t.decisions and not wrong_side()):
                    continue              # stopped early: too short to mean anything
                row = stats_row(phase, t, c0, env, bot, person=tk is not None)
                if t.frames < max(1, round(mins * 60 * 60)):     # run_bot's end_frames
                    row.update(partial=True, end="STOP" if STOP.exists() else
                               "wrong side" if wrong_side() else
                               f"match over ({match_end.why})" if one_match_over() else "stopped")
                write_stats_row(curve, row, bot._gate)
                if env.p2 is not None:
                    env.p2.dump(run_dir / "p2_events.jsonl")
                if one_match_over():
                    break
    except NoFight as e:
        stopped_by = str(e)
        print(f"stopped: {e}", flush=True)
    except KeyboardInterrupt:
        stopped_by = "Ctrl+C"
        print("stopped by Ctrl+C", flush=True)
    except Exception as e:
        stopped_by = f"error: {e!r}"
        raise
    finally:
        if tk is not None:
            tk.set_alive(False)           # the person's pad again, whatever the mode
        rec.flush()
        if env.p2 is not None:
            if getattr(env.p2, "pad", None) is not None:
                env.p2.pad.release()
            env.p2.dump(run_dir / "p2_events.jsonl")
        if getattr(env, "_follow", None) is not None:
            env._follow.close()           # the bot's Env stops waiting for this partner at once
        pad.close()
        if cur is not None and args.fight_stats:
            # The phase the stop cut off. Online every run ends this way (the
            # fight unloads: NoFight); for a one-match run it is often the only row.
            try:
                phase, t, c0 = cur
                try:
                    other_side = wrong_side()
                except Exception:         # the game may be gone
                    other_side = False
                if t.decisions and not other_side:
                    row = stats_row(phase, t, c0, env, bot, person=tk is not None)
                    row.update(partial=True, end=stopped_by or "stopped")
                    write_stats_row(curve, row, bot._gate)
            except Exception as e:        # never in the way of stopping
                print(f"last stats row not written: {e!r}", flush=True)
        beat["done"] = True
        heartbeat(force=True)
    if wrong_side():
        restart_on_other_side()
    if finder is not None:
        print(f"side check at the end: {finder.summary()}", flush=True)
    print("done", flush=True)
    if one_match_over():
        # 12-09 --one-match: the next train.py (the next arm) reads our side from the hint
        try:
            put(hint_path, json.dumps({"pid": proc.pid, "side": me, "frame": reader.frame(),
                                       "time": time.time(), "rematch": True, "names": names}))
            if finder is not None and costume_note(side_how, finder.side(), me):
                put(costume_path, json.dumps({"pid": proc.pid, "name": names[me], "time": time.time(),
                                              "from": side_how}))
        except Exception:
            pass
        print(f"match over: {match_end.why}; exit {MATCH_DONE}, the next match is the next arm's", flush=True)
        raise SystemExit(MATCH_DONE)
    if match_end is not None and not match_end.played:
        print(f"no round played before the fight unloaded; exit {NO_ROUND}, not a turn", flush=True)
        raise SystemExit(NO_ROUND)


if __name__ == "__main__":
    main()

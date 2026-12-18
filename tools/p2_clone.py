"""P2 plays like one of the online opponents (12-04: the bot was being
beaten online, so P2 is trained on the people who beat it).

The model is a behaviour clone of that player's recorded
decisions (data/opponent_runs, kept locally): from the
same features the bot uses, seen from P2's side, it gives a probability for
each of their choices. This samples one and presses it on P2's own pad in a
game copy, through the bot's own move player (mkx/env.py Env with me = P2).

Needs a copy started with tools/launch_copy.py --p2-pad (a second hooked
controller, shared block mkx_pad_<slot>_p2), the Practice dummy set to a
second pad (EnemyType 2) and P2 bound to that pad:
tools/jump_to_practice.py --enemy 2 (binds both pads). tools/train_copies.py
does all of it for an opponent written char:Variation@clone.

    python tools/p2_clone.py --pid 1234 --slot 1 --model data/p2_models/char_predator_a_Hish-Qu-Ten.npz
    python tools/p2_clone.py --check            (no game: what each model can play)

How the model's choices become inputs (build_macros):
- moves in the bot's move list for that character (mkx/actions.py
  action_set: walking, blocks, jumps, normals, kombo strings) play as the
  bot plays them; other plain strings (u+2 ...) the same way;
- run: f, f+block held; sp:<input>: the special's motion, then its button
  with the last direction; j1..j4: forward jump, the button on the way down;
- fn:<script function> (moves recorded under a function's name): the
  special whose name is most like it (fn_input), from a jump for *Air*;
- anything else (unknown moves, 'busy') is never picked.
Human-like, not the bot's reflexes: it sees the bot --delay frames late
(default 10); its passive moves block an attack it sees starting (as a
person holds back; --no-block-on-reaction turns that off); no projectile
guard, no punish/whiff/anti-air reflexes. It blocks when the model picks a
block.
Breakers as people break (12-06): online they broke 31-35% of the bot's 15%+
combos, 89% of those they could (2 bars, full stamina), mostly early (median
after 5.8% of the combo); the clones never broke at all. With the meter and
stamina for it, the clone breaks a combo with probability --breaker-p, once
it has taken a depth drawn from the 188 online breaks (data/online_breaks.json).
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import movedata  # noqa: E402
from mkx.actions import TAP, Macro, action_set, route, step, string_macro  # noqa: E402

STRING = re.compile(r"(?:[udfb]\+)?[1-4](?:\+[1-4])?(?:,(?:[udfb]\+)?[1-4](?:\+[1-4])?)*")
DIRS = set("udfb")
STOP = ROOT / "STOP"


def _has_dir(tok: str) -> bool:
    return any(p in DIRS for p in tok.split("+"))


# P2 in a Practice copy (the dummy on the second pad) only gets a special when
# the stick rolls through the directions in between: measured 12-04 19:00 on
# P2 Kitana and Kung Lao, 2-frame steps: d,f,1 / b,f,2 / d,b,2 straight came
# out as the f+1 / f+2 / b+2 normals; d,df,f,1 gave Fan Toss and Spin,
# b,db,d,df,f,2 Hat Toss, d,db,b,2 Kitana's pFuncUppercut and d,db,b,1 Kung
# Lao's pFuncHatOrbit. d,u (teleport) works straight and rolled through f it
# does not, so only steps into a direction with forward/back are rolled; the
# opposite one (b to f) goes round through down. P1 (the bot) needs none of it.
RING = ["f", "d+f", "d", "d+b", "b", "u+b", "u", "u+f"]


def _ring_pos(tok: str) -> int | None:
    t = "+".join(sorted(tok.split("+"), key="udfb".index)) if all(x in DIRS for x in tok.split("+")) else None
    return RING.index(t) if t in RING else None


def roll(a: str, b: str) -> list[str]:
    """Directions to pass through going from a to b (none when b has no
    forward/back in it, when they are next to each other or not directions)."""
    pa, pb = _ring_pos(a), _ring_pos(b)
    if pa is None or pb is None or not ({"f", "b"} & set(b.split("+"))):
        return []
    up, down = (pb - pa) % 8, (pa - pb) % 8
    if min(up, down) <= 1:
        return []
    if up == down:                       # opposite: the way through down
        way = [RING[(pa + k) % 8] for k in range(1, 4)]
        if "d" not in way:
            way = [RING[(pa - k) % 8] for k in range(1, 4)]
        return way
    if up < down:
        return [RING[(pa + k) % 8] for k in range(1, up)]
    return [RING[(pa - k) % 8] for k in range(1, down)]


def special_steps(inp: str) -> tuple:
    """'d,f,1' -> d, df, f, f+1 (as mkx/actions.py route '~d,f,1', with the
    roll P2 needs, see RING); a last part with its own direction ('d,u+bl',
    'd+4') is pressed as written; the same direction twice gets a neutral
    frame between (d,d,1)."""
    inp = re.sub(r"(\+bl)+", "+bl", inp.strip())
    parts = [p for p in inp.split(",") if p]
    out = []
    prev = None
    for d in parts[:-1]:
        if prev is not None:
            if d == prev:
                out.append(step("n", 1))
            out += [step(x, 1) for x in roll(prev, d)]
        out.append(step(d, 2))
        prev = d
    last = parts[-1]
    if not _has_dir(last) and len(parts) > 1 and all(t in DIRS for t in parts[-2].split("+")):
        last = f"{parts[-2]}+{last}"
    elif prev is not None and _has_dir(last):
        lead = "+".join(t for t in last.split("+") if t in DIRS)
        out += [step(x, 1) for x in roll(prev, lead)]
    out += [step(last, TAP), step("n", 2)]
    return tuple(out)


_SKIP = {"p", "func", "ex", "mb", "early", "loop", "continue", "from", "jf", "ju", "jb", "towards", "away"}


def _words(name: str) -> set:
    name = re.sub(r"^pFunc", "", name)
    name = re.sub(r"^[A-Z]{2}_", "", name)
    name = re.sub(r"_?(No)?TRAIT\w*|_?Trait\d*", "", name)
    return {w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)} - _SKIP


def _similar(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    jac = len(a & b) / len(a | b)
    sa, sb = "".join(sorted(a)), "".join(sorted(b))
    return max(jac, difflib.SequenceMatcher(None, sa, sb).ratio() - 0.15)


# script functions the name match cannot place, by character base name; only
# ones the move table confirms (12-04: Sonya's one projectile is SO_EnergyRing)
FN_OVERRIDES = {
    ("sonya", "pFuncProjectile"): ("b,f,2", False),
    ("sonya", "pFuncProjectileEX"): ("b,f,2+bl", False),
    ("kunglao", "pFuncHatOrbit"): ("d,b,1", False),          # pressed on P2 12-04 19:00
    ("kunglao", "pFuncHatOrbitEXTrait1"): ("d,b,1+bl", False),
    ("kitana", "pFuncUppercut"): ("d,b,2", False),           # pressed on P2 12-04 19:00
    # 12-04 night: Sonya's AirStrikes (the dive from a jump, SO_AirStrikes_JF/
    # JU/JB) is MKKomplete's "Air Drop: D + BK (In Air)"; the move table's
    # name match gave it Covert Ops' "Air Strike: D + TH (In Air, Close)", an
    # air grab, which comes out as pFuncAirThrow (18 of 18 presses at 20:21)
    ("sonya", "pFuncAirStrikes"): ("d+4", True),
    # 12-04 21:50: the rest of what the six clones' players did but the clone
    # could not (4-13% of their attacks). Each from the game's own move table
    # (data/moves/mkx_moves.json: the key the script function's hash names,
    # its level, frames and variations) against MKKomplete's move list,
    # checked on how the move behaved in the recorded fights (block height it
    # asked of the bot, frames to contact). A plain button is a follow-up,
    # pressed while the move it follows is still running.
    ("sonya", "pFuncSquareKick"): ("d,b,4", False),     # SO_SquareKick: Arc Kick, the one default special left
    ("sonya", "pFuncSquareKickEX"): ("d,b,4+bl", False),
    ("sonya", "pFuncKrazyLegs"): ("b,f,4", False),      # Leg Grab (SO_LegGrab/EX/MB beside KrazyLegs/EX/MB), mid, 11f = 11 to contact
    ("sonya", "pFuncKrazyLegsEX"): ("b,f,4+bl", False),
    # Military Stance (d,b,2) follow-ups, all seen only straight after it:
    ("sonya", "pFuncMilitaryStance_KartwheelBash"): ("4", False),  # SO_Military_DKick, overhead (asked overhead 346 of 350): Double Kick, BK
    ("sonya", "pFuncMilitaryStance_BaseKick"): ("3", False),       # SO_Military_RKick, low (15 of 15 low): Rising Kick, FK
    ("sonya", "pFuncMilitaryStance_StarsNStripes"): ("1", False),  # SO_Military_Grab_TRAIT1, a throw (19 of 19): Grab, FP
    ("sonya", "pFuncMilitaryStance_ExitStance"): ("2", False),     # SO_Military_Cancel_TRAIT1 (4f; ~3 seen): At Ease, BP
    ("sonya", "pFuncTripWire"): ("d,b,1", False),       # Garrote Parry: Freedom Strike follows pFuncTripWire_Hit 19 of 19
    ("sonya", "pFuncTripWireEX"): ("d,b,1+bl", False),  # Garrote Punish: Justice/Stiff Neck follow pFuncTripWire_HitEX 11 of 11
    ("sonya", "pFuncFreedomStrike"): ("1", False),      # Garrote Parry follow-ups: Freedom Strike FP/FK, Eagle Strike BP/BK
    ("sonya", "pFuncEagleStrike"): ("2", False),
    ("sonya", "pFuncStiffNeck"): ("1", False),          # Garrote Punish follow-ups: Stiff Neck FP/FK, Justice BP/BK
    ("sonya", "pFuncJustice"): ("2", False),
    ("sonya", "pFuncAirThrow"): ("d+th", True),         # Covert Ops' Air Strike: d+th in the air came out as this 18 of 18 (20:21)
    ("aztec", "pFuncQuakeSword"): ("d,b,3", False),     # AZ_QuakeSword_TRAIT2 + its Cancel: Sword Shake (Cancel: hold U)
    ("aztec", "pFuncQuakeSwordEX"): ("d,b,3+bl", False),  # Sword Quake
    ("aztec", "pFuncSacrifice"): ("f,d,b,4", False),    # AZ_Sacrifice, the default special left: Blood Offering (63f both)
    ("predator", "pFuncDiscThrow"): ("b,f,2", False),   # PR_DiscThrow: Smart-Disc
    ("predator", "pFuncDiscThrowAir"): ("b,f,2", True),
    ("predator", "pFuncClawStab"): ("b,f,4", False),    # PR_ClawStab: Scimitar Stab
    ("predator", "pFuncClawStabEX"): ("b,f,4+bl", False),  # Scimitar Slam
    ("predator", "pFuncClawStabMB"): ("bl", False),     # "Enhance: BL", a modifier: followed a Scimitar Stab hit 6 of 6
    ("kitana", "pFuncUppercutEX"): ("d,b,2+bl", False),  # Rising Blades
    ("kitana", "pFuncFanLift"): ("d,b,1", False),       # KT_FanLift is Assassin + Mournful only, as Upraise is
    ("kitana", "pFuncFanLiftEX"): ("d,b,1+bl", False),  # Uplift
    ("kitana", "pFuncParry"): ("d,b,4", False),         # KT_Parry_TRAIT2: Princess Parry
    ("kitana", "pFuncAirStop"): ("d,b,2", "u"),         # Air Float (KT_AirFloat; the game's gComAirStopFromJU/JF/JB)
    ("kitana", "pFuncAirStopFromJF"): ("d,b,2", "u+f"),
    ("kitana", "pFuncAirStopFromJB"): ("d,b,2", "u+b"),
    ("kunglao", "pFuncTeleportStrongStrike"): ("2", False),   # KL_Punch, the overhead teleport follow-up (11 of 11 asked overhead): Hammer Punch, BP
    ("kunglao", "pFuncTeleportStrongStrikeEarly"): ("2", False),
    ("ermac", "pFuncTeleSlam"): ("d,b,1", False),       # ER_TeleSlam (Master of Souls + Spectral), the default special left: Force Lift
    ("ermac", "pFuncTeleSlamEX"): ("d,b,1+bl", False),  # Tele-Lift
}


def fn_input(character: str, variation: str | None, func: str) -> tuple[str, bool | str] | None:
    """The special a recorded script function most likely is: (input, air);
    air is False, True (out of a forward jump) or the jump to use ('u+b')."""
    base = re.match(r"char_([a-z]+)_", character)
    if base and (base.group(1), func) in FN_OVERRIDES:
        return FN_OVERRIDES[(base.group(1), func)]
    words = _words(func)
    air = "air" in words
    words.discard("air")
    best, score = None, 0.0
    for m in (movedata.info(character) or {}).get("moves", []):
        if m.get("section") != "Special Moves" or not m.get("input"):
            continue
        var = m.get("variations") or ["all"]
        if variation and "all" not in var and variation not in var:
            continue
        kw = _words(m["key"])
        kw.discard("air")
        s = _similar(words, kw)
        if s > score:
            best, score = m, s
    if best is None or score < 0.5:
        return None
    inp = best["input"]
    if "EX" in func and "+bl" not in inp:
        inp += "+bl"
    if "EX" not in func and "EX" not in best["key"] and inp.endswith("+bl"):
        inp = inp[:-3]          # the table lists some plain specials with the EX input (Fan Toss)
    return inp, air


def build_macros(character: str, variation: str | None, names: list[str]) -> list[Macro | None]:
    """One playable Macro (or None) per model choice, in the model's order."""
    have = {m.name: m for m in action_set(character, variation)}
    out: list[Macro | None] = []
    for n in names:
        m = None
        if n in have:
            m = have[n]
        elif n == "run":
            m = route("run", "run8")
        elif n.startswith("sp:"):
            m = Macro(n, special_steps(n[3:]))
        elif re.fullmatch(r"j[1-4]", n):
            m = route(n, f"jf w12 {n} r60")
        elif n.startswith("fn:"):
            got = fn_input(character, variation, n[3:])
            if got is not None:
                inp, air = got
                lead = ()
                if air:
                    jump = air if isinstance(air, str) else "u+f"   # which jump it comes out of
                    dirs = "+".join(t for t in inp.split("+") if t in DIRS)
                    if dirs and "," not in inp:
                        # 12-04 night: a one-press air special (Sonya's Air
                        # Strike, d+th) holds its direction 2 frames before
                        # the button: pressed on one frame the game took the
                        # throw alone (the clone's 'fn:pFuncAirStrikes' came
                        # out as pFuncAirThrow: 77 in 32 game min, 3 real Air
                        # Strikes). Pressed 17 frames after the jump input
                        # (~15 rows after leaving the ground), like the
                        # online Sonya (median 16, p10 9, p90 27).
                        lead = (step(jump, 3), step("n", 12), step(dirs, 2))
                    else:
                        lead = (step(jump, 3), step("n", 8))
                m = Macro(n, lead + special_steps(inp))
        elif STRING.fullmatch(n):
            m = string_macro(n)
        out.append(m)
    return out


class Clone:
    """The model: normalise, two ReLU layers, one logit per choice."""

    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=False)
        self.mu, self.sd = z["mu"].astype(np.float64), z["sd"].astype(np.float64)
        self.names = [str(n) for n in z["names"]]
        self.layers = [(z[f"w{i}.weight"].astype(np.float64), z[f"w{i}.bias"].astype(np.float64))
                       for i in (0, 2, 4)]
        self.obs_size = self.mu.shape[0]

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = (np.asarray(obs, dtype=np.float64) - self.mu) / self.sd
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        return x


class PeopleBreaker:
    """Env.want_break for the clone: per combo it may break (2 bars, full
    stamina: Env.can_break), decides once whether it will (p) and after how
    much of the combo (a depth drawn from the online breaks)."""

    def __init__(self, env, depths: list[float], p: float = 0.89, seed: int = 0):
        import random
        self.env, self.depths, self.p = env, list(depths) or [0.06], p
        self.rng = random.Random(seed)
        self.plan = None          # (will break, at depth) for the combo it is in
        self.fired = False
        self.breaks = 0           # combos it went for a break in

    def __call__(self) -> bool:
        env = self.env
        if env.combo_taken <= 0:
            self.plan, self.fired = None, False   # out of the combo: the next one decides afresh
            return False
        if not env.can_break():
            return False          # (after the break the meter and stamina are gone)
        if self.plan is None:
            self.plan = (self.rng.random() < self.p, self.rng.choice(self.depths))
        go, at = self.plan
        if go and env.combo_taken >= at - 1e-9:
            # held from here on: forward + block must be down when the next hit lands
            self.breaks += not self.fired
            self.fired = True
            return True
        return False


BREAKS = ROOT / "data" / "online_breaks.json"


class CloneBot:
    """Bot interface for mkx.runner.run_bot: samples the model's choice
    among what can be played."""

    def __init__(self, clone: Clone, macros: list[Macro | None], temperature: float = 1.0,
                 seed: int = 0):
        self.clone = clone
        filler = next(m for m in macros if m is not None and m.name == "wait")
        self.macros = [m if m is not None else filler for m in macros]
        self.ok = np.array([m is not None and n != "busy" for m, n in zip(macros, clone.names)])
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.picks: Counter = Counter()

    def act(self, env) -> int:
        z = self.clone.logits(env.obs()) / max(self.temperature, 1e-3)
        z = np.where(self.ok, z, -np.inf)
        p = np.exp(z - z.max())
        p /= p.sum()
        a = int(self.rng.choice(len(p), p=p))
        self.picks[self.clone.names[a]] += 1
        return a


def model_meta(path: Path) -> tuple[str, str | None]:
    """'char_predator_a_Hish-Qu-Ten.npz' -> ('char_predator_a', 'Hish-Qu-Ten')"""
    m = re.fullmatch(r"(char_[a-z]+_[a-z])_(.+)", path.stem)
    if not m:
        raise SystemExit(f"{path.name}: cannot tell the character from the name")
    var = m.group(2).replace("_", " ")
    return m.group(1), (None if var == "?" else var)


def check() -> None:
    """No game: what share of each player's recorded (non-busy) choices, and
    of the model's probability on their test states, can be played."""
    from mkx.dataset import RunLoader
    runs = sorted((ROOT / "data" / "opponent_runs").glob("*_opp"))
    for path in sorted((ROOT / "data" / "p2_models").glob("*.npz")):
        char, var = model_meta(path)
        clone = Clone(path)
        macros = build_macros(char, var, clone.names)
        bot = CloneBot(clone, macros)
        recorded, playable, mass, n_obs = 0, 0, 0.0, 0
        for d in runs:
            meta = json.loads((d / "meta.json").read_text())
            if meta["me"][:-1] + "a" != char or (meta.get("variation") or None) != var:
                continue
            b = RunLoader(d, macros=clone.names).poll()
            if b is None:
                continue
            for o, a in zip(b["obs"], b["action"]):
                if clone.names[a] == "busy":
                    continue
                recorded += 1
                playable += bool(bot.ok[a])
                z = clone.logits(o)
                p = np.exp(z - z.max())
                p /= p.sum()
                mass += float(p[bot.ok].sum() / max(p.sum() - p[clone.names.index("busy")]
                                                    if "busy" in clone.names else p.sum(), 1e-9))
                n_obs += 1
        unplayable = [n for n, m in zip(clone.names, macros) if m is None and n != "busy"]
        fns = {n: fn_input(char, var, n[3:]) for n in clone.names if n.startswith("fn:")}
        print(f"{char} ({var}): {len(clone.names)} choices, recorded choices playable "
              f"{playable / max(recorded, 1):.0%} of {recorded}, model probability on playable "
              f"{mass / max(n_obs, 1):.0%}")
        print(f"   not playable: {unplayable[:14]}")
        print(f"   fn: -> {[(k[3:], v) for k, v in fns.items()][:12]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--slot", type=int, default=-1)
    ap.add_argument("--model", default="")
    ap.add_argument("--delay", type=int, default=10, help="frames late it sees the bot (people react late)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--sim-delay", type=int, default=0, help="its inputs reach the game this many frames late")
    ap.add_argument("--minutes", type=float, default=0.0, help="game minutes, then stop (0 = until STOP)")
    ap.add_argument("--stop-file", default=str(STOP))
    ap.add_argument("--report", type=float, default=60.0, help="game seconds between lines")
    ap.add_argument("--no-block-on-reaction", dest="block_on_reaction", action="store_false",
                    help="passive moves never block (default: they block an attack it sees starting, "
                         "--delay frames late, like a person holding back; 12-04 19:10: without it the "
                         "Kitana clone took ~2 bars a minute and dealt 0.4)")
    ap.add_argument("--breaker-p", type=float, default=0.89,
                    help="chance it breaks a combo it can break (2 bars, full stamina), at a depth drawn "
                         "from the online breaks; 0 = never (12-06: people broke 89%% of those)")
    ap.add_argument("--check", action="store_true", help="no game: what each model can play")
    a = ap.parse_args()
    if a.check:
        check()
        return
    from mkx.env import Env, NoFight
    from mkx.hookpad import HookPad, block_name
    from mkx.mem import Process
    from mkx.pad import DelayedPad
    from mkx.runner import run_bot
    from mkx.state import StateReader

    path = Path(a.model)
    char, var = model_meta(path)
    clone = Clone(path)
    macros = build_macros(char, var, clone.names)
    bot = CloneBot(clone, macros, a.temperature, seed=int(time.time()))
    print(f"clone of {char} ({var}): {int(bot.ok.sum())} of {len(macros)} choices playable", flush=True)
    proc = Process.attach(pid=a.pid) if a.pid else Process.attach()
    reader = StateReader(proc)
    pad = HookPad(a.slot, name=block_name(a.slot) + "_p2")
    if a.sim_delay > 0:
        pad = DelayedPad(pad, a.sim_delay)
    stop_file = Path(a.stop_file)
    t_end = a.minutes * 60.0 if a.minutes > 0 else float("inf")
    played = 0.0
    env = None
    try:
        while played < t_end and not stop_file.exists():
            s = reader.read()
            if s is None:
                time.sleep(0.5)
                continue
            if s.p2.name[:-1] != char[:-1]:
                print(f"P2 is {s.p2.name}, not {char}: waiting", flush=True)
                time.sleep(2.0)
                continue
            env = Env(reader, pad, me=1, n_actions=len(macros), reaction_delay=a.delay,
                      stall_seconds=0.25, stall_timeout=0.0, auto_unpause=False,
                      extra_features=False, opp_trait=reader.trait(0), projectile_guard=False)
            if env.obs_size != clone.obs_size:
                raise SystemExit(f"features {env.obs_size} != the model's {clone.obs_size}")
            if not a.block_on_reaction:
                env.REFLEX_RANGE = 0.0      # no blocking in passive moves unless picked
            if a.breaker_p > 0:
                env.want_break = PeopleBreaker(env, json.loads(BREAKS.read_text())["taken"], a.breaker_p,
                                               seed=int(time.time()))
            else:
                env.breaker = False
            try:
                t = run_bot(env, bot, min(a.report, t_end - played), report_every=1e9,
                            stop=lambda: stop_file.exists())
            except NoFight:
                time.sleep(0.5)
                continue
            played += t.frames / 60.0
            top = ", ".join(f"{k} {v}" for k, v in bot.picks.most_common(6))
            brk = getattr(env.want_break, "breaks", None)
            print(f"[{time.strftime('%H:%M:%S')}] {played / 60:5.1f} game min: dealt {t.dealt:.2f} "
                  f"taken {t.taken:.2f} | missed frames {env.missed} | breakers {env.breakers}"
                  f"{'' if brk is None else f' (went for {brk})'} | picks {sum(bot.picks.values())}: {top}",
                  flush=True)
    finally:
        pad.release()


if __name__ == "__main__":
    main()

"""Put a bot on a virtual controller and let it fight.

    python play.py                          trained network as player 1
    python play.py --player 2 --delay 12    as player 2, human-speed reactions
    python play.py --bot rule               the hand-written bot
    python play.py --bot random

Start this with the game running, then load any fight. The bot only presses
buttons while a fight is going; in menus the controller is yours through the
keyboard, so you can move its cursor and pick its character:

    numpad 8/2/4/6 (or F7/F6/F5/F8)   d-pad
    numpad 0 (or F9)   A / confirm     numpad . (or F10)   B / back
    numpad 5 (or F11)  Start

Holding any of those during a fight also takes the controller from the bot.
Stop with Ctrl+C or by creating a file named STOP in this folder.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import time
from pathlib import Path

from mkx.actions import action_set
from mkx.bots import PolicyBot, RandomBot, RuleBot
from mkx.env import Env, NoFight
from mkx.mem import GameNotRunning, Process
from mkx.pad import Btn, Dir, Pad
from mkx.policy import QPolicy
from mkx.runner import Recorder, Tally
from mkx.state import GameState, StateReader

ROOT = Path(__file__).resolve().parent
STOP = ROOT / "STOP"
_user32 = ctypes.windll.user32

# virtual-key code -> what it presses on the bot's controller
KEYS: dict[int, Dir | Btn] = {
    0x68: Dir.UP, 0x62: Dir.DOWN, 0x64: Dir.LEFT, 0x66: Dir.RIGHT,    # numpad 8 2 4 6
    0x60: Btn.FK, 0x6E: Btn.BK, 0x65: Btn.START,                      # numpad 0 . 5
    0x76: Dir.UP, 0x75: Dir.DOWN, 0x74: Dir.LEFT, 0x77: Dir.RIGHT,    # F7 F6 F5 F8
    0x78: Btn.FK, 0x79: Btn.BK, 0x7A: Btn.START,                      # F9 F10 F11
}


def keyboard_override() -> tuple[Dir, Btn] | None:
    d, b = Dir.NONE, Btn.NONE
    for vk, what in KEYS.items():
        if _user32.GetAsyncKeyState(vk) & 0x8000:
            if isinstance(what, Dir):
                d |= what
            else:
                b |= what
    return (d, b) if (d or b) else None


def fighting(s: GameState | None) -> bool:
    """A fight is on screen (not character select or a loading screen, where
    the fighters exist but stand at the origin)."""
    return s is not None and abs(s.p1.y) + abs(s.p2.y) > 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bot", default="policy", choices=("policy", "rule", "random"))
    ap.add_argument("--player", type=int, default=1, choices=(1, 2))
    ap.add_argument("--weights", default="weights/latest.npz")
    ap.add_argument("--delay", type=int, default=0,
                    help="frames of delay on what the bot sees of the opponent "
                         "(12 = 200 ms, about a person)")
    ap.add_argument("--eps", type=float, default=0.0, help="share of random decisions")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this much fighting")
    ap.add_argument("--pad", default="x360", choices=("x360", "ds4"),
                    help="virtual controller type; ds4 when a real PlayStation "
                         "pad was player 1 (see mkx/pad.py)")
    ap.add_argument("--variation", default="",
                    help="the bot's variation, e.g. Ninjitsu (decides which kombos it has)")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--opponent", default="unknown", help="note for the record")
    args = ap.parse_args()

    try:
        proc = Process.attach()
    except GameNotRunning as e:
        raise SystemExit(f"{e}: start Mortal Kombat X first")
    reader = StateReader(proc)
    me = args.player - 1
    STOP.unlink(missing_ok=True)
    pad = Pad(args.pad)
    print(f"controller plugged in. Load a fight; the bot plays player {args.player}.",
          flush=True)

    env = bot = rec = None
    character = ""
    total = Tally()
    last_report = 0
    last_frame, last_change, resync = -1, 0.0, False
    try:
        while not STOP.exists():
            over = keyboard_override()
            if over is not None:
                pad.set(*over)
                resync = True
                time.sleep(1 / 120)
                continue
            s = reader.read()
            now = time.perf_counter()
            if s is not None and s.frame != last_frame:
                last_frame, last_change = s.frame, now
            if not fighting(s) or now - last_change > 0.1:
                # menus, loading, paused: hands off, keep watching the keyboard
                pad.release()
                resync = True
                time.sleep(1 / 120)
                continue
            mine = s.fighter(me)
            if env is None or mine.name != character:
                # new fight or new character: build the bot for it
                character = mine.name
                macros = action_set(character, args.variation or None)
                env = Env(reader, pad, me=me, n_actions=len(macros),
                          reaction_delay=args.delay, stall_timeout=0.5)
                if args.bot == "rule":
                    bot = RuleBot(macros)
                elif args.bot == "random":
                    bot = RandomBot(macros)
                else:
                    pol = QPolicy.load(ROOT / args.weights)
                    if pol.n_actions != len(macros) or pol.obs_size != env.obs_size:
                        raise SystemExit(
                            f"{args.weights} was trained for a different move list "
                            f"than {character} has; use --bot rule or retrain")
                    bot = PolicyBot(macros, pol, epsilon=args.eps)
                if not args.no_record:
                    if rec is not None:
                        rec.flush()
                    stamp = datetime.datetime.now().strftime("%m%d_%H%M%S")
                    rec = Recorder(ROOT / "data" / "runs" / f"{stamp}_play_{args.bot}", {
                        "bot": args.bot, "opp": args.opponent, "me": character,
                        "opp_char": s.fighter(1 - me).name,
                        "macros": [m.name for m in macros],
                        "reaction_delay": args.delay, "player": me, "eps": args.eps,
                        "variation": args.variation})
                resync = True
                print(f"fight: {character} (bot) vs {s.fighter(1 - me).name}", flush=True)
            try:
                if resync:
                    env.sync()
                    resync = False
                obs = env.obs()
                a = bot.act(env)
                out = env.run(bot.macros[a], a, on_frame=rec.frame if rec else None)
            except NoFight:
                resync = True
                continue
            if rec is not None:
                rec.decision(obs, a, out)
            total.add(out)
            if total.frames - last_report >= 1800:
                last_report = total.frames
                print(f"  {total.line()}  missed {env.missed}", flush=True)
            if args.minutes and total.frames >= args.minutes * 3600:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            rec.flush()
        pad.close()
    print(f"total: {total.line()}", flush=True)


if __name__ == "__main__":
    main()

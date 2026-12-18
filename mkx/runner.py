"""Run a bot in the live fight and keep a record of everything it saw and did.

Records go to data/runs/<run>/chunk_NNNN.npz:
    per decision: obs, action, reward, dealt, taken, frames, ko, frame
    per frame:    frame, both fighters' raw numbers, the pad state we sent
The per-frame raw numbers are kept so observations can be rebuilt later if
the feature design changes.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bots import Bot
from .env import Env, Outcome
from .memory import sides
from .state import GameState

RAW_COLS = ("life", "meter", "stamina", "y", "z", "action", "flags", "phase")


RAW_TAIL = ("move_hash", "block_req")   # 12-04: per fighter, after the pad columns
RAW_BLOCK = ("can_block",)              # 12-06: per fighter, after RAW_TAIL
RAW_CLONE = ("clone_y",)                # 12-10: per fighter, after RAW_BLOCK (Fighter.clone_y)
RAW_PAD = ("pad_word",)                 # 12-12: per fighter, after RAW_CLONE (Fighter.pad_word)


def raw_row(s: GameState, pad_dir: int, pad_btn: int) -> list[float]:
    """frame, p1 RAW_COLS, p2 RAW_COLS, pad_dir, pad_btn, then (12-04 on)
    p1 move_hash, p1 block_req, p2 move_hash, p2 block_req: 23 columns
    (older runs have 19), then (12-06 on) p1 can_block, p2 can_block (1 / 0,
    -1 = not read): 25 columns, then (12-10 on) p1 clone_y, p2 clone_y (where
    Sub-Zero's ice clone stands, NaN = none out or not read): 27 columns,
    then (12-12 on) p1 pad_word, p2 pad_word (what each player is pressing,
    the word of its input record, decoded by mkx/inputs.py; -1 = not read):
    29 columns. float64 holds the u32 hash and words exactly."""
    row = [float(s.frame)]
    for f in (s.p1, s.p2):
        row += [f.life, f.meter, f.stamina, f.y, f.z, float(f.action),
                float(f.flags), float(f.phase)]
    row += [float(pad_dir), float(pad_btn)]
    for f in (s.p1, s.p2):
        row += [float(f.move_hash), float(f.block_req)]
    for f in (s.p1, s.p2):
        cb = getattr(f, "can_block", None)
        row.append(-1.0 if cb is None else float(bool(cb)))
    for f in (s.p1, s.p2):
        c = getattr(f, "clone_y", None)
        row.append(float("nan") if c is None else float(c))
    for f in (s.p1, s.p2):
        w = getattr(f, "pad_word", None)
        row.append(-1.0 if w is None else float(w))
    return row


class Recorder:
    def __init__(self, run_dir: Path, meta: dict, chunk: int = 300):
        # a chunk is written every `chunk` decisions (~30 s of play), which is
        # how soon the learner gets to see new experience
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))
        self.chunk = chunk
        self.n_chunks = len(list(self.dir.glob("chunk_*.npz")))
        self._dec: dict[str, list] = {k: [] for k in (
            "obs", "action", "reward", "dealt", "taken", "frames", "ko", "frame", "prob")}
        self._raw: list[list[float]] = []
        # the env's press log of the same frames (Env.press_log, 12-05)
        self.presses: list[tuple] = []

    def frame(self, s: GameState, pad_dir: int, pad_btn: int) -> None:
        self._raw.append(raw_row(s, pad_dir, pad_btn))

    def decision(self, obs: np.ndarray, action: int, out: Outcome, prob: float = float("nan")) -> None:
        """prob: the probability the bot's policy gave this pick (12-12, brain v2's
        probability picks; 1 for a best-move pick, nan when not the policy's: random,
        a person's, before a net loaded)"""
        d = self._dec
        d["prob"].append(prob)
        d["obs"].append(obs)
        d["action"].append(action)
        d["reward"].append(out.reward)
        d["dealt"].append(out.dealt)
        d["taken"].append(out.taken)
        d["frames"].append(out.frames)
        d["ko"].append(out.ko)
        d["frame"].append(out.state.frame)
        if len(d["action"]) >= self.chunk:
            self.flush()

    def flush(self) -> None:
        d = self._dec
        if not d["action"]:
            return
        path = self.dir / f"chunk_{self.n_chunks:04d}.npz"
        np.savez_compressed(
            path,
            obs=np.asarray(d["obs"], dtype=np.float32),
            action=np.asarray(d["action"], dtype=np.int16),
            reward=np.asarray(d["reward"], dtype=np.float32),
            dealt=np.asarray(d["dealt"], dtype=np.float32),
            taken=np.asarray(d["taken"], dtype=np.float32),
            frames=np.asarray(d["frames"], dtype=np.int16),
            ko=np.asarray(d["ko"], dtype=np.int8),
            frame=np.asarray(d["frame"], dtype=np.int64),
            prob=np.asarray(d["prob"], dtype=np.float32),
            raw=np.asarray(self._raw, dtype=np.float64),   # flags need > 24 bits
            presses=np.asarray(json.dumps(self.presses)),
        )
        self.n_chunks += 1
        for v in d.values():
            v.clear()
        self._raw.clear()
        self.presses.clear()


@dataclass
class Tally:
    decisions: int = 0
    frames: int = 0
    dealt: float = 0.0
    taken: float = 0.0
    kos: int = 0
    deaths: int = 0
    # the decisions a person played (tools/takeover.py), already in the above
    person: int = 0
    person_frames: int = 0
    person_dealt: float = 0.0
    person_taken: float = 0.0
    t0: float = field(default_factory=time.perf_counter)

    def add(self, out: Outcome) -> None:
        self.decisions += 1
        self.frames += out.frames
        self.dealt += out.dealt
        self.taken += out.taken
        self.kos += out.ko == 1
        self.deaths += out.ko == -1

    def add_person(self, out: Outcome) -> None:
        self.person += 1
        self.person_frames += out.frames
        self.person_dealt += out.dealt
        self.person_taken += out.taken

    def line(self) -> str:
        mins = max(self.frames / 3600.0, 1e-9)
        return (f"{self.frames / 60:6.1f} s  dealt {self.dealt:6.2f} taken {self.taken:6.2f} "
                f"bars  ({self.dealt / mins:5.2f} vs {self.taken / mins:5.2f} per min)  "
                f"KOs {self.kos}-{self.deaths}")


def run_bot(env: Env, bot: Bot, seconds: float, recorder: Recorder | None = None,
            report_every: float = 30.0, on_decision=None, stop=None, human=None,
            tally: Tally | None = None, before_pick=None) -> Tally:
    """Let `bot` play for `seconds` of game time. Returns the totals.

    human: optional callable, True while a person has the controller
    (mkx/takeover.py). Then the bot waits instead of choosing, and every
    decision that a person played any frame of is recorded as action
    len(macros), which the run's meta must name ("human_control"), so the
    learner skips it and stops multi-step returns there.

    tally: a fresh Tally to add the totals to, so the caller still has them
    when the fight ends inside (NoFight): online every train.py run ends that
    way (train.py --fight-stats).

    before_pick: optional callable, run before each of the bot's own picks
    (not while a person has the controller); True means it pressed the pad
    itself (12-09: train.py's intro side probe), so the env resyncs."""
    env.sync()
    # the first decision waits until the bot can act, as every later one does
    # (12-05, Env.start_wait; stand-in envs in the tests have none)
    if hasattr(env, "start_wait"):
        env.start_wait()
    tally = Tally() if tally is None else tally
    window = Tally()
    macros = bot.macros
    end_frames = max(1, round(seconds * 60))     # never 0: see train.py's loop
    next_report = report_every * 60
    pad = env.pad
    human_index = len(macros)
    wait_index = next((i for i, m in enumerate(macros) if m.name == "wait"), 0)
    try:
        while tally.frames < end_frames and not (stop and stop()):
            if before_pick is not None and not (human is not None and human()) and before_pick():
                env.sync()                        # it pressed: forget the frames before it
                if stop and stop():
                    break
            obs = env.obs()
            took = [False]
            if human is not None and human():
                a, took[0] = wait_index, True    # the hook passes the person's pad through
            else:
                a = bot.act(env)
            # in-fight adaptation (mkx/adapt.py): every pick of the bot's and every frame
            ad = getattr(bot, "adapt", None)
            picked = ad.pick(macros[a].name) if ad is not None and not took[0] else None
            on_frame = recorder.frame if recorder else None
            if human is not None:
                def on_frame(s, d, b, _rec=on_frame):
                    if not took[0] and human():
                        took[0] = True
                    if _rec is not None:
                        _rec(s, d, b)
            if ad is not None:
                def on_frame(s, d, b, _f=on_frame, _ad=ad):
                    # the state the bot saw (12-08 --hide-frames: on_frame gets the true one)
                    _ad.frame(*env.fighters())
                    if _f is not None:
                        _f(s, d, b)
            mem = getattr(bot, "memory", None)       # 12-11: what this fight has shown (mkx/memory.py)
            if mem is not None:
                def on_frame(s, d, b, _f=on_frame, _mem=mem):
                    _mem.frame(*sides(raw_row(s, 0, 0), env.me))
                    if _f is not None:
                        _f(s, d, b)
            out = env.run(macros[a], a, on_frame=on_frame)
            if took[0] and picked is not None:
                ad.cancel(picked)                 # a person played part of it: not the bot's pick
            log = getattr(env, "press_log", None)     # stand-in envs (tests) have none
            if log:
                if recorder is not None:
                    recorder.presses.extend(log)
                log.clear()
            if recorder is not None:
                recorder.decision(obs, human_index if took[0] else a, out,
                                  prob=float("nan") if took[0] else float(getattr(bot, "last_prob", float("nan"))))
            tally.add(out)
            if took[0]:
                tally.add_person(out)
            window.add(out)
            if on_decision is not None:
                on_decision(obs, a, out, env)
            if tally.frames >= next_report:
                print(f"  [{bot.__class__.__name__}] {window.line()}  missed {env.missed}",
                      flush=True)
                window = Tally()
                next_report += report_every * 60
    finally:
        pad.release()
        if recorder is not None:
            recorder.flush()
    return tally


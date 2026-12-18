"""Train on several game copies at once: one train.py per copy, each driving
its copy's hooked pad, with the copies sped up and drawing 1 frame in N.
Run the learner next to it as usual (python -m mkx.learner ..., or Hamilton).

    python tools/train_copies.py --copies 5436:1 11464:2:cmd --speed 8 --draw 20 \\
        --opponents char_subzero_a:Grandmaster char_scorpion_a:Hellfire --difficulty 3 \\
        -- --weights weights/hellfire_v2r/final_1218.npz --variation Hellfire

--copies PID:SLOT[:cmd]  `cmd` = the copy's clock was loaded by the launcher
(--native-clock, commands in data/copies/<pid>.cmd); otherwise by
tools/attach_clock.py (data/copies/<pid>.clock). Drawing is set through
tools/draw_throttle.py (data/copies/<pid>.draw); a copy given here without one
gets it attached at the start (12-07: two copies started by hand ran without it
for 12 minutes, drawing every frame).
Everything after `--` goes to each train.py. Speed and drawing go back to
1 / every frame when it ends (Ctrl+C or a STOP file stops every copy).

Varied opponents (12-03): --opponents gives a list of P2 fighters
(character[:variation]); each copy plays --block-minutes of game time against
one, then jumps its Practice fight (tools/jump_to_practice.py, AI at
--difficulty: 0 VeryEasy .. 3 Hard, 4 VeryHard, the order of the game's own
names) to the next, until --total-minutes. Copies start at different places
in the list. Each block is its own train.py run. An entry may end in @D to set
its own AI level (12-03 afternoon, Hard and Very Hard mixed):
    --opponents char_scorpion_a:Hellfire@3 char_subzero_a:Grandmaster@3 \\
                char_scorpion_a:Hellfire@4 char_subzero_a:Grandmaster@4
@clone instead of a level (12-04 night): P2 is played by a model of the
online players (data/p2_models/<character>_<Variation>.npz, tools/p2_clone.py)
on the copy's second pad. The copies need launch_copy.py --p2-pad (relaunches
add it when any entry is a clone); the jump sets the dummy to "second
controller" and binds P2 to that pad:
    --opponents char_kitana_a:Assassin@clone char_aztec_a:War_God@clone

Watchdog (12-03, after copy B's bot stood idle for 13 minutes and copy C froze
when its launcher died): every train.py writes a heartbeat
(data/copies/<pid>.beat). While a block plays, each copy is checked every
2 s, and repaired:
  * the trainer makes no decision for 20 s (45 s at the start)  -> restart the block
  * the game's frame counter stops for 30 s, the game process or its launcher
    (the hooks' host) is gone                                    -> relaunch the copy
  * the fight is dead: both fighters at y 0 for 10 s (12-06: two copies came
    up with nobody in the world and the clock running; a jump that ends
    like that now fails too, jump_to_practice.fight_alive) -> relaunch the copy
  * the fight does no damage: none dealt or taken in the block's first 30 game
    seconds (12-07: a copy started from the attract demo had damage off and
    trained 67 minutes on reward 0; in 4,145 normal runs the first damage came
    within 249 frames, ~4 game seconds)                          -> relaunch the copy
  * a jump reports the pad unbound, or in 30 s the bot holds block for 500+
    frames and its fighter never blocks                          -> re-bind the pad
    (bound, ~10% of held frames show a block, never when not held. The input
    records cannot tell: in these copies record 0 follows the pad device and
    record 4 shows presses with the bot frozen, likely the player-2 AI's)
  * a block that ends short of its game time                     -> play it again
Three failures in a row on a copy also relaunch it (new pid; its drawing
control is attached again). A dead fight (a jump that reports one, or the
watchdog's) is captured first: tools/hang_capture.py writes the copy's picture,
stacks, named objects and loader globals to data/copies/hangs/ (12-07: the
loading-screen hang, cause not found). Every event and a status table every minute go to
the console and data/copies/watchdog.log.

Exams (12-07, the per-matchup check): --exam-every HOURS --exam-slots 2,3
makes those copies stop their rotation every HOURS of wall time, counted from
the copy's last exam (its newest frozen net below, so a restarted controller
keeps the rhythm; with none yet, HOURS from the start; at the start with
--exam-now), and play the net they train with, frozen for the exam
(a copy in data/net_snaps/exam_<name>_s<slot>_<stamp>.npz), with no
exploration against every opponent of --exam-file (data/exam/matchups.json)
for --exam-minutes of game time each. Each block is a run named <name>_exam;
tools/analysis/exam_report.py compares the exams per matchup over time, to
see a matchup being forgotten. Exam blocks do not count toward
--total-minutes or move the rotation; a block that fails is tried once more,
then left out. The learners train on the exam runs like any other.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import fridatmp  # noqa: E402
from mkx.cmdfile import put  # noqa: E402  (atomic: a copy's launcher once crashed deleting a file mid-write)
from mkx.mem import Process  # noqa: E402
from mkx.state import StateReader  # noqa: E402

COPIES = ROOT / "data" / "copies"
STOP = ROOT / "STOP"
LOG = COPIES / "watchdog.log"
PY = sys.executable
FRIDA_PY = r"C:\Program Files\Python312\python.exe"     # the Python with frida (launcher, jumps, drawing)
if not os.path.exists(FRIDA_PY):
    FRIDA_PY = sys.executable           # Hamilton: one Windows Python in the Proton prefix (docs/HEADLESS_HAMILTON.md)
LAUNCH = ["--options", "data/options_training.ini", "--offline", "--native-clock",
          "--game-args=-nostartupmovies"] + os.environ.get("MKX_LAUNCH_EXTRA", "").split()   # Hamilton: --net-cache
ME = "char_scorpion_a:Hellfire"
MODELS = ROOT / "data" / "p2_models"
PERSONS = ROOT / "data" / "persons"
EXAM_FILE = ROOT / "data" / "exam" / "matchups.json"
SNAPS = ROOT / "data" / "net_snaps"
P2PAD = False                           # relaunch with a P2 pad (set when an opponent is a clone)
NO_RELAUNCH = False                     # --no-relaunch: a dead copy is closed and left dead (12-10)

_log_lock = threading.Lock()
_relaunch_lock = threading.Lock()       # one copy starting at a time


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with _log_lock:
        print(line, flush=True)
        with open(LOG, "a") as f:
            f.write(line + "\n")


def parse(spec: str) -> tuple[int, int, bool]:
    parts = spec.split(":")
    return int(parts[0]), int(parts[1]), len(parts) > 2 and parts[2] == "cmd"


LEVELS = ["VeryEasy", "Easy", "Medium", "Hard", "VeryHard"]


def split_opp(opp: str, default: int) -> tuple[str, int]:
    """'char_scorpion_a:Hellfire@4' -> ('char_scorpion_a:Hellfire', 4); no @ -> the default level;
    '@clone' -> level -1 (P2 played by a model of the online players); '@person' -> level -2 (P2 replays
    what real opponents did in the same spot, mkx/person.py, inside the bot's process); '@partner' -> level -3
    (12-12, docs/PARTNERS.md: P2 played by a second train.py with --partner-weights, in step with the bot's)."""
    spec, at, d = opp.partition("@")
    if at and d == "partner":
        return spec, -3
    if at and d == "clone":
        return spec, -1
    if at and d == "person":
        return spec, -2
    if at and d == "torment":             # 12-16: P2 is the tormentor (mkx/torment.py, train.py --p2-torment on)
        return spec, -4
    if at and d == "zoner":               # 12-17: P2 is the zoner (mkx/zoner.py, train.py --p2-zoner on)
        return spec, -5
    return spec, (int(d) if at else default)


def person_file(spec: str) -> Path | None:
    """tools/build_person_db.py's file for 'char_subzero_a:2'."""
    ch, _, var = spec.partition(":")
    m = re.match(r"^char_(.+?)(?:_[a-z0-9])?$", ch)
    f = PERSONS / f"{m.group(1)}_{var}.npz" if m else None
    return f if f is not None and f.exists() else None


def clone_model(spec: str) -> Path | None:
    """data/p2_models file for 'char_aztec_a:War_God' (variation by name, with _ or spaces, or number)."""
    from mkx import movedata
    ch, _, var = spec.partition(":")
    vs = (movedata.info(ch) or {}).get("variations", [])

    def norm(v: str) -> str:
        v = v.replace("_", " ").strip().lower()
        return next((x["name"].lower() for x in vs if v in (str(x["trait"]), x["name"].lower())), v)

    want = norm(var)
    return next((f for f in sorted(MODELS.glob(f"{ch}_*.npz")) if norm(f.stem[len(ch) + 1:]) == want), None)


class Copy:
    def __init__(self, pid: int, slot: int, via_cmd: bool):
        self.pid, self.slot, self.via_cmd = pid, slot, via_cmd
        self.opp = ""
        self.beat: dict = {}
        self.blocks = 0
        self.restarts = self.relaunches = self.rebinds = 0
        self.left_dead = False   # --no-relaunch: it died and was not started again
        self.state = "starting"
        self.results: list = []
        self.clone: subprocess.Popen | None = None     # the P2 clone of this block, if any
        self.p2_kind = "clone"   # ...or "partner" (12-12: a second train.py, --follow)
        self.last_jump = ""      # the last jump's output (its fighters as read back from the game)
        self.last_jump_err = ""  # and its error output ('dead fight: ...' comes there)

    @property
    def beat_path(self) -> Path:
        return COPIES / f"{self.pid}.beat"

    def set_speed(self, x: float) -> None:
        put(COPIES / f"{self.pid}.{'cmd' if self.via_cmd else 'clock'}", f"speed {x}\n")

    def set_draw(self, n: int) -> None:
        put(COPIES / f"{self.pid}.draw", f"every {n}\n")


def _cmdlines():
    for p in psutil.process_iter():
        try:
            cmd = p.cmdline()
        except (psutil.Error, OSError):  # under Wine (Hamilton) some system processes' raise WinError 87
            continue
        yield p, " ".join(cmd or [])


def game_alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).name().lower() == "mk10.exe"
    except psutil.Error:
        return False


def launcher_alive(slot: int) -> bool:
    return any("launch_copy.py" in cmd and f"--slot {slot} " in cmd + " " for _, cmd in _cmdlines())


def kill_tree(p: subprocess.Popen) -> None:
    """A venv's python.exe is a stub that runs the real interpreter as its
    child: kill the children too, or a stuck bot keeps pressing the pad."""
    try:
        parent = psutil.Process(p.pid)
        for ch in parent.children(recursive=True):
            try:
                ch.kill()
            except psutil.Error:
                pass
        parent.kill()
    except psutil.Error:
        pass
    p.wait()


def read_beat(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def frida_tool(args: list[str], log, timeout: float, err: list | None = None) -> tuple[bool, str]:
    """Run a Frida tool; (exit code 0, its output). The output also goes to the log;
    its error output is appended to ERR if given."""
    try:
        r = subprocess.run([FRIDA_PY, "-u", *args], cwd=ROOT, capture_output=True, text=True,
                           errors="replace", timeout=timeout)
        log.write(r.stdout + r.stderr)
        log.flush()
        if err is not None:
            err.append(r.stderr)
        return r.returncode == 0, r.stdout
    except subprocess.TimeoutExpired:
        log.write(f"timed out: {args[0]}\n")
        log.flush()
        return False, ""


BOUND = re.compile(r"'event': 'bind', 'ok': True")


def jump_opponent(c: Copy, spec: str, difficulty: int, log) -> tuple[bool, bool]:
    """Restart the copy's Practice fight with P2 = spec (P1 kept); difficulty -1:
    P2 on the second controller (a clone). (jumped, the pads bound afterwards)."""
    ch, _, var = spec.partition(":")
    log.write(f"== jump to {spec} ({'P2 pad' if difficulty < 0 else f'difficulty {difficulty}'})\n")
    log.flush()
    enemy = ["--enemy", "2", "--difficulty", "3"] if difficulty < 0 else ["--difficulty", str(difficulty)]
    err: list = []
    ok, out = frida_tool([str(ROOT / "tools" / "jump_to_practice.py"), "--pid", str(c.pid), "--p2", ch,
                          *enemy, "--check", "0"]
                         + (["--p2-var", var.replace("_", " ")] if var else []), log, 150, err)
    c.last_jump, c.last_jump_err = out, "".join(err)
    return ok, len(BOUND.findall(out)) >= (2 if difficulty < 0 else 1)


FIGHTERS = re.compile(r"'fighters': \[\[[^\]]*\], \['([^']+)', '([^']*)', -?\d+\]\]")


def loaded_p2(out: str) -> tuple[str, str] | None:
    """P2's (character, trait) as a jump read them back from the game, or None."""
    m = FIGHTERS.findall(out or "")
    return m[-1] if m else None


def recorded_trait(ch: str, trait: str) -> str:
    """A trait as train.py records it (meta opp_trait): Triborg's Cyber Sub-Zero loads
    under another fighter's trait (tools/jump_to_practice.py trait_name)."""
    return "trait_triborg4" if ch.startswith("char_triborg") and not trait.startswith("trait_triborg") else trait


def exam_trait(spec: str) -> str | None:
    """The opp_trait an exam spec 'char_x_a:N' should record (None: not a numbered spec)."""
    ch, _, n = spec.partition(":")
    m = re.match(r"^char_(.+?)(?:_[a-z0-9])?$", ch)
    return f"trait_{m.group(1)}{n}" if m and n.isdigit() else None


def rebind(c: Copy, log, p2: bool = False) -> bool:
    """Bind the bot's pad to player 1 again (and P2's pad to player 2); True if the game confirms it."""
    c.rebinds += 1
    log.write("== re-bind the pad\n")
    log.flush()
    ok, out = frida_tool([str(ROOT / "tools" / "jump_to_practice.py"), "--pid", str(c.pid), "--bind-only"]
                         + (["--enemy", "2"] if p2 else []), log, 60)
    return ok and len(BOUND.findall(out)) >= (2 if p2 else 1)


def start_clone(c: Copy, model: Path, mins: float, rest: list) -> subprocess.Popen:
    """tools/p2_clone.py on the copy's P2 pad until its stop file (data/copies/p2stop_<slot>)."""
    stop_file = COPIES / f"p2stop_{c.slot}"
    stop_file.unlink(missing_ok=True)
    delay = rest[rest.index("--sim-delay") + 1] if "--sim-delay" in rest else "0"
    log = open(COPIES / f"clone_slot{c.slot}.log", "a")
    log.write(f"== {time.strftime('%H:%M:%S')} clone {model.name} for {mins:g} game minutes\n")
    log.flush()
    return subprocess.Popen([PY, "-u", str(ROOT / "tools" / "p2_clone.py"), "--pid", str(c.pid),
                             "--slot", str(c.slot), "--model", str(model), "--stop-file", str(stop_file),
                             "--sim-delay", delay], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def start_partner(c: Copy, weights: Path, mins: float, rest: list, a) -> subprocess.Popen:
    """12-12 (docs/PARTNERS.md): train.py --follow on the copy's P2 pad, the main setup with its own net, recording
    to its own runs (<name>_x). It ends by itself a few seconds after the bot's train.py stops publishing frames."""
    log = open(COPIES / f"partner_slot{c.slot}.log", "a")
    log.write(f"== {time.strftime('%H:%M:%S')} partner {weights} for {mins:g} game minutes\n")
    log.flush()
    c.p2_kind = "partner"
    return subprocess.Popen([PY, "-u", str(ROOT / "train.py"), "--pid", str(c.pid), "--slot", str(c.slot),
                             "--name", f"{a.name}_x", *rest, "--weights", str(weights), "--meter-match", "0",
                             *a.partner_args.split(), "--follow", "--fight-stats",   # (its last phase is cut by the bot's end)
                             "--minutes", str(mins + 0.5), "--keep-stop",
                             "--opponent", f"partner of slot {c.slot}"],
                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def stop_clone(c: Copy) -> None:
    if c.clone is None:
        return
    if c.p2_kind == "partner":
        try:                             # it stops itself once the bot's frames stop (train.py --follow-timeout)
            c.clone.wait(timeout=30)
        except subprocess.TimeoutExpired:
            kill_tree(c.clone)
        c.clone, c.p2_kind = None, "clone"
        return
    stop_file = COPIES / f"p2stop_{c.slot}"
    stop_file.write_text("")
    try:
        c.clone.wait(timeout=15)
    except subprocess.TimeoutExpired:
        kill_tree(c.clone)
    stop_file.unlink(missing_ok=True)
    c.clone = None


def kill_copy(c: Copy) -> None:
    """The game first, then its launcher and drawing control (they end on detach anyway)."""
    try:
        psutil.Process(c.pid).kill()
    except psutil.Error:
        pass
    time.sleep(1.0)
    for p, cmd in _cmdlines():
        if (("launch_copy.py" in cmd and f"--slot {c.slot} " in cmd + " ")
                or ("draw_throttle.py" in cmd and f" {c.pid} " in cmd + " ")):
            try:
                p.kill()
            except psutil.Error:
                pass


def launched_pids(log_text: str) -> list[int]:
    """the game copies a launch log says it started: 'spawned: pid N' (printed the
    moment the game exists, 12-07) and 'copy started: pid N' (once Frida is in)"""
    return sorted({int(x) for x in re.findall(r"(?:spawned|copy started): pid (\d+)", log_text)})


def close_launched(log_text: str) -> list[int]:
    """close the game copies a failed launch started (12-07: on a full disk a launcher
    died between starting the game and logging 'copy started', and 11 copies piled
    up). Only processes named MK10.exe, in case a pid was reused. Returns those closed."""
    closed = []
    for pid in launched_pids(log_text):
        try:
            p = psutil.Process(pid)
            if p.name().lower() == "mk10.exe":
                p.kill()
                closed.append(pid)
        except psutil.Error:
            pass
    return closed


def throttle_alive(pid: int) -> bool:
    """Is a tools/draw_throttle.py attached to this game copy?"""
    return any("draw_throttle.py" in cmd and f" {pid} " in cmd + " " for _, cmd in _cmdlines())


def attach_draw(pid: int, wait_s: float = 30.0) -> bool:
    """Attach tools/draw_throttle.py (drawing every frame until set_draw) and wait for
    it to be in. True if it came in."""
    draw_log = COPIES / f"draw_{pid}.log"
    with open(draw_log, "w") as log:
        subprocess.Popen([FRIDA_PY, "-u", str(ROOT / "tools" / "draw_throttle.py"), str(pid), "1"],
                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if "'draw_throttle': 'in'" in draw_log.read_text(errors="replace"):
            return True
        time.sleep(1.0)
    return False


def attach_missing_draw(copies: list[Copy]) -> None:
    """Attach the drawing control to every copy given in --copies that has none (12-07:
    two copies started by hand drew every frame at ~140 f/s). A dead copy is left to the
    watchdog, whose relaunch attaches it."""
    for c in copies:
        if game_alive(c.pid) and not throttle_alive(c.pid):
            ok = attach_draw(c.pid)
            say(f"slot {c.slot} (pid {c.pid}): no drawing control was attached; " +
                ("attached it" if ok else f"attaching it FAILED (see draw_{c.pid}.log): this copy draws every frame"))


def capture_hang(c: Copy, label: str, why: str = "") -> None:
    """tools/hang_capture.py on the copy before it is relaunched (12-07)."""
    try:
        r = subprocess.run([FRIDA_PY, "-u", str(ROOT / "tools" / "hang_capture.py"), str(c.pid), label,
                            "--why", why[-4000:]], cwd=ROOT, capture_output=True, text=True,
                           errors="replace", timeout=150)
        lines = r.stdout.strip().splitlines()
        say(f"slot {c.slot} (pid {c.pid}): " + (lines[-1] if lines else
                                                f"hang capture: exit {r.returncode} {r.stderr.strip()[-300:]}"))
    except Exception as e:
        say(f"slot {c.slot} (pid {c.pid}): hang capture failed: {e!r}")


GAVE_UP = "giving up on this copy"     # tools/launch_copy.py, after a dead fight (two before 12-14)


def relaunch(c: Copy, opp: str) -> bool:
    """Start the slot's copy again (tools/launch_copy.py straight into Practice) and
    attach its drawing control. Updates c.pid."""
    if NO_RELAUNCH:
        # 12-10 (his online game next to one copy): a launch takes the foreground from his game twice for
        # 1-3.5 s, and MKX pauses when it loses the foreground. So the copy is closed (that frees its ~1.6 GB
        # of graphics memory and takes no focus) and left dead.
        kill_copy(c)
        c.state, c.left_dead = "dead", True
        say(f"slot {c.slot}: not relaunching (--no-relaunch); the copy (pid {c.pid}) is closed and left dead")
        return False
    with _relaunch_lock:
        old = c.pid
        c.state = "relaunching"
        kill_copy(c)
        say(f"slot {c.slot}: relaunching the copy (was pid {old})")
        log_path = COPIES / f"launch_slot{c.slot}.log"
        with open(log_path, "w") as log:
            lp = subprocess.Popen(
                [FRIDA_PY, "-u", str(ROOT / "tools" / "launch_copy.py"), *LAUNCH, "--slot", str(c.slot),
                 *(["--p2-pad"] if P2PAD else []), "--practice", f"{ME},{opp or ME}"],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        pid, t0 = None, time.time()
        while time.time() - t0 < 300 and lp.poll() is None:
            text = log_path.read_text(errors="replace")
            m = re.search(r"\[(\d+)\] in the fight", text)
            if m:
                pid = int(m.group(1))
                break
            if GAVE_UP in text:
                # 12-10: the launcher stays alive after two dead fights, so this waited
                # out the full 300 s; a dead launch is over in ~90 s (05:15-05:40: 5 dead
                # relaunches, 5 minutes each)
                break
            time.sleep(2.0)
        if pid is None:
            # close what this launch started: a copy left running with a dead fight
            # (12-06: no fighters in the world when the graphics card is full) holds
            # ~1 GB of graphics memory and makes the next launch fail too
            # (12-07: and one whose launcher died before 'copy started', see close_launched)
            close_launched(log_path.read_text(errors="replace"))
            try:
                lp.kill()
            except OSError:
                pass
            say(f"slot {c.slot}: the relaunch did not reach a fight (see {log_path.name})")
            c.state = "dead"
            return False
        c.pid = pid
        attach_draw(pid)
        c.relaunches += 1
        say(f"slot {c.slot}: copy back as pid {pid}")
        return True


NO_DAMAGE_FRAMES = 1800      # 30 game seconds of a block with no damage either way: damage is off


def no_damage(beat: dict, frames: int = NO_DAMAGE_FRAMES) -> bool:
    """The block has played FRAMES with no damage dealt or taken (train.py's heartbeat
    counts both from the block's start). 12-07: copy 7440, started from the attract
    demo, had no HUD and damage off (both lives full) for 67 minutes. In 4,145 normal
    runs (12-05..12-07) the first damage came within 249 frames of a run's start."""
    return (beat.get("played", 0) >= frames
            and abs(beat.get("dealt", 0.0)) + abs(beat.get("taken", 0.0)) < 1e-4)


def watch(c: Copy, p: subprocess.Popen, stop: threading.Event, a) -> str:
    """Wait for this block's train.py. 'ok' if it ends by itself, else why it was stopped."""
    def end(why: str) -> str:
        kill_tree(p)
        return why

    try:
        proc = Process.attach(pid=c.pid)
    except Exception:
        return end("the game process is gone")
    reader = StateReader(proc)
    t0 = time.time()
    last_dec, last_dec_t = -1, t0
    last_frame, last_frame_t = None, t0
    next_pad, pad_mark = t0 + 30, (0, 0)  # block presses vs the fighter blocking, 30 s windows (counters start at 0)
    rate_t, rate_f = t0 + 10, None       # frame rate over 20 s windows (lost speed commands)
    dead_since = None                    # both fighters at y 0: a fight with nobody in it (12-06)

    while p.poll() is None:
        time.sleep(2.0)
        if stop.is_set() or STOP.exists():
            continue                     # train.py sees STOP itself
        now = time.time()
        if not game_alive(c.pid):
            return end("the game process is gone")
        if not launcher_alive(c.slot):
            return end("its launcher (the hooks) is gone")
        if c.clone is not None and c.clone.poll() is not None:
            return end(f"the P2 {c.p2_kind} stopped (exit {c.clone.returncode}, see {c.p2_kind}_slot{c.slot}.log)")
        try:
            f = reader.frame()
        except Exception:
            f = None
        if f is not None and f != last_frame:
            last_frame, last_frame_t = f, now
        elif now - last_frame_t > 30:
            return end("the game stopped advancing for 30 s")
        try:
            s = reader.read()
        except Exception:
            s = None
        if s is not None and s.p1.y == 0.0 and s.p2.y == 0.0:
            dead_since = dead_since or now
            if now - dead_since >= 10:
                # 12-06: two copies ran 6 blocks like this (clock running, no
                # fighters in the world): every decision a no-op. Relaunch.
                return end("the game's fight is dead: both fighters at y 0 for 10 s (nobody in the world)")
        else:
            dead_since = None
        if f is not None and now >= rate_t:
            if rate_f is not None and a.speed >= 4 and (f - rate_f) / 20.0 < 150:
                say(f"slot {c.slot} (pid {c.pid}): only {(f - rate_f) / 20.0:.0f} frames/s, "
                    f"sending speed {a.speed:g} and drawing 1 in {a.draw} again")
                c.set_speed(a.speed)
                c.set_draw(a.draw)
            rate_t, rate_f = now + 20, f
        b = read_beat(c.beat_path)
        if b:
            c.beat = b
        dec = b.get("decisions", -1) if b and b.get("run") else -1
        if dec != last_dec:
            last_dec, last_dec_t = dec, now
        elif now - last_dec_t > (45 if dec <= 0 else 20):
            return end(f"the trainer made no decision for {now - last_dec_t:.0f} s")
        if b and b.get("run") and no_damage(b):
            return end(f"the game's fight does no damage: none dealt or taken in "
                       f"{b.get('played', 0) / 60:.0f} game seconds (damage off)")
        if now >= next_pad and "block_frames" in b:
            # the pad reaches the fighter: holding block makes it block (~10% of
            # held frames when bound, from 12-03's runs; never when it is not)
            mark = (b["block_frames"], b["blocking_frames"])
            if pad_mark is not None:
                held, blocked = mark[0] - pad_mark[0], mark[1] - pad_mark[1]
                if held >= 500 and blocked == 0:
                    return end(f"the bot held block for {held} frames and its fighter never blocked "
                               f"(pad not reaching player 1)")
            next_pad, pad_mark = now + 30, mark
    return "ok"


def ab_extra(a, i: int, opps: list, slot: int = 0) -> list:
    """--ab-args go to every other full opponent rotation of a copy (block i),
    so each opponent gets both settings; the block's meta records which.
    With --ab-slots they go to those slots in every block instead (12-04:
    two copies with, two without, at the same time)."""
    import shlex
    if not a.ab_args:
        return []
    if a.ab_slots:
        return shlex.split(a.ab_args) if str(slot) in a.ab_slots.split(",") else []
    if not ((i + int(getattr(a, "ab_offset", 0) or 0)) // max(len(opps), 1)) % 2:
        return []
    return shlex.split(a.ab_args)


def slot_extra(a, slot: int) -> list:
    """--slot-args for this slot (SLOT=ARGS entries)."""
    import shlex
    out = []
    for spec in getattr(a, "slot_args", []) or []:
        s, _, args = spec.partition("=")
        if s.strip() == str(slot):
            out += shlex.split(args)
    return out


def parse_arms(specs) -> list:
    """--arms NAME=ARGS entries -> [(name, [args])] in cycle order (12-08 tournament)."""
    import shlex
    out = []
    for spec in specs or []:
        name, sep, args = spec.partition("=")
        name = name.strip()
        if not sep or not name or not name.replace("_", "").isalnum():
            raise ValueError(f"--arms {spec!r}: NAME=ARGS (the args may be empty)")
        out.append((name, shlex.split(args)))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(f"--arms: a name repeats ({', '.join(names)})")
    if out and len(out) % 2:
        raise ValueError("--arms: an even number of arms (each block gives a pair of copies two of them)")
    return out


def arm_pairs(arms: list) -> list:
    """the cycle: (1st, 2nd), (3rd, 4th), ..., then the same pairs swapped, so each arm
    plays on both copies of a pair"""
    fwd = [(arms[j], arms[j + 1]) for j in range(0, len(arms), 2)]
    return fwd + [(y, x) for x, y in fwd]


def arm_for(a, k: int, i: int, opps: list):
    """(name, args) of the arm that copy k (its place in --copies) plays in block i, or
    None without --arms. The pair moves on after every full rotation of opponents, so
    every opponent meets every step of the cycle (with 6 opponents and 4 steps a step per
    block would give each opponent only two of them)."""
    arms = parse_arms(getattr(a, "arms", None))
    if not arms:
        return None
    pairs = arm_pairs(arms)
    return pairs[(i // max(len(opps), 1)) % len(pairs)][k % 2]


def arm_extra(a, k: int, i: int, opps: list) -> list:
    """train.py args of block i's arm for copy k: --arm-args, the arm's own, then
    --ab/--arm for meta (last, so an arm's --weights wins over the common one)."""
    import shlex
    arm = arm_for(a, k, i, opps)
    if arm is None:
        return []
    name, args = arm
    return [*shlex.split(a.arm_args), *args, "--ab", a.arms_name, "--arm", name]


def load_exam(path) -> list[str]:
    """the exam's opponents: a JSON file {"name": ..., "about": ..., "opponents":
    ["char_kitana_a:2", ...]} (specs as --opponents; no clones)"""
    d = json.loads(Path(path).read_text())
    opps = d.get("opponents") if isinstance(d, dict) else None
    if not isinstance(opps, list) or not opps or not all(isinstance(o, str) and o.strip() for o in opps):
        raise ValueError(f"{path}: needs a non-empty list \"opponents\" of opponent specs")
    for o in opps:
        if split_opp(o, 4)[1] < 0:
            raise ValueError(f"{path}: {o}: no clones in an exam")
    return opps


def last_exam(name: str, slot, snaps: Path | None = None, now: float | None = None) -> float | None:
    """when run NAME's copy in SLOT last started an exam (12-07), from the newest
    frozen net run_exam left, data/net_snaps/exam_<name>_s<slot>_<MMDD_HHMM>.npz
    (stamped as the exam starts); None if there is none. The stamp has no year:
    this year's, or last year's when this year's would be more than a day ahead."""
    snaps = SNAPS if snaps is None else Path(snaps)
    now = time.time() if now is None else now
    pat = re.compile(rf"exam_{re.escape(name)}_s{slot}_(\d\d)(\d\d)_(\d\d)(\d\d)\.npz")
    year, best = time.localtime(now).tm_year, None
    for f in (snaps.iterdir() if snaps.is_dir() else []):
        m = pat.fullmatch(f.name)
        if not m:
            continue
        mo, d, h, mi = map(int, m.groups())
        for y in (year, year - 1):
            try:
                t = datetime(y, mo, d, h, mi).timestamp()
            except ValueError:
                continue
            if t <= now + 86400:
                best = t if best is None else max(best, t)
                break
    return best


def exam_due(a, slot, now: float | None = None, snaps: Path | None = None) -> float:
    """when the copy in SLOT takes its next exam: now with --exam-now; otherwise
    --exam-every hours after its last exam started (last_exam), so a controller
    restarted by a chained run or a code update keeps the rhythm (12-07: it
    counted from its own start, and a restart pushed the exam back); with no
    exam yet, --exam-every hours from now. An exam cut short counts as taken."""
    now = time.time() if now is None else now
    if a.exam_now:
        return now
    last = last_exam(a.name, slot, snaps, now)
    return (now if last is None else last) + a.exam_every * 3600


def exam_plan(a, now: float | None = None, snaps: Path | None = None) -> str:
    """the startup line's next exams, e.g. 'slot 2 at 12-07 17:59 (12 h after its last, 12-07 05:59)'"""
    now = time.time() if now is None else now
    hm = lambda t: time.strftime("%m-%d %H:%M", time.localtime(t))  # noqa: E731
    out = []
    for s in a.exam_slots.split(","):
        due, last = exam_due(a, s, now, snaps), last_exam(a.name, s, snaps, now)
        why = ("--exam-now" if a.exam_now else "no exam yet" if last is None
               else f"{a.exam_every:g} h after its last, {hm(last)}")
        out.append(f"slot {s} {'now' if due <= now else 'at ' + hm(due)} ({why})")
    return ", ".join(out)


def exam_cmd(c: Copy, a, rest: list, snap: str, mins: float, note: str) -> list[str]:
    """one exam block's train.py: the copy's own options, then the exam's (later
    options win): the frozen net, no exploration in one phase of `mins`, its
    own run name"""
    return [PY, "-u", str(ROOT / "train.py"), "--pid", str(c.pid), "--slot", str(c.slot),
            "--name", f"{a.name}_exam", *rest, *slot_extra(a, c.slot),
            "--weights", snap, "--eps", "0", "--explore-minutes", str(mins), "--minutes", str(mins),
            "--keep-stop", "--beat", str(c.beat_path), "--opponent", note]


def run_exam(c: Copy, a, rest: list, stop: threading.Event, log, opps: list) -> None:
    """The per-matchup check (--exam-every): the net this copy plays, frozen, with
    no exploration against each exam opponent for --exam-minutes; a failed block
    is tried once more, then left out. Nothing here counts toward the rotation."""
    import shutil
    from mkx.ab import weights_of
    src = ROOT / weights_of([*rest, *slot_extra(a, c.slot)], "weights/latest.npz")
    if not src.exists():
        say(f"slot {c.slot}: exam skipped, {src} is missing")
        return
    SNAPS.mkdir(parents=True, exist_ok=True)
    snap = SNAPS / f"exam_{a.name}_s{c.slot}_{time.strftime('%m%d_%H%M')}.npz"
    shutil.copy2(src, snap)
    rel = snap.relative_to(ROOT).as_posix()
    t0, passed, left_out = time.time(), 0, []
    say(f"slot {c.slot} (pid {c.pid}): exam of {rel}, {len(opps)} matchups x {a.exam_minutes:g} game minutes")
    for opp in opps:
        spec, diff = split_opp(opp, a.difficulty)
        for attempt in (1, 2):
            if stop.is_set() or STOP.exists() or c.state == "dead" or c.relaunches > a.max_relaunches:
                say(f"slot {c.slot} (pid {c.pid}): exam stopped ({passed} matchups played)")
                return
            c.opp = f"EXAM {LEVELS[diff]} {spec}"
            c.set_speed(1.0)
            c.set_draw(1)
            jumped, bound = jump_opponent(c, spec, diff, log)
            if jumped and not bound:
                bound = rebind(c, log)
            if not (jumped and bound):
                say(f"slot {c.slot} (pid {c.pid}): exam jump to {opp} failed (try {attempt})")
                if not game_alive(c.pid) or not launcher_alive(c.slot):
                    relaunch(c, spec)
                continue
            # the variation that loaded (12-07: the first exams' Cyber Sub-Zero, jumped to
            # from Triborg Sektor, kept Sektor): a wrong one is a failed jump, and the retry
            # goes through another fighter first
            got, want = loaded_p2(c.last_jump), exam_trait(spec)
            if got and want and (got[0] != spec.partition(":")[0] or recorded_trait(*got) != want):
                say(f"slot {c.slot} (pid {c.pid}): exam jump to {opp} loaded {got[0]} {got[1]} (try {attempt})")
                other = next((o for o in opps if o.partition(":")[0] != spec.partition(":")[0]), None)
                if attempt == 1 and other:
                    jump_opponent(c, split_opp(other, a.difficulty)[0], diff, log)
                continue
            c.beat_path.unlink(missing_ok=True)
            c.beat = {}
            p = subprocess.Popen(exam_cmd(c, a, rest, rel, a.exam_minutes, f"{LEVELS[diff]} AI {spec}"),
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            c.state = "exam"
            time.sleep(3.0)                       # let it attach and unpause at 1x
            c.set_draw(a.draw)
            c.set_speed(a.speed)
            why = watch(c, p, stop, a)
            if stop.is_set() or STOP.exists():
                return
            played = c.beat.get("played", 0) / 3600.0
            if why == "ok" and played >= 0.9 * a.exam_minutes:
                passed += 1
                break
            say(f"slot {c.slot} (pid {c.pid}) exam vs {opp}: "
                f"{why if why != 'ok' else f'ended after {played:.1f} game minutes'} (try {attempt})")
            if why.startswith(("the game", "its launcher")):
                relaunch(c, spec)
        else:
            left_out.append(opp)
    say(f"slot {c.slot} (pid {c.pid}): exam done in {(time.time() - t0) / 60:.0f} min, {passed} of "
        f"{len(opps)} matchups" + (f"; left out {', '.join(left_out)}" if left_out else ""))


def run_copy(k: int, c: Copy, a, rest: list, stop: threading.Event) -> None:
    opps = a.opponents or [""]
    # --pair-opponents: copies 1+2 and 3+4 (in --copies order) start on the same
    # opponent and so face the same one at the same time (A/B pairs)
    done, i, fails = 0.0, (k // 2 if a.pair_opponents else k), 0
    exam = load_exam(a.exam_file) if a.exam_every and str(c.slot) in a.exam_slots.split(",") else []
    next_exam = exam_due(a, c.slot) if exam else 0.0
    with open(COPIES / f"train_slot{c.slot}.log", "a") as log:
        while done < a.total_minutes - 1e-6 and not stop.is_set():
            if STOP.exists():
                stop.set()
                break
            if c.left_dead:
                break
            if c.relaunches > a.max_relaunches:
                say(f"slot {c.slot}: {c.relaunches} relaunches, giving up on this copy")
                c.state = "dead"
                break
            if exam and time.time() >= next_exam:
                next_exam = time.time() + a.exam_every * 3600     # every HOURS from an exam's start
                run_exam(c, a, rest, stop, log, exam)
                continue
            opp = opps[i % len(opps)]
            spec, diff = split_opp(opp, a.difficulty)
            model = ((ROOT / a.partner_weights if (ROOT / a.partner_weights).exists() else None) if diff == -3
                     else ROOT / "mkx" / "torment.py" if diff == -4
                     else ROOT / "mkx" / "zoner.py" if diff == -5
                     else person_file(spec) if diff == -2 else clone_model(spec)) if diff < 0 else None
            who = {-5: "zoner", -4: "torment", -3: "partner", -2: "person"}.get(diff, "clone")
            if diff < 0 and model is None:
                say(f"slot {c.slot}: no model in {MODELS.name} for {spec}; skipping it")
                i += 1
                continue
            c.opp = (f"{who} {spec}" if diff < 0 else f"{LEVELS[diff]} {spec}") if spec else "(as loaded)"
            arm = arm_for(a, k, i, opps)
            if arm is not None:
                c.opp += f" [{arm[0]}]"       # the status table only (meta gets --ab/--arm)
            c.set_speed(1.0)
            c.set_draw(1)
            jumped, bound = jump_opponent(c, spec, diff, log) if spec else (True, True)
            if jumped and not bound:
                bound = rebind(c, log, p2=diff < 0)
                say(f"slot {c.slot} (pid {c.pid}): the jump left the pad unbound; "
                    f"re-bind {'worked' if bound else 'failed'}")
            if not (jumped and bound):
                fails += 1
                say(f"slot {c.slot} (pid {c.pid}): jump to {opp} failed ({fails} in a row)")
                if "dead fight" in c.last_jump_err and game_alive(c.pid):
                    capture_hang(c, "jumpdead", c.last_jump_err.strip())
                if fails >= 2 or not game_alive(c.pid) or not launcher_alive(c.slot):
                    if relaunch(c, spec):
                        fails = 0
                time.sleep(3.0)
                continue
            mins = min(a.block_minutes if opp else a.total_minutes, a.total_minutes - done)
            c.beat_path.unlink(missing_ok=True)
            c.beat = {}
            note = (f"partner {spec} ({model.parent.name})" if diff == -3 else
                    f"{who} {spec} ({model.stem})" if diff < 0 else f"{LEVELS[diff]} AI {spec}")
            if diff == -1:
                c.clone = start_clone(c, model, mins, rest)
            elif diff == -3:
                c.clone = start_partner(c, model, mins, rest, a)
            p = subprocess.Popen(
                [PY, "-u", str(ROOT / "train.py"), "--pid", str(c.pid), "--slot", str(c.slot),
                 "--name", a.name, *rest, *ab_extra(a, i, opps, c.slot), *slot_extra(a, c.slot),
                 *arm_extra(a, k, i, opps),
                 *(["--p2-person", str(model)] if diff == -2 else []),
                 *(["--p2-torment", "on"] if diff == -4 else []),
                 *(["--p2-zoner", "on"] if diff == -5 else []),
                 *(["--partner", "on"] if diff == -3 else []),
                 "--minutes", str(mins), "--keep-stop",
                 "--beat", str(c.beat_path), "--opponent", note],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            c.state = "playing"
            time.sleep(3.0)                       # let it attach and unpause at 1x
            c.set_draw(a.draw)
            c.set_speed(a.speed)
            why = watch(c, p, stop, a)
            stop_clone(c)
            if stop.is_set() or STOP.exists():
                break
            played = c.beat.get("played", 0) / 3600.0
            if why == "ok" and played >= 0.9 * mins:
                done += mins
                i += 1
                fails = 0
                c.blocks += 1
                c.results.append((opp, round(played, 1)))
                continue
            if why == "ok":
                why = f"the block ended after {played:.1f} of {mins:g} game minutes"
            fails += 1
            c.restarts += 1
            say(f"slot {c.slot} (pid {c.pid}) vs {opp}: {why}; playing the block again ({fails} in a row)")
            if ("fight is dead" in why or "does no damage" in why) and game_alive(c.pid):
                capture_hang(c, "fightdead" if "fight is dead" in why else "nodamage", why)
            if (why.startswith(("the game", "its launcher")) or fails >= 3) and relaunch(c, spec):
                fails = 0
            elif "pad not reaching" in why:
                say(f"slot {c.slot} (pid {c.pid}): re-bind "
                    f"{'worked' if rebind(c, log, p2=diff < 0) else 'failed'}")
    c.state = "finished" if c.state != "dead" else "dead"


def status(copies: list[Copy], every: float, stop: threading.Event) -> None:
    last: dict[int, dict] = {}
    while not stop.wait(every):
        rows = []
        for c in copies:
            b, p = c.beat, last.get(c.slot, {})
            gm = b.get("played", 0) / 3600.0
            rate = ""
            if p.get("run") == b.get("run") and b.get("t", 0) > p.get("t", 0):
                rate = f"{(b['decisions'] - p['decisions']) / (b['t'] - p['t']):.0f} dec/s"
            rows.append(
                f"  slot {c.slot} pid {c.pid:>5} {c.state:9s} vs {c.opp[:35]:35s} {rate:>9s} "
                f"block {gm:4.1f} gm dealt {b.get('dealt', 0) / max(gm, 1e-9):.2f} "
                f"taken {b.get('taken', 0) / max(gm, 1e-9):.2f}/min | breakers {b.get('breakers', 0)} "
                f"anti-air {b.get('antiairs', 0)} whiff {b.get('whiff_punishes', 0)} "
                f"punish {b.get('punishes', 0)} throws {b.get('throws_escaped', 0)}/{b.get('throws_seen', 0)} "
                f"| blocks {c.blocks} redo {c.restarts} relaunch {c.relaunches} rebind {c.rebinds}")
            last[c.slot] = dict(b)
        say("status\n" + "\n".join(rows))


def sweep_frida(stop: threading.Event, every: float = 600.0) -> None:
    """once at the start and every 10 minutes: delete Frida's leftover agent folders
    in %TEMP% that nothing uses (mkx/fridatmp.py). Every jump, pad bind, drawing
    control and launch leaves a 43 MB one; 12-07: 5,318 of them (225 GB) filled C:
    and the copies' fight loads failed."""
    while True:
        try:
            r = fridatmp.sweep()
            if r["deleted"] or r["failed"]:
                say(f"frida temp: deleted {r['deleted']} leftover folder(s), {r['bytes'] / 2**30:.2f} GB; "
                    f"{r['in_use']} in use, {r['young']} newer than 10 min, {r['failed']} could not be deleted")
        except Exception as e:          # a sweep problem must never stop the training
            say(f"frida temp sweep problem: {e!r}")
        if stop.wait(every):
            return


def main() -> None:
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", nargs="+", required=True)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--draw", type=int, default=20, help="draw 1 frame in N (1 = every frame)")
    ap.add_argument("--name", default="train")
    ap.add_argument("--opponents", nargs="*", default=[],
                    help="P2 rotation, e.g. char_subzero_a:Grandmaster char_scorpion_a:Hellfire")
    ap.add_argument("--partner-weights", default="weights/hellfire_h6m/latest.npz",
                    help="12-12: the net of P2 in '@partner' blocks (docs/PARTNERS.md), e.g. the exploiter's")
    ap.add_argument("--partner-args", default="", help="12-12: extra train.py args for the partner only")
    ap.add_argument("--difficulty", type=int, default=4, choices=range(5),
                    help="AI level for the rotation: 0 VeryEasy, 1 Easy, 2 Medium, 3 Hard, 4 VeryHard")
    ap.add_argument("--block-minutes", type=float, default=10.0, help="game minutes per opponent")
    ap.add_argument("--total-minutes", type=float, default=60.0, help="game minutes per copy in all")
    ap.add_argument("--ab-args", default="",
                    help="extra train.py args for every other opponent rotation (A/B tests), e.g."
                         " '--interrupt --press-guard'")
    ap.add_argument("--ab-offset", type=int, default=0,
                    help="12-16: blocks of this A/B already played (a restart after the copy died goes on with the same"
                         " arm: the arm is (block + offset) // opponents %% 2; give the opponents rotated to match)")
    ap.add_argument("--ab-slots", default="",
                    help="give --ab-args to these slots in every block instead, e.g. '1,4'")
    ap.add_argument("--slot-args", nargs="*", default=[],
                    help="extra train.py args for one slot, SLOT=ARGS, e.g. '3=--weights"
                         " weights/hellfire_h6m/latest.npz' (after --ab-args, so a repeated option wins;"
                         " 12-05: a second learner's net on one copy)")
    ap.add_argument("--arms", nargs="*", default=[],
                    help="12-08 tournament arms, NAME=ARGS in cycle order, e.g. 'none=' 'a=--weights"
                         " weights/hellfire_h6a/latest.npz' 'b=--poke-rule' 'c=--counters' (needs"
                         " --pair-opponents). Each pair of copies plays two arms per block; the pair moves"
                         " on every full rotation: (1st, 2nd), (3rd, 4th), (2nd, 1st), (4th, 3rd), so every"
                         " opponent meets every arm on both copies. Exams never get them. Meta: ab ="
                         " --arms-name, arm = NAME (tools/analysis/arms_report.py)")
    ap.add_argument("--arms-name", default="abc", help="the tournament phase's name (meta ab), e.g. abc1")
    ap.add_argument("--arm-args", default="",
                    help="train.py args for every arm block, not the exams (the test bed: '--hide-frames"
                         " auto --adapt on')")
    ap.add_argument("--pair-opponents", action="store_true",
                    help="copies 1+2 and 3+4 (in --copies order) face the same opponent at once")
    ap.add_argument("--max-relaunches", type=int, default=5, help="per copy, before giving up on it")
    ap.add_argument("--no-relaunch", action="store_true",
                    help="never start a dead copy again: close it and leave it dead (12-10: next to his online "
                         "game, a launch takes the foreground from his game twice, which pauses it)")
    ap.add_argument("--status-every", type=float, default=60.0, help="seconds between status tables")
    ap.add_argument("--exam-every", type=float, default=0.0,
                    help="hours (wall time) between exams of the --exam-slots copies' nets: every "
                         "--exam-file opponent for --exam-minutes, no exploration (12-07). 0 = none")
    ap.add_argument("--exam-slots", default="", help="the copies that take the exams, e.g. '2,3'")
    ap.add_argument("--exam-file", default=str(EXAM_FILE), help="the exam's opponents (JSON)")
    ap.add_argument("--exam-minutes", type=float, default=3.0, help="game minutes per exam opponent")
    ap.add_argument("--exam-now", action="store_true", help="the first exam at the start, not after --exam-every")
    a = ap.parse_args(argv)
    if a.exam_every:
        try:
            load_exam(a.exam_file)
        except (OSError, ValueError) as e:
            raise SystemExit(f"--exam-file: {e}")
        slots = {str(parse(s)[1]) for s in a.copies}
        if not a.exam_slots or not set(a.exam_slots.split(",")) <= slots:
            raise SystemExit(f"--exam-slots {a.exam_slots!r}: name copies of this run ({', '.join(sorted(slots))})")
        if a.exam_minutes < 1:
            raise SystemExit("--exam-minutes: 1 or more (a shorter block trips the watchdog's start rule)")
    if a.arms:
        try:
            parse_arms(a.arms)
        except ValueError as e:
            raise SystemExit(str(e))
        if not a.pair_opponents or len(a.copies) % 2:
            raise SystemExit("--arms: needs --pair-opponents and copies in pairs")
        if not a.arms_name.replace("_", "").isalnum():
            raise SystemExit(f"--arms-name {a.arms_name!r}: letters, digits, _")
    global P2PAD, NO_RELAUNCH
    NO_RELAUNCH = a.no_relaunch
    P2PAD = any(split_opp(o, a.difficulty)[1] < 0 for o in a.opponents)
    for o in a.opponents:
        spec, d = split_opp(o, a.difficulty)
        if d == -1 and clone_model(spec) is None:
            raise SystemExit(f"no clone model for {spec} in {MODELS}: {[f.name for f in MODELS.glob('*.npz')]}")
        if d == -2 and person_file(spec) is None:
            raise SystemExit(f"no recorded person for {spec} in {PERSONS}: {[f.name for f in PERSONS.glob('*.npz')]}")
    copies = [Copy(*parse(s)) for s in a.copies]
    attach_missing_draw(copies)
    stop = threading.Event()
    STOP.unlink(missing_ok=True)
    threads = [threading.Thread(target=run_copy, args=(k, c, a, rest, stop), daemon=True)
               for k, c in enumerate(copies)]
    say(f"{len(copies)} copies training at {a.speed}x, drawing 1 frame in {a.draw}, "
        f"{len(a.opponents) or 'no'} opponents ({', '.join(a.opponents) or '-'}; default level {a.difficulty}), "
        f"{a.block_minutes:g}-minute blocks, {a.total_minutes:g} game minutes per copy; watchdog on")
    if a.exam_every:
        say(f"exams every {a.exam_every:g} h on slot(s) {a.exam_slots}: {len(load_exam(a.exam_file))} matchups "
            f"from {a.exam_file} x {a.exam_minutes:g} game minutes; next: {exam_plan(a)}")
    threading.Thread(target=status, args=(copies, a.status_every, stop), daemon=True).start()
    threading.Thread(target=sweep_frida, args=(stop,), daemon=True).start()
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop.set()
        t0 = time.time()
        while any(t.is_alive() for t in threads) and time.time() - t0 < 60:
            STOP.write_text("")          # again and again: a train.py starting now must see it
            time.sleep(1.0)
    finally:
        stop.set()
        for c in copies:
            if game_alive(c.pid):
                c.set_speed(1.0)
                c.set_draw(1)
    for c in copies:
        say(f"slot {c.slot} (pid {c.pid}) {c.state}: blocks {c.results}, redone {c.restarts}, "
            f"relaunched {c.relaunches}, re-bound {c.rebinds}")


if __name__ == "__main__":
    main()

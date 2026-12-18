"""Checks for the hang capture and the drawing-control attach (12-07), no game needed:
- tools/hang_capture.py: folder name, the 60-folder limit, a failing step does not
  stop the others, the peer is never his own game or the copy itself, the graphics
  memory parse, the object-state lines
- tools/launch_copy.py: each dead first fight is captured (dead1, dead2) before
  the launcher gives up; other failures and good jumps are not
- tools/train_copies.py: a copy given in --copies without a drawing control gets
  one, a copy with one or a dead copy does not; a jump's error output reaches
  last_jump_err (its output stays last_jump); dead fights are captured before
  the relaunch
    "C:\\Program Files\\Python312\\python.exe" tools/test_hang_capture.py"""
import importlib.util
import re
import sys
import tempfile
import types
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


hc = load("hang_capture_t", "hang_capture.py")
tmp = Path(tempfile.mkdtemp(prefix="hangcap_"))

# ---- 1. hang_capture.py
print("1. hang_capture.py")
check("folder name: <MMDD_HHMMSS>_pid<PID>_<LABEL>",
      hc.out_dir(1234, "dead1", datetime(2026, 12, 7, 18, 53, 4)).name == "1207_185304_pid1234_dead1")
check("a training copy is told by -nostartupmovies",
      hc.is_training_copy(r"C:\x\MK10.exe -nostartupmovies") and not hc.is_training_copy(r"C:\x\MK10.exe"))

real = {k: getattr(hc, k) for k in ("HANGS", "window_png", "proc_info", "game_globals", "frida_part",
                                     "peer_part", "system_info", "fight_setup_part")}
hc.HANGS = tmp / "hangs"
calls = []
hc.window_png = lambda pid, path: (calls.append("window"), path.write_bytes(b"png"), "ok")[-1]
hc.proc_info = lambda pid: {"pid": pid}
hc.game_globals = lambda pid: (_ for _ in ()).throw(RuntimeError("cannot read"))
hc.frida_part = lambda pid, d: (calls.append("frida"), "ok")[-1]
hc.peer_part = lambda pid, d: (calls.append("peer"), "ok")[-1]
hc.system_info = lambda: {"mk10": []}
hc.fight_setup_part = lambda pid: {"setup": {"game_state": "GS_LOADING_FIGHT", "load_screen_up": True},
                                   "streaming": {"waiting_count": 2}}
d = hc.capture(4321, "dead1", "dead fight: test")
import json  # noqa: E402
meta = json.loads((d / "meta.json").read_text()) if d else {}
check("capture writes meta.json and system.json in a new folder",
      d is not None and (d / "meta.json").exists() and (d / "system.json").exists())
check("  a step that fails is recorded and the rest still run",
      str(meta.get("globals", "")).startswith("error: RuntimeError") and calls == ["window", "frida", "peer"],
      f"{meta.get('globals')!r} {calls}")
check("  the reason and the label are kept", meta.get("why") == "dead fight: test" and meta.get("label") == "dead1")
check("  the fight setup step (12-08: game state, load screen, textures waiting) is in meta.json",
      meta.get("fight_setup", {}).get("streaming", {}).get("waiting_count") == 2
      and meta["fight_setup"]["setup"]["game_state"] == "GS_LOADING_FIGHT" and "fight_setup" in meta.get("seconds", {}),
      f"{meta.get('fight_setup')!r}")
for i in range(hc.MAX_FOLDERS):
    (hc.HANGS / f"x{i}").mkdir(exist_ok=True)
d2 = hc.capture(4321, "dead2")
n = hc.folder_count()
arch = hc.HANGS.parent / "hangs_archive"
check(f"at {hc.MAX_FOLDERS} folders the oldest go to hangs_archive and the new capture is written",
      d2 is not None and (d2 / "meta.json").exists() and n == hc.MAX_FOLDERS, f"{d2} {n}")
check("  the oldest by name moved (the dead1 capture, named by its time, sorts before x0..)",
      d is not None and (arch / d.name).exists() and not d.exists(), f"{sorted(p.name for p in arch.iterdir())[:3]}")
for k, v in real.items():
    setattr(hc, k, v)


class FakeProc:
    def __init__(self, pid, name, t, cmd):
        self.pid, self.info, self._cmd = pid, {"name": name, "create_time": t}, cmd

    def cmdline(self):
        return self._cmd.split()


procs = [FakeProc(10, "MK10.exe", 1.0, r"C:\Steam\MK10.exe"),                   # his game: oldest
         FakeProc(20, "MK10.exe", 2.0, r"C:\Steam\MK10.exe -nostartupmovies"),
         FakeProc(30, "MK10.exe", 3.0, r"C:\Steam\MK10.exe -nostartupmovies"),
         FakeProc(40, "python.exe", 0.5, "python train.py")]
real_iter = hc.psutil.process_iter
hc.psutil.process_iter = lambda attrs=None: iter(procs)
check("peer: the oldest other training copy, never his game", hc.peer_pid(30) == 20, f"{hc.peer_pid(30)}")
check("peer: never the hung copy itself", hc.peer_pid(20) == 30, f"{hc.peer_pid(20)}")
procs = procs[:1] + procs[3:]
check("peer: none when only his game is left", hc.peer_pid(30) is None)
hc.psutil.process_iter = real_iter

real_run = hc.subprocess.run
hc.subprocess.run = lambda *a, **k: NS(stdout="A\tluid_0x0_phys_0\t5242880000\n"
                                            "P\tpid_1548_luid_0x0_phys_0\t3611295744\n"
                                            "P\tpid_21856_luid_0x0_phys_0\t1048576000\n"
                                            "P\tpid_21856_luid_0x0_phys_1\t104857600\n", returncode=0)
g = hc.gpu_memory()
hc.subprocess.run = real_run
check("graphics memory: the card total", g["card_total_mb"] == 5000, f"{g['card_total_mb']}")
per = {k.split()[0]: v for k, v in g["per_process_mb"].items()}
check("  per process, summed over its instances", per.get("21856") == 1100 and per.get("1548") == 3444, f"{per}")
lines = hc.named_lines([["Mutant", r"\BaseNamedObjects\X", 0x10, "count 1 (free)"], ["Event", r"\B\E", 0x8, ""]])
check("object lines: sorted by type, state in brackets",
      lines.splitlines() == [f"Event      {0x8:#6x}  \\B\\E", f"Mutant     {0x10:#6x}  \\BaseNamedObjects\\X  [count 1 (free)]"],
      repr(lines))
check("the object-state script reads events, mutexes and semaphores",
      all(f"'{x}'" in hc.NAMED_JS for x in ("NtQueryEvent", "NtQueryMutant", "NtQuerySemaphore")))

# ---- 2. launch_copy.py
print("2. launch_copy.py")
lc = load("launch_copy_t", "launch_copy.py")
got = []
lc.hang_capture = lambda pid, label, why="": got.append((pid, label, "dead fight" in why))
lc.time.sleep = lambda s: None
fake = types.ModuleType("jump_to_practice")
seq = []


def fake_jump(pid, **kw):
    e = seq.pop(0)
    if isinstance(e, BaseException):
        raise e
    return e


fake.jump_to_practice = fake_jump
fake.trait_name = lambda ch, var: f"trait_{var}"
sys.modules["jump_to_practice"] = fake
seq[:] = [SystemExit("dead fight: no fighters in the world after the jump (both at y 0) {}")] * 2
lc.practice_jump(777, "keep")
check("a dead first fight: captured as dead1 (12-14: no second jump, it was dead 31 of 31)",
      got == [(777, "dead1", True)], f"{got}")
check("  and the launcher gave up at once (the second jump never made)", len(seq) == 1, f"{seq}")
got.clear()
seq[:] = [SystemExit("dead fight: ..."), {"fight_after": 3.0}]
done = lc.threading.Event()
lc.practice_jump(778, "keep", done)
check("a dead fight: one capture, given up, never 'in the fight' (a new copy is the cure)",
      got == [(778, "dead1", True)] and not done.is_set() and len(seq) == 1, f"{got} {done.is_set()}")
got.clear()
seq[:] = [SystemExit("jump not made: no Practice info"), {"fight_after": 3.0}]
lc.practice_jump(779, "keep")
check("a jump not made is retried without a capture", got == [] and seq == [], f"{got} {seq}")
seq[:] = [{"fight_after": 3.0}]
lc.practice_jump(780, "keep")
check("a good first jump: no capture", got == [])
src = (ROOT / "tools" / "launch_copy.py").read_text()
check("the capture runs in its own process with a time limit",
      re.search(r"subprocess\.run\(\[sys\.executable, \"-u\", str\(ROOT / \"tools\" / \"hang_capture\.py\"\)", src)
      is not None and "timeout=150" in src)

# ---- 3. train_copies.py
print("3. train_copies.py")
tc = load("train_copies_t", "train_copies.py")
said = []
tc.say = lambda s: said.append(s)
alive = {1: True, 2: True, 3: False}
has = {1: True, 2: False, 3: False}
attached = []
tc.game_alive = lambda pid: alive.get(pid, False)
tc.throttle_alive = lambda pid: has.get(pid, False)
tc.attach_draw = lambda pid, wait_s=30.0: (attached.append(pid), True)[-1]
copies = [tc.Copy(1, 1, True), tc.Copy(2, 2, True), tc.Copy(3, 3, True)]
tc.attach_missing_draw(copies)
check("only the live copy without a drawing control gets one", attached == [2], f"{attached}")
check("  and it is said", len(said) == 1 and "attached it" in said[0], f"{said}")
tc.attach_draw = lambda pid, wait_s=30.0: False
said.clear()
tc.attach_missing_draw([tc.Copy(2, 2, True)])
check("a failed attach is said plainly", len(said) == 1 and "FAILED" in said[0], f"{said}")

tc2 = load("train_copies_t2", "train_copies.py")
check("throttle_alive matches the pid as a whole word",
      [p for p in (3378, 33788, 337880) if (setattr(tc2, "_cmdlines", lambda: iter([
          (None, "python -u tools/draw_throttle.py 33788 20")])) or tc2.throttle_alive(p))] == [33788])
tc2.subprocess.run = lambda *a, **k: NS(returncode=1, stdout="{'event': 'jumped'}\n",
                                        stderr="SystemExit: dead fight: no fighters in the world\n")


class Log:
    def write(self, s):
        pass

    def flush(self):
        pass


c = tc2.Copy(5, 1, True)
jumped, bound = tc2.jump_opponent(c, "char_liukang_a:2", 4, Log())
check("a jump's error output goes to last_jump_err, its output stays last_jump",
      not jumped and "dead fight" in c.last_jump_err and "dead fight" not in c.last_jump, f"{c.last_jump!r}")
tsrc = (ROOT / "tools" / "train_copies.py").read_text()
m = re.search(r'jump to \{opp\} failed \(\{fails\} in a row\)"\)\s+if "dead fight" in c\.last_jump_err and game_alive\(c\.pid\):\s+'
              r'capture_hang\(c, "jumpdead"[^\n]*\n(.*?)relaunch\(c, spec\)', tsrc, re.S)
check("a jump's dead fight is captured before the relaunch", m is not None)
m = re.search(r'if \("fight is dead" in why or "does no damage" in why\) and game_alive\(c\.pid\):\s+'
              r'capture_hang\(c, "fightdead" if "fight is dead" in why else "nodamage", why\)\s+'
              r'if \(why\.startswith', tsrc)
check("the watchdog's dead fight and no-damage fight are captured before the relaunch", m is not None)
check("relaunch attaches the drawing control through attach_draw", re.search(r"c\.pid = pid\s+attach_draw\(pid\)", tsrc) is not None)
check("main attaches it to the copies it is given", "attach_missing_draw(copies)" in tsrc)

print()
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

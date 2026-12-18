"""Which input gives which special move, measured on a copy's second pad (12-11).

The recorded online opponents show every move by its script function (the move hash), not by its input, and the move
table has no input for many of them (Shinnok's and most of Erron Black's specials, for instance). To replay a recorded
person on a copy (mkx/person.py) each of his moves needs the buttons that make it. This presses every motion and button
there is on P2's pad for each character and variation and writes down the function that comes out:

  ground   every motion in MOTIONS x 1-4, plain and with block (EX), and the throw
  air      the same motions and d+1..d+4 out of a forward jump
  follow   after each special found: every single button, direction and block a little later (stances, enhanced hits)

Result: data/moves/p2_commands.json {"char_x:N": {"ground": {input: [functions in order]}, "air": {...},
"follow": {function: {input: function}}}}. Rows with nothing new are left out.

    python tools/p2_command_scan.py --pid 23032 --slot 4 --chars char_shinnok_a:1 char_nomad_a:1
"""
import argparse
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from mkx import movedata  # noqa: E402
from mkx.actions import step  # noqa: E402
from mkx.env import Env  # noqa: E402
from mkx.hookpad import HookPad  # noqa: E402
from mkx.mem import Process  # noqa: E402
from mkx.meter_match import _win_writer  # noqa: E402
from mkx.pad import Btn, Dir  # noqa: E402
from mkx.state import GI_PLAYERS, INFO_METER, StateReader  # noqa: E402
from p2_clone import special_steps  # noqa: E402

OUT = ROOT / "data" / "moves" / "p2_commands.json"
MOTIONS = ("d,b", "b,f", "d,f", "d,d", "b,d", "d,b,f", "f,b,f", "f,d,b", "d,f,b", "f,b", "u,d", "d,u")
AIR_MOTIONS = ("d,b", "b,f", "d,f", "d,d")
FOLLOW = ("1", "2", "3", "4", "bl", "th", "f", "b", "u", "d", "1+bl", "2+bl", "3+bl", "4+bl")
FREE = (0x00, 0x01, 0x08, 0x09, 0x0A, 0x0B, 0x20)
COMMON = {0xfb5f2494, 0xbe213703, 0xd78d242f}       # the throw attempt and its two ends


class Copy:
    def __init__(self, pid: int, slot: int):
        self.pid = pid
        self.hp, self.hp2 = HookPad(slot), HookPad(slot, name=f"mkx_pad_{slot}_p2")
        self.proc = self.rd = self.e = None
        self.write = _win_writer(pid)

    def attach(self):
        self.proc = Process.attach(pid=self.pid)
        self.rd = StateReader(self.proc)
        self.e = Env(self.rd, self.hp, me=0, lockstep=True)
        self.e.sync()

    def tick(self, spec: str = "n", guard: bool = True):
        """One frame with this input on P2's pad (f = towards the bot); P1 stands and blocks."""
        s = self.e.state
        st = step(spec, 1)
        d = Dir.NONE
        right = s.p2.y < s.p1.y
        if st.up:
            d |= Dir.UP
        if st.down:
            d |= Dir.DOWN
        if st.fwd:
            d |= Dir.RIGHT if right else Dir.LEFT
        if st.back:
            d |= Dir.LEFT if right else Dir.RIGHT
        self.hp2.set(d, st.buttons)
        self.hp.set(Dir.NONE, Btn.BLOCK if guard else Btn.NONE)
        return self.e.next_frame()

    def meter(self, full: float = 1.0):
        info = self.proc.ptr(self.rd.game_info() + GI_PLAYERS + 8)
        if info:
            self.write(info + INFO_METER, struct.pack("<f", full))

    def settle(self, calm: int = 8, most: int = 700) -> bool:
        ok = 0
        for _ in range(most):
            s = self.tick("n")
            good = all(((f.action >> 8) & 0xFF) in FREE and f.action & 0xFFFF < 0x2004 and abs(f.z) < 1 for f in (s.p1, s.p2))
            ok = ok + 1 if good else 0
            if ok >= calm:
                return True
        return False

    def reset(self):
        self.hp2.set(Dir.NONE, Btn.NONE)
        for k in range(44):                              # (in game frames: a real-time tap makes the gate time out)
            self.hp.set(Dir.NONE, Btn.BACK if 4 <= k < 12 else Btn.NONE)
            self.e.next_frame()

    def play(self, specs, watch: int = 70):
        """Press these (spec, frames) on P2's pad, then watch: [(frame after the last press began, function)]."""
        out, last = [], int(self.e.state.p2.move_hash or 0)
        n, t_last = 0, 0
        for spec, k in specs:
            t_last = n
            for _ in range(k):
                s = self.tick(spec)
                n += 1
                h = int(s.p2.move_hash or 0)
                if h != last and h:
                    out.append((n - t_last, h))
                last = h
        t_press = t_last
        for _ in range(watch):
            s = self.tick("n")
            n += 1
            h = int(s.p2.move_hash or 0)
            if h != last and h:
                out.append((n - t_press, h))
            last = h
            if not h and out and n - t_press > 20:
                break
        return out


def specs_of(inp: str) -> list:
    """(spec, frames) of a motion + button, rolled through the diagonals as P2's pad needs; the last press held 3."""
    out = []
    for st in special_steps(inp):
        toks = [t for t, on in (("u", st.up), ("d", st.down), ("f", st.fwd), ("b", st.back)) if on]
        for name, b in (("1", Btn.FP), ("2", Btn.BP), ("3", Btn.FK), ("4", Btn.BK), ("bl", Btn.BLOCK), ("th", Btn.THROW)):
            if st.buttons & b:
                toks.append(name)
        out.append(("+".join(toks) or "n", st.frames))
    while out and out[-1][0] == "n":
        out.pop()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--chars", nargs="+", required=True)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--no-follow", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pairs", type=Path, default=None,
                    help="JSON {char:N: [[function before, function, frames between], ...]}: only look for the buttons"
                         " that turn the first into the second (stances, enhanced moves), at about that time")
    a = ap.parse_args()
    pairs = json.loads(a.pairs.read_text()) if a.pairs else {}
    c = Copy(a.pid, a.slot)
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for spec in a.chars:
        if spec in res and not a.redo and not a.pairs:
            continue
        ch, _, var = spec.partition(":")
        t0 = time.time()
        c.hp.lockstep(False)
        c.hp.release()
        c.hp2.release()
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "jump_to_practice.py"), "--pid", str(a.pid), "--p1",
                            "char_scorpion_a", "--p1-var", "Hellfire", "--p2", ch, "--p2-var", var, "--enemy", "2"],
                           capture_output=True, text=True, timeout=240)
        if r.returncode:
            print(f"{spec}: practice jump failed: {(r.stdout + r.stderr)[-200:]}", flush=True)
            continue
        time.sleep(1.5)
        c.attach()
        name = c.e.state.p2.name

        def fn(h: int) -> str:
            if h in COMMON:
                return {0xfb5f2494: "throw", 0xbe213703: "throw_hit", 0xd78d242f: "throw_rev"}[h]
            m = movedata.by_hash(name, h) or {}
            return m.get("func") or m.get("key") or f"#{h}"

        normals = set()
        got = {"trait": c.rd.trait(1), "name": name, "ground": {}, "air": {}, "follow": {}}
        c.settle()

        def ready(lo=230, hi=620):
            s = c.e.state
            if not lo <= abs(s.p1.y - s.p2.y) <= hi:
                c.reset()
            ok = c.settle()
            c.meter()
            return ok

        if a.pairs:
            got = res.setdefault(spec, got)
            inv = {o[0][1]: i for i, o in sorted(got["ground"].items(), key=lambda kv: -len(kv[0]))}
            air = {o[0][1]: i for i, o in sorted(got["air"].items(), key=lambda kv: -len(kv[0]))}
            done = []
            for f0, f1, gap in pairs.get(spec, []):
                if f0 not in inv and f0 not in air:
                    continue
                lead = specs_of(inv[f0]) if f0 in inv else [("u+f", 3), ("n", 8)] + specs_of(air[f0])
                found = None
                for wait in (max(2, gap - 8), max(2, gap - 3), max(2, gap - 16)):
                    for k in FOLLOW:
                        ready(*((230, 620) if f0 in inv else (330, 700)))
                        o = [fn(h) for _, h in c.play(lead + [("n", wait), (k, 3)], 60)]
                        if f1 in o[1:]:
                            found = k
                            break
                    if found:
                        break
                if found:
                    got["follow"].setdefault(f0, {})[found] = f1
                done.append(f"{f0}>{f1}: {found}")
            a.out.write_text(json.dumps(res, indent=0))
            print(f"[{time.strftime('%H:%M:%S')}] {spec} pairs in {time.time() - t0:.0f} s: " + "; ".join(done), flush=True)
            continue
        for b in ("1", "2", "3", "4"):              # the plain normals: what a motion that failed gives
            for d in ("", "f+", "b+", "d+"):
                ready()
                normals.update(fn(h) for _, h in c.play([(d + b, 3)], 30))
        for m in MOTIONS:
            for b in ("1", "2", "3", "4"):
                for ex in ("", "+bl"):
                    ready()
                    o = [(t, fn(h)) for t, h in c.play(specs_of(f"{m},{b}{ex}"))]
                    if o and o[0][1] not in normals:
                        got["ground"][f"{m},{b}{ex}"] = o[:6]
        for x in ("d,u", "d,u+bl"):
            ready()
            o = [(t, fn(h)) for t, h in c.play(specs_of(x))]
            if o and o[0][1] not in normals:
                got["ground"][x] = o[:6]
        for x in ("d,u", "d,u+bl"):
            ready(330, 700)
            o = [(t, fn(h)) for t, h in c.play([("u+f", 3), ("n", 8)] + specs_of(x))]
            o = [x for x in o if "jump" not in x[1].lower()]
            if o and o[0][1] not in normals:
                got["air"][x] = o[:6]
        for m in (*AIR_MOTIONS, ""):
            for b in ("1", "2", "3", "4", "th"):
                for ex in ("", "+bl"):
                    if b == "th" and (m or ex):
                        continue
                    ready(330, 700)
                    inp = f"{m},{b}{ex}" if m else f"d+{b}{ex}"
                    lead = [("u+f", 3), ("n", 8 if m else 12)] + ([] if m else [("d", 2)])
                    o = [(t, fn(h)) for t, h in c.play(lead + (specs_of(inp) if m else [(inp, 3)]))]
                    o = [x for x in o if "jump" not in x[1].lower()]
                    if o and o[0][1] not in normals:
                        got["air"][inp] = o[:6]
        if not a.no_follow:
            first = {}
            for inp, o in got["ground"].items():
                first.setdefault(o[0][1], inp)
            base = {f: [x[1] for x in got["ground"][i]] for f, i in first.items()}
            for f, inp in first.items():
                for k in FOLLOW:
                    for wait in (6, 22):
                        ready()
                        o = [(t, fn(h)) for t, h in c.play(specs_of(inp) + [("n", wait), (k, 3)], 45)]
                        new = [x for x in o if x[1] not in base[f] and x[1] not in normals]
                        if new:
                            got["follow"].setdefault(f, {}).setdefault(k, new[0][1])
                            break
        res[spec] = got
        a.out.write_text(json.dumps(res, indent=0))
        print(f"[{time.strftime('%H:%M:%S')}] {spec} ({name}, {got['trait']}): ground {len(got['ground'])} air {len(got['air'])} "
              f"follow {sum(len(v) for v in got['follow'].values())} in {time.time() - t0:.0f} s", flush=True)
    c.hp.lockstep(False)
    c.hp.release()
    c.hp2.release()


if __name__ == "__main__":
    main()

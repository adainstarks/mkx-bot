"""Bot / person hand-over on the player's own game (12-03: so people can
fight the bot online, and the player can take over or hand back at any time).

    "C:\\Program Files\\Python312\\python.exe" tools\\takeover.py [--pid N] [--player 1|2]
        [--key F8] [--index 0] [--ab data/ab/FILE.json] [-- extra train.py options]

* 12-07 --ab FILE: an online A/B test (mkx/ab.py). Each fight is played by
  the next arm of a shuffled block (each arm once per block) and the arm is
  recorded in the run's meta.json; it is not shown here, so whoever holds the
  controller does not know which arm plays. All the arms' networks must load
  before it starts. Judge with tools/analysis/online_fights.py --ab NAME.
  12-09: a "cross" in the file (mkx/ab.py load_cross) adds one factor over
  all the arms, off / on in shuffled pairs inside each arm, written to the
  log and the run's meta.json.

* Hooks one function inside that game, XInputGetState (XINPUT9_1_0.dll), and
  nothing else: no clock, no speed, no drawing. The player's controller (XInput
  index 0 under Steam Input) goes straight through, except while the bot has
  control: then the game reads the bot's pad (shared block mkx_pad_<slot>,
  layout in mkx/takeover.py) instead. Player 1 stays bound to his controller,
  so menus, the pause menu and rematches work as usual.
* Hand over with L3+R3 (click both sticks) on his controller, or the key
  (F8, read anywhere). High double beep = the bot plays, low beep = you play.
  Between fights, and whenever the bot is not running, the controller is his
  whatever the mode says.
* Whenever a fight is on it runs train.py --takeover --online for it (log:
  data/copies/takeover_bot.log), so the bot is ready when handed the pad. Its
  decisions are recorded like any run and the learner gets them; the
  stretches the person played are recorded as skipped ("human_control").
  It never presses Start (online that opens a menu).
* Ctrl+C gives the controller back, stops the bot and removes the hook; the
  game keeps running normally.

The bot needs Hellfire Scorpion on its side (the network is for that
variation). It finds which side is ours by itself (mkx/side.py: the side
whose input record copies our controller's presses), so it works as player
2 and in a mirror; --player is only its guess until then, and a bot on the
wrong side exits with code 3 and is started again at once on the right one.
Works the same offline (Practice, local versus).
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import subprocess
import sys
import threading
import time
import winsound
from pathlib import Path

import frida
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.ab import (ArmCycle, bot_fits, check_weights, cross_cycles, load_arms, load_cross,  # noqa: E402
                    snapshot_arms, weights_of)
from mkx.actions import action_set  # noqa: E402
from mkx.mem import Process  # noqa: E402
from mkx.state import StateReader  # noqa: E402
from mkx.takeover import BOT, PERSON, Takeover  # noqa: E402

BOT_PY = Path.home() / ".venvs" / "mkx" / "Scripts" / "python.exe"
LOG = ROOT / "data" / "copies" / "takeover_bot.log"
COMBO_BITS = {"L3": 0x0040, "R3": 0x0080, "BACK": 0x0020, "START": 0x0010,
              "LB": 0x0100, "RB": 0x0200}
# DirectInput button order of a DualSense / DualShock 4
DI_NAMES = ["square", "cross", "circle", "triangle", "L1", "R1", "L2", "R2",
            "create", "options", "L3", "R3", "PS", "touchpad", "b14", "b15"]

JS = r"""
var INDEX = %INDEX%, SLOT = %SLOT%, COMBO = %COMBO%;
var k32 = Process.getModuleByName('kernel32.dll');
var OpenFileMappingW = new NativeFunction(k32.getExportByName('OpenFileMappingW'), 'pointer', ['uint32', 'int', 'pointer']);
var MapViewOfFile = new NativeFunction(k32.getExportByName('MapViewOfFile'), 'pointer', ['pointer', 'uint32', 'uint32', 'uint32', 'size_t']);
var name = Memory.allocUtf16String('mkx_pad_' + SLOT);
var view = null;
function openView() {
    if (view !== null) return true;
    var h = OpenFileMappingW(6, 0, name);            // FILE_MAP_READ | FILE_MAP_WRITE
    if (h.isNull()) return false;
    var v = MapViewOfFile(h, 6, 0, 0, 32);
    if (v.isNull()) return false;
    view = v;
    return true;
}
var lastToggle = 0;
function toggle() {                                  // hand over (both ways)
    // One press of the sticks counted twice on 12-04: taking the pad back
    // flipped it to the bot again a second later (13:24:33/34, 13:25:54/55;
    // stick clicks chatter while held). Nothing toggles within 1.5 s of the
    // last hand-over.
    var t = Date.now();
    if (t - lastToggle < 1500) return;
    lastToggle = t;
    view.add(20).writeU32(view.add(20).readU32() === 1 ? 0 : 1);
    view.add(24).writeU32(view.add(24).readU32() + 1);
}
function botHasPad() {   // the bot's pad only while it has control, is running and is connected
    return view.add(20).readU32() === 1 && view.add(28).readU32() === 1 && view.add(16).readU32() === 1;
}
var calls = [0, 0, 0, 0], ret = [-1, -1, -1, -1], buttons = [0, 0, 0, 0], seen = [0, 0, 0, 0];
var botReads = 0, comboHeld = false;
var xm = Process.findModuleByName('XINPUT9_1_0.dll');
if (xm === null) {
    send({error: 'XINPUT9_1_0.dll is not loaded in this game'});
} else {
    var addr = xm.getExportByName('XInputGetState');
    // who else is in the way (Steam Input, the overlay): where the game's own
    // import points, and whether the function already starts with a jump.
    // Only a report: a failure here must not stop the hook.
    var diag = {export: addr.toString(), first: '?', imports: []};
    try { diag.first = Instruction.parse(addr).toString(); } catch (e) { diag.first = 'error ' + e; }
    try {
        Process.getModuleByName('MK10.exe').enumerateImports().forEach(function (i) {
            if (i.name !== 'XInputGetState') return;
            var target = null;
            try { target = i.slot ? i.slot.readPointer() : (i.address || null); } catch (e) {}
            var m = target ? Process.findModuleByAddress(target) : null;
            diag.imports.push((i.module || '?') + ' -> ' + (m ? m.name : '?') + ' ' + target
                              + (target && target.equals(addr) ? ' (the export itself)' : ''));
        });
    } catch (e) { diag.importsError = '' + e; }
    send({diag: diag});
    var orig = new NativeFunction(addr, 'uint32', ['uint32', 'pointer']);
    Interceptor.replace(addr, new NativeCallback(function (idx, st) {
        var r = orig(idx, st);
        if (idx < 4) {
            calls[idx]++;
            ret[idx] = r;
            if (r === 0) {
                buttons[idx] = st.add(4).readU16();
                seen[idx] |= buttons[idx];
            }
        }
        if (idx !== INDEX || !openView()) return r;
        if (r === 0) {
            var b = st.add(4).readU16();
            var combo = (b & COMBO) === COMBO;
            if (combo && !comboHeld) toggle();          // hand over on the press
            comboHeld = combo;
            if (combo) st.add(4).writeU16(b & ~COMBO);   // the game never sees the combo
        }
        if (botHasPad()) {
            Memory.copy(st, view, 16);
            botReads++;
            return 0;
        }
        return r;
    }, 'uint32', ['uint32', 'pointer']));
    send({hooked: 'XINPUT9_1_0!XInputGetState', index: INDEX});
}

// ---- DirectInput. With Steam Input off the game reads a PlayStation pad as a
// DirectInput joystick: IDirectInputDevice8::GetDeviceState with a DIJOYSTATE2
// (272 bytes) once a frame (measured 12-03 22:30). The bot's XInput-style pad
// is translated into that pad's layout (DI_MAP, DualSense/DualShock order).
var DI_COMBO = %DICOMBO%;              // bit mask over DirectInput buttons 0-15
var DI_MAP = [[0x4000, 0], [0x1000, 1], [0x2000, 2], [0x8000, 3],   // X A B Y -> square cross circle triangle
              [0x0100, 4], [0x0200, 5], [0x0020, 8], [0x0010, 9],   // LB RB back start -> L1 R1 create options
              [0x0040, 10], [0x0080, 11]];                          // L3 R3
var diReads = 0, diBotReads = 0, diSeen = 0, diPov = -1, diDevs = [], diRange = {}, diComboHeld = false;
function diWriteBot(s, rg) {
    var w = view.add(4).readU16(), lt = view.add(6).readU8(), rt = view.add(7).readU8();
    function axis(off, frac) {
        var r = rg[off];
        if (r) s.add(off).writeS32(Math.round(r[0] + (r[1] - r[0]) * frac));
    }
    axis(0, 0.5); axis(4, 0.5); axis(8, 0.5); axis(20, 0.5);   // sticks centred
    axis(12, lt ? 1 : 0); axis(16, rt ? 1 : 0);                // L2 / R2 analog
    var u = w & 1, d = w & 2, l = w & 4, r = w & 8, pov = 0xFFFFFFFF;
    if (u && r) pov = 4500; else if (d && r) pov = 13500; else if (d && l) pov = 22500;
    else if (u && l) pov = 31500; else if (u) pov = 0; else if (r) pov = 9000;
    else if (d) pov = 18000; else if (l) pov = 27000;
    s.add(32).writeU32(pov);                                   // d-pad (hat, 1/100 degree)
    var btn = s.add(48);
    for (var i = 0; i < 128; i++) btn.add(i).writeU8(0);
    DI_MAP.forEach(function (m) { if (w & m[0]) btn.add(m[1]).writeU8(0x80); });
    if (lt) btn.add(6).writeU8(0x80);
    if (rt) btn.add(7).writeU8(0x80);
}
(function () {
    var sys = null;
    Process.enumerateModules().forEach(function (m) {
        if (m.name.toLowerCase() === 'dinput8.dll' && /\\system32\\/i.test(m.path)) sys = m;
    });
    if (sys === null) { send({diError: 'the system dinput8.dll is not loaded'}); return; }
    function guid(str) {
        var g = Memory.alloc(16), h = str.replace(/[{}-]/g, '');
        g.writeU32(parseInt(h.substr(0, 8), 16));
        g.add(4).writeU16(parseInt(h.substr(8, 4), 16));
        g.add(6).writeU16(parseInt(h.substr(12, 4), 16));
        for (var i = 0; i < 8; i++) g.add(8 + i).writeU8(parseInt(h.substr(16 + 2 * i, 2), 16));
        return g;
    }
    // the device methods are shared by every DirectInput device: find them
    // through a keyboard device of our own, then release it
    var Create = new NativeFunction(sys.getExportByName('DirectInput8Create'), 'int', ['pointer', 'uint32', 'pointer', 'pointer', 'pointer']);
    var GetModuleHandleW = new NativeFunction(k32.getExportByName('GetModuleHandleW'), 'pointer', ['pointer']);
    var pp = Memory.alloc(8), pd = Memory.alloc(8);
    var hr = Create(GetModuleHandleW(ptr(0)), 0x0800, guid('{BF798031-483A-4DA2-AA99-5D64ED369700}'), pp, ptr(0));
    if (hr !== 0) { send({diError: 'DirectInput8Create ' + hr}); return; }
    var di = pp.readPointer(), vt = di.readPointer();
    hr = new NativeFunction(vt.add(3 * 8).readPointer(), 'int', ['pointer', 'pointer', 'pointer', 'pointer'])(
        di, guid('{6F1D2B61-D5A0-11CF-BFC7-444553540000}'), pd, ptr(0));
    if (hr !== 0) { send({diError: 'CreateDevice ' + hr}); return; }
    var dev = pd.readPointer(), dvt = dev.readPointer();
    var getState = dvt.add(9 * 8).readPointer();
    var getProperty = new NativeFunction(dvt.add(5 * 8).readPointer(), 'int', ['pointer', 'pointer', 'pointer']);
    new NativeFunction(dvt.add(2 * 8).readPointer(), 'uint32', ['pointer'])(dev);
    new NativeFunction(vt.add(2 * 8).readPointer(), 'uint32', ['pointer'])(di);
    var prop = Memory.alloc(24);
    function range(devp, off) {                     // DIPROP_RANGE of one axis, by offset
        prop.writeU32(24); prop.add(4).writeU32(16); prop.add(8).writeU32(off); prop.add(12).writeU32(1);
        return getProperty(devp, ptr(4), prop) === 0 ? [prop.add(16).readS32(), prop.add(20).readS32()] : null;
    }
    Interceptor.attach(getState, {
        onEnter: function (a) { this.dev = a[0]; this.cb = a[1].toInt32(); this.buf = a[2]; },
        onLeave: function (res) {
            if (this.cb !== 272 || res.toInt32() !== 0) return;
            diReads++;
            var key = this.dev.toString();
            if (diDevs.indexOf(key) < 0) {
                diDevs.push(key);
                var rg = {}, devp = this.dev;
                [0, 4, 8, 12, 16, 20].forEach(function (off) { rg[off] = range(devp, off); });
                diRange[key] = rg;
                send({diDevice: key, ranges: rg});
            }
            var s = this.buf, btn = s.add(48), pressed = 0;
            for (var i = 0; i < 16; i++) if (btn.add(i).readU8() & 0x80) pressed |= (1 << i);
            diSeen |= pressed;
            var pov = s.add(32).readU32();
            if (pov !== 0xFFFFFFFF) diPov = pov;
            if (!openView()) return;
            var combo = DI_COMBO !== 0 && (pressed & DI_COMBO) === DI_COMBO;
            if (combo && !diComboHeld) toggle();
            diComboHeld = combo;
            if (combo) for (var j = 0; j < 16; j++) if (DI_COMBO & (1 << j)) btn.add(j).writeU8(0);
            if (botHasPad()) { diWriteBot(s, diRange[key]); diBotReads++; }
        }
    });
    send({hooked: 'DirectInput GetDeviceState', at: getState.toString()});
})();

setInterval(function () {
    send({stats: {calls: calls, ret: ret, buttons: buttons, seen: seen, botReads: botReads,
                  diReads: diReads, diBotReads: diBotReads, diSeen: diSeen, diPov: diPov, diDevs: diDevs.length}});
    seen = [0, 0, 0, 0];                 // buttons pressed at any read in the last 2 s
    diSeen = 0;
    diPov = -1;
}, 2000);
"""


def now() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def say(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def beep(mode: int) -> None:
    def go():
        if mode == BOT:
            winsound.Beep(1300, 70)
            winsound.Beep(1300, 70)
        else:
            winsound.Beep(500, 160)
    threading.Thread(target=go, daemon=True).start()


def vk_code(key: str) -> int:
    k = key.upper()
    if k.startswith("F") and k[1:].isdigit() and 1 <= int(k[1:]) <= 24:
        return 0x6F + int(k[1:])
    if k.startswith("0X"):
        return int(k, 16)
    if len(k) == 1:
        return ord(k)
    raise SystemExit(f"unknown key {key!r} (use F1-F24, a letter, or a hex virtual-key code)")


def find_game(pid: int) -> int:
    if pid:
        return pid
    found = []
    for p in psutil.process_iter(["name", "cmdline"]):
        if p.info["name"] == "MK10.exe":
            cmd = " ".join(p.info["cmdline"] or [])
            if "-nostartupmovies" not in cmd:     # the training copies all have it
                found.append(p.pid)
    if len(found) != 1:
        raise SystemExit(f"need --pid: Steam-started MK10.exe found: {found or 'none'}")
    return found[0]


def kill_tree(p: subprocess.Popen) -> None:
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


def bot_cmd(pid: int, a: argparse.Namespace, weights: str, arm_opts: list[str],
            extra: list[str]) -> list[str]:
    """train.py's command for one fight; arm_opts: the A/B arm's options
    (12-07, arm_args), before the extra ones given after --. The disc guard is on
    for every fight (12-09: Predator's Smart-Disc lands 67-80 frames after the
    throw, the projectile guard had dropped at 41-64; offline A/B over 181 game
    minutes an arm, net +114.7 a minute with it against +115.3 without);
    '-- --proj-guard-until off' turns it off. So is the string watch (12-09,
    question 17: a later hit of the bot's string that lands after a blocked first
    one confirms the route; lab 35.6% true after the late 1 with it, 3.0% without;
    copy 3, 44 fights with it against 47 without: dealt 162.8 / 162.6% a minute,
    taken 70.8 / 70.4); '-- --string-watch off' turns it off. The predictive punish
    (12-09, question 12) is held back: the copies' A/B met the 12-07 condition (after
    blocked -10..-12 moves +4.48% of a bar a block, punished 43% against 11%), but in the
    lab at the online clock (tools/punish_lab.py, 1x, delay 3) its d2 touched nothing in 11
    of 11 trials after Tremor's d+4 (a high over his crouching move: on the copies the
    bot's highs landed 23% after his crouching moves against 67% after standing ones),
    which a person would punish; '-- --predict-punish' turns it on, and '-- --predict-punish
    --punish-routes on' with the route punish (12-10: the combo routes first, no highs on
    his crouching moves; lab Tremor b+2 41.9% true combos against the d2's 14.0, d+4 b4
    7 of 7 against six d2 whiffs; copies A/B on slot 3 from 12-10 00:48). And the jump-in package (12-09, questions 2 and 15: the flame aura
    anti-air '--aa-aura on' and the jump-in rule '--jumpin-rule on'; lab grid 2: the aura
    hit first 32 / 4 against the d2's 20 / 0, a 33% true combo; copy 3, 33 fights with it
    against 45 without: he hit first on 7% of his forward jumps against 16%, 14.0% of a bar
    a jump against 9.2%, dealt 168.2 / 162.9% a minute, taken 62.8 / 71.0); '-- --aa-aura
    off --jumpin-rule off' turns it off."""
    return [str(BOT_PY), "-u", str(ROOT / "train.py"), "--pid", str(pid),
            "--slot", str(a.slot), "--takeover", "--online", "--player", str(a.player),
            "--minutes", "600", "--name", a.name, "--weights", weights,
            "--variation", "Hellfire", "--eps", "0", "--interrupt", "--press-guard",
            "--no-focus", "--proj-guard-until", "on", "--string-watch", "on",
            "--aa-aura", "on", "--jumpin-rule", "on",
            *(["--one-match"] if getattr(a, "per_match", False) else []),
            *arm_opts, *extra]


def arm_args(ab_name: str, arm: str, block: str, args: list[str],
             cross: tuple[str, str, str, list[str]] | None = None) -> list[str]:
    """train.py options for one A/B arm's fight (12-07): the A/B, the arm and its block
    (for the record and the randomization test), then the arm's own options. cross
    (12-09): the crossed factor's (name, "on" / "off", its block, its options); the
    state and block are recorded, the options added last when on."""
    out = ["--ab", ab_name, "--arm", arm, "--ab-block", block, *args]
    if cross is not None:
        name, state, cblock, opts = cross
        out += ["--ab-cross", f"{name}:{state}", "--ab-cross-block", cblock, *(opts if state == "on" else [])]
    return out


def fight_counted(code: int, lasted: float) -> bool:
    """A finished bot counts as its A/B arm's fight unless it never got going:
    a wrong-side restart (exit 3), no network (exit 5), a fight it sat out
    (exit 6: not the bot's fighter, or not his fight; 12-08), no round played
    (exit 8, --per-match: started after a set's last match), or under 20 s.
    A finished match (exit 7, --per-match; 12-09) always counts: the arm
    played it to the end, even if it took over late in it."""
    if code == 7:
        return True
    return code not in (3, 5, 6, 8) and lasted >= 20


def main() -> None:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pid", type=int, default=0, help="the game (default: the one Steam started)")
    ap.add_argument("--player", type=int, default=1, choices=(1, 2),
                    help="the bot's guess for its side until your controller shows it (mkx/side.py)")
    ap.add_argument("--index", type=int, default=0, help="XInput index of the player's controller")
    ap.add_argument("--slot", type=int, default=9, help="shared block mkx_pad_<slot>")
    ap.add_argument("--key", default="F8", help="hand-over key (read anywhere)")
    ap.add_argument("--combo", default="L3+R3", help="hand-over buttons on the controller (XInput)")
    ap.add_argument("--di-combo", default="10+11",
                    help="the same as DirectInput button numbers (DualSense: 10+11 = L3+R3)")
    # 12-04: every online game so far (12-03 22:29 - 12-04 01:50) was played by
    # hellfire_h3, the default here then. The net trained since (hellfire_h4,
    # extra features, final at 13:03) is a fixed file, so a learner running
    # meanwhile cannot change it mid-session; its games are named apart.
    ap.add_argument("--name", default="online_h4", help="run name for the bot's recordings")
    ap.add_argument("--weights", default="weights/hellfire_h4/end_1204.npz")
    ap.add_argument("--no-bot", action="store_true", help="hook and hand-over only (testing)")
    ap.add_argument("--ab", default="", metavar="FILE",
                    help="12-07 online A/B (mkx/ab.py, e.g. data/ab/v2r_1216.json): each fight is "
                         "played by the next arm of a shuffled block; the arm is written to the log "
                         "and the run's meta.json, not shown here")
    ap.add_argument("--ab-seed", type=int, default=0, help="the block order's seed (default: the clock)")
    ap.add_argument("--per-match", action="store_true",
                    help="12-09: one train.py per match instead of per fight (train.py --one-match), so with"
                         " --ab every match is a turn and the arms swap at each rematch (a rematch"
                         " set of 11-12 matches went to one net and counted as one fight)")
    ap.add_argument("--ab-live", action="store_true",
                    help="--ab arms play their learner's latest.npz as it updates, instead of a copy "
                         "of it taken when this starts (weights/<net>/ab_<stamp>.npz, the default)")
    a = ap.parse_args(argv)

    arms, cycle, ab_name, cross, ccycles = {}, None, "", None, {}
    if a.ab:
        ab_name, arm_list = load_arms(a.ab)
        cross = load_cross(a.ab)
        clash = [x for x in extra if x.split("=")[0] in ("--weights", "--ab", "--arm", "--ab-cross")]
        if clash:
            raise SystemExit(f"--ab picks the weights per fight: drop {' '.join(clash)} after --")
        if cross:
            copts = {x.split("=")[0] for x in cross[1] if x.startswith("--")}
            clash = [x for x in extra if x.split("=")[0] in copts]
            if clash:
                raise SystemExit(f"--ab crosses {cross[0]} ({' '.join(cross[1])}) per fight: "
                                 f"drop {' '.join(clash)} after --")
        # train.py runs in ROOT and reads its weights from there, so check them there, against
        # the shapes this bot plays (Hellfire Scorpion's moves, with or without the extra inputs);
        # checked before the copies are taken, so a refused start leaves no copies behind
        n_moves = len(action_set("char_scorpion_a", "Hellfire"))
        fits = bot_fits(n_moves)          # 12-18: the habit layout too (it refused the habit net 12-17)

        def net_problems(arms):
            return check_weights(sorted({str(ROOT / weights_of(v, a.weights)) for v in arms.values()}), fits)

        arms, snaps = dict(arm_list), {}
        problems = net_problems(arms)
        if not problems and not a.ab_live:    # freeze the learners' nets for this session, all at once
            arms, snaps = snapshot_arms(arms, a.weights, ROOT, datetime.datetime.now().strftime("%m%d_%H%M"))
            problems = net_problems(arms)     # and the copies themselves
        if problems:
            raise SystemExit("--ab: not starting, the arms' networks are not all there:\n  "
                             + "\n  ".join(problems))
        nets = {k: str(ROOT / weights_of(v, a.weights)) for k, v in arms.items()}
        # how old each net is: an arm whose sync has stopped would play an old net
        say(f"A/B {ab_name}: " + "; ".join(
            f"{k} {Path(w).parent.name}/{Path(w).name} updated "
            f"{(time.time() - Path(w).stat().st_mtime) / 60:.0f} min ago" for k, w in nets.items()))
        seed = a.ab_seed or int(time.time()) % 2 ** 31
        cycle = ArmCycle([k for k, _ in arm_list], seed)
        if cross:                             # 12-09: off / on pairs inside every arm
            ccycles = cross_cycles([k for k, _ in arm_list], seed)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a") as log:
            log.write(f"\n[{now()}] A/B {ab_name} from {a.ab}: arms {', '.join(arms)}; seed {seed}; "
                      f"nets {nets}" + (f"; frozen copies {snaps}" if snaps else "; live nets")
                      + (f"; crossed {cross[0]} ({' '.join(cross[1])}) off / on in shuffled pairs "
                         f"inside each arm" if cross else "") + "\n")

    combo = 0
    for part in a.combo.upper().split("+"):
        if part not in COMBO_BITS:
            raise SystemExit(f"unknown button {part!r}: use {', '.join(COMBO_BITS)}")
        combo |= COMBO_BITS[part]
    di_combo = 0
    for part in a.di_combo.split("+"):
        di_combo |= 1 << int(part)
    vk = vk_code(a.key)
    pid = find_game(a.pid)

    tk = Takeover(a.slot)                 # created here, before the bot opens it
    tk.set_mode(PERSON)
    tk.set_alive(False)
    stats = {}
    noted = {"ret": None, "pressed_at": [0.0] * 4}

    def on_message(m, _data):
        if m.get("type") == "send":
            p = m["payload"]
            if "stats" in p:
                st = p["stats"]
                stats.update(st)
                # which XInput indices answer, and which have buttons pressed:
                # finds the player's controller if it is not on --index
                if st["ret"] != noted["ret"]:
                    noted["ret"] = st["ret"]
                    up = [i for i, r in enumerate(st["ret"]) if r == 0]
                    say(f"XInput indices connected: {up or 'none'} (yours is set to {a.index})")
                t = time.time()
                for i, b in enumerate(st.get("seen", [])):
                    if b and t - noted["pressed_at"][i] > 10:
                        noted["pressed_at"][i] = t
                        say(f"buttons pressed on XInput index {i}: {b:#06x}"
                            + ("" if i == a.index else f"  <- not --index {a.index}"))
                # DirectInput presses by name (shows the pad's layout; once per 3 s)
                ds, pov = st.get("diSeen", 0), st.get("diPov", -1)
                if (ds or pov >= 0) and t - noted.get("di_at", 0.0) > 3:
                    noted["di_at"] = t
                    names = [DI_NAMES[i] for i in range(16) if ds >> i & 1]
                    say(f"DirectInput pad: {' + '.join(names) or '-'}"
                        + (f", d-pad {pov / 100:.0f} deg" if pov >= 0 else ""))
            else:
                say(f"hook: {p}")
        elif m.get("type") == "error":
            say(f"hook error: {m.get('description')} (line {m.get('lineNumber')})\n{m.get('stack', '')}")

    session = frida.attach(pid)
    script = session.create_script(JS.replace("%INDEX%", str(a.index))
                                   .replace("%SLOT%", str(a.slot)).replace("%COMBO%", str(combo))
                                   .replace("%DICOMBO%", str(di_combo)))
    script.on("message", on_message)
    script.load()
    say(f"game pid {pid}: you have the controller. Hand over with {a.combo} or {a.key}; "
        f"the bot finds your side by itself. Ctrl+C to quit.")

    reader = StateReader(Process.attach(pid=pid))
    bot: subprocess.Popen | None = None
    bot_t0, retry_at = 0.0, 0.0
    no_net = 0                            # bots in a row that found no network (exit 5)
    key_down = False
    mode, handovers = tk.mode(), tk.handovers()
    last_stats_line, last_frame, frame_seen_at = 0.0, None, 0.0
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            # the key, read anywhere
            down = bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
            if down and not key_down:
                tk.toggle()
            key_down = down
            # announce every hand-over (key or controller)
            if tk.handovers() != handovers or tk.mode() != mode:
                mode, handovers = tk.mode(), tk.handovers()
                beep(mode)
                who = "the bot plays" if mode == BOT else "you play"
                note = "" if mode == PERSON or (bot is not None and tk.alive()) \
                    else " (no fight / bot not running yet: you keep the pad until it is)"
                say(f"hand-over {handovers}: {who}{note}")
            # is a fight running?
            try:
                f = reader.frame()
                s = reader.read()
            except Exception:
                if not psutil.pid_exists(pid):
                    say("game closed")
                    break
                f, s = last_frame, None       # menus or loading: no fight to read
            t = time.time()
            if f != last_frame:
                last_frame, frame_seen_at = f, t
            fighting = s is not None and t - frame_seen_at < 1.0
            # the bot: one train.py per fight
            if bot is not None and bot.poll() is not None:
                code = bot.returncode
                lasted = t - bot_t0
                bot = None
                if code == 3:                 # train.py RESTART_OTHER_SIDE: it was on the wrong side
                    say("bot found it was on the wrong side: restarting it on yours")
                    retry_at = t
                elif code == 5:               # train.py NO_NETWORK: --online and no network loaded
                    no_net += 1
                    say(f"bot did not start: no network loaded (log {LOG.name}); trying again in 30 s")
                    if no_net >= 2:
                        say(f"!! {no_net} starts in a row without a network: the bot will not play until "
                            f"that is fixed. Keep playing yourself, or Ctrl+C and check {LOG.name}")
                    retry_at = t + 30.0
                elif code == 7:               # train.py MATCH_DONE (--per-match): the match is over
                    say("match over: the next match is the next turn"
                        + (" (the other net's or this one's, by the shuffled block)" if cycle is not None else ""))
                    retry_at = t + 2.0
                elif code == 8:               # train.py NO_ROUND (--per-match): fight left before a round
                    say("no round played before the fight unloaded: not a turn")
                    retry_at = t + 2.0
                elif code == 6:               # train.py SAT_OUT: never took the pad this fight
                    say("bot sat that fight out (not the bot's fighter, or not your fight)"
                        + ("; the same net plays the next one" if cycle is not None else ""))
                    retry_at = t + 2.0
                else:
                    say(f"bot stopped (exit {code}, {lasted:.0f} s); log {LOG.name}")
                    retry_at = t + (10.0 if lasted < 20 else 2.0)
                if code != 5:
                    no_net = 0
                # A/B: the next fight gets the next arm, unless this one never got going
                # (wrong side, no network, sat out, under 20 s): then the same arm plays again
                if cycle is not None and fight_counted(code, lasted):
                    if ccycles:               # the crossed factor of the arm that just played
                        ccycles[cycle.current()].advance()
                    cycle.advance()
            if bot is None and not a.no_bot and fighting and t >= retry_at:
                weights, extra_arm, cx = a.weights, [], None
                if cycle is not None:
                    arm = cycle.current()
                    weights = weights_of(arms[arm], a.weights)
                    if cross:
                        cc = ccycles[arm]
                        cx = (cross[0], cc.current(), f"{cc.seed}:{cc.block}", cross[1])
                    extra_arm = arm_args(ab_name, arm, f"{cycle.seed}:{cycle.block}", arms[arm], cx)
                cmd = bot_cmd(pid, a, weights, extra_arm, extra)
                log = open(LOG, "a")
                if cycle is not None:
                    log.write(f"\n[{now()}] A/B {ab_name}: arm {cycle.current()} (block {cycle.block}, "
                              f"fights counted so far {cycle.counted})"
                              + (f"; {cx[0]} {cx[1]} (its block {cx[2]})" if cx else ""))
                    # 12-08: the names are shown (not blind); this terminal shows them too
                    say(f"A/B: {cycle.current()} plays this fight (block {cycle.block + 1})")
                log.write(f"\n[{now()}] {' '.join(cmd)}\n")
                log.flush()
                bot = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                bot_t0 = t
                say("fight on: bot started; it finds your side from your controller and plays "
                    "only when handed the pad")
            # a status line every 30 s
            if t - last_stats_line > 30 and stats:
                last_stats_line = t
                who = "bot" if mode == BOT and tk.alive() else "you"
                say(f"controller: {who} | bot running: {bot is not None} | XInput reads by index "
                    f"{stats.get('calls')}, given to the bot {stats.get('botReads')} | DirectInput "
                    f"reads {stats.get('diReads')} ({stats.get('diDevs')} pad), given to the bot "
                    f"{stats.get('diBotReads')}")
            time.sleep(0.004)
    except KeyboardInterrupt:
        say("stopping")
    finally:
        tk.set_mode(PERSON)
        if bot is not None:
            # it stops by itself (the same Ctrl+C reaches it, or the game is
            # gone) and writes its last stats row; killed only if it does not
            try:
                bot.wait(timeout=5)
            except subprocess.TimeoutExpired:
                kill_tree(bot)
        tk.set_alive(False)
        try:
            script.unload()               # the original XInputGetState again
            session.detach()
        except frida.InvalidOperationError:
            pass
        say("hook removed; the controller is yours")


if __name__ == "__main__":
    main()

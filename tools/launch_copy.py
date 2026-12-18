"""Start an extra copy of MK10.exe next to the one Steam started, for offline
training (never online). Stays running: the hooks live in this process's
Frida session and must stay loaded for the copy's whole life.

    "C:\\Program Files\\Python312\\python.exe" tools\\launch_copy.py [--speed 1] [--options data\\options_training.ini]

What a second copy needs (found 12-03 with the shipped PDB):
  * its own Unreal Engine 3 single-instance mutex: CreateMutexA("UnrealEngine3_MK10")
    is renamed to UnrealEngine3_MK10_<pid>
  * its own web-request cache files: CachedWebRequests::InitFiles opens
    WebRequests.cache / WebRequestsB.cache in the game folder, which the first
    copy holds open (NtCreateFile -> 0xC0000043 sharing violation), then uses the
    null writer and crashes. The two name pointers (PDB globals
    CachedWebRequests::ReaderFileName / WriterFileName) are set to per-copy
    names at InitFiles' entry.
  * to keep running unfocused: GetForegroundWindow / GetActiveWindow / GetFocus
    return its own window, and UWindowsClient::StaticWndProc drops the
    deactivation messages. How the pause works (Ghidra, 12-03): on every window
    message FWindowsViewport::ViewportWndProc compares GetForegroundWindow()
    with its window; when another window is in front it calls SetOutOfFocus(1)
    and sets G_HVS_bPauseLock (0x14380777A), mutes the audio and shows the
    cursor. While either is set FEngineLoop::Tick calls Input::ZeroControllers
    instead of Input::UpdateControllers (pad input ignored), and
    FG_GAME_INFO::PauseToggleCheck opens the pause menu (pause reason 0x200 at
    GFGGameInfo+0x14). Coming back to the front clears the lock but leaves the
    menu open. WM_KILLFOCUS adds pause 0x200 too, in fullscreen only. So the
    GetForegroundWindow answer is the part that matters.
    These load late (see FOCUS_ONLY_JS); a --practice copy gets them as soon
    as it is in its fight.
Also the live-adjustable clock speed of tools/gamehook.py.
--net-cache (copies under Wine, Hamilton): the game asks WinINet "am I online?"
every frame, and under Wine each answer is ~20 calls into winedevice.exe; with
the answer cached for 2 s a copy runs at its full speed (tools/net_cache.js).

Commands: data/copies/<pid>.cmd, one per line: late [native] | speed X |
practice [FIGHTERS] | quit
"""
import argparse
import mmap
import os
import sys
import struct
import shutil
import subprocess
import threading
import time
from pathlib import Path

import frida
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.cmdfile import take_lines  # noqa: E402
from mkx import game_options  # noqa: E402
# MKX_GAME_DIR: the game's folder where it is elsewhere (Hamilton's Proton prefix sees it as
# S:\steamapps\common\MK10\Binaries\Retail; hamilton/headless/ham_copy.sh, docs/HEADLESS_HAMILTON.md)
GAME = os.environ.get("MKX_GAME_DIR") or r"C:\Program Files (x86)\Steam\steamapps\common\MK10\Binaries\Retail"
OPTIONS = Path.home() / "AppData" / "Roaming" / "MK10" / "options.ini"

FOCUS_ONLY_JS = r"""
// 3. keep running unfocused. Loaded as its own script once the game's main
// window is up: installed at start-up (even switched off) these per-message
// hooks made 3 of 4 copies hang at load with the main window minimized (12-03)
var hwnd = ptr('%HWND%'), focusOn = true;
var mk = Process.getModuleByName('MK10.exe');
var user32 = null;
function hookUser32() {
    if (user32 !== null) return;
    user32 = Process.findModuleByName('user32.dll');
    if (user32 === null) return;
    ['GetForegroundWindow', 'GetActiveWindow', 'GetFocus'].forEach(function (n) {
        Interceptor.attach(user32.getExportByName(n), {onLeave: function (r) {
            if (focusOn && !hwnd.isNull()) r.replace(hwnd);
        }});
    });
}
// hooked once, now: user32 is an import of MK10.exe, loaded before this runs.
// (A timer polling Process.findModuleByName takes the loader lock from the
// script thread; with a game thread holding that lock inside one of these
// hooks, both waited forever - the copies that hung at load, 12-03.)
hookUser32();
if (user32 === null) send({error: 'user32 not loaded'});
Interceptor.attach(mk.base.add(ptr('0x1648f00')), {onEnter: function (args) {
    if (!focusOn) return;
    var msg = args[1].toUInt32() & 0xFFFF, w = args[2].toUInt32();
    if ((msg === 0x0006 && (w & 0xFFFF) === 0) || (msg === 0x001C && w === 0) ||
        msg === 0x0008 || (msg === 0x0086 && w === 0)) {
        args[1] = ptr(0);
    }
}});
send({late: 'focus hooks in'});
"""

JS_CLOCK = r"""
var speed = 1.0;
var kb = Process.getModuleByName('KERNELBASE.dll');
// 4. clock speed. Loaded late too: a JS callback on every time query from
// ~70 threads during loading starved or deadlocked the copy (12-03) (re-based on change so it never jumps backwards)
var baseReal = null, baseFake = null, tReal = null, tFake = null, inQpc = false;
var ntdll = Process.getModuleByName('ntdll.dll');
var qpcFn = new NativeFunction(ntdll.getExportByName('RtlQueryPerformanceCounter'), 'int', ['pointer']);
var tickFn = new NativeFunction(kb.getExportByName('GetTickCount64'), 'uint64', []);
function qpcNow() { var b = Memory.alloc(8); inQpc = true; qpcFn(b); inQpc = false; return b.readS64().toNumber(); }
function tickNow() { return parseInt(tickFn().toString()); }
rebase = function (s) {
    if (baseReal !== null) { var r = qpcNow(); baseFake += (r - baseReal) * speed; baseReal = r; }
    if (tReal !== null) { var q = tickNow(); tFake += (q - tReal) * speed; tReal = q; }
    speed = s;
}
Interceptor.attach(ntdll.getExportByName('RtlQueryPerformanceCounter'), {
    onEnter: function (args) { this.p = args[0]; },
    onLeave: function () {
        if (inQpc || this.p.isNull()) return;
        var real = this.p.readS64().toNumber();
        if (baseReal === null) { baseReal = real; baseFake = real; }
        this.p.writeS64(Math.floor(baseFake + (real - baseReal) * speed));
    }
});
function tick(real) { if (tReal === null) { tReal = real; tFake = real; } return Math.floor(tFake + (real - tReal) * speed); }
Interceptor.attach(kb.getExportByName('GetTickCount'), {onLeave: function (r) { r.replace(ptr(tick(r.toUInt32()) >>> 0)); }});
Interceptor.attach(kb.getExportByName('GetTickCount64'), {onLeave: function (r) { r.replace(ptr('0x' + tick(parseInt(r.toString())).toString(16))); }});
Interceptor.attach(kb.getExportByName('SleepEx'), {onEnter: function (args) {
    var ms = args[0].toUInt32();
    if (speed !== 1.0 && ms !== 0xFFFFFFFF && ms > 0) args[0] = ptr(Math.max(0, Math.floor(ms / speed)));
}});

recv('cmd', function onCmd(m) {
    if (m.speed !== undefined) rebase(m.speed);
    send({speed: speed});
    recv('cmd', onCmd);
});
send({late: 'JS clock in'});
"""

# focus hooks + JS clock (one script, as before); --native-clock loads
# FOCUS_ONLY_JS + tools/clock_native.js instead
NL = chr(10)
FOCUS_JS = JS_CLOCK.replace("var speed = 1.0;" + NL, "var speed = 1.0;" + NL + "function rebase(x) { speed = x; }" + NL + FOCUS_ONLY_JS + NL, 1)
NATIVE_CLOCK_JS = (ROOT / "tools" / "clock_native.js").read_text().replace("%HOOKS%", "all")
NET_CACHE_JS = (ROOT / "tools" / "net_cache.js").read_text()

JS = r"""
var mk = Process.getModuleByName('MK10.exe');
var kb = Process.getModuleByName('KERNELBASE.dll');
function str(p) { try { return p.isNull() ? null : p.readAnsiString(); } catch (e) { return null; } }

// 0. never pause on focus loss, from the first frame (12-10). On every window message
// FWindowsViewport::ViewportWndProc compares GetForegroundWindow() with its window; at +0xb2
// 'je' takes the "ours is in front" branch, otherwise it sets SetOutOfFocus(1) and
// G_HVS_bPauseLock (controllers zeroed, FG_GAME_INFO::PauseToggleCheck opens the pause menu).
// Patched to 'nop; jmp' (same rel32), so that branch is always taken; its pause state starts
// false and never turns true. Windowed copies have no other focus pause (WM_KILLFOCUS pauses in
// fullscreen only; data/ghidra/decomp_focus). Next to his Steam game, his game took the
// foreground back ~1 s after a copy's window opened, before the late focus hooks load, and 2 of 3
// copies came up paused. Copies only: his game is never patched.
(function () {
    var at = mk.base.add(ptr('0x164bea2'));
    var b = at.readByteArray(6), u = new Uint8Array(b);
    if (u[0] === 0x0F && u[1] === 0x84 && u[2] === 0x90 && u[3] === 0 && u[4] === 0 && u[5] === 0) {
        Memory.patchCode(at, 2, function (code) { code.writeByteArray([0x90, 0xE9]); });
        send({early: 'no focus pause'});
    } else {
        send({error: 'focus pause patch skipped: unexpected bytes ' + Array.prototype.map.call(u, function (x) { return ('0' + x.toString(16)).slice(-2); }).join(' ')});
    }
})();

// 1. own single-instance mutex
Interceptor.attach(kb.getExportByName('CreateMutexA'), {onEnter: function (args) {
    if (str(args[2]) === 'UnrealEngine3_MK10') {
        this.keep = Memory.allocAnsiString('UnrealEngine3_MK10_' + Process.id);
        args[2] = this.keep;
    }
}});
// 1b. own async-loader wake-up event. FAsyncCreateExportsThread::Init creates
// it as CreateEventA(.., "CreateExportsThreadWaitEvent") and QueuePackage sets
// it; with one name for every copy, an idle copy's loader worker swallowed a
// loading copy's SetEvent and the loading copy waited forever in
// FAsyncPackage::Tick (12-03: second copies stalled or took ~90 s to load).
// Other named objects MK10.exe's own code creates or opens are reported once.
var mkLo = mk.base, mkHi = mk.base.add(mk.size);
var OWN_EVENTS = {'CreateExportsThreadWaitEvent': 1};
var seenNames = {};
function fromGame(ra) { return ra.compare(mkLo) >= 0 && ra.compare(mkHi) < 0; }
var k32m = Process.getModuleByName('KERNEL32.DLL');
[['CreateEventA', 3], ['OpenEventA', 2], ['CreateSemaphoreA', 3]].forEach(function (f) {
    // KERNELBASE has CreateEventA / OpenEventA; CreateSemaphoreA is KERNEL32's own
    var fn = kb.findExportByName(f[0]) || k32m.findExportByName(f[0]);
    if (fn === null) { send({warning: 'no export ' + f[0]}); return; }
    Interceptor.attach(fn, {onEnter: function (args) {
        if (!fromGame(this.returnAddress)) return;
        var n = str(args[f[1]]);
        if (n === null) return;
        if (OWN_EVENTS[n]) {
            this.keep = Memory.allocAnsiString(n + '_' + Process.id);
            args[f[1]] = this.keep;
        }
        if (!seenNames[f[0] + n]) { seenNames[f[0] + n] = 1; send({named: f[0], name: n, renamed: !!OWN_EVENTS[n]}); }
    }});
});
// 2. own web-request cache files
var rdr = mk.base.add(ptr('0x33bcf40')), wtr = mk.base.add(ptr('0x33bcf48'));
globalThis.keepR = Memory.allocAnsiString('WebRequests_' + Process.id + '.cache');
globalThis.keepW = Memory.allocAnsiString('WebRequestsB_' + Process.id + '.cache');
Interceptor.attach(mk.base.add(ptr('0xb98130')), {onEnter: function () {
    rdr.writePointer(globalThis.keepR);
    wtr.writePointer(globalThis.keepW);
}});
var hwnd = ptr('0'), focusOn = false, speed = 1.0;
function rebase(x) { speed = x; }
// OFFLINE: outside connections fail at once (a training copy has no business
// online; a second copy spent minutes in online calls at the legal screen and
// the main menu, 12-03). Loopback stays open in case Steam needs it.
if (%OFFLINE%) {
    var ws2 = Process.findModuleByName('WS2_32.dll');
    if (ws2 === null) { try { ws2 = Module.load('ws2_32.dll'); } catch (e) {} }
    var blocked = 0;
    function block(sa) {
        var fam = sa.readU16();
        if (fam === 2) {                                   // AF_INET
            var ip = sa.add(4).readU8();
            if (ip !== 127) { sa.add(2).writeU16(0x0100); sa.add(4).writeU32(0x0100007f); return true; }   // -> 127.0.0.1:1
        } else if (fam === 23) {                           // AF_INET6
            var lo = sa.add(8).readByteArray(16);
            var b = new Uint8Array(lo), loop = true;
            for (var i = 0; i < 15; i++) if (b[i] !== 0) loop = false;
            if (!(loop && b[15] === 1)) {
                sa.add(2).writeU16(0x0100);
                for (var j = 0; j < 15; j++) sa.add(8 + j).writeU8(0);
                sa.add(23).writeU8(1);
                return true;
            }
        }
        return false;
    }
    if (ws2 !== null) {
        ['connect', 'WSAConnect'].forEach(function (n) {
            var f = ws2.findExportByName(n);
            if (f) Interceptor.attach(f, {onEnter: function (args) { if (block(args[1])) blocked++; }});
        });
        var cex = null;
        send({offline: 'outside connections blocked'});
    } else send({error: 'ws2_32 not found'});
}
// crash reporting: access violations and other non-'system' exceptions, with
// the game address (the launcher names it from the PDB)
Process.setExceptionHandler(function (d) {
    if (d.type === 'system') return false;          // debug prints / C++ exceptions
    var m = Process.findModuleByAddress(d.address);
    var where = m === null ? d.address.toString() : (m.name === 'MK10.exe'
        ? 'MK10:' + d.address.sub(m.base).add(0x140000000).toString(16) : m.name + '+' + d.address.sub(m.base).toString(16));
    var st = [];
    try { st = Thread.backtrace(d.context, Backtracer.FUZZY).slice(0, 10).map(function (a) {
        var mm = Process.findModuleByAddress(a);
        return mm === null ? a.toString() : (mm.name === 'MK10.exe' ? 'MK10:' + a.sub(mm.base).add(0x140000000).toString(16) : mm.name + '+' + a.sub(mm.base).toString(16));
    }); } catch (e) {}
    send({crash: d.type, at: where, memory: d.memory ? d.memory.operation + ' ' + d.memory.address : null, stack: st});
    return false;
});
// 5. this copy's controller: XInputGetState / XInputGetCapabilities read a
// shared-memory block "mkx_pad_<slot>" written by mkx/hookpad.py; every other
// controller (real or virtual) is hidden from this copy. With P2 (--p2-pad)
// XInput index 1 reads a second block "mkx_pad_<slot>_p2" (player 2's
// controller: tools/p2_clone.py; jump_to_practice --enemy 2 binds it)
var SLOT = %SLOT%;
var P2 = %P2%;
//
// Lockstep gate (12-05): at speed 8 a copy is CPU-bound and polls the pad for
// the next frame right after the last one, so a quarter of the bot's inputs
// (measured: 6 of 24 at 8x, 2 of 24 at 4x, 0 of 16 at 1x) reached the game a
// frame late. Block layout (mkx/hookpad.py): XINPUT_STATE 16 bytes, u32
// connected at +16, u32 ack at +20 (the fight frame the bot has answered: its
// input for the next frame is in), u32 lock at +24 (1 = wait for the bot),
// u32 polled at +28 (written HERE: the fight frame at this pad's latest poll,
// set as the poll starts, before any wait). The copy polls once per frame,
// after the frame's simulation and drawing; the fight frame counter moves
// early in the simulation and the fighters' state is written after it, so a
// bot that read on the counter change sometimes saw half a frame (12-05 poll
// trace: every 'late' press was a read 0.51-0.57 ms after the poll, the move
// had started on time). With lock on the bot reads once polled has reached
// the new frame: the frame is finished and the copy is waiting for it.
// With lock set, a poll waits until ack >= the fight frame (GameInfo +0xD0):
// polled before the frame counter moves, that is the bot's answer to the frame
// it has seen; polled after, the state is already final and the bot answers it.
// Safety: at most 25 ms per poll, none while ack has not moved for 250 ms
// (the bot is gone), none if the frame counter goes back (a new fight). Time
// from KUSER_SHARED_DATA.InterruptTime (100 ns): QPC and the tick counts are
// the sped-up clock in this copy. In C (CModule): a JS wait would hold Frida's
// JS lock against the game's other hooked threads.
var padView = null, padView2 = null;
var k32 = Process.getModuleByName('kernel32.dll');
var OpenFileMappingW = new NativeFunction(k32.getExportByName('OpenFileMappingW'), 'pointer', ['uint32', 'int', 'pointer']);
var MapViewOfFile = new NativeFunction(k32.getExportByName('MapViewOfFile'), 'pointer', ['pointer', 'uint32', 'uint32', 'uint32', 'size_t']);
// Poll trace (12-05): pgap counts, per pad-1 poll, how far the fight frame
// moved since the previous poll (0, 1, 2, 3+); ring = the last 2048 pad-1
// polls, 32 bytes each (frame/ack on entry, frame/ack on exit, interrupt time
// in/out low 32 bits, buttons returned, flags 1 waited 2 timeout 4 lock on,
// packet number). The block's address goes to the log as gateMem.
var GATE_RING = 2048;
var GATE_SIZE = 168 + 32 * GATE_RING;
var gateMem = Memory.alloc(GATE_SIZE);
for (var gi_ = 0; gi_ < GATE_SIZE; gi_ += 8) gateMem.add(gi_).writeU64(0);
gateMem.add(16).writePointer(Process.getModuleByName('MK10.exe').base.add(0x30DBA00));   // &GameInfo pointer
gateMem.add(160).writeS64(-1);                                                             // last polled frame: none
var gateCode = `
#include <glib.h>
typedef struct {
    guint32 frame_in, ack_in, frame_out, ack_out, t_in, t_out;
    guint16 buttons, flags;
    guint32 packet;
} Ent;
typedef struct {
    volatile guint64 view[2];       /* pad blocks, 0 until opened */
    volatile guint64 gi_ptr;        /* address of the GameInfo pointer */
    volatile gint64 last_ack[2];
    volatile guint64 ack_at[2];     /* interrupt time of the last ack change */
    volatile guint64 polls[2], waits[2], timeouts[2], waited[2];
    volatile guint64 ring_idx;      /* +120 */
    volatile guint64 pgap[4];       /* +128 */
    volatile gint64 last_pf;        /* +160 */
    Ent ring[2048];                 /* +168 */
} Gate;
extern Gate gate;
/* GATE_YIELD (MKX_GATE_YIELD=1, 12-15 Hamilton): after a short spin the wait gives up its time slice, so on a
   full machine the bot (and its Wine server) that the copy waits for can run there (sched_yield under Wine) */
#define GATE_YIELD %GATE_YIELD%
extern int SwitchToThread(void);

static guint64 now100(void) { return *(volatile guint64 *) 0x7FFE0008ULL; }

guint32 xinput_get_state(guint32 idx, guint8 * st) {
    if (idx > 1) return 1167;
    volatile guint8 * v = (volatile guint8 *) gate.view[idx];
    if (v == 0 || *(volatile guint32 *) (v + 16) != 1) return 1167;
    gate.polls[idx]++;
    guint64 gi = gate.gi_ptr != 0 ? *(volatile guint64 *) gate.gi_ptr : 0;
    guint32 frame = gi != 0 ? *(volatile guint32 *) (gi + 0xD0) : 0;
    guint32 ack = *(volatile guint32 *) (v + 20);
    guint32 lock = *(volatile guint32 *) (v + 24);
    guint64 t = now100();
    guint32 frame_in = frame, ack_in = ack, t_in = (guint32) t;
    if (gi != 0) *(volatile guint32 *) (v + 28) = frame;    /* polled: before any wait */
    guint16 flags = lock == 1 ? 4 : 0;
    if (lock == 1 && gi != 0) {
        if ((gint64) ack != gate.last_ack[idx]) { gate.last_ack[idx] = ack; gate.ack_at[idx] = t; }
        if (ack < frame && t - gate.ack_at[idx] < 2500000ULL) {
            guint64 t0 = t;
            gate.waits[idx]++;
            flags |= 1;
            for (guint32 spin = 0;; spin++) {
                __asm__ __volatile__("pause");
                ack = *(volatile guint32 *) (v + 20);
                if (ack >= frame) break;
                if (*(volatile guint32 *) (gi + 0xD0) < frame) break;
                if (now100() - t0 > 250000ULL) { gate.timeouts[idx]++; flags |= 2; break; }
                if (GATE_YIELD && spin >= 64) SwitchToThread();
            }
            t = now100();
            gate.waited[idx] += t - t0;
            if ((gint64) ack != gate.last_ack[idx]) { gate.last_ack[idx] = ack; gate.ack_at[idx] = t; }
        }
    }
    for (int i = 0; i < 16; i++) st[i] = v[i];
    if (idx == 0) {
        if (gi != 0) {
            gint64 d = (gint64) frame_in - gate.last_pf;
            if (gate.last_pf >= 0 && d >= 0) gate.pgap[d > 3 ? 3 : d]++;
            gate.last_pf = (gint64) frame_in;
        }
        guint64 k = gate.ring_idx;
        gate.ring_idx = k + 1;
        Ent * e = &gate.ring[k & 2047];
        e->frame_in = frame_in;
        e->ack_in = ack_in;
        e->frame_out = gi != 0 ? *(volatile guint32 *) (gi + 0xD0) : 0;
        e->ack_out = *(volatile guint32 *) (v + 20);
        e->t_in = t_in;
        e->t_out = (guint32) now100();
        e->buttons = (guint16) (st[4] | (st[5] << 8));
        e->flags = flags;
        e->packet = (guint32) (st[0] | (st[1] << 8) | (st[2] << 16) | ((guint32) st[3] << 24));
    }
    return 0;
}
`;
var gateMod = null;
var padName = Memory.allocUtf16String('mkx_pad_' + SLOT);
function openPad() {
    if (padView !== null) return true;
    var h = OpenFileMappingW(6, 0, padName);         // read + write: the copy writes 'polled' (+28)
    if (h.isNull()) return false;
    var v = MapViewOfFile(h, 2, 0, 0, 32);
    if (v.isNull()) return false;
    padView = v;
    gateMem.writePointer(v);
    send({padOpen: 'mkx_pad_' + SLOT});
    return true;
}
var padName2 = Memory.allocUtf16String('mkx_pad_' + SLOT + '_p2');
function openPad2() {
    if (padView2 !== null) return true;
    if (!P2) return false;
    var h = OpenFileMappingW(6, 0, padName2);
    if (h.isNull()) return false;
    var v = MapViewOfFile(h, 2, 0, 0, 32);
    if (v.isNull()) return false;
    padView2 = v;
    gateMem.add(8).writePointer(v);
    send({padOpen: 'mkx_pad_' + SLOT + '_p2'});
    return true;
}
function viewFor(idx) {
    if (idx === 0) return openPad() ? padView : null;
    if (idx === 1) return openPad2() ? padView2 : null;
    return null;
}
var gateSeen = [0, 0, 0, 0, 0, 0, 0, 0], pgapSeen = [0, 0, 0, 0];
function gateReport() {
    // every 10 s while the gate did anything: polls, waits, timeouts, ms waited per pad
    var out = {}, any = false;
    for (var i = 0; i < 2; i++) {
        var polls = gateMem.add(56 + 8 * i).readU64().toNumber(), waits = gateMem.add(72 + 8 * i).readU64().toNumber();
        var tos = gateMem.add(88 + 8 * i).readU64().toNumber(), w = gateMem.add(104 + 8 * i).readU64().toNumber();
        var d = [polls - gateSeen[4 * i], waits - gateSeen[4 * i + 1], tos - gateSeen[4 * i + 2], w - gateSeen[4 * i + 3]];
        gateSeen[4 * i] = polls; gateSeen[4 * i + 1] = waits; gateSeen[4 * i + 2] = tos; gateSeen[4 * i + 3] = w;
        if (d[1] || d[2]) { any = true; out['pad' + (i + 1)] = {polls: d[0], waits: d[1], timeouts: d[2], ms: Math.round(d[3] / 10000)}; }
    }
    var pg = [0, 1, 2, 3].map(function (j) { return gateMem.add(128 + 8 * j).readU64().toNumber(); });
    var dpg = pg.map(function (x, j) { return x - pgapSeen[j]; });
    pgapSeen = pg;
    if (any) { out.pgap = dpg; send({gate: out}); }
}
var xinputHooked = false;
function hookXInput() {
    if (xinputHooked || SLOT < 0) return;
    var xm = Process.findModuleByName('XINPUT9_1_0.dll');
    if (xm === null) return;
    xinputHooked = true;
    gateMod = new CModule(gateCode, {gate: gateMem, SwitchToThread: k32.getExportByName('SwitchToThread')});
    // open the pad blocks as soon as the bot makes them (the C hook reads 0 until then)
    setInterval(function () { openPad(); openPad2(); }, 500);
    setInterval(gateReport, 10000);
    Interceptor.replace(xm.getExportByName('XInputGetState'), gateMod.xinput_get_state);
    send({gateMem: gateMem.toString()});
    Interceptor.replace(xm.getExportByName('XInputGetCapabilities'), new NativeCallback(function (idx, flags, caps) {
        if (viewFor(idx) === null) return 1167;
        // XINPUT_CAPABILITIES: Type, SubType, Flags (u16), Gamepad (12 bytes), Vibration (4 bytes)
        for (var i = 0; i < 20; i++) caps.add(i).writeU8(0);
        caps.writeU8(1); caps.add(1).writeU8(1);
        caps.add(4).writeU16(0xF3FF); caps.add(6).writeU8(255); caps.add(7).writeU8(255);
        return 0;
    }, 'uint32', ['uint32', 'uint32', 'pointer']));
    send({xinput: 'hooked, slot ' + SLOT + (P2 ? ' + P2 pad' : '')});
}
hookXInput();
if (SLOT >= 0 && !xinputHooked) send({error: 'XINPUT9_1_0 not loaded'});
recv('cmd', function onCmd(m) {
    if (m.speed !== undefined) rebase(m.speed);
    if (m.hwnd !== undefined) hwnd = ptr(m.hwnd);
    if (m.focus !== undefined) focusOn = m.focus;
    send({speed: speed, hwnd: hwnd.toString(), focus: focusOn});
    recv('cmd', onCmd);
});
send({ready: Process.id});
"""


_SYMS = None


def pdb_name(text: str) -> str:
    """Replace MK10:<va> in text with the PDB function name + offset."""
    import bisect
    import re
    global _SYMS
    if _SYMS is None:
        addrs, names = [], []
        f = ROOT / "data" / "pdb" / "symbols.tsv"
        if f.exists():
            for line in f.open(encoding="utf-8"):
                a, size, tag, name = line.rstrip('\n').split('\t', 3)
                if tag in ("5", "10"):
                    addrs.append(int(a, 16)); names.append(name)
        _SYMS = (addrs, names)
    addrs, names = _SYMS

    def sub(m):
        va = int(m.group(1), 16)
        i = bisect.bisect_right(addrs, va) - 1
        return f"{names[i]}+{va - addrs[i]:#x}" if i >= 0 else m.group(0)
    return re.sub(r"MK10:([0-9a-f]+)", sub, text)


def main_window(pid: int) -> int:
    """The game's own window once it is up (not the 600x400 splash)."""
    import win32gui
    import win32process
    found = []

    def cb(h, _):
        if win32gui.IsWindowVisible(h) and win32process.GetWindowThreadProcessId(h)[1] == pid:
            l, t, r, b = win32gui.GetWindowRect(h)
            if l > -30000 and (r - l) * (b - t) > 900 * 500:
                found.append(h)
    win32gui.EnumWindows(cb, None)
    return found[0] if found else 0


def game_window_up(pid: int) -> bool:
    """The copy's own window is up, at any size from 640x360 (the splash is 600x400):
    the window is made from options.ini, so the copy has read its training file."""
    import win32gui
    import win32process
    found = []

    def cb(h, _):
        if win32gui.IsWindowVisible(h) and win32process.GetWindowThreadProcessId(h)[1] == pid:
            l, t, r, b = win32gui.GetWindowRect(h)
            if l > -30000 and r - l >= 640 and b - t >= 360:
                found.append(h)
    win32gui.EnumWindows(cb, None)
    return bool(found)


def load_late(session, pid, h, native, tag, net=False):
    """Focus hooks + clock into a copy that is past its load; returns the script
    that takes speed commands. native: tools/clock_native.js (compiled C) in
    place of the JS clock (12-03: the JS clock tops out near 6x). net: the
    connection check cached too (tools/net_cache.js, --net-cache)."""
    def on(m, d):
        print(f"[{pid}] {tag}:", m.get("payload", m), flush=True)
    extra = []
    if net:
        ns = session.create_script(NET_CACHE_JS)
        ns.on("message", on)
        ns.load()
        extra = [ns]
    if not native:
        fs = session.create_script(FOCUS_JS.replace('%HWND%', hex(h)))
        fs.on("message", on)
        fs.load()
        return [fs] + extra, fs
    fs = session.create_script(FOCUS_ONLY_JS.replace('%HWND%', hex(h)))
    fs.on("message", on)
    fs.load()
    cs = session.create_script(NATIVE_CLOCK_JS)
    cs.on("message", on)
    cs.load()
    return [fs, cs] + extra, cs


def parse_fighters(spec: str) -> list | None:
    """'char_scorpion_a:Hellfire,char_subzero_a:Grandmaster' -> jump_to_practice
    fighters; '' or 'keep' -> None (keep whoever the game has)."""
    from jump_to_practice import trait_name
    if not spec or spec == "keep":
        return None
    out = []
    for side in spec.split(","):
        ch, _, var = side.strip().partition(":")
        out.append([ch or None, trait_name(ch, var) if (ch and var) else None, -1])
    if len(out) == 2 and out[0][0] and out[1][0]:
        out[0][2], out[1][2] = 0, int(out[0][0] == out[1][0])    # P2 alt palette in a mirror
    return out


def hang_capture(pid: int, label: str, why: str = "") -> None:
    """tools/hang_capture.py on this copy, in its own process (a stuck step cannot stop
    the launcher), before anything kills it: picture, stacks, named objects, loader
    globals, the machine (12-07: the loading-screen hang, cause not found)."""
    try:
        r = subprocess.run([sys.executable, "-u", str(ROOT / "tools" / "hang_capture.py"), str(pid), label,
                            "--why", why[:4000]], cwd=ROOT, capture_output=True, text=True,
                           errors="replace", timeout=150)
        lines = r.stdout.strip().splitlines()
        print(f"[{pid}] " + (lines[-1] if lines else f"hang capture: exit {r.returncode} {r.stderr.strip()[-300:]}"),
              flush=True)
    except Exception as e:
        print(f"[{pid}] hang capture failed: {e!r}", flush=True)


def practice_jump(pid: int, spec: str, done: threading.Event | None = None) -> None:
    """Straight into a Practice fight with the Very Hard AI dummy (no menus);
    P1 is bound to the hooked pad's slot afterwards (jump_to_practice.bind_pad).
    Sets `done` once in the fight (the launcher then adds the focus hooks)."""
    from jump_to_practice import jump_to_practice
    dead = 0
    for attempt in range(5):
        try:
            r = jump_to_practice(pid, enemy=1, difficulty=4, fighters=parse_fighters(spec))
            print(f"[{pid}] practice: {r}", flush=True)
            if done is not None:
                done.set()
            return
        except (Exception, SystemExit) as e:      # a failed jump must not end the launcher
            print(f"[{pid}] practice jump failed (try {attempt + 1}): {e!r}", flush=True)
            if "dead fight" in str(e):
                # 12-06: a copy whose first fight came up with nobody in it stayed
                # that way on every later jump (4 of 4); 12-14 (deadfights agent,
                # data/agents/1214_0438_deadfights): the second jump was dead again in
                # 31 of 31 copies. So give up at once, so whoever launched it starts a
                # new copy (a new process is the only thing that ever came up live)
                dead += 1
                hang_capture(pid, f"dead{dead}", str(e))
                if dead >= 1:
                    print(f"[{pid}] dead fight: giving up on this copy", flush=True)
                    return
            elif "jump not made" not in str(e):
                return
            time.sleep(3.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--options", default="", help="options.ini to put in place first")
    ap.add_argument("--bare", action="store_true", help="no hooks at all (tests)")
    ap.add_argument("--offline", action="store_true", help="block outside network connections")
    ap.add_argument("--game-args", default="", help="extra command line for MK10.exe, e.g. -nostartupmovies")
    ap.add_argument("--minimal", action="store_true", help="only the two patches a second copy needs (tests)")
    ap.add_argument("--no-clock", action="store_true", help="leave the clock alone (tests)")
    ap.add_argument("--no-focus-hooks", action="store_true", help="do not install the focus hooks (tests)")
    ap.add_argument("--late", action="store_true", help="once loaded: clock speed + keep running unfocused")
    ap.add_argument("--late-after", type=float, default=40.0, help="seconds after launch to add the late hooks")
    ap.add_argument("--native-clock", action="store_true", help="late hooks use the compiled clock (tools/clock_native.js)")
    ap.add_argument("--net-cache", action="store_true",
                    help="with the late hooks: cache the game's per-frame connection check for 2 s "
                         "(tools/net_cache.js; for copies under Wine, where each check costs ~20 driver calls)")
    ap.add_argument("--slot", type=int, default=-1, help="controller block mkx_pad_<slot> (mkx/hookpad.py); -1 = normal controllers")
    ap.add_argument("--p2-pad", action="store_true",
                    help="a second hooked controller (XInput index 1, block mkx_pad_<slot>_p2) for player 2 "
                         "(tools/p2_clone.py; tools/jump_to_practice.py --enemy 2)")
    ap.add_argument("--practice", default=None, metavar="FIGHTERS",
                    help="once on the title screen, jump straight into Practice vs the Very Hard AI "
                         "(tools/jump_to_practice.py): 'char_scorpion_a:Hellfire,char_scorpion_a:Hellfire', "
                         "or 'keep'. Later jumps: a line 'practice FIGHTERS' in the commands file")
    a = ap.parse_args()
    keep = None
    if a.slot >= 0:
        keep = mmap.mmap(-1, 32, tagname=f'mkx_pad_{a.slot}')   # created here so the copy can open it at once
        # neutral and *connected* from the start: if the copy's device scan sees
        # "connected" capabilities but a "not connected" state it drops the pad
        # until the next device change (12-03: input only arrived after a replug)
        keep.seek(0)
        keep.write(struct.pack("<IHBBhhhhI", 1, 0, 0, 0, 0, 0, 0, 0, 1))
    keep2 = None
    if a.slot >= 0 and a.p2_pad:
        keep2 = mmap.mmap(-1, 32, tagname=f'mkx_pad_{a.slot}_p2')     # P2's, connected and neutral too
        keep2.seek(0)
        keep2.write(struct.pack("<IHBBhhhhI", 1, 0, 0, 0, 0, 0, 0, 0, 1))
    dev = frida.get_local_device()
    guard = None
    if a.options:
        # the training settings only while the copy starts, then the player's own back
        # (mkx/game_options.py; before 12-06 every launch left his game on these)
        guard = game_options.Guard(ROOT / a.options, OPTIONS, log=lambda s: print(s, flush=True))
        guard.before_launch()
    pid = None
    try:
        pid = dev.spawn([GAME + r"\MK10.exe"] + a.game_args.split(), cwd=GAME)
        print(f"spawned: pid {pid}", flush=True)     # tools/train_copies.py closes it if this launch dies
        if guard is not None:
            guard.exclude.add(pid)
        session = dev.attach(pid)
        script = session.create_script("send({ready: Process.id});" if a.bare else JS.replace('%SLOT%', str(a.slot)).replace('%P2%', 'true' if a.p2_pad and a.slot >= 0 else 'false').replace('%OFFLINE%', 'true' if a.offline else 'false')
            .replace('%GATE_YIELD%', '1' if os.environ.get('MKX_GATE_YIELD') == '1' else '0'))
        script.on("message", lambda m, d: print(f"[{pid}]", pdb_name(str(m.get("payload", m))), flush=True))
        script.load()
        dev.resume(pid)
        cmd = ROOT / "data" / "copies" / f"{pid}.cmd"
        cmd.parent.mkdir(parents=True, exist_ok=True)
        print(f"copy started: pid {pid}; commands in {cmd}", flush=True)
    except BaseException:
        # 12-07: on a full disk Frida could not unpack its agent, the attach failed and
        # the game spawned a moment before was left running where the watchdog could
        # not see it (no pid in the log): 11 copies piled up. Close it here.
        if pid is not None:
            try:
                dev.kill(pid)
            except Exception:
                try:
                    psutil.Process(pid).kill()
                except psutil.Error:
                    pass
        if guard is not None:
            guard.after_startup()
        raise
    gone = {"flag": False}
    session.on("detached", lambda *x: gone.update(flag=True))
    t0, focus_sent = time.time(), False
    practice_pending = a.practice is not None and not a.bare
    in_fight = threading.Event()
    up_at = None
    while not gone["flag"]:
        if guard is not None:
            if not guard.startup_done:
                # his settings back 3 s after the copy's window is up (2 min at most)
                if up_at is None and game_window_up(pid):
                    up_at = time.time()
                if (up_at is not None and time.time() - up_at > 3.0) or time.time() - t0 > 120:
                    guard.after_startup()
            else:
                guard.check()
        if practice_pending and main_window(pid):
            # title screen: ~1.2 GB; the intros sit at ~820-890 MB (12-03, tools/wait_title.py)
            if psutil.Process(pid).memory_info().rss > 1100 * 2**20:
                practice_pending = False
                # MKX_JUMP_DELAY (12-14, Hamilton): a longer wait on the title screen before the jump, to test
                # whether dead fights (the fight's load never ends) are a race with the title screen's own loading
                time.sleep(float(os.environ.get("MKX_JUMP_DELAY") or 2.0))
                threading.Thread(target=practice_jump, args=(pid, a.practice, in_fight), daemon=True).start()
        if in_fight.is_set() and not focus_sent and not a.no_focus_hooks:
            # In the fight, past the load: keep running (and reading the pad) when
            # another window is in front. Without these a click elsewhere pauses
            # the copy and zeroes its controllers (12-03, copy B; FEngineLoop::Tick
            # skips Input::UpdateControllers while G_HVS_bPauseLock / bOutOfFocus).
            # Compiled clock: the JS one costs a callback per time query.
            h = main_window(pid)
            keep_late, script = load_late(session, pid, h, True, "late", a.net_cache)
            focus_sent = True
            print(f"[{pid}] in the fight: focus hooks + native clock on (window {h:#x})", flush=True)
        if a.late and not a.bare and not focus_sent:
            h = main_window(pid)
            if h and time.time() - t0 > a.late_after:
                keep_late, script = load_late(session, pid, h, a.native_clock, "late", a.net_cache)
                script.post({"type": "cmd", "speed": a.speed})   # speed commands go to the late script from now on
                focus_sent = True
                print(f"[{pid}] main window {h:#x} up after {time.time() - t0:.0f} s: clock + focus hooks on", flush=True)
        lines = take_lines(cmd) if cmd.exists() else []    # (a read + delete here crashed copy C, 12-03)
        if lines:
            for line in lines:
                w = line.split()
                if w and w[0] == "late" and not focus_sent and not a.bare:
                    # clock + focus hooks, on demand - once the copy is in its fight.
                    # Attached during the intros they stalled it (12-03, twice)
                    h = main_window(pid)
                    keep_late, script = load_late(session, pid, h, a.native_clock or "native" in w[1:], "late", a.net_cache)
                    focus_sent = True
                    print(f"[{pid}] late hooks on (window {h:#x})", flush=True)
                if w and w[0] == "speed":
                    script.post({"type": "cmd", "speed": float(w[1])})
                elif w and w[0] == "practice":
                    threading.Thread(target=practice_jump, args=(pid, w[1] if len(w) > 1 else "keep", in_fight),
                                     daemon=True).start()
                elif w and w[0] == "quit":
                    psutil.Process(pid).terminate()
        time.sleep(0.2)
    print(f"copy {pid} ended", flush=True)
    if guard is not None:
        guard.after_startup()           # (does nothing if done)
        guard.check(force=True)         # a write the copy made on its way out
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

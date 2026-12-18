r"""Draw only every Nth frame in a running copy, and stay attached.

MK10 frees per-frame data only when the world is drawn: with drawing off a
copy grew 13-36 MB/s (12-03), and one drawn frame gave it all back. So
skipping all drawing leaks; drawing 1 frame in N keeps most of the speed and
lets the cleanup run. UMwyGameViewportClient::Draw (0x1409413D0, PDB) is
replaced (Interceptor.replaceFast) by compiled C that calls the original
only on every Nth call. N: 1 = every frame (normal), 0 = never (leaks).

    "C:\Program Files\Python312\python.exe" tools\draw_throttle.py PID N
Commands: data/copies/<pid>.draw, one line: every N | quit
"""
import sys
import time
from pathlib import Path

import frida

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx.cmdfile import take_lines  # noqa: E402

JS = r"""
var code = `
#include <glib.h>
typedef void (*DrawFn)(void * self, void * viewport, void * canvas);
extern volatile gint64 draw_ctl[4];      /* 0: N, 1: calls, 2: drawn */
extern DrawFn draw_orig;
void draw_every(void * self, void * viewport, void * canvas) {
    gint64 n = draw_ctl[0];
    gint64 c = draw_ctl[1] + 1;
    draw_ctl[1] = c;
    if (n == 1 || (n > 1 && (c % n) == 0)) {
        draw_ctl[2] = draw_ctl[2] + 1;
        draw_orig(self, viewport, canvas);
    }
}
`;
var ctl = Memory.alloc(32);
for (var i = 0; i < 32; i += 8) ctl.add(i).writeS64(0);
ctl.writeS64(%N%);
var origSlot = Memory.alloc(8);
var cm = new CModule(code, { draw_ctl: ctl, draw_orig: origSlot });
globalThis.keep = [cm, ctl, origSlot];
var target = Process.getModuleByName('MK10.exe').base.add(0x9413D0);
var orig = Interceptor.replaceFast(target, cm.draw_every);
origSlot.writePointer(orig);
recv('cmd', function onCmd(m) {
    if (m.every !== undefined) ctl.writeS64(m.every);
    send({every: ctl.readS64().toNumber(), calls: ctl.add(8).readS64().toNumber(), drawn: ctl.add(16).readS64().toNumber()});
    recv('cmd', onCmd);
});
send({draw_throttle: 'in', every: %N%});
"""


def main() -> int:
    pid, n = int(sys.argv[1]), int(sys.argv[2])
    s = frida.attach(pid)
    sc = s.create_script(JS.replace("%N%", str(n)))
    sc.on("message", lambda m, d: print(f"[{pid}] draw:", m.get("payload", m), flush=True))
    sc.load()
    cmd = ROOT / "data" / "copies" / f"{pid}.draw"
    cmd.unlink(missing_ok=True)
    gone = {"flag": False}
    s.on("detached", lambda *x: gone.update(flag=True))
    while not gone["flag"]:
        if cmd.exists():
            for line in take_lines(cmd):
                w = line.split()
                if w and w[0] == "every":
                    sc.post({"type": "cmd", "every": int(w[1])})
                elif w and w[0] == "quit":
                    sc.post({"type": "cmd", "every": 1})
                    time.sleep(0.3)
                    sc.unload()
                    s.detach()
                    return 0
        time.sleep(0.2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

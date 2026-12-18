"""Print every thread's call stack in a running MK10.exe (Frida), naming game
functions with the shipped PDB.

    "C:\\Program Files\\Python312\\python.exe" tools\\thread_stacks.py PID [frames]
"""
import bisect
import sys
from pathlib import Path

import frida

ROOT = Path(__file__).resolve().parents[1]

JS = r"""
var mk = Process.getModuleByName('MK10.exe');
var out = [];
Process.enumerateThreads().forEach(function (t) {
    var frames = [];
    try { frames = Thread.backtrace(t.context, Backtracer.FUZZY).slice(0, %N%); } catch (e) {}
    frames = [t.context.pc].concat(frames);
    out.push({id: t.id, state: t.state, frames: frames.map(function (a) {
        var m = Process.findModuleByAddress(a);
        if (m === null) return a.toString();
        if (m.name === 'MK10.exe') return 'MK10:' + a.sub(m.base).add(0x140000000).toString(16);
        return m.name + '+' + a.sub(m.base).toString(16);
    })});
});
send(out);
"""


def load_symbols() -> tuple[list[int], list[str]]:
    """The shipped PDB's functions (data/pdb/symbols.tsv): sorted addresses, names."""
    addrs, names = [], []
    with (ROOT / "data" / "pdb" / "symbols.tsv").open(encoding="utf-8") as f:
        for line in f:
            a, size, tag, name = line.rstrip("\n").split("\t", 3)
            if tag in ("5", "10"):
                addrs.append(int(a, 16)); names.append(name)
    return addrs, names


def name_frame(frame: str, addrs: list[int], names: list[str]) -> str:
    """'MK10:<va>' -> 'Function+0x..' (other modules' frames stay as they are)."""
    if not frame.startswith("MK10:"):
        return frame
    va = int(frame[5:], 16)
    i = bisect.bisect_right(addrs, va) - 1
    return f"{names[i]}+{va - addrs[i]:#x}" if i >= 0 else frame


def main() -> None:
    pid = int(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    addrs, names = load_symbols()
    session = frida.attach(pid)
    script = session.create_script(JS.replace("%N%", str(n)))
    got = []
    script.on("message", lambda m, d: got.append(m.get("payload")))
    script.load()
    session.detach()
    for t in got[0] or []:
        print(f"thread {t['id']} ({t['state']}):")
        for fr in t["frames"]:
            print("    ", name_frame(fr, addrs, names))


if __name__ == "__main__":
    main()

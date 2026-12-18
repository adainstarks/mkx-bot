"""12-10 copies never pause on focus loss: launch_copy.py's early script patches
FWindowsViewport::ViewportWndProc+0xb2 from 'je' to 'nop; jmp' (same rel32), so the
"our window is in front" branch is always taken. Checks the installed exe still has the
expected bytes there, what the patched bytes decode to, and that only the copy launcher
carries the patch (never anything that attaches to his game). No game needed.
    python tools/test_focus_patch.py"""
import re
import sys
from pathlib import Path

import capstone
import pefile

ROOT = Path(__file__).resolve().parents[1]
EXE = r"C:\Program Files (x86)\Steam\steamapps\common\MK10\Binaries\Retail\MK10.exe"
BASE, AT = 0x140000000, 0x14164bea2
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


pe = pefile.PE(EXE, fast_load=True)
orig = pe.get_data(AT - BASE, 6)
check("the exe has 'je rel32 0x90' at ViewportWndProc+0xb2", orig == bytes([0x0F, 0x84, 0x90, 0, 0, 0]), orig.hex(" "))
md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
ins = list(md.disasm(orig, AT))
check("original: je to the in-focus branch 0x14164bf38",
      len(ins) == 1 and ins[0].mnemonic == "je" and int(ins[0].op_str, 16) == 0x14164bf38, [(i.mnemonic, i.op_str) for i in ins])
patched = bytes([0x90, 0xE9]) + orig[2:]
ins = list(md.disasm(patched, AT))
check("patched: nop, then jmp to the same branch",
      [i.mnemonic for i in ins] == ["nop", "jmp"] and int(ins[1].op_str, 16) == 0x14164bf38, [(i.mnemonic, i.op_str) for i in ins])
# the bytes right after: the out-of-focus branch starts with 'cmp byte [$S36+4], 1' (now never reached by falling through)
after = pe.get_data(AT - BASE + 6, 7)
ins = list(md.disasm(after, AT + 6))
check("what used to follow is the out-of-focus branch (cmp byte ptr [rip+..], 1)",
      ins and ins[0].mnemonic == "cmp" and ins[0].op_str.endswith(", 1"), [(i.mnemonic, i.op_str) for i in ins])

src = (ROOT / "tools" / "launch_copy.py").read_text(encoding="utf-8")
js = src[src.index('\nJS = r"""') + 1:]
js = js[:js.index('"""', 10)]
check("in the early script (JS), before the first hook", js.index("0x164bea2") < js.index("Interceptor.attach"))
check("checks all six bytes before patching", "u[0] === 0x0F && u[1] === 0x84 && u[2] === 0x90" in js)
check("writes nop; jmp over the 2-byte je opcode", "Memory.patchCode(at, 2" in js and "[0x90, 0xE9]" in js)
check("reports the patch, or the unexpected bytes", "send({early: 'no focus pause'})" in js and "focus pause patch skipped" in js)
users = sorted(str(p.relative_to(ROOT)) for p in list((ROOT / "tools").glob("*.py")) + list((ROOT / "mkx").glob("*.py"))
               + list((ROOT / "tools").glob("*.js"))
               if "0x164bea2" in p.read_text(encoding="utf-8", errors="replace") and not p.name.startswith("test_"))
check("only the copy launcher carries it (his game is never patched)", users == [str(Path("tools/launch_copy.py"))], users)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

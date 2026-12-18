"""No function may import, inside itself, a name the module already imports at the top (12-11: train.py's main() did with
HookPad, in a branch that was not taken, which made the name local to the whole function: every run died at the first
use of it). Static, no game.

    python tools/test_local_imports.py
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def names(node) -> set:
    return {(a.asname or a.name).split(".")[0] for a in node.names}


bad, n = [], 0
for f in [*ROOT.glob("*.py"), *(ROOT / "mkx").glob("*.py"), *(ROOT / "tools").glob("*.py")]:
    tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
    top = set().union(*[names(x) for x in tree.body if isinstance(x, (ast.Import, ast.ImportFrom))] or [set()])
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        n += 1
        local = [(x.lineno, nm) for x in ast.walk(fn) if isinstance(x, (ast.Import, ast.ImportFrom)) for nm in names(x) & top]
        for line, nm in local:
            used = [y.lineno for y in ast.walk(fn) if isinstance(y, ast.Name) and y.id == nm and y.lineno < line]
            if used:
                bad.append(f"{f.relative_to(ROOT)}:{line}: {nm} is imported again inside {fn.name}() but used at line {min(used)}")
print("\n".join(bad))
print(f"{n} functions checked; " + ("ALL OK" if not bad else f"{len(bad)} FAILED"))
sys.exit(1 if bad else 0)

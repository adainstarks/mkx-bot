"""data/moves/block_last.json (12-16): only the 'last' rules of a block_measured.json built with the later hits that
landed counted (tools/build_block_measured.py SCAN.npz OUT.json --landed), as {char: {trait: {fold: last}}}, read by
attack_props.more_hits with --exact-late-hits on (the later of this and block_measured.json's own rule).

    python tools/build_block_last.py LANDED.json [OUT.json]
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "moves" / "block_last.json"


def main():
    src = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out, n = {}, 0
    for ch, traits in src.items():
        for t, moves in traits.items():
            for k, e in moves.items():
                if isinstance(e, dict) and isinstance(e.get("last"), int):
                    out.setdefault(ch, {}).setdefault(t, {})[k] = e["last"]
                    n += 1
    to = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    to.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(n, "last rules ->", to, to.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

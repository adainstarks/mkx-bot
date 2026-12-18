"""12-10: the mirror-match side (train.costume_side, costume_note, read_side_hint's rematch_ok).
    python tools/test_costume_side.py"""
import json, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402

fails = 0
def expect(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok  " if ok else "FAIL"), name, "" if ok else f"got {got!r} want {want!r}")

tmp = Path(tempfile.mkdtemp())
note = tmp / "costume_9.json"
mirror = ["char_scorpion_a", "char_scorpion_j"]          # the 02:49 and 02:51 mirror fights, 12-10
note.write_text(json.dumps({"pid": 21104, "name": "char_scorpion_j", "time": 1.0}))
expect("12-10 mirror: his costume j is player 2", train.costume_side(note, 21104, mirror, [0, 1]), (1, "char_scorpion_j"))
expect("mirror, sides swapped: player 1", train.costume_side(note, 21104, mirror[::-1], [0, 1]), (0, "char_scorpion_j"))
expect("another game (pid differs): no answer", train.costume_side(note, 999, mirror, [0, 1]), (None, ""))
expect("both wear his costume: no answer", train.costume_side(note, 21104, ["char_scorpion_j"] * 2, [0, 1]), (None, ""))
expect("neither wears it: no answer", train.costume_side(note, 21104, ["char_scorpion_a", "char_scorpion_b"], [0, 1]), (None, ""))
expect("no candidates: no answer", train.costume_side(note, 21104, mirror, []), (None, ""))
expect("only the other side a candidate: no answer", train.costume_side(note, 21104, mirror, [0]), (None, ""))
note.write_text(json.dumps({"pid": 21104, "time": 1.0}))
expect("note without a name: no answer", train.costume_side(note, 21104, mirror, [0, 1]), (None, ""))
note.write_text("not json")
expect("broken note: no answer", train.costume_side(note, 21104, mirror, [0, 1]), (None, ""))
expect("missing note: no answer", train.costume_side(tmp / "none.json", 21104, mirror, [0, 1]), (None, ""))

expect("costume noted after the only-Hellfire guess", train.costume_note("a guess: the only Hellfire fighter", None, 0), True)
expect("costume noted after the previous bot's answer", train.costume_note("the previous bot's answer", None, 1), True)
expect("not noted after a coin flip", train.costume_note("a guess: --player 1 (mirror)", None, 0), False)
expect("not noted after a coin flip the records contradict", train.costume_note("a guess: --player 1 (mirror)", 1, 0), False)
expect("noted after a coin flip the records confirmed", train.costume_note("a guess: --player 1 (mirror)", 0, 0), True)

class Reader:
    def __init__(self, frame): self._f = frame
    def frame(self): return self._f
hint = tmp / "side_9.json"
# what the wrong-side 02:51 bot (old code) would leave at its match's end: player 1, the mirror's names
hint.write_text(json.dumps({"pid": 21104, "side": 0, "frame": 5000, "time": time.time() - 30, "rematch": True,
                            "names": mirror}))
expect("rematch hint taken in a normal rematch", train.read_side_hint(hint, 21104, Reader(100), mirror), 0)
expect("rematch hint refused with rematch_ok False (mirror)", train.read_side_hint(hint, 21104, Reader(100), mirror, rematch_ok=False), None)
hint.write_text(json.dumps({"pid": 21104, "side": 1, "frame": 400, "time": time.time() - 2}))   # a correction just made
expect("a fresh correction is still taken in a mirror", train.read_side_hint(hint, 21104, Reader(450), mirror, rematch_ok=False), 1)

src = (ROOT / "train.py").read_text(encoding="utf-8")
expect("mirror: no rematch hint", "read_side_hint(hint_path, proc.pid, reader, fnames, rematch_ok=False)" in src, True)
expect("mirror: his costume before the coin flip",
       src.index("costume_side(costume_path, proc.pid, fnames, found)") < src.index('f"a guess: --player {args.player} (mirror)"'), True)
expect("the costume note is written at a match's end, when trusted", "costume_note(side_how, finder.side(), me)" in src, True)
expect("the intro probe's 'not our fight' does not bench a costume side",
       'why == "not our fight" and side_how.startswith("a guess: your costume")' in src, True)
print("ALL PASS" if not fails else f"{fails} FAILED")

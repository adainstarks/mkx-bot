"""12-06: pad.RemapPad (the game's swapped input table undone) and state.PadTable, no game needed.
    python tools/test_remap_pad.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkx.pad import Btn, DelayedPad, Dir, RemapPad  # noqa: E402

fails = 0


def expect(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok  " if ok else "FAIL"), name, "" if ok else f"got {got!r} want {want!r}")


class Rec:
    kind = "rec"

    def __init__(self):
        self.sets, self.closed, self.taps = [], False, []

    def set(self, d=Dir.NONE, b=Btn.NONE):
        self.sets.append((int(d), int(b)))

    def release(self):
        self.sets.append((0, 0))

    def tap(self, *a, **k):
        self.taps.append((a, k))

    def close(self):
        self.closed = True

    def polled(self):
        return 77


ID = (0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80)


def table(**sw):
    """slot swaps, e.g. table(s4=0x20, s5=0x10)"""
    t = list(ID)
    for k, v in sw.items():
        t[int(k[1:])] = v
    return tuple(t)


# 12-06 07:50 live on copy 1 against Jason (EX Pursuit), as padmap_watch.py printed it:
# U<-D D<-U L<-R R<-L 2<-1 3<-4 1<-2 4<-3  (slot <- switch)
PURSUIT = (0x2, 0x1, 0x8, 0x4, 0x40, 0x80, 0x10, 0x20)
r = Rec()
rp = RemapPad(r, lambda: ID)
rp.set(Dir.LEFT, Btn.FP)
expect("identity: as meant", r.sets[-1], (int(Dir.LEFT), int(Btn.FP)))
expect("identity: nothing counted", (rp.swapped_sets, rp.remapped), (0, 0))

# the probe's case (copy 2, entries 4 and 5 swapped): pressing Y (BP) gave the front kick,
# so the front kick is now on Y and the back punch on A
rp = RemapPad(r, lambda: table(s4=0x20, s5=0x10))
expect("probe swap 4-5: FK -> press BP", rp.translate(Dir.NONE, Btn.FK, rp.table_fn()), (Dir.NONE, Btn.BP))
expect("probe swap 4-5: BP -> press FK", rp.translate(Dir.NONE, Btn.BP, rp.table_fn()), (Dir.NONE, Btn.FK))
expect("probe swap 4-5: FP stays", rp.translate(Dir.NONE, Btn.FP, rp.table_fn()), (Dir.NONE, Btn.FP))
# probe swap 2-3: holding RIGHT walked left (facing right) -> to go left press right
rp = RemapPad(r, lambda: table(s2=0x8, s3=0x4))
expect("probe swap 2-3: LEFT -> press RIGHT", rp.translate(Dir.LEFT, Btn.NONE, rp.table_fn()), (Dir.RIGHT, Btn.NONE))

rp = RemapPad(r, lambda: PURSUIT)
t = rp.table_fn()
expect("pursuit: b+1 (left+FP) -> right+BP", rp.translate(Dir.LEFT, Btn.FP, t), (Dir.RIGHT, Btn.BP))
expect("pursuit: d+2 -> up+FP", rp.translate(Dir.DOWN, Btn.BP, t), (Dir.UP, Btn.FP))
expect("pursuit: f+4 facing left (left+BK) -> right+FK", rp.translate(Dir.LEFT, Btn.BK, t), (Dir.RIGHT, Btn.FK))
expect("pursuit: down-back diagonal", rp.translate(Dir.DOWN | Dir.LEFT, Btn.NONE, t), (Dir.UP | Dir.RIGHT, Btn.NONE))
expect("pursuit: block, throw, stance untouched", rp.translate(Dir.DOWN, Btn.BLOCK | Btn.THROW | Btn.STANCE, t),
       (Dir.UP, Btn.BLOCK | Btn.THROW | Btn.STANCE))
expect("pursuit: EX spear's button (FP+block)", rp.translate(Dir.RIGHT, Btn.FP | Btn.BLOCK, t), (Dir.LEFT, Btn.BP | Btn.BLOCK))
expect("pursuit: two buttons (1+3 throw)", rp.translate(Dir.NONE, Btn.FP | Btn.FK, t), (Dir.NONE, Btn.BP | Btn.BK))
r.sets.clear()
rp.set(Dir.DOWN, Btn.BLOCK)
expect("pursuit: crouch block pressed as up+block", r.sets[-1], (int(Dir.UP), int(Btn.BLOCK)))
rp.set(Dir.NONE, Btn.BLOCK)
expect("block alone: table not even needed", r.sets[-1], (0, int(Btn.BLOCK)))
expect("counters: 1 swapped set, 1 remapped", (rp.swapped_sets, rp.remapped), (1, 1))
rp.set(Dir.NONE, Btn.NONE)
expect("neutral passes", r.sets[-1], (0, 0))

# every face-button pairing RandomizeFaceButtonMapping can make, applied twice = identity
import itertools  # noqa: E402
ok = True
for a, b, c, d in ((4, 5, 6, 7), (4, 6, 5, 7), (4, 7, 5, 6)):
    tb = list(ID)
    tb[a], tb[b] = tb[b], tb[a]
    tb[c], tb[d] = tb[d], tb[c]
    for btn in (Btn.FP, Btn.BP, Btn.FK, Btn.BK):
        pressed = rp.translate(Dir.NONE, btn, tb)[1]
        # what the game does with `pressed`: the slot i whose entry is pressed's switch
        sw = {Btn.BP: 0x10, Btn.FK: 0x20, Btn.FP: 0x40, Btn.BK: 0x80}[pressed]
        i = tb.index(sw)
        got = {4: Btn.BP, 5: Btn.FK, 6: Btn.FP, 7: Btn.BK}[i]
        ok &= got == btn
expect("all 3 pairings x 4 buttons: the game does what was meant", ok, True)

# unknown switch in a slot: left as meant, counted
rp = RemapPad(r, lambda: table(s4=0x100))
expect("unknown switch left alone", rp.translate(Dir.NONE, Btn.BP, rp.table_fn()), (Dir.NONE, Btn.BP))
expect("unknown counted", rp.unknown, 1)

# a failing read never stops the bot
def boom():
    raise OSError("read failed")
rp = RemapPad(r, boom)
rp.set(Dir.LEFT, Btn.FP)
expect("read failure: pressed as meant", r.sets[-1], (int(Dir.LEFT), int(Btn.FP)))
expect("read failure counted", rp.read_fails, 1)
rp = RemapPad(r, lambda: None)
rp.set(Dir.LEFT, Btn.FP)
expect("no table (None): pressed as meant", r.sets[-1], (int(Dir.LEFT), int(Btn.FP)))

# under DelayedPad the table read is the one when the input lands (3 sets later)
r = Rec()
clock = {"t": 0}
tables = {0: ID, 1: ID, 2: ID, 3: PURSUIT, 4: PURSUIT, 5: PURSUIT}
rp = RemapPad(r, lambda: tables.get(clock["t"], ID))
dp = DelayedPad(rp, 3)
for i in range(6):
    clock["t"] = i
    dp.set(Dir.LEFT, Btn.FP) if i == 0 else dp.set(Dir.NONE, Btn.NONE)
expect("delayed: a press made before the scramble, landing in it, is remapped", r.sets[0], (int(Dir.RIGHT), int(Btn.BP)))

# pass-through of everything else
r = Rec()
rp = RemapPad(r, lambda: PURSUIT)
dp = DelayedPad(rp, 3)
expect("polled() through both", dp.polled(), 77)
dp.tap(buttons=Btn.START)
expect("tap through", len(r.taps), 1)
dp.close()
expect("close through", r.closed, True)
expect("kind", rp.kind, "rec")

# train._remap_pad finds it in the chain
sys.argv = ["x"]
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("train_mod", Path(__file__).resolve().parents[1] / "train.py")
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)


class E:
    pass


e = E()
e.pad = DelayedPad(RemapPad(Rec(), lambda: ID), 3)
expect("train._remap_pad finds it", isinstance(tm._remap_pad(e), RemapPad), True)
e.pad = Rec()
expect("train._remap_pad: none", tm._remap_pad(e), None)
print("FAILURES:", fails)
sys.exit(1 if fails else 0)

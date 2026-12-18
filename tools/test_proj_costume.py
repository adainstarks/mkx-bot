"""Checks for the projectile timings against other costumes (12-08, no game
needed). data/moves/proj_arrival.json holds the ids of the measured runs, mostly
the _a costumes; online opponents wear others (char_shinnok_f), which had all
fallen to the default timing (speed 22, offset -3). Now:
- every measured throw gets the same offset and arrival frames for any other
  costume as for the one it was measured on
- a costume measured on its own (char_liukang_b) keeps its own entries
- a move the table lacks still gets the default
- Shinnok f's Rapid Blast (the Imposter Shinnok online, 12-08 loss study)
  now gets Shinnok a's timing, not the default

    python tools/test_proj_costume.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mkx import movedata, projectiles  # noqa: E402
from mkx.projectiles import arrival_frames, arrival_offset, move_name  # noqa: E402

fails = 0


def check(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


table = projectiles._arrival()
offsets, hinge = table.get("offsets", {}), table.get("hinge", {})
default = float(table.get("default", -3.0))
speed = float(table.get("speed", 22.0))
measured = {k.split("|")[0] for k in list(offsets) + list(hinge)}


def hash_of(char: str, name: str) -> int | None:
    for h, e in movedata._hashes(char).items():
        if move_name(e) == name:
            return h
    return None


def other_costume(char: str) -> str:
    """A costume of this fighter that the table does not hold."""
    for c in "fjntxz":
        cid = re.sub(r"_[a-z0-9]$", f"_{c}", char)
        if cid not in measured:
            return cid
    raise RuntimeError(char)


GAPS = (0.0, 150.0, 300.0, 600.0)
n_keys = n_same = n_nohash = 0
diffs = []
for key in sorted(set(offsets) | set(hinge)):
    char, name = key.split("|", 1)
    if movedata.base_char(char) != char:
        continue        # measured on its own costume (char_liukang_b): others fall back to _a, checked below
    h = hash_of(char, name)
    if h is None:
        n_nohash += 1
        continue
    n_keys += 1
    alt = other_costume(char)
    same = (arrival_offset(alt, h) == arrival_offset(char, h)
            and all(arrival_frames(alt, h, g) == arrival_frames(char, h, g) for g in GAPS))
    n_same += same
    if not same:
        diffs.append(key)
print(f"     {n_keys} measured throws with a hash ({n_nohash} without one in the hash files)")
check("every measured throw: another costume gets the same offset and arrival frames", diffs, [])
check("there are measured throws to check", n_keys > 50, True)

# a costume measured on its own keeps its own entries
own = [k for k in offsets if k.startswith("char_liukang_b|")]
if own:
    k = own[0]
    name = k.split("|", 1)[1]
    h = hash_of("char_liukang_b", name)
    check(f"own costume entry kept ({k})", arrival_offset("char_liukang_b", h), float(offsets[k]))
    if f"char_liukang_a|{name}" in offsets:
        check("a third costume falls back to _a, not _b", arrival_offset("char_liukang_t", h),
              float(offsets[f"char_liukang_a|{name}"]))
    if f"char_liukang_a|{name}" in hinge:
        check("char_liukang_b uses _a's hinge (it has none of its own)", arrival_frames("char_liukang_b", h, 300.0),
              arrival_frames("char_liukang_a", h, 300.0))
else:
    print("     skip: no char_liukang_b entry in the table")

# a move the table lacks: the default
check("unknown move: the default offset", arrival_offset("char_shinnok_f", 0x12345678), default)
check("unknown move: gap / speed + default", arrival_frames("char_shinnok_f", 0x12345678, 220.0),
      220.0 / speed + default)
check("no character: the default offset", arrival_offset("", 0x12345678), default)

# the Imposter Shinnok's Rapid Blast
rb = sorted(k for k in set(offsets) | set(hinge) if k.startswith("char_shinnok_a|") and "rapidblast" in k.lower())
for name in dict.fromkeys(k.split("|", 1)[1] for k in rb):
    h = hash_of("char_shinnok_a", name)
    got = arrival_frames("char_shinnok_f", h, 300.0)
    check(f"Shinnok f {name} at 300: Shinnok a's timing", got, arrival_frames("char_shinnok_a", h, 300.0))
    check(f"Shinnok f {name} at 300: not the default any more", got != 300.0 / speed + default, True)
    print(f"     {name} at 300: {got:.1f} frames (the default had given {300.0 / speed + default:.1f})")
if not rb:
    check("Shinnok a's Rapid Blast is in the table", False, True)

# Rapid Blast MB (12-08): online it reached the bot 6 frames after its first seen
# hash at 342-434 away, every time; the dodge (online limit 12 + 3) now leaves it
h = hash_of("char_shinnok_a", "SH_RapidBlastMB")
check("Rapid Blast MB has a hash", h is not None, True)
if h is not None:
    worst = max(arrival_frames("char_shinnok_f", h, g) for g in (342.0, 400.0, 434.0, 500.0))
    check("Rapid Blast MB: arrival under the online dodge limit (15) out to 500 away", worst < 15, True)

print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)

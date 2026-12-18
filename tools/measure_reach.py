"""Measure how far each attack reaches, in Practice against the standing
dummy (Enemy Type CUSTOM), and save it to data/moves/reach.json.

Run inside the workbench (tools/session.py):
    python tools/run.py -f tools/measure_reach.py

For every attack move: reset positions, walk to a gap, do the move, and see
whether the dummy loses life within 60 frames. Moves that hit from 900
count as full-screen; the others climb a ladder of gaps until the first
miss and keep the last gap that hit. EX versions take the plain move's
reach; X-ray is not measured (needs a full meter).
"""
import json

exec(open(ROOT / 'tools' / 'lab_core.py').read())  # noqa: F821 (workbench)

from mkx.actions import action_set  # noqa: E402

KEY = ('char_scorpion_a', 'Hellfire')
LADDER = [110, 140, 180, 230, 290, 360, 450, 560, 700]
FULL = 900
MOVES = ['1', '2', '3', '4', 'd1', 'd2', 'd3', 'd4', 'f1', 'f2', 'f3', 'f4', 'b1', 'b2', 'b3',
         'b4', 'throw', 'throw_f', 'spear', 'teleport', 'takedown', 'fireball', 'hellfire',
         'flame_aura', '1,1', '1,1,4', '1,2', '1,2,3', 'b+1,2', 'b+1,2,1', '2,1', '2,1,4',
         'b+3,2', 'b+3,2,f+2']
ms = {m.name: m for m in action_set(*KEY)}
e = lab_env()
e.wait_out_stun = False


def space(target, max_frames=400):
    """Walk forward or back until the gap is within 6 of target."""
    for _ in range(max_frames):
        s = e.state
        gap = abs(s.p1.y - s.p2.y)
        if abs(gap - target) <= 6:
            break
        toward = Dir.RIGHT if e.facing_right() else Dir.LEFT
        away = Dir.LEFT if e.facing_right() else Dir.RIGHT
        pad.set(toward if gap > target else away, Btn.NONE)  # noqa: F821
        e.next_frame()
    pad.set(Dir.NONE, Btn.NONE)  # noqa: F821
    neutral(6)
    s = e.state
    return abs(s.p1.y - s.p2.y)


def hits(name, gap):
    reset_positions()
    settle()
    g = space(gap)
    e.sync()
    life0 = e.state.p2.life
    out = e.run(ms[name])
    low = e.state.p2.life
    pad.set(Dir.NONE, Btn.NONE)  # noqa: F821
    for _ in range(60):
        s = e.next_frame()
        low = min(low, s.p2.life)
    return (out.dealt > 1e-4 or life0 - low > 1e-4), g


reach = {}
for name in MOVES:
    hit, g = hits(name, FULL)
    if hit:
        reach[name] = 9999
        print(f'{name:10s} full screen (hit from {g:.0f})', flush=True)
        continue
    best = 0
    for gap in LADDER:
        hit, g = hits(name, gap)
        if not hit:
            break
        best = gap
    reach[name] = best
    print(f'{name:10s} reach {best} (first miss at {gap})', flush=True)
for name in list(reach):
    if 'ex_' + name in ms:
        reach['ex_' + name] = reach[name]
e.wait_out_stun = True
p = ROOT / 'data' / 'moves' / 'reach.json'  # noqa: F821
table = json.loads(p.read_text()) if p.exists() else {}
table['/'.join(KEY)] = reach
p.write_text(json.dumps(table, indent=1))
print('saved', p)

"""Put a running MK10.exe copy straight into a Practice fight, no menus
(offline copies only; never in a session that goes online).

The game has NRS's own debug jump: JumpToDebugStart (0x14048EF10) reads a
startup record that only dev builds fill in, and for Practice it calls
GamelogicJump("Practice.mko", ScriptNameHash("PracticeModeFromDebugJump")).
GamelogicJump (0x140C1E660) only records the target and closes the UI; the
engine makes the jump at its next safe point. This calls it from
FEngineLoop::Tick (0x140029D40, the main thread, once per frame) and waits for
the new fight.

Tested 12-03 on a copy that was in a Practice fight: a fresh fight with the
same two characters 0.5 s later (0.37 s measured later). The dummy comes back
standing still: the practice script writes GPracticeInfo itself (InitPracticeMode
registers it with the script VM), more than once while the fight starts (seen:
set 1.3 s in, standing again by 3.1 s). Dummy = GPracticeInfo 0x14331BCE0 +
0x20 = Drone[0]: EnemyType +0x25 (0 stand, 1 AI, 2 a second pad, 3/4 record/
playback), AIDifficulty +0x26 (2 = the default, 4 = what the Very Hard setting
stored). So after the new fight starts this watches those two bytes every
engine tick and re-applies them whenever they differ, by writing the difficulty
and calling PRACTICE_INFO::InitializeDroneType (0x1405865F0; it runs
OnDroneTypeChanged, which for type 1 turns P2 into an AIDrone with the
"AI_Normal.mko" personality; the standing dummy is the same drone on
"AI_Practice.mko"). It stops once P2 has been moving for a second and at least
4 s have passed; if P2 stays idle for 2 s it applies again. Checked 12-03: the
Very Hard Hellfire Scorpion dummy walks and attacks afterwards. (Hooking
ResetCurrentDroneSettings / PracticeDroneSettings::ResetToDefault caught
nothing: the script does not call them on a jump.)

Fighters: before the jump this can set each side's character, variation and
palette with the game's own setters (what the script command
SetBackgroundAndCharacters runs): FG_GAME_INFO::SetSelectedPlayer
(0x14049C400, "char_scorpion_a") and SetSelectedPlayerTrait (0x14049C530,
"trait_scorpion2", checked by IsValidTrait), PLAYER_INFO::UseAltPalette
(0x140564570). Variation numbers come from data/moves (Scorpion 1 Ninjitsu,
2 Hellfire, 3 Inferno; Sub-Zero 1 Cryomancer, 2 Unbreakable, 3 Grandmaster).
Without them a jump keeps the current fighters; from the title screen that was
Cassie Cage (no variation) vs Kitana (12-03).

Stage: a fresh copy at the title screen has no stage selected, and the jump
then crashes in the practice setup (FG_BGND_INFO::GetBackgroundName on a null
GFGGameInfo+0x58, from InitializeInteractableSettings; 12-03, copy B). So the
stage is selected first, as the menus store it: "bgnd_TrainingRoom"
(GAME_INFO::SetSelectedBackground writes GGameInfo->+0x58->+8). If even the
selection record is missing, the tool does not jump and says so.

Do not hook InitializeDroneType itself: a branch inside it lands on byte 0xB,
inside the jump an inline hook writes, and the game crashes (12-03, copy B).

Super meter: a jump leaves Practice's Super Meter option on its default,
REFILL, and then both sides X-ray over and over (12-03 08:05-09:10: the bot
4.5 X-rays per game minute, the AI 2.0; meter full again ~1 s after an X-ray;
the menu-set runs of 12-02, on NORMAL, had 0.17 and 0). The option is
gameplay setting 1 (PRACTICE_INFO::GetGameplaySetting: settings 0-13 are the
bytes at +0x0E..+0x1B; +0x00..+0x0D hold a copy) = byte +0x0F, and +0x01:
1 REFILL, 0 NORMAL (checked 12-03 on copy C: with 0, no X-rays and no refills
in 311 game seconds, meters built and were spent, life refills unchanged).
So the tool writes --meter (default 0, NORMAL) to both bytes after the jump
and keeps it there while it watches the dummy. Setting 2 (+0x10, 3 on the
copies) is the meter level PRACTICE_INFO::UpdateSuperMeter gives both sides
on AcceptSettings / ResetMatch / PlaybackRecording (0, 1/3, 2/3, 1); not
changed.

    python tools/jump_to_practice.py --pid 5436 [--difficulty 4] [--enemy 1]
    python tools/jump_to_practice.py --pid 4024 --p1 char_scorpion_a --p1-var Hellfire \
        --p2 char_scorpion_a --p2-var Hellfire

(system Python 3.12, which has frida.)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, deque
from pathlib import Path

import frida

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mkx.mem import Process  # noqa: E402
from mkx.state import StateReader  # noqa: E402

GAMELOGIC_JUMP = 0x140C1E660
ENGINE_TICK = 0x140029D40
PRACTICE_INFO = 0x14331BCE0        # GPracticeInfo
METER_BYTES = (0x01, 0x0F)         # Super Meter option and its copy: 0 NORMAL, 1 REFILL (default)
INIT_DRONE_TYPE = 0x1405865F0      # PRACTICE_INFO::InitializeDroneType(this, player, type)
GFG_GAME_INFO = 0x1430DBA00        # FG_GAME_INFO* GFGGameInfo
GET_PLAYER_INFO = 0x140483B00      # FG_GAME_INFO::GetFGPlayerInfo(this, player)
SET_PLAYER = 0x14049C400           # FG_GAME_INFO::SetSelectedPlayer(this, player, char*)
SET_TRAIT = 0x14049C530            # FG_GAME_INFO::SetSelectedPlayerTrait(this, player, char*, uint)
USE_ALT = 0x140564570              # PLAYER_INFO::UseAltPalette(this, uint)
SET_BACKGROUND = 0x14049C360       # FG_GAME_INFO::SetSelectedBackground(this, char*) -> GAME_INFO's
GGAME_INFO = 0x143316848           # GAME_INFO* GGameInfo; +0x58 -> selection, +8 FString stage name
GET_GAMEPAD = 0x14096FF70          # Input::GetGamepad(index) -> GAMEPAD*
UNBIND_CHAR = 0x14097F670          # GAMEPAD::UnbindChar(this)
BIND_CHAR = 0x140969730            # Input::BindCharToGamepad(PLAYER_INFO*, GAMEPAD*)
PLATFORM_INPUT = 0x140811970       # GetPlatformInput() -> PCInput*
XINPUT_DEVICE_VT = 0x1426FB4D8     # XInputDevice::`vftable'


def trait_name(character: str, variation: str) -> str:
    """('char_scorpion_a', 'Hellfire') -> 'trait_scorpion2' (numbers from data/moves)."""
    from mkx import movedata
    # Triborg's Cyber Sub-Zero has no trait name: "trait_triborg4" is refused
    # and P2 keeps its old trait. The game loads Cyber Sub-Zero when that
    # trait is not one of Triborg's (12-04, from his moves), so give it another
    # fighter's valid trait. Left as is, a previous Sektor or Smoke would stay.
    if character.lower().startswith("char_triborg") and \
            variation.lower() in ("trait_triborg4", "cyber sub-zero", "4"):
        return "trait_scorpion2"
    if variation.lower().startswith("trait_"):
        return variation      # the game's own trait name (Triborg has no variations in data/moves)
    info = movedata.info(character) or {}
    for v in info.get("variations", []):
        if v["name"].lower() == variation.lower() or str(v["trait"]) == str(variation):
            base = re.match(r"^char_(.+?)(?:_[a-z0-9])?$", character.lower()).group(1)
            return f"trait_{base}{v['trait']}"
    raise SystemExit(f"no variation {variation!r} for {character}: "
                     f"{[v['name'] for v in info.get('variations', [])]}")


def fnv1(s: str) -> int:
    """ScriptNameHash (0x140CBC520): 32-bit FNV-1."""
    h = 0x811C9DC5
    for b in s.encode():
        h = (h * 0x01000193) & 0xFFFFFFFF
        h ^= b
    return h


JUMP_JS = """
const base = Process.getModuleByName('MK10.exe').base;
const at = va => base.add(ptr(va).sub(ptr('0x140000000')));
const info = at('%(info)s');
const initDrone = new NativeFunction(at('%(init)s'), 'void', ['pointer', 'int', 'int']);
const jumpFn = new NativeFunction(at('%(jump)s'), 'void', ['pointer', 'uint32']);
const script = Memory.allocUtf8String('%(script)s');
const ENEMY = %(enemy)d, DIFF = %(diff)d, METER = %(meter)d;
const gi = at('%(gameinfo)s').readPointer();
const getPI = new NativeFunction(at('%(getpi)s'), 'pointer', ['pointer', 'int']);
const setPlayer = new NativeFunction(at('%(setplayer)s'), 'void', ['pointer', 'int', 'pointer']);
const setTrait = new NativeFunction(at('%(settrait)s'), 'void', ['pointer', 'int', 'pointer', 'uint32']);
const useAlt = new NativeFunction(at('%(usealt)s'), 'void', ['pointer', 'uint32']);
const FIGHTERS = %(fighters)s;     // null, or per player [character|null, trait|null, alt palette|-1]
const STAGE = %(stage)s;           // null = keep the selected stage
const setBg = new NativeFunction(at('%(setbg)s'), 'void', ['pointer', 'pointer']);
const selection = () => at('%(ggameinfo)s').readPointer().add(0x58).readPointer();
const selectedStage = () => { const sel = selection(); if (sel.isNull()) return null;
  return fstr(sel.add(8)); };
const keep = [];
const cstr = t => { const p = Memory.allocUtf8String(t); keep.push(p); return p; };
const fstr = p => { const d = p.readPointer(), n = p.add(8).readS32();
  return d.isNull() || n <= 1 || n > 200 ? '' : d.readCString(n - 1); };
// PLAYER_INFO+0x128 CharacterDefinition: name, first trait's name at +0x20, alt palette +0xdc
const fighters = () => [0, 1].map(pl => { const cd = getPI(gi, pl).add(0x128);
  return [fstr(cd), fstr(cd.add(0x20)), cd.add(0xdc).readU32()]; });
let wantJump = true, watching = false, applied = 0, forced = false, meterSet = 0;
// Super Meter option (+0x0F) and its copy (+0x01): 0 NORMAL, 1 REFILL
const meterOff = () => info.add(0x0f).readU8() !== METER || info.add(0x01).readU8() !== METER;
const setMeter = () => {
  info.add(0x01).writeU8(METER);
  info.add(0x0f).writeU8(METER);
  meterSet++;
  send({event: 'meter', value: METER, applied: meterSet});
};
const setDummy = why => {
  // P2's fighter object (PLAYER_INFO+0x20) must exist, or the drone setup
  // reads through a null pointer; try again next tick
  if (getPI(gi, 1).add(0x20).readPointer().isNull()) return;
  info.add(0x26).writeU8(DIFF);
  initDrone(info, 0, ENEMY);
  applied++;
  send({event: 'dummy', why: why, applied: applied, fighters: fighters(),
        type: info.add(0x25).readU8(), difficulty: info.add(0x26).readU8()});
};
const onForce = () => { forced = true; recv('force', onForce); };
recv('force', onForce);
recv('watch', () => { watching = true; });
Interceptor.attach(at('%(tick)s'), { onEnter() {
  if (wantJump) {
    wantJump = false;
    if (selection().isNull()) { send({event: 'nojump', why: 'no stage selection record yet'}); return; }
    if (STAGE && selectedStage() !== STAGE) setBg(gi, cstr(STAGE));
    if (!selectedStage()) { send({event: 'nojump', why: 'no stage selected'}); return; }
    if (FIGHTERS) FIGHTERS.forEach((f, pl) => {
      if (f[0]) setPlayer(gi, pl, cstr(f[0]));
      if (f[1]) setTrait(gi, pl, cstr(f[1]), 1);
      if (f[2] >= 0) useAlt(getPI(gi, pl), f[2]);
    });
    jumpFn(script, %(hash)d);
    send({event: 'jumped', fighters: fighters(), stage: selectedStage()});
    return;
  }
  if (!watching) return;
  if (METER >= 0 && meterOff()) setMeter();
  if (ENEMY < 0) return;
  if (forced) { forced = false; setDummy('P2 idle'); return; }
  if (getPI(gi, 1).add(0x20).readPointer().isNull()) return;
  if (info.add(0x25).readU8() !== ENEMY || info.add(0x26).readU8() !== DIFF) setDummy('changed');
}});
"""


BIND_JS = """
const base = Process.getModuleByName('MK10.exe').base;
const at = va => base.add(ptr(va).sub(ptr('0x140000000')));
const gi = at('%(gameinfo)s');
const getPI = new NativeFunction(at('%(getpi)s'), 'pointer', ['pointer', 'int']);
const getPad = new NativeFunction(at('%(getpad)s'), 'pointer', ['int']);
const unbind = new NativeFunction(at('%(unbind)s'), 'void', ['pointer']);
const bind = new NativeFunction(at('%(bind)s'), 'void', ['pointer', 'pointer']);
const platformInput = new NativeFunction(at('%(platform)s'), 'pointer', []);
const xvt = at('%(xvt)s');
const PLAYER = %(player)d, WHICH = %(which)d;     // WHICH: the n-th XInput gamepad slot, lowest first
// gamepad slots the XInput devices feed: PCInput's device map (std::map head
// at +0x180; node: +0x19 is-nil, +0x28 InputDevice*; device +8 gamepad index)
function xinputSlots() {
  const head = platformInput().add(0x180).readPointer();
  const out = [], seen = {}, stack = [head.add(8).readPointer()];
  while (stack.length) {
    const n = stack.pop();
    if (n.isNull() || n.equals(head) || seen[n] || n.add(0x19).readU8()) continue;
    seen[n] = 1;
    const dev = n.add(0x28).readPointer();
    if (!dev.isNull() && dev.readPointer().equals(xvt)) out.push(dev.add(8).readS32());
    stack.push(n.readPointer(), n.add(0x10).readPointer());
  }
  return out;
}
let done = false;
Interceptor.attach(at('%(tick)s'), {onEnter: function () {      // game thread, between frames
  if (done) return;
  done = true;
  try {
    const slots = xinputSlots().filter(i => i >= 0 && i <= 7).sort((x, y) => x - y);
    if (slots.length <= WHICH) { send({event: 'bind', ok: false, player: PLAYER, xinput: slots,
                                       why: 'no XInput device has gamepad slot number ' + WHICH}); return; }
    const want = slots[WHICH];
    const pi = getPI(gi.readPointer(), PLAYER);
    const cur = pi.add(0x50).readPointer(), pad = getPad(want);
    if (cur.equals(pad)) { send({event: 'bind', ok: true, player: PLAYER, slot: want, already: true}); return; }
    const was = cur.isNull() ? null : cur.readU32();
    // no GAMEPAD::UnbindChar on the old pad: it is the game's primary pad
    // (GFGGameInfo+0xC0), and getPInfo reads that pad's owner whenever button
    // glyphs are swapped (a keyboard press); with the owner cleared copy C
    // crashed there (12-03, getPInfo+0x17 reading 0x8)
    bind(pi, pad);
    if (PLAYER === 0) {
      const prim = gi.readPointer().add(0xc0).readPointer();
      if (!prim.isNull() && prim.add(8).readPointer().isNull()) prim.add(8).writePointer(pi);
    }
    send({event: 'bind', ok: pi.add(0x50).readPointer().equals(pad), player: PLAYER, slot: want, was: was,
          xinput: slots});
  } catch (e) { send({event: 'bind', ok: false, why: String(e)}); }
}});
"""


def bind_pad(pid: int, player: int = 0, timeout: float = 5.0, which: int = 0) -> dict:
    """Bind `player` (0 = P1) to the gamepad slot the XInput controller feeds
    (which = 1: the second XInput controller's slot, P2's pad from
    launch_copy.py --p2-pad; slots are taken lowest first).

    The game gives every input device a gamepad slot (PCInput's device map):
    on this PC the keyboards take slots 0-3 and the XInput controller (the
    copy's hooked pad) gets slot 4 (12-03, copies B and C). The debug jump into
    Practice binds P1 to GAMEPAD 0, a keyboard slot, so the bot's pad reached
    GAMEPAD 4 and moved nobody, and the practice pause menu (which listens to
    the pausing player's pad) ignored its Start. This binds P1 to the XInput
    slot (Input::BindCharToGamepad), once, on the game thread. The old pad is
    NOT unbound: it is the game's primary pad (GFGGameInfo+0xC0) and getPInfo
    reads its owner when button glyphs change; unbinding it crashed copy C
    (12-03) once a key was pressed."""
    session = frida.attach(pid)
    sc = session.create_script(BIND_JS % {
        "gameinfo": hex(GFG_GAME_INFO), "getpi": hex(GET_PLAYER_INFO), "getpad": hex(GET_GAMEPAD),
        "unbind": hex(UNBIND_CHAR), "bind": hex(BIND_CHAR), "platform": hex(PLATFORM_INPUT),
        "xvt": hex(XINPUT_DEVICE_VT), "tick": hex(ENGINE_TICK), "player": player, "which": which})
    got: list = []
    sc.on("message", lambda m, d: got.append(m.get("payload", m)))
    sc.load()
    try:
        t0 = time.time()
        while not got and time.time() - t0 < timeout:
            time.sleep(0.01)
    finally:
        sc.unload()
        session.detach()
    return got[0] if got else {"event": "bind", "ok": False, "why": "no engine tick (game frozen?)"}


def _fight_restarted(reader: StateReader, before: int | None, timeout: float,
                     settle: int = 60) -> float:
    """Seconds until a new fight runs: the fight frame counter went back below
    `before` (or there was no fight, then one) and has counted `settle` frames
    since. (A Practice-to-Practice jump showed a new fight 0.06 s in, 3 frames
    old; the dummy call made then hit a null drone inside InitializeDroneType,
    12-03. The practice script itself keeps setting the drone up for ~1 s.)"""
    t0 = time.time()
    prev, restarted, first = before, before is None, None
    while time.time() - t0 < timeout:
        s = reader.read()
        if s is None:
            restarted, first = True, None
        else:
            if prev is not None and s.frame < prev:
                restarted, first = True, s.frame
            elif restarted:
                first = s.frame if first is None else first
                if s.frame - first >= settle:
                    return time.time() - t0
            prev = s.frame
        time.sleep(0.02)
    raise SystemExit("no new fight within the timeout")


def fight_alive(reader: StateReader, seconds: float = 2.0) -> bool:
    """False when the fight has no fighters in the world: both at y 0 on every
    frame for `seconds` (or no state at all) while the clock runs. 12-06: copies
    1 and 2 of worstmm came up like this from their first jump (dummy 'P2 idle',
    the bot and the clone moving nobody) and recorded 6 blocks of nothing; a
    real fight never puts both fighters on the same spot."""
    end = time.time() + seconds
    while time.time() < end:
        s = reader.read()
        if s is not None and (s.p1.y != 0.0 or s.p2.y != 0.0):
            return True
        time.sleep(0.02)
    return False


def p2_kinds(reader: StateReader, seconds: float) -> Counter:
    """Action kinds ((action >> 8) & 0xFF) of P2 over `seconds`; 0 = idle."""
    kinds: Counter = Counter()
    last = -1
    end = time.time() + seconds
    while time.time() < end:
        s = reader.read()
        if s is None or s.frame == last:
            continue
        last = s.frame
        kinds[(s.p2.action >> 8) & 0xFF] += 1
    return kinds


def jump_to_practice(pid: int, enemy: int = 1, difficulty: int = 4, script: str = "Practice.mko",
                     func: str = "PracticeModeFromDebugJump", fighters: list | None = None,
                     stage: str | None = "bgnd_TrainingRoom",
                     min_watch: float = 4.0, dummy_timeout: float = 20.0, alive_check: float = 6.0,
                     timeout: float = 60.0, bind: bool = True, meter: int = 0) -> dict:
    """Jump, wait for the fight, keep the dummy at `enemy`/`difficulty`
    (-1 = leave it) through the practice script's own resets, and the Super
    Meter option at `meter` (0 NORMAL, 1 REFILL, -1 = leave it). `fighters`:
    None (keep), or per player (character or None, trait or None, alt
    palette 0/1 or -1). bind: afterwards bind P1 to the XInput pad's slot
    (bind_pad; the jump leaves P1 on a keyboard slot). Returns timings, what
    was set and the fighters the game has afterwards."""
    proc = Process.attach(pid=pid)
    reader = StateReader(proc)
    s = reader.read()
    before = s.frame if s is not None else None
    session = frida.attach(pid)
    sc = session.create_script(JUMP_JS % {
        "info": hex(PRACTICE_INFO), "init": hex(INIT_DRONE_TYPE), "jump": hex(GAMELOGIC_JUMP),
        "tick": hex(ENGINE_TICK), "script": script, "hash": fnv1(func),
        "enemy": enemy, "diff": difficulty, "meter": meter,
        "gameinfo": hex(GFG_GAME_INFO), "getpi": hex(GET_PLAYER_INFO), "setplayer": hex(SET_PLAYER),
        "settrait": hex(SET_TRAIT), "usealt": hex(USE_ALT), "fighters": json.dumps(fighters),
        "stage": json.dumps(stage), "setbg": hex(SET_BACKGROUND), "ggameinfo": hex(GGAME_INFO)})
    events: list = []
    sc.on("message", lambda m, d: events.append(m.get("payload", m)))
    sc.load()

    def dummies() -> list:
        return [e for e in events if isinstance(e, dict) and e.get("event") == "dummy"]

    try:
        t0 = time.time()
        while time.time() - t0 < 10 and not any(isinstance(e, dict) and e.get("event") in ("jumped", "nojump")
                                                 for e in events):
            time.sleep(0.01)
        refused = [e for e in events if isinstance(e, dict) and e.get("event") == "nojump"]
        if refused:
            raise SystemExit(f"jump not made: {refused[0]['why']}")
        fight = _fight_restarted(reader, before, timeout)
        out = {"fight_after": round(fight, 2)}
        if enemy >= 0:
            sc.post({"type": "watch"})      # only now: no drone calls during loading
            t_watch = last_change = time.time()
            seen, window, last, ok = 0, deque(maxlen=60), -1, False
            checked_alive = False
            while time.time() - t_watch < dummy_timeout:
                st = reader.read()
                if st is None or st.frame == last:
                    time.sleep(0.002)
                    continue
                last = st.frame
                if len(dummies()) != seen:
                    seen = len(dummies())
                    last_change = time.time()
                    window.clear()
                window.append(((st.p2.action >> 8) & 0xFF) != 0)
                if time.time() - t_watch < min_watch:
                    continue
                if enemy != 1 or (len(window) == window.maxlen and sum(window) >= 45):
                    ok = True
                    break
                if (not checked_alive and time.time() - t_watch >= alive_check
                        and len(window) == window.maxlen and sum(window) < 10):
                    # 12-14 (deadfights agent): a dead fight never comes back, and the watch
                    # used to sit out all of dummy_timeout first; a live fight passes at once
                    checked_alive = True
                    if not fight_alive(reader, 2.0):
                        out["dead_early"] = round(time.time() - t_watch, 1)
                        break
                if time.time() - last_change > 2.0 and sum(window) < 10:
                    sc.post({"type": "force"})
                    last_change = time.time()
            out.update({"dummy_ok": ok, "dummy_after": round(time.time() - t0, 2),
                        "applied": len(dummies()),
                        "why": [d["why"] for d in dummies()],
                        "p2_busy": f"{sum(window)}/{len(window)}"})
        elif meter >= 0:
            sc.post({"type": "watch"})      # the meter option alone: hold it through the script's start
            time.sleep(min_watch)
        else:
            time.sleep(0.5)
        last_event = (dummies() or [e for e in events if isinstance(e, dict) and e.get("event") == "jumped"]
                      or [{}])[-1]
        jumped = next((e for e in events if isinstance(e, dict) and e.get("event") == "jumped"), {})
        out.update({"stage": jumped.get("stage"),
                    "fighters": last_event.get("fighters"), "type": last_event.get("type"),
                    "difficulty": last_event.get("difficulty"),
                    "meter": [proc.u8(proc.rebase(PRACTICE_INFO + o)) for o in METER_BYTES],
                    "meter_writes": sum(1 for e in events if isinstance(e, dict) and e.get("event") == "meter"),
                    "errors": [e for e in events if isinstance(e, dict) and e.get("type") == "error"]})
    finally:
        sc.unload()
        session.detach()
    if not fight_alive(reader):
        from mkx import loadwait
        out["wait"] = loadwait.summary(proc)    # 12-08: game state, load screen, textures still streaming
        raise SystemExit(f"dead fight: no fighters in the world after the jump (both at y 0) {out}")
    if bind:
        out["pad"] = bind_pad(pid)
        if enemy == 2:                   # P2 on the second pad: bind it to the second XInput controller
            out["pad2"] = bind_pad(pid, player=1, which=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--script", default="Practice.mko")
    ap.add_argument("--func", default="PracticeModeFromDebugJump")
    ap.add_argument("--enemy", type=int, default=1,
                    help="dummy type after the jump (0 stand, 1 AI, 2 second controller: binds P2 to "
                         "the copy's P2 pad, launch_copy.py --p2-pad; -1 = leave the default)")
    ap.add_argument("--difficulty", type=int, default=4, help="dummy AI difficulty (4 = Very Hard)")
    ap.add_argument("--meter", type=int, default=0,
                    help="Practice's Super Meter option: 0 NORMAL (as in a match), 1 REFILL (the game's"
                         " default), -1 = leave it")
    ap.add_argument("--check", type=float, default=3.0, help="seconds to watch P2 afterwards (0 = skip)")
    ap.add_argument("--stage", default="bgnd_TrainingRoom", help="stage to select first ('' = keep)")
    for pl in ("p1", "p2"):
        ap.add_argument(f"--{pl}", default="", help="character, e.g. char_scorpion_a (default: keep)")
        ap.add_argument(f"--{pl}-var", default="", help="variation name or number, e.g. Hellfire")
        ap.add_argument(f"--{pl}-alt", type=int, default=-1,
                        help="alt palette 0/1 (default with both characters named: P2 alt only in a mirror)")
    ap.add_argument("--bind-only", action="store_true",
                    help="no jump: just bind P1 to the XInput pad's gamepad slot")
    a = ap.parse_args()
    if a.bind_only:
        print(bind_pad(a.pid))
        if a.enemy == 2:
            print(bind_pad(a.pid, player=1, which=1))
        return
    fighters = None
    if a.p1 or a.p2:
        fighters = []
        for pl in ("p1", "p2"):
            ch, var, alt = getattr(a, pl), getattr(a, f"{pl}_var"), getattr(a, f"{pl}_alt")
            if var and not ch:
                raise SystemExit(f"--{pl}-var needs --{pl}")
            if alt < 0 and a.p1 and a.p2:      # both named: P2 alt only in a mirror
                alt = 1 if pl == "p2" and a.p1 == a.p2 else 0
            fighters.append([ch or None, trait_name(ch, var) if var else None, alt])
    r = jump_to_practice(a.pid, a.enemy, a.difficulty, a.script, a.func, fighters, a.stage or None,
                         meter=a.meter)
    print(r)
    if a.check > 0:
        k = p2_kinds(StateReader(Process.attach(pid=a.pid)), a.check)
        busy = sum(v for kind, v in k.items() if kind != 0)
        print(f"P2 over {a.check:.0f} s: {busy} of {sum(k.values())} frames not idle "
              f"{ {hex(kind): v for kind, v in k.most_common(4)} }")


if __name__ == "__main__":
    main()

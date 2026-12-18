"""Live view of the bot's thinking, for a stream or video overlay.

12-10: an easy-on-the-eyes in-game overlay during fights that
shows the bot's thinking and how it works, for showcase videos.

train.py --overlay PORT starts it. The bot's thread only fills a small dict under
a lock, at each pick and on game frames (no network work on that thread); a
server thread on 127.0.0.1:PORT serves tools/overlay/overlay.html and sends the
dict as Server-Sent Events (/events) up to 30 times a second. Open
http://127.0.0.1:PORT/ in a browser, or add it to OBS as a Browser source
(1920x1080) over the game capture: ?layout=studio (default) draws panes beside
and under the game at 1280x720 (top left), ?layout=overlay one strip over a
full-size game. 12-10 restyle after a review of the first version: a flat
debug HUD (the bot's own mask names and numbers, q-values, a frame meter, a
trace), not rounded cards and prose.

Nothing here changes what the bot does: the pick is read after it is made, the
reflexes are wrapped only to note when they fire, and every hook passes its call
through unchanged (an error inside the overlay is printed once and the overlay
stops updating; the bot plays on). tools/overlay_replay.py feeds the same page
from a recorded run.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from mkx import movedata
from mkx.state import FLAG_AIRBORNE, block_name

DIR = Path(__file__).resolve().parent.parent / "tools" / "overlay"
PAGE = DIR / "overlay.html"

def _fire_code(bot, i, me, opp) -> str:
    """fireball_mask: a fireball cancel needs FBC_STAMINA; a plain fireball not from closer than FIREBALL_CLOSE."""
    if i in getattr(bot, "_fbc_i", ()):
        return f"fireball: fbc stamina {float(me.stamina):.0f}<{getattr(bot, 'FBC_STAMINA', 0):.0f}"
    return f"fireball: gap {abs(float(me.y) - float(opp.y)):.0f}<{getattr(bot, 'FIREBALL_CLOSE', 0):.0f}"


def _hf_code(bot, i, me, opp) -> str:
    """hellfire_mask: Hell Fire only against his projectiles thrown from range; while he is
    in a hit reaction (down, held, in the air) EX only; none at a projectile thrown from the air."""
    g = getattr(bot, "_hf_ground_ok", None)
    if g is not None and not g[i]:
        return "hellfire: EX only, opp down" if (int(opp.action) >> 8) & 0xFF == 0x46 else "hellfire: proj from air"
    return "hellfire: no opp projectile"


def _jg_code(bot, i, me, opp) -> str:
    """jump_gate_mask: no jumps while he is grounded in an attack's startup or active frames;
    else no neutral jump from beyond JUMP_GATE_NJ_REACH."""
    k = (int(opp.action) >> 8) & 0xFF
    return "jump_gate: opp attacking" if k in (0x52, 0x53) and int(opp.phase) in (1, 2) else "jump_gate: nj range"


def _meter_code(bot, i, me, opp) -> str:
    """meter_mask: an EX move needs n * EX_BAR of meter (PolicyBot._ex_bars)."""
    n = dict(getattr(bot, "_ex_bars", None) or ()).get(i)
    return f"meter: {float(me.meter):.2f}<{n * getattr(bot, 'EX_BAR', 1 / 3):.2f}" if n else "meter"


def _stamina_code(bot, i, me, opp) -> str:
    """stamina_mask: a run or back dash needs Env.RUN_STAMINA."""
    try:
        from mkx.env import Env
        return f"stamina: {float(me.stamina):.0f}<{Env.RUN_STAMINA:.0f}"
    except Exception:                     # noqa: BLE001
        return f"stamina: {float(me.stamina):.0f}"


# why the bot's rules took a move away: the mask attributes PolicyBot.allowed sets, shown as
# the mask function's name (mkx/bots.py) and, where the rule has them, its numbers
MASKS = (
    ("_ps_ok", "post_stun: block after a hit"),       # post_stun_mask
    ("_gate_ok", "stuff: opp hits first"),            # stuff_mask
    ("_fire_ok", _fire_code),                         # fireball_mask
    ("_hf_ok", _hf_code),                             # hellfire_mask
    ("_tele_ok", "teleport: opp can block"),          # teleport_mask
    ("_meter_ok", _meter_code),                       # meter_mask
    ("_stamina_ok", _stamina_code),                   # stamina_mask
    ("_pursuit_ok", "pursuit: no dash"),              # pursuit_mask (Jason)
    ("_aura_ok", "aura: still burning"),              # aura_mask
    ("_dead_ok", "dead_pick: no hit confirm"),        # dead_pick_mask
    ("_oki_ok", "oki_timing: ends before wake-up"),   # oki_timing_mask
    ("_zr_ok", "zoner_range: too far"),               # zoner_range_mask
    ("_ad_ok", "adapt: stuffed 2 of last 3"),         # adapt_mask
    ("_poke_ok", "poke: opp poke faster"),            # poke_mask
    ("_ctr_ok", "counters"),                          # counters_mask
    ("_jg_ok", _jg_code),                             # jump_gate_mask
    ("_ji_ok", "jumpin: opp jumping in"),             # jumpin_mask
    ("_lh_ok", "lie_hold: opp lying down"),           # lie_hold_mask
    ("_ch_ok", "crouch_high: opp crouching"),         # crouch_high_mask
    ("_co_ok", "clone_tele: ice clone in path"),      # clone_tele_mask
)

REFLEXES = (
    ("_escape", "escape", "Throw escape"),
    ("_free_punish", "punish", "Punish"),
    ("_proj_dodge", "dodge", "Projectile dodge"),
    ("_antiair", "antiair", "Anti-air"),
    ("_interrupt", "interrupt", "Interrupt"),
    ("_whiff", "whiff", "Whiff punish"),
)

PHASES = {1: "startup", 2: "active", 3: "recovery"}

_WORDS = {
    "wait": "Wait", "walk_f": "Walk forward", "walk_b": "Walk back", "crouch": "Crouch",
    "jump": "Jump", "jump_f": "Jump forward", "jump_b": "Jump back", "dash_f": "Dash forward",
    "dash_b": "Dash back", "run": "Run", "block": "Block", "block_low": "Low block", "guard": "Guard",
    "throw": "Throw", "throw_f": "Forward throw", "xray": "X-ray", "spear": "Spear",
    "teleport": "Teleport", "takedown": "Takedown", "ex_spear": "EX Spear", "ex_teleport": "EX Teleport",
    "fireball": "Fireball", "ex_fireball": "EX Fireball", "hellfire": "Hellfire",
    "ex_hellfire": "EX Hellfire", "flame_aura": "Flame Aura", "ex_flame_aura": "EX Flame Aura",
    "fbc": "Fireball cancel", "after_spear": "Spear follow-up", "oki_hf": "Hellfire on his get-up",
    "human_control": "The player has the pad",
}
_TAILS = {"fbc": "Fireball cancel", "aura": "Flame Aura", "tele": "Teleport", "spear": "Spear"}
_OPENERS = {"21": "2,1", "b12": "b+1,2", "f4": "f+4", "b3": "b+3", "123": "1,2,3", "spear": "Spear",
            "tele": "Teleport"}
_ROUTE_TAGS = {"open": "long", "tight": "tight", "ex": "EX", "ex2": "EX 2"}


def _notation(s: str) -> str:
    """'d1' -> 'd+1', 'f4' -> 'f+4'; strings like 'b+1,2' stay."""
    m = re.fullmatch(r"([dfb])(\d)", s)
    return f"{m.group(1)}+{m.group(2)}" if m else s


def pretty_macro(name: str) -> str:
    """'R_aura_21_tight' -> 'Combo from 2,1 (tight)', '2,1~fbc' -> '2,1 → Fireball cancel'."""
    if name in _WORDS:
        return _WORDS[name]
    if name.startswith("R_"):
        parts = name[2:].split("_")
        if parts and parts[0] == "aura":
            parts = parts[1:]
        head = _OPENERS.get(parts[0], parts[0]) if parts else "?"
        tags = [_ROUTE_TAGS.get(p, p) for p in parts[1:]]
        return f"Combo from {head}" + (f" ({', '.join(tags)})" if tags else "")
    if "~" in name:
        head, _, tail = name.partition("~")
        return f"{_notation(head)} → {_TAILS.get(tail, tail)}"
    return _notation(name)


def char_name(cid: str | None) -> str:
    if not cid:
        return ""
    try:
        n = (movedata.info(cid) or {}).get("name")
        if n:
            return str(n)
    except Exception:
        pass
    return cid.removeprefix("char_").rsplit("_", 1)[0].replace("_", " ").title()


def variation(cid: str | None, trait: str | None) -> str:
    if not cid or not trait:
        return ""
    if not str(trait).startswith("trait_"):
        return str(trait)                 # train.py's --variation is the name already
    try:
        return movedata.variation_name(cid, trait) or ""
    except Exception:
        return ""


_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_SPLIT = re.compile(r"_+|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Z])")
# words at the end of a move function's name that name a part or version of the move, not the move
_FUNC_NOISE = {"hit", "2nd", "3rd", "second", "final", "loop", "continue", "started", "start", "trait",
               "part", "anim", "from", "jf", "fstyle", "near", "far", "close", "away", "towards", "stolen"}


def func_label(func: str) -> str:
    """A display name for a move the move list does not name, from its function's name:
    pFuncFlyEXHit -> EX Fly, pFuncLightningStrikeEX -> EX Lightning Strike, pFuncCaneHook_Hit -> Cane Hook."""
    words = [w for w in _SPLIT.split(func.removeprefix("pFunc").replace("Chores", "_")) if w]
    ex = any(w.upper() in ("EX", "MB") for w in words)
    words = [w for w in words if w.upper() not in ("EX", "MB")]
    while words and (words[-1].lower() in _FUNC_NOISE or words[-1].isdigit()):
        words.pop()
    if not words:
        return _CAMEL.sub(" ", func.removeprefix("pFunc"))
    label = " ".join(w[:1].upper() + w[1:] for w in words).replace("Throw Attack", "Throw")
    return ("EX " if ex else "") + label



def fighter_state(action: int, flags: int) -> str:
    """A word for what a fighter is doing, from the action code (mkx/state.py)."""
    k, lo = (action >> 8) & 0xFF, action & 0xFF
    if k in (0x52, 0x53):
        return "attacking"
    if k == 0x12:
        return "throwing"
    if k == 0x46:
        return "knocked down" if lo in (0x0D, 0x10) else "hit"
    if k == 0x42:
        return "hit"
    if k in (0x4A, 0x4B, 0x08, 0x09, 0x0A, 0x0B):
        return "blocking"
    if k == 0x62:
        return "getting up" if lo == 0x02 else "grabbed"
    if flags & FLAG_AIRBORNE:
        return "jumping"
    if k == 0x20:
        if lo == 0x03:
            return "getting up"
        if lo in (0x10, 0x14):
            return "dashing"
        return "moving"
    if k == 0x01:
        return "crouching"
    return "standing"


_METER = {"hit": "h", "grabbed": "h", "blocking": "b", "knocked down": "k", "getting up": "k",
          "jumping": "j", "dashing": "m", "moving": "m"}


def meter_code(f) -> str:
    """One frame of a fighter for the page's frame meter: s, a, r = an attack's startup, active
    and recovery frames (x: an attack with no phase read), h = hit or held, b = blocking,
    k = down or getting up, j = in the air, m = walking or dashing, . = standing or crouching."""
    st = fighter_state(int(f.action), int(f.flags))
    if st in ("attacking", "throwing"):
        return {1: "s", 2: "a", 3: "r"}.get(int(f.phase), "x")
    return _METER.get(st, ".")


def xray_reason(bot, me, opp) -> str | None:
    """Why PolicyBot.xray_ok says no (its own checks, in its order), or None if it would allow it."""
    if me.meter < bot.XRAY_METER:
        return f"xray: meter {float(me.meter):.2f}<1.00"
    if opp.life > bot.XRAY_KILL:
        return f"xray: opp life {float(opp.life):.2f}>{bot.XRAY_KILL:.2f}"
    gap = abs(float(me.y) - float(opp.y))
    if gap > bot.XRAY_GAP:
        return f"xray: gap {gap:.0f}>{bot.XRAY_GAP:.0f}"
    kind, sub = (int(opp.action) >> 8) & 0xFF, int(opp.action) & 0xFF
    if kind in bot._XRAY_NO_KINDS:
        return "xray: opp blocking"
    if kind == 0x20 and sub in bot._JUMPS:
        return "xray: opp airborne"
    if kind == 0x46 and sub in (0x0D, 0x10):
        return "xray: opp down"
    return None


def veto(bot, i: int, me, opp) -> str:
    """Why the bot's rules took move i away (the first rule that did, PolicyBot.allowed), as the
    rule's name and numbers."""
    reach, slack = getattr(bot, "reach", None), getattr(bot, "REACH_SLACK", 0)
    gap = abs(float(me.y) - float(opp.y))
    if reach is not None and reach[i] + slack < gap:
        return f"reach: {reach[i] + slack:.0f}<{gap:.0f}"
    if i == getattr(bot, "xray", -1):
        r = xray_reason(bot, me, opp)
        if r:
            return r
    for attr, label in MASKS:
        m = getattr(bot, attr, None)
        if m is not None and not m[i]:
            return label(bot, i, me, opp) if callable(label) else label
    return "masked"


class Feed:
    """The shared state: written by the bot's thread, read by the server's."""

    METER = 120                           # frames in the page's frame meter

    def __init__(self):
        self.lock = threading.Lock()
        self.state: dict = {}
        self.version = 0
        self.events: deque = deque(maxlen=6)
        self.event_seq = 0
        self.inputs: deque = deque(maxlen=24)
        self.fm = (deque(maxlen=self.METER), deque(maxlen=self.METER))
        self._think_json: tuple | None = None

    def update(self, **kv) -> None:
        with self.lock:
            self.state.update(kv)
            self.version += 1

    def event(self, kind: str, text: str, f: int = 0) -> None:
        with self.lock:
            self.event_seq += 1
            self.events.append({"seq": self.event_seq, "kind": kind, "text": text, "f": f})
            self.version += 1

    def meter(self, me: str, opp: str) -> None:
        """One frame of each fighter for the frame meter (meter_code)."""
        with self.lock:
            self.fm[0].append(me)
            self.fm[1].append(opp)

    def pad(self, d: int, b: int) -> None:
        """One frame of the bot's pad: a repeat adds to the last entry's frame count."""
        with self.lock:
            if self.inputs and self.inputs[-1][0] == d and self.inputs[-1][1] == b:
                if self.inputs[-1][2] < 99:
                    self.inputs[-1][2] += 1
                    self.version += 1
                return
            self.inputs.append([d, b, 1])
            self.version += 1

    def snapshot(self, since: int) -> tuple[int, str | None]:
        with self.lock:
            if self.version == since:
                return since, None
            s = dict(self.state)          # values are replaced whole, never changed in place
            s["events"] = list(self.events)
            s["inputs"] = [list(x) for x in self.inputs]
            s["fm"] = ["".join(self.fm[0]), "".join(self.fm[1])]
            v = self.version
        # the pick (with every move's value) changes a few times a second, the rest every
        # frame: its JSON is made once per pick, not 30 times a second
        think = s.pop("think", None)
        body = json.dumps(s, separators=(",", ":"))
        if think is not None:
            tj = self._think_json
            if tj is None or tj[0] is not think:
                tj = self._think_json = (think, json.dumps(think, separators=(",", ":")))
            body = (body[:-1] + "," if len(body) > 2 else "{") + '"think":' + tj[1] + "}"
        return v, body


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False           # Windows: SO_REUSEADDR would share a port in use
    daemon_threads = True


class _Handler(BaseHTTPRequestHandler):
    feed: Feed

    def log_message(self, *_):            # quiet: the bot's console stays readable
        pass

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last, beat = -1, time.monotonic()
            try:
                while True:
                    v, body = self.feed.snapshot(last)
                    if body is not None:
                        self.wfile.write(b"data: " + body.encode() + b"\n\n")
                        self.wfile.flush()
                        last, beat = v, time.monotonic()
                    elif time.monotonic() - beat > 5:
                        self.wfile.write(b": beat\n\n")
                        self.wfile.flush()
                        beat = time.monotonic()
                    time.sleep(1 / 30)
            except OSError:               # the page closed or reloaded
                return
        if path in ("/", "/overlay", "/overlay.html"):
            try:
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            except OSError:
                self.send_error(500, "tools/overlay/overlay.html missing")
            return
        m = re.fullmatch(r"/static/([\w.-]+\.(jpg|png))", path)
        if m and (DIR / m.group(1)).is_file():
            self._send((DIR / m.group(1)).read_bytes(), "image/jpeg" if m.group(2) == "jpg" else "image/png")
            return
        self.send_error(404)


def serve(feed: Feed, port: int, host: str = "127.0.0.1") -> _Server:
    srv = _Server((host, port), type("OverlayHandler", (_Handler,), {"feed": feed}))
    threading.Thread(target=srv.serve_forever, daemon=True, name="overlay-server").start()
    return srv


class Overlay:
    """Fills the feed from a live bot (attach) or from recorded data (decision / frame)."""

    TOP = 8

    def __init__(self, port: int, macros: list[str], bot_char: str | None, opp_char: str | None,
                 bot_var: str | None = None, opp_trait: str | None = None, net_line: str = "",
                 mode: str = "live", net_name: str = ""):
        self.feed = Feed()
        self.macros = list(macros)
        self.labels = [pretty_macro(m) for m in self.macros]
        self.chars = (bot_char, opp_char)
        self.traits = (None, opp_trait)
        self._names = {c: self._move_names(c) for c in self.chars if c}
        self._moves: dict[tuple, dict | None] = {}
        self._frames = 0
        self.decisions = 0
        self._net_pol = None              # the policy object last described to the page
        self.dead = False
        self.port = port
        self.server = None
        try:
            self.server = serve(self.feed, port)
        except OSError as e:
            print(f"overlay: port {port} not available ({e}); no overlay this run", flush=True)
            self.dead = True
        self._fight = {"me": char_name(bot_char), "me_var": variation(bot_char, bot_var),
                       "opp": char_name(opp_char), "opp_var": variation(opp_char, opp_trait),
                       "net_line": net_line, "mode": mode, "net": {"name": net_name}}
        self.feed.update(fight=self._fight)

    def set_net(self, policy, name: str | None = None) -> None:
        """The net's shape for the page: ensemble size and layer widths (mkx/policy.py's dueling MLPs)."""
        self._net_pol = policy
        try:
            n0 = policy.nets[0]
            layers = ([int(n0.layers[0][0].shape[1])] + [int(w[0].shape[0]) for w in n0.layers]
                      + [int(n0.wa.shape[0])])
            net = {"name": self._fight["net"].get("name", "") if name is None else name,
                   "ensemble": len(policy.nets), "layers": layers}
        except Exception:                 # noqa: BLE001 - another kind of policy: no details
            return
        self._fight = dict(self._fight, net=net)
        self.feed.update(fight=self._fight)

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    # --- live hooks -----------------------------------------------------------------------
    def attach(self, env, bot) -> None:
        if self.dead:
            return
        me_index = int(getattr(env, "me", 0))
        if getattr(bot, "policy", None) is not None:
            self.set_net(bot.policy)
        act = bot.act

        def wrapped_act(e):
            pushed = getattr(bot, "fbc_pushed", 0)
            t0 = time.perf_counter()
            a = act(e)
            ms = (time.perf_counter() - t0) * 1e3     # the bot's own pick: rules and the net
            if not self.dead:
                try:
                    me, opp = e.seen()
                    why = "fbc" if getattr(bot, "fbc_pushed", 0) != pushed else None
                    pol = getattr(bot, "policy", None)
                    if pol is not None and pol is not self._net_pol:
                        # offline runs load the net after attach (train.py's maybe_reload) and
                        # swap in each new file: describe whichever one is playing
                        self.set_net(pol)
                    self.decision(getattr(bot, "_last_q", None), getattr(bot, "_last_ok", None), int(a),
                                  veto=lambda i: veto(bot, i, me, opp), why=why,
                                  explore=pol is None or getattr(bot, "_last_q", None) is None,
                                  ms=ms, step=getattr(pol, "step", None),
                                  eps=float(getattr(bot, "epsilon", 0.0) or 0.0))
                except Exception as ex:   # noqa: BLE001 - never stop the bot
                    self._fail(ex)
            return a

        bot.act = wrapped_act

        for attr, kind, text in REFLEXES:
            f = getattr(env, attr, None)
            if f is not None:
                setattr(env, attr, self._reflex(f, kind, text))

        wg = getattr(env, "_wake_guard", None)
        if wg is not None:
            prev = [False]

            def wake():
                r = wg()
                on = r != (0, 0)
                if on and not prev[0] and not self.dead:
                    self.feed.event("guard", "Wake-up guard", self._frames)
                prev[0] = on
                return r

            env._wake_guard = wake

        run = env.run

        def wrapped_run(macro, index=-1, on_frame=None):
            def of(s, d, b):
                if not self.dead:
                    try:
                        self.frame(s.fighter(me_index), s.fighter(1 - me_index), d, b)
                    except Exception as ex:   # noqa: BLE001
                        self._fail(ex)
                if on_frame is not None:
                    on_frame(s, d, b)
            return run(macro, index, on_frame=of)

        env.run = wrapped_run

    def _reflex(self, f, kind: str, text: str):
        def w(*a, **k):
            r = f(*a, **k)
            if r and not self.dead:
                self.feed.event(kind, text, self._frames)
            return r
        return w

    def _fail(self, ex: Exception) -> None:
        self.dead = True
        print(f"overlay: stopped updating after an error ({type(ex).__name__}: {ex}); the bot plays on",
              flush=True)

    # --- the data -------------------------------------------------------------------------
    def decision(self, q, ok, a: int, veto=None, why: str | None = None, explore: bool = False,
                 passed: str | None = None, ms: float | None = None, step: int | None = None,
                 eps: float | None = None) -> None:
        """One pick: the network's top moves (q = its value for each), which of them the
        rules took away and why, and the move played. `passed` tags allowed moves rated
        above the one played (the replay cannot tell why)."""
        self.decisions += 1
        top, value, margin, qall, okall = [], None, None, None, None
        if q is not None:
            q = np.asarray(q, dtype=float)
            allowed = np.ones(len(q), bool) if ok is None else np.asarray(ok, bool)
            qall = np.round(q, 3).tolist()                     # every move, for the page's q strip
            okall = (allowed.astype(np.uint8) + 48).tobytes().decode()      # "1" allowed, "0" masked
            best_ok = int(np.argmax(np.where(allowed, q, -np.inf)))
            if why is None:
                if a != best_ok:
                    why = "mix-up" if allowed[a] else "override"
                elif int(np.argmax(q)) != a:
                    why = "rules"
                else:
                    why = "network"
            if passed is None:
                passed = {"mix-up": "passed: mixup", "fbc": "passed: fbc push"}.get(why)
            order = [int(i) for i in np.argsort(-q)[: self.TOP]]
            if a not in order and 0 <= a < len(q):
                order.append(a)
            for i in order:
                row = {"i": i, "label": self.labels[i] if i < len(self.labels) else str(i),
                       "q": round(float(q[i]), 3), "ok": bool(allowed[i]), "pick": i == a}
                if not allowed[i] and veto is not None:
                    row["veto"] = veto(i)
                elif i != a and passed and 0 <= a < len(q) and q[i] > q[a]:
                    row["veto"] = passed
                top.append(row)
            if 0 <= a < len(q):
                value = round(float(q[a]), 3)
                rest = np.where(allowed, q, -np.inf)
                rest[a] = -np.inf
                if np.isfinite(rest.max()):
                    margin = round(float(q[a] - rest.max()), 3)
        elif why is None:
            why = "exploring" if explore else "network"
        self.feed.update(think={
            "seq": self.decisions, "f": self._frames, "a": a,
            "pick": self.labels[a] if 0 <= a < len(self.labels) else str(a),
            "raw": self.macros[a] if 0 <= a < len(self.macros) else "", "why": why, "value": value,
            "margin": margin, "top": top, "ms": None if ms is None else round(float(ms), 3),
            "step": None if step is None else int(step), "eps": None if eps is None else round(float(eps), 3),
            "qall": qall, "okall": okall})

    @staticmethod
    def _move_names(char: str) -> dict:
        try:
            return {m["key"]: (m.get("name"), m.get("input"))
                    for m in movedata.info(char)["moves"] if m.get("key")}
        except Exception:
            return {}

    def _move(self, side: int, h: int) -> dict | None:
        """The move a hash names: its name, input and data (movedata, by function hash)."""
        char = self.chars[side]
        if not h or not char:
            return None
        key = (side, h)
        if key not in self._moves:
            out = None
            try:
                m = movedata.by_hash(char, h, self.traits[side]) or {}
            except Exception:
                m = {}
            k, func = m.get("key"), m.get("func") or ""
            name, inp = self._names.get(char, {}).get(k, (None, None)) if k else (None, None)
            if name:
                label = ("EX " if re.search(r"EX(_|$)", k) else "") + name
            elif inp and inp.startswith("j."):
                label = "Jump attack"
            elif func and not func.startswith("attack"):
                label = func_label(func)
            else:
                label = ""
            if label:
                out = {"name": label, "input": inp or "", "level": m.get("level") or "",
                       "startup": m.get("startup"), "adv": m.get("block_adv")}
            self._moves[key] = out
        return self._moves[key]

    def _fighter(self, f, side: int) -> dict:
        action, flags = int(f.action), int(f.flags)
        st = fighter_state(action, flags)
        mv = self._move(side, int(f.move_hash)) if st in ("attacking", "throwing") else None
        level = block_name(int(f.block_req)) if st in ("attacking", "throwing") else ""
        if level in ("", "none"):
            level = mv["level"] if mv else ""
        return {"life": round(float(f.life), 3), "meter": round(float(f.meter), 3), "state": st,
                "air": bool(flags & FLAG_AIRBORNE),
                "phase": PHASES.get(int(f.phase), "") if st in ("attacking", "throwing") else "",
                "move": mv["name"] if mv else "", "input": mv["input"] if mv else "", "level": level,
                "startup": mv["startup"] if mv else None, "adv": mv["adv"] if mv else None}

    def frame(self, me, opp, d: int, b: int) -> None:
        """One game frame: the bot's pad and the frame meter every frame, the fighters every other frame."""
        self.feed.pad(int(d), int(b))
        self.feed.meter(meter_code(me), meter_code(opp))
        self._frames += 1
        if self._frames % 2:
            return
        self.feed.update(bot=self._fighter(me, 0), opp=self._fighter(opp, 1),
                         gap=int(round(abs(float(me.y) - float(opp.y)))), frame=self._frames)

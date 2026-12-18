"""What a run is, from its folder name and meta.json: when, which copy, against whom, with which net and
which rules. No chunk is read here (mkx/analysis/index.py does that).

Folder names: <MMDD_HHMMSS>_<tag>_s<slot> (copies; slot 9 = the takeover online). People's runs in
data/human_runs: <MMDD>_s<n>_<player>_<character>_<variation>.

Online runs' A/B arm is kept out of every printed table (the arm of an
online match is never shown). It is stored as arm_hidden; only aggregate A/B readouts use it.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

NAME_RE = re.compile(r"^(?P<stamp>\d{4}_\d{6})_(?P<tag>.+?)(?:_s(?P<slot>\d+))?$")
HUMAN_RE = re.compile(r"^(?P<day>\d{4})_s(?P<slot>\d+)_(?P<tag>.+)$")
CPU_LEVELS = {"VeryEasy": 2, "Easy": 4, "Medium": 7, "Hard": 10, "VeryHard": 15}
# Meta keys that are not on/off rules: left out of the setup signature
NOT_RULES = {"macros", "me", "variation", "player", "opp", "opp_char", "opp_trait", "weights", "bot", "eps",
             "reaction_delay", "reach", "side_from", "ab", "ab_block", "ab_cross", "ab_cross_block", "arm",
             "online", "takeover", "p2_person", "hide_frames", "hide_regime", "meter_match_opp",
             "predict_time_share", "rise_time_share", "oki_gate_share", "who", "stretch", "confidence",
             "extra_features"}


def _year(month: int) -> int:
    return 2026 if month >= 6 else 2027


def parse_name(name: str) -> dict | None:
    """stamp, start (datetime), day 'MMDD', tag, slot (-1 if none) of a run folder name"""
    m = NAME_RE.match(name)
    if m:
        st = m["stamp"]
        mo = int(st[:2])
        start = datetime(_year(mo), mo, int(st[2:4]), int(st[5:7]), int(st[7:9]), int(st[9:11]))
        return {"stamp": st, "start": start, "day": st[:4], "tag": m["tag"],
                "slot": int(m["slot"]) if m["slot"] else -1}
    m = HUMAN_RE.match(name)
    if m:
        d = m["day"]
        mo = int(d[:2])
        return {"stamp": d + "_000000", "start": datetime(_year(mo), mo, int(d[2:]), 0, 0, 0), "day": d,
                "tag": m["tag"], "slot": int(m["slot"])}
    return None


def short_char(char_id: str | None) -> str:
    """'char_johnnycage_a' -> 'johnnycage'"""
    c = (char_id or "?").removeprefix("char_")
    return re.sub(r"_[a-z]$", "", c)


def trait_digit(trait: str | None) -> int:
    m = re.search(r"(\d+)$", trait or "")
    return int(m.group(1)) if m else 0


_names: dict = {}


def opponent_name(char_id: str | None, trait: str | None) -> tuple[str, str]:
    """('Quan Chi', 'Summoner') from the move data (the game's trait number, not the costume letter)"""
    key = (char_id, trait)
    if key not in _names:
        name, var = short_char(char_id), ""
        try:
            from mkx import movedata
            for cid in (char_id, re.sub(r"_[a-z]$", "_a", char_id or "")):
                info = movedata.info(cid) if cid else None
                if info:
                    name = info.get("name", name)
                    var = movedata.variation_name(cid, trait) or ""
                    break
        except Exception:
            pass
        _names[key] = (name, var)
    return _names[key]


def on(v) -> bool:
    """is a meta value an active rule"""
    return v not in (None, False, 0, 0.0, "", "off", "none", [], {}) and not (isinstance(v, dict) and v.get("on") is False)


def setup_of(meta: dict) -> str:
    """the active rules, sorted, '+'-joined (for grouping and for telling two setups apart)"""
    return "+".join(sorted(k for k, v in meta.items() if k not in NOT_RULES and on(v)))


def flag_value(v):
    """a compact, JSON-safe form of a meta value"""
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, list):
        return f"list({len(v)})"
    if isinstance(v, dict):
        return {k: flag_value(x) for k, x in list(v.items())[:12]} if len(v) <= 12 else f"dict({len(v)})"
    return str(v)


def net_of(weights: str | None) -> str:
    """'weights/hellfire_h6m/latest.npz' -> 'h6m'; a frozen file adds its name: 'h6m:ab_1207_2134'"""
    if not weights:
        return "?"
    parts = weights.replace("\\", "/").split("/")
    folder = parts[-2] if len(parts) >= 2 else ""
    net = re.sub(r"^[a-z]+_", "", folder) if folder else "?"
    stem = parts[-1].rsplit(".", 1)[0]
    return net if stem == "latest" else f"{net}:{stem}"


def classify(name: str, meta: dict, human_folder: bool = False) -> dict:
    """the run's descriptive columns"""
    p = parse_name(name) or {"stamp": "", "start": None, "day": "", "tag": name, "slot": -1}
    opp = str(meta.get("opp") or "")
    first = opp.split()[0] if opp else ""
    online = bool(meta.get("online") or meta.get("takeover"))
    if human_folder or meta.get("bot") == "human":
        kind = "human"
    elif online:
        kind = "online"
    else:
        kind = "copy"
    if kind in ("online", "human"):
        opp_kind = "person"
    elif first in CPU_LEVELS:
        opp_kind = "cpu"
    elif first == "versus":
        opp_kind = "cpu"
    elif first == "person":
        opp_kind = "standin"
    elif first in ("clone", "practice", "test"):
        opp_kind = {"clone": "clone", "practice": "dummy", "test": "test"}[first]
    else:
        opp_kind = first or ("human" if kind == "human" else "?")
    char, trait = meta.get("opp_char"), meta.get("opp_trait")
    cname, var = opponent_name(char, trait) if char else ("?", "")
    arm = meta.get("arm")
    return {
        "name": name, "kind": kind, "tag": p["tag"], "slot": p["slot"], "stamp": p["stamp"],
        "start": p["start"], "day": p["day"],
        "opp_kind": opp_kind, "cpu_label": first if first in CPU_LEVELS else "",
        "level": float(CPU_LEVELS[first]) if first in CPU_LEVELS else float("nan"),
        "level_src": "label" if first in CPU_LEVELS else "",
        "opp": short_char(char) if char else "?", "opp_var": trait_digit(trait),
        "opp_name": f"{cname} ({var})" if var else cname,
        "person": str(meta.get("p2_person") or ""),
        "me": short_char(meta.get("me")), "my_var": str(meta.get("variation") or ""),
        "net": net_of(meta.get("weights")), "weights": str(meta.get("weights") or ""),
        "arm": "" if kind == "online" else str(arm or ""),
        "arm_hidden": str(arm or "") if kind == "online" else "",
        "ab": str(meta.get("ab") or ""),
        "setup": setup_of(meta),
        "flags": json.dumps({k: flag_value(v) for k, v in meta.items() if k not in NOT_RULES and on(v)},
                            sort_keys=True, default=str),
        "player": int(meta.get("player", 0) or 0),
    }

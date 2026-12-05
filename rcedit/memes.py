"""Meme treatments: turns `{"id": "fail", "t": 12.4}` entries into real timeline edits.

A meme = a short window [t, t+dur) where we can (per presets/memes.yaml):
  * split the shot under it and punch in / shake / change the look / freeze the picture,
  * add its sound (original one-shot SFX and/or an original meme music sting, see meme_sfx.py),
  * add its caption, a flash or letterbox bars,
  * mute the background music under a sting.
Product shots (role product / product_true) never get a look change, zoom or freeze: product truth wins;
the meme then only adds sound + text.

Expansion is idempotent: each entry gets `"expanded": true`, and everything it adds carries `"meme": <id>`,
so `strip()` can undo it before re-expanding after the user edits a meme's time or text.
"""
from __future__ import annotations

import copy

from .util import ROOT, load_yaml, log

FPS = 30
LIB_PATH = ROOT / "presets" / "memes.yaml"
TOP = [0.5, 0.15]


def library() -> dict:
    return load_yaml(LIB_PATH)


def _f(x: float) -> float:
    return round(round(x * FPS) / FPS, 4)


def _is_product(sh: dict) -> bool:
    return bool(sh.get("product_true") or sh.get("role") in ("product", "flaw", "hero"))


def split_at(tl: dict, t: float) -> None:
    """Split the shot that contains output time t into two contiguous shots (frame-aligned)."""
    t = _f(t)
    shots = tl["shots"]
    for i, sh in enumerate(shots):
        a, d = sh["start"], sh["dur"]
        if a + 1 / FPS - 1e-6 < t < a + d - 1 / FPS + 1e-6:
            left, right = copy.deepcopy(sh), copy.deepcopy(sh)
            left["dur"] = _f(t - a)
            right["dur"] = _f(d - left["dur"])
            right["start"] = round(a + left["dur"], 4)
            sp = sh.get("speed", 1.0)
            if sh.get("kind") == "video":
                right["in"] = round(sh.get("in", 0) + left["dur"] * sp, 4)
            if sh.get("audio_from"):
                right["audio_from"] = dict(sh["audio_from"], **{"in": round(sh["audio_from"].get("in", 0) + left["dur"], 4)})
            if sh.get("freeze_at") is not None:  # keep an existing freeze in whichever half owns it
                fz = sh["freeze_at"]
                if fz >= left["dur"]:
                    left.pop("freeze_at")
                    right["freeze_at"] = round(fz - left["dur"], 4)
                else:
                    right["freeze_at"] = 0.0
            right["audio_seamless"] = True  # same source, contiguous: no fade at the split
            right["id"] = sh["id"] + "m"
            shots[i:i + 1] = [left, right]
            return


def _window_shots(tl: dict, a: float, b: float) -> list[dict]:
    return [s for s in tl["shots"] if s["start"] >= a - 1e-3 and s["start"] + s["dur"] <= b + 1e-3]


def strip(tl: dict) -> None:
    """Remove everything memes added (to re-expand after an edit). Shot splits stay (harmless)."""
    tl["overlays"] = [o for o in tl.get("overlays", []) if "meme" not in o]
    for o in tl["overlays"]:
        if "meme_orig" in o:
            o["start"], o["dur"] = o.pop("meme_orig")
    au = tl.setdefault("audio", {})
    au["sfx"] = [s for s in au.get("sfx", []) if "meme" not in s]
    mus = au.get("music") or {}
    if mus:
        mus["mute"] = [m for m in mus.get("mute", []) if not (isinstance(m, dict) or len(m) > 2)]
    for sh in tl["shots"]:
        for k in [k for k in sh if k.startswith("meme_")]:
            orig = sh.pop(k)
            key = k[len("meme_"):]
            if orig is None:
                sh.pop(key, None)
            else:
                sh[key] = orig
    for m in tl.get("memes", []):
        m.pop("expanded", None)


def _set(sh: dict, key: str, val) -> None:
    """Change a shot field, remembering the original so strip() can restore it."""
    if f"meme_{key}" not in sh:
        sh[f"meme_{key}"] = sh.get(key)
    sh[key] = val


def expand(tl: dict) -> int:
    memes = tl.get("memes") or []
    todo = [m for m in memes if not m.get("expanded")]
    if not todo:
        return 0
    lib = library()
    looks = lib.get("looks", {})
    gains = lib.get("gain_db", {"sfx": -14, "sting": -17})
    total = sum(s["dur"] for s in tl["shots"])
    # recompute starts (robust to hand edits)
    t = 0.0
    for s in tl["shots"]:
        s["start"] = round(t, 4)
        t += s["dur"]
    au = tl.setdefault("audio", {})
    au.setdefault("sfx", [])
    n = 0
    for m in todo:
        spec = lib.get(m["id"])
        if not spec or m["id"] in ("looks", "gain_db"):
            log(f"meme '{m['id']}' not in presets/memes.yaml — skipped")
            continue
        a = _f(max(0.0, float(m["t"])))
        dur = float(m.get("dur", spec.get("dur", 1.2)))
        b = _f(min(total, a + dur))
        if spec.get("freeze"):  # a freeze never crosses a cut (it would freeze the next shot's start)
            host = next((s for s in tl["shots"] if s["start"] - 1e-3 <= a < s["start"] + s["dur"] - 1e-3), None)
            if host:
                b = min(b, _f(host["start"] + host["dur"]))
        if b - a < 2 / FPS:
            continue
        tag = m["id"]
        # ---- picture: split shots at the window edges, then treat the shots inside
        split_at(tl, a)
        split_at(tl, b)
        t = 0.0
        for s in tl["shots"]:
            s["start"] = round(t, 4)
            t += s["dur"]
        for sh in _window_shots(tl, a, b):
            if _is_product(sh) or sh.get("kind") not in ("video", "image"):
                continue  # product truth: no look/zoom/freeze on garments
            if spec.get("zoom"):
                _set(sh, "punch", round(float(sh.get("punch", 1.0)) * float(spec["zoom"]), 3))
            if spec.get("shake") and sh.get("kind") == "video":
                _set(sh, "shake", spec["shake"])
            lk = looks.get(spec.get("look") or "")
            if lk:
                extra = sh.get("grade_extra")
                _set(sh, "grade_extra", f"{extra},{lk}" if extra else lk)
            if spec.get("freeze") and sh.get("kind") == "video":
                _set(sh, "freeze_at", 0.0)  # picture freezes; her voice keeps going (no words lost)
                if spec.get("mute_source"):
                    _set(sh, "keep_audio", False)
                    _set(sh, "audio_from", None)
        # ---- sound
        if spec.get("sfx"):
            au["sfx"].append({"name": spec["sfx"], "file": f"audio/rc/sfx/{spec['sfx']}.wav", "t": round(a - 0.02, 3),
                              "gain_db": m.get("gain_db", gains["sfx"]), "meme": tag})
        if spec.get("sting"):
            au["sfx"].append({"name": spec["sting"], "file": f"audio/rc/meme/{spec['sting']}.wav", "t": round(a, 3),
                              "gain_db": m.get("sting_gain_db", gains["sting"]), "meme": tag})
        mus = au.get("music") or {}
        if spec.get("mute_music") and mus:
            mus.setdefault("mute", []).append([a, b, tag])
        # ---- graphics
        if spec.get("flash"):
            tl["overlays"].append({"type": "flash", "start": a, "dur": 0.14, "z": 50, "strength": 0.5, "meme": tag})
        if spec.get("letterbox"):
            tl["overlays"].append({"type": "letterbox", "start": a, "dur": round(b - a, 3), "z": 40, "bar": 170,
                                   "meme": tag})
        txt = m.get("text", (spec.get("text") or {}).get("txt", ""))
        if txt:
            # captions in the same band step aside while the meme caption is up (restored by strip())
            my = m.get("xy", TOP)[1]
            tb = a + max(b - a, 1.2)
            for o in tl["overlays"]:
                if o.get("style") != "caption" or "meme" in o or "meme_orig" in o:
                    continue
                oy = (o.get("xy") or [0.5, 0.79])[1]
                oa, ob = o["start"], o["start"] + o["dur"]
                if abs(oy - my) < 0.09 and oa < tb and ob > a:
                    o["meme_orig"] = [oa, o["dur"]]
                    if oa < a:
                        o["dur"] = round(a - oa, 3)
                    elif ob > tb:
                        o["start"], o["dur"] = round(tb, 3), round(ob - tb, 3)
                    else:
                        o["dur"] = 0.0
            ts = spec.get("text") or {}
            tl["overlays"].append({"type": "text", "text": txt, "style": m.get("style", ts.get("style", "meme")),
                                   "anim": ts.get("anim", "pop"), "start": a, "dur": round(max(b - a, 1.2), 3),
                                   "xy": m.get("xy", TOP), "size": m.get("size"), "z": 30, "meme": tag,
                                   **({"cps": 0.04} if ts.get("anim") == "type" else {})})
            if tl["overlays"][-1]["size"] is None:
                tl["overlays"][-1].pop("size")
        m["expanded"] = True
        n += 1
    # re-id shots
    for i, s in enumerate(tl["shots"]):
        s["id"] = f"s{i:02d}"
    log(f"memes: expanded {n}")
    return n

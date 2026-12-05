"""Planner: footage + preset (+ reference style profile) + brief -> editable timeline JSON.

The timeline is the editable project: every cut, in-point, framing, camera move, grade, text layer,
SFX hit and music offset is a plain JSON field you (or Claude) can tweak, then `./rc render` it again.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from . import analyze as AN
from . import audio as A
from .util import ASSETS, FPS, PRESETS, EditError, load_yaml, log

ROLE_TAGS = {
    "hook": ["hook", "funny"],
    "hero": ["hero", "product", "front", "flatlay"],
    "product": ["product", "flatlay", "hanger", "front", "back", "hero"],
    "detail": ["detail", "logo", "tag", "back"],
    "model": ["model", "lookbook"],
    "bts": ["bts", "thrift", "store", "pack"],
    "thrift": ["thrift", "store", "bts"],
    "funny": ["funny"],
    "flaw": ["flaw"],
    "outro": ["outro", "logo", "pack", "store"],
}


# ------------------------------------------------------------------ presets
def list_presets() -> list[str]:
    return sorted(p.stem for p in PRESETS.glob("*.yaml") if p.stem not in ("music_library", "memes"))


def load_preset(name: str) -> dict:
    p = PRESETS / f"{name}.yaml"
    if not p.exists():
        raise EditError(f"unknown style preset '{name}'. Available: {', '.join(list_presets())}")
    pr = load_yaml(p)
    base = pr.get("extends")
    if base:
        parent = load_preset(base)
        pr = deep_merge(parent, pr)
    return pr


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_reference(preset: dict, prof: dict, strength: float = 1.0) -> dict:
    """Bend the preset toward a measured reference style (pacing, look, motion, text, sfx)."""
    r = prof.get("recipe") or {}
    p = copy.deepcopy(preset)
    look = p.setdefault("look", {})
    gr = r.get("grade") or {}
    if r.get("grain") is not None:
        look["grain"] = round((1 - strength) * look.get("grain", 0.2) + strength * r["grain"], 2)
    if r.get("vhs") is not None:
        look["vhs"] = bool(r["vhs"]) or look.get("vhs", False) and strength < 0.5
    if gr:
        look["vignette"] = gr.get("vignette", look.get("vignette"))
        look["ref_grade"] = gr  # applied as extra eq on top of the preset grade
    if r.get("letterbox"):
        look["letterbox"] = True
    p.setdefault("pacing", {})
    if r.get("target_shot_len"):
        p["pacing"]["target_shot_len"] = r["target_shot_len"]
        p["pacing"]["min_shot"] = max(0.3, min(p["pacing"].get("min_shot", 0.4), r["shot_len_range"][0]))
    if r.get("hook_first_cut_max"):
        p["pacing"]["hook_first_cut_max"] = r["hook_first_cut_max"]
    if r.get("accelerate") is not None:
        p["pacing"]["accelerate"] = r["accelerate"]
    cam = p.setdefault("camera", {})
    bias = r.get("camera_bias")
    if bias in ("push-in", "pull-out", "pan", "tilt", "handheld"):
        mapping = {"push-in": "push_in", "pull-out": "pull_out", "pan": "pan_lr", "tilt": "pan_up", "handheld": "drift"}
        cam["still_moves"] = [mapping[bias]] + [m for m in cam.get("still_moves", []) if m != mapping[bias]]
        if bias == "handheld":
            cam["handheld"] = max(cam.get("handheld", 0.4), 0.8)
    if r.get("text_density"):
        p.setdefault("typography", {})["density"] = r["text_density"]
    if r.get("sfx_density"):
        p.setdefault("sfx", {})["density"] = r["sfx_density"]
    if r.get("flash_cuts"):
        p.setdefault("transitions", {})["section"] = "flash"
    if r.get("music_bpm"):
        p.setdefault("music", {})["target_bpm"] = r["music_bpm"]
    p["_reference"] = prof.get("source")
    return p


# ------------------------------------------------------------------ music
def music_catalog() -> dict:
    return load_yaml(PRESETS / "music_library.yaml").get("tracks", {})


def choose_music(preset: dict, brief: dict) -> tuple[str, dict]:
    if brief.get("music"):
        mp = Path(brief["music"])
        return str(mp if mp.is_absolute() else (Path(brief.get("_base", ".")) / mp).resolve()), {}
    lib = music_catalog()
    m = preset.get("music", {})
    if m.get("track") and m["track"] in lib:
        return str(ASSETS / lib[m["track"]]["file"]), lib[m["track"]]
    moods = set(m.get("moods", []))
    tb = m.get("target_bpm")
    best, best_s = None, -1e9
    for k, v in lib.items():
        f = ASSETS / v["file"]
        if not f.exists():
            continue
        s = len(moods & set(v.get("moods", []))) * 2 - abs(v.get("energy", .5) - m.get("energy", .6)) * 2
        if k in m.get("prefer", []):
            s += 3
        s += ((hash(brief.get("idea", "")) + hash(k)) % 7) * 0.05  # vary between edits
        if s > best_s:
            best, best_s = k, s
    if not best:
        raise EditError("no music found. Run `./rc setup` (generates the brand tracks) or pass --music.")
    return str(ASSETS / lib[best]["file"]), lib[best]


def music_grid(path: str, cache_dir: Path) -> dict:
    import json
    key = Path(path).name + ".beats.json"
    cp = cache_dir / key
    if cp.exists():
        return json.loads(cp.read_text())
    cat = ASSETS / "audio" / "rc" / "catalog.json"
    info = None
    if cat.exists() and "/audio/rc/music/" in path:
        c = json.loads(cat.read_text())
        for v in c.get("music", {}).values():
            if Path(v["file"]).name == Path(path).name:
                bpm = v["bpm"]
                beat = 60 / bpm
                n = int(v["duration"] / beat)
                beats = [round(i * beat, 4) for i in range(n)]
                info = {"bpm": bpm, "beats": beats, "downbeats": beats[::4], "duration": v["duration"],
                        "energy": [0.5] * int(v["duration"] / 0.5), "energy_win": 0.5}
    if info is None:
        info = A.analyze_music(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(info))
    return info


# ------------------------------------------------------------------ helpers
def roles_of(clip: dict) -> set[str]:
    tags = set(clip.get("tags", []))
    roles = set()
    for role, ts in ROLE_TAGS.items():
        if tags & set(ts) or (role == "model" and any(t.startswith("model:") for t in tags)):
            roles.add(role)
    if not roles:  # untagged: infer
        box = clip.get("subject_box", [0, 0, 1, 1])
        plain_bg = (box[2] - box[0]) < 0.9 or (box[3] - box[1]) < 0.9
        if clip["kind"] == "image":
            roles |= {"product", "hero"} if plain_bg else {"model"}
        else:
            roles |= {"bts"} if clip.get("has_audio") else {"model"}
    if clip["kind"] == "video" and clip.get("motion", 0) > 6:
        roles.add("hook")
    roles.add("any")
    return roles


def model_name(clip: dict) -> str | None:
    for t in clip.get("tags", []):
        if t.startswith("model:"):
            return t.split(":", 1)[1]
    return None


class Picker:
    def best(self, roles: list[str]) -> dict:
        """Highest-quality clip of the first role that has one (reuse allowed) — for end cards."""
        for role in roles:
            pool = [c for c in self.clips if role in c["_roles"] and "flaw" not in c["_roles"] and c is not self.prev]
            if pool:
                pool.sort(key=lambda c: (-("hero" in c.get("tags", [])), -c.get("sharpness", 0)))
                c = pool[0]
                c["_used"] += 1
                self.prev = c
                return c
        return self.pick(roles)

    def __init__(self, clips: list[dict]):
        self.clips = [c for c in clips if c.get("kind") in ("image", "video")]
        if not self.clips:
            raise EditError("no usable footage found (images or videos).")
        for c in self.clips:
            c["_roles"] = roles_of(c)
            c["_used"] = 0
            c["_windows"] = []
        self.prev = None

    def pick(self, roles: list[str], exclude_flaw: bool = True) -> dict:
        for role in roles:
            pool = [c for c in self.clips if role in c["_roles"]]
            if exclude_flaw and role != "flaw":
                pool = [c for c in pool if "flaw" not in c["_roles"]] or pool
            if role != "any" and pool and min(c["_used"] for c in pool) >= 2:
                continue  # role exhausted, fall through
            if role != "any" and pool and all(c is self.prev for c in pool):
                continue  # only the clip we just showed: try the next role instead of repeating it
            if pool:
                pool.sort(key=lambda c: (c["_used"], c is self.prev, -c.get("sharpness", 0)))
                c = pool[0]
                if c is self.prev and len(pool) > 1:
                    c = pool[1]
                c["_used"] += 1
                self.prev = c
                return c
        c = min(self.clips, key=lambda c: c["_used"])
        c["_used"] += 1
        self.prev = c
        return c


def _toks(x: str) -> set:
    import re
    stop = {"the", "and", "with", "vintage", "our", "this", "that", "cut", "right", "jpg", "png", "mp4", "mov"}
    return {t for t in re.findall(r"[a-z]+", x.lower()) if len(t) > 2} - stop


def pick_line(lines: list, clip: dict, clips: list) -> int | None:
    """Choose a line that fits the shot: a line naming a garment only goes on that garment's footage."""
    names = {c["path"]: _toks(Path(c["path"]).stem) for c in clips}
    all_garment = set().union(*names.values()) - {"model", "hero", "product", "detail", "flatlay", "bts", "thrift",
                                                    "funny", "hook", "flaw", "look"}
    mine = names.get(clip["path"], set())
    generic = None
    for i, l in enumerate(lines):
        lt = _toks(l) & all_garment
        if lt and lt & mine:
            return i
        if not lt and generic is None:
            generic = i
    return generic


def match_product(clips: list[dict], product: str | None) -> dict | None:
    """Find the footage file that shows the brief's product, by filename words (e.g. 'ringer-tee')."""
    import re
    if not product:
        return None
    toks = {t for t in re.findall(r"[a-z]+", product.lower()) if len(t) > 2} - {"the", "and", "with", "vintage"}
    best, best_s = None, 0
    for c in clips:
        if "flaw" in c["_roles"]:
            continue
        name = Path(c["path"]).stem.lower()
        sc = sum(1 for t in toks if t in name) + (0.5 if "hero" in c.get("tags", []) else 0)
        if sc > best_s:
            best, best_s = c, sc
    if best is not None and best_s >= 1:
        best["_roles"].add("hero")
        return best
    return None


def decide_fit(clip: dict, role_hint: str, preset: dict) -> str:
    pf = preset.get("product", {})
    default_contain = pf.get("contain_style", "contain_blur")
    w, h = clip.get("width", 1080), clip.get("height", 1920)
    box = clip.get("subject_box", [0.1, 0.1, 0.9, 0.9])
    vis_w = min(1.0, (1080 / 1920) / (w / h))  # fraction of width kept by a 9:16 cover crop
    vis_h = min(1.0, (w / h) / (1080 / 1920))
    bw, bh = box[2] - box[0], box[3] - box[1]
    product_role = role_hint in ("hero", "product", "flaw", "detail") or "product" in clip.get("_roles", ())
    if pf.get("fit") and product_role:
        return pf["fit"]
    if role_hint in ("detail",) or {"logo", "tag", "detail"} & set(clip.get("tags", [])):
        if vis_w < 0.85 or vis_h < 0.85:
            return default_contain  # a logo/print cut in half misrepresents the product
    if product_role and (bw > vis_w * 0.94 or bh > vis_h * 0.94):
        return default_contain  # never crop the garment off on product shots
    if bw > vis_w * 1.25 and clip["kind"] == "image" and role_hint == "model":
        return "contain_blur"
    return "fill"


def focus_of(clip: dict) -> list[float]:
    b = clip.get("subject_box", [0, 0, 1, 1])
    fx = (b[0] + b[2]) / 2
    if clip["kind"] == "video" and clip.get("focus_x") is not None:
        fx = 0.6 * fx + 0.4 * clip["focus_x"]
    return [round(fx, 3), round((b[1] + b[3]) / 2, 3)]


def text_pos_for(clip: dict, fit: str) -> str:
    if fit != "fill":
        return "top"
    b = clip.get("subject_box", [0, 0, 1, 1])
    cy = (b[1] + b[3]) / 2
    return "lower" if cy < 0.5 else "top"


# ------------------------------------------------------------------ main planner
def build_timeline(clips: list[dict], preset: dict, brief: dict, work: Path) -> dict:
    rng = np.random.default_rng(abs(hash(brief.get("idea", "rc"))) % (2 ** 32))
    from . import hf
    preset["_hf_ok"] = bool(brief.get("use_hyperframes", True)) and hf.available()
    music_path, music_meta = choose_music(preset, brief)
    grid = music_grid(music_path, work / "cache")
    beats_all = np.array(grid.get("beats") or [])
    bpm = grid.get("bpm") or 100
    if beats_all.size < 16:  # silent / beatless music: synthetic grid
        beats_all = np.arange(0, 120, 60 / bpm)
    pacing = preset.get("pacing", {})
    target = float(brief.get("duration") or preset.get("duration", 20))
    target = float(np.clip(target, 6, 90))
    offset = A.best_music_offset(grid, target, preset.get("music", {}).get("offset", "energetic"))
    rel = beats_all[beats_all >= offset - 1e-3] - offset
    if rel.size < 8:
        rel = np.arange(0, target + 10, 60 / bpm)
    # sections: scale bars to the target duration
    secs = copy.deepcopy(preset.get("sections") or [{"name": "main", "bars": 4, "beats_per_shot": [2], "pick": ["any"]}])
    beat_len = float(np.median(np.diff(rel[:32]))) if rel.size > 2 else 60 / bpm
    beats_per_bar = 4
    want_bars = max(len(secs), round(target / (beats_per_bar * beat_len)))
    have = sum(s.get("bars", 1) for s in secs)
    stretch = [s for s in secs if s.get("stretch")] or [secs[len(secs) // 2]]
    i = 0
    while have < want_bars:
        stretch[i % len(stretch)]["bars"] = stretch[i % len(stretch)].get("bars", 1) + 1
        have += 1
        i += 1
    while have > want_bars:
        cands = [s for s in stretch if s.get("bars", 1) > 1] or [s for s in secs if s.get("bars", 1) > 1]
        if not cands:
            break
        cands[-1]["bars"] -= 1
        have -= 1
    # max beats available in the track
    total_beats = sum(s.get("bars", 1) * beats_per_bar for s in secs)
    if total_beats + 1 > rel.size:
        # loop the beat grid if the track is too short
        extra = np.arange(1, total_beats + 2 - rel.size + 1) * beat_len + rel[-1]
        rel = np.concatenate([rel, extra])
        log("music shorter than edit: it will fade early — consider a longer track")

    picker = Picker(clips)
    main_product = match_product(picker.clips, brief.get("product"))
    flaws = [c for c in picker.clips if "flaw" in c["_roles"]]
    flaw_pending = list(flaws)
    texts = brief.get("texts", {}) or {}
    lines = list(texts.get("lines") or [])
    typ = preset.get("typography", {})
    cam = preset.get("camera", {})
    look = copy.deepcopy(preset.get("look", {}))
    pf = preset.get("product", {})
    sfxp = preset.get("sfx", {})
    trans = preset.get("transitions", {})
    humor = preset.get("humor", {})
    min_shot = float(pacing.get("min_shot", 0.4))
    shots, overlays, sfx = [], [], []
    beat_i = 0
    t_cursor = 0.0
    still_moves = cam.get("still_moves", ["push_in", "drift"])
    vid_count = 0
    lookbook_models = sorted({model_name(c) for c in picker.clips if model_name(c)}) if preset.get("group_by_model") else []
    model_cycle = 0
    section_starts = []

    def frame_t(x):
        return round(x * FPS) / FPS

    for si, sec in enumerate(secs):
        n_beats = sec.get("bars", 1) * beats_per_bar
        pattern = sec.get("beats_per_shot", [2])
        sec_start_b = beat_i
        sec_end_b = beat_i + n_beats
        section_starts.append(frame_t(rel[sec_start_b]))
        k = 0
        first_in_section = True
        sec_model = None
        if lookbook_models and sec.get("per_model"):
            sec_model = lookbook_models[model_cycle % len(lookbook_models)]
            model_cycle += 1
        while beat_i < sec_end_b:
            b = int(pattern[k % len(pattern)])
            if pacing.get("accelerate") and si >= len(secs) - 2 and b > 1 and rng.random() < 0.35:
                b = max(1, b // 2)
            b = min(b, sec_end_b - beat_i)
            # merge beats until the shot is long enough
            while frame_t(rel[beat_i + b]) - frame_t(rel[beat_i]) < min_shot and beat_i + b < sec_end_b:
                b += 1
            if si == 0 and first_in_section:  # hook: first cut must land early
                lim = pacing.get("hook_first_cut_max", 1.6)
                while b > 1 and rel[beat_i + b] - rel[beat_i] > lim:
                    b -= 1
            t0, t1 = frame_t(rel[beat_i]), frame_t(rel[beat_i + b])
            dur = round(t1 - t0, 4)
            roles = list(sec.get("pick", ["any"])) + ["any"]
            # honesty: flaw shots are mandatory and get a calm, true-colour hold
            last_before_cta = si == len(secs) - 2 or (si == len(secs) - 1 and len(secs) == 1)
            use_flaw = bool(flaw_pending) and (sec.get("allow_flaw", False) or last_before_cta)
            if use_flaw:
                clip = flaw_pending.pop(0)
                clip["_used"] += 1
                note_txt = brief.get("flaw_note") or pf.get("flaw_note", "honest wear, shown up close")
                hold = max(float(pf.get("flaw_hold", 1.8)), reading_time(note_txt, "type", 0.03) + 0.2)
                while dur < hold and beat_i + b < sec_end_b:
                    b += 1
                    t1 = frame_t(rel[beat_i + b])
                    dur = round(t1 - t0, 4)
                role = "flaw"
            elif main_product is not None and sec.get("product_true") and first_in_section \
                    and main_product is not picker.prev \
                    and (sec.get("text") == "line" or (sec.get("text") == "hook" and main_product["_used"] < 1)):
                clip = main_product
                clip["_used"] += 1
                picker.prev = clip
                role = "hero"
            elif sec.get("pick_mode") == "best":
                clip = picker.best(roles)
                role = next((r for r in roles if r in clip["_roles"]), "any")
            elif sec_model:
                pool = [c for c in picker.clips if model_name(c) == sec_model]
                pool.sort(key=lambda c: c["_used"])
                clip = pool[0] if pool else picker.pick(roles)
                clip["_used"] += 1 if pool else 0
                role = "model"
            else:
                clip = picker.pick(roles)
                role = next((r for r in roles if r in clip["_roles"]), "any")
            fit = decide_fit(clip, role, preset)
            shot = {"id": f"s{len(shots):02d}", "section": sec.get("name"), "role": role,
                    "src": clip["path"], "kind": clip["kind"], "start": t0, "dur": dur, "fit": fit,
                    "focus": focus_of(clip), "tags": clip.get("tags", []),
                    "grade": look.get("grade", "true"), "grade_strength": look.get("grade_strength", 1.0)}
            product_true = role in ("hero", "flaw", "detail") or sec.get("product_true") or pf.get("always_true")
            if product_true:
                shot["product_true"] = True
                shot["grade"] = "true" if pf.get("true_color_strict", True) else shot["grade"]
            if fit == "contain_paper":
                shot["paper"] = pf.get("paper", "#E9E1CF")
            if clip["kind"] == "video":
                vid_count += 1
                speed = float(sec.get("speed", 1.0))
                shot["speed"] = speed
                st = AN.best_window(clip, dur * speed + 0.1, sec.get("prefer", "balanced"), clip["_windows"])
                clip["_windows"].append((st, st + dur * speed))
                shot["in"] = round(st, 3)
                if cam.get("punch_in_every") and vid_count % int(cam["punch_in_every"]) == 0 and fit == "fill" \
                        and not product_true:
                    shot["punch"] = cam.get("punch", 1.12)
                if sec.get("keep_audio") or (pf.get("keep_bts_audio") and role in ("bts", "thrift")):
                    shot["keep_audio"] = bool(clip.get("has_audio"))
            else:
                mv = sec.get("move") or still_moves[(len(shots) + int(rng.integers(0, 3))) % len(still_moves)]
                box = clip.get("subject_box", [0, 0, 1, 1])
                tall = (box[3] - box[1]) * clip.get("height", 1) > 1.4 * (box[2] - box[0]) * clip.get("width", 1)
                if mv == "auto":
                    mv = "pan_up" if tall and fit == "fill" else "push_in"
                amt = cam.get("amount", 0.07)
                use_n = clip["_used"]
                if use_n >= 2 and fit == "fill" and role == "model" and not product_true:
                    # same photo again -> different 'camera angle': medium (torso) or detail (lower) crop
                    b0 = clip.get("subject_box", [0, 0, 1, 1])
                    hgt = b0[3] - b0[1]
                    if use_n % 2 == 0:
                        shot["punch"], shot["focus"] = 1.45, [shot["focus"][0], round(b0[1] + hgt * 0.3, 3)]
                    else:
                        shot["punch"], shot["focus"] = 1.7, [shot["focus"][0], round(b0[1] + hgt * 0.68, 3)]
                    mv = "drift" if mv in ("pan_up", "pan_down") else mv
                if role == "flaw":
                    mv, amt = "push_in", min(amt, 0.05)
                shot["motion"] = {"type": mv, "amount": amt, "handheld": cam.get("handheld", 0.4)}
            # ---------- text
            def add_text(text, kind, extra=None):
                spec_t = dict(typ.get(kind, {}) or {})
                delay = float(spec_t.pop("delay", 0.0))
                lay = {"type": "text", "text": text, "start": t0 + delay,
                       "dur": max(0.6, dur - delay), "z": 10,
                       "style": spec_t.pop("style", "sticker"), "anim": spec_t.pop("anim", "pop"),
                       "pos": spec_t.pop("pos", None) or text_pos_for(clip, fit)}
                if lay["pos"] == "center" and product_true:
                    lay["pos"] = text_pos_for(clip, fit)  # never cover the garment on a product shot
                engine = spec_t.pop("engine", None)
                lay.update(spec_t)
                lay.update(extra or {})
                if engine == "hyperframes" and preset.get("_hf_ok"):
                    lay["type"] = "hf_title"
                overlays.append(lay)
                hit = sfxp.get("text_hit")
                if hit and sfxp.get("density", "medium") != "low":
                    sfx.append({"name": hit, "t": lay["start"], "gain_db": sfxp.get("text_gain_db", -12)})
                return lay
            if first_in_section and sec.get("text") == "hook" and texts.get("hook"):
                lay = add_text(texts["hook"], "hook")
                lay["dur"] = max(lay["dur"], min(2.6, rel[min(sec_end_b, beat_i + 6)] - t0))
            elif first_in_section and sec.get("text") == "cta" and texts.get("cta"):
                lay = add_text(texts["cta"], "cta")
                lay["dur"] = rel[sec_end_b] - t0
            elif first_in_section and sec.get("text") == "line" and product_true and brief.get("product") \
                    and not brief.get("_product_shown") and (main_product is None or clip is main_product):
                brief["_product_shown"] = True
                label = brief["product"] + (f" — {brief['price']}" if brief.get("price") else "")
                add_text(label, "line")
            elif sec.get("text") in ("line", "lines") and lines and role != "flaw" \
                    and (first_in_section or sec.get("text") == "lines"):
                li = pick_line(lines, clip, picker.clips)
                if li is not None:
                    add_text(lines.pop(li), "line")
            elif first_in_section and sec.get("label") and role != "flaw":
                lab = sec["label"]
                if sec_model:
                    lab = lab.replace("{model}", sec_model.upper())
                lab = lab.replace("{n}", f"{model_cycle:02d}")
                add_text(lab, "label")
            if role == "flaw":
                note = brief.get("flaw_note") or pf.get("flaw_note", "honest wear, shown up close")
                overlays.append({"type": "text", "text": note, "style": pf.get("flaw_label_style", "label_tape"),
                                 "anim": "type", "cps": 0.03, "pos": "top", "start": t0 + 0.1, "dur": dur - 0.1, "z": 11,
                                 "bind_shot": True,
                                 "size": 52, "max_w": 860})
            if role == "detail" and humor.get("doodles") and rng.random() < 0.6:
                overlays.append({"type": "circle", "start": t0 + 0.2, "dur": dur - 0.2, "z": 9,
                                 "xy": [shot["focus"][0], 0.5], "anim": "pop"})
            shots.append(shot)
            beat_i += b
            k += 1
            first_in_section = False
        # section transitions
        if si > 0:
            st_t = section_starts[-1]
            tr = sec.get("transition") or trans.get("section")
            if tr == "flash":
                overlays.append({"type": "flash", "start": st_t, "dur": 0.2, "z": 50, "strength": 0.85})
                if sfxp.get("section"):
                    sfx.append({"name": sfxp["section"], "t": max(0, st_t - 0.03), "gain_db": sfxp.get("gain_db", -10)})
            elif tr == "dip":
                overlays.append({"type": "dip", "start": max(0, st_t - 0.12), "dur": 0.24, "z": 50})
            elif tr == "glitch":
                look.setdefault("glitch_at", []).append([max(0, st_t - 0.06), st_t + 0.1])
                look["vhs"] = look.get("vhs", True)
                sfx.append({"name": "static-burst", "t": max(0, st_t - 0.06), "gain_db": -14})
            if look.get("leaks") and si % 2 == 1 and not sec.get("product_true") \
                    and not any(x.get("product_true") for x in shots if x["start"] >= st_t - 1e-3):
                overlays.append({"type": "leak", "start": st_t, "dur": 1.0, "z": 5, "seed": si,
                                 "strength": look.get("leak_strength", 0.3)})
        if sec.get("sfx_start"):
            sfx.append({"name": sec["sfx_start"], "t": section_starts[-1], "gain_db": sec.get("sfx_gain_db", sfxp.get("gain_db", -9))})
        if sec.get("riser_before") and si > 0:
            sfx.append({"name": "riser-medium-4s", "t": max(0, section_starts[-1] - 4.0), "gain_db": -12, "cc0": True})
        if sec.get("countdown"):  # 3-2-1 on the last 3 beats of this section
            for j, num in enumerate(("3", "2", "1")):
                bt = frame_t(rel[sec_end_b - 3 + j])
                nt = frame_t(rel[sec_end_b - 2 + j])
                overlays.append({"type": "text", "text": num, "style": "countdown", "anim": "slam", "pos": "center",
                                 "start": bt, "dur": nt - bt, "z": 20})
                sfx.append({"name": "type-hit", "t": bt, "gain_db": -8})

    total = round(sum(s["dur"] for s in shots), 4)
    clip_by_path = {c["path"]: c for c in picker.clips}
    # ---------- humor: freeze-frame + record scratch on the funny/hook shot
    if humor.get("freeze_frame"):
        cand = [s for s in shots if "funny" in s["tags"]] or [s for s in shots if s["section"] == "hook"]
        if cand:
            s = cand[0]
            fz = round(min(s["dur"] * 0.45, 0.9), 3)
            s["freeze_at"] = fz
            t_fz = s["start"] + fz
            sfx.append({"name": "record-scratch", "t": max(0, t_fz - 0.05), "gain_db": -4})
            overlays.append({"type": "text", "text": texts.get("freeze") or "*record scratch*", "style": "meme",
                             "anim": "slam", "pos": "top", "start": t_fz, "dur": s["start"] + s["dur"] - t_fz, "z": 30,
                             "size": 84})
            humor["_music_mute"] = [[t_fz, s["start"] + s["dur"]]]
    if humor.get("snap_zoom_details"):
        for s in shots:
            if s["role"] == "detail" and s["kind"] == "image" and not s.get("product_true_strict"):
                s["motion"] = {"type": "snap_zoom", "amount": 0.06, "handheld": 0.3}
                sfx.append({"name": "meme-boing", "t": s["start"] + 0.02, "gain_db": -12})
                break
    # ---------- always-on layers
    if look.get("scanlines"):
        overlays.append({"type": "scanlines", "start": 0, "dur": total, "z": 1, "alpha": int(look["scanlines"])})
    if look.get("letterbox"):
        overlays.append({"type": "letterbox", "start": 0, "dur": total, "z": 60, "bar": 140})
    if look.get("osd"):
        osd = look["osd"]
        overlays.append({"type": "rec", "start": 0, "dur": min(total, osd.get("dur", 3.0)), "z": 40,
                         "label": osd.get("label", "PLAY"), "stamp": brief.get("osd_stamp") or osd.get("stamp")})
    from .overlay import logo_img
    if typ.get("cta_logo", True) and logo_img() is not None:
        last = shots[-1]
        overlays.append({"type": "logo", "start": last["start"], "dur": last["dur"], "xy": [0.5, 0.2],
                         "anim": "pop", "z": 25, "width": 320})
    # ---------- sfx resolve
    sfx_res = []
    for s in sfx:
        f = ASSETS / "audio" / "rc" / "sfx" / f"{s['name']}.wav"
        if not f.exists():
            f = ASSETS / "audio" / "cc0" / "sfx" / f"{s['name']}.wav"
        if f.exists() and s["t"] < total:
            sfx_res.append({"name": s["name"], "file": str(f.relative_to(ASSETS)), "t": round(s["t"], 3),
                            "gain_db": s.get("gain_db", -9)})
    # thin out on low density
    if sfxp.get("density") == "low":
        sfx_res = [s for s in sfx_res if s["name"] not in ("type-hit",)]
    mus = {"file": music_path, "offset": round(offset, 3), "bpm": bpm, "gain_db": preset.get("music", {}).get("gain_db", -3),
           "fade_out": min(1.5, total * 0.08), "mute": humor.get("_music_mute", [])}
    if look.get("ref_grade"):
        rg = look["ref_grade"]
        look["ref_eq"] = f"eq=saturation={rg.get('saturation', 1)}:contrast={rg.get('contrast', 1)}"
    place_texts(overlays, shots, clip_by_path, total)
    tl = {
        "version": 1, "format": {"width": 1080, "height": 1920, "fps": FPS},
        "preset": preset.get("id"), "preset_name": preset.get("name"), "reference": preset.get("_reference"),
        "brief": {k: v for k, v in brief.items() if not k.startswith("_")},
        "music_meta": {"bpm": bpm, "beats_used": [round(float(x), 3) for x in rel[: beat_i + 1]]},
        "shots": shots, "overlays": overlays, "look": look,
        "audio": {"music": mus, "sfx": sfx_res}, "loudness": preset.get("loudness", {"lufs": -14.0, "tp": -1.5}),
        "duration": total,
        "memes": [dict(m) for m in (brief.get("memes") or [])],  # expanded at render (rcedit/memes.py)
    }
    return tl


def ref_grade_into_shots(tl: dict) -> None:
    """Fold the reference-measured saturation/contrast into each non-product shot's grade."""
    rq = tl.get("look", {}).get("ref_eq")
    if not rq:
        return
    for s in tl["shots"]:
        if not s.get("product_true"):
            s["grade_extra"] = rq


# ------------------------------------------------------------------ text layout
PRODUCTISH = {"hero", "product", "detail", "flaw", "flatlay", "hanger", "logo", "tag"}
POS_ORDER = ["top", "lower", "upper", "bottom", "center"]


def subject_out_box(shot: dict, clip: dict) -> list[float]:
    """Subject box in output-frame coordinates (normalised 0..1)."""
    from .render import cover_scale, fit_scale
    W_, H_ = 1080, 1920
    w, h = clip.get("width", W_), clip.get("height", H_)
    b = clip.get("subject_box", [0.1, 0.1, 0.9, 0.9])
    if shot.get("fit", "fill") == "fill":
        s = cover_scale(w, h) * shot.get("punch", 1.0)
        sw, sh = w * s, h * s
        fx, fy = shot.get("focus", [0.5, 0.5])
        xo = min(max(fx * sw - W_ / 2, 0), sw - W_)
        yo = min(max(fy * sh - H_ / 2, 0), sh - H_)
        box = [(b[0] * sw - xo) / W_, (b[1] * sh - yo) / H_, (b[2] * sw - xo) / W_, (b[3] * sh - yo) / H_]
    else:
        s = fit_scale(w, h, 0.92) * shot.get("punch", 1.0)
        fw, fh = w * s, h * s
        x0, y0 = (W_ - fw) / 2, (H_ - fh) / 2 - 35
        box = [(x0 + b[0] * fw) / W_, (y0 + b[1] * fh) / H_, (x0 + b[2] * fw) / W_, (y0 + b[3] * fh) / H_]
    return [min(max(v, 0.0), 1.0) for v in box]


def _band(pos: str, est_h: float = 260) -> tuple[float, float]:
    from .overlay import POS_Y
    y = POS_Y.get(pos, 880)
    return (y - est_h / 2) / 1920, (y + est_h / 2) / 1920


def reading_time(text: str, anim: str = "pop", cps: float = 0.045) -> float:
    words = len(str(text).split())
    t = 0.45 + words / 4.0
    if anim == "type":
        t += len(str(text)) * cps
    return t


def place_texts(overlays: list, shots: list, clips: dict, total: float) -> None:
    """Readable durations, no text over the garment on product shots, no two texts in one spot."""
    texts = sorted([o for o in overlays if o["type"] in ("text", "hf_title") and o.get("style") != "countdown"],
                   key=lambda o: (o["start"], -o.get("z", 0)))
    occupied: list[tuple[float, float, str]] = []
    for o in texts:
        need = reading_time(o["text"], o.get("anim", "pop"), o.get("cps", 0.045))
        if o["dur"] < need and not o.get("bind_shot"):
            o["dur"] = round(min(need, total - o["start"]), 3)
        a, b = o["start"], o["start"] + o["dur"]
        spanned = [s for s in shots if s["start"] < b - 1e-3 and s["start"] + s["dur"] > a + 1e-3]
        try:
            from .overlay import render_text
            est_h = render_text(str(o["text"]), o.get("style", "poster"), o.get("size"), o.get("max_w", 900)).height + 40
        except Exception:
            est_h = 120 + 110 * min(3, max(1, len(str(o["text"])) // 18 + 1))
        def cost(pos):
            lo, hi = _band(pos, est_h)
            c = 0.0
            for s in spanned:
                clip = clips.get(s["src"])
                if not clip:
                    continue
                productish = s.get("product_true") or (set(s.get("tags", [])) & PRODUCTISH) or s.get("role") in PRODUCTISH
                bx = subject_out_box(s, clip)
                ov = max(0.0, min(hi, bx[3]) - max(lo, bx[1])) / (hi - lo)
                c += ov * (3.0 if productish else 0.6)
            for (oa, ob, op) in occupied:
                if op == pos and oa < b and ob > a:
                    c += 10.0
            from .overlay import SAFE
            if hi * 1920 > SAFE["bottom"] + 50 or lo * 1920 < SAFE["top"] - 130:
                c += 6.0  # would leave the 9:16 safe zone (platform UI covers it)
            return c
        want = o.get("pos", "center")
        if "xy" in o:
            continue
        order = [want] + [p for p in POS_ORDER if p != want]
        costs = {p: cost(p) + (0 if p == want else 0.35) for p in order}
        best = min(order, key=lambda p: costs[p])
        o["pos"] = best
        occupied.append((a, b, best))

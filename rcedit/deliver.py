"""Deliverables: thumbnail (+ options), social caption, editable project exports (FCPXML, EDL)."""
from __future__ import annotations

import html
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import analyze as AN
from .overlay import render_text
from .util import FPS, H, W, font, probe, read_frames


# ------------------------------------------------------------------ thumbnail
def pick_thumbnail(video: Path, tl: dict, out_dir: Path, title: str | None) -> dict:
    shots = tl["shots"]
    starts = np.cumsum([0] + [s["dur"] for s in shots])[:-1]
    flash_t = [(o["start"], o["start"] + o["dur"]) for o in tl.get("overlays", []) if o["type"] in ("flash", "dip")]
    cands = []
    for s, st in zip(shots, starts):
        t = st + s["dur"] * 0.55
        if any(a - 0.05 <= t <= b + 0.05 for a, b in flash_t):
            t = st + s["dur"] * 0.8
        clean = Path(video).parent / ".work" / "base.mp4"  # graded picture without text/texture
        fr = read_frames(str(clean if clean.exists() else video), 1, 270, 480, t, 0.2)
        if not len(fr):
            continue
        im = fr[0]
        g = AN.to_gray(im)
        sharp = AN.sharpness(g)
        lab = AN.srgb_to_lab(im)
        chroma = float(np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2).mean())
        expo = 1 - abs(float(g.mean()) - 125) / 125
        role_bonus = {"hero": 1.0, "model": 0.8, "product": 0.7, "hook": 0.5}.get(s.get("role"), 0)
        score = 0.4 * np.log1p(sharp) + 0.04 * chroma + 1.2 * expo + role_bonus
        if s.get("punch", 1.0) > 1.2:
            score -= 1.5  # tight variation crops cut heads/hems: bad covers
        prod = (tl.get("brief") or {}).get("product")
        if prod:
            import re
            toks = {t for t in re.findall(r"[a-z]+", prod.lower()) if len(t) > 2}
            if any(t in Path(s["src"]).stem.lower() for t in toks):
                score += 2.0  # the cover shows the product the post is about
        if s.get("role") == "flaw":
            continue  # never sell with the flaw shot as cover (it is shown honestly in the edit)
        cands.append({"t": round(float(t), 3), "shot": s["id"], "score": round(float(score), 3), "src": s["src"],
                      "kind": s["kind"]})
    cands.sort(key=lambda c: -c["score"])
    top = cands[:3]
    out_dir.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for i, c in enumerate(top):
        clean = Path(video).parent / ".work" / "base.mp4"
        base = _frame_full(clean if clean.exists() else video, c["t"])
        im = compose_thumb(base, title, variant=i)
        p = out_dir / ("thumbnail.jpg" if i == 0 else f"thumbnail_option_{i + 1}.jpg")
        im.save(p, quality=92)
        thumbs.append(p.name)
        c["file"] = p.name
    return {"chosen": top[0] if top else None, "options": top, "files": thumbs}


def _frame_full(video: Path, t: float) -> Image.Image:
    fr = read_frames(str(video), 1, W, H, t, 0.2)
    return Image.fromarray(fr[0]) if len(fr) else Image.new("RGB", (W, H), (20, 18, 16))


def compose_thumb(base: Image.Image, title: str | None, variant: int = 0) -> Image.Image:
    """Title goes in the open area above or below the subject (never across a face or the garment)."""
    im = base.convert("RGBA")
    if title:
        style = ["poster", "sticker", "shrikhand"][variant % 3]
        small = np.array(base.convert("RGB").resize((108, 192)))
        box, _ = AN.subject_box(small)
        if box == [0.1, 0.1, 0.9, 0.9]:  # busy scene, subject unknown: protect faces (top), title goes low
            box = [0.1, 0.0, 0.9, 0.62]
        top_free, bot_free = box[1] * H, (1 - box[3]) * H
        t = render_text(title, style, max_w=940)
        for _ in range(6):
            if t.height <= max(top_free - 260, bot_free - 420, 0) or t.height < 260:
                break
            t = render_text(title, style, size=int((t.height * 0.8) / max(1, t.height) * 150 * 0.8), max_w=940)
        grad = np.zeros((H, W, 4), np.uint8)
        fits_top = top_free - 260 >= t.height
        fits_bot = bot_free - 420 >= t.height
        if fits_top or (not fits_bot and top_free > 0.35 * H):  # title above the subject (below top UI)
            y = int(max(250, min(top_free - t.height - 20, 300)))
            a = np.clip(np.linspace(170, 0, y + t.height + 200), 0, 255).astype(np.uint8)
            grad[: a.size, :, 3] = a[:, None]
        else:  # below the subject, above the caption/CTA UI
            y = int(min(1450 - t.height, H - bot_free + 30)) if fits_bot else 1450 - t.height
            a = np.clip(np.linspace(0, 170, H - y + 200), 0, 255).astype(np.uint8)
            grad[H - a.size:, :, 3] = a[:, None]
        im.alpha_composite(Image.fromarray(grad, "RGBA"))
        im.alpha_composite(t, ((W - t.width) // 2, y))
    return im.convert("RGB")


# ------------------------------------------------------------------ caption
HASHTAGS = {
    "base": ["#republicclothes", "#vintagestreetwear", "#90sfashion", "#thriftedfashion"],
    "90s-commercial": ["#90sstyle", "#retrostreetwear", "#vintageclothing"],
    "funny-viral": ["#fashionhumor", "#thriftaddict", "#vintagefinds"],
    "premium-showcase": ["#vintagequality", "#archivefashion", "#detailsmatter"],
    "drop-announcement": ["#newdrop", "#limitededition", "#vintagedrop"],
    "bts-thrift-story": ["#thriftwithme", "#thrifthaul", "#behindthescenes", "#smallbusiness"],
    "ai-lookbook": ["#lookbook", "#streetwearstyle", "#outfitinspo"],
}


def _sentence(x: str) -> str:
    x = x.strip()
    return x if x.endswith((".", "!", "?", "…")) else x + "."


def write_caption(tl: dict, brand: dict) -> str:
    b = tl.get("brief", {})
    preset = tl.get("preset") or "base"
    if b.get("caption"):
        body = b["caption"].strip()
    else:
        texts = b.get("texts", {}) or {}
        hook = texts.get("hook") or b.get("idea", "").split(".")[0]
        idea = b.get("idea", "").strip()
        product = b.get("product")
        price = b.get("price")
        lines = [_sentence(hook)] if hook else []
        if idea and idea.lower() != hook.lower():
            lines.append(idea if idea.endswith((".", "!", "?")) else idea + ".")
        if product:
            lines.append(f"{product}{' — ' + str(price) if price else ''}.")
        if b.get("drop_date"):
            lines.append(f"Drops {b['drop_date']}. Set a reminder.")
        if b.get("flaw_note"):
            lines.append(f"Condition, honestly: {b['flaw_note']}.")
        cta = texts.get("cta") or brand.get("default_cta", "Shop the rack — link in bio")
        lines.append(_sentence(cta))
        body = "\n\n".join(lines)
    tags = list(dict.fromkeys(HASHTAGS["base"] + HASHTAGS.get(preset, []) + list(b.get("hashtags", []))))[:9]
    handle = brand.get("handle")
    out = body + "\n\n" + " ".join(tags)
    if handle:
        out += f"\n\n{handle}"
    return out.strip() + "\n"


# ------------------------------------------------------------------ editable project exports
def _rt(sec: float) -> str:
    fr = Fraction(round(sec * FPS), FPS)
    return f"{fr.numerator}/{fr.denominator}s" if fr.denominator != 1 else f"{fr.numerator}s"


def export_fcpxml(tl: dict, out: Path) -> Path:
    """FCPXML 1.9 — imports in DaVinci Resolve (free) and Final Cut Pro. Cuts, in-points, music, markers for text."""
    assets, idmap = [], {}
    def asset_for(path: str, kind: str) -> str:
        if path in idmap:
            return idmap[path]
        aid = f"r{len(idmap) + 2}"
        idmap[path] = aid
        uri = Path(path).resolve().as_uri()
        if kind == "image":
            assets.append(f'<asset id="{aid}" name="{html.escape(Path(path).name)}" start="0s" duration="0s" '
                          f'hasVideo="1" format="r1"><media-rep kind="original-media" src="{uri}"/></asset>')
        else:
            info = probe(path)
            hv = "1" if info.get("has_video") else "0"
            ha = "1" if info.get("has_audio") else "0"
            assets.append(f'<asset id="{aid}" name="{html.escape(Path(path).name)}" start="0s" '
                          f'duration="{_rt(info["duration"])}" hasVideo="{hv}" hasAudio="{ha}" '
                          f'{"format=" + chr(34) + "r1" + chr(34) if hv == "1" else ""} audioSources="1" '
                          f'audioChannels="2" audioRate="48000"><media-rep kind="original-media" src="{uri}"/></asset>')
        return aid
    spine = []
    t = 0.0
    music = tl.get("audio", {}).get("music") or {}
    mus_id = asset_for(music["file"], "audio") if music.get("file") else None
    for i, s in enumerate(tl["shots"]):
        if s["kind"] not in ("video", "image") or not s.get("src"):  # colour card -> gap (titles live in markers)
            gm = "".join(f'<marker start="{_rt(max(0, o["start"] - t))}" duration="{_rt(1 / FPS)}" '
                         f'value="{html.escape("TEXT: " + str(o.get("text", o["type"])))}"/>'
                         for o in tl.get("overlays", []) if o["type"] == "text" and t <= o["start"] < t + s["dur"])
            spine.append(f'<gap offset="{_rt(t)}" name="{html.escape(s["id"])} {s.get("color", "colour card")}" '
                         f'start="0s" duration="{_rt(s["dur"])}">{gm}</gap>')
            t += s["dur"]
            continue
        aid = asset_for(s["src"], s["kind"])
        name = html.escape(f"{s['id']} {s.get('section', '')}/{s.get('role', '')}")
        markers = "".join(
            f'<marker start="{_rt((s.get("in", 0) if s["kind"] == "video" else 0) + max(0, o["start"] - t))}" '
            f'duration="{_rt(1 / FPS)}" value="{html.escape("TEXT: " + str(o.get("text", o["type"])))}"/>'
            for o in tl.get("overlays", []) if o["type"] == "text" and t <= o["start"] < t + s["dur"])
        conn = ""
        if i == 0 and mus_id:
            conn = (f'<asset-clip ref="{mus_id}" lane="-1" offset="{_rt(s.get("in", 0) if s["kind"] == "video" else 0)}" '
                    f'name="music" start="{_rt(music.get("offset", 0))}" duration="{_rt(tl["duration"])}" '
                    f'audioRole="music"/>')
        if s["kind"] == "image":
            spine.append(f'<video ref="{aid}" offset="{_rt(t)}" name="{name}" start="0s" duration="{_rt(s["dur"])}">'
                         f'{markers}{conn}</video>')
        else:
            spine.append(f'<asset-clip ref="{aid}" offset="{_rt(t)}" name="{name}" start="{_rt(s.get("in", 0))}" '
                         f'duration="{_rt(s["dur"] * s.get("speed", 1))}" tcFormat="NDF">{markers}{conn}</asset-clip>')
        t += s["dur"]
    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.9">
  <resources>
    <format id="r1" name="FFVideoFormat1080x1920p30" frameDuration="1/30s" width="1080" height="1920"/>
    {"".join(assets)}
  </resources>
  <library>
    <event name="Republic Clothes">
      <project name="{html.escape(str(tl.get('brief', {}).get('title') or tl.get('preset_name') or 'edit'))}">
        <sequence format="r1" duration="{_rt(tl['duration'])}" tcStart="0s" tcFormat="NDF" audioLayout="stereo" audioRate="48k">
          <spine>
            {"".join(spine)}
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
'''
    out.write_text(xml, encoding="utf-8")
    return out


def export_edl(tl: dict, out: Path) -> Path:
    def tc(sec):
        f = round(sec * FPS)
        return f"{f // (3600 * FPS):02d}:{f // (60 * FPS) % 60:02d}:{f // FPS % 60:02d}:{f % FPS:02d}"
    L = [f"TITLE: {tl.get('preset_name', 'Republic Clothes edit')}", "FCM: NON-DROP FRAME", ""]
    t = 0.0
    for i, s in enumerate(tl["shots"], 1):
        src_in = s.get("in", 0) if s["kind"] == "video" else 0
        src_out = src_in + s["dur"] * s.get("speed", 1)
        reel = "AX" if s.get("src") else "BL"
        L.append(f"{i:03d}  {reel}       V     C        {tc(src_in)} {tc(src_out)} {tc(t)} {tc(t + s['dur'])}")
        L.append(f"* FROM CLIP NAME: {Path(s['src']).name if s.get('src') else 'colour card ' + s.get('color', '')}")
        if s.get("hflip"):
            L.append("* EFFECT: horizontal flip (un-mirrored front camera)")
        t += s["dur"]
    out.write_text("\n".join(L) + "\n")
    return out


def write_project(tl: dict, out_dir: Path) -> list[str]:
    clean = {k: v for k, v in tl.items() if not k.startswith("_")}
    (out_dir / "project").mkdir(parents=True, exist_ok=True)
    p = out_dir / "project" / "timeline.json"
    p.write_text(json.dumps(clean, indent=2, ensure_ascii=False))
    export_fcpxml(tl, out_dir / "project" / "edit.fcpxml")
    export_edl(tl, out_dir / "project" / "edit.edl")
    return ["project/timeline.json", "project/edit.fcpxml", "project/edit.edl"]

"""Graphics layer: retro typography, stickers, VHS OSD, flashes, light leaks, doodles.

Every layer is drawn with Pillow into a transparent 1080x1920 frame, streamed to ffmpeg as raw RGBA
and composited over the cut. Positions respect 9:16 platform safe zones (TikTok/Reels/Shorts UI).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .util import BRAND, H, W, font, hex_rgb

SAFE = {"top": 260, "bottom": 1500, "left": 70, "right": 1080 - 150}  # y < 1500 avoids caption/CTA UI

STYLES = {
    # name: font, size, fill, stroke, stroke_fill, shadow(offset,color), case, tracking
    "poster": dict(font="Anton", size=150, fill="#F3E7CF", stroke=0, shadow=(10, "#B8341B"), case="upper", tracking=2),
    "poster_dark": dict(font="Anton", size=150, fill="#141210", stroke=0, shadow=(8, "#E9B44C"), case="upper", tracking=2),
    "sticker": dict(font="ArchivoBlack", size=74, fill="#141210", box="#F2D24B", pad=(28, 16), tilt=-4, case="upper"),
    "sticker_red": dict(font="ArchivoBlack", size=74, fill="#F3E7CF", box="#B8341B", pad=(28, 16), tilt=3, case="upper"),
    "vhs_osd": dict(font="VT323", size=78, fill="#FFFFFF", stroke=0, glow="#9FD7FF", case="upper", tracking=3),
    "marker": dict(font="PermanentMarker", size=88, fill="#FFE45C", stroke=5, stroke_fill="#141210", tilt=-3),
    "meme": dict(font="Anton", size=104, fill="#FFFFFF", stroke=8, stroke_fill="#000000", case="upper", tracking=1),
    "caption": dict(font="InterTight", size=62, fill="#FFFFFF", stroke=6, stroke_fill="#000000"),
    "serif": dict(font="DMSerifDisplay", size=104, fill="#F3E7CF", stroke=0, shadow=(0, None), tracking=6),
    "serif_small": dict(font="SpaceMono", size=34, fill="#F3E7CF", case="upper", tracking=10),
    "label_tape": dict(font="SpecialElite", size=60, fill="#1D1A16", box="#EDE3CC", pad=(30, 14), tilt=-2, tape=True),
    "stamp": dict(font="RubikMonoOne", size=84, fill="#C8321E", outline_box="#C8321E", pad=(30, 30), tilt=-8, case="upper", rough=True),
    "countdown": dict(font="Bungee", size=300, fill="#F3E7CF", shadow=(14, "#B8341B")),
    "price": dict(font="CourierPrime", size=64, fill="#141210", box="#F3E7CF", pad=(24, 12), tilt=5),
    "shrikhand": dict(font="Shrikhand", size=130, fill="#F2D24B", stroke=0, shadow=(9, "#2B4C7E"), tilt=-5),
}

POS_Y = {"top": 330, "upper": 560, "center": 880, "lower": 1250, "bottom": 1420}


def brand_style_overrides(brand: dict) -> None:
    """Apply brand palette to the default styles (keeps shapes, swaps colours)."""
    pal = (brand or {}).get("palette") or {}
    if not pal:
        return
    cream, red, ink, mustard, blue = (pal.get(k) for k in ("cream", "red", "ink", "mustard", "blue"))
    for st in STYLES.values():
        for key in ("fill", "box", "stroke_fill", "outline_box"):
            v = st.get(key)
            if v == "#F3E7CF" and cream: st[key] = cream
            elif v == "#B8341B" and red: st[key] = red
            elif v == "#141210" and ink: st[key] = ink
            elif v == "#F2D24B" and mustard: st[key] = mustard
        if st.get("shadow") and st["shadow"][1] == "#B8341B" and red:
            st["shadow"] = (st["shadow"][0], red)
        if st.get("shadow") and st["shadow"][1] == "#2B4C7E" and blue:
            st["shadow"] = (st["shadow"][0], blue)


@lru_cache(maxsize=64)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font(name), size)


def _rgba(c, a=255):
    if c is None:
        return None
    r, g, b = hex_rgb(c)
    return (r, g, b, a)


def _fit_lines(text: str, f: ImageFont.FreeTypeFont, max_w: int, tracking: int) -> list[str]:
    out = []
    for para in text.split("\n"):
        words, line = para.split(), ""
        for w_ in words:
            cand = (line + " " + w_).strip()
            if _text_w(cand, f, tracking) <= max_w or not line:
                line = cand
            else:
                out.append(line)
                line = w_
        out.append(line)
    return out


def _text_w(s: str, f, tracking: int) -> int:
    if not s:
        return 0
    if not tracking:
        bb = f.getbbox(s)
        return int(max(bb[2], f.getlength(s)) - min(0, bb[0]))
    return int(f.getlength(s) + tracking * max(0, len(s) - 1))


def render_text(text: str, style: str = "poster", size: float | None = None, max_w: int = 900,
                color: str | None = None, plate: str | None = None) -> Image.Image:
    st = dict(STYLES.get(style, STYLES["poster"]))
    if plate and not st.get("box"):  # legibility plate behind plain text on busy backgrounds
        st["box"] = plate
        st.setdefault("pad", (26, 12))
    if st.get("case") == "upper":
        text = text.upper()
    sz = int(size or st["size"])
    f = _font(st["font"], sz)
    tracking = st.get("tracking", 0)
    # shrink to fit at most 4 lines
    for _ in range(12):
        lines = _fit_lines(text, f, max_w - 2 * st.get("pad", (0, 0))[0], tracking)
        if len(lines) <= 4 and all(_text_w(l, f, tracking) <= max_w for l in lines):
            break
        sz = int(sz * 0.9)
        f = _font(st["font"], sz)
    cap_top = f.getbbox("H")[1]
    base = f.getbbox("H")[3]
    desc = max(0, f.getbbox("gjpqy,")[3] - base)
    lh = int((base - cap_top) * 1.18 + desc * 0.6)
    tw = max(_text_w(l, f, tracking) for l in lines)
    th = lh * (len(lines) - 1) + (base - cap_top) + int(desc * 0.8)
    padx, pady = st.get("pad", (0, 0))
    sh = st.get("shadow") or (0, None)
    stroke = st.get("stroke", 0)
    m = 40 + abs(sh[0]) + stroke
    cw, ch = tw + 2 * padx + 2 * m, th + 2 * pady + 2 * m
    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if st.get("box"):
        box = [m, m, m + tw + 2 * padx, m + th + 2 * pady]
        d.rounded_rectangle(box, radius=10, fill=_rgba(st["box"], 200 if plate else 255))
        if st.get("tape"):  # torn tape edges
            rng = np.random.default_rng(len(text))
            for x in range(box[0], box[2], 9):
                d.polygon([(x, box[1]), (x + 4, box[1] - rng.integers(2, 7)), (x + 9, box[1])], fill=_rgba(st["box"]))
                d.polygon([(x, box[3]), (x + 4, box[3] + rng.integers(2, 7)), (x + 9, box[3])], fill=_rgba(st["box"]))
    if st.get("outline_box"):
        box = [m, m, m + tw + 2 * padx, m + th + 2 * pady]
        d.rectangle(box, outline=_rgba(st["outline_box"]), width=9)
    fill = _rgba(color or st["fill"])
    y = m + pady - cap_top
    for l in lines:
        lw = _text_w(l, f, tracking)
        x = m + padx + (tw - lw) // 2
        if sh[1]:
            _draw_tracked(d, (x + sh[0], y + sh[0]), l, f, _rgba(sh[1]), tracking)
        _draw_tracked(d, (x, y), l, f, fill, tracking, stroke, _rgba(st.get("stroke_fill")))
        y += lh
    if st.get("glow"):
        glow = im.filter(ImageFilter.GaussianBlur(6))
        tint = Image.new("RGBA", im.size, _rgba(st["glow"], 0))
        tint.putalpha(glow.getchannel("A").point(lambda a: int(a * 0.8)))
        im = Image.alpha_composite(tint, im)
    if st.get("rough"):  # ink stamp texture
        a = np.array(im)
        rng = np.random.default_rng(3)
        holes = rng.random(a.shape[:2]) < 0.12
        a[..., 3] = np.where(holes, (a[..., 3] * 0.35).astype(np.uint8), a[..., 3])
        im = Image.fromarray(a)
    if st.get("tilt"):
        im = im.rotate(st["tilt"], resample=Image.BICUBIC, expand=True)
    bb = im.getbbox()
    return im.crop(bb) if bb else im


def _draw_tracked(d, xy, s, f, fill, tracking, stroke=0, stroke_fill=None):
    if not tracking:
        d.text(xy, s, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        return
    x, y = xy
    for ch_ in s:
        d.text((x, y), ch_, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        x += f.getlength(ch_) + tracking


# ---------------------------------------------------------------- doodles & effects
def arrow_img(length=260, angle=35, color="#FFE45C") -> Image.Image:
    s = length + 80
    im = Image.new("RGBA", (s * 2, s * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(length)
    pts = []
    for i in range(14):
        u = i / 13
        pts.append((s - length / 2 + u * length, s + math.sin(u * math.pi) * -40 + rng.normal(0, 1.5)))
    c = _rgba(color)
    d.line(pts, fill=(0, 0, 0, 255), width=20, joint="curve")
    d.line(pts, fill=c, width=12, joint="curve")
    ex, ey = pts[-1]
    for a in (150, 210):
        r = math.radians(a)
        p2 = (ex + 55 * math.cos(r), ey + 55 * math.sin(r) - 10)
        d.line([(ex, ey), p2], fill=(0, 0, 0, 255), width=20)
        d.line([(ex, ey), p2], fill=c, width=12)
    im = im.rotate(-angle, resample=Image.BICUBIC)
    return im.crop(im.getbbox())


def circle_img(w=360, h=260, color="#FFE45C") -> Image.Image:
    im = Image.new("RGBA", (w + 60, h + 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pts = []
    for i in range(80):
        a = i / 72 * 2 * math.pi - 0.4
        rr = 1 + 0.04 * math.sin(i * 0.7)
        pts.append((30 + w / 2 + w / 2 * rr * math.cos(a), 30 + h / 2 + h / 2 * rr * math.sin(a)))
    d.line(pts, fill=(0, 0, 0, 255), width=16, joint="curve")
    d.line(pts, fill=_rgba(color), width=9, joint="curve")
    return im


@lru_cache(maxsize=4)
def light_leak_img(seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32)
    out = np.zeros((H // 4, W // 4, 4), np.float32)
    for _ in range(3):
        # leaks bloom from the frame edges (like a real light leak), not over the centre subject
        cx = rng.choice([rng.uniform(-80, 10), rng.uniform(W // 4 - 10, W // 4 + 80)])
        cy = rng.uniform(0, H // 4)
        r = rng.uniform(80, 200)
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        col = np.array([255, rng.uniform(90, 170), rng.uniform(20, 70)])
        out[..., :3] += g[..., None] * col
        out[..., 3] += g * 200
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA").resize((W, H), Image.BICUBIC)


@lru_cache(maxsize=2)
def scanlines_img(alpha: int = 34) -> Image.Image:
    a = np.zeros((H, W, 4), np.uint8)
    a[::4, :, 3] = alpha
    a[1::4, :, 3] = alpha // 2
    return Image.fromarray(a, "RGBA")


def logo_img(width: int = 300) -> Image.Image | None:
    for name in ("logo.png", "logo_white.png"):
        p = BRAND / name
        if p.exists():
            im = Image.open(p).convert("RGBA")
            r = width / im.width
            return im.resize((width, int(im.height * r)), Image.LANCZOS)
    return None


EMOJI_FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"


def emoji_img(chars: str, width: int = 220, outline: bool = True) -> Image.Image:
    """Colour emoji rendered from Noto Color Emoji (bitmap font: drawn at 109 px, then scaled)."""
    from PIL import ImageFilter
    f = ImageFont.truetype(EMOJI_FONT, 109)
    n = max(1, len(chars))
    im = Image.new("RGBA", (140 * n + 40, 180), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((20, 20), chars, font=f, embedded_color=True)
    im = im.crop(im.getbbox() or (0, 0, 1, 1))
    if outline:  # white sticker border so it reads on any background
        pad = 10
        big = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
        big.alpha_composite(im, (pad, pad))
        a = big.getchannel("A").filter(ImageFilter.MaxFilter(13))
        border = Image.new("RGBA", big.size, (255, 255, 255, 255))
        border.putalpha(a)
        border.alpha_composite(big)
        im = border
    r = width / im.width
    return im.resize((int(width), max(1, int(im.height * r))), Image.LANCZOS)


# ---------------------------------------------------------------- animation
def _ease_out(u):
    return 1 - (1 - u) ** 3


def _back_out(u, s=1.9):
    u -= 1
    return u * u * ((s + 1) * u + s) + 1


class Layer:
    def __init__(self, spec: dict):
        self.spec = spec
        self.start = float(spec["start"])
        self.end = self.start + float(spec["dur"])
        self.kind = spec.get("type", "text")
        self.anim = spec.get("anim", "pop")
        self.img = None
        self._type_cache: dict[int, Image.Image] = {}
        if self.kind == "text":
            self.img = render_text(spec["text"], spec.get("style", "poster"), spec.get("size"),
                                   spec.get("max_w", 900), spec.get("color"), spec.get("plate"))
        elif self.kind == "arrow":
            self.img = arrow_img(spec.get("length", 260), spec.get("angle", 35), spec.get("color", "#FFE45C"))
        elif self.kind == "circle":
            self.img = circle_img(spec.get("w", 360), spec.get("h", 260), spec.get("color", "#FFE45C"))
        elif self.kind == "logo":
            self.img = logo_img(spec.get("width", 300))
        elif self.kind == "emoji":  # reaction emoji sticker (Noto Color Emoji, OFL), e.g. 😂 💀 🤡 👀
            self.img = emoji_img(spec.get("text", "😂"), spec.get("width", 220), spec.get("outline", True))
        elif self.kind == "image":
            self.img = Image.open(spec["path"]).convert("RGBA")
            if spec.get("width"):
                r = spec["width"] / self.img.width
                self.img = self.img.resize((int(spec["width"]), max(1, int(self.img.height * r))), Image.LANCZOS)
        self.box = None

    def anchor(self, im: Image.Image) -> tuple[int, int]:
        sp = self.spec
        if "xy" in sp:
            x, y = sp["xy"]
            return int(x * W - im.width / 2), int(y * H - im.height / 2)
        y = POS_Y.get(sp.get("pos", "center"), 880) - im.height // 2
        align = sp.get("align", "center")
        if align == "left":
            x = SAFE["left"]
        elif align == "right":
            x = SAFE["right"] - im.width
        else:
            x = (W - im.width) // 2
        return x, y

    def active(self, t: float) -> bool:
        return self.start <= t < self.end

    def is_static(self, t: float) -> bool:
        """True when the frame at t is identical to the previous frame for this layer."""
        if self.kind in ("flash", "dip", "leak", "rec"):
            return False
        local = t - self.start
        if self.anim == "type":
            return local > len(self.spec.get("text", "")) * self.spec.get("cps", 0.045) + 0.1
        if self.anim in ("flicker", "wobble"):
            return False
        return 0.4 < local < (self.end - self.start) - 0.2

    def draw(self, canvas: Image.Image, t: float) -> None:
        local = t - self.start
        dur = self.end - self.start
        k = self.kind
        if k == "flash":
            u = local / max(dur, 1e-3)
            a = int(255 * self.spec.get("strength", 0.9) * (1 - u) ** 2)
            canvas.alpha_composite(Image.new("RGBA", (W, H), (255, 252, 240, a)))
            return
        if k == "dip":
            u = local / max(dur, 1e-3)
            a = int(255 * (1 - abs(2 * u - 1)))
            canvas.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, a)))
            return
        if k == "leak":
            u = local / max(dur, 1e-3)
            a = math.sin(math.pi * u) * self.spec.get("strength", 0.55)
            im = light_leak_img(self.spec.get("seed", 0))
            al = im.getchannel("A").point(lambda v: int(v * a))
            im2 = im.copy()
            im2.putalpha(al)
            canvas.alpha_composite(im2, (int(60 * (u - 0.5)), 0))
            return
        if k == "scanlines":
            canvas.alpha_composite(scanlines_img(self.spec.get("alpha", 34)))
            return
        if k == "letterbox":
            bar = self.spec.get("bar", 150)
            dr = ImageDraw.Draw(canvas)
            dr.rectangle([0, 0, W, bar], fill=(0, 0, 0, 255))
            dr.rectangle([0, H - bar, W, H], fill=(0, 0, 0, 255))
            return
        if k == "rec":
            on = int(local * 2) % 2 == 0
            dr = ImageDraw.Draw(canvas)
            f = _font("VT323", 70)
            x, y = SAFE["left"] + 10, SAFE["top"] - 40
            if on:
                dr.ellipse([x, y + 18, x + 34, y + 52], fill=(230, 40, 30, 255))
            dr.text((x + 50, y + 4), self.spec.get("label", "REC"), font=f, fill=(255, 255, 255, 235))
            if self.spec.get("stamp"):
                dr.text((SAFE["left"] + 10, 1400), self.spec["stamp"], font=f, fill=(255, 255, 255, 225))
            return
        img = self.img
        if img is None:
            return
        if self.anim == "type" and k == "text":
            cps = self.spec.get("cps", 0.045)
            n = min(len(self.spec["text"]), int(local / cps) + 1)
            if n not in self._type_cache:
                self._type_cache[n] = render_text(self.spec["text"][:n], self.spec.get("style", "label_tape"),
                                                  self.spec.get("size"), self.spec.get("max_w", 900),
                                                  self.spec.get("color"), self.spec.get("plate"))
            img = self._type_cache[n]
        x, y = self.anchor(self.img)
        scale, alpha, dx, dy, rot = 1.0, 1.0, 0, 0, 0.0
        a = self.anim
        if a == "slam":
            u = min(1, local / 0.16)
            scale = 1 + 1.4 * (1 - _ease_out(u))
            alpha = min(1, local / 0.06)
        elif a == "pop":
            u = min(1, local / 0.22)
            scale = max(0.05, _back_out(u))
        elif a == "slide_up":
            u = min(1, local / 0.3)
            dy = int(140 * (1 - _ease_out(u)))
            alpha = u
        elif a == "fade":
            alpha = min(1, local / 0.35)
        elif a == "flicker":
            alpha = 1.0 if (int(local * 30) % 7) else 0.35
            alpha *= min(1, local / 0.1)
        elif a == "wobble":
            rot = 3 * math.sin(local * 9)
            u = min(1, local / 0.2)
            scale = max(0.05, _back_out(u))
        elif a == "drift":  # premium: slow rise + fade
            alpha = min(1, local / 0.6)
            dy = int(30 * (1 - min(1, local / 1.5)))
        # out animation
        rem = self.end - t
        if self.spec.get("out", "cut") == "fade" and rem < 0.25:
            alpha *= max(0, rem / 0.25)
        if scale != 1.0 or rot:
            nw, nh = max(1, int(img.width * scale)), max(1, int(img.height * scale))
            im2 = img.resize((nw, nh), Image.BICUBIC)
            if rot:
                im2 = im2.rotate(rot, resample=Image.BICUBIC, expand=True)
            cx, cy = x + img.width // 2, y + img.height // 2
            px, py = cx - im2.width // 2, cy - im2.height // 2
        else:
            im2, px, py = img, x, y
        if alpha < 0.999:
            im2 = im2.copy()
            im2.putalpha(im2.getchannel("A").point(lambda v: int(v * alpha)))
        _paste_clipped(canvas, im2, px + dx, py + dy)
        if self.box is None:
            self.box = [x, y, x + self.img.width, y + self.img.height]


def _paste_clipped(canvas: Image.Image, im: Image.Image, x: int, y: int) -> None:
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + im.width), min(H, y + im.height)
    if x1 <= x0 or y1 <= y0:
        return
    crop = im.crop((x0 - x, y0 - y, x1 - x, y1 - y))
    canvas.alpha_composite(crop, (x0, y0))


class OverlayTrack:
    def __init__(self, specs: list[dict]):
        self.layers = [Layer(s) for s in sorted(specs, key=lambda s: s.get("z", 0))]

    def frames(self, n_frames: int, fps: int = 30):
        """Yields RGBA bytes per frame; reuses buffers when nothing changes."""
        empty = bytes(W * H * 4)
        prev_key, prev_buf = None, empty
        for i in range(n_frames):
            t = i / fps
            act = [l for l in self.layers if l.active(t)]
            if not act:
                yield empty
                prev_key = None
                continue
            key = tuple(id(l) for l in act)
            if key == prev_key and all(l.is_static(t) for l in act):
                yield prev_buf
                continue
            canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            for l in act:
                l.draw(canvas, t)
            prev_buf = canvas.tobytes()
            prev_key = key
            yield prev_buf

    def text_boxes(self) -> list[dict]:
        out = []
        for l in self.layers:
            if l.kind == "text" and l.img is not None:
                x, y = l.anchor(l.img)
                out.append({"text": l.spec.get("text"), "start": l.start, "end": l.end,
                            "box": [x, y, x + l.img.width, y + l.img.height]})
        return out

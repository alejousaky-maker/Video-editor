"""Floating garment ("invisible mannequin" look) from real photos — no generative AI.

Every visible pixel comes from the user's photos. The module only:
  - cuts the garment out (rembg + ISNet/BiRefNet, local, Apache/MIT; classical fallback for plain backdrops)
  - removes thin hanger hooks above the collar
  - adds a subtle cavity shadow inside the neckline and edge ambient occlusion (luminance only, hue untouched)
  - adds a soft drop/ground shadow
  - moves it in 2.5D: sway (±15° perspective) or a front->back turntable when a back photo exists.
The garment's true side profile is never invented: the edge-on instant of a turn passes in a few
motion-blurred frames.

CLI: ./rc ghost front.jpg [--back back.jpg] [--motion sway|turntable|still] [--bg white|paper|#hex] [--dur 6]
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .util import FPS, H, W, EditError, hex_rgb, log

# Cut-out models (local, downloaded once to ~/.rembg): BiRefNet (MIT) is the most accurate on dark
# garments / busy backgrounds; ISNet (Apache-2.0) is ~10x faster and fine on plain backdrops.
# Never use bria-rmbg (non-commercial licence).
MODEL = "birefnet-general"  # ~40 s/photo on CPU; lite misses sleeves on busy floors
FAST_MODEL = "isnet-general-use"
_SESSIONS: dict = {}


# ------------------------------------------------------------------ cut-out
def _rembg_alpha(im: Image.Image, model: str = MODEL) -> np.ndarray | None:
    try:
        from rembg import new_session, remove
    except ImportError:
        return None
    if model not in _SESSIONS:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False  # without this one BiRefNet pass keeps ~9 GB reserved
        so.enable_mem_pattern = False
        _SESSIONS[model] = new_session(model, sess_opts=so)  # model always explicit: rembg's default is non-commercial
    out = remove(im, session=_SESSIONS[model], post_process_mask=True)
    return np.array(out.getchannel("A"), np.float32) / 255.0


def _classical_alpha(im: Image.Image) -> np.ndarray:
    from .analyze import subject_box
    small = im.copy()
    small.thumbnail((640, 640))
    _, mask = subject_box(np.array(small))
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)
    m = m.filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1.2))
    return np.array(m, np.float32) / 255.0


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Skin-coloured pixels: YCrCb box (robust across skin tones) AND an orange hue (≈8–35°). The hue test keeps
    red/salmon fabrics — whose shaded edges fall inside the YCrCb box — from being mistaken for an arm."""
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128
    cb = (b - y) * 0.564 + 128
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    hue = np.where(mx == r, 60 * ((g - b) / np.maximum(mx - mn, 1e-3)), 0)  # only the red-sector hue matters
    return (cr > 135) & (cr < 175) & (cb > 80) & (cb < 128) & (y > 50) & (hue > 8) & (hue < 35) & (mx == r)


def _protruding(comp_mask: np.ndarray, a: np.ndarray, ndimage) -> float:
    """Share of a region's outer ring that is background: hands/hangers stick out of the outline,
    prints and logos are surrounded by fabric."""
    ring = ndimage.binary_dilation(comp_mask, iterations=4) & ~comp_mask
    return float((a[ring] < 0.5).mean()) if ring.any() else 0.0


# House rule (Republic Clothes): the clothes hanger STAYS in the picture — removing it leaves odd shapes at the
# collar. Only hands/arms/helpers are removed. Opt in to hanger removal with remove_hanger/--remove-hanger.
KEEP_HANGER = True


def _hanger_zone(rgb: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Light, colourless pixels in the top part of the garment's outline (white or grey plastic hanger)."""
    ys, xs = np.where(fg)
    if not len(ys):
        return np.zeros_like(fg)
    y0, y1 = ys.min(), ys.max()
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    top = np.zeros_like(fg)
    top[max(0, y0 - 5): y0 + int(0.22 * (y1 - y0))] = True
    return (mx > 95) & ((mx - mn) < 0.18 * mx) & top


def remove_hands(rgb: np.ndarray, a: np.ndarray, hanger: bool = False, _second: bool = False) -> np.ndarray:
    """Drop hands/arms holding the garment and a visible clothes hanger.
    Hands: skin-coloured regions that reach the frame edge, or that protrude from the outline.
    Hanger: small light, colourless regions sticking out above the shoulders.
    Fabric in the middle of the garment (skin-tone prints, white logos) is kept; a region larger
    than 20% of the garment is never removed (a tan or white garment stays whole)."""
    try:
        from scipy import ndimage
    except ImportError:
        return a
    h, w = a.shape
    fg = a > 0.5
    area = max(1, int(fg.sum()))
    kill = np.zeros_like(fg)
    m = max(3, int(0.03 * min(h, w)))
    border = np.zeros_like(fg)
    border[:m] = border[-m:] = True
    border[:, :m] = border[:, -m:] = True
    sk = skin_mask(rgb) & (a > 0.3)
    if sk.mean() > 0.0005:
        sk = ndimage.binary_closing(sk, iterations=3)
        lab, n = ndimage.label(sk)
        for i in range(1, n + 1):
            comp = lab == i
            sz = int(comp.sum())
            if sz < 0.002 * area:
                continue
            if (comp & border).any():
                kill |= comp  # skin entering from outside the frame = an arm, whatever its size
            elif sz <= 0.20 * area and _protruding(comp, a, ndimage) > 0.25:
                kill |= comp  # a hand sticking out of the outline
    if hanger and fg.any():
        ys, xs = np.where(fg)
        y0, y1 = ys.min(), ys.max()
        r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
        mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
        light_neutral = (mx > 95) & ((mx - mn) < 0.18 * mx) & fg  # white or shadowed-grey plastic
        top = np.zeros_like(fg)
        top[y0: y0 + int(0.18 * (y1 - y0))] = True
        lab, n = ndimage.label(light_neutral & top)
        for i in range(1, n + 1):
            comp = lab == i
            sz = int(comp.sum())
            if sz < 0.0005 * area or sz > 0.05 * area:
                continue
            if _protruding(comp, a, ndimage) > 0.30:
                kill |= comp
    # foreign objects (a helper's sleeve, a hanger, a wall patch): regions sticking out of the outline whose
    # colour is far from the garment's own palette
    if fg.sum() > 500:
        from .analyze import kmeans_colors
        from .util import srgb_to_lab
        core = ndimage.binary_erosion(fg, iterations=max(3, int(0.02 * min(h, w))))
        pix = rgb[core] if core.sum() > 300 else rgb[fg]
        pal = np.array([c["lab"] for c in kmeans_colors(pix, k=4) if c["share"] > 0.08])
        small = max(1, min(h, w) // 240)
        lab_img = srgb_to_lab(rgb[::small, ::small])
        dmin = np.min(np.linalg.norm(lab_img[..., None, :] - pal[None, None], axis=-1), axis=-1)
        far = np.kron(dmin > 28, np.ones((small, small), bool))[:h, :w] & fg
        lab2, n2 = ndimage.label(ndimage.binary_opening(far, iterations=2))
        # background palette sampled just outside the garment (what shows through gaps)
        ring = ndimage.binary_dilation(fg, iterations=max(8, int(0.03 * min(h, w)))) & ~ndimage.binary_dilation(fg, iterations=3)
        bgpx = rgb[ring & (a < 0.1)]
        bgpal = np.array([c["lab"] for c in kmeans_colors(bgpx, k=5)]) if len(bgpx) > 200 else None
        for i in range(1, n2 + 1):
            comp = lab2 == i
            sz = int(comp.sum())
            if not (0.001 * area < sz <= 0.15 * area):
                continue
            prot = _protruding(comp, a, ndimage)
            if prot > 0.30 and (comp & border).any():
                kill |= comp  # sticks out of the outline AND enters from the frame edge (a helper's sleeve)
            elif prot > 0.06 and bgpal is not None:
                # NOTE: a differently coloured region on the outline alone is NOT enough — garments have
                # piping, stripes and trims there. It must look like the background seen through a gap.
                # opens onto the background AND looks like it: background seen through a gap (e.g. between
                # sleeve and body). Logos/prints sit fully inside the garment (prot ~0) and are never touched.
                mean_lab = srgb_to_lab(rgb[comp].mean(0))
                if np.linalg.norm(bgpal - mean_lab, axis=1).min() < 14:
                    kill |= comp
    if not hanger:  # keep the hanger: never remove its pixels, whatever rule flagged them
        protect = ndimage.binary_dilation(_hanger_zone(rgb, fg), iterations=3)
        kill &= ~protect
    if not kill.any():
        return a
    kill = ndimage.binary_dilation(kill, iterations=max(2, int(0.006 * min(h, w))))
    if not hanger:
        kill &= ~protect
    out = np.where(kill, 0.0, a)
    if not _second:
        # what counts as "the top of the garment" changes once an arm above the collar is gone:
        # run once more on the cleaned matte so the hanger/foreign checks use the garment's real outline
        out = remove_hands(rgb, out, hanger, _second=True)
    # smooth the new outline where something was removed (no torn edges), leave the rest untouched
    zone = ndimage.binary_dilation(kill, iterations=max(6, int(0.02 * min(h, w))))
    r = max(2, int(0.006 * min(h, w)))
    sm = ndimage.uniform_filter(out, size=2 * r + 1)
    sm = ndimage.binary_opening(sm > 0.5, iterations=r).astype(np.float32)
    sm = ndimage.uniform_filter(sm, size=3)
    out = np.where(zone, np.minimum(out, sm), out)
    return _largest_component(out)


def _largest_component(a: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage
    except ImportError:
        return a
    lab, n = ndimage.label(a > 0.5)
    if n <= 1:
        return a
    sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
    keep = 1 + int(np.argmax(sizes))
    grown = ndimage.binary_dilation(lab == keep, iterations=3)
    return a * grown


def _remove_hanger(a: np.ndarray) -> np.ndarray:
    """Remove only thin, tall pieces above the garment (hanger hooks/wires); collars and sleeves stay intact."""
    try:
        from scipy import ndimage
    except ImportError:
        return a
    ys, xs = np.where(a > 0.5)
    if not len(ys):
        return a
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    r = max(3, int((x1 - x0) * 0.02))
    top = slice(y0, y0 + int((y1 - y0) * 0.18))
    band = a[top] > 0.5
    opened = ndimage.binary_opening(band, structure=np.ones((2 * r + 1, 2 * r + 1)))
    diff = band & ~opened
    lab, n = ndimage.label(diff)
    kill = np.zeros_like(band)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if hh > 2.5 * ww and ww <= 3 * r and sl[0].start == 0:  # tall, thin, reaching the top: a hook
            kill |= lab == i
    if not kill.any():
        return a
    out = a.copy()
    out[top] = np.where(kill, 0, a[top])
    return _largest_component(out)


WARNINGS: list[str] = []


def cutout(path: str | Path, max_side: int = 1800, remove_hanger: bool = not KEEP_HANGER,
           model: str = MODEL) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    if max(im.size) < 900:
        WARNINGS.append(f"{Path(path).name}: only {im.width}x{im.height}px — the result will look soft; shoot at full resolution")
    a = _rembg_alpha(im, model)
    if a is None:
        log("rembg not installed — classical cut-out (plain backdrops only). `pip install rembg[cpu]` for any background.")
        a = _classical_alpha(im)
    a = _largest_component(a)
    if remove_hanger:
        a = _remove_hanger(a)
    a = remove_hands(np.array(im), a, hanger=remove_hanger)  # hands/helpers always; hanger only on request
    m = a > 0.5
    edges = {"top": m[0].mean(), "bottom": m[-1].mean(), "left": m[:, 0].mean(), "right": m[:, -1].mean()}
    cut = [k for k, v in edges.items() if v > 0.03 and k != "top"]
    if cut:
        WARNINGS.append(f"{Path(path).name}: garment touches the photo edge ({', '.join(cut)}) — part of it is "
                        "missing; retake with the whole garment in frame and some space around it")
    if m.mean() < 0.05:
        WARNINGS.append(f"{Path(path).name}: very little garment detected — check the cut-out (dark garment on a dark "
                        "or busy background?). A plain, contrasting background fixes this")
    rgba = im.convert("RGBA")
    rgba.putalpha(Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)))
    bb = rgba.getbbox()
    if not bb:
        raise EditError(f"no garment found in {path}")
    pad = 8
    bb = (max(0, bb[0] - pad), max(0, bb[1] - pad), min(rgba.width, bb[2] + pad), min(rgba.height, bb[3] + pad))
    return rgba.crop(bb)


# ------------------------------------------------------------------ volume & cavity
def _dist_inside(alpha: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage
        return ndimage.distance_transform_edt(alpha > 0.5)
    except ImportError:  # coarse fallback
        m = Image.fromarray(((alpha > 0.5) * 255).astype(np.uint8))
        d = np.zeros(alpha.shape, np.float32)
        for k in range(1, 40):
            m = m.filter(ImageFilter.MinFilter(3))
            d += np.array(m, np.float32) / 255
        return d


def add_volume(g: Image.Image, strength: float = 1.0, neck: float = 1.0) -> Image.Image:
    """Luminance-only shading: edge ambient occlusion + neckline cavity. Hue/saturation untouched."""
    a = np.array(g.getchannel("A"), np.float32) / 255
    if (a > 0.5).sum() < 16:
        return g
    rgb = np.array(g.convert("RGB"), np.float32)
    h, w = a.shape
    d = _dist_inside(a)
    cap = max(8.0, 0.09 * w)
    t = np.clip(d / cap, 0, 1)
    ao = 1 - 0.13 * strength * (1 - t * t * (3 - 2 * t))  # darker toward the silhouette edge
    lift = 1 + 0.025 * strength * np.clip((d - cap) / (cap * 2), 0, 1)  # faint centre lift
    shade = ao * lift
    if neck > 0:
        shade *= neck_cavity(a, neck)
    out = np.clip(rgb * shade[..., None], 0, 255).astype(np.uint8)
    res = Image.fromarray(out).convert("RGBA")
    res.putalpha(g.getchannel("A"))
    return res


def neck_cavity(a: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Shadow just inside the neckline, as if the collar opened onto an empty interior."""
    h, w = a.shape
    ys, xs = np.where(a > 0.5)
    if not len(ys):
        return np.ones_like(a)
    y0 = ys.min()
    gw = xs.max() - xs.min()
    cx = (xs.min() + xs.max()) / 2
    outside = (a < 0.5).astype(np.float32)
    # shift the outside region downward: fabric right below the neck opening is in shade
    shift = max(4, int(0.035 * h))
    sh = np.zeros_like(outside)
    sh[shift:] = outside[:-shift]
    blur = np.array(Image.fromarray((sh * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(max(3, 0.02 * h))), np.float32) / 255
    xx = np.arange(w)[None, :]
    yy = np.arange(h)[:, None]
    window = np.exp(-((xx - cx) / (0.22 * gw)) ** 2) * (yy < y0 + 0.30 * h)
    dark = np.clip(blur * window * (a > 0.5), 0, 1)
    return 1 - 0.45 * strength * dark


# ------------------------------------------------------------------ 2.5D projection
def _coeffs(dst: list, src: list) -> list:
    """PIL PERSPECTIVE coefficients mapping output quad (dst) back to input rect (src)."""
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        B += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def project(g: Image.Image, yaw_deg: float, roll_deg: float, scale: float, cx: float, cy: float,
            canvas: Image.Image, focal: float = 2.4) -> tuple[float, float, float]:
    """Paste g onto canvas rotated around its vertical axis (yaw) with perspective; returns (left, right, bottom)."""
    w, h = g.size
    th = math.radians(yaw_deg)
    f = focal * h
    corners = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    r = math.radians(roll_deg)
    dst = []
    for x, y in corners:
        xr, zr = x * math.cos(th), x * math.sin(th)
        k = f / (f + zr)
        X, Y = xr * k, y * k
        X, Y = X * math.cos(r) - Y * math.sin(r), X * math.sin(r) + Y * math.cos(r)
        dst.append((cx + X * scale, cy + Y * scale))
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    co = _coeffs(dst, src)
    out = g.transform(canvas.size, Image.PERSPECTIVE, co, resample=Image.BICUBIC, fillcolor=(0, 0, 0, 0))
    canvas.alpha_composite(out)
    xs = [p[0] for p in dst]
    return min(xs), max(xs), max(p[1] for p in dst)


def _background(bg: str) -> Image.Image:
    if bg == "paper":
        from .render import _still_bg
        return _still_bg({"fit": "contain_paper", "paper": "#ECE6D8"}, Image.new("RGB", (W, H))).convert("RGBA")
    if bg == "transparent":
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))
    col = {"white": "#FFFFFF", "offwhite": "#F4F2EE"}.get(bg, bg)
    base = Image.new("RGBA", (W, H), hex_rgb(col) + (255,))
    # soft studio sweep
    yy = np.linspace(0, 1, H)[:, None, None]
    arr = np.array(base, np.float32)
    arr[..., :3] *= (0.97 + 0.03 * (1 - (yy - 0.45) ** 2))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def _ground_shadow(canvas: Image.Image, left: float, right: float, bottom: float, lift: float, opacity: float):
    w = max(10, (right - left) * 0.8)
    cx = (left + right) / 2
    gy = bottom + 60 + lift
    sh = Image.new("L", (W, H), 0)
    from PIL import ImageDraw
    ImageDraw.Draw(sh).ellipse([cx - w / 2, gy - 18, cx + w / 2, gy + 18], fill=int(255 * opacity))
    sh = sh.filter(ImageFilter.GaussianBlur(28))
    layer = Image.new("RGBA", (W, H), (20, 18, 16, 0))
    layer.putalpha(sh)
    canvas.alpha_composite(layer)


def _drop_shadow(g: Image.Image) -> Image.Image:
    """Garment with a soft shadow baked behind it (offset down-right)."""
    pad = 60
    a = g.getchannel("A")
    big = Image.new("RGBA", (g.width + 2 * pad, g.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("L", big.size, 0)
    sh.paste(a, (pad + 10, pad + 22))
    sh = sh.filter(ImageFilter.GaussianBlur(22)).point(lambda v: int(v * 0.28))
    shadow = Image.new("RGBA", big.size, (20, 18, 16, 0))
    shadow.putalpha(sh)
    big.alpha_composite(shadow)
    big.alpha_composite(g, (pad, pad))
    return big


# ------------------------------------------------------------------ render
def _ease(u):
    return u * u * (3 - 2 * u)


def yaw_track(motion: str, dur: float, has_back: bool) -> np.ndarray:
    n = int(round(dur * FPS))
    t = np.arange(n) / FPS
    if motion == "still":
        return np.zeros(n)
    if motion == "sway" or not has_back:
        return 14 * np.sin(2 * np.pi * t / max(2.5, dur / 2))
    # turntable: hold front, turn to back, hold back, turn to front (360°)
    seg = [(0.22, 0, 0), (0.18, 0, 180), (0.22, 180, 180), (0.18, 180, 360), (0.20, 360, 360)]
    out, start = np.zeros(n), 0.0
    for frac, a, b in seg:
        i0, i1 = int(start * n), int((start + frac) * n)
        u = np.linspace(0, 1, max(1, i1 - i0), endpoint=False)
        out[i0:i1] = a + (b - a) * _ease(u)
        start += frac
    out[int(start * n):] = 360
    # gentle sway on the holds
    out += 6 * np.sin(2 * np.pi * t / 2.2) * (np.abs(np.gradient(out)) < 0.5)
    return out


def render_ghost(front: Image.Image, back: Image.Image | None, out: Path, motion: str = "sway",
                 dur: float = 6.0, bg: str = "white", height_frac: float = 0.62) -> Path:
    n = int(round(dur * FPS))
    yaws = yaw_track(motion, dur, back is not None)
    gf = _drop_shadow(front)
    gb = _drop_shadow(back) if back is not None else None
    if gb is not None:  # match the back to the front's size
        gb = gb.resize((int(gb.width * gf.height / gb.height), gf.height), Image.LANCZOS)
    scale = (H * height_frac) / gf.height
    if gf.width * scale > W * 0.9:
        scale = W * 0.9 / gf.width
    base = _background(bg)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf",
           "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
           "-crf", "16", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        yaw = float(yaws[i])
        bob = 10 * math.sin(2 * math.pi * t / 2.6)
        roll = 1.2 * math.sin(2 * math.pi * t / 3.1 + 0.7)
        speed = abs(float(yaws[min(n - 1, i + 1)] - yaws[max(0, i - 1)])) / 2
        subs = [yaw] if speed < 3 else [yaw - speed / 3, yaw, yaw + speed / 3]  # motion blur on fast turns
        frames = []
        for y in subs:
            frame = base.copy()
            yn = (y + 180) % 360 - 180  # -180..180
            if abs(yn) <= 90 or gb is None:
                g, ang = gf, yn if abs(yn) <= 90 else math.copysign(min(abs(yn), 90), yn)
            else:
                g, ang = gb, yn - math.copysign(180, yn)
            ang = float(np.clip(ang, -86, 86))
            light = 0.94 + 0.06 * math.cos(math.radians(ang))
            gg = g
            if light < 0.995:  # turning away from the key light: small luminance drop on the garment only
                arr = np.array(g, np.float32)
                arr[..., :3] *= light
                gg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
            l, r, btm = project(gg, ang, roll, scale, W / 2, H * 0.47 + bob, frame)
            _ground_shadow(frame, l, r, btm, -bob * 0.5, 0.22 * (0.6 + 0.4 * abs(math.cos(math.radians(ang)))))
            frames.append(np.array(frame.convert("RGB"), np.float32))
        fr = (sum(frames) / len(frames)).astype(np.uint8)
        try:
            p.stdin.write(fr.tobytes())
        except BrokenPipeError:
            break
    p.stdin.close()
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise EditError(f"ghost render failed: {err[-800:]}")
    return out


def stills(g: Image.Image, out_dir: Path, stem: str) -> list[Path]:
    """Transparent PNG + white square (shop listing) + 9:16 white."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    p = out_dir / f"{stem}_ghost.png"
    g.save(p)
    paths.append(p)
    for name, size in (("square", (2000, 2000)), ("vertical", (1080, 1920))):
        canvas = Image.new("RGBA", size, (255, 255, 255, 255))
        s = min(size[0] * 0.82 / g.width, size[1] * 0.82 / g.height)
        gg = _drop_shadow(g.resize((int(g.width * s), int(g.height * s)), Image.LANCZOS))
        canvas.alpha_composite(gg, ((size[0] - gg.width) // 2, (size[1] - gg.height) // 2))
        q = out_dir / f"{stem}_ghost_{name}.jpg"
        canvas.convert("RGB").save(q, quality=93)
        paths.append(q)
    return paths


def fidelity(cut: Image.Image, shaded: Image.Image) -> float:
    """ΔE between garment colours before/after shading (centre-weighted); must stay small."""
    from .analyze import kmeans_colors
    a = np.array(cut.getchannel("A")) > 200
    c1 = kmeans_colors(np.array(cut.convert("RGB"))[a], k=4)
    c2 = kmeans_colors(np.array(shaded.convert("RGB"))[a], k=4)
    l2 = np.array([c["lab"] for c in c2])
    return float(max(np.linalg.norm(l2 - np.array(c["lab"]), axis=1).min() for c in c1 if c["share"] > 0.12) * 0.75)


def make_ghost(front: Path, back: Path | None, out_dir: Path, motion: str = "auto", dur: float = 6.0,
               bg: str = "white", volume: float = 1.0, neck: float = 1.0, keep_hanger: bool = KEEP_HANGER,
               fast: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    WARNINGS.clear()
    model = FAST_MODEL if fast else MODEL
    log(f"cutting out {front.name} ({model}) ...")
    fc = cutout(front, remove_hanger=not keep_hanger, model=model)
    fs = add_volume(fc, volume, neck)
    bs = None
    if back:
        log(f"cutting out {back.name} ...")
        bc = cutout(back, remove_hanger=not keep_hanger, model=model)
        bs = add_volume(bc, volume, neck * 0.6)  # the back neckline sits higher: lighter cavity
    if motion == "auto":
        motion = "turntable" if back else "sway"
    import re as _re
    stem = _re.sub(r"^(hero_|product_)+", "", front.stem).replace("_front", "").replace("-front", "")
    files = stills(fs, out_dir, stem)
    if bs is not None:
        files += stills(bs, out_dir, stem + "_back")[1:2]
    vid = out_dir / f"hero_product_{stem}_ghost.mp4"
    log(f"rendering {motion} ({dur:.1f}s) ...")
    render_ghost(fs, bs, vid, motion, dur, bg)
    de = fidelity(fc, fs)
    sheet = out_dir / f"{stem}_ghost_sheet.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vid), "-vf",
                    f"fps={8 / dur:.4f},scale=270:-2,tile=8x1", "-frames:v", "1", str(sheet)])
    return {"video": str(vid), "stills": [str(f) for f in files], "sheet": str(sheet), "motion": motion,
            "shading_delta_e": round(de, 2), "faithful": de < 4.0, "warnings": list(WARNINGS),
            "note": "real photo pixels only; shading is luminance-only; no generated views"}

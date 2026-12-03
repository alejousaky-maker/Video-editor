"""Garment-turn video analyzer + floating-garment loop renderer (no generative AI).

Input: a phone video of a hanging garment turning (twisted hanger/string) in front of a static camera.

Analysis (fast, mostly classical):
  - per-frame sharpness, exposure, lighting flicker, camera shake
  - garment cut-out on a few frames per second (U2Net-P) -> in-frame check, size, width over time
  - motion kind: SPIN (keeps turning one way) or SWING (twists back and forth), from the sign of horizontal motion
  - loop points: the two frames, at least one turn/swing apart, that look most alike -> seamless loop
  - angle coverage estimate and a usability verdict with concrete reshoot advice

Render: cut out every loop frame (ISNet at 15 fps, alpha interpolated to 30 fps, temporally smoothed),
re-centre (no drift), luminance-only volume shading, ground shadow, background; spins are retimed to a
constant turning speed so the loop has no speed jump. Every garment pixel is from the video.

CLI: ./rc ghost-video turn.mp4 [--bg white] [--loops 2] [--model isnet-general-use|birefnet-general-lite]
     ./rc ghost-video turn.mp4 --analyze-only
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import ghost as G
from .analyze import phase_shift, sharpness
from .util import FPS, H, W, EditError, dump_json, font, log, probe, read_frames

AN_FPS = 15        # descriptor rate
MASK_FPS = 5       # analysis cut-out rate
DW = 96            # descriptor width


def _decode_rgb(path: str, fps: float, w: int) -> np.ndarray:
    info = probe(path)
    h = max(2, int(round(w * info["height"] / info["width"] / 2)) * 2)
    return read_frames(path, fps, w, h)


def _desc(frames: np.ndarray) -> np.ndarray:
    g = frames.astype(np.float32).mean(-1)
    h, w = g.shape[1:]
    c = g[:, int(h * 0.28):int(h * 0.80), int(w * 0.25):int(w * 0.75)]  # garment body; arms/hands live outside
    return c - c.mean(axis=(1, 2), keepdims=True)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


# ------------------------------------------------------------------ analysis
def analyze_turn(path: Path, out_dir: Path) -> dict:
    p = str(path)
    info = probe(p)
    if not info.get("has_video"):
        raise EditError(f"{path.name} has no video stream")
    dur = info["duration"]
    log(f"analysing {path.name}: {info['width']}x{info['height']} {info.get('fps', 0):.1f} fps {dur:.1f}s")
    fr = _decode_rgb(p, AN_FPS, DW)
    n = len(fr)
    if n < AN_FPS * 2:
        raise EditError("video too short — film at least two full turns (8–15 s)")
    D = _desc(fr)
    gray = fr.astype(np.float32).mean(-1)
    # camera shake: phase correlation on the top/bottom background strips

    # cut-outs at MASK_FPS (U2Net-P: fast, good enough for geometry)
    step = max(1, AN_FPS // MASK_FPS)
    big = _decode_rgb(p, MASK_FPS, 360)
    widths, heights, edge_hits, sharp, cx = [], [], [], [], []
    for im in big:
        a = G._rembg_alpha(Image.fromarray(im), "u2netp")
        if a is None:
            raise EditError("rembg is required: pip install \"rembg[cpu]==2.0.88\"")
        a = G.remove_hands(im, a)
        m = a > 0.5
        if not m.any():
            widths.append(0); heights.append(0); edge_hits.append(True); sharp.append(0); cx.append(0.5)
            continue
        ys, xs = np.where(m)
        widths.append((xs.max() - xs.min()) / m.shape[1])
        heights.append((ys.max() - ys.min()) / m.shape[0])
        cx.append(xs.mean() / m.shape[1])
        edge_hits.append(bool(m[-1].mean() > 0.02 or m[:, 0].mean() > 0.02 or m[:, -1].mean() > 0.02))
        g = im.astype(np.float32).mean(-1)
        sharp.append(sharpness(np.where(m, g, g.mean())))
    widths = np.array(widths)
    # camera shake + light flicker, measured on background strips only (garment hangs in the middle)
    bg = big.astype(np.float32).mean(-1)
    # background above the garment (it hangs from the top), skipping the centre column with the hook/string
    top_rows = max(8, int(bg.shape[1] * 0.10))
    wq = bg.shape[2]
    strips = np.concatenate([bg[:, :top_rows, : int(wq * 0.4)], bg[:, :top_rows, int(wq * 0.6):]], axis=2)
    shake = [0.0]
    for i in range(1, len(strips)):
        dx, dy, _ = phase_shift(strips[i - 1], strips[i])
        shake.append((abs(dx) + abs(dy)) * info["width"] / bg.shape[2])
    flicker = float(np.std(np.diff(strips.mean((1, 2))))) if len(strips) > 2 else 0.0
    # SPIN vs SWING: a swing reverses, so around each turnaround the frames play back as a palindrome
    # (frame c-k looks like c+k). A spin never reverses.
    K = max(2, AN_FPS // 2)
    ref_k = np.mean([_dist(D[i], D[i + 2 * K]) for i in range(0, n - 2 * K, 2)]) + 1e-6
    Dm = D[:, :, ::-1]  # mirror images: passing the front/back of a symmetric garment looks mirrored, not repeated
    pal, mir, loc = [], [], []
    for c in range(K, n - K):
        pal.append(np.mean([_dist(D[c - k], D[c + k]) for k in range(1, K + 1)]) / ref_k)
        mir.append(np.mean([_dist(D[c - k], Dm[c + k]) for k in range(1, K + 1)]) / ref_k)
        # how far the garment actually travels away from frame c within ±K (local motion)
        loc.append(np.mean([(_dist(D[c - k], D[c]) + _dist(D[c + k], D[c])) / 2 for k in range(1, K + 1)]) / ref_k)
    pal = np.array(pal) if pal else np.ones(1)
    mir = np.array(mir) if mir else np.ones(1)
    loc = np.array(loc) if loc else np.ones(1)
    is_min = (pal[1:-1] < 0.35) & (pal[1:-1] <= pal[:-2]) & (pal[1:-1] <= pal[2:])
    # a reversal returns to the same view: c-k ≈ c+k although both moved away from c.
    # Slow one-way motion (a spin winding down) moves away AND does not come back -> pal ≈ 2·loc.
    true_rev = (pal[1:-1] < 0.6 * mir[1:-1]) & (pal[1:-1] < 0.5 * loc[1:-1]) & (loc[1:-1] > 0.08)
    turnarounds = int(np.sum(is_min & true_rev))
    kind = "swing" if turnarounds >= 1 else "spin"
    one_way = float(round(pal.min(), 3))
    # side views = dips in silhouette width (garment edge-on). One full spin passes exactly two.
    wsm = np.convolve(np.pad(widths, 2, mode="edge"), np.ones(5) / 5, mode="valid") if widths.size > 4 else widths
    dips = [i for i in range(1, len(wsm) - 1) if wsm[i] <= wsm[i - 1] and wsm[i] < wsm[i + 1]
            and wsm[i] < 0.8 * wsm[max(0, i - 8): i + 9].max()]
    dip_t = np.array(dips) * (AN_FPS / MASK_FPS)  # in descriptor-frame units

    def n_dips(a, b):
        return int(np.sum((dip_t > a) & (dip_t < b)))

    # loop points: most similar short sequences (s.., e..), e - s >= min_len
    min_len = int(1.6 * AN_FPS)
    J = 4  # match short sequences, so the seam agrees in position AND direction of motion
    cands = []
    step_s = max(1, n // 120)
    for s in range(0, n - min_len - J, step_s):
        e_range = np.arange(s + min_len, n - J)
        if e_range.size == 0:
            break
        d = np.mean([np.abs(D[e_range + j] - D[s + j]).mean(axis=(1, 2)) for j in range(J)], axis=0)
        # local minima of the match curve are the candidate repeats
        for j in range(len(d)):
            if (j == 0 or d[j] <= d[j - 1]) and (j == len(d) - 1 or d[j] <= d[j + 1]):
                cands.append((float(d[j]) + 0.002 * j, s, int(e_range[j])))
    cands.sort()
    ref_travel = np.median([_dist(D[i], D[min(n - 1, i + AN_FPS)]) for i in range(0, n - 1, 3)]) + 1e-6

    def travel(a, b):  # how far the view gets from the loop's first frame (a loop must contain the turn)
        idx = np.arange(a, b, max(1, (b - a) // 24))
        return max(_dist(D[a], D[i]) for i in idx) / ref_travel

    best = None
    for c in cands:
        if c[0] > cands[0][0] * 6 + 1e-6 and best is not None:
            break
        if travel(c[1], c[2]) < 1.5:
            continue  # garment hardly moved: two still frames match trivially
        if kind == "spin" and dips and n_dips(c[1], c[2]) != 2:
            continue  # half a turn (front≈back) or two turns: not one clean 360°
        best = c
        break
    if best is None:
        best = cands[0] if cands else (0.0, 0, n - 1)
    _, s, e = best
    # self-dissimilarity scale: typical frame-to-frame change across the clip
    ref = np.median([_dist(D[i], D[min(n - 1, i + AN_FPS // 2)]) for i in range(0, n - AN_FPS // 2, 2)]) + 1e-6
    seam = _dist(D[s], D[e]) / ref
    # angle coverage estimate from silhouette width (side view ~ narrowest)
    seg = widths[int(s / step): int(e / step) + 1] if e > s else widths
    wr = float(seg.min() / max(seg.max(), 1e-6)) if seg.size else 1.0
    if kind == "spin" and wr < 0.6:
        coverage = "full 360°"
    else:
        coverage = f"about ±{int(round(math.degrees(math.acos(min(1.0, max(0.0, wr))))))}°"
    advice, ok = [], True
    if any(edge_hits):
        frac = float(np.mean(edge_hits))
        advice.append(f"garment touches the frame edge in {frac:.0%} of frames — step back / zoom out "
                      "(parts outside the frame can't be shown)")
    if np.median(heights) < 0.35:
        advice.append("garment is small in frame — move the phone closer (garment ~60–80% of the frame height)")
    if float(np.median(shake)) > 6:
        advice.append("camera moves — put the phone on a tripod or prop it on books")
    if flicker > 1.5:
        advice.append("light flickers — use daylight or steady lamps, no LED flicker")
    if seam > 2.0 or (kind == "spin" and n_dips(s, e) < 2):
        advice.append("no clean repeat found — let it turn at least one full time (or one full back-and-forth)")
        ok = False
    elif seam > 0.6:
        advice.append("the turn is uneven (turned by hand), so start and end don't match exactly — small seams get "
                      "a short crossfade, big ones are delivered as one clean turn; for a perfect loop, twist the "
                      "hanger and let it spin freely, hands out of the frame")
    if kind == "swing":
        advice.append("it twists back and forth rather than spinning — wind the string/hanger more for a full 360°")
    if np.median(sharp) < 15:
        advice.append("frames are soft/blurred — more light, slower turn, 1080p/4K at 30 fps")
    rep = {
        "video": path.name, "duration": round(dur, 2), "resolution": [info["width"], info["height"]],
        "fps": round(info.get("fps") or 0, 2), "motion": kind, "turnarounds": turnarounds,
        "palindrome_min": one_way,
        "loop": {"start": round(s / AN_FPS, 3), "end": round(e / AN_FPS, 3),
                 "length": round((e - s) / AN_FPS, 3), "seam_mismatch": round(seam, 3)},
        "angle_coverage": coverage, "width_ratio": round(wr, 3), "side_views_in_loop": n_dips(s, e),
        "garment_height_frac": round(float(np.median(heights)), 3),
        "in_frame": not any(edge_hits), "camera_shake_px": round(float(np.median(shake)), 2),
        "light_flicker": round(flicker, 2), "sharpness": round(float(np.median(sharp)), 1),
        "usable": ok, "advice": advice,
        "_series": {"t_mask": [round(i / MASK_FPS, 2) for i in range(len(widths))], "width": np.round(widths, 3).tolist(),
                    "center_x": np.round(cx, 3).tolist()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    angle_sheet(path, rep, out_dir / "turn_analysis.jpg")
    dump_json(rep, out_dir / "turn_analysis.json")
    return rep


def angle_sheet(path: Path, rep: dict, out: Path, cells: int = 8) -> Path:
    """Frames evenly spread over the detected loop + a width-over-time chart."""
    s, e = rep["loop"]["start"], rep["loop"]["end"]
    ts = np.linspace(s, e, cells, endpoint=False)
    tiles = []
    for t in ts:
        f = read_frames(str(path), 1, 200, int(200 * rep["resolution"][1] / rep["resolution"][0]) // 2 * 2, float(t), 0.1)
        tiles.append(Image.fromarray(f[0]) if len(f) else Image.new("RGB", (200, 356)))
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (tw * cells, th + 170), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    fnt = ImageFont.truetype(font("SpaceMono"), 13)
    for i, (im, t) in enumerate(zip(tiles, ts)):
        sheet.paste(im, (i * tw, 0))
        d.text((i * tw + 4, th + 2), f"{t:.2f}s", fill=(240, 220, 160), font=fnt)
    # width chart
    ser = rep["_series"]
    W_, y0, hgt = tw * cells, th + 30, 100
    tm, wd = ser["t_mask"], ser["width"]
    if wd:
        mx = max(wd) or 1
        pts = [(10 + (W_ - 20) * t / max(rep["duration"], 1e-3), y0 + hgt - hgt * w / mx) for t, w in zip(tm, wd)]
        d.line(pts, fill=(120, 170, 220), width=2)
        for t in (s, e):
            x = 10 + (W_ - 20) * t / max(rep["duration"], 1e-3)
            d.line([(x, y0), (x, y0 + hgt)], fill=(232, 90, 60), width=2)
    d.text((10, th + 18), f"{rep['motion'].upper()} · coverage {rep['angle_coverage']} · loop {s:.2f}–{e:.2f}s "
           f"· seam {rep['loop']['seam_mismatch']} · blue = garment width, red = loop", fill=(200, 200, 200), font=fnt)
    sheet.save(out, quality=88)
    return out


# ------------------------------------------------------------------ render
def refine_edge(rgb: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tighter alpha + edge colour decontamination (background tint removed from soft edge pixels)."""
    # decisive matte: the model's unsure (half-transparent) areas — a pale hand, a blurred hanger — become
    # clearly in or out instead of a ghostly smear; real fabric edges stay a few px soft
    a2 = np.clip((a - 0.40) / 0.30, 0, 1).astype(np.float32)
    solid = (a2 > 0.97).astype(np.float32)
    rad = max(2, int(min(a.shape) * 0.006))
    num = np.array(Image.fromarray((rgb * solid[..., None]).astype(np.uint8)).filter(ImageFilter.BoxBlur(rad)), np.float32)
    den = np.array(Image.fromarray((solid * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(rad)), np.float32)[..., None] / 255
    inner = num / np.maximum(den, 1e-3)
    edge = ((a2 > 0) & (a2 < 0.97))[..., None] & (den > 0.02)
    out = np.where(edge, inner, rgb.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8), a2


def _retime(D: np.ndarray, s: int, e: int, n_out: int) -> np.ndarray:
    """Source positions (in descriptor frames) giving constant visual change per output frame."""
    steps = np.array([_dist(D[i], D[i + 1]) for i in range(s, e)])
    k = min(15, max(3, len(steps) // 6) | 1)
    steps = np.convolve(np.pad(steps, k // 2, mode="edge"), np.ones(k) / k, mode="valid") + 1e-6
    prog = np.concatenate([[0], np.cumsum(steps)])
    target = np.linspace(0, prog[-1], n_out, endpoint=False)
    return s + np.interp(target, prog, np.arange(prog.size))


def _smooth(x: np.ndarray, k: int, wrap: bool = False) -> np.ndarray:
    x = np.asarray(x, np.float64)
    k = max(1, min(k, len(x) // 2 * 2 - 1)) | 1
    pad = np.pad(x, k // 2, mode="wrap" if wrap else "edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def render_turn(path: Path, rep: dict, out_dir: Path, bg: str = "white", loops: int = 2,
                model: str = "birefnet-general-lite", retime: bool | None = None, volume: float = 0.8) -> dict:
    p = str(path)
    info = probe(p)
    s_t, e_t = rep["loop"]["start"], rep["loop"]["end"]
    length = e_t - s_t
    retime = (rep["motion"] == "spin") if retime is None else retime
    # source frames of the loop at native-ish resolution (max 1280 px tall), at 30 fps
    work_h = min(1280, info["height"])
    work_w = int(round(work_h * info["width"] / info["height"] / 2)) * 2
    src = read_frames(p, FPS, work_w, work_h, s_t, length + 0.2)
    n_src = len(src)
    if n_src < 10:
        raise EditError("loop too short to render")
    n_out = int(round(length * FPS))
    if retime:
        Dd = _desc(_decode_rgb(p, FPS, DW)[int(s_t * FPS): int(s_t * FPS) + n_src])
        pos = _retime(Dd, 0, min(len(Dd), n_src) - 1, n_out)
    else:
        pos = np.arange(n_out, dtype=float)
    pos = np.clip(pos, 0, n_src - 1)
    # cut-outs at 15 fps on the source frames we need, alpha interpolated in between
    # every source frame that is shown gets its own cut-out: a neighbour's mask on a moving garment
    # lets background show through gaps (e.g. between sleeve and body)
    need = sorted({int(np.floor(x)) for x in pos} | {min(n_src - 1, int(np.floor(x)) + 1) for x in pos})
    log(f"cutting out {len(need)} frames ({model}) ...")
    alphas = {}
    # cut-outs are cached on disk (slow to make; re-renders and tweaks reuse them)
    import hashlib
    st = path.stat()
    tag = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime}|{model}|{s_t:.3f}|{work_w}x{work_h}".encode()).hexdigest()[:12]
    cdir = out_dir / ".cache" / f"alpha_{tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(need):
        cf = cdir / f"{i:05d}.png"
        if cf.exists():
            raw = np.array(Image.open(cf), np.float32) / 255
        else:
            raw = G._rembg_alpha(Image.fromarray(src[i]), model)
            Image.fromarray(np.clip(raw * 255, 0, 255).astype(np.uint8)).save(cf)
        alphas[i] = G._remove_hanger(G.remove_hands(src[i], raw))
        if k % 20 == 0:
            log(f"  {k}/{len(need)}")
    # quality gate: a cut-out that suddenly loses the garment (thin side view against a dark background)
    # is redone with BiRefNet, which is slower but far more robust
    order = sorted(alphas)
    areas = {k: float((alphas[k] > 0.5).mean()) for k in order}
    retry = []
    for j, k in enumerate(order):
        nb = [areas[order[i]] for i in range(max(0, j - 3), min(len(order), j + 4)) if i != j]
        if areas[k] < 0.01 or (nb and areas[k] < 0.6 * np.median(nb)):
            retry.append(k)
    if retry and not model.startswith("birefnet"):
        log(f"re-cutting {len(retry)} weak frame(s) with BiRefNet ...")
        for k in retry:
            a = G._remove_hanger(G.remove_hands(src[k], G._rembg_alpha(Image.fromarray(src[k]), "birefnet-general-lite")))
            if (a > 0.5).mean() > areas[k]:
                alphas[k] = a
    still_bad = [k for k in order if (alphas[k] > 0.5).mean() < 0.01]
    for k in still_bad:  # never show an empty frame: drop it, neighbours cover the time
        alphas.pop(k)
    keys = np.array(sorted(alphas))
    # flicker cleanup: small bits present in one frame but in neither neighbour (a hanger end, a finger,
    # a speck) are strays — real fabric persists from frame to frame at 30 fps
    from scipy import ndimage as _nd
    cleaned = {}
    for j, k in enumerate(keys):
        cur = alphas[k]
        if 0 < j < len(keys) - 1 and keys[j + 1] - keys[j - 1] <= 4:
            prev_m = _nd.binary_dilation(alphas[keys[j - 1]] > 0.5, iterations=3)
            next_m = _nd.binary_dilation(alphas[keys[j + 1]] > 0.5, iterations=3)
            lone = (cur > 0.5) & ~prev_m & ~next_m
            if lone.any():
                lab, nl = _nd.label(lone)
                area = max(1, int((cur > 0.5).sum()))
                kill = np.zeros_like(lone)
                for i in range(1, nl + 1):
                    comp = lab == i
                    if comp.sum() < 0.03 * area:
                        kill |= comp
                if kill.any():
                    cur = np.where(_nd.binary_dilation(kill, iterations=2), 0.0, cur)
        cleaned[k] = cur
    alphas = cleaned
    # temporal smoothing (3-tap) to stop edge flicker
    sm = {}
    for j, k in enumerate(keys):
        nb = [alphas[keys[max(0, j - 1)]], alphas[k], alphas[keys[min(len(keys) - 1, j + 1)]]]
        avg = 0.25 * nb[0] + 0.5 * nb[1] + 0.25 * nb[2]
        # smoothing may only nudge the edge within a few px of THIS frame's own outline: neighbours'
        # outlines (where the garment was a moment ago) must never reveal background
        from scipy import ndimage
        cur = alphas[k]
        r = max(2, int(0.003 * max(cur.shape)))
        hi = ndimage.maximum_filter(cur, size=2 * r + 1)
        lo = ndimage.minimum_filter(cur, size=2 * r + 1)
        sm[k] = np.clip(avg, lo, hi)
        sm[k] = np.where(cur > 0.98, np.maximum(sm[k], lo), sm[k])  # keep solid interiors crisp
    # stable framing: constant scale; anchor = the collar (the real hanging point), smoothed over time
    boxes, anchors = {}, {}
    for k, a in sm.items():
        ys, xs = np.where(a > 0.5)
        if not len(xs):
            boxes[k], anchors[k] = (0, 0, work_w, work_h), (work_w / 2, 0)
            continue
        boxes[k] = (xs.min(), ys.min(), xs.max(), ys.max())
        band = ys < ys.min() + 0.06 * (ys.max() - ys.min())
        anchors[k] = (float(xs[band].mean()), float(ys.min()))
    hmed = np.median([b[3] - b[1] for b in boxes.values()])
    scale = (H * 0.62) / max(hmed, 1)
    base = G._background(bg)
    out = out_dir / f"hero_product_{path.stem}_turn.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf",
           "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
           "-crf", "16", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def key_pair(i):
        k0 = keys[keys <= i].max() if (keys <= i).any() else keys[0]
        k1 = keys[keys > k0].min() if (keys > k0).any() else k0
        return k0, k1

    def interp(d, i):
        k0, k1 = key_pair(i)
        u = 0.0 if k1 == k0 else (i - k0) / (k1 - k0)
        return [(1 - u) * a + u * b for a, b in zip(d[k0], d[k1])]

    def alpha_at(i):
        if i in sm:
            return sm[i]
        k0, k1 = key_pair(i)
        u = 0.0 if k1 == k0 else (i - k0) / (k1 - k0)
        a = sm[k0] if u < 0.05 else (sm[k1] if u > 0.95 else np.minimum(sm[k0], sm[k1]))
        n0, n1 = (sm[k0] > 0.5).sum(), (sm[k1] > 0.5).sum()
        if (a > 0.5).sum() < 0.85 * max(1, min(n0, n1)):  # fast motion: masks disagree -> nearest real mask
            a = sm[k0] if u < 0.5 else sm[k1]
        return a

    wrap = loops > 1
    anc = np.array([interp(anchors, x) for x in pos])
    bxs = np.array([interp(boxes, x) for x in pos])
    win = 21
    ax_s, ay_s = _smooth(anc[:, 0], win, wrap), _smooth(anc[:, 1], win, wrap)
    bl, br, bb_ = _smooth(bxs[:, 0], win, wrap), _smooth(bxs[:, 2], win, wrap), _smooth(bxs[:, 3], win, wrap)
    cache: dict = {}

    def layer(i):  # decontaminated, premultiplied garment layer of source frame i
        if i not in cache:
            rgb, a = refine_edge(src[i], alpha_at(i))
            cache.clear() if len(cache) > 4 else None
            cache[i] = (rgb.astype(np.float32) * a[..., None], a)
        return cache[i]

    frames_written = 0
    first_frames = []
    seam = rep["loop"]["seam_mismatch"]
    # a short crossfade hides a small seam; a big mismatch would ghost (two poses at once) -> one clean turn
    xf = int(min(8, round(seam * 8), len(pos) // 4)) if 0.3 < seam <= 0.9 else 0
    if seam > 0.9 and loops > 1:
        log("start and end of the turn differ too much for an invisible loop — delivering one clean turn")
        loops = 1
    for loop in range(max(1, loops)):
        for oi, x in enumerate(pos):
            # fractional source position: premultiplied blend of the two neighbouring frames (no judder,
            # and no wall colour bleeding in where only one frame has garment)
            i0 = int(np.floor(x))
            i1 = min(n_src - 1, i0 + 1)
            f = float(x - i0) if i1 != i0 else 0.0
            p0, a0 = layer(i0)
            pm, a = p0, a0
            if f > 0.02:
                p1, a1 = layer(i1)
                m0, m1 = a0 > 0.5, a1 > 0.5
                iou = (m0 & m1).sum() / max(1, (m0 | m1).sum())
                if iou > 0.93:  # outlines agree: blending smooths the speed without a double image
                    pm = (1 - f) * p0 + f * p1
                    a = (1 - f) * a0 + f * a1
                elif f >= 0.5:  # fast motion: a blend would ghost -> nearest real frame
                    pm, a = p1, a1
            rgb = np.clip(pm / np.maximum(a, 1e-4)[..., None], 0, 255).astype(np.uint8)
            g = Image.fromarray(rgb).convert("RGBA")
            g.putalpha(Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)))
            if volume > 0:
                g = G.add_volume(g, volume, neck=0.6)
            gw, gh = int(g.width * scale), int(g.height * scale)
            g = g.resize((gw, gh), Image.LANCZOS)
            frame = base.copy()
            bob = 6 * math.sin(2 * math.pi * (frames_written / FPS) / 3.0)
            ox = int(round(W / 2 - ax_s[oi] * scale))
            oy = int(round(H * 0.17 - ay_s[oi] * scale + bob))
            G._ground_shadow(frame, ox + bl[oi] * scale, ox + br[oi] * scale, oy + bb_[oi] * scale, 0, 0.2)
            frame.alpha_composite(g, (ox, oy))
            arr = np.array(frame.convert("RGB"))
            if loop == 0 and oi < max(3, xf):
                first_frames.append(arr)
            j = oi - (len(pos) - xf)
            if xf and j >= 0:  # crossfade the end of the loop into its first frames (hides an uneven seam)
                w_ = (j + 1) / (xf + 1)
                arr = ((1 - w_) * arr.astype(np.float32) + w_ * first_frames[j].astype(np.float32)).astype(np.uint8)
            proc.stdin.write(arr.tobytes())
            frames_written += 1
    proc.stdin.close()
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise EditError(f"turn render failed: {err[-600:]}")
    # stills: the most frontal (widest) frame as a shop image
    wid = {k: (b[2] - b[0]) for k, b in boxes.items()}
    kf = max(wid, key=wid.get)
    srgb, sa = refine_edge(src[kf], sm[kf])
    still = Image.fromarray(srgb).convert("RGBA")
    still.putalpha(Image.fromarray(np.clip(sa * 255, 0, 255).astype(np.uint8)))
    still = still.crop(still.getbbox())
    files = G.stills(G.add_volume(still, volume, 0.6), out_dir, path.stem + "_widest")
    sheet = out_dir / f"{path.stem}_turn_sheet.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-vf",
                    f"fps={8 / max(length, 0.5):.4f},scale=240:-2,tile=8x1", "-frames:v", "1", str(sheet)])
    return {"video": str(out), "frames": frames_written, "loop_seconds": round(length, 2), "retimed": retime,
            "seam_crossfade_frames": xf,
            "stills": [str(f) for f in files], "sheet": str(sheet), "model": model}


def make_turn(path: Path, out_dir: Path, analyze_only: bool = False, **kw) -> dict:
    rep = analyze_turn(path, out_dir)
    res = {"analysis": {k: v for k, v in rep.items() if not k.startswith("_")},
           "analysis_sheet": str(out_dir / "turn_analysis.jpg")}
    if analyze_only:
        return res
    if not rep["usable"]:
        log("analysis says the footage is weak — rendering anyway, see advice")
    res["render"] = render_turn(path, rep, out_dir, **kw)
    return res

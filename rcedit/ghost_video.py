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


def _prepare(path: Path, rep: dict, out_dir: Path, model: str, retime: bool | None, loops: int,
             all_frames: bool = False, pre: float = 0.0, post: float = 0.0,
             remove_hanger: bool = not G.KEEP_HANGER) -> dict:
    """Cut out, clean and frame the loop frames (cached). Shared by the loop and turntable renders."""
    p = str(path)
    info = probe(p)
    s_t, e_t = rep["loop"]["start"], rep["loop"]["end"]
    s_t = max(0.0, s_t - pre)
    e_t = min(info["duration"] - 0.1, e_t + post)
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
    need = list(range(n_src)) if all_frames else \
        sorted({int(np.floor(x)) for x in pos} | {min(n_src - 1, int(np.floor(x)) + 1) for x in pos})
    log(f"cutting out {len(need)} frames ({model}) ...")
    alphas, raw_area = {}, {}
    # cut-outs are cached on disk (slow to make; re-renders and tweaks reuse them)
    import hashlib
    st = path.stat()
    tag = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime}|{model}|{work_w}x{work_h}".encode()).hexdigest()[:12]
    cdir = out_dir / ".cache" / f"frames_{tag}"
    cdir.mkdir(parents=True, exist_ok=True)
    f0 = int(round(s_t * FPS))  # cache files are named by absolute frame number in the source video
    for k, i in enumerate(need):
        cf = cdir / f"{f0 + i:06d}.png"
        if cf.exists():
            raw = np.array(Image.open(cf), np.float32) / 255
        else:
            raw = G._rembg_alpha(Image.fromarray(src[i]), model)
            Image.fromarray(np.clip(raw * 255, 0, 255).astype(np.uint8)).save(cf)
        a_ = G.remove_hands(src[i], raw, hanger=remove_hanger)
        alphas[i] = G._remove_hanger(a_) if remove_hanger else a_
        raw_area[i] = float((raw > 0.5).sum())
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
            a = G.remove_hands(src[k], G._rembg_alpha(Image.fromarray(src[k]), "birefnet-general-lite"),
                               hanger=remove_hanger)
            a = G._remove_hanger(a) if remove_hanger else a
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
    return dict(src=src, n_src=n_src, pos=pos, length=length, retime=retime, sm=sm, keys=keys, boxes=boxes,
                anchors=anchors, scale=scale, work_w=work_w, work_h=work_h, raw_area=raw_area, s_t=s_t,
                Dd=_desc(_decode_rgb(p, FPS, DW)[int(s_t * FPS): int(s_t * FPS) + n_src]))


def render_turn(path: Path, rep: dict, out_dir: Path, bg: str = "white", loops: int = 2,
                model: str = "birefnet-general-lite", retime: bool | None = None, volume: float = 0.8,
                remove_hanger: bool = not G.KEEP_HANGER) -> dict:
    P = _prepare(path, rep, out_dir, model, retime, loops, remove_hanger=remove_hanger)
    src, n_src, pos, length, retime = P["src"], P["n_src"], P["pos"], P["length"], P["retime"]
    sm, keys, boxes, anchors, scale = P["sm"], P["keys"], P["boxes"], P["anchors"], P["scale"]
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
    style = kw.pop("style", "turntable")
    if style == "flip":
        kw = {k: v for k, v in kw.items() if k in ("bg", "front", "remove_hanger", "front_time", "back_time")}
        res["render"] = render_flip(path, rep, out_dir, **kw)
        return res
    if style == "turntable" and kw.get("photo_front") and kw.get("photo_back"):
        kw = {k: v for k, v in kw.items() if k in ("bg", "model", "volume", "hold", "turn", "photo_front",
                                                  "photo_back", "tone", "remove_hanger")}
        res["render"] = render_spin(path, rep, out_dir, **kw)
    elif style == "turntable":
        kw = {k: v for k, v in kw.items() if k in ("bg", "model", "volume", "hold", "turn", "front", "back",
                                                  "photo_front", "photo_back", "remove_hanger")}
        res["render"] = render_turntable(path, rep, out_dir, **kw)
    else:
        kw = {k: v for k, v in kw.items() if k in ("bg", "model", "volume", "loops", "retime", "remove_hanger")}
        res["render"] = render_turn(path, rep, out_dir, **kw)
    return res


# ------------------------------------------------------------------ turntable style (product-page spin)
def _ease(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)  # smootherstep: gentle start/stop, steady through the sides


def _pick_hold(P: dict, lo: float, hi: float) -> int:
    """Cleanest, most open view between frame indices lo..hi. A hold freezes the frame for over a second,
    so every flaw shows: prefer frames where nothing had to be removed (no hand over the fabric), the garment
    is fully inside the original video frame, and the outline is smooth (no bites from a removed hanger)."""
    from scipy import ndimage
    keys = [k for k in P["keys"] if lo <= k <= hi] or list(P["keys"])
    wid = {k: P["boxes"][k][2] - P["boxes"][k][0] for k in keys}
    wmax = max(wid.values())
    best, best_s = keys[0], -1e9
    for k in keys:
        if wid[k] < 0.85 * wmax:
            continue
        m = P["sm"][k] > 0.5
        if not m.any():
            continue
        kept = float(m.sum()) / max(1.0, P["raw_area"].get(k, 1.0))
        edge = bool(m[:, :3].any() or m[:, -3:].any() or m[-3:].any())
        r = max(3, int(0.012 * max(m.shape)))
        closed = ndimage.binary_closing(np.pad(m, r), iterations=r)[r:-r, r:-r]
        smooth = float(m.sum()) / max(1.0, float(closed.sum()))  # 1.0 = no bites or notches
        g = P["src"][k].astype(np.float32).mean(-1)
        lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
        sharp = float(lap[m[1:-1, 1:-1]].mean())
        score = (30.0 * (min(kept, 1.0) - 1.0) + 40.0 * (smooth - 1.0) - (4.0 if edge else 0.0)
                 + 1.0 * wid[k] / wmax + 0.02 * sharp)
        if score > best_s:
            best, best_s = k, score
    return int(best)


def _color_transfer(v_rgb: np.ndarray, v_mask: np.ndarray, p_rgb: np.ndarray, p_mask: np.ndarray):
    """Per-channel gain/offset that maps the video's garment colours onto the photo's (one consistent look)."""
    v = v_rgb[v_mask].astype(np.float32)
    q = p_rgb[p_mask].astype(np.float32)
    mv, sv = v.mean(0), v.std(0) + 1e-3
    mq, sq = q.mean(0), q.std(0) + 1e-3
    gain = np.clip(sq / sv, 0.7, 1.4)
    return gain, mq - gain * mv


def _photo_layer(png: Path) -> Image.Image:
    im = Image.open(png).convert("RGBA")
    return im.crop(im.getbbox())


def render_turntable(path: Path, rep: dict, out_dir: Path, bg: str = "white", model: str = "birefnet-general-lite",
                     hold: float = 1.2, turn: float = 1.8, volume: float = 0.8, sway: float = 5.0,
                     front: float | None = None, back: float | None = None,
                     photo_front: Path | None = None, photo_back: Path | None = None,
                     remove_hanger: bool = not G.KEEP_HANGER) -> dict:
    """Front hold -> real turn to the back -> back hold -> real turn to the front -> front hold.
    Holds use the cleanest real frame with a gentle 2.5D sway (like the photo turntable); the turns play the
    real video frames, so the side views are the garment's true sides."""
    # look a little before and after the detected turn for the cleanest, most frontal hold frames
    info = probe(str(path))
    pre = min(1.0, rep["loop"]["start"])
    post = min(0.5, max(0.0, info["duration"] - 0.6 - rep["loop"]["end"]))
    P = _prepare(path, rep, out_dir, model, True, 1, all_frames=True, pre=pre, post=post,
                 remove_hanger=remove_hanger)
    src, n, sm, boxes, anchors, scale = P["src"], P["n_src"], P["sm"], P["boxes"], P["anchors"], P["scale"]
    keys = np.array(P["keys"])
    half = max(max(anchors[k][0] - boxes[k][0], boxes[k][2] - anchors[k][0]) for k in boxes)
    scale = min(scale, 0.44 * W / max(half, 1))
    L = rep["loop"]["length"] * FPS
    a0 = pre * FPS
    fa = int((front - P["s_t"]) * FPS) if front is not None else _pick_hold(P, 0, a0 + 0.6 * FPS)
    fb = int((back - P["s_t"]) * FPS) if back is not None else _pick_hold(P, a0 + 0.35 * L, a0 + 0.65 * L)
    fc = _pick_hold(P, a0 + L - 0.6 * FPS, n - 1)
    fa, fb, fc = (int(keys[np.argmin(np.abs(keys - x))]) for x in (fa, fb, fc))
    log(f"turntable holds at video time: front {P['s_t'] + fa / FPS:.2f}s, back {P['s_t'] + fb / FPS:.2f}s, "
        f"front {P['s_t'] + fc / FPS:.2f}s")
    # visual progress curve over the loop -> constant visible turning speed between the holds
    D = P["Dd"]
    steps = np.array([_dist(D[i], D[i + 1]) for i in range(len(D) - 1)])
    k = 9
    steps = np.convolve(np.pad(steps, k // 2, mode="edge"), np.ones(k) / k, mode="valid") + 1e-6
    prog = np.concatenate([[0], np.cumsum(steps)])

    def seg_positions(a, b, nfr):
        u = _ease(np.linspace(0, 1, nfr, endpoint=False) + 0.5 / nfr)
        target = prog[a] + (prog[b] - prog[a]) * u
        return np.interp(target, prog, np.arange(prog.size))

    nh, nt = int(round(hold * FPS)), int(round(turn * FPS))
    timeline = ([("hold", fa, j / max(1, nh)) for j in range(nh)] +
                [("play", x, 0) for x in seg_positions(fa, fb, nt)] +
                [("hold", fb, j / max(1, nh)) for j in range(nh)] +
                [("play", x, 0) for x in seg_positions(fb, fc, nt)] +
                [("hold", fc, j / max(1, nh)) for j in range(nh)])
    base = G._background(bg)
    out = out_dir / f"hero_product_{path.stem}_turntable.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf",
           "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
           "-crf", "15", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    cache: dict = {}

    def layer(i):  # premultiplied, decontaminated garment layer of source frame i
        i = int(keys[np.argmin(np.abs(keys - i))])
        if i not in cache:
            rgb, a = refine_edge(src[i], sm[i])
            if len(cache) > 6:
                cache.pop(next(iter(cache)))
            cache[i] = (rgb.astype(np.float32) * a[..., None], a, i)
        return cache[i]

    def compose(x):
        """Garment RGBA at fractional source position x, with real motion blur when the turn is fast."""
        i0 = int(np.floor(x))
        f = x - i0
        p0, a0, _ = layer(i0)
        pm, a = p0, a0
        if f > 0.02 and i0 + 1 < n:
            p1, a1, _ = layer(i0 + 1)
            pm, a = (1 - f) * p0 + f * p1, (1 - f) * a0 + f * a1
        rgb = np.clip(pm / np.maximum(a, 1e-4)[..., None], 0, 255).astype(np.uint8)
        g = Image.fromarray(rgb).convert("RGBA")
        g.putalpha(Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)))
        return g

    # smooth anchor/box tracks along the output timeline (no wobble), holds keep their frame's values
    xs = np.array([t[1] for t in timeline], float)

    def track(d, idx):
        return np.array([np.interp(xs, keys, [d[kk][idx] for kk in keys])]).ravel()
    ax, ay = _smooth(track(anchors, 0), 15), _smooth(track(anchors, 1), 15)
    bl, br, bt = _smooth(track(boxes, 0), 15), _smooth(track(boxes, 2), 15), _smooth(track(boxes, 3), 15)
    # ---- optional photo holds (sharp, hands-free stills of the same garment) + colour consistency
    photos = {}
    for key, ph in (("front", photo_front), ("back", photo_back)):
        if ph is None:
            continue
        ph = Path(ph)
        if ph.suffix.lower() == ".png" and Image.open(ph).mode == "RGBA":
            img = _photo_layer(ph)  # already a floating-garment cut-out (./rc ghost)
        else:
            img = G.add_volume(G.cutout(ph, remove_hanger=remove_hanger), volume * 1.25, 1.0)
        al = np.array(img.getchannel("A")) > 128
        ys_, xs_ = np.where(al)
        band = ys_ < ys_.min() + 0.06 * (ys_.max() - ys_.min())
        photos[key] = {"img": img, "anchor": (float(xs_[band].mean()), float(ys_.min())),
                       "h": float(ys_.max() - ys_.min())}
    transfer = {}
    for key, k in (("front", fa), ("back", fb)):
        if key in photos:
            pim = np.array(photos[key]["img"])
            transfer[key] = _color_transfer(src[k], sm[k] > 0.5, pim[..., :3], pim[..., 3] > 128)
    if photos:
        log(f"photo holds: {', '.join(photos)} — video colours matched to the photos")

    def recolor(g: Image.Image, w_back: float) -> Image.Image:
        if not transfer:
            return g
        tf = transfer.get("front", transfer.get("back"))
        tb = transfer.get("back", tf)
        gain = (1 - w_back) * tf[0] + w_back * tb[0]
        off = (1 - w_back) * tf[1] + w_back * tb[1]
        arr = np.array(g, np.float32)
        arr[..., :3] = np.clip(arr[..., :3] * gain + off, 0, 255)
        return Image.fromarray(arr.astype(np.uint8), "RGBA")

    def hold_frame(oi, x, u, which):
        t = oi / FPS
        bob = 7 * math.sin(2 * math.pi * t / 3.2)
        frame = base.copy()
        yaw = sway * math.sin(math.pi * u) * math.sin(2 * math.pi * u)  # breathes, 0 at both ends
        roll = 0.6 * math.sin(math.pi * u)
        if which in photos:
            ph = photos[which]
            ps = (boxes[int(x)][3] - boxes[int(x)][1]) * scale / max(ph["h"], 1)
            img, (pax, pay) = ph["img"], ph["anchor"]
            cx = W / 2 + (img.width / 2 - pax) * ps
            cy = H * 0.17 + bob + (img.height / 2 - pay) * ps
            l, r, btm = G.project(G._drop_shadow(img), yaw, roll, ps, cx, cy, frame)
            G._ground_shadow(frame, l + 60 * ps, r - 60 * ps, btm - 60 * ps, 0, 0.2)
            return frame
        key = ("v", x)
        if key not in hold_cache:
            g = compose(x)
            if volume > 0:
                g = G.add_volume(g, volume, neck=0.6)
            bb = g.getbbox()
            hold_cache[key] = (g.crop(bb), bb)
        g, bb = hold_cache[key]
        cx = W / 2 + ((bb[0] + bb[2]) / 2 - ax[oi]) * scale
        cy = H * 0.17 + bob + ((bb[1] + bb[3]) / 2 - ay[oi]) * scale
        l, r, btm = G.project(G._drop_shadow(g), yaw, roll, scale, cx, cy, frame)
        G._ground_shadow(frame, l + 60 * scale, r - 60 * scale, btm - 60 * scale, 0, 0.2)
        return frame

    def play_frame(oi, x, speed, w_back):
        t = oi / FPS
        bob = 7 * math.sin(2 * math.pi * t / 3.2)
        frame = base.copy()
        subs = [x] if speed < 1.2 else [x - speed / 3, x, x + speed / 3]
        gs = [compose(float(np.clip(sx, 0, n - 1))) for sx in subs]
        if len(gs) > 1:  # real motion blur: premultiplied average of neighbouring real frames
            arrs = [np.array(gg, np.float32) for gg in gs]
            al = sum(aa[..., 3:4] for aa in arrs) / len(arrs)
            col = sum(aa[..., :3] * aa[..., 3:4] for aa in arrs) / len(arrs) / np.maximum(al, 1e-3)
            g = Image.fromarray(np.clip(np.concatenate([col, al], -1), 0, 255).astype(np.uint8), "RGBA")
        else:
            g = gs[0]
        g = recolor(g, w_back)
        if volume > 0:
            g = G.add_volume(g, volume, neck=0.6)
        g = G._drop_shadow(g)
        g = g.resize((int(g.width * scale), int(g.height * scale)), Image.LANCZOS)
        ox = int(round(W / 2 - ax[oi] * scale - 60 * scale))
        oy = int(round(H * 0.17 - ay[oi] * scale + bob - 60 * scale))
        G._ground_shadow(frame, ox + (bl[oi] + 60) * scale, ox + (br[oi] + 60) * scale,
                         oy + (bt[oi] + 60) * scale, 0, 0.2)
        frame.alpha_composite(g, (ox, oy))
        return frame

    hold_cache: dict = {}
    xf = 8 if photos else 0  # dissolve between photo hold and video turn while the turn is still slow
    seg_of = []  # which hold each hold-frame shows
    order_holds = ["front", "back", "front"]
    hi = -1
    prev_kind = None
    for kind, x, u in timeline:
        if kind == "hold" and prev_kind != "hold":
            hi += 1
        seg_of.append(order_holds[min(hi, 2)] if kind == "hold" else None)
        prev_kind = kind
    prev_x = xs[0]
    turn_idx = -1
    for oi, (kind, x, u) in enumerate(timeline):
        if kind == "hold":
            frame = hold_frame(oi, x, u, seg_of[oi])
        else:
            if oi == 0 or timeline[oi - 1][0] == "hold":
                turn_idx += 1
                j0 = oi
            j = oi - j0
            # colour blend weight: 0 = front look, 1 = back look
            frac = j / max(1, nt - 1)
            w_back = frac if turn_idx == 0 else 1 - frac
            frame = play_frame(oi, x, abs(x - prev_x), w_back)
            if xf:
                if j < xf:  # dissolve from the previous photo hold (its end pose)
                    prev_hold = order_holds[turn_idx]
                    hf = hold_frame(oi, timeline[j0 - 1][1], 1.0, prev_hold)
                    wv = (j + 1) / (xf + 1)
                    frame = Image.blend(hf.convert("RGB"), frame.convert("RGB"), wv).convert("RGBA")
                k_end = nt - 1 - j
                if k_end < xf:  # dissolve into the next photo hold (its start pose)
                    next_hold = order_holds[turn_idx + 1]
                    hf = hold_frame(oi, timeline[j0 + nt][1], 0.0, next_hold)
                    wv = (k_end + 1) / (xf + 1)
                    frame = Image.blend(hf.convert("RGB"), frame.convert("RGB"), wv).convert("RGBA")
        prev_x = x
        proc.stdin.write(np.array(frame.convert("RGB")).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise EditError(f"turntable render failed: {err[-600:]}")
    sheet = out_dir / f"{path.stem}_turntable_sheet.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-vf",
                    f"fps={10 / (len(timeline) / FPS):.4f},scale=216:-2,tile=10x1", "-frames:v", "1", str(sheet)])
    return {"video": str(out), "frames": len(timeline), "seconds": round(len(timeline) / FPS, 2),
            "holds_video_time": [round(P["s_t"] + x / FPS, 2) for x in (fa, fb, fc)], "sheet": str(sheet)}


# ------------------------------------------------------------------ hybrid spin: photo turntable + real sides
def _spin_profile(u: np.ndarray) -> np.ndarray:
    """0..1 -> 0..180°: accelerate to 45° in 1/3, constant speed 45°→135° (the real sides) in 1/3,
    decelerate to 180° in 1/3. Speed is continuous everywhere (no jolt at the photo/video switch)."""
    u = np.clip(u, 0, 1)
    return np.where(u < 1 / 3, 45 * (3 * u) ** 2,
                    np.where(u < 2 / 3, 45 + 270 * (u - 1 / 3),
                             180 - 45 * (3 * (1 - u)) ** 2))


def render_spin(path: Path, rep: dict, out_dir: Path, photo_front: Path, photo_back: Path, bg: str = "white",
                model: str = "birefnet-general-lite", hold: float = 1.2, turn: float = 1.8, volume: float = 0.8,
                sway: float = 5.0, tone: str = "video", remove_hanger: bool = not G.KEEP_HANGER) -> dict:
    """The photo-turntable look (clean, sharp stills, gentle sway, eased spin) with the garment's REAL side
    views from the video between 45° and 135° — where a flat photo would look like cardboard.
    tone='video' matches the photos to the video's (unedited) colours; tone='photo' does the opposite."""
    info = probe(str(path))
    pre = min(1.0, rep["loop"]["start"])
    post = min(0.5, max(0.0, info["duration"] - 0.6 - rep["loop"]["end"]))
    P = _prepare(path, rep, out_dir, model, True, 1, all_frames=True, pre=pre, post=post,
                 remove_hanger=remove_hanger)
    src, n, sm, boxes, anchors = P["src"], P["n_src"], P["sm"], P["boxes"], P["anchors"]
    keys = np.array(P["keys"])
    L, a0 = rep["loop"]["length"] * FPS, pre * FPS
    fa = _pick_hold(P, 0, a0 + 0.6 * FPS)
    fb = _pick_hold(P, a0 + 0.35 * L, a0 + 0.65 * L)
    fc = _pick_hold(P, a0 + L - 0.6 * FPS, n - 1)
    D = P["Dd"]
    steps = np.array([_dist(D[i], D[i + 1]) for i in range(len(D) - 1)])
    steps = np.convolve(np.pad(steps, 4, mode="edge"), np.ones(9) / 9, mode="valid") + 1e-6
    prog = np.concatenate([[0], np.cumsum(steps)])

    def video_pos(theta):  # source frame showing the garment at angle theta (0..360)
        if theta <= 180:
            a, b, f = fa, fb, theta / 180
        else:
            a, b, f = fb, fc, (theta - 180) / 180
        return float(np.interp(prog[a] + f * (prog[b] - prog[a]), prog, np.arange(prog.size)))

    # ---- photos (cut-outs), tone-matched
    def load(ph):
        ph = Path(ph)
        if ph.suffix.lower() == ".png" and Image.open(ph).mode == "RGBA":
            return _photo_layer(ph)
        return G.add_volume(G.cutout(ph, remove_hanger=remove_hanger), volume * 1.25, 1.0)
    phot = {"front": load(photo_front), "back": load(photo_back)}
    for key, k in (("front", fa), ("back", fb)):
        im = np.array(phot[key]).astype(np.float32)
        pm = im[..., 3] > 128
        if tone == "video":
            gain, off = _color_transfer(im[..., :3].astype(np.uint8), pm, src[k], sm[k] > 0.5)
            im[..., :3] = np.clip(im[..., :3] * gain + off, 0, 255)
            phot[key] = Image.fromarray(im.astype(np.uint8), "RGBA")
    vt = {}
    if tone == "photo":
        for key, k in (("front", fa), ("back", fb)):
            pim = np.array(phot[key])
            vt[key] = _color_transfer(src[k], sm[k] > 0.5, pim[..., :3], pim[..., 3] > 128)

    def ph_anchor(img):
        al = np.array(img.getchannel("A")) > 128
        ys_, xs_ = np.where(al)
        band = ys_ < ys_.min() + 0.06 * (ys_.max() - ys_.min())
        return float(xs_[band].mean()), float(ys_.min()), float(ys_.max() - ys_.min())

    pa = {k: ph_anchor(v) for k, v in phot.items()}
    # ---- common size: garment height ~60% of the frame, never wider than the frame
    target_h = 0.60 * H
    ps = {k: target_h / pa[k][2] for k in phot}
    for k in phot:
        ps[k] = min(ps[k], 0.88 * W / phot[k].width)
    # video frames are scaled so the garment is exactly as tall on screen as in the photos (no size jump at
    # the photo/video switch); width is checked only on the side frames that are actually shown
    used = sorted({int(keys[np.argmin(np.abs(keys - video_pos(th)))])
                   for th in list(np.linspace(45, 135, 24)) + list(np.linspace(225, 315, 24))})
    vh = np.median([boxes[k][3] - boxes[k][1] for k in used])
    photo_h_screen = np.mean([pa[k][2] * ps[k] for k in phot])
    vs = photo_h_screen / vh
    half = max(max(anchors[k][0] - boxes[k][0], boxes[k][2] - anchors[k][0]) for k in used)
    vs = min(vs, 0.47 * W / half)
    # ---- rotation direction: make the photo's perspective turn the same way the garment really turns
    j = int(np.clip(np.interp(prog[fa] + 0.17 * (prog[fb] - prog[fa]), prog, np.arange(prog.size)), 0, n - 1))
    jk = int(keys[np.argmin(np.abs(keys - j))])
    left = anchors[jk][0] - boxes[jk][0]
    right = boxes[jk][2] - anchors[jk][0]
    direction = 1.0 if left >= right else -1.0  # project(): +yaw brings the left half nearer (wider)
    base = G._background(bg)
    out = out_dir / f"hero_product_{path.stem}_spin.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf",
           "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
           "-crf", "15", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    lay_cache: dict = {}

    def vlayer(i):
        i = int(keys[np.argmin(np.abs(keys - i))])
        if i not in lay_cache:
            rgb, a = refine_edge(src[i], sm[i])
            if len(lay_cache) > 8:
                lay_cache.pop(next(iter(lay_cache)))
            lay_cache[i] = (rgb.astype(np.float32) * a[..., None], a)
        return lay_cache[i]

    def video_rgba(x, theta):
        i0 = int(np.floor(x))
        f = x - i0
        p0, a0_ = vlayer(i0)
        pm, a = p0, a0_
        if f > 0.02 and i0 + 1 < n:
            p1, a1 = vlayer(i0 + 1)
            pm, a = (1 - f) * p0 + f * p1, (1 - f) * a0_ + f * a1
        rgb = np.clip(pm / np.maximum(a, 1e-4)[..., None], 0, 255)
        if vt:
            wb = np.clip(1 - abs(((theta % 360) - 180) / 180), 0, 1)  # 0 at front, 1 at back
            gain = (1 - wb) * vt["front"][0] + wb * vt["back"][0]
            off = (1 - wb) * vt["front"][1] + wb * vt["back"][1]
            rgb = np.clip(rgb * gain + off, 0, 255)
        g = Image.fromarray(np.dstack([rgb, a * 255]).astype(np.uint8), "RGBA")
        return G.add_volume(g, volume, neck=0.6) if volume > 0 else g

    def draw(theta, bob, roll, canvas):
        """Garment at angle theta (degrees, 0 = front, 180 = back) onto canvas."""
        th = theta % 360
        if th <= 45 or th >= 315 or 135 <= th <= 225:
            key = "front" if (th <= 45 or th >= 315) else "back"
            yaw = (th if th <= 180 else th - 360) if key == "front" else th - 180
            img, (pax, pay, _) = phot[key], pa[key]
            s_ = ps[key]
            cx = W / 2 + (img.width / 2 - pax) * s_
            cy = H * 0.17 + bob + (img.height / 2 - pay) * s_
            l, r, btm = G.project(G._drop_shadow(img), direction * yaw, roll, s_, cx, cy, canvas)
            G._ground_shadow(canvas, l + 60 * s_, r - 60 * s_, btm - 60 * s_, 0, 0.2)
        else:
            x = video_pos(theta if theta <= 360 else theta - 360)
            xk = int(keys[np.argmin(np.abs(keys - x))])
            g = G._drop_shadow(video_rgba(x, theta))
            g = g.resize((int(g.width * vs), int(g.height * vs)), Image.LANCZOS)
            ax_, ay_ = anchors[xk]
            ox = int(round(W / 2 - ax_ * vs - 60 * vs))
            oy = int(round(H * 0.17 - ay_ * vs + bob - 60 * vs))
            bb = boxes[xk]
            G._ground_shadow(canvas, ox + (bb[0] + 60) * vs, ox + (bb[2] + 60) * vs, oy + (bb[3] + 60) * vs, 0, 0.2)
            canvas.alpha_composite(g, (ox, oy))

    nh, nt = int(round(hold * FPS)), int(round(turn * FPS))
    plan = ([("hold", 0.0, k / nh) for k in range(nh)] +
            [("turn", float(t), 0) for t in _spin_profile((np.arange(nt) + 0.5) / nt)] +
            [("hold", 180.0, k / nh) for k in range(nh)] +
            [("turn", 180.0 + float(t), 0) for t in _spin_profile((np.arange(nt) + 0.5) / nt)] +
            [("hold", 360.0, k / nh) for k in range(nh)])
    prev = 0.0
    for oi, (kind, theta, u) in enumerate(plan):
        t = oi / FPS
        bob = 7 * math.sin(2 * math.pi * t / 3.2)
        frame = base.copy()
        if kind == "hold":
            sway_yaw = sway * math.sin(math.pi * u) * math.sin(2 * math.pi * u)
            draw(theta + sway_yaw, bob, 0.6 * math.sin(math.pi * u), frame)
        else:
            speed = abs(theta - prev)
            if speed > 2.5:  # motion blur: average sub-angles (mixes photo and real frame right at a switch)
                subs = [theta - speed / 3, theta, theta + speed / 3]
                acc = np.zeros((H, W, 3), np.float32)
                for sth in subs:
                    fr = base.copy()
                    draw(sth, bob, 0.0, fr)
                    acc += np.array(fr.convert("RGB"), np.float32)
                frame = Image.fromarray((acc / len(subs)).astype(np.uint8)).convert("RGBA")
            else:
                draw(theta, bob, 0.0, frame)
        prev = theta
        proc.stdin.write(np.array(frame.convert("RGB")).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise EditError(f"spin render failed: {err[-600:]}")
    sheet = out_dir / f"{path.stem}_spin_sheet.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-vf",
                    f"fps={10 / (len(plan) / FPS):.4f},scale=216:-2,tile=10x1", "-frames:v", "1", str(sheet)])
    return {"video": str(out), "seconds": round(len(plan) / FPS, 2), "direction": direction, "tone": tone,
            "video_reference_frames": [round(P["s_t"] + x / FPS, 2) for x in (fa, fb, fc)], "sheet": str(sheet)}


# ------------------------------------------------------------------ flip: best front/back frames -> photo turntable
def pick_faces(path: Path, rep: dict, out_dir: Path, fps: float = 10.0,
               times: tuple | None = None) -> dict:
    """Find the cleanest frame of each face (front/back) in a turning video. Faces are separated by the side
    views (silhouette width dips); within each face the frame that is wide, has nothing removed (no hand over
    the fabric), sits inside the video frame, is sharp and has a smooth outline wins."""
    from scipy import ndimage
    info = probe(str(path))
    if times:  # chosen by hand (--front-time/--back-time): skip the scan
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for key, t in zip(("a", "b"), times):
            f = out_dir / f"{path.stem}_face_{key}_{t:.2f}s.png"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                            str(f)], check=True)
            files[key] = f
        return {"face_a": str(files["a"]), "face_a_time": times[0], "face_b": str(files["b"]),
                "face_b_time": times[1], "side_views": [], "sheet": ""}
    w = 540
    h = int(round(w * info["height"] / info["width"] / 2)) * 2
    frames = read_frames(str(path), fps, w, h, 0.0, info["duration"] - 0.3)
    n = len(frames)
    log(f"scanning {n} frames for the cleanest front and back ...")
    stats = []
    for i, fr in enumerate(frames):
        raw = G._rembg_alpha(Image.fromarray(fr), "isnet-general-use")
        a = G.remove_hands(fr, raw)
        m = a > 0.5
        if m.sum() < 0.02 * m.size:
            stats.append(None)
            continue
        ys, xs = np.where(m)
        kept = float(m.sum()) / max(1.0, float((raw > 0.5).sum()))
        edge = bool(m[:, :2].any() or m[:, -2:].any() or m[-2:].any())
        r = max(3, int(0.012 * max(m.shape)))
        closed = ndimage.binary_closing(np.pad(m, r), iterations=r)[r:-r, r:-r]
        smooth = float(m.sum()) / max(1.0, float(closed.sum()))
        g = fr.astype(np.float32).mean(-1)
        lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
        sharp = float(lap[m[1:-1, 1:-1]].mean())
        small = np.array(Image.fromarray((fr * m[..., None]).astype(np.uint8)).resize((48, 80)), np.float32)
        stats.append({"i": i, "t": i / fps, "width": (xs.max() - xs.min()) / w, "kept": kept, "edge": edge,
                      "smooth": smooth, "sharp": sharp, "desc": small})
        if i % 30 == 0:
            log(f"  {i}/{n}")
    valid = [s for s in stats if s]
    wid = np.array([s["width"] if s else 0 for s in stats])
    ws = np.convolve(np.pad(wid, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    # side views: local minima well below the neighbouring maxima
    dips = [i for i in range(1, n - 1) if ws[i] <= ws[i - 1] and ws[i] < ws[i + 1]
            and ws[i] < 0.75 * ws[max(0, i - int(fps)): i + int(fps) + 1].max()]
    bounds = [0] + dips + [n]
    segs = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 3]

    def best_in(a, b):
        cand = [s for s in stats[a:b] if s and s["width"] >= 0.85 * max(x["width"] for x in stats[a:b] if x)]
        def score(s):
            return (30 * (min(s["kept"], 1) - 1) + 40 * (s["smooth"] - 1) - (4 if s["edge"] else 0)
                    + s["width"] / wid.max() + 0.02 * s["sharp"])
        return max(cand, key=score) if cand else None

    reps = [(si, best_in(a, b)) for si, (a, b) in enumerate(segs)]
    reps = [(si, r) for si, r in reps if r]
    if len(reps) < 2:
        raise EditError("could not find both faces — film at least one full turn")
    # the face changes at every side view, so segments alternate A, B, A, B... (appearance is NOT reliable:
    # many garments carry the same print/colour on both sides)
    face_a = [r for si, r in reps if si % 2 == 0]
    face_b = [r for si, r in reps if si % 2 == 1]
    if not face_a or not face_b:
        raise EditError("could not separate front and back — film at least one full turn")

    def pick(group):
        return max(group, key=lambda s: 30 * (min(s["kept"], 1) - 1) + 40 * (s["smooth"] - 1)
                   - (12 if s["edge"] else 0) + s["width"] / wid.max() + 0.02 * s["sharp"])
    A, B = pick(face_a), pick(face_b)
    # full-resolution stills of the two chosen frames
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, s in (("a", A), ("b", B)):
        f = out_dir / f"{path.stem}_face_{key}_{s['t']:.2f}s.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s['t']:.3f}", "-i", str(path), "-frames:v", "1",
                        str(f)], check=True)
        files[key] = f
    sheet = out_dir / f"{path.stem}_faces.jpg"
    ims = [Image.open(files[k]).convert("RGB") for k in ("a", "b")]
    ims = [im.resize((int(im.width * 640 / im.height), 640)) for im in ims]
    sh = Image.new("RGB", (sum(im.width for im in ims) + 10, 640), (20, 20, 20))
    sh.paste(ims[0], (0, 0))
    sh.paste(ims[1], (ims[0].width + 10, 0))
    sh.save(sheet, quality=88)
    return {"face_a": str(files["a"]), "face_a_time": round(A["t"], 2), "face_b": str(files["b"]),
            "face_b_time": round(B["t"], 2), "side_views": [round(i / fps, 2) for i in dips], "sheet": str(sheet)}


def render_flip(path: Path, rep: dict, out_dir: Path, bg: str = "white", dur: float = 6.0,
                front: str = "a", fast: bool = False, remove_hanger: bool = not G.KEEP_HANGER,
                front_time: float | None = None, back_time: float | None = None) -> dict:
    """The photo-turntable look (front hold -> quick flip -> back hold -> flip -> front) made from the cleanest
    front and back frames of a turning video. front='a'|'b' chooses which detected face is the front."""
    times = (front_time, back_time) if front_time is not None and back_time is not None else None
    faces = pick_faces(path, rep, out_dir, times=times)
    if times:
        front = "a"
    f_png, b_png = (faces["face_a"], faces["face_b"]) if front == "a" else (faces["face_b"], faces["face_a"])
    r = G.make_ghost(Path(f_png), Path(b_png), out_dir, motion="turntable", dur=dur, bg=bg,
                     keep_hanger=not remove_hanger, fast=fast)
    r["faces"] = faces
    return r

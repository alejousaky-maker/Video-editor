"""Footage analysis + reference-video style profiling.

Footage: sharpness, motion, exposure, in-shot cuts, best windows, subject box (for safe 9:16 framing)
and dominant garment colours (for the colour-fidelity QA check).

Reference: shot list, pacing curve, hook timing, camera-motion classes, colour/grain/VHS look,
text-overlay activity, music tempo and cut-on-beat ratio -> a reusable style profile + contact sheet.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import audio as A
from .util import (dump_json, font, log, media_kind, probe, read_frames, srgb_to_lab)

AW = 160  # analysis width


# ------------------------------------------------------------------ primitives
def sharpness(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def hist_rgb(rgb: np.ndarray, bins: int = 8) -> np.ndarray:
    q = (rgb // (256 // bins)).astype(np.int32)
    idx = q[..., 0] * bins * bins + q[..., 1] * bins + q[..., 2]
    h = np.bincount(idx.ravel(), minlength=bins ** 3).astype(np.float32)
    return h / h.sum()


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Global translation between two gray frames by phase correlation; returns dx, dy, peak."""
    wy = np.hanning(a.shape[0])[:, None]
    wx = np.hanning(a.shape[1])[None, :]
    A_ = np.fft.fft2((a - a.mean()) * wy * wx)
    B_ = np.fft.fft2((b - b.mean()) * wy * wx)
    R = A_ * np.conj(B_)
    R /= np.abs(R) + 1e-9
    r = np.abs(np.fft.ifft2(R))
    py, px = np.unravel_index(np.argmax(r), r.shape)
    if py > a.shape[0] // 2:
        py -= a.shape[0]
    if px > a.shape[1] // 2:
        px -= a.shape[1]
    return float(px), float(py), float(r.max())


def chroma_offset(rgb: np.ndarray, max_px: int = 8) -> float:
    """Horizontal R-vs-B misregistration in px (VHS colour fringing), by gradient correlation."""
    gr = np.diff(rgb[:, max_px:-max_px, 0], axis=1).ravel()
    best, best_c = 0, -1.0
    for d in range(-max_px, max_px + 1):
        gb = np.diff(np.roll(rgb[..., 2], d, axis=1)[:, max_px:-max_px], axis=1).ravel()
        c = float(np.corrcoef(gr, gb)[0, 1]) if gr.std() > 0 and gb.std() > 0 else 0.0
        if c > best_c:
            best, best_c = d, c
    return float(abs(best))


def zoom_rate(a: np.ndarray, b: np.ndarray) -> float:
    """Best relative scale (b vs a) among small zoom steps; >0 = push in."""
    h, w = a.shape
    best, best_s = 1e18, 0.0
    for s in (-0.03, -0.015, 0.0, 0.015, 0.03):
        sc = 1 + abs(s)
        ch, cw = int(h / sc), int(w / sc)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        src, dst = (a, b) if s > 0 else (b, a)
        crop = src[y0:y0 + ch, x0:x0 + cw]
        up = np.array(Image.fromarray(crop.astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32)
        err = np.abs(up[8:-8, 8:-8] - dst[8:-8, 8:-8]).mean()
        if err < best - 1e-6:
            best, best_s = err, s
    return best_s


def kmeans_colors(px: np.ndarray, k: int = 5, iters: int = 12, seed: int = 0) -> list[dict]:
    px = px.reshape(-1, 3).astype(np.float32)
    if px.shape[0] > 20000:
        px = px[np.random.default_rng(seed).choice(px.shape[0], 20000, replace=False)]
    rng = np.random.default_rng(seed)
    c = px[rng.choice(px.shape[0], k, replace=False)]
    for _ in range(iters):
        d = ((px[:, None, :] - c[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            m = px[lab == j]
            if len(m):
                c[j] = m.mean(0)
    counts = np.bincount(lab, minlength=k) / len(lab)
    order = np.argsort(-counts)
    return [{"hex": "#%02x%02x%02x" % tuple(int(v) for v in c[j]), "share": round(float(counts[j]), 3),
             "lab": [round(float(x), 1) for x in srgb_to_lab(c[j])]} for j in order]


def subject_box(rgb: np.ndarray) -> tuple[list, np.ndarray]:
    """Foreground box vs. the border colour (works for flat-lays, hangers, seamless backdrops).
    Returns normalised [x0,y0,x1,y1] and a boolean mask."""
    h, w = rgb.shape[:2]
    lab = srgb_to_lab(rgb)
    border = np.concatenate([lab[:3].reshape(-1, 3), lab[-3:].reshape(-1, 3),
                             lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)])
    bg = np.median(border, 0)
    spread = np.percentile(np.linalg.norm(border - bg, axis=1), 90)
    d = np.linalg.norm(lab - bg, axis=-1)
    mask = d > max(12.0, spread * 1.6)
    if mask.mean() < 0.01 or mask.mean() > 0.97:  # busy scene: fall back to the centre 80%
        return [0.1, 0.1, 0.9, 0.9], np.ones((h, w), bool)
    ys, xs = np.where(mask)
    x0, x1 = np.percentile(xs, [1, 99]) / w
    y0, y1 = np.percentile(ys, [1, 99]) / h
    return [round(float(x0), 3), round(float(y0), 3), round(float(x1), 3), round(float(y1), 3)], mask


# ------------------------------------------------------------------ footage
def analyze_image(path: Path) -> dict:
    im = Image.open(path)
    im = _exif_upright(im).convert("RGB")
    w, h = im.size
    small = np.array(im.resize((AW, max(1, int(AW * h / w))), Image.LANCZOS))
    box, mask = subject_box(small)
    colors = kmeans_colors(small[mask] if mask.any() else small)
    return {"path": str(path), "kind": "image", "width": w, "height": h, "aspect": round(w / h, 4),
            "sharpness": round(sharpness(to_gray(small)), 2), "subject_box": box,
            "subject_colors": colors, "brightness": round(float(small.mean()), 1)}


def _exif_upright(im: Image.Image) -> Image.Image:
    try:
        from PIL import ImageOps
        return ImageOps.exif_transpose(im)
    except Exception:
        return im


def analyze_video(path: Path, sample_fps: float = 6.0) -> dict:
    info = probe(str(path))
    w, h = info.get("width", 16), info.get("height", 9)
    ah = max(2, int(AW * h / w) // 2 * 2)
    fr = read_frames(str(path), sample_fps, AW, ah)
    n = len(fr)
    out = {"path": str(path), "kind": "video", "width": w, "height": h, "aspect": round(w / h, 4),
           "duration": info["duration"], "fps": info.get("fps"), "has_audio": info["has_audio"],
           "sample_fps": sample_fps}
    if n < 2:
        out.update(samples=[], cuts=[], subject_box=[0.1, 0.1, 0.9, 0.9], subject_colors=[])
        return out
    gray = np.stack([to_gray(f) for f in fr])
    sharp = np.array([sharpness(g) for g in gray])
    bright = gray.mean((1, 2))
    motion = np.concatenate([[0], np.abs(np.diff(gray, axis=0)).mean((1, 2))])
    hists = np.stack([hist_rgb(f) for f in fr])
    hd = np.concatenate([[0], 0.5 * np.abs(np.diff(hists, axis=0)).sum(1)])
    thr = max(0.35, np.median(hd) + 4 * hd.std())
    cuts = [round(i / sample_fps, 3) for i in np.where(hd > thr)[0]]
    mid = fr[n // 2]
    box, mask = subject_box(mid)
    # focus x: where structure + motion concentrate (for smart 9:16 crop)
    edge = np.abs(np.diff(gray, axis=2)).mean(axis=(0, 1))
    mot = np.abs(np.diff(gray, axis=0)).mean(axis=(0, 1))[:-1] if n > 2 else edge
    col = edge + 2 * mot
    xs = np.arange(col.size)
    focus_x = float((col * xs).sum() / (col.sum() + 1e-9) / col.size)
    out.update({
        "samples": {"t": [round(i / sample_fps, 3) for i in range(n)],
                    "sharp": np.round(sharp, 1).tolist(), "bright": np.round(bright, 1).tolist(),
                    "motion": np.round(motion, 2).tolist()},
        "cuts": cuts, "subject_box": box, "focus_x": round(focus_x, 3),
        "subject_colors": kmeans_colors(mid[mask] if mask.any() else mid),
        "sharpness": round(float(np.median(sharp)), 2), "brightness": round(float(bright.mean()), 1),
        "motion": round(float(np.median(motion)), 2),
    })
    return out


def best_window(clip: dict, length: float, prefer: str = "balanced", avoid: list | None = None) -> float:
    """Start time of the best `length`-second window in a video clip."""
    s = clip.get("samples") or {}
    t = np.array(s.get("t", []))
    dur = clip.get("duration", 0)
    if t.size < 3 or dur <= length + 0.1:
        return 0.0
    sharp = np.array(s["sharp"])
    bright = np.array(s["bright"])
    mot = np.array(s["motion"])
    sn = sharp / (np.percentile(sharp, 90) + 1e-6)
    expo = 1 - np.clip(np.abs(bright - 120) / 120, 0, 1)
    mn = mot / (np.percentile(mot, 90) + 1e-6)
    if prefer == "action":
        q = 0.4 * sn + 0.2 * expo + 0.6 * np.clip(mn, 0, 1.5)
    elif prefer == "steady":
        q = 0.6 * sn + 0.3 * expo - 0.4 * np.clip(mn, 0, 2)
    else:
        q = 0.5 * sn + 0.3 * expo + 0.25 * np.clip(mn, 0, 1.2) - 0.25 * np.clip(mn - 1.5, 0, 3)
    q = np.where(bright < 18, -2, q)  # black frames
    fps = clip.get("sample_fps", 6)
    k = max(1, int(length * fps))
    sc = np.convolve(q, np.ones(k) / k, mode="valid")
    starts = t[: sc.size]
    cuts = np.array(clip.get("cuts", []))
    for i, st in enumerate(starts):
        if st + length > dur - 0.05:
            sc[i] = -9
        if cuts.size and np.any((cuts > st + 0.05) & (cuts < st + length - 0.05)):
            sc[i] -= 1.5  # don't straddle an in-camera cut
        for a, b in avoid or []:
            if st < b and st + length > a:
                sc[i] -= 3
    return float(starts[int(np.argmax(sc))])


def analyze_footage(paths: list[Path]) -> list[dict]:
    res = []
    for p in paths:
        k = media_kind(p)
        try:
            if k == "image":
                res.append(analyze_image(p))
            elif k == "video":
                res.append(analyze_video(p))
        except Exception as e:  # keep going; report later
            log(f"could not analyse {p.name}: {e}")
            res.append({"path": str(p), "kind": "error", "error": str(e)})
        if res and res[-1].get("kind") in ("image", "video"):
            res[-1]["tags"] = tags_from_name(p.name)
    return res


def tags_from_name(name: str) -> list[str]:
    """Filename conventions: product_*, model-<name>_*, bts_*, thrift_*, detail_*, logo_*, flaw_*, hero_*."""
    low = name.lower()
    tags = []
    for t in ("product", "hero", "detail", "logo", "bts", "thrift", "flaw", "defect", "lookbook",
              "flatlay", "hanger", "tag", "back", "front", "funny", "hook", "outro", "store", "pack"):
        if t in low:
            tags.append(t)
    import re
    m = re.search(r"model[-_]([a-z0-9]+)", low)
    if m:
        tags.append(f"model:{m.group(1)}")
    if "defect" in tags and "flaw" not in tags:
        tags.append("flaw")
    return tags


# ------------------------------------------------------------------ reference
def analyze_reference(path: Path, outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    info = probe(str(path))
    dur = info["duration"]
    w, h = info.get("width", 1080), info.get("height", 1920)
    fps_s = 15.0 if dur < 120 else 6.0
    ah = max(2, int(AW * h / w) // 2 * 2)
    log(f"reference: {path.name} {w}x{h} {dur:.1f}s — decoding at {fps_s} fps")
    fr = read_frames(str(path), fps_s, AW, ah)
    n = len(fr)
    gray = np.stack([to_gray(f) for f in fr]) if n else np.zeros((0, ah, AW))
    hists = np.stack([hist_rgb(f) for f in fr]) if n else np.zeros((0, 512))
    hd = np.concatenate([[0], 0.5 * np.abs(np.diff(hists, axis=0)).sum(1)])
    pix = np.concatenate([[0], np.abs(np.diff(gray, axis=0)).mean((1, 2))])
    # adaptive cut detector: histogram jump OR big pixel jump vs local median
    med = np.array([np.median(pix[max(0, i - 8):i + 8]) for i in range(n)])
    score = hd / (np.percentile(hd, 95) + 1e-6) + pix / (med * 4 + 6)
    cut_idx = [i for i in range(1, n) if (hd[i] > 0.3 or score[i] > 1.6)
               and score[i] == score[max(0, i - 2):i + 3].max()]
    # flash detection (white/black frames)
    flashes = [round(i / fps_s, 3) for i in range(n) if gray[i].mean() > 235 or gray[i].mean() < 8]
    cuts = []
    for i in cut_idx:
        t = i / fps_s
        if not cuts or t - cuts[-1] > 0.2:
            cuts.append(round(t, 3))
    bounds = [0.0] + cuts + [round(dur, 3)]
    shots = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        i0, i1 = int(a * fps_s), max(int(a * fps_s) + 1, int(b * fps_s) - 1)
        seg = gray[i0:i1]
        mv = {"class": "static", "dx": 0.0, "dy": 0.0, "zoom": 0.0, "shake": 0.0}
        if len(seg) >= 3:
            dxs, dys, zs = [], [], []
            step = max(1, len(seg) // 12)
            for j in range(0, len(seg) - step, step):
                dx, dy, _ = phase_shift(seg[j], seg[j + step])
                dxs.append(dx / step)
                dys.append(dy / step)
                zs.append(zoom_rate(seg[j], seg[j + step]))
            dxs, dys = np.array(dxs), np.array(dys)
            mdx, mdy = float(np.median(dxs)), float(np.median(dys))
            shake = float(np.std(dxs) + np.std(dys))
            z = float(np.mean(zs))
            cls = "static"
            if abs(z) > 0.008:
                cls = "push-in" if z > 0 else "pull-out"
            elif abs(mdx) > 0.6:
                cls = "pan"
            elif abs(mdy) > 0.6:
                cls = "tilt"
            if shake > 1.2 and cls == "static":
                cls = "handheld"
            mv = {"class": cls, "dx": round(mdx, 2), "dy": round(mdy, 2), "zoom": round(z, 4),
                  "shake": round(shake, 2)}
        mid = fr[min(n - 1, int((a + b) / 2 * fps_s))] if n else None
        shots.append({"start": a, "end": b, "len": round(b - a, 3), "motion": mv,
                      "brightness": round(float(mid.mean()), 1) if mid is not None else None})
    lens = np.array([s["len"] for s in shots]) if shots else np.array([dur])

    # colour / texture
    lab = srgb_to_lab(fr[:: max(1, n // 40)]) if n else np.zeros((1, 1, 1, 3))
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    L = lab[..., 0]
    corners = np.concatenate([L[:, :ah // 6, :AW // 6].ravel(), L[:, -ah // 6:, -AW // 6:].ravel()])
    centre = L[:, ah // 3: 2 * ah // 3, AW // 3: 2 * AW // 3].ravel()
    # grain: residual after 3x3 blur on flat areas
    g = gray[:: max(1, n // 20)]
    blur = (g[:, :-2, :-2] + g[:, 1:-1, :-2] + g[:, 2:, :-2] + g[:, :-2, 1:-1] + g[:, 1:-1, 1:-1] + g[:, 2:, 1:-1]
            + g[:, :-2, 2:] + g[:, 1:-1, 2:] + g[:, 2:, 2:]) / 9
    resid = np.abs(g[:, 1:-1, 1:-1] - blur)
    flat = resid < np.percentile(resid, 60)
    grain = float(resid[flat].std()) if flat.any() else 0.0
    # chroma misregistration (VHS look): R vs B horizontal offset
    vhs_shift = 0.0
    if n:  # chroma misregistration needs full resolution: R vs B on a 512px centre crop
        shifts = []
        for tt in (dur * 0.3, dur * 0.6):
            big = np.array(_grab(path, tt, w=min(1080, w)), np.float32)
            cy, cx = big.shape[0] // 2, big.shape[1] // 2
            crop = big[max(0, cy - 256):cy + 256, max(0, cx - 256):cx + 256]
            shifts.append(chroma_offset(crop) * (w / big.shape[1]))
        vhs_shift = float(np.median(shifts))
    rows = gray.mean(axis=2) if n else np.zeros((1, ah))
    letterbox = bool(n and (rows[:, :max(1, ah // 12)].mean() < 12) and (rows[:, -max(1, ah // 12):].mean() < 12))
    # text-overlay activity: frames with dense high-contrast edges in bands
    edges = np.abs(np.diff(gray, axis=2)) > 60 if n else np.zeros((1, 1, 1))
    band_density = edges.mean(axis=2) if n else np.zeros((1, 1))
    text_frames = (band_density.max(axis=1) > 0.12) if n else np.zeros(1, bool)
    text_ratio = float(text_frames.mean()) if n else 0.0
    text_events = int(np.sum(np.diff(text_frames.astype(int)) == 1)) if n else 0
    # audio
    music = {}
    if info["has_audio"]:
        wav = outdir / "ref_audio.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "22050", str(wav)])
        music = A.analyze_music(str(wav))
        music["loudness"] = A.loudness(str(path))
        beats = np.array(music.get("beats") or [])
        if beats.size and cuts:
            near = [np.min(np.abs(beats - c)) for c in cuts]
            music["cuts_on_beat_ratio"] = round(float(np.mean(np.array(near) < 0.09)), 3)
            period = 60 / music["bpm"] if music.get("bpm") else 0.5
            music["median_shot_beats"] = round(float(np.median(lens) / period), 2)
        music.pop("energy", None)
        # transient hits off the beat grid ~ SFX density
        y = A.read_audio(str(wav))
        env = A.onset_envelope(y)
        peaks = np.where((env[1:-1] > env[:-2]) & (env[1:-1] > env[2:]) & (env[1:-1] > 4.5))[0] / (A.SR_A / A.HOP)
        off = [p for p in peaks if not beats.size or np.min(np.abs(beats - p)) > 0.08]
        music["offbeat_hits_per_10s"] = round(10 * len(off) / max(dur, 1), 2)
        music["speech_likely"] = _speech_likely(y)
        wav.unlink(missing_ok=True)

    pace = []
    for t0 in np.arange(0, dur, 5.0):
        pace.append({"t": round(float(t0), 1), "cuts": int(sum(1 for c in cuts if t0 <= c < t0 + 5))})
    mclasses = {}
    for s in shots:
        mclasses[s["motion"]["class"]] = round(mclasses.get(s["motion"]["class"], 0) + s["len"] / max(dur, 1e-6), 3)

    profile = {
        "source": path.name, "duration": round(dur, 3), "resolution": [w, h], "aspect": round(w / h, 4),
        "editing": {
            "shots": len(shots), "cuts": cuts, "avg_shot_len": round(float(lens.mean()), 3),
            "median_shot_len": round(float(np.median(lens)), 3), "min_shot_len": round(float(lens.min()), 3),
            "max_shot_len": round(float(lens.max()), 3), "first_cut": cuts[0] if cuts else None,
            "cuts_in_first_3s": sum(1 for c in cuts if c < 3), "pacing_curve_5s": pace,
            "accelerates": bool(len(pace) > 2 and pace[-1]["cuts"] > pace[0]["cuts"]),
            "flash_frames": flashes[:50],
        },
        "camera": {"motion_share": mclasses, "shots": [s["motion"] | {"t": s["start"]} for s in shots]},
        "look": {
            "saturation_chroma": round(float(chroma.mean()), 2), "contrast_L_std": round(float(L.std()), 2),
            "black_level_L_p2": round(float(np.percentile(L, 2)), 1),
            "white_level_L_p98": round(float(np.percentile(L, 98)), 1),
            "warmth_b": round(float(lab[..., 2].mean()), 2), "tint_a": round(float(lab[..., 1].mean()), 2),
            "vignette": round(float(centre.mean() - corners.mean()), 2), "grain": round(grain, 2),
            "chroma_shift_px": round(vhs_shift, 2), "letterbox": letterbox,
            "palette": kmeans_colors(fr[:: max(1, n // 30)].reshape(-1, 3)) if n else [],
        },
        "text": {"onscreen_ratio": round(text_ratio, 3), "appearances": text_events},
        "audio": music,
    }
    profile["recipe"] = profile_to_recipe(profile)
    profile["qualitative"] = {
        "_instructions": "Fill by LOOKING at contact_sheet.jpg and hook_frames.jpg (vision). Keep each answer short.",
        "typography": "TODO: fonts class (condensed grotesk / serif / handwritten / VHS OSD), case, colour, position, animation",
        "humor": "TODO: meme formats, freeze-frames, captions-as-jokes, reaction cuts",
        "transitions": "TODO: hard cuts / flash / whip / match cuts / dissolves",
        "hook": "TODO: what happens in the first 1-3 s and why it stops the scroll",
        "story_structure": "TODO: hook -> build -> payoff -> CTA beats",
        "sound_design": "TODO: SFX types, risers, music drops, silence moments",
        "retention_tricks": "TODO: open loops, countdowns, pattern interrupts, on-screen questions",
    }
    contact_sheet(path, shots, outdir / "contact_sheet.jpg")
    hook_strip(path, outdir / "hook_frames.jpg", min(3.0, dur))
    pacing_chart(profile, outdir / "pacing.png")
    dump_json(profile, outdir / "style_profile.json")
    return profile


def _speech_likely(y: np.ndarray, sr: int = A.SR_A) -> bool:
    if y.size < sr * 2:
        return False
    w = int(sr * 0.02)
    n = y.size // w
    e = np.sqrt((y[: n * w].reshape(n, w) ** 2).mean(1)) + 1e-6
    le = np.log(e)
    spec = np.abs(np.fft.rfft(le - le.mean()))
    f = np.fft.rfftfreq(le.size, 0.02)
    band = spec[(f > 3) & (f < 7)].mean()
    total = spec[(f > 0.5) & (f < 15)].mean() + 1e-9
    return bool(band / total > 1.15)


def profile_to_recipe(p: dict) -> dict:
    """Translate measurements into renderer parameters (what we can reproduce on our footage)."""
    ed, look, au = p["editing"], p["look"], p.get("audio") or {}
    sat = look["saturation_chroma"]
    rec = {
        "target_shot_len": round(min(4.0, max(0.35, ed["median_shot_len"])), 2),
        "shot_len_range": [round(max(0.25, ed["min_shot_len"]), 2), round(min(6.0, ed["max_shot_len"]), 2)],
        "hook_first_cut_max": round(min(3.0, ed["first_cut"] or 1.5), 2),
        "cut_on_beat": bool(au.get("cuts_on_beat_ratio", 0) >= 0.35),
        "accelerate": ed["accelerates"],
        "grade": {
            "saturation": round(float(np.clip(sat / 22.0, 0.55, 1.35)), 2),
            "contrast": round(float(np.clip(look["contrast_L_std"] / 22.0, 0.8, 1.25)), 2),
            "warmth": round(float(np.clip(look["warmth_b"] / 25.0, -0.4, 0.5)), 2),
            "lifted_blacks": bool(look["black_level_L_p2"] > 8),
            "vignette": bool(look["vignette"] > 6),
        },
        "grain": round(float(np.clip(look["grain"] / 3.0, 0, 1)), 2),
        "vhs": bool(look["chroma_shift_px"] >= 1.0),
        "letterbox": look["letterbox"],
        "camera_bias": max(p["camera"]["motion_share"], key=p["camera"]["motion_share"].get)
        if p["camera"]["motion_share"] else "static",
        "text_density": "high" if p["text"]["onscreen_ratio"] > 0.5 else ("medium" if p["text"]["onscreen_ratio"] > 0.2 else "low"),
        "sfx_density": "high" if au.get("offbeat_hits_per_10s", 0) > 6 else ("medium" if au.get("offbeat_hits_per_10s", 0) > 2 else "low"),
        "music_bpm": au.get("bpm"),
        "flash_cuts": len(ed["flash_frames"]) > 2,
    }
    return rec


# ------------------------------------------------------------------ visual sheets
def _grab(path: Path, t: float, w: int = 270) -> Image.Image:
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0, t):.3f}", "-i", str(path), "-frames:v", "1",
                        "-vf", f"scale={w}:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
    from io import BytesIO
    try:
        return Image.open(BytesIO(r.stdout)).convert("RGB")
    except Exception:
        return Image.new("RGB", (w, int(w * 16 / 9)), (40, 40, 40))


def contact_sheet(path: Path, shots: list, out: Path, cols: int = 6, max_cells: int = 36) -> Path:
    shots = shots[:max_cells]
    if not shots:
        return out
    cells = [(_grab(path, (s["start"] + s["end"]) / 2), s) for s in shots]
    cw, ch = cells[0][0].size
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, rows * (ch + 26)), (18, 18, 18))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(font("SpaceMono"), 14)
    for i, (im, s) in enumerate(cells):
        x, y = (i % cols) * cw, (i // cols) * (ch + 26)
        sheet.paste(im.resize((cw, ch)), (x, y))
        d.text((x + 4, y + ch + 4), f"#{i+1} {s['start']:.2f}s {s['len']:.2f}s {s['motion']['class']}",
               fill=(240, 220, 160), font=f)
    sheet.save(out, quality=88)
    return out


def hook_strip(path: Path, out: Path, span: float = 3.0, n: int = 12) -> Path:
    ims = [_grab(path, t, 180) for t in np.linspace(0, max(0.01, span - 0.05), n)]
    cw, ch = ims[0].size
    strip = Image.new("RGB", (cw * 6, (ch + 22) * 2), (18, 18, 18))
    d = ImageDraw.Draw(strip)
    f = ImageFont.truetype(font("SpaceMono"), 13)
    for i, (im, t) in enumerate(zip(ims, np.linspace(0, span, n))):
        x, y = (i % 6) * cw, (i // 6) * (ch + 22)
        strip.paste(im.resize((cw, ch)), (x, y))
        d.text((x + 4, y + ch + 3), f"{t:.2f}s", fill=(240, 220, 160), font=f)
    strip.save(out, quality=88)
    return out


def pacing_chart(p: dict, out: Path) -> Path:
    W_, H_ = 900, 260
    im = Image.new("RGB", (W_, H_), (20, 18, 16))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font("SpaceMono"), 14)
    dur = max(p["duration"], 0.1)
    d.text((10, 8), f"cuts over time — {p['editing']['shots']} shots, median {p['editing']['median_shot_len']}s",
           fill=(240, 220, 160), font=f)
    for c in p["editing"]["cuts"]:
        x = 20 + (W_ - 40) * c / dur
        d.line([(x, 60), (x, 150)], fill=(232, 90, 60), width=2)
    for b in (p.get("audio") or {}).get("beats", [])[:2000]:
        x = 20 + (W_ - 40) * b / dur
        d.line([(x, 160), (x, 175)], fill=(120, 160, 200), width=1)
    d.text((20, 185), "red = cuts   blue = music beats", fill=(160, 160, 160), font=f)
    for t in range(0, int(dur) + 1, max(1, int(dur // 10))):
        x = 20 + (W_ - 40) * t / dur
        d.text((x, 210), f"{t}s", fill=(160, 160, 160), font=f)
    im.save(out)
    return out


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None

"""Timeline -> 1080x1920 H.264 MP4.

Pass 1  every shot -> its own intermediate clip (exact frame count, framing, camera move, grade)
Pass 2  concat -> graphics layer (raw RGBA from overlay.py) -> global texture (grain/VHS/vignette)
Audio   music (beat-aligned offset) + SFX + kept source audio with ducking -> two-pass loudnorm
"""
from __future__ import annotations

import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .overlay import OverlayTrack
from .util import ASSETS, FPS, H, SR, W, EditError, ffmpeg, hex_rgb, log, probe

ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
       "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-r", str(FPS)]

# ---------------------------------------------------------------- grades
GRADES = {
    # product-true: only a touch of contrast. Never shifts hue or saturation of the garment.
    "true": "eq=contrast=1.03",
    "warm90s": "colorbalance=rs=0.05:bs=-0.05:rm=0.03:bm=-0.03:rh=0.02:bh=-0.04,"
               "curves=all='0/0.05 0.5/0.52 1/0.96',eq=saturation=0.93:contrast=1.05",
    "kodak": "curves=r='0/0.04 0.5/0.55 1/1':g='0/0.02 0.5/0.51 1/0.98':b='0/0.08 0.5/0.47 1/0.9',"
             "eq=saturation=1.06:contrast=1.04",
    "faded": "curves=all='0/0.09 0.5/0.5 1/0.9',eq=saturation=0.84",
    "camcorder": "colorbalance=bs=0.04:bm=-0.02:rh=0.03,eq=saturation=1.12:contrast=1.08,unsharp=5:5:0.6",
    "premium": "curves=all='0/0 0.25/0.23 0.75/0.78 1/1',colorbalance=rh=0.02:bh=-0.02,eq=saturation=1.0:contrast=1.03",
    "night": "colorbalance=bs=0.06:bm=0.02:rh=0.04,curves=all='0/0.03 0.5/0.47 1/0.95',eq=saturation=0.9",
    "mono": "hue=s=0,eq=contrast=1.12",  # BTS/archival only — never on product shots
}


def grade_chain(name: str, strength: float = 1.0, extra: str | None = None) -> str:
    g = GRADES.get(name or "true", GRADES["true"])
    if extra:
        g = g + "," + extra
    s = float(np.clip(strength, 0, 1))
    if s >= 0.99:
        return g
    if s <= 0.01:
        return "null"
    return f"split[ga][gb];[gb]{g}[gg];[ga][gg]blend=all_mode=normal:all_opacity={s:.2f}"


# ---------------------------------------------------------------- framing maths
def cover_scale(w: int, h: int) -> float:
    return max(W / w, H / h)


def fit_scale(w: int, h: int, margin: float = 0.92) -> float:
    return min(W / w, H / h) * margin


def _even(x: float) -> int:
    return max(2, int(math.ceil(x / 2)) * 2)


# ---------------------------------------------------------------- video shot
def render_video_shot(sh: dict, out: Path) -> Path:
    src = sh["src"]
    info = probe(src)
    w, h = info["width"], info["height"]
    n = max(1, round(sh["dur"] * FPS))
    speed = float(sh.get("speed", 1.0))
    src_len = sh["dur"] * speed + 0.25
    fit = sh.get("fit", "fill")
    punch = float(sh.get("punch", 1.0))
    fx = (sh.get("focus") or [0.5, 0.5])
    pre = f"setpts=(PTS-STARTPTS)/{speed:.4f},fps={FPS}"
    if sh.get("reverse"):
        pre += ",reverse"
    if sh.get("hflip"):  # un-mirror front-camera selfie footage (logos/print read the right way)
        pre += ",hflip"
    if fit == "fill":
        s = cover_scale(w, h) * punch
        sw, shh = _even(w * s), _even(h * s)
        x = int(np.clip(fx[0] * sw - W / 2, 0, sw - W))
        y = int(np.clip(fx[1] * shh - H / 2, 0, shh - H))
        shake = float(sh.get("shake", 0))
        if shake:
            sw2, sh2 = _even(sw + 4 * shake), _even(shh + 4 * shake)
            x, y = x + 2 * int(shake), y + 2 * int(shake)
            amp = f"{shake}*exp(-6*t)"
            body = (f"scale={sw2}:{sh2}:flags=lanczos,"
                    f"crop={W}:{H}:x='{x}+{amp}*sin(t*61)':y='{y}+{amp}*cos(t*47)'")
        else:
            body = f"scale={sw}:{shh}:flags=lanczos,crop={W}:{H}:{x}:{y}"
        vf = f"{pre},{body},setsar=1"
        fg = f"[0:v]{vf},{_grade_inline(sh)}[v]"
    else:
        s = fit_scale(w, h, sh.get("margin", 0.92)) * punch
        fw, fh = _even(w * s), _even(h * s)
        bg = _bg_filter(sh, w, h)
        fy = sh.get("y_offset", -40)
        fg = (f"[0:v]{pre},split[a][b];"
              f"[a]{bg}[bg];"
              f"[b]scale={fw}:{fh}:flags=lanczos,setsar=1[fg];"
              f"[bg][fg]overlay=x=(W-w)/2:y=(H-h)/2+{fy},{_grade_inline(sh)}[v]")
    if sh.get("freeze_at") is not None:  # freeze frame for comedic beat
        fz = float(sh["freeze_at"])
        fg = fg.replace("[v]", "[vf]") + f";[vf]trim=end={fz + 1/FPS:.3f},tpad=stop_mode=clone:stop_duration={sh['dur']:.3f}[v]"
    fg += f";[v]tpad=stop_mode=clone:stop_duration=3,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[vo]"
    args = ["-ss", f"{sh.get('in', 0):.3f}", "-t", f"{src_len:.3f}", "-i", src,
            "-filter_complex", fg, "-map", "[vo]", "-frames:v", str(n), "-an", *ENC, str(out)]
    ffmpeg(args)
    return out


def _grade_inline(sh: dict) -> str:
    return grade_chain(sh.get("grade", "true"), sh.get("grade_strength", 1.0), sh.get("grade_extra"))


def _bg_filter(sh: dict, w: int, h: int) -> str:
    mode = sh.get("fit")
    if mode == "contain_paper":
        r, g, b = hex_rgb(sh.get("paper", "#E9E1CF"))
        return (f"scale=2:2,geq=r={r}:g={g}:b={b},scale={W}:{H},"
                f"noise=alls=7:allf=u,setsar=1")
    s = cover_scale(w, h)
    return (f"scale={_even(w * s / 8)}:{_even(h * s / 8)},boxblur=10:2,scale={W + 8}:{H + 8},"
            f"crop={W}:{H},eq=brightness=-0.12:saturation=0.8,setsar=1")


# ---------------------------------------------------------------- still shot (smooth sub-pixel camera)
def _load_still(path: str, max_side: int) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(im.size) > max_side:
        r = max_side / max(im.size)
        im = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
    return im


def _handheld(t: np.ndarray, amt: float, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    def wob(freqs):
        return sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f, a in freqs)
    dx = wob([(0.31, 1.0), (0.83, 0.5), (1.9, 0.18)]) * 6 * amt
    dy = wob([(0.27, 1.0), (0.71, 0.5), (2.3, 0.15)]) * 6 * amt
    rot = wob([(0.19, 1.0), (0.6, 0.4)]) * 0.18 * amt
    return dx, dy, rot


def _ease(u):
    return u * u * (3 - 2 * u)


def still_frames(sh: dict):
    """Generator of RGB frames (bytes) for a photo with a natural camera move."""
    n = max(1, round(sh["dur"] * FPS))
    mv = sh.get("motion") or {}
    typ = mv.get("type", "push_in")
    amt = float(mv.get("amount", 0.07))
    hh = float(mv.get("handheld", 0.4))
    fit = sh.get("fit", "fill")
    punch = float(sh.get("punch", 1.0))
    im0 = _load_still(sh["src"], 2600)
    w, h = im0.size
    focus = sh.get("focus") or [0.5, 0.5]
    t = np.arange(n) / FPS
    u = _ease(np.clip(t / max(sh["dur"], 1e-3), 0, 1))
    if mv.get("linear"):
        u = np.clip(t / max(sh["dur"], 1e-3), 0, 1)
    dx, dy, rot = _handheld(t, hh, seed=hash(sh["src"]) % 1000)
    if typ == "push_in":
        z = 1 + amt * u
    elif typ == "pull_out":
        z = 1 + amt * (1 - u)
    elif typ == "snap_zoom":  # quick comedic zoom on a detail
        z = 1 + amt * 3 * np.clip(t / 0.18, 0, 1)
    else:
        z = np.full(n, 1 + amt * 0.5)
    if fit == "fill":
        s0 = cover_scale(w, h) * punch
        bg = None
    else:
        s0 = fit_scale(w, h, sh.get("margin", 0.9)) * punch
        bg = _still_bg(sh, im0)
    # pre-scale once so every frame is a ~1:1 bilinear resample (fast, no aliasing)
    r = min(1.0, s0 * float(np.max(z)) * 1.08)
    if r < 0.98:
        im0 = im0.resize((max(2, int(w * r)), max(2, int(h * r))), Image.LANCZOS)
        s0 = s0 * w / im0.width
        w, h = im0.size
    fgpad, pad = None, 0
    if fit != "fill":
        pad = 60
        fgpad = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
        if sh.get("shadow", True):
            m = Image.new("L", fgpad.size, 0)
            m.paste(150, (pad + 8, pad + 16, pad + w + 8, pad + h + 16))
            m = m.filter(ImageFilter.GaussianBlur(max(4, int(16 / max(s0, 0.2)))))
            fgpad.putalpha(m)
            fgpad = Image.composite(Image.new("RGBA", fgpad.size, (0, 0, 0, 255)), fgpad, m)
            fgpad.putalpha(m.point(lambda v: int(v * 0.5)))
        fgpad.paste(im0.convert("RGBA"), (pad, pad))
    # pan path in output pixels (relative to framing centre)
    span_y = max(0.0, h * s0 * (1 + amt) - H) if fit == "fill" else 60
    span_x = max(0.0, w * s0 * (1 + amt) - W) if fit == "fill" else 40
    px = np.zeros(n)
    py = np.zeros(n)
    if typ == "pan_up":
        py = (0.5 - u) * span_y * 0.8
    elif typ == "pan_down":
        py = (u - 0.5) * span_y * 0.8
    elif typ in ("pan_lr", "pan"):
        px = (u - 0.5) * span_x * 0.8
    elif typ == "pan_rl":
        px = (0.5 - u) * span_x * 0.8
    elif typ == "drift":
        px = (u - 0.5) * 30
        py = (u - 0.5) * -20
    cx0, cy0 = focus[0] * w, focus[1] * h
    if fit == "fill":
        # keep the frame inside the photo
        half_w, half_h = W / 2 / (s0 * z.min()), H / 2 / (s0 * z.min())
        cx0 = float(np.clip(cx0, half_w, w - half_w)) if w > 2 * half_w else w / 2
        cy0 = float(np.clip(cy0, half_h, h - half_h)) if h > 2 * half_h else h / 2
    freeze_n = None
    if sh.get("freeze_at") is not None:
        freeze_n = int(sh["freeze_at"] * FPS)
    last = None
    for i in range(n):
        j = min(i, freeze_n) if freeze_n is not None else i
        if last is not None and freeze_n is not None and i > freeze_n:
            yield last
            continue
        sc = s0 * z[j]
        cx = cx0 + (px[j] + dx[j]) / sc
        cy = cy0 + (py[j] + dy[j]) / sc
        if fit == "fill":
            half_w, half_h = W / 2 / sc, H / 2 / sc
            if w > 2 * half_w:
                cx = float(np.clip(cx, half_w, w - half_w))
            if h > 2 * half_h:
                cy = float(np.clip(cy, half_h, h - half_h))
        r = math.radians(rot[j])
        ca, sa = math.cos(r) / sc, math.sin(r) / sc
        # output (x,y) -> input: R^-1 * (p - centre_out)/sc + centre_in
        ox, oy = W / 2, H / 2 + (sh.get("y_offset", -30) if fit != "fill" else 0)
        a, b = ca, sa
        d, e = -sa, ca
        c = cx - a * ox - b * oy
        f = cy - d * ox - e * oy
        if fit == "fill":
            fr = im0.transform((W, H), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BILINEAR)
        else:
            fg = fgpad.transform((W, H), Image.AFFINE, (a, b, c + pad, d, e, f + pad),
                                 resample=Image.BILINEAR, fillcolor=(0, 0, 0, 0))
            fr = bg.copy()
            fr.paste(fg, (0, 0), fg)
        last = fr.tobytes()
        yield last


def _still_bg(sh: dict, im: Image.Image) -> Image.Image:
    if sh.get("fit") == "contain_paper":
        r, g, b = hex_rgb(sh.get("paper", "#E9E1CF"))
        base = np.zeros((H, W, 3), np.float32) + np.array([r, g, b], np.float32)
        rng = np.random.default_rng(4)
        base += rng.normal(0, 4, (H, W, 1))
        yy = np.linspace(-1, 1, H)[:, None]
        xx = np.linspace(-1, 1, W)[None, :]
        base *= (1 - 0.12 * (xx ** 2 + yy ** 2))[..., None]
        return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    s = cover_scale(*im.size)
    bg = im.resize((_even(im.width * s), _even(im.height * s)), Image.BILINEAR)
    l, t = (bg.width - W) // 2, (bg.height - H) // 2
    bg = bg.crop((l, t, l + W, t + H)).filter(ImageFilter.GaussianBlur(40))
    return Image.eval(bg, lambda v: int(v * 0.72))


def render_still_shot(sh: dict, out: Path) -> Path:
    g = grade_chain(sh.get("grade", "true"), sh.get("grade_strength", 1.0), sh.get("grade_extra"))
    n = max(1, round(sh["dur"] * FPS))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-filter_complex", f"[0:v]{g},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]",
           "-map", "[v]", "-frames:v", str(n), *ENC, str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for fr in still_frames(sh):
            p.stdin.write(fr)
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise EditError(f"still render failed for {sh['src']}: {err[-1500:]}")
    return out


def render_color_shot(sh: dict, out: Path) -> Path:
    c = sh.get("color", "#141210")
    n = max(1, round(sh["dur"] * FPS))
    ffmpeg(["-f", "lavfi", "-i", f"color=c={c}:s={W}x{H}:r={FPS}", "-vf", "noise=alls=6:allf=t,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-frames:v", str(n), *ENC, str(out)])
    return out


def render_shot(sh: dict, out: Path) -> Path:
    k = sh.get("kind")
    if k == "video":
        return render_video_shot(sh, out)
    if k == "image":
        return render_still_shot(sh, out)
    return render_color_shot(sh, out)


# ---------------------------------------------------------------- audio
def shot_audio(sh: dict, out: Path) -> Path | None:
    """Source audio for a shot. `audio_from: {src, in}` carries another clip's sound under this shot
    (b-roll / L-cut: the speaker keeps talking while a product cutaway is on screen)."""
    af_from = sh.get("audio_from")
    if af_from:
        src, a_in, speed = af_from["src"], float(af_from.get("in", 0)), 1.0
        if not probe(src)["has_audio"]:
            return None
    else:
        if not (sh.get("keep_audio") and sh.get("kind") == "video" and probe(sh["src"])["has_audio"]):
            return None
        src, a_in, speed = sh["src"], float(sh.get("in", 0)), float(sh.get("speed", 1.0))
    af = f"atempo={speed}" if abs(speed - 1) > 1e-3 and 0.5 <= speed <= 2 else "anull"
    ffmpeg(["-ss", f"{a_in:.3f}", "-t", f"{sh['dur'] * speed:.3f}", "-i", src, "-vn",
            "-af", f"{af},aresample={SR}," + ("" if sh.get("audio_seamless") else
                   f"afade=t=in:d=0.02,afade=t=out:st={max(0, sh['dur'] - 0.03):.3f}:d=0.03,") +
                   f"apad=whole_dur={sh['dur']:.3f},volume={sh.get('audio_gain_db', 0)}dB",
            "-t", f"{sh['dur']:.3f}", "-ac", "2", "-ar", str(SR), str(out)])
    return out


def build_mix(tl: dict, work: Path, total: float) -> Path:
    """Music bed + dialogue/source audio (ducks music) + SFX -> loudness-normalised stereo wav."""
    mix_spec = tl.get("audio", {})
    inputs, chains, labels = [], [], []
    # source audio track: concat per-shot audio (silence where not kept)
    dialog = work / "dialog.wav"
    parts, t = [], 0.0
    have_dialog = False
    for i, sh in enumerate(tl["shots"]):
        a = shot_audio(sh, work / f"a_{i:03d}.wav")
        if a is None:
            a = work / f"a_{i:03d}.wav"
            ffmpeg(["-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo", "-t", f"{sh['dur']:.4f}", str(a)])
        else:
            have_dialog = True
        parts.append(a)
    lst = work / "alist.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "pcm_s16le", str(dialog)])
    idx = 0
    inputs += ["-i", str(dialog)]
    dl = f"[{idx}:a]"
    idx += 1
    mus = mix_spec.get("music")
    music_label = None
    if mus and mus.get("file"):
        mp = Path(mus["file"])
        if not mp.is_absolute():
            mp = ASSETS / mp
        inputs += ["-ss", f"{mus.get('offset', 0):.3f}", "-t", f"{total + 0.5:.3f}", "-i", str(mp)]
        fade_out = mus.get("fade_out", 1.2)
        chain = (f"[{idx}:a]aresample={SR},aformat=channel_layouts=stereo,volume={mus.get('gain_db', -4)}dB,"
                 f"afade=t=in:d={mus.get('fade_in', 0.02)},afade=t=out:st={max(0, total - fade_out):.3f}:d={fade_out}")
        # music cuts (tape-stop gags): mute ranges
        for a, b, *_ in mus.get("mute", []):
            chain += f",volume=enable='between(t,{a:.3f},{b:.3f})':volume=0"
        chains.append(chain + "[mus]")
        music_label = "[mus]"
        idx += 1
    sfx_labels = []
    for k, s in enumerate(mix_spec.get("sfx", [])):
        sp = Path(s["file"])
        if not sp.is_absolute():
            sp = ASSETS / sp
        if not sp.exists():
            log(f"sfx missing: {sp}")
            continue
        inputs += ["-i", str(sp)]
        d = int(max(0, s["t"]) * 1000)
        chains.append(f"[{idx}:a]aresample={SR},aformat=channel_layouts=stereo,volume={s.get('gain_db', -8)}dB,"
                      f"adelay={d}|{d}[s{k}]")
        sfx_labels.append(f"[s{k}]")
        idx += 1
    if music_label and have_dialog:
        chains.append(f"{dl}asplit[dlg][sc]")
        chains.append(f"{music_label}[sc]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=350[mducked]")
        bed = ["[dlg]", "[mducked]"]
    else:
        bed = [dl] + ([music_label] if music_label else [])
    allin = bed + sfx_labels
    chains.append(f"{''.join(allin)}amix=inputs={len(allin)}:normalize=0:dropout_transition=0,"
                  f"atrim=0:{total:.3f},apad=whole_dur={total:.3f}[mix]")
    raw = work / "mix_raw.wav"
    ffmpeg([*inputs, "-filter_complex", ";".join(chains), "-map", "[mix]", "-ac", "2", "-ar", str(SR), str(raw)])
    return loudnorm(raw, work / "mix.wav", tl.get("loudness", {}).get("lufs", -14.0),
                    tl.get("loudness", {}).get("tp", -1.5))


def loudnorm(src: Path, out: Path, I: float = -14.0, TP: float = -1.5, LRA: float = 11.0) -> Path:
    import json
    import re
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af",
                        f"loudnorm=I={I}:TP={TP}:LRA={LRA}:print_format=json", "-f", "null", "-"],
                       capture_output=True)
    txt = r.stderr.decode(errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", txt, re.S)
    if not m:
        shutil.copy(src, out)
        return out
    j = json.loads(m.group(0))
    if j.get("input_i") in ("-inf", None) or float(j["input_i"]) < -70:
        shutil.copy(src, out)
        return out
    af = (f"loudnorm=I={I}:TP={TP}:LRA={LRA}:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
          f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true,"
          f"alimiter=limit={10 ** (TP / 20):.4f}:level=false")
    ffmpeg(["-i", str(src), "-af", af, "-ar", str(SR), "-ac", "2", str(out)])
    return out


# ---------------------------------------------------------------- global look & final
def texture_chain(look: dict, total: float, protect: list) -> str:
    """Grain / VHS / vignette over the whole edit; VHS chroma smear disabled on product-true windows."""
    f = []
    not_protected = "1"
    if protect:
        not_protected = "*".join(f"not(between(t,{a:.3f},{b:.3f}))" for a, b in protect)
    if look.get("vhs"):
        amt = look.get("vhs_amount", 1.0)
        sh = max(1, int(round(3 * amt)))
        f.append("format=gbrp")  # rgbashift must run on RGB planes, not YUV
        f.append(f"rgbashift=rh=-{sh}:bh={sh}:enable='{not_protected}'")
        f.append(f"gblur=sigma=0.6:enable='{not_protected}'")
        for (a, b) in look.get("glitch_at", []):
            f.append(f"rgbashift=rh=-14:gv=4:bh=12:enable='between(t,{a:.3f},{b:.3f})'")
            f.append(f"noise=alls=40:allf=t:enable='between(t,{a:.3f},{b:.3f})'")
        f.append("format=yuv444p")
    g = float(look.get("grain", 0))
    if g > 0:
        f.append(f"noise=c0s={max(1, int(4 + 14 * g))}:c0f=t+u:c1s={int(3 * g)}:c1f=t+u:c2s={int(3 * g)}:c2f=t+u")
    if look.get("vignette"):
        f.append("vignette=angle=PI/5.5")
    if look.get("halation"):
        f.append("split[h0][h1];[h1]gblur=sigma=18,colorlevels=rimin=0.6:gimin=0.7:bimin=0.8[hb];"
                 "[h0][hb]blend=all_mode=screen:all_opacity=0.18")
    return ",".join(f) if f else "null"


def _lum(rgb) -> float:
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[..., 0].mean() + 0.7152 * c[..., 1].mean() + 0.0722 * c[..., 2].mean())


def fix_text_contrast(overlays: list, base: Path) -> None:
    """WCAG-style check of each plain text layer against the real frame behind it; swap to the
    brand's dark or light ink when contrast < 3:1 (boxed styles carry their own background)."""
    from .overlay import STYLES, Layer
    from .util import read_frames
    for o in overlays:
        if o.get("type") not in ("text", "hf_title"):
            continue
        st = STYLES.get(o.get("style", "poster"), {})
        if st.get("box") or st.get("stroke", 0) >= 5:
            continue
        try:
            lay = Layer({**o, "type": "text"})
            x, y = lay.anchor(lay.img)
            fr = read_frames(str(base), 1, W, H, o["start"] + min(o["dur"] * 0.5, 0.6), 0.1)
        except Exception:
            continue
        if not len(fr):
            continue
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + lay.img.width), min(H, y + lay.img.height)
        if x1 <= x0 or y1 <= y0:
            continue
        bg = _lum(fr[0][y0:y1, x0:x1])
        fill = o.get("color") or st.get("fill", "#FFFFFF")
        fl = _lum(np.array(hex_rgb(fill))[None, None, :])
        ratio = (max(bg, fl) + 0.05) / (min(bg, fl) + 0.05)
        if ratio < 3.0:
            dark, light = STYLES["poster_dark"]["fill"], STYLES["poster"]["fill"]
            def cr(hexc):
                l2 = _lum(np.array(hex_rgb(hexc))[None, None, :])
                return (max(bg, l2) + 0.05) / (min(bg, l2) + 0.05)
            best = max((dark, light), key=cr)
            o["color"] = best
            if cr(best) < 3.0:  # mixed background: add a soft plate in the opposite ink
                o["plate"] = light if best == dark else dark
            o["_contrast_fix"] = f"{ratio:.1f}:1 -> {best} ({cr(best):.1f}:1){' + plate' if o.get('plate') else ''}"


def render_timeline(tl: dict, out: Path, work: Path, jobs: int = 4) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    from .memes import expand as expand_memes
    expand_memes(tl)  # meme entries -> shot splits, looks, SFX/stings, captions (no-op when already expanded)
    shots = tl["shots"]
    total = sum(s["dur"] for s in shots)
    n_total = sum(max(1, round(s["dur"] * FPS)) for s in shots)
    log(f"rendering {len(shots)} shots, {total:.2f}s ...")
    seg_paths = [work / f"v_{i:03d}.mp4" for i in range(len(shots))]
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(lambda a: render_shot(*a), zip(shots, seg_paths)))
    lst = work / "vlist.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in seg_paths))
    base = work / "base.mp4"
    ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(base)])
    log("mixing audio ...")
    mix = build_mix(tl, work, n_total / FPS)
    # product-true windows
    protect, t = [], 0.0
    for s in shots:
        if s.get("product_true"):
            protect.append((t, t + s["dur"]))
        t += s["dur"]
    look = tl.get("look", {})
    tex = texture_chain(look, total, protect)
    fix_text_contrast(tl.get("overlays", []), base)
    # optional HyperFrames animated titles -> transparent WebM layers (fallback: Pillow text)
    from . import hf
    pil_layers, hf_inputs, hf_chain = [], [], ""
    for o in tl.get("overlays", []):
        if o.get("type") == "hf_title":
            webm = hf.render_title({k: v for k, v in o.items() if k not in ("z",)}, work / "hf")
            if webm is None:
                o2 = dict(o)
                o2["type"] = "text"
                pil_layers.append(o2)
            else:
                hf_inputs.append((webm, o))
        else:
            pil_layers.append(o)
    track = OverlayTrack(pil_layers)
    log("compositing graphics + texture ...")
    extra_in = []
    cur = "[ov0]"
    for k, (webm, o) in enumerate(hf_inputs):
        idx = 3 + k
        extra_in += ["-c:v", "libvpx-vp9", "-i", str(webm)]
        a, b = o["start"], o["start"] + o["dur"]
        hf_chain += (f";[{idx}:v]format=yuva420p,setpts=PTS+{a:.3f}/TB[h{k}];"
                     f"{cur}[h{k}]overlay=eof_action=pass:enable='between(t,{a:.3f},{b:.3f})'[ov{k + 1}]")
        cur = f"[ov{k + 1}]"
    fc = f"[0:v][1:v]overlay=format=auto:shortest=0[ov0]{hf_chain};{cur}{tex},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(base),
           "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", str(mix), *extra_in, "-filter_complex", fc, "-map", "[v]", "-map", "2:a",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high", "-level", "4.2",
           "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", str(FPS * 2),
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
           "-c:a", "aac", "-b:a", "256k", "-ar", str(SR), "-frames:v", str(n_total),
           "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for fr in track.frames(n_total, FPS):
            p.stdin.write(fr)
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise EditError(f"final composite failed: {err[-2000:]}")
    tl.setdefault("_render", {})["text_boxes"] = track.text_boxes()
    log(f"wrote {out}")
    return out

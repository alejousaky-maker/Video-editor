"""Synthetic test footage so the whole pipeline can be exercised without real shoots.

Draws simple garments (ringer tee, chore jacket), a logo detail, a flaw close-up, stylised model looks,
moving 'BTS' clips with room-tone audio, and a reference ad with known pacing (cuts every 2 beats @ 90 BPM).
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .util import SR, font, write_wav


def _paper(w, h, base=(226, 218, 200), seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w, 3), np.float32) + np.array(base, np.float32)
    a += rng.normal(0, 5, (h, w, 1))
    yy = np.linspace(-1, 1, h)[:, None]
    a *= (1 - 0.15 * yy ** 2)[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def tee(w=1600, h=2000, body=(232, 222, 198), trim=(176, 58, 36), print_text="REPUBLIC", bg=(206, 196, 178), seed=1):
    im = _paper(w, h, bg, seed)
    d = ImageDraw.Draw(im)
    cx, top = w // 2, int(h * 0.18)
    sw, bw, bh = int(w * 0.62), int(w * 0.44), int(h * 0.62)
    body_poly = [(cx - bw // 2, top + 120), (cx - sw // 2, top + 60), (cx - sw // 2 - 40, top + 330),
                 (cx - bw // 2 - 10, top + 300), (cx - bw // 2, top + bh), (cx + bw // 2, top + bh),
                 (cx + bw // 2 + 10, top + 300), (cx + sw // 2 + 40, top + 330), (cx + sw // 2, top + 60),
                 (cx + bw // 2, top + 120), (cx + 110, top), (cx - 110, top)]
    shadow = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shadow).polygon([(x + 18, y + 26) for x, y in body_poly], fill=120)
    im.paste((60, 50, 40), (0, 0), shadow.filter(ImageFilter.GaussianBlur(25)))
    d.polygon(body_poly, fill=body)
    d.arc([cx - 115, top - 70, cx + 115, top + 90], 0, 180, fill=trim, width=34)
    d.line([(cx - sw // 2, top + 60), (cx - sw // 2 - 40, top + 330)], fill=trim, width=30)
    d.line([(cx + sw // 2, top + 60), (cx + sw // 2 + 40, top + 330)], fill=trim, width=30)
    f = ImageFont.truetype(font("Shrikhand"), int(w * 0.075))
    tw = d.textlength(print_text, font=f)
    d.text((cx - tw / 2, top + int(h * 0.18)), print_text, font=f, fill=trim)
    f2 = ImageFont.truetype(font("ArchivoBlack"), int(w * 0.03))
    s = "EST. 1996 · ATHLETIC DEPT"
    d.text((cx - d.textlength(s, font=f2) / 2, top + int(h * 0.27)), s, font=f2, fill=(40, 60, 100))
    # fabric texture
    a = np.array(im).astype(np.float32)
    a += np.random.default_rng(seed).normal(0, 3, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def jacket(w=2400, h=1600, seed=2):
    """Landscape flat-lay of a chore jacket on wood — wide garment, tests 'never crop the product'."""
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w, 3), np.float32) + np.array([150, 110, 75], np.float32)
    for y in range(0, h, 7):
        a[y:y + 7] *= 0.9 + 0.2 * rng.random()
    a += rng.normal(0, 6, (h, w, 1))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    cx, top = w // 2, 180
    col = (45, 72, 112)
    poly = [(cx - 330, top + 40), (cx - 1050, top + 160), (cx - 1100, top + 520), (cx - 420, top + 420),
            (cx - 400, top + 1280), (cx + 400, top + 1280), (cx + 420, top + 420), (cx + 1100, top + 520),
            (cx + 1050, top + 160), (cx + 330, top + 40), (cx + 120, top), (cx - 120, top)]
    d.polygon(poly, fill=col)
    d.line([(cx, top + 60), (cx, top + 1280)], fill=(30, 50, 80), width=10)
    for i in range(5):
        d.ellipse([cx - 22, top + 200 + i * 220, cx + 22, top + 244 + i * 220], fill=(190, 160, 90))
    for x0 in (cx - 330, cx + 130):
        d.rectangle([x0, top + 700, x0 + 200, top + 900], outline=(30, 50, 80), width=10)
    d.polygon([(cx - 120, top), (cx - 330, top + 40), (cx - 200, top + 260), (cx, top + 60)], fill=(120, 70, 40))
    d.polygon([(cx + 120, top), (cx + 330, top + 40), (cx + 200, top + 260), (cx, top + 60)], fill=(120, 70, 40))
    return im


def logo_detail(w=1600, h=1600):
    im = tee(w=3200, h=4000, seed=3).crop((900, 1250, 2300, 2650)).resize((w, h), Image.LANCZOS)
    return im


def flaw_detail(w=1500, h=1500):
    im = jacket(seed=4).crop((150, 500, 1000, 1350)).resize((w, h), Image.LANCZOS)
    d = ImageDraw.Draw(im, "RGBA")
    for r, a in ((70, 60), (45, 90), (25, 120)):
        d.ellipse([820 - r, 760 - r * 0.7, 820 + r, 760 + r * 0.7], fill=(70, 60, 40, a))
    return im


def model_look(name, w=1400, h=2100, top=(176, 58, 36), bottom=(45, 72, 112), skin=(196, 150, 120), seed=5):
    rng = np.random.default_rng(seed)
    im = _paper(w, h, (120 + rng.integers(0, 40), 130, 120), seed)
    d = ImageDraw.Draw(im)
    for i in range(0, w, 160):  # brick wall
        for j in range(0, h, 80):
            d.rectangle([i + (j // 80 % 2) * 80, j, i + 150 + (j // 80 % 2) * 80, j + 72],
                        outline=(100, 90, 85), width=3)
    cx = w // 2 + rng.integers(-80, 80)
    d.ellipse([cx - 95, 230, cx + 95, 450], fill=skin)
    d.rectangle([cx - 40, 430, cx + 40, 500], fill=skin)
    d.polygon([(cx - 230, 500), (cx + 230, 500), (cx + 280, 1100), (cx - 280, 1100)], fill=top)
    d.polygon([(cx - 230, 500), (cx - 330, 1000), (cx - 260, 1010), (cx - 190, 620)], fill=top)
    d.polygon([(cx + 230, 500), (cx + 330, 1000), (cx + 260, 1010), (cx + 190, 620)], fill=top)
    d.polygon([(cx - 270, 1100), (cx + 270, 1100), (cx + 230, 1880), (cx + 40, 1880), (cx, 1300),
               (cx - 40, 1880), (cx - 230, 1880)], fill=bottom)
    f = ImageFont.truetype(font("Shrikhand"), 70)
    d.text((cx - d.textlength("RC", font=f) / 2, 650), "RC", font=f, fill=(240, 230, 210))
    d.rectangle([cx - 240, 1880, cx - 40, 1940], fill=(240, 240, 240))
    d.rectangle([cx + 40, 1880, cx + 240, 1940], fill=(240, 240, 240))
    return im


def _video_from_frames(frames, out: Path, fps=30, audio: np.ndarray | None = None):
    first = next(frames)
    w, h = first.size
    wav = None
    if audio is not None:
        wav = out.with_suffix(".tmp.wav")
        write_wav(wav, audio)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-"]
    if wav:
        cmd += ["-i", str(wav), "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(first.convert("RGB").tobytes())
    for fr in frames:
        p.stdin.write(fr.convert("RGB").tobytes())
    p.stdin.close()
    p.wait()
    if wav:
        wav.unlink()


def rack_pan(out: Path, dur=6.0, w=1920, h=1080, talk=True):
    rng = np.random.default_rng(8)
    big = _paper(w * 2, h, (90, 80, 70), 8)
    d = ImageDraw.Draw(big)
    d.rectangle([0, 180, w * 2, 200], fill=(170, 170, 170))
    cols = [(176, 58, 36), (45, 72, 112), (232, 222, 198), (90, 110, 60), (200, 160, 60), (30, 30, 30)]
    for i, x in enumerate(range(80, w * 2 - 80, 170)):
        c = cols[i % len(cols)]
        d.line([(x, 190), (x, 260)], fill=(200, 200, 200), width=6)
        d.polygon([(x - 120, 260), (x + 120, 260), (x + 100, 900), (x - 100, 900)], fill=c)
    def gen():
        n = int(dur * 30)
        for i in range(n):
            u = i / n
            x = int(u * w * 0.9 + 6 * math.sin(i * 0.37))
            y = int(4 * math.sin(i * 0.23))
            yield big.crop((x, 20 + y, x + w, 20 + y + h - 40)).resize((w, h))
    audio = None
    if talk:
        t = np.arange(int(dur * SR)) / SR
        syll = (np.sin(2 * np.pi * 4.2 * t) > 0.1).astype(float) * (np.sin(2 * np.pi * 0.7 * t) > -0.6)
        voice = np.sin(2 * np.pi * (140 + 30 * np.sin(2 * np.pi * 1.3 * t)) * t) * syll * 0.25
        voice += np.sin(2 * np.pi * 280 * t) * syll * 0.08
        audio = voice + rng.normal(0, 0.01, t.size)
    _video_from_frames(gen(), out, audio=audio)


def hanger_swing(out: Path, dur=5.0):
    shirt = tee(1080, 1350, seed=11).convert("RGBA")
    bg = _paper(1080, 1920, (60, 70, 66), 12)
    def gen():
        n = int(dur * 30)
        for i in range(n):
            t = i / 30
            ang = 9 * math.sin(t * 2.6) * math.exp(-t * 0.25)
            fr = bg.copy()
            s = shirt.rotate(ang, resample=Image.BICUBIC, center=(540, 40))
            fr.paste(s, (0, 300 + int(10 * math.sin(t * 5))), s)
            ImageDraw.Draw(fr).line([(540, 0), (540, 340)], fill=(200, 200, 200), width=8)
            yield fr
    _video_from_frames(gen(), out)


def make_reference(out: Path, imgs: list[Path], bpm=90, dur=12.0):
    """A synthetic 'reference ad': hard cuts every 2 beats, warm grade, grain, slammed text, boom-bap."""
    from .synth import boombap
    beat = 60 / bpm
    st, _ = boombap(bpm=bpm, bars=6, seed=21)
    wav = out.with_suffix(".tmp.wav")
    write_wav(wav, st[: int(dur * SR)])
    srcs = [Image.open(p).convert("RGB") for p in imgs]
    f = ImageFont.truetype(font("Anton"), 120)
    def gen():
        n = int(dur * 30)
        for i in range(n):
            t = i / 30
            k = int(t / (2 * beat))
            im = srcs[k % len(srcs)]
            s = max(1080 / im.width, 1920 / im.height) * (1 + 0.04 * ((t % (2 * beat)) / (2 * beat)))
            r = im.resize((int(im.width * s) + 1, int(im.height * s) + 1))
            x, y = (r.width - 1080) // 2, (r.height - 1920) // 2
            fr = r.crop((x, y, x + 1080, y + 1920))
            if k % 2 == 0:
                d = ImageDraw.Draw(fr)
                d.text((90, 300), ["NO LOGOS", "JUST VIBES", "EST. 96"][k // 2 % 3], font=f, fill=(250, 240, 220),
                       stroke_width=4, stroke_fill=(0, 0, 0))
            yield fr
    tmp = out.with_suffix(".tmp.mp4")
    _video_from_frames(gen(), tmp)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-i", str(wav), "-vf",
                    "colorbalance=rs=.08:bs=-.08,noise=alls=10:allf=t,format=gbrp,rgbashift=rh=-2:bh=2,format=yuv420p",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)])
    tmp.unlink()
    wav.unlink()


BRIEFS = {
    "90s-commercial": dict(idea="Our 1996 athletic ringer tee and the chore jacket, shot like a lost 90s TV spot.",
                           title="ringer tee spot", product="'96 Athletic Ringer Tee", price="$38",
                           texts={"hook": "Remember when ads were cool?", "lines": ["Ringer tee, '96 cut", "Chore jacket, faded right"],
                                  "cta": "Shop the rack"}),
    "funny-viral": dict(idea="Me telling myself I won't buy another vintage jacket. The jacket:",
                        texts={"hook": "Me: I have enough jackets", "freeze": "*record scratch*",
                               "lines": ["the jacket:", "zero regrets"], "cta": "It's your turn"}),
    "premium-showcase": dict(idea="Close look at the chore jacket: fabric, buttons, fade, and the one honest mark.",
                             product="Chore Jacket, 1990s", price="$120",
                             flaw_note="small mark near the cuff — shown up close, priced in",
                             texts={"hook": "The Chore Jacket", "lines": ["Heavy cotton twill", "Original brass buttons", "Natural fade"],
                                    "cta": "One of one"}),
    "drop-announcement": dict(idea="Vol. 3 drops Friday 7pm. Ringer tees + chore jackets.", drop_date="Friday 7PM",
                              texts={"hook": "Vol. 3 is coming", "lines": ["Ringers", "Chore jackets", "1 of 1 pieces"],
                                     "cta": "Friday 7PM"}),
    "bts-thrift-story": dict(idea="How we found this jacket: 6am bins, one rack, one lucky pull.",
                             flaw_note="small mark near the cuff, shown honestly",
                             texts={"hook": "6am. One rack. One lucky pull.", "lines": ["found it.", "washed, fixed, photographed"],
                                    "cta": "Now on the site"}),
    "ai-lookbook": dict(idea="Vol. 3 lookbook with Maya and Leo.",
                        texts={"hook": "Vol. 3 Lookbook", "cta": "Shop the looks"}),
}


def make_demo_project(proj: Path, skill: str = "90s-commercial") -> Path:
    import yaml
    fd = proj / "footage"
    fd.mkdir(parents=True, exist_ok=True)
    if not (fd / "hero_product_ringer-tee.jpg").exists():
        tee().save(fd / "hero_product_ringer-tee.jpg", quality=92)
        jacket().save(fd / "product_flatlay_chore-jacket.jpg", quality=92)
        logo_detail().save(fd / "detail_logo.jpg", quality=92)
        flaw_detail().save(fd / "flaw_cuff-mark.jpg", quality=92)
        model_look("maya", seed=5).save(fd / "model-maya_look1.jpg", quality=92)
        model_look("maya", top=(232, 222, 198), bottom=(30, 30, 30), seed=6).save(fd / "model-maya_look2.jpg", quality=92)
        model_look("leo", top=(45, 72, 112), bottom=(150, 120, 80), skin=(150, 105, 80), seed=7).save(
            fd / "model-leo_look1.jpg", quality=92)
        model_look("leo", top=(176, 58, 36), bottom=(45, 72, 112), skin=(150, 105, 80), seed=8).save(
            fd / "model-leo_look2.jpg", quality=92)
        rack_pan(fd / "bts_thrift_rack.mp4")
        hanger_swing(fd / "hook_funny_hanger.mp4")
    if not (proj / "reference.mp4").exists() and skill == "90s-commercial":
        make_reference(proj / "reference.mp4", [fd / "model-maya_look1.jpg", fd / "hero_product_ringer-tee.jpg",
                                                 fd / "model-leo_look1.jpg", fd / "detail_logo.jpg"])
    brief = {"skill": skill, **BRIEFS.get(skill, BRIEFS["90s-commercial"])}
    (proj / "brief.yaml").write_text(yaml.safe_dump(brief, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return proj


def turn_video(out: Path, mode: str = "spin", dur: float = 10.0) -> Path:
    """Synthetic phone video of a hanging tee turning in front of a wall (for ghost-video tests).
    mode 'spin' = 1.6 turns slowing down; 'swing' = twisting ±70° back and forth."""
    from . import ghost as G
    W_, H_, fps = 1080, 1920, 30
    def cut(img):
        a = G._classical_alpha(img)
        rgba = img.convert("RGBA")
        rgba.putalpha(Image.fromarray((a * 255).astype(np.uint8)))
        return rgba.crop(rgba.getbbox())
    front = cut(tee(1200, 1500, seed=1))
    back = cut(tee(1200, 1500, seed=2, print_text="96"))
    back = back.resize((int(back.width * front.height / back.height), front.height))
    rng = np.random.default_rng(3)
    wall = np.zeros((H_, W_, 3), np.float32) + np.array([212, 206, 196], np.float32)
    yy = np.linspace(-1, 1, H_)[:, None]
    xx = np.linspace(-1, 1, W_)[None, :]
    wall *= (1 - 0.18 * (xx ** 2 + 0.6 * yy ** 2))[..., None]
    wall = Image.fromarray(np.clip(wall, 0, 255).astype(np.uint8)).convert("RGBA")
    ImageDraw.Draw(wall).line([(540, 0), (540, 330)], fill=(60, 60, 60, 255), width=4)
    scale = 0.5 * H_ / front.height
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_}x{H_}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(dur * fps)):
        t = i / fps
        if mode == "spin":
            yaw = 360 * 1.6 * (1 - math.exp(-t / 6)) / (1 - math.exp(-dur / 6))
        else:
            yaw = 70 * math.sin(2 * math.pi * t / 3.4) * math.exp(-t / 25)
        yn = (yaw + 180) % 360 - 180
        g, ang = (front, yn) if abs(yn) <= 90 else (back, yn - math.copysign(180, yn))
        fr = wall.copy()
        G.project(g, float(np.clip(ang, -84, 84)), 0.8 * math.sin(t * 2), scale,
                  540 + 14 * math.sin(2 * math.pi * t / 2.1), 330 + g.height * scale / 2, fr)
        a = np.array(fr.convert("RGB"), np.float32) + rng.normal(0, 3, (H_, W_, 3))
        p.stdin.write(np.clip(a, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    return out

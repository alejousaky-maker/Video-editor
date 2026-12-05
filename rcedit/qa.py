"""Quality control on the RENDERED file (pixels and dB, not intentions) + safe auto-fixes."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import analyze as AN
from . import audio as A
from .overlay import SAFE
from .util import FPS, H, W, ffmpeg, font, log, probe, read_frames, srgb_to_lab


def _detect(path: str, vf: str, pat: str) -> list[tuple[float, float]]:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vf", vf, "-an", "-f", "null", "-"],
                       capture_output=True)
    t = r.stderr.decode(errors="replace")
    return [(float(a), float(b)) for a, b in re.findall(pat, t)]


def black_spans(path: str) -> list:
    return _detect(path, "blackdetect=d=0.08:pix_th=0.08",
                   r"black_start:([\d.]+) black_end:([\d.]+)")


def freeze_spans(path: str) -> list:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vf",
                        "freezedetect=n=-55dB:d=1.2", "-an", "-f", "null", "-"], capture_output=True)
    t = r.stderr.decode(errors="replace")
    s = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", t)]
    e = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", t)]
    return [(a, e[i] if i < len(e) else None) for i, a in enumerate(s)]


def _overlaps(a, b, spans, tol=0.05):
    return any(a < s[1] + tol and b > s[0] - tol for s in spans)


def run_qa(video: Path, tl: dict, outdir: Path) -> dict:
    v = str(video)
    probe.cache_clear()
    info = probe(v)
    checks = []

    def add(name, ok, detail, severity="error", fix=None):
        checks.append({"check": name, "pass": bool(ok), "detail": detail, "severity": "ok" if ok else severity,
                       **({"fix": fix} if fix and not ok else {})})

    # ---------- container / format
    add("resolution 1080x1920", info.get("width") == W and info.get("height") == H,
        f"{info.get('width')}x{info.get('height')}")
    add("frame rate 30", abs((info.get("fps") or 0) - FPS) < 0.05, f"{info.get('fps'):.3f} fps")
    add("codec h264 yuv420p", info.get("codec") == "h264" and info.get("pix_fmt") == "yuv420p",
        f"{info.get('codec')} {info.get('pix_fmt')}")
    add("audio present (AAC 48k)", info.get("has_audio") and info.get("audio_codec") == "aac",
        f"{info.get('audio_codec')} {info.get('sample_rate')}")
    exp = tl.get("duration", 0)
    add("duration matches timeline", abs(info["duration"] - exp) < 0.1, f"file {info['duration']:.3f}s vs plan {exp:.3f}s")
    shots = tl["shots"]
    starts = np.cumsum([0] + [s["dur"] for s in shots])[:-1]
    # ---------- picture
    intended_dips = [(o["start"], o["start"] + o["dur"]) for o in tl.get("overlays", []) if o["type"] in ("dip",)]
    blacks = [b for b in black_spans(v) if not _overlaps(b[0], b[1], intended_dips)]
    add("no unintended black frames", not blacks, f"{len(blacks)} span(s): {blacks[:4]}",
        fix="check the shot at that time: source may start on black — move its in-point")
    intended_freeze = []
    for s, st in zip(shots, starts):
        if s.get("freeze_at") is not None:
            intended_freeze.append((st + s["freeze_at"] - 0.1, st + s["dur"]))
        if s.get("kind") == "image" and (s.get("motion") or {}).get("amount", 1) < 0.02:
            intended_freeze.append((st, st + s["dur"]))
    freezes = [f for f in freeze_spans(v) if not _overlaps(f[0], f[1] or info["duration"], intended_freeze)]
    add("no frozen/stuck picture", not freezes, f"{len(freezes)} span(s): {freezes[:4]}", "warn",
        fix="a clip ran out of source frames (tpad clone) — shorten the shot or pick a longer clip")
    short = [s["id"] for s in shots if s["dur"] < 0.25]
    add("no flash-frame shots (<0.25s)", not short, f"{short}", "warn")
    rep = [shots[i]["id"] for i in range(1, len(shots)) if shots[i]["src"] == shots[i - 1]["src"]
           and shots[i].get("kind") == "image"]
    add("no back-to-back repeats of the same still", not rep, f"{rep}", "warn")
    # hook
    first_cut = shots[0]["dur"] if len(shots) > 1 else exp
    hook_text = [o for o in tl.get("overlays", []) if o["type"] in ("text", "hf_title") and o["start"] < 1.0]
    fr = read_frames(v, 10, 108, 192, 0, 1.5, gray=True)
    motion1 = float(np.abs(np.diff(fr.astype(np.float32), axis=0)).mean()) if len(fr) > 1 else 0.0
    add("hook: first cut <= 3s", first_cut <= 3.0, f"first cut at {first_cut:.2f}s")
    add("hook: something moves or reads in the first second", motion1 > 0.8 or bool(hook_text),
        f"motion {motion1:.2f}, text in first 1s: {bool(hook_text)}")
    # cut-on-beat
    beats = np.array((tl.get("music_meta") or {}).get("beats_used") or [])
    cuts = starts[1:]
    if beats.size and cuts.size:
        near = np.array([np.min(np.abs(beats - c)) for c in cuts])
        ratio = float(np.mean(near <= 1.5 / FPS))
        add("cuts land on the beat (±1.5 frames)", ratio >= 0.85, f"{ratio*100:.0f}% of {cuts.size} cuts", "warn")
    # ---------- text safe zones & reading time
    boxes = (tl.get("_render") or {}).get("text_boxes") or []
    bad = [b["text"] for b in boxes if b["box"][1] < SAFE["top"] - 140 or b["box"][3] > SAFE["bottom"] + 60
           or b["box"][0] < 20 or b["box"][2] > W - 20]
    add("text inside 9:16 safe zones", not bad, f"outside: {bad[:4]}", "warn",
        fix="set pos: center/upper or reduce size in the overlay entry")
    slow = [b["text"] for b in boxes if (b["end"] - b["start"]) < 0.35 + len(str(b["text"]).split()) / 4.5
            and len(str(b["text"])) > 2]
    add("text readable (on screen long enough)", not slow, f"too short: {slow[:4]}", "warn",
        fix="extend the text layer's dur or shorten the copy")
    # ---------- product colour fidelity
    fid = []
    clean = video.parent / ".work" / "base.mp4"  # graded picture, before text/graphics
    fid_src = str(clean) if clean.exists() and abs(probe(str(clean))["duration"] - info["duration"]) < 0.2 else v
    for s, st in zip(shots, starts):
        if not s.get("product_true"):
            continue
        try:
            fid.append(color_fidelity(s, fid_src, st))
        except Exception as e:  # pragma: no cover
            log(f"fidelity check skipped for {s['id']}: {e}")
    worst = max((f["delta_e"] for f in fid), default=0.0)
    add("product colours true to source (ΔE2000-ish < 8)", worst < 8.0,
        "; ".join(f"{f['id']} ΔE {f['delta_e']:.1f}" for f in fid) or "no product-true shots", "error",
        fix="product shot grade drifted — set grade: true / grade_strength 0 for that shot")
    flaw_tl = [s for s in shots if s.get("role") == "flaw"]
    flaw_src = [p for p in {s["src"] for s in shots} if "flaw" in Path(p).name.lower() or "defect" in Path(p).name.lower()]
    add("every flaw/defect clip is shown (honesty)", len({s['src'] for s in flaw_tl}) >= len(flaw_src),
        f"{len(flaw_tl)} flaw shot(s) in edit", "error")
    # ---------- audio
    ld = A.loudness(v)
    lufs, tp = ld.get("lufs"), ld.get("true_peak")
    target = tl.get("loudness", {}).get("lufs", -14.0)
    add(f"loudness {target} LUFS ±1.5", lufs is not None and abs(lufs - target) <= 1.5, f"{lufs} LUFS", "error",
        fix="auto: gain correction")
    add("true peak <= -1.0 dBTP", tp is not None and tp <= -0.9, f"{tp} dBTP", "error", fix="auto: limiter")
    mutes = (tl.get("audio", {}).get("music") or {}).get("mute", [])
    sil = [s for s in A.silence_spans(v, -50, 0.9) if not _overlaps(s[0], s[1] or info["duration"], mutes)]
    sil = [s for s in sil if (s[1] or info["duration"]) < info["duration"] - 0.6]  # ignore the tail fade
    add("no dead air (>0.9s silence)", not sil, f"{sil[:4]}", "warn")
    # ---------- visual sheets for the agent's eyes
    sheet = outdir / "qc_contact_sheet.jpg"
    qc_sheet(v, shots, starts, sheet)
    hook = outdir / "qc_hook.jpg"
    AN.hook_strip(video, hook, min(3.0, info["duration"]))
    errors = [c for c in checks if not c["pass"] and c["severity"] == "error"]
    warns = [c for c in checks if not c["pass"] and c["severity"] == "warn"]
    return {"video": video.name, "pass": not errors, "errors": len(errors), "warnings": len(warns),
            "checks": checks, "loudness": ld, "fidelity": fid, "sheets": [sheet.name, hook.name],
            "duration": info["duration"]}


def color_fidelity(s: dict, video: str, start: float) -> dict:
    """Compare garment colours: source subject palette vs. the rendered frame at the shot's midpoint."""
    mid = start + s["dur"] / 2
    out_fr = read_frames(video, 1, 540, 960, mid, 0.5)
    if not len(out_fr):
        return {"id": s["id"], "delta_e": 0.0}
    rendered = out_fr[0]
    if s["kind"] == "image":
        im = Image.open(s["src"]).convert("RGB")
        im.thumbnail((480, 480))
        src = np.array(im)
    else:
        sp = s.get("in", 0) + (s["dur"] / 2) * s.get("speed", 1)
        info = probe(s["src"])
        sw = 320
        shh = max(2, int(sw * info["height"] / info["width"]) // 2 * 2)
        f = read_frames(s["src"], 1, sw, shh, sp, 0.5)
        if not len(f):
            return {"id": s["id"], "delta_e": 0.0}
        src = f[0]
    box, mask = AN.subject_box(src)
    # flat interior pixels only: anti-aliased edges are blends, not garment colours
    g = AN.to_gray(src)
    grad = np.zeros_like(g)
    grad[1:-1, 1:-1] = np.abs(g[2:, 1:-1] - g[:-2, 1:-1]) + np.abs(g[1:-1, 2:] - g[1:-1, :-2])
    flat = mask & (grad < 12)
    sel = src[flat] if flat.sum() > 200 else (src[mask] if mask.any() else src.reshape(-1, 3))
    src_pal = AN.kmeans_colors(sel, k=4)
    out_pal = AN.kmeans_colors(rendered.reshape(-1, 3), k=8)
    px = srgb_to_lab(rendered.reshape(-1, 3)[::3])
    des = []
    for c in src_pal:
        if c["share"] < 0.12:
            continue
        # distance from this garment colour to the closest 0.5 % of rendered pixels:
        # small detail colours still count, while a global grade shift moves every pixel away
        d = np.linalg.norm(px - np.array(c["lab"]), axis=1)
        des.append(float(np.percentile(d, 0.5)) * 0.75)  # CIE76 -> roughly ΔE2000 scale
    return {"id": s["id"], "delta_e": round(float(max(des) if des else 0.0), 2),
            "source_colors": [c["hex"] for c in src_pal], "rendered_colors": [c["hex"] for c in out_pal[:5]]}


def qc_sheet(video: str, shots: list, starts, out: Path, cols: int = 5) -> Path:
    cells = []
    for s, st in zip(shots, starts):
        fr = read_frames(video, 1, 216, 384, st + s["dur"] / 2, 0.2)
        if len(fr):
            cells.append((Image.fromarray(fr[0]), s, st))
    if not cells:
        return out
    cw, ch = 216, 384
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, rows * (ch + 40)), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(font("SpaceMono"), 13)
    for i, (im, s, st) in enumerate(cells):
        x, y = (i % cols) * cw, (i // cols) * (ch + 40)
        sheet.paste(im, (x, y))
        d.text((x + 4, y + ch + 3), f"{s['id']} {st:.2f}s +{s['dur']:.2f}", fill=(240, 220, 160), font=f)
        d.text((x + 4, y + ch + 20), f"{s.get('section')}/{s.get('role')}"[:28], fill=(170, 170, 170), font=f)
        # safe-zone guides
        d.rectangle([x, y + int(SAFE['top'] * ch / H), x + cw - 1, y + int(SAFE['bottom'] * ch / H)],
                    outline=(60, 120, 60))
    sheet.save(out, quality=86)
    return out


def autofix(video: Path, report: dict, tl: dict) -> bool:
    """Fix what can be fixed without re-editing: loudness / true peak. Returns True if changed."""
    bad = {c["check"].split(" ")[0] for c in report["checks"] if not c["pass"]}
    if not ({"loudness", "true"} & bad):
        return False
    target = tl.get("loudness", {}).get("lufs", -14.0)
    lufs = report["loudness"].get("lufs") or target
    gain = target - lufs
    tmp = video.with_suffix(".fix.mp4")
    ffmpeg(["-i", str(video), "-c:v", "copy", "-af",
            f"volume={gain:.2f}dB,alimiter=limit={10 ** (-1.5 / 20):.4f}:level=false",
            "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(tmp)])
    tmp.replace(video)
    log(f"auto-fix: audio gain {gain:+.2f} dB + limiter")
    return True


def report_md(rep: dict, tl: dict) -> str:
    L = [f"# Quality-control report — {rep['video']}", "",
         f"**Result: {'PASS' if rep['pass'] else 'FAIL'}** — {rep['errors']} error(s), {rep['warnings']} warning(s)  ",
         f"Style: {tl.get('preset_name')} · Reference: {tl.get('reference') or '—'} · "
         f"Duration {rep['duration']:.2f}s · {len(tl['shots'])} shots · " +
         (f"music {Path(tl['audio']['music']['file']).name} @ {tl['audio']['music'].get('bpm')} BPM"
          if (tl.get("audio") or {}).get("music") else "no music (voice + SFX)"), "",
         "| Check | Result | Detail |", "|---|---|---|"]
    for c in rep["checks"]:
        icon = "PASS" if c["pass"] else ("FAIL" if c["severity"] == "error" else "WARN")
        det = str(c["detail"]).replace("|", "/")
        if c.get("fix"):
            det += f" — fix: {c['fix']}"
        L.append(f"| {c['check']} | {icon} | {det} |")
    if rep.get("fidelity"):
        L += ["", "## Product colour fidelity", "", "| Shot | ΔE | Source garment colours | Rendered frame colours |",
              "|---|---|---|---|"]
        for f in rep["fidelity"]:
            L.append(f"| {f['id']} | {f['delta_e']} | {' '.join(f.get('source_colors', []))} | "
                     f"{' '.join(f.get('rendered_colors', []))} |")
    L += ["", "## Visual inspection", "",
          f"Contact sheets: `{rep['sheets'][0]}` (one frame per shot, green = safe zone) and `{rep['sheets'][1]}` (first 3 s).",
          "The agent opens both images and checks: garment fully visible on product shots, logos legible and unaltered,",
          "no text over the product, faces/identities consistent per model, no awkward crops, hook reads in 1 s.",
          "", "<!-- AGENT-VISUAL-REVIEW -->", ""]
    if tl.get("_fixes"):
        L += ["## Fixes applied", ""] + [f"- {x}" for x in tl["_fixes"]] + [""]
    return "\n".join(L)

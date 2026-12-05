"""Republic Clothes editing system — command line.

  ./rc make projects/my-drop                       # footage/ + brief.yaml (+ reference.mp4) -> out/
  ./rc make projects/x --skill funny-viral --idea "..."  # brief on the command line
  ./rc analyze-ref clip.mp4                         # reusable style profile
  ./rc render projects/x/out/project/timeline.json  # re-render an edited timeline
  ./rc presets | ./rc doctor | ./rc setup | ./rc demo
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

from . import analyze as AN
from . import deliver as DL
from . import plan as PL
from . import qa as QA
from .overlay import brand_style_overrides
from .render import render_timeline
from .util import (ASSETS, BRAND, ROOT, EditError, dump_json, load_yaml, log, media_kind, probe)

STYLE_DIR = ROOT / "styles"  # saved reference style profiles


def load_brand() -> dict:
    p = BRAND / "brand.yaml"
    return load_yaml(p) if p.exists() else {}


def load_brief(proj: Path, args) -> dict:
    brief = {}
    for name in ("brief.yaml", "brief.yml"):
        if (proj / name).exists():
            brief = load_yaml(proj / name)
            break
    if not brief.get("idea") and (proj / "idea.txt").exists():
        brief["idea"] = (proj / "idea.txt").read_text(encoding="utf-8").strip()
    for k in ("idea", "skill", "duration", "music", "reference", "style_profile", "title"):
        v = getattr(args, k, None)
        if v:
            brief[k] = v
    brief["_base"] = str(proj)
    brief.setdefault("skill", "90s-commercial")
    brief.setdefault("texts", {})
    return brief


def auto_copy(brief: dict, preset: dict) -> None:
    """Fill missing on-screen copy from the preset's copy bank (Claude normally writes this in brief.yaml)."""
    bank = preset.get("copy", {})
    t = brief["texts"]
    idea = brief.get("idea", "")
    if not t.get("hook"):
        t["hook"] = (bank.get("hook") or ["Back in '96 this was a flex"])[abs(hash(idea)) % len(bank.get("hook", [1]))]
    if not t.get("lines"):
        t["lines"] = list(bank.get("lines", []))
    if not t.get("cta"):
        t["cta"] = bank.get("cta", "Link in bio")


def find_footage(proj: Path) -> list[Path]:
    d = proj / "footage"
    if not d.exists():
        d = proj
    files = [p for p in sorted(d.rglob("*")) if p.is_file() and media_kind(p) in ("image", "video")
             and not p.name.startswith("reference") and "out" not in p.relative_to(proj).parts]
    return files


def find_reference(proj: Path, brief: dict) -> Path | None:
    if brief.get("reference"):
        p = Path(brief["reference"])
        return p if p.is_absolute() else proj / p
    for p in sorted(proj.glob("reference*")):
        if media_kind(p) == "video":
            return p
    return None


def footage_cache(files: list[Path], cache: Path) -> list[dict]:
    old = {}
    if cache.exists():
        try:
            old = {c["path"]: c for c in json.loads(cache.read_text())}
        except Exception:
            old = {}
    out, todo = [], []
    for f in files:
        c = old.get(str(f))
        if c and c.get("_mtime") == f.stat().st_mtime and c.get("kind") != "error":
            out.append(c)
        else:
            todo.append(f)
    if todo:
        log(f"analysing {len(todo)} footage file(s) ...")
        for c in AN.analyze_footage(todo):
            c["_mtime"] = Path(c["path"]).stat().st_mtime
            out.append(c)
    order = {str(f): i for i, f in enumerate(files)}
    out.sort(key=lambda c: order.get(c["path"], 0))
    dump_json(out, cache)
    return out


def next_version(out_dir: Path, slug: str) -> Path:
    n = 1
    while (out_dir / f"{slug}_v{n}.mp4").exists():
        n += 1
    return out_dir / f"{slug}_v{n}.mp4"


def cmd_make(args) -> int:
    t0 = time.time()
    proj = Path(args.project).resolve()
    if not proj.exists():
        raise EditError(f"project folder {proj} not found")
    ensure_assets()
    brand = load_brand()
    brand_style_overrides(brand)
    brief = load_brief(proj, args)
    preset = PL.load_preset(brief["skill"])
    # lasting notes (free247editor-style "my rules"): brand/overrides.yaml beats preset defaults
    ov = load_yaml(BRAND / "overrides.yaml") if (BRAND / "overrides.yaml").exists() else {}
    preset = PL.deep_merge(preset, ov.get("all") or {})
    preset = PL.deep_merge(preset, (ov.get("skills") or {}).get(brief["skill"]) or {})
    out_dir = proj / "out"
    work = out_dir / ".work"
    out_dir.mkdir(parents=True, exist_ok=True)
    # reference -> style profile
    ref = find_reference(proj, brief)
    prof = None
    if brief.get("style_profile"):
        sp = Path(brief["style_profile"])
        sp = sp if sp.exists() else STYLE_DIR / f"{brief['style_profile']}.json"
        prof = json.loads(sp.read_text())
        log(f"using saved style profile {sp.name}")
    elif ref and ref.exists():
        prof_path = out_dir / "reference" / "style_profile.json"
        if prof_path.exists() and prof_path.stat().st_mtime > ref.stat().st_mtime:
            prof = json.loads(prof_path.read_text())
        else:
            prof = AN.analyze_reference(ref, out_dir / "reference")
        save_style(prof, ref.stem if ref.stem != "reference" else proj.name)
    if prof:
        preset = PL.apply_reference(preset, prof, float(brief.get("reference_strength", 0.7)))
    auto_copy(brief, preset)
    files = find_footage(proj)
    if not files:
        raise EditError(f"no footage in {proj}/footage — drop photos/clips there")
    clips = footage_cache(files, work / "footage.json")
    tl = PL.build_timeline(clips, preset, brief, work)
    PL.ref_grade_into_shots(tl)
    if brief.get("captions", preset.get("captions", False)):
        from .transcribe import add_captions
        add_captions(tl)
    slug = re.sub(r"[^a-z0-9]+", "-", (brief.get("title") or proj.name).lower()).strip("-") or "edit"
    video = next_version(out_dir, slug)
    fixes = []
    for attempt in range(3):
        render_timeline(tl, video, work, jobs=args.jobs)
        rep = QA.run_qa(video, tl, out_dir)
        if QA.autofix(video, rep, tl):
            fixes.append("audio loudness/true-peak corrected (gain + limiter)")
            rep = QA.run_qa(video, tl, out_dir)
        changed = False
        for f in rep.get("fidelity", []):
            if f["delta_e"] >= 8.0:
                for s in tl["shots"]:
                    if s["id"] == f["id"] and s.get("grade_strength", 1) > 0:
                        s["grade"], s["grade_strength"] = "true", 0.0
                        s.pop("grade_extra", None)
                        fixes.append(f"{s['id']}: colour drift ΔE {f['delta_e']} -> grade removed, re-rendered")
                        changed = True
        frozen = [c for c in rep["checks"] if c["check"].startswith("no frozen") and not c["pass"]]
        if frozen and attempt == 0:
            changed |= _fix_frozen(tl, rep, fixes)
        if not changed:
            break
        log("QA found fixable issues — re-rendering ...")
    tl["_fixes"] = fixes
    # deliverables
    texts = brief.get("texts", {})
    thumb = DL.pick_thumbnail(video, tl, out_dir, brief.get("thumbnail_text") or texts.get("hook"))
    caption = DL.write_caption(tl, brand)
    (out_dir / "caption.txt").write_text(caption, encoding="utf-8")
    proj_files = DL.write_project(tl, out_dir)
    md = QA.report_md(rep, tl)
    md += ("\n## Thumbnail suggestion\n\n"
           f"`thumbnail.jpg` — shot {thumb['chosen']['shot'] if thumb['chosen'] else '?'} at "
           f"{thumb['chosen']['t'] if thumb['chosen'] else '?'}s (alternates: {', '.join(thumb['files'][1:])}).\n")
    (out_dir / "qc_report.md").write_text(md, encoding="utf-8")
    dump_json(rep, out_dir / "qc_report.json")
    summary = {"video": str(video), "qc": "PASS" if rep["pass"] else "FAIL", "errors": rep["errors"],
               "warnings": rep["warnings"], "thumbnail": str(out_dir / "thumbnail.jpg"),
               "caption": str(out_dir / "caption.txt"), "project": [str(out_dir / p) for p in proj_files],
               "qc_report": str(out_dir / "qc_report.md"), "seconds": round(time.time() - t0, 1),
               "sheets": [str(out_dir / s) for s in rep["sheets"]]}
    dump_json(summary, out_dir / "delivery.json")
    print(json.dumps(summary, indent=2))
    return 0 if rep["pass"] else 2


def _fix_frozen(tl: dict, rep: dict, fixes: list) -> bool:
    import numpy as np
    starts = np.cumsum([0] + [s["dur"] for s in tl["shots"]])[:-1]
    det = next(c for c in rep["checks"] if c["check"].startswith("no frozen"))["detail"]
    spans = [tuple(map(float, m)) for m in re.findall(r"\(([\d.]+), ([\d.]+)\)", det)]
    changed = False
    for a, b in spans:
        for s, st in zip(tl["shots"], starts):
            if st <= a < st + s["dur"] and s["kind"] == "video":
                s["speed"] = round(max(0.5, min(1.0, s.get("speed", 1) * 0.75)), 3)  # stretch the clip less
                s["in"] = max(0.0, s.get("in", 0) - s["dur"] * 0.5)
                fixes.append(f"{s['id']}: source ran out — moved in-point earlier")
                changed = True
            elif st <= a < st + s["dur"] and s["kind"] == "image":
                s.setdefault("motion", {})["amount"] = max(0.06, (s.get("motion") or {}).get("amount", 0.05))
                fixes.append(f"{s['id']}: still looked frozen — stronger camera move")
                changed = True
    return changed


def save_style(prof: dict, name: str) -> Path:
    STYLE_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "reference"
    p = STYLE_DIR / f"{slug}.json"
    dump_json(prof, p)
    log(f"style profile saved as styles/{p.name} (reuse with style_profile: {slug})")
    return p


def cmd_analyze_ref(args) -> int:
    ref = Path(args.video).resolve()
    out = Path(args.out) if args.out else ROOT / "styles" / (ref.stem + "_analysis")
    prof = AN.analyze_reference(ref, out)
    p = save_style(prof, args.name or ref.stem)
    print(json.dumps({"profile": str(p), "sheets": [str(out / "contact_sheet.jpg"), str(out / "hook_frames.jpg"),
                                                     str(out / "pacing.png")], "recipe": prof["recipe"]}, indent=2))
    return 0


def cmd_render(args) -> int:
    tlp = Path(args.timeline).resolve()
    tl = json.loads(tlp.read_text())
    if getattr(args, "redo_memes", False):
        from .memes import strip
        strip(tl)
    brand_style_overrides(load_brand())
    out_dir = tlp.parent.parent
    work = out_dir / ".work"
    slug = re.sub(r"[^a-z0-9]+", "-", (tl.get("brief", {}).get("title") or out_dir.parent.name).lower()).strip("-")
    video = Path(args.out) if args.out else next_version(out_dir, slug or "edit")
    tl["duration"] = round(sum(s["dur"] for s in tl["shots"]), 4)
    render_timeline(tl, video, work, jobs=args.jobs)
    rep = QA.run_qa(video, tl, out_dir)
    if QA.autofix(video, rep, tl):
        rep = QA.run_qa(video, tl, out_dir)
    (out_dir / "qc_report.md").write_text(QA.report_md(rep, tl), encoding="utf-8")
    DL.write_project(tl, out_dir)
    print(json.dumps({"video": str(video), "qc": "PASS" if rep["pass"] else "FAIL",
                      "errors": rep["errors"], "warnings": rep["warnings"]}, indent=2))
    return 0 if rep["pass"] else 2


def cmd_qa(args) -> int:
    v = Path(args.video).resolve()
    tl = json.loads(Path(args.timeline).read_text())
    rep = QA.run_qa(v, tl, v.parent)
    print(QA.report_md(rep, tl))
    return 0 if rep["pass"] else 2


def cmd_presets(args) -> int:
    for name in PL.list_presets():
        p = PL.load_preset(name)
        print(f"{name:22s} {p.get('name', '')} — {p.get('description', '')}")
    return 0


def ensure_assets() -> None:
    cat = ASSETS / "audio" / "rc" / "catalog.json"
    music = list((ASSETS / "audio" / "rc" / "music").glob("*.wav"))
    if not cat.exists() or len(music) < 3:
        log("generating Republic Clothes sound kit (one-time, ~30 s) ...")
        from .synth import build_assets
        build_assets()


def cmd_setup(args) -> int:
    ensure_assets()
    return cmd_doctor(args)


def cmd_doctor(args) -> int:
    rows = []
    for b in ("ffmpeg", "ffprobe"):
        rows.append((b, bool(shutil.which(b)), "required"))
    try:
        import numpy, PIL, yaml  # noqa
        rows.append(("python: numpy, pillow, pyyaml", True, "required"))
    except ImportError as e:
        rows.append((f"python deps ({e})", False, "required: pip install -r requirements.txt"))
    rows.append(("node (hyperframes titles)", bool(shutil.which("node")), "optional"))
    hf = ROOT / "tools" / "hf" / "node_modules" / "hyperframes"
    rows.append(("hyperframes (local, telemetry off)", hf.exists(), "optional: scripts/setup_hyperframes.sh"))
    try:
        import faster_whisper  # noqa
        rows.append(("faster-whisper (local captions)", True, "optional"))
    except ImportError:
        rows.append(("faster-whisper (local captions)", False, "optional: pip install faster-whisper"))
    rows.append(("tesseract (OCR of reference text)", AN.tesseract_available(), "optional"))
    rows.append(("sound kit generated", (ASSETS / "audio" / "rc" / "catalog.json").exists(), "run ./rc setup"))
    rows.append(("brand logo (brand/logo.png)", (BRAND / "logo.png").exists(), "recommended"))
    for name, ok, note in rows:
        print(f"  [{'x' if ok else ' '}] {name:40s} {note}")
    print("  Paid APIs: none are used. Nothing is sent over the network during editing.")
    return 0 if all(ok for _, ok, n in rows if n == "required") else 1


def cmd_ghost(args) -> int:
    from .ghost import make_ghost
    front = Path(args.front).resolve()
    back = Path(args.back).resolve() if args.back else None
    out = Path(args.out).resolve() if args.out else front.parent / "ghost"
    r = make_ghost(front, back, out, args.motion, args.dur, args.bg, args.volume, args.neck,
                   not args.remove_hanger, args.fast)
    print(json.dumps(r, indent=2))
    for w in r["warnings"]:
        print(f"[rc] WARNING: {w}", file=sys.stderr)
    return 0 if r["faithful"] else 2


def cmd_ghost_video(args) -> int:
    from .ghost_video import make_turn
    v = Path(args.video).resolve()
    out = Path(args.out).resolve() if args.out else v.parent / "turn"
    kw = {} if args.analyze_only else {"bg": args.bg, "loops": args.loops,
                                       "model": "isnet-general-use" if args.fast else args.model,
                                       "style": args.style, "hold": args.hold, "turn": args.turn,
                                       "photo_front": args.front_photo, "photo_back": args.back_photo,
                                       "tone": args.tone, "remove_hanger": args.remove_hanger,
                                       "front": args.front_face if args.style == "flip" else None,
                                       "front_time": args.front_time, "back_time": args.back_time,
                                       "retime": None if args.retime == "auto" else args.retime == "on"}
    r = make_turn(v, out, args.analyze_only, **kw)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    for a in r["analysis"]["advice"]:
        print(f"[rc] advice: {a}", file=sys.stderr)
    return 0 if r["analysis"]["usable"] else 2


def cmd_demo(args) -> int:
    from .demo import make_demo_project
    proj = make_demo_project(Path(args.dir), args.skill)
    log(f"demo project at {proj}")
    if args.render:
        ns = argparse.Namespace(project=str(proj), skill=args.skill, idea=None, duration=None, music=None,
                                reference=None, style_profile=None, title=None, jobs=args.jobs)
        return cmd_make(ns)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rc", description="Republic Clothes editing system")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="full automated edit for a project folder")
    m.add_argument("project")
    m.add_argument("--skill", help="style preset (see `rc presets`)")
    m.add_argument("--idea")
    m.add_argument("--duration", type=float)
    m.add_argument("--music")
    m.add_argument("--reference")
    m.add_argument("--style-profile", dest="style_profile")
    m.add_argument("--title")
    m.add_argument("--jobs", type=int, default=4)
    m.set_defaults(fn=cmd_make)
    a = sub.add_parser("analyze-ref", help="build a reusable style profile from a reference video")
    a.add_argument("video")
    a.add_argument("--name")
    a.add_argument("--out")
    a.set_defaults(fn=cmd_analyze_ref)
    r = sub.add_parser("render", help="re-render an (edited) timeline.json")
    r.add_argument("timeline")
    r.add_argument("--out")
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--redo-memes", action="store_true",
                   help="re-apply the timeline's `memes` list after you edited a meme's time/text")
    r.set_defaults(fn=cmd_render)
    q = sub.add_parser("qa", help="run QC on a rendered video")
    q.add_argument("video")
    q.add_argument("timeline")
    q.set_defaults(fn=cmd_qa)
    sub.add_parser("presets", help="list editing skills").set_defaults(fn=cmd_presets)
    sub.add_parser("setup", help="generate the sound kit + check dependencies").set_defaults(fn=cmd_setup)
    sub.add_parser("doctor", help="check dependencies").set_defaults(fn=cmd_doctor)
    g = sub.add_parser("ghost", help="floating-garment (invisible mannequin look) from real photos, no generative AI")
    g.add_argument("front", help="front photo (garment flat or on a hanger, plain background, whole garment in frame)")
    g.add_argument("--back", help="back photo -> front/back turntable using only real pixels")
    g.add_argument("--motion", default="auto", choices=["auto", "sway", "turntable", "still"])
    g.add_argument("--dur", type=float, default=6.0)
    g.add_argument("--bg", default="white", help="white | offwhite | paper | transparent | #hex")
    g.add_argument("--volume", type=float, default=1.0, help="edge shading strength 0..1.5")
    g.add_argument("--neck", type=float, default=1.0, help="neckline cavity shadow 0..1.5")
    g.add_argument("--remove-hanger", action="store_true",
                   help="also remove the clothes hanger (off by default: the hanger stays, so the collar looks natural)")
    g.add_argument("--keep-hanger", action="store_true", help=argparse.SUPPRESS)  # old flag; keeping is the default
    g.add_argument("--fast", action="store_true", help="ISNet cut-out (10x faster, plain backgrounds only)")
    g.add_argument("--out")
    g.set_defaults(fn=cmd_ghost)
    gv = sub.add_parser("ghost-video", help="analyse a turning-garment video and render a floating 360 loop")
    gv.add_argument("video")
    gv.add_argument("--analyze-only", action="store_true")
    gv.add_argument("--bg", default="white")
    gv.add_argument("--loops", type=int, default=2)
    gv.add_argument("--model", default="birefnet-general-lite",
                    help="birefnet-general-lite (default, ~13 s/frame on CPU, keeps sleeves on busy backgrounds) | isnet-general-use")
    gv.add_argument("--front-time", dest="front_time", type=float, help="flip style: use the frame at this time as the front")
    gv.add_argument("--back-time", dest="back_time", type=float, help="flip style: use the frame at this time as the back")
    gv.add_argument("--front-face", dest="front_face", default="a", choices=["a", "b"],
                    help="flip style: which detected face is the front (see the faces sheet)")
    gv.add_argument("--style", default="turntable", choices=["flip", "turntable", "loop"],
                    help="turntable: front hold -> turn -> back hold -> turn -> front (default); loop: continuous turn")
    gv.add_argument("--hold", type=float, default=1.2, help="seconds on the front/back views (turntable)")
    gv.add_argument("--front-photo", dest="front_photo", help="photo of the front (or its ./rc ghost PNG) for the front hold")
    gv.add_argument("--back-photo", dest="back_photo", help="photo of the back (or its ./rc ghost PNG) for the back hold")
    gv.add_argument("--tone", default="video", choices=["video", "photo"],
                    help="with photos: match photos to the video's colours (default) or the video to the photos")
    gv.add_argument("--turn", type=float, default=1.8, help="seconds per half turn (turntable)")
    gv.add_argument("--remove-hanger", action="store_true",
                    help="also remove the clothes hanger (off by default: the hanger stays, so the collar looks natural)")
    gv.add_argument("--fast", action="store_true", help="ISNet cut-outs (~10x faster; may drop parts on busy backgrounds)")
    gv.add_argument("--retime", default="auto", choices=["auto", "on", "off"])
    gv.add_argument("--out")
    gv.set_defaults(fn=cmd_ghost_video)
    d = sub.add_parser("demo", help="create a synthetic test project (and render it)")
    d.add_argument("--dir", default=str(ROOT / "projects" / "demo"))
    d.add_argument("--skill", default="90s-commercial")
    d.add_argument("--render", action="store_true")
    d.add_argument("--jobs", type=int, default=4)
    d.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except EditError as e:
        print(f"[rc] ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

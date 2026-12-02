"""Optional HyperFrames title engine: GSAP-animated kinetic typography rendered to transparent WebM.

Used for overlay layers of type "hf_title" when tools/hf is installed (scripts/setup_hyperframes.sh).
Everything stays local: GSAP and fonts are copied into the composition, telemetry is disabled,
and only `hyperframes render` is called (no cloud render, no publish, no HeyGen).
Falls back to the Pillow typography engine when HyperFrames or a Chrome binary is missing.
"""
from __future__ import annotations

import glob
import hashlib
import html
import json
import os
import shutil
import subprocess
from pathlib import Path

from .overlay import POS_Y, STYLES
from .util import FONTS, ROOT, env_no_telemetry, log

HF_DIR = ROOT / "tools" / "hf"
HF_BIN = HF_DIR / "node_modules" / "hyperframes" / "bin" / "hyperframes.mjs"
GSAP = HF_DIR / "node_modules" / "gsap" / "dist" / "gsap.min.js"


def browser_path() -> str | None:
    if os.environ.get("HYPERFRAMES_BROWSER_PATH"):
        return os.environ["HYPERFRAMES_BROWSER_PATH"]
    cands = glob.glob("/opt/pw-browsers/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell")
    for c in cands + [shutil.which(x) or "" for x in ("chromium", "chromium-browser", "google-chrome")]:
        if c and Path(c).exists():
            return c
    return None


def available() -> bool:
    return HF_BIN.exists() and GSAP.exists() and shutil.which("node") is not None and browser_path() is not None


ANIMS = {
    # word-by-word slam (90s spot)
    "slam_words": """tl.from("#t .w", {scale: 2.4, opacity: 0, duration: 0.18, ease: "power4.out", stagger: 0.12}, 0.02);""",
    # letters rise with stagger (drop announcement)
    "rise_letters": """tl.from("#t .c", {yPercent: 110, opacity: 0, duration: 0.35, ease: "back.out(2)", stagger: 0.025}, 0.02);""",
    # typewriter (thrift story)
    "typewriter": """tl.from("#t .c", {opacity: 0, duration: 0.01, stagger: 0.04}, 0.05);""",
    # premium: blur-in drift
    "drift": """tl.from("#t", {y: 40, opacity: 0, filter: "blur(10px)", duration: 0.9, ease: "power2.out"}, 0);""",
    # wobbly sticker pop (funny)
    "wobble": """tl.from("#t", {scale: 0, rotation: -12, duration: 0.35, ease: "back.out(3)"}, 0)
          .to("#t", {rotation: 3, duration: 0.25, yoyo: true, repeat: 5, ease: "sine.inOut"}, 0.35);""",
}


def _markup(text: str, split: str) -> str:
    """Word/letter spans for GSAP; an explicit newline in the copy becomes a line break."""
    lines = []
    for line in text.split("\n"):
        if split == "words":
            lines.append(" ".join(f'<span class="w">{html.escape(w)}</span>' for w in line.split()))
        else:
            # letters animate individually but each word stays unbreakable (no "COMIN / G" wraps)
            lines.append(" ".join('<span class="wd">' + "".join(f'<span class="c">{html.escape(c)}</span>' for c in w)
                                  + "</span>" for w in line.split()))
    return "<br>".join(lines)


def composition(spec: dict, assets: Path) -> str:
    st = STYLES.get(spec.get("style", "poster"), STYLES["poster"])
    fam = st["font"]
    shutil.copy(FONTS / f"{fam}.ttf", assets / f"{fam}.ttf")
    shutil.copy(GSAP, assets / "gsap.min.js")
    text = spec["text"].upper() if st.get("case") == "upper" else spec["text"]
    anim = spec.get("hf_anim", "slam_words")
    split = "words" if anim == "slam_words" else "chars"
    y = POS_Y.get(spec.get("pos", "center"), 880)
    sh = st.get("shadow") or (0, None)
    shadow = f"text-shadow:{sh[0]}px {sh[0]}px 0 {sh[1]};" if sh[1] else ""
    stroke = f"-webkit-text-stroke:{st.get('stroke', 0)}px {st.get('stroke_fill')};" if st.get("stroke") else ""
    box = f"background:{st['box']};padding:14px 28px;border-radius:10px;" if st.get("box") else ""
    dur = float(spec["dur"])
    return f"""<!doctype html><html><head><meta charset="UTF-8"><script src="assets/gsap.min.js"></script>
<style>@font-face{{font-family:'{fam}';src:url('assets/{fam}.ttf');}}
html,body{{margin:0;width:1080px;height:1920px;overflow:hidden;background:transparent}}
#root{{width:100%;height:100%;position:relative}}
#wrap{{position:absolute;left:70px;right:70px;top:{y}px;transform:translateY(-50%);text-align:center}}
#t{{display:inline-block;font-family:'{fam}';font-size:{int(spec.get('size') or st['size'])}px;line-height:1.02;
color:{spec.get('color') or st['fill']};letter-spacing:{st.get('tracking', 0)}px;{shadow}{stroke}{box}
transform:rotate({st.get('tilt', 0) * -1}deg)}}
#t .w,#t .c{{display:inline-block}} #t .wd{{display:inline-block;white-space:nowrap}}</style></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{dur:.3f}" data-width="1080" data-height="1920">
<div id="wrap" class="clip" data-start="0" data-duration="{dur:.3f}" data-track-index="0"><div id="t">{_markup(text, split)}</div></div>
</div>
<script>const tl = gsap.timeline({{paused: true}});
{ANIMS.get(anim, ANIMS['slam_words'])}
window.__timelines["main"] = tl; tl.seek(0);</script></body></html>"""


def render_title(spec: dict, cache: Path) -> Path | None:
    """Render one animated title to transparent WebM (cached by content hash)."""
    if not available():
        return None
    key = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    out = cache / f"hf_{key}.webm"
    if out.exists():
        return out
    proj = cache / f"hf_{key}"
    (proj / "assets").mkdir(parents=True, exist_ok=True)
    (proj / "index.html").write_text(composition(spec, proj / "assets"), encoding="utf-8")
    env = env_no_telemetry()
    env["HYPERFRAMES_BROWSER_PATH"] = browser_path() or ""
    r = subprocess.run(["node", str(HF_BIN), "render", str(proj), "--format", "webm", "-o", str(out), "--quiet",
                        "--fps", "30"], capture_output=True, env=env, timeout=600)
    if r.returncode != 0 or not out.exists():
        log(f"hyperframes title failed, falling back to Pillow: {r.stderr.decode(errors='replace')[-400:]}")
        return None
    return out

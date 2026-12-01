"""Optional local captions for kept natural sound (BTS / thrift stories).

Adapted from riecodes/free247editor tools/transcribe_local.py (MIT): faster-whisper word timestamps,
GPU if available else CPU int8. Runs fully offline once the model is cached; skipped when not installed.
"""
from __future__ import annotations

from .util import log


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


_MODEL = None


def _model(name: str = "small"):
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        try:
            _MODEL = WhisperModel(name, device="cuda", compute_type="int8_float16")
        except Exception:
            _MODEL = WhisperModel(name, device="cpu", compute_type="int8")
    return _MODEL


def words(path: str, start: float, dur: float) -> list[dict]:
    import tempfile
    import subprocess
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", path,
                        "-vn", "-ac", "1", "-ar", "16000", tmp.name], check=True)
        segs, _ = _model().transcribe(tmp.name, word_timestamps=True, vad_filter=True)
        return [{"text": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
                for s in segs for w in (s.words or [])]


def add_captions(tl: dict, group: int = 3) -> int:
    """Adds word-group caption layers over shots that keep their source audio."""
    if not available():
        log("captions skipped: faster-whisper not installed (optional, `pip install faster-whisper`)")
        return 0
    n = 0
    for s in tl["shots"]:
        if not s.get("keep_audio"):
            continue
        ws = words(s["src"], s.get("in", 0), s["dur"] * s.get("speed", 1))
        for i in range(0, len(ws), group):
            g = ws[i:i + group]
            a = s["start"] + g[0]["start"] / s.get("speed", 1)
            b = s["start"] + g[-1]["end"] / s.get("speed", 1) + 0.08
            tl["overlays"].append({"type": "text", "text": " ".join(w["text"] for w in g), "style": "caption",
                                   "anim": "none", "pos": "upper", "start": round(a, 3),
                                   "dur": round(max(0.3, min(b, s["start"] + s["dur"]) - a), 3), "z": 15})
            n += 1
    return n

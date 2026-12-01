"""Shared helpers: paths, subprocess, ffprobe, raw frame/audio IO."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
PRESETS = ROOT / "presets"
BRAND = ROOT / "brand"

W, H, FPS = 1080, 1920, 30
SR = 48000

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff", ".bmp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


class EditError(RuntimeError):
    pass


def log(msg: str) -> None:
    print(f"[rc] {msg}", flush=True)


def require_bin(name: str) -> str:
    p = shutil.which(name)
    if not p:
        raise EditError(f"'{name}' not found on PATH. Install it (free): e.g. `sudo apt install ffmpeg`.")
    return p


def run(cmd: list, quiet: bool = True, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, input=input_bytes, capture_output=True)
    if r.returncode != 0:
        tail = r.stderr.decode(errors="replace")[-3000:]
        raise EditError(f"command failed: {' '.join(cmd[:12])} ...\n{tail}")
    return r


def ffmpeg(args: list, quiet: bool = True) -> subprocess.CompletedProcess:
    return run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], quiet)


@lru_cache(maxsize=256)
def probe(path: str) -> dict:
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    d = json.loads(r.stdout)
    info = {"path": path, "duration": float(d.get("format", {}).get("duration", 0) or 0),
            "has_video": False, "has_audio": False}
    for s in d.get("streams", []):
        if s.get("codec_type") == "video" and not info["has_video"]:
            info["has_video"] = True
            w, h = int(s.get("width", 0)), int(s.get("height", 0))
            rot = 0
            for sd in s.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = int(float(sd["rotation"]))
            rot = rot or int(s.get("tags", {}).get("rotate", 0) or 0)
            if abs(rot) % 180 == 90:
                w, h = h, w
            info.update(width=w, height=h, codec=s.get("codec_name"), pix_fmt=s.get("pix_fmt"))
            fr = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
            n, dd = fr.split("/") if "/" in fr else (fr, "1")
            info["fps"] = float(n) / float(dd) if float(dd) else 0.0
            if not info["duration"]:
                info["duration"] = float(s.get("duration", 0) or 0)
        elif s.get("codec_type") == "audio" and not info["has_audio"]:
            info["has_audio"] = True
            info["audio_codec"] = s.get("codec_name")
            info["sample_rate"] = int(s.get("sample_rate", 0) or 0)
    return info


def media_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in VIDEO_EXT:
        return "video"
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    return "other"


def read_frames(path: str, fps: float, w: int, h: int, start: float = 0.0, dur: float | None = None,
                gray: bool = False) -> np.ndarray:
    """Decode frames scaled to w x h (ignores aspect) as uint8 array [n,h,w(,3)]."""
    pf = "gray" if gray else "rgb24"
    args = ["ffmpeg", "-v", "error"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", path]
    if dur:
        args += ["-t", f"{dur:.3f}"]
    single = dur is not None and fps * dur <= 1.5
    if single:  # exact frame grab: the fps filter after an input seek picks unreliable frames
        args += ["-frames:v", "1", "-vf", f"scale={w}:{h}:flags=area"]
    else:
        args += ["-vf", f"setpts=PTS-STARTPTS,fps={fps},scale={w}:{h}:flags=area"]
    args += ["-f", "rawvideo", "-pix_fmt", pf, "-"]
    r = subprocess.run(args, capture_output=True)
    ch = 1 if gray else 3
    buf = np.frombuffer(r.stdout, dtype=np.uint8)
    n = buf.size // (w * h * ch)
    if n == 0:
        return np.zeros((0, h, w) if gray else (0, h, w, 3), np.uint8)
    buf = buf[: n * w * h * ch]
    return buf.reshape((n, h, w) if gray else (n, h, w, 3))


def read_audio(path: str, sr: int = 22050, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    args = ["ffmpeg", "-v", "error"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", path]
    if dur:
        args += ["-t", f"{dur:.3f}"]
    args += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(args, capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def write_wav(path: Path, data: np.ndarray, sr: int = SR) -> Path:
    """Write float32 [-1,1] mono or [n,2] stereo to 16-bit WAV via stdlib."""
    import wave
    a = np.asarray(data, dtype=np.float32)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    a = np.clip(a, -1, 1)
    pcm = (a * 32767).astype("<i2")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def font(name: str) -> str:
    p = FONTS / name
    if not p.suffix:
        p = p.with_suffix(".ttf")
    if not p.exists():
        raise EditError(f"font {name} missing in {FONTS}")
    return str(p)


def load_yaml(path: Path) -> dict:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def dump_json(obj, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_np_default), encoding="utf-8")
    return path


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return round(float(o), 4)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb uint8/float [...,3] -> CIE Lab (D65)."""
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def env_no_telemetry() -> dict:
    e = dict(os.environ)
    e.update(HYPERFRAMES_NO_TELEMETRY="1", DO_NOT_TRACK="1")
    return e

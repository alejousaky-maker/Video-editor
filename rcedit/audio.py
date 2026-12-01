"""Music analysis (tempo, beats, downbeats, energy) in pure numpy + loudness via ffmpeg ebur128."""
from __future__ import annotations

import re
import subprocess

import numpy as np

from .util import read_audio

HOP = 512
SR_A = 22050


def onset_envelope(y: np.ndarray, sr: int = SR_A, hop: int = HOP) -> np.ndarray:
    """Log-magnitude spectral flux, half-wave rectified, normalised."""
    n_fft = 2048
    if y.size < n_fft:
        return np.zeros(1)
    win = np.hanning(n_fft).astype(np.float32)
    n = 1 + (y.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = y[idx] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    # mel-ish weighting: emphasise low/mid where kicks/snares live
    logm = np.log1p(100 * mag)
    flux = np.maximum(0, np.diff(logm, axis=0)).sum(axis=1)
    flux = np.concatenate([[0], flux])
    flux -= np.convolve(flux, np.ones(16) / 16, mode="same")  # local mean removal
    flux = np.maximum(flux, 0)
    s = flux.std() or 1.0
    return flux / s


def estimate_tempo(env: np.ndarray, sr: int = SR_A, hop: int = HOP, lo: float = 70, hi: float = 180) -> float:
    fps = sr / hop
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[env.size - 1:]
    lags = np.arange(ac.size)
    bpm = 60 * fps / np.maximum(lags, 1)
    # log-gaussian prior centred at 110 bpm (fashion/hip-hop/house sweet spot)
    prior = np.exp(-0.5 * (np.log2(np.maximum(bpm, 1) / 110) / 0.9) ** 2)
    mask = (bpm >= lo) & (bpm <= hi)
    # comb: a true beat period also correlates at 2x and 4x its lag (bars), a 3/2 alias does not
    comb = ac.copy()
    for mult, wgt in ((2, 0.5), (4, 0.25)):
        idx = np.minimum(lags * mult, ac.size - 1)
        comb = comb + wgt * np.maximum(ac[idx], 0)
    score = np.where(mask, comb * prior, -np.inf)
    lag = int(np.argmax(score))
    # parabolic refinement
    if 1 <= lag < ac.size - 1:
        a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
        d = (a - c) / (2 * (a - 2 * b + c) + 1e-9)
        lagf = lag + float(np.clip(d, -0.5, 0.5))
    else:
        lagf = float(lag)
    return float(60 * fps / max(lagf, 1e-6))


def track_beats(env: np.ndarray, bpm: float, sr: int = SR_A, hop: int = HOP, tightness: float = 100) -> np.ndarray:
    """Ellis (2007) dynamic-programming beat tracker. Returns beat times (s)."""
    fps = sr / hop
    period = 60 * fps / bpm
    n = env.size
    score = env.astype(np.float64).copy()
    back = -np.ones(n, dtype=int)
    lo, hi = int(round(period / 2)), int(round(period * 2))
    for i in range(n):
        start, end = max(0, i - hi), i - lo
        if end <= start:
            continue
        prev = np.arange(start, end)
        pen = -tightness * (np.log((i - prev) / period)) ** 2
        cand = score[prev] + pen
        j = int(np.argmax(cand))
        score[i] = env[i] + cand[j]
        back[i] = prev[j]
    # end: best score in the last period
    tail = max(0, n - int(period))
    i = tail + int(np.argmax(score[tail:]))
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    beats = np.array(beats[::-1], dtype=float)
    return beats / fps


def find_downbeat_phase(env: np.ndarray, beats: np.ndarray, sr: int = SR_A, hop: int = HOP) -> int:
    """Which of 4 beat phases carries most onset energy (bar starts)."""
    if beats.size < 8:
        return 0
    fps = sr / hop
    idx = np.clip((beats * fps).astype(int), 0, env.size - 1)
    strength = env[idx]
    sums = [strength[p::4].mean() for p in range(4)]
    return int(np.argmax(sums))


def rms_curve(y: np.ndarray, sr: int = SR_A, win_s: float = 0.5) -> tuple[np.ndarray, float]:
    w = max(1, int(sr * win_s))
    n = y.size // w
    if n == 0:
        return np.zeros(1), win_s
    r = np.sqrt((y[: n * w].reshape(n, w) ** 2).mean(axis=1))
    return r, win_s


def analyze_music(path: str, max_dur: float | None = None) -> dict:
    y = read_audio(path, SR_A, dur=max_dur)
    if y.size < SR_A:
        return {"bpm": 0, "beats": [], "downbeats": [], "duration": y.size / SR_A}
    env = onset_envelope(y)
    bpm = estimate_tempo(env)
    beats = track_beats(env, bpm)
    phase = find_downbeat_phase(env, beats)
    rms, win = rms_curve(y)
    return {
        "bpm": round(bpm, 2),
        "beats": [round(float(b), 3) for b in beats],
        "downbeats": [round(float(b), 3) for b in beats[phase::4]],
        "duration": round(y.size / SR_A, 3),
        "energy": [round(float(v), 4) for v in rms],
        "energy_win": win,
    }


def best_music_offset(info: dict, need: float, prefer: str = "energetic") -> float:
    """Start time in the track so the edit sits on its strongest section, aligned to a downbeat."""
    e = np.array(info.get("energy") or [0.0])
    win = info.get("energy_win", 0.5)
    dur = info.get("duration", 0)
    downs = info.get("downbeats") or [0.0]
    if dur <= need + 0.5:
        return float(downs[0]) if downs and downs[0] < 1.0 else 0.0
    k = max(1, int(need / win))
    cs = np.convolve(e, np.ones(k), mode="valid")
    if prefer == "calm":
        target = int(np.argmin(np.abs(cs - np.median(cs))))
    elif prefer == "intro":
        target = 0
    else:
        target = int(np.argmax(cs))
    t = target * win
    t = min(t, dur - need - 0.1)
    cands = [d for d in downs if d <= t + 0.01] or [downs[0]]
    return float(max(0.0, cands[-1]))


def loudness(path: str) -> dict:
    """Integrated LUFS, LRA and true peak via ffmpeg ebur128."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-filter_complex",
                        "ebur128=peak=true", "-f", "null", "-"], capture_output=True)
    txt = r.stderr.decode(errors="replace")
    summ = txt[txt.rfind("Summary:"):]
    def grab(pat):
        m = re.search(pat, summ)
        return float(m.group(1)) if m else None
    return {"lufs": grab(r"I:\s+(-?[\d.]+|-inf) LUFS"), "lra": grab(r"LRA:\s+(-?[\d.]+) LU"),
            "true_peak": grab(r"Peak:\s+(-?[\d.]+|-inf) dBFS")}


def silence_spans(path: str, noise_db: float = -45, min_d: float = 0.6) -> list:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-vn", "-af",
                        f"silencedetect=n={noise_db}dB:d={min_d}", "-f", "null", "-"], capture_output=True)
    t = r.stderr.decode(errors="replace")
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", t)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", t)]
    return [(s, ends[i] if i < len(ends) else None) for i, s in enumerate(starts)]

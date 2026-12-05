"""Procedural, original sound design for Republic Clothes (dedicated to CC0, generated locally).

Retro SFX (record scratch, tape stop, VHS rewind, camera shutter, flash pop, cassette clunk...)
plus beds (vinyl crackle, tape hiss) and a boom-bap / 90s groove generator with a known beat grid.
Run `python -m rcedit.cli synth-assets` to (re)build assets/audio/rc/.
"""
from __future__ import annotations

import numpy as np

from .util import ASSETS, SR, dump_json, write_wav

OUT = ASSETS / "audio" / "rc"


def _t(d):
    return np.arange(int(SR * d)) / SR


def _env(n, a=0.002, r=0.2):
    t = np.arange(n) / SR
    e = np.minimum(1, t / max(a, 1e-4)) * np.exp(-t / max(r, 1e-4))
    return e


def _norm(x, peak=0.89):
    m = np.abs(x).max() or 1
    return x / m * peak


def _lp(x, alpha):
    """One-pole low-pass, vectorised via cumulative filter approximation (loop-free IIR using lfilter-like)."""
    y = np.empty_like(x)
    acc = 0.0
    a = float(alpha)
    for i in range(x.size):  # small buffers only
        acc += a * (x[i] - acc)
        y[i] = acc
    return y


def _lp_fast(x, cutoff_hz):
    """FFT brick-ish low-pass (good enough for SFX/beds)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1 / SR)
    X *= 1 / (1 + (f / cutoff_hz) ** 4)
    return np.fft.irfft(X, n=x.size)


def _hp_fast(x, cutoff_hz):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1 / SR)
    X *= 1 - 1 / (1 + (f / cutoff_hz) ** 4)
    return np.fft.irfft(X, n=x.size)


def _bp_noise(d, lo, hi, rng):
    n = rng.standard_normal(int(SR * d))
    return _lp_fast(_hp_fast(n, lo), hi)


# ---------------------------------------------------------------- SFX
def record_scratch(rng):
    d = 0.55
    t = _t(d)
    # hand motion: forward-back-forward platter speed
    speed = np.interp(t, [0, .12, .22, .36, .55], [1, -1.6, 1.4, -0.8, 0])
    phase = np.cumsum(speed) / SR
    noise = rng.standard_normal(4 * SR)
    pos = (np.abs(phase) * SR * 3).astype(int) % noise.size
    grit = _lp_fast(noise[pos], 3500)
    tone = np.sin(2 * np.pi * 190 * phase * 6)
    x = (0.7 * grit + 0.5 * tone) * np.abs(speed) ** 0.7
    return _norm(x * _env(t.size, 0.004, 0.35))


def tape_stop(rng):
    d = 0.9
    t = _t(d)
    f = 220 * (1 - t / d) ** 2 + 30
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sign(np.sin(ph)) * 0.4 + np.sin(ph * 0.5) * 0.6
    x = _lp_fast(x, 1800) * (1 - t / d) ** 0.8
    return _norm(x)


def vhs_rewind(rng):
    d = 1.2
    t = _t(d)
    n = _bp_noise(d, 1500, 7000, rng)
    warble = 0.6 + 0.4 * np.sin(2 * np.pi * 18 * t)
    whine = 0.25 * np.sin(2 * np.pi * np.cumsum(2600 + 600 * np.sin(2 * np.pi * 3 * t)) / SR)
    x = (n * warble + whine) * np.minimum(1, t / 0.05) * np.minimum(1, (d - t) / 0.15)
    return _norm(x, 0.7)


def camera_shutter(rng):
    a = _bp_noise(0.05, 2000, 9000, rng) * _env(int(SR * .05), .0005, .012)
    b = _bp_noise(0.07, 800, 6000, rng) * _env(int(SR * .07), .0005, .02)
    x = np.zeros(int(SR * 0.22))
    x[:a.size] += a
    x[int(SR * .09):int(SR * .09) + b.size] += b * 0.8
    return _norm(x)


def flash_pop(rng):
    t = _t(0.35)
    whine = np.sin(2 * np.pi * np.cumsum(3000 + 5000 * t / .35) / SR) * 0.15 * (t < .25)
    pop = _bp_noise(.35, 300, 5000, rng) * _env(t.size, .001, .04)
    return _norm(whine + pop)


def cassette_clunk(rng):
    t = _t(0.3)
    body = np.sin(2 * np.pi * 95 * t) * _env(t.size, .001, .05)
    click = _bp_noise(.3, 1500, 8000, rng) * _env(t.size, .0003, .008)
    click2 = np.roll(click, int(SR * .07)) * .6
    return _norm(body * .8 + click + click2)


def boom_808(rng):
    t = _t(1.2)
    f = 55 + 120 * np.exp(-t * 30)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t.size, .001, .45)
    x = np.tanh(2.2 * x)
    return _norm(x)


def meme_boing(rng):
    t = _t(0.7)
    f = 180 + 140 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 3) + 120 * t
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t.size, .002, .3)
    return _norm(x)


def bass_drop(rng):
    t = _t(2.0)
    f = 140 * np.exp(-t * 1.4) + 35
    x = np.tanh(3 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * _env(t.size, .002, .9)
    return _norm(_lp_fast(x, 400))


def static_burst(rng):
    t = _t(0.4)
    x = rng.standard_normal(t.size) * (0.5 + 0.5 * (rng.random(t.size) > 0.97))
    x = _hp_fast(x, 600) * np.minimum(1, (0.4 - t) / 0.08)
    return _norm(x, 0.6)


def lens_whoosh(rng):
    d = 0.6
    t = _t(d)
    n = rng.standard_normal(t.size)
    # sweeping band
    out = np.zeros_like(n)
    for k, (lo, hi) in enumerate([(300, 1200), (900, 3000), (2000, 6000)]):
        out += _bp_noise(d, lo, hi, rng) * np.exp(-((t - (0.15 + k * 0.12)) / 0.12) ** 2)
    return _norm(out, 0.7)


def type_hit(rng):
    t = _t(0.18)
    x = _bp_noise(.18, 1200, 7000, rng) * _env(t.size, .0004, .02) + \
        np.sin(2 * np.pi * 140 * t) * _env(t.size, .001, .04) * .7
    return _norm(x)


def crowd_laugh_light(rng):
    """Abstract 'sitcom chuckle' texture (pitched noise bursts) — not a real recording."""
    d = 1.6
    t = _t(d)
    x = np.zeros_like(t)
    for _ in range(18):
        c = rng.uniform(.05, 1.3)
        f0 = rng.uniform(180, 420)
        burst = np.exp(-((t - c) / 0.05) ** 2)
        for k in range(6):
            x += burst * np.exp(-((t - c - k * .11) / .04) ** 2) * \
                np.sin(2 * np.pi * f0 * (1 + .03 * k) * t) * rng.uniform(.3, 1)
    x += _bp_noise(d, 300, 3000, rng) * .15
    return _norm(x * np.minimum(1, (d - t) / .4), .5)


SFX = {
    "record-scratch": (record_scratch, "comedic freeze / 'yep that's me' moment"),
    "tape-stop": (tape_stop, "end of a bit, music cut for punchline"),
    "vhs-rewind": (vhs_rewind, "rewind gag, flashback to the thrift find"),
    "camera-shutter": (camera_shutter, "still / lookbook frame lands"),
    "flash-pop": (flash_pop, "flash-cut transition on a pose"),
    "cassette-clunk": (cassette_clunk, "intro: 'press play', title card in"),
    "boom-808": (boom_808, "hero product reveal on downbeat"),
    "meme-boing": (meme_boing, "silly zoom / bounce on a funny detail"),
    "bass-drop": (bass_drop, "drop announcement reveal"),
    "static-burst": (static_burst, "VHS glitch transition"),
    "lens-whoosh": (lens_whoosh, "fast push-in / text slide"),
    "type-hit": (type_hit, "each word of kinetic type"),
    "sitcom-chuckle": (crowd_laugh_light, "light comedic button (use sparingly)"),
}


# ---------------------------------------------------------------- beds
def vinyl_crackle(d, rng):
    n = int(SR * d)
    x = np.zeros(n)
    idx = rng.integers(0, n, int(d * 40))
    x[idx] = rng.uniform(-1, 1, idx.size)
    x = _hp_fast(x, 1200)
    hiss = _bp_noise(d, 3000, 9000, rng) * 0.05
    rumble = _lp_fast(rng.standard_normal(n), 60) * 0.3
    return _norm(x + hiss + rumble, 0.5)


def tape_hiss(d, rng):
    return _norm(_bp_noise(d, 2500, 12000, rng), 0.4)


# ---------------------------------------------------------------- music
def _kick(rng):
    t = _t(0.45)
    f = 48 + 110 * np.exp(-t * 28)
    return np.tanh(2 * np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t.size, .001, .22))


def _snare(rng):
    t = _t(0.35)
    body = np.sin(2 * np.pi * 190 * t) * _env(t.size, .001, .06)
    nz = _bp_noise(.35, 1200, 7000, rng) * _env(t.size, .001, .12)
    return np.tanh(1.5 * (body * .6 + nz))


def _hat(rng, open_=False):
    d = .3 if open_ else .06
    t = _t(d)
    return _bp_noise(d, 6000, 14000, rng) * _env(t.size, .0005, .09 if open_ else .015)


def _place(buf, s, start):
    i = int(start * SR)
    if i >= buf.size:
        return
    j = min(buf.size, i + s.size)
    buf[i:j] += s[: j - i]


def _ep_chord(freqs, d, rng):
    t = _t(d)
    x = np.zeros_like(t)
    for f in freqs:
        for h, a in ((1, 1), (2, .35), (3, .12)):
            x += a * np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6)) * np.exp(-t * (1.2 + h))
        x += .15 * np.sin(2 * np.pi * f * 1.003 * t)
    return x * np.minimum(1, t / .01) * _env(t.size, .005, d * .8)


def boombap(bpm=90, bars=16, seed=7, swing=0.12, key_root=110.0, style="boombap"):
    """Returns (stereo float32, info) — drums + bass + electric-piano chords, with exact beat grid."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    total = bars * 4 * beat + 1.5
    L = np.zeros(int(SR * total))
    drums = np.zeros_like(L)
    kick, snare, hat, ohat = _kick(rng), _snare(rng), _hat(rng), _hat(rng, True)
    patterns = {
        "boombap": {"k": [0, 1.75, 2.5], "s": [1, 3], "h8": True},
        "house": {"k": [0, 1, 2, 3], "s": [1, 3], "h8": True},
        "breakbeat": {"k": [0, 0.75, 2.25, 2.5], "s": [1, 3, 3.75], "h8": True},
    }
    p = patterns.get(style, patterns["boombap"])
    for bar in range(bars):
        b0 = bar * 4 * beat
        for k in p["k"]:
            _place(drums, kick * (.95 if k == 0 else .8), b0 + k * beat)
        for s in p["s"]:
            _place(drums, snare * .8, b0 + s * beat)
        for e in range(8):
            off = e * beat / 2 + (swing * beat / 2 if e % 2 else 0)
            if style == "house" and e % 2 == 1:
                _place(drums, ohat * .35, b0 + off)
            else:
                _place(drums, hat * (.35 if e % 2 else .5), b0 + off)
        if bar % 4 == 3:
            _place(drums, snare * .45, b0 + 3.5 * beat)
    # i - VI - III - VII minor progression, 1 chord per bar
    r = key_root
    semis = lambda n: r * 2 ** (n / 12)
    prog = [[0, 3, 7, 10], [-4, 0, 3, 7], [3, 7, 10, 14], [-2, 2, 5, 9]]
    bass_roots = [0, -4, 3, -2]
    keys = np.zeros_like(L)
    bass = np.zeros_like(L)
    for bar in range(bars):
        b0 = bar * 4 * beat
        ch = prog[bar % 4]
        c = _ep_chord([semis(n + 12) for n in ch], beat * 3.5, rng)
        _place(keys, c * .22, b0)
        _place(keys, _ep_chord([semis(n + 12) for n in ch], beat * 1.2, rng) * .12, b0 + 2.5 * beat)
        bf = semis(bass_roots[bar % 4] - 12)
        for k, ln in ((0, 1.5), (1.75, .7), (2.5, 1.2)):
            t = _t(ln * beat)
            note = np.sin(2 * np.pi * bf * t) + .3 * np.sin(4 * np.pi * bf * t)
            _place(bass, note * _env(t.size, .005, ln * beat * .6) * .5, b0 + k * beat)
    crackle = vinyl_crackle(total, rng) * .06
    mix = drums * .9 + _lp_fast(keys, 3500) + bass + crackle
    # tape saturation + simple stereo width
    mix = np.tanh(1.3 * mix)
    right = np.roll(mix, int(SR * .012)) * .9 + _lp_fast(keys, 3500) * .1
    st = np.stack([mix, right], axis=1)
    st = _norm(st, .7).astype(np.float32)
    beats = [round(i * beat, 4) for i in range(bars * 4)]
    info = {"bpm": bpm, "beats": beats, "downbeats": beats[::4], "duration": round(total, 3),
            "generated": True, "style": style}
    return st, info


def build_assets(force: bool = False) -> dict:
    rng = np.random.default_rng(1997)
    OUT.mkdir(parents=True, exist_ok=True)
    cat = {"license": "CC0 1.0 — generated procedurally by rcedit/synth.py for Republic Clothes",
           "sfx": {}, "beds": {}, "music": {}}
    for name, (fn, use) in SFX.items():
        p = OUT / "sfx" / f"{name}.wav"
        if force or not p.exists():
            write_wav(p, fn(rng))
        cat["sfx"][name] = {"file": str(p.relative_to(ASSETS)), "use": use}
    import zlib

    from .meme_sfx import MEME_MUSIC, MEME_SFX  # original meme sounds + stings (no meme recordings)
    cat["meme_sfx"], cat["meme_music"] = {}, {}
    for group, table, sub in (("meme_sfx", MEME_SFX, "sfx"), ("meme_music", MEME_MUSIC, "meme")):
        for name, (fn, use) in table.items():
            p = OUT / sub / f"{name}.wav"
            if force or not p.exists():
                x = fn(np.random.default_rng(zlib.crc32(name.encode())))
                rms = float(np.sqrt((x ** 2).mean())) or 1.0  # equal loudness (~-16 dBFS RMS), peak-safe
                write_wav(p, x * min(0.89 / (np.abs(x).max() or 1), 10 ** (-16 / 20) / rms))
            cat[group][name] = {"file": str(p.relative_to(ASSETS)), "use": use}
    for name, fn in (("vinyl-crackle", vinyl_crackle), ("tape-hiss", tape_hiss)):
        p = OUT / "beds" / f"{name}.wav"
        if force or not p.exists():
            write_wav(p, fn(30, rng))
        cat["beds"][name] = {"file": str(p.relative_to(ASSETS))}
    for name, kw in (("rc-boombap-90", dict(bpm=90, style="boombap", seed=3, key_root=110)),
                     ("rc-breakbeat-104", dict(bpm=104, style="breakbeat", seed=5, key_root=98)),
                     ("rc-house-122", dict(bpm=122, style="house", seed=9, key_root=123.5, swing=0.0))):
        p = OUT / "music" / f"{name}.wav"
        st, info = boombap(bars=24, **kw)
        if force or not p.exists():
            write_wav(p, st)
        info.pop("beats")
        cat["music"][name] = {"file": str(p.relative_to(ASSETS)), **info}
    dump_json(cat, OUT / "catalog.json")
    return cat

"""Original meme sounds and meme music stings (procedural, dedicated to CC0, generated locally).

These recreate the *function* of famous meme audio (the dramatic boom, the sad trombone, the sneaky
pizzicato, the awkward crickets...) with our own synthesis and our own melodies, so they never match a
Content ID reference. No recording, sample or melody of an existing meme song is used.
"""
from __future__ import annotations

import numpy as np

from .synth import SR, _bp_noise, _env, _hp_fast, _lp_fast, _norm, _t

NOTE = {n: 440 * 2 ** ((i - 9) / 12) for i, n in enumerate(
    ["C4", "C#4", "D4", "D#4", "E4", "F4", "F#4", "G4", "G#4", "A4", "A#4", "B4"])}


def _hz(name: str) -> float:
    """'A4', 'D#3', 'G5' -> Hz."""
    base, octv = name[:-1], int(name[-1])
    return NOTE[base + "4"] * 2 ** (octv - 4)


def _saw(f, t, n=12):
    x = np.zeros_like(t)
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(f, t.shape)) / SR
    for k in range(1, n + 1):
        x += np.sin(k * ph) / k
    return x


def _brass(f0, d, rng, vib=0.0, bend=0.0, bright=2500):
    t = _t(d)
    f = f0 * (1 + vib * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / .25)) * (1 + bend * t / d)
    x = _saw(f, t, 10)
    x = _lp_fast(x, bright)
    a = np.minimum(1, t / .04) * np.minimum(1, (d - t) / .08).clip(0, 1)
    return x * a


def _place(buf, s, at):
    i = int(at * SR)
    j = min(buf.size, i + s.size)
    if i < buf.size:
        buf[i:j] += s[: j - i]


def _reverb(x, amt=0.35, rt=1.2, rng=None):
    rng = rng or np.random.default_rng(0)
    n = int(SR * rt)
    ir = rng.standard_normal(n) * np.exp(-np.arange(n) / SR / (rt / 6.9))
    ir = _lp_fast(ir, 5000)
    m = x.size + n
    L = 1 << (m - 1).bit_length()
    wet = np.fft.irfft(np.fft.rfft(x, L) * np.fft.rfft(ir, L), L)[:m]
    wet = wet / (np.abs(wet).max() or 1)
    dry = np.concatenate([x, np.zeros(n)])
    return dry * (1 - amt) + wet * amt * np.abs(x).max()


# ---------------------------------------------------------------- one-shot meme SFX
def heavy_boom(rng):
    """The 'dramatic realisation' boom (vine-boom style): deep pitched thump + metallic body + long tail."""
    t = _t(1.6)
    f = 42 + 90 * np.exp(-t * 18)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t.size, .001, .55)
    ring = sum(np.sin(2 * np.pi * h * t + rng.uniform(0, 6)) for h in (87, 131, 207)) * _env(t.size, .001, .25) * .25
    click = _bp_noise(1.6, 800, 4000, rng) * _env(t.size, .0005, .015) * .6
    return _norm(_reverb(np.tanh(2.6 * (body + ring + click)), .25, 1.4, rng))


def dramatic_sting(rng):
    """'Dun dun DUNNN' — three low brass stabs, the last one long, with timpani."""
    out = np.zeros(int(SR * 2.6))
    for at, note, d in ((0.0, "D3", .22), (0.3, "C#3", .22), (0.62, "A#2", 1.7)):
        s = sum(_brass(_hz(note) * m, d, rng, vib=.004) * a for m, a in ((1, 1), (1.5, .5), (2, .35)))
        tim = np.sin(2 * np.pi * np.cumsum(70 + 40 * np.exp(-_t(d) * 20)) / SR) * _env(int(SR * d), .001, .3)
        _place(out, s + tim * .8, at)
    return _norm(_reverb(out, .3, 1.6, rng))


def sad_trombone(rng):
    """Four descending 'wah' notes, the last one wobbling down (fail / disappointment)."""
    out = np.zeros(int(SR * 2.8))
    for at, note, d, bend in ((0.0, "D#3", .38, 0), (0.42, "D3", .38, 0), (0.84, "C#3", .38, 0),
                              (1.26, "C3", 1.4, -.06)):
        s = _brass(_hz(note), d, rng, vib=.018 if d > 1 else .006, bend=bend, bright=1400)
        wah = 0.55 + 0.45 * np.sin(np.pi * np.minimum(1, _t(d) / .3))  # mute opening
        _place(out, s * wah, at)
    return _norm(out)


def wrong_buzzer(rng):
    t = _t(0.7)
    x = np.sign(np.sin(2 * np.pi * 110 * t)) * .6 + np.sign(np.sin(2 * np.pi * 116 * t)) * .4
    return _norm(_lp_fast(x, 1800) * np.minimum(1, (0.7 - t) / .05))


def correct_ding(rng):
    t = _t(1.4)
    x = sum(np.sin(2 * np.pi * f * t) * np.exp(-t * k) * a for f, k, a in
            ((_hz("E6"), 3, 1), (_hz("E6") * 2.76, 6, .3), (_hz("B6"), 4, .5)))
    x2 = np.zeros_like(x)
    _place(x2, x[: int(SR * 1.2)] * .8, 0.0)
    _place(x2, sum(np.sin(2 * np.pi * f * t) * np.exp(-t * 3) for f in (_hz("G#6"),))[: int(SR * 1.2)], .12)
    return _norm(x2)


def air_horn(rng):
    """Synth party horn: three bursts of detuned square-ish chords (hype / 'let's gooo')."""
    out = np.zeros(int(SR * 1.6))
    for at, d in ((0, .16), (.2, .16), (.4, 1.0)):
        t = _t(d)
        x = sum(np.tanh(4 * np.sin(2 * np.pi * f * t)) for f in (466, 470, 587, 591, 698))
        x *= np.minimum(1, t / .01) * np.minimum(1, (d - t) / .03).clip(0, 1)
        _place(out, x, at)
    return _norm(_lp_fast(out, 5000), .8)


def crickets(rng):
    """Awkward silence: a few cricket chirps over room tone."""
    d = 2.6
    t = _t(d)
    x = np.zeros_like(t)
    for c0 in (0.15, 0.95, 1.75):
        for k in range(3):
            c = c0 + k * .07
            x += np.sin(2 * np.pi * 4300 * t) * np.exp(-((t - c) / .012) ** 2)
    x += _bp_noise(d, 200, 2000, rng) * .03
    return _norm(x, .6)


def slide_whistle(rng, up=True):
    t = _t(0.75)
    f = (500 + 1300 * (t / .75) ** 1.3) if up else (1800 - 1300 * (t / .75) ** .8)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) + _bp_noise(.75, 1500, 5000, rng) * .05
    return _norm(x * np.minimum(1, t / .03) * np.minimum(1, (.75 - t) / .06), .75)


def sparkle(rng):
    """'Ooh shiny' glitter: rising bell arpeggio (glow-up, the find, fresh fit)."""
    out = np.zeros(int(SR * 1.5))
    for i, n in enumerate(["C6", "E6", "G6", "B6", "D7", "E7"]):
        t = _t(.9)
        _place(out, np.sin(2 * np.pi * _hz(n) * t) * np.exp(-t * 5) * (.6 + .4 * rng.random()), i * .07)
    return _norm(_reverb(out, .4, 1.0, rng), .7)


def suspense_riser(rng):
    d = 2.0
    t = _t(d)
    f = 120 * 2 ** (3 * t / d)
    x = _saw(f, t, 6) * .4 + _bp_noise(d, 1000, 8000, rng) * (t / d) ** 2
    return _norm(x * (t / d) ** 1.5)


def bonk(rng):
    """Cartoon bonk (dumb mistake, 'go to horny jail' energy without the meme)."""
    t = _t(0.45)
    x = sum(np.sin(2 * np.pi * f * t) * np.exp(-t * k) for f, k in ((420, 14), (1150, 25), (2300, 40)))
    x += _bp_noise(.45, 1500, 6000, rng) * _env(t.size, .0005, .01)
    return _norm(x)


def rimshot(rng):
    """Ba-dum-tss: tom, tom, crash (bad joke / pun)."""
    out = np.zeros(int(SR * 1.6))
    for at, f in ((0, 180), (.16, 140)):
        t = _t(.25)
        _place(out, np.sin(2 * np.pi * np.cumsum(f + 60 * np.exp(-t * 30)) / SR) * np.exp(-t * 14), at)
    t = _t(1.2)
    _place(out, _bp_noise(1.2, 3000, 12000, rng) * np.exp(-t * 3.5) * .7, .34)
    return _norm(out)


def angel_choir(rng):
    """'Aaah' heavenly pad (the perfect find, holy grail moment). Additive vowel-ish formant pad."""
    d = 2.4
    t = _t(d)
    x = np.zeros_like(t)
    for n in ("C4", "E4", "G4", "C5"):
        f0 = _hz(n)
        for h in range(1, 14):
            fh = f0 * h
            amp = np.exp(-((fh - 750) / 300) ** 2) + .6 * np.exp(-((fh - 1150) / 250) ** 2) + .15 / h
            x += amp * np.sin(2 * np.pi * fh * t * (1 + .003 * np.sin(2 * np.pi * 5 * t + h)))
    a = np.minimum(1, t / .35) * np.minimum(1, (d - t) / .6).clip(0, 1)
    return _norm(_reverb(x * a, .5, 2.0, rng), .7)


def drum_roll(rng):
    d = 1.8
    out = np.zeros(int(SR * (d + 1)))
    t = 0.0
    while t < d:
        hit = _bp_noise(.08, 300, 4000, rng) * _env(int(SR * .08), .0005, .03) * (.4 + .6 * t / d)
        _place(out, hit, t)
        t += .045
    tt = _t(1.0)
    _place(out, _bp_noise(1.0, 3000, 12000, rng) * np.exp(-tt * 3) + np.sin(2 * np.pi * 90 * tt) * np.exp(-tt * 9), d)
    return _norm(out)


def glass_shatter(rng):
    d = 1.0
    t = _t(d)
    x = _bp_noise(d, 2500, 12000, rng) * np.exp(-t * 6)
    for _ in range(25):
        c = rng.uniform(0, .6)
        f = rng.uniform(3000, 9000)
        x += np.sin(2 * np.pi * f * t) * np.exp(-((t - c) / .01) ** 2) * .5
    return _norm(_hp_fast(x, 1500))


def whip_zoom(rng):
    """Fast swoosh for snap zooms."""
    d = .35
    t = _t(d)
    x = _bp_noise(d, 800, 7000, rng) * np.exp(-((t - .17) / .07) ** 2)
    return _norm(x, .8)


# ---------------------------------------------------------------- meme music stings (original melodies)
def _pluck(f, d, rng):
    t = _t(d)
    return (np.sin(2 * np.pi * f * t) + .3 * np.sin(4 * np.pi * f * t)) * np.exp(-t * 18)


def sneaky_pizz(rng):
    """Tiptoe pizzicato (sneaking, 'he doesn't know', buying more clothes than planned). Original minor line."""
    bpm, out = 132, np.zeros(int(SR * 4.4))
    b = 60 / bpm / 2
    line = ["A3", None, "C4", None, "E4", "D#4", "E4", None, "A3", None, "C4", None, "E4", "F4", "E4", None,
            "D4", None, "B3", None, "G#3", "A3", "B3", None, "E3", None, None, None, "A3", None, None, None]
    for i, n in enumerate(line):
        if n:
            _place(out, _pluck(_hz(n), .3, rng) * .8, i * b)
        if i % 4 == 0:
            _place(out, _pluck(_hz("A2") if i < 16 else _hz("E2"), .3, rng) * .6, i * b)
    return _norm(out, .8)


def sad_violin(rng):
    """Slow melancholy bowed line (the 'tiny violin' moment). Original melody, vibrato, soft attack."""
    out = np.zeros(int(SR * 4.6))
    for at, n, d in ((0, "E4", 1.1), (1.0, "D4", .6), (1.55, "C4", .6), (2.1, "B3", 2.3)):
        t = _t(d)
        f = _hz(n) * (1 + .007 * np.sin(2 * np.pi * 5.8 * t) * np.minimum(1, t / .3))
        x = _lp_fast(_saw(f, t, 14), 3200) * np.minimum(1, t / .25) * np.minimum(1, (d - t) / .3).clip(0, 1)
        _place(out, x, at)
    pad = sum(np.sin(2 * np.pi * _hz(n) * _t(4.6)) for n in ("A2", "E3", "C3")) * .15
    out += pad * np.minimum(1, _t(4.6) / .5) * np.minimum(1, (4.6 - _t(4.6)) / .8)
    return _norm(_reverb(out, .35, 1.8, rng), .75)


def victory_fanfare(rng):
    """Short brass win fanfare (nailed it, sold out in minutes, fit check passed). Original."""
    out = np.zeros(int(SR * 2.6))
    for at, n, d in ((0, "C4", .14), (.16, "C4", .14), (.32, "C4", .14), (.48, "G4", .5), (1.0, "E4", .18),
                     (1.2, "G4", 1.2)):
        s = _brass(_hz(n), d, rng, vib=.005, bright=4000) + .5 * _brass(_hz(n) / 2, d, rng, bright=2000)
        _place(out, s, at)
    t = _t(1.3)
    _place(out, _bp_noise(1.3, 3000, 12000, rng) * np.exp(-t * 3) * .5, 1.2)
    return _norm(out)


def epic_hit(rng):
    """Cinematic 'this is serious' hit + low choir swell (overly dramatic about a tiny thing)."""
    d = 3.0
    t = _t(d)
    low = np.sin(2 * np.pi * np.cumsum(40 + 60 * np.exp(-t * 10)) / SR) * np.exp(-t * 1.2)
    stab = sum(_brass(_hz(n), d, rng, bright=2200) for n in ("D3", "A3", "D4", "F4")) * np.exp(-t * 1.0)
    nz = _bp_noise(d, 200, 6000, rng) * np.exp(-t * 6) * .6
    return _norm(_reverb(np.tanh(1.8 * (low + .5 * stab + nz)), .35, 2.2, rng))


def awkward_elevator(rng):
    """Lazy lounge vamp (waiting, 'meanwhile...', awkward pause). Original chords on an e-piano."""
    out = np.zeros(int(SR * 5.0))
    chords = [("F3", "A3", "C4", "E4"), ("E3", "G#3", "B3", "D4"), ("D3", "F3", "A3", "C4"), ("G3", "B3", "D4", "F4")]
    for i, ch in enumerate(chords):
        for j in (0, .6):
            t = _t(.55)
            s = sum(np.sin(2 * np.pi * _hz(n) * t) * np.exp(-t * 4) for n in ch)
            _place(out, s * (.8 if j == 0 else .5), i * 1.2 + j)
        bt = _t(1.1)
        _place(out, np.sin(2 * np.pi * _hz(ch[0]) / 2 * bt) * np.exp(-bt * 2) * .6, i * 1.2)
    return _norm(out, .7)


def boss_music(rng):
    """Tense staccato low strings (the final boss: the price tag, the last size in stock). Original."""
    bpm, out = 150, np.zeros(int(SR * 4.0))
    b = 60 / bpm / 2
    for i in range(24):
        n = ["D2", "D2", "D#2", "D2", "D2", "D2", "F2", "D#2"][i % 8]
        t = _t(b * .9)
        s = _lp_fast(_saw(_hz(n), t, 12), 1500) * np.exp(-t * 6)
        _place(out, s, i * b)
        if i % 4 == 0:
            _place(out, np.sin(2 * np.pi * np.cumsum(50 + 80 * np.exp(-_t(.3) * 25)) / SR) * np.exp(-_t(.3) * 9), i * b)
    return _norm(out)


MEME_SFX = {
    "heavy-boom": (heavy_boom, "dramatic realisation / zoom on a face (vine-boom style, original)"),
    "dramatic-sting": (dramatic_sting, "'dun dun DUNNN' plot twist / shocking reveal"),
    "sad-trombone": (sad_trombone, "fail, disappointment, 'it didn't fit'"),
    "wrong-buzzer": (wrong_buzzer, "wrong choice, 'expectation' side, rejected option"),
    "correct-ding": (correct_ding, "right choice, approved, 'reality' wins"),
    "air-horn": (air_horn, "hype, let's go, the drop is live"),
    "crickets": (crickets, "awkward silence, nobody: / no reply"),
    "slide-whistle-up": (lambda r: slide_whistle(r, True), "something goes up / jump / surprise"),
    "slide-whistle-down": (lambda r: slide_whistle(r, False), "falls, flops, goes down"),
    "sparkle": (sparkle, "the find, glow-up, shiny new piece"),
    "suspense-riser": (suspense_riser, "build-up before a reveal"),
    "bonk": (bonk, "dumb mistake, self-own"),
    "rimshot": (rimshot, "bad pun / joke button (ba-dum-tss)"),
    "angel-choir": (angel_choir, "holy grail find, perfect fit, heavenly moment"),
    "drum-roll": (drum_roll, "drum roll ... reveal"),
    "glass-shatter": (glass_shatter, "dreams shattered, price shock, broken expectations"),
    "whip-zoom": (whip_zoom, "snap zoom swoosh"),
}
MEME_MUSIC = {
    "sneaky-pizz": (sneaky_pizz, "sneaking, buying 'just one more', hiding the haul (4 s)"),
    "sad-violin": (sad_violin, "tiny violin: sold out, missed it, it doesn't fit (4.5 s)"),
    "victory-fanfare": (victory_fanfare, "win: nailed it, perfect find, fit check passed (2.5 s)"),
    "epic-hit": (epic_hit, "overly dramatic about something tiny (3 s)"),
    "awkward-elevator": (awkward_elevator, "waiting, meanwhile..., awkward pause (5 s)"),
    "boss-music": (boss_music, "final boss: the price tag, the last one in your size (4 s)"),
}

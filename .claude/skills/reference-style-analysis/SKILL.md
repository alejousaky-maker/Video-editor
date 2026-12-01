---
name: reference-style-analysis
description: Analyse a reference video (an ad, a TikTok, a campaign the user likes) into a reusable Republic Clothes style profile - editing timeline, camera movement, typography, music, sound effects, humour, pacing, transitions and retention techniques - and apply it to our own footage. Use whenever the user provides or links a reference video or says "make it like this".
---

# Reference → reusable style profile

Measure what can be measured, LOOK at what can't, then borrow the grammar — never the content.

## 1. Measure
`./rc analyze-ref <video> --name <short-name>` writes `styles/<name>.json` and, next to the analysis:
`contact_sheet.jpg` (one frame per detected shot, with length and camera class), `hook_frames.jpg` (first 3 s,
12 frames), `pacing.png` (cuts vs. music beats).

Measured fields: shot list and lengths (avg/median/min/max), first cut, cuts in first 3 s, 5-second pacing
curve and whether it accelerates, flash frames; camera motion per shot (static / handheld / pan / tilt /
push-in / pull-out with shake amount); look (saturation, contrast, black/white levels, warmth, tint, vignette,
grain, R/B chroma fringing = VHS, letterbox, palette); text-overlay activity; music BPM, beats, downbeats,
cut-on-beat ratio, shot length in beats, off-beat transient hits (≈ SFX density), loudness, speech likelihood.
`recipe` translates these into renderer parameters.

## 2. Look (vision) — required
Open the three images with the Read tool. If something is unclear, pull exact frames
(`ffmpeg -ss 1.23 -i ref.mp4 -frames:v 1 /tmp/r.png`, or a 6-frame burst around a transition with
`-vf "select=between(t\,1.1\,1.4),scale=270:-2,tile=6x1"`). Fill `qualitative` in `styles/<name>.json`:
typography (font class, case, colour, position, animation), humour (format, freeze frames, captions-as-jokes),
transitions, hook (what stops the scroll and when), story structure (hook → build → payoff → CTA), sound design
(SFX types, risers, drops, silences), retention tricks (open loops, countdowns, pattern interrupts).
If the reference has speech and faster-whisper is installed, transcribe it to study the script rhythm.

## 3. Decide what to borrow
Write 3–6 bullets in the brief under `reference_notes:` — e.g. "first cut at 0.5 s", "2-beat cuts, halve in the
last 4 bars", "VT323 date stamp bottom-left", "freeze + caption on the punchline". Map each to a knob:
preset sections/beats_per_shot, `typography`, `look`, `sfx`, `humor` (copy the skill preset to
`presets/<new-id>.yaml` with `extends: <base-skill>` for a lasting new style).

## 4. Apply
`./rc make projects/<name>` picks up `reference.mp4` automatically (or `style_profile: <name>` in the brief to
reuse a saved profile without the video). `reference_strength: 0.0–1.0` in the brief controls how hard the
measured look/pacing bends the skill preset (default 0.7).

## Rules
- Never copy the reference's footage, logo, characters, music, or exact copy. Re-create the *technique*.
- Brand rules win over the reference: true-colour product shots, flaws shown, no generic AI-ad gloss.
- If the reference relies on licensed music or a meme with Content-ID risk, substitute a CC0/generated equivalent
  with the same BPM/feel and say so.

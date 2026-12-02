# Republic Clothes — automated video editing system

Footage in, finished 9:16 social video out. Local, free, and built to keep the clothes looking exactly
like the clothes.

```
projects/my-drop/
  footage/      photos, clips, AI model photos  (tag files: hero_, product_, detail_, flaw_, model-<name>_, bts_, funny_ …)
  reference.mp4 optional: a video whose editing style you like
  brief.yaml    or idea.txt — your main creative idea (Claude writes the rest)
        │
        ▼  ./rc make projects/my-drop
projects/my-drop/out/
  my-drop_v1.mp4               1080×1920, 30 fps, H.264 + AAC, −14 LUFS
  project/timeline.json        editable project (re-render with ./rc render)
  project/edit.fcpxml / .edl   open in DaVinci Resolve (free) or Final Cut
  thumbnail.jpg (+ 2 options)  designed cover, never the flaw shot
  caption.txt                  social caption + hashtags
  qc_report.md / .json         quality control on the rendered file
  qc_contact_sheet.jpg, qc_hook.jpg   frames for visual inspection
  reference/                   style profile + contact sheet of the reference (if given)
```

With Claude Code you only say what you want: *"New drop video from these photos, make it feel like a 90s skate
ad, here's a reference"*. The `republic-video-editor` skill handles intake, copywriting, rendering, frame-by-frame
inspection, fixes and delivery.

## Install (once)

```bash
sudo apt install ffmpeg            # or brew install ffmpeg
pip install -r requirements.txt    # numpy, pillow, pyyaml
./rc setup                         # generates the brand sound kit, checks everything
./scripts/setup_hyperframes.sh     # optional: animated titles (needs Node 22 + Chrome/Chromium)
pip install faster-whisper         # optional: local captions for behind-the-scenes speech
./rc demo --render                 # synthetic test project -> projects/demo/out/
```

## The six editing skills

| Skill | id | In one line |
|---|---|---|
| 90s fashion commercial | `90s-commercial` | lost TV spot: boom-bap on the beat, VHS/camcorder texture, slammed poster type, PLAY ▶ stamp |
| Funny viral clothing content | `funny-viral` | setup → freeze-frame + record scratch → punchline, meme captions, snap zooms, doodles |
| Premium product showcase | `premium-showcase` | long true-colour holds on paper, slow push-ins, serif type, honest condition notes |
| New collection & drop announcement | `drop-announcement` | teaser → 3-2-1 on the beat → bass-drop reveal → glitch montage → date stamp |
| Behind-the-scenes & thrifting story | `bts-thrift-story` | camcorder REC, natural sound with music ducked under it, typewriter chapters |
| AI model fashion lookbook | `ai-lookbook` | one section per model, consistent identities, shutter click per look, editorial serif |

Each is a preset (`presets/<id>.yaml`: structure in bars, cut patterns in beats, look, camera, type, SFX, humour)
plus a Claude skill (`.claude/skills/rc-<id>/SKILL.md`: copy formulas, footage needs, tuning).

## Floating garment (invisible-mannequin look, no generative AI)

```
./rc ghost footage/jacket_front.jpg --back footage/jacket_back.jpg
```
Clean cut-out (hanger hook removed), neckline cavity shadow, subtle volume, drop shadow, 2.5D sway or a real
front→back turntable, plus transparent PNG and white shop-listing images. Every pixel comes from your photos; side
views are never invented. Needs `pip install "rembg[cpu]==2.0.88"` (models download once, run locally).

Better still, film the garment turning on a hanger and run `./rc ghost-video turn.mp4`: the analyzer checks the
footage (spin vs swing, 360° coverage, framing, shake, flicker, sharpness), finds one exact turn for a seamless loop,
and renders a floating 360° loop where every frame is a real view (`--analyze-only` for the report alone).

## What the engine does

- **Music-synced cutting.** Beat/tempo/downbeat tracking in numpy (spectral-flux onsets, harmonic-comb tempo,
  dynamic-programming beat tracker). Every cut lands on a real beat (QC verifies ±1.5 frames). Music starts on a
  downbeat of the track's strongest section.
- **Hook in 1–3 s.** First cut ≤ 1.4 s (style-dependent), hook text on frame 1, QC measures motion in the first second.
- **Natural camera.** Stills get sub-pixel push-ins, pull-outs, reveal pans and handheld micro-drift (smooth
  multi-sine noise, never jittery zoompan). Video gets punch-ins on the beat and impact shake.
- **Product truth.** Garment bounds are detected; product shots are never cropped (blurred or paper backdrop
  instead), graded `true` (contrast only), and protected from VHS fringing and light leaks. QC compares garment
  colours in the source with the rendered frame (ΔE) and auto-re-renders shots that drift. Every `flaw_` file is
  shown, held long enough to read, and labelled — the thumbnail never uses it.
- **Look.** Grades (warm90s, kodak, faded, camcorder, premium, night, true), film grain, VHS R/B fringing,
  scanlines, light leaks, vignette, letterbox, PLAY/REC on-screen display.
- **Typography.** 15 retro styles with OFL fonts (poster, sticker, VHS OSD, marker, meme, typewriter tape, stamp,
  serif, countdown…), animated (slam, pop, wobble, type, flicker, drift); optional HyperFrames/GSAP kinetic titles.
  Text avoids the garment on product shots, avoids other text, stays in 9:16 safe zones, stays up long enough to read.
- **Sound.** CC0 + procedurally generated brand SFX (record scratch, tape stop, VHS rewind, shutter, 808, bass drop,
  boing…) and three brand grooves with exact beat grids; kept natural sound ducks the music (sidechain);
  two-pass loudness normalisation to −14 LUFS, −1.5 dBTP.
- **Reference analysis.** `./rc analyze-ref clip.mp4` → shot list, pacing curve, hook timing, camera-motion classes,
  colour/grain/VHS measurements, text activity, BPM and cut-on-beat ratio, SFX density + contact sheets for
  Claude's visual read of typography, humour and transitions → `styles/<name>.json`, reusable on any project.
- **QC + auto-fix loop.** Format, duration, black/frozen frames, flash frames, hook, beat sync, safe zones,
  reading time, colour fidelity, flaw honesty, loudness, true peak, dead air → fixes what it can, re-renders, reports.

## Commands

```
./rc make <project> [--skill id] [--idea "..."] [--duration s] [--music f] [--reference f] [--style-profile name]
./rc analyze-ref <video> [--name n]       ./rc render <timeline.json>       ./rc qa <video> <timeline.json>
./rc presets   ./rc doctor   ./rc setup   ./rc demo [--skill id] --render
```

## Costs

Zero by default: everything runs on your machine. No paid API is wired in; the agent is instructed never to enable
one without your explicit OK. See `third_party/AUDIT.md` for every dependency, licence and network behaviour.

## Limits (honest)

- Garment detection is classical (background contrast), not ML: it is reliable on flat-lays, hangers and seamless
  backdrops, approximate on busy street photos. Claude's visual pass covers the rest.
- AI-model identity consistency is enforced by file naming and Claude's visual check, not face recognition.
- Typography/humour/transition analysis of a reference is done by Claude looking at the generated sheets.
- The generated brand grooves are simple; drop your own licensed tracks into `assets/audio/user/` for hero campaigns.

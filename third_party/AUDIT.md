# Dependency & integration audit

Audited 2026-12-01 before anything was installed. Criteria: licence allows commercial use; runs locally;
no paid API is called by default; no telemetry left on; install scripts not executed; pinned versions.

## The four requested projects

| Project (commit) | Licence | What it is | Paid / network calls found | Decision |
|---|---|---|---|---|
| [kmilo93sd/agent-video-editor](https://github.com/kmilo93sd/agent-video-editor) `8e32c0a` | MIT (code/text), CC0 (audio, graphics) | Editing-judgment skill: pacing numbers, hooks, audio levels, meme Content-ID risk, CC0 SFX/music library | None (all local) | **Integrated.** Skill references vendored to `.claude/skills/editing-videos/`; 15 CC0 music tracks + 104 CC0 SFX vendored to `assets/audio/cc0/` with their per-file licence record (`LICENSES.md`, `catalog.json`). |
| [heygen-com/hyperframes](https://github.com/heygen-com/hyperframes) `e023664` | Apache-2.0 | HTML→video renderer (headless Chrome + GSAP) | Telemetry (opt-out env `HYPERFRAMES_NO_TELEMETRY`/`DO_NOT_TRACK`); Google-Fonts fetch at compile; Pro features (cloud render, `reverse`, style templates, HeyGen avatars) are paid | **Integrated, optional, locked down.** Pinned `hyperframes@0.10.6` + `gsap@3.15.1` in `tools/hf/` (`--ignore-scripts`, `npm audit`: 0 vulnerabilities, 79 packages). `rcedit/hf.py` only calls `hyperframes render`, always with telemetry off, with GSAP and fonts copied locally (no CDN, no Google Fonts), using the Chromium already on the machine. Cloud render / publish / auth / billing / HeyGen are never called. Its own agent skills are *not* vendored because they instruct the agent to send usage beacons and upsell Pro. Falls back to Pillow text if absent. |
| [riecodes/free247editor](https://github.com/riecodes/free247editor) `55f0c92` | MIT | Local "edit this" agent editor (Node/Tauri app) with free transcription and a style memory ("my-rules") | Optional Groq API key for transcription (free tier, but a third-party API) | **Ideas integrated, app not installed.** Adapted its local faster-whisper word-timestamp transcription (`rcedit/transcribe.py`, credited) and its "lasting notes become rules" memory (`brand/overrides.yaml` + `brand/editor_notes.md`). Groq path not used. The Tauri desktop app is not needed. |
| [mrpaidsocial/mrpaidsocial-video-editor-agent](https://github.com/mrpaidsocial/mrpaidsocial-video-editor-agent) `81a8eea` | **No licence file** (all rights reserved by default) | Claude Code skill pack: reference-reel style cloning, sound design, frame+dB QA loop, review canvas | ElevenLabs (SFX/music, paid), OpenAI transcription (paid), Gemini (paid) | **Methodology only — no code or text copied.** Its process ideas are re-implemented independently: reference → style guide (`analyze-ref`), "verify pixels and dB of the rendered file, not intentions" (`rcedit/qa.py`), versioned renders + revision loop. Its paid-API paths are not used. If the author adds an open licence, its skills can be vendored later. |

## Runtime dependencies

| Dependency | Licence | Use | Required |
|---|---|---|---|
| ffmpeg / ffprobe 6.x | LGPL/GPL (distro build) | decode, filter, encode (libx264, AAC, libvpx-vp9 decode) | yes |
| Python ≥ 3.10 | PSF | engine | yes |
| numpy | BSD-3 | beat tracking, analysis, synthesis | yes |
| Pillow | MIT-CMU | typography, stills camera, sheets | yes |
| PyYAML | MIT | presets, briefs | yes |
| Node ≥ 22.19 + hyperframes 0.10.6 + gsap 3.15.1 | Apache-2.0 / GSAP standard no-charge licence (free incl. commercial) | animated titles | optional |
| Chromium / chrome-headless-shell | BSD-style | hyperframes renderer | optional |
| faster-whisper | MIT (models: MIT/Apache) | local captions for kept speech | optional |
| tesseract | Apache-2.0 | (reserved) OCR of reference text | optional |
| rembg 2.0.88 (+ onnxruntime, scipy, scikit-image, pymatting, pooch) | MIT (deps BSD/MIT) | garment cut-outs for `./rc ghost`; no telemetry (its optional gradio UI has analytics disabled and is not used) | optional |
| BiRefNet-general-lite / ISNet-general-use models | MIT / Apache-2.0 | cut-out weights, downloaded once from github.com/danielgatis/rembg releases to `~/.rembg` | optional |
| ~~bria-rmbg-2.0~~ | CC BY-NC (non-commercial) | **not used** — commercial use not allowed | — |

## Assets

| Asset | Licence | Source |
|---|---|---|
| Fonts: Anton, Archivo Black, VT323, Bungee, Shrikhand, Rubik Mono One, Space Mono, DM Serif Display, Courier Prime, Inter Tight | SIL OFL 1.1 | Google Fonts (downloaded as TTF) |
| Fonts: Permanent Marker, Special Elite | Apache-2.0 | Google Fonts |
| `assets/audio/cc0/` music + SFX | CC0 1.0 | kmilo93sd library (Kenney, OpenGameArt, generated) — see its LICENSES.md |
| `assets/audio/rc/` SFX, beds and the three brand grooves | CC0 1.0 (original) | generated procedurally by `rcedit/synth.py` (music WAVs regenerate on `./rc setup`) |
| `assets/audio/rc/sfx/` meme sounds + `assets/audio/rc/meme/` meme music stings | CC0 1.0 (original) | generated by `rcedit/meme_sfx.py`: own synthesis and own melodies that recreate the *function* of famous meme audio (boom, sad trombone, sneaky pizzicato...), no recordings or meme songs, so no Content ID match |

## Network & cost posture
- Editing makes **no network calls**. `./rc setup` and `scripts/setup_hyperframes.sh` use the package registries only.
- No API keys are read. No paid service is called. Adding one (e.g. AI SFX, AI voice, stock music) requires the
  user's explicit authorisation in conversation — the master skill enforces this.

# Editor notes (lasting feedback)

Claude appends one line per lasting note you give, with the date, and mirrors anything
machine-applicable into `brand/overrides.yaml`. One-off notes for a single video are NOT recorded here.

- 2026-12-01 — System created. Defaults: hard cuts on the beat, true-colour product shots, flaws always shown.
- 2026-12-03 — **Keep the clothes hanger** in floating-garment photos/videos (ghost, ghost-video). Removing it makes
  the collar look odd. Only hands/arms/helpers are removed. (Code default: `KEEP_HANGER = True`; opt in with `--remove-hanger`.)
- 2026-12-03 — Preferred product spin: the photo turntable (front/back photos, quick flip, no side views), in the
  garment's true colour (match edited/dark photos to the unedited video when one exists).

- **Videos where someone talks (talking head / intro):** music strictly in the background. Bed at about -21 dB (≈9 dB below the voice before ducking) and ducked under speech; the voice always comes first. (Summer, intro Republic Clothes)

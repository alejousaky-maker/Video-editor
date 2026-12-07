# Editor notes (lasting feedback)

Claude appends one line per lasting note you give, with the date, and mirrors anything
machine-applicable into `brand/overrides.yaml`. One-off notes for a single video are NOT recorded here.

- 2026-12-01 — System created. Defaults: hard cuts on the beat, true-colour product shots, flaws always shown.
- 2026-12-03 — **Keep the clothes hanger** in floating-garment photos/videos (ghost, ghost-video). Removing it makes
  the collar look odd. Only hands/arms/helpers are removed. (Code default: `KEEP_HANGER = True`; opt in with `--remove-hanger`.)
- 2026-12-03 — Preferred product spin: the photo turntable (front/back photos, quick flip, no side views), in the
  garment's true colour (match edited/dark photos to the unedited video when one exists).

- **No background music** (Summer, Dec 2026): she doesn't like it. Voice + sound effects only, unless she asks for music on a specific video. SFX always under the voice.
- **Memes only on request** (Summer, Dec 2026): add memes + their sound/music effects ONLY when she asks for that tone (e.g. "funny", "with memes"). Otherwise keep her approved intro style: animated text, light funny SFX, no memes, no background music. Library: `presets/memes.yaml`, see `rc-funny-viral`.
- 2026-12-07 — **Natural colours, no pale look** (Summer): iPhone clips are HDR (HLG/BT.2020). Always tone-map them to SDR BT.709 first (zscale npl=203 + tonemap=mobius:desat=0) and use grade "true" (no kodak/faded) on vlogs, or the colours come out washed out.

---
name: rc-90s-commercial
description: Republic Clothes skill 1 - 90s fashion commercial. A "lost TV spot" from 1994-2003 streetwear culture - boom-bap on the beat, camcorder/VHS texture, poster type slammed on downbeats, PLAY OSD and date stamp. Use for brand spots, single-product hero ads, "make it feel 90s", "retro commercial".
---

# 90s fashion commercial  (`skill: 90s-commercial`)

**Feels like:** a skate-shop VHS ad taped off late-night TV — confident, a bit cheeky, analog.
Inspiration grammar: 90s/early-00s streetwear catalogues and skate videos (hard cuts on snares, fisheye-style
push-ins, date stamps, chunky condensed type). Re-create the grammar — never copy another brand's marks.

## Structure (bars at the track's BPM; planner scales to `duration`, default 18 s)
| Section | Bars | Cuts | Picks | On screen | Sound |
|---|---|---|---|---|---|
| hook | 1 | every 2 beats, first cut ≤ 1.4 s | hook / model / hero | HOOK slammed word-by-word (HyperFrames) | cassette clunk, PLAY ▶ OSD |
| build | 2+ | 2-1-1-2-2 beats, accelerates at the end | model, product, detail, bts | 1–2 sticker lines | type-hit on each sticker, flash-pop on section |
| hero | 1 | one 4-beat hold | the product named in the brief (true colour) | product + price sticker | 808 boom on the downbeat |
| cta | 1 | hold | best hero shot | CTA stamp | music fades out |

Look: `warm90s` grade on lifestyle shots, `true` on product shots; grain 0.45; VHS R/B fringe 0.7 (off on product
shots); scanlines; light leak between sections; vignette.

## Copy formulas (write in brief.yaml)
- Hook (≤ 6 words): nostalgia + claim — "Remember when ads were cool?", "Rewind to '96", "Your dad's jacket. Better."
- Lines: material/era facts, 2–4 words — "Ringer tee, '96 cut", "Faded the honest way".
- CTA: "Shop the rack", "On the site now". Never "Buy now!!!".
- `osd_stamp:` real-looking date in the brand era, e.g. "JUN 14 1996".

## Footage that works
2+ model/lifestyle shots with movement, one clean full-garment `hero_`, 1–2 `detail_`. Vertical video best;
landscape is smart-cropped on the subject (products in landscape get blurred-fill so they're never cropped).

## Tuning
Faster: `pacing.min_shot: 0.45` + build `beats_per_shot: [1,1,2]`. Less analog: `look.vhs: false`, `grain: 0.2`.
Music swap: `music: assets/audio/...` in brief (any CC0/owned track; beats are detected automatically).

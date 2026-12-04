---
name: rc-floating-garment
description: Republic Clothes floating-garment / invisible-mannequin ("maniquí invisible", "ghost mannequin") look from REAL photos, without generative AI - clean cut-out, neckline cavity shadow, subtle volume, drop shadow, 2.5D sway, and a front->back turntable when a back photo exists. Use for product photos for the shop, "prenda flotante", "como Photoroom", turning garments, white-background listings.
---

# Floating garment (`./rc ghost`)

**House rules (from the owner):** keep the clothes hanger — never remove it (the collar looks odd without it);
only hands, arms and helpers are removed. Preferred spin = the photo turntable (front/back photos, quick flip,
no side views) in the garment's true colour.

Faithful alternative to AI "ghost mannequin" tools: every visible pixel is from the user's photos.
Never generates side/back views; the edge-on instant of a turn passes in motion-blurred frames.

## Photos to ask for (tell the user exactly this)
- Whole garment in frame with space around it; plain background that contrasts with the garment
  (white wall/sheet for dark clothes, dark for light clothes); even daylight, no harsh shadows; full resolution.
- Flat-lay from straight above, or on a hanger against a wall (the hanger stays in the picture).
- For the turn: a **front** and a **back** photo, same setup and distance.
- Name them `<name>_front.jpg` / `<name>_back.jpg`.

## Run
`./rc ghost footage/jacket_front.jpg --back footage/jacket_back.jpg [--bg white|offwhite|paper|#hex] [--dur 6]`
Outputs (`ghost/` next to the photo unless `--out`): `hero_product_<name>_ghost.mp4` (1080x1920, usable directly as
footage in `./rc make` — it is tagged hero/product), `<name>_ghost.png` (transparent), `_ghost_square.jpg`
(2000x2000 shop listing), `_ghost_vertical.jpg`, back square, and a contact sheet.
Motion: `turntable` (auto with a back photo), `sway` (±14° perspective, one photo), `still`.
Default cut-out = BiRefNet-general (~30–40 s/photo on CPU, ~8 GB RAM peak; handles busy floors, other clothes
nearby, dark fabrics). `--fast` = ISNet (seconds, little RAM; plain backgrounds only). The hanger is kept by
default; `--remove-hanger` exists but the owner does not want it.
Lay sleeves along the body (not raised) for a natural silhouette; the tool keeps whatever pose the photo has. Tune `--volume` / `--neck` 0..1.5.

## Check before delivering (mandatory)
Open the sheet and a full-res frame. Reject and ask for a retake if: part of the garment is missing (the tool warns
when the garment touches the photo edge), background pieces or hands remain, logos/prints are cut, the cut-out ate
fabric (dark velvet on dark backgrounds). `shading_delta_e` must stay < 4 (it is luminance-only).
Defects stay visible: never paint over them. If a flaw exists, also deliver a close-up of it.

## From a video of the garment turning (`./rc ghost-video`) — best result
Every frame is a real view, so sides and sleeves are real (no flip trick).

Shooting brief for the user: hang the garment (string or hanger on a door frame/curtain rail), phone fixed on a
tripod/books, vertical, whole garment in frame (~60–80% of the height) with space around, plain contrasting wall,
even daylight, 1080p/4K 30 fps. Twist the hanger and let it turn by itself: 8–15 s, at least one full turn.

1. `./rc ghost-video turn.mp4 --analyze-only` → `turn/turn_analysis.json` + `turn_analysis.jpg`. Read both. It reports:
   motion `spin` (keeps turning) or `swing` (twists back and forth), angle coverage (`full 360°` or `about ±N°`),
   loop start/end (one full turn = exactly 2 side views, or one full back-and-forth), seam mismatch, garment in
   frame, size, camera shake, light flicker, sharpness, `usable`, and concrete reshoot `advice`.
   If not usable, send the user the advice instead of rendering junk.
2. `./rc ghost-video turn.mp4 [--bg white|paper|#hex] [--loops 2] [--model birefnet-general-lite]` →
   `hero_product_<name>_turn.mp4` (seamless loop when the turn repeats cleanly, otherwise one clean turn; spins
   retimed to constant speed, fractional frames blended, anchored at the collar), widest-view shop stills, sheet.
   Cut-outs: BiRefNet-lite by default (~13 s per frame on CPU at 15 fps, so ~20–25 min for a 6 s turn) because
   the fast ISNet model drops whole sleeves against busy backgrounds; `--fast` uses ISNet (~1 s/frame) for
   plain-wall footage. Hands, arms, hanger and a helper's sleeve are removed automatically; fabric that a hand
   covered is NOT invented — tell the user to film hands-free (string/hook, twist, let go).
3. Inspect the sheet and a few full-res frames (edges, sleeves complete, logo legible) before delivering.

## Best of both: photo turntable + real sides (`--front-photo/--back-photo`)
When the user has a turning video AND clean front/back photos, this is the preferred look (the user picked it):
`./rc ghost-video turn.mp4 --front-photo ghost/<name>_ghost.png --back-photo ghost/<name>_back_ghost.png`
(raw photos also work; run `./rc ghost` first to check their cut-outs). Front hold (photo, gentle sway) →
eased turn where 45°–135° are the REAL side frames from the video (constant speed so they are visible,
continuous speed so the photo↔video switch doesn't jolt, motion blur at the switch) → back hold (photo) →
turn through the other real side → same front photo, so it loops perfectly.
Colours: `--tone video` (default) matches the photos to the unedited video (truer product colour, e.g. when the
photos were edited dark); `--tone photo` keeps the photos' grade and matches the video to them.
Without photos: `--style turntable` holds on the cleanest video frames; `--style loop` is the continuous turn.

## Video only → the preferred original look (`--style flip`)
When the user sends just a turning video (no photos): `./rc ghost-video turn.mov --style flip` scans the video,
separates front/back by the side views (faces alternate at every side view — never by appearance, since many
garments print the same text on both sides), picks the cleanest frame of each face (wide, no hand over the fabric,
fully inside the video frame, sharp, smooth outline), cuts both out at full resolution (BiRefNet, hanger kept,
hands removed) and renders the photo turntable. ALWAYS open `<name>_faces.jpg`: if a face is wrong, at an angle,
or touches the frame edge, re-run with `--front-time T --back-time T` (pick times from a contact sheet), or
`--front-face b` to swap.

---
name: rc-floating-garment
description: Republic Clothes floating-garment / invisible-mannequin ("maniquí invisible", "ghost mannequin") look from REAL photos, without generative AI - clean cut-out, neckline cavity shadow, subtle volume, drop shadow, 2.5D sway, and a front->back turntable when a back photo exists. Use for product photos for the shop, "prenda flotante", "como Photoroom", turning garments, white-background listings.
---

# Floating garment (`./rc ghost`)

Faithful alternative to AI "ghost mannequin" tools: every visible pixel is from the user's photos.
Never generates side/back views; the edge-on instant of a turn passes in motion-blurred frames.

## Photos to ask for (tell the user exactly this)
- Whole garment in frame with space around it; plain background that contrasts with the garment
  (white wall/sheet for dark clothes, dark for light clothes); even daylight, no harsh shadows; full resolution.
- Flat-lay from straight above, or on a hanger against a wall (hook is removed automatically).
- For the turn: a **front** and a **back** photo, same setup and distance.
- Name them `<name>_front.jpg` / `<name>_back.jpg`.

## Run
`./rc ghost footage/jacket_front.jpg --back footage/jacket_back.jpg [--bg white|offwhite|paper|#hex] [--dur 6]`
Outputs (`ghost/` next to the photo unless `--out`): `hero_product_<name>_ghost.mp4` (1080x1920, usable directly as
footage in `./rc make` — it is tagged hero/product), `<name>_ghost.png` (transparent), `_ghost_square.jpg`
(2000x2000 shop listing), `_ghost_vertical.jpg`, back square, and a contact sheet.
Motion: `turntable` (auto with a back photo), `sway` (±14° perspective, one photo), `still`.
Default cut-out = BiRefNet-general (~30–40 s/photo on CPU, ~8 GB RAM peak; handles busy floors, other clothes
nearby, dark fabrics). `--fast` = ISNet (seconds, little RAM; plain backgrounds only). Hanger removal only deletes
thin vertical hooks above the garment — collars and sleeves are never trimmed.
Lay sleeves along the body (not raised) for a natural silhouette; the tool keeps whatever pose the photo has. Tune `--volume` / `--neck` 0..1.5.

## Check before delivering (mandatory)
Open the sheet and a full-res frame. Reject and ask for a retake if: part of the garment is missing (the tool warns
when the garment touches the photo edge), background pieces or hands remain, logos/prints are cut, the cut-out ate
fabric (dark velvet on dark backgrounds). `shading_delta_e` must stay < 4 (it is luminance-only).
Defects stay visible: never paint over them. If a flaw exists, also deliver a close-up of it.

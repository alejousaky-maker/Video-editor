---
name: rc-ai-lookbook
description: Republic Clothes skill 6 - AI model fashion lookbook. One section per model/look with consistent identities, shutter-click per look, LOOK 01 - NAME labels, editorial serif type, house groove. Use for AI-generated or real model photos of outfits, collection lookbooks, "show the looks".
---

# AI model fashion lookbook  (`skill: ai-lookbook`)

**Feels like:** a printed lookbook flipped on the beat — editorial, warm film, the clothes are the subject.

## Identity consistency (critical for AI models)
- Name every model file `model-<name>_<look>.jpg`. One `<name>` = one identity, forever (keep a reference sheet
  per model in `brand/models/<name>/` and compare new generations against it before using them).
- Before rendering, LOOK at every model photo: same face shape, skin tone, hair, tattoos/marks, body type across
  that model's photos. Reject photos with warped hands, melted logos, extra fingers, garbled text on clothing.
- **The garment must match the real product**: compare each AI photo with the real product photo — colour,
  logo placement and size, print, collar/cuff details. If the AI changed the product, don't use it; regenerate
  with the real product as reference. The real `hero_` product shot closes the video so viewers see the true item.

## Structure (default 20 s, house 122 BPM)
hook (title, shutter) → look sections, **one model per section** (`group_by_model`), each section starts with a
flash + camera-shutter and a "LOOK 01 — MAYA" label (serif small caps, bottom) → cta (true-colour hero, sticker).
Stills move like a photographer's eye: pull-out reveals, slow drifts, tall full-body shots pan up from shoes;
repeated photos get a medium (torso) or detail crop, never the same frame twice.

## Copy
Hook: collection name ("Vol. 3 Lookbook"). Labels auto-filled from file names. CTA "Shop the looks".
Disclose AI imagery where platform rules or the user require ("AI-generated model, real garment").

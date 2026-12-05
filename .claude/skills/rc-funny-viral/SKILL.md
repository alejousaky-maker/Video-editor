---
name: rc-funny-viral
description: Republic Clothes skill 2 - funny viral clothing content. Relatable joke formats (POV, "me vs. the jacket", expectation vs reality) with freeze-frame + record scratch, meme captions, snap zooms, marker doodles. Use for humour, memes, "make it funny", trend-style posts.
---

# Funny viral clothing content  (`skill: funny-viral`)

**Feels like:** a friend's post that happens to sell a jacket. The joke is about *us* (vintage addiction,
thrift luck, fit checks) — never mocking customers, bodies or other brands. Funny ≠ cheap: the clothes still
look great and true.

## Joke engine (pick one per video, put it in `idea`)
1. **Denial → reveal:** hook "Me: I have enough jackets" → freeze + *record scratch* → the jacket → "zero regrets".
2. **POV:** "POV: you said 'just looking'" → rapid finds → bag full.
3. **Expectation vs reality** (both must be flattering to the garment — reality = the vintage fade is the point).
4. **Narrated detail:** marker arrows + "the stitching?? come on" over snap-zoomed details.

## Structure (default 14 s)
hook (1 bar, one 4-beat shot of `funny_`/`hook_` clip, meme caption top, freezes ~45 % in with record scratch,
music cut during the freeze) → turn (flash + boing, the product) → payoff (2-1-1-2-2 beat cuts, marker lines,
snap zoom with boing on a detail, doodle circles) → cta (red sticker).

## Copy
Meme captions: lowercase, conversational, ≤ 7 words. `texts.freeze:` the freeze caption ("*record scratch*",
"yep. that's me."). Lines in marker: "the jacket:", "the fade?? the buttons??". CTA: "your turn", "go get yours".

## Memes (only when the user asks for a funny / meme tone — Summer's standing rule)
Watch/transcribe the footage, find the 2–4 moments that are actually funny, and drop a meme on each one,
matched to the situation. Library: `presets/memes.yaml` (situation -> picture treatment + original sound/sting
+ caption). Add to the timeline (or `memes:` in brief.yaml), `t` = output second of the moment:

```json
"memes": [{"id": "dramatic-zoom", "t": 3.1}, {"id": "fail", "t": 9.8, "text": "it didn't fit."}]
```
`./rc render` expands them (splits the shot, punch/shake/B&W/red look, freeze, SFX, sting, caption, flash,
letterbox, mutes music under stings). Edited a meme? `./rc render timeline.json --redo-memes`.

| Situation in the footage | meme id | what it does |
|---|---|---|
| sudden realisation, side-eye, "wait..." | `dramatic-zoom` | B&W punch-in + heavy boom |
| unexpected reveal, rare piece | `plot-twist` | red look + "dun dun DUNNN" + PLOT TWIST |
| doesn't fit, mistake, sold out | `fail` | B&W + sad trombone |
| missed the drop, sad story told dramatically | `tiny-violin` | B&W + sad violin sting |
| nailed it, perfect fit, sold in minutes | `win` | flash + victory fanfare + sparkle |
| the find, holy-grail tag, glow-up | `holy-grail` | glow + angel choir |
| awkward silence, nobody asked | `awkward` / `awkward-wait` | crickets / elevator vamp |
| "just one more", sneaking the haul | `sneaky` | sneaky pizzicato |
| "yep, that's me" | `record-scratch` | freeze-frame + scratch (voice keeps going) |
| expectation vs reality | `expectation` then `reality` | buzzer + B&W / ding + flash |
| drop is live, let's go | `hype` | air horn + shake |
| tiny thing treated like a movie | `overdramatic` | letterbox + epic hit |
| price tag, last one in your size | `final-boss` | red look + boss music |
| pun / cheesy line | `bad-pun` | ba-dum-tss |
| self-own | `bonk` | bonk + shake |
| before a reveal | `drum-roll` | drum roll |
| dreams shattered, price shock | `shattered` | glass shatter + B&W |
| jump / fall / bounce / look at this detail | `going-up` `going-down` `boing` `snap-zoom` | slide whistles, boing, whip zoom |

Rules: max ~1 meme per 4 s (2–4 per 30 s); a meme reacts to something real in the footage (a face, a word, a
pause), never random. Put freezes in pauses (they keep her voice). On product shots a meme only adds sound +
text: product shots never get B&W, red, zoom or freeze. Check every meme frame in the inspection pass.

## Humour safety
Only CC0/generated SFX (record-scratch, meme-boing, tape-stop, sitcom-chuckle and the whole meme kit in
`rcedit/meme_sfx.py` are ours: original synthesis and original melodies, never a meme recording).
If the user wants a *real* trending sound, add it in the TikTok/Instagram app at upload (licensed there) —
don't bake it into the file. User-owned meme clips/images can go in `assets/memes/user/` and be used as
`image` overlays. No copyrighted meme
audio/video (see `.claude/skills/editing-videos/memes/README.md` for Content-ID risk). One gag per 3–4 s max;
the garment is on screen at least 60 % of the time.

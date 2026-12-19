# LooseQualia5

![pic](pic.png)

**Four places to put a thought, and about 13,000 words to wander through.**

LooseQualia4 gave each part of the picture its own slot ("a photograph of the <light> <character> <place> <thing>"),
each written after block 8 of Qwen3-4B as a point in its space, and each sliding on its own. LooseQualia5 adds:

**The four slots are free concepts, not roles.** They started as light / character / place / thing, but any
concept can go in any slot, and destinations from the big list ignore roles. Their position still matters: Qwen
reads left to right, so slot 4 (last) sees the other three, and slot 1 sees none of them. The page names them
slot 1–4, every slot's suggestions come from one shared list, and each `slide.json` records which slot slid.
Splitting `picture_change` by slot across many wander slides will show whether the last slot shapes what the
picture is *of*.

1. **The big list.** Words harvested from Qwen's own vocabulary, read once at block 8 and cached.
2. **Destinations by distance.** Wander and "new destination" pick from the big list by how far a word is from
   where the slot rests, set by a strangeness slider.
3. **Gliding slides.** Pictures between painted frames, decoded from straight lines between FLUX's latents.
4. **Numbers per slide.** Each `slide.json` logs the concept distance and how much the picture changed.

## First results: 5 wander slides (RTX 3060, 512 px, 19 Dec 05:43–05:52)

Built and running: the harvest found **11,706 one-token words**, and destinations come from them by distance.

![every frame of the 5 slides; painted frames outlined](runs/slides_20261219_wander.jpg)

| slide | concept distance | picture change |
|---|---|---|
| slot 2: ancient → psychiatric | 0.99 | 0.035 |
| slot 2: psychiatric → mediation | 0.84 | 0.041 |
| slot 4: lighthouse → tagging | 1.01 | **0.234** |
| slot 1: golden → again | 0.95 | 0.164 |
| slot 2: mediation → bead | 0.80 | 0.150 |

- **How far a word is in Qwen's space says little about how much the picture changes.** All five destinations
  were about equally far (0.80–1.01, the default middle ring), but the picture changed between 0.035 and 0.234.
- **Abstract words barely paint.** *psychiatric* and *mediation* left the golden lighthouse untouched; *bead*
  moved it at once.
- **The last slot changes what the picture is of.** *lighthouse → tagging* sank the lighthouse, and a person
  tagging fish on the rocks walked in. That's the biggest change of the five, fitting slot 4 seeing the other
  three.
- **In-betweens** are smooth where the scene keeps its layout. Where the whole scene changes they look like double
  exposures, because a straight line between two different scenes' latents is about a crossfade. They are still
  softer than a hard cut.
- **Time:** 83–107 s per slide (12 painted + 33 in-between frames).

Five slides are a first look, not proof. The `slide.json` logs will settle the per-slot and abstract-vs-concrete
patterns after a longer wander.

```
python3.13 -m pip install -r requirements.txt
python3.13 loose5.py        # http://127.0.0.1:8044
```

The **first start** takes longer:
- It harvests the words from FLUX's own tokenizer into `data/words.json`. Push that file if you like; then it
  never needs building again.
- It reads every word's block-8 state into `cache/bank.npz` (float16, about 70 MB).
- Both are reused afterwards.

## The big list (`words.py`)

This is LooseQualia3's harvest, unchanged in spirit:
- every token of the model that starts a word, lower case only (names off), 4–14 letters
- an English frequency list drops word pieces ("televis") and n't stems ("shouldn")
- the 150 commonest words (the, with, have) are skipped
- plain inflections go when the base word is there (plants → plant)
- the **fence is on**: `fence.txt`, LooseQualia3's stem list and a profanity check keep words out of every
  picture, and the bank is fenced again when it loads

The words are read in batches of 64. Each row is padded at the end and masked, and the forward pass is cut off
right after block 8, so the other 27 blocks never run. A test checks this gives the same state as reading each word
alone. The centre that blends and distances are measured around stays the palette's mean, as in LooseQualia4.

## Destinations by distance

Distance is cosine distance around that centre, between the slot's current concept and every word in the bank.
The strangeness slider chooses a ring by nearness rank:

| strangeness | ring by nearness |
|---|---|
| 0 (close) | the nearest ~1% |
| 0.35 (default) | 12–24%: a middle ring |
| 1 (anywhere) | 0–100% |

The word comes at random from the ring. The last 30 picks are avoided so wander doesn't circle.

## Gliding slides

FLUX now hands back its finished latent with each frame. Between two painted frames, `smooth` pictures (3 by
default) are decoded from points on the straight line between their latents. The same idea as your
`interpolate.py`, but on FLUX.2's own latents and VAE, so the in-betweens line up with the painted frames (same
seed, same composition). They are spread by how much each step changed the picture: more where it jumps, none where
it doesn't.

The page plays all frames evenly, with no CSS fade once frames come faster than about 9 per second. The GIF uses one
shared palette. With OpenCV installed there is also an MP4 at 24 fps.

What this does and doesn't fix:
- **Fixed:** the in-betweens remove the hard jumps between painted frames.
- **Not fixed:** fine texture can still "boil", because FLUX repaints every painted frame from scratch. More
  painted frames (the frames box) is the honest fix for that, at the cost of time.

## Logged per slide (`runs/<time>_slide_<slot>/slide.json`)

`concept_distance` · `destination_rank` (the share of the bank nearer than the destination) · `picture_change`
(first → last) · `picture_path` (the sum of the step changes) · `biggest_step_share` · `t` of every painted
frame · `painted` and `in_between` counts · timings.

Together these ask: **does a longer trip in Qwen's space make a bigger change in the picture?** Plot
`concept_distance` against `picture_change` once there are a few dozen slides.

## Also here

`check.py` (from LooseQualia4) measures which slot FLUX takes a modifier from: the modifier's slot, the noun's
slots, single readers, writes at blocks 2, 8 and 17, and random writes. Run it with `python3.13 check.py`.

## Ledger

- ✓ Tiny models:
  - the batched reader matches one-at-a-time reading
  - close picks land in the nearest 5% and "anywhere" picks spread out
  - in-betweens sit between their frames, and a latent decoded from itself gives the frame back
  - the harvest keeps whole lower-case words and drops names, pieces, inflections and fenced words
  - slides log every new number
- ○ Not on the 3060 yet: harvest size (LooseQualia3 got ~13k one-token words), bank build time, and how the
  in-betweens look.

Tests: `python3.13 -m unittest -v test_loose5` (about 15 s, no downloads).

Lineage: LooseQualia3 (spots, harvest, fence) → PaintBySlidingConcepts → VisualPathAtlas → LooseQualia4 (slots,
even steps) → LooseQualia5. Part of the [Genealogy](https://github.com/anttiluode/Genealogy).

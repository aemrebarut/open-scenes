# Plate

The plate is the photograph the scene is built on. It carries the mood of a seed image into a new place.

## Recipe that works (scene 01)
1. Midjourney explores places: `--ar 16:9 --style raw --sref <seed url> --sw 120`. Good compositions; colour too saturated, lamps too orange, cables tangled, 1456 px wide.
2. Nano Banana Pro re-photographs the chosen place, image refs = [Midjourney picture, seed]: "keep the place, change how it was photographed". Output 2752 x 1536.
3. Single-element edits (cables, one lamp off) hold the rest of the frame to under 0.1 px, so they can be differenced.

## Generation loss (the user flagged this; measured 2026-11-22)
Each Nano Banana Pro pass adds broadband noise and a 2.5 px periodic dot pattern. Sky-patch noise out of 255:
Midjourney 0.4, one pass 2.5, two passes 3.7, three passes 4.6.
- At most two generative passes on anything that is shown.
- A spectral notch does not fix it (the damage is broadband). Non-local means (`stages/clean_plate.py`, h=4) brings it to 0.5 and keeps edges, at the cost of a slightly painterly look up close.
- A plate must carry no baked noise at all: the stream adds fresh sensor noise each frame, and static noise under moving noise is a tell.
- Helper images (a lamp switched off) never reach the screen. They are only differenced, cleaned first.

## Gates
- Copy check against the seed (`judges/copy_check.py`): ORB homography inliers under 25 and DINOv2 cosine well under 0.9.
- Pattern check (`judges/pattern.py`): noise under 1/255 in a flat patch, no spectral peak.

## The source decides (22 November 2026)
Measured with the blind panel (real photographs 93):

| Path | Panel |
|---|---|
| Midjourney picture | 6 to 8 |
| Midjourney, then one Nano Banana Pro re-photograph | 18 |
| the same, with more "restore detail" edits at 4K, with or without a photographic second reference | 7 to 14 |
| one Nano Banana Pro pass at 4K from a photographic picture, new composition given in words | 82 to 86 |

- An image-to-image pass that is told to keep the picture keeps its surfaces too. Painterly in, painterly out.
  No prompt and no resolution fixes it.
- Photographic quality has to be in the reference. Give the model a photographic frame and ask for "another frame
  from the same roll: same camera, same evening, a different street", with the composition in words.
- So Midjourney is for exploring mood and composition only. Its pixels never go into a plate.
- Call Gemini directly (`harness/stages/plate_detail.py`, model `gemini-3-pro-image`, `imageSize: 4K`) for
  5504 x 3072. Through Curator the same model returns about 2752 wide.
- Select with the panel before a person looks: `BLIND_ALL=1 ... blind.py <scene> cand`.

## Upscaling (noted for later)
The user picked Topaz for super-resolution in another project: fal model `fal-ai/topaz/upscale/image`, "High Fidelity V2". Candidate for plates if 4K generation is not enough. Untested here.

## Twins: repeated elements must not be copies (2026-11-22, raised by the person)

Image models draw a pair of shutters or grilled windows as copies. `harness/judges/twins.py` finds repeated elements
and scores each pair: `look` (a vision model compares the two crops as objects, 0 = copy, 100 = different objects)
and `match` (correlation of aligned fine detail). Real pairs so far: look 42 to 80, match under 0.28, but the real
set has lamps and fences, no windows; regular bars correlate highly whatever their wear, so read `look` first.

`harness/stages/plate_repair.py` fixes a pair by regenerating one small 16:9 crop and pasting it back under a mask
that covers only the element, so the rest of the plate keeps its single pass. What worked in the instruction:
- two or three quiet, physical differences, each located ("stops two centimetres short of the ground at its left end");
- "every surface keeps the colour and brightness it has now", and "no new parts, no bright metal, no heavy damage".
Five named damages in one request came back as a wrecked, brightened door. Fine detail in the pasted area rose by
1.3 to 1.4 times (the model sharpens a little); acceptable at 3% of the frame, not for large areas.
After a repair, run `split_lights` again (it scales the lamp layers by new surface over old) and then `event_layers`.

## Straight parallel things: do not ask the model to bend them (2026-11-23)
Window grilles come out dead straight and evenly spaced. Asking the image model for "one bar bows very slightly" gave
wavy bars and a collapsed blind in 9 candidates of 9. `plate_repair.py irregular` does it by hand: a seeded smooth
displacement inside the box, largest shift about 1.4% of the box width (1 cm on a 1 m window). Run after `apply`.

## Detail multiplies light (2026-11-23)
split_lights used to build the fine base as fine plate minus coarse light. All lamp-lit detail stayed in the base,
too strong and orange: coloured speckle when the lamp went out. Now fine detail is a brightness ratio applied to base
and lights alike. And the plate's grade leaves less blue under the lamp than the lamp-off helper has; a subtracted
base keeps that as a yellow stain, so `off_fix.jpg` holds the difference and the browser adds it as the lamp dims.

# Cables: the first objects taken out of the picture and put back as 3D

Why: everything else in a scene is the plate (a picture) plus air (particles, fog). A cable that should move cannot stay
in the picture. The pattern here works for any thin object: find, lift into 3D, measure its look, paint it out, draw it
back from the measurement, move it with physics.

## The stage (harness/stages/cables.py)
- find: a vision model gives 5 to 9 rough points per free-hanging cable (fractions of the frame). It is about 1 to 2%
  of the frame off, which is enough to start from.
- trace: a dark-ridge map (largest Hessian eigenvalue over three widths, relative to local brightness); dynamic
  programming follows the ridge near the rough line. Two cables cannot take the same ridge.
- 3D: each end's distance is the nearest surface in the depth read around it (the cable itself is too thin for depth).
  Sag is the one free number; it is fitted by distance from traced points to the projected curve (not point to point:
  equal steps along a 3D line are not equal steps in the picture). Rest shape = traced pixels on their rays at the
  fitted depth, so the cable is drawn exactly where the photograph has it.
- ends: the last 5% at a fixing is left in the picture (insulators, clamps). The drawn cable joins the stub.
- look: core colour along the cable in base and in each lamp layer, and the line's width (sigma) across it.
- paint out: each cable pixel becomes a blend of the picture on its two sides, straight across. cv2.inpaint smeared
  the roof edge the cables cross; this does not. bundle/with_cables/ keeps the layers before (the fallback uses them).

## The motion (web/cables.js)
Rest shape plus five modes, each a damped oscillator: sideways swing with 1, 2, 3 half-waves at n * sqrt(g / (8 sag)) / 2 Hz
(1.1 to 2 Hz here), up-down with 2 half-waves and with 1 (2.86 times the first swing). Drive: drag on a cylinder,
1/2 rho Cd d |U| U, U relative to the moving cable (so air damps it), wind sampled from the street's flow at six places
per cable, with gusts of the strength the snow gets there. Result at 1.5 m/s: 3 to 7 mm. That is what real cables do in
a light wind; do not turn it up to make it show.

## The drawing, first try (kept as a warning)
Ribbons into their own float picture, a Gaussian line of the measured width (never finer than 0.45 px, with its peak
lowered to keep the same area), colour = base + wall x lamp level + far x lamp level. The scene pass lays it over the
plate before the fog.

## Known limits
- A cable leaving the frame: its far fixing is guessed (0.6 of the seen length further, 2% sag), so it barely moves.
- No snow lying on them. No occlusion test (none of these pass behind anything).
- Mass is from diameter (1500 kg/m3), diameter from the blurred line width: within a factor of two at best.

## Headlight glints on swaying cables (2026-11-23)
- In `web/render_webgpu.js` (`ribbons()`), whenever a car sweep is active (`sdata[63] > 0.001`), each cable vertex evaluates Kajiya-Kay anisotropic cylinder shading along its live wind-swayed 3D tangent `T` against the shared dipped `beamShape()` (stray upward spill) plus upward bounce from the lit snowy street directly below. Zero added light at rest (`1.9` levels rms round-trip untouched).

## Lift the look, do not model it (second pass, 2026-11-23)
The Gaussian line of one width was visibly worse than the photograph: softer, thicker near the pole, a step where it
met the stub. Rule since: an object taken out of the plate must first give the plate back at rest, and the stage must
prove it (numbers and a 4x sheet: picture, picture without the object, object drawn back).
- For each pixel near the cable: behind (blend of the two sides), core (darkest point across), cover =
  (behind - picture) / (behind - core). Then picture = behind (1 - cover) + core cover, exactly, in brightness.
- Cover is stored straightened, 2 samples per plate pixel (1 per pixel lost 5 levels rms to double resampling). Give
  every written pixel its own strip coordinates, not those of the sample that reached it (a third of a pixel matters).
- Under a faded cover the layer is (picture - core c) / (1 - c), so the join with the stub has no seam.
- Take only the stretch that hangs in free air: where the depth read has something as near as the cable beside its
  line (the pole, an insulator), "behind" cannot be told from the sides. One cable of seven had no free stretch.
- The depth map needs the cable taken out as well.
Result: 1.9 levels rms in brightness at plate size, 3.0 in the worst colour channel (the cover is one number per
pixel, so coloured fringes are not reproduced).

## Fog and thin things (2026-11-23, after "the top cable sometimes becomes too black")
Measured over 40 moments: the cable went to pure black for tens of seconds at a time, and was washed out at others.
Two causes, neither in the cable itself:
- The cable was laid over the scene before the fog, so it was fogged at the distance of the sky behind it (90 m, not
  15 m). Now the cable pass also writes distance, and the scene pass fogs the cable at its own distance and lays it
  over the fogged background.
- When the air is thinner than in the plate the fog gives contrast back. As a straight line about the air's light,
  that sends anything dark to below zero. It is now a power of the ratio on the dark side: same slope, never black.
The same went for everything thin and dark against the sky that the depth read cannot see (stubs, insulators, pole
steps): stages/cables.py gives the stubs the fitted curve's distance and every other thin dark thing the distance of
the nearest thing that has one.
Check to keep: darkest pixel near the cables over many moments against the plate's (now 14 to 34 against 30; it was 0),
and each cable's contrast against the plate's (median equal, range 0.6 to 1.15 as the fog passes).

# Proxy and relighting

The proxy is the scene as geometry in Blender (Cycles, OptiX on the worker), built from the plate's depth read.
It exists to answer "what would this light do here?" for lights the plate never had.

## Ratio relighting
Render the proxy once per light with plain grey surfaces, and once with only the sky. Then

    light layer = base * pass_light / pass_sky * k

`base` is the plate without its lamps (albedo times sky light), so albedo and shading cancel and the plate's own
texture carries through. `k` is one number per colour channel, fitted once on a light we can measure.
The proxy needs correct geometry and irradiance. It does not need textures.

## What is measured (scene 01c, 23 November 2026)
`harness/judges/relight.py` predicts the wall lantern's layer this way and compares it with the layer measured
from the lamp-off helper (log correlation where the measurement exists):

| Proxy | wall | far |
|---|---|---|
| depth mesh, fog 0.02/m | 0.64 | 0.83 |
| the same, mesh opened 0.45 m around each lamp, fog 0.012/m | 0.66 | 0.70 |
| the same, fog 0.03/m | 0.72 | 0.82 |

- The lamp's own fixture is in the depth read. Left in the mesh it shadows the wall behind the light. Open the mesh
  around each lamp.
- The measured layer is cut off where it gets dim (the split keeps only where light clearly lands). The render
  keeps the dim tail across the whole street, which is physically right. Judge only where the measurement exists.
- A depth mesh is a shell seen from the camera: no back faces, no surfaces the camera cannot see. Light that should
  be blocked by a hidden wall leaks. A modelled proxy (boxes for the houses, a ground plane) is the next step up.
- Each pass takes 4 to 8 s at 256 samples on one 4090.

## Run
    scene blender 01c stages/proxy_depth 256 sigma=0.03 g=0.75 tag=v1
    scene py 01c judges/relight v1

## The "leak" was the measurement, not the render (2026-11-23)
The relight judge counted light the render puts where the measured lamp layer has none: half as much again (0.50).
The audit and I both blamed holes in the depth shell. Test: add the modelled houses' hidden bodies and an
out-of-frame ground to the render (stages/model_street.py, proxy_depth model=1). Leak 0.50 -> 0.49. Not the cause.
What it was: the measured layer is too short. It comes from a generated lamp-off picture, which only took the light
away near the lamp. judges/reach.py shows it without the render's help being assumed: on white snow outside the
measured layer, the "lamp-free" picture's red/blue ratio climbs from 0.29 to 0.42 as the predicted share of lamp
light goes from 3% to 17% (correlation 0.75). After stages/extend_lights.py moves that share from the base to the
lamp's layer the ratio is flat (0.27 to 0.30).
- Before believing a judge that says the render is wrong, ask what the plate itself can say about who is wrong.
- Moving light between layers must be continuous in space. "Only where nothing was measured" left the old layer's
  outline on the wall when the lamp went out; per-colour differences left coloured rings. One smooth number per
  place (the unmeasured part of the predicted light), and trust the measurement where it is strong.
- After extend_lights the relight judge's numbers are circular for these two lamps (0.96, leak 0.02): the layer now
  contains the render's own tail. They only mean something again for a light that was not used to build the layers.
- The hidden bodies are still needed for anything lit from a new direction (headlights, a window opposite).

## Lantern-off glare & physical tail normalization (2026-11-23)
A persistent curved pale halo on the corner facade when `wall=0` (visible even at 1x, glaring at 2.5x contrast boost) traced to two exact bugs:
1. `split_lights.py` thresholded reach on luminance (`0.21R + 0.72G + 0.07B > 0.0025`). Warm orange lantern light on dark blue dusk stucco lives mostly in Red, so the split cut off midway across the facade even though `wall_off.jpg` was completely clean across the whole building. Fix: warm-aware reach `max(lum, 0.65 * d_R)` with `reach_thresh = 0.0012`, zero `floor` inside active `keep`, and sharper `off_fix` (`sigma = 1.5`, removing the blurry blue conduit rim).
2. `extend_lights.py` subtracted unnormalized `ratio * k` instead of the exact physical share of the lit plate **`r / (1 + r)`**, AND applied Blender's unhooded point-light proxy onto the lamp's own host building (where the isotropic point light sits 1.3 m out in front of the corner and over-predicts the front-left facade by 4-5x, subtracting `-30` sRGB Red on the left while shutting off in a circular crater near the lantern). Fix: use `r / (1 + r)` (`k_eff = 1.5 * k` for `wall`) and exclude the lamp's host building wall + above-hood roof (derived automatically from 3D `P, N` around the brightest measured pixels) where `wall_off.jpg` already captures the exact hooded/corner shadows.
3. **Ground snow hue band (`extend_lights.py`):** `wall_off.jpg` only removed ~60% of lantern warmth on the snow road directly under the lantern (`y = 0.76..0.80`), so subtracting `1.0 * meas` carved a warm horizontal stripe across mid-road while foreground snow (`y = 0.86`) dropped cleanly. Fix: on ground pixels (`|N.y| > 0.55..0.80`), replace per-channel `max(L_p - meas, 0)` with a single scalar per-pixel unmeasured fraction `part_g = clip(1 - 0.22 * lum(blur(meas, 6)) / lum(blur(L_p, 6)), 0, 1)` and `k_eff = 1.15 * k` (avoiding both the mid-road stripe and per-channel colour-crossover rings). Result: road center `R/B` spread during `wall=0` drops 4x (`0.175 -> 0.044`), matching `base.jpg` (`0.042`), with `reach.json` snow correlation `+0.022` (flat across all 6 bins).
4. In `web/stream.js`, `dropout()` used `wall *= 0.015`, which multiplied by the shader's `5x` HDR clipped-glass boost produced `+29.7` Red on the glass and `+9.2` Red on the corner wall. Set `wall = 0` for a true dark dropout.

## Headlight events: despiking, bilateral smooth, and organic Ackermann arcs (2026-11-23)
- **Downpipe speckles & pole halo bleed (`event_layers.py`):** Grazing creases in MoGe depth meshes can spike `pass_headlights / pass_sky` up to ~10x on 1-2 px strips. Despike `ratio` with a `7x7` `scipy.ndimage.median_filter` clamp (`min(ratio, med * 1.85 + 0.35)`), and smooth passes with a depth-aware bilateral kernel (`|delta inv_depth| < 0.045`) instead of blind Gaussian blur.
- **Organic Ackermann trajectory (`event_headlights.py`):** A sideways-sliding `-42..+42 deg` 7-key sweep both looked non-physical (crabbing sideways) and snapped off abruptly on the right wall (`Key 6` still `max = 0.052` ~60 sRGB when `evI` cut `1 -> 0` in 1 frame). Replace with a 12-key (`4 x 3`, `5504 x 2304`) pure tangent right-hand Ackermann arc (`R = 5.5 m`, `xc = 3.8, zc = 8.8`, `yaw = -84..+88 deg`, velocity strictly tangent to heading) written to `proxy/<tag>/headlights_car.json` and read identically by `air.py` and `render_webgpu.js`. `Key 11` drops 75x to `max = 0.0006` (< 1 sRGB level) before the `8.5 s` eased sweep finishes.

## Stage-order gotchas (critical for agents!)
- `split_lights.py` overwrites `bundle/bundle.json` from scratch, dropping `objects`, `events`, `air`, `cables`, `reach`, and `gbuffer`.
- `extend_lights.py` caches its inputs in `bundle/before_reach/` and reads from `before_reach/` on subsequent runs. When re-running `split_lights.py`, **delete `bundle/before_reach/` and `bundle/with_cables/`** first, and run the full chain in order:
  `split_lights -> extend_lights m1 -> cables build -> objects post <box> -> event_layers v1_0.03 headlights 4.5 -> air -> wind -> gbuffer`
- `gbuffer.py` only writes `bundle["gbuffer"]` when `--out bundle/gbuffer.png` (not `gbuffer_optA.png`). Always generate `--out bundle/gbuffer.png` first and copy to `gbuffer_optA.png` if keeping A/B variants.
- `gbuffer.py --mode regen` takes `--regen <index>` (e.g. `1` for `pole_round_1.png`), not a full path, and outputs relative to `<scene_dir>` (pass `--out bundle/gbuffer_optB.png`).
- **Opaque Occluder Light-Leak Exclusion (`split_lights.py` `wall_exclude_polys`, 2026-11-26):** When an interior light (`light_wall`) and exterior sign/street light (`light_far`) are separated by an opaque architectural overhang (e.g., corrugated aluminum awning roof in `02a-night-laundry`), declare `split_lights.wall_exclude_polys` in `scene.json` (normalized `[u, v]` polygons) to transfer `100%` of energy inside that polygon from `light_wall` to `light_far` (`0.000000` energy loss). This eliminates white edge-detection streaks along metal corrugations when the sign is cut out (`far=0`) while interior lights remain on (`wall=1`).
- **Interior Backlit Doorway / Garage Cutouts (`event_alley_garage.py`, 2026-11-26):** When modeling a room behind an opening in a photograph, calibrate both the exterior sill (`plate_probe.py`) and vanishing-point interior walls/floor slab to the lens perspective, and clip interior floor spill strictly behind the doorway sill so MoGe depth noise outside the sill never leaks interior light onto the alley floor.

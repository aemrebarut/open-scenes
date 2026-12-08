# Judges

Work is steered by judges that are independent of what they judge. A person is asked only at milestones.

| Judge | Runs | Question | Reads |
|---|---|---|---|
| `camera` | worker | Do frames have a real camera's statistics (noise by brightness, noise correlation, colour noise, spectrum, edges, levels)? | stream frames, `refs/real_night` |
| `temporal` | worker | Is noise new every frame; how much of the scene changes and where? | frames 1/30 s apart (scene frozen) and seconds apart |
| `blind` | this machine | Shown one picture with no context, does a vision model call it a real photograph? Lists tells. | stream frames, real refs, known generated |
| `pattern` | worker | Periodic dot pattern and baked noise in a plate | plate |
| `copy_check` | worker | Is the plate a new place, not the seed? | seed, plate |
| `light` | worker | Does rendered light agree with the plate's light layers? | proxy passes, bundle |

## What we learned building them
- A judge is code and has bugs. Three were found on day one, each by a number that did not make sense: a cached
  shader meant changes were never measured; lamp flicker over wall texture looked like repeating noise; time rounded
  to 4 decimals made two frames share a sensor readout. When a number does not move, or moves oddly, suspect the
  measurement before the work.
- To measure the sensor, freeze the scene (`?freeze=1`): lamps, fog and exposure hold while noise keeps running.
- The director is a function of the clock, so `?at=<utc seconds>` renders any moment again. Every capture is repeatable.
- Statistical judges saturate: once every property is inside the real spread they say nothing more. The blind
  panel does not saturate and names what it sees, so its tells set the agenda and the statistical judges guard
  against regressions.
- The blind panel is calibrated by its controls, not trusted on its own: it must score real photographs high and
  known generated ones low in the same run. One generated control scored 88, so single results are noisy:
  judge several frames and read the mean.
- A frame of the stream scores far above the plate it is made from (59 against 10 to 18): grain, clipping lamps
  and fog are doing real work. The plate alone is the wrong thing to show a judge.

## What stills cannot judge (found by the person, 2026-11-22)

The blind panel gave the stream 86 to 90 while its fog moved about a thousand times too fast in bursts: the fog's
position was computed as time x wind speed, which jumps whenever the speed changes. No still-frame judge can see
that. Anything that moves needs a judge that looks at several frames: at least the size of the frame-to-frame
change over a minute, compared with real locked-off footage.

## Motion judge (`harness/judges/motion.py`, 2026-11-23)

Clips, not stills: `harness/scene clip <scene> <t0> <seconds> [query] [name]` writes score/clips/<name>.mp4 (30 fps).
Reference: refs/real_motion (15 real locked-off clips: 7 snow under lamps, 5 fog, 3 daytime spindrift; 14 from YouTube,
private measurement only).
- `measure` works. Flakes = what one frame has that the median of it and its four neighbours has not, found in a
  slightly blurred copy (without the blur a grainy clip yields only grain: our first numbers were all sensor noise).
  Reports count, area, streak length, contrast, alignment, plus how much the large soft structure changes in a frame
  and in a second, and the per-pixel noise. Read ours against the real min / median / max, and against the snow or
  fog clips alone: the full range is lenient.
- `watch` (a video model sees one clip blind) does not work yet: gemini-3.1-pro-preview at 10 frames a second gave 0
  to 9 of 15 real clips and described things in our clips that are not so. At its default 1 frame a second it calls
  everything a still photograph. A judge must first pass its controls.
- Found this way: after the position bug was fixed the fog moved less than any real fog clip (0.24 against 0.30-2.3
  levels per second); real delivered night footage has almost no per-pixel noise (compression removes it).

## What an outside audit found in the judges (2026-11-23)
- A pooled reference range hides failures. motion.py compared a snow scene with snow, fog and daytime spindrift
  together and reported "inside"; against snow alone it was outside on 7 of 11. Always score against the same kind.
- A reference set from one source teaches the judge that source. 34 of 41 real night photographs are one photographer's
  4:3 phone pictures; the blind panel recognises them by phone processing and framing, and camera.py tuned our noise
  toward a phone's denoiser. Not yet replaced.
- A judge that looks at a 1568 px frame cannot see what a person zooming in sees. Crops at 1:1 are needed.
- A mask that keeps only "where the measurement exists" cannot see light where there should be none (relight leak 0.50).
- NaN turned into 0 is a perfect score. A check that is skipped must say so.
- Every defect the person found, they found by zooming or by watching. Make the sheet they would look at and look at it.
- "Same kind" is not enough either: seven real snow clips were all night, close to a lamp, black sky. A dusk scene
  measured against them fails on contrast-driven measures whatever it does. Look at the references at 1:1 beside the
  thing judged before trusting the comparison.
- A measure built on detecting specks reports what clears the detector. Lengthening the shutter made measured streaks
  shorter, because smeared flakes fell below it.
- When a stage's input changes meaning (lamp layers that now reach everywhere), every later stage that thresholds on
  it has to be re-read. air.py's "where the lamp layers are empty" silently became "the darkest corners".

## textures (2026-11-23)
`judges/textures.py`: upgraded to native 4K (`3840 x 2160`, `120 px` tiles) and wired into `harness/scene judge` (`JUDGES_WORKER`). Measures every bundle layer's resolution against the plate, 8x8 JPEG blockiness on `light_wall`/`off_fix`, per-tile detail retention under dynamic lighting (`car05`, `car07`, `walloff`), and a dedicated pole ROI detail ratio (`pole_detail_ratio`).
- Baseline before 4K G-buffer: pole detail `0.764..0.796`. After 4K G-buffer + scalar detail restoration: **`1.05..1.15`** (Option A) and **`1.28`** (Option B), overall `score: 1.042`.
- `scene frames` now accepts `SIZE=WxH` (e.g. `SIZE=3840x2160`) and note: use `dt = 0.04` (not `0.0333333`) when capturing consecutive sensor frames so `Math.floor(t * 30)` never repeats a frame index.

## Mandatory visual stress tests (2026-11-23)
Numbers and 1x crops can hide subtle artifacts that human eyes immediately spot in motion:
- **2.5x local contrast boost** on lamp-off (`wall=0`) walls catches faint arcs, rings, cyan/orange colour shifts, and blurry `off_fix` rims that vanish at 1x thumbnails.
- **3x amplified `(lit - plain)` difference crops** at 1:1 4K around every depth silhouette catch offset vertical bands, 1-px edge cliffs, and dark troughs before they ever reach a reviewer.

## Movement Assessment Eval (`harness/judges/movement_eval.py`, 2026-11-26)
Run via `./harness/scene eval-motion <scene> <actor_id> [--capture] [--kind auto|human|machine] [--tag T] [--compare baseline.json]`.
- **3D Derivative Suite (30 fps `kinematics.json` for humans; direct `ACT2` binary bounds/anchors for machines):**
  - Catches backward foot snaps (`v_fwd < -0.18 m/s`), unlock slingshots (`|a| > 24 m/s²`, `p95 > 13`), single-frame teleports (`v > 3.1 m/s`, `step > 130 mm`), ankle pitch snaps (`|dp/dt| > 220 deg/s`), stance slip (`p95 > 1.8 mm/f`), vertical foot cliffs (`|ay| > 14 m/s²`), shoulder/COM curb jerk (`|ay_shld| > 2.8 m/s²`), and curb straddles.
  - For machines (`--kind machine`): evaluates chassis `a_p95 <= 8 m/s²`, `v_max`, vertical support smoothness `|ay|_p95 <= 6 m/s²`, and jerk smoothness directly from `actor_<id>.bin`.
- **15-fps Live WebGPU 2D Optical Flow (`--capture`):**
  - Auto-projects the actor's `ACT2` 3D bounds through `bundle.json["air"]` (`fx, fy`) for a scene-agnostic ROI, fires the actor via `window.sceneEvents.fire(id, { at })` (exact live playback path), and computes **forward-backward consistent** block-matching flow on upper vs lower bands (`dt = 1/15 s` to avoid leg-crossing aliasing and exclude trailing footprints/shadows).
- **Smoke & Multi-State Audit (`harness/lib/audit_actor.mjs`):**
  - Run `./harness/scene smoke` after every shader/bundle edit to verify `renderer: webgpu` and `0` console/page errors across all built scenes in ~6 seconds.

## Rigged-Character Retarget Audit & Live Event Realism Gates (2026-11-29)
Built directly from Scene 02a post-mortem findings (blocking superhero shoulder bloat, `DATA_TRANSFER` armpit batwings, `-90°` Y-up/Z-up root flips, fake vault floodlights, and accidental `noise=0` captures):
- **Canonical Production Capture (`./harness/scene capture-event`, `harness/lib/capture_event.mjs`):**
  - Replaces all ad-hoc `scratch/capture_*.mjs` scripts. Always uses production stream defaults (`noise=1`), awaits deterministic JIT SSE actor mounts (`await window.sceneEvents.fire(id, { at })`), fails hard on any WebGPU `uncapturederror` or blank frame, and outputs both MP4 and timestamped contact strips.
- **Universal Retarget Audit (`./harness/scene retarget-audit`, `harness/judges/retarget_audit.py`):**
  - Runs in Blender 5.2 on any rigged animated `.glb`/`.fbx`/`.blend` and enforces **11 hard quantitative invariants**: upright orientation (`>= 85%` frames, catching `-90°` Y-up/Z-up root flips), T-pose-safe anthropometric shoulder/height (`0.19..0.30`) & shoulder/hip (`<= 1.65`) ratios, armpit batwing tear (`p99 <= 2.20x`, normalized stretched edge `<= 65 mm`), macro edge stretch, inter-leg crotch webbing, rigid leg bone lengths (`<= 2 mm`), height-normalized stance sole slip (`p95 <= 8 mm/f`), limb velocity-burst/snap detector (`foot_sep_rate <= 2.2 m/s`), **3rd-derivative pelvis jerk & velocity sign-reversal shake gate (`pelvis_jerk_p95 <= 35 m/s³`, `vel_flips <= 3` — catches 2–5 Hz transition shaking!)**, and dielectric material hygiene.
  - **Mandatory 8-Panel Cycles Proof Sheet:** Rest Front/3/4/Side/Back + Peak Hand Reach / Wide Stance / Low Crouch / Worst Armpit Stretch. Never ship a retarget without visually inspecting this sheet!
- **Live Director SSE Verification Mandate (2026-11-29):**
  - Static URL scrubs (`?car=0.45`, `?walker=0.5`) against a static HTTP server can **hide real server-director bugs** (such as `server/director.mjs` omitting `car`/`k_flake` from JIT SSE payloads, which silently broke `s.head` in live mode while `?car=0.45` looked perfect!). Always verify every dynamic light/actor event by firing it live through `http://127.0.0.1:8731` (SSE JIT path) before calling a fix shipped!
- **Pre-Bake PBR & Live Event Realism Gate (`./harness/scene event-realism`, `harness/judges/event_realism.py`):**
  - Audits `bundle/actor_<id>_{albedo,orm}` for dielectric metallic bias (`<= 0.12`), matte cloth roughness (`>= 0.62`), and night-textile reflectance, PLUS verifies production CMOS sensor grain parity (`lap_std >= 0.65`) on live captured WebGPU frames.
- **Universal Blender Finishing Stack (`./harness/scene finish-retarget`, `harness/lib/retarget_pipeline.py`):**
  - Normalizes arbitrary units (cm/m) to exact metric `--height-m`, ignores glTF bone-display icospheres, auto-fixes `±90°` Y/Z root pitch flips, clears malformed custom split normals, enables Dual-Quaternion `use_deform_preserve_volume = True` on non-MHR rigs, cleans generative dielectric PBR metallic/roughness bias, and optionally anchors rigid lower `15 mm` boot soles.

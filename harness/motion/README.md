# Human performances for ACT2 scenes

A recipe combines a registered character, a street route, one or more source performances and garment groups. A bake produces a textured ACT2 event, snow-print placements, per-frame kinematics and a cloth audit. A separate review pass records the event through the production WebGPU renderer. The [dusk corner recipe](../../scenes/01c-dusk-corner/motion/walks.json) and its [comparison report](../../docs/auntie_motion_comparison.md) are a working example.

## Reproduce dusk corner

Run the bake on the Linux CUDA worker from the repository root. The recipe includes compact versions of the three native animation exports and the animated Blender rig in `scenes/01c-dusk-corner/motion/inputs/`. The compact GLBs contain the original joint channels, bind transforms and sample times. The Blender file carries geometry, weights and the optical action. The viewer uses the existing scene texture atlas. Generating the four performances from these inputs requires no API account.

```sh
scene=scenes/01c-dusk-corner
recipe=$scene/motion/walks.json
build=scratch/walk-build
./harness/scene motion-workflow 01c triage --recipe "$recipe"
.venv/bin/python harness/motion/workflow.py "$scene" bake \
  --recipe "$recipe" --out "$build" --blender blender/run --studio
./harness/scene motion-workflow 01c install --recipe "$recipe" --out "$build"
```

## Maintain diversity & ask for human preferences

Never converge a scene to a single motion generator or auto-promote candidates purely from smoothness scores:

1. **Stage-0 Diversity Triage (`triage`):** Checks that every recipe includes multiple distinct paradigms (e.g., `optical`, `layered`, `native`) and distinct performances, and flags high route-stretch ratios (`> 1.4x`) on full-body monocular captures.
2. **Two-Axis Blind Gallery (`motion-review`):** Renders an interactive gallery at `http://127.0.0.1:8731/scenes/<scene>/motion/review/index.html` where the human votes blind on **1. More natural** and **2. Better scene fit** separately (with one-click Undo and automatic persistence to `human_votes.json`).
3. **Human Preference Promotion Gate (`promote`):** Refuses to prune/promote without recorded human votes (`--min-votes 3`, printing the gallery URL to open instead), and protects standing baselines untouched:

```sh
./harness/scene motion-workflow 01c promote --recipe "$recipe" --dry-run
```

For scenes with arbitrary uneven terrain (e.g., forest paths, stone steps), `terrain.py` accepts a 2D XZ `heightfield` grid in addition to sloped-plane curbs, and `wool.py` / `warp_wool_coat.py` accept named garment material presets (`melton_wool`, `rain_shell`, `trench_coat`, `light_fabric`) via `garment.material`.

Add `--actor aunt_seedance_hybrid` to either command for a single performance. The worker needs the guide ACT2 and kinematics from this checkout. A scratch scene used for a bake also needs the guide albedo in its bundle for `--studio`. A staged bake can be copied to the director machine for installation. Bake intermediates can consume several GB per performance. Installation copies the binary and diagnostics into the scene and adds a manually fired event. It validates the ACT2 header, payload size, clock and referenced textures before publication and protects existing baseline event IDs.

The bake uses Blender 5.2.4, NumPy, SciPy and the existing NVIDIA Warp 1.19 wool solver. Side/front studio movies additionally use ModernGL with EGL, Pillow and FFmpeg. The local capture pass uses the normal scene director, Chromium/WebGPU and Node from the harness. For the Python review environment install NumPy, SciPy, Pillow, OpenCV and MediaPipe. Use a Pillow release supporting `ImageFont.load_default(size=...)`. The two source movies and the Pose Landmarker Full task file enable pixel comparisons. [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)

```sh
# Run on the director machine with the review Python environment active.
./harness/scene motion-review 01c --recipe "$recipe" \
  --work scratch/walk-captures --out "$scene/motion/review" \
  --assets scratch/aunt_candidates --model scratch/motion_lab/pose.task \
  --bakes "$build" --capture
```

An asset directory can override the bundled rig or GLBs by filename. Put the optional Bandai BVH named in the recipe in this directory to compare the optical guide against the original take. Omitting `--model` yields scene movies and 3D scores. Omitting `--capture` reuses the production capture and its camera metadata from `--work`. Use a new work directory after changing a movie or landmark model. The review exports an HTML gallery with synchronized playback, anonymous pairs in randomized order, session votes, scorecards and trails. An optional `selection.json` in the review directory records a reviewer's candidate IDs and observations. Votes stay in the open page. The actual camera shows the full street. The close-ups track and upscale its original pixels.

## Author a recipe

- **Rig and guide.** Supply a Blender Z-up skinned mesh, a posed action for the optical modes, the guide event's matching UV-split ACT2 and its scene-space kinematics. The bake checks triangle ordering and UV parity against the guide to reuse packed material attributes. The current adapter supports an MPFB-style articulated biped with a pelvis, spine, shoulders, elbows, wrists, thighs, shins, feet and toes. Map other bone names with the recipe's `bones` dictionary. A differently oriented or proportioned source skeleton first needs registration and native retargeting. The native importer verifies joint hierarchy, bind orientation and segment offsets.
- **Route.** Place ordered `[x,z]` control points in the scene's Y-up world. Supply raised pavement boundaries as signed XZ half-planes, including their heights and transition widths. The sloped road comes from `proxy/model/model.json`. This adapter handles a plane and finite-width curb transitions. Stairs, arbitrary triangle terrain and moving platforms need a different height/contact provider.
- **Garment.** Name the coat, trousers, boots, gloves and sleeve-bone groups. Set the lower-skirt and pinned-waist heights in local rig metres. A different body or garment needs its own groups, sole sample region and leg capsule dimensions. The example uses a unified mesh. The exported lower wool panel is checked against trousers, boots and gloves on every packed frame. Listing the full wardrobe in `wardrobe_groups` additionally checks skin triangles outside those groups. Those tests have a narrower scope than a whole-body collision or self-collision certificate.
- **Optical.** Reuse a proven scene-fitted optical action and its measured stamps. The lower body and timing come from the guide. The outer garment receives XPBD simulation and small shoulder adjustments can give the gloves clearance.
- **Layered.** Drive the spine's subtree, including head, arms and fingers, from a native take. Map successive left-foot contacts onto guide strides. A short quaternion blend handles wrapping. This preserves the optical weight transfer while allowing a different upper-body performance.
- **Native.** Apply a custom-rig Cartographer export at its captured clock. Fit progress to the route and correct planted footholds, root height and boot clearance against the street. The solver penalizes changes in the contact correction. The original per-frame leg pole informs the two-bone solve. Full-body recording and generated text motion can both use this mode. For walking-only sources that drift in global space, `contacts: "body-relative-walk"` also uses the rearward part of each foot's pelvis-relative trajectory.
- **New Cartwheel takes.** Register the target rig, use its character ID and add the existing motion job ID to `takes`. Export `CARTWHEEL_API_KEY` in the shell and run `./harness/scene motion-workflow 01c fetch --recipe "$recipe" --assets scratch/raw-native`. This retrieves existing exports. `python harness/motion/inputs.py raw.glb archive.glb` retains just the animation and skeleton for a portable recipe.

## Read the evidence

The derivative card compares knee position, velocity, acceleration and jerk on common physical units. Its horizontal axis spans each recording's duration. The phase portraits expose motion that follows different paths through joint angle and angular velocity. The JSON includes phase distance, relative harmonic power, stride variability, left/right excursion asymmetry, source-aligned angle errors and deliberate smoothing/jitter controls. Peak-based stride estimates require several observable cycles. Raw excursion or high variability alone cannot establish natural movement.

The reference movie follows the bake's source clock, including phase reuse. Visibility-filtered 2D knees, segmentation widths and torso-relative dense optical flow are measured directly from both movies. Compare coverage before comparing scores. Camera direction, occlusion and the production camera's low pixel count affect all three. Route maps flag signed root and swing reversals. The protrusion dashboard shows the older judge's whole-mesh knee-band test beside joint derivatives. The packed garment audit tests exact triangle intersections in the named layers. These answer different questions.

For a local order-counterbalanced model comparison, provide two-view studio and street movies for each actor, a local multimodal Transformers model and its processor. The first actor is the comparison anchor. Inspect both presentation orders.

```sh
python harness/motion/blind.py /path/to/Qwen3.5-9B "$scene/motion/review" \
  scratch/blind.json aunt_walker_cartwheel aunt_seedance_hybrid aunt_optical_wool
python -m unittest discover -s harness/motion -p 'test_*.py'
```

A local model needs PyTorch, Transformers and Accelerate. The tested 9B model fits a 24 GB RTX 4090 in BF16. In this scene it consistently chose whichever performance came first. Accordingly the gallery's human vote and editorial selection are independent of its output.

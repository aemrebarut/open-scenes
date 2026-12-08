# Wiki

Engineering notes and architecture contracts, one page per subject.

- [live_world_v2.md](live_world_v2.md): **Scene 03 → Scene 04+ playbook**: unified 3D scene-prior physics contract, perspective-locked interiors, 7-probe proprioceptive A* guided actors, 60 fps binary `.hmesh`/VGM streaming, two-tier User/Admin Controls UI, and `./harness/scene verify-live`.
- [build_dag.md](build_dag.md): declarative `scene.json` manifest & idempotent `./harness/scene build` DAG (fingerprint caching, cache hygiene, `bundle.json` validator).
- [events.md](events.md): unified Event Contract (`channel`, `light_atlas`, `actor`, `state_patch`), `web/events.js` director, overlapping events & clue hooks (`window.sceneEvents`).
- [humans.md](humans.md): biological motion & snow-gait biomechanics, 2018–2026 procedural/learned locomotion survey, and real-time 3D WebGPU actor + Blender cloth/IK pipeline.
- [foliage.md](foliage.md): North Britain / rainy-landscape triple-hybrid foliage architecture (Triangle Meshes + Decomposed-PBR Relightable 3DGS + Fast-SDF-AO) & Dual Light-Space PCSS + 3DGS Opacity shadow maps for intense close-range lighting.
- [machines.md](machines.md): reference-first `anymachine` track for articulated mechanisms & flying craft (closed/open exploration → orthographic/mechanism plates → `PARTS.md` → headless Blender 5.2 `0..1` rig + swept collision gate → monotonic C² trajectories, above-roof fog veil, analytical micro-LED optics & `ACT2` WebGPU integration).
- [materials.md](materials.md): **Quixel Megascans (Fab) + Marso Studio PBR (`MARSO_API_KEY`) + Tripo 3D (`TRIPO_API_KEY`)** pipeline for realistic 3D props/vehicles (true dielectric vs conductor physics, 8-layer zero-bleed `texture_2d_array`, OpenGL normal-Y alignment, 3D baked `v_wear`, and plate-crop Image-to-PBR decomposition) for Blender 5.2 & WebGPU.
- [audio.md](audio.md): physical IP-camera mic + RTSP codec audio engine (`web/audio.js`), native-speed real recordings (no `atempo` WSOLA), non-caricature mechanical foley, acoustic onset & cross-talk rules.
- [stream_ui.md](stream_ui.md): two-layer intercepted-stream UI (1-bit firmware bitmap OSD + docked `28 px` matte-black intercept bar), `bundle.stream` per-scene config, ES module cache-busting rule.
- [plate.md](plate.md): making the photograph a scene starts from, generation loss, twin repair, bar irregularity, detail-multiplies-light.
- [proxy.md](proxy.md): Blender proxy, ratio relighting, `split_lights` + `extend_lights` physical `r/(1+r)` tail & host-building exclusion, despiking, organic Ackermann headlight sweeps, **stage-order gotchas**.
- [gbuffer.md](gbuffer.md): unified 4K G-buffer (RNM + Toksvig AA, background normal collar, Option A vs 4K regional Option B), Fujii Oren-Nayar + GGX shader rules, exact `dt` vs `et` edge-filter units.
- [air.md](air.md): snow and fog in the street's measured space: wind simulation, clumped tumbling flakes, lens model, 3D fog, what is measured and how.
- [cables.md](cables.md): lifting thin objects out of the plate and putting them back as 3D moving cover strips (find, trace, fit, measure, paint out, modal dynamics, distance-aware fog).
- [camera.md](camera.md): sensor noise in linear light, ISP bilateral chroma NR + scalar-Y sRGB grain, native 4K 60 fps compute frustum compaction (`CULL`/`drawIndirect`).
- [judges.md](judges.md): automated judges (`camera`, `temporal`, `blind`, `motion`, `relight`, `reach`, `textures`, `twins`), control calibration, 2.5x contrast & 3x diff stress-test rules.
- [loops](../loops/README.md): how a research loop is set up and run.
- [sources.md](sources.md): external reference literature & open-source repositories (`pbr-book` 4ed, `procgen-hy4`, `hypbr`, `anymachine`, `vork`, open mocap datasets).

## Quick retrieval guide ("Before you touch X, read Y")
| Task | Read first | Key files / data |
|---|---|---|
| Any rebuild / bundle assembly | `build_dag.md`, `proxy.md` | `scenes/*/scene.json`, `harness/lib/dag.py`, `./harness/scene build` |
| Plate generation or repair | `plate.md`, `judges.md` | `stages/plate_detail.py`, `stages/plate_repair.py`, `judges/twins.py` |
| Static lamp split / lamp-off / tail | `proxy.md`, `plate.md` | `stages/split_lights.py`, `stages/extend_lights.py`, `judges/reach.py` |
| Dynamic lights / headlights / events | `proxy.md`, `gbuffer.md` | `stages/event_headlights.py`, `stages/event_layers.py`, `web/render_webgpu.js` (`evLight`) |
| 4K material buffers / hero objects / sky matting / NB3 perception | `gbuffer.md`, `materials.md`, `sources.md` | `stages/objects.py`, `stages/gbuffer.py`, `lib/nano_banana_3.py`, `tools/sky_matte.py`, `./harness/scene nb3` |
| Realistic 3D props / vehicles / PBR materials | `materials.md`, `machines.md`, `foliage.md` | `TRIPO_API_KEY` + `MARSO_API_KEY` (`api.marso.app/api/public/v1`), Blender 5.2 |
| Fog / snow / wind / 4K FPS | `air.md`, `camera.md` | `stages/air.py`, `stages/wind.py`, `web/render_webgpu.js` (`FLY`/`CULL`/`SNOW`) |
| Moving wires / thin objects | `cables.md` | `stages/cables.py`, `web/cables.js` |
| Human actors / mocap / retarget / scale / zero-shake | `humans.md`, `judges.md`, `events.md` | `judges/retarget_audit.py`, `lib/retarget_pipeline.py`, `lib/human_physics.py`, `judges/movement_eval.py` |
| Rainy foliage / 3DGS / real 3D plant shadow maps | `foliage.md`, `gbuffer.md` | `probes/foliage_hybrid/`, `web/render_webgpu.js` (`tPalmRtSh`/`tPalmHeadSh`), `web/rt_light.js` |
| Articulated machines (`anymachine`) | `machines.md`, `judges.md`, `events.md` | `tools/anymachine/PIPELINE.md`, `lib/plate_probe.py`, `judges/movement_eval.py` |
| 3D calibration / WebGPU smoke audit | `judges.md`, `proxy.md` | `lib/plate_probe.py`, `lib/audit_actor.mjs`, `./harness/scene smoke` |
| Sound design & RTSP audio | `audio.md`, `events.md` | `web/audio.js`, `scenes/*/bundle/sfx_*.mp3` |
| Stream UI / OSD / User vs Admin panel | `stream_ui.md`, `live_world_v2.md` | `web/index.html`, `web/stream.js`, `web/debug.js`, `web/channels.js` |
| Fast local WebGPU verification | `live_world_v2.md`, `judges.md` | `harness/lib/verify_live.mjs`, `./harness/scene verify-live` |
| Sensor grain / colour noise | `camera.md`, `judges.md` | `web/render_webgpu.js` (`CAMERA`), `judges/camera.py`, `refs/real_night/` |
| VGM3/VMZ8 meshlet streaming & 4× MSAA | `live_world_v2.md`, `foliage.md` | `web/vgm_cluster_engine.js`, `web/vgm_meshlet_decoder.js`, `tools/cook_vgm_pilot.py` |
| Declarative soundscape & 3D IP-camera audio bus | `audio.md`, `live_world_v2.md` | `harness/stages/soundscape.py`, `web/audio_bus.js`, `web/scene03_audio.js`, `./harness/scene soundscape` |
| 6-DOF Guided Flight, A\* & 5-stage hangar docking | `live_world_v2.md`, `machines.md` | `web/scene03_drone_sim.js`, `web/scene01c_interceptor_sim.js` |
| Micro-Jeep 120 Hz VPP, Bekker-Wong mud & driver | `live_world_v2.md`, `machines.md` | `web/scene03_jeep_sim.js`, `web/scene03_driver_sim.js` |
| Reactive bidirectional Aunt & world state | `events.md`, `humans.md` | `server/director.mjs`, `web/events.js`, `web/stream.js`, `web/render_webgpu.js` |
| 5-GPU Botany Lab, DINOv2/VLM judge & hillclimber | `foliage.md`, `judges.md` | `harness/stages/botany_experiment_runner.py`, `harness/judges/botany{,_v2}.py`, `harness/hillclimb_botany.py` |
| 60 Hz 3D Navier-Stokes smoke & froxel mist | `air.md`, `live_world_v2.md` | `web/smoke_ns_webgpu.js`, `web/scene03_live.html` |
| 60 fps WebGPU frame-time optimization & channel switching | `camera.md`, `live_world_v2.md` | `web/channels.js`, `web/render_webgpu.js`, `web/scene03_live.html` |

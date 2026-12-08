# Live World v2 Playbook (Scene 03 Learnings → Scene 04+)

Everything that made **Scene 03 (`03-forest-house`)** hit **60 fps WebGPU** with full 3D weather, real-time Cosserat botany, perspective-locked interiors, autonomous + point-and-click guided 6-DOF drone flight, and deformable-mud vehicle dynamics — distilled into reusable rules so Scene 04+ starts fast and skips every pitfall we already solved.

---

## 1. Single Source of Truth: Unified 3D Scene Priors
In Scene 03, five separate subsystems needed the exact same physical world geometry:
1. **Cosserat foliage wall collision & aerodynamic stagnation deflection** (`clamp_outside_cottage` + `deflect_wall_gust` in WGSL)
2. **Interior raindrop culling** (`rd_cot_sdf(p) < 0.08`)
3. **120 Hz 6-DOF drone flight, 7-probe airframe proprioception & `< 5 ms` 3D lattice A\* path planning**
4. **120 Hz VPP vehicle suspension & Bekker-Wong deformable terrain ruts**
5. **Volumetric fog building/canopy blocking**

**Rule for Scene 04+:** Generate a single `scene_priors.json` (DEM heightfield bounds, analytic building/obstacle SDF boxes/roofs, pole/trunk capsules, catenary cable spans, near + far forest capsules, and playable geofence box) in Stage 1, and consume it identically across Blender builders, JS physics sims, and WGSL shaders. Never hand-retype building coordinates in multiple files.

---

## 2. Perspective-Locked Dual-Axis Architectural Interiors
**What burned time in Scene 03:** Building interior walls/props in approximate world axes or applying `Rotation @ Translation` in the wrong order caused visible perspective line mismatches through windows (`W4`), stretched wall UVs, and floating bulbs visible from outside.

**Rules for Scene 04+:**
1. **Derive orthogonal room axes `(eA, eB, eZ)` directly from calibrated plate corners**, and assemble every room transform as `M_room @ Translation @ Rotation` (never `Rotation @ Translation`).
2. **Face-tangent orthogonal metric UVs on all architectural walls** so limewash/plaster/stone tile atlases never shear across wall thickness or window jambs.
3. **Never ship uniform flat-color interior walls**: layer subtle world-space rising damp, plaster peel/exposed masonry, skirting boards, wall-hung tools/frames, and floor-anchored Marso photogrammetry props (`47` props in Scene 03 at `< 0.2 ms` GPU cost).
4. **Lighting realism checklist**:
   - Use **Lagarde roughness-attenuated grazing Fresnel** on rough plaster/timber/stone (prevents plastic rim sheen at glancing angles).
   - Keep practical bare bulbs positioned behind solid jambs/shades when viewed from the hero camera unless intentionally visible.
   - Give every room-light event a **smooth thermal tungsten filament cooldown** (~`0.32 s` off / `0.18 s` on) instead of a harsh 1-frame snap.
   - Remove static painted shadows/lap-seams from clean plates wherever live 3D lighting & foliage cast real shadows.

---

## 3. Fast Interactive Guided Actors (Point-and-Click + Proprioception + A\*)
Scene 03 proved that a **real-time interactive actor event** (`drone_guided`) feels dramatically more alive when grounded in real physics rather than canned spline tweens:
- **7-probe orientation-aware proprioception**: test nose/orb, tail, port/starboard rotor rims, mast, and skid rotated by live `R(yaw, pitch, roll)` inside the 120 Hz rigid-body loop (soft tangential repulsion + hard barrier).
- **Strict Geofence + Far-Horizon Raycasting**: ray-march clicks out to `165 m` against BOTH near colliders AND far-ridge forest/horizon caps so clicks on distant hills, far woods, near-camera zones, or sky ceiling reject cleanly (`OUT OF BOUNDS`) instead of projecting onto an arbitrary sky plane.
- **Zero-GC Typed-Array 3D Lattice A\* (`< 5 ms`)**: a ~`3,500`-node 26-connected lattice (`Float32Array`/`Int32Array` binary min-heap, lazy clearance cache, soft obstacle-proximity cost) + greedy 3D string-pulling + momentum-continuous Catmull-Rom baking with curvature banking (`a_lat ≤ 1.65 m/s²`) and kinematic arrival flare (`v → 0`).
- **Unobstructed Trajectory HUD**: use an SVG radial `<mask>` centered on the actor's projected screen center (`0%` opacity within `28 px`, smooth ramp `28..86 px`) so planned trajectory lines never visually obstruct the actor itself.

---

## 4. Performance & Binary Asset Budget (60 fps WebGPU Target)
- **Quantized binary `.hmesh` + VGM meshlet cluster LOD streaming (`web/vgm_cluster_engine.js`)** instead of raw JSON/glTF parsing for heavy scene geometry.
- **Packed `alb` / `nrm` / `orm` material atlases** so entire architectural + prop ensembles draw in minimal bind-group switches.
- **Staggered / ring-buffered physics** (120–240 Hz substeps for rigid bodies & Cosserat flora, 160×90×64 temporal froxel fog, 2-cascade PCF shadows).
- **Live progress loading bars** (`1px` solid crimson `0% → 100%` driven by real arc/timer progress — never fake pulsing CSS animations).

---

## 5. Two-Tier Shareable Controls & Locked Camera Standard
Every scene ships share-ready with two panel modes (persisted across channel switches in `web/channels.js`):
- **Public / User View (default URL)**: button reads `CONTROLS`; shows **Events**, **Weather / Atmosphere**, **Lighting**, and **Creative Camera** controls. Free camera drag-orbit & wheel-zoom are **locked** so viewers never accidentally break the calibrated plate composition, and left-clicking interacts cleanly with guided events.
- **Admin View (`?admin=1` or `Shift+A`)**: button reads `ADMIN`; unlocks all `[data-admin]` sections — **Views & camera presets**, **Free orbit camera toggle**, **Layer toggles**, **G-buffer / Depth / Topo inspection**, and **Vehicle/Actor staging telemetry**.

---

## 6. Unified Declarative Soundscapes & Live 3D Physical Acoustics
Every scene declares its stems in `scenes/<scene>/soundscape.json` and builds them with:
```bash
./harness/scene soundscape <scene> [--only <id>] [--force]
```
- **Rule**: Keep stems **dry & neutral-distance** (CC0/PD field recordings for rain/wind/natural beds; `fal_elevenlabs_sfx` with `loop: true` for bespoke hardware). Never use `atempo` time-stretching; use `acrossfade` loop closure and an automated RMS silence gate.
- **Runtime**: Route every emitter through `web/audio_bus.js` (`createIpCameraBus` + `create3DVoice`) so distance rolloff, ISO 9613-1 air absorption, 3D building SDF occlusion, radial Doppler, and the outdoor IP-camera electret mic + RTSP chain are 100% consistent across all scenes.

---

## 7. Fast Zero-Dep Local WebGPU Verification (`verify-live`)
Instead of writing ad-hoc inline CDP scripts per fix, use the built-in Node 24 Metal WebGPU verifier:
```bash
./harness/scene verify-live web/scene03_live.html?controls=1 \
  --fire drone_guided@3200 \
  --click 0.66,0.66@2400 \
  --snap /tmp/check.png
```
It starts an ephemeral static server, runs headless Chrome with Metal WebGPU, asserts **zero** JS/console/WebGPU errors, executes events/clicks/evals, captures PNGs, and cleans up its temporary Chrome profile automatically.

# Articulated Machines (`anymachine` Track)

Before building any articulated mechanical prop or hidden wall apparatus for a scene, follow the reference-first `anymachine` workflow (`tools/anymachine/PIPELINE.md`) integrated into Open Scenes' `ACT2` / WebGPU pipeline.

## Core Contract

1. **Never model complex mechanisms from one concept picture or an image-to-3D mesh.**
   - Image-to-3D meshes have no real coaxial hinges, rails, linkages, or interior clearance cavities.
   - Follow the 10-step `anymachine` discipline:
     1. **Concept exploration on Curator** (Midjourney `--v 8.2 --profile j2zwaqy --sref <plate>` for diverse mechanical silhouettes using Ege's personalization profile + Nano Banana Pro `image_refs` for coherent Closed ↔ Open pairs & in-situ wall studies). Stop for user pick before generating sheets.
     2. **Orthographic turnaround** (front, side, rear, top, 3/4 on neutral grey — both **closed (`0.0`)** and **open (`1.0`)** states) seeded from the user's pick.
     3. **Close-up mechanism plates** — one plate per working joint (hinge pin/knuckle, latch, scissor/pantograph linkage, sliding guide rail, telescoping tube, iris/shutter vanes, optic/antenna head).
     4. **`PARTS.md` breakdown** written before any Blender code: exact world dimensions (metres), wall-mount datum & axes, load path, every rigid mesh part, its single driving bone, joint axis, travel range, and collision clearance.
     5. **Single headless Blender Python build script** (`harness/stages/machine_<id>_build.py`): constructs every rigid part cleanly (plus bake-only bolt/rivet/weld/rust detail under ~8 mm), procedural wear/rust/flaking-paint Cycles materials, UVs, 2K PBR texture bake (`albedo`, `normal`, `orm`) on GPU worker, armature with normalized **`0..1` control drivers**, and deterministic staged open/hold/scan/close action.
     5b. **Optional Kinematic-Safe Geometric Imperfection Pass (`harness/lib/geo_imperfections.py`, `--imperfections`)**: runs *before* rigging and `check-strict`. Adaptively subdivides ruler-straight CAD sheet-metal edges, applies seeded low-frequency mounting/thermal bow, thin-gauge hem waviness, localized volume-preserving impact dings, subtle hand-bent conduit asymmetry, and slight installation mount skew — while smoothly masking displacement to `0.000 mm` inside protected kinematic zones (coaxial hinges, gasket lips, sliding tracks, CNC machined interior bays) so zero clashes or binding are introduced.
     6. **Side-by-side reference comparison renders** (`render_compare`) from the exact turnaround & close-up angles, followed by a planned second pass to close any gap where geometry came out plainer than the sheets.
     7. **Strict swept collision gate (`check-strict`)**: sample every integer frame across the full `0..1` actuation range and assert **0 unexpected mesh intersections** and clean tolerances (e.g. `>= 0.3 mm` clearance on hinges, rails, and nested shells).
     8. **Plate-preserving compositor integration (`ACT2` + `web/render_webgpu.js` + `web/events.js`)**:
        - Bake the rigged mechanism into an `ACT2` vertex stream (or rigid-bone animation) anchored to the exact 3D wall plane from `proxy/model/model.json` + `bundle/gbuffer.png`.
        - Render through the **exact same `ACTOR` PBR pass + 6-direction street-canyon GI + spectral atmospheric RTE + `CAMERA` ISP skin** so its rusted steel, cast wall shadow, warm lantern highlights, and fog match the surrounding stucco at 1:1 4K.
        - Expose it as a first-class event in `bundle.json["events"]` (`kind: "actor"`, rare deterministic UTC schedule + manual debug hotkey + scrub slider `0..1` + subtle electromechanical audio cue).

## File Layout (per scene)

- `scenes/<scene>/machines/<id>/PARTS.md` — dimensions, mounting datum, parts/bones table, `0..1` control map
- `scenes/<scene>/machines/<id>/refs/` — approved concept, closed/open turnarounds, mechanism close-ups
- `scenes/<scene>/machines/<id>/<id>.blend` — rebuilt deterministically by script (gitignored)
- `harness/stages/machine_<id>_build.py` — Blender 5.2 procedural build, rig, Cycles 2K PBR bake & `ACT2` export
- `harness/judges/machine.py` — swept `0..1` collision/clearance check, topology/stretch check, rest-state plate match & 4K live visual verification

## Flying Craft, Trajectories, Fog Veil & Micro-LEDs (2026-11-25)
Hard-won lessons from building and shipping `wall_hangar` (`7`) + `louver_interceptor` (`8`) in `01c-dusk-corner`:

1. **Keep paired mechanisms as separate events:** Mount the stationary/door enclosure (`wall_hangar`) and the deploying craft (`louver_interceptor`) as separate `actor` entries in `scene.json` with synchronized `schedule` blocks and independent hotkeys/scrubbers. Never merge them into one monolithic `.bin` — separating them gives independent audio, independent motion-blur/fog flags (`machine: true`, `flying: true`), and independent debugging.
2. **Monotonic C² trajectories (no step-target spring pullbacks):**
   - Never drive a launching drone or sliding carriage with a step change in hover target fed into a spring/PD smoother — it creates an unnatural backward dip/pullback and tail-first slide mid-glide.
   - Use **C² quartic Hermite glides** (`T_GLIDE`) for smooth monotonic egress, and apply wind gusts as **attitude-only roll/pitch perturbations** rather than backward position shoves.
   - Always assert `min_vy >= 0` (or monotonic progression along the egress axis) and `0` tail-first frames directly on the baked `actor_*.bin` before pulling to localhost.
3. **Above-roof open-sky fog & snow-curtain extinction (`web/render_webgpu.js`):**
   - Street-canyon atmospheric extinction (`sigCanyon ≈ 0.0076 /m`, calibrated to sheltered dark doorways) makes a dark flying craft look overly crisp/cut-out once it clears the roof ridge into open falling snow.
   - Smoothly transition `sigRgb` to open-air measured `fog_sigma` (`sigOpen ≈ 0.0245 /m`, scaled by live `u.snow` and `u.fog`) when `uv.y < 0.42 && za > 13.5 m` so ascending craft dissolve naturally into winter twilight haze.
4. **Micro-LED optics (zero speckle, zero light leaks):**
   - **Volumetric fog halo:** Compute via **closed-form analytical `atan` line-of-sight integral** — never a 10-step ray march (which creates visible speckle grain around bright pinpoints).
   - **Snow-particle illumination (`SNOW` shader):** Use isotropic 3D inverse-square falloff within `< 0.95 m` + upper-hemisphere self-occlusion (`p.y > led.y`) so the hull blocks downward bleed. Never add a `5.5×` camera-ray forward-scatter cone (creates a fake laser/cone pointing at the lens).
   - **Sealed enclosure gating:** Gate both nearby stucco bounce (`WGSL`) and snowflake lighting (`SNOW`) by `bayClear` clearance from the wall bay, and require `dot(N, L) > 0` on bay interior bounce so zero light leaks through closed opaque steel housing walls while docked.
5. **Direct lamp & headlight integration:** Flying and wall-mounted `ACT2` actors automatically receive live direct PBR key/specular + warm ambient bounce from the scene's wall lantern, far lamps, and sweeping car headlights via `shadePbr()` in `ACTOR`.

## Ground Vehicles & Guided Carriers (2026-12-06 — Scene 02A Carrier Lessons)
Hard-won lessons from shipping the 26-part A3 Open-Arch Guided Carrier (`tools/build_scene02a_carrier_blender.py`, `web/scene02a_carrier_sim.js`, `CARRIER_WGSL`):
1. **Strict Building-Facade & Spatial Enclosure Gating:** Never gate storefront/exterior light visibility with an `x`-dependent mask that can flip back ON behind the building (e.g., at a back-alley garage with `gx ≈ 0`). Gate facade lights monotonically along the alley depth axis (`gy`), scope lit-wall bounce IBL strictly to the real wall span (`backAlleyFade`), and attenuate exterior sconces & sky IBL smoothly as vehicles enter roofed bays (`inGarage`).
2. **Aligned WGSL `struct Scene` Layout:** Any standalone vehicle/splash WGSL shader sharing `sbuf` MUST match `struct Scene` byte-for-byte with the primary scene uniform buffer (`web/render_webgpu.js`); drifting field order silently maps wrong world coordinates into ambient/lamp terms.
3. **Oriented Multi-Point Collision & Graceful Narrow-Alley Reverse:** Never treat a `1.1 m × 0.76 m` vehicle as a point particle near walls or poles. Sample a 6-point oriented bumper envelope against building slabs, poles, and curbs with smooth tangent sliding and automatic brief reverse recovery when boxed into tight corners.
4. **3D Garage / Interior Floor Contact Shadows:** When a guided vehicle enters a 3D actor interior (such as `actor_alley_garage` rendered in the same `tActor` pass), plate-space shadows fall behind the 3D floor slab — forward the vehicle's front/rear axle footprints into `actS.footL`/`actS.footR` (when scripted couriers are suppressed) so `ACT_WGSL` casts a grounded contact shadow directly onto the 3D concrete floor.
5. **Studio Turntables (`tools/render_vehicle_turntables.py`):** Use Apple Silicon Metal GPU Cycles (`36–48` samples + OIDN + AgX + `#13110E` obsidian cyclorama + 85 mm DoF) to render 1080p30 subtly rotating vehicle showcase loops directly from the production `.hmesh`/`.blend` + Quixel/Marso PBR maps.

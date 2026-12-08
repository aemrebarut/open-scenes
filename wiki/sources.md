# Sources

## Reference pictures
`refs/real_night/`: real night and fog photographs from Wikimedia Commons, with `manifest.json` (source page, author, licence). Used by the blind panel and the camera-noise fit. Not shipped.

## procgen-hy4 (github.com/wrong-nebula/procgen-hy4), added by the person 2026-11-22

A procedural 3D "kit" modeller driven by a language model: the model writes a short Python builder, a C++ core
checks and renders the geometry, hard gates catch mistakes. MIT. Very new (6 commits); its own results are thin.
Read by a sub-agent from the README and docs, not run. Worth borrowing when we model the street:
- seeded irregularity everywhere (`ashlar_wall(vary=, seed=)`, jittered beds, random fastener rotation, Poisson scatter): the geometric answer to "twins";
- a table of datums first, parts joined at named ports: suits houses that must line up with our depth mesh;
- the "reach rule": real geometry only where the viewer gets close, surface detail elsewhere. Our camera never moves, so most things are far;
- helpers for window surrounds, panelled doors, hipped roofs; OBJ export goes into Blender;
- controls swept to their limits (a door open and shut) as safe, animatable states, for interactivity later;
- gates that fail fast (closed mesh, parts touching within 3 mm) as a pattern for agent-built props.
Nothing in it for snow, fog or particles, and no browser runtime.

## Physically Based Rendering, 4th edition (pbr-book.org/4ed/contents), added by the person 2026-11-23, "for fundamentals"

Pharr, Jakob, Humphreys. The whole book is free online, with the pbrt-v4 source it describes. The reference to check
our shortcuts against. Listed from memory of the book, not re-read for this entry; open the chapter before leaning on it.
Chapters that bear on what this project already does:
- 4 Radiometry, Spectra and Color: radiance against irradiance, the inverse-square law we use to measure lamp strength (stages/air.py).
- 5 Cameras and Film: thin-lens depth of field (our flakes' blur disc), realistic lenses, the sensor model and exposure, the film's response.
- 8 Sampling and Reconstruction: why a thin line or a small flake must be band-limited before it is drawn (cable ribbons, flake point spread).
- 9 Reflection Models and 10 Textures and Materials: microfacet surfaces, for when the street is modelled and relit (snow sparkle, wet road, iron).
- 11 Volume Scattering: extinction, albedo, the Henyey-Greenstein phase function (our fog and flakes use it), measured media.
- 12 Light Sources: point, area and measured (goniometric) lights: a lantern is not a point.
- 14 Light Transport II, Volume Rendering: transmittance, sampling scattering along a ray (our lamp-in-fog integral is the single-scattering case), multiple scattering, which thick fog needs and we do not have.
- 15 Wavefront Rendering on GPUs: how a path tracer is laid out for a GPU, if the proxy render ever moves into the browser.
Not in it: falling snow, wind, cable dynamics, accumulation.

## hypbr (github.com/wrong-nebula/hypbr), added by the person 2026-11-23

Reference repository for physically-based material & surface-shading fundamentals. Directly informed `harness/stages/gbuffer.py` and `web/render_webgpu.js`:
- **Reoriented Normal Mapping (RNM):** fusing macro geometry normals with high-frequency micro-relief without flattening macro curvature.
- **Kaplanyan / Toksvig Specular Anti-Aliasing:** converting sub-pixel normal variance into effective roughness (`bundle/gbuffer.png` alpha channel) to eliminate grazing highlight shimmer.
- **Fujii Oren-Nayar rough diffuse + dielectric GGX microfacet specular (`F0 = 0.04`):** coaxial headlight lighting rolls off physically to dark limbs at 90 deg with zero fake rim glow.

## anymachine (github.com/apekshik/anymachine), noted by the person 2026-11-23

Open-source pipeline for generating working, code-driven mechanical rigs and animations in Blender Python (exporting GLB/Blend/USDZ) from reference sheets:
- Every articulated mechanism (hinges, shutters, gates, walking linkages, vehicles) is parameterized on a normalized `0..1` control scale.
- Includes automated swept-control clearance & collision validation checks (zero triangle overlap across the full `0..1` range).
- Optional building block for future scenes that require real articulated moving machines, vehicles passing in frame, or interactive mechanical props (shutters, doors, lamps) integrated directly into the Blender proxy and director cues.

## vork (github.com/voyager-so/vork), added by the person 2026-11-23

Source-available headless 3D/VFX rendering engine built specifically for AI agents (Rust + Slang on Vulkan/Metal).
- Architectural inspiration for our own harness/engine evolution: entire API fits in ~2,500 tokens so coding agents hold the full render spec in context, write scenes/shaders/physics directly as code, render, visually inspect, and iterate.
- Reinforces our philosophy: WebGPU gives us complete programmable freedom — we can build bespoke GPU passes (skinned actors, cloth, footprints, volumetrics) instead of being boxed in by legacy engine abstractions.

## Open Game Engine & Animation References (2026-11-23)

Curated references for reverse-engineering proven game-feel, physics, and animation techniques:
- Directly relevant entries for realistic procedural human animation:
  - **Overgrowth** (`WolfireGames/overgrowth`, Apache-2.0, open-sourced 2022) — David Rosen's first-principles Newtonian procedural locomotion, stride wheels, COM tilt, and spring physics.
  - **Source SDK 2013 (Half-Life 2)** — classic skeletal blending, pose parameters, foot IK, look-at attachments.
  - **Tomb Raider (OpenLara / TRX)**, **GTA IV/V**, **RDR2**, **Shadow of the Colossus** — reference studies for heavy momentum, contact planting, and reactive physics.

## Open Human Animation & Procedural Gait References (2026-11-23)
- **Foundational papers (2018–2025):** Zhang et al. *MANN* (SIGGRAPH 2018, `10.1145/3197517.3201366`), Holden et al. *Learned Motion Matching* (SIGGRAPH 2020), Starke et al. *Local Motion Phases* (SIGGRAPH 2020) & *DeepPhase* (SIGGRAPH 2022), Luo et al. *PHC* / *PULSE*, Tessler et al. *MaskedMimic* (`NVlabs/ProtoMotions`, SIGGRAPH Asia 2024), Tevet et al. *CLoSD* (ICLR 2025), Tencent *HY-Motion-1.0* (DiT text-to-motion, 2025–2026).
- **Open mocap & motion-matching code:** `orangeduck/Motion-Matching` (Holden's C++ motion matching + inertialization), `orangeduck/100style-retarget` (100 stylistic human walks in BVH/FBX — cautious, tired, heavy, old, depressed, etc.), `BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset` (daily human walk/turn BVH), `makehumancommunity/mpfb2` (scriptable headless Blender clothed human generator, CC0/AGPL-free assets).

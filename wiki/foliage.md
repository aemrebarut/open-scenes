# Foliage & Rainy-Landscape Hybrid Architecture (`wiki/foliage.md`)

Empirically validated in [`probes/foliage_hybrid/`](../probes/foliage_hybrid/index.html) at **60+ fps (`1280×720` WebGPU, 0 GPU errors)** with `32,628` triangles + `62,724` relightable 3D Gaussian Splats + `96×64×96` 3D SDF volume + Dual `1024×1024` Light-Space PCSS Shadow Maps.

---

## 1. Core Architectural Finding: Triple-Hybrid Wins Every Single Representation Alone

No single 3D representation works well across all botanical varieties in a rainy North Britain / Scottish landscape:

- **Triangle Meshes + PBR alone** excel on crisp serrated fronds, foreground grass blades, bark, and wet stone, but fail on sub-pixel fuzzy heather blossoms, velvety Sphagnum moss, and dense Scots pine needles without millions of alpha-tested triangles (heavy overdraw & aliasing).
- **3D Gaussian Splatting (`3DGS`) alone** excels on sub-pixel fuzzy/organic flora (heather, moss, pine needles, mid-ground tussocks), especially in **Open Scenes** where the camera is locked-off so back-to-front depth sorting (`~1.0 ms` 16-bit counting sort for 63k splats) runs **once at load time** with zero per-frame sort cost — **but** 3DGS softens crisp thin silhouettes like serrated Lady Fern fronds under macro zoom or intense backlighting.
- **3D SDF Volumes (`+Fast-SDF-AO`) alone** are too blobby to render thin leaves directly, **but** are unbeatable for contact ambient occlusion (`Fast-SDF-AO`), wet-stone crevice darkening, multi-bounce moss/chlorophyll GI, and concave collision/rain-splash envelopes.

### Ranked Plant-Type → Best Representation Matrix (Scene 03+ Standard)

| Botanical Archetype | Winner Representation | Secondary / Lighting Layer | Why |
|---|---|---|---|
| **Lady Fern / Bracken** (`Athyrium`, `Pteridium`) | **Triangle Mesh + PBR** (curved double-pinnate geo + elastic wind bend) | Dual PCSS Mesh Depth + thin-leaf SSS + `Fast-SDF-AO` | Preserves countable serrated leaflet teeth in macro & casts crisp serrated wall shadows under intense light. |
| **Scottish Purple Heather** (`Calluna vulgaris`) | **Decomposed-PBR Relightable 3DGS** (`5–11 mm` anisotropic floret/twig splats) | 3DGS Optical-Depth Shadow Map + `Fast-SDF-AO` | Sub-pixel bell blossoms stay alias-free and lush at ~5k splats/bush; relights identically to meshes across overcast, dusk, and headlights. |
| **Velvety Sphagnum Moss Cushions** | **Decomposed-PBR Relightable 3DGS** (`5–10 mm` upright fiber splats) | 3D SDF bounce RGB albedo | Captures tactile mossy fuzz hugging dry-stone joints while feeding emerald bounce GI into adjacent wet granite. |
| **Scots Pine / Silver Birch Boughs** | **Mesh + 3DGS Hybrid** (Mesh PBR woody trunk/boughs + 3DGS needle/catkin tufts) | Dual PCSS (Mesh bough + 3DGS needle transmittance) | Crisp rough bark specular on boughs + zero-popping fuzzy needle clusters anchored to the bough wind spline. |
| **Wet Moorland Tussock Grass** (`Molinia`) | **Distance-Tiered Hybrid** (`<3 m`: curved Mesh blades; `>3 m`: anisotropic 3DGS tufts) | `Fast-SDF-AO` ground contact | Foreground blades keep sharp wet specular glints; mid-ground tussocks stay cheap and shimmer-free. |
| **Dry-Stone Wall, Boulders & Wet Verge** | **Triangle Mesh + PBR** (faceted granite + procedural bump/lichen) | Dual PCSS receiver + `Fast-SDF-AO` + multi-bounce GI | Exact hard-surface normals, wet rain Fresnel clearcoat, and crisp shadow reception. |

---

## 2. Mandatory Rules for Relightable 3DGS in Open Scenes

Standard 3DGS bakes view-dependent lighting into Spherical Harmonics (SH), which **breaks immediately** when a passing car headlight, cottage window lamp, or weather/dusk shift relights the scene.

1. **Store Decomposed PBR, NOT Baked SH:** Pack every splat (`96 bytes / 6× vec4f` in a `GSPL` bundle binary) with `(pos, opacity)`, `(scale, windWeight)`, `(quat)`, `(albedo, sss)`, `(normal, roughness)`, and `(anchor, kindId)`.
2. **Synchronized Wind Deformation:** Evaluate the exact same deterministic `windOffset(pos, windWeight, phase, t, strength)` function in both the Mesh vertex shader and the 3DGS vertex shader (plus both shadow passes!) so Mesh boughs and anchored 3DGS needle clusters never detach in gusts.
3. **Depth-Tested Over-Compositing:** Render opaque Triangle Meshes first (writing `depth32float`), then draw pre-sorted back-to-front 3DGS splats with `depthCompare: 'less', depthWriteEnabled: false` and premultiplied alpha blending so splats interleave seamlessly around stone walls, tree trunks, and ferns.
4. **Fresnel Clamping on Matte Flora:** Scale wet sky Fresnel by `wet * (1.0 - rough * 0.82)` so edge-on vertical grass blades and velvety moss never pick up a milky overcast veil while wet slate and puddles glisten realistically.

---

## 3. Intense-Lighting Plant Shadows (Production-Verified in Scene 02a + Scene 03 Standard)

### Root-Cause Postmortem on Scene 02a's Potted Palm
Two separate shadow defects had to be fixed in Scene 02a:
1. **Unjittered Step-Echo Banding (`web/rt_light.js`):** `rtTraceDepthShadow` previously marched `28` deterministic steps across `7.0 m` (`~25–35 cm` per step), printing parallel echo stripes on walls. Upgrading to `44` IGN-jittered steps removed depth-march banding.
2. **Fake Procedural Polar-Cosine Pinwheel (`web/render_webgpu.js`, DELETED 2026-11-29):** The potted palm previously cast no real 3D mesh shadow at all — it drew an analytical cylinder for the pot plus a fake `cos(ang * 9) * cos(ang * 27)` radial pinwheel from a floating point and multiplied total final `col` (crushing static lamps + GI and creating straight radial streaks + a bright wedge gap).

### Non-Negotiable Production Rules (Live in Scene 02a & Standard for Scene 03+)
Never fake foliage shadows with procedural sine/cosine lobes or screen-space depth marching, and **never multiply final `col` by a single light's shadow**:
1. **Real Wind-Deformed `1024×1024` `depth32float` Light-Space Shadow Maps (`tPalmRtSh`, `tPalmHeadSh`):** Render the actual swaying 3D foliage mesh (`palmSwayPos` exact match to `ACTOR`) into tight light-space frustums (`0.00 ms` when the light is inactive). Apply **strictly to the blocked light's direct radiance** (`sh *= samplePalmRtShadow(...)` in `applyRtSurface`, `(diff + spec) * samplePalmHeadShadow(...)` in `evLight`) so static lamps and 2-bounce colored GI naturally fill the shadow.
2. **Contact-Hardening 24-Tap Rotated Vogel-Disk PCF:** Scale penumbra UV radius linearly by `lightRad * (dRec + 0.05) / dLight` so pot bases and near-wall fronds cast razor-crisp leaflet silhouettes while distant fronds soften smoothly with zero stipple grain.
3. **Dual-Headlamp Emitter Spread (`lightRad = 0.85 m`) + Warm Bounce Floor (`14%`):** Real cars have two headlamps ~1.5 m apart (not a single 22 cm pinpoint bulb) and flood nearby pavement/walls with warm bounce light. Modeling the dual-headlamp baseline produces natural ~3 cm soft penumbras and prevents cold magenta shadow cutouts.
4. **Scene 03+ Dual Pass + Unified Self-Shadowing & Live GI:**
   - **Pass 0A (`1024×1024` `depth32float`):** Triangle Mesh light-space depth with 16–24 tap Vogel-disk **PCSS** (also sampled by foliage meshes themselves for true frond-on-frond & frond-on-pot self-shadowing).
   - **Pass 0B (`1024×1024` `rgba16float`, additive blend):** 3DGS light-space optical-depth transmittance map accumulating `(tau, weightedDepth, greenChlorophyllWeight)` for **Beer-Lambert exponential transmittance** (`exp(-tau)`) + warm-olive chlorophyll penumbra tint.
   - **3D SDF (`Fast-SDF-AO`) + Live `tGiOut`:** Reserve SDFs strictly for broad crevice AO & multi-bounce GI, and sample live `tGiOut` directly on 3D foliage actors instead of analytic wall-bounce constants.

## 4. Botany experiment harness and the per-texel four-bin shadow (Scene 03, 2026-12-01)

- **Run**: `harness/scene botany-run 03 [--detach]` → `harness/stages/botany_experiment_runner.py` on all five worker GPUs. It reads the design matrix `scenes/03-forest-house/botany_catalog/experiments_matrix.json` (108 designed experiments) plus executable sweeps in `botany_catalog/runner_sweeps.json`. Each design experiment becomes an executable spec, or is recorded as **blocked** (tool not wired, spend not approved, no generator for the subject) or as an **alias** (same executable spec as an earlier one: its design parameters are not implemented yet). Stages: generate (`botany_specimen.py`, Blender) → warp (`botany_warp_modal.py`) → render (`botany_lightstage.py`, Cycles OptiX: overcast, porch 2700 K, grazing headlights wet and dry, sun backlight, macro, skyline, silhouette, class IDs, dark, top-down shadow, sorted per-ray deep-shadow hits) → collate. Each stage is cached by a hash of the job, its script and the upstream stamps, so a killed run resumes. A timeout kills the whole process group, and peak VRAM per job comes from nvidia-smi.
- **Judge**: `harness/scene botany-judge 03 [--bench]` → `harness/judges/botany.py` writes `experiments/leaderboard.json` and per-experiment `judge.json` and `vs_real.jpg`. The catalog is `scenes/03-forest-house/experiments/index.html` (Top 20 beside real photographs, A/B comparator with synchronized 1:1–8× pan, table, not-run list, method). Real photographs come from `botany_catalog/references/` (iNaturalist / Wikimedia Commons, licences in the manifests). They are compared statistically, never pixel-wise. The render is first exposure-matched to the real set.
- **Four-bin shadows: per-texel edges.** Global bin edges from canopy depth quantiles (master plan §Four-bin) gave leaf-receiver errors of 0.30–0.50 in transmittance against sorted Cycles hits, worse than the single weighted-mean estimator (0.06–0.24) and worse than no self-shadow. On one plant the quantiles put 30 cm and 5 cm bins where every texel has different depths. `web/botany_webgpu.js` now runs a bounds prepass that min-blends each light texel's nearest and farthest thin tissue (relative to e0, rgba16float). The bins pass splits [zmin − 5 mm, zmax + 5 mm] into four per texel (mesh box deposit, splat normal-CDF deposit per fragment), and receivers fetch bounds and bins unfiltered per PCSS tap. Leaf-receiver error is now 0.015–0.115 on 8 specimens (dense moss is the 0.115). Ground receivers are exact. Known limit: a leaf in a thin last bin counts part of its own optical depth (fixture `known_limits`).
- **Warp rods are prestressed.** The authored polyline is the plant as observed, i.e. already at equilibrium under its dry weight. Gravity in `botany_warp_modal.py` acts only on the water carried (wet mass fraction). Before this, a 0.79 m frond sagged 0.41 m from its own authored shape.

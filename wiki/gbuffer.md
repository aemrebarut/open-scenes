# Unified 4K G-Buffer & PBR Relighting

Dynamic lights (headlights, torches, moving vehicles) cannot relight a flat depth card convincingly: round poles light uniformly across their width, fine bark/stucco relief washes out under quarter-res light atlases, and specular highlights have no surface orientation.

`harness/stages/gbuffer.py` builds a unified 4K material buffer (`bundle/gbuffer.png`, `4128 x 2304` RGBA8 — 3/4 of plate width, > 4K) consumed by one general PBR path in `web/render_webgpu.js` (`evLight()`), replacing per-object shader hacks.

## Buffer Layout & Construction (`harness/stages/gbuffer.py`)
- **RGB:** Camera-space unit normal (`+x` right, `+y` up, `-z` toward camera, OpenGL encoded `0..255`), fusing macro geometry normals with 4K photometric micro-relief via **Reoriented Normal Mapping (RNM)** so macro curvature is never flattened.
- **A:** Roughness (`0.08..0.98`, `0` marks sky/invalid), computed with **Kaplanyan / Toksvig Specular Anti-Aliasing** (converts sub-pixel normal variance into effective roughness to prevent shimmering speckles at grazing angles).
- **Hero cylinder registration:** Round posts/poles read exact sub-pixel edges (`edge_l`, `edge_r`, `y_range`, `ref_size`) fitted on `plate_hi.jpg` by `harness/stages/objects.py` (`section: "round"`), inset by `0.4 px` so outer snow pixels never inherit tilted pole normals, and extended down to `hgt = 1.022` to meet the snow contact line cleanly.
- **Background normal collar:** MoGe-2's raw normal map smears foreground pole normals `4..10 px` out onto background snow. `gbuffer.py` overwrites a `16 px` background collar outside `[edge_l, edge_r]` with the clean background normal sampled just past the skirt before compositing the pole.

## Zero-Gen (Option A) vs Regional 4K Regen (Option B)
- **Option A (`--mode plate`):** Zero extra generative pixels. Combines multi-scale photometric height gradients from `plate_hi.jpg` with subtle cylindrical weathered-grain relief in `(theta, y_m)` space.
- **Option B (`--mode regen --regen 1 --base-out bundle/base_optB.jpg`):** Single masked 9:16 4K regional regeneration (`plate/repair/pole_round_1.png`, explicitly specifying round cross-section), ECC-aligned to the plate, fusing MoGe-2 crop normals (mid-frequency geometry) + 4K photometric gradients (fine bark/moss). High-frequency albedo detail enters `base_optB.jpg` strictly as a luminance/chroma ratio above `sigma = 18 px` inside an eroded pole mask — **macro lighting stays 100% locked to the plate**.
- Live browser A/B: pass `?gbuf=gbuffer_optB.png&base=base_optB.jpg` (or `?gbuf=none` to compare without G-buffer).

## Shader Rules (`web/render_webgpu.js`, `evLight()`)
1. **Strict rest invariance:** `if (u.evI <= 0.) return vec3f(0.);` — the plate is bit-identical (`max diff = 0`) when no dynamic event is active.
2. **Scalar luminance detail restoration:** Restore full-resolution surface detail via `fineL / coarseL` (scalar luminance ratio, clamped `0.32..1.75`), never per-channel RGB division. Per-channel division explodes on dark blue/red-starved edges (window bars) and creates chromatic fringes.
3. **Fujii Oren-Nayar + Coaxial GGX:** Modulate diffuse light by `orenNayar(N, L, V, rough) / orenNayar(Np, L, V, rough)` with a 4% indirect snow-bounce floor (coaxial headlights roll off monotonically to dark limbs at 90 deg, matching ray tracing), plus dielectric GGX specular (`F0 = 0.04`) tinted by headlight chromaticity (`s.kH`).
4. **Never confuse `dt` (`tDepth`) with `et` (`tEvent`):**
   - `tDepth` is `1376 x 768` (`dt.x ~ 2.8` 4K px). `tEvent` is a `4 x 2` or `4 x 3` atlas — if packed at `1376 x 768` its tile is `344 px`, or at `5504 x 2304` its tile is `1376 px`. Always derive depth-edge offsets from `dt = 1. / vec2f(textureDimensions(tDepth))` and atlas-bleed offsets from `et = 1. / tile`.
   - **Split the two edge jobs:**
     - *Job 1 (depth-ramp repair):* Trigger ONLY on the ~4 px MoGe skirt (`max(centerRamp, edgeNear)` via `dt * 1.5`) with smooth `C1` `smoothstep` blending; match clean non-ramp neighbours strictly by 4K G-buffer normal similarity (`dot(Nt, N)`) rather than corrupted mid-ramp depth. Never run a wide bilateral filter on flat snow outside the skirt — one-sided tap rejection pulls brighter beam pixels sideways and creates an offset vertical band.
     - *Job 2 (macro proxy normal `Np`):* Never sample `tGbuf` at mip `5.2` (37-px footprint bleeds vertical pole normals ~14 px onto flat snow!) and never derive `Np` from 8-bit `tDepth` derivatives (causes diagonal 8-bit contour bands). Use `tGbuf` mip `3.0` on smooth interiors, and near silhouettes blend smoothly into depth-gated taps at `+-5 dt` (`+-14 px`) and `+-11 dt` (`+-31 px`) — staying inside a 75-px pole while rejecting cross-depth snow.
5. **Exact 4K Sky Zero-Guard & GPU Alpha Matting (`tools/sky_matte.py`, `./harness/scene sky-matte`, 2026-11-29):**
   - MoGe-2 often assigns non-zero depth (`~58/255`) and non-zero `gbuffer.png` alpha (`~217/255`) to night sky. Cycles then treats the sky as a solid far wall and bakes bright rectangular depth-ramp halo boxes into `event_headlights.jpg` around every rooftop piece (weatherheads, drip-loops, vents, HVAC, sign edges, tree crowns).
   - **Never hand-tune brittle RGB color thresholds for sky or complex silhouettes:** Run `./harness/scene sky-matte <scene>` (`tools/sky_matte.py` on GPU worker), which fuses **SegFormer-B5 ADE20K** (semantic sky) + **MoGe-2 depth** → automatic morphological & local-contrast wire trimap → native 4K/5.5K tiled **ViTMatte-Base (`hustvl/vitmatte-base-composition-1k`)** for sub-pixel continuous alpha right down to 1-px overhead drip-loop wires and serrated twigs.
   - Zero `gbuffer.png` alpha (`a = 0`) on sky and clean `event_headlights.jpg` on sky + depth-ramp skirts; in `evLight()`, enforce `if (gbuf.a <= .01 && textureDimensions(tGbuf).x > 4u) { return vec3f(0.); }` for razor-sharp 4K sky immunity.
   - **Opaque Roof / Awning Split-Light Hygiene:** Gemini lamp-off edits routinely shift high-frequency ribs (corrugated awnings, shutters) by 1–2 px, leaving bright greenish-white moiré streaks baked into `light_wall.jpg` that become glaringly visible when overhead sign lights cut out (`far = 0`). Use native 5.5K `ViTMatte` along scalloped edges to zero opaque top surfaces in `light_wall.jpg` (never rely on 1/4-res `material.png` glass masks, which bleed 10 px onto awning scallops!), and in 3D corrugated-metal shaders gate interior up-glow strictly to downward-facing undersides (`N.y < 0`) and apply rib-flank Fresnel self-occlusion (`ribVis = smoothstep(0.06, 0.46, ndv)`).

## Promptable Visual Perception with Gemini Nano Banana 3 (`harness/lib/nano_banana_3.py`, `./harness/scene nb3`)
Gemini Nano Banana 3 (`gemini-nano-banana-3`) supports lossless PNG dense visual perception via the `v1beta/interactions` API (`Api-Revision: 2026-05-20`, `response_format.mime_type: "image/png"`, `thinking_level: "high"`), alongside native transparent RGBA cutouts (`background: "TRANSPARENT"`) and hard binary-mask editing (`BASE_IMAGE` + `MASK`).

- **Why Macro-Anchored RNM instead of raw NB3 replacement:**
  - Raw photometric Sobel relief (`--mode plate`) mistakes dark moss, water stains, and painted shadows for 3D bumps and misses recessed geometry (corrugated ribs, meter boxes, drainpipes, interior washers/chairs behind glass).
  - Conversely, generative normal maps can occasionally drift a few degrees on macro roof pitch or flip the horizontal `R`-channel sign on dark side walls.
  - **`fuse_macro_with_nb3_normals()`** combines the best of both worlds: it keeps 100% of our camera-calibrated Blender/MoGe-2 macro plane orientation (`macro_n`), auto-checks horizontal `R` sign on steep side walls (`|m.x| > 0.45`), isolates NB3's true 3D micro/meso geometric relief via bilateral low-pass (`rot(nb3_base -> nb3)` with edge-discontinuity gating), and reorients it onto `macro_n` before Kaplanyan/Toksvig Specular AA.
- **Exact channel sign rule (do not guess):**
  - Official NB3 normal prompt convention: `+x` right, `+y` up, `+z` toward viewer with `R = (1 - nx)/2`, `G = (1 + ny)/2`, `B = (1 + nz)/2` → decode via `nx = 1 - 2R, ny = 2G - 1, nz = 2B - 1`.
  - `bundle/gbuffer.png` stores OpenGL camera-space `[+x, +y, +z_toward_cam]`, whereas `gbuffer.py` internal `N` uses `+z` forward (`B = (-N.z)*0.5 + 0.5`).
  - `03H` `cottage_gbuf_nrm.png` stores world-space normals rotated by `meta.camera.R_c2w` (`opengl_cam=True` since `R_c2w` maps cam `+y` → world `+z`).
- **Steerable through-glass metric depth & cutouts:**
  - `./harness/scene nb3 depth <plate> <out.png> --glass through --npy depth_m.npy` sees through storefront/cottage glass and decodes the 16-stop rainbow colormap directly into float32 meters (use `--glass surface` to lock onto the glass plane instead).
  - `./harness/scene nb3 normals <plate> <out.png> --size 2K` then pass `--nb3-normals <out.png>` to `harness/stages/gbuffer.py` or `tools/build_scene03_cottage_gbuffer.py`.
  - `./harness/scene nb3 cutout` extracts fine alpha cutouts (foliage, wires, poles) and `./harness/scene nb3 hard-mask` inpaints strictly inside a binary PNG mask while preserving 100% of unmasked pixels.

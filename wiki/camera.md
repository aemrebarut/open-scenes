# Camera

- Noise belongs in linear light, before the tone curve: shot noise scales with the square root of the signal, read noise is constant.
- Real footage noise is not white per pixel. After demosaicing, scaling and a codec it is spatially correlated over a few pixels, and its strength varies with brightness. The AV1 film-grain tool is the practical model: denoise real footage, take noisy minus denoised in flat regions, fit a small autoregressive filter and a brightness-to-strength curve, then synthesise. (norkin.org/research/film_grain)
- Grain must match the scale of image detail: grain finer than the detail under it reads as an overlay. (vmoldo.com/grain-deepdive)
- A static pattern under changing noise is one of the fastest tells. Check temporal correlation of the high-pass residual between frames: it should be near zero.

## Chroma noise & static plate speckle (2026-11-23)
`judges/camera.py` flagged `chroma_noise_ratio` (`Cr z = 5.76`) and `chroma_b_noise_ratio` (`Cb z = 3.23`) even when live grain was clean. Two stacked causes:
1. Per-channel `sqrt(col)` noise in linear light under a blue dusk tint (`B ~ 3x R`) amplifies red/chroma variance after the sRGB curve.
2. Generated plates carry baked ~2.5 px chroma speckle (`Cr/Y = 0.356` even at `noise = 0`).

**Fix in `web/render_webgpu.js` (`CAMERA` pass):**
- Run an edge-preserving 3x3 stride-2 bilateral chroma noise reduction pass on `(Cb, Cr)` only (leaving luminance `Y` 100% untouched and stopping at sharp edges), matching what real camera ISPs do before encoding.
- Add live shot/read grain as scalar-`Y` luminance noise mapped through the sRGB derivative (`d(sRGB)/d(lin)`), with tiny natural chroma coupling.
- Result: `camera.json` score improved `0.981 -> 0.548`, **`outside: []`** (`Cr z = 1.41`, `Cb z = 0.51`), `temporal` `noise_frame_to_frame_corr = 0.001`.

## Native 4K 60 fps budget & compute compaction (2026-11-23)
- Drawing 700,000 simulated snowflakes unconditionally via instanced draw dropped native 4K (`3840 x 2160`) to `44.0 / 40.8 fps` (no car / `car=0.5`).
- Fix: add a GPU compute `CULL` pass with workgroup shared-memory compaction (frustum + depth-occlusion + alpha visibility culling) feeding `drawIndirect`, and merge the steady-frame `FLY`/`CULL`/render passes into a single command encoder submission.
- Result: native 4K recovered to locked **`60.3 / 60.0 fps`** (no car / `car=0.5`) with full 4K G-buffer PBR active.
- Always measure FPS on a quiet machine (`PERF=1`, no open live browser tabs competing for the GPU).

## WebGPU Shader Safety & Verification Rules (2026-11-25)
- **Always verify shader edits with `?gpu=webgpu`:** Default startup falls back silently to WebGL2 if a WGSL or JS syntax error occurs (for example, an unescaped backtick inside a WGSL comment inside a JS template literal!). Checking `document.body.dataset.renderer === 'webgpu'` with `?gpu=webgpu` catches compile errors immediately.
- **Scale pixel-space shader thresholds by `resScale = max(1, u.res.x / 1920)`:** MacBook 2× Retina canvases (`2560–3840 px` wide) shift unscaled pixel velocity cutoffs by 1.5–2× compared to 1080p.
- **Clamp fractional `pow()` bases to `>= 0`:** In Metal WGSL, `pow(1. - max(dot(N, V), 0.), 3.2)` yields `NaN` if floating-point rounding pushes `dot(N, V) > 1.0`. Always `clamp(..., 0., 1.)`.
- **Bump `?v=` on ES modules after shader/UI edits:** Dynamic `import('./render_webgpu.js?v=...')` and `<script type="module" src="stream.js?v=...">` otherwise stay cached across browser reloads on local `http.server`.

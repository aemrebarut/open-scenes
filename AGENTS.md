# AGENTS.md — Open Scenes

Open Scenes is a WebGPU engine and agent build harness for turning a single still photograph into a live, interactive 60 fps 3D world in the browser.

## 1. Read the Knowledge Base First

Before editing any subsystem, open **[`wiki/INDEX.md`](wiki/INDEX.md)** and follow its **"Before you touch X, read Y"** retrieval table. Each page documents measured invariants, physical units, shader contracts, and known failure modes.

- **New scene from a single image:** [`docs/BUILDING_A_SCENE.md`](docs/BUILDING_A_SCENE.md) + [`wiki/build_dag.md`](wiki/build_dag.md) + [`wiki/live_world_v2.md`](wiki/live_world_v2.md)
- **Relighting, plate splitting, 4K G-buffers & Nano Banana 3 perception:** [`wiki/plate.md`](wiki/plate.md), [`wiki/proxy.md`](wiki/proxy.md), [`wiki/gbuffer.md`](wiki/gbuffer.md), [`harness/lib/nano_banana_3.py`](harness/lib/nano_banana_3.py) (`./harness/scene nb3`)
- **Weather, snow, volumetric fog & 3D smoke:** [`wiki/air.md`](wiki/air.md), [`wiki/camera.md`](wiki/camera.md)
- **Foliage, Cosserat physics & hybrid 3DGS/meshlets:** [`wiki/foliage.md`](wiki/foliage.md)
- **Articulated vehicles, drones & PBR materials:** [`wiki/machines.md`](wiki/machines.md), [`wiki/materials.md`](wiki/materials.md)
- **Human mocap (`Seedance` → `Cartwheel` → Blender cloth/IK):** [`wiki/humans.md`](wiki/humans.md), [`harness/motion/README.md`](harness/motion/README.md)
- **3D spatial audio & IP-camera mic bus:** [`wiki/audio.md`](wiki/audio.md)
- **Events, hotspots, UI shell & automated judges:** [`wiki/events.md`](wiki/events.md), [`wiki/stream_ui.md`](wiki/stream_ui.md), [`wiki/judges.md`](wiki/judges.md)
- **Reference graphics papers & external repos:** [`wiki/sources.md`](wiki/sources.md)

## 2. Architecture Invariants

- **Keep the original photograph intact for static pixels:** Compute metric depth, camera FOV/intrinsics, and normals (MoGe-2), fit 3D ground/wall planes in Blender, and split lamps in linear HDR (`base + light layers`) so static surfaces reconstruct the original image at 100% lamp intensity while newly added 3D objects, lights, shadows, and weather integrate seamlessly in metric space.
- **No build step for the browser runtime:** Everything under [`web/`](web/) is plain ES modules + WGSL (`render_webgpu.js` for `01C`/`02A`, `scene03_live.html` for `03H`, `index.html` for the persistent channel shell, `ktx2_loader.js` for KTX2 BC7/ASTC/ETC2 PBR textures).
- **Zero visual degradation on Desktop Web, safe memory ceiling on Mobile WebGPU:** `03H Highland` uses desktop KTX2 + 4× MSAA on desktop and automatically switches to mobile KTX2 (`ktx2_mob/`), 1× MSAA, and scaled sim budgets on phones. Keep `02A` and `01C` WebGL2 fallbacks working when WebGPU is unavailable.
- **Per-client isolated state:** Browser visitors run independent simulations in local memory; never assume a shared backend server in production.

## 3. Closed-Loop Verification (Don't Edit Blind)

Always verify changes in real headless Chrome WebGPU rather than guessing from code alone:

```bash
# 1. Fetch pre-built scene bundles if missing
npm run fetch-assets:quick        # or: node scripts/fetch_assets.mjs 03h

# 2. Local server (Node 20+, no npm install required)
npm run serve                     # http://127.0.0.1:8731/

# 3. Headless WebGPU verification & automated judges
./harness/scene --help
./harness/scene verify-live <scene>
./harness/scene smoke <scene>
./harness/scene capture-event <scene> <event>
./harness/scene judge <judge_name> <scene>
```

Check both **console / WebGPU uncaptured errors (`0` required)** and **captured screenshots** after shader, lighting, actor, or layout edits.

## 4. Practical Hygiene

- **Cache-bust ES modules:** When editing `web/*.js` or `web/*.html` imported with `?v=...`, bump the `?v=` query parameter (and Cloudflare Worker cache namespace in `deploy/worker.js` if deploying).
- **Keep binary bundles out of Git:** Heavy `.bin`, `.hmesh`, `.qrig`, `.smesh`, `.hcloud`, `.hskin`, `.ktx2`, and 4K texture bundles are hosted in Cloudflare R2 and listed in [`deploy/asset_manifest.json`](deploy/asset_manifest.json). Never commit `.env` files, API keys, or local absolute paths.
- **KTX2 texture encoding:** Use [`tools/encode_scene03_ktx2.py`](tools/encode_scene03_ktx2.py) (`--assign_oetf linear` for linear-sampled `rgba8unorm` shader pipelines) when updating `03H` PBR textures.

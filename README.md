# Open Scenes

**One image. Alive forever.**

Open Scenes turns a single image into an interactive 60 fps WebGPU world that runs directly in your browser.

### <a href="https://open-scenes.ege-017.workers.dev/" target="_blank" rel="noopener noreferrer">Try the live demo →</a> &nbsp;·&nbsp; <a href="https://open-scenes.ege-017.workers.dev/showcase.mp4" target="_blank" rel="noopener noreferrer">Watch the 2m13s video (1080p) →</a>
*Works in Chrome, Edge, and Safari 18+ (includes a WebGL2 fallback and touch panning on phones). No install or sign-in.*

<p align="center">
  <a href="https://open-scenes.ege-017.workers.dev/showcase.mp4" target="_blank" rel="noopener noreferrer">
    <img src="docs/media/showcase_poster.jpg" alt="Watch the Open Scenes 1080p video (2:13)" width="100%">
  </a>
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=03-forest-house"><img src="docs/media/03h_highland.jpg" alt="03H Highland"></a><br>
      <strong>03H · HIGHLAND</strong><br>
      <sub>Scottish cottage, 458 simulated plants, recon drone and micro-jeep</sub>
    </td>
    <td align="center" width="33%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=02a-night-laundry"><img src="docs/media/02a_laundry.jpg" alt="02A Night Laundry"></a><br>
      <strong>02A · LAUNDRY</strong><br>
      <sub>Rainy laundromat, 3D ray-traced light, drivable carrier</sub>
    </td>
    <td align="center" width="33%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=01c-dusk-corner"><img src="docs/media/01c_dusk.jpg" alt="01C Dusk Corner"></a><br>
      <strong>01C · DUSK</strong><br>
      <sub>Snowy street corner, wall-hangar drone, crossing pedestrian</sub>
    </td>
  </tr>
</table>

---

## What you can do in the demo

- **Control lights and objects directly in the image:** Hover (or tap on a phone) over any white anchor dot to dim lamps, toggle neon signs, trigger passing car headlights, or start a rain squall. On phones, drag left and right to pan across the full 16:9 frame.
- **Fly and drive vehicles:** Open the wall hangar in `01C` and click anywhere on the street to fly the interceptor (the pedestrian reacts and hurries across if you swoop near her, or stays indoors if you block the road). Drive the 4-wheel-steering carrier through the puddles in `02A` and press `H` to honk at the alley garage. Fly the drone over the ferns in `03H` and watch its rotor wash push them down, or call the micro-jeep up the muddy track.
- **Move a 3D light around the laundromat (`02A`):** Turn on the 3D light from the street hotspot, drag the orb across the storefront and alley, `Shift`-drag to aim it as a spotlight, or scroll to push it deeper into the scene.
- **Switch camera modes and scenes:** Use `CAM | HD` in the bottom bar to switch between the IP-camera sensor simulation and clean 60 fps rendering, press `[` or `]` to switch scenes, and open `CONTROLS` (or press `d`) for weather, lighting, and camera settings.

---

## How it goes from one image to a 3D world

Open Scenes keeps the original image pixels for static parts of the scene and builds a metric 3D world behind them using the same calibrated camera:

1. **Depth, camera, and 3D proxy:** From a single image, the build scripts estimate metric depth and camera intrinsics with MoGe-2, fit the ground plane, curbs, and building walls, extract clean sky mattes down to thin overhead wires (`SegFormer-B5` + `ViTMatte-Base`), and build a matching 3D proxy in Blender.
2. **Splitting the real lights and building G-buffers:** Each light in the original image is separated into linear-HDR layers (`base + wall + far + alley`) so the layers add back up to the exact original frame when every lamp is at 100%. The pipeline also bakes 4K normal, roughness, and depth maps (with Reoriented Normal Mapping and Toksvig specular anti-aliasing) so new 3D lights shade real walls and snow properly.
3. **Running live 3D simulation in the browser:** Because WebGPU has exact 3D depth, normals, material maps, and signed distance fields for every pixel, added 3D vehicles, plants, weather, smoke, and people pass behind walls, cast real shadows onto the original image, reflect in puddles, and react to each other at 60 fps.

---

## What is in the engine

<table>
  <tr>
    <td align="center" width="20%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=03-forest-house"><img src="https://open-scenes.ege-017.workers.dev/media/feat_1_drone_orb.webp" alt="Real-time 3D lighting and volumetric shadow maps over the cottage"></a><br>
      <sub><strong>Real-time 3D light</strong></sub>
    </td>
    <td align="center" width="20%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=03-forest-house"><img src="https://open-scenes.ege-017.workers.dev/media/feat_2_botany.webp" alt="240 Hz Cosserat fern physics under downwash"></a><br>
      <sub><strong>240 Hz botany</strong></sub>
    </td>
    <td align="center" width="20%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=03-forest-house"><img src="https://open-scenes.ege-017.workers.dev/media/feat_3_mud_jeep.webp" alt="120 Hz micro-jeep suspension and Bekker-Wong mud test"></a><br>
      <sub><strong>Mud &amp; suspension</strong></sub>
    </td>
    <td align="center" width="20%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=03-forest-house"><img src="https://open-scenes.ege-017.workers.dev/media/feat_4_weather_delta.webp" alt="Live volumetric fog, rain, and wind radiance waves rolling across the scene"></a><br>
      <sub><strong>Weather &amp; fog fields</strong></sub>
    </td>
    <td align="center" width="20%">
      <a href="https://open-scenes.ege-017.workers.dev/?scene=01c-dusk-corner"><img src="https://open-scenes.ege-017.workers.dev/media/feat_5_human_mocap.webp" alt="Generated video to 3D mocap skeleton, simulated wool coat, and consistent live WebGPU rendering"></a><br>
      <sub><strong>Video → 3D mocap</strong></sub>
    </td>
  </tr>
</table>

| Area | How it works in WebGPU |
|---|---|
| **Lighting and 2-bounce ray tracing** | Individual lamp dimming and blackout, Oren-Nayar diffuse + GGX specular shading, a live 3D drone searchlight orb (`03H`), and a movable 2-bounce ray-traced 3D light (`rt_light.js` in `02A`) that marches the scene depth and SDF volume with hardware shadow maps and haze. |
| **Botany and meshlet streaming** | Over 458 simulated ferns, shrubs, and saplings in `03H` running a 240 Hz Cosserat-rod XPBD solver with wall collisions, moving wind gusts, and drone downwash. Dense geometry streams through a custom `VGM3`/`VMZ8` 4× MSAA meshlet renderer (`vgm_cluster_engine.js`), alongside a hybrid Mesh + relightable 3DGS + SDF-AO foliage setup. |
| **Weather and fluids** | 700,000 GPU-culled snowflakes (`drawIndirect`), wind-driven overhead power cables (`cables.js`), a 60 Hz 3D Navier-Stokes solver for chimney woodsmoke (`smoke_ns_webgpu.js`), a `160×90×64` froxel mist volume, 32,000 falling raindrops with window rivulets, and wind/raindrop ripples in puddles. |
| **Vehicles and physics (120–240 Hz)** | 6-DOF guided flight with 3D A\* obstacle avoidance and 5-stage hangar docking (`scene01c_interceptor_sim.js`, `scene03_drone_sim.js`), a 120 Hz 4-wheel-steering carrier with active suspension, wet tire tracks, and planar puddle reflections (`scene02a_carrier_sim.js`), a 120 Hz micro-jeep that carves Bekker-Wong mud ruts with a GPU-skinned driver (`scene03_jeep_sim.js`), and Warp XPBD wet-cloth tumbling washers. |
| **Characters and 3D audio** | We start from generated reference video, extract 3D skeletal mocap with foot locking, simulate real wool coat cloth in Blender, and render the character consistently in WebGPU under live scene lights — leaving depressed 3D snow footprints and reacting to nearby aircraft, paired with a 3D acoustic occlusion and IP-camera microphone/codec bus (`audio_bus.js`, `audio.js`, `scene03_audio.js`). |
| **Camera ISP and build harness** | Linear-HDR CMOS noise, optical blur, veiling glare, auto-exposure, wind mount shudder, and 4:2:0 chroma subsampling (`CAM` / `HD`), backed by `./harness/scene build`, headless Chrome verification, and automated visual judges. |

---

## Included scenes

1. **`01C DUSK` (`01c-dusk-corner`)**
   A snowy village corner at dusk with dimmable wall and street lamps, 700k falling snowflakes, moving overhead cables, passing car headlights, a hidden wall hangar that launches a point-and-click interceptor, and a pedestrian who leaves 3D snow footprints and hurries out of the aircraft's way.
2. **`02A LAUNDRY` (`02a-night-laundry`)**
   A rainy coin laundromat at night with three independent light channels, a movable 2-bounce ray-traced 3D light, a 3D glass `OPEN` neon sign, tumbling washers, a wind-swayed potted palm, and a drivable 4-wheel-steering carrier that leaves wet tire tracks, reflects in puddles, and opens the alley garage for delivery.
3. **`03H HIGHLAND` (`03-forest-house`)**
   A Scottish Highland cottage and hillside with 458+ simulated plants reacting to wind and rotor downwash, live 3D Navier-Stokes chimney smoke, valley mist, rain with window rivulets, perspective-locked cottage interiors, a 4-wheel micro-jeep that leaves mud tracks, and a guided recon drone.

---

## Run locally (no API keys needed)

**Requirements:** Node.js 20+ and a WebGPU-capable browser. You do not need `npm install`; the browser runtime and local server are plain ES modules.

```bash
# 1. Clone the repo
git clone https://github.com/egeozin/open-scenes.git
cd open-scenes

# 2. Download the pre-built scene bundles from Cloudflare R2
#    Fast download (~440 MB, skips optional large scripted .bin clips):
npm run fetch-assets:quick
#    Full download with all scripted event actors (~1.5 GB):
#    npm run fetch-assets
#    Or fetch a single scene:
#    node scripts/fetch_assets.mjs 02a

# 3. Start the local server
npm run serve
# (or: ./harness/scene serve)
```

Open **`http://127.0.0.1:8731/`** in Chrome, Edge, or Safari.
- Click **`CONTROLS`** (or add `?controls=1`) for lights, weather, 3D relighting, and vehicles.
- Press **`Shift+A`** (or add `?admin=1`) for debug telemetry.

---

## API keys and building your own scenes

Copy `.env.example` to `.env` and fill in only the keys for the build stages you want to run:

```bash
cp .env.example .env
```

| Stage | API key | Notes |
|---|---|---|
| Viewing and editing WebGPU scenes (`npm run serve`) | **None** | Local Node server + browser WebGPU |
| Headless WebGPU verification (`verify-live`, `smoke`, `frames`, `clip`) | **None** | Auto-detects Chrome/Chromium and `ffmpeg` |
| Plate repair, 4K upscaling, character plates, VLM judges | `GEMINI_API_KEY` | Google Gemini API |
| Overhead cable detection, blind and twin realism judges | `ANTHROPIC_API_KEY` | Anthropic Claude API |
| Scene soundscapes (`./harness/scene soundscape`) | `FAL_API_KEY` | ElevenLabs SFX v2 via fal.ai |
| Custom-rig human motion exports (`harness/motion/`) | `CARTWHEEL_API_KEY` | Optional |
| PBR textures and 3D props (`tools/`) | `MARSO_API_KEY`, `TRIPO_API_KEY` | Optional |
| Self-hosting on Cloudflare Workers + R2 (`npm run deploy`) | `CLOUDFLARE_ACCOUNT_ID` | Optional |

See **[docs/BUILDING_A_SCENE.md](docs/BUILDING_A_SCENE.md)** for the step-by-step walkthrough on building a new scene from a single image.

---

## Hardware setup

The harness runs on **macOS, Linux, and Windows**:

- **Viewing and WebGPU work:** Any modern Mac, Linux, or Windows machine with Chrome/Edge/Safari and Node.js 20+.
- **Offline reconstruction and Cycles bakes (`./harness/scene build`):**
  - **Single GPU machine (default):** Leave `SCENE_WORKER` empty in `.env`, install Python dependencies (`pip install -r requirements.txt -r requirements-gpu.txt`) and Blender 4.2+/5.2, and run all stages locally.
  - **Laptop + remote Linux GPU box:** Set `SCENE_WORKER=user@gpu-host` and `SCENE_WORKER_DIR=projects/open-scenes` in `.env`. `./harness/scene build` syncs scripts to the GPU machine, runs Cycles, MoGe-2, Warp, and MuJoCo there, and pulls the scene bundles back to your laptop.
- **Custom binary paths:** Set `CHROME`, `BLENDER_BIN`, `SCENE_PYTHON`, or `MPFB_DATA_DIR` in `.env` if your tools live in non-standard locations; otherwise the harness finds them automatically.

---

## Self-hosting on Cloudflare Workers + R2

Large scene assets (`.bin`, `.hmesh`, 4K G-buffers) exceed Cloudflare Pages' 25 MiB per-file limit, so the repo includes a **Cloudflare Worker + R2** setup in [`deploy/`](deploy/):

- Each visitor runs their own simulation in browser memory with no shared server state.
- The Worker uses Cloudflare Edge Cache (`caches.default`), HTTP `Range` requests, and lazy event-actor loading so initial page loads stream about 28–60 MB for the first frame and fetch heavy event clips only when needed.

See **[deploy/README.md](deploy/README.md)** for the 3-command deployment guide.

---

## Repository map

| Path | Role |
|---|---|
| [`web/`](web/) | WebGPU engine (`render_webgpu.js`, `scene03_live.html`), in-scene light dials and action menus (`hotspots.js`), mobile touch panning (`touch_pan.js`), 3D RT relighting (`rt_light.js`), 60 Hz NS smoke (`smoke_ns_webgpu.js`), VGM meshlets (`vgm_cluster_engine.js`), guided flight (`scene01c_interceptor_sim.js`, `scene03_drone_sim.js`), carrier and jeep sims (`scene02a_carrier_sim.js`, `scene03_jeep_sim.js`, `scene03_driver_sim.js`), 3D audio (`audio_bus.js`, `audio.js`, `scene03_audio.js`), and the channel switcher shell (`index.html`, `stream_view.html`, `channels.js`, `debug.js`, `events.js`). |
| [`harness/`](harness/) | CLI (`./harness/scene`) for the build DAG (`lib/dag.py`, `stages/`), cross-platform env discovery (`lib/env.py`, `lib/env.mjs`), live WebGPU verification (`lib/verify_live.mjs`, `lib/capture_event.mjs`), automated judges (`judges/`), human motion (`motion/`), and botany experiments (`hillclimb_botany.py`). |
| [`server/director.mjs`](server/director.mjs) | Local dev server and optional server-authoritative SSE director. |
| [`deploy/`](deploy/) | Cloudflare Worker (`worker.js`), `wrangler.toml`, parallel R2 uploader (`upload_r2.mjs`), and runtime `asset_manifest.json`. |
| [`scripts/`](scripts/) | Cloudflare R2 asset fetcher (`fetch_assets.mjs`) and public repo exporter (`export_public_repo.sh`). |
| [`scenes/`](scenes/) | Scene manifests (`seed.md`, `scene.json`, `soundscape.json`, `bundle/bundle.json`) and downloaded/built assets. |
| [`tools/`](tools/) | Blender asset builders, PBR bakers, sky matting (`sky_matte.py`), and VGM meshlet tools. |
| [`docs/`](docs/) & [`wiki/`](wiki/) | Scene-building guide ([`docs/BUILDING_A_SCENE.md`](docs/BUILDING_A_SCENE.md)), preview images (`docs/media/`), and subsystem notes ([`wiki/INDEX.md`](wiki/INDEX.md)). |

---

## Harness CLI (`./harness/scene --help`)

1. **Lifecycle and assets:** `init`, `fetch-assets`, `serve`, `push`, `pull`, `build`, `py`, `blender`, `log`
2. **Live WebGPU verification:** `verify-live`, `smoke`, `frames`, `clip`, `capture-event`, `plate-probe`
3. **Media pipelines:** `soundscape`, `sky-matte`
4. **Automated judges:** `judge`, `event-realism`, `try`
5. **Human motion and retargeting:** `motion-workflow`, `motion-review`, `eval-motion`, `debug-anim`, `bvh-inspect`, `retarget-audit`, `finish-retarget`
6. **Botany lab:** `botany-run`, `botany-judge`, `botany-hillclimb`

---

## License

Source code, WebGPU shaders, harness, and documentation are under the **MIT License** (see [LICENSE](LICENSE)). Pre-built scene bundles hosted on Cloudflare R2 are provided for running and studying Open Scenes; any third-party texture derivatives remain subject to their original licenses.

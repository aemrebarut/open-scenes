# Building Your Own Scene

This guide walks you through turning **one image** into a calibrated, relightable, physically simulated 60 fps WebGPU world using the Open Scenes harness.

---

## 1. Prerequisites

### Local Machine (macOS, Linux, or Windows)
- **Node.js 20+** (zero npm install required for the runtime)
- **Python 3.10+** + local dependencies:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate        # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```
- **Google Chrome / Chromium** (WebGPU-capable, auto-detected or set `CHROME=` in `.env`)
- **`ffmpeg`** (for clip/video verification and audio mastering)

### GPU Machine (Local NVIDIA GPU **or** Remote Linux CUDA Box)
Heavy offline stages (MoGe-2 metric depth/normals, SegFormer + ViTMatte 4K sky matting, Blender Cycles proxy light bakes, Warp/MuJoCo physics) need a CUDA GPU (12+ GB VRAM recommended; 24 GB RTX 3090/4090 is ideal):

- **Option A — Run everything locally on one Linux/Windows CUDA machine:**
  Leave `SCENE_WORKER=` empty in `.env`, install Blender 4.2+/5.2, and install GPU Python packages:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt -r requirements-gpu.txt
  pip install git+https://github.com/microsoft/MoGe.git
  ```
- **Option B — Laptop (Mac/Windows) + Remote GPU Box (RunPod / Lambda / Vast.ai / Workstation):**
  Clone this repo on the remote GPU box, install `.venv` + Blender there, and configure SSH key auth. Then set in your local `.env`:
  ```env
  SCENE_WORKER=ubuntu@your-gpu-host
  SCENE_WORKER_DIR=projects/open-scenes
  ```
  Every `./harness/scene build`, `py`, `blender`, and `sky-matte` command will automatically sync scripts, run on the GPU box, and pull lightweight results back.

---

## 2. Configure API Keys (`.env`)

```bash
cp .env.example .env
```

Fill in the keys for the stages you want:
- **`GEMINI_API_KEY`**: Plate repair (`plate_repair.py`), 4K detail upscaling (`plate_detail.py`), character plates, and VLM realism judges (`actor.py`, `motion.py`).
- **`ANTHROPIC_API_KEY`**: Overhead cable detection (`cables.py`) and blind/twin judges (`blind.py`, `twins.py`).
- **`FAL_API_KEY`**: Procedural audio stem generation (`soundscape.py` via ElevenLabs SFX v2).
- **`CARTWHEEL_API_KEY` / `MARSO_API_KEY` / `TRIPO_API_KEY`**: Optional 3D motion, PBR material, and mesh generators.

---

## 3. Scaffold & Build a New Scene

### Step A — Initialize the scene directory
```bash
./harness/scene init 04a-rainy-alley
```
This creates `scenes/04a-rainy-alley/` with:
- `seed.md` — narrative, lighting mood, and planned interactive events
- `climb.md` — experiment & quality log
- `scene.json` — declarative build DAG manifest
- `soundscape.json` — declarative ambient + event audio stems
- `plate/`, `read/`, `proxy/`, `bundle/`, `score/`, `machines/`

### Step B — Drop in your source image
Place your starting source image at:
```text
scenes/04a-rainy-alley/plate/plate_hi.jpg
```
*(16:9 high-resolution, e.g., 2560×1440 or 3840×2160, locked tripod / CCTV vantage works best.)*

### Step C — Run the declarative Build DAG
Preview what stages will run first:
```bash
./harness/scene build 04a --dry-run
```

Then run the full pipeline (metric depth + normals → street/architecture proxy → Cycles light split → 4K G-buffer → web bundle):
```bash
./harness/scene build 04a --all
```

Key stages inside `scene.json` (each can be rerun independently with `--only <stage>` or `--from <stage>`):
1. `read_depth` — Metric depth, camera intrinsics (`fx, fy`), and surface normals via MoGe-2.
2. `model_street` & `proxy` — Calibrated Blender proxy scene matching the plate camera + Cycles diffuse/specular light passes (`base.jpg`, `light_wall.jpg`, `light_far.jpg`).
3. `gbuffer` — Unified 4K camera-space normal + Toksvig roughness G-buffer (`bundle/gbuffer.png`) for real-time PBR relighting.
4. `cables` *(optional)* — Detects and extracts overhead catenary cables into live wind-driven modal oscillators.
5. `event_render` *(optional)* — Bakes calibrated 3D dynamic actors or light atlases in the exact same metric coordinate frame.

### Step D — Generate the Soundscape
Edit `scenes/04a-rainy-alley/soundscape.json` to declare ambient stems and event SFX, then build & master them into `bundle/`:
```bash
./harness/scene soundscape 04a
```

### Step E — Preview & Verify Live in WebGPU
Start the local server and open your scene:
```bash
./harness/scene serve
# Open: http://127.0.0.1:8731/index.html?scene=04a-rainy-alley&controls=1
```

Run automated zero-error WebGPU smoke checks & deterministic frame/video captures:
```bash
./harness/scene smoke 04a-rainy-alley
./harness/scene verify-live "http://127.0.0.1:8731/index.html?scene=04a-rainy-alley&bare=1" --snap scratch/check.png
./harness/scene capture-event 04a --duration 6 --mp4 scratch/check.mp4
```

### Step F — Run Automated Judges & Iterate
```bash
./harness/scene judge 04a
```
Consult [`wiki/INDEX.md`](../wiki/INDEX.md) for deep engineering notes on every subsystem (ratio light splitting, 4K G-buffers, RT 2-bounce relighting, XPBD botany, volumetric smoke/fog, and IP-camera ISP realism).

---

## 4. Register Your Scene in the Channel Switcher (Optional)

Add an entry for your scene in [`web/index.html`](../web/index.html) (`CHANNELS` array) and [`web/channels.js`](../web/channels.js) to make it appear directly in the persistent bottom switcher bar alongside `01C`, `02A`, and `03H`. To publish your scene on Cloudflare Workers + R2, append its runtime files to [`deploy/asset_manifest.json`](../deploy/asset_manifest.json) and follow [`deploy/README.md`](../deploy/README.md).

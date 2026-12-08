# PBR Materials & Realistic 3D Asset Pipeline (`wiki/materials.md`)

Shared workflow for generating, retexturing, and decomposing **physically-based (PBR) materials and realistic 3D props/vehicles** using **Tripo 3D** (`TRIPO_API_KEY`) and **Marso Studio** (`MARSO_API_KEY`, M-XR I2M) before importing into headless Blender 5.2 and our WebGPU renderer.

Both keys live in the repo root `.env` (`TRIPO_API_KEY`, `MARSO_API_KEY`). Never log or commit key values.

---

## 1. Two Core Production Workflows

### Workflow A — Realistic 3D Props, Vehicles & Hero Objects ("One Mesh, Many Materials")
Use this whenever a scene needs a photorealistic 3D asset (e.g., Scene 03's animated muddy Land Rover Defender, workshop props, weathered equipment, ceramic/metal/timber hero items) that must relight accurately under overcast sky, window lamps, and headlights:

1. **Reference Image (plate crop or lookdev render):** Lock the silhouette and weathering first (e.g., `plate_hi_with_car.jpg` crop or a clean studio turnaround).
2. **Image → 3D Mesh (`TRIPO_API_KEY`):** Generate clean base 3D geometry (`.glb` / `.fbx`) from the reference image(s).
3. **3D Retexture with Image Reference + Prompts (Optional multi-material variants):** Re-skin the same base mesh into different weathered looks using an image reference + material prompts (via Marso Studio `/mcp/executions/3d-retexture` or Tripo texture pass).
4. **Decompose True PBR Maps via Marso Studio (`MARSO_API_KEY`):** Run `POST /pbr/execute/mesh` (optionally passing `conditioning_image_asset_id` so the plate's exact surface look guides roughness/spec/albedo decomposition). Marso separates albedo, roughness, metallic, normal, IOR, and displacement so glazed/wet/painted surfaces respond physically instead of looking like flat baked diffuse.
5. **Blender 5.2 Import → Rig / Bake → WebGPU (`ACT2` / PBR):** Import the returned `.usdz` or `.glb` + PBR map set into headless Blender (`blender/run`), pack `albedo`, `normal`, and `orm` (Occlusion / Roughness / Metallic) maps, rig/animate as needed (see [`machines.md`](machines.md) / [`foliage.md`](foliage.md)), and export to the scene bundle.

### Workflow B — Plate Crop → Real PBR Material Set (Surfaces, Foliage & G-Buffer)
Use this to turn raw crops from `plate_hi.jpg` or `plate/fg_tiles/` (wet Scottish granite masonry, mossy roof slate, corrugated tin, Sitka spruce bark, bracken fronds, wet muddy ruts) into true physically-based textures:

1. **Extract a flat, well-lit crop (`<= 2048 px` on the longest side — hard API limit!).** For tileable terrain/bark/stone shaders, make the crop seamless first and set `tileable: true`; for raw photographs/crops, leave `tileable: false`.
2. **Upload & Run Image-to-PBR (`POST /pbr/execute/image`):** Marso's I2M model predicts delight-corrected `albedo`, `normal`, `roughness`, `metallic`, and optional `displacement` (`displacement: true`).
3. **Consume in Blender / WebGPU:** Feed directly into Blender Principled BSDF materials (for 3D foliage meshes, proxy relighting, or terrain meshes) or fuse normal/roughness detail into `stages/gbuffer.py`.

---

## 2. Marso Studio API Reference (`MARSO_API_KEY`)

- **Docs:** `https://docs.m-xr.com/marso-studio-api`
- **OpenAPI Spec:** `https://openapi.gitbook.com/o/WXZclKqVwD1a4i6Dhssn/spec/marso-studio-api.yaml`
- **Base URL:** `https://api.marso.app/api/public/v1`
- **Auth Header:** `Authorization: Bearer <MARSO_API_KEY>` (keys start with `mxr_live_`)

### Account & Credits
| Endpoint | Purpose |
|---|---|
| `GET /account/me` | Verify key, plan tier, and enabled features (`api_pbr`, `api_asset_download`, `image_edit`, `multiview`, etc.) |
| `GET /account/credits` | Check remaining `total_credits` / `paid_credits` |
| `GET /pricing` | Current credit costs (standard: `30` credits per image-to-PBR or mesh-to-PBR; extras: `tiling +10`, `displacement +10`, `normal_1k +5`, `normal_2k +10`) |

### Step-by-Step Single Upload → PBR Execution → Download

#### 1. Upload an image (`.png`, `.jpg`, `.webp`, max 100 MB, **max 2048 px** longest side for image PBR) or mesh (`.glb`, `.usdz`, `.fbx`, `.zip`)
```http
POST /uploads
Content-Type: application/json
{"filename": "wet_slate_crop.png", "size_bytes": 1234567}
```
Response gives `{ "asset_id", "upload_url", "headers" }`.
- `PUT` the exact raw file bytes to `upload_url` sending **every header in `headers` verbatim** (includes `If-None-Match: *`).
- Poll `GET /uploads/{asset_id}` until `status == "ready"`.
- For multiple files at once, use `POST /batch/uploads` and `GET /batch/uploads/{upload_batch_id}`.

#### 2. Trigger PBR Generation
- **From an image (`POST /pbr/execute/image`):**
  ```json
  {
    "asset_id": "<ready-image-asset-id>",
    "options": {
      "displacement": true
    }
  }
  ```
  - **Hard rule:** Input image must be **`<= 2048 px` on its longer side** (Marso does not silently resize; larger inputs fail and refund).
  - Omit `tileable` when `false` (passing `tileable: false` alongside other options can return `400`; Marso defaults to non-tileable). Do **not** send `tileable` and `tiling_mode` together.
  - Only set `tileable: true` if the input is already seamless; never for raw photographs.
- **From a 3D mesh (`POST /pbr/execute/mesh`):**
  ```json
  {
    "asset_id": "<ready-mesh-asset-id>",
    "conditioning_image_asset_id": "<optional-ready-image-asset-id>",
    "options": {}
  }
  ```
  - Pass `conditioning_image_asset_id` when matching a specific plate crop or lookdev render so material roughness/sheen/albedo match the scene's lighting & surface condition.
  - Batch variants: `POST /batch/pbr/image` and `POST /batch/pbr/mesh`, polled via `GET /batch/{batch_id}`.

#### 3. Poll Execution & Download Maps
Poll `GET /pbr/executions/{execution_id}` until `status` is `SUCCEEDED` (or `PARTIAL_SUCCEEDED` / `FAILED` / `CANCELED`).
- On success for image PBR, download every pass (`albedo`, `normal`, `roughness`, `metallic`, `displacement`, `ior`) from `res["pbr_material_assets"]["default/<pass>"]["download_url"]` (presigned S3 URLs expire in ~60 s — call `GET /pbr/executions/{execution_id}` again anytime for fresh URLs at zero extra credit cost!).
- Mesh executions also return `pbr_sets`, a textured `usdz` URL, and `thumbnail_url`.
- Previously generated assets can be listed via `GET /assets`, inspected via `GET /assets/{asset_id}`, or bulk-fetched via `POST /assets/download`.

---

## 3. Integration Guardrails for Open Scenes
- **Never bake scene shadows into PBR albedo:** When cropping from `plate_hi.jpg` for Image-to-PBR, prefer overcast/diffuse regions (or run Marso I2M, which delights albedo automatically) and verify the resulting albedo has no harsh directional cast shadows before putting it on a dynamically relit 3D asset.
- **Keep Blender/WebGPU normal convention aligned:** Check whether downloaded Marso or Quixel normal maps are OpenGL (`+Y` up) or DirectX (`-Y` up) on first run (Quixel Fab scans are OpenGL `+Y` up). In WebGPU (`v=0` at top of image), `perturbNormal()` builds bitangent `B` along `+v` (downward), so **negate `tNrm.y` in WGSL** (`vec3f(tNrm.x * s, -tNrm.y * s, max(tNrm.z, 0.35))`) and ensure procedural `height_to_normal_gl()` outputs `(-dh/dx, +dh/dv, 1)`.
- **Quixel Megascans (Fab) + Marso I2M Hybrid Vehicle PBR Contract (2026-12-06):**
  - **Full PBR Texture Sets vs Surface Imperfections:** On Fab, distinguish full PBR sets (`asset_formats=texture-set`: `BaseColor`, `Normal`, `Roughness`, `Cavity`, `AO`, `Displacement` — e.g. *Ceramic Coating - Black* `46d4a5b1`, *Rubber* `56db1ec7`, *Scratched Rubber* `b72f07a4`, *Scratched Polypropylene Plastic* `e6dd084f`) from `8192 px/m` Surface Imperfection roughness/mask scans (`Dirty Metal` `17d58a5d`, `Scratched Painted Metal` `2593f8e8`, `Brushed Aluminum` `58111be6`, `Scratched Phosphate` `9bf77458`, `Dust` `5c5166a6`). Never draw procedural Python line/ellipse scratches on hero vehicle textures — modulate roughness with real scanned imperfections instead.
  - **Dielectric vs Conductor Physics ("Dark Conductor Fallacy"):** Dark painted, powder-coated, Cerakote, or Type-III hard-anodized coatings are **dielectrics (`M ≈ 0.02–0.10`, `F0 = 0.04`)**, NOT high-metallic conductors. Setting `M = 0.83` on dark charcoal albedo destroys 83% of diffuse fill without raising `F0`, collapsing vehicles into flat black blobs in dark alleys. Reserve `M ≥ 0.90` strictly for true bare metals (brushed aluminum, CNC steel, chrome, deep bevel rub).
  - **Remap Raw Quixel Rubber & Plastic Roughness:** Raw Quixel vulcanized rubber (`~0.24`) and polypropylene (`~0.24`) scans are too glossy for outdoor night street realism — always remap dry tire rubber to `R ∈ [0.54, 0.84]` (`M = 0.00`), trim/sidewalls to `[0.45, 0.68]` (`M = 0.00`), and molded Euro-crate PP to `[0.38, 0.56]` (`M = 0.00`), then drive dynamic puddle darkening/gloss live from wheel wetness in WGSL.
  - **Zero-Bleed 8-Layer `texture_2d_array<f32>` & Continuous UVs:** Bake square `1024×1024` tiles (`4096×2048` 4×2 atlas) and slice into an 8-layer `texture_2d_array<f32>` on GPU upload with independent per-layer hardware linear mipmaps + `8×` anisotropy (`addressMode: 'repeat'`). Emit continuous world-meter UVs in Blender (never `(p * scale) % 1.0`, which creates wrap smears & tangent flips across `x = 0`).
  - **Distance-Invariant 3D Edge Wear:** Never drive bare-metal edge chipping from screen-space `dpdx(Ng)` (it grows brighter at distance); bake true 3D bmesh convex dihedral curvature `v_wear` into vertex attributes (`in.matInfo.z`) and keep mix subtle (`≤ 0.40`).
- **Wet-scene roughness calibration (Scene 03+):** Overcast Scottish rain lowers effective roughness on stone, slate, tin, and wet bark (`0.15–0.45`) while keeping moss and dry bracken matte (`0.75–0.95`). Preserve Marso's per-pixel roughness variation and apply scene wetness/clearcoat dynamically in the shader rather than crushing roughness to a flat constant.
- **Cache generated & downloaded material packs under the scene folder** (e.g. `scenes/<scene>/assets/materials/<name>/`, `scenes/<scene>/quixel_refs/<name>/` gitignored) so rebuilds never re-spend credits or re-download large scans.

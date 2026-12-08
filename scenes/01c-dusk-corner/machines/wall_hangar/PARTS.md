# `wall_hangar` — Clandestine Wall-Mounted Electrical Cabinet / Drone Hangar (`PARTS.md`)

**Scene:** `01c-dusk-corner`
**Approved Concept & Reference Sheets:**
- Closed concepts: `refs/concept_closed_1.png`, `refs/concept_closed_4.png` (Midjourney v8.2 `--profile j2zwaqy`)
- Orthographic 6-view turnaround: `refs/turnaround_v2_cand2.jpg` (loved by user)
- Macro construction & interior plates: `refs/details_v2_cand1.jpg`, `refs/details_v2_cand2.jpg`

---

## 1. Design Intent & Realism Rules

1. **Zero "game-asset" stylization:** Thin `1.5–2.0 mm` stamped & folded galvanized sheet steel (1970s European outdoor municipal electrical/fuse cabinet). No oversized bevels, no medieval strap hinges, no bulbous pipes, no exaggerated Substance-style orange rust.
2. **Completely unassuming when closed (`door_open = 0.0`):** Looks 100% like a boring, weathered pale grey-blue / oxidized sage-enamel village electrical junction box with thin `20 mm` galvanized EMT conduits and a flush stainless cam-lock.
3. **Surgical contrast when open (`door_open = 1.0`):** Swinging the crusty `1.8 mm` sheet-steel door open `105°` exposes a black EPDM perimeter weatherseal gasket, a matte-black CNC machined internal stay-arm/actuator, an electromagnetic shear latch, and a dark matte bead-blasted anodized aluminum hangar bay (`312 × 408 × 165 mm` clear interior volume ready for a folded autonomous S&D drone).

---

## 2. Coordinate Frame & Wall Mounting Datum

- **Local machine space (right-handed, Z-up, metres):**
  - `X`: Width across front face (`-X` = left hinge side, `+X` = right lock side).
  - `Y`: Depth outward from stucco wall (`Y = 0.000` = stucco wall contact plane; `+Y` = outward into street).
  - `Z`: Height (`Z = 0.000` = cabinet underside bottom plate; conduits dip to `Z ≈ -0.078 m`; rain hood peaks at `Z = +0.514 m`).
- **Scene 01c target wall site (`bundle/depth.png` + `bundle/gbuffer.png`):**
  - Left foreground stucco wall right over the existing plain white junction box beneath the snow-dusted terracotta eaves beside the grey downspout:
  - Image UV: `u = 0.144, v = 0.445` (`z = 11.51 m`, `~3.01 m` above street ground).
  - Fitted stucco plane: `P0 = [-4.717, +0.407, +11.513]`, outward normal `N = [+0.9994, -0.010, +0.034]` (residual `12.6 mm` p90).
  - Scale at 4K (`3840×2160`): `292.1 px/m` → cabinet body `~145 px` tall (`~210 px` including rain hood, snow cap & bottom conduits).

---

## 3. Overall Dimensions & Load Path

- **Load path:** Four stamped `8 mm` rear mounting embosses + `M8` galvanized lag bolts transfer cabinet + internal bay + drone mass directly into the masonry stucco wall (`Y = 0.000`). The outer carcass is a folded `2.0 mm` continuous steel box welded to an internal matte-black anodized aluminum structural sub-frame (`bay_frame`) that carries the door-opener actuator torque and future drone cradle loads without flexing the thin exterior sheet metal.
- **Carcass outer envelope:** `W = 0.360 m` (`X ∈ [-0.180, +0.180]`), `H = 0.460 m` (`Z ∈ [0.000, +0.460]`), `D = 0.190 m` (`Y ∈ [0.008, +0.198]`).
- **Pitched rain hood (`hood_cap`):** `W = 0.388 m` (`X ∈ [-0.194, +0.194]`), `Y ∈ [0.006, +0.232]`, rear peak `Z = +0.512 m` sloping forward at `11.3°` to front drip lip `Z = +0.467 m` with `14 mm` folded hemmed front skirt (including a realistic `3.5 mm` organic dent slightly left of center as in `turnaround_v2_cand2.jpg`).
- **Front door (`door_panel`):** `W = 0.348 m`, `H = 0.448 m`, `D_return = 0.020 m` (`Y ∈ [0.198, +0.218]`), `2.5 mm` crisp reveal gap around all four edges, `1.5 mm` subtle organic sheet-metal oil-canning.

---

## 4. Parts, Bones & Actuation Map

| Part Mesh | Driving Bone | Material | Role / Real Geometry Notes |
|---|---|---|---|
| `carcass_shell` | `B_Root` | `M_PaintSteel` | Hollow `2.0 mm` folded sheet-steel box with inward `12 mm` front rainwater gutter flange |
| `hood_cap` | `B_Root` | `M_PaintSteel` | Overhanging sloped `1.5 mm` rain hood with hemmed front drip edge, subtle dent & side skirts |
| `rear_mounts` | `B_Root` | `M_PaintSteel` + `M_GalvZinc` | 4 stamped `8 mm` rear mounting embosses + corroded `M8` hex lag bolts & flat washers |
| `gland_left`, `gland_mid`, `gland_right` | `B_Root` | `M_GalvZinc` + `M_EPDM` | 3 metric `PG21` hex bulkhead cable glands, locknuts & black rubber compression boots |
| `conduit_left`, `conduit_right` | `B_Root` | `M_GalvZinc` | `Ø21 mm` OD galvanized steel EMT stubs sweeping `90°` (`R = 32 mm`) back into wall with couplings |
| `conduit_center_riser` | `B_Root` | `M_GalvZinc` | `Ø21 mm` OD center EMT sweeping `180°` (`R = 38 mm`) up rear spine to `Z = +0.56 m` + stamped U-saddle clamp |
| `hinge_fixed_top`, `hinge_fixed_bot` | `B_Root` | `M_PaintSteel` | Top & bottom knuckles + `Ø4.5 mm` hinge pins of two `Ø9 × 44 mm` industrial barrel hinges (`X = -0.1785, Y = +0.2045`) |
| `bay_frame` | `B_Root` | `M_AnodizedBlack` | Recessed matte-black CNC machined aluminum inner structural bezel & hangar cavity walls |
| `bay_rails_dock` | `B_Root` | `M_AnodizedBlack` + `M_DarkSteel` | Twin rear vertical T-slot drone-cradle guide rails, magnetic power contact strip, louver vent, recessed `Ø3 mm` amber status lens |
| `bay_striker` | `B_Root` | `M_AnodizedBlack` | Right-side concealed electromagnetic shear-latch housing |
| `door_panel` | `B_Door` | `M_PaintSteel` | Hollow `1.8 mm` folded sheet-steel door with subtle oil-canning & recessed perimeter lip |
| `door_gasket` | `B_Door` | `M_EPDM` | Continuous black rubber EPDM weatherseal cord seated inside door perimeter groove |
| `hinge_leaf_top`, `hinge_leaf_bot` | `B_Door` | `M_PaintSteel` | Center hinge knuckles rotating coaxially around `B_Door` axis (`X = -0.1785, Y = +0.2045`) |
| `door_lock_bezel` | `B_Door` | `M_BrushedSteel` | Flush `Ø24 mm` stainless utility cam-lock bezel on right door face (`X = +0.140, Z = +0.215`) |
| `door_striker_plate` | `B_Door` | `M_AnodizedBlack` | Internal CNC mating armature plate & slotted top stay-bar guide rail (`Z = +0.415`) |
| `door_lock_core` | `B_Latch` | `M_BrushedSteel` | Rotating `Ø17 mm` utility key cylinder + internal steel latch cam (`0° → 90°`) |
| `stay_arm` | `B_StayArm` | `M_AnodizedBlack` | Concealed matte-black CNC scissor/stay link pinned to upper inner bay (`X = -0.148, Y = +0.176, Z = +0.415`), sliding pin rides analytically inside `door_striker_plate` slot |
| `hood_snow` *(optional toggle)* | `B_Root` | `M_Snow` | Organic winter snow pillow sculpted onto the sloped rain hood for Scene 01c integration |

### Normalized `0..1` Control Schedule (60 frames @ 30 fps)
- `f = 1..8`: `latch_release` `0.0 → 1.0` (`B_Latch` rotates `90°`, `door_open = 0.0`).
- `f = 8..48`: `door_open` `0.0 → 1.0` (`B_Door` swings smoothly `0° → -105°` around `+Z` hinge axis with C² ease; `B_StayArm` solved analytically per frame so guide pin stays centered in door rail slot with `0.00 mm` error).
- `f = 48..60`: Open hold (`105°` full clearance for S&D drone launch).

---

## 5. Verification Gates
1. **Strict swept clash check (`check-strict`):** Every integer frame `1..60`, BVH triangle intersection test across all cross-bone pairs (`B_Root` vs `B_Door`, `B_Root` vs `B_StayArm`, `B_Door` vs `B_StayArm`, `B_Root` vs `B_Latch`) — **0 unexpected overlaps**.
2. **6-view orthographic + macro side-by-side comparison:** Render model from the exact 6 angles of `turnaround_v2_cand2.jpg` and macro angles of `details_v2_cand2.jpg`, inspect side-by-side, execute a planned Pass 2 to close any visual gap.
3. **2K Cycles PBR bake on GPU worker:** `albedo.png`, `normal.png`, `orm.png` (`R=AO, G=Roughness, B=Metallic`), verified on re-imported `wall_hangar.glb`.

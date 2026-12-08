# `louver_interceptor` — Single-Axis Folding Linear-Louver Tactical Flying Apparatus (`PARTS.md`)

**Scene:** `01c-dusk-corner` (stowed vertically inside `wall_hangar`, clear bay volume `312 W × 408 H × 165 D mm`)
**Approved Visual References (Curator board `glz4c8z7qnto`):**
- Closed folded bullet hero: `refs/loved_01_b7c53cbc.jpg` (faceted dark-graphite bullet nose, brushed titanium collar, glossy black-sapphire dome, CNC anodized cooling fins, muted-copper + black braided spine cabling, nested woven-carbon louver wing panels)
- Open hovering silhouette: `refs/loved_02_ac418267.jpg` (sculpted matte-black carbon center saddle with hollowed negative-space cooling cutout, braided-cable aft spine, downward-splayed inverted-V composite louver blades hovering silently with zero propellers)
- Folded + open sculptural pair: `refs/loved_03_e5680286.jpg`

---

## 1. Design Intent & Kinematic Consistency

Generative images drift between folded and open states. This mechanical design solves **exact single-axis rigid-body folding** so the **exact same rigid parts** transition cleanly from the compact stowed bullet (`deploy = 0.0`) to the uncanny downward-splayed inverted-V hover stance (`deploy = 1.0`) with **zero deformation and zero clashes**:

- **Single canted revolute axis per side (`B_Wing_L`, `B_Wing_R`):**
  - Left hinge pivot at `P_L = (-0.023, +0.124, -0.011) m`, right mirrored at `P_R = (+0.023, +0.124, -0.011) m`.
  - Canted unit rotation axis:
    - `a_L = normalize((-sin 37°, +sin 6°, +cos 37°))`
    - `a_R = normalize((+sin 37°, +sin 6°, +cos 37°))` (exact X-mirror, rotated by `-θ` so both wings deploy symmetrically!)
  - At **`θ = 0°` (FOLDED):** Both `192 mm` woven-carbon blades point straight forward (`+Y`) hugging the left and right flanks of the faceted bullet nose (`X = ±0.038 m`, total stowed envelope **`352 L × 98 W × 76 H mm`** — fits vertically inside `wall_hangar`'s `408 × 312 × 165 mm` bay with `> 28 mm` clearance on every side!).
  - At **`θ = 104°` (OPEN FLIGHT STANCE):** By Rodrigues' rotation around the single canted axis, both blades swing cleanly **outward (`±X`), downward (`-37°` anhedral inverted-V), and slightly aft (`-14°` sweep)** directly out of the sculpted hollowed carbon saddle, while the twin matte-black multi-vane linear louver thruster pods rotate automatically to aim **straight downward (`-Z`)** — zero secondary wing hinge required!

---

## 2. Coordinate Frame & Dimensional Budget

- **Local machine space (right-handed, Z-up, metres):**
  - `Y`: Longitudinal axis (`Y = 0.000` at aft tail cap → `Y = +0.352 m` at tip of black-sapphire optical dome).
  - `X`: Lateral axis (`-X` = port/left, `+X` = starboard/right; strict bilateral symmetry).
  - `Z`: Vertical axis (`Z = 0.000` fuselage centerline; `+Z` dorsal cooling spine, `-Z` ventral louver exhaust).
- **Stowed envelope (`deploy = 0.0`):** `L_Y = 0.352 m`, `W_X = 0.098 m`, `H_Z = 0.076 m`.
- **Deployed envelope (`deploy = 1.0`):** `L_Y = 0.352 m`, `W_X = 0.376 m`, `H_Z = 0.188 m` (blade tips at `Z = -0.142 m`).
- **Load path & CoG balance:** Heavy solid-state cell pack & aft trim louver housing (`Y = 0.000..0.045 m`) + braided high-current power spine (`Y = 0.038..0.108 m`) balance the forward optical/compute bullet nose (`Y = 0.185..0.352 m`), placing the Center of Mass directly at `Y ≈ 0.132 m` above the twin downward louver thrust banks.

---

## 3. Parts, Bones & Material Map

| Part Mesh | Driving Bone | Material | Engineering Role |
|---|---|---|---|
| `nose_monolith` | `B_Root` | `M_GraphiteMatte` | Low-observable multi-faceted tapered dark-graphite composite bullet nose (`Y = 0.190..0.330 m`) |
| `nose_collar` | `B_Root` | `M_TitaniumBead` | Precision CNC-turned bead-blasted titanium front bezel ring (`Y = 0.330..0.340 m`) |
| `nose_optic` | `B_Optic` | `M_SapphireOptic` | Recessed dark multi-coated sapphire EO/IR hemispherical seeker dome (`Ø20 mm`, subtle micro-gimbal scan) |
| `heatsink_bay` | `B_Root` | `M_AnodizedBlack` | Recessed open-frame dorsal CNC aluminum cooling chassis (`Y = 0.162..0.212 m`) with 11 thin `1.2 mm` parallel cooling fins |
| `center_saddle` | `B_Root` | `M_CarbonSculpt` | Organically sculpted matte-black forged-carbon structural saddle (`Y = 0.096..0.184 m`) with signature hollowed negative-space through-window |
| `spine_truss` | `B_Root` | `M_AnodizedBlack` | Twin internal carbon-aluminum structural load rails bridging center saddle to aft tail block (`Y = 0.036..0.106 m`) |
| `cable_loom_black` | `B_Root` | `M_BraidedBlack` | 10 sculpted, tightly combed matte-black Kevlar-braided power & data conduits curving cleanly along the aft spine & cooling bay |
| `cable_loom_copper` | `B_Root` | `M_CopperBraid` | 2 disciplined muted-copper shielded bus leads clamped neatly inside the dorsal thermal channel (`loved_01`) |
| `cable_clamps` | `B_Root` | `M_TitaniumBead` | Precision machined titanium cable-comb bridges & M2 Torx micro-fasteners |
| `tail_block` | `B_Root` | `M_GraphiteMatte` + `M_AnodizedBlack` | Compact faceted aft battery/trim-louver housing (`Y = 0.000..0.042 m`) with recessed ventral pitch-trim micro-slit & magnetic charging contacts |
| `hinge_yoke_L`, `hinge_yoke_R` | `B_Root` | `M_TitaniumBead` | CNC bead-blasted titanium twin-ear clevis lugs bolted cleanly to the lower flanks of `center_saddle` along the exact canted revolute axes `a_L`, `a_R` |
| `wing_knuckle_L`, `wing_knuckle_R` | `B_Wing_L`, `B_Wing_R` | `M_TitaniumBead` | Mating CNC titanium rotary tongue, coaxially pinned on `a_L` / `a_R` with countersunk Torx axle cap |
| `wing_blade_L`, `wing_blade_R` | `B_Wing_L`, `B_Wing_R` | `M_CarbonWeave` | Sleek sculpted woven-carbon curved neck & tapered airfoil blade (`L = 192 mm`), bevelled stealth edges & recessed underside louver bay |
| `louver_pod_L`, `louver_pod_R` | `B_Wing_L`, `B_Wing_R` | `M_AnodizedBlack` | Compact matte-black multi-cell linear Coanda/EDF louver thruster housing (`68 × 21 × 17 mm`) integrated cleanly along the lower-outer wing flank |
| `louver_vanes_L`, `louver_vanes_R` | `B_Vane_L`, `B_Vane_R` | `M_AnodizedBlack` | 6 razor-thin (`1.0 mm`) pitch-vectoring thrust louver slats per pod (subtle active micro-vectoring in hover!) |
| `stab_rod_L`, `stab_rod_R` | `B_Wing_L`, `B_Wing_R` | `M_CarbonWeave` + `M_TitaniumBead` | Slender `Ø2.6 mm` carbon stabilizer outrigger strut hugging a milled channel along each wing blade with machined titanium end-cap |

---

## 4. Verification Gates (`anymachine` Standard)

1. **Strict swept clash check (`check-strict`):** Every integer frame `1..60` across the full `0° → 104°` single-axis unfold + active louver micro-vectoring + optical micro-scan — **0 cross-bone intersections** (`clashes: []`).
2. **Stowed clearance assertion:** Assert folded bounding box fits strictly inside `wall_hangar` interior (`W <= 0.14 m`, `L <= 0.37 m`, `H <= 0.10 m`).
3. **Studio Cycles comparison renders (Pass 1 → Pass 2):**
   - Folded + Open side-by-side studio sheet (matching `loved_03`),
   - 6-view orthographic turnaround (Open & Folded),
   - Uncanny hover-angle render (matching `loved_02`),
   - Macro close-ups of the sculpted hollowed saddle + heatsink + braided cables + titanium canted clevis hinge + black multi-vane louver pod (`loved_01`).

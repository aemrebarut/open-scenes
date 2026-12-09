# Game Engine Layer (`web/engine/`) — Contracts for Game-Like Scenes

A small, reusable, zero-build game layer on top of the Open Scenes WebGPU stack. **`04-pop-dungeon`** (a 3-room, Prince of Persia–style dungeon) is the first game built on it. This page is the contract: coordinate frame, `scene_priors.json` v1 schema, `web/engine/priors.js` API, and the `PlayerPose` object every subsystem exchanges.

---

## 1. Overview & Invariants
- **Strictly additive.** New code lives only in `web/engine/`, `web/games/<game>/`, `scenes/<NN>-<game>/`, `tests/`, and `wiki/`. `01C`, `02A`, and `03H` (`render_webgpu.js`, `render_webgl2.js`, `scene03_live.html`, `index.html`, `stream.js`) are never modified.
- **No build step, no npm deps.** Plain ES modules + WGSL that run unchanged in Chrome/Edge/Safari and in Node 20+ (`node --test`).
- **Single source of truth.** Following [`live_world_v2.md`](live_world_v2.md) §1, room geometry, collision AABBs, ledges, triggers, torches, and per-room cameras live in ONE file: `scenes/<scene>/scene_priors.json`. JS sims, the WebGPU renderer, and Blender builders all read it. Never re-type coordinates elsewhere.
- **Per-client state.** Each visitor runs their own simulation locally. Interactable state (gate height, fallen tiles) belongs to the game sim and reaches spatial queries through `dynamicState` (§4.3). The priors object itself never changes.

---

## 2. Engine Layer Architecture
| Module | Responsibility | Status |
|---|---|---|
| `web/engine/priors.js` | Loads + validates `scene_priors.json`; zero-GC `(X, Z)` collision sweeps, headroom, ledge, trigger, and ray queries. Pure JS, no DOM/WebGPU. | **Shipped (T1)** |
| `web/engine/game_loop.js` | Fixed-timestep accumulator (120 Hz sim / 60 fps render) with deterministic input record/replay for `verify-live`. | Planned |
| `web/engine/input.js` | Action-mapped keyboard / gamepad / touch with input buffering and coyote-time helpers. | Planned |
| `web/engine/camera_rig.js` | Per-room fixed 2D framing (`room.camera2d`), presets, live free-orbit toggle, front-wall `cutaway` fading. | Planned |
| `web/engine/anim_graph.js` | `.hskin` clip player, cross-fade blender, root motion, 2-bone IK post-pass (generalized from `scene03_driver_sim.js`). | Planned |
| `web/engine/renderer_3d.js` | Lean WebGPU renderer: `.hmesh`/`.hskin` + KTX2 PBR, point lights + shadows, procedural graybox straight from `scene_priors.json`. | Planned |

**Reused existing modules (import, don't fork):** `web/ktx2_loader.js` (KTX2 textures), `web/audio_bus.js` (3D spatial audio), `web/smoke_ns_webgpu.js` (optional torch smoke).

**Engine vs game split.** `web/engine/` holds only game-agnostic code. Game rules go in `web/games/<game>/`. For PoP that means `player_sim.js` (state machine), `room_sim.js` (plates, gates, loose tiles, room transitions), and a thin `pop_live.html` entrypoint. Engine modules never import from `web/games/`.

---

## 3. Coordinate System & Cutaway Rules
Right-handed, **Z-up, meters**, matching Blender and `scene03_live.html`:
- **`+X`**: right, along the corridor. Rooms tile in X (`04-pop-dungeon`: `[0, 12]`, `[12, 24]`, `[24, 36]`).
- **`+Y`**: depth into the back wall. **`Y = gameplayPlaneY` (0.0)** is the 2D plane where the player moves. Room interiors span `Y ∈ [-2.5, +2.5]`. The default 2D camera sits on the `-Y` side looking toward `+Y`.
- **`+Z`**: up. Gravity is `-Z`. The main floor top is at `Z = 0.0` and the ceiling soffit at `Z = 5.5`.
- **Plane solids.** Collision only considers solids whose Y range contains `gameplayPlaneY` **and** that are `collidable` (or driven by an interactable's `solidId`). Back walls (`Y ∈ [2.5, 2.9]`), back pillars, and arch jambs exist for rendering only.
- **Cutaway.** `cutaway: true` marks foreground framing solids (`y < -1.5`: front walls, front arch jambs). `camera_rig.js` / `renderer_3d.js` hide or fade them in the 2D view and while orbiting. In `04-pop-dungeon` they are all `collidable: false`.
- **Character reference:** width `0.50 m`, standing height `1.75 m`, crouch height `0.95 m`, standing reach `~2.15 m`, running jump `~3.8 m`. A low lintel at `Z = 1.25` therefore forces a crouch.

---

## 4. `scene_priors.json` v1 Schema

### 4.1 Top level
```json
{
  "schemaVersion": 1, "id": "04-pop-dungeon", "name": "…", "units": "meters", "gameplayPlaneY": 0.0,
  "spawn": { "x": 2.0, "y": 0.0, "z": 0.0, "facing": 1, "roomId": "room_01_entry" },
  "rooms": [ { "id", "name", "bounds": { "min": [x,y,z], "max": [x,y,z] },
               "camera2d": { "pos": [x,y,z], "target": [x,y,z], "fovDeg": 32, "orthoHeight": 7.2 } } ],
  "solids": [ { "id", "roomId", "min": [x,y,z], "max": [x,y,z], "material", "collidable": bool, "cutaway": bool } ],
  "ledges": [ { "id", "roomId", "solidId", "x", "z", "normalX": -1 | 1 } ],
  "interactables": [ { "id", "kind", "roomId", "solidId"?, "targetId"?, "triggerBounds"?: { "min", "max" }, …kindParams } ],
  "torches": [ { "id", "roomId", "pos": [x,y,z], "color": [r,g,b], "intensity", "radius" } ]
}
```
- `material` ∈ `stone_floor | stone_wall | stone_pillar | wood_lintel | iron_gate | loose_stone | pressure_plate | iron_spikes`.
- All `id`s are unique per array, and every `roomId` / `solidId` / `targetId` must resolve. `validatePriors` enforces this, along with `min <= max` (strict `<` for room bounds and for collidable solids in X and Z) and spawn-inside-room.

### 4.2 Ledges — the `normalX` sign convention
`ledge.normalX` is the **outward normal of the ledge's wall face**: `-1` means open air on `-X` with the platform top extending `+X` (a left edge), and `+1` is the mirror case (a right edge). A player grabs a ledge iff **`ledge.normalX === -pose.facing`**, i.e. they face into the wall. Storing the normal rather than a "facing" field removes a whole class of sign-flip bugs. A ledge is only grabbable while its `solidId` is a collidable gameplay-plane solid (the same set collision uses), so every grab has physical support at `Y = 0`.

### 4.3 Interactables & the `dynamicState` contract
| `kind` | Required fields |
|---|---|
| `pressure_plate` | `targetId`, `triggerBounds` (optional non-collidable visual `solidId`) |
| `gate` | `solidId`, `liftHeight > 0`, `holdDuration >= 0`, `openSpeed > 0`, `closeSpeed > 0` |
| `loose_tile` | `solidId`, `triggerBounds`, `rattleDuration >= 0`, `fallGravity > 0` |
| `spikes` | `triggerBounds`, `fatal: bool` (optional visual `solidId`) |
| `exit_door` | `triggerBounds` |

The game sim owns runtime state and passes it to queries as **`dynamicState: { [solidId]: { dx?, dz?, collidable? } }`**:
- Gate at height `h`: `{ r1_gate_door: { dz: h } }`. Fully open is `dz = liftHeight = 2.4`.
- Falling tile: `{ r2_loose_tile_1: { dz: -fallDistance } }`. Once gone: `{ r2_loose_tile_1: { collidable: false } }`.
- One internal helper applies the override, so `querySolids`, `sweepAABB2D`, `hasHeadroom`, `findLedgeGrab`, and `raycast2D` all agree. A ledge rides its parent solid's offset (`findLedgeGrab` returns the moved `x, z`; the authored ledge is never mutated) and disappears when that solid stops being collidable.

---

## 5. `web/engine/priors.js` API
```js
import { loadWorldPriors, createWorldPriors, validatePriors } from './engine/priors.js';
const world = await loadWorldPriors('../scenes/04-pop-dungeon/scene_priors.json');
```
- `validatePriors(raw)` returns `raw` or throws `Error('scene_priors: …')`. `createWorldPriors(raw)` validates and returns a `WorldPriors`. `loadWorldPriors(url)` is `fetch` + `createWorldPriors` and throws on `!res.ok`.
- **Properties:** `raw, id, name, gameplayPlaneY, spawn, rooms, solids, ledges, interactables, torches`.
- **Box convention (feet-center, same as `PlayerPose`):** `{ x, z, width, height }` spans `[x − w/2, x + w/2] × [z, z + height]`.

| Method | Returns / semantics |
|---|---|
| `getRoomById(id)`, `getSolidById(id)`, `getInteractableById(id)` | O(1) lookup, or `null` |
| `getRoomAt(x, z)` | Half-open X first (so `x = 12` is in room 1), then inclusive (`x = 36`), then the nearest room. Never `null`. |
| `querySolids(minX, minZ, maxX, maxZ, dyn?, out?)` | `[{ id, minX, minZ, maxX, maxZ, solid }]`. Strict overlap, so flush contact at `Z = 0` does not count. Hit records are pooled per `out` array and survive misses. |
| `sweepAABB2D(box, dx, dz, dyn?, out?)` | `{ x, z, hitX, hitZ, hitNormalX, hitNormalZ, grounded, hitCeiling, hitSolidId, hitSolidIdX, hitSolidIdZ }`. X sweep, then Z sweep at the resolved X, then a flush ground probe. Only faces the box starts behind (`SKIN = 1e-4`) are candidates, so there is no tunneling through 0.35 m tiles, corners slide, a move ending exactly on a face still reports the hit, and standing still on `Z = 0` stays `grounded` without jitter. |
| `hasHeadroom(x, z, w, h, dyn?)` | `true` iff the box (shrunk by `SKIN`) hits no collidable solid. Used for crouch → stand. |
| `findLedgeGrab(x, z, facing, reach, dyn?, out?)` | `{ ledge, x, z, dist } \| null`, where `(x, z)` is the effective world grab point (snap hands/body here, not to `ledge.x/z`). `reach = { minForward, maxForward, minZ, maxZ }` is relative to the feet and mirrored by `facing`. A ledge needs a clear hang box (`0.05–0.50 m` on the air side, `−1.20 … +0.20 m` in Z) and a clear climb-up box (`0.05–0.55 m` on the platform side, `+0.02 … +0.95 m`). The closest ledge to the reach-box center wins. |
| `queryTriggers(box, out?)` | Interactables whose `triggerBounds` strictly overlap `box` in `(X, Z)` |
| `raycast2D(ox, oz, dx, dz, maxDist, dyn?, out?)` | `{ t, x, z, normalX, normalZ, solidId } \| null`, where `t` is the distance in meters. Axis-parallel rays are NaN-free, rays leaving a flush surface don't self-hit, and an origin strictly inside a solid returns `t = 0` with a zero normal. |

**Zero-GC pattern:** hot methods take an optional `out` object or array that they fill and return. Pass the same `out` every tick so the 120 Hz loop allocates nothing.

---

## 6. `PlayerPose` Contract (Sim → Animation → Renderer → Audio)
`web/games/<game>/player_sim.js` emits one plain object per 120 Hz tick. Consumers only read it.
```js
{
  x, y, z,                 // feet center, world meters (y === gameplayPlaneY)
  facing,                  // +1 (+X) or -1 (-X)
  vx, vz,                  // world velocity, m/s
  state, stateTime,        // canonical state enum ('IDLE', 'RUN', 'HANG', …), seconds in state
  prevState, blendAlpha,   // cross-fade prevState → state, 0..1
  grounded, crouching,
  ledgeId,                 // scene_priors ledge id while hanging/climbing, else null
  roomId,                  // world.getRoomAt(x, z).id — drives camera2d cuts
  ikTargets: { lHand, rHand, lFoot, rFoot },   // each { x, y, z, weight }
  events: []               // transient this tick: 'footstep', 'ledge_grab', 'land_hard', 'plate_press', …
}
```

---

## 7. Adding a Future Game Scene
1. **Author priors.** Create `scenes/<NN>-<game>/scene_priors.json` (schema v1, §4). Keep every coordinate here and nowhere else.
2. **Test it in Node.** Add `tests/engine/<game>_priors.test.mjs` that loads the file through `createWorldPriors` and asserts playability (room seams walkable, required crouches/ledges reachable, triggers hit). Run `node --test tests/engine/`.
3. **Write game rules** in `web/games/<game>/` (sim + interactable state → `dynamicState`). Import from `web/engine/`; never edit existing scenes or engine internals for game-specific behavior.
4. **Entrypoint.** Add a thin `web/games/<game>/<game>_live.html` wiring `loadWorldPriors` → game loop → camera rig → renderer. Bump `?v=` on imported modules when editing.
5. **Verify closed-loop** in headless Chrome WebGPU: `./harness/scene verify-live <url> --snap <png>`. This must report **0 console errors and 0 WebGPU uncaptured errors**. Inspect the screenshot.

# Events: Unified Event Contract (`scene.json` -> `bundle.json` -> `web/events.js`)

Every dynamic or narrative moment in a scene is declared as a structured event entry in `scenes/<name>/scene.json["events"]`, compiled & validated by `harness/lib/dag.py`, and evaluated simultaneously by `web/events.js`.

## The Four Physical Event Kinds
1. **`channel`** — Pure parameter modulation (lantern stutter/dropout, wind gust, exposure glitch, anomalous ballast hum/Morse). Zero extra textures.
2. **`light_atlas`** — Proxy-rendered dynamic light sweep (car headlights, upstairs window switching on, flashlight beam, distant siren). Produces `bundle/event_<id>.jpg` + 3D trajectory feeding surface G-buffer PBR, `headAir` 3D fog, snow flakes, and swaying cable glints.
3. **`actor`** — Dynamic 3D entity (walking human figure, dog, drone, articulated `anymachine`). Produces an `ACT2` vertex stream (`actor_<id>.bin`) + 2K mipmapped PBR textures (`albedo`, `normal`, `orm`) relit live by the scene's lamps, headlights, fog, and snow. Supports flags `machine: true`, `flying: true`, `paired_with: "<id>"`, and `"stage": "prebuilt"` in `scene.json`.
4. **`state_patch`** — Persistent or toggleable hyper-real scene mutation / clue decal (fresh footprints left in snow, a shutter cracked 3 cm, a note pinned to the pole, a permanently burnt-out bulb). Can be triggered automatically via another event's `leaves_patch` field.

## Audio & Stream Metadata
- Any event can declare `"audio": "<cue_id>"` and optional `"audio_file": "sfx_<name>.mp3"` (validated by `dag.py` and routed through `web/audio.js`'s IP-camera mic + RTSP codec bus; see [audio.md](audio.md)).
- Scene-level camera identity (`"stream": { "tap_code", "osd_cam", "rtsp", "tz_offset_h" }`) lives in `scene.json`, syncs into `bundle.json`, and drives the native bitmap OSD and bottom intercept bar automatically (see [stream_ui.md](stream_ui.md)).

## Scheduling Modes
- **`"mode": "ambient"`** — Deterministic UTC schedule (`period_s`, `offset_s`, `jitter_s`, optional `prob`, `duration_range_s`, `salt`) so every viewer sees the same moment.
- **`"mode": "at_utc"`** — Fires once at an exact UTC timestamp (`utc_s`).
- **`"mode": "cued"`** — Fires only when triggered by the game/investigation layer (`window.sceneEvents.fire(id, opts)`) or debug panel (`?debug=1`).

## Runtime & Investigation API (`window.sceneEvents`)
- `list()` — all declared events with `id`, `kind`, `label`, `hotkey`, `schedule`, `tags`
- `fire(id, { at?, duration?, source?, params? })` — trigger any event immediately or at a target UTC time
- `hold(id, u | null)` — scrub/hold any `light_atlas` or `actor` event at `u in [0, 1]` (also via URL `?<url_param>=0.55` or `?event=<id>:0.55`)
- `setPatch(id, level)` / `getPatches()` — toggle or inspect persistent clue mutations
- `subscribe(fn)` — notified on `start` / `end` with `{ id, kind, t, source, tags }`
- `history()` — recent event log (`{ id, kind, startedAt, endedAt, source, tags }`)

`web/debug.js` reads `events.list()` directly — adding a new event to `scene.json` automatically populates its fire button, hotkey, progress bar, timeline scrubber, and countdown with zero UI edits.

## Server-Authoritative World State & Zero-Spoiler JIT Streaming (`server/director.mjs`, 2026-11-27)
To prevent viewers from inspecting DevTools / `bundle.json` / eager asset downloads to discover hidden or upcoming events:
- **Director Server (`server/director.mjs`):** Runs all ambient/UTC schedules and persists world state (`server/world_state.json`: `patches`, `recent_actors`, `history`, `quiet`) strictly on the server. `./harness/scene serve` launches `node server/director.mjs`.
- **Deployment Env Switch (`ENABLE_DEBUG`):**
  - `ENABLE_DEBUG=1` (local dev default): serves `/debug.js` and `/api/debug/:scene/{catalog,fire,hold,quiet,patch}`. Debug panel clicks & hotkeys call the server API and exercise the exact live SSE → signed-blob → GPU mount path.
  - `ENABLE_DEBUG=0` (production lockdown): returns `404` for `/debug.js` and `/api/debug/*`, returns `403` on direct static fetches of `bundle.json`, `actor_*`, `event_*`, and `sfx_*`, strips all non-persistent events from `/api/scene/:scene/bootstrap`, assigns opaque IDs (`prop_0`, `ev_<hex>`), and disables `?debug=1` / `d` / `window.sceneEvents`.
- **Just-In-Time (JIT) Signed Blobs & Dynamic GPU Lifecycle:**
  - At `T - 6 s` before an event starts (or immediately on a director trigger), the server broadcasts an SSE cue (`/api/stream/:scene`) with short-lived (`90 s`) HMAC-SHA256 signed `/api/blob/<token>` URLs.
  - The client dynamically mounts GPU buffers via `renderer.mountActor(...)` / `renderer.setLightAtlas(...)`, executes at exact `start_utc`, and calls `renderer.unmountActor(...)` + `events.removeSpec(...)` after completion so ephemeral assets leave GPU memory.
- **CRITICAL — JIT `light_atlas` Metadata Parity & ES Module Cache-Busting (2026-11-29):**
  - Because `buildClientBootstrap()` strips `bundle.events.headlights` in server-director mode, `buildCuePayload()` in `server/director.mjs` **must** forward `car`, `k_flake`, and `k` in `runtimeSpec`, `web/stream.js` must forward `evSpec` to `renderer.draw(...)`, and `web/render_webgpu.js` must read `u.evSpec ?? bundle.events?.headlights` (reading only `bundle.events?.headlights` silently leaves `s.head.w = 0` in live director mode, killing 3D actor headlights, palm headlight shadows, G-buffer specular, puddle glints, and headlight-lit flakes!).
  - **ES Module Cache-Busting Mandate:** Whenever editing `web/stream.js`, `web/render_webgpu.js`, `web/rt_light.js`, or `web/debug.js`, bump the matching `?v=YYYYMMDDx` query string across `web/index.html`, `web/stream.js`, and `web/render_webgpu.js` so browsers never execute stale ES module graphs after a refresh.

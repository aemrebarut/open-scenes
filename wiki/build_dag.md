# Declarative `scene build` DAG

Every scene now carries a manifest `scenes/<name>/scene.json` declaring its proxy tags, objects, events, wind direction, G-buffer variants, and post-build verification judges.

## Usage
```bash
./harness/scene init 02a-alley-arch             # scaffold a new scenes/<slug>/ folder + starter scene.json
./harness/scene build 01c --dry-run             # preview dirty vs cached stages without running anything
./harness/scene build 01c                       # run only dirty/missing stages + downstream dependents
./harness/scene build 01c --from split_lights   # clean full bundle rebuild (clears caches, preserves wind & prebuilt actors)
./harness/scene build 01c --from extend_lights  # rebuild reach tail -> cables -> event_layers -> air -> gbuffer
./harness/scene build 01c --only gbuffer        # run a single stage cleanly
./harness/scene build 01c --with-wind           # also re-run the 3D CFD wind simulation (~60s)
./harness/scene build 01c --from proxy          # include heavy upstream Cycles renders
```

## Canonical Stage Order & Dependencies
```
read_depth ──▶ model_street ──▶ proxy ──▶ event_render
   │                              │            │
   ├──▶ split_lights ─────────────┼──▶ extend_lights ──▶ cables ──▶ event_layers ──▶ air
   │        │                     │                        │
   │        └──▶ objects ─────────┴────────────────────────┴──▶ gbuffer
   └──▶ wind (independent of split_lights; preserved unless --with-wind / --from wind)
```

## Safeguards Built Into `harness/lib/dag.py`
1. **Fingerprint caching (`bundle/.build_state.json`):** Each stage hashes its script (`harness/stages/<stage>.py`) plus its slice of `scene.json`. Unchanged stages are skipped; editing any stage script automatically marks that stage and every transitive downstream dependent dirty.
2. **Cache hygiene (`before_reach/`, `with_cables/`):**
   - Running `split_lights` deletes both `bundle/before_reach` and `bundle/with_cables` first.
   - Running `extend_lights` deletes `bundle/with_cables` first so `extend_lights` writes fresh layers from `before_reach/` into `bundle/` and `cables build` cleanly snapshots them afterward.
3. **Metadata preservation:** `split_lights.py` writes `bundle.json` fresh, so the DAG automatically snapshots and restores `bundle["wind"]` (whenever `wind.png` is reused) and pre-baked `actor` entries in `bundle["events"]`.
4. **Custom actor stages & audio assets:** Each `actor` entry in `scene.json["events"]` can declare `"stage": "prebuilt"` (skip during generic `event_layers` rebuilds when baked by its own `anymachine`/MPFB2 stage) or a custom `"stage"` + `"runner": "py" | "blender"`. `stream` camera identity (`tap_code`, `osd_cam`, `rtsp`, `tz_offset_h`) and `audio_file` entries sync automatically into `bundle.json`, and `./harness/scene pull` includes `*.mp3`, `*.ogg`, `*.wav`.
5. **G-buffer ordering:** `gbuffer` always writes `bundle/gbuffer.png` first (guaranteeing `bundle.json["gbuffer"]` is populated) before copying variants (`gbuffer_optA.png`) or running `regen` variants (`gbuffer_optB.png`).
6. **Post-build integrity validator:** Before pulling to localhost, the DAG fails loudly if any expected `bundle.json` key (`reach`, `cables`, `objects`, `events`, `air`, `wind`, `gbuffer`) or referenced texture, actor PBR map (`albedo`/`normal`/`orm`), `.bin`, or `audio_file` is missing or zero-byte.

# Intercepted Stream UI & Chrome

Approved from the 6-option UI study on Curator (`01c-dusk-corner` Section 344). The interface enforces a strict **two-layer contrast** between the camera's own low-res firmware overlay and the modern matte-black intercept terminal framing it.

## Layer 1 — In-Frame Native Camera OSD (`#osd-cam`, `#osd-time`)
- Rendered onto crisp 1-bit `<canvas>` elements (`drawCamOsd()` in `web/stream.js`): un-antialiased glyph mask (`alpha > 92`) with a 1-bitmap-px dark outline (`rgba(6,8,12,0.72)`), scaled up ~1.4× via `image-rendering: pixelated`, then softened slightly with `filter: blur(0.32px)` at `opacity: 0.68`.
- **Top-left:** camera ID & location (`bundle.stream.osd_cam`, e.g. `CAM-04  PLAZA SUR`).
- **Top-right:** local scene clock (`bundle.stream.tz_offset_h`, e.g. `CET = UTC+1`, formatted `DD-MM-YYYY  HH:MM:SS`).
- Because it sits inside the frame with subtle pixelation and codec softness, it reads as burned into the municipal IP camera's firmware rather than web UI.

## Layer 2 — Docked `28 px` Matte-Black Intercept Bar (`#bar`)
- Docks cleanly **below** `#stream` (`height: calc(100vh - 28px)`) in matte `#06070a` — never floats over or obscures the photograph.
- **Left:** subpixel-aligned red live dot (`transform: translateY(-1px)` so vertical offset is `0.00 px`), `TAP <code > / rtsp://...` (`bundle.stream.tap_code`, `bundle.stream.rtsp`).
- **Right:** quiet live telemetry (`RX -XX dBm` reacting to wind, `X.X Mb/s H.265` reacting to snow & active events), tabular UTC timestamp, and a bordered `AUDIO ON / AUDIO READY / AUDIO OFF` button.
- **Keep it quiet:** Do not clutter the bar with GPS coordinates, fake signal bars, or noisy sci-fi callouts.

## Scene Configuration (`scene.json` -> `bundle.json`)
Every scene declares its own camera identity in `scenes/<slug>/scene.json`:
```json
"stream": {
  "tap_code": "02A",
  "osd_cam": "CAM-09  MERCADO NORTE",
  "rtsp": "rtsp://10.41.18.204:554/stream2",
  "tz_offset_h": 1
}
```
`dag.py` syncs `stream` into `bundle.json`, and `web/stream.js` picks it up automatically with zero frontend code changes.

## Two-Tier Control Panel (User vs Admin)
- **Public / User View (default URL or `?controls=1`)**: bottom-right button reads `CONTROLS`; exposes all creative **Events**, **Weather / Atmosphere**, **Lighting**, and **Camera & sensor** dials while locking free camera drag-orbit so shared viewers stay on the calibrated composition.
- **Admin View (`?admin=1` or `Shift+A`)**: bottom-right button reads `ADMIN`; unlocks all `[data-admin]` sections (camera presets, `Free orbit camera` toggle, layer toggles, G-buffer/Topo debug views, vehicle staging telemetry). `web/channels.js` preserves `?admin=1` across channel switches.

## ES Module Cache-Busting Rule (Gotcha!)
Python's `http.server` returns `304 Not Modified`, and Chrome/Safari aggressively cache dynamic `import('./render_webgpu.js')` modules even across refreshes. After any WebGPU shader or `stream.js` edit, bump the `?v=...` query parameter on both `<script type="module" src="stream.js?v=...">` in `web/index.html` and `import(\`./render_${name}.js?v=...\`)` in `web/stream.js`.

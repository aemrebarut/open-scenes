# Surveillance Audio Design & RTSP Codec Chain

Every scene is heard through the **same physical device that sees it**: a weatherproof outdoor IP surveillance camera's tiny electret microphone, compressed over an RTSP stream. Sound design must be physically grounded and restrained — **no lazy sci-fi gimmicks, no cartoon foley, no radio-chatter clichés**.

## 1. Signal Chain (`web/audio.js`)
- **Auto-on with browser-safe unlock:** `stream.js` calls `audio.arm()` on load (skipped only on `?mute=1` or `?bare=1`). If Chrome/Safari autoplay blocks `AudioContext.resume()`, the button shows `AUDIO READY` and unlocks cleanly on the first click/keypress.
- **Outdoor IP-camera mic + RTSP encoding chain:**
  - `82 Hz` high-pass filter (electret capsule + windscreen roll-off).
  - Subtle `2.15 kHz` electret presence shelf.
  - `6.1 kHz` steep low-pass ceiling (authentic narrow-band RTSP AAC/Opus audio bandwidth).
  - Gentle street-canyon / snow-damped convolution impulse (`dry` dominant, tiny wet send — fresh snow absorbs high frequencies hard).
  - Slow broadcast AGC (`DynamicsCompressorNode`) + ultra-rare `18 ms` PLC packet-loss micro-dips (`~every 40–90 s`, never rhythmic or distracting).
  - Ambient bed: subtle snow-muffled wind + distant town floor + faint 50 Hz mains ballast hum tied live to `s.wall` (drops cleanly when the wall lantern goes out!).

## 2. Real Recordings vs. Procedural Synthesis (Hard-Won Rules)
1. **Real vehicles, footsteps, and outdoor events MUST use real field recordings, never pure synth:**
   - Synthesizing a passing car sounds immediately synthetic. Source a genuine CC0/royalty-free recording (e.g. `bundle/sfx_car_pass.mp3`), trim cleanly to the visual sweep duration, and frame-lock it to the event's `pos` / `env` in `web/events.js`.
   - **CRITICAL — Never time-stretch real broadband recordings with `ffmpeg atempo` (WSOLA)!** Even `atempo=0.74` introduces phasey/metallic warble and granular smearing on tire hiss and engine rumble. Instead, pick a recording whose natural cadence fits, encode at **native `1.0×` speed**, apply only gentle spectral EQ (e.g. `-5.5 dB` high-shelf at `2.2 kHz` for snow damping), and keep the canyon reverb wet send tiny (`<= 0.08` — high wet sends like `0.62` cause comb-filtering and "tin-can/underwater" artifacts).
2. **Mechanical mechanisms (`wall_hangar`, hatches, locks) must NEVER sound caricatured:**
   - Avoid sawtooth hinge creaks, ringing sine-wave latches, and tonal winch whines — they immediately read as cartoon foley.
   - Build short, dry, band-passed noise impulses (`15–60 ms` dead-damped relay click, dull heavy steel door unlatch thud, subtle damped cable friction noise during close).
   - **Check acoustic cross-talk between paired events:** When `wall_hangar` closes (`t = 8.1–11.2 s`) while `louver_interceptor` is soaring above the roof, ANY tonal closing motor/winch sound on the hangar gets misattributed by the viewer's brain as "the drone suddenly changing sound above the roof." Keep closing mechanics quiet, dry, and clearly localized to the wall box.
3. **Flying craft / Coanda airflow onset & spectral balance:**
   - **Onset must match visual exit, not altitude:** If airflow only fades in once the craft rises above the roof, the viewer feels a jarring disconnect while it hovers outside the bay. Start the subtle airflow the exact moment it clears the bay (`t ≈ 1.38 s`), modulate gently with thrust + hover proximity, and taper naturally as it climbs away into open snow.
   - **Trim sub-bass on subtle airflow:** Full-spectrum pink noise sounds like a subwoofer rumble rather than high-velocity ducted air; high-pass/shape out excess bass and keep overall dB restrained (`baseGain ≈ 0.155`).

## 3. Declarative Harness Soundscape Pipeline & Shared 3D Bus (`Scene 03+`)
1. **Declarative `scenes/<scene>/soundscape.json` + `./harness/scene soundscape <scene>`** ([soundscape.py](../harness/stages/soundscape.py)):
   - Builds and masters dry, neutral-distance, seamlessly looping stems into `scenes/<scene>/bundle/` without ever time-stretching broadband audio (`0` `atempo`/WSOLA; native `1.0×` speed + `loudnorm` + `acrossfade` loop closure + automated RMS/peak silence gate).
   - Supports **Public Domain / CC0 real field recordings** (`wikimedia_pd` / `cc0_url`, verified license metadata — best for rain on foliage, wind, mud/gravel, traffic) alongside **ElevenLabs Sound Effects v2** via `FAL_API_KEY` (`fal_elevenlabs_sfx` with `loop: true` — best for bespoke near-future machines like coaxial ducted drones & electric drivetrains).
   - Writes `bundle/soundscape_manifest.json` with duration, RMS/peak dB, license provenance, and 3D acoustics metadata.
2. **Never bake distance, Doppler, or occlusion into stems — compute them live via `web/audio_bus.js`**:
   - `createIpCameraBus(ctx)` provides the unified outdoor IP-camera electret mic + RTSP chain across all scenes (`82 Hz` HPF, `2.15 kHz` presence, `6.1 kHz` ceiling, soft preamp curve, slow broadcast AGC, windscreen gust buffeting, rare `18 ms` PLC micro-dips).
   - `create3DVoice(ctx, dryBus, buffer)` provides per-actor **inverse-square distance attenuation**, **ISO 9613-1 wet-air high-frequency absorption LPF**, **3D SDF obstacle occlusion** (e.g. `-9.9 dB` + `840 Hz` LPF behind stone walls), **true radial Doppler** (`338 / (338 + v_radial)`), and restrained near-mono stereo pan (`±0.34`).
   - Reference implementation: `web/scene03_audio.js` + `scenes/03-forest-house/soundscape.json`.

## 4. Adding Audio to a Legacy `index.html` Scene (`01c` / `02a`)
1. Declare `"audio": "<cue_id>"` and optional `"audio_file": "sfx_<name>.mp3"` on the event in `scenes/<scene>/scene.json`.
2. Store encoded MP3/OGG clips inside `scenes/<scene>/bundle/` (`./harness/scene pull` automatically syncs `*.mp3`, `*.ogg`, `*.wav`, and `dag.py` validates referenced `audio_file` entries).
3. Wire any scene-specific event cue inside `web/audio.js` routed through the shared IP-camera mic + RTSP codec bus so every sound shares the exact same acoustic space.

// web/games/pop/pop_audio.js — 3D spatial dungeon soundscape for the 04-pop-dungeon prototype.
//
// Pure ES module, no build step. Driven by two data files (single source of truth):
//   - scenes/04-pop-dungeon/soundscape.json — stems, gains, acoustics, synth recipe per stem.
//   - scenes/04-pop-dungeon/scene_priors.json (as a WorldPriors) — torch / interactable positions.
//
// Every stem plays from a procedural synth buffer on Day 1 (no MP3 required). When `bundleUrl`
// is given, `unlock()` also tries `<bundleUrl>/<stem.file>` and uses the decoded buffer instead.
// (Off by default so missing stems never produce 404 console errors.)
//
// Spatial frame: WebAudio's panner math only needs a right-handed frame, so world meters
// (Z-up, +X corridor, +Y into the back wall) are passed through unchanged; the listener's
// forward/up come from cameraState { eye, target } with world +Z as the up reference.
//
// Event contract for update(cameraState, playerPose, roomEvents):
//   - playerPose.events: strings ('footstep', 'jump', …) → played at the player's feet.
//     Pass every event emitted since the previous update (sim runs at 120 Hz, render slower).
//   - roomEvents: strings or { type, id } (id = interactable id from scene_priors, e.g.
//     { type: 'gate_open', id: 'gate_01' }) → played at that interactable's solid center.
//   - Event names map 1:1 to soundscape stem ids; unknown names are ignored.
//
// Headless-safe: without an AudioContext (Node tests) every method is a cheap no-op, and
// update() still returns the resolved cue list [{ id, pos }] for HUDs and tests.

const PEAK = 0.89;            // normalized synth peak (gain lives in soundscape.json)
const LOOP_XFADE_S = 0.25;    // tail→head equal-power fold for seamless loops
const TAIL_FADE_S = 0.005;    // de-click fade on one-shot tails
const MUTE_TAU_S = 0.05;

const LOOP_KINDS = new Set(['ambient_bed', 'torch_emitter']);
const SPATIAL_KINDS = new Set(['torch_emitter', 'event']);
const KINDS = new Set([...LOOP_KINDS, ...SPATIAL_KINDS, 'stinger']);

// ───────────────────────────── DSP kit (pure, Float32Array) ─────────────────────────────

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashSeed(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 16777619);
  return h >>> 0;
}

function noise(len, rng) {
  const x = new Float32Array(len);
  for (let i = 0; i < len; i++) x[i] = rng() * 2 - 1;
  return x;
}

/** RBJ biquad (lowpass | highpass | bandpass), in place. */
function biquad(x, sr, type, hz, q = 0.707) {
  const w0 = (2 * Math.PI * Math.min(hz, 0.45 * sr)) / sr;
  const cs = Math.cos(w0), alpha = Math.sin(w0) / (2 * q);
  let b0, b1, b2;
  if (type === 'lowpass') { b0 = (1 - cs) / 2; b1 = 1 - cs; b2 = b0; }
  else if (type === 'highpass') { b0 = (1 + cs) / 2; b1 = -(1 + cs); b2 = b0; }
  else { b0 = alpha; b1 = 0; b2 = -alpha; }
  const a0 = 1 + alpha, a1 = -2 * cs / a0, a2 = (1 - alpha) / a0;
  b0 /= a0; b1 /= a0; b2 /= a0;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const y = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = y;
    x[i] = y;
  }
  return x;
}

/** Multiplies by an attack/exponential-decay envelope starting at `start` seconds (0 before). */
function shape(x, sr, attack, decay, start = 0) {
  for (let i = 0; i < x.length; i++) {
    const t = i / sr - start;
    x[i] *= t < 0 ? 0 : (1 - Math.exp(-t / attack)) * Math.exp(-t / decay);
  }
  return x;
}

/** Filtered, enveloped noise burst — the workhorse for steps, thuds, scrapes and rumbles. */
function burst(len, sr, rng, type, hz, q, attack, decay, start = 0) {
  return shape(biquad(noise(len, rng), sr, type, hz, q), sr, attack, decay, start);
}

/** Adds a decaying sine with an exponential pitch glide f0 → f1 over `glide` seconds. */
function tone(x, sr, { f0, f1 = f0, amp = 1, decay, start = 0, glide = decay * 3 }) {
  let phase = 0;
  for (let i = Math.max(0, Math.round(start * sr)); i < x.length; i++) {
    const t = i / sr - start;
    const f = f0 * Math.pow(f1 / f0, Math.min(t / glide, 1));
    phase += (2 * Math.PI * f) / sr;
    x[i] += amp * Math.sin(phase) * (1 - Math.exp(-t / 0.001)) * Math.exp(-t / decay);
  }
  return x;
}

/** Inharmonic struck-metal partials [[hz, amp, decay], …]. */
function ring(x, sr, partials, start = 0) {
  for (const [f0, amp, decay] of partials) tone(x, sr, { f0, amp, decay, start });
  return x;
}

/** `count` random short noise ticks in [start, end) seconds — crackles, grit, rattles, debris. */
function clicks(len, sr, rng, { count, start = 0, end, decay }) {
  const x = new Float32Array(len);
  const tickLen = Math.ceil(decay * 6 * sr);
  for (let k = 0; k < count; k++) {
    const i0 = Math.floor((start + rng() * (end - start)) * sr);
    const amp = 0.3 + 0.7 * rng();
    for (let j = 0; j < tickLen && i0 + j < len; j++) {
      x[i0 + j] += amp * (rng() * 2 - 1) * Math.exp(-j / (decay * sr));
    }
  }
  return x;
}

function mix(dst, src, gain = 1, start = 0, sr = 1) {
  const off = Math.round(start * sr);
  for (let i = 0; i < src.length && off + i < dst.length; i++) dst[off + i] += src[i] * gain;
  return dst;
}

// ───────────────────────────── Synth recipes ─────────────────────────────
// Each recipe fills a zeroed buffer (`build`); `synthesize` handles loop folding, de-click
// and peak normalization. Recipes may layer other recipes via `synthesize(name, sr)`.

const RECIPES = {
  cavern_air: { seconds: 6, loop: true, build(x, sr, rng) {
    mix(x, biquad(biquad(noise(x.length, rng), sr, 'lowpass', 240), sr, 'lowpass', 240), 4);
    const draft = biquad(noise(x.length, rng), sr, 'bandpass', 700, 0.5);
    for (let i = 0; i < draft.length; i++) draft[i] *= 0.7 + 0.3 * Math.sin((2 * Math.PI * i) / (3 * sr));
    mix(x, draft, 0.35);
  } },
  torch_crackle: { seconds: 4, loop: true, build(x, sr, rng) {
    const n = x.length, end = n / sr;
    mix(x, biquad(noise(n, rng), sr, 'lowpass', 380), 1.2);
    mix(x, biquad(clicks(n, sr, rng, { count: 64, end, decay: 0.0015 }), sr, 'highpass', 1800), 0.5);
    mix(x, biquad(clicks(n, sr, rng, { count: 10, end, decay: 0.006 }), sr, 'bandpass', 700, 1.0), 0.8);
  } },
  stone_step: { seconds: 0.18, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'bandpass', 750, 1.1, 0.0015, 0.03));
    tone(x, sr, { f0: 110, f1: 70, amp: 0.15, decay: 0.035 });
    mix(x, biquad(clicks(x.length, sr, rng, { count: 5, end: 0.05, decay: 0.0008 }), sr, 'highpass', 3000), 0.4);
  } },
  jump_whoosh: { seconds: 0.35, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'bandpass', 1200, 0.8, 0.07, 0.09));
    mix(x, synthesize('stone_step', sr), 0.25);
  } },
  thud_soft: { seconds: 0.3, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'lowpass', 500, 0.7, 0.001, 0.05), 1.5);
    tone(x, sr, { f0: 85, f1: 55, amp: 0.35, decay: 0.06 });
    mix(x, biquad(clicks(x.length, sr, rng, { count: 6, end: 0.08, decay: 0.0008 }), sr, 'highpass', 2500), 0.4);
  } },
  thud_hard: { seconds: 0.6, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'lowpass', 380, 0.9, 0.001, 0.12), 2);
    mix(x, burst(x.length, sr, rng, 'bandpass', 900, 1.0, 0.001, 0.05), 0.6);
    tone(x, sr, { f0: 70, f1: 40, amp: 0.6, decay: 0.14 });
    mix(x, biquad(clicks(x.length, sr, rng, { count: 16, end: 0.25, decay: 0.001 }), sr, 'highpass', 2200), 0.5);
  } },
  hand_slap: { seconds: 0.14, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'bandpass', 1900, 0.9, 0.0005, 0.018));
    mix(x, burst(x.length, sr, rng, 'lowpass', 600, 0.7, 0.001, 0.03), 0.8);
    tone(x, sr, { f0: 220, f1: 160, amp: 0.2, decay: 0.02 });
  } },
  stone_scrape: { seconds: 0.6, build(x, sr, rng) {
    const s = burst(x.length, sr, rng, 'bandpass', 1500, 1.6, 0.06, 0.2);
    for (let i = 0; i < s.length; i++) s[i] *= 0.55 + 0.45 * Math.sin((2 * Math.PI * 11 * i) / sr) ** 2;
    mix(x, s);
    mix(x, synthesize('stone_step', sr), 0.3, 0.42, sr);
  } },
  metal_click: { seconds: 0.4, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'highpass', 4000, 0.7, 0.0003, 0.003));
    ring(x, sr, [[2380, 0.5, 0.06], [3710, 0.35, 0.045], [5230, 0.25, 0.03], [6950, 0.15, 0.02]]);
    tone(x, sr, { f0: 150, f1: 95, amp: 0.4, decay: 0.03 });
    mix(x, burst(x.length, sr, rng, 'lowpass', 700, 0.7, 0.001, 0.03, 0.09), 1.2);
    tone(x, sr, { f0: 120, f1: 80, amp: 0.3, decay: 0.04, start: 0.09 });
  } },
  gate_rumble: { seconds: 1.8, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'lowpass', 95, 5.0, 0.12, 1.4), 3);
    mix(x, burst(x.length, sr, rng, 'bandpass', 260, 2.0, 0.2, 1.0), 0.8);
    const chain = biquad(clicks(x.length, sr, rng, { count: 26, start: 0.05, end: 1.6, decay: 0.0012 }), sr, 'bandpass', 2600, 3.5);
    mix(x, shape(chain, sr, 0.1, 1.2), 0.6);
  } },
  gate_slam: { seconds: 1.1, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'lowpass', 300, 1.0, 0.001, 0.2), 2.5);
    tone(x, sr, { f0: 58, f1: 36, amp: 0.7, decay: 0.22 });
    ring(x, sr, [[420, 0.25, 0.4], [1130, 0.18, 0.3], [1870, 0.12, 0.22], [2950, 0.08, 0.15]]);
    mix(x, biquad(clicks(x.length, sr, rng, { count: 14, start: 0.02, end: 0.35, decay: 0.001 }), sr, 'bandpass', 1500, 1.0), 0.5);
  } },
  tile_rattle: { seconds: 0.5, build(x, sr, rng) {
    mix(x, biquad(clicks(x.length, sr, rng, { count: 18, end: 0.45, decay: 0.004 }), sr, 'bandpass', 850, 2.2), 1.4);
    mix(x, burst(x.length, sr, rng, 'lowpass', 200, 0.7, 0.02, 0.3));
  } },
  tile_fall: { seconds: 0.45, build(x, sr, rng) {
    mix(x, burst(x.length, sr, rng, 'bandpass', 480, 0.7, 0.01, 0.16));
    mix(x, biquad(clicks(x.length, sr, rng, { count: 22, end: 0.35, decay: 0.0008 }), sr, 'highpass', 2000), 0.5);
  } },
  tile_break: { seconds: 1.0, build(x, sr, rng) {
    mix(x, synthesize('thud_hard', sr), 0.9);
    mix(x, biquad(clicks(x.length, sr, rng, { count: 45, start: 0.03, end: 0.7, decay: 0.0015 }), sr, 'bandpass', 1600, 0.9), 0.7);
    mix(x, burst(x.length, sr, rng, 'lowpass', 900, 0.7, 0.002, 0.18));
  } },
  death_sting: { seconds: 1.5, build(x, sr) {
    mix(x, synthesize('thud_hard', sr), 0.7);
    tone(x, sr, { f0: 330, f1: 65, amp: 0.45, decay: 0.7, glide: 1.3 });
    tone(x, sr, { f0: 495, f1: 98, amp: 0.15, decay: 0.5, glide: 1.3 });
  } },
  victory_chime: { seconds: 2.0, build(x, sr) {
    [523.25, 659.25, 783.99, 1046.5].forEach((f0, k) => {
      tone(x, sr, { f0, amp: 0.4, decay: 0.55, start: k * 0.13 });
      tone(x, sr, { f0: 2 * f0, amp: 0.08, decay: 0.3, start: k * 0.13 });
    });
  } },
  stone_hall_ir: { seconds: 2.0, build(x, sr, rng) {
    for (let k = 0; k < 6; k++) x[Math.floor((0.008 + rng() * 0.052) * sr)] += 0.5 + 0.4 * rng();
    mix(x, biquad(shape(noise(x.length, rng), sr, 0.004, 0.42), sr, 'lowpass', 3200), 0.6);
  } },
};

/**
 * Renders a named recipe to a mono Float32Array at `sampleRate`, peak-normalized to PEAK.
 * Deterministic (seeded by name). Loops are exactly `seconds` long and wrap seamlessly.
 */
export function synthesize(name, sampleRate = 48000) {
  const r = RECIPES[name];
  if (!r) throw new Error(`pop_audio: unknown synth recipe "${name}"`);
  const n = Math.round(r.seconds * sampleRate);
  const fold = r.loop ? Math.round(LOOP_XFADE_S * sampleRate) : 0;
  const x = new Float32Array(n + fold);
  r.build(x, sampleRate, mulberry32(hashSeed(name)));

  const out = x.subarray(0, n);
  if (r.loop) {
    // out[n-1] → out[0] becomes the genuinely adjacent pair x[n-1] → x[n].
    for (let i = 0; i < fold; i++) {
      const w = i / fold;
      out[i] = x[i] * Math.sqrt(w) + x[n + i] * Math.sqrt(1 - w);
    }
  } else {
    const f = Math.min(n, Math.round(TAIL_FADE_S * sampleRate));
    for (let i = 0; i < f; i++) out[n - 1 - i] *= i / f;
  }
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(out[i]));
  if (peak > 0) for (let i = 0; i < n; i++) out[i] *= PEAK / peak;
  return out.slice();
}

/** True when `name` is a recipe that produces a seamless loop. */
export const isLoopRecipe = (name) => Boolean(RECIPES[name]?.loop);

// ───────────────────────────── Soundscape validation ─────────────────────────────

const isPos = (v) => typeof v === 'number' && Number.isFinite(v) && v > 0;

/** Validates a parsed soundscape.json. Throws a descriptive Error on violation; returns raw. */
export function validateSoundscape(raw) {
  const check = (cond, msg) => { if (!cond) throw new Error(`soundscape: ${msg}`); };
  check(raw !== null && typeof raw === 'object', 'must be an object');
  check(typeof raw.scene === 'string' && raw.scene.length > 0, '"scene" must be a non-empty string');
  check(isPos(raw.master_gain), '"master_gain" must be > 0');
  if (raw.reverb !== undefined) {
    check(raw.reverb.synth in RECIPES && !isLoopRecipe(raw.reverb.synth), 'reverb.synth must be a one-shot recipe');
    check(raw.reverb.wet >= 0 && raw.reverb.wet <= 1, 'reverb.wet must be in [0, 1]');
  }
  check(Array.isArray(raw.stems) && raw.stems.length > 0, '"stems" must be a non-empty array');
  const ids = new Set();
  for (const s of raw.stems) {
    check(s && typeof s.id === 'string' && s.id.length > 0, 'every stem needs a non-empty id');
    check(!ids.has(s.id), `duplicate stem id "${s.id}"`);
    ids.add(s.id);
    const kind = s.acoustics?.kind;
    check(KINDS.has(kind), `stem "${s.id}": unknown acoustics.kind "${kind}"`);
    check(s.synth in RECIPES, `stem "${s.id}": unknown synth "${s.synth}"`);
    check(isLoopRecipe(s.synth) === LOOP_KINDS.has(kind), `stem "${s.id}": synth loop-ness must match kind "${kind}"`);
    check(isPos(s.gain), `stem "${s.id}": gain must be > 0`);
    if (SPATIAL_KINDS.has(kind)) check(isPos(s.acoustics.d_ref_m), `stem "${s.id}": acoustics.d_ref_m must be > 0`);
    if (s.acoustics.rolloff !== undefined) check(s.acoustics.rolloff >= 0, `stem "${s.id}": rolloff must be >= 0`);
    if (s.rate !== undefined) check(isPos(s.rate), `stem "${s.id}": rate must be > 0`);
    if (s.pitch_jitter !== undefined) check(s.pitch_jitter >= 0 && s.pitch_jitter <= 0.5, `stem "${s.id}": pitch_jitter must be in [0, 0.5]`);
    if (s.file !== undefined) check(/^[\w.-]+$/.test(s.file), `stem "${s.id}": file must be a bare file name`);
  }
  return raw;
}

// ───────────────────────────── Listener mapping ─────────────────────────────

/**
 * Maps cameraState { eye, target } to a WebAudio listener pose in world meters:
 * { position, forward, up, right } (unit, orthonormal, right = forward × up, world +Z up-ref).
 */
export function listenerFromCamera({ eye, target }, out = { position: [0, 0, 0], forward: [0, 1, 0], up: [0, 0, 1], right: [1, 0, 0] }) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz);
  if (fl < 1e-9) { fx = 0; fy = 1; fz = 0; } else { fx /= fl; fy /= fl; fz /= fl; }
  // right = forward × Z
  let rx = fy, ry = -fx;
  const rl = Math.hypot(rx, ry);
  if (rl < 1e-6) { rx = 1; ry = 0; } else { rx /= rl; ry /= rl; }
  out.position[0] = eye[0]; out.position[1] = eye[1]; out.position[2] = eye[2];
  out.forward[0] = fx; out.forward[1] = fy; out.forward[2] = fz;
  out.right[0] = rx; out.right[1] = ry; out.right[2] = 0;
  // up = right × forward
  out.up[0] = ry * fz; out.up[1] = -rx * fz; out.up[2] = rx * fy - ry * fx;
  return out;
}

function setXYZ(obj, key, v) {
  obj[`${key}X`].value = v[0]; obj[`${key}Y`].value = v[1]; obj[`${key}Z`].value = v[2];
}

function placeListener(L, p) {
  if (L.positionX) { setXYZ(L, 'position', p.position); setXYZ(L, 'forward', p.forward); setXYZ(L, 'up', p.up); }
  else { L.setPosition(...p.position); L.setOrientation(...p.forward, ...p.up); }
}

function placePanner(panner, pos) {
  if (panner.positionX) setXYZ(panner, 'position', pos);
  else panner.setPosition(...pos);
}

// ───────────────────────────── Runtime ─────────────────────────────

const center = (min, max) => [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];

/** Interactable id → world position (solid center, else trigger center). */
function interactableAnchors(priors) {
  const anchors = new Map();
  for (const it of priors.interactables) {
    const solid = it.solidId ? priors.getSolidById(it.solidId) : null;
    const box = solid ?? it.triggerBounds;
    if (box) anchors.set(it.id, center(box.min, box.max));
  }
  return anchors;
}

/**
 * @param {object} opts
 * @param {object} opts.priors      WorldPriors (web/engine/priors.js)
 * @param {object} opts.soundscape  parsed scenes/04-pop-dungeon/soundscape.json
 * @param {AudioContext|null} [opts.audioContext]  injected context (not closed on destroy);
 *        when null, one is created on unlock() if the platform has WebAudio.
 * @param {string|URL|null} [opts.bundleUrl]  absolute base URL of real stems (opt-in).
 */
export function createPopAudio({ priors, soundscape, audioContext = null, bundleUrl = null }) {
  if (!priors) throw new Error('pop_audio: priors is required');
  validateSoundscape(soundscape);

  const stemById = new Map(soundscape.stems.map((s) => [s.id, s]));
  const anchors = interactableAnchors(priors);
  const listener = listenerFromCamera({ eye: [0, 0, 0], target: [0, 1, 0] });
  const cues = [];

  let ctx = audioContext;
  const ownsCtx = !audioContext;
  let graph = null;          // { master, mix, buffers, loops }
  let graphReady = null;     // Promise<void> — built exactly once
  let muted = false;
  let destroyed = false;

  const masterLevel = () => (muted ? 0 : soundscape.master_gain);

  function makePanner(stem, pos) {
    const p = ctx.createPanner();
    p.panningModel = 'HRTF';
    p.distanceModel = 'inverse';
    p.refDistance = stem.acoustics.d_ref_m;
    p.rolloffFactor = stem.acoustics.rolloff ?? 1;
    p.maxDistance = 1000;
    placePanner(p, pos);
    return p;
  }

  /** source → gain → [panner] → mix. Returns the started source. */
  function voice(stem, pos, { loop = false, offset = 0 } = {}) {
    const src = ctx.createBufferSource();
    src.buffer = graph.buffers.get(stem.id);
    src.loop = loop;
    const jitter = stem.pitch_jitter ?? 0;
    src.playbackRate.value = (stem.rate ?? 1) * (1 + (Math.random() * 2 - 1) * jitter);
    const g = ctx.createGain();
    g.gain.value = stem.gain;
    const panner = pos ? makePanner(stem, pos) : null;
    src.connect(g);
    (panner ? g.connect(panner) : g).connect(graph.mix);
    if (!loop) src.onended = () => { src.disconnect(); g.disconnect(); panner?.disconnect(); };
    src.start(0, offset);
    return src;
  }

  async function loadStem(stem, buffers) {
    try {
      const res = await fetch(new URL(stem.file, bundleUrl));
      if (!res.ok) return;
      buffers.set(stem.id, await ctx.decodeAudioData(await res.arrayBuffer()));
    } catch { /* keep the procedural buffer */ }
  }

  function toBuffer(data) {
    const b = ctx.createBuffer(1, data.length, ctx.sampleRate);
    b.getChannelData(0).set(data);
    return b;
  }

  async function buildGraph() {
    const sr = ctx.sampleRate;
    const byRecipe = new Map();
    const synthBuffer = (name) => {
      if (!byRecipe.has(name)) byRecipe.set(name, toBuffer(synthesize(name, sr)));
      return byRecipe.get(name);
    };
    const buffers = new Map(soundscape.stems.map((s) => [s.id, synthBuffer(s.synth)]));
    if (bundleUrl) await Promise.all(soundscape.stems.filter((s) => s.file).map((s) => loadStem(s, buffers)));
    if (destroyed) return;

    // Safety limiter: stacked impacts (slam + break + land) must never clip.
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -3;
    limiter.knee.value = 0;
    limiter.ratio.value = 20;
    limiter.attack.value = 0.002;
    limiter.release.value = 0.2;
    limiter.connect(ctx.destination);
    const master = ctx.createGain();
    master.gain.value = masterLevel();
    master.connect(limiter);
    const mixBus = ctx.createGain();
    mixBus.connect(master);
    if (soundscape.reverb) {
      const send = ctx.createGain();
      send.gain.value = soundscape.reverb.wet;
      const conv = ctx.createConvolver();
      conv.buffer = synthBuffer(soundscape.reverb.synth);
      mixBus.connect(send).connect(conv).connect(master);
    }
    graph = { master, mix: mixBus, buffers, loops: [] };
    placeListener(ctx.listener, listener);

    for (const stem of soundscape.stems) {
      const kind = stem.acoustics.kind;
      const dur = buffers.get(stem.id).duration;
      if (kind === 'ambient_bed') graph.loops.push(voice(stem, null, { loop: true }));
      if (kind === 'torch_emitter') {
        for (const torch of priors.torches) graph.loops.push(voice(stem, torch.pos, { loop: true, offset: Math.random() * dur }));
      }
    }
  }

  function addCue(type, id, pose) {
    const stem = stemById.get(type);
    if (!stem || LOOP_KINDS.has(stem.acoustics.kind)) return;
    let pos = null;
    if (stem.acoustics.kind === 'event') {
      pos = (id && anchors.get(id)) || (pose ? [pose.x, pose.y, pose.z] : listener.position.slice());
    }
    cues.push({ id: type, pos });
  }

  return {
    /** Call from the first user gesture. Resolves true once audio is live, false when headless. */
    unlock() {
      if (destroyed) return Promise.resolve(false);
      if (!ctx) {
        const AC = globalThis.AudioContext ?? globalThis.webkitAudioContext;
        if (!AC) return Promise.resolve(false);
        ctx = new AC();
      }
      const resumed = ctx.state === 'suspended' ? ctx.resume() : Promise.resolve();
      graphReady ??= buildGraph();
      return Promise.all([resumed, graphReady]).then(() => !destroyed && graph !== null);
    },

    setMuted(value) {
      muted = Boolean(value);
      if (graph) graph.master.gain.setTargetAtTime(masterLevel(), ctx.currentTime, MUTE_TAU_S);
    },

    isMuted: () => muted,

    /** Per-frame: listener ← camera, dispatch player + room events. Returns [{ id, pos }]. */
    update(cameraState, playerPose, roomEvents) {
      cues.length = 0;
      if (destroyed) return cues;
      if (cameraState) listenerFromCamera(cameraState, listener);
      if (playerPose?.events) for (const e of playerPose.events) addCue(e, null, playerPose);
      if (roomEvents) {
        for (const e of roomEvents) {
          if (typeof e === 'string') addCue(e, null, playerPose);
          else if (e) addCue(e.type, e.id, playerPose);
        }
      }
      if (graph) {
        placeListener(ctx.listener, listener);
        if (!muted) for (const c of cues) voice(stemById.get(c.id), c.pos);
      }
      return cues;
    },

    destroy() {
      if (destroyed) return;
      destroyed = true;
      if (graph) {
        for (const src of graph.loops) { try { src.stop(); } catch { /* already stopped */ } }
        graph.master.disconnect();
        graph = null;
      }
      if (ctx && ownsCtx) ctx.close?.();
    },
  };
}

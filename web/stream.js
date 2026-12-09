// The stream: one locked-off frame, composited in linear light from a scene bundle, driven by the real clock.
//   picture = (base + wall * I_wall + far * I_far + active events), through moving fog, then through a camera.
// Everything that changes is a function of (seed, UTC time) plus any cued events, so every viewer sees the same moment.
// Event scheduling, overlapping evaluation, and clue hooks live in web/events.js.
import { createEventDirector } from './events.js?v=20261205d';
import { createAudioEngine } from './audio.js?v=20261208c';
import { mountChannelBar } from './channels.js?v=20261205a';
import { createInterceptorGuidedSim } from './scene01c_interceptor_sim.js?v=20261205g';
import { createLaundryCarrierSim, CARRIER_GROUND_FRAME } from './scene02a_carrier_sim.js?v=20261207a';
import { createHotspotSystem } from './hotspots.js?v=20261207s';
import { createTouchPan } from './touch_pan.js?v=20261207r';

const SCENE = new URLSearchParams(location.search).get('scene') ?? '01c-dusk-corner';
const DIR = `scenes/${SCENE}/bundle/`;
const SEED = 1301;

// ---------------------------------------------------------------- deterministic wind integral (same on every machine)
const hash = (n) => { let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b); x ^= x >>> 13; x = Math.imul(x, 0xc2b2ae35); x ^= x >>> 16; return (x >>> 0) / 4294967296; };
const h2 = (a, b) => hash(Math.imul(a | 0, 73856093) ^ Math.imul(b | 0, 19349663) ^ SEED);

// How far the wind has carried the air since UTC midnight: the wind speed fbm(t / 23, 10), summed exactly over time.
// The fog and the snow move by this. (Position must be the sum of speed; time * speed jumps whenever the speed changes.)
const sums = new Map();
const span = (a, b, s, c) => {                                    // integral of vnoise(t * s, c) for t from a to b
  const i0 = Math.floor(a * s); let p = sums.get(c); if (!p || p.i0 !== i0) sums.set(c, p = { i0, at: [0] });
  const upto = (x) => {                                           // from cell i0 to x; whole cells are kept, the last part is exact
    const i = Math.floor(x), f = x - i, n = i - i0;
    while (p.at.length <= n) { const k = i0 + p.at.length - 1; p.at.push(p.at.at(-1) + (h2(k, c) + h2(k + 1, c)) / 2); }
    return p.at[n] + h2(i, c) * f + (h2(i + 1, c) - h2(i, c)) * (f * f * f - f * f * f * f / 2);
  };
  return (upto(b * s) - upto(a * s)) / s;
};
// The air the snow falls through (render_webgpu.js, SNOW). The wind blows across the street and a little toward the
// camera, between a breath and a stiff breeze; the air's place is its speed summed over time, wrapped to the snow's box.
const AIR = { dir: [0.94, 0, -0.34], calm: 0.25, gust: 2.0, fall: 1.1, box: [36, 22, 36], shutter: 1 / 50 };   // 1/50 s: what a camera uses under 50 Hz mains lighting
const wrap = (x, m) => ((x % m) + m) % m;
export function air(t, wind, extra = 0) {   // extra: metres of wind path added by hand (the debug panel's gusts)
  const day = wrap(t, 86400), gone = AIR.calm * day + AIR.gust * (windPath(t) + extra), speed = AIR.calm + AIR.gust * wind;
  return { offset: [wrap(AIR.dir[0] * gone, AIR.box[0]), wrap(-AIR.fall * day, AIR.box[1]), wrap(AIR.dir[2] * gone, AIR.box[2])],
    clock: wrap(day, 512), time: t, wind: AIR.dir.map((d) => d * speed), shutter: AIR.shutter,
    // The fog's three scales: carried by the same wind, the finer a little faster and each rising or sinking slowly,
    // wrapped at the 512 m after which the fog's noise repeats.
    fog: [0, 1, 2].map((k) => [wrap(AIR.dir[0] * gone * (1 + 0.22 * k), 512), wrap((0.05 - 0.04 * k) * day, 512), wrap(AIR.dir[2] * gone * (1 + 0.22 * k), 512)]) };
}
export function windPath(t) {
  const a = Math.floor(t / 86400) * 86400;
  return 0.5 * span(a, t, 1 / 23, 10) + 0.3 * span(a, t, 2.13 / 23, 11) + 0.2 * span(a, t, 4.71 / 23, 12);
}

// ---------------------------------------------------------------- setup
const view = {
  split: 0, noise: 1, snow: 0.4, rain: 0, fog: 1, at: null, wall: null, freeze: 0, far: null, alley: null, wind: null, printage: null,
  iso: null, chroma: 1, rowNoise: 1, pedestal: 1, sharp: 0, sat: null, comp: 0, camfps: 0, neon: 'auto', awning: 'trusses',
  ipStream: true, mtfBlur: 0.60, glare: 1.0, tempNoise: 0.45, autoExp: 1.0, mountShake: 1.0,
};
const params = new URLSearchParams(location.search);
const isLocalDev = location.hostname === '127.0.0.1' || location.hostname === 'localhost';
const useServerApi = params.get('server') === '1' || (isLocalDev && params.get('server') !== '0');
const FETCH_CACHE = isLocalDev ? 'no-store' : 'default';

const imageUrl = async (url) => createImageBitmap(await (await fetch(url, { cache: FETCH_CACHE })).blob(), { colorSpaceConversion: 'none' });
const dataImageUrl = async (url) => createImageBitmap(await (await fetch(url, { cache: FETCH_CACHE })).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
const image = (file) => imageUrl(DIR + file);
const dataImage = (file) => dataImageUrl(DIR + file);
const baseFile = params.get('base') || 'base.jpg';
const fetchBundle = async () => {
  // Production static hosts run 100% client-isolated worlds (every browser gets its own live instance, zero shared server state).
  if (useServerApi) {
    try {
      const r = await fetch(`/api/scene/${encodeURIComponent(SCENE)}/bootstrap`, { cache: 'no-store' });
      if (r.ok) return await r.json();
    } catch {}
  }
  return await (await fetch(DIR + 'bundle.json', { cache: FETCH_CACHE })).json();
};
const [base, wall, far, depth, plate, bundle] = await Promise.all([
  image(baseFile), image('light_wall.jpg'), image('light_far.jpg'), image('depth.png'), image('plate.jpg'),
  fetchBundle(),
]);
const serverDir = bundle.server_director ?? null;
const serverMode = !!serverDir?.enabled;
const debugEnabled = serverMode ? !!serverDir.debug_enabled : true;
// Apply scene-level defaults (e.g. dry night scenes with snow=0, lighter fog, 60 Hz mains shutter) before URL overrides.
const sceneDefaults = bundle.stream?.defaults ?? {};
const isNightDry = (bundle.stream?.camera?.night_cmos ?? 0) > 0.1;
const ipProfile = {
  camfps: bundle.stream?.camera?.ip_fps ?? (isNightDry ? 30 : 25),
  shutter: bundle.stream?.camera?.ip_shutter ?? (isNightDry ? 30 : 50),
  mtfBlur: bundle.stream?.camera?.mtf_blur ?? (isNightDry ? 0.58 : 0.62),
  glare: bundle.stream?.camera?.glare ?? 1.0,
  tempNoise: bundle.stream?.camera?.temp_noise ?? (isNightDry ? 0.55 : 0.50),
  veilLift: bundle.stream?.camera?.veil_lift ?? (isNightDry ? 0.0056 : 0.0022),
  autoExp: 1.0,
  mountShake: 1.0,
  barrelK: bundle.stream?.camera?.barrel_k ?? (isNightDry ? 0.0085 : 0.0095),
};
const isMobileStream = /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent || '')
  || (window.matchMedia?.('(pointer: coarse)')?.matches && window.innerWidth <= 900);
const wantIpDefault = params.has('ip')
  ? (params.get('ip') !== '0')
  : (params.has('camRealism') ? (params.get('camRealism') !== '0') : isMobileStream);
const camDefaults = {
  iso: bundle.stream?.camera?.iso ?? 1.0,
  chroma: 1.0,
  rowNoise: 1.0,
  pedestal: 1.0,
  sharp: 0.0,
  sat: bundle.stream?.camera?.sat ?? 1.0,
  comp: 0.0,
  camfps: ipProfile.camfps,
  mtfBlur: ipProfile.mtfBlur,
  glare: ipProfile.glare,
  tempNoise: ipProfile.tempNoise,
  autoExp: ipProfile.autoExp,
  mountShake: ipProfile.mountShake,
};
view.setIpStream = (on) => {
  view.ipStream = !!on;
  if (view.ipStream) {
    view.camfps = ipProfile.camfps;
    view.mtfBlur = ipProfile.mtfBlur;
    view.glare = ipProfile.glare;
    view.tempNoise = ipProfile.tempNoise;
    view.autoExp = ipProfile.autoExp;
    view.mountShake = ipProfile.mountShake;
    AIR.shutter = 1 / ipProfile.shutter;
  } else {
    view.camfps = 0;
    view.mtfBlur = 0;
    view.glare = 0;
    view.tempNoise = 0;
    view.autoExp = 0;
    view.mountShake = 0;
    AIR.shutter = 1 / (sceneDefaults.shutter ?? 50);
  }
};
view.iso = camDefaults.iso;
view.sat = camDefaults.sat;
if (sceneDefaults.snow != null) view.snow = sceneDefaults.snow;
if (sceneDefaults.rain != null) view.rain = sceneDefaults.rain;
if (sceneDefaults.fog != null) view.fog = sceneDefaults.fog;
if (sceneDefaults.noise != null) view.noise = sceneDefaults.noise;
if (sceneDefaults.shutter != null) AIR.shutter = 1 / sceneDefaults.shutter;
view.setIpStream(wantIpDefault);
if (params.has('neon')) view.neon = params.get('neon');
if (params.has('awning')) view.awning = params.get('awning');
for (const k of ['split', 'noise', 'snow', 'rain', 'fog', 'at', 'wall', 'freeze', 'far', 'alley', 'wind', 'printage', 'iso', 'chroma', 'rowNoise', 'pedestal', 'sharp', 'sat', 'comp', 'camfps', 'mtfBlur', 'glare', 'tempNoise', 'autoExp', 'mountShake']) {
  if (params.has(k)) view[k] = parseFloat(params.get(k));
}

const events = createEventDirector(bundle, { seed: SEED, serverMode });
if (serverDir?.world_state) events.applyWorldState(serverDir.world_state);
if (params.has('quiet') && params.get('quiet') !== '0') events.setQuiet(true);
// Bind URL scrubbers for any declared light_atlas / actor event (e.g. ?car=0.55 or ?event=headlights:0.55).
for (const spec of events.specs) {
  if (spec.kind !== 'light_atlas' && spec.kind !== 'actor') continue;
  const pName = spec.url_param || spec.id;
  if (params.has(pName)) events.hold(spec.id, parseFloat(params.get(pName)));
  else if (params.has(spec.id)) events.hold(spec.id, parseFloat(params.get(spec.id)));
}
if (params.has('event')) {
  for (const tok of params.get('event').split(',')) {
    const [id, val] = tok.split(':');
    if (id && val != null) events.hold(id, parseFloat(val));
  }
}

// Load ONLY assets declared in the bootstrap bundle in parallel (maximizes HTTP/2 + HTTP/3 throughput on Cloudflare!)
// On production static hosts, non-persistent event actors (.bin, 50-136 MB each) stream JIT on demand so frame #1
// renders in ~2 seconds instead of waiting on 900 MB of unplayed event clips!
const eagerActors = isLocalDev || params.has('at') || params.has('event') || params.has('hold');
const bootActorSpecs = events.specs.filter((e) => e.kind === 'actor' && (eagerActors || e.persistent));
const primaryLightSpec = events.specs.find((e) => e.kind === 'light_atlas' && (e.blob_url || e.file)) ?? null;
const gbufParam = params.get('gbuf'), gbufFile = gbufParam === 'none' ? null : (gbufParam || bundle.gbuffer?.file || null);
const [
  event, actorBins, actorTex,
  alley, washAtlas, washMask, puddleMask,
  rtAlbedo, rtMat, rtSdf, rtDepth16, rtIntGbuf,
  wind, cableStrips, fix, gbuffer,
] = await Promise.all([
  primaryLightSpec
    ? (primaryLightSpec.blob_url ? imageUrl(primaryLightSpec.blob_url) : image(primaryLightSpec.file))
    : createImageBitmap(new ImageData(1, 1)),
  Promise.all(
    bootActorSpecs.filter((e) => (e.blob_url || e.file)).map(async (e) => {
      try {
        const res = await fetch(e.blob_url || (DIR + e.file), { cache: FETCH_CACHE });
        if (!res.ok) return null;
        return [e.id, await res.arrayBuffer()];
      } catch {
        return null;
      }
    }),
  ).then((rows) => Object.fromEntries(rows.filter(Boolean))),
  Promise.all(
    bootActorSpecs.filter((e) => (e.textures_signed || e.textures)).map(async (e) => {
      const t = e.textures_signed || e.textures;
      const isSigned = !!e.textures_signed;
      const entries = await Promise.all(
        Object.entries(t).filter(([, f]) => !!f).map(async ([k, f]) => {
          const u = isSigned ? f : (DIR + f);
          return [k, await (SCENE === '01c-dusk-corner' ? imageUrl(u) : dataImageUrl(u))];
        }),
      );
      return [e.id, Object.fromEntries(entries)];
    }),
  ).then(Object.fromEntries),
  bundle.has_alley ? image('light_alley.jpg') : null,
  bundle.washers?.atlas ? image(bundle.washers.atlas) : null,
  bundle.washers?.mask ? dataImage(bundle.washers.mask) : null,
  bundle.puddle?.mask ? dataImage(bundle.puddle.mask) : null,
  bundle.relight?.albedo ? dataImage(bundle.relight.albedo) : null,
  bundle.relight?.material ? dataImage(bundle.relight.material) : null,
  bundle.relight?.sdf ? dataImage(bundle.relight.sdf) : null,
  bundle.relight?.depth16 ? dataImage(bundle.relight.depth16) : null,
  bundle.relight?.interior_gbuf ? dataImage(bundle.relight.interior_gbuf) : null,
  bundle.wind ? image(bundle.wind.file) : null,
  bundle.cables?.strips ? image(bundle.cables.strips.file) : null,
  bundle.off_fix ? image(bundle.off_fix.file) : null,
  gbufFile ? (SCENE === '01c-dusk-corner' ? image(gbufFile) : dataImage(gbufFile)) : null,
]);
if (bundle.wind) AIR.dir = bundle.wind.dir;
if (params.has('shutter')) AIR.shutter = 1 / parseFloat(params.get('shutter'));

// WebGPU first, WebGL2 if it is missing or does not come up. ?gpu=webgl2 or ?gpu=webgpu holds it to one (tests).
let canvas = document.getElementById('stream'), renderer = null;
const want = params.get('gpu'), order = want === 'webgl2' || want === 'webgpu' ? [want] : ['webgpu', 'webgl2'];
for (const name of order) {
  try {
    const layers = name === 'webgl2' && bundle.cables ? Object.fromEntries(await Promise.all([['base', 'base.jpg'], ['wall', 'light_wall.jpg'], ['far', 'light_far.jpg']].map(async ([k, f]) => [k, await image('with_cables/' + f)]))) : { base, wall, far };
    renderer = await (await import(`./render_${name}.js?v=20261208b`)).init(canvas, { ...layers, alley, washAtlas, washMask, puddleMask, rtAlbedo, rtMat, rtSdf, rtDepth16, rtIntGbuf, depth, plate, event, wind, fix, cables: cableStrips, gbuffer, actors: actorBins, actorTex }, bundle);
    document.body.dataset.renderer = name; break;
  } catch (e) {
    console.warn(`${name} did not start: ${e.message}`);
    const fresh = canvas.cloneNode(); canvas.replaceWith(fresh); canvas = fresh;
  }
}
if (!renderer) { document.body.dataset.state = 'unsupported'; throw new Error(`cannot draw: ${order.join(' and ')} did not start`); }
const plateW = plate.width, plateH = plate.height;

// Lazy JIT actor mounting on static production hosts: keeps initial cold-load ~25-60 MB (~2s) instead of 900 MB!
const lazyActorInFlight = new Map();
function ensureActorMounted(id) {
  if (!renderer?.mountActor || renderer.hasActor?.(id)) return Promise.resolve(true);
  const spec = events.get(id);
  if (!spec || spec.kind !== 'actor' || !(spec.blob_url || spec.file)) return Promise.resolve(false);
  let p = lazyActorInFlight.get(id);
  if (!p) {
    p = (async () => {
      const url = spec.blob_url || (DIR + spec.file);
      const t = spec.textures_signed || spec.textures;
      const isSigned = !!spec.textures_signed;
      const [ab, tEntries] = await Promise.all([
        fetch(url, { cache: FETCH_CACHE }).then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
          return r.arrayBuffer();
        }),
        t ? Promise.all(Object.entries(t).filter(([, f]) => !!f).map(async ([k, f]) => {
          const u = isSigned ? f : (DIR + f);
          return [k, await (SCENE === '01c-dusk-corner' ? imageUrl(u) : dataImageUrl(u))];
        })) : Promise.resolve([]),
      ]);
      await renderer.mountActor(id, ab, Object.fromEntries(tEntries), spec);
      forceNextRender = true;
      // Keep reactive calm->hasty Aunt clips hot in GPU memory whenever Aunt or Interceptor mounts!
      if (!eagerActors && SCENE === '01c-dusk-corner') {
        if (id === 'aunt_seedance_hybrid') ensureActorMounted('aunt_swing_brisk');
        else if (id === 'aunt_seedance_return') ensureActorMounted('aunt_swing_brisk_return');
        else if (id === 'louver_interceptor') {
          ensureActorMounted('aunt_swing_brisk');
          ensureActorMounted('aunt_swing_brisk_return');
        }
      }
      return true;
    })().catch((err) => { console.warn('Lazy actor load failed:', id, err); return false; })
      .finally(() => lazyActorInFlight.delete(id));
    lazyActorInFlight.set(id, p);
  }
  return p;
}
if (!eagerActors && !serverMode) {
  const rawFire = events.fire.bind(events);
  const rawHold = events.hold.bind(events);
  const rawFireEntityNext = events.fireEntityNext.bind(events);
  events.fire = (id, opts = {}) => {
    const sp = events.get(id);
    if (sp?.kind === 'actor' && (sp.blob_url || sp.file) && !renderer.hasActor?.(id)) {
      if (id === 'aunt_seedance_hybrid') ensureActorMounted('aunt_swing_brisk');
      else if (id === 'aunt_seedance_return') ensureActorMounted('aunt_swing_brisk_return');
      ensureActorMounted(id).then((ok) => {
        if (!ok) return;
        const freshOpts = { ...opts };
        if (freshOpts.at != null && Math.abs((Date.now() / 1000) - freshOpts.at) < 30) freshOpts.at = Date.now() / 1000;
        rawFire(id, freshOpts);
        forceNextRender = true;
      });
      return true;
    }
    return rawFire(id, opts);
  };
  events.fireEntityNext = (entityId, opts = {}) => {
    const nextId = events.resolveEntityNext?.(entityId);
    const sp = nextId ? events.get(nextId) : null;
    if (nextId === 'aunt_seedance_hybrid') ensureActorMounted('aunt_swing_brisk');
    else if (nextId === 'aunt_seedance_return') ensureActorMounted('aunt_swing_brisk_return');
    if (sp?.kind === 'actor' && (sp.blob_url || sp.file) && !renderer.hasActor?.(nextId)) {
      ensureActorMounted(nextId).then((ok) => {
        if (!ok) return;
        const freshOpts = { ...opts };
        if (freshOpts.at != null && Math.abs((Date.now() / 1000) - freshOpts.at) < 30) freshOpts.at = Date.now() / 1000;
        rawFireEntityNext(entityId, freshOpts);
        forceNextRender = true;
      });
      return nextId;
    }
    return rawFireEntityNext(entityId, opts);
  };
  events.hold = (id, u) => {
    const sp = events.get(id);
    if (u != null && sp?.kind === 'actor' && (sp.blob_url || sp.file) && !renderer.hasActor?.(id)) {
      ensureActorMounted(id).then((ok) => { if (ok) { rawHold(id, u); forceNextRender = true; } });
      return;
    }
    rawHold(id, u);
  };
}

// 02A Guided Autonomous Carrier Vehicle (init BEFORE puddleMask.close() so per-wheel puddle contact samples the exact mask!)
const hasGuidedCarrier = SCENE === '02a-night-laundry' && !!bundle.events?.alley_courier;
const carrierSim = hasGuidedCarrier ? createLaundryCarrierSim({ bundle, puddleMaskBitmap: puddleMask }) : null;
if (hasGuidedCarrier && renderer.mountCarrierHmesh) {
  fetch(DIR + 'carrier_agv_guided.hmesh', { cache: FETCH_CACHE })
    .then((r) => (r.ok ? r.arrayBuffer() : null))
    .then((ab) => { if (ab) renderer.mountCarrierHmesh(ab); })
    .catch((err) => console.warn('Carrier HMESH load skipped:', err));
  if (renderer.mountCarrierPbr) {
    Promise.all([
      fetch(DIR + 'carrier_agv_guided_albedo.jpg', { cache: FETCH_CACHE }).then((r) => r.blob()).then((b) => createImageBitmap(b)),
      fetch(DIR + 'carrier_agv_guided_normal.png', { cache: FETCH_CACHE }).then((r) => r.blob()).then((b) => createImageBitmap(b)),
      fetch(DIR + 'carrier_agv_guided_orm.png', { cache: FETCH_CACHE }).then((r) => r.blob()).then((b) => createImageBitmap(b)),
    ])
      .then(([alb, nrm, orm]) => {
        renderer.mountCarrierPbr(alb, nrm, orm);
        try { alb.close(); nrm.close(); orm.close(); } catch {}
      })
      .catch((err) => console.warn('Carrier MARSO PBR atlas load skipped:', err));
  }
}
// Release decoded CPU/IOSurface ImageBitmaps immediately now that GPU textures are uploaded (keep rtDepth16/depth until CPU depthF32 reads them below!)
for (const bmp of [base, wall, far, plate, event, alley, washAtlas, washMask, puddleMask, rtAlbedo, rtMat, rtSdf, rtIntGbuf, wind, cableStrips, fix, gbuffer]) {
  try { if (bmp && typeof bmp.close === 'function') bmp.close(); } catch {}
}
if (actorTex) {
  for (const bmps of Object.values(actorTex)) {
    if (Array.isArray(bmps)) for (const b of bmps) try { b?.close?.(); } catch {}
    else if (bmps && typeof bmps === 'object') for (const b of Object.values(bmps)) try { b?.close?.(); } catch {}
  }
}
document.body.dataset.state = 'live';
const isEmbedded = params.get('embed') === '1' && window.parent && window.parent !== window;
if (params.has('bare')) document.body.classList.add('bare');
if (isEmbedded) document.body.classList.add('embedded');
const streamMeta = bundle.stream ?? {};
const tapCode = streamMeta.tap_code || (SCENE.split('-')[0] || '01').toUpperCase();
const nameEl = document.getElementById('name');
if (nameEl) nameEl.textContent = `TAP ${tapCode}`;
let dbg = null;
let hotspotSys = null;
let touchPan = null;
let streamDestroyed = false, streamRafId = 0;
const teardownStream = () => {
  if (streamDestroyed) return;
  streamDestroyed = true;
  if (streamRafId) cancelAnimationFrame(streamRafId);
  try { touchPan?.destroy?.(); } catch {}
  try { hotspotSys?.destroy?.(); } catch {}
  try { renderer?.destroy?.(); } catch {}
};
if (!isEmbedded) {
  mountChannelBar({
    container: document.getElementById('ch-slot'),
    activeId: SCENE,
    isDebugOpen: () => !!(dbg && dbg.isOpen && dbg.isOpen()),
    onBeforeSwitch: teardownStream,
  });
}
// Sync CAM | HD bottom-bar toggle & OSD visibility with view.ipStream
const btnViewCam = document.getElementById('btn-view-cam');
const btnViewHd = document.getElementById('btn-view-hd');
const origSetIpStream = view.setIpStream;
function syncViewModeUI() {
  const isIp = !!view.ipStream;
  document.body.classList.toggle('hd-mode', !isIp);
  if (btnViewCam) btnViewCam.classList.toggle('on', isIp);
  if (btnViewHd) btnViewHd.classList.toggle('on', !isIp);
}
view.setIpStream = (on) => {
  origSetIpStream(on);
  syncViewModeUI();
};
if (btnViewCam) btnViewCam.addEventListener('click', (e) => { e.stopPropagation(); view.setIpStream(true); });
if (btnViewHd) btnViewHd.addEventListener('click', (e) => { e.stopPropagation(); view.setIpStream(false); });
syncViewModeUI();

// Lightweight live FPS indicator right in the 28px bar (matches TAP 03H!) + parent shell telemetry sync
let lastBarFpsText = '-- FPS';
{
  const barFpsEl = document.getElementById('bar-fps');
  let fCnt = 0, fT0 = performance.now();
  const tickBarFps = () => {
    if (streamDestroyed) return;
    fCnt++;
    const nowMs = performance.now();
    if (nowMs - fT0 >= 500) {
      const disp = (fCnt * 1000 / (nowMs - fT0)).toFixed(1);
      lastBarFpsText = view.camfps > 0 ? `${Math.round(view.camfps)}p · ${disp} FPS` : `${disp} FPS`;
      if (barFpsEl) barFpsEl.textContent = lastBarFpsText;
      if (isEmbedded) {
        try {
          window.parent.postMessage({
            type: 'is:telemetry',
            rf: document.getElementById('rf')?.textContent || '',
            rate: document.getElementById('rate')?.textContent || '',
            fps: lastBarFpsText,
            ipStream: !!view.ipStream,
            audioState: audio?.state?.() || 'off',
            debugOpen: !!(dbg && dbg.isOpen && dbg.isOpen()),
          }, '*');
        } catch {}
      }
      fCnt = 0; fT0 = nowMs;
    }
    requestAnimationFrame(tickBarFps);
  };
  requestAnimationFrame(tickBarFps);
}
let osdCamText = streamMeta.osd_cam || (SCENE === '01c-dusk-corner'
  ? 'CAM-04  PLAZA SUR'
  : `CAM-${tapCode}  ${SCENE.replace(/^[^-]+-/, '').replace(/-/g, ' ').toUpperCase()}`);
if (streamMeta.rtsp) {
  document.getElementById('rtsp').textContent = streamMeta.rtsp;
} else if (SCENE !== '01c-dusk-corner') {
  document.getElementById('rtsp').textContent = `rtsp://10.41.18.204:554/${SCENE}`;
}
const tzOffsetMs = (streamMeta.tz_offset_h ?? 1) * 3600 * 1000;
// Authentic 1-bit municipal IP-camera firmware bitmap OSD renderer (1px black outline + un-antialiased glyph mask,
// displayed at ~1.4x CSS scale with pixelated upscaling + micro H.265 softness so it contrasts against the Retina bar).
const drawCamOsd = (cv, text) => {
  if (!cv) return;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  const font = '500 10px "SF Mono", "Geist Mono", Menlo, ui-monospace, monospace';
  ctx.font = font;
  const tw = Math.ceil(ctx.measureText(text).width) + 6, th = 14;
  if (cv.width !== tw || cv.height !== th) { cv.width = tw; cv.height = th; }
  ctx.clearRect(0, 0, tw, th);
  ctx.font = font;
  ctx.textBaseline = 'top';
  ctx.fillStyle = '#fff';
  ctx.fillText(text, 2, 2);
  const img = ctx.getImageData(0, 0, tw, th), d = img.data;
  const mask = new Uint8Array(tw * th);
  for (let i = 0; i < tw * th; i++) mask[i] = d[i * 4 + 3] > 92 ? 1 : 0;
  for (let y = 0; y < th; y++) {
    for (let x = 0; x < tw; x++) {
      const idx = y * tw + x, o = idx * 4;
      if (mask[idx]) {
        d[o] = 240; d[o + 1] = 243; d[o + 2] = 248; d[o + 3] = 235;
      } else {
        let nb = 0;
        for (let dy = -1; dy <= 1 && !nb; dy++) for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx >= 0 && nx < tw && ny >= 0 && ny < th && mask[ny * tw + nx]) { nb = 1; break; }
        }
        if (nb) { d[o] = 6; d[o + 1] = 8; d[o + 2] = 12; d[o + 3] = 185; }
        else { d[o + 3] = 0; }
      }
    }
  }
  ctx.putImageData(img, 0, 0);
};
drawCamOsd(document.getElementById('osd-cam'), osdCamText);

// ---------------------------------------------------------------- sound: physical surveillance-mic & RTSP codec audio engine
const soundBtn = document.getElementById('sound');
const syncSoundBtn = (st) => {
  soundBtn.textContent = st === 'on' ? 'AUDIO ON' : st === 'armed' ? 'ENABLE AUDIO' : 'AUDIO OFF';
  soundBtn.classList.toggle('on', st === 'on');
};
const audio = createAudioEngine({ bundleDir: DIR, profile: streamMeta.audio_profile || 'default', serverMode, onStateChange: syncSoundBtn });
// Auto-start audio immediately (falls back seamlessly to one-shot unlock on first touch/keypress if browser autoplay blocks it)
if (!params.has('mute') && !params.has('bare')) audio.arm();

// ---------------------------------------------------------------- interactive 3D moveable ray-traced light + GI demo state
const hasRelight = !!(bundle.relight && rtAlbedo && rtMat && rtSdf);
const rtPresets = bundle.forest ? {
  torch:   { pos: [3.65, -2.02, 13.55], target: [2.6, -2.5, 15.2], isSpot: false, color: [1.0, 0.72, 0.36], intensity: 28, radius: 0.14, coneDeg: 54, penumbra: 0.45, giGain: 1.45, haze: 0.48, standoff: 1.25 },
  porch:   { pos: [3.65, -2.02, 13.55], target: [2.6, -2.5, 15.2], isSpot: false, color: [1.0, 0.72, 0.36], intensity: 28, radius: 0.14, coneDeg: 54, penumbra: 0.45, giGain: 1.45, haze: 0.48, standoff: 1.25 },
  track:   { pos: [-7.2, -1.70, 14.8],  target: [1.5, -2.4, 15.2], isSpot: true,  color: [1.0, 0.90, 0.72], intensity: 88, radius: 0.18, coneDeg: 36, penumbra: 0.45, giGain: 1.35, haze: 0.92, standoff: 1.40 },
  alley:   { pos: [-1.8, -1.10, 8.8],   target: [1.8, -2.2, 14.8], isSpot: true,  color: [0.85, 0.93, 1.0], intensity: 52, radius: 0.12, coneDeg: 34, penumbra: 0.42, giGain: 1.35, haze: 0.75, standoff: 1.30 },
  awning:  { pos: [1.8, -0.85, 12.2],   target: [3.6, -2.1, 15.0], isSpot: false, color: [1.0, 0.68, 0.32], intensity: 34, radius: 0.16, coneDeg: 48, penumbra: 0.48, giGain: 1.45, haze: 0.42, standoff: 1.10 },
  crimson: { pos: [-3.5, -1.25, 10.2],  target: [0.2, -2.1, 14.5], isSpot: false, color: [1.0, 0.22, 0.12], intensity: 32, radius: 0.14, coneDeg: 40, penumbra: 0.40, giGain: 1.55, haze: 0.55, standoff: 1.05 },
  puddle:  { pos: [-4.6, -1.45, 11.4],  target: [-7.5, -2.6, 15.0], isSpot: true, color: [0.76, 0.90, 1.0], intensity: 58, radius: 0.14, coneDeg: 42, penumbra: 0.45, giGain: 1.35, haze: 0.65, standoff: 1.00 },
} : {
  torch:   { pos: [1.55, -0.05, 10.25], target: [2.2, -0.5, 12.2], isSpot: false, color: [1.0, 0.72, 0.42], intensity: 30, radius: 0.16, coneDeg: 38, penumbra: 0.42, giGain: 1.55, haze: 0.35, standoff: 1.35 },
  alley:   { pos: [4.45, 0.45, 10.65],  target: [5.5, -0.35, 16.0], isSpot: true,  color: [0.78, 0.90, 1.0], intensity: 64, radius: 0.12, coneDeg: 38, penumbra: 0.42, giGain: 1.65, haze: 0.85, standoff: 1.20 },
  awning:  { pos: [-0.45, 0.10, 11.95], target: [-0.45, -1.6, 12.5], isSpot: false, color: [1.0, 0.62, 0.24], intensity: 26, radius: 0.18, coneDeg: 52, penumbra: 0.50, giGain: 1.75, haze: 0.30, standoff: 0.90 },
  crimson: { pos: [2.15, -0.65, 11.00], target: [2.9, -0.6, 12.1], isSpot: false, color: [1.0, 0.12, 0.24], intensity: 30, radius: 0.14, coneDeg: 40, penumbra: 0.40, giGain: 1.95, haze: 0.45, standoff: 1.05 },
  puddle:  { pos: [-3.40, -1.05, 10.65], target: [-0.6, -1.55, 11.2], isSpot: true, color: [0.42, 0.86, 1.0], intensity: 42, radius: 0.12, coneDeg: 42, penumbra: 0.45, giGain: 1.55, haze: 0.55, standoff: 1.00 },
};
const rtLight = {
  enabled: hasRelight && params.has('rtlight') && params.get('rtlight') !== '0',
  preset: 'torch',
  pos: [...rtPresets.torch.pos],
  target: [...rtPresets.torch.target],
  dir: [0.3, -0.15, 0.94],
  isSpot: false,
  color: [...rtPresets.torch.color],
  intensity: rtPresets.torch.intensity,
  radius: rtPresets.torch.radius,
  coneDeg: rtPresets.torch.coneDeg,
  penumbra: rtPresets.torch.penumbra,
  giGain: rtPresets.torch.giGain,
  bounce2: 0.85,
  haze: rtPresets.torch.haze,
  standoff: rtPresets.torch.standoff,
  mode: 0, // 0=Full RT, 1=Direct Only, 2=GI Bounce Only
  showGizmo: true,
  orbit: false,
  applyPreset(name) {
    const pr = rtPresets[name];
    if (!pr) return;
    this.preset = name;
    this.enabled = true;
    this.orbit = false;
    this.pos = [...pr.pos];
    this.target = [...pr.target];
    this.isSpot = pr.isSpot;
    this.color = [...pr.color];
    this.intensity = pr.intensity;
    this.radius = pr.radius;
    this.coneDeg = pr.coneDeg;
    this.penumbra = pr.penumbra;
    this.giGain = pr.giGain;
    this.haze = pr.haze;
    this.standoff = pr.standoff;
    this.syncDir();
  },
  syncDir() {
    const dx = this.target[0] - this.pos[0], dy = this.target[1] - this.pos[1], dz = this.target[2] - this.pos[2];
    const l = Math.hypot(dx, dy, dz) || 1;
    this.dir = [dx / l, dy / l, dz / l];
  },
};
rtLight.syncDir();
if (params.has('rtpreset') && rtPresets[params.get('rtpreset')]) rtLight.applyPreset(params.get('rtpreset'));
if (params.has('rtmode')) rtLight.mode = parseInt(params.get('rtmode'), 10) || 0;
if (params.has('rtorbit') && params.get('rtorbit') !== '0') { rtLight.enabled = hasRelight; rtLight.orbit = true; }
window.rtLight = rtLight;

// CPU smooth 16-bit depth reader for butter-smooth, 0.00-px cursor-locked 3D light dragging!
const hasGuidedInterceptor = SCENE === '01c-dusk-corner' && !!bundle.events?.louver_interceptor;
let depthF32 = null, depthCW = 320, depthCH = 180;
if ((hasRelight || hasGuidedInterceptor) && bundle.air) {
  const dc = new OffscreenCanvas(depthCW, depthCH);
  const dctx = dc.getContext('2d', { willReadFrequently: true });
  // Draw exact 16-bit depth16.png if present (nearest downscale preserves RG16 split bytes), else depth.png
  dctx.imageSmoothingEnabled = !rtDepth16;
  dctx.drawImage(rtDepth16 || depth, 0, 0, depthCW, depthCH);
  const raw = dctx.getImageData(0, 0, depthCW, depthCH).data;
  depthF32 = new Float32Array(depthCW * depthCH);
  for (let i = 0; i < depthCW * depthCH; i++) {
    depthF32[i] = rtDepth16
      ? (raw[i * 4] * 256 + raw[i * 4 + 1]) / 65535.0
      : raw[i * 4] / 255.0;
  }
}
try { rtDepth16?.close?.(); } catch {}
try { depth?.close?.(); } catch {}
function screenToPlateUv(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const sx = (clientX - rect.left) / Math.max(1, rect.width);
  const sy = (clientY - rect.top) / Math.max(1, rect.height);
  const ar = rect.width / Math.max(1, rect.height), iar = plateW / plateH;
  let u = sx, v = sy;
  if (ar > iar) v = (v - 0.5) * iar / ar + 0.5;
  else u = (u - 0.5) * ar / iar + 0.5;
  return [u, v, rect];
}
function project3DToClient(p) {
  if (!bundle.air || p[2] <= 0.2) return null;
  const rect = canvas.getBoundingClientRect();
  const ar = rect.width / Math.max(1, rect.height), iar = plateW / plateH;
  const u = 0.5 + bundle.air.fx * p[0] / p[2];
  const v = 0.5 - bundle.air.fy * p[1] / p[2];
  let sx = u, sy = v;
  if (ar > iar) sy = (v - 0.5) * ar / iar + 0.5;
  else sx = (u - 0.5) * iar / ar + 0.5;
  return [rect.left + sx * rect.width, rect.top + sy * rect.height];
}
function sampleNearBilinear(u, v) {
  if (!depthF32) return 0;
  const fx = Math.min(depthCW - 1.001, Math.max(0, u * (depthCW - 1)));
  const fy = Math.min(depthCH - 1.001, Math.max(0, v * (depthCH - 1)));
  const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
  const i00 = y0 * depthCW + x0;
  const a = depthF32[i00] * (1 - tx) + depthF32[i00 + 1] * tx;
  const b = depthF32[i00 + depthCW] * (1 - tx) + depthF32[i00 + depthCW + 1] * tx;
  return a * (1 - ty) + b * ty;
}
function pickRay3D(clientX, clientY) {
  if (!depthF32 || !bundle.air) return null;
  const [u, v] = screenToPlateUv(clientX, clientY);
  if (u < 0.004 || u > 0.996 || v < 0.004 || v > 0.996) return null;
  const fx = bundle.air.fx, fy = bundle.air.fy, nearM = bundle.air.near_m;
  const dx = (u - 0.5) / fx, dy = -(v - 0.5) / fy, dz = 1.0;
  const dLen = Math.hypot(dx, dy, dz);
  const dn = [dx / dLen, dy / dLen, dz / dLen];
  // 5-tap smooth depth footprint so thin edges never jitter during drag
  const rOff = 0.008;
  const nr = (
    sampleNearBilinear(u, v) * 0.40 +
    sampleNearBilinear(u + rOff, v) * 0.15 +
    sampleNearBilinear(u - rOff, v) * 0.15 +
    sampleNearBilinear(u, v + rOff) * 0.15 +
    sampleNearBilinear(u, v - rOff) * 0.15
  );
  const isSky = nr < 0.025;
  const zSurf = isSky ? null : Math.min(24.0, nearM / nr);
  const tSurf = zSurf !== null ? zSurf * dLen : null;
  const pSurf = tSurf !== null ? [dn[0] * tSurf, dn[1] * tSurf, dn[2] * tSurf] : null;
  return { dn, tSurf, pSurf };
}

// Smooth cursor-locked drag state: screen XY locks 0.00 px under cursor, depth eases smoothly across walls/alleys!
let rtDrag = null; // 'move' | 'aim'
let rtDragRay = null;
let rtDragTargetT = null;
let rtDragSmoothT = null;

function updateDragGoal(clientX, clientY, snap = false) {
  const hit = pickRay3D(clientX, clientY);
  if (!hit) return;
  if (rtDrag === 'aim') {
    if (hit.pSurf) {
      rtLight.isSpot = true;
      rtLight.target = [...hit.pSurf];
      rtLight.syncDir();
    }
    return;
  }
  rtDragRay = hit.dn;
  const curT = Math.hypot(rtLight.pos[0], rtLight.pos[1], rtLight.pos[2]) || 11.0;
  const desiredT = hit.tSurf !== null
    ? Math.max(4.5, Math.min(22.0, hit.tSurf - rtLight.standoff))
    : curT;
  rtDragTargetT = desiredT;
  if (snap || rtDragSmoothT === null) rtDragSmoothT = desiredT;
  // Immediate 0.00-px screen-ray lock under cursor!
  rtLight.pos = [rtDragRay[0] * rtDragSmoothT, rtDragRay[1] * rtDragSmoothT, rtDragRay[2] * rtDragSmoothT];
  rtLight.syncDir();
}

canvas.addEventListener('pointerdown', (e) => {
  if (!hasRelight || !rtLight.enabled) return;
  if (e.button !== 0 && e.button !== 2) return;
  rtLight.orbit = false;
  rtDrag = (e.button === 2 || e.shiftKey) ? 'aim' : 'move';
  canvas.setPointerCapture(e.pointerId);
  canvas.style.cursor = 'grabbing';
  // If user grabbed directly near the orb, keep its current depth smoothly; otherwise snap cleanly under cursor!
  const orbPx = project3DToClient(rtLight.pos);
  const nearOrb = orbPx && Math.hypot(e.clientX - orbPx[0], e.clientY - orbPx[1]) < 34;
  rtDragSmoothT = nearOrb ? Math.hypot(rtLight.pos[0], rtLight.pos[1], rtLight.pos[2]) : null;
  updateDragGoal(e.clientX, e.clientY, !nearOrb);
});
canvas.addEventListener('pointermove', (e) => {
  if (!hasRelight || !rtLight.enabled) { canvas.style.cursor = ''; return; }
  if (rtDrag) {
    updateDragGoal(e.clientX, e.clientY, false);
    return;
  }
  const orbPx = project3DToClient(rtLight.pos);
  const nearOrb = orbPx && Math.hypot(e.clientX - orbPx[0], e.clientY - orbPx[1]) < 32;
  canvas.style.cursor = nearOrb ? 'grab' : 'crosshair';
});
const endRtDrag = (e) => {
  if (!rtDrag) return;
  rtDrag = null; rtDragRay = null; rtDragTargetT = null; rtDragSmoothT = null;
  canvas.style.cursor = '';
  try { canvas.releasePointerCapture(e.pointerId); } catch {}
};
canvas.addEventListener('pointerup', endRtDrag);
canvas.addEventListener('pointercancel', endRtDrag);
canvas.addEventListener('contextmenu', (e) => { if (hasRelight && rtLight.enabled) e.preventDefault(); });
canvas.addEventListener('wheel', (e) => {
  if (!hasRelight || !rtLight.enabled) return;
  e.preventDefault();
  const prev = rtLight.standoff;
  rtLight.standoff = Math.max(0.25, Math.min(5.5, rtLight.standoff + Math.sign(e.deltaY) * 0.22));
  const delta = rtLight.standoff - prev;
  // Move strictly along the camera ray through the orb so it stays locked at the exact same screen pixel!
  const l = Math.hypot(rtLight.pos[0], rtLight.pos[1], rtLight.pos[2]) || 1;
  const newL = Math.max(4.5, Math.min(22.0, l - delta));
  rtLight.pos = [rtLight.pos[0] / l * newL, rtLight.pos[1] / l * newL, rtLight.pos[2] / l * newL];
  if (rtDragSmoothT !== null) rtDragSmoothT = newL;
  if (rtDragTargetT !== null) rtDragTargetT = newL;
  rtLight.syncDir();
}, { passive: false });

// ---------------------------------------------------------------- Guided Louver Interceptor + Reactive Hasty Aunt (01c)
const guidedHudSvg = document.getElementById('guided-hud');
const guidedHintTxt = document.getElementById('guided-hint-txt');
const guidedToastEl = document.getElementById('guided-toast');
let guidedToastTimer = 0, guidedRejectMark = null, guidedClickFlashT = 0, guidedClickDirty = false, hoveringHangar = false;

// Exact screen-space UV hit-box for the wall-mounted steel hangar box (actor_wall_hangar.bin bbox u=[0.134..0.170], v=[0.390..0.493] + generous click pad)
const HANGAR_UV = { u0: 0.118, u1: 0.186, v0: 0.372, v1: 0.510 };
const isPointOnHangarBox = (u, v) => (
  u >= HANGAR_UV.u0 && u <= HANGAR_UV.u1 && v >= HANGAR_UV.v0 && v <= HANGAR_UV.v1
);

const sampleDepthZ = (u, v) => {
  if (!depthF32 || !bundle.air) return 1e5;
  const inv = sampleNearBilinear(u, v);
  return inv > 0.006 ? (bundle.air.near_m / inv) : 1e5;
};

const guidedSim = hasGuidedInterceptor
  ? createInterceptorGuidedSim({ bundle, sampleDepthZ })
  : null;

function showGuidedToast(u, v, msg) {
  if (!guidedToastEl) return;
  const rect = canvas.getBoundingClientRect();
  const ar = rect.width / Math.max(1, rect.height), iar = plateW / plateH;
  let sx = u, sy = v;
  if (ar > iar) sy = (v - 0.5) * ar / iar + 0.5;
  else sx = (u - 0.5) * iar / ar + 0.5;
  const px = Math.max(84, Math.min(rect.width - 84, sx * rect.width));
  const py = Math.max(36, Math.min(rect.height - 40, sy * rect.height));
  guidedToastEl.textContent = msg;
  guidedToastEl.style.left = `${(rect.left + px).toFixed(1)}px`;
  guidedToastEl.style.top = `${(rect.top + py).toFixed(1)}px`;
  guidedToastEl.classList.add('show');
  guidedRejectMark = { sx, sy, until: performance.now() + 1650 };
  if (guidedToastTimer) clearTimeout(guidedToastTimer);
  guidedToastTimer = setTimeout(() => guidedToastEl.classList.remove('show'), 1650);
}

function sampleLiveInterceptorPose(u) {
  const metaInt = renderer.getActorMeta?.('louver_interceptor');
  if (!metaInt) return null;
  const fPos = Math.min(metaInt.nFrames - 1.0001, Math.max(0, u * (metaInt.nFrames - 1)));
  const f0 = Math.floor(fPos), f1 = Math.min(metaInt.nFrames - 1, f0 + 1), fr = fPos - f0;
  const o0 = f0 * 16, o1 = f1 * 16, a = metaInt.anchors;
  const curPos = [
    a[o0]     * (1 - fr) + a[o1]     * fr,
    a[o0 + 1] * (1 - fr) + a[o1 + 1] * fr,
    a[o0 + 2] * (1 - fr) + a[o1 + 2] * fr,
  ];
  const curVel = [
    a[o0 + 4] * (1 - fr) + a[o1 + 4] * fr,
    a[o0 + 5] * (1 - fr) + a[o1 + 5] * fr,
    a[o0 + 6] * (1 - fr) + a[o1 + 6] * fr,
  ];
  const curYaw = Math.hypot(curVel[0], curVel[2]) > 0.25 ? Math.atan2(curVel[2], curVel[0]) : 0.174;
  return { curPos, curVel, curYaw };
}

function smoothlyCloseHangarFromU(curU) {
  if (curU == null || curU <= 0.01 || curU >= 0.958) return;
  let uClose;
  if (curU >= 0.667) {
    uClose = Math.min(0.95, Math.max(0.68, curU));
  } else if (curU >= 0.083) {
    uClose = 0.68;
  } else {
    const open01 = Math.min(1, Math.max(0, curU / 0.083));
    uClose = 0.958 + (0.68 - 0.958) * open01;
  }
  const nowS = Date.now() / 1000;
  events.fire('wall_hangar', { at: nowS - uClose * 12.0, source: 'guided_close' });
}

function enterGuidedInterceptor(opts = {}) {
  if (!guidedSim || !renderer?.mountActor) return false;
  if (!opts.keepTour) hotspotSys?.cancelTour?.();
  if (!opts.auto) audio.ensureOn();
  view.freeze = 0; view.at = null;
  const curMode = guidedSim.getMode();
  if (curMode === 'guided' || curMode === 'launching') return true;
  if (curMode === 'exiting' || (curMode === 'docking' && guidedSim.getGuidedState()?.dockStage === 'approach')) {
    const whCur = shown.s?.actors?.find((a) => a.id === 'wall_hangar' && !a.idle);
    const prevU = curMode === 'docking' ? whCur?.u : null;
    guidedSim.resumeGuided();
    if (prevU != null) smoothlyCloseHangarFromU(prevU);
    guidedClickDirty = true;
    return true;
  }
  // Never snap-teleport mid-stow while craft is physically folding/latching inside the closing steel bay!
  if (curMode === 'docking') return false;

  // If scripted louver_interceptor is already airborne, grab smooth live control right from its current 3D pose!
  const sCur = shown.s;
  const liveInt = sCur?.actors?.find((a) => a.id === 'louver_interceptor' && !a.guidedPose && !a.held);
  if (liveInt && liveInt.u > 0.14 && liveInt.u < 0.85) {
    const pose = sampleLiveInterceptorPose(liveInt.u);
    if (pose) {
      events.cancelCue?.('louver_interceptor');
      guidedSim.enter({ fromPos: pose.curPos, fromVel: pose.curVel, fromYaw: pose.curYaw, skipLaunch: true });
      guidedClickDirty = true;
      return true;
    }
  }
  events.cancelCue?.('louver_interceptor');
  const isMob = /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent || '')
    || (window.matchMedia?.('(pointer: coarse)')?.matches && window.innerWidth <= 900);
  if (!eagerActors && !isMob) {
    ensureActorMounted('aunt_swing_brisk');
    ensureActorMounted('aunt_swing_brisk_return');
  }
  if (!eagerActors && !opts._retried && (!renderer.hasActor?.('wall_hangar') || !renderer.hasActor?.('louver_interceptor'))) {
    Promise.all([ensureActorMounted('wall_hangar'), ensureActorMounted('louver_interceptor')])
      .then((ok) => {
        if (!streamDestroyed && !guidedSim.isActive() && ok.every(Boolean)) {
          enterGuidedInterceptor({ ...opts, _retried: true });
        }
      });
    return true;
  }
  const nowS = Date.now() / 1000;
  const whCur = sCur?.actors?.find((a) => a.id === 'wall_hangar' && !a.idle);
  // If wall_hangar is already wide open, keep it smoothly open; otherwise open cleanly from its current angle!
  if (whCur && whCur.u > 0.08 && whCur.u < 0.55) {
    events.fire('wall_hangar', { at: nowS - Math.min(0.25, whCur.u) * 12.0, source: 'guided' });
  } else {
    events.fire('wall_hangar', { at: nowS, source: 'guided' });
  }
  guidedSim.enter({ skipLaunch: false });
  guidedClickDirty = true;
  return true;
}

function exitGuidedInterceptor() {
  if (!guidedSim || !guidedSim.isActive()) return false;
  const m = guidedSim.getMode();
  if (m === 'docking' && guidedSim.getGuidedState()?.dockStage !== 'approach') return false;
  if (m === 'launching') {
    const pose = sampleLiveInterceptorPose((guidedSim.getLaunchElapsed?.() ?? 0) / 13.0);
    if (guidedSim.getLaunchElapsed?.() < 1.35) {
      returnInterceptorToHangar();
      return true;
    }
    guidedSim.exit(pose ? { fromPos: pose.curPos, fromVel: pose.curVel, fromYaw: pose.curYaw } : {});
  } else {
    guidedSim.exit();
  }
  guidedRejectMark = null;
  if (guidedToastEl) guidedToastEl.classList.remove('show');
  guidedClickDirty = true;
  return true;
}

function isInterceptorAirborne() {
  if (!guidedSim) return false;
  if (guidedSim.isActive()) {
    const m = guidedSim.getMode();
    if (m === 'docking') return guidedSim.getGuidedState()?.dockStage !== 'door_close';
    return m === 'guided' || m === 'exiting' || m === 'launching';
  }
  const liveInt = shown.s?.actors?.find((a) => a.id === 'louver_interceptor' && !a.held);
  return !!(liveInt && liveInt.u > 0.12 && liveInt.u < 0.88);
}

function returnInterceptorToHangar() {
  if (!guidedSim) return { accepted: false, reason: 'UNAVAILABLE' };
  audio.ensureOn();
  view.freeze = 0; view.at = null;
  if (guidedSim.isDocking()) return { accepted: true, label: 'RETURNING TO HANGAR' };

  const whCur = shown.s?.actors?.find((a) => a.id === 'wall_hangar' && !a.idle);
  const currentHangarU = whCur ? whCur.u : 0.0;
  const whOpen = !!(whCur && whCur.u > 0.08 && whCur.u < 0.67);

  let res;
  if (guidedSim.isActive()) {
    events.cancelCue?.('louver_interceptor');
    events.cancelCue?.('wall_hangar');
    if (guidedSim.getMode() === 'launching') {
      const pose = sampleLiveInterceptorPose((guidedSim.getLaunchElapsed?.() ?? 0) / 13.0);
      res = guidedSim.returnToHangar({
        ...(pose ? { fromPos: pose.curPos, fromVel: pose.curVel, fromYaw: pose.curYaw } : {}),
        hangarAlreadyOpen: whOpen,
        currentHangarU,
      });
    } else {
      res = guidedSim.returnToHangar({ hangarAlreadyOpen: whOpen, currentHangarU });
    }
  } else {
    const liveInt = shown.s?.actors?.find((a) => a.id === 'louver_interceptor' && !a.guidedPose && !a.held);
    if (liveInt && liveInt.u > 0.12 && liveInt.u < 0.88) {
      const pose = sampleLiveInterceptorPose(liveInt.u);
      if (!pose) return { accepted: false, reason: 'INTERCEPTOR DOCKED' };
      events.cancelCue?.('louver_interceptor');
      events.cancelCue?.('wall_hangar');
      res = guidedSim.returnToHangar({
        fromPos: pose.curPos, fromVel: pose.curVel, fromYaw: pose.curYaw,
        hangarAlreadyOpen: whOpen, currentHangarU,
      });
    } else {
      return { accepted: false, reason: 'INTERCEPTOR DOCKED' };
    }
  }
  if (res?.accepted) {
    guidedClickFlashT = performance.now() + 520;
    guidedRejectMark = null;
    if (guidedToastEl) guidedToastEl.classList.remove('show');
    guidedClickDirty = true;
  }
  return res;
}

function toggleGuidedInterceptor() {
  if (!guidedSim) return;
  const m = guidedSim.getMode();
  if (m === 'docking') {
    // Clicking Guided interceptor during approach resumes guided hover; during physical bay stow/seal, wait cleanly!
    if (guidedSim.getGuidedState()?.dockStage === 'approach') {
      enterGuidedInterceptor();
    }
    return;
  }
  if (m === 'exiting') {
    enterGuidedInterceptor();
    return;
  }
  if (m === 'guided' || m === 'launching') exitGuidedInterceptor();
  else enterGuidedInterceptor();
}

function commandGuidedByUV(u, v, opts = {}) {
  if (!guidedSim) return { accepted: false, reason: 'UNAVAILABLE' };
  if (!opts.silentReject && isPointOnHangarBox(u, v)) {
    if (guidedSim.isDocking()) return { accepted: true, label: 'RETURNING TO HANGAR' };
    if (isInterceptorAirborne()) return returnInterceptorToHangar();
  }
  if (!guidedSim.isGuided()) return { accepted: false, reason: 'NOT IN GUIDED MODE' };
  const wasDocking = guidedSim.isDocking();
  const prevWhU = wasDocking ? (shown.s?.actors?.find((a) => a.id === 'wall_hangar' && !a.idle)?.u ?? null) : null;
  const res = guidedSim.commandGuidedUV(u, v);
  if (!res.accepted) {
    if (!opts.silentReject) showGuidedToast(u, v, res.reason || 'OUT OF BOUNDS');
  } else {
    if (wasDocking && prevWhU != null) smoothlyCloseHangarFromU(prevWhU);
    guidedClickFlashT = performance.now() + 480;
    guidedRejectMark = null;
    if (guidedToastEl) guidedToastEl.classList.remove('show');
  }
  guidedClickDirty = true;
  return res;
}

function segDistXZ(px, pz, ax, az, bx, bz) {
  const abx = bx - ax, abz = bz - az;
  const d2 = abx * abx + abz * abz;
  const t = d2 > 1e-8 ? Math.max(0, Math.min(1, ((px - ax) * abx + (pz - az) * abz) / d2)) : 0;
  return Math.hypot(px - (ax + abx * t), pz - (az + abz * t));
}

function getGroundY01c(x, z) {
  return (-1.624685 - (-0.0054624) * x - 0.0986615 * z) / 0.9951060;
}

function evalAuntPathBlocked(dronePos, droneAirborne, block = 'west') {
  if (!droneAirborne || !dronePos) return { blocked: false, reason: null, distM: 999, aglM: 999 };
  const aglM = dronePos[1] - getGroundY01c(dronePos[0], dronePos[2]);
  if (aglM >= 4.8) return { blocked: false, reason: null, distM: 999, aglM };
  const dRoute = segDistXZ(dronePos[0], dronePos[2], 3.28, 32.60, 10.04, 26.54);
  const door = block === 'east' ? [10.04, 26.54] : [3.28, 32.60];
  const dDoor = Math.hypot(dronePos[0] - door[0], dronePos[2] - door[1]);
  if (dDoor < 4.4) {
    return {
      blocked: true,
      reason: `interceptor hovering outside the ${block} doorway`,
      distM: dDoor,
      aglM,
    };
  }
  if (dRoute < 3.3) {
    return {
      blocked: true,
      reason: 'interceptor blocking the snowy crossing',
      distM: dRoute,
      aglM,
    };
  }
  return { blocked: false, reason: null, distM: dRoute, aglM };
}

const guidedInterceptorApi = guidedSim ? {
  toggle: toggleGuidedInterceptor,
  enter: enterGuidedInterceptor,
  exit: exitGuidedInterceptor,
  returnToHangar: returnInterceptorToHangar,
  isAirborne: isInterceptorAirborne,
  guideUV: commandGuidedByUV,
  getState: () => guidedSim.getGuidedState(),
  getAuntPathBlock: () => shown.auntPathBlock ?? { blocked: false, reason: null },
} : null;

// ---------------------------------------------------------------- 02A Guided Autonomous Carrier Controller + Interactive Honk
let lastCapTick = -1, lastRenderSig = '', forceNextRender = true;
const carrierHonkBtn = document.getElementById('carrier-honk-btn');
let lastCarrierFrame = null;

function enterGuidedCarrier(opts = {}) {
  if (!carrierSim || !renderer?.mountCarrierHmesh) return false;
  if (!opts.keepTour) hotspotSys?.cancelTour?.();
  // Permanently suppress the scripted alley_courier & ambient garage sequence while guided mode is active
  // (manual player honk at the garage still fires alley_garage_parka with source: 'carrier_honk'!)
  events.cancelCue?.('alley_courier');
  events.setSuppressed?.('alley_courier', true);
  events.setSuppressed?.('alley_garage_parka', true);
  carrierSim.enter(opts);
  if (!eagerActors) ensureActorMounted('alley_garage_parka');
  document.body.classList.add('guided-mode');
  forceNextRender = true;
  return true;
}

function exitGuidedCarrier() {
  if (!carrierSim) return false;
  carrierSim.exit();
  events.setSuppressed?.('alley_courier', false);
  events.setSuppressed?.('alley_garage_parka', false);
  lastCarrierFrame = null;
  carrierHonkBtnHovered = false;
  carrierHonkKeepUntil = 0;
  document.body.classList.remove('guided-mode');
  if (carrierHonkBtn) carrierHonkBtn.style.display = 'none';
  if (guidedHudSvg) guidedHudSvg.innerHTML = '';
  forceNextRender = true;
  hotspotSys?.update?.();
  return true;
}

function sendBackGuidedCarrier() {
  if (!carrierSim || !carrierSim.isActive()) return { ok: false };
  const res = carrierSim.sendBack();
  forceNextRender = true;
  hotspotSys?.update?.();
  return res;
}

function honkGuidedCarrier() {
  if (!carrierSim || !carrierSim.isActive()) return { ok: false, triggeredGarage: false };
  const res = carrierSim.honk();
  const distM = lastCarrierFrame?.centerCam?.[2] ?? 11.0;
  audio.ensureOn();
  audio.playCarrierHonk?.(distM);
  // Only when the carrier is near the back alley garage threshold and honks does the garage door open!
  if (res.triggeredGarage) {
    const nowS = (view.freeze ? view.at : Date.now() / 1000) || Date.now() / 1000;
    events.fire('alley_garage_parka', { at: nowS, source: 'carrier_honk' });
    showGuidedToast(0.88, 0.36, 'Garage opening');
  }
  forceNextRender = true;
  return res;
}

function guideCarrierUV(u, v, opts = {}) {
  if (!carrierSim || !carrierSim.isActive()) return { ok: false, reason: 'Not in guided carrier mode' };
  const res = carrierSim.guideToUV(u, v);
  if (!res.ok) {
    if (!opts.silentReject) showGuidedToast(u, v, res.reason || 'Outside drivable area');
  } else {
    guidedClickFlashT = performance.now() + 480;
    forceNextRender = true;
  }
  return res;
}

const guidedCarrierApi = carrierSim ? {
  toggle: () => (carrierSim.isActive() ? sendBackGuidedCarrier() : enterGuidedCarrier()),
  enter: enterGuidedCarrier,
  exit: exitGuidedCarrier,
  sendBack: sendBackGuidedCarrier,
  honk: honkGuidedCarrier,
  guideUV: guideCarrierUV,
  isActive: () => carrierSim.isActive(),
  isExiting: () => carrierSim.isExiting(),
  getWorldState: () => carrierSim.getWorldState(),
  clearWetTracks: () => renderer.clearWetTracks?.(),
} : null;

let carrierPointerPx = null;
let carrierHonkBtnHovered = false;
let carrierHonkKeepUntil = 0;

if (carrierHonkBtn && carrierSim) {
  carrierHonkBtn.addEventListener('pointerenter', () => { carrierHonkBtnHovered = true; forceNextRender = true; });
  carrierHonkBtn.addEventListener('pointerleave', () => { carrierHonkBtnHovered = false; forceNextRender = true; });
  carrierHonkBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    honkGuidedCarrier();
  });
}

if (carrierSim) {
  let carrierDragActive = false, lastCarrierDragMs = 0, cDownX = 0, cDownY = 0, cLastX = 0, cLastY = 0;
  let carrierTouchDown = null;
  window.addEventListener('pointermove', (e) => {
    if (!carrierSim.isActive()) return;
    carrierPointerPx = [e.clientX, e.clientY];
    if (carrierDragActive && !(hasRelight && rtLight.enabled)) {
      const now = performance.now();
      if (now - lastCarrierDragMs >= 130 && Math.hypot(e.clientX - cLastX, e.clientY - cLastY) >= 8) {
        lastCarrierDragMs = now;
        cLastX = e.clientX; cLastY = e.clientY;
        const [u, v] = screenToPlateUv(e.clientX, e.clientY);
        guideCarrierUV(u, v, { silentReject: true });
      }
    }
  }, { passive: true });
  window.addEventListener('pointerup', (e) => {
    if (carrierDragActive) {
      const moved = Math.hypot(e.clientX - cDownX, e.clientY - cDownY);
      carrierDragActive = false;
      if (moved > 6 && carrierSim.isActive() && !(hasRelight && rtLight.enabled)) {
        const [u, v] = screenToPlateUv(e.clientX, e.clientY);
        guideCarrierUV(u, v, { silentReject: true });
      }
    }
    if (carrierTouchDown && e.pointerId === carrierTouchDown.id) {
      const moved = Math.hypot(e.clientX - carrierTouchDown.x, e.clientY - carrierTouchDown.y);
      const dt = performance.now() - carrierTouchDown.t;
      carrierTouchDown = null;
      if (moved < 10 && dt < 550 && carrierSim.isActive() && !(hasRelight && rtLight.enabled)) {
        const [u, v] = screenToPlateUv(e.clientX, e.clientY);
        audio.ensureOn();
        guideCarrierUV(u, v);
      }
    }
  });
  window.addEventListener('pointercancel', () => { carrierDragActive = false; carrierTouchDown = null; });
  window.addEventListener('blur', () => { carrierPointerPx = null; carrierHonkBtnHovered = false; carrierDragActive = false; carrierTouchDown = null; });
  canvas.addEventListener('pointerleave', () => {
    if (!carrierHonkBtnHovered) carrierPointerPx = null;
  });
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || e.target !== canvas || !carrierSim.isActive()) return;
    if (hasRelight && rtLight.enabled) return;
    if (e.pointerType === 'touch') {
      carrierTouchDown = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now() };
      return;
    }
    carrierDragActive = true;
    lastCarrierDragMs = performance.now();
    cDownX = cLastX = e.clientX;
    cDownY = cLastY = e.clientY;
    const [u, v] = screenToPlateUv(e.clientX, e.clientY);
    audio.ensureOn();
    guideCarrierUV(u, v);
  });
  window.__scene02aDirector = {
    enterGuidedCarrier,
    exitGuidedCarrier,
    sendBackCarrier: sendBackGuidedCarrier,
    guideCarrierUV,
    honkCarrier: honkGuidedCarrier,
    getWorldState: () => carrierSim.getWorldState(),
    getTelemetry: () => carrierSim.getTelemetry(),
    clearWetTracks: () => renderer.clearWetTracks?.(),
    fireEvent: (id, opts) => events.fire(id, opts),
  };
  if (params.get('carrier') === 'guided') enterGuidedCarrier();
}

let lastCarrierOverlapKey = '';
function renderCarrierHud(cf) {
  if (!carrierSim) return;
  const isOn = !!(cf && cf.active);
  const cu = cf?.centerUV;
  const overlapKey = isOn && cu
    ? `${(Math.hypot(cu[0] - 0.918, cu[1] - 0.435) < 0.18 || cf.worldState?.nearGarage) ? 1 : 0}:${Math.hypot(cu[0] - 0.355, cu[1] - 0.818) < 0.14 ? 1 : 0}`
    : 'off';
  if (overlapKey !== lastCarrierOverlapKey) {
    lastCarrierOverlapKey = overlapKey;
    hotspotSys?.update?.();
  }
  const showRtHint = !isOn && hasRelight && rtLight.enabled;
  document.body.classList.toggle('guided-mode', isOn);
  document.body.classList.toggle('rt-light-hint', showRtHint);
  if (!isOn) {
    if (carrierHonkBtn) carrierHonkBtn.style.display = 'none';
    if (guidedHudSvg) guidedHudSvg.innerHTML = '';
    if (showRtHint && guidedHintTxt) {
      guidedHintTxt.textContent = '3D RAY-TRACED LIGHT · DRAG ORB TO MOVE · SHIFT-DRAG TO AIM · SCROLL DEPTH';
    }
    return;
  }
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height;
  if (w <= 0 || h <= 0) return;
  const ar = w / Math.max(1, h), iar = plateW / plateH;
  const uvToPx = (u, v) => {
    let sx = u, sy = v;
    if (ar > iar) sy = (v - 0.5) * ar / iar + 0.5;
    else sx = (u - 0.5) * iar / ar + 0.5;
    return [sx * w, sy * h];
  };
  const ws = cf.worldState;
  if (guidedHintTxt) {
    guidedHintTxt.textContent = ws.exiting
      ? 'GUIDED CARRIER · RETURNING TO STREET EXIT · CLICK STREET TO RECALL'
      : ws.nearGarage && ws.garageState === 'closed'
        ? 'GUIDED CARRIER · AT GARAGE · HOVER CARRIER OR PRESS [H] TO OPEN DOOR'
        : ws.deliverPhase === 'enter'
          ? 'GUIDED CARRIER · PULLING INSIDE GARAGE TO DELIVER CARGO…'
          : ws.deliverPhase === 'pullout'
            ? 'GUIDED CARRIER · CARGO DROPPED INSIDE · BACKING OUT TO RETURN CONTROL…'
            : ws.deliverPhase !== 'none'
              ? 'GUIDED CARRIER · KNEELING & RELEASING CARGO INSIDE GARAGE…'
              : 'GUIDED CARRIER · CLICK OR DRAG STREET TO DRIVE · HOVER CARRIER TO HONK OR SEND BACK';
  }
  // Legacy floating #carrier-honk-btn is superseded by the unified monochrome quarter-arc (`carrier_live`)
  if (carrierHonkBtn) carrierHonkBtn.style.display = 'none';
  if (!guidedHudSvg) return;
  let svg = '';
  if (cf.pathUVs?.length && cf.centerUV) {
    const pts = [uvToPx(cf.centerUV[0], cf.centerUV[1]), ...cf.pathUVs.map((p) => uvToPx(p[0], p[1]))];
    const pStr = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
    svg += `<polyline points="${pStr}" fill="none" stroke="rgba(243,239,230,0.48)" stroke-width="1.25" stroke-dasharray="4 4" stroke-linecap="round"/>`;
  }
  if (cf.targetUV) {
    const [tx, ty] = uvToPx(cf.targetUV[0], cf.targetUV[1]);
    const flash = performance.now() < guidedClickFlashT ? (guidedClickFlashT - performance.now()) / 480 : 0;
    const r = 7.5 + flash * 4.5;
    svg += `<circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="${r.toFixed(1)}" fill="none" stroke="rgba(243,239,230,0.82)" stroke-width="1.1"/>`;
    svg += `<circle cx="${tx.toFixed(1)}" cy="${ty.toFixed(1)}" r="1.8" fill="rgba(78,211,138,0.95)"/>`;
  }
  guidedHudSvg.innerHTML = svg;
}

if (guidedSim) {
  let intDragActive = false, lastIntDragMs = 0, iDownX = 0, iDownY = 0, iLastX = 0, iLastY = 0;
  let intTouchDown = null;
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || e.target !== canvas) return;
    if (hasRelight && rtLight.enabled) return;
    if (e.pointerType === 'touch') {
      intTouchDown = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now() };
      return;
    }
    const [u, v] = screenToPlateUv(e.clientX, e.clientY);
    if (isPointOnHangarBox(u, v)) {
      if (guidedSim.isDocking()) return;
      if (isInterceptorAirborne()) {
        returnInterceptorToHangar();
        return;
      }
    }
    if (!guidedSim.isGuided()) return;
    intDragActive = true;
    lastIntDragMs = performance.now();
    iDownX = iLastX = e.clientX;
    iDownY = iLastY = e.clientY;
    commandGuidedByUV(u, v);
  });
  window.addEventListener('pointerup', (e) => {
    if (intDragActive) {
      const moved = Math.hypot(e.clientX - iDownX, e.clientY - iDownY);
      intDragActive = false;
      if (moved > 6 && guidedSim.isGuided() && !(hasRelight && rtLight.enabled)) {
        const [u, v] = screenToPlateUv(e.clientX, e.clientY);
        commandGuidedByUV(u, v, { silentReject: true });
      }
    }
    if (intTouchDown && e.pointerId === intTouchDown.id) {
      const moved = Math.hypot(e.clientX - intTouchDown.x, e.clientY - intTouchDown.y);
      const dt = performance.now() - intTouchDown.t;
      intTouchDown = null;
      if (moved < 10 && dt < 550 && !(hasRelight && rtLight.enabled)) {
        const [u, v] = screenToPlateUv(e.clientX, e.clientY);
        if (isPointOnHangarBox(u, v) && isInterceptorAirborne() && !guidedSim.isDocking()) {
          returnInterceptorToHangar();
        } else if (guidedSim.isGuided()) {
          commandGuidedByUV(u, v);
        }
      }
    }
  });
  window.addEventListener('pointercancel', () => { intDragActive = false; intTouchDown = null; });
  window.addEventListener('blur', () => { intDragActive = false; intTouchDown = null; });
  canvas.addEventListener('pointermove', (e) => {
    if (hasRelight && rtLight.enabled) return;
    const [u, v] = screenToPlateUv(e.clientX, e.clientY);
    if (intDragActive && guidedSim.isGuided()) {
      const now = performance.now();
      if (now - lastIntDragMs >= 130 && Math.hypot(e.clientX - iLastX, e.clientY - iLastY) >= 8) {
        lastIntDragMs = now;
        iLastX = e.clientX; iLastY = e.clientY;
        commandGuidedByUV(u, v, { silentReject: true });
      }
      return;
    }
    const overH = isPointOnHangarBox(u, v) && isInterceptorAirborne();
    if (overH !== hoveringHangar) {
      hoveringHangar = overH;
      canvas.style.cursor = overH ? 'pointer' : '';
      guidedClickDirty = true;
    }
  });
}

// ---------------------------------------------------------------- Direct-in-Scene Monochrome Quarter-Arc Dials & Action Menus
{
  const getAuntBlock = () => events.getEntities?.()?.aunt?.block || 'west';
  const isCarrierNearUV = (tu, tv, rad) => {
    if (!carrierSim?.isActive?.() || !lastCarrierFrame?.centerUV) return false;
    return Math.hypot(lastCarrierFrame.centerUV[0] - tu, lastCarrierFrame.centerUV[1] - tv) < rad;
  };
  const sceneHotspots = SCENE === '01c-dusk-corner' ? [
    {
      id: 'wall_lantern',
      kind: 'dial',
      label: 'LANTERN',
      u: 0.558, v: 0.436,
      roi: [0.525, 0.392, 0.586, 0.486],
      min: 0, max: 1.2, defaultVal: 1.0,
      isAuto: () => view.wall === null,
      getVal: () => view.wall ?? shown.s?.wall ?? 1.0,
      setVal: (v) => { view.wall = v; forceNextRender = true; },
      setAuto: () => { view.wall = null; forceNextRender = true; },
    },
    {
      id: 'far_lamps',
      kind: 'dial',
      label: 'STREETLAMPS',
      u: 0.628, v: 0.572,
      roi: [0.600, 0.530, 0.658, 0.618],
      min: 0, max: 1.2, defaultVal: 1.0,
      isAuto: () => view.far === null,
      getVal: () => view.far ?? shown.s?.far ?? 1.0,
      setVal: (v) => { view.far = v; forceNextRender = true; },
      setAuto: () => { view.far = null; forceNextRender = true; },
    },
    {
      id: 'wall_hangar',
      kind: 'radial',
      u: 0.152, v: 0.441,
      roi: [0.118, 0.372, 0.186, 0.510],
      getItems: () => {
        const airborne = isInterceptorAirborne();
        const docking = !!guidedSim?.isDocking?.();
        return [
          airborne
            ? { label: docking ? 'DOCKING…' : 'DOCK INTERCEPTOR', closeOnClick: true, onClick: () => { returnInterceptorToHangar(); forceNextRender = true; } }
            : { label: 'FLY INTERCEPTOR', closeOnClick: true, onClick: () => { enterGuidedInterceptor(); forceNextRender = true; } },
          { label: 'BAY DOOR', closeOnClick: true, onClick: () => { events.fire('wall_hangar'); forceNextRender = true; } },
        ];
      },
    },
    {
      id: 'aunt_door',
      kind: 'radial',
      visible: () => !events.getEntities?.()?.aunt?.in_transit,
      getUV: () => (getAuntBlock() === 'east' ? [0.808, 0.685] : [0.587, 0.680]),
      getROI: () => (getAuntBlock() === 'east' ? [0.778, 0.620, 0.838, 0.750] : [0.558, 0.618, 0.616, 0.742]),
      getItems: () => {
        const atEast = getAuntBlock() === 'east';
        const blocked = !!shown.auntPathBlock?.blocked;
        return [
          {
            label: blocked
              ? 'PATH BLOCKED · MOVE INTERCEPTOR'
              : (atEast ? 'CROSS STREET → WEST' : 'CROSS STREET → EAST'),
            closeOnClick: !blocked,
            onClick: () => {
              if (shown.auntPathBlock?.blocked) {
                const rect = canvas.getBoundingClientRect();
                const [du, dv] = atEast ? [0.808, 0.685] : [0.587, 0.680];
                const ar = rect.width / Math.max(1, rect.height), iar = plateW / plateH;
                let sx = du, sy = dv;
                if (ar > iar) sy = (dv - 0.5) * ar / iar + 0.5;
                else sx = (du - 0.5) * iar / ar + 0.5;
                showGuidedToast(rect.left + sx * rect.width, rect.top + sy * rect.height, 'STAYING INDOORS — FLY INTERCEPTOR CLEAR OF THE STREET');
                return;
              }
              events.fireEntityNext?.('aunt', { at: Date.now() / 1000, source: 'hotspot' });
              forceNextRender = true;
            },
          },
        ];
      },
    },
    {
      id: 'corner_road',
      kind: 'radial',
      u: 0.495, v: 0.820,
      roi: [0.435, 0.768, 0.560, 0.875],
      getItems: () => [
        { label: 'HEADLIGHTS', closeOnClick: true, onClick: () => { events.fire('headlights'); forceNextRender = true; } },
      ],
    },
    {
      id: 'interceptor_live',
      kind: 'radial',
      visible: () => {
        if (!guidedSim?.isActive?.()) return false;
        const m = guidedSim.getMode();
        if (m === 'launching') return false;
        const gs = guidedSim.getGuidedState();
        return !!(gs?.pos && project3DToClient(gs.pos));
      },
      showIdleMicroArc: () => {
        const gs = guidedSim?.getGuidedState?.();
        return !!gs && gs.mode === 'guided' && !gs.inTransit;
      },
      getScreen: () => {
        const gs = guidedSim.getGuidedState();
        const pt = project3DToClient(gs.pos) || [0, 0];
        const zCam = Math.max(4.0, gs.pos?.[2] ?? 18.0);
        const rect = canvas.getBoundingClientRect();
        const rx = Math.round(Math.max(42, Math.min(76, (0.75 / zCam) * rect.width * 0.95)));
        const ry = Math.round(Math.max(34, Math.min(60, (0.55 / zCam) * rect.height * 0.95)));
        return {
          cx: Math.round(pt[0] + rx * 0.36),
          cy: Math.round(pt[1] + ry * 0.16),
          hitX: Math.round(pt[0]),
          hitY: Math.round(pt[1]),
          rx,
          ry,
        };
      },
      getItems: () => {
        const docking = !!guidedSim?.isDocking?.();
        return [
          {
            label: docking ? 'DOCKING…' : 'DOCK IN HANGAR',
            closeOnClick: true,
            onClick: () => { returnInterceptorToHangar(); forceNextRender = true; },
          },
        ];
      },
    },
  ] : SCENE === '02a-night-laundry' ? [
    {
      id: 'sign_24h',
      kind: 'dial',
      label: '24HR SIGN',
      u: 0.742, v: 0.205,
      arcUV: [0.782, 0.145],
      roi: [0.692, 0.072, 0.786, 0.332],
      min: 0, max: 1.2, defaultVal: 1.0,
      isAuto: () => view.far === null,
      getVal: () => view.far ?? shown.s?.far ?? 1.0,
      setVal: (v) => { view.far = v; forceNextRender = true; },
      setAuto: () => { view.far = null; forceNextRender = true; },
    },
    {
      id: 'alley_bulb',
      kind: 'dial',
      label: 'ALLEY LAMP',
      u: 0.804, v: 0.228,
      roi: [0.788, 0.188, 0.824, 0.278],
      min: 0, max: 1.2, defaultVal: 1.0,
      isAuto: () => view.alley === null,
      getVal: () => view.alley ?? shown.s?.alley ?? 1.0,
      setVal: (v) => { view.alley = v; forceNextRender = true; },
      setAuto: () => { view.alley = null; forceNextRender = true; },
    },
    {
      id: 'storefront_int',
      kind: 'dial',
      label: 'INTERIOR',
      u: 0.532, v: 0.548,
      arcUV: [0.556, 0.606],
      roi: [0.460, 0.445, 0.588, 0.635],
      min: 0, max: 1.2, defaultVal: 1.0,
      isAuto: () => view.wall === null,
      getVal: () => view.wall ?? shown.s?.wall ?? 1.0,
      setVal: (v) => { view.wall = v; forceNextRender = true; },
      setAuto: () => { view.wall = null; forceNextRender = true; },
    },
    {
      id: 'open_neon',
      kind: 'radial',
      u: 0.741, v: 0.372,
      arcUV: [0.750, 0.388],
      roi: [0.715, 0.334, 0.768, 0.418],
      getItems: () => {
        const cur = view.neon ?? 'auto';
        return [
          { label: 'AUTO',    active: cur === 'auto',    onClick: () => { view.neon = 'auto';    forceNextRender = true; } },
          { label: 'STEADY',  active: cur === 'on',      onClick: () => { view.neon = 'on';      forceNextRender = true; } },
          { label: 'FLICKER', active: cur === 'flicker', onClick: () => { view.neon = 'flicker'; forceNextRender = true; } },
          { label: 'OFF',     active: cur === 'off',     onClick: () => { view.neon = 'off';     forceNextRender = true; } },
        ];
      },
    },
    {
      id: 'washer_03',
      kind: 'radial',
      u: 0.340, v: 0.502,
      roi: [0.312, 0.460, 0.368, 0.540],
      getItems: () => [
        { label: 'SPIN CYCLE', closeOnClick: true, onClick: () => { events.fire('washer_spin'); forceNextRender = true; } },
      ],
    },
    {
      id: 'street_puddle',
      kind: 'radial',
      visible: () => !isCarrierNearUV(0.355, 0.818, 0.14),
      u: 0.355, v: 0.818,
      roi: [0.275, 0.778, 0.435, 0.868],
      getItems: () => {
        const items = [];
        if (carrierSim) {
          items.push({ label: 'DRIVE CARRIER', closeOnClick: true, onClick: () => { enterGuidedCarrier(); hotspotSys?.update?.(); } });
        }
        if (hasRelight) {
          items.push({
            label: rtLight.enabled ? '3D LIGHT ON' : '3D LIGHT',
            active: !!rtLight.enabled,
            onClick: () => {
              if (!rtLight.enabled) {
                rtLight.applyPreset?.('torch');
                rtLight.enabled = true;
                rtLight.showGizmo = true;
              } else {
                rtLight.enabled = false;
              }
              forceNextRender = true;
            },
          });
        }
        items.push({ label: 'HEADLIGHTS', closeOnClick: true, onClick: () => { events.fire('headlights'); forceNextRender = true; } });
        return items;
      },
    },
    {
      id: 'alley_garage',
      kind: 'radial',
      visible: () => !(isCarrierNearUV(0.918, 0.435, 0.18) || carrierSim?.getWorldState?.()?.nearGarage),
      u: 0.918, v: 0.435,
      roi: [0.875, 0.335, 0.968, 0.515],
      getItems: () => [
        { label: 'OPEN GARAGE', closeOnClick: true, onClick: () => { events.fire('alley_garage_parka'); forceNextRender = true; } },
      ],
    },
    {
      id: 'carrier_live',
      kind: 'radial',
      visible: () => !!carrierSim?.isActive?.() && !!lastCarrierFrame?.centerUV,
      showIdleMicroArc: () => {
        if (!carrierSim?.isActive?.() || carrierSim.isExiting?.()) return false;
        return Math.abs(carrierSim.getWorldState?.()?.speed ?? 0) < 0.14;
      },
      getScreen: () => {
        const cf = lastCarrierFrame;
        const rect = canvas.getBoundingClientRect();
        const w = rect.width, h = rect.height;
        const ar = w / Math.max(1, h), iar = plateW / plateH;
        const [u, v] = cf.centerUV;
        let sx = u, sy = v;
        if (ar > iar) sy = (v - 0.5) * ar / iar + 0.5;
        else sx = (u - 0.5) * iar / ar + 0.5;
        const hitX = Math.round(rect.left + sx * w);
        const hitY = Math.round(rect.top + sy * h);
        const zCam = Math.max(4.5, cf.centerCam?.[2] ?? 10.0);
        const rx = Math.round(Math.max(36, Math.min(115, (0.72 / zCam) * w * 0.72)));
        const ry = Math.round(Math.max(28, Math.min(82, (0.52 / zCam) * h * 0.85)));
        return {
          cx: hitX + Math.round(rx * 0.44),
          cy: hitY + Math.round(ry * 0.08),
          hitX,
          hitY,
          rx,
          ry,
        };
      },
      getItems: () => {
        const ws = carrierSim.getWorldState();
        const atGar = ws.nearGarage && ws.garageState === 'closed';
        const nearAlley = isCarrierNearUV(0.918, 0.435, 0.18);
        const exiting = !!carrierSim.isExiting?.();
        const items = [
          {
            label: atGar ? 'HONK · OPEN GARAGE' : 'HONK [H]',
            onClick: () => { honkGuidedCarrier(); },
          },
          ...(!atGar && nearAlley ? [{
            label: 'OPEN GARAGE',
            closeOnClick: true,
            onClick: () => { events.fire('alley_garage_parka'); forceNextRender = true; },
          }] : []),
          {
            label: exiting ? 'RETURNING…' : 'SEND BACK',
            closeOnClick: true,
            onClick: () => { sendBackGuidedCarrier(); },
          },
        ];
        if (hasRelight) {
          items.push({
            label: rtLight.enabled ? '3D LIGHT ON' : '3D LIGHT',
            active: !!rtLight.enabled,
            onClick: () => {
              if (!rtLight.enabled) {
                rtLight.applyPreset?.('torch');
                rtLight.enabled = true;
                rtLight.showGizmo = true;
              } else {
                rtLight.enabled = false;
              }
              forceNextRender = true;
            },
          });
        }
        return items;
      },
    },
  ] : [];

  if (sceneHotspots.length) {
    const tourAction = SCENE === '01c-dusk-corner'
      ? {
          uv: [0.42, 0.62],
          dragUv: [0.50, 0.54],
          canRun: () => !!guidedSim?.isGuided?.() && !(hasRelight && rtLight.enabled),
          onClick: () => { if (guidedSim?.isGuided?.()) commandGuidedByUV(0.42, 0.62, { silentReject: true }); },
          onDrag: () => { if (guidedSim?.isGuided?.()) commandGuidedByUV(0.50, 0.54, { silentReject: true }); },
        }
      : {
          uv: [0.54, 0.81],
          dragUv: [0.42, 0.82],
          canRun: () => !!carrierSim?.isActive?.() && !(hasRelight && rtLight.enabled),
          onClick: () => { if (carrierSim?.isActive?.()) guideCarrierUV(0.54, 0.81, { silentReject: true }); },
          onDrag: () => { if (carrierSim?.isActive?.()) guideCarrierUV(0.42, 0.82, { silentReject: true }); },
        };
    hotspotSys = createHotspotSystem({
      canvas,
      getPlateSize: () => [plateW, plateH],
      hotspots: sceneHotspots,
      tourKey: SCENE,
      tourIds: SCENE === '01c-dusk-corner'
        ? ['wall_lantern', 'wall_hangar']
        : ['storefront_int', 'street_puddle'],
      tourAction,
      isSuppressed: (h) => !!rtDrag || (!!carrierSim?.isActive?.() && h.id === 'street_puddle'),
      isDebugOpen: () => !!(dbg && dbg.isOpen && dbg.isOpen()),
      onInteract: () => { audio.ensureOn(); },
    });
    window.__hotspots = hotspotSys;
    const isMobileStream = /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent || '')
      || (window.matchMedia?.('(pointer: coarse)')?.matches && window.innerWidth <= 900);
    const autoInteractive = !params.has('bare') && !params.has('at') && !params.has('quiet')
      && !params.has('rtlight') && !params.has('rtorbit') && !params.has('rtpreset');
    if (autoInteractive) {
      // Auto-enter the hero vehicle right after first paint so visitors can click or drag immediately;
      // on mobile, skip 01C's 311 MB baked .bin auto-download so phones never OOM-crash.
      if (carrierSim && !carrierSim.isActive()) {
        setTimeout(() => {
          if (!streamDestroyed && !carrierSim.isActive() && !(hasRelight && rtLight.enabled)) {
            enterGuidedCarrier({ keepTour: true, auto: true });
          }
        }, 650);
      } else if (guidedSim && !guidedSim.isActive() && !isMobileStream) {
        setTimeout(() => {
          if (!streamDestroyed && !guidedSim.isActive()) {
            enterGuidedInterceptor({ keepTour: true, auto: true });
          }
        }, 650);
      }
      setTimeout(
        () => { if (!streamDestroyed) hotspotSys?.triggerDiscoverySweep?.(); },
        SCENE === '01c-dusk-corner' ? (isMobileStream ? 1200 : 2600) : 2350,
      );
    }
  }
  touchPan = createTouchPan({
    viewportEl: document.getElementById('pan-viewport'),
    stageEl: document.getElementById('pan-stage'),
    getAspect: () => plateW / Math.max(1, plateH),
    isBlocked: () => !!rtDrag || !!hotspotSys?.isDragging?.(),
    onPan: () => {
      hotspotSys?.reposition?.();
      if (guidedSim?.isActive?.()) renderGuidedHud();
    },
    onResize: () => {
      forceNextRender = true;
      hotspotSys?.reposition?.();
    },
  });
}

function renderGuidedHud() {
  if (!guidedSim) return;
  const gs = guidedSim.getGuidedState();
  const isG = guidedSim.isGuided() || gs.mode === 'docking';
  document.body.classList.toggle('guided-mode', isG);
  if (!isG) { hoveringHangar = false; if (canvas.style.cursor === 'pointer') canvas.style.cursor = ''; }
  if (!guidedHudSvg || !isG) return;
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height;
  if (w <= 0 || h <= 0) return;
  const now = performance.now();
  if (guidedHintTxt) {
    const lbl = (gs.label || 'GUIDED TRANSIT').toUpperCase();
    guidedHintTxt.textContent = gs.mode === 'launching'
      ? 'GUIDED INTERCEPTOR · LAUNCHING FROM BAY · CLICK OR DRAG TO QUEUE WAYPOINT'
      : gs.mode === 'docking'
        ? `INTERCEPTOR · ${lbl}${gs.dockStage === 'approach' ? ' · CLICK OR DRAG STREET TO REDIRECT' : ''}`
        : hoveringHangar
          ? 'WALL HANGAR · CLICK BOX TO RETURN & DOCK INTERCEPTOR'
          : (shown.auntPathBlock?.blocked && !gs.inTransit)
            ? 'INTERCEPTOR · BLOCKING STREET CROSSING · FLY CLEAR OR HIGHER TO LET PEDESTRIAN PASS'
            : gs.inTransit
              ? `INTERCEPTOR · ${lbl} · CLICK OR DRAG STREET TO FLY · HOVER CRAFT TO DOCK`
              : 'INTERCEPTOR · CLICK OR DRAG STREET TO FLY · HOVER CRAFT OR HANGAR TO DOCK';
  }
  if (hotspotSys?.getActiveId?.() === 'interceptor_live') hotspotSys.reposition();

  const projBox = (p) => {
    const cl = project3DToClient(p);
    return cl ? [cl[0] - rect.left, cl[1] - rect.top] : null;
  };
  let svg = '';
  const dScr = projBox(gs.pos);
  const gScr = gs.goalPos ? projBox(gs.goalPos) : null;
  const hScr = gs.hitPt ? projBox(gs.hitPt) : null;

  // 1. Projected 3D obstacle-avoiding trajectory curve with smooth radial clear zone around craft
  if (gs.inTransit && gs.pathPts && gs.pathPts.length >= 2) {
    const pts2d = [];
    if (dScr && gs.mode !== 'launching') pts2d.push(`${dScr[0].toFixed(1)},${dScr[1].toFixed(1)}`);
    const skipN = Math.floor(gs.progress * (gs.pathPts.length - 1));
    for (let i = Math.max(0, skipN); i < gs.pathPts.length; i++) {
      const sc = projBox(gs.pathPts[i]);
      if (sc) pts2d.push(`${sc[0].toFixed(1)},${sc[1].toFixed(1)}`);
    }
    if (pts2d.length >= 2) {
      const rInner = 24, rOuter = 74;
      let defs = '', maskAttr = '';
      if (dScr) {
        const dx = dScr[0].toFixed(1), dy = dScr[1].toFixed(1);
        defs += `<radialGradient id="int-fade-g" gradientUnits="userSpaceOnUse" cx="${dx}" cy="${dy}" r="${rOuter}">` +
                `<stop offset="${(rInner / rOuter * 100).toFixed(1)}%" stop-color="#000"/>` +
                `<stop offset="100%" stop-color="#fff"/></radialGradient>`;
        let mShapes = `<rect x="0" y="0" width="${w}" height="${h}" fill="#fff"/>` +
                      `<circle cx="${dx}" cy="${dy}" r="${rOuter}" fill="url(#int-fade-g)"/>`;
        if (gScr) mShapes += `<circle cx="${gScr[0].toFixed(1)}" cy="${gScr[1].toFixed(1)}" r="10" fill="#000"/>`;
        defs += `<mask id="int-clear-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="${w}" height="${h}">${mShapes}</mask>`;
        maskAttr = ` mask="url(#int-clear-mask)"`;
      }
      if (defs) svg += `<defs>${defs}</defs>`;
      svg += `<polyline points="${pts2d.join(' ')}" fill="none" stroke="rgba(246,248,252,0.52)" stroke-width="1.25" stroke-dasharray="4 4" stroke-linecap="round"${maskAttr}/>`;
    }
  }

  // 2. Crisp tactical reticle at goalPos (+ standoff stem to surface hitPt)
  if (gScr && (gs.inTransit || now < guidedClickFlashT || gs.mode === 'guided')) {
    const flash = now < guidedClickFlashT ? (guidedClickFlashT - now) / 480 : 0;
    const distToCraft = dScr ? Math.hypot(gScr[0] - dScr[0], gScr[1] - dScr[1]) : 999;
    const proxFade = Math.max(0.24, Math.min(1.0, (distToCraft - 18) / 52));
    const baseOp = gs.inTransit ? 0.86 : (0.30 + 0.48 * flash);
    const op = Math.max(baseOp * proxFade, 0.14 + 0.42 * flash);
    const rOuter = 8.5 + flash * 5.0;
    if (hScr && Math.hypot(hScr[0] - gScr[0], hScr[1] - gScr[1]) > 7.0) {
      svg += `<line x1="${gScr[0].toFixed(1)}" y1="${gScr[1].toFixed(1)}" x2="${hScr[0].toFixed(1)}" y2="${hScr[1].toFixed(1)}" stroke="rgba(246,248,252,${(op * 0.42).toFixed(2)})" stroke-width="1" stroke-dasharray="2 3"/>`;
      svg += `<circle cx="${hScr[0].toFixed(1)}" cy="${hScr[1].toFixed(1)}" r="2.2" fill="rgba(229,72,77,${(op * 0.90).toFixed(2)})"/>`;
    }
    const gx = gScr[0], gy = gScr[1], col = `rgba(246,248,252,${op.toFixed(2)})`;
    svg += `<circle cx="${gx.toFixed(1)}" cy="${gy.toFixed(1)}" r="${rOuter.toFixed(1)}" fill="none" stroke="${col}" stroke-width="1.1"/>`;
    svg += `<circle cx="${gx.toFixed(1)}" cy="${gy.toFixed(1)}" r="1.7" fill="${col}"/>`;
    svg += `<path d="M${(gx - 13).toFixed(1)},${gy.toFixed(1)} h4 M${(gx + 9).toFixed(1)},${gy.toFixed(1)} h4 M${gx.toFixed(1)},${(gy - 13).toFixed(1)} v4 M${gx.toFixed(1)},${(gy + 9).toFixed(1)} v4" stroke="${col}" stroke-width="1.1"/>`;
  }

  // 3. Subtle tactical corner-bracket highlight on wall hangar box when hovering or docking
  if (hoveringHangar || gs.mode === 'docking') {
    const ar = rect.width / Math.max(1, rect.height), iar = plateW / plateH;
    const uvToPx = (u, v) => {
      let sx = u, sy = v;
      if (ar > iar) sy = (v - 0.5) * ar / iar + 0.5;
      else sx = (u - 0.5) * iar / ar + 0.5;
      return [sx * w, sy * h];
    };
    const [x0, y0] = uvToPx(0.129, 0.384);
    const [x1, y1] = uvToPx(0.175, 0.498);
    const cLen = 8;
    const hCol = gs.mode === 'docking' ? 'rgba(229,72,77,0.82)' : 'rgba(246,248,252,0.78)';
    svg += `<path d="M${x0.toFixed(1)},${(y0+cLen).toFixed(1)} V${y0.toFixed(1)} H${(x0+cLen).toFixed(1)} ` +
           `M${(x1-cLen).toFixed(1)},${y0.toFixed(1)} H${x1.toFixed(1)} V${(y0+cLen).toFixed(1)} ` +
           `M${x0.toFixed(1)},${(y1-cLen).toFixed(1)} V${y1.toFixed(1)} H${(x0+cLen).toFixed(1)} ` +
           `M${(x1-cLen).toFixed(1)},${y1.toFixed(1)} H${x1.toFixed(1)} V${(y1-cLen).toFixed(1)}" ` +
           `fill="none" stroke="${hCol}" stroke-width="1.25" stroke-linecap="round"/>`;
  }

  // 4. Out-of-bounds crimson X feedback mark
  if (guidedRejectMark && now < guidedRejectMark.until) {
    const rx = guidedRejectMark.sx * w, ry = guidedRejectMark.sy * h;
    const a = Math.min(1, (guidedRejectMark.until - now) / 400);
    svg += `<path d="M${(rx - 6).toFixed(1)},${(ry - 6).toFixed(1)} l12,12 M${(rx + 6).toFixed(1)},${(ry - 6).toFixed(1)} l-12,12" stroke="rgba(229,72,77,${(a * 0.92).toFixed(2)})" stroke-width="1.5" stroke-linecap="round"/>`;
  }
  guidedHudSvg.innerHTML = svg;
}

// Film-grade Calm -> Hasty Aunt Proximity Reaction State Machine:
//   - Works symmetrically for BOTH West->East (`aunt_seedance_hybrid` -> `aunt_swing_brisk`)
//     AND East->West (`aunt_seedance_return` -> `aunt_swing_brisk_return`)!
//   - Reacts to BOTH Guided Interceptor AND regular scripted `louver_interceptor` launch!
//   - Stride-phase + foot-lift motion matching + exact 0.00mm sloped-road root alignment +
//     velocity-matched playback ramp + startled head-glance anticipation + quintic 0.72s GPU vertex cross-fade!
const smooth5s = (x) => { const c = Math.max(0, Math.min(1, x)); return c * c * c * (c * (c * 6 - 15) + 10); };
const auntReact = {
  active: false,
  passKey: null,
  srcId: null,
  targetId: null,
  elapsed: 0,
  uA: 0,
  uB: 0,
  startU: 0,
  initRate: 0.55,
  initOff: [0, 0, 0],
  rootOff: [0, 0, 0],
  w: 0,
  startled: 0,
  durA: 16.875,
  durB: 7.958,
};

function sampleAuntKinAt(meta, u) {
  const fPos = Math.min(meta.nFrames - 1.0001, Math.max(0, u * (meta.nFrames - 1)));
  const f0 = Math.floor(fPos), f1 = Math.min(meta.nFrames - 1, f0 + 1), fr = fPos - f0;
  const o0 = f0 * 16, o1 = f1 * 16, a = meta.anchors;
  const mix = (k) => a[o0 + k] * (1 - fr) + a[o1 + k] * fr;
  const neck = [mix(0), mix(1), mix(2)];
  const yaw = mix(3);
  const roadY = mix(7);
  const footL = [mix(8), mix(9), mix(10)];
  const footR = [mix(12), mix(13), mix(14)];
  const rootX = 0.5 * (footL[0] + footR[0]);
  const rootZ = 0.5 * (footL[2] + footR[2]);
  const fwdX = Math.sin(yaw), fwdZ = Math.cos(yaw);
  const phase = (footL[0] - footR[0]) * fwdX + (footL[2] - footR[2]) * fwdZ;
  const lift = footL[1] - footR[1];
  return { rootX, rootY: roadY, rootZ, neck, yaw, phase, lift };
}

function estimateLocalSpeed(meta, u) {
  const du = Math.min(0.02, 2 / Math.max(10, meta.nFrames - 1));
  const k0 = sampleAuntKinAt(meta, Math.max(0, u - du));
  const k1 = sampleAuntKinAt(meta, Math.min(1, u + du));
  const dt = Math.max(0.02, (Math.min(1, u + du) - Math.max(0, u - du)) * (meta.duration || 10));
  return Math.hypot(k1.rootX - k0.rootX, k1.rootZ - k0.rootZ) / dt;
}

function findBestBriskMatch(metaA, uA, metaB) {
  const kA = sampleAuntKinAt(metaA, uA);
  let bestF = 0, bestCost = 1e9;
  let fbF = 0, fbCost = 1e9;
  const maxF = Math.max(1, metaB.nFrames - 6);
  for (let f = 0; f <= maxF; f++) {
    const u = f / (metaB.nFrames - 1);
    const kB = sampleAuntKinAt(metaB, u);
    const dXZ = Math.hypot(kB.rootX - kA.rootX, kB.rootZ - kA.rootZ);
    const dPh = Math.abs(kB.phase - kA.phase);
    const dLf = Math.abs(kB.lift - kA.lift);
    const cGlobal = 2.4 * dXZ + 2.2 * dPh + 3.0 * dLf;
    if (cGlobal < fbCost) { fbCost = cGlobal; fbF = f; }
    if (dXZ <= 0.85) {
      const c = 1.0 * dXZ + 3.2 * dPh + 5.0 * dLf;
      if (c < bestCost) { bestCost = c; bestF = f; }
    }
  }
  const chosenF = bestCost < 1e8 ? bestF : fbF;
  const uB0 = chosenF / (metaB.nFrames - 1);
  const kB0 = sampleAuntKinAt(metaB, uB0);
  const dx = kA.rootX - kB0.rootX;
  const dz = kA.rootZ - kB0.rootZ;
  // Exact 01c analytical road slope dY so boots stay locked to 0.00 mm on snow throughout rootOff decay!
  const dy = (0.0054624 * dx - 0.0986615 * dz) / 0.9951060;
  const vCalm = estimateLocalSpeed(metaA, uA);
  const vBrisk = estimateLocalSpeed(metaB, uB0);
  const initRate = Math.max(0.58, Math.min(0.84, vCalm / Math.max(0.45, vBrisk)));
  return { uB0, initOff: [dx, dy, dz], initRate };
}

function updateAuntProximityAndGuided(s, dtStep, airNow, ts) {
  if (SCENE !== '01c-dusk-corner') return;
  const actors = s.actors;

  // 1. Locate calm walking Aunt (if any) & update guidedSim's live Aunt obstacle capsule
  const auntEv = actors.find((a) => (a.id === 'aunt_seedance_hybrid' || a.id === 'aunt_seedance_return') && !a.held);
  const metaA = auntEv ? renderer.getActorMeta?.(auntEv.id) : null;
  let auntLivePos = null, auntLiveNeck = null;
  if (auntEv && metaA) {
    const passKey = `${auntEv.id}:${auntEv.passId}`;
    if (auntReact.active && auntReact.passKey !== passKey) {
      auntReact.active = false;
      auntReact.passKey = null;
      auntReact.w = 0;
    }
    const uEffA = auntReact.active ? auntReact.uA : auntEv.u;
    const kA = sampleAuntKinAt(metaA, uEffA);
    if (auntReact.active && auntReact.w > 0.01) {
      const metaB = renderer.getActorMeta?.(auntReact.targetId);
      if (metaB) {
        const kB = sampleAuntKinAt(metaB, auntReact.uB);
        const bw = auntReact.w, ro = auntReact.rootOff;
        auntLivePos = [
          kA.rootX * (1 - bw) + (kB.rootX + ro[0]) * bw,
          kA.rootY * (1 - bw) + (kB.rootY + ro[1]) * bw,
          kA.rootZ * (1 - bw) + (kB.rootZ + ro[2]) * bw,
        ];
        auntLiveNeck = [
          kA.neck[0] * (1 - bw) + (kB.neck[0] + ro[0]) * bw,
          kA.neck[1] * (1 - bw) + (kB.neck[1] + ro[1]) * bw,
          kA.neck[2] * (1 - bw) + (kB.neck[2] + ro[2]) * bw,
        ];
      }
    }
    if (!auntLivePos) {
      auntLivePos = [kA.rootX, kA.rootY, kA.rootZ];
      auntLiveNeck = kA.neck;
    }
  } else if (auntReact.active) {
    auntReact.active = false;
    auntReact.passKey = null;
    auntReact.w = 0;
  }
  guidedSim?.setAuntState(auntLivePos);

  // 2. Step Guided Interceptor and inject into s.actors (replacing scripted louver_interceptor cleanly)
  shown.dockProgress = 0;
  if (guidedSim && guidedSim.isActive()) {
    const gRes = guidedSim.step(dtStep, airNow.wind);
    // Remove any overlapping scripted louver_interceptor so there is strictly one craft in the sky
    for (let i = actors.length - 1; i >= 0; i--) {
      if (actors[i].id === 'louver_interceptor') actors.splice(i, 1);
    }
    if (gRes) {
      if (gRes.mode === 'launching') {
        actors.push({
          id: 'louver_interceptor',
          u: gRes.launchU,
          env: 1,
          duration: 13.0,
          start: ts - gRes.launchT,
          passId: 'guided_launch',
          held: false,
        });
      } else {
        if (gRes.mode === 'docking') {
          shown.dockProgress = gRes.dockProgress ?? 0;
          // Drive wall_hangar door synchronized to docking stage (opens on approach, holds wide open during stow, closes cleanly after latch!)
          if (gRes.hangarU != null) {
            const wh = actors.find((a) => a.id === 'wall_hangar');
            if (wh) {
              wh.u = gRes.hangarU;
              wh.idle = gRes.hangarU <= 0.001;
              wh.held = false;
              wh.passId = 'guided_dock_hangar';
              wh.start = 0;
              wh.duration = 12.0;
            } else {
              actors.push({
                id: 'wall_hangar',
                u: gRes.hangarU,
                env: 1,
                duration: 12.0,
                start: 0,
                passId: 'guided_dock_hangar',
                held: false,
                idle: gRes.hangarU <= 0.001,
              });
            }
          }
        }
        if (gRes.env > 0.001) {
          actors.push({
            id: 'louver_interceptor',
            u: 0.31,
            env: gRes.env,
            duration: 13.0,
            start: 0,
            passId: gRes.mode === 'docking' ? 'guided_dock' : 'guided_live',
            held: false,
            guidedPose: gRes,
          });
        }
      }
    }
  }

  // 3. Resolve live airborne interceptor position & velocity (from EITHER Guided flight OR scripted launch!)
  let dronePos = null, droneVel = [0, 0, 0], droneAirborne = false;
  const intEv = actors.find((a) => a.id === 'louver_interceptor' && !a.held && a.env > 0.05);
  if (intEv) {
    if (intEv.guidedPose) {
      dronePos = intEv.guidedPose.pos;
      droneVel = intEv.guidedPose.vel || [0, 0, 0];
      droneAirborne = (intEv.guidedPose.wakeActive ?? 1) > 0.15;
    } else {
      const metaInt = renderer.getActorMeta?.('louver_interceptor');
      if (metaInt) {
        const fp = Math.min(metaInt.nFrames - 1.0001, Math.max(0, intEv.u * (metaInt.nFrames - 1)));
        const f0 = Math.floor(fp), f1 = Math.min(metaInt.nFrames - 1, f0 + 1), fr = fp - f0;
        const o0 = f0 * 16, o1 = f1 * 16, a = metaInt.anchors;
        const wake = a[o0 + 11] * (1 - fr) + a[o1 + 11] * fr;
        if (wake > 0.20) {
          dronePos = [a[o0] * (1 - fr) + a[o1] * fr, a[o0 + 1] * (1 - fr) + a[o1 + 1] * fr, a[o0 + 2] * (1 - fr) + a[o1 + 2] * fr];
          droneVel = [a[o0 + 4] * (1 - fr) + a[o1 + 4] * fr, a[o0 + 5] * (1 - fr) + a[o1 + 5] * fr, a[o0 + 6] * (1 - fr) + a[o1 + 6] * fr];
          droneAirborne = true;
        }
      }
    }
  }

  // 3b. Check whether the airborne interceptor is currently hovering inside Aunt's crossing/doorway path!
  const curAuntBlk = events.getEntities?.()?.aunt?.block || 'west';
  const prevBlocked = !!shown.auntPathBlock?.blocked;
  const pathBlock = evalAuntPathBlocked(dronePos, droneAirborne, curAuntBlk);
  shown.auntPathBlock = pathBlock;
  if (prevBlocked !== !!pathBlock.blocked && hotspotSys?.getActiveId?.() === 'aunt_door') {
    hotspotSys.update();
  }

  // If an ambient/unreacted Aunt is just about to step out (still hidden behind door jamb, u < 0.035)
  // while the interceptor is ALREADY blocking her path, hold her indoors instead of walking into the drone!
  if (auntEv && !auntReact.active && pathBlock.blocked && auntEv.u < 0.035) {
    events.cancelCue?.(auntEv.id);
    const idxA = actors.indexOf(auntEv);
    if (idxA >= 0) actors.splice(idxA, 1);
    shown.auntReaction = null;
    return;
  }

  // 4. Proximity trigger & smooth graceful Calm -> Hasty cross-fade advancement!
  if (auntEv && metaA && auntLiveNeck) {
    const passKey = `${auntEv.id}:${auntEv.passId}`;
    const targetId = auntEv.id === 'aunt_seedance_return' ? 'aunt_swing_brisk_return' : 'aunt_swing_brisk';
    const metaB = renderer.getActorMeta?.(targetId);
    if (!metaB && !eagerActors) ensureActorMounted(targetId);

    if (!auntReact.active && metaB && droneAirborne && dronePos && auntEv.u >= 0.015 && auntEv.u <= 0.96) {
      const dx = dronePos[0] - auntLiveNeck[0];
      const dy = dronePos[1] - auntLiveNeck[1];
      const dz = dronePos[2] - auntLiveNeck[2];
      const dist3 = Math.hypot(dx, dy, dz) || 1e-4;
      const distXZ = Math.hypot(dx, dz);
      const droneAgl = dronePos[1] - auntLivePos[1];
      // Predictive approach speed (positive when interceptor is swooping toward Aunt!)
      const vClosing = -(droneVel[0] * dx + droneVel[1] * dy + droneVel[2] * dz) / dist3;
      const leadM = Math.min(3.6, Math.max(0, vClosing - 0.7) * 1.15);
      // Responsive proximity + oncoming-swoop trigger (7.2m static, up to ~10.8m when swooping fast at her!)
      if ((dist3 < 7.2 + leadM && droneAgl < 6.4) || (distXZ < 6.5 + leadM * 0.85 && droneAgl < 6.0)) {
        const match = findBestBriskMatch(metaA, auntEv.u, metaB);
        auntReact.active = true;
        auntReact.passKey = passKey;
        auntReact.srcId = auntEv.id;
        auntReact.targetId = targetId;
        auntReact.elapsed = 0;
        auntReact.uA = auntEv.u;
        auntReact.uB = match.uB0;
        auntReact.startU = match.uB0;
        auntReact.initRate = match.initRate;
        auntReact.initOff = match.initOff;
        auntReact.rootOff = match.initOff.slice();
        auntReact.w = 0;
        auntReact.startled = 1.0;
        auntReact.durA = metaA.duration || 16.875;
        auntReact.durB = metaB.duration || 7.958;
      }
    }

    if (auntReact.active && auntReact.passKey === passKey) {
      const dtR = Math.max(0, Math.min(0.08, dtStep));
      auntReact.elapsed += dtR;

      // Crisp yet C1-smooth cubic cross-fade (0.44s) with immediate visual response & zero dead lag!
      const smooth3s = (x) => { const c = Math.max(0, Math.min(1, x)); return c * c * (3 - 2 * c); };
      const w = smooth3s(auntReact.elapsed / 0.44);
      auntReact.w = w;

      // Velocity-matched playback ramp: brisk matches calm speed on frame 0 and accelerates smoothly to 1.0x in 0.52s!
      const rateB = auntReact.initRate + (1.0 - auntReact.initRate) * smooth3s(auntReact.elapsed / 0.52);
      const rateA = 1.0 + 0.42 * smooth3s(auntReact.elapsed / 0.44);
      auntReact.uA = Math.min(0.999, auntReact.uA + (dtR * rateA) / auntReact.durA);
      auntReact.uB = Math.min(1.0, auntReact.uB + (dtR * rateB) / auntReact.durB);

      // Decay exact initial XZ+slope root offset imperceptibly over 1.4s (0.00 mm seam at trigger!)
      const offKeep = 1.0 - smooth3s(auntReact.elapsed / 1.4);
      auntReact.rootOff = [
        auntReact.initOff[0] * offKeep,
        auntReact.initOff[1] * offKeep,
        auntReact.initOff[2] * offKeep,
      ];
      auntReact.startled = Math.max(0, 1.0 - smooth3s((auntReact.elapsed - 0.35) / 2.2));

      // Drive calm frame smoothly in lockstep during cross-fade, and attach GPU blend payload!
      auntEv.u = auntReact.uA;
      auntEv.blend = {
        targetId: auntReact.targetId,
        uB: auntReact.uB,
        w: auntReact.w,
        startU: auntReact.startU,
        rootOff: auntReact.rootOff,
        startled: auntReact.startled,
      };

      // Cleanly complete the Aunt crossing once her hasty sprint reaches the opposite block!
      if (auntReact.uB >= 0.999) {
        events.completeCue?.(auntEv.id, auntEv.start);
        auntReact.active = false;
        auntReact.passKey = null;
        auntReact.w = 0;
      }
    }
  }
  shown.auntReaction = auntReact.active
    ? { active: true, srcId: auntReact.srcId, targetId: auntReact.targetId, w: auntReact.w, uB: auntReact.uB, elapsed: auntReact.elapsed }
    : null;
}

if (SCENE === '01c-dusk-corner') {
  window.__scene01cDirector = {
    enterGuided: enterGuidedInterceptor,
    exitGuided: exitGuidedInterceptor,
    returnToHangar: returnInterceptorToHangar,
    toggleGuided: toggleGuidedInterceptor,
    guideUV: commandGuidedByUV,
    getGuidedState: () => guidedSim?.getGuidedState?.() ?? null,
    getAuntReaction: () => ({ ...auntReact }),
    getAuntPathBlock: () => ({ ...(shown.auntPathBlock || { blocked: false, reason: null }) }),
    fireEvent: (id) => {
      if (id === 'aunt_next') {
        if (shown.auntPathBlock?.blocked) {
          return { blocked: true, reason: shown.auntPathBlock.reason };
        }
        return events.fireEntityNext?.('aunt', { at: Date.now() / 1000, source: 'director' });
      }
      return events.fire(id, { at: Date.now() / 1000, source: 'director' });
    },
    getWorldState: () => ({ entities: events.getEntities?.(), patches: events.getPatches?.() }),
  };
}

// ---------------------------------------------------------------- the loop
const shown = { s: null, t: 0, fps: 0, auntReaction: null, auntPathBlock: { blocked: false, reason: null } };
let extraPath = 0, lastT = null, lastWall = performance.now();

// Deterministic playback of real 3D XPBD wet-cloth washer clips (2 active machines: W2 heavy darks, W3 whites/towels):
//   - Normal wash cycle: plays authentic 12 s wet tumble -> brake stop -> delayed top-drop & rest pause.
//   - Spin extraction (`washer_spin`, hotkey 8) on W3: plays Track 2 exact physical sequence:
//       0.0..2.0 s   : spin-up ramp (f 0..24) — wet towels plaster flat against 360 deg stainless wall
//       2.0..12.67 s : peak high-speed extraction (seamless 32-frame loops of f 24..56) + motion blur + cabinet vibration
//       12.67..15.17 s: motor cut -> drum brakes cleanly to FULL STOP (f 56..86) + settle rock (f 86..91)
//       15.17..20.0 s: DRUM COMPLETELY STOPPED (0 RPM) -> wet clothes peel off top ceiling one by one & drop heavily!
function evalWashers(ts, s) {
  const cfg = bundle.washers;
  if (!cfg?.items?.length) return null;
  const nF = cfg.frames ?? 144;
  const fps = cfg.fps ?? 12;
  const clipDur = (nF - 1) / fps; // ~11.92 s real-time clip
  const st = cfg.spin_track ?? { slot: 2, ramp_end: 24, loop_start: 24, loop_end: 56, stop_frame: 88 };
  const spinT = s.spinT ?? -1;
  const spinDur = s.spinDur ?? 20.0;

  const items = cfg.items.map((w, idx) => {
    const isSpin = w.spin_slot != null && spinT >= 0 && spinT <= spinDur;
    let trackSlot = w.slot ?? idx;
    let framePos = 0;
    let spinBlur = 0;
    let vibU = 0;
    let ledI = 0.86 + 0.08 * Math.sin(ts * 1.4 + idx * 2.1);

    if (isSpin) {
      trackSlot = w.spin_slot;
      const tRamp = st.ramp_end / fps;                         // 2.0 s (f 0 -> 24)
      const tailFrames = (nF - 1) - st.loop_end;               // 143 - 56 = 87 frames = 7.25 s (brake + full stop + delayed top-drop!)
      const tTail = tailFrames / fps;                          // 7.25 s
      const tHoldEnd = Math.max(tRamp, spinDur - tTail);       // ~12.75 s
      const loopLen = Math.max(1, st.loop_end - st.loop_start); // 32 frames = 2.667 s (exact 9 turns!)

      if (spinT < tRamp) {
        const u = spinT / tRamp;
        framePos = u * st.ramp_end;
        spinBlur = Math.max(0, (u - 0.35) / 0.65) * 0.72;
        vibU = Math.sin(ts * 88.0) * spinBlur * 0.00010;
      } else if (spinT < tHoldEnd) {
        const uLoop = ((spinT - tRamp) * fps) % loopLen;
        framePos = st.loop_start + uLoop;
        spinBlur = 0.82;
        vibU = Math.sin(ts * 96.0) * 0.00012;
      } else {
        // Exact 1:1 physical coast-down -> FULL STOP (f 86..91) -> delayed top-cloth peel & gravity drop (f 96..143)!
        const fTail = (spinT - tHoldEnd) * fps;
        framePos = Math.min(nF - 1, st.loop_end + fTail);
        // Motion blur & cabinet shudder die smoothly to 0 BEFORE drum reaches full stop at f=86!
        const brakeProg = Math.min(1, Math.max(0, (framePos - st.loop_end) / Math.max(1, st.stop_frame - st.loop_end - 4)));
        const rem = Math.pow(1 - brakeProg, 1.8);
        spinBlur = 0.82 * rem;
        vibU = Math.sin(ts * (96.0 * (0.4 + 0.6 * rem))) * 0.00012 * rem;
      }
      // Blinking green SPIN indicator while extracting; steady green once drum stops and clothes settle!
      ledI = spinBlur > 0.05
        ? (0.55 + 0.85 * (0.5 + 0.5 * Math.sin(ts * 10.5)))
        : 0.92;
    } else {
      // Normal real-time wet-cloth wash stroke + settled rest pause between strokes
      const pauseS = w.pause_s ?? 2.5;
      const period = clipDur + pauseS;
      const tLoc = (((ts + (w.phase_off ?? 0)) % period) + period) % period;
      framePos = tLoc < clipDur ? Math.min(nF - 1, tLoc * fps) : (nF - 1);
    }

    return {
      roi_uv: w.roi_uv,
      led_uv: w.led_uv,
      led_rgb: w.led_rgb,
      ledR: 0.00042,
      trackSlot,
      framePos,
      spinBlur,
      vibU,
      ledI,
    };
  });
  return {
    cols: cfg.cols ?? 24,
    rows_per_track: cfg.rows_per_track ?? 6,
    tracks: cfg.tracks ?? 3,
    frames: nF,
    items,
  };
}
const clock = document.getElementById('clock');
const osdTime = document.getElementById('osd-time');
const rfEl = document.getElementById('rf');
const rateEl = document.getElementById('rate');
let lastHudSec = -1;
const pad2 = (n) => String(n).padStart(2, '0');
function formatLocalCam(ms) {
  // Native street camera clock in local scene time (configured via bundle.stream.tz_offset_h, default UTC+1)
  const d = new Date(ms + tzOffsetMs);
  return `${pad2(d.getUTCDate())}-${pad2(d.getUTCMonth() + 1)}-${d.getUTCFullYear()}  ${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())}`;
}
// lastCapTick, lastRenderSig, forceNextRender hoisted above guided-carrier hooks
let aeEvCur = 0.0; // live smoothed auto-exposure offset in EV (0.3 s attack / 2.0 s recovery)
function frame() {
  if (streamDestroyed) return;
  const dpr = Math.min(devicePixelRatio || 1, touchPan?.isActive?.() ? 1.5 : 2);
  let w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (touchPan?.isActive?.() && w > 1920) {
    h = Math.max(2, Math.round(h * (1920 / w)) & ~1);
    w = 1920;
  }
  let resized = false;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; resized = true; }
  // Fixed 1080p aspect-preserving sensor raster when Live IP Stream is active (saves up to 4x GPU on Retina!)
  let sw = w, sh = h;
  if (view.ipStream) {
    const sc = Math.min(1, 1920 / Math.max(1, w), 1080 / Math.max(1, h));
    sw = Math.max(2, Math.round(w * sc) & ~1);
    sh = Math.max(2, Math.round(h * sc) & ~1);
  }
  const tRaw = view.at ?? Date.now() / 1000;
  const effFps = view.camfps > 0 ? view.camfps : 0;
  const capTick = effFps > 0 ? Math.floor(tRaw * effFps) : -1;
  const t = effFps > 0 ? capTick / effFps : tRaw;
  const ts = view.freeze ? Math.floor(t / 60) * 60 : t;
  const nowWall = performance.now(); shown.fps += (1000 / Math.max(1, nowWall - lastWall) - shown.fps) * 0.05; lastWall = nowWall;
  const renderSig = `${sw}x${sh}|${view.at}|${view.ipStream?1:0}|${view.split}|${view.noise}|${view.snow}|${view.rain}|${view.fog}|${view.wall}|${view.far}|${view.alley}|${view.wind}|${view.freeze}|${view.iso}|${view.chroma}|${view.rowNoise}|${view.pedestal}|${view.sharp}|${view.sat}|${view.comp}|${view.camfps}|${view.mtfBlur}|${view.glare}|${view.tempNoise}|${view.autoExp}|${view.mountShake}|${view.neon}|${view.awning}|${rtLight.enabled?1:0}`;
  const isInteractive = resized || forceNextRender || guidedClickDirty || !!rtDrag || (rtLight.enabled && rtLight.orbit) || !!carrierSim?.isActive() || renderSig !== lastRenderSig;
  if ((effFps > 0 || view.at != null) && !isInteractive && (view.at != null || capTick === lastCapTick) && renderer.presentHeld?.()) {
    // True render-once-per-camera-tick (and hold deterministic ?at= frame without overwriting temporal history!)
    if (guidedSim?.isActive()) renderGuidedHud();
    if (!streamDestroyed) streamRafId = requestAnimationFrame(frame);
    return;
  }
  forceNextRender = false;
  guidedClickDirty = false;
  lastCapTick = capTick;
  lastRenderSig = renderSig;
  const s = events.evaluate(ts, { wall: view.wall, far: view.far, alley: view.alley, wind: view.wind });
  if (!eagerActors && s.actors?.length) {
    for (const a of s.actors) {
      if (!renderer.hasActor?.(a.id)) ensureActorMounted(a.id);
    }
  }
  // A wind set by hand or a gust fired by hand carries the air further than the schedule's wind would have: keep the sum.
  const dtFrame = lastT !== null && ts > lastT && ts - lastT < 0.5 ? ts - lastT : 0;
  if (dtFrame > 0) extraPath += (s.wind - s.wind0) * dtFrame;
  lastT = ts; shown.s = s; shown.t = t;
  const airNow = air(ts, s.wind, extraPath);
  updateAuntProximityAndGuided(s, dtFrame > 0 ? dtFrame : (effFps > 0 ? 1 / effFps : 1 / 60), airNow, ts);
  renderGuidedHud();
  const pl = s.primaryLight;
  const evSpec = pl?.spec ?? primaryLightSpec;
  const sensorHz = effFps > 0 ? effFps : 30;
  const washersState = evalWashers(ts, s);
  // Wave 2: Scene-metered Auto-Exposure (±0.34 EV, 0.3s attack / 2.0s recovery, gain-linked AGC noise, deterministic for ?at=)
  // In dense fog or heavy snowfall, a sweeping headlight cone fills the camera's metering zone with bright forward-scattered veil,
  // pulling AE slightly lower and lifting optical veiling glare / lens halation!
  const hlEnv = pl ? pl.env : 0;
  const wallDip = Math.max(0, 1.0 - (s.wall ?? 1.0));
  const farDip = Math.max(0, 1.0 - (s.far ?? 1.0));
  const airDensityLoad = isNightDry ? 1.0 : Math.min(2.2, 0.65 * Math.max(0, view.fog) + 0.35 * Math.max(0, view.snow) / 0.4);
  const hlScatterScale = isNightDry ? 1.0 : (0.78 + 0.22 * airDensityLoad);
  const targetEv = Math.max(-0.31, Math.min(0.24, -0.22 * hlEnv * hlScatterScale + (isNightDry ? 0.16 * wallDip + 0.08 * farDip : 0.18 * wallDip)));
  const hlGlareBoost = isNightDry ? 0.0 : hlEnv * Math.max(0, airDensityLoad - 0.5) * 0.48;
  const hlVeilBoost = isNightDry ? 0.0 : hlEnv * Math.max(0, airDensityLoad - 0.5) * 0.0052;
  if (view.autoExp <= 0.001) {
    aeEvCur = 0.0;
  } else if (view.at != null || dtFrame <= 0) {
    aeEvCur = targetEv * view.autoExp;
  } else {
    const tgtScaled = targetEv * view.autoExp;
    const tau = tgtScaled < aeEvCur ? 0.30 : 2.00;
    aeEvCur += (tgtScaled - aeEvCur) * (1.0 - Math.exp(-dtFrame / tau));
  }
  const aeGain = Math.pow(2.0, aeEvCur);
  const isoWithAgc = (view.iso ?? 1.0) * Math.pow(Math.max(aeGain, 0.72), 0.75);
  // Wave 2: Physical damped camera-mount shudder (pole wind sway on 01C <=0.65px; rigid wall on 02A with tiny passing-car rumble <=0.16px)
  let shakeX = 0.0, shakeY = 0.0;
  if (view.mountShake > 0.001 && !view.freeze) {
    const tSh = ts % 86400;
    if (isNightDry) {
      // Rigid masonry wall mount: zero wind sway, brief tiny sub-pixel rumble only while a car passes!
      const carRumble = Math.min(1.0, hlEnv * 1.4) * 0.15 * view.mountShake;
      shakeX = (Math.sin(tSh * 47.0) * 0.65 + Math.sin(tSh * 71.3 + 1.1) * 0.35) * carRumble;
      shakeY = (Math.cos(tSh * 53.1 + 0.4) * 0.7 + Math.sin(tSh * 83.7) * 0.3) * carRumble * 0.8;
    } else {
      // Elevated street pole mount: damped low-frequency 1-3 Hz gust sway (<=0.65 px in gusts, ~0 in calm air)
      const wPow = Math.pow(Math.max(0, s.wind), 1.55);
      const amp = Math.min(0.65, 0.06 + 0.58 * wPow) * view.mountShake * (s.wind > 0.05 ? 1.0 : 0.0);
      shakeX = (Math.sin(tSh * 7.2) * 0.55 + Math.sin(tSh * 14.9 + 1.3) * 0.32 + Math.sin(tSh * 21.7 + 2.4) * 0.13) * amp;
      shakeY = (Math.sin(tSh * 8.9 + 0.8) * 0.50 + Math.cos(tSh * 17.1 + 0.2) * 0.35 + Math.sin(tSh * 25.3) * 0.15) * amp * 0.62;
    }
  }
  const barrelK = view.ipStream ? ipProfile.barrelK : 0.0;
  if (hasRelight && rtLight.enabled && rtDrag === 'move' && rtDragRay && rtDragTargetT !== null && rtDragSmoothT !== null) {
    // Silky-smooth 3D depth glide while screen XY stays 0.00-px locked to the cursor ray!
    rtDragSmoothT += (rtDragTargetT - rtDragSmoothT) * 0.22;
    rtLight.pos = [rtDragRay[0] * rtDragSmoothT, rtDragRay[1] * rtDragSmoothT, rtDragRay[2] * rtDragSmoothT];
    rtLight.syncDir();
  }
  if (hasRelight && rtLight.enabled && rtLight.orbit) {
    // Smooth cinematic figure-8 3D sweep strictly in clear air (1.6-2.6 m in front of the facade,
    // cleanly below the awning overhang and clear of the right building corner & sign pole!).
    if (rtLight._orbitStartT == null) rtLight._orbitStartT = tRaw;
    const ph0 = rtLight.orbitPhase0 ?? -1.15;
    const ph = ph0 + (tRaw - rtLight._orbitStartT) * 0.36;
    const ox = -0.10 + 2.25 * Math.sin(ph);
    const oy = -0.25 + 0.28 * Math.sin(ph * 2.0);
    const oz = 9.85 + 0.40 * Math.cos(ph) - 0.55 * Math.sin(ph);
    rtLight.pos = [ox, oy, oz];
    if (rtLight.isSpot) {
      rtLight.target = [ox * 0.72 + 0.4, -0.65, 12.6 + 0.6 * Math.sin(ph)];
    }
    rtLight.syncDir();
  } else {
    rtLight._orbitStartT = null;
  }
  // Step 02A Guided Autonomous Carrier (120 Hz active suspension, 4WS, wet tire tracks & garage world state)
  let carrierFrame = null;
  if (carrierSim) {
    const garAct = s.actors?.find((a) => a.id === 'alley_garage_parka');
    carrierSim.syncGarageEvent(!!garAct && garAct.env > 0.01, garAct?.u ?? 0);
    if (carrierSim.isActive()) {
      const dtCar = dtFrame > 0 ? dtFrame : (effFps > 0 ? 1 / effFps : 1 / 60);
      carrierFrame = carrierSim.step(dtCar);
      if (carrierFrame) {
        carrierFrame.groundFrame = CARRIER_GROUND_FRAME;
      } else if (!carrierSim.isActive()) {
        exitGuidedCarrier();
      }
    }
    lastCarrierFrame = carrierFrame;
    renderCarrierHud(carrierFrame);
    if (carrierFrame && hotspotSys?.getActiveId?.() === 'carrier_live') {
      hotspotSys.reposition();
    }
  }
  renderer.draw({
    res: [sw, sh], wallI: s.wall, farI: s.far, alleyI: s.alley, windLevel: s.wind, path: windPath(ts) + extraPath, exposure: s.exposure,
    t: ts % 86400,                                      // wraps at UTC midnight; precise enough in a float until then
    frame: (effFps > 0 ? capTick : Math.floor(t * sensorHz)) % 4096,
    split: view.split, noise: view.noise, snow: view.snow, rain: view.rain, fog: view.fog,
    iso: isoWithAgc, chroma: view.chroma, rowNoise: view.rowNoise, pedestal: view.pedestal,
    sharp: view.sharp, sat: view.sat, comp: view.comp,
    mtfBlur: view.mtfBlur, glare: view.glare * (1.0 + hlGlareBoost), tempNoise: view.tempNoise,
    sub420: view.ipStream ? 1.0 : 0.0,
    veilLift: view.ipStream ? (ipProfile.veilLift + hlVeilBoost) : hlVeilBoost,
    caStr: 1.0,
    aeGain, shakeX, shakeY, barrelK,
    rtLight: hasRelight ? rtLight : null,
    evI: pl ? pl.env : 0,
    evK: pl ? pl.pos * ((evSpec?.keys ?? 1) - 1) : 0,
    evGrid: [evSpec?.cols ?? 1, evSpec?.rows ?? 1],
    evSpec: evSpec ?? null,
    actors: s.actors,
    recentActors: s.recentActors,
    carrier: carrierFrame,
    washers: washersState,
    puddle: bundle.puddle ?? null,
    neonMode: view.neon,
    awningMode: view.awning,
    printAge: view.printage,
    patches: s.patches,
    air: airNow,
  });
  audio.update(s, view, ts);
  audio.updateCarrier?.(carrierFrame, dtFrame);
  const hudTick = Math.floor(tRaw * 2);
  if (hudTick !== lastHudSec) {
    lastHudSec = hudTick;
    const ms = Math.floor(tRaw * 1000);
    const iso = new Date(ms).toISOString();
    clock.textContent = `${iso.slice(0, 10)} ${iso.slice(11, 19)} UTC`;
    if (osdTime) drawCamOsd(osdTime, formatLocalCam(ms));
    if (rfEl) {
      const dbm = Math.round(-63.5 - s.wind * 2.2 - view.comp * 14.0 + Math.sin(tRaw * 0.37) * 0.8);
      rfEl.textContent = `RX ${dbm} dBm`;
    }
    if (rateEl) {
      const baseMbps = (4.55 + view.snow * 0.65 + (s.active.length ? 0.32 : 0)) * Math.pow(1 - view.comp * 0.86, 1.35) + Math.sin(tRaw * 0.71) * 0.06;
      const mbps = Math.max(0.25, baseMbps).toFixed(2);
      rateEl.textContent = `${mbps} Mb/s H.265`;
    }
  }
  if (!streamDestroyed) streamRafId = requestAnimationFrame(frame);
}
streamRafId = requestAnimationFrame(frame);
// ---------------------------------------------------------------- Server-Authoritative JIT Event Stream (SSE)
const cleanupTimers = new Map();
const mountInFlight = new Map();

async function applyServerCue(msg) {
  if (!msg || !msg.op) return;
  if (msg.op === 'hello' || msg.op === 'world_state') {
    events.applyWorldState({ patches: msg.patches, entities: msg.entities });
    return;
  }
  if (msg.op === 'release_hold') {
    events.hold(msg.token, null);
    if (!events.get(msg.token)?.persistent) {
      events.removeSpec(msg.token);
      renderer.unmountActor?.(msg.token);
    }
    return;
  }
  if (msg.op !== 'cue' && msg.op !== 'hold') return;

  const { token, spec } = msg;
  if (cleanupTimers.has(token)) { clearTimeout(cleanupTimers.get(token)); cleanupTimers.delete(token); }
  if (msg.audio_url) audio.setCarSampleUrl(msg.audio_url);

  // Dynamically fetch & mount signed JIT assets strictly when triggered by the server!
  if (spec?.kind === 'actor' && msg.blob_url && !renderer.hasActor?.(token)) {
    let p = mountInFlight.get(token);
    if (!p) {
      p = (async () => {
        const [ab, tEntries] = await Promise.all([
          (await fetch(msg.blob_url, { cache: 'no-store' })).arrayBuffer(),
          msg.textures_signed
            ? Promise.all(Object.entries(msg.textures_signed).map(async ([k, u]) => [k, await (SCENE === '01c-dusk-corner' ? imageUrl(u) : dataImageUrl(u))]))
            : Promise.resolve([]),
        ]);
        await renderer.mountActor?.(token, ab, Object.fromEntries(tEntries), spec);
      })().finally(() => mountInFlight.delete(token));
      mountInFlight.set(token, p);
    }
    await p;
  } else if (spec?.kind === 'light_atlas' && msg.blob_url) {
    const bmp = await imageUrl(msg.blob_url);
    await renderer.setLightAtlas?.(bmp);
  }

  if (spec) events.upsertSpec(spec);
  if (msg.op === 'hold') {
    events.hold(token, msg.held_u);
  } else {
    events.fire(token, { at: msg.start_utc, duration: msg.duration_s, dark_s: msg.dark_s, source: msg.source || 'server' });
    // Destroy ephemeral GPU buffers & drop runtime spec cleanly after the event finishes
    // (skip wall-clock TTL when running under deterministic ?at= / window.sceneFrame clock!).
    if (msg.ephemeral && view.at == null) {
      const ttlMs = Math.max(1500, Math.round(((msg.start_utc + msg.duration_s) - (Date.now() / 1000) + 12.0) * 1000));
      cleanupTimers.set(token, setTimeout(() => {
        if (events.getHold(token) === null) {
          events.removeSpec(token);
          renderer.unmountActor?.(token);
        }
        cleanupTimers.delete(token);
      }, ttlMs));
    }
  }
}

if (serverMode) {
  const es = new EventSource(`/api/stream/${encodeURIComponent(SCENE)}`);
  es.onmessage = (ev) => {
    try { applyServerCue(JSON.parse(ev.data)); } catch (err) { console.warn('SSE cue error:', err); }
  };
}

// Public hooks for headless captures & local debugging (hidden completely when ENABLE_DEBUG=0!)
window.sceneFrame = (t) => new Promise((done) => { view.at = t; forceNextRender = true; requestAnimationFrame(() => requestAnimationFrame(() => done(t))); });
window.sceneView = view;
if (debugEnabled) {
  if (serverMode) {
    // Wrap fire/hold so headless judges (movement_eval, actor_motion, audit_actor) can still trigger any event cleanly!
    const rawFire = events.fire.bind(events);
    const rawHold = events.hold.bind(events);
    window.sceneEvents = {
      ...events,
      async fire(id, opts = {}) {
        if (events.get(id) && (events.get(id).kind !== 'actor' || renderer.hasActor?.(id))) {
          return rawFire(id, opts);
        }
        const r = await fetch(`/api/debug/${encodeURIComponent(SCENE)}/fire`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id, at: opts.at, lead_s: 0, skip_couples: !!opts.skipCouples }),
        });
        if (!r.ok) return false;
        const { cue } = await r.json();
        await applyServerCue(cue);
        return true;
      },
      async hold(id, u) {
        if (u == null) {
          await fetch(`/api/debug/${encodeURIComponent(SCENE)}/hold`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id, u: null }),
          }).catch(() => {});
          rawHold(id, null);
          return;
        }
        if (events.get(id) && (events.get(id).kind !== 'actor' || renderer.hasActor?.(id))) {
          rawHold(id, u);
          return;
        }
        const r = await fetch(`/api/debug/${encodeURIComponent(SCENE)}/hold`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id, u }),
        });
        if (r.ok) {
          const { cue } = await r.json();
          await applyServerCue(cue);
        }
      },
    };
  } else {
    window.sceneEvents = events;
  }
}

soundBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  audio.toggle();
});
let isAdminMode = params.get('admin') === '1';
const btnDebug = document.getElementById('btn-debug');
function syncAdminUI() {
  document.body.classList.toggle('is-admin', isAdminMode);
  if (btnDebug) btnDebug.textContent = isAdminMode ? 'ADMIN' : 'CONTROLS';
  if (dbg?.setAdmin) dbg.setAdmin(isAdminMode);
}
syncAdminUI();

addEventListener('keydown', (e) => {
  if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
  if (e.shiftKey && (e.key === 'A' || e.key === 'a') && debugEnabled) {
    isAdminMode = !isAdminMode;
    syncAdminUI();
    if (!dbg || !dbg.isOpen()) debugPanel();
    return;
  }
  if (e.key === 'c' && debugEnabled && isAdminMode) view.split = view.split ? 0 : 0.5;
  if (e.key === 'n' && debugEnabled) view.noise = view.noise ? 0 : 1;
  if (e.key === 's' && debugEnabled) view.snow = view.snow ? 0 : 0.4;
  if (e.key === 'Escape' && guidedSim?.isGuided()) {
    if (guidedSim.isDocking?.()) exitGuidedInterceptor();
    else returnInterceptorToHangar();
    return;
  }
  if (e.key === 'Escape' && carrierSim?.isActive()) {
    if (carrierSim.isExiting?.()) exitGuidedCarrier();
    else sendBackGuidedCarrier();
    return;
  }
  if ((e.key === 'h' || e.key === 'H') && carrierSim?.isActive()) { honkGuidedCarrier(); return; }
  if (e.key === 'f' && debugEnabled) view.fog = view.fog ? 0 : 1;
  if (e.key === 'h') { document.body.classList.toggle('bare'); hotspotSys?.update?.(); }
  if (e.key === 'd' && debugEnabled) debugPanel();
  if (isEmbedded && (e.key === '[' || e.key === ']')) {
    try { window.parent.postMessage({ type: 'is:key', key: e.key }, '*'); } catch {}
  }
});

// Controls / Admin panel button (hidden only when server explicitly sets ENABLE_DEBUG=0)
if (btnDebug && debugEnabled) {
  btnDebug.hidden = false;
  btnDebug.addEventListener('click', (e) => { e.stopPropagation(); debugPanel(); });
}
async function debugPanel() {
  if (!debugEnabled) return;
  if (dbg) {
    const open = dbg.toggle();
    if (btnDebug) btnDebug.classList.toggle('on', !!open);
    hotspotSys?.update?.();
    return;
  }
  const sound = () => { audio.ensureOn(); };
  let debugApi = null;
  if (serverMode) {
    try {
      const r = await fetch(`/api/debug/${encodeURIComponent(SCENE)}/catalog`, { cache: 'no-store' });
      if (r.ok) {
        const cat = await r.json();
        debugApi = {
          specs: cat.events,
          fire: (id, opts = {}) => fetch(`/api/debug/${encodeURIComponent(SCENE)}/fire`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              id,
              ...(opts.at != null ? { at: opts.at, lead_s: 0 } : {}),
              ...(opts.skipCouples ? { skip_couples: true } : {}),
            }),
          }),
          hold: (id, u) => fetch(`/api/debug/${encodeURIComponent(SCENE)}/hold`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id, u }),
          }),
          setQuiet: (q) => fetch(`/api/debug/${encodeURIComponent(SCENE)}/quiet`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ quiet: !!q }),
          }),
        };
      }
    } catch {}
  }
  dbg = (await import('./debug.js?v=20261207p')).create({
    view, events, shown, sound, renderer: document.body.dataset.renderer,
    hasAlley: !!bundle.has_alley,
    hasNeon: !!(bundle.events?.open_neon || Object.values(bundle.events ?? {}).some((e) => e.neon)),
    rtLight: hasRelight ? rtLight : null,
    defaults: { snow: sceneDefaults.snow ?? 0.4, fog: sceneDefaults.fog ?? 1, ...camDefaults },
    debugApi,
    isAdmin: isAdminMode,
    guidedInterceptor: guidedInterceptorApi,
    guidedCarrier: guidedCarrierApi,
  });
  if (btnDebug) btnDebug.classList.toggle('on', !!(dbg && dbg.isOpen()));
}
if (debugEnabled && (params.has('debug') || params.has('controls') || params.has('admin'))) debugPanel();

window.__IS_TOGGLE_AUDIO = () => audio.toggle();
if (isEmbedded) {
  window.addEventListener('message', (ev) => {
    const d = ev.data;
    if (!d || d.type !== 'is:cmd') return;
    if (d.cmd === 'setIp') view.setIpStream(!!d.value);
    else if (d.cmd === 'toggleAudio') audio.toggle();
    else if (d.cmd === 'toggleControls') debugPanel();
    else if (d.cmd === 'teardown') teardownStream();
  });
  window.addEventListener('pagehide', teardownStream);
  // Notify persistent parent shell that WebGPU scene is live and ready to reveal
  requestAnimationFrame(() => {
    try {
      window.parent.postMessage({
        type: 'is:ready',
        scene: SCENE,
        rtsp: document.getElementById('rtsp')?.textContent || '',
        ipStream: !!view.ipStream,
        audioState: audio?.state?.() || 'off',
        debugOpen: !!(dbg && dbg.isOpen && dbg.isOpen()),
      }, '*');
    } catch {}
  });
}

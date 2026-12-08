#!/usr/bin/env node
// Server-Authoritative World State & Just-In-Time (JIT) Event Director (`server/director.mjs`).
//
// Zero-dependency Node ESM HTTP + SSE server that keeps the event catalog, schedules, and world state
// strictly on the server so viewers inspecting DevTools / Network / JS cannot infer available or upcoming events.
//
// Environment variables:
//   PORT          HTTP listen port (default: 8731)
//   HOST          Bind host (default: 127.0.0.1)
//   ENABLE_DEBUG  '1' (default local dev) exposes debug.js & /api/debug/*;
//                 '0' (production deployment) hides debug screen (404), strips all non-persistent events from
//                     bootstrap, blocks direct static access to bundle.json / actor_*.bin / event_*.jpg / sfx_*.mp3,
//                     and serves triggered event assets strictly via short-lived HMAC-signed /api/blob/<token> URLs!
//   BLOB_SECRET   HMAC signing key for ephemeral blob tokens (random per boot if omitted)
//   WORLD_STATE   Path to persistent world-state JSON file (default: server/world_state.json)
import { createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { createReadStream, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const WEB_DIR = join(ROOT, 'web');
const SCENES_DIR = join(ROOT, 'scenes');
const PORT = Number(process.env.PORT || 8731);
const HOST = process.env.HOST || '127.0.0.1';
const ENABLE_DEBUG = process.env.ENABLE_DEBUG !== '0' && process.env.ENABLE_DEBUG !== 'false';
const BLOB_SECRET = process.env.BLOB_SECRET || randomBytes(32).toString('hex');
const STATE_PATH = resolve(process.env.WORLD_STATE || join(ROOT, 'server/world_state.json'));
const SEED = 1301;
const PRE_CUE_LEAD_S = 6.0;    // push signed JIT asset cue 6 s before scheduled start_utc
const BLOB_TTL_S = 90;         // ephemeral signed blob URLs expire after 90 s (240 s for persistent idle props)

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.bin': 'application/octet-stream',
  '.mp3': 'audio/mpeg',
  '.ogg': 'audio/ogg',
  '.wav': 'audio/wav',
  '.mp4': 'video/mp4',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.ktx2': 'image/ktx2',
};

// ------------------------------------------------------------------ 1. HMAC-signed ephemeral blob tokens
function signBlob(scene, relPath, ttlS = BLOB_TTL_S) {
  const exp = Math.floor(Date.now() / 1000) + ttlS;
  const payload = Buffer.from(JSON.stringify({ s: scene, f: relPath, e: exp })).toString('base64url');
  const sig = createHmac('sha256', BLOB_SECRET).update(payload).digest('base64url');
  return `/api/blob/${payload}.${sig}`;
}

function verifyBlob(token) {
  const dot = token.indexOf('.');
  if (dot <= 0) return null;
  const payload = token.slice(0, dot);
  const sig = token.slice(dot + 1);
  const want = createHmac('sha256', BLOB_SECRET).update(payload).digest('base64url');
  const a = Buffer.from(sig), b = Buffer.from(want);
  if (a.length !== b.length || !timingSafeEqual(a, b)) return null;
  try {
    const obj = JSON.parse(Buffer.from(payload, 'base64url').toString('utf8'));
    if (!obj || typeof obj.s !== 'string' || typeof obj.f !== 'string') return null;
    if (Date.now() / 1000 > obj.e) return null;
    return obj;
  } catch {
    return null;
  }
}

// ------------------------------------------------------------------ 2. Persistent World State store
function loadWorldState() {
  if (existsSync(STATE_PATH)) {
    try {
      return JSON.parse(readFileSync(STATE_PATH, 'utf8'));
    } catch {}
  }
  return { version: 1, scenes: {} };
}

const worldState = loadWorldState();

function ensureSceneState(scene, cat = null) {
  if (!worldState.scenes[scene]) {
    worldState.scenes[scene] = { patches: {}, entities: {}, recent_actors: [], history: [], quiet: false };
  }
  const st = worldState.scenes[scene];
  if (!st.entities || typeof st.entities !== 'object') st.entities = {};
  const initEnts = cat?.bundle?.initial_entities;
  if (initEnts && typeof initEnts === 'object') {
    for (const [eid, def] of Object.entries(initEnts)) {
      if (!st.entities[eid]) {
        st.entities[eid] = { ...def, in_transit: false, transit_to: null };
      } else {
        // Clear stale in_transit left over from a previous server crash/restart
        if (st.entities[eid].in_transit && !inFlightEntities.has(`${scene}:${eid}`)) {
          st.entities[eid].in_transit = false;
          st.entities[eid].transit_to = null;
        }
      }
    }
  }
  return st;
}

const inFlightEntities = new Set(); // `${scene}:${entityId}` live while actor is actively walking

function matchesRequiresState(st, spec) {
  if (!spec?.entity) return true;
  const ent = st.entities?.[spec.entity];
  if (!ent) return true;
  if (ent.in_transit) return false;
  if (spec.requires_state && typeof spec.requires_state === 'object') {
    for (const [k, v] of Object.entries(spec.requires_state)) {
      if (ent[k] !== v) return false;
    }
  }
  return true;
}

function saveWorldState() {
  mkdirSync(resolve(STATE_PATH, '..'), { recursive: true });
  const tmp = `${STATE_PATH}.tmp`;
  writeFileSync(tmp, JSON.stringify(worldState, null, 2) + '\n');
  renameSync(tmp, STATE_PATH);
}

// ------------------------------------------------------------------ 3. Private Scene Event Catalog (server-only!)
const sceneCatalogs = new Map(); // scene -> { bundle, specsById, propIdMap }

const hash = (n) => {
  let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b);
  x ^= x >>> 13;
  x = Math.imul(x, 0xc2b2ae35);
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
};
const h2 = (a, b) => hash(Math.imul(a | 0, 73856093) ^ Math.imul(b | 0, 19349663) ^ SEED);

const LEGACY_CHANNELS = {
  lantern_stutter: {
    id: 'lantern_stutter', kind: 'channel', label: 'Lantern stutter', hotkey: '2',
    channel: 'wall', effect: 'stutter', lead_s: 0, duration_s: 1.6,
    schedule: { mode: 'ambient', period_s: 14, prob: 0.3, offset_s: 1, jitter_s: 9, duration_range_s: [0.3, 2.1], salt: 30 },
    audio: 'ballast_crackle', tags: ['electrical'],
  },
  lantern_dropout: {
    id: 'lantern_dropout', kind: 'channel', label: 'Lantern dropout', hotkey: '3',
    channel: 'wall', effect: 'dropout', dark_s: 3.5, lead_s: 0, duration_s: 9.0,
    schedule: { mode: 'ambient', period_s: 400, offset_s: 30, jitter_s: 330, dark_range_s: [2.5, 5.5], salt: 40 },
    audio: 'ballast_crackle', tags: ['electrical', 'darkness'],
  },
  wind_gust: {
    id: 'wind_gust', kind: 'channel', label: 'Gust of wind', hotkey: '4',
    channel: 'wind', effect: 'gust', lead_s: 0, duration_s: 14.0,
    schedule: { mode: 'cued' }, tags: ['weather'],
  },
};

function loadSceneCatalog(scene) {
  const bPath = join(SCENES_DIR, scene, 'bundle/bundle.json');
  if (!existsSync(bPath)) return null;
  const mtime = statSync(bPath).mtimeMs;
  const cached = sceneCatalogs.get(scene);
  if (cached && cached.mtime === mtime) return cached;

  const bundle = JSON.parse(readFileSync(bPath, 'utf8'));
  const raw = bundle.events ?? {};
  const list = [];
  const seen = new Set();
  for (const [key, spec] of Object.entries(raw)) {
    if (!spec || typeof spec !== 'object') continue;
    const id = spec.id ?? key;
    const kind = spec.kind ?? (spec.file ? 'light_atlas' : 'channel');
    list.push({
      id, kind,
      label: spec.label ?? (id === 'headlights' ? 'Car headlights' : id.replace(/_/g, ' ')),
      hotkey: spec.hotkey ?? (id === 'headlights' ? '1' : null),
      url_param: spec.url_param ?? (id === 'headlights' ? 'car' : id),
      lead_s: spec.lead_s ?? (id === 'headlights' ? 1.5 : 0),
      duration_s: spec.duration_s ?? (id === 'headlights' ? 8.5 : 6.0),
      schedule: spec.schedule ?? (id === 'headlights'
        ? { mode: 'ambient', period_s: 540, offset_s: 60, jitter_s: 400, salt: 70 }
        : { mode: 'cued' }),
      tags: spec.tags ?? [],
      ...spec,
      id, kind,
    });
    seen.add(id);
  }
  if (!list.some((e) => e.kind === 'channel')) {
    for (const [id, spec] of Object.entries(LEGACY_CHANNELS)) {
      if (!seen.has(id)) list.push({ ...spec });
    }
  }
  list.sort((a, b) => (a.hotkey ? Number(a.hotkey) : 999) - (b.hotkey ? Number(b.hotkey) : 999));

  // Assign stable opaque runtime IDs for persistent scenery props when ENABLE_DEBUG=0
  const propIdMap = new Map();
  let pIdx = 0;
  for (const sp of list) {
    if (sp.kind === 'actor' && sp.persistent) {
      propIdMap.set(sp.id, ENABLE_DEBUG ? sp.id : `prop_${pIdx++}`);
    }
  }
  const rec = { scene, mtime, bundle, specs: list, specsById: new Map(list.map((s) => [s.id, s])), propIdMap };
  sceneCatalogs.set(scene, rec);
  return rec;
}

// Sanitized client bootstrap: strips ALL non-persistent events, schedules, labels, tags & secret assets!
function buildClientBootstrap(cat) {
  const st = ensureSceneState(cat.scene, cat);
  const { events: _privateEvents, ...safeBase } = cat.bundle;
  const persistentEvents = {};
  for (const sp of cat.specs) {
    if (sp.kind === 'actor' && sp.persistent) {
      const pubId = cat.propIdMap.get(sp.id);
      const texSigned = sp.textures
        ? Object.fromEntries(Object.entries(sp.textures).filter(([, f]) => !!f).map(([k, f]) => [k, signBlob(cat.scene, f, 3600)]))
        : undefined;
      persistentEvents[pubId] = {
        id: pubId,
        kind: 'actor',
        persistent: true,
        loop: !!sp.loop,
        duration_s: sp.duration_s,
        fps: sp.fps,
        verts: sp.verts,
        tris: sp.tris,
        frames: sp.frames,
        machine: !!sp.machine,
        flying: !!sp.flying,
        foliage: !!sp.foliage,
        neon: !!sp.neon,
        awning: !!sp.awning,
        garage: !!sp.garage,
        courier: !!sp.courier,
        mount: sp.mount,
        audio: sp.audio,
        blob_url: sp.file ? signBlob(cat.scene, sp.file, 3600) : undefined,
        textures_signed: texSigned,
      };
    }
  }
  return {
    ...safeBase,
    events: persistentEvents,
    server_director: {
      enabled: true,
      debug_enabled: ENABLE_DEBUG,
      server_utc: Date.now() / 1000,
      world_state: {
        patches: st.patches,
        entities: st.entities,
        recent_actors: st.recent_actors.filter((r) => (Date.now() / 1000) - r.ended_utc <= 660),
        quiet: !!st.quiet,
      },
    },
  };
}

// Build an opaque JIT cue payload with short-lived HMAC-signed blob URLs
function buildCuePayload(cat, spec, { startUtc, durationS, darkS, seed, source, heldU = null }) {
  const isPersistent = spec.kind === 'actor' && spec.persistent;
  // Persistent props reuse their already-mounted opaque prop ID; transient actors get a fresh random token!
  const token = isPersistent
    ? cat.propIdMap.get(spec.id)
    : (ENABLE_DEBUG ? spec.id : `ev_${randomBytes(4).toString('hex')}`);

  const texSigned = (!isPersistent && spec.textures)
    ? Object.fromEntries(Object.entries(spec.textures).filter(([, f]) => !!f).map(([k, f]) => [k, signBlob(cat.scene, f, BLOB_TTL_S)]))
    : undefined;

  const runtimeSpec = {
    id: token,
    kind: spec.kind,
    duration_s: durationS ?? spec.duration_s,
    lead_s: spec.lead_s ?? 0,
    dark_s: darkS ?? spec.dark_s ?? 3.5,
    channel: spec.channel,
    effect: spec.effect,
    keys: spec.keys,
    cols: spec.cols,
    rows: spec.rows,
    car: spec.car,
    k_flake: spec.k_flake,
    k: spec.k,
    audio: spec.audio,
    persistent: isPersistent,
    loop: !!spec.loop,
    machine: !!spec.machine,
    flying: !!spec.flying,
    foliage: !!spec.foliage,
    neon: !!spec.neon,
    awning: !!spec.awning,
    garage: !!spec.garage,
    courier: !!spec.courier,
    mount: spec.mount,
    footsteps: spec.footsteps,
    leaves_patch: spec.leaves_patch,
    entity: spec.entity,
    requires_state: spec.requires_state,
    sets_state: spec.sets_state,
  };
  if (ENABLE_DEBUG) runtimeSpec.label = spec.label;

  const payload = {
    op: heldU !== null ? 'hold' : 'cue',
    token,
    ephemeral: !isPersistent && spec.kind === 'actor',
    start_utc: startUtc,
    duration_s: durationS ?? spec.duration_s,
    dark_s: darkS ?? spec.dark_s ?? 3.5,
    seed: seed ?? 7,
    source: source ?? 'server',
    held_u: heldU,
    spec: runtimeSpec,
  };
  if (!isPersistent && spec.file) {
    payload.blob_url = signBlob(cat.scene, spec.file, BLOB_TTL_S);
  }
  if (texSigned) payload.textures_signed = texSigned;
  if (spec.audio === 'car_engine' && existsSync(join(SCENES_DIR, cat.scene, 'bundle/sfx_car_pass.mp3'))) {
    payload.audio_url = signBlob(cat.scene, 'sfx_car_pass.mp3', BLOB_TTL_S);
  }
  return payload;
}

// ------------------------------------------------------------------ 4. SSE Clients & Server Ambient Scheduler
const sseClients = new Map(); // scene -> Set<res>
const dispatchedSlots = new Set(); // `${scene}:${specId}:${slot}` to avoid double-pushing scheduled events

function broadcast(scene, msg) {
  const set = sseClients.get(scene);
  if (!set || !set.size) return;
  const wire = `data: ${JSON.stringify(msg)}\n\n`;
  for (const res of set) {
    try { res.write(wire); } catch {}
  }
}

function dispatchEvent(cat, spec, opts = {}) {
  const nowS = Date.now() / 1000;
  const startUtc = opts.startUtc ?? (nowS + (opts.leadS ?? (spec.kind === 'actor' && !spec.persistent ? 0.35 : 0)));
  const durationS = opts.durationS ?? spec.duration_s;
  const darkS = opts.darkS ?? spec.dark_s ?? 3.5;
  const cue = buildCuePayload(cat, spec, { startUtc, durationS, darkS, seed: opts.seed ?? 7, source: opts.source ?? 'server', heldU: opts.heldU ?? null });
  broadcast(cat.scene, cue);

  // Also dispatch coupled child/parent events automatically on the server (so client never needs `couples`!)
  if (opts.heldU == null && !opts.skipCouples && spec.couples?.length) {
    for (const c of spec.couples) {
      const target = cat.specsById.get(c.id);
      if (!target) continue;
      const cOff = c.offset_s ?? 0;
      const childCue = buildCuePayload(cat, target, {
        startUtc: startUtc + cOff,
        durationS: target.duration_s,
        darkS: target.dark_s ?? 3.5,
        seed: opts.seed ?? 7,
        source: 'server',
      });
      broadcast(cat.scene, childCue);
    }
  }

  // Record persistent world-state side effects (entity transit lock + arrival state transition!)
  if (opts.heldU == null) {
    const stNow = ensureSceneState(cat.scene, cat);
    if (spec.entity) {
      const ent = stNow.entities[spec.entity] || (stNow.entities[spec.entity] = { block: 'west', trips: 0, last_walk_utc: null });
      ent.in_transit = true;
      ent.transit_to = spec.sets_state?.block ?? null;
      inFlightEntities.add(`${cat.scene}:${spec.entity}`);
      broadcast(cat.scene, { op: 'world_state', patches: stNow.patches, entities: stNow.entities });
    }
    const endDelayMs = Math.max(200, Math.round((startUtc + durationS - nowS) * 1000));
    setTimeout(() => {
      const st = ensureSceneState(cat.scene, cat);
      let dirty = false;
      if (spec.leaves_patch) {
        st.patches[spec.leaves_patch] = 1;
        dirty = true;
      }
      if (spec.entity) {
        const ent = st.entities[spec.entity] || (st.entities[spec.entity] = { block: 'west', trips: 0, last_walk_utc: null });
        if (spec.sets_state && typeof spec.sets_state === 'object') {
          Object.assign(ent, spec.sets_state);
        }
        ent.in_transit = false;
        ent.transit_to = null;
        ent.trips = (ent.trips || 0) + 1;
        ent.last_walk_utc = startUtc + durationS;
        inFlightEntities.delete(`${cat.scene}:${spec.entity}`);
        dirty = true;
      }
      if (spec.kind === 'actor' && spec.footsteps?.length) {
        st.recent_actors.push({
          id: cue.token,
          footsteps: spec.footsteps,
          duration_s: durationS,
          ended_utc: startUtc + durationS,
          passId: `srv:${Math.round(startUtc)}`,
        });
        st.recent_actors = st.recent_actors.slice(-6);
        dirty = true;
      }
      st.history.push({ id: spec.id, start_utc: startUtc, ended_utc: startUtc + durationS, source: opts.source ?? 'server' });
      if (st.history.length > 100) st.history = st.history.slice(-100);
      if (dirty) {
        saveWorldState();
        broadcast(cat.scene, { op: 'world_state', patches: st.patches, entities: st.entities });
      }
    }, endDelayMs);
  }
  return cue;
}

function ambientSlot(spec, slot) {
  const sc = spec.schedule;
  if (!sc || sc.mode !== 'ambient') return null;
  const salt = sc.salt ?? 50;
  if (sc.prob != null && h2(slot, salt) >= sc.prob) return null;
  const start = slot * sc.period_s + (sc.offset_s ?? 0) + h2(slot, salt + 1) * (sc.jitter_s ?? 0);
  const durationS = sc.duration_range_s
    ? sc.duration_range_s[0] + h2(slot, salt + 2) * (sc.duration_range_s[1] - sc.duration_range_s[0])
    : spec.duration_s;
  const darkS = sc.dark_range_s
    ? sc.dark_range_s[0] + h2(slot, salt + 1) * (sc.dark_range_s[1] - sc.dark_range_s[0])
    : (spec.dark_s ?? 3.5);
  return { start, durationS, darkS, seed: slot };
}

// 1 Hz server-side scheduler tick — only runs for scenes with active viewers!
setInterval(() => {
  const nowS = Date.now() / 1000;
  for (const [scene, clients] of sseClients.entries()) {
    if (!clients.size) continue;
    const cat = loadSceneCatalog(scene);
    if (!cat) continue;
    const st = ensureSceneState(scene, cat);
    if (st.quiet) continue;
    for (const spec of cat.specs) {
      if (!spec.schedule) continue;
      if (!matchesRequiresState(st, spec)) continue;
      if (spec.schedule.mode === 'at_utc') {
        const key = `${scene}:${spec.id}:utc:${spec.schedule.utc_s}`;
        if (!dispatchedSlots.has(key) && spec.schedule.utc_s - nowS <= PRE_CUE_LEAD_S && spec.schedule.utc_s + spec.duration_s > nowS) {
          dispatchedSlots.add(key);
          dispatchEvent(cat, spec, { startUtc: spec.schedule.utc_s, source: 'at_utc' });
        }
      } else if (spec.schedule.mode === 'ambient') {
        const base = Math.floor(nowS / spec.schedule.period_s);
        for (const sIdx of [base, base + 1]) {
          const w = ambientSlot(spec, sIdx);
          if (!w) continue;
          // Use shared entity slot key when an entity alternates directions on the same schedule!
          const key = spec.entity ? `${scene}:entity:${spec.entity}:${sIdx}` : `${scene}:${spec.id}:${sIdx}`;
          if (!dispatchedSlots.has(key) && w.start - nowS <= PRE_CUE_LEAD_S && w.start + w.durationS > nowS) {
            dispatchedSlots.add(key);
            dispatchEvent(cat, spec, { startUtc: w.start, durationS: w.durationS, darkS: w.darkS, seed: w.seed, source: 'ambient' });
          }
        }
      }
    }
  }
  if (dispatchedSlots.size > 2000) dispatchedSlots.clear();
}, 1000);

// ------------------------------------------------------------------ 5. HTTP + SSE Router
function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolveBody) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      try { resolveBody(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')); }
      catch { resolveBody({}); }
    });
  });
}

function serveFile(req, res, absPath, cacheControl = 'no-store') {
  if (!existsSync(absPath) || !statSync(absPath).isFile()) {
    res.writeHead(404); res.end('Not found'); return;
  }
  const st = statSync(absPath);
  const ct = MIME[extname(absPath).toLowerCase()] || 'application/octet-stream';
  const rangeHdr = req.headers.range;
  if (rangeHdr && typeof rangeHdr === 'string' && rangeHdr.startsWith('bytes=')) {
    const m = rangeHdr.match(/^bytes=(\d*)-(\d*)$/);
    if (!m) {
      res.writeHead(416, { 'Content-Range': `bytes */${st.size}` });
      res.end();
      return;
    }
    let start = m[1] === '' ? 0 : Number.parseInt(m[1], 10);
    let end = m[2] === '' ? st.size - 1 : Number.parseInt(m[2], 10);
    if (m[1] === '' && m[2] !== '') {
      const suffix = Number.parseInt(m[2], 10);
      start = Math.max(0, st.size - suffix);
      end = st.size - 1;
    }
    if (Number.isNaN(start) || Number.isNaN(end) || start > end || start >= st.size) {
      res.writeHead(416, { 'Content-Range': `bytes */${st.size}` });
      res.end();
      return;
    }
    end = Math.min(end, st.size - 1);
    res.writeHead(206, {
      'Content-Type': ct,
      'Content-Range': `bytes ${start}-${end}/${st.size}`,
      'Content-Length': end - start + 1,
      'Accept-Ranges': 'bytes',
      'Cache-Control': cacheControl,
    });
    if (req.method === 'HEAD') { res.end(); return; }
    createReadStream(absPath, { start, end }).pipe(res);
    return;
  }
  res.writeHead(200, {
    'Content-Type': ct,
    'Content-Length': st.size,
    'Accept-Ranges': 'bytes',
    'Cache-Control': cacheControl,
  });
  if (req.method === 'HEAD') { res.end(); return; }
  createReadStream(absPath).pipe(res);
}

// Block direct static snooping of private event files in production (ENABLE_DEBUG=0)!
function isProtectedStaticPath(urlPath) {
  if (ENABLE_DEBUG) return false;
  if (urlPath === '/debug.js') return true;
  if (/^\/scenes\/[^/]+\/motion\//.test(urlPath)) return true;
  if (/^\/scenes\/[^/]+\/bundle\/(bundle\.json|actor_.*\.(bin|jpg|png)|event_.*|sfx_.*)$/.test(urlPath)) return true;
  return false;
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  const p = decodeURIComponent(url.pathname);

  // 1. Public API: sanitized scene bootstrap
  const mBoot = p.match(/^\/api\/scene\/([A-Za-z0-9_-]+)\/bootstrap$/);
  if (mBoot && req.method === 'GET') {
    const cat = loadSceneCatalog(mBoot[1]);
    if (!cat) return sendJson(res, 404, { error: 'unknown scene' });
    return sendJson(res, 200, buildClientBootstrap(cat));
  }

  // 2. Public API: SSE event & world-state stream
  const mSse = p.match(/^\/api\/stream\/([A-Za-z0-9_-]+)$/);
  if (mSse && req.method === 'GET') {
    const scene = mSse[1];
    const cat = loadSceneCatalog(scene);
    if (!cat) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache, no-transform',
      'Connection': 'keep-alive',
    });
    if (!sseClients.has(scene)) sseClients.set(scene, new Set());
    sseClients.get(scene).add(res);
    const st = ensureSceneState(scene, cat);
    res.write(`data: ${JSON.stringify({ op: 'hello', server_utc: Date.now() / 1000, patches: st.patches, entities: st.entities, debug_enabled: ENABLE_DEBUG })}\n\n`);
    const ka = setInterval(() => { try { res.write(': keepalive\n\n'); } catch {} }, 25000);
    req.on('close', () => { clearInterval(ka); sseClients.get(scene)?.delete(res); });
    return;
  }

  // 3. Public API: HMAC-verified ephemeral blob delivery
  const mBlob = p.match(/^\/api\/blob\/([A-Za-z0-9_.-]+)$/);
  if (mBlob && req.method === 'GET') {
    const info = verifyBlob(mBlob[1]);
    if (!info) { res.writeHead(403); res.end('Expired or invalid blob token'); return; }
    const bundleRoot = resolve(SCENES_DIR, info.s, 'bundle');
    const target = resolve(bundleRoot, info.f);
    if (!target.startsWith(bundleRoot)) { res.writeHead(403); res.end('Forbidden'); return; }
    return serveFile(req, res, target, 'private, max-age=60');
  }

  // 4. Debug API (100% hidden with 404 when ENABLE_DEBUG=0!)
  if (p.startsWith('/api/debug/')) {
    if (!ENABLE_DEBUG) { res.writeHead(404); res.end('Not found'); return; }
    const mCat = p.match(/^\/api\/debug\/([A-Za-z0-9_-]+)\/catalog$/);
    if (mCat && req.method === 'GET') {
      const cat = loadSceneCatalog(mCat[1]);
      if (!cat) return sendJson(res, 404, { error: 'unknown scene' });
      const st = ensureSceneState(mCat[1], cat);
      return sendJson(res, 200, {
        scene: mCat[1],
        quiet: !!st.quiet,
        patches: st.patches,
        entities: st.entities,
        events: cat.specs.map((sp) => ({
          id: sp.id, kind: sp.kind, label: sp.label, hotkey: sp.hotkey,
          duration_s: sp.duration_s, persistent: !!sp.persistent, loop: !!sp.loop,
          channel: sp.channel, schedule: sp.schedule, tags: sp.tags,
          entity: sp.entity, requires_state: sp.requires_state, sets_state: sp.sets_state,
        })),
      });
    }
    const mFire = p.match(/^\/api\/debug\/([A-Za-z0-9_-]+)\/fire$/);
    if (mFire && req.method === 'POST') {
      const cat = loadSceneCatalog(mFire[1]);
      if (!cat) return sendJson(res, 404, { error: 'unknown scene' });
      const body = await readBody(req);
      const st = ensureSceneState(mFire[1], cat);
      let spec = cat.specsById.get(body.id);
      // Smart world-state entity trigger: e.g. { entity: 'aunt' } or { id: 'aunt_next' } picks the direction matching current block!
      if (!spec && (body.entity || (typeof body.id === 'string' && body.id.endsWith('_next')))) {
        const entId = body.entity || body.id.slice(0, -5);
        spec = cat.specs.find((sp) => sp.entity === entId && matchesRequiresState(st, sp));
        if (!spec) return sendJson(res, 409, { error: `entity ${entId} currently in transit or no matching transition`, entities: st.entities });
      }
      if (!spec) return sendJson(res, 404, { error: `unknown event ${body.id}` });
      const cue = dispatchEvent(cat, spec, {
        startUtc: typeof body.at === 'number' ? body.at : undefined,
        leadS: typeof body.lead_s === 'number' ? body.lead_s : 0.15,
        skipCouples: !!body.skip_couples,
        source: 'debug',
      });
      return sendJson(res, 200, { ok: true, cue, entities: st.entities });
    }
    const mHold = p.match(/^\/api\/debug\/([A-Za-z0-9_-]+)\/hold$/);
    if (mHold && req.method === 'POST') {
      const cat = loadSceneCatalog(mHold[1]);
      if (!cat) return sendJson(res, 404, { error: 'unknown scene' });
      const body = await readBody(req);
      const spec = cat.specsById.get(body.id);
      if (!spec) return sendJson(res, 404, { error: `unknown event ${body.id}` });
      if (body.u == null) {
        broadcast(cat.scene, { op: 'release_hold', token: cat.propIdMap.get(spec.id) || spec.id });
        return sendJson(res, 200, { ok: true, released: true });
      }
      const cue = dispatchEvent(cat, spec, { heldU: Math.min(1, Math.max(0, Number(body.u))), source: 'debug_hold' });
      return sendJson(res, 200, { ok: true, cue });
    }
    const mQuiet = p.match(/^\/api\/debug\/([A-Za-z0-9_-]+)\/quiet$/);
    if (mQuiet && req.method === 'POST') {
      const body = await readBody(req);
      const st = ensureSceneState(mQuiet[1]);
      st.quiet = !!body.quiet;
      saveWorldState();
      return sendJson(res, 200, { ok: true, quiet: st.quiet });
    }
    const mPatch = p.match(/^\/api\/debug\/([A-Za-z0-9_-]+)\/patch$/);
    if (mPatch && req.method === 'POST') {
      const body = await readBody(req);
      const st = ensureSceneState(mPatch[1]);
      if (body.level <= 0) delete st.patches[body.id];
      else st.patches[body.id] = Math.min(1, Number(body.level ?? 1));
      saveWorldState();
      broadcast(mPatch[1], { op: 'world_state', patches: st.patches });
      return sendJson(res, 200, { ok: true, patches: st.patches });
    }
    const mVotes = p.match(/^\/api\/debug\/([A-Za-z0-9_-]+)\/motion-votes$/);
    if (mVotes) {
      const vdir = resolve(SCENES_DIR, mVotes[1], 'motion', 'review');
      const vfile = join(vdir, 'human_votes.json');
      if (req.method === 'GET') {
        if (!existsSync(vfile)) return sendJson(res, 200, { ok: true, votes: [] });
        try { return sendJson(res, 200, { ok: true, ...JSON.parse(readFileSync(vfile, 'utf8')) }); }
        catch { return sendJson(res, 200, { ok: true, votes: [] }); }
      }
      if (req.method === 'POST') {
        const body = await readBody(req);
        mkdirSync(vdir, { recursive: true });
        const data = { updated_at: new Date().toISOString(), votes: Array.isArray(body.votes) ? body.votes : [], summary: body.summary || [] };
        writeFileSync(vfile, JSON.stringify(data, null, 2) + '\n');
        return sendJson(res, 200, { ok: true, count: data.votes.length });
      }
    }
    return sendJson(res, 404, { error: 'unknown debug endpoint' });
  }

  // 5. Static web assets (with production protection on private event binaries & debug.js!)
  const cleanP = p === '/' ? '/index.html' : p;
  if (isProtectedStaticPath(cleanP)) {
    res.writeHead(cleanP === '/debug.js' ? 404 : 403);
    res.end(cleanP === '/debug.js' ? 'Not found' : 'Protected asset — requires server trigger');
    return;
  }
  const rel = normalize(cleanP).replace(/^(\.\.[/\\])+/, '').replace(/^[/\\]+/, '');
  // Resolve web/ first, and follow web/scenes -> scenes/ cleanly
  let absPath = resolve(WEB_DIR, rel);
  if (!existsSync(absPath) && rel.startsWith('scenes/')) {
    absPath = resolve(ROOT, rel);
  }
  if (!absPath.startsWith(WEB_DIR) && !absPath.startsWith(SCENES_DIR)) {
    res.writeHead(403); res.end('Forbidden'); return;
  }
  serveFile(req, res, absPath);
});

server.listen(PORT, HOST, () => {
  const scenes = existsSync(SCENES_DIR) ? readdirSync(SCENES_DIR).filter((d) => existsSync(join(SCENES_DIR, d, 'bundle/bundle.json'))) : [];
  console.log(`Open Scenes Director listening on http://${HOST}:${PORT} | ENABLE_DEBUG=${ENABLE_DEBUG ? 1 : 0} | scenes=[${scenes.join(', ')}]`);
});

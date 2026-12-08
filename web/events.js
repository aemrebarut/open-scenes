// Unified Event Director (web/events.js): data-driven timeline, cued triggers, overlapping events, and clue hooks.
//
// Supports four physical event kinds declared in scene.json -> bundle.json["events"]:
//   - channel     : modulates scene channels (wall, far, wind, exposure, crackle) — stutter, dropout, gust, anomaly
//   - light_atlas : dynamic proxy-rendered light sweep (headlights, window light, flashlight, siren)
//   - actor       : dynamic 3D entity pass (walking human, dog, drone, articulated machine)
//   - state_patch : persistent or toggleable hyper-real scene mutation / clue decal (footprints, cracked shutter, note)
//
// Every event may be scheduled deterministically on the shared UTC clock (mode: "ambient"), triggered at an exact UTC
// moment (mode: "at_utc"), or fired on demand by the debug panel or game/investigation layer (mode: "cued").

const hash = (n) => {
  let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b);
  x ^= x >>> 13;
  x = Math.imul(x, 0xc2b2ae35);
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
};
const smooth = (x) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };

// Default channel events for legacy bundles that only declared bundle.events.headlights.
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

export function normalizeEvents(bundle) {
  const raw = bundle?.events ?? {};
  const list = [];
  const seen = new Set();
  for (const [key, spec] of Object.entries(raw)) {
    if (!spec || typeof spec !== 'object') continue;
    const id = spec.id ?? key;
    const kind = spec.kind ?? (spec.file ? 'light_atlas' : 'channel');
    const norm = {
      id,
      kind,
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
    };
    norm.id = id;
    norm.kind = kind;
    list.push(norm);
    seen.add(id);
  }
  // Backfill standard channel events only if the bundle has no channel events declared yet (legacy bundles).
  if (!list.some((e) => e.kind === 'channel')) {
    for (const [id, spec] of Object.entries(LEGACY_CHANNELS)) {
      if (!seen.has(id)) list.push({ ...spec });
    }
  }
  // Stable UI ordering: by hotkey if present, otherwise declaration order.
  list.sort((a, b) => {
    const ka = a.hotkey ? Number(a.hotkey) : 999;
    const kb = b.hotkey ? Number(b.hotkey) : 999;
    return ka !== kb ? ka - kb : 0;
  });
  return list;
}

export function createEventDirector(bundle, { seed = 1301, serverMode = false } = {}) {
  const h2 = (a, b) => hash(Math.imul(a | 0, 73856093) ^ Math.imul(b | 0, 19349663) ^ seed);
  const vnoise = (t, c) => { const i = Math.floor(t), f = smooth(t - i); return h2(i, c) * (1 - f) + h2(i + 1, c) * f; };
  const fbm = (t, c) => 0.5 * vnoise(t, c) + 0.3 * vnoise(t * 2.13, c + 1) + 0.2 * vnoise(t * 4.71, c + 2);

  // In serverMode, never inject legacy client-side ambient channels (server owns all schedules & triggers!).
  const specs = serverMode ? normalizeEvents({ events: bundle?.events ?? {} }).filter((s) => !LEGACY_CHANNELS[s.id] || bundle?.events?.[s.id]) : normalizeEvents(bundle);
  const byId = new Map(specs.map((s) => [s.id, s]));

  // Runtime state: manually/server-fired cues, scrubber holds, persistent patch mutations, entity locations, history & subscribers.
  const cues = new Map();       // id -> { start, duration, dark_s, seed, source, params }
  const holds = new Map();      // id -> number in [0, 1]
  const suppressed = new Set(); // event ids suppressed from ambient/at_utc/coupled scheduling (e.g. scripted courier while player drives guided carrier!)
  const patches = new Map();    // patchId -> level in [0, 1]
  const entities = new Map();   // entityId -> { block, trips, last_walk_utc, in_transit, transit_to }
  const serverRecent = [];      // recent finished actors synced from server world_state on join
  const activePrev = new Map(); // id -> { startedAt, source }
  const finishedEarly = new Set(); // passKey strings completed early (e.g. hasty Aunt dash finishing ahead of calm schedule)
  const historyBuf = [];        // ring buffer of recent { id, kind, startedAt, endedAt, source, tags }
  const listeners = new Set();
  let quiet = false;

  const storageKey = bundle?.id ? `infs_entities:${bundle.id}` : 'infs_entities:default';
  const persistEntities = () => {
    if (serverMode || typeof localStorage === 'undefined') return;
    try {
      const obj = {};
      for (const [k, v] of entities.entries()) {
        obj[k] = { ...v, in_transit: false, transit_to: null };
      }
      localStorage.setItem(storageKey, JSON.stringify(obj));
    } catch {}
  };
  if (bundle?.initial_entities && typeof bundle.initial_entities === 'object') {
    for (const [eid, def] of Object.entries(bundle.initial_entities)) {
      entities.set(eid, { ...def, in_transit: false, transit_to: null });
    }
  }
  if (!serverMode && typeof localStorage !== 'undefined') {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) || 'null');
      if (saved && typeof saved === 'object') {
        for (const [eid, val] of Object.entries(saved)) {
          if (val && typeof val === 'object') {
            entities.set(eid, { ...(entities.get(eid) || {}), ...val, in_transit: false, transit_to: null });
          }
        }
      }
    } catch {}
  }

  const matchesRequiresState = (spec) => {
    if (!spec?.entity) return true;
    const ent = entities.get(spec.entity);
    if (!ent) return true;
    if (ent.in_transit) return false;
    if (spec.requires_state && typeof spec.requires_state === 'object') {
      for (const [k, v] of Object.entries(spec.requires_state)) {
        if (ent[k] !== v) return false;
      }
    }
    return true;
  };

  const emit = (type, payload) => {
    for (const fn of listeners) {
      try { fn(type, payload); } catch (err) { console.warn('event listener error:', err); }
    }
  };

  const ambientSlot = (spec, slot) => {
    const sc = spec.schedule;
    if (!sc || sc.mode !== 'ambient') return null;
    const salt = sc.salt ?? 50;
    if (sc.prob != null && h2(slot, salt) >= sc.prob) return null;
    const start = slot * sc.period_s + (sc.offset_s ?? 0) + h2(slot, salt + 1) * (sc.jitter_s ?? 0);
    const dur = sc.duration_range_s
      ? sc.duration_range_s[0] + h2(slot, salt + 2) * (sc.duration_range_s[1] - sc.duration_range_s[0])
      : spec.duration_s;
    const dark_s = sc.dark_range_s
      ? sc.dark_range_s[0] + h2(slot, salt + 1) * (sc.dark_range_s[1] - sc.dark_range_s[0])
      : (spec.dark_s ?? 3.5);
    return { start, duration: dur, dark_s, seed: slot, source: 'ambient' };
  };

  const nextScheduled = (spec, t) => {
    const sc = spec.schedule;
    if (!sc) return null;
    if (sc.mode === 'at_utc' && sc.utc_s > t) return sc.utc_s;
    if (sc.mode !== 'ambient') return null;
    const base = Math.floor(t / sc.period_s);
    for (let k = 0; k <= 8; k++) {
      const w = ambientSlot(spec, base + k);
      if (w && w.start > t) return w.start;
    }
    return null;
  };

  // Resolve the active instance (if any) of an event at UTC time t.
  const activeWindow = (spec, t) => {
    if (holds.has(spec.id)) {
      const u = Math.min(1, Math.max(0, holds.get(spec.id)));
      return { u, held: true, duration: spec.duration_s, dark_s: spec.dark_s ?? 3.5, seed: 7, source: 'hold', start: t - u * spec.duration_s };
    }
    const cue = cues.get(spec.id);
    if (cue) {
      if (finishedEarly.has(`${spec.id}:${cue.start.toFixed(2)}`)) return null;
      if (suppressed.has(spec.id) && cue.source !== 'carrier_honk' && cue.source !== 'manual') return null;
      const u = (t - cue.start) / cue.duration;
      // Keep audio tail window (±2x duration) available for sound envelopes, active when u in (0, 1).
      if (u > 0 && u < 1) {
        return { u, held: false, duration: cue.duration, dark_s: cue.dark_s, seed: cue.seed, source: cue.source, start: cue.start, params: cue.params };
      }
      if (spec.audio === 'car_engine' && Math.abs(u - 0.5) < 2) {
        return { u, held: false, audioOnly: true, duration: cue.duration, seed: cue.seed, source: cue.source, start: cue.start };
      }
    }
    if (suppressed.has(spec.id)) return null;
    if (!serverMode && !quiet && spec.schedule?.mode === 'at_utc') {
      const u = (t - spec.schedule.utc_s) / spec.duration_s;
      if (u > 0 && u < 1) {
        return { u, held: false, duration: spec.duration_s, dark_s: spec.dark_s ?? 3.5, seed: 1, source: 'at_utc', start: spec.schedule.utc_s };
      }
    }
    if (!serverMode && !quiet && spec.schedule?.mode === 'ambient') {
      // Gate alternating entity events by true world state (unless already live for this spec!)
      const alreadyLive = activePrev.has(spec.id);
      if (alreadyLive || matchesRequiresState(spec)) {
        const slot = Math.floor(t / spec.schedule.period_s);
        for (const sIdx of [slot, slot - 1]) {
          const w = ambientSlot(spec, sIdx);
          if (!w) continue;
          if (finishedEarly.has(`${spec.id}:${w.start.toFixed(2)}`)) continue;
          const u = (t - w.start) / w.duration;
          if (u > 0 && u < 1) return { ...w, u, held: false };
          if (spec.audio === 'car_engine' && Math.abs(u - 0.5) < 2) return { ...w, u, held: false, audioOnly: true };
        }
      }
    }
    return null;
  };

  function evaluate(t, overrides = {}) {
    // Baseline ambient channels (identical deterministic curves to the original stream.js director).
    let wind = fbm(t / 23, 10);
    const wind0 = wind;
    let wall = 0.97 + 0.05 * fbm(t / 3.1, 20);
    let far = 0.96 + 0.07 * fbm(t / 5.3, 50);
    let alley = 0.98 + 0.03 * fbm(t / 4.2, 77);
    let spin = 0;
    let spinT = -1;
    let spinDur = 20.0;
    let exposure = 1 + 0.018 * (fbm(t / 11, 60) - 0.5);
    let crackle = 0;
    let carSound = 0;
    let carPass = null;

    const lights = [];
    const actors = [];
    const recentActors = [];
    const active = [];
    const next = {};
    const liveIds = new Set();

    // Resolve active windows first so declarative event couplings (e.g. louver_interceptor -> wall_hangar door)
    // automatically synchronize across live cues, URL holds, at_utc, and ambient schedules while keeping wall_hangar
    // 100% independently triggerable on its own!
    const wins = new Map();
    for (const spec of specs) {
      const w = activeWindow(spec, t);
      if (w) wins.set(spec.id, w);
    }
    for (const spec of specs) {
      const w = wins.get(spec.id);
      if (!w || w.audioOnly || !spec.couples?.length) continue;
      for (const c of spec.couples) {
        const target = byId.get(c.id);
        if (!target || wins.get(target.id)?.held || suppressed.has(target.id)) continue;
        const cOff = c.offset_s ?? 0;
        const cDur = target.duration_s ?? 12.0;
        const elapsed = w.u * w.duration - cOff;
        const cu = elapsed / cDur;
        if (cu > 0 && cu < 1) {
          wins.set(target.id, {
            u: cu,
            held: w.held,
            duration: cDur,
            dark_s: target.dark_s ?? 3.5,
            seed: w.seed,
            source: `coupled:${spec.id}`,
            start: w.start + cOff,
          });
        }
      }
    }

    for (const spec of specs) {
      const nt = quiet ? null : nextScheduled(spec, t);
      if (nt !== null) next[spec.id] = nt;

      const win = wins.get(spec.id) ?? null;
      if (!win) {
        // Persistent 3D props / wall-mounted machines / wind-driven foliage stay rendered 100% of the time!
        if (spec.kind === 'actor' && spec.persistent) {
          const dur = spec.duration_s ?? 12;
          const uLoop = spec.loop ? (((t % dur) + dur) % dur) / dur : 0;
          actors.push({ id: spec.id, spec, u: uLoop, env: 1, held: false, idle: !spec.loop, start: 0, duration: dur, passId: spec.loop ? 'loop' : 'idle' });
        }
        // Expose recently-finished deterministic or cued actor crossings (within 660 s / 11 min) so viewers joining
        // mid-storm immediately see her snow footprints slowly filling back in at the exact right physical age.
        if (spec.kind === 'actor' && spec.footsteps?.length) {
          let best = null;
          const consider = (start, dur, passId) => {
            const ago = t - (start + dur);
            if (ago >= 0 && ago <= 660 && (!best || ago < best.endedAgoS)) {
              best = { id: spec.id, spec, endedAgoS: ago, duration: dur, passId };
            }
          };
          const cue = cues.get(spec.id);
          if (cue) consider(cue.start, cue.duration, `cue:${cue.start.toFixed(2)}`);
          if (!quiet && spec.schedule?.mode === 'at_utc') {
            consider(spec.schedule.utc_s, spec.duration_s, `utc:${spec.schedule.utc_s}`);
          }
          if (!quiet && spec.schedule?.mode === 'ambient') {
            const slot = Math.floor(t / spec.schedule.period_s);
            for (const sIdx of [slot, slot - 1, slot - 2]) {
              const w = ambientSlot(spec, sIdx);
              if (w) consider(w.start, w.duration, `amb:${sIdx}`);
            }
          }
          if (best) recentActors.push(best);
        }
        continue;
      }

      // Audio tail for vehicles approaching/leaving off-frame (plus exact elapsed seconds for synced real car sample!).
      if (spec.audio === 'car_engine') {
        const cs = win.held ? 1 : Math.exp(-Math.pow((win.u - 0.55) * win.duration / 5.2, 2));
        carSound = Math.max(carSound, cs);
        if (!win.held) {
          const el = t - (win.start + 0.55);
          if (el >= 0 && el < 9.2) {
            carPass = { id: `${win.source}:${Math.round(win.start * 10)}`, elapsed_s: el };
          }
        }
      }
      if (win.audioOnly) continue;

      liveIds.add(spec.id);
      active.push({ id: spec.id, kind: spec.kind, label: spec.label, u: win.u, source: win.source, held: win.held });

      if (spec.kind === 'channel') {
        const dt = win.u * win.duration;
        if (spec.effect === 'stutter') {
          const k = Math.floor(dt * 23);
          const dip = h2(k, 33 + win.seed) < 0.45 ? 0.25 + 0.6 * h2(k, 34 + win.seed) : 1;
          if (spec.channel === 'far') far *= dip; else if (spec.channel === 'alley') alley *= dip; else wall *= dip;
          crackle = Math.max(crackle, dip < 1 ? 1 : 0.2);
        } else if (spec.effect === 'dropout') {
          const dark = win.dark_s ?? 3.5;
          let mult = 1;
          if (dt < dark) {
            mult = 0;
          } else {
            const w = Math.min(1, (dt - dark) / Math.max(0.01, win.duration - dark));
            mult = 0.25 + 0.75 * smooth(w) + (h2(Math.floor(t * 30), 42) < 0.15 * (1 - w) ? -0.2 : 0);
            crackle = Math.max(crackle, 1 - w);
          }
          if (spec.channel === 'far') far *= mult; else if (spec.channel === 'alley') alley *= mult; else wall *= mult;
        } else if (spec.effect === 'gust') {
          const env = smooth(Math.min(1, dt / 3)) * (1 - smooth(Math.max(0, Math.min(1, (dt - (win.duration - 5)) / 5))));
          wind += (1 - wind) * env;
        } else if (spec.effect === 'spin') {
          // Exact physical spin extraction envelope matching Track 2:
          //   0..2.0 s ramp-up -> 2.0..12.67 s peak spin -> 12.67..15.17 s coast to FULL STOP -> 15.17..20.0 s stopped top-drop!
          const tEndSpin = Math.max(4.0, win.duration - 4.83);
          const rampIn = 2.0;
          const coastS = 2.5;
          const env = dt < tEndSpin
            ? smooth(Math.min(1, dt / rampIn)) * (1 - smooth(Math.max(0, Math.min(1, (dt - (tEndSpin - coastS)) / coastS))))
            : 0;
          spin = Math.max(spin, env);
          if (dt > spinT) { spinT = dt; spinDur = win.duration; }
        }
      } else if (spec.kind === 'light_atlas') {
        // Organic steering ease + soft 6%/8% entry/exit feather unless scrubbed by hand.
        const pos = win.held ? win.u : 0.72 * win.u + 0.28 * smooth(win.u);
        const env = win.held ? 1 : smooth(win.u / 0.06) * smooth((1 - win.u) / 0.08);
        lights.push({ id: spec.id, spec, u: win.u, pos, env, held: win.held });
      } else if (spec.kind === 'actor') {
        // 100% opaque across the entire crossing (emerges cleanly behind the physical left door jamb & exits behind right pole!).
        const env = 1;
        const passId = win.held ? 'hold' : `${win.source}:${Math.round(win.start)}`;
        actors.push({ id: spec.id, spec, u: win.u, env, held: win.held, start: win.start, duration: win.duration, passId });
      } else if (spec.kind === 'state_patch') {
        patches.set(spec.id, 1);
      }
    }

    // Track start/end lifecycle transitions for subscribers, history log, entity block state, and persistent leaves_patch mutations.
    for (const a of active) {
      if (!activePrev.has(a.id)) {
        activePrev.set(a.id, { startedAt: t, source: a.source });
        const spec = byId.get(a.id);
        if (!serverMode && spec?.entity && a.source !== 'hold') {
          const ent = entities.get(spec.entity) || { block: 'west', trips: 0, last_walk_utc: null };
          entities.set(spec.entity, { ...ent, in_transit: true, transit_to: spec.sets_state?.block ?? null });
        }
        emit('start', { id: a.id, kind: a.kind, t, source: a.source, tags: spec?.tags ?? [] });
      }
    }
    for (const [id, prev] of [...activePrev.entries()]) {
      if (!liveIds.has(id)) {
        activePrev.delete(id);
        const spec = byId.get(id);
        if (spec?.leaves_patch) patches.set(spec.leaves_patch, 1);
        if (!serverMode && spec?.entity && prev.source !== 'hold') {
          const ent = entities.get(spec.entity) || { block: 'west', trips: 0, last_walk_utc: null };
          const nextEnt = {
            ...ent,
            ...(spec.sets_state || {}),
            in_transit: false,
            transit_to: null,
            trips: (ent.trips || 0) + 1,
            last_walk_utc: t,
          };
          entities.set(spec.entity, nextEnt);
          persistEntities();
        }
        const rec = { id, kind: spec?.kind ?? 'channel', startedAt: prev.startedAt, endedAt: t, source: prev.source, tags: spec?.tags ?? [] };
        historyBuf.push(rec);
        if (historyBuf.length > 200) historyBuf.shift();
        emit('end', rec);
      }
    }

    for (const r of serverRecent) {
      const ago = t - r.ended_utc;
      if (ago >= 0 && ago <= 660 && !recentActors.some((x) => x.passId === r.passId)) {
        recentActors.push({ id: r.id, spec: { footsteps: r.footsteps }, endedAgoS: ago, duration: r.duration_s, passId: r.passId });
      }
    }

    // Manual slider/URL overrides on base channels.
    if (overrides.wall != null) wall = overrides.wall;
    if (overrides.far != null) far = overrides.far;
    if (overrides.alley != null) alley = overrides.alley;
    if (overrides.wind != null) wind = overrides.wind;
    if (overrides.spin != null) spin = overrides.spin;

    // Convenience fields for backward compatibility with audio & existing debug display.
    const primaryLight = lights[0] ?? null;
    const hl = lights.find((l) => l.id === 'headlights') ?? primaryLight;

    return {
      wall: Math.max(0, wall),
      far: Math.max(0, far),
      alley: Math.max(0, alley),
      spin: Math.max(0, Math.min(1, spin)),
      spinT,
      spinDur,
      wind,
      wind0,
      crackle,
      exposure,
      car: hl ? hl.u : -1,
      carSound,
      carPass,
      primaryLight,
      lights,
      actors,
      recentActors,
      patches: Object.fromEntries(patches),
      entities: Object.fromEntries([...entities.entries()].map(([k, v]) => [k, { ...v }])),
      active,
      next,
      // Legacy aliases
      nextCar: next.headlights ?? null,
      nextDrop: next.lantern_dropout ?? null,
    };
  }

  return {
    specs,
    serverMode,
    list: () => specs.map((s) => ({ ...s })),
    get: (id) => byId.get(id) ?? null,
    upsertSpec(spec) {
      if (!spec?.id) return;
      const existing = byId.get(spec.id);
      if (existing) {
        Object.assign(existing, spec);
      } else {
        const norm = { lead_s: 0, duration_s: 6.0, tags: [], ...spec };
        specs.push(norm);
        byId.set(norm.id, norm);
      }
    },
    removeSpec(id) {
      const sp = byId.get(id);
      if (!sp || sp.persistent) return;
      byId.delete(id);
      cues.delete(id);
      holds.delete(id);
      const idx = specs.findIndex((s) => s.id === id);
      if (idx >= 0) specs.splice(idx, 1);
    },
    applyWorldState(ws = {}) {
      if (ws.patches && typeof ws.patches === 'object') {
        patches.clear();
        for (const [k, v] of Object.entries(ws.patches)) {
          if (v > 0) patches.set(k, Math.min(1, Number(v)));
        }
      }
      if (ws.entities && typeof ws.entities === 'object') {
        for (const [k, v] of Object.entries(ws.entities)) {
          if (v && typeof v === 'object') {
            entities.set(k, { ...(entities.get(k) || {}), ...v });
          }
        }
      }
      if (Array.isArray(ws.recent_actors)) {
        serverRecent.length = 0;
        for (const r of ws.recent_actors) serverRecent.push(r);
      }
      if (typeof ws.quiet === 'boolean') quiet = ws.quiet;
    },
    getEntities: () => Object.fromEntries([...entities.entries()].map(([k, v]) => [k, { ...v }])),
    resolveEntityNext(entityId) {
      const sp = specs.find((s) => s.entity === entityId && matchesRequiresState(s));
      return sp ? sp.id : null;
    },
    fireEntityNext(entityId, opts = {}) {
      const nextId = specs.find((s) => s.entity === entityId && matchesRequiresState(s))?.id;
      if (!nextId) return null;
      const spec = byId.get(nextId);
      holds.delete(nextId);
      cues.set(nextId, {
        start: (opts.at ?? Date.now() / 1000) + (spec.lead_s ?? 0),
        duration: opts.duration ?? spec.duration_s,
        dark_s: opts.dark_s ?? spec.dark_s ?? 3.5,
        seed: 7,
        source: opts.source ?? 'manual',
        params: opts.params ?? null,
      });
      return nextId;
    },
    evaluate,
    setQuiet: (v) => { quiet = !!v; },
    isQuiet: () => quiet,
    fire(id, { at = Date.now() / 1000, duration = null, dark_s = null, source = 'manual', params = null } = {}) {
      const spec = byId.get(id);
      if (!spec) return false;
      holds.delete(id);
      if (spec.couples?.length) {
        for (const c of spec.couples) {
          holds.delete(c.id);
          cues.delete(c.id);
        }
      }
      cues.set(id, {
        start: at + (spec.lead_s ?? 0),
        duration: duration ?? spec.duration_s,
        dark_s: dark_s ?? spec.dark_s ?? 3.5,
        seed: 7,
        source,
        params,
      });
      return true;
    },
    cueProgress(id, nowSec = Date.now() / 1000) {
      const spec = byId.get(id), cue = cues.get(id);
      if (!spec || !cue) return -1;
      const lead = spec.lead_s ?? 0;
      const u = (nowSec - (cue.start - lead)) / (cue.duration + lead);
      return u >= 0 && u <= 1 ? u : -1;
    },
    cueFinished(id, nowSec = Date.now() / 1000, gap = 1.5) {
      const cue = cues.get(id);
      return cue ? nowSec > cue.start + cue.duration + gap : false;
    },
    completeCue(id, startSec = null) {
      if (startSec != null) finishedEarly.add(`${id}:${startSec.toFixed(2)}`);
      const cue = cues.get(id);
      if (cue) {
        finishedEarly.add(`${id}:${cue.start.toFixed(2)}`);
        cues.delete(id);
      }
      if (finishedEarly.size > 64) {
        const first = finishedEarly.values().next().value;
        if (first) finishedEarly.delete(first);
      }
    },
    cancelCue(id) {
      cues.delete(id);
      holds.delete(id);
    },
    setSuppressed(id, flag) {
      if (flag) {
        suppressed.add(id);
        const c = cues.get(id);
        if (c && c.source !== 'carrier_honk') cues.delete(id);
      } else {
        suppressed.delete(id);
      }
    },
    hold(id, u) {
      if (u == null || Number.isNaN(u)) holds.delete(id);
      else if (byId.has(id)) holds.set(id, Math.min(1, Math.max(0, u)));
    },
    getHold: (id) => (holds.has(id) ? holds.get(id) : null),
    setPatch(id, level = 1) {
      if (level <= 0) patches.delete(id);
      else patches.set(id, Math.min(1, level));
    },
    getPatches: () => Object.fromEntries(patches),
    subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    history: () => historyBuf.slice(),
  };
}

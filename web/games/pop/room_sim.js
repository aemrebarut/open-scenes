// web/games/pop/room_sim.js — runtime state of the dungeon's interactables.
//
// Pure ES module (no DOM / WebGPU), deterministic at a fixed 120 Hz step. Owns pressure plates,
// gates, loose tiles, spikes and the exit door, and publishes their effect on collision as the
// `dynamicState` override map that every web/engine/priors.js query accepts. All geometry and
// tuning come from scene_priors.json; this module knows nothing about player_sim.js.
//
//   const room = createRoomSim(priors);
//   const tick = room.step(dt, playerBox);   // { events, dead, levelComplete } (reused object)
//   const dyn = room.getDynamicSolidOverrides();

const PLATE_PRESS_DZ = -0.035;   // visual sink of a pressed plate slab (m)
const SHAKE_AMPLITUDE = 0.025;   // loose-tile rattle amplitude (m), visual only
const SHAKE_FREQUENCY = 55;      // rad/s
const PIT_PROBE_DIST = 20;       // max downward search for a loose tile's landing surface (m)
const PIT_FALLBACK_DROP = 5;     // landing depth below the tile when nothing is found (m)

function initialState(it) {
  switch (it.kind) {
    case 'pressure_plate': return { kind: it.kind, pressed: false };
    case 'gate': return { kind: it.kind, state: 'CLOSED', height: 0, holdTimer: 0 };
    case 'loose_tile': return { kind: it.kind, state: 'INTACT', timer: 0, dz: 0, vz: 0, shakeZ: 0, pitFloorZ: 0 };
    default: return { kind: it.kind };
  }
}

export function createRoomSim(priors) {
  const overrides = {};          // { [solidId]: { dx, dz, collidable } }, mutated in place
  const states = new Map();      // id -> public per-interactable state, mutated in place
  const records = [];            // { it, st, ov, solid, overlap }
  const recordById = new Map();
  const hits = [];
  const events = [];
  const result = { events, dead: false, levelComplete: false };

  for (const it of priors.interactables) {
    const solid = it.solidId ? priors.getSolidById(it.solidId) : null;
    const ov = solid ? (overrides[solid.id] = { dx: 0, dz: 0, collidable: solid.collidable }) : null;
    const st = initialState(it);
    if (it.kind === 'loose_tile') {
      // Landing surface under the tile (static geometry, resolved once).
      const midX = 0.5 * (solid.min[0] + solid.max[0]);
      const hit = priors.raycast2D(midX, solid.min[2] - 0.01, 0, -1, PIT_PROBE_DIST);
      st.pitFloorZ = hit ? hit.z : solid.min[2] - PIT_FALLBACK_DROP;
    }
    const rec = { it, st, ov, solid, overlap: false };
    records.push(rec);
    recordById.set(it.id, rec);
    states.set(it.id, st);
  }

  function reset() {
    for (const { it, st, ov, solid } of records) {
      const pitFloorZ = st.pitFloorZ;
      Object.assign(st, initialState(it));
      if (it.kind === 'loose_tile') st.pitFloorZ = pitFloorZ;
      if (ov) { ov.dx = 0; ov.dz = 0; ov.collidable = solid.collidable; }
    }
    events.length = 0;
    result.dead = false;
    result.levelComplete = false;
  }

  // A plate held down opens its gate, or keeps an open gate's hold timer topped up.
  function signal(target) {
    if (!target || target.it.kind !== 'gate') return;
    const st = target.st;
    if (st.state === 'CLOSED' || st.state === 'CLOSING') {
      st.state = 'OPENING';
      events.push('gate_open');
    } else if (st.state === 'OPEN_HOLD') {
      st.holdTimer = target.it.holdDuration;
    }
  }

  function updatePlate(rec) {
    const st = rec.st;
    if (rec.overlap) {
      if (!st.pressed) events.push('plate_press');
      st.pressed = true;
      signal(recordById.get(rec.it.targetId));
    } else {
      st.pressed = false;
    }
    if (rec.ov) rec.ov.dz = st.pressed ? PLATE_PRESS_DZ : 0;
  }

  function updateGate(rec, dt) {
    const { it, st, ov } = rec;
    if (st.state === 'OPENING') {
      st.height = Math.min(it.liftHeight, st.height + it.openSpeed * dt);
      if (st.height >= it.liftHeight) { st.state = 'OPEN_HOLD'; st.holdTimer = it.holdDuration; }
    } else if (st.state === 'OPEN_HOLD') {
      st.holdTimer -= dt;
      if (st.holdTimer <= 0) { st.holdTimer = 0; st.state = 'CLOSING'; events.push('gate_close'); }
    } else if (st.state === 'CLOSING') {
      st.height = Math.max(0, st.height - it.closeSpeed * dt);
      if (st.height <= 0) { st.state = 'CLOSED'; events.push('gate_slam'); }
    }
    ov.dz = st.height;
    ov.collidable = true;
  }

  function updateTile(rec, dt) {
    const { it, st, ov, solid } = rec;
    if (st.state === 'INTACT') {
      if (rec.overlap) { st.state = 'RATTLING'; st.timer = it.rattleDuration; events.push('tile_rattle'); }
    } else if (st.state === 'RATTLING') {
      // Stays solid at dz = 0 so the player's flush ground probe never flickers; shake is visual only.
      st.timer -= dt;
      st.shakeZ = -SHAKE_AMPLITUDE * Math.abs(Math.sin(st.timer * SHAKE_FREQUENCY));
      if (st.timer <= 0) {
        st.state = 'FALLING'; st.timer = 0; st.vz = 0; st.shakeZ = 0;
        ov.collidable = false;
        events.push('tile_fall');
      }
    } else if (st.state === 'FALLING') {
      st.vz -= it.fallGravity * dt;
      st.dz += st.vz * dt;
      if (solid.min[2] + st.dz <= st.pitFloorZ) {
        st.dz = st.pitFloorZ - solid.min[2];
        st.vz = 0;
        st.state = 'BROKEN';
        events.push('tile_break');
      }
      ov.dz = st.dz;
    }
  }

  function update(rec, dt) {
    switch (rec.it.kind) {
      case 'pressure_plate': updatePlate(rec); break;
      case 'gate': updateGate(rec, dt); break;
      case 'loose_tile': updateTile(rec, dt); break;
      case 'spikes':
        if (rec.overlap && rec.it.fatal && !result.dead) { result.dead = true; events.push('player_died'); }
        break;
      case 'exit_door':
        if (rec.overlap && !result.levelComplete) { result.levelComplete = true; events.push('level_complete'); }
        break;
    }
  }

  function step(dt, playerBox) {
    events.length = 0;
    for (let i = 0; i < records.length; i++) records[i].overlap = false;
    if (playerBox) {
      priors.queryTriggers(playerBox, hits);
      for (let i = 0; i < hits.length; i++) recordById.get(hits[i].id).overlap = true;
    }
    for (let i = 0; i < records.length; i++) update(records[i], dt);
    return result;
  }

  return {
    step,
    getDynamicSolidOverrides: () => overrides,
    getInteractableStates: () => states,
    reset,
  };
}

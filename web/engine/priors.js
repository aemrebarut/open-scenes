// web/engine/priors.js — scene_priors.json v1 loader, validator & (X, Z) spatial queries.
//
// Pure ES module: zero DOM / WebGPU dependencies, identical in Node 20+ and browsers.
// Coordinate frame: right-handed Z-up meters, +X along the corridor, Y = gameplayPlaneY is the
// 2D gameplay plane. All queries operate in the (X, Z) plane on solids that intersect it.
//
// Conventions (see wiki/game_engine.md):
//   - 2D box (feet-center, matches PlayerPose): { x, z, width, height }
//       spans [x - width/2, x + width/2] × [z, z + height].
//   - dynamicState: optional { [solidId]: { dx?, dz?, collidable? } } override map, applied
//       identically by every solid query (open gate = { dz: 2.4 }, fallen tile = { collidable: false }).
//   - Hot methods accept an optional `out` object/array that is reused to avoid per-tick GC.

const SCHEMA_VERSION = 1;
const EPS = 1e-6;
const SKIN = 1e-4;
const GROUND_EPS = 1e-4;

// Ledge clearance boxes, in meters along the ledge normal (air side = +normalX).
const HANG_NEAR = 0.05, HANG_FAR = 0.50, HANG_BELOW = 1.20, HANG_ABOVE = 0.20;
const CLIMB_NEAR = 0.05, CLIMB_FAR = 0.55, CLIMB_MIN_Z = 0.02, CLIMB_MAX_Z = 0.95;

// Per-`out`-array record pools so querySolids reuses hit records even after `out` is truncated.
const HIT_POOLS = new WeakMap();

const KINDS = new Set(['pressure_plate', 'gate', 'loose_tile', 'spikes', 'exit_door']);

// ───────────────────────────── Validation ─────────────────────────────

function fail(msg) {
  throw new Error(`scene_priors: ${msg}`);
}

function check(cond, msg) {
  if (!cond) fail(msg);
}

const isFiniteNum = (v) => typeof v === 'number' && Number.isFinite(v);
const isNonEmptyString = (v) => typeof v === 'string' && v.length > 0;
const isVec3 = (v) => Array.isArray(v) && v.length === 3 && v.every(isFiniteNum);
const isPlainObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

function checkBox(min, max, path, strict) {
  check(isVec3(min) && isVec3(max), `${path}: min/max must be finite [x, y, z] tuples`);
  for (let i = 0; i < 3; i++) {
    const ok = strict ? min[i] < max[i] : min[i] <= max[i];
    check(ok, `${path}: min[${i}] (${min[i]}) must be ${strict ? '<' : '<='} max[${i}] (${max[i]})`);
  }
}

function checkArray(raw, key, nonEmpty) {
  const arr = raw[key];
  check(Array.isArray(arr), `"${key}" must be an array`);
  if (nonEmpty) check(arr.length > 0, `"${key}" must not be empty`);
  return arr;
}

// Validates entries' common fields (object, unique non-empty id, valid roomId) and returns the id set.
function collectIds(arr, key, roomIds) {
  const ids = new Set();
  arr.forEach((e, i) => {
    check(isPlainObject(e), `${key}[${i}] must be an object`);
    check(isNonEmptyString(e.id), `${key}[${i}].id must be a non-empty string`);
    check(!ids.has(e.id), `${key}: duplicate id "${e.id}"`);
    ids.add(e.id);
    if (roomIds) check(roomIds.has(e.roomId), `${key} "${e.id}": unknown roomId "${e.roomId}"`);
  });
  return ids;
}

function requirePositive(it, field) {
  check(isFiniteNum(it[field]) && it[field] > 0, `interactable "${it.id}": ${field} must be > 0`);
}

function requireNonNegative(it, field) {
  check(isFiniteNum(it[field]) && it[field] >= 0, `interactable "${it.id}": ${field} must be >= 0`);
}

function requireField(it, field) {
  check(it[field] !== undefined, `interactable "${it.id}" (${it.kind}): missing required "${field}"`);
}

/** Validates a raw scene_priors v1 object. Throws a descriptive Error on violation; returns raw. */
export function validatePriors(raw) {
  check(isPlainObject(raw), 'root must be a plain object');
  check(raw.schemaVersion === SCHEMA_VERSION, `unsupported schemaVersion ${raw.schemaVersion} (expected ${SCHEMA_VERSION})`);
  check(isNonEmptyString(raw.id), '"id" must be a non-empty string');
  check(isNonEmptyString(raw.name), '"name" must be a non-empty string');
  check(isFiniteNum(raw.gameplayPlaneY), '"gameplayPlaneY" must be a finite number');

  // Rooms
  const rooms = checkArray(raw, 'rooms', true);
  const roomIds = collectIds(rooms, 'rooms', null);
  for (const r of rooms) {
    check(isPlainObject(r.bounds), `room "${r.id}": missing bounds`);
    checkBox(r.bounds.min, r.bounds.max, `room "${r.id}".bounds`, true);
    const c = r.camera2d;
    check(isPlainObject(c), `room "${r.id}": missing camera2d`);
    check(isVec3(c.pos) && isVec3(c.target), `room "${r.id}".camera2d: pos/target must be finite [x, y, z]`);
    check(isFiniteNum(c.fovDeg) && c.fovDeg > 0 && c.fovDeg < 180, `room "${r.id}".camera2d.fovDeg must be in (0, 180)`);
    check(isFiniteNum(c.orthoHeight) && c.orthoHeight > 0, `room "${r.id}".camera2d.orthoHeight must be > 0`);
  }

  // Spawn
  const s = raw.spawn;
  check(isPlainObject(s), '"spawn" must be an object');
  check(isFiniteNum(s.x) && isFiniteNum(s.y) && isFiniteNum(s.z), 'spawn x/y/z must be finite');
  check(s.facing === 1 || s.facing === -1, 'spawn.facing must be 1 or -1');
  check(roomIds.has(s.roomId), `spawn: unknown roomId "${s.roomId}"`);
  const sb = rooms.find((r) => r.id === s.roomId).bounds;
  const sp = [s.x, s.y, s.z];
  for (let i = 0; i < 3; i++) {
    check(sp[i] >= sb.min[i] && sp[i] <= sb.max[i], `spawn (${sp}) lies outside room "${s.roomId}" bounds`);
  }

  // Solids
  const solids = checkArray(raw, 'solids', false);
  const solidIds = collectIds(solids, 'solids', roomIds);
  for (const so of solids) {
    checkBox(so.min, so.max, `solid "${so.id}"`, false);
    check(typeof so.collidable === 'boolean', `solid "${so.id}": collidable must be boolean`);
    check(typeof so.cutaway === 'boolean', `solid "${so.id}": cutaway must be boolean`);
    check(isNonEmptyString(so.material), `solid "${so.id}": material must be a non-empty string`);
    if (so.collidable) {
      check(so.min[0] < so.max[0] && so.min[2] < so.max[2], `collidable solid "${so.id}" is degenerate in X or Z`);
    }
  }

  // Ledges
  const ledges = checkArray(raw, 'ledges', false);
  collectIds(ledges, 'ledges', roomIds);
  for (const l of ledges) {
    check(solidIds.has(l.solidId), `ledge "${l.id}": unknown solidId "${l.solidId}"`);
    check(isFiniteNum(l.x) && isFiniteNum(l.z), `ledge "${l.id}": x/z must be finite`);
    check(l.normalX === 1 || l.normalX === -1, `ledge "${l.id}": normalX must be 1 or -1`);
  }

  // Interactables
  const interactables = checkArray(raw, 'interactables', false);
  const interactableIds = collectIds(interactables, 'interactables', roomIds);
  for (const it of interactables) {
    check(KINDS.has(it.kind), `interactable "${it.id}": unknown kind "${it.kind}"`);
    if (it.solidId !== undefined) check(solidIds.has(it.solidId), `interactable "${it.id}": unknown solidId "${it.solidId}"`);
    if (it.targetId !== undefined) check(interactableIds.has(it.targetId), `interactable "${it.id}": unknown targetId "${it.targetId}"`);
    if (it.triggerBounds !== undefined) {
      check(isPlainObject(it.triggerBounds), `interactable "${it.id}": triggerBounds must be an object`);
      checkBox(it.triggerBounds.min, it.triggerBounds.max, `interactable "${it.id}".triggerBounds`, false);
    }
    switch (it.kind) {
      case 'pressure_plate':
        requireField(it, 'targetId');
        requireField(it, 'triggerBounds');
        break;
      case 'gate':
        requireField(it, 'solidId');
        requirePositive(it, 'liftHeight');
        requireNonNegative(it, 'holdDuration');
        requirePositive(it, 'openSpeed');
        requirePositive(it, 'closeSpeed');
        break;
      case 'loose_tile':
        requireField(it, 'solidId');
        requireField(it, 'triggerBounds');
        requireNonNegative(it, 'rattleDuration');
        requirePositive(it, 'fallGravity');
        break;
      case 'spikes':
        requireField(it, 'triggerBounds');
        check(typeof it.fatal === 'boolean', `interactable "${it.id}": fatal must be boolean`);
        break;
      case 'exit_door':
        requireField(it, 'triggerBounds');
        break;
    }
  }

  // Torches
  const torches = checkArray(raw, 'torches', false);
  collectIds(torches, 'torches', roomIds);
  for (const t of torches) {
    check(isVec3(t.pos) && isVec3(t.color), `torch "${t.id}": pos/color must be finite [x, y, z]`);
    check(isFiniteNum(t.intensity) && t.intensity > 0, `torch "${t.id}": intensity must be > 0`);
    check(isFiniteNum(t.radius) && t.radius > 0, `torch "${t.id}": radius must be > 0`);
  }

  return raw;
}

// ───────────────────────────── Spatial helpers ─────────────────────────────

// Flat (X, Z) record for a solid.
function planeEntry(solid) {
  return {
    id: solid.id,
    solid,
    collidable: solid.collidable,
    minX: solid.min[0], minZ: solid.min[2],
    maxX: solid.max[0], maxZ: solid.max[2],
  };
}

// Single DRY entry point for dynamicState: writes the effective (X, Z) bounds of `e` into `b`.
// Returns false when the solid is currently non-collidable.
function activeBounds(e, dynamicState, b) {
  const o = dynamicState ? dynamicState[e.id] : undefined;
  const collidable = o && o.collidable !== undefined ? o.collidable : e.collidable;
  if (!collidable) return false;
  const dx = (o && o.dx) || 0;
  const dz = (o && o.dz) || 0;
  b.minX = e.minX + dx; b.maxX = e.maxX + dx;
  b.minZ = e.minZ + dz; b.maxZ = e.maxZ + dz;
  return true;
}

const roomContains = (r, x, z, halfOpenX) =>
  x >= r.bounds.min[0] && (halfOpenX ? x < r.bounds.max[0] : x <= r.bounds.max[0]) &&
  z >= r.bounds.min[2] && z <= r.bounds.max[2];

function rectDist2(r, x, z) {
  const ddx = Math.max(r.bounds.min[0] - x, 0, x - r.bounds.max[0]);
  const ddz = Math.max(r.bounds.min[2] - z, 0, z - r.bounds.max[2]);
  return ddx * ddx + ddz * ddz;
}

// ───────────────────────────── WorldPriors ─────────────────────────────

class WorldPriors {
  constructor(raw) {
    this.raw = raw;
    this.id = raw.id;
    this.name = raw.name;
    this.gameplayPlaneY = raw.gameplayPlaneY;
    this.spawn = raw.spawn;
    this.rooms = raw.rooms;
    this.solids = raw.solids;
    this.ledges = raw.ledges;
    this.interactables = raw.interactables;
    this.torches = raw.torches;

    this._roomById = new Map(raw.rooms.map((r) => [r.id, r]));
    this._solidById = new Map(raw.solids.map((s) => [s.id, s]));
    this._interactableById = new Map(raw.interactables.map((i) => [i.id, i]));

    // Plane solids: intersect the gameplay plane in Y and are collidable or driven by an interactable.
    const py = raw.gameplayPlaneY;
    const driven = new Set(raw.interactables.map((i) => i.solidId).filter(Boolean));
    this._planeSolids = raw.solids
      .filter((s) => s.min[1] <= py && s.max[1] >= py && (s.collidable || driven.has(s.id)))
      .map(planeEntry);
    this._planeById = new Map(this._planeSolids.map((e) => [e.id, e]));

    this._triggers = raw.interactables
      .filter((i) => i.triggerBounds)
      .map((i) => ({
        interactable: i,
        minX: i.triggerBounds.min[0], minZ: i.triggerBounds.min[2],
        maxX: i.triggerBounds.max[0], maxZ: i.triggerBounds.max[2],
      }));

    this._b = { minX: 0, minZ: 0, maxX: 0, maxZ: 0 }; // scratch bounds (never held across calls)
  }

  getRoomById(id) { return this._roomById.get(id) ?? null; }
  getSolidById(id) { return this._solidById.get(id) ?? null; }
  getInteractableById(id) { return this._interactableById.get(id) ?? null; }

  /** Room containing (x, z): half-open X for crisp transitions, then inclusive, then nearest. Never null. */
  getRoomAt(x, z) {
    const rooms = this.rooms;
    for (const r of rooms) if (roomContains(r, x, z, true)) return r;
    for (const r of rooms) if (roomContains(r, x, z, false)) return r;
    let best = rooms[0], bestD = Infinity;
    for (const r of rooms) {
      const d = rectDist2(r, x, z);
      if (d < bestD) { bestD = d; best = r; }
    }
    return best;
  }

  /** Collidable plane solids strictly overlapping the (X, Z) rect. Flush contact is not overlap. */
  querySolids(minX, minZ, maxX, maxZ, dynamicState, out = []) {
    const b = this._b;
    let pool = HIT_POOLS.get(out);
    if (!pool) HIT_POOLS.set(out, (pool = []));
    let n = 0;
    for (const e of this._planeSolids) {
      if (!activeBounds(e, dynamicState, b)) continue;
      if (b.maxX > minX && b.minX < maxX && b.maxZ > minZ && b.minZ < maxZ) {
        const r = pool[n] || (pool[n] = {});
        out[n] = r;
        r.id = e.id; r.solid = e.solid;
        r.minX = b.minX; r.minZ = b.minZ; r.maxX = b.maxX; r.maxZ = b.maxZ;
        n++;
      }
    }
    out.length = n;
    return out;
  }

  // True if any collidable plane solid strictly overlaps the rect (no allocation).
  _overlapsAny(minX, minZ, maxX, maxZ, dynamicState) {
    const b = this._b;
    for (const e of this._planeSolids) {
      if (!activeBounds(e, dynamicState, b)) continue;
      if (b.maxX > minX && b.minX < maxX && b.maxZ > minZ && b.minZ < maxZ) return true;
    }
    return false;
  }

  /**
   * Axis-separated swept AABB resolution in (X, Z): X first, then Z at the resolved X,
   * then a flush ground probe. Candidates are restricted to faces the box starts behind,
   * so thin solids never tunnel and flush contact never snags.
   */
  sweepAABB2D(box, dx, dz, dynamicState, out = {}) {
    const hw = box.width * 0.5;
    const h = box.height;
    const z0 = box.z;
    const b = this._b;
    const solids = this._planeSolids;

    let newX = box.x;
    let newZ = z0;
    let hitX = false, hitZ = false, grounded = false, hitCeiling = false;
    let hitNormalX = 0, hitNormalZ = 0;
    let hitSolidIdX = null, hitSolidIdZ = null;

    if (dx !== 0) {
      const oldMinX = box.x - hw, oldMaxX = box.x + hw;
      const loZ = z0 + EPS, hiZ = z0 + h - EPS;
      newX = box.x + dx;
      for (const e of solids) {
        if (!activeBounds(e, dynamicState, b)) continue;
        if (!(b.maxZ > loZ && b.minZ < hiZ)) continue;
        if (dx > 0) {
          if (b.minX >= oldMaxX - SKIN && b.minX <= oldMaxX + dx && b.minX - hw <= newX) {
            newX = b.minX - hw; hitX = true; hitNormalX = -1; hitSolidIdX = e.id;
          }
        } else if (b.maxX <= oldMinX + SKIN && b.maxX >= oldMinX + dx && b.maxX + hw >= newX) {
          newX = b.maxX + hw; hitX = true; hitNormalX = 1; hitSolidIdX = e.id;
        }
      }
    }

    const loX = newX - hw + EPS, hiX = newX + hw - EPS;

    if (dz !== 0) {
      const oldMaxZ = z0 + h;
      newZ = z0 + dz;
      for (const e of solids) {
        if (!activeBounds(e, dynamicState, b)) continue;
        if (!(b.maxX > loX && b.minX < hiX)) continue;
        if (dz < 0) {
          if (b.maxZ <= z0 + SKIN && b.maxZ >= z0 + dz && b.maxZ >= newZ) {
            newZ = b.maxZ; hitZ = true; hitNormalZ = 1; grounded = true; hitCeiling = false; hitSolidIdZ = e.id;
          }
        } else if (b.minZ >= oldMaxZ - SKIN && b.minZ <= oldMaxZ + dz && b.minZ - h <= newZ) {
          newZ = b.minZ - h; hitZ = true; hitNormalZ = -1; hitCeiling = true; hitSolidIdZ = e.id;
        }
      }
    }

    if (!grounded && dz <= 0) {
      for (const e of solids) {
        if (!activeBounds(e, dynamicState, b)) continue;
        if (b.maxX > loX && b.minX < hiX && Math.abs(b.maxZ - newZ) <= GROUND_EPS) { grounded = true; break; }
      }
    }

    out.x = newX; out.z = newZ;
    out.hitX = hitX; out.hitZ = hitZ;
    out.hitNormalX = hitNormalX; out.hitNormalZ = hitNormalZ;
    out.grounded = grounded; out.hitCeiling = hitCeiling;
    out.hitSolidIdX = hitSolidIdX; out.hitSolidIdZ = hitSolidIdZ;
    out.hitSolidId = hitSolidIdZ ?? hitSolidIdX;
    return out;
  }

  /** True iff a box at feet (x, z) of the given size intersects no collidable plane solid. */
  hasHeadroom(x, z, width, height, dynamicState) {
    const hw = width * 0.5;
    return !this._overlapsAny(x - hw + SKIN, z + SKIN, x + hw - SKIN, z + height - SKIN, dynamicState);
  }

  /**
   * Closest grabbable ledge edge with ledge.normalX === -facing inside the facing-oriented reachBox
   * { minForward, maxForward, minZ, maxZ } (relative to feet), with clear hang and climb-up space.
   * Only ledges on collidable gameplay-plane solids qualify. Returns { ledge, x, z, dist } where
   * (x, z) is the effective world grab point (parent dynamicState offset applied), or null.
   */
  findLedgeGrab(x, z, facing, reachBox, dynamicState, out) {
    const wMinX = facing > 0 ? x + reachBox.minForward : x - reachBox.maxForward;
    const wMaxX = facing > 0 ? x + reachBox.maxForward : x - reachBox.minForward;
    const wMinZ = z + reachBox.minZ;
    const wMaxZ = z + reachBox.maxZ;
    const cx = 0.5 * (wMinX + wMaxX);
    const cz = 0.5 * (wMinZ + wMaxZ);
    const b = this._b;

    let best = null, bestDist = Infinity, bestX = 0, bestZ = 0;
    for (const ledge of this.ledges) {
      const n = ledge.normalX;
      if (n !== -facing) continue;
      const parent = this._planeById.get(ledge.solidId);
      if (!parent || !activeBounds(parent, dynamicState, b)) continue;
      const lx = ledge.x + (b.minX - parent.minX);
      const lz = ledge.z + (b.minZ - parent.minZ);
      if (lx < wMinX || lx > wMaxX || lz < wMinZ || lz > wMaxZ) continue;

      const hangA = lx + n * HANG_NEAR, hangB = lx + n * HANG_FAR;
      if (this._overlapsAny(Math.min(hangA, hangB), lz - HANG_BELOW, Math.max(hangA, hangB), lz + HANG_ABOVE, dynamicState)) continue;
      const climbA = lx - n * CLIMB_NEAR, climbB = lx - n * CLIMB_FAR;
      if (this._overlapsAny(Math.min(climbA, climbB), lz + CLIMB_MIN_Z, Math.max(climbA, climbB), lz + CLIMB_MAX_Z, dynamicState)) continue;

      const dist = Math.hypot(lx - cx, lz - cz);
      if (dist < bestDist) { bestDist = dist; best = ledge; bestX = lx; bestZ = lz; }
    }
    if (!best) return null;
    const r = out || {};
    r.ledge = best; r.x = bestX; r.z = bestZ; r.dist = bestDist;
    return r;
  }

  /** Interactables whose triggerBounds strictly overlap the feet-center box in (X, Z). */
  queryTriggers(box, out = []) {
    const hw = box.width * 0.5;
    const minX = box.x - hw, maxX = box.x + hw, minZ = box.z, maxZ = box.z + box.height;
    out.length = 0;
    for (const t of this._triggers) {
      if (t.maxX > minX && t.minX < maxX && t.maxZ > minZ && t.minZ < maxZ) out.push(t.interactable);
    }
    return out;
  }

  /**
   * Slab raycast in (X, Z) against collidable plane solids. `t` is distance in meters.
   * Returns the closest hit { t, x, z, normalX, normalZ, solidId } or null. Origins strictly
   * inside a solid hit at t = 0 with a zero normal; rays leaving a flush surface do not self-hit.
   */
  raycast2D(ox, oz, dx, dz, maxDist, dynamicState, out = {}) {
    const len = Math.hypot(dx, dz);
    if (!(maxDist > 0) || len === 0) return null;
    const ux = dx / len, uz = dz / len;
    const b = this._b;

    let bestT = Infinity, bestNX = 0, bestNZ = 0, bestId = null;
    for (const e of this._planeSolids) {
      if (!activeBounds(e, dynamicState, b)) continue;

      if (ox > b.minX && ox < b.maxX && oz > b.minZ && oz < b.maxZ) {
        bestT = 0; bestNX = 0; bestNZ = 0; bestId = e.id;
        break;
      }

      let tEnter = -Infinity, tExit = Infinity, nx = 0, nz = 0;
      if (ux === 0) {
        if (ox < b.minX || ox > b.maxX) continue;
      } else {
        const t1 = ((ux > 0 ? b.minX : b.maxX) - ox) / ux;
        const t2 = ((ux > 0 ? b.maxX : b.minX) - ox) / ux;
        tEnter = t1; tExit = t2; nx = ux > 0 ? -1 : 1;
      }
      if (uz === 0) {
        if (oz < b.minZ || oz > b.maxZ) continue;
      } else {
        const t1 = ((uz > 0 ? b.minZ : b.maxZ) - oz) / uz;
        const t2 = ((uz > 0 ? b.maxZ : b.minZ) - oz) / uz;
        if (t1 > tEnter) { tEnter = t1; nx = 0; nz = uz > 0 ? -1 : 1; }
        if (t2 < tExit) tExit = t2;
      }
      if (tExit <= EPS || tEnter > tExit || tEnter < 0 || tEnter > maxDist) continue;
      if (tEnter < bestT) { bestT = tEnter; bestNX = nx; bestNZ = nz; bestId = e.id; }
    }
    if (bestId === null) return null;
    out.t = bestT;
    out.x = ox + ux * bestT;
    out.z = oz + uz * bestT;
    out.normalX = bestNX;
    out.normalZ = bestNZ;
    out.solidId = bestId;
    return out;
  }
}

/** Validates raw priors and builds an indexed WorldPriors instance. */
export function createWorldPriors(raw) {
  return new WorldPriors(validatePriors(raw));
}

/** Fetches a scene_priors.json URL and returns a WorldPriors instance. */
export async function loadWorldPriors(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`scene_priors: failed to load ${url} (HTTP ${res.status})`);
  return createWorldPriors(await res.json());
}

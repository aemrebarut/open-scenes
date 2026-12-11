// tests/pop/art_export.test.mjs — node --test tests/pop/art_export.test.mjs
//
// Validates the Blender art bundle written by tools/build_priors_blender.py against scene_priors.json:
// the tracked art_manifest.json always, and the gitignored .hmesh/.jpg/.png binaries. Binary suites skip
// only when NO generated file is on disk (fresh checkout); if any exists, every manifest path must exist.
// Geometry thresholds come from scene_priors.json and the manifest, never re-typed coordinates.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { inflateSync } from 'node:zlib';
import { parseHMeshBuffer, MATERIAL_PALETTE, HMESH_STRIDE } from '../../web/engine/renderer_3d.js';
import { PLAYER_CONFIG } from '../../web/games/pop/player_sim.js';

const SCENE = new URL('../../scenes/04-pop-dungeon/', import.meta.url);
const BUNDLE = new URL('bundle/', SCENE);
const PRIORS_RAW = readFileSync(new URL('scene_priors.json', SCENE));
const priors = JSON.parse(PRIORS_RAW);
const manifest = JSON.parse(readFileSync(new URL('art_manifest.json', BUNDLE), 'utf8'));

// Interactable kinds whose solid room_sim.js translates (dx/dz), so they ship as separate props.
const MOVING_KINDS = new Set(['gate', 'loose_tile', 'pressure_plate']);
const EPS = 2e-3;        // 2 mm: float32 + bevel tolerance for "inside the collider"
const FLUSH = 1e-3;      // 1 mm: walking surfaces vs collider tops
const F = HMESH_STRIDE / 4;

const solidById = new Map(priors.solids.map((s) => [s.id, s]));
const movingSolidIds = new Set(priors.interactables.filter((it) => MOVING_KINDS.has(it.kind) && it.solidId).map((it) => it.solidId));
const staticEntries = manifest.meshes.filter((m) => !m.dynamic);
const propEntries = manifest.meshes.filter((m) => m.dynamic);
// Every generated path the manifest references. All absent → skip (binaries are gitignored, R2-hosted);
// any present → the bundle claims to be built, so each missing path is a failure, not a skip.
const GENERATED = [
  ...manifest.meshes.map((m) => m.file),
  ...Object.values(manifest.materials).flatMap((m) => [m.alb, m.nrm, m.orm]),
  ...Object.values(manifest.normalProbe ?? {}).flatMap((p) => [p.alb, p.nrm]),
];
const PRESENT = GENERATED.filter((f) => existsSync(new URL(f, BUNDLE)));
const SKIP = PRESENT.length === 0 ? 'no bundle binaries on disk — run tools/build_priors_blender.py first' : false;

const cache = new Map();
function load(entry) {
  if (!cache.has(entry.id)) {
    const buf = readFileSync(new URL(entry.file, BUNDLE));
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    cache.set(entry.id, { ab, ...parseHMeshBuffer(ab) });
  }
  return cache.get(entry.id);
}

const inBox = (s, x, y, z, e = EPS) =>
  x >= s.min[0] - e && x <= s.max[0] + e && y >= s.min[1] - e && y <= s.max[1] + e && z >= s.min[2] - e && z <= s.max[2] + e;

// The only static geometry allowed outside every collider: the stepped stone brackets seating a crouch lintel's
// shoulders on the wall that closes a joist end — beside and just below the lintel, against that wall, far behind
// the walk plane (thresholds are builder bounds: 0.22 m out, 0.48 m deep, 0.32 m drop, plus margin).
const LINTELS = priors.solids.filter((s) => s.material === 'wood_lintel' && !s.cutaway);
const inLintelBracket = (x, y, z) => Math.abs(y - priors.gameplayPlaneY) > 1.0 && LINTELS.some((s) =>
  x >= s.min[0] - 0.32 && x <= s.max[0] + 0.32 && z >= s.min[2] - 0.35 && z <= s.min[2] + EPS
  && ((y >= s.max[1] - 0.6 && y <= s.max[1] + EPS) || (y <= s.min[1] + 0.6 && y >= s.min[1] - EPS)));
// Camera-facing back walls (thick, long, behind the walk plane): the builder sinks recessed bays and a window in them.
const BACK_WALLS = priors.solids.filter((s) => s.material === 'stone_wall' && !s.cutaway && s.min[1] > priors.gameplayPlaneY
  && s.max[1] - s.min[1] >= 0.35 && s.max[0] - s.min[0] >= 3);
// Ceiling slabs: thin, wide stone high above the spawn floor (the builder vaults their undersides).
const CEILINGS = priors.solids.filter((s) => s.material === 'stone_wall' && !s.cutaway && s.max[2] - s.min[2] <= 0.8
  && s.max[0] - s.min[0] >= 4 && s.max[1] - s.min[1] >= 3 && s.min[2] >= priors.spawn.z + 3);

function* triangles(mesh) {
  const { vertices: V, indices: I } = mesh;
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * F, b = I[t + 1] * F, c = I[t + 2] * F;
    yield [a, b, c];
  }
}

function triGeom(V, a, b, c) {
  const ux = V[b] - V[a], uy = V[b + 1] - V[a + 1], uz = V[b + 2] - V[a + 2];
  const vx = V[c] - V[a], vy = V[c + 1] - V[a + 1], vz = V[c + 2] - V[a + 2];
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz);
  return { n: [nx / (len || 1), ny / (len || 1), nz / (len || 1)], area: 0.5 * len };
}

// Uniform grid over static triangles for axis-aligned ray casts along axis `along` (0 = x, 1 = y, 2 = z), binned
// on the two other axes (u, v) in increasing axis order: along = 2 → cast(x, y), along = 1 → cast(x, z).
function buildRayGrid(entries, along = 2, cell = 0.5) {
  const [ua, va] = [0, 1, 2].filter((k) => k !== along);
  const grid = new Map();
  for (const e of entries) {
    const { vertices: V } = load(e);
    for (const [a, b, c] of triangles(load(e))) {
      const i0 = Math.floor(Math.min(V[a + ua], V[b + ua], V[c + ua]) / cell), i1 = Math.floor(Math.max(V[a + ua], V[b + ua], V[c + ua]) / cell);
      const j0 = Math.floor(Math.min(V[a + va], V[b + va], V[c + va]) / cell), j1 = Math.floor(Math.max(V[a + va], V[b + va], V[c + va]) / cell);
      for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) {
        const k = `${i},${j}`;
        if (!grid.has(k)) grid.set(k, []);
        grid.get(k).push([V, a, b, c]);
      }
    }
  }
  // Returns every t (coordinate along the ray axis) where the line through (u, v) crosses a triangle not parallel
  // to it, with that triangle's normal component n along the axis.
  return (u, v) => {
    const hits = [];
    for (const [V, a, b, c] of grid.get(`${Math.floor(u / cell)},${Math.floor(v / cell)}`) ?? []) {
      const x1 = V[a + ua], y1 = V[a + va], x2 = V[b + ua], y2 = V[b + va], x3 = V[c + ua], y3 = V[c + va];
      const det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
      if (Math.abs(det) < 1e-12) continue;
      const l1 = ((y2 - y3) * (u - x3) + (x3 - x2) * (v - y3)) / det;
      const l2 = ((y3 - y1) * (u - x3) + (x1 - x3) * (v - y3)) / det;
      const l3 = 1 - l1 - l2;
      if (l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9) continue;
      hits.push({ t: l1 * V[a + along] + l2 * V[b + along] + l3 * V[c + along], n: triGeom(V, a, b, c).n[along] });
    }
    return hits;
  };
}

function jpegSize(buf) {
  assert.equal(buf.readUInt16BE(0), 0xffd8, 'JPEG SOI marker');
  let o = 2;
  while (o < buf.length) {
    const marker = buf.readUInt16BE(o);
    const len = buf.readUInt16BE(o + 2);
    if (marker >= 0xffc0 && marker <= 0xffc3) return { h: buf.readUInt16BE(o + 5), w: buf.readUInt16BE(o + 7) };
    o += 2 + len;
  }
  throw new Error('no SOF marker');
}

// ───────────────────────────── manifest (always) ─────────────────────────────

describe('art_manifest.json', () => {
  test('schema, scene id and priors hash (bundle is not stale)', () => {
    assert.equal(manifest.schemaVersion, 1);
    assert.equal(manifest.sceneId, priors.id);
    assert.equal(manifest.generator, 'tools/build_priors_blender.py');
    assert.equal(manifest.priorsSha256, createHash('sha256').update(PRIORS_RAW).digest('hex'),
      'scene_priors.json changed since the bundle was built — rerun tools/build_priors_blender.py');
    assert.equal(manifest.torchSconces, true);
  });

  test('every priors material has alb/nrm/orm maps, a tile size and its palette styleId', () => {
    const used = new Set(priors.solids.map((s) => s.material));
    for (const name of used) assert.ok(manifest.materials[name], `material ${name} missing`);
    for (const [name, m] of Object.entries(manifest.materials)) {
      for (const k of ['alb', 'nrm', 'orm']) assert.equal(m[k], `mat_${name}_${k}.jpg`);
      assert.ok(m.tileMeters > 0, `${name}.tileMeters`);
      assert.equal(m.styleId, (MATERIAL_PALETTE[name] ?? MATERIAL_PALETTE.default).styleId, `${name}.styleId`);
      assert.match(m.source, /^(polyhaven:[a-z0-9_]+@[12]k|procedural)$/);
      assert.match(m.license, /^CC0/);
    }
  });

  test('one static mesh per material/cutaway and one prop per moving interactable', () => {
    const ids = manifest.meshes.map((m) => m.id);
    assert.equal(new Set(ids).size, ids.length, 'unique mesh ids');
    for (const m of manifest.meshes) {
      assert.equal(m.file, `${m.id}.hmesh`);
      assert.ok(manifest.materials[m.material], `${m.id}: material ${m.material} has maps`);
      assert.ok(m.nv > 0 && m.nt > 0, `${m.id}: non-empty`);
    }
    for (const m of staticEntries) {
      assert.equal(m.id, `dungeon_${m.cutaway ? 'cutaway' : 'static'}_${m.material}`);
      assert.equal(m.solidId, null);
    }
    const cutawayMats = new Set(priors.solids.filter((s) => s.cutaway).map((s) => s.material));
    for (const mat of cutawayMats) assert.ok(staticEntries.some((m) => m.cutaway && m.material === mat), `cutaway ${mat} mesh`);
    for (const it of priors.interactables.filter((i) => MOVING_KINDS.has(i.kind) && i.solidId)) {
      const props = propEntries.filter((m) => m.interactableId === it.id);
      assert.equal(props.length, 1, `prop for ${it.id}`);
      assert.equal(props[0].id, `prop_${it.id}`);
      assert.equal(props[0].solidId, it.solidId);
      assert.equal(props[0].material, solidById.get(it.solidId).material);
      assert.equal(props[0].cutaway, false);
    }
    assert.equal(propEntries.length, movingSolidIds.size);
  });
});

// Minimal PNG decoder (8-bit RGB/RGBA, all five filters). Rows come out top-first — the same order
// createImageBitmap + copyExternalImageToTexture give renderer_3d.js, so row r is v = (r + 0.5) / h.
function decodePng(buf) {
  assert.equal(buf.toString('latin1', 1, 4), 'PNG');
  let o = 8, w = 0, h = 0, ch = 0;
  const idat = [];
  while (o < buf.length) {
    const len = buf.readUInt32BE(o), type = buf.toString('latin1', o + 4, o + 8), data = buf.subarray(o + 8, o + 8 + len);
    if (type === 'IHDR') {
      w = data.readUInt32BE(0); h = data.readUInt32BE(4);
      assert.equal(data[8], 8, 'bit depth 8');
      ch = { 2: 3, 6: 4 }[data[9]];
      assert.ok(ch && data[12] === 0, 'RGB/RGBA, non-interlaced');
    } else if (type === 'IDAT') idat.push(data);
    o += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat)), stride = w * ch, px = new Uint8Array(h * stride);
  for (let r = 0; r < h; r++) {
    const f = raw[r * (stride + 1)], src = raw.subarray(r * (stride + 1) + 1, (r + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= ch ? px[r * stride + i - ch] : 0, b = r ? px[(r - 1) * stride + i] : 0;
      const c = i >= ch && r ? px[(r - 1) * stride + i - ch] : 0;
      const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
      const pred = [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][f];
      px[r * stride + i] = (src[i] + pred) & 255;
    }
  }
  return { w, h, ch, at: (r, c, k) => px[r * stride + c * ch + k] / 255 };
}

// ───────────────────────────── binaries ─────────────────────────────

describe('bundle completeness', { skip: SKIP }, () => {
  test('every path in art_manifest.json exists once any generated file does', () => {
    const missing = GENERATED.filter((f) => !existsSync(new URL(f, BUNDLE)));
    assert.deepEqual(missing, [], `incomplete bundle (${PRESENT.length}/${GENERATED.length} present) — missing: ${missing.join(', ')}`);
  });
});

describe('HMSH v1 meshes', { skip: SKIP }, () => {
  test('headers, exact byte sizes and manifest counts', () => {
    for (const m of manifest.meshes) {
      const { ab, nv, nt, indices } = load(m);
      const dv = new DataView(ab);
      assert.equal(String.fromCharCode(...new Uint8Array(ab, 0, 4)), 'HMSH', m.id);
      assert.equal(dv.getUint32(4, true), 1, `${m.id} version`);
      assert.equal(ab.byteLength, 16 + nv * HMESH_STRIDE + nt * 12, `${m.id} size`);
      assert.equal(nv, m.nv, `${m.id} nv`);
      assert.equal(nt, m.nt, `${m.id} nt`);
      let maxIdx = 0;
      for (const i of indices) if (i > maxIdx) maxIdx = i;
      assert.ok(maxIdx < nv, `${m.id} indices < nv`);
    }
  });

  test('vertices: finite, unit normals, extra = [styleId, ao, wear, 1], bounds match manifest', () => {
    for (const m of manifest.meshes) {
      const { vertices: V, nv } = load(m);
      const style = manifest.materials[m.material].styleId;
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let v = 0; v < nv; v++) {
        const o = v * F;
        for (let k = 0; k < F; k++) assert.ok(Number.isFinite(V[o + k]), `${m.id} v${v}[${k}] finite`);
        const nl = Math.hypot(V[o + 3], V[o + 4], V[o + 5]);
        assert.ok(Math.abs(nl - 1) < 1e-3, `${m.id} v${v} |n| = ${nl}`);
        assert.equal(V[o + 8], style, `${m.id} v${v} styleId`);
        assert.ok(V[o + 9] >= 0 && V[o + 9] <= 1 && V[o + 10] >= 0 && V[o + 10] <= 1, `${m.id} v${v} ao/wear`);
        assert.equal(V[o + 11], 1, `${m.id} v${v} extra.w`);
        for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], V[o + k]); hi[k] = Math.max(hi[k], V[o + k]); }
      }
      for (let k = 0; k < 3; k++) {
        assert.ok(Math.abs(lo[k] - m.bounds.min[k]) < 1e-4 && Math.abs(hi[k] - m.bounds.max[k]) < 1e-4, `${m.id} bounds[${k}]`);
      }
    }
  });

  test('outward CCW winding: positive enclosed volume, face normals agree with vertex normals', () => {
    for (const m of manifest.meshes) {
      const mesh = load(m);
      const V = mesh.vertices;
      let vol = 0, agree = 0, total = 0;
      for (const [a, b, c] of triangles(mesh)) {
        vol += (V[a] * (V[b + 1] * V[c + 2] - V[b + 2] * V[c + 1]) - V[a + 1] * (V[b] * V[c + 2] - V[b + 2] * V[c])
          + V[a + 2] * (V[b] * V[c + 1] - V[b + 1] * V[c])) / 6;
        const { n, area } = triGeom(V, a, b, c);
        const d = n[0] * (V[a + 3] + V[b + 3] + V[c + 3]) + n[1] * (V[a + 4] + V[b + 4] + V[c + 4]) + n[2] * (V[a + 5] + V[b + 5] + V[c + 5]);
        total += area;
        if (d > 0) agree += area;
      }
      assert.ok(vol > 0, `${m.id} signed volume ${vol} > 0`);
      assert.ok(agree / total > 0.999, `${m.id} normal agreement ${(agree / total).toFixed(5)}`);
    }
  });

  test('UVs are box-projected world metres / tileMeters (no stretching)', () => {
    for (const m of manifest.meshes) {
      const mesh = load(m);
      const V = mesh.vertices;
      const tile = manifest.materials[m.material].tileMeters;
      let bad = 0, n = 0;
      for (const [a, b, c] of triangles(mesh)) {
        const { n: nrm, area } = triGeom(V, a, b, c);
        if (area < 1e-5) continue;
        const uvArea = 0.5 * Math.abs((V[b + 6] - V[a + 6]) * (V[c + 7] - V[a + 7]) - (V[c + 6] - V[a + 6]) * (V[b + 7] - V[a + 7]));
        const expect = area * Math.max(Math.abs(nrm[0]), Math.abs(nrm[1]), Math.abs(nrm[2])) / (tile * tile);
        n++;
        if (Math.abs(uvArea / expect - 1) > 0.03) bad++;
      }
      assert.equal(bad, 0, `${m.id}: ${bad}/${n} triangles with stretched UVs`);
    }
  });
});

describe('alignment with scene_priors.json', { skip: SKIP }, () => {
  test('every static vertex lies inside a priors solid AABB (sconces: within 0.75 m of their torch; lintel brackets)', () => {
    for (const m of staticEntries) {
      const { vertices: V, nv } = load(m);
      for (let v = 0; v < nv; v++) {
        const x = V[v * F], y = V[v * F + 1], z = V[v * F + 2];
        const ok = priors.solids.some((s) => inBox(s, x, y, z))
          || priors.torches.some((t) => Math.hypot(x - t.pos[0], y - t.pos[1], z - t.pos[2]) < 0.75)
          || (m.material === 'stone_pillar' && inLintelBracket(x, y, z));
        assert.ok(ok, `${m.id} vertex (${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}) outside every solid`);
      }
    }
  });

  test('moving props rest inside their solid, fill its two largest extents and top out flush', () => {
    for (const m of propEntries) {
      const s = solidById.get(m.solidId);
      const { min, max } = m.bounds;
      for (let k = 0; k < 3; k++) {
        assert.ok(min[k] >= s.min[k] - EPS && max[k] <= s.max[k] + EPS, `${m.id} axis ${k} inside ${s.id}`);
      }
      const ext = [0, 1, 2].sort((a, b) => (s.max[b] - s.min[b]) - (s.max[a] - s.min[a]));
      for (const k of ext.slice(0, 2)) {
        const fill = (max[k] - min[k]) / (s.max[k] - s.min[k]);
        assert.ok(fill > 0.85, `${m.id} fills ${(fill * 100).toFixed(1)}% of ${s.id} axis ${k}`);
      }
      assert.ok(Math.abs(max[2] - s.max[2]) < FLUSH, `${m.id} top ${max[2]} flush with ${s.max[2]}`);
      const it = priors.interactables.find((i) => i.id === m.interactableId);
      if (it.kind === 'gate') {   // a blocking prop must reach its collider on every axis, incl. the collision axis
        for (let k = 0; k < 3; k++) {
          assert.ok(Math.abs(min[k] - s.min[k]) < EPS && Math.abs(max[k] - s.max[k]) < EPS,
            `${m.id} axis ${k} spans [${min[k].toFixed(3)}, ${max[k].toFixed(3)}] vs collider [${s.min[k]}, ${s.max[k]}]`);
        }
      }
    }
  });

  test('closed gate: iron lies on BOTH collider contact faces across the player\'s full standing height', () => {
    const gates = priors.interactables.filter((i) => i.kind === 'gate' && i.solidId);
    assert.ok(gates.length > 0);
    for (const it of gates) {
      const s = solidById.get(it.solidId);
      const m = propEntries.find((p) => p.interactableId === it.id);
      const mesh = load(m), V = mesh.vertices;
      const t = s.max[0] - s.min[0] < s.max[1] - s.min[1] ? 0 : 1;   // thin horizontal axis = collision axis
      const sp = 1 - t;
      for (const [face, out] of [[s.min[t], -1], [s.max[t], 1]]) {
        const zs = [], us = [];
        for (const [a, b, c] of triangles(mesh)) {
          if (![a, b, c].every((o) => Math.abs(V[o + t] - face) < EPS)) continue;
          const { n, area } = triGeom(V, a, b, c);
          if (area < 1e-7 || n[t] * out < 0.99) continue;
          zs.push([Math.min(V[a + 2], V[b + 2], V[c + 2]), Math.max(V[a + 2], V[b + 2], V[c + 2])]);
          us.push([Math.min(V[a + sp], V[b + sp], V[c + sp]), Math.max(V[a + sp], V[b + sp], V[c + sp])]);
        }
        const tag = `${m.id} face ${'xy'[t]}=${face}`;
        assert.ok(zs.length > 0, `${tag}: no geometry on the contact face`);
        const zTop = Math.min(s.max[2], s.min[2] + PLAYER_CONFIG.standHeight);
        for (let z = s.min[2] + 0.2; z <= zTop + 1e-9; z += 0.05) {
          assert.ok(zs.some(([lo, hi]) => z >= lo - 1e-4 && z <= hi + 1e-4), `${tag}: gap at player height z=${z.toFixed(2)}`);
        }
        let cov = 0, n = 0;
        for (let u = s.min[sp] + 0.025; u < s.max[sp]; u += 0.05, n++) if (us.some(([lo, hi]) => u >= lo && u <= hi)) cov++;
        assert.ok(cov / n > 0.85, `${tag}: covers ${(100 * cov / n).toFixed(1)}% of the gate width`);
      }
    }
  });

  test('walkable floor tops are flush with collider max z (no bumps, no holes)', () => {
    const cast = buildRayGrid(staticEntries);
    const floors = priors.solids.filter((s) => s.collidable && s.material === 'stone_floor' && !s.cutaway);
    assert.ok(floors.length > 0);
    for (const s of floors) {
      const top = s.max[2];
      const resting = priors.solids.filter((o) => o !== s && Math.abs(o.min[2] - top) < 1e-6);
      let flush = 0, n = 0;
      for (let x = s.min[0] + 0.06; x <= s.max[0] - 0.06; x += 0.21) {
        for (let y = s.min[1] + 0.06; y <= s.max[1] - 0.06; y += 0.21) {
          if (resting.some((o) => x > o.min[0] - 0.15 && x < o.max[0] + 0.15 && y > o.min[1] - 0.15 && y < o.max[1] + 0.15)) continue;
          const below = cast(x, y).filter((h) => h.t <= top + 0.9);
          assert.ok(below.length > 0, `${s.id}: hole at (${x.toFixed(2)}, ${y.toFixed(2)})`);
          const hz = Math.max(...below.map((h) => h.t));
          assert.ok(hz <= top + FLUSH, `${s.id}: bump ${hz.toFixed(4)} above top ${top} at (${x.toFixed(2)}, ${y.toFixed(2)})`);
          assert.ok(hz > top - 0.1, `${s.id}: surface sunk to ${hz.toFixed(3)} at (${x.toFixed(2)}, ${y.toFixed(2)})`);
          n++;
          if (Math.abs(hz - top) < FLUSH) flush++;
        }
      }
      assert.ok(n > 10, `${s.id}: sampled ${n} points`);
      assert.ok(flush / n > 0.85, `${s.id}: only ${(100 * flush / n).toFixed(1)}% of samples flush (rest are stone joints)`);
    }
  });

  test('gameplay plane |y| < 0.35 holds only collider geometry (or floor dressing <= 0.4 m)', () => {
    const allowed = priors.solids.filter((s) => s.collidable || s.max[2] - s.min[2] <= 0.4);
    for (const m of staticEntries) {
      const { vertices: V, nv } = load(m);
      for (let v = 0; v < nv; v++) {
        const x = V[v * F], y = V[v * F + 1], z = V[v * F + 2];
        if (Math.abs(y - priors.gameplayPlaneY) >= 0.35) continue;
        assert.ok(allowed.some((s) => inBox(s, x, y, z)), `${m.id} vertex (${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}) intrudes into the walk plane`);
      }
    }
  });

  test('doorway spandrels carry a pointed arch opening above the walk clearance', () => {
    const cast = buildRayGrid(staticEntries);
    // A wall resting on jambs at BOTH ends of its span (its y extent) with a gap between them.
    const jambsUnder = (s) => priors.solids.filter((o) => o !== s && Math.abs(o.max[2] - s.min[2]) < 1e-6
      && o.min[0] >= s.min[0] - 1e-6 && o.max[0] <= s.max[0] + 1e-6);
    const spandrels = priors.solids.filter((s) => s.material === 'stone_wall' && s.min[2] > 0
      && jambsUnder(s).some((o) => Math.abs(o.min[1] - s.min[1]) < 1e-6 && o.max[1] < s.max[1])
      && jambsUnder(s).some((o) => Math.abs(o.max[1] - s.max[1]) < 1e-6 && o.min[1] > s.min[1]));
    assert.ok(spandrels.length >= 2, 'found the doorway spandrels');
    for (const s of spandrels) {
      const x = 0.5 * (s.min[0] + s.max[0]);
      const above = cast(x, priors.gameplayPlaneY).filter((h) => h.t > s.min[2] - 0.5).map((h) => h.t);
      assert.ok(above.length > 0, `${s.id}: arch present`);
      assert.ok(Math.min(...above) > s.min[2] + 0.5, `${s.id}: arch intrados ${Math.min(...above).toFixed(2)} not above ${s.min[2]} + 0.5`);
    }
  });

  test('vaulted ceilings: ribs flush with the slab soffit, segmental bays rising between them', () => {
    assert.ok(CEILINGS.length > 0, 'found the ceiling slabs');
    const cast = buildRayGrid(staticEntries);
    const y = priors.gameplayPlaneY;
    for (const s of CEILINGS) {
      // walls resting under the slab across the walk plane (lintels, gate headers, spandrels) end the vault bays
      const under = priors.solids.filter((o) => o !== s && Math.abs(o.max[2] - s.min[2]) < 1e-6 && o.min[1] <= y && o.max[1] >= y);
      const soffit = [];
      for (let x = s.min[0] + 0.025; x < s.max[0]; x += 0.05) {
        if (under.some((o) => x > o.min[0] - 0.05 && x < o.max[0] + 0.05)) continue;
        const hits = cast(x, y).filter((h) => h.t >= s.min[2] - EPS && h.t <= s.max[2] + EPS).map((h) => h.t);
        assert.ok(hits.length > 0, `${s.id}: hole in the ceiling at x=${x.toFixed(2)}`);
        soffit.push(Math.min(...hits));
      }
      assert.ok(soffit.length > 20, `${s.id}: sampled ${soffit.length} points`);
      const lo = Math.min(...soffit), hi = Math.max(...soffit);
      assert.ok(lo >= s.min[2] - EPS && lo <= s.min[2] + 0.08, `${s.id}: ribs reach ${lo.toFixed(3)}, soffit is ${s.min[2]}`);
      assert.ok(hi - lo >= 0.18, `${s.id}: vault crowns rise only ${(hi - lo).toFixed(3)} m above the ribs`);
    }
  });

  test('crouch lintels: stone corbel shoulders at both ends, brackets on a closing wall, crouch passage clear', () => {
    assert.ok(LINTELS.length > 0, 'found the crouch lintels');
    const stone = staticEntries.filter((m) => m.material === 'stone_pillar' && !m.cutaway).map(load);
    const anyStone = (pred) => stone.some(({ vertices: V, nv }) => {
      for (let v = 0; v < nv; v++) if (pred(V[v * F], V[v * F + 1], V[v * F + 2])) return true;
      return false;
    });
    for (const s of LINTELS) {
      const z0 = s.min[2];
      for (const [e, sg] of [[s.min[0], 1], [s.max[0], -1]]) {
        assert.ok(anyStone((x, y, z) => (x - e) * sg >= -EPS && (x - e) * sg <= 0.4 && y >= s.min[1] - EPS && y <= s.max[1] + EPS
          && z >= z0 - EPS && z <= z0 + 1.0), `${s.id}: stone corbel shoulder at x=${e}`);
        for (const [face, k] of [[s.max[1], 0], [s.min[1], 1]]) {   // k: which bound of the closing wall touches the face
          const walled = priors.solids.some((o) => o !== s && !o.cutaway && !movingSolidIds.has(o.id)
            && Math.abs((k ? o.max[1] : o.min[1]) - face) < 1e-6 && o.min[2] < z0 && o.max[2] > z0 && o.min[0] < s.max[0] && o.max[0] > s.min[0]);
          if (!walled) continue;
          assert.ok(anyStone((x, y, z) => Math.abs(x - e) <= 0.32 && Math.abs(y - face) <= 0.6 && z >= z0 - 0.35 && z <= z0 - 0.1),
            `${s.id}: stepped bracket under the x=${e} shoulder against the wall at y=${face}`);
        }
      }
      for (const m of staticEntries) {   // nothing may hang into the crouch passage under (or beside) the lintel
        const { vertices: V, nv } = load(m);
        for (let v = 0; v < nv; v++) {
          const x = V[v * F], y = V[v * F + 1], z = V[v * F + 2];
          assert.ok(!(x > s.min[0] - 0.5 && x < s.max[0] + 0.5 && Math.abs(y - priors.gameplayPlaneY) < 1.0
            && z > priors.spawn.z + FLUSH && z < z0 - EPS),
          `${s.id}: ${m.id} vertex (${x.toFixed(3)}, ${y.toFixed(3)}, ${z.toFixed(3)}) inside the crouch passage`);
        }
      }
    }
  });

  test('back walls: a deep recessed blind-arch bay and a high barred window in each', () => {
    assert.ok(BACK_WALLS.length > 0, 'found the camera-facing back walls');
    const castY = buildRayGrid(staticEntries, 1, 0.25);
    const iron = staticEntries.filter((m) => m.material === 'iron_gate' && !m.cutaway).map(load);
    const z = priors.spawn.z + Math.max(...priors.torches.map((t) => t.pos[2] - priors.spawn.z));   // flame height
    for (const s of BACK_WALLS) {
      let run = 0, best = 0;
      for (let x = s.min[0] + 0.025; x < s.max[0]; x += 0.05) {
        const hits = castY(x, z).filter((h) => h.t > priors.gameplayPlaneY + 0.35).map((h) => h.t);
        const first = hits.length ? Math.min(...hits) : Infinity;
        run = first >= s.min[1] + 0.22 && first <= s.max[1] ? run + 0.05 : 0;
        best = Math.max(best, run);
      }
      assert.ok(best >= 0.9, `${s.id}: widest visible recess (>= 0.22 m deep) at z=${z} is only ${best.toFixed(2)} m`);
      const grate = [];
      for (const { vertices: V, nv } of iron) {
        for (let v = 0; v < nv; v++) {
          const o = v * F;
          if (V[o] > s.min[0] && V[o] < s.max[0] && V[o + 1] >= s.min[1] + 0.12 && V[o + 1] <= s.max[1] - 0.04
            && V[o + 2] >= priors.spawn.z + 2.8) grate.push([V[o], V[o + 1], V[o + 2]]);
        }
      }
      assert.ok(grate.length > 0, `${s.id}: iron window grate set into the wall above head height`);
      // The bars hug the window's back pane: the pane strips they hide in the 2D plate (PBR fallback) and the
      // plate's painted bars then part by only ~1 cm at ±25° tilt instead of opening stripes beside every bar.
      const xs = grate.map((p) => p[0]);
      const xc = 0.5 * (Math.min(...xs) + Math.max(...xs));                // between the two middle bars
      const zc = Math.min(...grate.map((p) => p[2])) + 0.12;               // above the sill, below the low crossbar
      const pane = Math.min(...castY(xc, zc).filter((h) => h.t > s.min[1] + 0.12).map((h) => h.t));
      const gap = pane - Math.max(...grate.map((p) => p[1]));
      assert.ok(gap >= 0 && gap <= 0.03, `${s.id}: grate stands ${gap.toFixed(3)} m in front of the window back pane (<= 0.03)`);
    }
  });

  test('torch sconces: forged iron below every flame, nothing within 0.12 m of it', () => {
    const iron = staticEntries.filter((m) => m.material === 'iron_gate' && !m.cutaway).map(load);
    assert.ok(iron.length === 1, 'static iron mesh present');
    for (const t of priors.torches) {
      const [px, py, pz] = t.pos;
      let cup = false;
      for (const mesh of iron) {
        const V = mesh.vertices;
        for (let v = 0; v < mesh.nv && !cup; v++) {
          const o = v * F;
          cup = Math.hypot(V[o] - px, V[o + 1] - py) < 0.1 && V[o + 2] < pz - 0.1 && V[o + 2] > pz - 0.45;
        }
      }
      assert.ok(cup, `${t.id}: sconce cup under the flame`);
      for (const m of staticEntries) {
        const { vertices: V, nv } = load(m);
        for (let v = 0; v < nv; v++) {
          const o = v * F;
          const r = Math.hypot(V[o] - px, V[o + 1] - py);
          assert.ok(!(r < 0.12 && V[o + 2] > pz - 0.12 && V[o + 2] < pz + 0.6), `${t.id}: ${m.id} geometry crowds the flame`);
        }
      }
    }
  });
});

describe('PBR textures', { skip: SKIP }, () => {
  test('renderer_3d.js still uploads top-first and builds B along +v (the contract the export targets)', () => {
    const src = readFileSync(new URL('../../web/engine/renderer_3d.js', import.meta.url), 'utf8');
    assert.ok(!/flipY|imageOrientation/.test(src), 'renderer flips images on upload — revisit write_image()');
    assert.match(src, /let B = \(dp2p \* duv1\.y \+ dp1p \* duv2\.y\)/, 'B = dP/dv');
    assert.match(src, /B \* inv \* nrmT\.y/, 'green decodes along B');
  });

  for (const kind of ['scan', 'procedural']) {
    test(`height-ramp probe (${kind} path): relief lights from the true uphill direction along v`, () => {
      const probe = manifest.normalProbe?.[kind];
      assert.ok(probe, `manifest.normalProbe.${kind}`);
      const alb = decodePng(readFileSync(new URL(probe.alb, BUNDLE)));
      const nrm = decodePng(readFileSync(new URL(probe.nrm, BUNDLE)));
      assert.equal(alb.h, nrm.h);
      const rowMean = (img, k) => Array.from({ length: img.h }, (_, r) => {
        let acc = 0;
        for (let c = 0; c < img.w; c++) acc += img.at(r, c, k);
        return acc / img.w;
      });
      const hgt = rowMean(alb, 0), nx = rowMean(nrm, 0).map((g) => 2 * g - 1), ny = rowMean(nrm, 1).map((g) => 2 * g - 1);
      let ok = 0, n = 0;
      for (let r = 2; r < alb.h - 2; r++, n++) {   // (the seamless gradient wraps at the two edge rows)
        const dhdv = hgt[r + 1] - hgt[r - 1];      // +row is +v in the renderer
        assert.ok(Math.abs(dhdv) > 1e-3, 'probe ramp is one-directional along v');
        // N = T*n.x + B*n.y + N*n.z with B = +v: a surface rising toward +v must tilt its normal toward -v.
        if (Math.sign(ny[r]) === -Math.sign(dhdv) && Math.abs(ny[r]) > 0.05 && Math.abs(nx[r]) < 0.02) ok++;
      }
      assert.equal(ok, n, `${kind}: ${n - ok}/${n} rows light from the wrong side along v`);
    });
  }

  test('alb/nrm/orm are JPEGs with matching power-of-two sizes', () => {
    for (const [name, m] of Object.entries(manifest.materials)) {
      const sizes = ['alb', 'nrm', 'orm'].map((k) => jpegSize(readFileSync(new URL(m[k], BUNDLE))));
      for (const { w, h } of sizes) {
        assert.ok(w >= 256 && (w & (w - 1)) === 0 && w === h, `${name}: ${w}x${h} power-of-two square`);
        assert.equal(w, m.size[0]);
        assert.equal(h, m.size[1]);
      }
    }
  });
});

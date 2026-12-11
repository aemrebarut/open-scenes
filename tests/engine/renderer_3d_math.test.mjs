// tests/engine/renderer_3d_math.test.mjs — node --test tests/engine/renderer_3d_math.test.mjs
// Pure-JS half of web/engine/renderer_3d.js: binary parsers, graybox/unit-box meshes, UBO/instance
// packers, room shadow VP and the articulated dummy. Section 5 drives createRenderer3D against a tiny
// fake WebGPU device to pin resize / culling / skin-palette / teardown contracts. Section 6 pins the V2
// plate math (projection, manifest, tone curves, bloom taps), section 7 the V2 frame graph contracts
// (zero per-frame GPU object creation, plate routing and lifecycle) and section 8 the P3_2 cinema FX
// (tilt framing, moonlight shafts, film finish, hero cohesion). No real GPU required.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createWorldPriors } from '../../web/engine/priors.js';
import {
  HMESH_STRIDE, HSKIN_STRIDE, MAX_LIGHTS, MAX_BONES, MAX_INSTANCES, SCENE_UBO_BYTES, INSTANCE_STRIDE_BYTES,
  PLATE_UBO_BYTES, VFX_UBO_BYTES, POST_UBO_BYTES,
  MATERIAL_PALETTE, parseHMeshBuffer, parseHSkinBuffer, buildUnitBoxMesh, buildPriorsGraybox,
  computeRoomShadowVP, packSceneUBO, packInstance, buildDummyParts, createRenderer3D,
  packPlateUBO, computePlateProjection, computeRoomFlicker, torchFlicker, platesFromManifest,
  srgbToLinear, linearToSrgb, acesFilm, invAcesFilm, computeBlurTaps,
  plateRoomSpan, PLATE_FEATHER_TAPS, plateFeatherVisibility,
  FG_SLABS_PER_ROOM, buildForegroundFrameMesh, SHAFT_STRIDE_BYTES, MOON_COLOR, buildMoonShafts,
} from '../../web/engine/renderer_3d.js';
import { createCameraRig, TILT_LIMITS } from '../../web/engine/camera_rig.js';

const PRIORS_PATH = fileURLToPath(new URL('../../scenes/04-pop-dungeon/scene_priors.json', import.meta.url));
const raw = JSON.parse(readFileSync(PRIORS_PATH, 'utf8'));
const world = createWorldPriors(raw);

const close = (a, b, eps = 1e-5) => assert.ok(Math.abs(a - b) <= eps, `expected ${a} ≈ ${b}`);
const KEY_DIR = [0.22, -0.78, 0.58];
const FLOATS = 12; // .hmesh floats per vertex

// Column-major M * [x, y, z, 1].
function xform(m, x, y, z) {
  return [0, 1, 2, 3].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]);
}
function boxCorners(m) {
  const out = [];
  for (const x of [-0.5, 0.5]) for (const y of [-0.5, 0.5]) for (const z of [-0.5, 0.5]) out.push(xform(m, x, y, z));
  return out;
}
function partsZRange(parts) {
  let lo = Infinity, hi = -Infinity;
  for (const p of parts) for (const c of boxCorners(p.modelMat)) { lo = Math.min(lo, c[2]); hi = Math.max(hi, c[2]); }
  return [lo, hi];
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vtx = (v, i) => [v[i * FLOATS], v[i * FLOATS + 1], v[i * FLOATS + 2]];
const nrm = (v, i) => [v[i * FLOATS + 3], v[i * FLOATS + 4], v[i * FLOATS + 5]];

// Every triangle: unit normals, CCW outward winding, normal pointing away from its box center.
function assertClosedBoxes(vertices, indices, boxes) {
  const nv = vertices.length / FLOATS;
  for (let t = 0; t < indices.length; t += 3) {
    const [i0, i1, i2] = [indices[t], indices[t + 1], indices[t + 2]];
    for (const i of [i0, i1, i2]) assert.ok(i < nv, `index ${i} >= nv ${nv}`);
    const n = nrm(vertices, i0);
    close(Math.hypot(...n), 1);
    const p0 = vtx(vertices, i0), p1 = vtx(vertices, i1), p2 = vtx(vertices, i2);
    const area = dot(cross(sub(p1, p0), sub(p2, p0)), n);
    const box = boxes[Math.floor(t / 36)];
    const degenerate = box.max.some((v, a) => v === box.min[a]);
    if (!degenerate) assert.ok(area > 0, `triangle ${t / 3} winds inward (${area})`);
    const c = box.min.map((v, a) => (v + box.max[a]) / 2);
    assert.ok(dot(sub(p0, c), n) >= 0, `triangle ${t / 3} normal points inward`);
  }
}

// Exporter header: 4 ASCII magic bytes, then u32 version (tools/build_scene03_*_blender.py).
function writeHeader(dv, magic, version) {
  for (let i = 0; i < 4; i++) dv.setUint8(i, magic.charCodeAt(i));
  dv.setUint32(4, version, true);
}

function makeHMesh(nv, nt, { truncateBy = 0, badIndex = false, magic = 'HMSH', version = 1 } = {}) {
  const buf = new ArrayBuffer(16 + nv * HMESH_STRIDE + nt * 12 - truncateBy);
  const dv = new DataView(buf);
  writeHeader(dv, magic, version);
  dv.setUint32(8, nv, true); dv.setUint32(12, nt, true);
  if (truncateBy) return buf;
  const f = new Float32Array(buf, 16, nv * FLOATS);
  for (let i = 0; i < f.length; i++) f[i] = i * 0.5;
  const idx = new Uint32Array(buf, 16 + nv * HMESH_STRIDE, nt * 3);
  for (let i = 0; i < idx.length; i++) idx[i] = i % nv;
  if (badIndex) idx[idx.length - 1] = nv;
  return buf;
}

function makeHSkin(nv, nt, nBones, { truncateBy = 0, magic = 'HSKN', version = 1, strayJoint = null } = {}) {
  const buf = new ArrayBuffer(20 + nv * HSKIN_STRIDE + nt * 12 - truncateBy);
  const dv = new DataView(buf);
  writeHeader(dv, magic, version);
  dv.setUint32(8, nv, true); dv.setUint32(12, nt, true); dv.setUint32(16, nBones, true);
  if (truncateBy) return buf;
  for (let v = 0; v < nv; v++) {
    const o = 20 + v * HSKIN_STRIDE;
    dv.setFloat32(o, v + 0.25, true);          // pos.x
    dv.setUint8(o + 32, v % Math.max(nBones, 1)); // jnts.x
    dv.setUint8(o + 36, 255);                  // wgts.x
  }
  if (strayJoint) {                            // jnts.y of the last vertex, with the given weight
    const o = 20 + (nv - 1) * HSKIN_STRIDE;
    dv.setUint8(o + 33, strayJoint.joint);
    dv.setUint8(o + 37, strayJoint.weight);
  }
  const idx = new Uint32Array(buf, 20 + nv * HSKIN_STRIDE, nt * 3);
  for (let i = 0; i < idx.length; i++) idx[i] = (i * 7) % nv;
  return buf;
}

describe('1. binary .hmesh / .hskin parsers', () => {
  test('parseHMeshBuffer round-trips a synthetic 16 B header + 48 B vertices + u32 indices', () => {
    const m = parseHMeshBuffer(makeHMesh(5, 3));
    assert.equal(m.nv, 5); assert.equal(m.nt, 3);
    assert.ok(m.vertices instanceof Float32Array && m.indices instanceof Uint32Array);
    assert.equal(m.vertices.length, 5 * FLOATS);
    assert.equal(m.indices.length, 9);
    assert.equal(m.vertices[0], 0); assert.equal(m.vertices[59], 29.5);
    assert.deepEqual([...m.indices], [0, 1, 2, 3, 4, 0, 1, 2, 3]);
  });

  test('parseHSkinBuffer round-trips a synthetic 20 B header + 40 B vertices + u32 indices', () => {
    const s = parseHSkinBuffer(makeHSkin(4, 2, 3));
    assert.equal(s.nv, 4); assert.equal(s.nt, 2); assert.equal(s.nBones, 3);
    assert.ok(s.vertices instanceof Uint8Array && s.indices instanceof Uint32Array);
    assert.equal(s.vertices.length, 4 * HSKIN_STRIDE);
    const dv = new DataView(s.vertices.buffer, s.vertices.byteOffset);
    close(dv.getFloat32(HSKIN_STRIDE * 2, true), 2.25);
    assert.equal(s.vertices[HSKIN_STRIDE * 2 + 32], 2);
    assert.equal(s.vertices[HSKIN_STRIDE * 2 + 36], 255);
    assert.deepEqual([...s.indices], [0, 3, 2, 1, 0, 3]);
  });

  test('truncated, empty, out-of-range and non-ArrayBuffer inputs throw descriptive errors', () => {
    assert.throws(() => parseHMeshBuffer(new ArrayBuffer(8)), /hmesh: truncated header/);
    assert.throws(() => parseHMeshBuffer(makeHMesh(5, 3, { truncateBy: 4 })), /hmesh: truncated \(\d+ < \d+ bytes/);
    assert.throws(() => parseHSkinBuffer(makeHSkin(4, 2, 3, { truncateBy: 1 })), /hskin: truncated/);
    assert.throws(() => parseHSkinBuffer(new ArrayBuffer(12)), /hskin: truncated header/);
    assert.throws(() => parseHMeshBuffer(makeHMesh(0, 0)), /hmesh: empty mesh/);
    assert.throws(() => parseHMeshBuffer(makeHMesh(5, 3, { badIndex: true })), /hmesh: index 5 .* out of range/);
    assert.throws(() => parseHMeshBuffer(new Uint8Array(64)), /expected an ArrayBuffer/);
  });

  test('swapped formats and unsupported versions are rejected by magic / version (review #3)', () => {
    assert.throws(() => parseHSkinBuffer(makeHMesh(3, 1)), /hskin: bad magic "HMSH" \(expected "HSKN"\)/);
    assert.throws(() => parseHMeshBuffer(makeHSkin(4, 2, 3)), /hmesh: bad magic "HSKN" \(expected "HMSH"\)/);
    assert.throws(() => parseHMeshBuffer(makeHMesh(3, 1, { magic: '\0\0\0\0' })), /hmesh: bad magic/);
    assert.throws(() => parseHMeshBuffer(makeHMesh(3, 1, { version: 2 })), /hmesh: unsupported version 2 \(expected 1\)/);
    assert.throws(() => parseHSkinBuffer(makeHSkin(4, 2, 3, { version: 0 })), /hskin: unsupported version 0/);
  });

  test('hskin rejects unsupported bone counts and weighted joints >= nBones (review #4)', () => {
    assert.throws(() => parseHSkinBuffer(makeHSkin(4, 2, 0)), /hskin: unsupported bone count 0 \(expected 1\.\.64\)/);
    assert.throws(() => parseHSkinBuffer(makeHSkin(4, 2, MAX_BONES + 1)), /hskin: unsupported bone count 65/);
    assert.equal(parseHSkinBuffer(makeHSkin(4, 2, MAX_BONES)).nBones, MAX_BONES);
    assert.throws(() => parseHSkinBuffer(makeHSkin(4, 2, 2, { strayJoint: { joint: 2, weight: 1 } })), /hskin: vertex 3 weights joint 2 >= nBones 2/);
    // An out-of-range joint index with zero weight never contributes, so it is accepted.
    assert.equal(parseHSkinBuffer(makeHSkin(4, 2, 2, { strayJoint: { joint: 9, weight: 0 } })).nBones, 2);
  });
});

describe('2. procedural meshes', () => {
  test('buildUnitBoxMesh: 24 verts / 36 indices in [-0.5, 0.5]^3, CCW outward, extra = 1', () => {
    const { vertices, indices } = buildUnitBoxMesh();
    assert.equal(vertices.length, 24 * FLOATS);
    assert.equal(indices.length, 36);
    for (let i = 0; i < 24; i++) {
      for (const c of vtx(vertices, i)) assert.equal(Math.abs(c), 0.5);
      for (let e = 8; e < 12; e++) assert.equal(vertices[i * FLOATS + e], 1);
    }
    assertClosedBoxes(vertices, indices, [{ min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5] }]);
  });

  test('buildPriorsGraybox on 04-pop-dungeon: 37 solids, 24 verts + 36 indices each, valid & outward', () => {
    for (const priors of [raw, world]) {
      const g = buildPriorsGraybox(priors);
      assert.equal(g.solids.length, 37);
      assert.equal(g.vertices.length, 37 * 24 * FLOATS);
      assert.equal(g.indices.length, 37 * 36);
      g.solids.forEach((s, k) => {
        assert.equal(s.firstIndex, k * 36);
        assert.equal(s.indexCount, 36);
        assert.equal(s.id, raw.solids[k].id);
        assert.equal(s.roomId, raw.solids[k].roomId);
        assert.equal(s.material, raw.solids[k].material);
        assert.ok(s.material in MATERIAL_PALETTE, `${s.material} missing from MATERIAL_PALETTE`);
      });
      assertClosedBoxes(g.vertices, g.indices, raw.solids);
    }
  });

  test('graybox vertices reproduce each authored [min, max] exactly; UVs are world-planar meters', () => {
    const g = buildPriorsGraybox(raw);
    raw.solids.forEach((s, k) => {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = k * 24; i < (k + 1) * 24; i++) {
        const p = vtx(g.vertices, i);
        for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); }
        const n = nrm(g.vertices, i);
        if (n[1] === -1) { close(g.vertices[i * FLOATS + 6], p[0]); close(g.vertices[i * FLOATS + 7], p[2]); } // front face: (x, z)
      }
      for (let a = 0; a < 3; a++) { close(lo[a], s.min[a]); close(hi[a], s.max[a]); }
    });
  });

  test('graybox preserves cutaway flags (front walls + front arch jambs only)', () => {
    const ids = buildPriorsGraybox(raw).solids.filter((s) => s.cutaway).map((s) => s.id).sort();
    assert.deepEqual(ids, ['r0_arch_jamb_front', 'r0_front_wall', 'r1_arch_jamb_front', 'r1_front_wall', 'r2_front_wall']);
  });
});

describe('3. uniform / instance packers & shadow VP', () => {
  test('buffer constants are 16-byte aligned and match the WGSL layouts', () => {
    assert.equal(SCENE_UBO_BYTES, 496);
    assert.equal(INSTANCE_STRIDE_BYTES, 112);
    assert.equal(SCENE_UBO_BYTES % 16, 0);
    assert.equal(INSTANCE_STRIDE_BYTES % 16, 0);
    assert.equal(SCENE_UBO_BYTES, 64 * 2 + 16 * 7 + MAX_LIGHTS * 32);
    assert.equal(INSTANCE_STRIDE_BYTES, 64 + 16 * 3);
    assert.equal(HMESH_STRIDE, 48); assert.equal(HSKIN_STRIDE, 40);
    assert.equal(MAX_LIGHTS, 8); assert.equal(MAX_BONES, 64); assert.equal(MAX_INSTANCES, 256);
  });

  test('packSceneUBO writes the exact float offsets, clamps lights to 8, zero-fills the rest, no NaNs', () => {
    const vp = Float32Array.from({ length: 16 }, (_, i) => i + 1);
    const lvp = Float32Array.from({ length: 16 }, (_, i) => 100 + i);
    const lights = Array.from({ length: 10 }, (_, i) => ({ pos: [i, i + 0.5, 2.6], radius: 7.5, color: [1, 0.62, 0.24], intensity: 6 + i }));
    const out = new Float32Array(SCENE_UBO_BYTES / 4).fill(NaN);
    const ret = packSceneUBO(out, {
      viewProj: vp, lightVP: lvp, camPos: [6, -12.6, 2.5], simTime: 3.5,
      keyDir: [0.2, -0.8, 0.6], keyIntensity: 1.1, keyColor: [0.5, 0.6, 0.8], shadowBias: 0.0015,
      ambientSky: [0.06, 0.07, 0.11], hazeDensity: 0.035, ambientGnd: [0.03, 0.03, 0.02], hazeHeightFalloff: 0.35,
      hazeColor: [0.04, 0.05, 0.08], exposure: 1.5, shadowTexelSize: 1 / 1024, lights,
    });
    assert.equal(ret, out);
    assert.deepEqual([...out.subarray(0, 16)], [...vp]);
    assert.deepEqual([...out.subarray(16, 32)], [...lvp]);
    close(out[32], 6); close(out[33], -12.6); close(out[34], 2.5); close(out[35], 3.5);
    close(out[39], 1.1); close(out[43], 0.0015); close(out[47], 0.035); close(out[51], 0.35); close(out[55], 1.5);
    assert.equal(out[56], 8);
    close(out[57], 1 / 1024);
    // lights[0] at floats 60..67, lights[7] at 116..123.
    assert.deepEqual([...out.subarray(60, 68)].map((v) => +v.toFixed(4)), [0, 0.5, 2.6, 7.5, 1, 0.62, 0.24, 6]);
    close(out[116], 7); close(out[123], 13);
    assert.ok(out.every(Number.isFinite), 'UBO contains NaN/Infinity');

    // Fewer lights: inactive slots are zeroed (intensity 0) and count is exact.
    packSceneUBO(out, { viewProj: vp, lightVP: lvp, lights: lights.slice(0, 2) });
    assert.equal(out[56], 2);
    assert.ok(out.subarray(76, 124).every((v) => v === 0));
    assert.ok(out.every(Number.isFinite));
    assert.throws(() => packSceneUBO(new Float32Array(100), { viewProj: vp, lightVP: lvp }), /need 124 floats/);
  });

  test('packInstance writes a 28-float record at slot * 28 without touching neighbours', () => {
    const out = new Float32Array(3 * 28);
    const m = Float32Array.from({ length: 16 }, (_, i) => i * 2);
    packInstance(out, 1, { modelMat: m, baseColor: [0.1, 0.2, 0.3], alpha: 0.5, roughness: 0.4, metallic: 0.9, texMix: 1, styleId: 5, emissive: [2, 3, 4] });
    assert.ok(out.subarray(0, 28).every((v) => v === 0));
    assert.ok(out.subarray(56).every((v) => v === 0));
    assert.deepEqual([...out.subarray(28, 44)], [...m]);
    assert.deepEqual([...out.subarray(44, 56)].map((v) => +v.toFixed(4)), [0.1, 0.2, 0.3, 0.5, 0.4, 0.9, 1, 5, 2, 3, 4, 0]);
    packInstance(out, 0, { modelMat: m, baseColor: [1, 1, 1] }); // defaults
    assert.deepEqual([...out.subarray(16, 28)].map((v) => +v.toFixed(4)), [1, 1, 1, 1, 0.8, 0, 0, 0, 0, 0, 0, 0]);
  });

  test('computeRoomShadowVP keeps every room interior inside the light frustum with NDC z ∈ [0, 1]', () => {
    for (const room of raw.rooms) {
      const vp = computeRoomShadowVP(room.bounds, KEY_DIR);
      assert.ok(vp instanceof Float32Array && vp.every(Number.isFinite));
      const { min, max } = room.bounds;
      for (const x of [min[0], max[0]]) for (const y of [min[1], max[1]]) for (const z of [min[2], max[2]]) {
        const [cx, cy, cz, cw] = xform(vp, x, y, z);
        close(cw, 1, 1e-6); // orthographic
        assert.ok(cz >= 0 && cz <= 1, `${room.id} corner z ${cz}`);
        assert.ok(Math.abs(cx) <= 1 && Math.abs(cy) <= 1, `${room.id} corner xy ${cx}, ${cy}`);
      }
      // Points nearer the light have smaller depth.
      const c = min.map((v, a) => (v + max[a]) / 2);
      const zNear = xform(vp, c[0] + KEY_DIR[0], c[1] + KEY_DIR[1], c[2] + KEY_DIR[2])[2];
      assert.ok(zNear < xform(vp, ...c)[2]);
    }
    const out = new Float32Array(16);
    assert.equal(computeRoomShadowVP(raw.rooms[0].bounds, KEY_DIR, out), out);
    assert.ok(computeRoomShadowVP(raw.rooms[0].bounds, [0, 0, 1]).every(Number.isFinite)); // straight-down light
  });
});

describe('4. articulated dummy', () => {
  const basePose = (over = {}) => ({
    x: 2, y: 0, z: 0, facing: 1, vx: 0, vz: 0, state: 'IDLE', stateTime: 0, prevState: 'IDLE', blendAlpha: 1,
    grounded: true, crouching: false, ledgeId: null, roomId: 'room_01_entry',
    ikTargets: {
      lHand: { x: 0, y: 0, z: 0, weight: 0 }, rHand: { x: 0, y: 0, z: 0, weight: 0 },
      lFoot: { x: 0, y: 0, z: 0, weight: 0 }, rFoot: { x: 0, y: 0, z: 0, weight: 0 },
    },
    events: [], ...over,
  });

  test('standing idle: 11 finite body parts spanning z ∈ [0, 1.75] around the feet', () => {
    const parts = buildDummyParts(basePose(), 0);
    assert.equal(parts.length, 11);
    assert.deepEqual(parts.map((p) => p.name), [
      'torso', 'head', 'visor', 'upperArmL', 'foreArmL', 'thighL', 'shinL', 'upperArmR', 'foreArmR', 'thighR', 'shinR',
    ]);
    for (const p of parts) assert.ok(p.modelMat.every(Number.isFinite), `${p.name} has non-finite matrix`);
    const [lo, hi] = partsZRange(parts);
    assert.ok(Math.abs(lo) < 0.01, `feet at ${lo}`);
    close(hi, 1.75, 0.02);
    for (const p of parts) for (const c of boxCorners(p.modelMat)) assert.ok(Math.abs(c[0] - 2) <= 0.3, `${p.name} x ${c[0]}`);
  });

  test('crouching stays within the 0.95 m crouch height', () => {
    const [lo, hi] = partsZRange(buildDummyParts(basePose({ crouching: true, state: 'CROUCH' }), 0));
    // Steeply angled shin boxes may sink up to half their 0.15 m thickness into the (opaque) floor slab.
    assert.ok(lo >= -0.075, `crouch low ${lo}`);
    assert.ok(hi <= 0.95, `crouch height ${hi}`);
  });

  test('facing indicator (visor) sits on the +X side facing right and -X side facing left', () => {
    const visorX = (facing) => buildDummyParts(basePose({ facing }), 0).find((p) => p.name === 'visor').modelMat[12];
    assert.ok(visorX(1) > 2.1);
    assert.ok(visorX(-1) < 1.9);
  });

  test('running swings the legs; airborne lifts the feet off the ground', () => {
    const footX = (m) => m[12] + m[8] / 2; // shin far end
    const run = buildDummyParts(basePose({ vx: 4.5, state: 'RUN' }), 0.2);
    const stride = footX(run[6].modelMat) - footX(run[10].modelMat);
    assert.ok(Math.abs(stride) > 0.3, `stride separation ${stride}`);
    const idle = buildDummyParts(basePose(), 0.2);
    close(footX(idle[6].modelMat), footX(idle[10].modelMat), 1e-4);
    const [lo] = partsZRange(buildDummyParts(basePose({ grounded: false, state: 'JUMP', vz: 3 }), 0));
    assert.ok(lo > 0.05, `airborne feet at ${lo}`);
  });

  test('active ikTargets emit glowing markers at the exact target; hands reach reachable targets', () => {
    const lHand = { x: 2.12, y: 0.24, z: 1.95, weight: 1 };
    const rHand = { x: 2.12, y: -0.24, z: 1.95, weight: 1 };
    const pose = basePose({ state: 'LEDGE_HANG', ledgeId: 'r0_ledge', grounded: false, ikTargets: {
      lHand, rHand, lFoot: { x: 0, y: 0, z: 0, weight: 0.005 }, rFoot: { x: 2, y: -0.1, z: 0.1, weight: 0.6 },
    } });
    const parts = buildDummyParts(pose, 0);
    assert.deepEqual(parts.slice(11).map((p) => p.name), ['ik_lHand', 'ik_rHand', 'ik_rFoot']);
    for (const [name, t] of [['ik_lHand', lHand], ['ik_rHand', rHand], ['ik_rFoot', pose.ikTargets.rFoot]]) {
      const m = parts.find((p) => p.name === name);
      close(m.modelMat[12], t.x); close(m.modelMat[13], t.y); close(m.modelMat[14], t.z);
      close(m.modelMat[0], 0.09); close(m.modelMat[10], 0.09);
      assert.ok(m.emissive.some((v) => v > 0.5), `${name} not emissive`);
    }
    for (const p of parts.slice(0, 11)) assert.deepEqual([...p.emissive], [0, 0, 0]);
    // Forearm far end (center + half the local Z axis) lands on the hand target.
    for (const [name, t] of [['foreArmL', lHand], ['foreArmR', rHand]]) {
      const m = parts.find((p) => p.name === name).modelMat;
      close(m[12] + m[8] / 2, t.x, 1e-4); close(m[13] + m[9] / 2, t.y, 1e-4); close(m[14] + m[10] / 2, t.z, 1e-4);
    }
    // Upper + fore arm keep their lengths (0.30 + 0.28 m).
    const len = (n) => { const m = parts.find((p) => p.name === n).modelMat; return Math.hypot(m[8], m[9], m[10]); };
    close(len('upperArmL'), 0.30, 1e-4); close(len('foreArmL'), 0.28, 1e-4);
  });

  test('reuses pooled part records across calls (zero-GC) and truncates when markers disappear', () => {
    const out = [];
    const withMarker = basePose({ ikTargets: { ...basePose().ikTargets, lHand: { x: 2, y: 0, z: 1, weight: 1 } } });
    const a = buildDummyParts(withMarker, 0, out);
    assert.equal(a, out);
    assert.equal(out.length, 12);
    const first = out[0], marker = out[11];
    buildDummyParts(basePose(), 0.1, out);
    assert.equal(out.length, 11);
    assert.equal(out[0], first);
    buildDummyParts(withMarker, 0.2, out);
    assert.equal(out[11], marker);
  });
});

// ───────────────────────── 5. createRenderer3D on a fake WebGPU device ─────────────────────────

// Minimal WebGPU stand-in: any unknown method returns another stub, so only the behaviour under
// test is modelled explicitly (device teardown, canvas/swapchain size, fetch-driven loads).
function makeFakeGPU() {
  const stats = {
    deviceDestroyed: 0, unconfigured: 0, listeners: 0, lastInstances: null,
    creates: {}, textures: [], texDestroyed: 0, bitmapsClosed: 0, bitmapOpts: null,
    passes: [], draws: [], lastPlate: null, lastScene: null, lastPost: null, shaders: [], pipelines: [],
  };
  const stub = (own = {}) => new Proxy(own, {
    get: (t, k) => (k in t ? t[k] : k === 'then' || typeof k === 'symbol' ? undefined : () => stub()),
  });
  // Every device.create*() call is counted in stats.creates (V2 zero-allocation contract).
  const counting = (own) => new Proxy(own, {
    get: (t, k) => {
      if (typeof k === 'symbol' || k === 'then') return undefined;
      const v = k in t ? t[k] : () => stub();
      if (!k.startsWith('create') || typeof v !== 'function') return v;
      return (...args) => { stats.creates[k] = (stats.creates[k] ?? 0) + 1; return v(...args); };
    },
  });
  // Render passes are recorded as { colors: [{ format, size }], depth } (views remember their texture);
  // their draws go to stats.draws as { pass (index into passes), entry (pipeline vertex entry point),
  // count, instances, firstIndex, firstInstance }.
  const dims = (sz) => (Array.isArray(sz) ? [...sz] : [sz.width, sz.height ?? 1]);
  const target = (a) => (a.view?.desc?.format ? { format: a.view.desc.format, size: dims(a.view.desc.size) } : 'swapchain');
  const device = counting({
    createTexture: (desc) => {
      stats.textures.push(desc);
      return stub({ destroy: () => { stats.texDestroyed++; }, createView: () => stub({ desc }) });
    },
    createCommandEncoder: () => stub({
      beginRenderPass: (d) => {
        const pass = stats.passes.push({ colors: (d.colorAttachments ?? []).map(target), depth: !!d.depthStencilAttachment }) - 1;
        let entry = null;
        return stub({
          setPipeline: (p) => { entry = p.desc?.vertex?.entryPoint ?? null; },
          draw: (count, instances = 1) => { stats.draws.push({ pass, entry, count, instances }); },
          drawIndexed: (count, instances = 1, firstIndex = 0, baseVertex = 0, firstInstance = 0) => {
            stats.draws.push({ pass, entry, count, instances, firstIndex, firstInstance });
          },
        });
      },
    }),
    features: new Set(),
    limits: { maxTextureDimension2D: 8192 },
    lost: new Promise(() => {}),
    queue: stub({   // keep the last per-frame instance, Scene, Plate and Post uploads (the only writes of those sizes)
      writeBuffer: (buf, off, data, dOff = 0, size) => {
        if (data.length === MAX_INSTANCES * 28) stats.lastInstances = data.slice(dOff, dOff + size);
        if (data.length === SCENE_UBO_BYTES / 4) stats.lastScene = data.slice();
        if (data.length === PLATE_UBO_BYTES / 4) stats.lastPlate = data.slice();
        if (data.length === POST_UBO_BYTES / 4) stats.lastPost = data.slice();
      },
    }),
    createRenderPipelineAsync: async (desc) => { stats.pipelines.push(desc); return stub({ desc }); },
    createShaderModule: ({ code }) => { stats.shaders.push(code); return { getCompilationInfo: async () => ({ messages: [] }) }; },
    popErrorScope: async () => null,
    addEventListener: () => { stats.listeners++; },
    removeEventListener: () => { stats.listeners--; },
    destroy: () => { stats.deviceDestroyed++; },
  });
  const canvas = { width: 320, height: 180 };
  const context = stub({
    unconfigure: () => { stats.unconfigured++; },
    getCurrentTexture: () => {
      if (!(canvas.width >= 1 && canvas.height >= 1)) throw new Error(`swapchain texture of size ${canvas.width}x${canvas.height}`);
      return stub();
    },
  });
  canvas.getContext = () => context;
  const gpu = { requestAdapter: async () => ({ features: new Set(), requestDevice: async () => device }), getPreferredCanvasFormat: () => 'bgra8unorm' };
  return { gpu, canvas, stats };
}

// WebGPU enum globals the renderer reads (installed per fake-device section).
const GPU_FLAGS = {
  GPUBufferUsage: { VERTEX: 32, INDEX: 16, UNIFORM: 64, STORAGE: 128, COPY_DST: 8 },
  GPUTextureUsage: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 },
  GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
};

describe('5. createRenderer3D lifecycle on a fake WebGPU device (review regressions)', () => {
  const FLAGS = GPU_FLAGS;
  let fake;
  before(() => { for (const [k, v] of Object.entries(FLAGS)) globalThis[k] = v; });
  after(() => {
    for (const k of Object.keys(FLAGS)) delete globalThis[k];
    delete globalThis.navigator.gpu;
  });
  const boot = async () => {
    fake = makeFakeGPU();
    Object.defineProperty(globalThis.navigator, 'gpu', { value: fake.gpu, configurable: true });
    return createRenderer3D({ canvas: fake.canvas, priors: world });
  };
  const cameraState = () => createCameraRig({ priors: world }).getState();
  const pose = { x: 2, y: 0, z: 0, facing: 1, vx: 0, grounded: true, crouching: false, ledgeId: null, roomId: 'room_01_entry' };
  const mesh = { vb: {}, ib: {}, nIdx: 36 };
  const hskin = { vb: {}, ib: {}, nIdx: 36, nv: 24, nt: 12, nBones: 2 };

  test('boots, renders graybox + dummy, and reports stats', async () => {
    const r = await boot();
    r.render({ cameraState: cameraState(), playerPose: pose, simTime: 1 });
    const st = r.getStats();
    assert.equal(st.mode, 'graybox');
    assert.equal(st.msaa, 4);
    assert.ok(st.instanceCount > 37 && st.drawCalls > 0);
    r.destroy();
  });

  test('#1 resize restores a zeroed canvas backing size even when attachments are reused', async () => {
    const r = await boot();
    r.resize(1, 1);
    fake.canvas.width = 0;
    assert.doesNotThrow(() => r.render({ cameraState: cameraState(), playerPose: pose }));
    assert.equal(fake.canvas.width, 1);
    assert.equal(fake.canvas.height, 1);
    fake.canvas.height = 0;
    r.resize(1, 1);
    assert.equal(fake.canvas.height, 1);
    assert.doesNotThrow(() => r.render({ cameraState: cameraState() }));
    r.destroy();
  });

  test('#2 setRoomMeshes rejects mirroring model matrices (det < 0) and accepts proper transforms', async () => {
    const r = await boot();
    const mirrorX = [-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const rotZ90 = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1];
    const scaled = [2, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1];
    assert.throws(() => r.setRoomMeshes([{ mesh, modelMat: mirrorX }]), /must not mirror \(det < 0\)/);
    assert.throws(() => r.setRoomMeshes([{ mesh }, { mesh, modelMat: new Float32Array(16).fill(NaN) }]), /must not mirror/);
    assert.equal(r.getStats().mode, 'graybox', 'rejected entries must not be applied');
    r.setRoomMeshes([{ mesh }, { mesh, modelMat: rotZ90 }, { mesh, modelMat: scaled }]);
    r.render({ cameraState: cameraState() });
    assert.equal(r.getStats().mode, 'hmesh');
    r.destroy();
  });

  test('#2 mutating an accepted matrix and resubmitting it as a reflection keeps the last valid draw', async () => {
    const r = await boot();
    const m = new Float32Array([0.8, 0, 0, 0, 0, 0.8, 0, 0, 0, 0, 0.8, 0, 4.6, 0, 0.4, 1]);
    const drawnXScales = () => {   // column-0 x of every instance placed at the mesh's x = 4.6
      r.render({ cameraState: cameraState() });
      const inst = fake.stats.lastInstances, out = [];
      for (let o = 0; o < inst.length; o += 28) if (inst[o + 12] === Math.fround(4.6)) out.push(inst[o]);
      return out;
    };
    r.setRoomMeshes([{ mesh, modelMat: m }]);
    assert.deepEqual(drawnXScales(), [Math.fround(0.8)]);
    m[0] = -0.8;                                              // caller mutates its own matrix in place…
    assert.deepEqual(drawnXScales(), [Math.fround(0.8)], 'accepted entries are snapshotted');
    assert.throws(() => r.setRoomMeshes([{ mesh, modelMat: m }]), /must not mirror/);  // …and the resubmission is rejected
    assert.deepEqual(drawnXScales(), [Math.fround(0.8)], 'rejected update preserves the last valid draw');
    r.destroy();
  });

  test('#4 skinned character needs a supported bone count and a palette covering every bone', async () => {
    const r = await boot();
    assert.throws(() => r.setCharacterMesh({ ...hskin, nBones: 0 }), /unsupported bone count 0/);
    assert.throws(() => r.setCharacterMesh({ ...hskin, nBones: MAX_BONES + 1 }), /unsupported bone count 65/);
    r.setCharacterMesh(hskin);
    assert.throws(() => r.render({ cameraState: cameraState(), skinMatrices: new Float32Array(16) }), /holds 1 matrices; character needs 2/);
    assert.doesNotThrow(() => r.render({ cameraState: cameraState(), skinMatrices: new Float32Array(32) }));
    // Without a palette the articulated dummy is used, so no palette check applies.
    assert.doesNotThrow(() => r.render({ cameraState: cameraState(), playerPose: pose }));
    r.destroy();
  });

  test('#5 destroy() rejects a material load that is still waiting on its texture', { timeout: 2000 }, async (t) => {
    const r = await boot();
    t.mock.method(globalThis, 'fetch', () => new Promise(() => {}));  // transcode/download never completes
    const pending = r.loadPBRMaterial({ albedoUrl: 'scenes/04-pop-dungeon/tex/wall_albedo.png' });
    r.destroy();
    await assert.rejects(pending, /renderer_3d: destroyed/);
    await assert.rejects(r.loadPBRMaterial({}), /renderer_3d: destroyed/);
  });

  test('#6 destroy() releases the owned device exactly once and makes the renderer inert', async (t) => {
    const r = await boot();
    assert.equal(fake.stats.listeners, 1);
    r.destroy();
    assert.equal(fake.stats.deviceDestroyed, 1);
    assert.equal(fake.stats.unconfigured, 1);
    assert.equal(fake.stats.listeners, 0);
    r.destroy();
    assert.equal(fake.stats.deviceDestroyed, 1);
    assert.doesNotThrow(() => r.render({ cameraState: cameraState(), playerPose: pose }));
    t.mock.method(globalThis, 'fetch', async () => ({ ok: true, arrayBuffer: async () => makeHMesh(3, 1) }));
    await assert.rejects(r.loadHMesh('scenes/04-pop-dungeon/room.hmesh'), /renderer_3d: destroyed/);
  });
});

// ───────────────────────── 6. V2 plate math: projection, manifest, tone curves, bloom taps ─────────────────────────

const BACK_WALL_Y = 2.5;
const MANIFEST_URL = 'http://x.test/scenes/04-pop-dungeon/bundle/plates_manifest.json';
const PLATE_VP = Array.from({ length: 16 }, (_, i) => i + 0.5);
const MANIFEST = {
  schemaVersion: 1,
  rooms: {
    room_01_entry: {
      roomId: 'room_01_entry', width: 2048, height: 1152, torchGain: 1.4,
      base: 'plates/room_01_entry_base.jpg', torch: 'plates/room_01_entry_torch.jpg', nrm: 'plates/room_01_entry_nrm.png',
      camera2d: { eye: [6, -12.6, 2.5], target: [6, 0, 2.5], up: [0, 0, 1], fovDeg: 32, aspect: 16 / 9, near: 0.1, far: 120, viewProj: PLATE_VP },
    },
    room_02_gate: { width: 4096, height: 2304, base: 'plates/room_02_gate_base.jpg', torch: 'plates/room_02_gate_torch.jpg' },
    room_03_chasm: { roomId: 'room_03_chasm', base: 'plates/room_03_chasm_base.jpg', torchGain: -2, camera2d: { fovDeg: 30, viewProj: [1, 2, 3] } },
  },
};

describe('6. V2 plate math: projection, manifest, tone curves, bloom taps', () => {
  const ROOMS = [['room_01_entry', 2], ['room_02_gate', 14], ['room_03_chasm', 28]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const plateUV = (vp, p) => { const [x, y, , w] = xform(vp, ...p); return [(x / w) * 0.5 + 0.5, 0.5 - (y / w) * 0.5]; };

  test('V2 uniform blocks are 16-byte aligned (PlateUBO 192 B, VfxUBO 96 B, PostUBO 48 B)', () => {
    assert.equal(PLATE_UBO_BYTES, 192);
    assert.equal(VFX_UBO_BYTES, 96);
    assert.equal(POST_UBO_BYTES, 48);
    for (const b of [PLATE_UBO_BYTES, VFX_UBO_BYTES, POST_UBO_BYTES]) assert.equal(b % 16, 0);
  });

  test('packPlateUBO writes every field at its WGSL PlateUBO offset and rejects short buffers', () => {
    const out = new Float32Array(48).fill(-7);
    packPlateUBO(out, {
      viewProj: PLATE_VP, eye: [1, 2, 3], torchGain: 4, right: [5, 6, 7], enabled: 1, up: [8, 9, 10], dynShadow: 0.5,
      fwd: [11, 12, 13], microNormal: 0.25, roomMinX: -2, roomMaxX: 14, xFade: 0.5, featherTexels: 9, princePos: [2, 0, 1], contact: 0.6,
      contactRx: 0.3, contactRy: 0.2, contactMaxH: 1.5, depthB: 0.1, depthTol: 0.03, depthSlope: 0.002, depthValid: 1,
    });
    assert.deepEqual([...out.subarray(0, 16)], PLATE_VP);
    assert.deepEqual([...out.subarray(16, 32)], [1, 2, 3, 4, 5, 6, 7, 1, 8, 9, 10, 0.5, 11, 12, 13, 0.25]);
    assert.deepEqual([...out.subarray(32, 44)], [-2, 14, 0.5, 9, 2, 0, 1, Math.fround(0.6), Math.fround(0.3), Math.fround(0.2), 1.5, 0]);
    assert.deepEqual([...out.subarray(44, 48)], [Math.fround(0.1), Math.fround(0.03), Math.fround(0.002), 1]);
    assert.throws(() => packPlateUBO(new Float32Array(47), {}), /need 48 floats, got 47/);
    const off = packPlateUBO(new Float32Array(48), {});
    assert.equal(off[23], 0, 'defaults leave the plate disabled');
    assert.equal(off[35], 0, 'no feather unless asked');
    assert.equal(off[47], 0);
  });

  // Mirror of static_fs's x fade (smoothstep in from each end of the plateRoomSpan span).
  const smooth = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
  const xFadeAt = ([lo, hi], x, fade) => smooth(lo, lo + fade, x) * (1 - smooth(hi - fade, hi, x));

  test('the plate x-span ends exactly at doorways (shared room bounds); only outer end walls are padded', () => {
    const span = (id) => plateRoomSpan(world.getRoomById(id), world.rooms, 2);
    assert.deepEqual(span('room_01_entry'), [-2, 12]);
    assert.deepEqual(span('room_02_gate'), [12, 24]);
    assert.deepEqual(span('room_03_chasm'), [24, 38]);
    for (const room of world.rooms) {
      const s = span(room.id);
      for (const other of world.rooms.filter((o) => o !== room)) {   // the neighbour's geometry never gets this plate
        for (let x = other.bounds.min[0]; x <= other.bounds.max[0]; x += 0.05) {
          assert.equal(xFadeAt(s, x, 0.35), 0, `${room.id} plate at x=${x.toFixed(2)} (inside ${other.id})`);
        }
      }
      const [lo, hi] = [room.bounds.min[0], room.bounds.max[0]];
      for (let x = lo + 0.35; x <= hi - 0.35; x += 0.05) assert.equal(xFadeAt(s, x, 0.35), 1, `${room.id} interior x=${x}`);
    }
    assert.equal(xFadeAt(span('room_01_entry'), 0, 0.35), 1, 'end-wall faces on the outer boundary keep the plate');
    assert.equal(xFadeAt(span('room_03_chasm'), 36, 0.35), 1);
    assert.deepEqual(plateRoomSpan({ bounds: { min: [0, 0, 0], max: [5, 1, 1] } }, [], 1.5), [-1.5, 6.5], 'a lone room pads both ends');
  });

  test('feathered plate depth: occluded texels never show the plate, the visible side ramps over the radius', () => {
    assert.equal(PLATE_FEATHER_TAPS.length, 12);
    assert.deepEqual(PLATE_FEATHER_TAPS.map(([x, y]) => +Math.hypot(x, y).toFixed(9)).sort(), [...Array(6).fill(0.5), ...Array(6).fill(1)]);
    const R = 14;
    const edge = (x0) => (dx) => (x0 + dx >= 0 ? 1 : 0);   // depth step at x = 0: x < 0 shows an occluder in the plate
    const vis = (x0, f, test = edge(x0)) => plateFeatherVisibility((dx, dy) => test(dx, dy), R, f);
    for (const x0 of [-20, -3, -0.5, 0.5, 3, 20]) assert.equal(vis(x0, 0), x0 >= 0 ? 1 : 0, 'untilted: plain centre test (0° exact)');
    for (const f of [0.25, 1]) {
      for (const x0 of [-0.01, -1, -13, -40]) assert.equal(vis(x0, f), 0, `occluded centre x0=${x0} f=${f}`);
      assert.equal(vis(0.5, f, (dx) => (Math.abs(dx) < 0.5 ? 0 : 1)), 0, 'a thin occluder under the centre still blocks');
      assert.equal(vis(R, f), 1, 'a radius past the edge: full plate');
    }
    let prev = 0;
    for (let x0 = 0.01; x0 <= R; x0 += 0.25) {
      const v = vis(x0, 1);
      assert.ok(v >= prev - 1e-12, `monotonic ramp at x0=${x0}`);
      prev = v;
    }
    assert.ok(vis(0.01, 1) <= 0.25 && vis(1, 1) < 0.5, 'no hard 0 → 1 seam at the edge on the visible side');
    close(vis(1, 0.5), 1 + 0.5 * (vis(1, 1) - 1), 1e-12);
  });

  test('computePlateProjection matches camera_rig room_2d at 16:9 for every room', () => {
    const rig = createCameraRig({ priors: world, aspect: 16 / 9 });
    for (const [id, x] of ROOMS) {
      const s = rig.update(1 / 60, { x, y: 0, z: 0 });
      assert.equal(s.roomId, id);
      const p = computePlateProjection(world.getRoomById(id).camera2d);
      for (let i = 0; i < 16; i++) close(p.viewProj[i], s.viewProj[i], 1e-6);
      assert.deepEqual(p.eye, world.getRoomById(id).camera2d.pos);
    }
  });

  test('plate camera basis is orthonormal and right-handed; the back wall lands inside the plate', () => {
    for (const [id] of ROOMS) {
      const room = world.getRoomById(id), c = room.camera2d;
      const { right, up, fwd, viewProj } = computePlateProjection(c);
      close(dot(right, right), 1, 1e-6); close(dot(up, up), 1, 1e-6); close(dot(fwd, fwd), 1, 1e-6);
      close(dot(right, up), 0, 1e-6); close(dot(right, fwd), 0, 1e-6); close(dot(up, fwd), 0, 1e-6);
      const back = cross(right, up);   // OpenGL camera space: +X right, +Y up, +Z back
      for (let k = 0; k < 3; k++) close(back[k], -fwd[k], 1e-6);
      const d = Math.hypot(...c.target.map((v, k) => v - c.pos[k]));
      for (let k = 0; k < 3; k++) close(fwd[k], (c.target[k] - c.pos[k]) / d, 1e-6);
      const [u0, v0] = plateUV(viewProj, c.target);
      close(u0, 0.5, 1e-6); close(v0, 0.5, 1e-6);
      for (const x of [room.bounds.min[0], room.bounds.max[0]]) {
        for (const z of [0, 4.5]) {
          const [u, v] = plateUV(viewProj, [x, BACK_WALL_Y, z]);
          assert.ok(u > 0 && u < 1 && v > 0 && v < 1, `${id} back-wall corner (${x}, ${z}) → uv (${u}, ${v})`);
        }
      }
      const [, vTop] = plateUV(viewProj, [c.target[0], BACK_WALL_Y, 4.5]);
      assert.ok(vTop < 0.5, 'texture v grows downward (WebGPU NDC y up)');
    }
  });

  test('computeRoomFlicker averages the room\'s own torches (priors index order) and is 1 without torches', () => {
    const torches = raw.torches;
    for (const [id] of ROOMS) {
      const idx = torches.map((t, i) => (t.roomId === id ? i : -1)).filter((i) => i >= 0);
      assert.ok(idx.length > 0, `${id} has torches`);
      for (const t of [0, 0.37, 12.5]) {
        close(computeRoomFlicker(torches, id, t), idx.reduce((a, i) => a + torchFlicker(i, t), 0) / idx.length, 1e-12);
      }
    }
    assert.equal(computeRoomFlicker(torches, 'nowhere', 3), 1);
    assert.equal(computeRoomFlicker([], 'room_01_entry', 3), 1);
    let lo = Infinity, hi = -Infinity;
    for (let t = 0; t < 20; t += 0.01) { const f = torchFlicker(2, t); lo = Math.min(lo, f); hi = Math.max(hi, f); }
    assert.ok(lo >= 0.84 && hi <= 1.16 && hi - lo > 0.15, `flicker range [${lo}, ${hi}]`);
  });

  test('IEC sRGB round-trips every 8-bit code', () => {
    for (let c = 0; c < 256; c++) assert.equal(Math.round(linearToSrgb(srgbToLinear(c / 255)) * 255), c);
    assert.equal(linearToSrgb(-1), 0);
    close(linearToSrgb(2), 1, 1e-12);
  });

  test('invAcesFilm bridges plates exactly: aces(invAces(lin)) re-encodes every 8-bit code up to the knee', () => {
    for (let y = 0; y <= 0.94; y += 0.001) close(acesFilm(invAcesFilm(y)), y, 1e-6);
    let prev = -1;
    for (let c = 0; c < 256; c++) {
      const lin = srgbToLinear(c / 255), hdr = invAcesFilm(lin);
      assert.ok(hdr > prev, 'monotonic');
      prev = hdr;
      if (lin <= 0.94) assert.ok(Math.abs(linearToSrgb(acesFilm(hdr)) * 255 - c) < 0.5, `code ${c}`);
      else assert.ok(acesFilm(hdr) >= 0.94);
    }
    assert.ok(invAcesFilm(1.6) > invAcesFilm(1.0) + 5, 'torch highlights above the knee keep growing (bloom)');
  });

  test('computeBlurTaps folds a normalised Gaussian into bilinear pairs', () => {
    for (const [r, sigma] of [[6, 3], [5, 2], [1, 1]]) {
      const { offsets, weights } = computeBlurTaps(r, sigma);
      assert.equal(offsets.length, 1 + Math.ceil(r / 2));
      assert.equal(offsets[0], 0);
      close(weights[0] + 2 * weights.slice(1).reduce((a, b) => a + b, 0), 1, 1e-12);
      for (let i = 1; i < offsets.length; i++) {
        assert.ok(offsets[i] >= 2 * i - 1 && offsets[i] <= 2 * i, `offset ${offsets[i]} between texels ${2 * i - 1} and ${2 * i}`);
        assert.ok(weights[i] > 0);
      }
    }
  });

  test('platesFromManifest resolves V1\'s roomId-keyed manifest 1:1 with priors fallbacks', () => {
    const { plates, skipped } = platesFromManifest(MANIFEST, MANIFEST_URL, world);
    assert.deepEqual(skipped, []);
    assert.deepEqual(plates.map((p) => p.roomId), ['room_01_entry', 'room_02_gate', 'room_03_chasm']);
    const [a, b, c] = plates;
    assert.equal(a.baseUrl, 'http://x.test/scenes/04-pop-dungeon/bundle/plates/room_01_entry_base.jpg');
    assert.equal(a.torchUrl, 'http://x.test/scenes/04-pop-dungeon/bundle/plates/room_01_entry_torch.jpg');
    assert.equal(a.normalUrl, 'http://x.test/scenes/04-pop-dungeon/bundle/plates/room_01_entry_nrm.png');
    assert.equal(a.torchGain, 1.4);
    assert.ok(a.viewProj instanceof Float32Array);
    assert.deepEqual([...a.viewProj], PLATE_VP, 'calibrated viewProj is used verbatim');
    assert.deepEqual(a.eye, [6, -12.6, 2.5]);
    close(a.aspect, 16 / 9, 1e-12);
    const cam2 = world.getRoomById('room_02_gate').camera2d;
    assert.deepEqual([b.eye, b.target, b.fovDeg, b.normalUrl, b.viewProj, b.torchGain], [cam2.pos, cam2.target, cam2.fovDeg, null, null, 1]);
    close(b.aspect, 4096 / 2304, 1e-12);
    assert.deepEqual([c.torchUrl, c.torchGain, c.fovDeg, c.viewProj, c.near, c.far], [null, 1, 30, null, 0.1, 120]);
  });

  test('platesFromManifest accepts a rooms array, skips unknown / base-less rooms, and rejects malformed input', () => {
    const { plates, skipped } = platesFromManifest({
      rooms: [MANIFEST.rooms.room_01_entry, { roomId: 'room_99', base: 'x.jpg' }, { roomId: 'room_02_gate' }, null],
    }, MANIFEST_URL, world);
    assert.deepEqual(plates.map((p) => p.roomId), ['room_01_entry']);
    assert.deepEqual(skipped, [
      { roomId: 'room_99', reason: 'unknown room' },
      { roomId: 'room_02_gate', reason: 'missing base plate' },
      { roomId: null, reason: 'unknown room' },
    ]);
    assert.throws(() => platesFromManifest(null, MANIFEST_URL, world), /expected a JSON object/);
    assert.throws(() => platesFromManifest({ rooms: 5 }, MANIFEST_URL, world), /missing rooms/);
    assert.throws(() => platesFromManifest({ schemaVersion: 2, rooms: {} }, MANIFEST_URL, world), /unsupported schemaVersion 2/);
  });

  test('packInstance carries plateMix in emissive.w (default 0)', () => {
    const out = new Float32Array(56).fill(9);
    packInstance(out, 0, { modelMat: new Float32Array(16), baseColor: [1, 1, 1] });
    packInstance(out, 1, { modelMat: new Float32Array(16), baseColor: [1, 1, 1], plateMix: 1 });
    assert.equal(out[27], 0);
    assert.equal(out[28 + 27], 1);
  });
});

// ───────────────────────── 7. V2 frame graph on the fake WebGPU device ─────────────────────────

describe('7. V2 frame graph on a fake WebGPU device (plates, VFX, bloom, zero allocation)', () => {
  const FLAGS = GPU_FLAGS;
  let fake;
  before(() => { for (const [k, v] of Object.entries(FLAGS)) globalThis[k] = v; });
  after(() => {
    for (const k of Object.keys(FLAGS)) delete globalThis[k];
    delete globalThis.navigator.gpu;
    delete globalThis.createImageBitmap;
  });
  const boot = async () => {
    fake = makeFakeGPU();
    Object.defineProperty(globalThis.navigator, 'gpu', { value: fake.gpu, configurable: true });
    return createRenderer3D({ canvas: fake.canvas, priors: world });
  };
  // Plate I/O: fetch → blob → createImageBitmap (64×36). `fail(url)` → HTTP 404; `hang` never resolves;
  // `gate` (an array) holds each decode until the test calls the release function pushed onto it.
  const mockPlateIO = (t, { fail = () => false, hang = false, gate = null } = {}) => {
    t.mock.method(globalThis, 'fetch', (url) => (hang ? new Promise(() => {})
      : Promise.resolve(fail(String(url)) ? { ok: false, status: 404 } : { ok: true, status: 200, blob: async () => ({}) })));
    globalThis.createImageBitmap = (blob, opts) => {
      fake.stats.bitmapOpts = opts;
      const bmp = { width: 64, height: 36, close: () => { fake.stats.bitmapsClosed++; } };
      return gate ? new Promise((resolve) => gate.push(() => resolve(bmp))) : Promise.resolve(bmp);
    };
  };
  const flushIO = () => new Promise((resolve) => setImmediate(resolve));
  const plates = () => platesFromManifest(MANIFEST, MANIFEST_URL, world).plates;
  const mesh = { vb: {}, ib: {}, nIdx: 36 };
  const at = (x) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];
  const pose = { x: 2, y: 0, z: 0, facing: 1, vx: 0, grounded: true, crouching: false, ledgeId: null, roomId: 'room_01_entry' };

  test('only static room meshes receive the plate (plateMix 1); cutaway, dynamic, solid-riding and graybox do not', async () => {
    const r = await boot();
    const cs = { ...createCameraRig({ priors: world }).getState(), cutawayFrontWall: false };
    r.render({ cameraState: cs, playerPose: pose });
    const gray = fake.stats.lastInstances;
    for (let o = 0; o < gray.length; o += 28) assert.equal(gray[o + 27], 0, 'graybox / dummy / sconces');
    r.setRoomMeshes([
      { mesh, modelMat: at(100) }, { mesh, modelMat: at(101), cutaway: true },
      { mesh, modelMat: at(102), dynamic: true }, { mesh, modelMat: at(103), solidId: 'gate_01' },
    ]);
    r.setGrayboxVisible(false);
    r.render({ cameraState: cs, playerPose: pose });
    const inst = fake.stats.lastInstances, mix = {};
    for (let o = 0; o < inst.length; o += 28) mix[inst[o + 12]] = inst[o + 27];
    assert.deepEqual([mix[100], mix[101], mix[102], mix[103]], [1, 0, 0, 0]);
    r.destroy();
  });

  test('V2A lookdev: hero light only on the Prince, premultiplied flames, contact shadow wider than the boots', async () => {
    const r = await boot();
    r.setRoomMeshes([{ mesh }, { mesh, dynamic: true }]);
    r.setGrayboxVisible(false);
    r.setCharacterMesh({ vb: {}, ib: {}, nIdx: 36, nv: 24, nt: 12, nBones: 2 });
    const cs = createCameraRig({ priors: world }).getState();
    r.render({ cameraState: cs, playerPose: pose, skinMatrices: new Float32Array(32) });
    const inst = fake.stats.lastInstances, styles = [];
    for (let o = 0; o < inst.length; o += 28) styles.push(inst[o + 23]);
    assert.deepEqual(styles.map((s) => s === 9), [false, false, true], 'only the character instance carries HERO_STYLE');
    const skinWGSL = fake.stats.shaders.find((c) => c.includes('fn skin_fs'));
    assert.match(skinWGSL, /if \(u32\(I\.pbrParam\.w \+ 0\.5\) == 9u\)/, 'hero light gated per draw by styleId');
    const fire = fake.stats.pipelines.find((d) => d.fragment?.entryPoint === 'fire_fs');
    assert.deepEqual([fire.fragment.targets[0].blend.color.srcFactor, fire.fragment.targets[0].blend.color.dstFactor],
      ['one', 'one-minus-src-alpha'], 'flames blend premultiplied-over (embers keep alpha 0 → additive)');
    const plate = fake.stats.lastPlate;
    assert.ok(plate[39] > 0.7 && plate[40] >= 0.4 && plate[41] >= 0.28, `contact ${plate[39]}, rx ${plate[40]}, ry ${plate[41]}`);
    r.destroy();
  });

  test('zero GPU object creation per frame after warm-up across rooms, tilt, plates, VFX and bloom', async (t) => {
    const r = await boot();
    mockPlateIO(t);
    r.setRoomMeshes([{ mesh }, { mesh, dynamic: true }]);
    r.setGrayboxVisible(false);
    assert.equal(await r.setRoomPlates(plates()), 3);
    r.setCharacterMesh({ vb: {}, ib: {}, nIdx: 36, nv: 24, nt: 12, nBones: 2 });
    const rig = createCameraRig({ priors: world, initialMode: 'tilt_3d' });
    const skin = new Float32Array(32);
    const frame = (i) => {
      const x = [2, 14, 28][i % 3];
      rig.update(1 / 60, { x, z: 0 });
      rig.setTilt(0.4 * Math.sin(i), 0.2 * Math.cos(i));
      r.render({ cameraState: rig.getState(), playerPose: { ...pose, x }, skinMatrices: skin, simTime: i / 60 });
    };
    for (let i = 0; i < 3; i++) frame(i);   // warm-up: every room once (plate depth per room)
    const before = { ...fake.stats.creates };
    for (let i = 3; i < 18; i++) frame(i);
    r.resize(fake.canvas.width, fake.canvas.height);   // same size: reuses every target
    const delta = Object.fromEntries(Object.entries(fake.stats.creates)
      .map(([k, n]) => [k, n - (before[k] ?? 0)]).filter(([, n]) => n > 0));
    assert.deepEqual(delta, { createCommandEncoder: 15 }, 'only the per-frame command encoder (WebGPU requires a fresh one)');
    assert.equal(r.getStats().plateActive, true);
    r.destroy();
  });

  test('setRoomPlates uploads sRGB base/torch, linear normals, undecoded bitmaps; null destroys them', async (t) => {
    const r = await boot();
    mockPlateIO(t);
    const tex0 = fake.stats.textures.length;
    assert.equal(await r.setRoomPlates(plates()), 3);
    const made = fake.stats.textures.slice(tex0);
    assert.equal(made.filter((d) => d.format === 'rgba8unorm-srgb').length, 5, '3 base + 2 torch layers');
    assert.equal(made.filter((d) => d.format === 'rgba8unorm').length, 1, '1 normal layer');
    assert.deepEqual(made.filter((d) => d.format === 'depth32float').map((d) => d.size), [[64, 36]], 'one shared plate-depth target');
    assert.deepEqual(fake.stats.bitmapOpts, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    assert.equal(fake.stats.bitmapsClosed, 6);
    assert.deepEqual([r.getStats().platesLoaded], [3]);
    const destroyed0 = fake.stats.texDestroyed;
    assert.equal(await r.setRoomPlates(null), 0);
    assert.equal(fake.stats.texDestroyed - destroyed0, 7);
    assert.equal(r.getStats().platesLoaded, 0);
    r.destroy();
  });

  test('a missing base layer skips that room; missing torch / normal layers fall back; bad input rejects', async (t) => {
    const r = await boot();
    t.mock.method(console, 'warn', () => {});
    mockPlateIO(t, { fail: (u) => u.includes('room_02_gate_base') || u.includes('room_01_entry_nrm') });
    assert.equal(await r.setRoomPlates(plates()), 2);
    const cs = createCameraRig({ priors: world }).getState();
    r.render({ cameraState: { ...cs, roomId: 'room_02_gate' } });
    assert.equal(r.getStats().plateActive, false);
    r.render({ cameraState: { ...cs, roomId: 'room_01_entry' } });
    assert.equal(r.getStats().plateActive, true);
    await assert.rejects(r.setRoomPlates([{ roomId: 'room_99', baseUrl: 'x.jpg' }]), /unknown room 'room_99'/);
    await assert.rejects(r.setRoomPlates([{ roomId: 'room_01_entry' }]), /needs baseUrl/);
    assert.equal(r.getStats().platesLoaded, 2, 'rejected calls keep the current plates');
    r.destroy();
  });

  test('a superseded setRoomPlates resolves 0 and closes its bitmaps', async (t) => {
    const r = await boot();
    mockPlateIO(t);
    const [first, second] = await Promise.all([r.setRoomPlates(plates()), r.setRoomPlates(plates())]);
    assert.deepEqual([first, second], [0, 3]);
    assert.equal(fake.stats.bitmapsClosed, 12, 'both decodes released every bitmap');
    r.destroy();
  });

  test('destroy() rejects a setRoomPlates still decoding', { timeout: 2000 }, async (t) => {
    const r = await boot();
    mockPlateIO(t, { hang: true });
    const pending = r.setRoomPlates(plates());
    r.destroy();
    await assert.rejects(pending, /renderer_3d: destroyed/);
    await assert.rejects(r.setRoomPlates(plates()), /renderer_3d: destroyed/);
  });

  test('bitmaps that finish decoding after destroy() are closed by the decode, never uploaded', { timeout: 2000 }, async (t) => {
    const r = await boot();
    const gate = [];
    mockPlateIO(t, { gate });
    const pending = r.setRoomPlates(plates());
    for (let i = 0; i < 50 && gate.length < 6; i++) await flushIO();
    assert.equal(gate.length, 6, '3 base + 2 torch + 1 normal decodes in flight');
    for (const release of gate.splice(0, 2)) release();   // two decodes land before teardown
    await flushIO();
    const tex0 = fake.stats.textures.length;
    r.destroy();
    await assert.rejects(pending, /renderer_3d: destroyed/);
    assert.equal(fake.stats.bitmapsClosed, 0, 'teardown won the race with 4 decodes still running');
    for (const release of gate.splice(0)) release();      // the rest finish after destroy()
    await flushIO();
    assert.equal(fake.stats.bitmapsClosed, 6, 'every late bitmap was closed');
    assert.equal(fake.stats.textures.length, tex0, 'nothing was uploaded after destroy()');
  });

  test('the plate UBO carries the doorway-exact span and feather radius of the active room', async (t) => {
    const r = await boot();
    mockPlateIO(t);
    r.setRoomMeshes([{ mesh }]);
    r.setGrayboxVisible(false);
    await r.setRoomPlates(plates());
    const cs = createCameraRig({ priors: world }).getState();
    const spans = {};
    for (const roomId of ['room_01_entry', 'room_02_gate', 'room_03_chasm']) {
      r.render({ cameraState: { ...cs, roomId }, playerPose: pose });
      spans[roomId] = [...fake.stats.lastPlate.subarray(32, 36)].map((v) => +v.toFixed(4));
    }
    assert.deepEqual(spans, {
      room_01_entry: [-2, 12, 0.35, 14], room_02_gate: [12, 24, 0.35, 14], room_03_chasm: [24, 38, 0.35, 14],
    });
    r.destroy();
  });

  test('plate ↔ PBR gain calibration renders only on room / asset change, before the main pass', async (t) => {
    const r = await boot();
    mockPlateIO(t);
    const hdrTargets = () => fake.stats.textures
      .filter((d) => d.format === 'rgba16float' && (d.usage & GPUTextureUsage.RENDER_ATTACHMENT)).map((d) => d.size.join('x'));
    const targets0 = hdrTargets();
    r.setRoomMeshes([{ mesh }, { mesh, dynamic: true }]);
    r.setGrayboxVisible(false);
    await r.setRoomPlates(plates());
    const cs = createCameraRig({ priors: world }).getState();
    const frame = (roomId) => {
      fake.stats.passes.length = 0;
      r.render({ cameraState: { ...cs, roomId }, playerPose: pose });
      const passes = fake.stats.passes, i = passes.findIndex((p) => p.colors.length === 2);
      return { passes, i, main: passes.findIndex((p) => p.depth && p.colors.length === 1) };
    };
    const first = frame('room_01_entry');
    assert.ok(first.i >= 0, 'calibrates on the first frame in a plated room');
    const [calib, reduce, global] = first.passes.slice(first.i, first.i + 3);
    const [W, H] = calib.colors[0].size, [gw, gh] = reduce.colors[0].size;
    assert.equal(calib.depth, true, 'calibration is depth-tested (nearest plate receiver wins)');
    assert.deepEqual(calib.colors, [{ format: 'rgba16float', size: [W, H] }, { format: 'rgba16float', size: [W, H] }]);
    assert.ok(W / gw === H / gh && Number.isInteger(W / gw) && W / gw > 1, `block reduce ${W}x${H} → ${gw}x${gh}`);
    assert.deepEqual(reduce, { colors: [{ format: 'rgba16float', size: [gw, gh] }, { format: 'rgba16float', size: [gw, gh] }], depth: false });
    assert.deepEqual(global, { colors: [{ format: 'rgba16float', size: [1, 1] }, { format: 'rgba16float', size: [1, 1] }], depth: false });
    assert.ok(first.main > first.i + 2, 'gains are ready before the main pass samples them');

    const calibrations = (roomId) => frame(roomId).passes.filter((p) => p.colors.length === 2).length;
    assert.equal(calibrations('room_01_entry'), 0, 'static geometry: no recalibration per frame');
    assert.equal(calibrations('room_02_gate'), 3, 'room change');
    assert.equal(calibrations('room_02_gate'), 0);
    r.setRoomMeshes([{ mesh }]);
    assert.equal(calibrations('room_02_gate'), 3, 'mesh change');
    await r.setRoomPlates(plates());
    assert.equal(calibrations('room_02_gate'), 3, 'plate change');
    assert.equal(calibrations('room_02_gate'), 0);
    assert.deepEqual(hdrTargets(), targets0, 'calibration targets are allocated once, at init');
    assert.deepEqual(targets0.filter((s) => [`${W}x${H}`, `${gw}x${gh}`, '1x1'].includes(s)).sort(),
      [`${W}x${H}`, `${W}x${H}`, `${gw}x${gh}`, `${gw}x${gh}`, '1x1', '1x1'].sort());
    r.destroy();
  });

  test('plate shader: CPU feather taps; matched fallback gated by the room fade and feathered like the plate', async () => {
    const r = await boot();
    const plateWGSL = fake.stats.shaders.find((c) => c.includes('fn plateDepthVis'));
    assert.ok(plateWGSL, 'plate shader compiled');
    for (const [x, y] of PLATE_FEATHER_TAPS) assert.ok(plateWGSL.includes(`vec2<f32>(${x.toFixed(8)}, ${y.toFixed(8)})`), `tap ${x},${y}`);
    const body = plateWGSL.slice(plateWGSL.indexOf('fn static_fs'), plateWGSL.indexOf('fn calib_vs'));
    const visLine = body.match(/let (\w+) = mix\(1\.0, plateDepthVis\(pp, fPlate, (\w+)\), P\.depth\.w\);/);
    assert.ok(visLine, 'one feathered plate-depth visibility');
    const [, vis, strength] = visLine;
    assert.match(body, new RegExp(`let ${strength} = select\\(0\\.0, [^;]+, xFade > 0\\.0\\);`),
      'feathered wherever plate-derived light lands (inside the room), not only where the plate shows');
    assert.match(body, new RegExp(`w \\*= ${vis};`), 'direct plate: same visibility, centre-gated (occluded texels stay out)');
    const match = body.match(/col = mix\(col, plateMatch\(col, pp\.uv, ([^)]+)\), (\w+)\);/);
    assert.ok(match, 'fallback match is blended in by a weight');
    assert.equal(match[2], 'xFade', 'no plate-derived gain past a doorway (xFade == 0)');
    assert.equal(match[1].replace(/\s/g, ''), `1.0-${vis}`, 'local → room-wide gain follows the feathered visibility, not the bare centre test');
    assert.ok(body.indexOf(match[0]) < body.indexOf('mix(col, plate, w)'), 'matched before the plate is blended over it');
    r.destroy();
  });

  test('resize keeps half-res bloom targets ≥ 1×1 and sizes HDR targets to the canvas', async () => {
    const r = await boot();
    const sizesSince = (n) => fake.stats.textures.slice(n).filter((d) => d.format === 'rgba16float').map((d) => d.size.join('x'));
    let n = fake.stats.textures.length;
    r.resize(1, 1);
    assert.deepEqual(sizesSince(n).sort(), ['1x1', '1x1', '1x1', '1x1'], 'MSAA + resolve + 2 bloom');
    assert.doesNotThrow(() => r.render({ cameraState: createCameraRig({ priors: world }).getState(), playerPose: pose }));
    n = fake.stats.textures.length;
    r.resize(1001, 601);
    assert.deepEqual(sizesSince(n).sort(), ['1001x601', '1001x601', '500x300', '500x300']);
    r.destroy();
  });
});

describe('8. P3_2 cinema FX: tilt framing, moonlight shafts, film finish, hero cohesion', () => {
  const SLAB_VERTS = 24, SLAB_INDICES = 36, ROOM_INDICES = FG_SLABS_PER_ROOM * SLAB_INDICES;
  const fg = buildForegroundFrameMesh(world);
  const slabPts = (r, s) => Array.from({ length: SLAB_VERTS }, (_, k) => vtx(fg.vertices, (r * FG_SLABS_PER_ROOM + s) * SLAB_VERTS + k));
  // Inner (aperture) edge of each slab of room r in NDC: left side max x, right side min x, top lintel
  // min y, bottom sill max y. Every frame vertex must sit in front of the camera.
  const innerEdges = (r, vp) => [0, 1, 2, 3].map((s) => {
    const p = slabPts(r, s).map(([x, y, z]) => {
      const c = xform(vp, x, y, z);
      assert.ok(c[3] > 0, 'frame vertex behind the camera');
      return [c[0] / c[3], c[1] / c[3]];
    });
    const axis = p.map((q) => q[s >> 1]);
    return s === 0 || s === 3 ? Math.max(...axis) : Math.min(...axis);
  });
  // CPU ray casting against what tilt_3d draws: the active room's frame triangles and the non-cutaway boxes.
  const frameTris = (r) => {
    const { firstIndex, indexCount } = fg.rooms[r], tris = [];
    for (let t = firstIndex; t < firstIndex + indexCount; t += 3) tris.push([0, 1, 2].map((k) => vtx(fg.vertices, fg.indices[t + k])));
    return tris;
  };
  const rayTri = (o, d, [a, b, c]) => {   // Möller–Trumbore: ray parameter of the hit, or Infinity
    const e1 = sub(b, a), e2 = sub(c, a), p = cross(d, e2), det = dot(e1, p);
    if (Math.abs(det) < 1e-12) return Infinity;
    const s = sub(o, a), q = cross(s, e1), u = dot(s, p) / det, v = dot(d, q) / det, t = dot(e2, q) / det;
    return u >= 0 && v >= 0 && u + v <= 1 && t > 1e-6 ? t : Infinity;
  };
  const rayBox = (o, d, { min, max }) => {
    let t0 = 1e-6, t1 = Infinity;
    for (let a = 0; a < 3; a++) {
      if (d[a] === 0) { if (o[a] < min[a] || o[a] > max[a]) return Infinity; continue; }
      const ta = (min[a] - o[a]) / d[a], tb = (max[a] - o[a]) / d[a];
      t0 = Math.max(t0, Math.min(ta, tb)); t1 = Math.min(t1, Math.max(ta, tb));
    }
    return t0 <= t1 ? t0 : Infinity;
  };
  const firstHit = (o, d, prims, hit) => prims.reduce((t, p) => Math.min(t, hit(o, d, p)), Infinity);
  const sceneBoxes = world.solids.filter((s) => !s.cutaway);
  // World-space ray direction through NDC (nx, ny) of a perspective camera state (view rows: side, up, −forward).
  const viewRay = ({ view, proj }, nx, ny) => [0, 1, 2].map((a) => view[a * 4] * nx / proj[0] + view[a * 4 + 1] * ny / proj[5] - view[a * 4 + 2]);
  // Floor top under the Prince at x (y = 0): the highest walkable collidable top at most 2 m up.
  const floorAt = (x) => Math.max(...world.solids.filter((s) => s.collidable && s.min[0] <= x && x <= s.max[0]
    && s.min[1] <= 0 && s.max[1] >= 0 && s.max[2] <= 2.01).map((s) => s.max[2]));
  const TILTS = [-1, -0.5, 0, 0.5, 1].flatMap((y) => [-1, 0, 1].map((p) => [y, p]));
  const SIDES = { room_01_entry: ['pier', 'skirt'], room_02_gate: ['skirt', 'skirt'], room_03_chasm: ['skirt', 'pier'] };

  test('buildForegroundFrameMesh: 4 closed, planar, outward slabs per room; outer piers, doorway skirts under the neighbour floor', () => {
    const { vertices, indices, rooms } = fg;
    const nSlabs = world.rooms.length * FG_SLABS_PER_ROOM;
    assert.equal(FG_SLABS_PER_ROOM, 4);
    assert.equal(vertices.length, nSlabs * SLAB_VERTS * FLOATS);
    assert.equal(indices.length, nSlabs * SLAB_INDICES);
    assert.deepEqual(rooms, world.rooms.map((r, i) => ({ roomId: r.id, firstIndex: i * ROOM_INDICES, indexCount: ROOM_INDICES, sides: SIDES[r.id] })));
    assert.ok(vertices.every(Number.isFinite));
    for (let s = 0; s < nSlabs; s++) {
      const v0 = s * SLAB_VERTS, pts = slabPts(s >> 2, s & 3), room = world.rooms[s >> 2], { min, max } = room.bounds;
      const kind = (s & 3) < 2 ? rooms[s >> 2].sides[s & 3] : 'band', ys = pts.map((p) => p[1]), zs = pts.map((p) => p[2]);
      const centre = [0, 1, 2].map((a) => pts.reduce((acc, p) => acc + p[a], 0) / SLAB_VERTS);
      close(Math.min(...ys), min[1] - 0.65, 1e-5);   // every slab starts on the near band in front of the cut
      if (kind === 'skirt') {
        // Under the doorway neighbour's floor and running past the back wall (closes the void beneath it).
        const nb = world.rooms.find((o) => o !== room && o.bounds.min[0] <= ((s & 1) ? max[0] : min[0]) && ((s & 1) ? max[0] : min[0]) <= o.bounds.max[0]);
        assert.ok(Math.max(...zs) <= nb.bounds.min[2] + 1e-5, `slab ${s}: skirt top ${Math.max(...zs)} above ${nb.id}'s floor bottom`);
        assert.ok(Math.max(...ys) > max[1] + 5, `slab ${s}: skirt stops short of the back wall`);
      } else if ((s & 3) === 3) {   // the sill tucks 0.1 m behind the cut plane, never above the floor bottom
        close(Math.max(...ys), min[1] + 0.1, 1e-5);
        assert.ok(Math.max(...zs) <= min[2] + 1e-5, `slab ${s}: sill rises above the room's floor bottom`);
      } else {
        assert.ok(Math.max(...ys) <= min[1] + 1e-5, `slab ${s}: y ${Math.max(...ys)} behind the cutaway plane`);
      }
      for (let k = 0; k < SLAB_VERTS; k++) for (let e = 8; e < 12; e++) assert.equal(vertices[(v0 + k) * FLOATS + e], 1);
      for (let f = 0; f < 6; f++) {   // one flat quad per face: unit normal, all four corners on its plane
        const q = v0 + f * 4, n = nrm(vertices, q);
        close(Math.hypot(...n), 1);
        for (let k = 1; k < 4; k++) {
          assert.deepEqual(nrm(vertices, q + k), n);
          close(dot(n, sub(vtx(vertices, q + k), vtx(vertices, q))), 0, 1e-4);
        }
      }
      for (let t = s * SLAB_INDICES; t < (s + 1) * SLAB_INDICES; t += 3) {
        const [i0, i1, i2] = [indices[t], indices[t + 1], indices[t + 2]];
        for (const i of [i0, i1, i2]) assert.ok(i >= v0 && i < v0 + SLAB_VERTS, `slab ${s} index ${i} leaves its slab`);
        const p0 = vtx(vertices, i0), p1 = vtx(vertices, i1), p2 = vtx(vertices, i2), n = nrm(vertices, i0);
        assert.ok(dot(cross(sub(p1, p0), sub(p2, p0)), n) > 1e-6, `slab ${s} tri ${t}: CW or degenerate`);
        const mid = [0, 1, 2].map((a) => (p0[a] + p1[a] + p2[a]) / 3);
        assert.ok(dot(n, sub(mid, centre)) > 0, `slab ${s} tri ${t}: normal points inward`);
      }
    }
  });

  test('frame: aperture outside the 0° view; at ±25° yaw only outer piers slide on screen, at +15° pitch the lintel', () => {
    const rig = createCameraRig({ priors: world, aspect: 16 / 9, initialMode: 'tilt_3d' });
    const fmt = (e) => e.map((v) => v.toFixed(3)).join(', ');
    world.rooms.forEach((room, r) => {
      rig.resetToRoom(room.id, 'tilt_3d');
      const [l, rt, t, b] = innerEdges(r, rig.getState().viewProj);
      assert.ok(l <= -1 && rt >= 1 && t >= 1 && b <= -1, `${room.id} 0°: aperture [${fmt([l, rt, t, b])}] cuts into the view`);
      fg.rooms[r].sides.forEach((kind, k) => {   // yaw toward side k swings the eye out over that side
        rig.setTilt((k ? 1 : -1) * TILT_LIMITS.maxYaw, 0);
        const edge = innerEdges(r, rig.getState().viewProj)[k];
        if (kind === 'pier') assert.ok(Math.abs(edge) > 0.5 && Math.abs(edge) < 0.9, `${room.id} outer pier edge ${edge.toFixed(3)}`);
      });
      rig.setTilt(0, TILT_LIMITS.maxPitch);
      const top = innerEdges(r, rig.getState().viewProj)[2];
      assert.ok(top > 0.6 && top < 0.9, `${room.id} pitch +15°: lintel edge ${top.toFixed(3)}`);
      rig.setTilt(0, -TILT_LIMITS.maxPitch);
      const sill = innerEdges(r, rig.getState().viewProj)[3];
      assert.ok(sill <= -0.8, `${room.id} pitch −15°: sill edge ${sill.toFixed(3)} rises into the playfield`);
    });
  });

  test('frame: covers 0 px at 0° and leaves no void past the room under tilt (P3_2R chasm +25° strip closed)', () => {
    const W = 96, H = 54, rig = createCameraRig({ priors: world, aspect: W / H, initialMode: 'tilt_3d' });
    world.rooms.forEach((room, r) => {
      const tris = frameTris(r), voids = new Map();
      rig.resetToRoom(room.id, 'tilt_3d');
      for (const [yaw, pitch] of TILTS) {
        rig.setTilt(yaw * TILT_LIMITS.maxYaw, pitch * TILT_LIMITS.maxPitch);
        const cs = rig.getState();
        let framePx = 0, voidPx = 0;
        for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
          const d = viewRay(cs, ((i + 0.5) / W) * 2 - 1, 1 - ((j + 0.5) / H) * 2);
          const tf = firstHit(cs.eye, d, tris, rayTri), ts = firstHit(cs.eye, d, sceneBoxes, rayBox);
          if (tf < ts) framePx++;
          else if (ts === Infinity) voidPx++;
        }
        if (yaw === 0 && pitch === 0) assert.equal(framePx, 0, `${room.id} 0°: the frame covers ${framePx} px`);
        voids.set(`${yaw},${pitch}`, voidPx);
      }
      const at0 = voids.get('0,0'), list = [...voids].map(([k, v]) => `${k}:${v}`).join(' ');
      if (room.id === 'room_03_chasm') {
        // The only void left is the in-frustum gap under room 2's floor beside the chasm, already visible at
        // 0° (a priors gap the frame cannot fill without covering 0° pixels): tilt never widens it, and
        // yawing toward the outer wall (the P3_2R 24-px strip past the cut floor face) shows none.
        assert.ok(at0 > 0, 'priors gap fixed? tighten this test');
        for (const [k, v] of voids) assert.ok(v <= at0 && (+k.split(',')[0] <= 0 || v === 0), `${room.id} void px ${list}`);
      } else {
        for (const v of voids.values()) assert.equal(v, 0, `${room.id} void px ${list}`);
      }
    });
  });

  test('frame: never hides the Prince near a doorway under tilt (P3_2R: gate x 12.8 at −25°, entry x 11.15 at +25°)', () => {
    const rig = createCameraRig({ priors: world, aspect: 16 / 9, initialMode: 'tilt_3d' });
    const hidden = (r, x, yaw, pitch) => {
      rig.setTilt(yaw * TILT_LIMITS.maxYaw, pitch * TILT_LIMITS.maxPitch);
      const { eye } = rig.getState(), tris = frameTris(r), fz = floorAt(x);
      let n = 0;
      for (const dx of [-0.22, 0, 0.22]) for (const dz of [0.05, 0.9, 1.7]) {   // feet, chest, head; body width
        if (firstHit(eye, sub([x + dx, 0, fz + dz], eye), tris, rayTri) < 1) n++;
      }
      return n;
    };
    const r0 = world.rooms.findIndex((r) => r.id === 'room_01_entry'), r1 = world.rooms.findIndex((r) => r.id === 'room_02_gate');
    for (const [r, x, yaw] of [[r1, 12.8, -1], [r0, 11.15, 1]]) {
      rig.resetToRoom(world.rooms[r].id, 'tilt_3d');
      for (const pitch of [-1, 0, 1]) assert.equal(hidden(r, x, yaw, pitch), 0, `${world.rooms[r].id} x ${x} yaw ${yaw * 25}° pitch ${pitch * 15}°`);
    }
    world.rooms.forEach((room, r) => {   // sweep 0.3–1.5 m inside every doorway, every tilt
      rig.resetToRoom(room.id, 'tilt_3d');
      fg.rooms[r].sides.forEach((kind, k) => {
        if (kind !== 'skirt') return;
        for (let m = 0.3; m <= 1.5 + 1e-9; m += 0.1) {
          const x = k ? room.bounds.max[0] - m : room.bounds.min[0] + m;
          for (const [yaw, pitch] of TILTS) assert.equal(hidden(r, x, yaw, pitch), 0, `${room.id} x ${x.toFixed(2)} yaw ${yaw * 25}° pitch ${pitch * 15}°`);
        }
      });
    });
  });

  test('buildMoonShafts: one cool shaft per room from its high back-wall niche to the first solid, packed as the 48 B WGSL MoonShaft', () => {
    const { shafts, data } = buildMoonShafts(world);
    assert.equal(SHAFT_STRIDE_BYTES, 48);
    assert.deepEqual(shafts.map((s) => s.roomId), world.rooms.map((r) => r.id));
    assert.ok(data instanceof Float32Array);
    assert.equal(data.length, shafts.length * SHAFT_STRIDE_BYTES / 4);
    assert.deepEqual([...MOON_COLOR], [0.42, 0.56, 0.78]);
    // Back-wall openings: the V2 pointed niche (tools/build_priors_blender.py niche(): z 2.35–3.82 above the
    // floor, half-width 0.40, centred in the widest free bay; measured centres below) and P3_1's barred window
    // (z 3.15–4.45, half-width 0.525; rooms 1 and 2 — room 0's twin-bay window sits at x 6.0).
    const NICHE = { room_01_entry: 7.2, room_02_gate: 16.0, room_03_chasm: 28.8 }, WINDOW = { room_02_gate: 15.9, room_03_chasm: 28.6 };
    const collidable = world.solids.filter((s) => s.collidable);
    const inside = (p, s, eps) => [0, 1, 2].every((a) => p[a] >= s.min[a] - eps && p[a] <= s.max[a] + eps);
    shafts.forEach((s, i) => {
      const { min, max } = world.getRoomById(s.roomId).bounds;
      assert.ok(Math.abs(s.top[0] - NICHE[s.roomId]) + s.topHalfW <= 0.40, `${s.roomId}: top ${s.top[0]} ± ${s.topHalfW} leaves the niche`);
      if (WINDOW[s.roomId]) assert.ok(Math.abs(s.top[0] - WINDOW[s.roomId]) + s.topHalfW <= 0.525, `${s.roomId}: top leaves the P3_1 window`);
      assert.ok(s.top[2] >= 3.15 && s.top[2] <= 3.82, `${s.roomId}: top z ${s.top[2]} outside both openings`);
      assert.ok(s.top[1] < max[1] && s.top[1] > max[1] - 0.2, `${s.roomId}: top y ${s.top[1]} not at the back wall`);
      assert.ok(s.bot[0] < s.top[0] && s.bot[1] < s.top[1] && s.bot[2] < s.top[2], `${s.roomId}: falls down-left toward the camera`);
      assert.ok(s.bot[0] - s.botHalfW >= min[0] && s.bot[0] + s.botHalfW <= max[0] && s.bot[1] > min[1], `${s.roomId}: bottom leaves the room`);
      assert.ok(s.botHalfW > s.topHalfW, 'spreads as it falls');
      // Lands on the first collidable solid: the end lies on one, the spine before it crosses none.
      assert.ok(collidable.some((c) => inside(s.bot, c, 1e-4)), `${s.roomId}: bottom ${s.bot} floats`);
      for (let k = 1; k < 32; k++) {
        const p = s.top.map((v, a) => v + (s.bot[a] - v) * (k / 32) * 0.999);
        assert.ok(!collidable.some((c) => inside(p, c, -1e-4)), `${s.roomId}: spine passes through a solid at ${p}`);
      }
      assert.ok(s.intensity > 0 && s.intensity <= 0.22, 'HDR radiance far below the bloom threshold');
      const expect = [...s.top, s.topHalfW, ...s.bot, s.botHalfW, ...MOON_COLOR, s.intensity].map(Math.fround);
      assert.deepEqual([...data.subarray(i * 12, i * 12 + 12)], expect);
    });
    const chasm = shafts.find((s) => s.roomId === 'room_03_chasm');
    assert.ok(chasm.bot[2] < 0, 'the chasm shaft plunges into the pit');
    const none = buildMoonShafts({ rooms: [{ id: 'room_99_other', bounds: { min: [0, -2.5, 0], max: [12, 2.5, 5.5] } }], solids: [] });
    assert.deepEqual([none.shafts.length, none.data.length], [0, 0], 'no registered opening, no shaft');
  });

  test('packSceneUBO: hero foot height / AO in lightMeta.zw (floats 58 / 59), 0 by default', () => {
    const vp = new Float32Array(16), out = new Float32Array(SCENE_UBO_BYTES / 4).fill(NaN);
    const lights = [{ pos: [1, 2, 3], radius: 7.5, color: [1, 0.6, 0.2], intensity: 6 }];
    packSceneUBO(out, { viewProj: vp, lightVP: vp, shadowTexelSize: 1 / 1024, lights });
    assert.deepEqual([out[58], out[59]], [0, 0]);
    packSceneUBO(out, { viewProj: vp, lightVP: vp, shadowTexelSize: 1 / 1024, lights, heroFootZ: 2.0, heroFootAO: 0.38 });
    close(out[58], 2.0); close(out[59], 0.38);
    assert.equal(out[56], 1); close(out[57], 1 / 1024);
    assert.deepEqual([...out.subarray(60, 68)].map((v) => +v.toFixed(4)), [1, 2, 3, 7.5, 1, 0.6, 0.2, 6]);
  });

  describe('on a fake WebGPU device', () => {
    let fake;
    before(() => { for (const [k, v] of Object.entries(GPU_FLAGS)) globalThis[k] = v; });
    after(() => {
      for (const k of Object.keys(GPU_FLAGS)) delete globalThis[k];
      delete globalThis.navigator.gpu;
      delete globalThis.createImageBitmap;
    });
    const mesh = { vb: {}, ib: {}, nIdx: 36 };
    const pose = { x: 2, y: 0, z: 0, facing: 1, vx: 0, grounded: true, crouching: false, ledgeId: null, roomId: 'room_01_entry' };
    const boot = async (opts = {}) => {
      fake = makeFakeGPU();
      Object.defineProperty(globalThis.navigator, 'gpu', { value: fake.gpu, configurable: true });
      const r = await createRenderer3D({ canvas: fake.canvas, priors: world, ...opts });
      r.setRoomMeshes([{ mesh }, { mesh, dynamic: true }]);
      r.setGrayboxVisible(false);
      return r;
    };
    // One frame; the frame mesh is the only 144-index draw (room meshes and the Prince draw 36).
    const frame = (r, cameraState, playerPose = pose) => {
      fake.stats.passes.length = 0;
      fake.stats.draws.length = 0;
      r.render({ cameraState, playerPose });
      const main = fake.stats.passes.findIndex((p) => p.depth && p.colors.length === 1);
      const draws = fake.stats.draws;
      return {
        main, mainDraws: draws.filter((d) => d.pass === main),
        frame: draws.filter((d) => d.count === ROOM_INDICES), shafts: draws.filter((d) => d.entry === 'shaft_vs'),
      };
    };
    const tilted = () => {
      const rig = createCameraRig({ priors: world, initialMode: 'tilt_3d' });
      rig.setTilt(0.3, 0.1);
      return rig.getState();
    };

    test('frame: first main-pass draw in tilt_3d only (plateMix 0), never in shadow, plate-depth or calibration passes', async (t) => {
      t.mock.method(globalThis, 'fetch', async () => ({ ok: true, status: 200, blob: async () => ({}) }));
      globalThis.createImageBitmap = async () => ({ width: 64, height: 36, close: () => {} });
      const r = await boot();
      assert.equal(await r.setRoomPlates(platesFromManifest(MANIFEST, MANIFEST_URL, world).plates), 3);
      const rig = createCameraRig({ priors: world, initialMode: 'tilt_3d' });
      world.rooms.forEach((room, i) => {
        rig.resetToRoom(room.id, 'tilt_3d');
        rig.setTilt(-0.3, 0.1);
        const f = frame(r, rig.getState());
        assert.ok(fake.stats.passes.some((p) => p.colors.length === 2), `${room.id}: plate depth + calibration ran this frame`);
        assert.equal(f.frame.length, 1, `${room.id}: one frame draw in the whole frame`);
        const [d] = f.frame;
        assert.equal(d.pass, f.main, 'main pass only (flags 0: no shadow, plate depth or calibration)');
        assert.equal(f.mainDraws[0], d, 'first main-pass draw (early-Z rejects the border behind it)');
        assert.deepEqual([d.firstIndex, d.instances], [i * ROOM_INDICES, 1], 'the active room\'s slabs');
        const inst = fake.stats.lastInstances, o = d.firstInstance * 28;
        assert.deepEqual([...inst.subarray(o, o + 16)], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 'world-space mesh');
        assert.ok(Math.max(...inst.subarray(o + 16, o + 19)) < 0.08, 'dark silhouette albedo');
        assert.equal(inst[o + 23], MATERIAL_PALETTE.stone_pillar.styleId, 'carved stone joints');
        assert.equal(inst[o + 27], 0, 'plateMix 0: never takes the plate');
      });
      const unframed = [
        createCameraRig({ priors: world }).getState(),
        createCameraRig({ priors: world, projection2d: 'ortho' }).getState(),
        createCameraRig({ priors: world, initialMode: 'free_orbit' }).getState(),
      ];
      for (const cs of unframed) assert.equal(frame(r, cs).frame.length, 0, `${cs.mode} / ${cs.projection2d} stays unframed`);
      r.destroy();
    });

    test('moonlight shafts: one additive, depth-tested, non-writing main-pass draw of every room\'s shafts', async () => {
      const r = await boot();
      const shaftPipes = fake.stats.pipelines.filter((d) => d.vertex.entryPoint === 'shaft_vs');
      assert.equal(shaftPipes.length, 1);
      const [desc] = shaftPipes, blend = desc.fragment.targets[0].blend;
      assert.equal(desc.fragment.entryPoint, 'shaft_fs');
      assert.deepEqual([blend.color.srcFactor, blend.color.dstFactor], ['one', 'one'], 'additive light');
      assert.equal(desc.depthStencil.depthWriteEnabled, false);
      assert.notEqual(desc.depthStencil.depthCompare, 'always', 'occluded by the room and the Prince');
      const vfxWGSL = fake.stats.shaders.find((c) => c.includes('fn shaft_vs'));
      assert.match(vfxWGSL, /struct MoonShaft \{[^}]*topRad : vec4<f32>,[^}]*botRad : vec4<f32>,[^}]*colInt : vec4<f32>,[^}]*\}/);
      assert.match(vfxWGSL, /var<storage, read> shafts : array<MoonShaft>;/);
      const n = buildMoonShafts(world).shafts.length;
      for (const cs of [createCameraRig({ priors: world }).getState(), tilted()]) {
        const f = frame(r, cs);
        assert.deepEqual(f.shafts.map((d) => [d.pass, d.count, d.instances]), [[f.main, 6, n]], `${cs.mode}`);
      }
      r.destroy();
    });

    test('setCinemaFx(false) / cinemaFx: false drop frame + shafts and zero grain + vignette; ACES + bloom stay', async () => {
      const cs = tilted();
      const post = () => [...fake.stats.lastPost.subarray(4, 8)].map((v) => +v.toFixed(4));
      const r = await boot();
      const on = frame(r, cs), callsOn = r.getStats().drawCalls;
      assert.deepEqual([on.frame.length, on.shafts.length, r.getStats().cinemaFx], [1, 1, true]);
      assert.deepEqual(post(), [1.5, 0.28, 0.017, 0.16], 'exposure, bloom, grain 1.7 %, vignette 16 %');
      r.setCinemaFx(false);
      const off = frame(r, cs);
      assert.deepEqual([off.frame.length, off.shafts.length, r.getStats().cinemaFx], [0, 0, false]);
      assert.deepEqual(post(), [1.5, 0.28, 0, 0]);
      assert.equal(r.getStats().drawCalls, callsOn - 2);
      r.setCinemaFx(true);
      assert.equal(frame(r, cs).frame.length, 1);
      const texturesOn = fake.stats.textures.map((d) => `${d.format} ${d.size} ${d.sampleCount ?? 1}`);
      r.destroy();

      const r2 = await boot({ cinemaFx: false });
      const off2 = frame(r2, cs);
      assert.deepEqual([off2.frame.length, off2.shafts.length, post()], [0, 0, [1.5, 0.28, 0, 0]]);
      assert.deepEqual(fake.stats.textures.map((d) => `${d.format} ${d.size} ${d.sampleCount ?? 1}`), texturesOn,
        'cinema FX allocates no render target');
      r2.destroy();
    });

    test('foot AO follows the grounded Prince only (lightMeta.zw); airborne or absent → 0', async () => {
      const r = await boot();
      const cs = createCameraRig({ priors: world }).getState();
      const foot = () => [...fake.stats.lastScene.subarray(58, 60)].map((v) => +v.toFixed(4));
      frame(r, cs, { ...pose, z: 2 });
      assert.deepEqual(foot(), [2, 0.38]);
      frame(r, cs, { ...pose, z: 2.6, grounded: false });
      assert.deepEqual(foot(), [0, 0]);
      frame(r, cs, null);
      assert.deepEqual(foot(), [0, 0]);
      r.destroy();
    });

    test('shader contracts: hero matte cloth, torch wrap and foot AO; scene-linear vignette and luminance-weighted grain', async () => {
      const r = await boot();
      const skinWGSL = fake.stats.shaders.find((c) => c.includes('fn skin_fs'));
      assert.match(skinWGSL, /if \(u32\(I\.pbrParam\.w \+ 0\.5\) == 9u\)/, 'hero light gated per draw by styleId');
      assert.match(skinWGSL, /let rough = select\(rawRough, mix\(rawRough, 1\.0, 0\.35000000\), isHero\);/, 'cloth roughness lift');
      assert.match(skinWGSL, /let wrapDiff = pow\(wrap, 1\.6\) \* [\d.]+;/, 'warm torch wrap');
      assert.match(skinWGSL, /col \*= 1\.0 - U\.lightMeta\.w \* exp\(-max\(in\.wPos\.z - U\.lightMeta\.z, 0\.0\) \* [\d.]+\);/, 'foot AO');
      const postWGSL = fake.stats.shaders.find((c) => c.includes('fn composite_fs'));
      const body = postWGSL.slice(postWGSL.indexOf('fn composite_fs'));
      assert.match(body, /let vig = 1\.0 - smoothstep\([^;]+\) \* Q\.p1\.w;/, 'vignette strength from PostUBO');
      assert.match(body, /let toned = aces\(\(hdr \+ bloom \* Q\.p1\.y\) \* vig\);/, 'vignette in scene-linear light, before ACES');
      assert.match(body, /\* 1080\.0/, 'grain cell normalised to 1080p');
      assert.match(body, /let g = n \* Q\.p1\.z \* filmW;/, 'grain strength from PostUBO, luminance-weighted');
      assert.match(body, /linearToSrgb\(lin\) \+ vec3<f32>\(g\)/, 'scalar (chroma-free) grain on the display signal');
      r.destroy();
    });
  });
});

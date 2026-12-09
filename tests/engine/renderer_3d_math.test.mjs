// tests/engine/renderer_3d_math.test.mjs — node --test tests/engine/renderer_3d_math.test.mjs
// Pure-JS half of web/engine/renderer_3d.js: binary parsers, graybox/unit-box meshes, UBO/instance
// packers, room shadow VP and the articulated dummy. Section 5 drives createRenderer3D against a tiny
// fake WebGPU device to pin resize / culling / skin-palette / teardown contracts. No real GPU required.
import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createWorldPriors } from '../../web/engine/priors.js';
import {
  HMESH_STRIDE, HSKIN_STRIDE, MAX_LIGHTS, MAX_BONES, MAX_INSTANCES, SCENE_UBO_BYTES, INSTANCE_STRIDE_BYTES,
  MATERIAL_PALETTE, parseHMeshBuffer, parseHSkinBuffer, buildUnitBoxMesh, buildPriorsGraybox,
  computeRoomShadowVP, packSceneUBO, packInstance, buildDummyParts, createRenderer3D,
} from '../../web/engine/renderer_3d.js';
import { createCameraRig } from '../../web/engine/camera_rig.js';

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
  const stats = { deviceDestroyed: 0, unconfigured: 0, listeners: 0, lastInstances: null };
  const stub = (own = {}) => new Proxy(own, {
    get: (t, k) => (k in t ? t[k] : k === 'then' || typeof k === 'symbol' ? undefined : () => stub()),
  });
  const device = stub({
    features: new Set(),
    limits: { maxTextureDimension2D: 8192 },
    lost: new Promise(() => {}),
    queue: stub({   // keep a copy of the last per-frame instance upload (the only MAX_INSTANCES-sized write)
      writeBuffer: (buf, off, data, dOff = 0, size) => {
        if (data.length === MAX_INSTANCES * 28) stats.lastInstances = data.slice(dOff, dOff + size);
      },
    }),
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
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

describe('5. createRenderer3D lifecycle on a fake WebGPU device (review regressions)', () => {
  const FLAGS = {
    GPUBufferUsage: { VERTEX: 32, INDEX: 16, UNIFORM: 64, STORAGE: 128, COPY_DST: 8 },
    GPUTextureUsage: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 },
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
  };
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

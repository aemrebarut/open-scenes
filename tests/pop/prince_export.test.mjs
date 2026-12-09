// tests/pop/prince_export.test.mjs — node --test tests/pop/prince_export.test.mjs
// Validates the rigged Prince bundle from tools/build_pop_prince_blender.py. prince_meta.json is tracked;
// prince.hskin is a gitignored build artifact, so its checks skip (loudly) when it has not been built.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parseHSkinBuffer, HSKIN_STRIDE } from '../../web/engine/renderer_3d.js';
import {
  createAnimGraph, createHumanoidSkeleton, createProceduralPopClips, HUMANOID_IK_CHAINS,
} from '../../web/engine/anim_graph.js';

const bundlePath = (name) => fileURLToPath(new URL(`../../scenes/04-pop-dungeon/bundle/${name}`, import.meta.url));
const meta = JSON.parse(readFileSync(bundlePath('prince_meta.json'), 'utf8'));
const skeleton = createHumanoidSkeleton();
const N_BONES = skeleton.bones.length;
const HEIGHT = 1.75;

const hskinFile = bundlePath('prince.hskin');
const haveMesh = existsSync(hskinFile);
const skipMesh = haveMesh ? false : 'prince.hskin not built — run tools/build_pop_prince_blender.py';

// Decoded mesh: positions / normals / uvs as Float32Array, joints / weights as Uint8Array (4 per vertex).
function loadMesh() {
  const bytes = readFileSync(hskinFile);
  const ab = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const parsed = parseHSkinBuffer(ab);
  const { nv, vertices } = parsed;
  const dv = new DataView(vertices.buffer, vertices.byteOffset, vertices.byteLength);
  const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), uv = new Float32Array(nv * 2);
  const joints = new Uint8Array(nv * 4), weights = new Uint8Array(nv * 4);
  for (let v = 0; v < nv; v++) {
    const o = v * HSKIN_STRIDE;
    for (let c = 0; c < 3; c++) {
      pos[v * 3 + c] = dv.getFloat32(o + c * 4, true);
      nrm[v * 3 + c] = dv.getFloat32(o + 12 + c * 4, true);
    }
    uv[v * 2] = dv.getFloat32(o + 24, true); uv[v * 2 + 1] = dv.getFloat32(o + 28, true);
    for (let k = 0; k < 4; k++) { joints[v * 4 + k] = vertices[o + 32 + k]; weights[v * 4 + k] = vertices[o + 36 + k]; }
  }
  return { ...parsed, header: new DataView(ab, 0, 20), pos, nrm, uv, joints, weights };
}
const mesh = haveMesh ? loadMesh() : null;

function bounds(pos) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pos.length; i += 3) {
    for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], pos[i + c]); hi[c] = Math.max(hi[c], pos[i + c]); }
  }
  return { lo, hi };
}

// CPU linear blend skinning with a column-major palette (same math as renderer_3d's skinned VS).
function skin(m, palette) {
  const out = new Float32Array(m.pos.length);
  for (let v = 0; v < m.nv; v++) {
    const x = m.pos[v * 3], y = m.pos[v * 3 + 1], z = m.pos[v * 3 + 2];
    for (let k = 0; k < 4; k++) {
      const w = m.weights[v * 4 + k] / 255;
      if (!w) continue;
      const M = m.joints[v * 4 + k] * 16;
      out[v * 3] += w * (palette[M] * x + palette[M + 4] * y + palette[M + 8] * z + palette[M + 12]);
      out[v * 3 + 1] += w * (palette[M + 1] * x + palette[M + 5] * y + palette[M + 9] * z + palette[M + 13]);
      out[v * 3 + 2] += w * (palette[M + 2] * x + palette[M + 6] * y + palette[M + 10] * z + palette[M + 14]);
    }
  }
  return out;
}

const basePose = (overrides = {}) => ({
  x: 0, y: 0, z: 0, facing: 1, vx: 0, vz: 0, state: 'IDLE', stateTime: 0, prevState: 'IDLE', blendAlpha: 1,
  grounded: true, crouching: false, ledgeId: null, roomId: 'room_01_entry',
  ikTargets: {
    lHand: { x: 0, y: 0, z: 0, weight: 0 }, rHand: { x: 0, y: 0, z: 0, weight: 0 },
    lFoot: { x: 0, y: 0, z: 0, weight: 0 }, rFoot: { x: 0, y: 0, z: 0, weight: 0 },
  },
  events: [], ...overrides,
});

describe('prince_meta.json', () => {
  test('skeleton matches createHumanoidSkeleton() bone for bone', () => {
    const bones = meta.skeleton.bones;
    assert.equal(bones.length, 19);
    assert.equal(N_BONES, 19);
    skeleton.bones.forEach((b, i) => {
      assert.equal(bones[i].name, b.name, `bone ${i} name`);
      assert.equal(bones[i].parent, b.parent, `bone ${b.name} parent`);
      bones[i].restPos.forEach((x, c) => assert.ok(Math.abs(x - b.restPos[c]) < 1e-9, `bone ${b.name} restPos`));
    });
  });

  test('describes a lean 1.75 m bundle with relative file paths', () => {
    assert.deepEqual(meta.files, { mesh: 'prince.hskin', albedo: 'prince_alb.jpg', normal: 'prince_nrm.jpg', orm: 'prince_orm.jpg' });
    assert.ok(['meshy', 'fallback'].includes(meta.source.kind));
    assert.ok(meta.stats.triangles >= 8000 && meta.stats.triangles <= 18000, `triangles ${meta.stats.triangles}`);
    assert.ok(Math.abs(meta.stats.height_m - HEIGHT) < 0.01, `height ${meta.stats.height_m}`);
    assert.ok(!JSON.stringify(meta).includes('/Users/'), 'no absolute local paths');
  });
});

describe('prince.hskin', { skip: skipMesh }, () => {
  test('HSKN v1 header and parseHSkinBuffer agree with prince_meta.json', () => {
    const magic = String.fromCharCode(...[0, 1, 2, 3].map((i) => mesh.header.getUint8(i)));
    assert.equal(magic, 'HSKN');
    assert.equal(mesh.header.getUint32(4, true), 1);
    assert.equal(mesh.nBones, 19);
    assert.equal(mesh.nv, meta.stats.vertices);
    assert.equal(mesh.nt, meta.stats.triangles);
    assert.equal(readFileSync(hskinFile).byteLength, 20 + mesh.nv * 40 + mesh.nt * 12);
  });

  test('every vertex: 4 weights summing to 255, weighted joints < 19, finite attributes', () => {
    for (let v = 0; v < mesh.nv; v++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        const w = mesh.weights[v * 4 + k];
        sum += w;
        if (w > 0) assert.ok(mesh.joints[v * 4 + k] < 19, `vertex ${v} joint ${mesh.joints[v * 4 + k]}`);
      }
      if (sum !== 255) assert.fail(`vertex ${v} weights sum to ${sum}`);
      const n = Math.hypot(mesh.nrm[v * 3], mesh.nrm[v * 3 + 1], mesh.nrm[v * 3 + 2]);
      if (!(Math.abs(n - 1) < 1e-3)) assert.fail(`vertex ${v} normal length ${n}`);
      for (let c = 0; c < 3; c++) assert.ok(Number.isFinite(mesh.pos[v * 3 + c]));
      for (let c = 0; c < 2; c++) assert.ok(Number.isFinite(mesh.uv[v * 2 + c]));
    }
  });

  test('all 19 bones drive some vertices', () => {
    const used = new Set();
    for (let i = 0; i < mesh.nv * 4; i++) if (mesh.weights[i] > 0) used.add(mesh.joints[i]);
    assert.equal(used.size, 19);
  });

  test('stands 1.75 m tall, soles at Z = 0, centred on the gameplay plane', () => {
    const { lo, hi } = bounds(mesh.pos);
    assert.ok(Math.abs(lo[2]) < 0.005, `feet at Z = ${lo[2]}`);
    assert.ok(Math.abs(hi[2] - HEIGHT) < 0.01, `head top at Z = ${hi[2]}`);
    assert.ok(Math.abs(lo[1] + hi[1]) < 0.12, `Y extent [${lo[1]}, ${hi[1]}] not centred`);
    assert.ok(hi[1] - lo[1] < 0.9 && hi[0] - lo[0] < 0.6, 'rest pose (arms down) footprint is compact');
  });

  test('faces +X with its left side on +Y', () => {
    let toeX = 0, toeN = 0, heelX = 0, heelN = 0, leftY = 0, rightY = 0;
    for (let v = 0; v < mesh.nv; v++) {
      const [x, y, z] = [mesh.pos[v * 3], mesh.pos[v * 3 + 1], mesh.pos[v * 3 + 2]];
      if (z < 0.04) { toeX += x; toeN++; }                         // soles reach forward of the ankles
      if (z > 0.15 && z < 0.30) { heelX += x; heelN++; }
      const name = skeleton.bones[mesh.joints[v * 4]].name;      // dominant joint
      if (name.endsWith('_l')) leftY += Math.sign(y);
      if (name.endsWith('_r')) rightY += Math.sign(y);
    }
    assert.ok(toeX / toeN > heelX / heelN + 0.02, `toes ${toeX / toeN} not ahead of ankles ${heelX / heelN}`);
    assert.ok(leftY > 0 && rightY < 0, '_l bones on +Y, _r bones on −Y');
  });

  test('vertices sit next to the bones that dominate them (rest pose = skeleton rest)', () => {
    const world = new Map();
    skeleton.bones.forEach((b, i) => {
      const p = b.parent >= 0 ? world.get(b.parent) : [0, 0, 0];
      world.set(i, b.restPos.map((x, c) => x + p[c]));
    });
    const sums = skeleton.bones.map(() => [0, 0, 0, 0]);
    for (let v = 0; v < mesh.nv; v++) {
      if (mesh.weights[v * 4] < 200) continue;                      // clearly owned vertices only
      const s = sums[mesh.joints[v * 4]];
      for (let c = 0; c < 3; c++) s[c] += mesh.pos[v * 3 + c];
      s[3]++;
    }
    skeleton.bones.forEach((b, i) => {
      const [sx, sy, sz, n] = sums[i];
      if (!n) return;
      const head = world.get(i);
      const child = skeleton.bones.findIndex((c) => c.parent === i && (c.name.slice(-2) === b.name.slice(-2) || !b.name.match(/_[lr]$/)));
      const tail = child >= 0 ? world.get(child) : head.map((x, c) => x + [0, 0, b.name.startsWith('head') ? 0.16 : -0.12][c]);
      const cen = [sx / n, sy / n, sz / n];
      // distance from the owned-vertex centroid to the bone segment
      const ab = tail.map((x, c) => x - head[c]), ap = cen.map((x, c) => x - head[c]);
      const t = Math.max(0, Math.min(1, (ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2]) / Math.max(1e-9, ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2)));
      const d = Math.hypot(...ap.map((x, c) => x - t * ab[c]));
      assert.ok(d < 0.15, `${b.name}: owned vertices centred ${d.toFixed(3)} m from the bone`);
    });
  });

  test('createAnimGraph: identity palette at rest leaves the mesh unchanged', () => {
    const graph = createAnimGraph({ skeleton });
    const skinned = skin(mesh, graph.evaluate(basePose()));
    let maxErr = 0;
    for (let i = 0; i < skinned.length; i++) maxErr = Math.max(maxErr, Math.abs(skinned[i] - mesh.pos[i]));
    assert.ok(maxErr < 1e-4, `rest skinning moved a vertex by ${maxErr}`);
  });

  test('createAnimGraph: every procedural PoP clip skins to a sane, finite body', () => {
    const clips = createProceduralPopClips(skeleton);
    const graph = createAnimGraph({ skeleton, clips, ikChains: HUMANOID_IK_CHAINS });
    for (const state of Object.keys(clips)) {
      for (const stateTime of [0, 0.1, 0.3]) {
        const skinned = skin(mesh, graph.evaluate(basePose({ state, prevState: state, stateTime, x: 5 })));
        assert.ok(skinned.every(Number.isFinite), `${state}@${stateTime}: non-finite vertex`);
        const { lo, hi } = bounds(skinned);
        assert.ok(hi[0] - lo[0] < 2.6 && hi[1] - lo[1] < 2.6 && hi[2] - lo[2] < 2.6, `${state}@${stateTime}: body blew up`);
        assert.ok(Math.abs((lo[0] + hi[0]) / 2 - 5) < 1.2, `${state}@${stateTime}: body left the root`);
      }
    }
  });

  test('createAnimGraph: facing −1 mirrors the body about the root', () => {
    const graph = createAnimGraph({ skeleton });
    const right = skin(mesh, graph.evaluate(basePose({ x: 3 })));
    const left = skin(mesh, createAnimGraph({ skeleton }).evaluate(basePose({ x: 3, facing: -1 })));
    for (let i = 0; i < right.length; i += 3) {
      assert.ok(Math.abs((left[i] - 3) + (right[i] - 3)) < 1e-4 && Math.abs(left[i + 1] + right[i + 1]) < 1e-4
        && Math.abs(left[i + 2] - right[i + 2]) < 1e-4, `vertex ${i / 3} not yawed 180°`);
    }
  });

  test('hand IK pulls the wrist-owned vertices onto a ledge target', () => {
    const graph = createAnimGraph({ skeleton, ikChains: HUMANOID_IK_CHAINS });
    const target = { x: 0.25, y: 0.19, z: 2.05, weight: 1 };
    const pose = basePose();
    pose.ikTargets.lHand = target;
    const skinned = skin(mesh, graph.evaluate(pose));
    const hand = skeleton.bones.findIndex((b) => b.name === 'hand_l');
    let best = Infinity;
    for (let v = 0; v < mesh.nv; v++) {
      if (mesh.joints[v * 4] !== hand || mesh.weights[v * 4] < 200) continue;
      best = Math.min(best, Math.hypot(skinned[v * 3] - target.x, skinned[v * 3 + 1] - target.y, skinned[v * 3 + 2] - target.z));
    }
    assert.ok(best < 0.12, `closest hand vertex ${best.toFixed(3)} m from the IK target`);
  });
});

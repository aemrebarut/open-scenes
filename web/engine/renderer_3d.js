// web/engine/renderer_3d.js — lean WebGPU renderer for game scenes built on scene_priors.json.
//
// Two halves (see wiki/game_engine.md and .dagr/briefs/T4_plan.md):
//   (A) Pure-JS builders & packers (binary parsers, graybox/unit-box meshes, UBO/instance packing,
//       shadow VP, articulated dummy). Zero DOM/WebGPU deps, unit-tested in Node 20+.
//   (B) createRenderer3D(): WebGPU device, 4 pipelines (static/skinned × shadow/main), one shared
//       Cook-Torrance lighting core with torch point lights, a per-room key-light shadow map and
//       exponential dungeon haze.
//
// Frame: right-handed Z-up meters. Matrices are column-major Float32Array(16), WebGPU NDC z ∈ [0, 1].
// Every mesh (graybox, unit box, Blender .hmesh) uses the 48-byte .hmesh vertex layout, so all
// static geometry runs through ONE pipeline.

import { mat4LookAt, mat4Mul, mat4OrthoZO } from './camera_rig.js';
import { createKtx2Loader } from '../ktx2_loader.js';

export const HMESH_STRIDE = 48;  // bytes: pos(3f), nrm(3f), uv(2f), extra(4f)
export const HSKIN_STRIDE = 40;  // bytes: pos(3f), nrm(3f), uv(2f), jnts(u8x4), wgts(unorm8x4)
export const MAX_LIGHTS = 8;
export const MAX_BONES = 64;
export const MAX_INSTANCES = 256;
export const SCENE_UBO_BYTES = 496;       // 124 float32s
export const INSTANCE_STRIDE_BYTES = 112; // 28 float32s

export const MATERIAL_PALETTE = Object.freeze({
  stone_floor:    { baseColor: [0.34, 0.30, 0.25], roughness: 0.86, metallic: 0.00, styleId: 1 },
  stone_wall:     { baseColor: [0.20, 0.19, 0.21], roughness: 0.90, metallic: 0.00, styleId: 2 },
  stone_pillar:   { baseColor: [0.27, 0.25, 0.24], roughness: 0.84, metallic: 0.00, styleId: 3 },
  wood_lintel:    { baseColor: [0.28, 0.17, 0.09], roughness: 0.78, metallic: 0.00, styleId: 4 },
  iron_gate:      { baseColor: [0.22, 0.24, 0.27], roughness: 0.42, metallic: 0.85, styleId: 5 },
  loose_stone:    { baseColor: [0.40, 0.33, 0.24], roughness: 0.88, metallic: 0.00, styleId: 6 },
  pressure_plate: { baseColor: [0.58, 0.44, 0.20], roughness: 0.48, metallic: 0.65, styleId: 7 },
  iron_spikes:    { baseColor: [0.36, 0.38, 0.42], roughness: 0.32, metallic: 0.92, styleId: 8 },
  default:        { baseColor: [0.35, 0.35, 0.37], roughness: 0.80, metallic: 0.00, styleId: 0 },
});

const HMESH_HEADER = 16;
const HSKIN_HEADER = 20;
const MESH_VERSION = 1;
const HMESH_FLOATS = HMESH_STRIDE / 4;           // 12
const SCENE_UBO_FLOATS = SCENE_UBO_BYTES / 4;    // 124
const INSTANCE_FLOATS = INSTANCE_STRIDE_BYTES / 4; // 28
const LIGHTS_OFFSET = 60;                        // float index of lights[0]
const LIGHT_FLOATS = 8;
const BOX_VERTS = 24;
const BOX_INDICES = 36;
const ZERO3 = Object.freeze([0, 0, 0]);
const IDENTITY = Object.freeze([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

// Per-room key-light shadow frustum (meters). See T4_plan §4.2.
const SHADOW_HALF_W = 9.0, SHADOW_HALF_H = 6.5, SHADOW_NEAR = 0.5, SHADOW_FAR = 26.0;

// ───────────────────────────── Binary parsers ─────────────────────────────

// Shared header/size/index validation. Exporters write: magic (4 ASCII), version u32 = 1, nv, nt[, nBones].
function parseMeshBuffer(buf, kind, magic, header, stride) {
  if (!(buf instanceof ArrayBuffer)) throw new Error(`${kind}: expected an ArrayBuffer`);
  if (buf.byteLength < header) throw new Error(`${kind}: truncated header (${buf.byteLength} < ${header} bytes)`);
  const dv = new DataView(buf);
  const sig = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (sig !== magic) throw new Error(`${kind}: bad magic ${JSON.stringify(sig)} (expected "${magic}")`);
  const ver = dv.getUint32(4, true);
  if (ver !== MESH_VERSION) throw new Error(`${kind}: unsupported version ${ver} (expected ${MESH_VERSION})`);
  const nv = dv.getUint32(8, true), nt = dv.getUint32(12, true);
  if (nv === 0 || nt === 0) throw new Error(`${kind}: empty mesh (nv=${nv}, nt=${nt})`);
  const need = header + nv * stride + nt * 12;
  if (buf.byteLength < need) throw new Error(`${kind}: truncated (${buf.byteLength} < ${need} bytes for nv=${nv}, nt=${nt})`);
  const indices = new Uint32Array(buf, header + nv * stride, nt * 3);
  for (let i = 0; i < indices.length; i++) {
    if (indices[i] >= nv) throw new Error(`${kind}: index ${indices[i]} at ${i} out of range (nv=${nv})`);
  }
  return { dv, nv, nt, indices };
}

/** Parses a .hmesh (16 B header, 48 B vertices, u32 indices). Views share `arrayBuffer`. */
export function parseHMeshBuffer(arrayBuffer) {
  const { nv, nt, indices } = parseMeshBuffer(arrayBuffer, 'hmesh', 'HMSH', HMESH_HEADER, HMESH_STRIDE);
  return { nv, nt, vertices: new Float32Array(arrayBuffer, HMESH_HEADER, nv * HMESH_FLOATS), indices };
}

function checkBoneCount(nBones, kind) {
  if (!(Number.isInteger(nBones) && nBones >= 1 && nBones <= MAX_BONES)) {
    throw new Error(`${kind}: unsupported bone count ${nBones} (expected 1..${MAX_BONES})`);
  }
}

/**
 * Parses a .hskin (20 B header, 40 B vertices, u32 indices). Views share `arrayBuffer`.
 * Rejects bone counts outside 1..MAX_BONES and any weighted joint >= nBones.
 */
export function parseHSkinBuffer(arrayBuffer) {
  const { dv, nv, nt, indices } = parseMeshBuffer(arrayBuffer, 'hskin', 'HSKN', HSKIN_HEADER, HSKIN_STRIDE);
  const nBones = dv.getUint32(16, true);
  checkBoneCount(nBones, 'hskin');
  const vertices = new Uint8Array(arrayBuffer, HSKIN_HEADER, nv * HSKIN_STRIDE);
  for (let v = 0; v < nv; v++) {
    for (let k = 0, o = v * HSKIN_STRIDE; k < 4; k++) {
      const joint = vertices[o + 32 + k];
      if (vertices[o + 36 + k] > 0 && joint >= nBones) throw new Error(`hskin: vertex ${v} weights joint ${joint} >= nBones ${nBones}`);
    }
  }
  return { nv, nt, nBones, vertices, indices };
}

// ───────────────────────────── Procedural meshes ─────────────────────────────

// [normalAxis, normalSign, uAxis, uSign, vAxis, vSign] with u × v = n, so the corner order
// (-u-v, +u-v, +u+v, -u+v) is CCW seen from outside. UVs are world-planar meters (u·p, v·p).
const BOX_FACES = [
  [0, +1, 1, +1, 2, +1],
  [0, -1, 1, -1, 2, +1],
  [1, +1, 0, -1, 2, +1],
  [1, -1, 0, +1, 2, +1],
  [2, +1, 0, +1, 1, +1],
  [2, -1, 0, +1, 1, -1],
];
const FACE_CORNERS = [[-1, -1], [1, -1], [1, 1], [-1, 1]];

// Writes one axis-aligned box (24 verts / 36 indices, .hmesh layout, extra = 1) at vertex `v0`.
function writeBox(verts, idx, v0, i0, min, max) {
  const p = [0, 0, 0];
  let v = v0, i = i0;
  for (const [na, ns, ua, us, va, vs] of BOX_FACES) {
    const base = v;
    for (const [cu, cv] of FACE_CORNERS) {
      p[na] = ns > 0 ? max[na] : min[na];
      p[ua] = cu * us > 0 ? max[ua] : min[ua];
      p[va] = cv * vs > 0 ? max[va] : min[va];
      const o = v * HMESH_FLOATS;
      verts[o] = p[0]; verts[o + 1] = p[1]; verts[o + 2] = p[2];
      verts[o + 3] = na === 0 ? ns : 0; verts[o + 4] = na === 1 ? ns : 0; verts[o + 5] = na === 2 ? ns : 0;
      verts[o + 6] = us * p[ua]; verts[o + 7] = vs * p[va];
      verts[o + 8] = 1; verts[o + 9] = 1; verts[o + 10] = 1; verts[o + 11] = 1;
      v++;
    }
    idx[i++] = base; idx[i++] = base + 1; idx[i++] = base + 2;
    idx[i++] = base; idx[i++] = base + 2; idx[i++] = base + 3;
  }
}

/** Unit cube [-0.5, +0.5]^3: 24 verts (per-face normals), 36 indices, CCW outward. */
export function buildUnitBoxMesh() {
  const vertices = new Float32Array(BOX_VERTS * HMESH_FLOATS);
  const indices = new Uint32Array(BOX_INDICES);
  writeBox(vertices, indices, 0, 0, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]);
  return { vertices, indices };
}

/** Bakes every priors solid at its authored [min, max] into one indexed .hmesh-layout mesh. */
export function buildPriorsGraybox(priors) {
  const src = priors.solids;
  const vertices = new Float32Array(src.length * BOX_VERTS * HMESH_FLOATS);
  const indices = new Uint32Array(src.length * BOX_INDICES);
  const solids = src.map((s, k) => {
    writeBox(vertices, indices, k * BOX_VERTS, k * BOX_INDICES, s.min, s.max);
    return { id: s.id, roomId: s.roomId, material: s.material, cutaway: s.cutaway === true, firstIndex: k * BOX_INDICES, indexCount: BOX_INDICES };
  });
  return { vertices, indices, solids };
}

// ───────────────────────────── Frame data packers ─────────────────────────────

const svEye = [0, 0, 0], svCenter = [0, 0, 0];
const svView = new Float32Array(16), svProj = new Float32Array(16);

/** Stable ortho light VP centered on a room's bounds, looking along -lightDir (dir TO the light). */
export function computeRoomShadowVP(roomBounds, lightDir, out = new Float32Array(16)) {
  const { min, max } = roomBounds;
  const ll = Math.hypot(lightDir[0], lightDir[1], lightDir[2]);
  const dist = (SHADOW_NEAR + SHADOW_FAR) / 2;
  for (let i = 0; i < 3; i++) {
    svCenter[i] = (min[i] + max[i]) / 2;
    svEye[i] = svCenter[i] + (lightDir[i] / ll) * dist;
  }
  const up = Math.abs(lightDir[2] / ll) > 0.99 ? [0, 1, 0] : [0, 0, 1];
  mat4LookAt(svEye, svCenter, up, svView);
  mat4OrthoZO(-SHADOW_HALF_W, SHADOW_HALF_W, -SHADOW_HALF_H, SHADOW_HALF_H, SHADOW_NEAR, SHADOW_FAR, svProj);
  return mat4Mul(svProj, svView, out);
}

const put3 = (out, o, v) => { out[o] = v[0]; out[o + 1] = v[1]; out[o + 2] = v[2]; };

/**
 * Writes the exact 496-byte SceneUBO layout (T4_plan §3.1) into `outF32` (>= 124 floats).
 * `lights`: [{ pos: [x,y,z], radius, color: [r,g,b], intensity }], clamped to MAX_LIGHTS.
 */
export function packSceneUBO(outF32, {
  viewProj, lightVP, camPos = ZERO3, simTime = 0,
  keyDir = ZERO3, keyIntensity = 0, keyColor = ZERO3, shadowBias = 0,
  ambientSky = ZERO3, hazeDensity = 0, ambientGnd = ZERO3, hazeHeightFalloff = 0,
  hazeColor = ZERO3, exposure = 1, shadowTexelSize = 0, lights = [],
}) {
  if (outF32.length < SCENE_UBO_FLOATS) throw new Error(`packSceneUBO: need ${SCENE_UBO_FLOATS} floats, got ${outF32.length}`);
  outF32.set(viewProj, 0);
  outF32.set(lightVP, 16);
  put3(outF32, 32, camPos); outF32[35] = simTime;
  put3(outF32, 36, keyDir); outF32[39] = keyIntensity;
  put3(outF32, 40, keyColor); outF32[43] = shadowBias;
  put3(outF32, 44, ambientSky); outF32[47] = hazeDensity;
  put3(outF32, 48, ambientGnd); outF32[51] = hazeHeightFalloff;
  put3(outF32, 52, hazeColor); outF32[55] = exposure;
  const n = Math.min(lights.length, MAX_LIGHTS);
  outF32[56] = n; outF32[57] = shadowTexelSize; outF32[58] = 0; outF32[59] = 0;
  for (let i = 0; i < MAX_LIGHTS; i++) {
    const o = LIGHTS_OFFSET + i * LIGHT_FLOATS;
    if (i < n) {
      const L = lights[i];
      put3(outF32, o, L.pos); outF32[o + 3] = L.radius;
      put3(outF32, o + 4, L.color); outF32[o + 7] = L.intensity;
    } else {
      outF32.fill(0, o, o + LIGHT_FLOATS);
    }
  }
  return outF32;
}

/** Writes one 112-byte InstanceData record (T4_plan §3.2) at `slotIdx`. */
export function packInstance(outF32, slotIdx, {
  modelMat, baseColor, alpha = 1, roughness = 0.8, metallic = 0, texMix = 0, styleId = 0, emissive = ZERO3,
}) {
  const o = slotIdx * INSTANCE_FLOATS;
  outF32.set(modelMat, o);
  put3(outF32, o + 16, baseColor); outF32[o + 19] = alpha;
  outF32[o + 20] = roughness; outF32[o + 21] = metallic; outF32[o + 22] = texMix; outF32[o + 23] = styleId;
  put3(outF32, o + 24, emissive); outF32[o + 27] = 0;
  return outF32;
}

// ───────────────────────────── Articulated dummy ─────────────────────────────

// Proportions (meters) for a 1.75 m standing / 0.95 m crouching placeholder Prince.
const D = Object.freeze({
  thigh: 0.46, shin: 0.46, upperArm: 0.30, foreArm: 0.28,
  torso: 0.52, neck: 0.06, head: [0.22, 0.22, 0.25],
  hipHalfY: 0.11, shoulderHalfY: 0.24, shoulderDrop: 0.04,
  torsoThick: [0.26, 0.40], legThick: 0.15, armThick: 0.10, marker: 0.09,
});
const DUMMY_BODY_PARTS = 11;
const COL = Object.freeze({
  cloth: [0.85, 0.83, 0.76], pants: [0.78, 0.76, 0.70], boots: [0.40, 0.27, 0.18],
  skin: [0.80, 0.58, 0.44], visor: [0.70, 0.10, 0.08], marker: [0.20, 0.90, 0.50],
  markerGlow: [0.25, 1.60, 0.90],
});
// One entry per ikTargets key. side: +1 = left; a body facing ±X has its left on +Y·facing (left = up × forward).
const LIMBS = Object.freeze([
  { key: 'lHand', side: 1, arm: true, upper: 'upperArmL', lower: 'foreArmL', marker: 'ik_lHand' },
  { key: 'lFoot', side: 1, arm: false, upper: 'thighL', lower: 'shinL', marker: 'ik_lFoot' },
  { key: 'rHand', side: -1, arm: true, upper: 'upperArmR', lower: 'foreArmR', marker: 'ik_rHand' },
  { key: 'rFoot', side: -1, arm: false, upper: 'thighR', lower: 'shinR', marker: 'ik_rFoot' },
]);
const PART_POOLS = new WeakMap();

// Column-major box spanning segment a→b with cross-section sx (bend plane) × sy (lateral).
function limbMatrix(out, ax, ay, az, bx, by, bz, sx, sy) {
  let dx = bx - ax, dy = by - ay, dz = bz - az;
  let len = Math.hypot(dx, dy, dz);
  if (len < 1e-6) { dx = 0; dy = 0; dz = 1; len = 1e-6; } else { dx /= len; dy /= len; dz /= len; }
  let xx = dz, xz = -dx;                       // X' = Y × d (lies in the XZ plane)
  const xl = Math.hypot(xx, xz);
  if (xl < 1e-6) { xx = 1; xz = 0; } else { xx /= xl; xz /= xl; }
  const yx = dy * xz, yy = dz * xx - dx * xz, yz = -dy * xx; // Y' = d × X'
  out[0] = xx * sx; out[1] = 0; out[2] = xz * sx; out[3] = 0;
  out[4] = yx * sy; out[5] = yy * sy; out[6] = yz * sy; out[7] = 0;
  out[8] = dx * len; out[9] = dy * len; out[10] = dz * len; out[11] = 0;
  out[12] = (ax + bx) / 2; out[13] = (ay + by) / 2; out[14] = (az + bz) / 2; out[15] = 1;
  return out;
}

function boxMatrix(out, cx, cy, cz, sx, sy, sz) {
  out.fill(0);
  out[0] = sx; out[5] = sy; out[10] = sz;
  out[12] = cx; out[13] = cy; out[14] = cz; out[15] = 1;
  return out;
}

// Analytic 2-bone chain root→target bending toward `pole`; writes joint `mid` and clamped `end`.
function solveTwoBone(root, target, l1, l2, pole, mid, end) {
  let dx = target[0] - root[0], dy = target[1] - root[1], dz = target[2] - root[2];
  const d = Math.hypot(dx, dy, dz);
  if (d < 1e-6) { dx = 0; dy = 0; dz = -1; } else { dx /= d; dy /= d; dz /= d; }
  const r = Math.min(Math.max(d, Math.abs(l1 - l2) + 1e-4), l1 + l2 - 1e-4);
  const a = (l1 * l1 - l2 * l2 + r * r) / (2 * r);
  const h = Math.sqrt(Math.max(l1 * l1 - a * a, 0));
  const pd = pole[0] * dx + pole[1] * dy + pole[2] * dz;
  let px = pole[0] - pd * dx, py = pole[1] - pd * dy, pz = pole[2] - pd * dz;
  let pl = Math.hypot(px, py, pz);
  if (pl < 1e-6) { px = dz; py = 0; pz = -dx; pl = Math.hypot(px, pz) || 1; }
  px /= pl; py /= pl; pz /= pl;
  end[0] = root[0] + dx * r; end[1] = root[1] + dy * r; end[2] = root[2] + dz * r;
  mid[0] = root[0] + dx * a + px * h;
  mid[1] = root[1] + dy * a + py * h;
  mid[2] = root[2] + dz * a + pz * h;
}

// Scratch joints (never held across calls).
const J = {
  hip: [0, 0, 0], sho: [0, 0, 0], root: [0, 0, 0], tgt: [0, 0, 0], mid: [0, 0, 0], end: [0, 0, 0],
  poleFwd: [0, 0, 0], poleBack: [0, 0, 0],
};
const P = { lHand: [0, 0], rHand: [0, 0], lFoot: [0, 0], rFoot: [0, 0] }; // [forward, z] posture targets

function partAt(out, k) {
  let pool = PART_POOLS.get(out);
  if (!pool) { pool = []; PART_POOLS.set(out, pool); }
  while (pool.length <= k) pool.push({ name: '', modelMat: new Float32Array(16), baseColor: ZERO3, emissive: ZERO3, roughness: 0.8, metallic: 0 });
  const p = pool[k];
  out[k] = p;
  return p;
}

function setPart(out, k, name, baseColor, emissive = ZERO3, roughness = 0.75) {
  const p = partAt(out, k);
  p.name = name; p.baseColor = baseColor; p.emissive = emissive; p.roughness = roughness; p.metallic = 0;
  return p.modelMat;
}

const set2 = (v, a, b) => { v[0] = a; v[1] = b; };

/**
 * Articulated placeholder Prince for a PlayerPose: 11 body boxes (torso, head, facing visor, upper/lower
 * arms & legs) followed by a glowing 0.09 m marker at each ikTarget with weight > 0.01. Each part is
 * { name, modelMat, baseColor, emissive, roughness, metallic } for the unit box. Fills and returns `outParts`
 * (records are pooled per array: zero-GC when the same array is passed every frame).
 */
export function buildDummyParts(pose, simTime = 0, outParts = []) {
  const f = pose.facing < 0 ? -1 : 1;
  const px = pose.x, py = pose.y ?? 0, pz = pose.z;
  const state = typeof pose.state === 'string' ? pose.state : '';
  const hanging = pose.ledgeId != null || state.startsWith('LEDGE');

  // Posture: hip height, forward torso lean, and limb end targets ([forward, z] relative to the
  // feet for legs and to each shoulder for arms).
  let hipZ = D.thigh + D.shin, lean = 0;
  set2(P.lFoot, 0, 0); set2(P.rFoot, 0, 0);
  set2(P.lHand, 0.05, -0.56); set2(P.rHand, 0.05, -0.56);
  if (hanging) {
    set2(P.lHand, 0.10, 0.56); set2(P.rHand, 0.10, 0.56);
    set2(P.lFoot, 0.06, 0); set2(P.rFoot, 0.02, 0);
  } else if (pose.crouching) {
    hipZ = 0.40; lean = 0.95;
    set2(P.lFoot, 0.10, 0); set2(P.rFoot, -0.02, 0);
    set2(P.lHand, 0.28, -0.42); set2(P.rHand, 0.22, -0.44);
  } else if (pose.grounded === false) {
    lean = 0.15;
    set2(P.lFoot, 0.18, 0.40); set2(P.rFoot, -0.12, 0.30);
    set2(P.lHand, 0.30, 0.10); set2(P.rHand, 0.24, 0.02);
  } else {
    const amp = Math.min(Math.abs(pose.vx || 0) / 4.5, 1);
    const ph = simTime * (5 + 4 * amp), s = Math.sin(ph), c = Math.cos(ph);
    hipZ -= 0.06 * amp; lean = 0.12 * amp;
    set2(P.lFoot, 0.34 * amp * s, 0.14 * amp * Math.max(c, 0));
    set2(P.rFoot, -0.34 * amp * s, 0.14 * amp * Math.max(-c, 0));
    set2(P.lHand, 0.05 - 0.26 * amp * s, -0.56 + 0.06 * amp);
    set2(P.rHand, 0.05 + 0.26 * amp * s, -0.56 + 0.06 * amp);
  }

  const tdx = f * Math.sin(lean), tdz = Math.cos(lean);
  const { hip, sho, root, tgt, mid, end, poleFwd, poleBack } = J;
  hip[0] = px; hip[1] = py; hip[2] = pz + hipZ;
  sho[0] = hip[0] + tdx * D.torso; sho[1] = py; sho[2] = hip[2] + tdz * D.torso;
  poleFwd[0] = f; poleBack[0] = -f;

  let k = 0;
  limbMatrix(setPart(outParts, k++, 'torso', COL.cloth), hip[0], hip[1], hip[2], sho[0], sho[1], sho[2], D.torsoThick[0], D.torsoThick[1]);
  const hc = D.neck + D.head[2] / 2;
  const hx = sho[0] + tdx * hc, hz = sho[2] + tdz * hc;
  boxMatrix(setPart(outParts, k++, 'head', COL.skin), hx, py, hz, D.head[0], D.head[1], D.head[2]);
  boxMatrix(setPart(outParts, k++, 'visor', COL.visor), hx + f * (D.head[0] / 2 + 0.01), py, hz + 0.02, 0.07, 0.16, 0.06);

  const ik = pose.ikTargets;
  for (let li = 0; li < LIMBS.length; li++) {
    const L = LIMBS[li], post = P[L.key], lat = L.side * f;
    if (L.arm) {
      root[0] = sho[0]; root[1] = py + lat * D.shoulderHalfY; root[2] = sho[2] - D.shoulderDrop;
      tgt[0] = root[0] + f * post[0]; tgt[2] = root[2] + post[1];
    } else {
      root[0] = hip[0]; root[1] = py + lat * D.hipHalfY; root[2] = hip[2];
      tgt[0] = px + f * post[0]; tgt[2] = pz + post[1];
    }
    tgt[1] = root[1];
    const t = ik?.[L.key];
    const w = t && t.weight > 0.01 ? Math.min(t.weight, 1) : 0;
    if (w > 0) { tgt[0] += (t.x - tgt[0]) * w; tgt[1] += (t.y - tgt[1]) * w; tgt[2] += (t.z - tgt[2]) * w; }
    const th = L.arm ? D.armThick : D.legThick;
    solveTwoBone(root, tgt, L.arm ? D.upperArm : D.thigh, L.arm ? D.foreArm : D.shin, L.arm ? poleBack : poleFwd, mid, end);
    limbMatrix(setPart(outParts, k++, L.upper, L.arm ? COL.cloth : COL.pants), root[0], root[1], root[2], mid[0], mid[1], mid[2], th, th);
    limbMatrix(setPart(outParts, k++, L.lower, L.arm ? COL.skin : COL.boots), mid[0], mid[1], mid[2], end[0], end[1], end[2], th, th);
  }

  for (let li = 0; li < LIMBS.length; li++) {
    const t = ik?.[LIMBS[li].key];
    if (!t || !(t.weight > 0.01)) continue;
    const m = setPart(outParts, k++, LIMBS[li].marker, COL.marker, COL.markerGlow, 0.4);
    boxMatrix(m, t.x, t.y, t.z, D.marker, D.marker, D.marker);
  }
  outParts.length = k;
  return outParts;
}

// ───────────────────────────── WGSL ─────────────────────────────

const WGSL_COMMON = /* wgsl */`
struct PointLight { posRadius : vec4<f32>, colInt : vec4<f32> };
struct SceneUBO {
  viewProj   : mat4x4<f32>,
  lightVP    : mat4x4<f32>,
  camPosTime : vec4<f32>,
  keyDirInt  : vec4<f32>,
  keyCol     : vec4<f32>,   // w = shadowBias
  ambientSky : vec4<f32>,   // w = hazeDensity
  ambientGnd : vec4<f32>,   // w = hazeHeightFalloff
  hazeColExp : vec4<f32>,   // w = exposure
  lightMeta  : vec4<f32>,   // x = lightCount, y = shadow texel size
  lights     : array<PointLight, ${MAX_LIGHTS}>,
};
struct InstanceData {
  modelMat : mat4x4<f32>,
  baseCol  : vec4<f32>,
  pbrParam : vec4<f32>,     // roughness, metallic, texMix, styleId
  emissive : vec4<f32>,
};
@group(0) @binding(0) var<uniform> U : SceneUBO;
@group(0) @binding(1) var<storage, read> instances : array<InstanceData>;
@group(0) @binding(2) var tShadow : texture_depth_2d;
@group(0) @binding(3) var sampShadow : sampler_comparison;

struct VSOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) wPos : vec3<f32>,
  @location(1) wNrm : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) @interpolate(flat) inst : u32,
};

// Cofactor normal transform: exact under rotation + non-uniform scale, sign-guarded for mirroring.
fn xformNormal(m : mat4x4<f32>, n : vec3<f32>) -> vec3<f32> {
  let c0 = m[0].xyz; let c1 = m[1].xyz; let c2 = m[2].xyz;
  let c12 = cross(c1, c2);
  let v = mat3x3<f32>(c12, cross(c2, c0), cross(c0, c1)) * n * select(1.0, -1.0, dot(c0, c12) < 0.0);
  return v * inverseSqrt(max(dot(v, v), 1e-20));
}

fn makeVSOut(W : mat4x4<f32>, pos : vec3<f32>, nrm : vec3<f32>, uv : vec2<f32>, ii : u32) -> VSOut {
  let wp = W * vec4<f32>(pos, 1.0);
  var o : VSOut;
  o.clip = U.viewProj * wp;
  o.wPos = wp.xyz;
  o.wNrm = xformNormal(W, nrm);
  o.uv = uv;
  o.inst = ii;
  return o;
}

const PI = 3.14159265;

fn hash2(p : vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453); }

// Running-bond offset: every other row shifts half a cell.
fn bond(uv : vec2<f32>, cell : vec2<f32>) -> vec2<f32> {
  let row = floor(uv.y / cell.y);
  return vec2<f32>(uv.x + 0.5 * cell.x * (row - 2.0 * floor(row * 0.5)), uv.y);
}

// 1 on (anti-aliased) cell edges of half-width hw meters, 0 inside cells.
fn gridLines(uv : vec2<f32>, cell : vec2<f32>, hw : f32, fw : vec2<f32>) -> f32 {
  let f = fract(uv / cell);
  let d = min(f, 1.0 - f) * cell;
  let l = vec2<f32>(1.0) - smoothstep(vec2<f32>(hw), vec2<f32>(hw) + fw, d);
  return max(l.x, l.y);
}

fn blocks(uv : vec2<f32>, cell : vec2<f32>, fw : vec2<f32>, mortar : f32) -> f32 {
  let b = bond(uv, cell);
  let v = 0.84 + 0.30 * hash2(floor(b / cell));
  return v * mix(1.0, mortar, gridLines(b, cell, 0.012, fw));
}

// Procedural graybox albedo multiplier per MATERIAL_PALETTE styleId (uv in world meters).
fn proceduralTint(style : u32, uv : vec2<f32>, fw : vec2<f32>) -> f32 {
  var t = 1.0;
  switch style {
    case 1u: { t = blocks(uv, vec2<f32>(0.80, 0.80), fw, 0.45); }
    case 2u: { t = blocks(uv, vec2<f32>(0.90, 0.45), fw, 0.40) * (0.94 + 0.06 * hash2(floor(uv * 23.0))); }
    case 3u: { t = blocks(uv, vec2<f32>(0.60, 0.45), fw, 0.45); }
    case 4u: {
      let plank = 1.0 - gridLines(uv, vec2<f32>(1000.0, 0.22), 0.008, fw);
      t = (0.86 + 0.14 * sin(uv.x * 23.0 + sin(uv.y * 7.0) * 2.0)) * mix(0.5, 1.0, plank);
    }
    case 5u: {
      let bars = 1.0 - smoothstep(0.18, 0.18 + fw.x / 0.16, abs(fract(uv.x / 0.16) - 0.5));
      let rails = 1.0 - smoothstep(0.035, 0.035 + fw.y, abs(fract(uv.y / 0.55) - 0.5) * 0.55);
      t = mix(0.12, 1.0, max(bars, rails));
    }
    case 6u: {
      let crack = abs(fract(uv.x * 0.9 + 0.35 * sin(uv.y * 9.0) + uv.y * 0.6) - 0.5);
      t = blocks(uv, vec2<f32>(0.60, 0.60), fw, 0.5) * mix(0.35, 1.0, smoothstep(0.012, 0.03 + fw.x, crack));
    }
    case 7u: { t = mix(1.0, 0.5, gridLines(uv, vec2<f32>(0.30, 0.30), 0.01, fw)) * (0.92 + 0.08 * hash2(floor(uv * 41.0))); }
    case 8u: { t = 0.55 + 0.45 * abs(fract(uv.x / 0.2) - 0.5) * 2.0; }
    default: {}
  }
  return t;
}

// Cook-Torrance GGX + Lambert, returns outgoing radiance per unit light radiance (includes N·L).
fn brdf(N : vec3<f32>, V : vec3<f32>, L : vec3<f32>, alb : vec3<f32>, F0 : vec3<f32>, rough : f32, metal : f32) -> vec3<f32> {
  let H = normalize(V + L);
  let NdL = max(dot(N, L), 0.0);
  let NdV = max(dot(N, V), 1e-4);
  let NdH = max(dot(N, H), 0.0);
  let a = max(rough * rough, 0.002);
  let a2 = a * a;
  let dd = NdH * NdH * (a2 - 1.0) + 1.0;
  let Dg = a2 / (PI * dd * dd);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = (NdL / (NdL * (1.0 - k) + k)) * (NdV / (NdV * (1.0 - k) + k));
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
  let spec = Dg * G * F / max(4.0 * NdL * NdV, 1e-4);
  let kd = (vec3<f32>(1.0) - F) * (1.0 - metal);
  return (kd * alb / PI + spec) * NdL;
}

fn aces(x : vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
`;

// pbr_fs is shared verbatim by the static & skinned modules; each declares tAlb/tNrm/tOrm/sampMat
// at its own group-1 bindings. All texture samples & derivatives run in uniform control flow.
const WGSL_PBR_FS = /* wgsl */`
@fragment fn pbr_fs(in : VSOut, @builtin(front_facing) ff : bool) -> @location(0) vec4<f32> {
  let I = instances[in.inst];
  let albT = textureSample(tAlb, sampMat, in.uv).rgb;
  let nrmT = textureSample(tNrm, sampMat, in.uv).xyz * 2.0 - 1.0;
  let ormT = textureSample(tOrm, sampMat, in.uv).rgb;
  let fw = max(fwidth(in.uv), vec2<f32>(1e-4));
  let dp1 = dpdx(in.wPos); let dp2 = dpdy(in.wPos);
  let duv1 = dpdx(in.uv); let duv2 = dpdy(in.uv);

  // Key-light shadow: normal-offset lookup, 5-tap hardware PCF, fades to lit outside the frustum.
  let n0 = normalize(in.wNrm);
  let Ng = select(-n0, n0, ff);
  let lp = U.lightVP * vec4<f32>(in.wPos + Ng * 0.03, 1.0);
  let sc = lp.xyz / lp.w;
  let suv = vec2<f32>(sc.x * 0.5 + 0.5, 0.5 - sc.y * 0.5);
  let zRef = sc.z - U.keyCol.w;
  let ts = U.lightMeta.y;
  let pcf = (textureSampleCompare(tShadow, sampShadow, suv, zRef) * 2.0
    + textureSampleCompare(tShadow, sampShadow, suv + vec2<f32>(-ts, -ts), zRef)
    + textureSampleCompare(tShadow, sampShadow, suv + vec2<f32>( ts, -ts), zRef)
    + textureSampleCompare(tShadow, sampShadow, suv + vec2<f32>(-ts,  ts), zRef)
    + textureSampleCompare(tShadow, sampShadow, suv + vec2<f32>( ts,  ts), zRef)) / 6.0;
  let edge = smoothstep(0.0, 0.03, min(min(suv.x, suv.y), min(1.0 - suv.x, 1.0 - suv.y)));
  let zIn = step(0.0, sc.z) * step(sc.z, 1.0);
  let shadow = mix(1.0, pcf, edge * zIn);

  // Surface: texMix >= 0.5 → textured PBR (sRGB-encoded albedo, screen-space TBN, ORM); else graybox.
  let texSel = step(0.5, I.pbrParam.z);
  let sgn = select(-1.0, 1.0, dot(Ng, cross(dp1, dp2)) >= 0.0);
  let dp2p = cross(dp2, Ng); let dp1p = cross(Ng, dp1);
  let T = (dp2p * duv1.x + dp1p * duv2.x) * sgn;
  let B = (dp2p * duv1.y + dp1p * duv2.y) * sgn;
  let tb2 = max(dot(T, T), dot(B, B));
  let inv = inverseSqrt(max(tb2, 1e-30));
  let Nmap = normalize(T * inv * nrmT.x + B * inv * nrmT.y + Ng * max(nrmT.z, 1e-3));
  let N = normalize(mix(Ng, select(Ng, Nmap, tb2 > 1e-30), texSel));

  let proc = I.baseCol.rgb * proceduralTint(u32(I.pbrParam.w + 0.5), in.uv, fw);
  let alb = mix(proc, I.baseCol.rgb * pow(max(albT, vec3<f32>(1e-4)), vec3<f32>(2.2)), texSel);
  let ao = mix(1.0, ormT.r, texSel);
  let rough = clamp(mix(I.pbrParam.x, ormT.g, texSel), 0.04, 1.0);
  let metal = clamp(mix(I.pbrParam.y, ormT.b, texSel), 0.0, 1.0);
  let F0 = mix(vec3<f32>(0.04), alb, metal);

  let camPos = U.camPosTime.xyz;
  let V = normalize(camPos - in.wPos);
  var col = brdf(N, V, U.keyDirInt.xyz, alb, F0, rough, metal) * U.keyCol.rgb * U.keyDirInt.w * shadow;
  let nL = min(u32(U.lightMeta.x), ${MAX_LIGHTS}u);
  for (var i = 0u; i < nL; i++) {
    let Lt = U.lights[i];
    let Lv = Lt.posRadius.xyz - in.wPos;
    let d2 = max(dot(Lv, Lv), 1e-6);
    let x = sqrt(d2) / Lt.posRadius.w;
    let win = max(1.0 - x * x * x * x, 0.0);
    let att = win * win / (d2 + 0.45);
    col += brdf(N, V, Lv * inverseSqrt(d2), alb, F0, rough, metal) * Lt.colInt.rgb * (Lt.colInt.w * att);
  }
  let hemi = mix(U.ambientGnd.rgb, U.ambientSky.rgb, 0.5 + 0.5 * N.z);
  let NdV = max(dot(N, V), 0.0);
  col += hemi * (alb * (1.0 - metal) + F0 * 0.25) * ao;
  col += U.ambientSky.rgb * pow(1.0 - NdV, 4.0) * 0.6;
  col += I.emissive.rgb;

  // Exponential haze, denser in low pits (chasm mist) and thinner toward the ceiling.
  let hF = exp(-max(in.wPos.z + 1.5, 0.0) * U.ambientGnd.w);
  let haze = 1.0 - exp(-U.ambientSky.w * length(camPos - in.wPos) * hF);
  col = mix(col, U.hazeColExp.rgb, haze);
  return vec4<f32>(pow(aces(col * U.hazeColExp.w), vec3<f32>(1.0 / 2.2)), 1.0);
}
`;

const WGSL_STATIC = WGSL_COMMON + /* wgsl */`
@group(1) @binding(0) var tAlb : texture_2d<f32>;
@group(1) @binding(1) var tNrm : texture_2d<f32>;
@group(1) @binding(2) var tOrm : texture_2d<f32>;
@group(1) @binding(3) var sampMat : sampler;

struct SVIn { @location(0) pos : vec3<f32>, @location(1) nrm : vec3<f32>, @location(2) uv : vec2<f32> };

@vertex fn static_vs(in : SVIn, @builtin(instance_index) ii : u32) -> VSOut {
  return makeVSOut(instances[ii].modelMat, in.pos, in.nrm, in.uv, ii);
}
@vertex fn static_shadow_vs(in : SVIn, @builtin(instance_index) ii : u32) -> @builtin(position) vec4<f32> {
  return U.lightVP * (instances[ii].modelMat * vec4<f32>(in.pos, 1.0));
}
` + WGSL_PBR_FS;

const WGSL_SKIN = WGSL_COMMON + /* wgsl */`
@group(1) @binding(0) var<storage, read> boneMats : array<mat4x4<f32>>;
@group(1) @binding(1) var tAlb : texture_2d<f32>;
@group(1) @binding(2) var tNrm : texture_2d<f32>;
@group(1) @binding(3) var tOrm : texture_2d<f32>;
@group(1) @binding(4) var sampMat : sampler;

struct KVIn {
  @location(0) pos : vec3<f32>, @location(1) nrm : vec3<f32>, @location(2) uv : vec2<f32>,
  @location(3) jnts : vec4<u32>, @location(4) wgts : vec4<f32>,
};

fn skinWorld(in : KVIn, ii : u32) -> mat4x4<f32> {
  let last = max(arrayLength(&boneMats), 1u) - 1u;
  let w = in.wgts / max(in.wgts.x + in.wgts.y + in.wgts.z + in.wgts.w, 1e-4);
  let M = boneMats[min(in.jnts.x, last)] * w.x + boneMats[min(in.jnts.y, last)] * w.y
        + boneMats[min(in.jnts.z, last)] * w.z + boneMats[min(in.jnts.w, last)] * w.w;
  return instances[ii].modelMat * M;
}

@vertex fn skin_vs(in : KVIn, @builtin(instance_index) ii : u32) -> VSOut {
  return makeVSOut(skinWorld(in, ii), in.pos, in.nrm, in.uv, ii);
}
@vertex fn skin_shadow_vs(in : KVIn, @builtin(instance_index) ii : u32) -> @builtin(position) vec4<f32> {
  return U.lightVP * (skinWorld(in, ii) * vec4<f32>(in.pos, 1.0));
}
` + WGSL_PBR_FS;

// ───────────────────────────── WebGPU renderer ─────────────────────────────

// Classic dungeon mood: cool angled key (ceiling-safe, §4.2), cool hemisphere fill, low cool haze.
const KEY_DIR = (() => { const v = [0.22, -0.78, 0.58], l = Math.hypot(...v); return Object.freeze(v.map((c) => c / l)); })();
const LIGHTING = Object.freeze({
  keyIntensity: 1.1, keyColor: [0.55, 0.63, 0.82], shadowBias: 0.0015,
  ambientSky: [0.060, 0.075, 0.110], ambientGnd: [0.035, 0.030, 0.028],
  hazeDensity: 0.035, hazeHeightFalloff: 0.35, hazeColor: [0.045, 0.055, 0.080], exposure: 1.5,
});
const TORCH_FLAME_GLOW = 3.0;
const COMPRESSION_FEATURES = ['texture-compression-bc', 'texture-compression-astc', 'texture-compression-etc2'];

const torchFlicker = (i, t) =>
  1.0 + 0.08 * Math.sin(t * 7.3 + i * 2.1) + 0.05 * Math.sin(t * 17.1 + i * 4.7) + 0.03 * Math.cos(t * 29.3 + i * 1.3);

// det of the upper-left 3x3 of a column-major mat4: dot(c0, c1 × c2). < 0 means the transform mirrors.
const mat3Det = (m) =>
  m[0] * (m[5] * m[10] - m[6] * m[9]) + m[1] * (m[6] * m[8] - m[4] * m[10]) + m[2] * (m[4] * m[9] - m[5] * m[8]);

const setTranslation = (m, dx, dy, dz) => { m.set(IDENTITY); m[12] = dx; m[13] = dy; m[14] = dz; return m; };

/**
 * Creates the WebGPU renderer. See T4_plan §1.2 for the returned API.
 * Throws if WebGPU is unavailable or pipeline creation fails validation.
 */
export async function createRenderer3D({
  canvas,
  priors,
  clearColor = [0.03, 0.03, 0.04, 1.0],
  msaa = 4,
  shadowSize = 1024,
  ktx2ManifestUrl = null,
  onError = null,
}) {
  if (!canvas) throw new Error('renderer_3d: canvas is required');
  if (!priors) throw new Error('renderer_3d: priors is required');
  if (!globalThis.navigator?.gpu) throw new Error('renderer_3d: WebGPU is not available');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('renderer_3d: no WebGPU adapter');
  const device = await adapter.requestDevice({
    requiredFeatures: COMPRESSION_FEATURES.filter((f) => adapter.features.has(f)),
  });

  let destroyed = false;
  const onUncaptured = (ev) => {
    console.error('[renderer_3d] WebGPU error:', ev.error?.message ?? ev.error);
    onError?.(ev.error);
  };
  device.addEventListener('uncapturederror', onUncaptured);
  device.lost.then((info) => {
    if (!destroyed) console.warn(`[renderer_3d] WebGPU device lost (${info.reason}): ${info.message}`);
  });

  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });
  msaa = msaa > 1 ? 4 : 1;

  const BU = GPUBufferUsage, TU = GPUTextureUsage, VIS_V = GPUShaderStage.VERTEX, VIS_F = GPUShaderStage.FRAGMENT;
  let ktx2Loader = null;

  // Single teardown path (destroy() and init failure). Destroying the device we own frees every buffer,
  // texture and pipeline; `teardown` rejects any load still awaiting work that will never finish.
  let rejectTeardown;
  const teardown = new Promise((_, reject) => { rejectTeardown = reject; });
  teardown.catch(() => {});
  const untilTeardown = (promise) => Promise.race([promise, teardown]);
  function release() {
    destroyed = true;
    rejectTeardown(new Error('renderer_3d: destroyed'));
    ktx2Loader?.terminate();
    context.unconfigure();
    device.removeEventListener('uncapturederror', onUncaptured);
    device.destroy();
  }

  function makeBuffer(data, usage) {
    if (destroyed) throw new Error('renderer_3d: destroyed');
    const buf = device.createBuffer({ size: data.byteLength, usage: usage | BU.COPY_DST });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
  }
  const uploadMesh = (vertices, indices) =>
    ({ vb: makeBuffer(vertices, BU.VERTEX), ib: makeBuffer(indices, BU.INDEX), nIdx: indices.length });

  function solidTexture(rgba) {
    const tex = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: TU.TEXTURE_BINDING | TU.COPY_DST });
    device.queue.writeTexture({ texture: tex }, new Uint8Array(rgba), { bytesPerRow: 4 }, [1, 1]);
    return tex;
  }

  // Init failures release the device we own and reject createRenderer3D with a descriptive error.
  function failInit(msg) {
    release();
    throw new Error(`renderer_3d: ${msg}`);
  }
  async function compile(code, label) {
    const module = device.createShaderModule({ code, label });
    const errs = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
    if (errs.length) failInit(`${label} WGSL errors:\n${errs.map((m) => `  ${m.lineNum}:${m.linePos} ${m.message}`).join('\n')}`);
    return module;
  }
  const [staticMod, skinMod] = await Promise.all([compile(WGSL_STATIC, 'renderer_3d.static'), compile(WGSL_SKIN, 'renderer_3d.skin')]);

  device.pushErrorScope('validation');

  // ── Static resources
  const sceneUBO = device.createBuffer({ size: SCENE_UBO_BYTES, usage: BU.UNIFORM | BU.COPY_DST });
  const instanceBuf = device.createBuffer({ size: MAX_INSTANCES * INSTANCE_STRIDE_BYTES, usage: BU.STORAGE | BU.COPY_DST });
  const boneInit = new Float32Array(MAX_BONES * 16);
  for (let b = 0; b < MAX_BONES; b++) boneInit.set(IDENTITY, b * 16);
  const boneBuf = makeBuffer(boneInit, BU.STORAGE);

  const shadowTex = device.createTexture({ size: [shadowSize, shadowSize], format: 'depth32float', usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
  const shadowView = shadowTex.createView();
  const shadowSampler = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
  const matSampler = device.createSampler({
    addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8,
  });
  const fallback = {
    alb: solidTexture([255, 255, 255, 255]).createView(),
    nrm: solidTexture([128, 128, 255, 255]).createView(),
    orm: solidTexture([255, 204, 0, 255]).createView(),    // ao 1, roughness 0.8, metallic 0
  };

  const graybox = buildPriorsGraybox(priors);
  const grayMesh = uploadMesh(graybox.vertices, graybox.indices);
  const unitBox = buildUnitBoxMesh();
  const boxMesh = uploadMesh(unitBox.vertices, unitBox.indices);

  // ── Bind group layouts
  const shadowSceneBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_V, buffer: { type: 'uniform' } },
    { binding: 1, visibility: VIS_V, buffer: { type: 'read-only-storage' } },
  ] });
  const mainSceneBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_V | VIS_F, buffer: { type: 'uniform' } },
    { binding: 1, visibility: VIS_V | VIS_F, buffer: { type: 'read-only-storage' } },
    { binding: 2, visibility: VIS_F, texture: { sampleType: 'depth' } },
    { binding: 3, visibility: VIS_F, sampler: { type: 'comparison' } },
  ] });
  const texEntries = (first) => [0, 1, 2].map((i) => ({ binding: first + i, visibility: VIS_F, texture: { sampleType: 'float' } }))
    .concat({ binding: first + 3, visibility: VIS_F, sampler: { type: 'filtering' } });
  const materialBGL = device.createBindGroupLayout({ entries: texEntries(0) });
  const skinBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_V, buffer: { type: 'read-only-storage' } }, ...texEntries(1),
  ] });

  const shadowSceneBG = device.createBindGroup({ layout: shadowSceneBGL, entries: [
    { binding: 0, resource: { buffer: sceneUBO } }, { binding: 1, resource: { buffer: instanceBuf } },
  ] });
  const mainSceneBG = device.createBindGroup({ layout: mainSceneBGL, entries: [
    { binding: 0, resource: { buffer: sceneUBO } }, { binding: 1, resource: { buffer: instanceBuf } },
    { binding: 2, resource: shadowView }, { binding: 3, resource: shadowSampler },
  ] });

  // Material views are remembered per bind group so setCharacterMesh can rebuild them for skinBGL.
  const materialViews = new WeakMap();
  function makeMaterialBG(views) {
    const bg = device.createBindGroup({ layout: materialBGL, entries: [
      { binding: 0, resource: views.alb }, { binding: 1, resource: views.nrm },
      { binding: 2, resource: views.orm }, { binding: 3, resource: matSampler },
    ] });
    materialViews.set(bg, views);
    return bg;
  }
  const makeSkinBG = (views) => device.createBindGroup({ layout: skinBGL, entries: [
    { binding: 0, resource: { buffer: boneBuf } }, { binding: 1, resource: views.alb },
    { binding: 2, resource: views.nrm }, { binding: 3, resource: views.orm }, { binding: 4, resource: matSampler },
  ] });
  const defaultMatBG = makeMaterialBG(fallback);
  const defaultSkinBG = makeSkinBG(fallback);

  // ── Pipelines
  const attr = (shaderLocation, offset, fmt) => ({ shaderLocation, offset, format: fmt });
  const staticVBL = [{ arrayStride: HMESH_STRIDE, attributes: [
    attr(0, 0, 'float32x3'), attr(1, 12, 'float32x3'), attr(2, 24, 'float32x2'), attr(3, 32, 'float32x4'),
  ] }];
  const skinVBL = [{ arrayStride: HSKIN_STRIDE, attributes: [
    attr(0, 0, 'float32x3'), attr(1, 12, 'float32x3'), attr(2, 24, 'float32x2'), attr(3, 32, 'uint8x4'), attr(4, 36, 'unorm8x4'),
  ] }];
  const shadowDepth = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5 };
  const mainDepth = { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' };
  const shadowPipe = (module, entryPoint, buffers, bgls, cullMode) => device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: bgls }),
    vertex: { module, entryPoint, buffers },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode },
    depthStencil: shadowDepth,
  });
  const mainPipe = (module, entryPoint, buffers, bgls, cullMode) => device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: bgls }),
    vertex: { module, entryPoint, buffers },
    fragment: { module, entryPoint: 'pbr_fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode },
    depthStencil: mainDepth,
    multisample: { count: msaa },
  });
  const staticShadowPipe = shadowPipe(staticMod, 'static_shadow_vs', staticVBL, [shadowSceneBGL], 'back');
  const skinShadowPipe = shadowPipe(skinMod, 'skin_shadow_vs', skinVBL, [shadowSceneBGL, skinBGL], 'none');
  const staticMainPipe = mainPipe(staticMod, 'static_vs', staticVBL, [mainSceneBGL, materialBGL], 'back');
  const skinMainPipe = mainPipe(skinMod, 'skin_vs', skinVBL, [mainSceneBGL, skinBGL], 'none');

  const initErr = await device.popErrorScope();
  if (initErr) failInit(`init validation failed: ${initErr.message}`);

  if (ktx2ManifestUrl) {
    const at = ktx2ManifestUrl.indexOf('scenes/');
    ktx2Loader = await createKtx2Loader(device, { manifestUrl: ktx2ManifestUrl, basePrefix: at > 0 ? ktx2ManifestUrl.slice(0, at) : '' });
  }

  // ── Per-frame CPU state (allocated once: zero-GC render loop)
  const uboF32 = new Float32Array(SCENE_UBO_FLOATS);
  const instF32 = new Float32Array(MAX_INSTANCES * INSTANCE_FLOATS);
  const shadowVP = new Float32Array(16);
  let shadowRoomId = null;

  const solidParams = graybox.solids.map((s) => {
    const m = MATERIAL_PALETTE[s.material] ?? MATERIAL_PALETTE.default;
    return { modelMat: new Float32Array(16), baseColor: m.baseColor, roughness: m.roughness, metallic: m.metallic, texMix: 0, styleId: m.styleId, emissive: ZERO3 };
  });
  const torches = priors.torches ?? [];
  if (torches.length > MAX_LIGHTS) console.warn(`[renderer_3d] ${torches.length} torches; only the first ${MAX_LIGHTS} emit light`);
  const lights = torches.slice(0, MAX_LIGHTS).map(() => ({ pos: ZERO3, radius: 0, color: ZERO3, intensity: 0 }));
  const flameGlow = [0, 0, 0];
  const IRON = MATERIAL_PALETTE.iron_spikes;
  const torchParams = { modelMat: new Float32Array(16), baseColor: IRON.baseColor, roughness: IRON.roughness, metallic: IRON.metallic, emissive: ZERO3 };
  const flameParams = { modelMat: new Float32Array(16), baseColor: [1.0, 0.62, 0.24], roughness: 1, metallic: 0, emissive: flameGlow };
  const meshParams = { modelMat: new Float32Array(16), baseColor: ZERO3, roughness: 0.8, metallic: 0, texMix: 0, styleId: 0 };
  const dummyParts = [];
  const sceneParams = {
    ...LIGHTING, viewProj: null, lightVP: shadowVP, camPos: null, simTime: 0, keyDir: KEY_DIR,
    shadowTexelSize: 1 / shadowSize, lights,
  };
  const WHITE = [1, 1, 1];

  // Draw list: { vb, ib, firstIndex, indexCount, firstInstance, instanceCount, cast, bg }.
  const draws = [];
  let drawCount = 0, instanceCount = 0, drawCalls = 0, overflowWarned = false;
  function allocSlots(n) {
    if (instanceCount + n > MAX_INSTANCES) {
      if (!overflowWarned) { overflowWarned = true; console.warn(`[renderer_3d] instance capacity ${MAX_INSTANCES} exceeded; extra objects skipped`); }
      return -1;
    }
    instanceCount += n;
    return instanceCount - n;
  }
  function pushDraw(mesh, firstIndex, indexCount, firstInstance, instanceCountN, cast, bg) {
    if (drawCount === draws.length) draws.push({});
    const d = draws[drawCount++];
    d.vb = mesh.vb; d.ib = mesh.ib; d.firstIndex = firstIndex; d.indexCount = indexCount;
    d.firstInstance = firstInstance; d.instanceCount = instanceCountN; d.cast = cast; d.bg = bg;
  }

  let roomMeshes = [];
  let grayboxVisible = true;
  let character = null, characterSkinBG = defaultSkinBG;
  let width = 0, height = 0, depthTex = null, msaaTex = null, depthView = null, msaaView = null;

  const colorAttachment = {
    view: null, resolveTarget: undefined, loadOp: 'clear', storeOp: msaa > 1 ? 'discard' : 'store',
    clearValue: { r: clearColor[0], g: clearColor[1], b: clearColor[2], a: clearColor[3] ?? 1 },
  };
  const mainPassDesc = {
    colorAttachments: [colorAttachment],
    depthStencilAttachment: { view: null, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  };
  const shadowPassDesc = {
    colorAttachments: [],
    depthStencilAttachment: { view: shadowView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  };

  function resize(w, h) {
    if (destroyed) return;
    const maxDim = device.limits.maxTextureDimension2D;
    w = Math.min(Math.max(1, Math.floor(w) || 1), maxDim);
    h = Math.min(Math.max(1, Math.floor(h) || 1), maxDim);
    if (canvas.width !== w) canvas.width = w;   // restore even when attachments are reused (e.g. width set to 0)
    if (canvas.height !== h) canvas.height = h;
    if (w === width && h === height && depthTex) return;
    width = w; height = h;
    depthTex?.destroy(); msaaTex?.destroy();
    depthTex = device.createTexture({ size: [w, h], format: 'depth24plus', sampleCount: msaa, usage: TU.RENDER_ATTACHMENT });
    depthView = depthTex.createView();
    msaaTex = msaa > 1 ? device.createTexture({ size: [w, h], format, sampleCount: msaa, usage: TU.RENDER_ATTACHMENT }) : null;
    msaaView = msaaTex?.createView() ?? null;
    mainPassDesc.depthStencilAttachment.view = depthView;
  }
  resize(canvas.width, canvas.height);

  function drawList(pass, castOnly) {
    let vb = null, ib = null, bg = null;
    for (let i = 0; i < drawCount; i++) {
      const d = draws[i];
      if (castOnly && !d.cast) continue;
      if (d.vb !== vb) { vb = d.vb; pass.setVertexBuffer(0, vb); }
      if (d.ib !== ib) { ib = d.ib; pass.setIndexBuffer(ib, 'uint32'); }
      if (!castOnly && d.bg !== bg) { bg = d.bg; pass.setBindGroup(1, bg); }
      pass.drawIndexed(d.indexCount, d.instanceCount, d.firstIndex, 0, d.firstInstance);
      drawCalls++;
    }
  }

  function drawCharacter(pass, pipe, slot) {
    pass.setPipeline(pipe);
    pass.setBindGroup(1, characterSkinBG);
    pass.setVertexBuffer(0, character.vb);
    pass.setIndexBuffer(character.ib, 'uint32');
    pass.drawIndexed(character.nIdx, 1, 0, 0, slot);
    drawCalls++;
  }

  function render({ cameraState, playerPose = null, dynamicSolids = null, skinMatrices = null, simTime = 0 } = {}) {
    if (destroyed) return;
    if (!cameraState) throw new Error('renderer_3d: render() requires cameraState');
    if (character && skinMatrices && skinMatrices.length < character.nBones * 16) {
      throw new Error(`renderer_3d: skinMatrices holds ${Math.floor(skinMatrices.length / 16)} matrices; character needs ${character.nBones}`);
    }
    if (canvas.width !== width || canvas.height !== height) resize(canvas.width, canvas.height);
    const hideCutaway = cameraState.cutawayFrontWall === true;

    const roomId = cameraState.roomId ?? playerPose?.roomId ?? priors.spawn.roomId;
    if (roomId !== shadowRoomId) {
      const room = priors.rooms.find((r) => r.id === roomId) ?? priors.rooms[0];
      computeRoomShadowVP(room.bounds, KEY_DIR, shadowVP);
      shadowRoomId = roomId;
    }

    drawCount = 0; instanceCount = 0; drawCalls = 0;

    // Graybox solids: one translation instance each; cutaway solids never cast and hide behind the 2D camera.
    if (grayboxVisible) {
      for (let i = 0; i < graybox.solids.length; i++) {
        const s = graybox.solids[i];
        const ov = dynamicSolids?.[s.id];
        if (ov?.hidden === true || (s.cutaway && hideCutaway)) continue;
        const slot = allocSlots(1);
        if (slot < 0) break;
        const p = solidParams[i];
        setTranslation(p.modelMat, ov?.dx || 0, ov?.dy || 0, ov?.dz || 0);
        packInstance(instF32, slot, p);
        pushDraw(grayMesh, s.firstIndex, s.indexCount, slot, 1, !s.cutaway, defaultMatBG);
      }
    }

    // Loaded .hmesh room meshes (optionally riding a dynamic solid's offset).
    for (let i = 0; i < roomMeshes.length; i++) {
      const e = roomMeshes[i];
      const ov = e.solidId ? dynamicSolids?.[e.solidId] : null;
      if (ov?.hidden === true || (e.cutaway && hideCutaway)) continue;
      const slot = allocSlots(1);
      if (slot < 0) break;
      const textured = !!e.materialBG, m = MATERIAL_PALETTE.default;
      meshParams.modelMat.set(e.modelMat ?? IDENTITY);
      meshParams.modelMat[12] += ov?.dx || 0; meshParams.modelMat[13] += ov?.dy || 0; meshParams.modelMat[14] += ov?.dz || 0;
      meshParams.baseColor = textured ? WHITE : m.baseColor;
      meshParams.roughness = m.roughness; meshParams.metallic = m.metallic; meshParams.texMix = textured ? 1 : 0;
      packInstance(instF32, slot, meshParams);
      pushDraw(e.mesh, 0, e.mesh.nIdx, slot, 1, !e.cutaway, e.materialBG ?? defaultMatBG);
    }

    // Torches: point lights + iron sconce (casts) + flickering emissive flame (no shadow).
    for (let i = 0; i < lights.length; i++) {
      const t = torches[i], L = lights[i];
      L.pos = t.pos; L.radius = t.radius; L.color = t.color; L.intensity = t.intensity * torchFlicker(i, simTime);
    }
    const nT = torches.length;
    const sconce0 = nT ? allocSlots(nT) : -1;
    if (sconce0 >= 0) {
      for (let i = 0; i < nT; i++) {
        const p = torches[i].pos;
        boxMatrix(torchParams.modelMat, p[0], p[1] + 0.13, p[2] - 0.16, 0.10, 0.36, 0.12);
        packInstance(instF32, sconce0 + i, torchParams);
      }
      pushDraw(boxMesh, 0, BOX_INDICES, sconce0, nT, true, defaultMatBG);
    }
    const flame0 = nT ? allocSlots(nT) : -1;
    if (flame0 >= 0) {
      for (let i = 0; i < nT; i++) {
        const t = torches[i], p = t.pos, fl = torchFlicker(i, simTime);
        boxMatrix(flameParams.modelMat, p[0], p[1], p[2], 0.12, 0.12, 0.22 * fl);
        for (let c = 0; c < 3; c++) flameGlow[c] = t.color[c] * TORCH_FLAME_GLOW * fl;
        packInstance(instF32, flame0 + i, flameParams);
      }
      pushDraw(boxMesh, 0, BOX_INDICES, flame0, nT, false, defaultMatBG);
    }

    // Player: skinned .hskin when both mesh and palette are present, else the articulated dummy.
    let charSlot = -1;
    if (character && skinMatrices) {
      charSlot = allocSlots(1);
      if (charSlot >= 0) {
        device.queue.writeBuffer(boneBuf, 0, skinMatrices, 0, character.nBones * 16);
        meshParams.modelMat.set(IDENTITY);
        meshParams.baseColor = character.textured ? WHITE : MATERIAL_PALETTE.default.baseColor;
        meshParams.roughness = 0.7; meshParams.metallic = 0; meshParams.texMix = character.textured ? 1 : 0;
        packInstance(instF32, charSlot, meshParams);
      }
    } else if (playerPose) {
      const parts = buildDummyParts(playerPose, simTime, dummyParts);
      const p0 = allocSlots(parts.length);
      if (p0 >= 0) {
        for (let i = 0; i < parts.length; i++) packInstance(instF32, p0 + i, parts[i]);
        pushDraw(boxMesh, 0, BOX_INDICES, p0, DUMMY_BODY_PARTS, true, defaultMatBG);
        const nMarkers = parts.length - DUMMY_BODY_PARTS;
        if (nMarkers > 0) pushDraw(boxMesh, 0, BOX_INDICES, p0 + DUMMY_BODY_PARTS, nMarkers, false, defaultMatBG);
      }
    }

    sceneParams.viewProj = cameraState.viewProj;
    sceneParams.camPos = cameraState.eye;
    sceneParams.simTime = simTime;
    packSceneUBO(uboF32, sceneParams);
    device.queue.writeBuffer(sceneUBO, 0, uboF32);
    if (instanceCount > 0) device.queue.writeBuffer(instanceBuf, 0, instF32, 0, instanceCount * INSTANCE_FLOATS);

    const enc = device.createCommandEncoder();
    const sp = enc.beginRenderPass(shadowPassDesc);
    sp.setPipeline(staticShadowPipe);
    sp.setBindGroup(0, shadowSceneBG);
    drawList(sp, true);
    if (charSlot >= 0) drawCharacter(sp, skinShadowPipe, charSlot);
    sp.end();

    const swap = context.getCurrentTexture().createView();
    colorAttachment.view = msaa > 1 ? msaaView : swap;
    colorAttachment.resolveTarget = msaa > 1 ? swap : undefined;
    const mp = enc.beginRenderPass(mainPassDesc);
    mp.setPipeline(staticMainPipe);
    mp.setBindGroup(0, mainSceneBG);
    drawList(mp, false);
    if (charSlot >= 0) drawCharacter(mp, skinMainPipe, charSlot);
    mp.end();
    device.queue.submit([enc.finish()]);
  }

  async function fetchBuffer(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`renderer_3d: HTTP ${res.status} loading ${url}`);
    return res.arrayBuffer();
  }

  async function loadTexture(url, fallbackView) {
    if (!url) return fallbackView;
    let tex = ktx2Loader ? await ktx2Loader.tryLoadTex2D(url) : null;
    if (!tex) {
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const bmp = await createImageBitmap(await res.blob());
        tex = device.createTexture({
          size: [bmp.width, bmp.height], format: 'rgba8unorm',
          usage: TU.TEXTURE_BINDING | TU.COPY_DST | TU.RENDER_ATTACHMENT,
        });
        device.queue.copyExternalImageToTexture({ source: bmp }, { texture: tex }, [bmp.width, bmp.height]);
        bmp.close();
      } catch (e) {
        console.warn(`[renderer_3d] texture ${url} unavailable (${e.message}); using 1x1 fallback`);
        return fallbackView;
      }
    }
    if (destroyed) { tex.destroy(); throw new Error('renderer_3d: destroyed'); }
    return tex.createView();
  }

  return {
    device,
    format,
    resize,
    render,

    destroy() {
      if (!destroyed) release();
    },

    async loadHMesh(url) {
      const { nv, nt, vertices, indices } = parseHMeshBuffer(await fetchBuffer(url));
      return { ...uploadMesh(vertices, indices), nv, nt };
    },

    async loadHSkin(url) {
      const { nv, nt, nBones, vertices, indices } = parseHSkinBuffer(await fetchBuffer(url));
      return { ...uploadMesh(vertices, indices), nv, nt, nBones };
    },

    async loadPBRMaterial({ albedoUrl = null, normalUrl = null, ormUrl = null } = {}) {
      const [alb, nrm, orm] = await untilTeardown(Promise.all([
        loadTexture(albedoUrl, fallback.alb), loadTexture(normalUrl, fallback.nrm), loadTexture(ormUrl, fallback.orm),
      ]));
      return makeMaterialBG({ alb, nrm, orm });
    },

    // entries: [{ mesh, materialBG?, roomId?, cutaway?, solidId?, modelMat? }]; null reverts to graybox.
    setRoomMeshes(entries) {
      if (!entries) { roomMeshes = []; grayboxVisible = true; return; }
      for (const e of entries) {
        if (!e?.mesh?.vb || !e.mesh.ib) throw new Error('renderer_3d: setRoomMeshes entry needs a loaded mesh');
        // Static pipelines cull CCW back faces; a reflection would flip winding, so bake mirroring into the asset.
        if (e.modelMat && !(mat3Det(e.modelMat) >= 0)) throw new Error('renderer_3d: setRoomMeshes modelMat must not mirror (det < 0); bake reflections into the asset');
      }
      // Snapshot entries + matrices so later caller mutations (or a rejected resubmission) can't alter the draw.
      roomMeshes = entries.map((e) => ({ ...e, modelMat: e.modelMat ? Float32Array.from(e.modelMat) : null }));
    },

    // hskin from loadHSkin; materialBG from loadPBRMaterial. null reverts to the articulated dummy.
    setCharacterMesh(hskin, materialBG = null) {
      if (!hskin) { character = null; characterSkinBG = defaultSkinBG; return; }
      checkBoneCount(hskin.nBones, 'renderer_3d: setCharacterMesh');
      const views = materialBG ? materialViews.get(materialBG) : null;
      if (materialBG && !views) throw new Error('renderer_3d: setCharacterMesh materialBG must come from loadPBRMaterial');
      character = { ...hskin, textured: !!views };
      characterSkinBG = views ? makeSkinBG(views) : defaultSkinBG;
    },

    setGrayboxVisible(visible) { grayboxVisible = !!visible; },

    getStats() {
      return { drawCalls, instanceCount, msaa, width, height, mode: roomMeshes.length > 0 ? 'hmesh' : 'graybox' };
    },
  };
}

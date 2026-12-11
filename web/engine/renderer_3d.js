// web/engine/renderer_3d.js — lean WebGPU renderer for game scenes built on scene_priors.json.
//
// Two halves (see wiki/game_engine.md, .dagr/briefs/T4_plan.md and .dagr/briefs/V2_plan.md):
//   (A) Pure-JS builders & packers (binary parsers, graybox/unit-box meshes, UBO/instance packing,
//       shadow VP, plate projection & manifest parsing, tone curves, articulated dummy, cinema foreground
//       frame & moonlight shafts). Zero DOM/WebGPU deps, unit-tested in Node 20+.
//   (B) createRenderer3D(): WebGPU device and one HDR frame graph per render():
//         key shadow → dynamic-only shadow → plate depth (on room change) →
//         main pass (4× MSAA rgba16float: tilt_3d foreground frame, static PBR + camera-projected NB3
//         plates, skinned Prince, moonlight shafts, smoke, fire, dust) → half-res bloom (bright, blur H,
//         blur V) → ACES composite + lens vignette + 35mm film grain into the swapchain.
//       Every GPU object is created at init, resize() or setRoomPlates(); render() only writes buffers
//       and encodes passes (zero GPU object creation, zero JS heap allocation of its own).
//
// Frame: right-handed Z-up meters. Matrices are column-major Float32Array(16), WebGPU NDC z ∈ [0, 1].
// Every mesh (graybox, unit box, Blender .hmesh) uses the 48-byte .hmesh vertex layout, so all
// static geometry runs through ONE pipeline.

import { mat4LookAt, mat4Mul, mat4OrthoZO, mat4PerspectiveZO } from './camera_rig.js';
import { createKtx2Loader } from '../ktx2_loader.js';

export const HMESH_STRIDE = 48;  // bytes: pos(3f), nrm(3f), uv(2f), extra(4f)
export const HSKIN_STRIDE = 40;  // bytes: pos(3f), nrm(3f), uv(2f), jnts(u8x4), wgts(unorm8x4)
export const MAX_LIGHTS = 8;
export const MAX_BONES = 64;
export const MAX_INSTANCES = 256;
export const SCENE_UBO_BYTES = 496;       // 124 float32s
export const INSTANCE_STRIDE_BYTES = 112; // 28 float32s
export const PLATE_UBO_BYTES = 192;       // 48 float32s (PlateUBO, V2)
export const VFX_UBO_BYTES = 96;          // 24 float32s (VfxUBO: billboard basis, torch flicker, dust box)
export const POST_UBO_BYTES = 48;         // 12 float32s (PostUBO: bloom / grade / grain)
export const DUST_MOTES = 120;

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
const PLATE_UBO_FLOATS = PLATE_UBO_BYTES / 4;    // 48
const VFX_UBO_FLOATS = VFX_UBO_BYTES / 4;        // 24
const POST_UBO_FLOATS = POST_UBO_BYTES / 4;      // 12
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
 * heroFootZ / heroFootAO (lightMeta.zw): the grounded Prince's feet height (m) and foot-occlusion strength.
 */
export function packSceneUBO(outF32, {
  viewProj, lightVP, camPos = ZERO3, simTime = 0,
  keyDir = ZERO3, keyIntensity = 0, keyColor = ZERO3, shadowBias = 0,
  ambientSky = ZERO3, hazeDensity = 0, ambientGnd = ZERO3, hazeHeightFalloff = 0,
  hazeColor = ZERO3, exposure = 1, shadowTexelSize = 0, heroFootZ = 0, heroFootAO = 0, lights = [],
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
  outF32[56] = n; outF32[57] = shadowTexelSize; outF32[58] = heroFootZ; outF32[59] = heroFootAO;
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

/**
 * Writes one 112-byte InstanceData record (T4_plan §3.2) at `slotIdx`. `plateMix` (emissive.w) is 1 for
 * static room surfaces that may show the active room's camera-projected plate, 0 for everything else.
 */
export function packInstance(outF32, slotIdx, {
  modelMat, baseColor, alpha = 1, roughness = 0.8, metallic = 0, texMix = 0, styleId = 0, emissive = ZERO3, plateMix = 0,
}) {
  const o = slotIdx * INSTANCE_FLOATS;
  outF32.set(modelMat, o);
  put3(outF32, o + 16, baseColor); outF32[o + 19] = alpha;
  outF32[o + 20] = roughness; outF32[o + 21] = metallic; outF32[o + 22] = texMix; outF32[o + 23] = styleId;
  put3(outF32, o + 24, emissive); outF32[o + 27] = plateMix;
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

// ───────────────────────────── Tone curves (mirrored in WGSL) ─────────────────────────────

const clamp01 = (x) => Math.min(1, Math.max(0, x));
// invAces is exact below ACES_INV_KNEE; above it a linear shoulder keeps torch highlights > 1 (bloom).
const ACES_INV_KNEE = 0.94, ACES_INV_SLOPE = 18.0;

/** IEC 61966-2-1 sRGB decode of one channel in [0, 1]. */
export const srgbToLinear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
/** IEC 61966-2-1 sRGB encode of one channel (clamped to [0, 1]). */
export function linearToSrgb(x) {
  const c = clamp01(x);
  return c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055;
}
/** Narkowicz ACES filmic fit, clamped to [0, 1]. */
export const acesFilm = (x) => clamp01((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
/** Analytic inverse of acesFilm for y ∈ [0, ACES_INV_KNEE], plus a linear shoulder above it. */
export function invAcesFilm(yIn) {
  const y = Math.min(Math.max(yIn, 0), ACES_INV_KNEE);
  const a = Math.max(2.51 - 2.43 * y, 1e-4), b = 0.03 - 0.59 * y, c = -0.14 * y;
  return (-b + Math.sqrt(Math.max(b * b - 4 * a * c, 0))) / (2 * a) + Math.max(yIn - ACES_INV_KNEE, 0) * ACES_INV_SLOPE;
}

/**
 * Bilinear-optimised 1D Gaussian: 2·radius + 1 taps folded into 1 + ceil(radius / 2) texture fetches.
 * Returns { offsets, weights } (texels from the centre); weights[0] + 2·Σ weights[1..] = 1.
 */
export function computeBlurTaps(radius = 6, sigma = 3.0) {
  const w = [];
  for (let i = 0; i <= radius; i++) w.push(Math.exp(-(i * i) / (2 * sigma * sigma)));
  let sum = w[0];
  for (let i = 1; i <= radius; i++) sum += 2 * w[i];
  const offsets = [0], weights = [w[0] / sum];
  for (let i = 1; i <= radius; i += 2) {
    const a = w[i] / sum, b = i + 1 <= radius ? w[i + 1] / sum : 0;
    weights.push(a + b);
    offsets.push((i * a + (i + 1) * b) / (a + b));
  }
  return { offsets, weights };
}

// ───────────────────────────── Torches & camera-projected plates ─────────────────────────────

/** Per-torch light flicker around 1.0 (≈ ±16 %), shared by point lights, fire VFX and plate torch layers. */
export const torchFlicker = (i, t) =>
  1.0 + 0.08 * Math.sin(t * 7.3 + i * 2.1) + 0.05 * Math.sin(t * 17.1 + i * 4.7) + 0.03 * Math.cos(t * 29.3 + i * 1.3);

/**
 * Mean torchFlicker of the torches in `roomId` (1.0 if the room has none), so a room plate's baked
 * torch layer flickers in lockstep with the live point lights and flames. Index i is the torch's
 * position in priors.torches, exactly as the renderer feeds torchFlicker.
 */
export function computeRoomFlicker(torches, roomId, simTime) {
  let sum = 0, n = 0;
  for (let i = 0; i < torches.length; i++) {
    if (torches[i].roomId === roomId) { sum += torchFlicker(i, simTime); n++; }
  }
  return n > 0 ? sum / n : 1.0;
}

const WORLD_UP = Object.freeze([0, 0, 1]);
const DEG = Math.PI / 180;
export const PLATE_DEFAULT_ASPECT = 16 / 9;

/**
 * Calibrated reference camera of a room plate (matches camera_rig.js room_2d at the plate aspect).
 * cam2d: { pos | eye, target, fovDeg }. Returns { viewProj, eye, right, up, fwd } in world space.
 */
export function computePlateProjection(cam2d, aspect = PLATE_DEFAULT_ASPECT, near = 0.1, far = 120.0) {
  const eye = [...(cam2d.eye ?? cam2d.pos)], target = cam2d.target;
  const view = mat4LookAt(eye, target, WORLD_UP);
  const proj = mat4PerspectiveZO(cam2d.fovDeg * DEG, aspect, near, far);
  // mat4LookAt rows: right (s), up (u), -forward.
  return {
    viewProj: mat4Mul(proj, view),
    eye,
    right: [view[0], view[4], view[8]],
    up: [view[1], view[5], view[9]],
    fwd: [-view[2], -view[6], -view[10]],
  };
}

const isMat16 = (m) => (Array.isArray(m) || ArrayBuffer.isView(m)) && m.length === 16 && Array.prototype.every.call(m, Number.isFinite);
const isVec3 = (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
const finitePos = (v) => Number.isFinite(v) && v > 0;

/**
 * Normalises V1's bundle/plates_manifest.json (schemaVersion 1; `rooms` keyed by roomId or an array)
 * into setRoomPlates() descriptors. Paths resolve against `manifestUrl`. Rooms unknown to `priors` or
 * without a base plate are skipped and reported in `skipped`; missing camera fields fall back to the
 * room's priors camera2d. Returns { plates, skipped }.
 */
export function platesFromManifest(manifest, manifestUrl, priors) {
  if (!manifest || typeof manifest !== 'object') throw new Error('plates manifest: expected a JSON object');
  if (manifest.schemaVersion !== undefined && manifest.schemaVersion !== 1) {
    throw new Error(`plates manifest: unsupported schemaVersion ${manifest.schemaVersion} (expected 1)`);
  }
  const src = manifest.rooms;
  const rooms = Array.isArray(src) ? src
    : src && typeof src === 'object' ? Object.entries(src).map(([key, r]) => ({ roomId: key, ...r })) : null;
  if (!rooms) throw new Error('plates manifest: missing rooms');
  const roomById = new Map(priors.rooms.map((r) => [r.id, r]));
  const url = (p) => new URL(p, manifestUrl).href;
  const plates = [], skipped = [];
  for (const r of rooms) {
    const room = roomById.get(r?.roomId);
    if (!room) { skipped.push({ roomId: r?.roomId ?? null, reason: 'unknown room' }); continue; }
    if (typeof r.base !== 'string' || !r.base) { skipped.push({ roomId: room.id, reason: 'missing base plate' }); continue; }
    const c = r.camera2d ?? {}, ref = room.camera2d;
    plates.push({
      roomId: room.id,
      baseUrl: url(r.base),
      torchUrl: typeof r.torch === 'string' && r.torch ? url(r.torch) : null,
      normalUrl: typeof r.nrm === 'string' && r.nrm ? url(r.nrm) : null,
      torchGain: Number.isFinite(r.torchGain) && r.torchGain >= 0 ? r.torchGain : 1.0,
      eye: isVec3(c.eye) ? c.eye : ref.pos,
      target: isVec3(c.target) ? c.target : ref.target,
      fovDeg: finitePos(c.fovDeg) ? c.fovDeg : ref.fovDeg,
      aspect: finitePos(c.aspect) ? c.aspect : finitePos(r.width) && finitePos(r.height) ? r.width / r.height : PLATE_DEFAULT_ASPECT,
      near: finitePos(c.near) ? c.near : 0.1,
      far: finitePos(c.far) ? c.far : 120.0,
      viewProj: isMat16(c.viewProj) ? Float32Array.from(c.viewProj) : null,
    });
  }
  return { plates, skipped };
}

/**
 * Writes the 192-byte PlateUBO (see WGSL `PlateUBO`) into `outF32` (>= 48 floats).
 * torchGain is the manifest gain already multiplied by the room flicker.
 */
export function packPlateUBO(outF32, {
  viewProj = IDENTITY, eye = ZERO3, torchGain = 0, right = ZERO3, enabled = 0, up = ZERO3, dynShadow = 0,
  fwd = ZERO3, microNormal = 0, roomMinX = 0, roomMaxX = 0, xFade = 1, featherTexels = 0,
  princePos = ZERO3, contact = 0, contactRx = 0.34, contactRy = 0.24, contactMaxH = 1.8,
  depthB = 0, depthTol = 0, depthSlope = 0, depthValid = 0,
}) {
  if (outF32.length < PLATE_UBO_FLOATS) throw new Error(`packPlateUBO: need ${PLATE_UBO_FLOATS} floats, got ${outF32.length}`);
  outF32.set(viewProj, 0);
  put3(outF32, 16, eye); outF32[19] = torchGain;
  put3(outF32, 20, right); outF32[23] = enabled;
  put3(outF32, 24, up); outF32[27] = dynShadow;
  put3(outF32, 28, fwd); outF32[31] = microNormal;
  outF32[32] = roomMinX; outF32[33] = roomMaxX; outF32[34] = xFade; outF32[35] = featherTexels;
  put3(outF32, 36, princePos); outF32[39] = contact;
  outF32[40] = contactRx; outF32[41] = contactRy; outF32[42] = contactMaxH; outF32[43] = 0;
  outF32[44] = depthB; outF32[45] = depthTol; outF32[46] = depthSlope; outF32[47] = depthValid;
  return outF32;
}

/**
 * x-span [minX, maxX] (m) of `room` that shows its plate. The shader fades the plate to 0 exactly at
 * both ends (over the fade width, inside the span), so at a doorway — an end another room adjoins —
 * the plate never reaches the neighbour's geometry. Outer ends (the dungeon's end walls) are padded
 * by `pad` m, so wall faces lying on the boundary keep the plate.
 */
export function plateRoomSpan(room, rooms, pad) {
  const lo = room.bounds.min[0], hi = room.bounds.max[0];
  return [adjoiningRoom(room, rooms, lo) ? lo : lo - pad, adjoiningRoom(room, rooms, hi) ? hi : hi + pad];
}

// The other room whose x span reaches x (the doorway neighbour when x is one of room's x bounds), if any.
function adjoiningRoom(room, rooms, x) {
  const EPS = 1e-3;
  return rooms.find((o) => o !== room && o.bounds.min[0] - EPS <= x && x <= o.bounds.max[0] + EPS);
}

// Plate-depth feather taps (unit radius, two staggered hexagonal rings), scaled per fragment by the
// parallax-dependent feather radius in plate texels. Shared verbatim by the WGSL and the CPU mirror.
export const PLATE_FEATHER_TAPS = Object.freeze([0, 1, 2, 3, 4, 5].flatMap((k) => {
  const a = (k * Math.PI) / 3;
  return [Object.freeze([Math.cos(a), Math.sin(a)]), Object.freeze([0.5 * Math.cos(a + Math.PI / 6), 0.5 * Math.sin(a + Math.PI / 6)])];
}));

/**
 * CPU mirror of the shader's feathered plate-depth visibility. `depthVis(dx, dy)` is the 2×2 PCF depth
 * test at a texel offset, `radius` the feather radius (texels) and `strength` ∈ [0, 1] the parallax
 * weight: 0 (untilted) returns the plain centre test, so the plate stays exact at 0°. The centre tap
 * gates the result, so a texel the plate camera could not see never shows the plate.
 */
export function plateFeatherVisibility(depthVis, radius, strength) {
  const c = depthVis(0, 0);
  if (strength <= 0 || c <= 0) return c;
  let sum = c;
  for (const [x, y] of PLATE_FEATHER_TAPS) sum += depthVis(x * radius, y * radius);
  const ramp = Math.min(Math.max((2 * sum) / (PLATE_FEATHER_TAPS.length + 1) - 1, 0), 1);
  return c * (1 + strength * (ramp - 1));
}

// Plate blend. xFade: fade (m) inside a doorway end of the room span (plateRoomSpan); featherTexels /
// featherFullAngle: visible-side disocclusion feather radius, reached once the live and plate rays
// differ by featherFullAngle (rad); gainMin/Max clamp the PBR-fallback → plate luminance match.
const PLATE = Object.freeze({
  dynShadow: 0.58, microNormal: 0.35, xPad: 2.0, xFade: 0.35, depthTol: 0.03, depthTexels: 2.5,
  contact: 0.82, contactRx: 0.42, contactRy: 0.30,   // grounded contact shadow: wider than the boots, peak 82 %
  featherTexels: 14, featherFullAngle: 0.15, gainMin: 0.25, gainMax: 4.0,
});
// V2A lookdev. Hero light (the Prince only, styleId HERO_STYLE): a warm fill from just above the lens
// plus a torch-side rim, so the white tunic and crimson sash read against the darker stone in every room.
// P3_2 cohesion (photographed inside the room, not pasted on the plate): matte cloth (roughness lifted
// toward 1, dielectric F0 0.025), a soft warm wrap of the torches round the tunic, and occlusion fading
// up from the soles of the grounded Prince (footAO at the soles, e^(−footAOExp·h) above them).
const HERO_STYLE = 9;
const HERO = Object.freeze({
  fillColor: [1.0, 0.84, 0.64], fillIntensity: 0.54, fillLift: 0.45, rimGain: 1.65, rimPower: 3.0,
  roughLift: 0.35, f0: 0.025, torchWrap: 0.22, footAO: 0.38, footAOExp: 7.5,
});
const FLAME_COVER = 0.6;   // how much of the wall behind a torch flame its body hides (premultiplied alpha)
// Split-tone grade (display-linear, luminance-preserving): deep shadows lean slate/indigo, torch-lit
// highlights lean amber — the classic PoP warm-vs-cool balance instead of uniformly muddy brown.
const GRADE = Object.freeze({ shadowTint: [0.82, 0.98, 1.24], highlightTint: [1.05, 0.99, 0.90], lo: 0.015, hi: 0.30, strength: 0.55 });
const lumaNorm = (c) => { const y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; return c.map((v) => v / y); };
// Gain calibration: plate-camera MRT render (GAIN_GRID × GAIN_BLOCK px) block-summed into GAIN_GRID.
const GAIN_GRID = Object.freeze([32, 18]), GAIN_BLOCK = 16;
const CALIB_SIZE = Object.freeze(GAIN_GRID.map((n) => n * GAIN_BLOCK));

// ───────────────────────────── Cinema FX: foreground frame & moonlight shafts ─────────────────────────────

// Dark carved-stone proscenium on each room's near cutaway plane (P3_2_plan §1), drawn only in tilt_3d.
// Its splayed opening is the room's 0° camera2d frustum at PLATE_DEFAULT_ASPECT scaled by `pad`, so it
// covers nothing at 0° and slides across the viewport edges under tilt (a diorama depth cue that also
// hides the void past the room). Only an outer side gets a full-height pier: the tilted eye swings out
// over a doorway, so a pier there would hide the Prince walking through it. A doorway side instead gets an
// under-floor skirt whose inner face lies on the frustum side plane, running `skirtY` (m) behind the room
// below the neighbour's floor bottom: it closes the void under a shallower neighbour seen past a deeper
// room's cut floor face. The sill drops to the room's floor bottom when that lies below the frustum (the
// chasm pit stays in view) and tucks `tuck` (m) behind the cut plane under it, sealing the bevelled bottom
// edge of the cut floor faces. `near` / `back`: depths (m) in front of the room's front bound (`back` = 0:
// piers meet the cut wall faces edge to edge); wings (m) reach past the opening so extreme tilts and
// ultrawide viewports never see past the frame.
const FG = Object.freeze({
  pad: 1.008, back: 0, near: 0.65, tuck: 0.1, wingX: 6.0, wingZ: 5.0, skirtY: 12.0,
  baseColor: [0.055, 0.050, 0.056], roughness: 0.92, styleId: MATERIAL_PALETTE.stone_pillar.styleId,
});
const HEX_VERTS = 24, HEX_INDICES = 36;
export const FG_SLABS_PER_ROOM = 4;   // left side, right side (pier or skirt), top lintel, bottom sill (in that order)
// Hexahedron corner k = x + 2y + 4z (each bit picks the low / high side, as for a box); faces are corner
// quads, CCW seen from outside: +X, −X, +Y, −Y, +Z, −Z.
const HEX_FACES = [[1, 3, 7, 5], [0, 4, 6, 2], [2, 6, 7, 3], [0, 1, 5, 4], [4, 5, 7, 6], [0, 2, 3, 1]];

// Writes one hexahedron with planar (possibly splayed) faces at vertex `v0`: 24 verts / 36 indices in the
// .hmesh layout, flat normals, world-planar metre UVs across the dominant normal axis, extra = 1.
function writeHex(verts, idx, v0, i0, corners) {
  let v = v0, i = i0;
  for (const face of HEX_FACES) {
    const [p0, p1, p2] = [corners[face[0]], corners[face[1]], corners[face[2]]];
    const ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
    const bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
    const n = [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
    const len = Math.hypot(n[0], n[1], n[2]);
    for (let k = 0; k < 3; k++) n[k] /= len;
    const dom = Math.abs(n[0]) >= Math.abs(n[1]) && Math.abs(n[0]) >= Math.abs(n[2]) ? 0 : Math.abs(n[1]) >= Math.abs(n[2]) ? 1 : 2;
    const ua = dom === 0 ? 1 : 0, va = dom === 2 ? 1 : 2;
    const base = v;
    for (const k of face) {
      const p = corners[k], o = v * HMESH_FLOATS;
      put3(verts, o, p); put3(verts, o + 3, n);
      verts[o + 6] = p[ua]; verts[o + 7] = p[va];
      verts[o + 8] = 1; verts[o + 9] = 1; verts[o + 10] = 1; verts[o + 11] = 1;
      v++;
    }
    idx[i++] = base; idx[i++] = base + 1; idx[i++] = base + 2;
    idx[i++] = base; idx[i++] = base + 2; idx[i++] = base + 3;
  }
}

// Corners of a slab between the rectangles rn (at y = yN) and rb (at y = yB), each [x0, x1, z0, z1].
const slabCorners = (rn, rb, yN, yB) => Array.from({ length: 8 }, (_, k) => {
  const r = k & 2 ? rb : rn;
  return [r[k & 1], k & 2 ? yB : yN, r[2 + (k >> 2)]];
});

/**
 * Foreground framing surround of every room, derived from its camera2d (every PoP camera2d looks along
 * +Y): 4 watertight splayed stone slabs per room from y = front − FG.near (see FG). Returns { vertices,
 * indices (.hmesh layout), rooms: [{ roomId, firstIndex, indexCount, sides: ['pier' | 'skirt' ×2] }] }.
 */
export function buildForegroundFrameMesh(priors, aspect = PLATE_DEFAULT_ASPECT) {
  const rooms = priors.rooms;
  const roomVerts = FG_SLABS_PER_ROOM * HEX_VERTS, roomIndices = FG_SLABS_PER_ROOM * HEX_INDICES;
  const vertices = new Float32Array(rooms.length * roomVerts * HMESH_FLOATS);
  const indices = new Uint32Array(rooms.length * roomIndices);
  const ranges = rooms.map((room, r) => {
    const cam = room.camera2d, [ex, ey, ez] = cam.pos, { min, max } = room.bounds;
    const tanY = Math.tan((cam.fovDeg * DEG) / 2) * FG.pad, tanX = tanY * aspect;
    const yN = min[1] - FG.near, yB = min[1] - FG.back, yT = min[1] + FG.tuck, yS = max[1] + FG.skirtY;
    const opening = (y) => [ex - (y - ey) * tanX, ex + (y - ey) * tanX, ez - (y - ey) * tanY, ez + (y - ey) * tanY];
    const n = opening(yN), b = opening(yB), t = opening(yT), s = opening(yS);
    const X0 = b[0] - FG.wingX, X1 = b[1] + FG.wingX, Z0 = b[2] - FG.wingZ, Z1 = b[3] + FG.wingZ;
    const sillN = Math.min(n[2], min[2]), sillB = Math.min(b[2], min[2]), sillT = Math.min(t[2], min[2]);
    // Side k (0 = left, 1 = right) as [rn, rb, y of rb, kind]: an outer pier from the sill to the lintel, or
    // a doorway skirt from Z0 up to the neighbour's floor bottom, its inner edge on the frustum side plane.
    const side = (k) => {
      const nb = adjoiningRoom(room, rooms, k ? max[0] : min[0]);
      if (!nb) {
        return k ? [[n[1], X1, sillN, n[3]], [b[1], X1, sillB, b[3]], yB, 'pier']
          : [[X0, n[0], sillN, n[3]], [X0, b[0], sillB, b[3]], yB, 'pier'];
      }
      const cap = nb.bounds.min[2], w = FG.wingX;
      return k ? [[n[1], n[1] + w, Z0, cap], [s[1], s[1] + w, Z0, cap], yS, 'skirt']
        : [[n[0] - w, n[0], Z0, cap], [s[0] - w, s[0], Z0, cap], yS, 'skirt'];
    };
    const slabs = [
      side(0), side(1),
      [[X0, X1, n[3], Z1], [X0, X1, b[3], Z1], yB],       // top lintel (full width: piers meet it on a shared plane)
      [[X0, X1, Z0, sillN], [X0, X1, Z0, sillT], yT],     // bottom sill (under the floor behind the cut)
    ];
    slabs.forEach(([rn, rb, yR], k) => {
      writeHex(vertices, indices, r * roomVerts + k * HEX_VERTS, r * roomIndices + k * HEX_INDICES, slabCorners(rn, rb, yN, yR));
    });
    return { roomId: room.id, firstIndex: r * roomIndices, indexCount: roomIndices, sides: [slabs[0][3], slabs[1][3]] };
  });
  return { vertices, indices, rooms: ranges };
}

export const SHAFT_STRIDE_BYTES = 48;   // WGSL MoonShaft: topRad, botRad, colInt (3 × vec4<f32>)
export const MOON_COLOR = Object.freeze([0.42, 0.56, 0.78]);
const SHAFT_FLOATS = SHAFT_STRIDE_BYTES / 4;
// Cool moonlight against the warm torches (P3_2_plan §2): one shaft per room, falling from the room's high
// back-wall opening — `openings` [x (m), HDR radiance]: the V2 arched niche (z 2.35–3.82, half-width 0.40)
// in the widest back-wall bay clear of pillars, lintels and torches, which P3_1's barred window (z 3.15–
// 4.45, half-width 0.525) shares in rooms 1 and 2 (room 0's moves to x ≈ 6.0 with P3_1's twin bays). The
// top sits `wallGap` in front of the back wall at `topZ` (inside both openings) and is narrower than
// either; rooms without a registered opening get no shaft. One castle-wide slant (m of x / y travel per m
// of drop: down-left, toward the camera) runs the spine to the first collidable solid below (floor,
// terrace top, chasm wall), spreading `spread` m of half-width per m. Peak radiance stays far below the
// bloom threshold.
const MOON = Object.freeze({
  slant: [-0.30, -0.22], topZ: 3.5, wallGap: 0.1, topHalfW: 0.28, spread: 0.12,
  openings: Object.freeze({ room_01_entry: [6.0, 0.20], room_02_gate: [16.08, 0.20], room_03_chasm: [30.16, 0.22] }),
});

// Ray parameter where o + t·d enters the box [min, max] (0 when o is inside), Infinity on a miss.
function rayBoxEntry(o, d, min, max) {
  let t0 = 0, t1 = Infinity;
  for (let a = 0; a < 3; a++) {
    if (d[a] === 0) { if (o[a] < min[a] || o[a] > max[a]) return Infinity; continue; }
    const ta = (min[a] - o[a]) / d[a], tb = (max[a] - o[a]) / d[a];
    t0 = Math.max(t0, Math.min(ta, tb)); t1 = Math.min(t1, Math.max(ta, tb));
  }
  return t0 <= t1 ? t0 : Infinity;
}

/**
 * One moonlight shaft per room with a registered back-wall opening (see MOON). Returns { shafts: [{ roomId,
 * top, bot, topHalfW, botHalfW, color, intensity }], data: Float32Array (SHAFT_STRIDE_BYTES per shaft, WGSL
 * MoonShaft) }.
 */
export function buildMoonShafts(priors) {
  const dir = [MOON.slant[0], MOON.slant[1], -1];   // z component −1: the ray parameter is the drop (m)
  const solids = priors.solids.filter((s) => s.collidable);
  const shafts = [];
  for (const room of priors.rooms) {
    const opening = MOON.openings[room.id];
    if (!opening) continue;
    const [x, intensity] = opening, { min, max } = room.bounds;
    const top = [x, max[1] - MOON.wallGap, MOON.topZ];
    const drop = solids.reduce((t, s) => Math.min(t, rayBoxEntry(top, dir, s.min, s.max)), MOON.topZ - min[2]);
    shafts.push({
      roomId: room.id, top, bot: top.map((v, a) => v + dir[a] * drop),
      topHalfW: MOON.topHalfW, botHalfW: MOON.topHalfW + MOON.spread * drop * Math.hypot(...dir),
      color: MOON_COLOR, intensity,
    });
  }
  const data = new Float32Array(shafts.length * SHAFT_FLOATS);
  shafts.forEach((s, i) => {
    const o = i * SHAFT_FLOATS;
    put3(data, o, s.top); data[o + 3] = s.topHalfW;
    put3(data, o + 4, s.bot); data[o + 7] = s.botHalfW;
    put3(data, o + 8, s.color); data[o + 11] = s.intensity;
  });
  return { shafts, data };
}

// ───────────────────────────── WGSL ─────────────────────────────

const f8 = (x) => x.toFixed(8);

const WGSL_STRUCTS = /* wgsl */`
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
  lightMeta  : vec4<f32>,   // x = lightCount, y = shadow texel size, z = hero feet z (m), w = hero foot AO
  lights     : array<PointLight, ${MAX_LIGHTS}>,
};
struct InstanceData {
  modelMat : mat4x4<f32>,
  baseCol  : vec4<f32>,
  pbrParam : vec4<f32>,     // roughness, metallic, texMix, styleId
  emissive : vec4<f32>,     // rgb emissive, w = plateMix
};

const PI = 3.14159265;

// Windowed inverse-square torch falloff (shared by surfaces, plate sparkle and dust motes).
fn lightAtten(d2 : f32, radius : f32) -> f32 {
  let x = sqrt(d2) / radius;
  let win = max(1.0 - x * x * x * x, 0.0);
  return win * win / (d2 + 0.45);
}

// PCG integer hash → well-distributed u32 (no sin() precision loss at large inputs).
fn hashu(x : u32) -> u32 {
  let s = x * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn hash01(x : u32) -> f32 { return f32(hashu(x)) * (1.0 / 4294967296.0); }
`;

const WGSL_TONE = /* wgsl */`
fn aces(x : vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
// Exact inverse of aces() up to the knee; linear shoulder above it (torch highlights exceed 1 → bloom).
fn invAces(yIn : vec3<f32>) -> vec3<f32> {
  let y = clamp(yIn, vec3<f32>(0.0), vec3<f32>(${f8(ACES_INV_KNEE)}));
  let a = max(2.51 - 2.43 * y, vec3<f32>(1e-4));
  let b = 0.03 - 0.59 * y;
  let c = -0.14 * y;
  let base = (-b + sqrt(max(b * b - 4.0 * a * c, vec3<f32>(0.0)))) / (2.0 * a);
  return base + max(yIn - vec3<f32>(${f8(ACES_INV_KNEE)}), vec3<f32>(0.0)) * ${f8(ACES_INV_SLOPE)};
}
fn linearToSrgb(c : vec3<f32>) -> vec3<f32> {
  let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055, x * 12.92, x <= vec3<f32>(0.0031308));
}
`;

const WGSL_COMMON = WGSL_STRUCTS + /* wgsl */`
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
// Every fractional pow() base is clamped to >= 0 (Metal returns NaN for negative bases).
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
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(clamp(1.0 - dot(V, H), 0.0, 1.0), 5.0);
  let spec = Dg * G * F / max(4.0 * NdL * NdV, 1e-4);
  let kd = (vec3<f32>(1.0) - F) * (1.0 - metal);
  return (kd * alb / PI + spec) * NdL;
}

// 5-tap hardware PCF (centre weighted ×2). Level variant: valid in non-uniform control flow.
fn pcf5(t : texture_depth_2d, uv : vec2<f32>, z : f32) -> f32 {
  let ts = U.lightMeta.y;
  return (textureSampleCompareLevel(t, sampShadow, uv, z) * 2.0
    + textureSampleCompareLevel(t, sampShadow, uv + vec2<f32>(-ts, -ts), z)
    + textureSampleCompareLevel(t, sampShadow, uv + vec2<f32>( ts, -ts), z)
    + textureSampleCompareLevel(t, sampShadow, uv + vec2<f32>(-ts,  ts), z)
    + textureSampleCompareLevel(t, sampShadow, uv + vec2<f32>( ts,  ts), z)) / 6.0;
}

struct Shade {
  col   : vec3<f32>,   // scene-linear HDR radiance incl. haze (pre-exposure)
  Ng    : vec3<f32>,   // geometric normal, flipped toward the viewer
  V     : vec3<f32>,   // unit vector to the camera
  suv   : vec2<f32>,   // key-light shadow-map uv
  zRef  : f32,         // biased key-light depth
  sFade : f32,         // 1 inside the key shadow frustum, fading to 0 outside
};
`;

// shadePBR is shared verbatim by the static & skinned modules; each declares tAlb/tNrm/tOrm/sampMat
// at its own group-1 bindings. Implicit-derivative samples run in uniform control flow.
const WGSL_SHADE_PBR = /* wgsl */`
fn shadePBR(in : VSOut, ff : bool) -> Shade {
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
  let sFade = smoothstep(0.0, 0.03, min(min(suv.x, suv.y), min(1.0 - suv.x, 1.0 - suv.y))) * step(0.0, sc.z) * step(sc.z, 1.0);
  let shadow = mix(1.0, pcf5(tShadow, suv, zRef), sFade);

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
  // The Prince's linen and cotton read matte under the plate's torchlight (no plastic sheen).
  let isHero = u32(I.pbrParam.w + 0.5) == ${HERO_STYLE}u;
  let rawRough = clamp(mix(I.pbrParam.x, ormT.g, texSel), 0.04, 1.0);
  let rough = select(rawRough, mix(rawRough, 1.0, ${f8(HERO.roughLift)}), isHero);
  let metal = clamp(mix(I.pbrParam.y, ormT.b, texSel), 0.0, 1.0);
  let F0 = mix(vec3<f32>(select(0.04, ${f8(HERO.f0)}, isHero)), alb, metal);

  let camPos = U.camPosTime.xyz;
  let V = normalize(camPos - in.wPos);
  var col = brdf(N, V, U.keyDirInt.xyz, alb, F0, rough, metal) * U.keyCol.rgb * U.keyDirInt.w * shadow;
  let nL = min(u32(U.lightMeta.x), ${MAX_LIGHTS}u);
  for (var i = 0u; i < nL; i++) {
    let Lt = U.lights[i];
    let Lv = Lt.posRadius.xyz - in.wPos;
    let d2 = max(dot(Lv, Lv), 1e-6);
    col += brdf(N, V, Lv * inverseSqrt(d2), alb, F0, rough, metal) * Lt.colInt.rgb * (Lt.colInt.w * lightAtten(d2, Lt.posRadius.w));
  }
  let hemi = mix(U.ambientGnd.rgb, U.ambientSky.rgb, 0.5 + 0.5 * N.z);
  let NdV = clamp(dot(N, V), 0.0, 1.0);
  col += hemi * (alb * (1.0 - metal) + F0 * 0.25) * ao;
  col += U.ambientSky.rgb * pow(1.0 - NdV, 4.0) * 0.6;   // cool rim
  col += I.emissive.rgb;

  // Hero light (the Prince): warm lens-side fill, torch rim on the silhouette plus a soft warm wrap of
  // each torch round the cloth, then contact occlusion fading up from the soles (uniform per draw).
  if (u32(I.pbrParam.w + 0.5) == ${HERO_STYLE}u) {
    let Lf = normalize(V + vec3<f32>(0.0, 0.0, ${f8(HERO.fillLift)}));
    col += brdf(N, V, Lf, alb, F0, rough, metal) * vec3<f32>(${HERO.fillColor.map(f8).join(', ')}) * ${f8(HERO.fillIntensity)};
    let rimMask = pow(1.0 - NdV, ${f8(HERO.rimPower)}) * ${f8(HERO.rimGain)};
    for (var i = 0u; i < nL; i++) {
      let Lt = U.lights[i];
      let Lv = Lt.posRadius.xyz - in.wPos;
      let d2 = max(dot(Lv, Lv), 1e-6);
      let wrap = saturate(dot(N, Lv * inverseSqrt(d2)) * 0.5 + 0.5);
      let wrapDiff = pow(wrap, 1.6) * ${f8(HERO.torchWrap / Math.PI)};
      col += alb * Lt.colInt.rgb * (Lt.colInt.w * lightAtten(d2, Lt.posRadius.w) * (rimMask * wrap * wrap + wrapDiff));
    }
    col *= 1.0 - U.lightMeta.w * exp(-max(in.wPos.z - U.lightMeta.z, 0.0) * ${f8(HERO.footAOExp)});
  }

  // Exponential haze, denser in low pits (chasm mist) and thinner toward the ceiling.
  let hF = exp(-max(in.wPos.z + 1.5, 0.0) * U.ambientGnd.w);
  let haze = 1.0 - exp(-U.ambientSky.w * length(camPos - in.wPos) * hF);

  var s : Shade;
  s.col = mix(col, U.hazeColExp.rgb, haze);
  s.Ng = Ng; s.V = V; s.suv = suv; s.zRef = zRef; s.sFade = sFade;
  return s;
}
`;

// Fixed-roughness GGX specular lobe for the plate's micro-normal sparkle term.
const WGSL_PLATE = /* wgsl */`
struct PlateUBO {
  viewProj     : mat4x4<f32>, // calibrated camera2d viewProj of the plate (independent of viewport aspect)
  eyeGain      : vec4<f32>,   // xyz plate camera eye, w = torchGain * room flicker
  rightOn      : vec4<f32>,   // xyz plate camera right, w = plate enabled (0 / 1)
  upShadow     : vec4<f32>,   // xyz plate camera up, w = dynamic-shadow strength on the plate
  fwdMicro     : vec4<f32>,   // xyz plate camera forward, w = micro-normal strength (0 = no normal map)
  roomX        : vec4<f32>,   // x = min x, y = max x (plateRoomSpan), z = fade width (m), w = feather radius (texels)
  prince       : vec4<f32>,   // xyz Prince feet (m), w = contact-shadow intensity
  princeParams : vec4<f32>,   // x = rx, y = ry (m), z = max height above the receiver (m)
  depth        : vec4<f32>,   // x = near·far/(far−near), y = tolerance (m), z = plate-depth texel angle (rad), w = depth valid
};
@group(2) @binding(0) var<uniform> P : PlateUBO;
@group(2) @binding(1) var tPlateBase : texture_2d<f32>;   // rgba8unorm-srgb: hardware IEC decode → linear
@group(2) @binding(2) var tPlateTorch : texture_2d<f32>;  // rgba8unorm-srgb
@group(2) @binding(3) var tPlateNrm : texture_2d<f32>;    // rgba8unorm OpenGL camera-space normal
@group(2) @binding(4) var sampPlate : sampler;
@group(2) @binding(5) var tDynShadow : texture_depth_2d;  // key shadow of dynamic casters only
@group(2) @binding(6) var tPlateDepth : texture_depth_2d; // static depth seen by the plate camera
@group(2) @binding(7) var tGainPlate : texture_2d<f32>;   // GAIN_GRID block means of (w·plate radiance, w) (calibration)
@group(2) @binding(8) var tGainPbr : texture_2d<f32>;     // GAIN_GRID block means of (w·PBR radiance, w)
@group(2) @binding(9) var tGainPlateAll : texture_2d<f32>; // 1×1 room-wide means of the same
@group(2) @binding(10) var tGainPbrAll : texture_2d<f32>;

// Plate-camera projection through the fixed calibrated camera2d (WebGPU NDC y up, texture v = 0 at the top).
struct PlateProj { uv : vec2<f32>, ndc : vec3<f32>, w : f32 };
fn plateProject(p : vec3<f32>) -> PlateProj {
  let c = P.viewProj * vec4<f32>(p, 1.0);
  var o : PlateProj;
  o.w = max(c.w, 1e-4);
  o.ndc = c.xyz / o.w;
  o.uv = vec2<f32>(o.ndc.x * 0.5 + 0.5, 0.5 - o.ndc.y * 0.5);
  return o;
}

// Exact open-scenes light-layer reconstruction, linear(base) + flicker · torchGain · linear(torch),
// bridged into scene-linear HDR so the composite's aces(hdr · exposure) returns the plate pixel.
fn plateRadiance(base : vec3<f32>, torch : vec3<f32>) -> vec3<f32> {
  return invAces(base + P.eyeGain.w * torch) / U.hazeColExp.w;
}

// Flames are baked into the plate but have no geometry: each one occludes the plate ray to p as a small
// ellipsoid, so its image never smears onto the wall behind it (the live flame is drawn on top).
fn flameVis(p : vec3<f32>) -> f32 {
  let seg = p - P.eyeGain.xyz;
  let segLen = length(seg);
  var vis = 1.0;
  let nF = min(u32(U.lightMeta.x), ${MAX_LIGHTS}u);
  for (var i = 0u; i < nF; i++) {
    let c = U.lights[i].posRadius.xyz + vec3<f32>(0.0, 0.0, 0.10) - P.eyeGain.xyz;
    let along = dot(c, seg) / segLen;
    let d = (c - seg * (along / segLen)) * vec3<f32>(1.0, 1.0, 0.5);
    vis *= select(1.0, smoothstep(0.07, 0.14, length(d)), along < segLen - 0.05);
  }
  return vis;
}

// NDC depth of the point moved tol m toward the plate camera (the static-depth comparison reference).
fn plateZ(pp : PlateProj, tol : f32) -> f32 {
  return pp.ndc.z - P.depth.x * tol / (pp.w * max(pp.w - tol, 1e-3));
}

// Disocclusion against the plate camera's static depth, slope-aware for grazing floors. With parallax
// strength f > 0 the plate also fades out over f · roomX.w texels on the *visible* side of every depth
// edge (staggered-ring average remapped so the ramp starts at the edge), so a surface revealed by tilt
// never meets the plate at a one-texel seam. The centre tap gates the result: texels the plate camera
// could not see never contribute. f = 0 (untilted) is the plain test, keeping 0° pixel-exact.
// CPU mirror: plateFeatherVisibility().
fn plateDepthVis(pp : PlateProj, fPlate : f32, f : f32) -> f32 {
  let perTexel = P.depth.z * pp.w / max(fPlate, 0.05);   // m of depth change per texel on this surface
  let tol = P.depth.y + ${f8(PLATE.depthTexels)} * perTexel;
  let c = textureSampleCompareLevel(tPlateDepth, sampShadow, pp.uv, plateZ(pp, tol));
  if (f <= 0.0 || c <= 0.0) { return c; }
  let r = P.roomX.w * f;
  let du = r / vec2<f32>(textureDimensions(tPlateDepth));
  var sum = c;
${PLATE_FEATHER_TAPS.map(([x, y]) => `  sum += textureSampleCompareLevel(tPlateDepth, sampShadow, pp.uv + vec2<f32>(${f8(x)}, ${f8(y)}) * du, plateZ(pp, tol + ${f8(Math.hypot(x, y))} * r * perTexel));`).join('\n')}
  return c * mix(1.0, saturate(2.0 * sum / ${f8(PLATE_FEATHER_TAPS.length + 1)} - 1.0), f);
}

// PBR fallback matched to the plate's illumination and warmth: the PBR luminance (keeps its texture
// and lighting detail) scaled by the plate / PBR luminance ratio and tinted with the plate chroma, from
// the plate-camera calibration. Surfaces the plate camera saw use the local block means (divided after
// bilinear filtering, so blocks the plate never saw borrow from their neighbours); surfaces it could
// not see (occluded = 1: the plate shows their occluder there) use the room-wide means, blended
// continuously across the visible-side feather. With no calibration signal, plain PBR remains.
fn plateMatch(pbr : vec3<f32>, uv : vec2<f32>, occluded : f32) -> vec3<f32> {
  let q = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
  let a = mix(textureSampleLevel(tGainPlate, sampPlate, q, 0.0), textureLoad(tGainPlateAll, vec2<u32>(0u), 0), occluded);
  let b = mix(textureSampleLevel(tGainPbr, sampPlate, q, 0.0), textureLoad(tGainPbrAll, vec2<u32>(0u), 0), occluded);
  let L = vec3<f32>(0.2126, 0.7152, 0.0722);
  let yA = dot(a.rgb, L);
  let gain = clamp((yA + 1e-3) / (dot(b.rgb, L) + 1e-3), ${f8(PLATE.gainMin)}, ${f8(PLATE.gainMax)});
  let matched = dot(pbr, L) * gain * a.rgb / max(yA, 1e-6);
  return mix(pbr, matched, smoothstep(0.0, 0.05, a.a));
}

fn ggxSpec(N : vec3<f32>, V : vec3<f32>, L : vec3<f32>) -> f32 {
  let H = normalize(V + L);
  let NdL = max(dot(N, L), 0.0);
  let NdV = max(dot(N, V), 1e-4);
  let NdH = max(dot(N, H), 0.0);
  let a2 = 0.041;                       // roughness 0.45
  let dd = NdH * NdH * (a2 - 1.0) + 1.0;
  let k = 0.2628;                       // (rough + 1)^2 / 8
  let G = (NdL / (NdL * (1.0 - k) + k)) * (NdV / (NdV * (1.0 - k) + k));
  return a2 / (PI * dd * dd) * G * 0.04 / max(4.0 * NdL * NdV, 1e-4) * NdL;
}
`;

const WGSL_STATIC = WGSL_COMMON + WGSL_TONE + WGSL_PLATE + /* wgsl */`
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
` + WGSL_SHADE_PBR + /* wgsl */`
@fragment fn static_fs(in : VSOut, @builtin(front_facing) ff : bool) -> @location(0) vec4<f32> {
  // Implicit-derivative samples stay in uniform control flow, before any branch.
  let pp = plateProject(in.wPos);
  let pBase = textureSample(tPlateBase, sampPlate, pp.uv).rgb;
  let pTorch = textureSample(tPlateTorch, sampPlate, pp.uv).rgb;
  let pNrm = textureSample(tPlateNrm, sampPlate, pp.uv).xyz;
  let S = shadePBR(in, ff);
  var col = S.col;

  let plateMix = instances[in.inst].emissive.w * P.rightOn.w;
  if (plateMix > 0.0) {
    // Show the plate only where the reference camera saw this surface well: facing it, not more
    // foreshortened than in the live view (no smeared texels on slivers revealed by tilt), inside
    // the plate frame, inside this room (fading out before each doorway), and not hidden behind
    // other static geometry. Everywhere else the PBR fallback is matched to the plate's lighting.
    let Vref = normalize(P.eyeGain.xyz - in.wPos);
    let fPlate = dot(S.Ng, Vref);
    let fView = max(dot(S.Ng, S.V), 1e-3);
    let facing = smoothstep(0.0, 0.06, fPlate) * smoothstep(0.3, 0.6, fPlate / fView);
    let edge = min(min(pp.uv.x, pp.uv.y), min(1.0 - pp.uv.x, 1.0 - pp.uv.y));
    let inFrustum = select(0.0, 1.0, pp.w > 1e-4 && pp.ndc.z >= 0.0 && pp.ndc.z <= 1.0);
    let uvFade = smoothstep(0.0, 0.006, edge) * inFrustum;
    let xFade = smoothstep(P.roomX.x, P.roomX.x + P.roomX.z, in.wPos.x)
              * (1.0 - smoothstep(P.roomX.y - P.roomX.z, P.roomX.y, in.wPos.x));
    var w = plateMix * facing * uvFade * xFade * flameVis(in.wPos);
    // Feathered wherever plate-derived light lands (inside the room), not only where the plate shows,
    // so the matched gain below is as continuous across a disocclusion edge as the plate itself.
    let parallax = select(0.0, saturate(length(S.V - Vref) * ${f8(1 / PLATE.featherFullAngle)}), xFade > 0.0);
    let vis = mix(1.0, plateDepthVis(pp, fPlate, parallax), P.depth.w);
    w *= vis;   // the centre-depth test inside vis keeps occluded plate texels out

    col = mix(col, plateMatch(col, pp.uv, 1.0 - vis), xFade);   // no plate-derived light past a doorway
    if (w > 0.0) {
      var plate = plateRadiance(pBase, pTorch);
      // NB3 micro-normal sparkle: live-view minus plate-view torch specular (exactly 0 when V == Vref).
      if (P.fwdMicro.w > 0.0) {
        let nc = normalize(pNrm * 2.0 - 1.0);
        let nP = normalize(P.rightOn.xyz * nc.x + P.upShadow.xyz * nc.y - P.fwdMicro.xyz * nc.z);
        let Nm = normalize(mix(S.Ng, nP, P.fwdMicro.w));
        var dSpec = vec3<f32>(0.0);
        let nL = min(u32(U.lightMeta.x), ${MAX_LIGHTS}u);
        for (var i = 0u; i < nL; i++) {
          let Lt = U.lights[i];
          let Lv = Lt.posRadius.xyz - in.wPos;
          let d2 = max(dot(Lv, Lv), 1e-6);
          let L = Lv * inverseSqrt(d2);
          dSpec += (ggxSpec(Nm, S.V, L) - ggxSpec(Nm, Vref, L)) * Lt.colInt.rgb * (Lt.colInt.w * lightAtten(d2, Lt.posRadius.w));
        }
        plate = max(plate + dSpec, plate * 0.7);   // NB3 highlights are not physical: never dig holes
      }
      // Dynamic-only key shadow (Prince, gate, tiles): static shadows are already baked into the plate.
      let dyn = mix(1.0, pcf5(tDynShadow, S.suv, S.zRef), S.sFade);
      plate *= mix(1.0, dyn, P.upShadow.w);
      col = mix(col, plate, w);
    }
  }

  // Grounded soft elliptical contact shadow under the Prince on upward-facing receivers below his feet
  // (works on plate, PBR and graybox alike; never reaches floors far below, e.g. the chasm): a soft
  // ambient penumbra plus a tighter, darker boot-sole core (same 100 % peak).
  let dz = P.prince.z - in.wPos.z;
  if (P.prince.w > 0.001 && S.Ng.z > 0.5 && dz >= -0.08 && dz <= P.princeParams.z) {
    let h = max(dz, 0.0);
    let q = (in.wPos.xy - P.prince.xy) / (P.princeParams.xy + vec2<f32>(0.16, 0.10) * h);
    let r2 = dot(q, q);
    col *= 1.0 - P.prince.w * exp(-h * 1.45) * (0.65 * exp(-r2) + 0.35 * exp(-r2 * 3.2));
  }
  return vec4<f32>(col, 1.0);
}

// Gain calibration, rendered from the plate camera only on room / asset change: plate and PBR radiance
// of every static receiver the plate camera sees frontally (baked flames excluded), weighted by that
// validity; gain_reduce_fs block-averages both into the GAIN_GRID grids plateMatch() reads.
struct CalibOut { @location(0) plate : vec4<f32>, @location(1) pbr : vec4<f32> };
@vertex fn calib_vs(in : SVIn, @builtin(instance_index) ii : u32) -> VSOut {
  var o = makeVSOut(instances[ii].modelMat, in.pos, in.nrm, in.uv, ii);
  o.clip = P.viewProj * vec4<f32>(o.wPos, 1.0);
  return o;
}
@fragment fn calib_fs(in : VSOut, @builtin(front_facing) ff : bool) -> CalibOut {
  let pp = plateProject(in.wPos);
  let plate = plateRadiance(textureSample(tPlateBase, sampPlate, pp.uv).rgb, textureSample(tPlateTorch, sampPlate, pp.uv).rgb);
  let S = shadePBR(in, ff);
  let w = instances[in.inst].emissive.w * smoothstep(0.0, 0.06, dot(S.Ng, normalize(P.eyeGain.xyz - in.wPos))) * flameVis(in.wPos);
  return CalibOut(vec4<f32>(plate * w, w), vec4<f32>(S.col * w, w));
}
`;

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
` + WGSL_SHADE_PBR + /* wgsl */`
@fragment fn skin_fs(in : VSOut, @builtin(front_facing) ff : bool) -> @location(0) vec4<f32> {
  return vec4<f32>(shadePBR(in, ff).col, 1.0);
}
`;

// Static depth as seen by the active room's plate camera (first 64 B of PlateUBO = viewProj).
const WGSL_PLATE_DEPTH = WGSL_STRUCTS + /* wgsl */`
@group(0) @binding(0) var<uniform> plateViewProj : mat4x4<f32>;
@group(0) @binding(1) var<storage, read> instances : array<InstanceData>;
@vertex fn plate_depth_vs(@location(0) pos : vec3<f32>, @builtin(instance_index) ii : u32) -> @builtin(position) vec4<f32> {
  return plateViewProj * (instances[ii].modelMat * vec4<f32>(pos, 1.0));
}
`;

// Calibration reduce: each GAIN_GRID texel is the mean of its GAIN_BLOCK² calibration texels (pass 1),
// then the room-wide 1×1 mean of those (pass 2). Both read their source through group 0.
const WGSL_GAIN = /* wgsl */`
@group(0) @binding(0) var tCalPlate : texture_2d<f32>;
@group(0) @binding(1) var tCalPbr : texture_2d<f32>;
struct GainOut { @location(0) plate : vec4<f32>, @location(1) pbr : vec4<f32> };
@vertex fn gain_vs(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32((vi << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(vi & 2u) * 2.0, 0.0, 1.0);
}
@fragment fn gain_reduce_fs(@builtin(position) pos : vec4<f32>) -> GainOut {
  let o = vec2<u32>(pos.xy) * ${GAIN_BLOCK}u;
  var a = vec4<f32>(0.0);
  var b = vec4<f32>(0.0);
  for (var y = 0u; y < ${GAIN_BLOCK}u; y++) {
    for (var x = 0u; x < ${GAIN_BLOCK}u; x++) {
      a += textureLoad(tCalPlate, o + vec2<u32>(x, y), 0);
      b += textureLoad(tCalPbr, o + vec2<u32>(x, y), 0);
    }
  }
  return GainOut(a * ${f8(1 / (GAIN_BLOCK * GAIN_BLOCK))}, b * ${f8(1 / (GAIN_BLOCK * GAIN_BLOCK))});
}
// Room-wide means (1×1) of the GAIN_GRID block means (equal-sized blocks: the mean of means is exact).
@fragment fn gain_global_fs() -> GainOut {
  var a = vec4<f32>(0.0);
  var b = vec4<f32>(0.0);
  for (var y = 0u; y < ${GAIN_GRID[1]}u; y++) {
    for (var x = 0u; x < ${GAIN_GRID[0]}u; x++) {
      a += textureLoad(tCalPlate, vec2<u32>(x, y), 0);
      b += textureLoad(tCalPbr, vec2<u32>(x, y), 0);
    }
  }
  return GainOut(a * ${f8(1 / (GAIN_GRID[0] * GAIN_GRID[1]))}, b * ${f8(1 / (GAIN_GRID[0] * GAIN_GRID[1]))});
}
`;

// Procedural VFX, vertex-pulled (draw(6, n), zero vertex buffers), depth-tested in the MSAA main pass.
// Torch positions / colours / live intensities come from SceneUBO.lights (DRY with the point lights).
const WGSL_VFX = WGSL_STRUCTS + /* wgsl */`
struct VfxUBO {
  camRight : vec4<f32>,               // xyz camera right, w = torch count
  camUp    : vec4<f32>,               // xyz camera up, w = VFX time (s, wrapped)
  flicker  : array<vec4<f32>, 2>,     // torchFlicker per torch (8)
  dustMin  : vec4<f32>,               // xyz dust box min, w = mote count
  dustMax  : vec4<f32>,               // xyz dust box max
};
struct MoonShaft {                    // buildMoonShafts(), SHAFT_STRIDE_BYTES
  topRad : vec4<f32>,                 // xyz grate anchor (m), w = half-width there (m)
  botRad : vec4<f32>,                 // xyz lower end (m), w = half-width there (m)
  colInt : vec4<f32>,                 // rgb moonlight colour, w = HDR radiance
};
@group(0) @binding(0) var<uniform> U : SceneUBO;
@group(0) @binding(1) var<uniform> X : VfxUBO;
@group(0) @binding(2) var<storage, read> shafts : array<MoonShaft>;

struct VOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,                         // quad-local
  @location(1) @interpolate(flat) prm : vec4<f32>,     // per-instance parameters
  @location(2) @interpolate(flat) col : vec3<f32>,
};

// Two triangles: (-1,-1) (1,-1) (1,1) / (-1,-1) (1,1) (-1,1).
fn quadCorner(vi : u32) -> vec2<f32> {
  return vec2<f32>(select(-1.0, 1.0, vi == 1u || vi == 2u || vi == 4u), select(-1.0, 1.0, vi == 2u || vi == 4u || vi == 5u));
}
fn flickerOf(i : u32) -> f32 { return X.flicker[i >> 2u][i & 3u]; }
fn hash21(p : vec2<f32>) -> f32 {
  let q = vec2<u32>(vec2<i32>(floor(p)));
  return hash01(q.x ^ hashu(q.y + 0x9e3779b9u));
}
fn vnoise(p : vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
             mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}
fn fbm3(p : vec2<f32>) -> f32 {
  return 0.55 * vnoise(p) + 0.30 * vnoise(p * 2.03 + 17.1) + 0.15 * vnoise(p * 4.01 + 41.7);
}
fn billboard(center : vec3<f32>, c : vec2<f32>, size : f32) -> vec4<f32> {
  return U.viewProj * vec4<f32>(center + (X.camRight.xyz * c.x + X.camUp.xyz * c.y) * size, 1.0);
}
// Sconce cup rim sits 0.13 m below each torch light (tools/build_priors_blender.py build_sconces).
fn flameBase(i : u32) -> vec3<f32> { return U.lights[i].posRadius.xyz + vec3<f32>(0.0, 0.0, -0.13); }

// ── Fire: instances [0, n) are flames, [n, 7n) are 6 rising embers per torch (additive).
@vertex fn fire_vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VOut {
  let n = u32(X.camRight.w);
  let t = X.camUp.w;
  let c = quadCorner(vi);
  var o : VOut;
  o.uv = c;
  if (ii < n) {
    let fl = flickerOf(ii);
    let base = flameBase(ii);
    // Upright (cylindrical) billboard: flames stay vertical under tilt and orbit.
    let toCam = U.camPosTime.xyz - base;
    let r = normalize(vec3<f32>(-toCam.y, toCam.x, 0.0) + vec3<f32>(1e-4, 0.0, 0.0));
    let halfW = 0.21 * (1.0 + 0.6 * (fl - 1.0));
    let h = 0.62 * (1.0 + 0.9 * (fl - 1.0));
    let v = c.y * 0.5 + 0.5;
    o.clip = U.viewProj * vec4<f32>(base + r * (c.x * halfW) + vec3<f32>(0.0, 0.0, mix(-0.04, h, v)), 1.0);
    o.uv = vec2<f32>(c.x, v);
    o.prm = vec4<f32>(f32(ii) * 7.31 + 3.0, fl, 0.0, 0.0);
    o.col = vec3<f32>(1.0);
  } else {
    let e = ii - n;
    let ti = min(e / 6u, max(n, 1u) - 1u);
    let h = hash01(e * 97u + 13u);
    let age = fract(t * (0.32 + 0.22 * h) + h * 7.0);
    let swirl = vec3<f32>(sin(age * 9.0 + h * 40.0) * 0.07 * age + sin(t * 1.3 + h * 9.0) * 0.025,
                          cos(age * 7.0 + h * 20.0) * 0.04 * age, 0.12 + age * 1.0);
    o.clip = billboard(flameBase(ti) + swirl, c, 0.016 * (1.0 - 0.5 * age));
    let fade = smoothstep(0.0, 0.08, age) * (1.0 - age) * (1.0 - age);
    o.prm = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.col = vec3<f32>(3.2, 1.4, 0.3) * fade * flickerOf(ti);
  }
  return o;
}

@fragment fn fire_fs(in : VOut) -> @location(0) vec4<f32> {
  if (in.prm.w > 0.5) {                                  // ember: soft glowing disc
    let r2 = dot(in.uv, in.uv);
    return vec4<f32>(in.col * exp(-r2 * 4.0) * (1.0 - smoothstep(0.6, 1.0, r2)), 0.0);
  }
  let t = X.camUp.w;
  let s = in.prm.x;
  let fl = in.prm.y;
  let u = in.uv.x;
  let v = in.uv.y;
  // Domain-warped, upward-scrolling noise sways the body and tears flickering tongues off the top.
  let n1 = fbm3(vec2<f32>(u * 1.7 + s, v * 2.2 - t * 2.6));
  let n2 = fbm3(vec2<f32>(u * 3.1 - s + (n1 - 0.5) * 1.2, v * 3.8 - t * 4.4));
  let sway = (n1 - 0.5) * 0.6 * v + sin(t * 2.3 + s) * 0.10 * v * v;
  let x = u - sway;
  // Teardrop profile: round belly low, tapering tip; height breathes with the torch flicker.
  let vv = clamp(v / (0.82 + 0.18 * fl), 0.0, 1.0);
  let prof = 1.2 * pow(clamp(vv * 1.2, 0.0, 1.0), 0.45) * pow(1.0 - vv, 0.9);
  var dens = 1.0 - smoothstep(0.25, 1.0, abs(x) / max(prof, 1e-3));
  dens *= smoothstep(0.25, 0.7, n2 * 1.15 + (1.0 - vv) * 0.85 - 0.25);
  dens = clamp(dens * smoothstep(0.0, 0.06, v), 0.0, 1.0);
  // HDR bands: crimson licks → amber body → small white-gold core low in the flame (drives the bloom).
  let core = smoothstep(0.7, 1.0, dens) * (1.0 - smoothstep(0.08, 0.38, vv)) * (1.0 - smoothstep(0.1, 0.45, abs(x)));
  var c = mix(vec3<f32>(0.75, 0.10, 0.015), vec3<f32>(1.7, 0.50, 0.07), smoothstep(0.15, 0.7, dens));
  c = mix(c, vec3<f32>(3.2, 2.0, 0.75), core);
  let border = (1.0 - smoothstep(0.85, 1.0, abs(u))) * (1.0 - smoothstep(0.9, 1.0, v));
  // Premultiplied: the flame body partly covers the lit wall behind it (alpha), so it keeps its amber
  // instead of summing to white over the bright plate; embers (alpha 0) stay purely additive.
  return vec4<f32>(c * (dens * border * fl), ${f8(FLAME_COVER)} * dens * border);
}

// ── Smoke: 8 staggered puffs per torch, rising 0.18 → 1.55 m and growing 0.14 → 0.48 m (alpha blend).
@vertex fn smoke_vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VOut {
  let ti = ii >> 3u;
  let k = ii & 7u;
  let t = X.camUp.w;
  let L = U.lights[ti];
  let h = hash01(ii * 131u + 7u);
  let age = fract(t * 0.28 + (f32(k) + 0.6 * h) / 8.0);
  // Drift slightly toward the camera so puffs stay clear of the wall behind the sconce under tilt.
  let drift = vec3<f32>(sin(t * 1.4 + h * 30.0) * 0.07 * age + (h - 0.5) * 0.14 * age, -0.12, mix(0.18, 1.55, age));
  let c = quadCorner(vi);
  var o : VOut;
  o.clip = billboard(L.posRadius.xyz + drift, c, mix(0.14, 0.48, age));
  o.uv = c;
  o.prm = vec4<f32>(h * 31.0, age, 0.0, 0.0);
  o.col = L.colInt.rgb * (L.colInt.w * 0.035);           // underside glow from the flame
  return o;
}

@fragment fn smoke_fs(in : VOut) -> @location(0) vec4<f32> {
  let age = in.prm.y;
  let ang = in.prm.x + age * 1.7;
  let cs = cos(ang);
  let sn = sin(ang);
  let q = vec2<f32>(cs * in.uv.x - sn * in.uv.y, sn * in.uv.x + cs * in.uv.y);
  let n = 0.65 * vnoise(q * 2.3 + in.prm.x) + 0.35 * vnoise(q * 5.1 - in.prm.x);
  let puff = 1.0 - smoothstep(0.3, 1.0, length(in.uv) + (n - 0.5) * 0.6);
  let a = 0.22 * smoothstep(0.0, 0.2, age) * (1.0 - smoothstep(0.35, 1.0, age)) * puff;
  let c = mix(in.col, vec3<f32>(0.020, 0.018, 0.016), smoothstep(0.0, 0.45, age));
  return vec4<f32>(c, a);
}

// ── Dust motes: world-locked hash positions in the dungeon box, slow curl-like drift, torch-lit glints.
@vertex fn dust_vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VOut {
  let t = X.camUp.w;
  let h = vec4<f32>(hash01(ii * 4u + 1u), hash01(ii * 4u + 2u), hash01(ii * 4u + 3u), hash01(ii * 4u + 4u));
  let ph = h * 6.2831853;
  let p = mix(X.dustMin.xyz, X.dustMax.xyz, h.xyz) + vec3<f32>(
    sin(t * 0.21 + ph.x) * 0.55 + sin(t * 0.53 + ph.y) * 0.15,
    cos(t * 0.17 + ph.y) * 0.35,
    sin(t * 0.13 + ph.z) * 0.45 + cos(t * 0.41 + ph.w) * 0.12);
  var lit = U.ambientSky.rgb * 0.35;
  let nL = min(u32(U.lightMeta.x), ${MAX_LIGHTS}u);
  for (var i = 0u; i < nL; i++) {
    let Lt = U.lights[i];
    let Lv = Lt.posRadius.xyz - p;
    lit += Lt.colInt.rgb * (Lt.colInt.w * lightAtten(max(dot(Lv, Lv), 1e-6), Lt.posRadius.w));
  }
  let twinkle = 0.55 + 0.45 * sin(t * (1.3 + h.x * 2.1) + h.z * 40.0);
  let c = quadCorner(vi);
  var o : VOut;
  o.clip = billboard(p, c, mix(0.011, 0.022, h.w));
  o.uv = c;
  o.prm = vec4<f32>(0.0);
  o.col = lit * (0.9 * twinkle);
  return o;
}

@fragment fn dust_fs(in : VOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.uv, in.uv);
  return vec4<f32>(in.col * exp(-r2 * 3.0) * (1.0 - smoothstep(0.7, 1.0, r2)), 0.0);
}

// ── Moonlight shafts: one ribbon per shaft, spun about its axis to face the camera (additive).
@vertex fn shaft_vs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> VOut {
  let S = shafts[ii];
  let c = quadCorner(vi);
  let v = c.y * 0.5 + 0.5;                               // 0 at the grate, 1 at the lower end
  let axis = normalize(S.botRad.xyz - S.topRad.xyz);
  let spine = mix(S.topRad.xyz, S.botRad.xyz, v);
  let rawSide = cross(axis, U.camPosTime.xyz - spine);
  let sLen = length(rawSide);
  // Looking straight down the beam (free orbit) has no defined side: fall back to a fixed one and fade.
  let side = select(normalize(vec3<f32>(axis.z, 0.0, -axis.x)), rawSide / max(sLen, 1e-4), sLen > 1e-4);
  let toMid = U.camPosTime.xyz - 0.5 * (S.topRad.xyz + S.botRad.xyz);
  let viewVis = smoothstep(0.10, 0.42, length(cross(axis, toMid)) / max(length(toMid), 1e-4));
  var o : VOut;
  o.clip = U.viewProj * vec4<f32>(spine + side * (c.x * mix(S.topRad.w, S.botRad.w, v)), 1.0);
  o.uv = vec2<f32>(c.x, v);
  o.prm = vec4<f32>(f32(ii) * 11.7 + 1.3, 0.0, 0.0, viewVis);
  o.col = S.colInt.rgb * S.colInt.w;
  return o;
}

@fragment fn shaft_fs(in : VOut) -> @location(0) vec4<f32> {
  let u = in.uv.x;
  let v = clamp(in.uv.y, 0.0, 1.0);
  let edge = pow(clamp(1.0 - u * u, 0.0, 1.0), 1.8);                 // soft round cross-section
  // Grate-bar striations, crisp near the grate and blurring into penumbra further down.
  let bars = 1.0 - mix(0.45, 0.12, v) * pow(clamp(0.5 + 0.5 * cos(u * PI * 3.0), 0.0, 1.0), 4.0);
  let vFade = smoothstep(0.0, 0.08, v) * mix(1.0, 0.24, pow(v, 0.85)) * (1.0 - smoothstep(0.76, 1.0, v));
  let dust = 0.76 + 0.34 * fbm3(vec2<f32>(u * 1.9 + in.prm.x, v * 2.5 - X.camUp.w * 0.14));   // slow drift
  return vec4<f32>(in.col * (edge * bars * vFade * dust * in.prm.w), 0.0);
}
`;

const BLUR_TAPS = computeBlurTaps(6, 3.0);
const WGSL_BLUR_BODY = BLUR_TAPS.offsets.map((o, i) => (i === 0
  ? `  var c = textureSampleLevel(tSrc, sLin, uv, 0.0).rgb * ${f8(BLUR_TAPS.weights[0])};`
  : `  c += (textureSampleLevel(tSrc, sLin, uv + d * ${f8(o)}, 0.0).rgb + textureSampleLevel(tSrc, sLin, uv - d * ${f8(o)}, 0.0).rgb) * ${f8(BLUR_TAPS.weights[i])};`)).join('\n');

// Half-res bloom (bright pass + separable 13-tap Gaussian in 7 bilinear fetches) and the filmic composite.
const WGSL_POST = WGSL_STRUCTS + WGSL_TONE + /* wgsl */`
struct PostUBO {
  p0 : vec4<f32>,   // x = 1/halfW, y = 1/halfH, z = blur spread (half-res texels per tap unit), w = frame index
  p1 : vec4<f32>,   // x = exposure, y = bloom strength, z = grain strength, w = vignette strength
  p2 : vec4<f32>,   // x = 1/fullW, y = 1/fullH, z = bloom threshold, w = bloom knee
};
@group(0) @binding(0) var<uniform> Q : PostUBO;
@group(0) @binding(1) var tSrc : texture_2d<f32>;
@group(0) @binding(2) var sLin : sampler;
@group(0) @binding(3) var tBloom : texture_2d<f32>;      // composite only

struct FSIn { @builtin(position) pos : vec4<f32>, @location(0) uv : vec2<f32> };

@vertex fn fullscreen_vs(@builtin(vertex_index) vi : u32) -> FSIn {
  let x = f32((vi << 1u) & 2u);
  let y = f32(vi & 2u);
  var o : FSIn;
  o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  o.uv = vec2<f32>(x, y);
  return o;
}

fn brightTap(uv : vec2<f32>, w : ptr<function, f32>) -> vec3<f32> {
  let c = textureSampleLevel(tSrc, sLin, uv, 0.0).rgb * Q.p1.x;
  let k = 1.0 / (1.0 + max(max(c.r, c.g), c.b));        // Karis weight: tames single-pixel fireflies
  *w += k;
  return c * k;
}

@fragment fn bloom_bright_fs(in : FSIn) -> @location(0) vec4<f32> {
  let d = Q.p2.xy;
  var w = 0.0;
  var c = brightTap(in.uv + vec2<f32>(-d.x, -d.y), &w) + brightTap(in.uv + vec2<f32>(d.x, -d.y), &w)
        + brightTap(in.uv + vec2<f32>(-d.x, d.y), &w) + brightTap(in.uv + vec2<f32>(d.x, d.y), &w);
  c /= max(w, 1e-4);
  let br = max(max(c.r, c.g), c.b);
  let knee = Q.p2.w;
  var soft = clamp(br - Q.p2.z + knee, 0.0, 2.0 * knee);
  soft = soft * soft / (4.0 * knee + 1e-4);
  return vec4<f32>(min(c * (max(soft, br - Q.p2.z) / max(br, 1e-4)), vec3<f32>(8.0)), 1.0);
}

fn blur(uv : vec2<f32>, d : vec2<f32>) -> vec3<f32> {
${WGSL_BLUR_BODY}
  return c;
}
@fragment fn bloom_blur_h_fs(in : FSIn) -> @location(0) vec4<f32> {
  return vec4<f32>(blur(in.uv, vec2<f32>(Q.p0.x * Q.p0.z, 0.0)), 1.0);
}
@fragment fn bloom_blur_v_fs(in : FSIn) -> @location(0) vec4<f32> {
  return vec4<f32>(blur(in.uv, vec2<f32>(0.0, Q.p0.y * Q.p0.z)), 1.0);
}

// Triangular-distributed noise with unit variance from one hash seed.
fn triNoise(seed : u32) -> f32 { return (hash01(seed) + hash01(seed ^ 0x68bc21ebu) - 1.0) * 2.449; }

// Composite: hdr·exposure + bloom, optical lens vignette, ACES, split-tone grade, IEC sRGB, 35mm film grain.
@fragment fn composite_fs(in : FSIn) -> @location(0) vec4<f32> {
  let hdr = textureSampleLevel(tSrc, sLin, in.uv, 0.0).rgb * Q.p1.x;
  let bloom = textureSampleLevel(tBloom, sLin, in.uv, 0.0).rgb;
  // Lens falloff in scene-linear light, aspect-weighted: corners lose p1.w, the floor centre ~1 %.
  let uvC = (in.uv * 2.0 - 1.0) * vec2<f32>(1.0, 0.85);
  let vig = 1.0 - smoothstep(0.55, 1.65, dot(uvC, uvC)) * Q.p1.w;
  let toned = aces((hdr + bloom * Q.p1.y) * vig);
  let Y = dot(toned, vec3<f32>(0.2126, 0.7152, 0.0722));
  let tint = mix(vec3<f32>(${lumaNorm(GRADE.shadowTint).map(f8).join(', ')}), vec3<f32>(${lumaNorm(GRADE.highlightTint).map(f8).join(', ')}),
                 smoothstep(${f8(GRADE.lo)}, ${f8(GRADE.hi)}, Y));
  let lin = toned * mix(vec3<f32>(1.0), tint, ${f8(GRADE.strength)});
  // 35mm grain, identical on R/G/B (no chroma speckle): 70 % in a 1080p-sized cell, so it keeps its
  // apparent size at 4K (wiki/camera.md), + 30 % per-pixel fine grain. Emulsion response: strongest in
  // shadows and midtones, rolled off in highlights and toward pure black.
  let f = u32(Q.p0.w);
  let cell = vec2<u32>(in.pos.xy / max(1.0, 1.0 / (max(Q.p2.y, 1e-5) * 1080.0)));
  let px = vec2<u32>(in.pos.xy);
  let n = 0.70 * triNoise(hashu(cell.x ^ hashu(cell.y ^ hashu(f))))
        + 0.30 * triNoise(hashu(px.x ^ hashu(px.y ^ hashu(f ^ 0x9e3779b9u))));
  let filmW = smoothstep(0.0, 0.055, Y + 0.012) * (1.0 - smoothstep(0.45, 0.95, Y));
  let g = n * Q.p1.z * filmW;
  return vec4<f32>(clamp(linearToSrgb(lin) + vec3<f32>(g), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

// ───────────────────────────── WebGPU renderer ─────────────────────────────

// Torchlit dungeon mood, matched to the NB3 plates (V2A): everything the plate does not cover (Prince,
// gate, plate, loose tiles, rooms seen through a doorway, the plates=0 fallback) is lit by this rig.
// Dim warm torch-bounce key (angled, ceiling-safe, §4.2: it also casts the dynamic shadows), indigo
// sky / warm floor-bounce hemisphere so recesses fall off cool, and a thin near-neutral haze (the
// plates carry their own atmosphere; a thick cool veil greys out the Prince).
const KEY_DIR = (() => { const v = [0.22, -0.78, 0.58], l = Math.hypot(...v); return Object.freeze(v.map((c) => c / l)); })();
const LIGHTING = Object.freeze({
  keyIntensity: 0.55, keyColor: [1.0, 0.76, 0.52], shadowBias: 0.0015,
  ambientSky: [0.026, 0.030, 0.050], ambientGnd: [0.050, 0.034, 0.020],
  hazeDensity: 0.012, hazeHeightFalloff: 0.35, hazeColor: [0.032, 0.028, 0.034], exposure: 1.5,
});
// Filmic post (exposed linear units). Cinema FX (off with cinemaFx = false): 35mm grain amplitude 1.7 %
// of full scale in the midtones (also dithers banding) and a 16 % optical corner falloff.
const POST = Object.freeze({
  bloomStrength: 0.28, bloomThreshold: 1.15, bloomKnee: 0.5, bloomSpread: 1.6,
  grainStrength: 0.017, vignetteStrength: 0.16,
});
// Plate blend constants (V2_plan §1.3–1.6; tolerance in meters).
const DUST_BOX = Object.freeze({ inset: 0.4, minY: -2.0, maxY: 2.2, minZ: 0.15, maxZ: 4.9 });
const VFX_TIME_WRAP = 3600;   // s; keeps procedural noise inputs small in f32
const SMOKE_PER_TORCH = 8, FIRE_PER_TORCH = 7;
const HDR_FORMAT = 'rgba16float';
const COMPRESSION_FEATURES = ['texture-compression-bc', 'texture-compression-astc', 'texture-compression-etc2'];

// Draw flags: which passes a draw takes part in besides the main pass.
const CAST = 1, DYN = 2, PLATE_RX = 4;

// det of the upper-left 3x3 of a column-major mat4: dot(c0, c1 × c2). < 0 means the transform mirrors.
const mat3Det = (m) =>
  m[0] * (m[5] * m[10] - m[6] * m[9]) + m[1] * (m[6] * m[8] - m[4] * m[10]) + m[2] * (m[4] * m[9] - m[5] * m[8]);

const setTranslation = (m, dx, dy, dz) => { m.set(IDENTITY); m[12] = dx; m[13] = dy; m[14] = dz; return m; };

/**
 * Creates the WebGPU renderer. See T4_plan §1.2 / V2_plan §1–3 for the returned API.
 * cinemaFx (P3_2; toggled live by setCinemaFx): tilt_3d foreground frame, moonlight shafts, film grain
 * and lens vignette. Throws if WebGPU is unavailable or shader / pipeline creation fails validation.
 */
export async function createRenderer3D({
  canvas,
  priors,
  clearColor = [0.03, 0.03, 0.04, 1.0],
  msaa = 4,
  shadowSize = 1024,
  ktx2ManifestUrl = null,
  cinemaFx = true,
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
  cinemaFx = !!cinemaFx;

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

  function solidTexture(rgba, texFormat = 'rgba8unorm') {
    const tex = device.createTexture({ size: [1, 1], format: texFormat, usage: TU.TEXTURE_BINDING | TU.COPY_DST });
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
  const [staticMod, skinMod, plateDepthMod, gainMod, vfxMod, postMod] = await Promise.all([
    compile(WGSL_STATIC, 'renderer_3d.static'), compile(WGSL_SKIN, 'renderer_3d.skin'),
    compile(WGSL_PLATE_DEPTH, 'renderer_3d.plate_depth'), compile(WGSL_GAIN, 'renderer_3d.gain'),
    compile(WGSL_VFX, 'renderer_3d.vfx'), compile(WGSL_POST, 'renderer_3d.post'),
  ]);

  device.pushErrorScope('validation');

  // ── Static resources
  const sceneUBO = device.createBuffer({ size: SCENE_UBO_BYTES, usage: BU.UNIFORM | BU.COPY_DST });
  const plateUBO = device.createBuffer({ size: PLATE_UBO_BYTES, usage: BU.UNIFORM | BU.COPY_DST });
  const vfxUBO = device.createBuffer({ size: VFX_UBO_BYTES, usage: BU.UNIFORM | BU.COPY_DST });
  const postUBO = device.createBuffer({ size: POST_UBO_BYTES, usage: BU.UNIFORM | BU.COPY_DST });
  const instanceBuf = device.createBuffer({ size: MAX_INSTANCES * INSTANCE_STRIDE_BYTES, usage: BU.STORAGE | BU.COPY_DST });
  const boneInit = new Float32Array(MAX_BONES * 16);
  for (let b = 0; b < MAX_BONES; b++) boneInit.set(IDENTITY, b * 16);
  const boneBuf = makeBuffer(boneInit, BU.STORAGE);

  const depthTarget = (size) => device.createTexture({ size, format: 'depth32float', usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
  const shadowTex = depthTarget([shadowSize, shadowSize]);
  const shadowView = shadowTex.createView();
  const dynShadowTex = depthTarget([shadowSize, shadowSize]);   // dynamic casters only (plate modulation)
  const dynShadowView = dynShadowTex.createView();
  const shadowSampler = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
  const matSampler = device.createSampler({
    addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8,
  });
  const clampSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });   // clamp-to-edge
  const fallback = {
    alb: solidTexture([255, 255, 255, 255]).createView(),
    nrm: solidTexture([128, 128, 255, 255]).createView(),
    orm: solidTexture([255, 204, 0, 255]).createView(),    // ao 1, roughness 0.8, metallic 0
    black: solidTexture([0, 0, 0, 255], 'rgba8unorm-srgb').createView(),
    depth: depthTarget([1, 1]).createView(),
  };
  // Plate gain calibration targets (fixed size, shared by every room; zero-initialised → gain 1).
  const calibTarget = (size) => device.createTexture({ size, format: HDR_FORMAT, usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
  const [calibPlateView, calibPbrView, gainPlateView, gainPbrView, gainPlateAllView, gainPbrAllView] =
    [CALIB_SIZE, CALIB_SIZE, GAIN_GRID, GAIN_GRID, [1, 1], [1, 1]].map((size) => calibTarget(size).createView());
  const calibDepthView = device.createTexture({ size: CALIB_SIZE, format: 'depth24plus', usage: TU.RENDER_ATTACHMENT }).createView();

  const graybox = buildPriorsGraybox(priors);
  const grayMesh = uploadMesh(graybox.vertices, graybox.indices);
  const unitBox = buildUnitBoxMesh();
  const boxMesh = uploadMesh(unitBox.vertices, unitBox.indices);
  const fgFrame = buildForegroundFrameMesh(priors);
  const fgMesh = uploadMesh(fgFrame.vertices, fgFrame.indices);
  const fgRangeByRoom = new Map(fgFrame.rooms.map((r) => [r.roomId, r]));
  const moon = buildMoonShafts(priors);
  const shaftCount = moon.shafts.length;
  const shaftBuf = makeBuffer(shaftCount ? moon.data : new Float32Array(SHAFT_FLOATS), BU.STORAGE);   // never 0-sized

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
  const plateBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_V | VIS_F, buffer: { type: 'uniform' } },   // calib_vs projects with the plate camera
    ...texEntries(1),
    { binding: 5, visibility: VIS_F, texture: { sampleType: 'depth' } },
    { binding: 6, visibility: VIS_F, texture: { sampleType: 'depth' } },
    ...[7, 8, 9, 10].map((binding) => ({ binding, visibility: VIS_F, texture: { sampleType: 'float' } })),
  ] });
  const gainBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_F, texture: { sampleType: 'unfilterable-float' } },
    { binding: 1, visibility: VIS_F, texture: { sampleType: 'unfilterable-float' } },
  ] });
  const plateDepthBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_V, buffer: { type: 'uniform' } },
    { binding: 1, visibility: VIS_V, buffer: { type: 'read-only-storage' } },
  ] });
  const vfxBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_V | VIS_F, buffer: { type: 'uniform' } },
    { binding: 1, visibility: VIS_V | VIS_F, buffer: { type: 'uniform' } },
    { binding: 2, visibility: VIS_V, buffer: { type: 'read-only-storage' } },   // moonlight shafts
  ] });
  const postBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_F, buffer: { type: 'uniform' } },
    { binding: 1, visibility: VIS_F, texture: { sampleType: 'float' } },
    { binding: 2, visibility: VIS_F, sampler: { type: 'filtering' } },
  ] });
  const compositeBGL = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VIS_F, buffer: { type: 'uniform' } },
    { binding: 1, visibility: VIS_F, texture: { sampleType: 'float' } },
    { binding: 2, visibility: VIS_F, sampler: { type: 'filtering' } },
    { binding: 3, visibility: VIS_F, texture: { sampleType: 'float' } },
  ] });

  const shadowSceneBG = device.createBindGroup({ layout: shadowSceneBGL, entries: [
    { binding: 0, resource: { buffer: sceneUBO } }, { binding: 1, resource: { buffer: instanceBuf } },
  ] });
  const mainSceneBG = device.createBindGroup({ layout: mainSceneBGL, entries: [
    { binding: 0, resource: { buffer: sceneUBO } }, { binding: 1, resource: { buffer: instanceBuf } },
    { binding: 2, resource: shadowView }, { binding: 3, resource: shadowSampler },
  ] });
  const plateDepthBG = device.createBindGroup({ layout: plateDepthBGL, entries: [
    { binding: 0, resource: { buffer: plateUBO, size: 64 } }, { binding: 1, resource: { buffer: instanceBuf } },
  ] });
  const vfxBG = device.createBindGroup({ layout: vfxBGL, entries: [
    { binding: 0, resource: { buffer: sceneUBO } }, { binding: 1, resource: { buffer: vfxUBO } },
    { binding: 2, resource: { buffer: shaftBuf } },
  ] });
  const gainSrcBG = (plateView, pbrView) => device.createBindGroup({ layout: gainBGL, entries: [
    { binding: 0, resource: plateView }, { binding: 1, resource: pbrView },
  ] });
  const gainBG = gainSrcBG(calibPlateView, calibPbrView), gainGlobalBG = gainSrcBG(gainPlateView, gainPbrView);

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
  const gainViews = [gainPlateView, gainPbrView, gainPlateAllView, gainPbrAllView];
  const makePlateBG = (base, torch, nrm, plateDepth, gains = gainViews) => device.createBindGroup({ layout: plateBGL, entries: [
    { binding: 0, resource: { buffer: plateUBO } }, { binding: 1, resource: base }, { binding: 2, resource: torch },
    { binding: 3, resource: nrm }, { binding: 4, resource: clampSampler },
    { binding: 5, resource: dynShadowView }, { binding: 6, resource: plateDepth },
    ...gains.map((resource, i) => ({ binding: 7 + i, resource })),
  ] });
  const defaultMatBG = makeMaterialBG(fallback);
  const defaultSkinBG = makeSkinBG(fallback);
  const defaultPlateBG = makePlateBG(fallback.black, fallback.black, fallback.nrm, fallback.depth, gainViews.map(() => fallback.black));

  // ── Pipelines (async: compiled before the first frame, so nothing JITs mid-game)
  const attr = (shaderLocation, offset, fmt) => ({ shaderLocation, offset, format: fmt });
  const staticVBL = [{ arrayStride: HMESH_STRIDE, attributes: [
    attr(0, 0, 'float32x3'), attr(1, 12, 'float32x3'), attr(2, 24, 'float32x2'), attr(3, 32, 'float32x4'),
  ] }];
  const skinVBL = [{ arrayStride: HSKIN_STRIDE, attributes: [
    attr(0, 0, 'float32x3'), attr(1, 12, 'float32x3'), attr(2, 24, 'float32x2'), attr(3, 32, 'uint8x4'), attr(4, 36, 'unorm8x4'),
  ] }];
  const shadowDepth = { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5 };
  const mainDepth = { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' };
  const vfxDepth = { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' };
  const ADD = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } };
  const OVER = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } };
  const PREMUL = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } };
  const layout = (bgls) => device.createPipelineLayout({ bindGroupLayouts: bgls });
  const tri = (cullMode) => ({ topology: 'triangle-list', frontFace: 'ccw', cullMode });
  const depthPipe = (module, entryPoint, buffers, bgls, cullMode, depthStencil = shadowDepth) => device.createRenderPipelineAsync({
    layout: layout(bgls), vertex: { module, entryPoint, buffers }, primitive: tri(cullMode), depthStencil,
  });
  const mainPipe = (module, vs, fs, buffers, bgls, cullMode) => device.createRenderPipelineAsync({
    layout: layout(bgls), vertex: { module, entryPoint: vs, buffers }, fragment: { module, entryPoint: fs, targets: [{ format: HDR_FORMAT }] },
    primitive: tri(cullMode), depthStencil: mainDepth, multisample: { count: msaa },
  });
  const vfxPipe = (vs, fs, blend) => device.createRenderPipelineAsync({
    layout: layout([vfxBGL]), vertex: { module: vfxMod, entryPoint: vs }, fragment: { module: vfxMod, entryPoint: fs, targets: [{ format: HDR_FORMAT, blend }] },
    primitive: tri('none'), depthStencil: vfxDepth, multisample: { count: msaa },
  });
  const gainPipe = (fs) => device.createRenderPipelineAsync({
    layout: layout([gainBGL]), vertex: { module: gainMod, entryPoint: 'gain_vs' },
    fragment: { module: gainMod, entryPoint: fs, targets: [{ format: HDR_FORMAT }, { format: HDR_FORMAT }] },
    primitive: tri('none'),
  });
  const postPipe = (fs, bgl, target) => device.createRenderPipelineAsync({
    layout: layout([bgl]), vertex: { module: postMod, entryPoint: 'fullscreen_vs' }, fragment: { module: postMod, entryPoint: fs, targets: [{ format: target }] },
    primitive: tri('none'),
  });
  let pipes;
  try {
    pipes = await Promise.all([
      depthPipe(staticMod, 'static_shadow_vs', staticVBL, [shadowSceneBGL], 'back'),
      depthPipe(skinMod, 'skin_shadow_vs', skinVBL, [shadowSceneBGL, skinBGL], 'none'),
      mainPipe(staticMod, 'static_vs', 'static_fs', staticVBL, [mainSceneBGL, materialBGL, plateBGL], 'back'),
      mainPipe(skinMod, 'skin_vs', 'skin_fs', skinVBL, [mainSceneBGL, skinBGL], 'none'),
      depthPipe(plateDepthMod, 'plate_depth_vs', [{ arrayStride: HMESH_STRIDE, attributes: [attr(0, 0, 'float32x3')] }],
        [plateDepthBGL], 'back', { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' }),
      device.createRenderPipelineAsync({
        layout: layout([mainSceneBGL, materialBGL, plateBGL]),
        vertex: { module: staticMod, entryPoint: 'calib_vs', buffers: staticVBL },
        fragment: { module: staticMod, entryPoint: 'calib_fs', targets: [{ format: HDR_FORMAT }, { format: HDR_FORMAT }] },
        primitive: tri('back'), depthStencil: mainDepth,
      }),
      gainPipe('gain_reduce_fs'),
      gainPipe('gain_global_fs'),
      vfxPipe('smoke_vs', 'smoke_fs', OVER),
      vfxPipe('fire_vs', 'fire_fs', PREMUL),
      vfxPipe('dust_vs', 'dust_fs', ADD),
      vfxPipe('shaft_vs', 'shaft_fs', ADD),
      postPipe('bloom_bright_fs', postBGL, HDR_FORMAT),
      postPipe('bloom_blur_h_fs', postBGL, HDR_FORMAT),
      postPipe('bloom_blur_v_fs', postBGL, HDR_FORMAT),
      postPipe('composite_fs', compositeBGL, format),
    ]);
  } catch (err) {
    await device.popErrorScope().catch(() => null);
    failInit(`pipeline creation failed: ${err?.message ?? err}`);
  }
  const [staticShadowPipe, skinShadowPipe, staticMainPipe, skinMainPipe, plateDepthPipe, calibPipe, gainReducePipe, gainGlobalPipe,
    smokePipe, firePipe, dustPipe, shaftPipe, brightPipe, blurHPipe, blurVPipe, compositePipe] = pipes;

  const initErr = await device.popErrorScope();
  if (initErr) failInit(`init validation failed: ${initErr.message}`);

  if (ktx2ManifestUrl) {
    const at = ktx2ManifestUrl.indexOf('scenes/');
    ktx2Loader = await createKtx2Loader(device, { manifestUrl: ktx2ManifestUrl, basePrefix: at > 0 ? ktx2ManifestUrl.slice(0, at) : '' });
  }

  // ── Per-frame CPU state (allocated once: zero-GC render loop)
  const uboF32 = new Float32Array(SCENE_UBO_FLOATS);
  const instF32 = new Float32Array(MAX_INSTANCES * INSTANCE_FLOATS);
  const plateF32 = new Float32Array(PLATE_UBO_FLOATS);
  const vfxF32 = new Float32Array(VFX_UBO_FLOATS);
  const postF32 = new Float32Array(POST_UBO_FLOATS);
  const shadowVP = new Float32Array(16);
  const submitList = [null];
  let shadowRoomId = null, frameIndex = 0;

  const roomById = new Map(priors.rooms.map((r) => [r.id, r]));
  const roomSpans = new Map(priors.rooms.map((r) => [r.id, plateRoomSpan(r, priors.rooms, PLATE.xPad)]));
  const solidParams = graybox.solids.map((s) => {
    const m = MATERIAL_PALETTE[s.material] ?? MATERIAL_PALETTE.default;
    return { modelMat: new Float32Array(16), baseColor: m.baseColor, roughness: m.roughness, metallic: m.metallic, texMix: 0, styleId: m.styleId, emissive: ZERO3 };
  });
  const torches = priors.torches ?? [];
  if (torches.length > MAX_LIGHTS) console.warn(`[renderer_3d] ${torches.length} torches; only the first ${MAX_LIGHTS} emit light`);
  const lights = torches.slice(0, MAX_LIGHTS).map(() => ({ pos: ZERO3, radius: 0, color: ZERO3, intensity: 0 }));
  const IRON = MATERIAL_PALETTE.iron_spikes;
  const torchParams = { modelMat: new Float32Array(16), baseColor: IRON.baseColor, roughness: IRON.roughness, metallic: IRON.metallic, emissive: ZERO3 };
  const meshParams = { modelMat: new Float32Array(16), baseColor: ZERO3, roughness: 0.8, metallic: 0, texMix: 0, styleId: 0, plateMix: 0 };
  const fgParams = { modelMat: IDENTITY, baseColor: FG.baseColor, roughness: FG.roughness, metallic: 0, texMix: 0, styleId: FG.styleId, emissive: ZERO3, plateMix: 0 };
  const dummyParts = [];
  const sceneParams = {
    ...LIGHTING, viewProj: null, lightVP: shadowVP, camPos: null, simTime: 0, keyDir: KEY_DIR,
    shadowTexelSize: 1 / shadowSize, lights,
  };
  const princePos = [0, 0, 0];
  const plateParams = {
    viewProj: IDENTITY, eye: ZERO3, torchGain: 0, right: ZERO3, enabled: 0, up: ZERO3, dynShadow: PLATE.dynShadow,
    fwd: ZERO3, microNormal: 0, roomMinX: 0, roomMaxX: 0, xFade: PLATE.xFade, featherTexels: PLATE.featherTexels, princePos, contact: 0,
    contactRx: PLATE.contactRx, contactRy: PLATE.contactRy,
    depthB: 0, depthTol: PLATE.depthTol, depthSlope: 0, depthValid: 0,
  };
  const WHITE = [1, 1, 1];

  // Dust box spans every room (motes are world-locked, so all rooms are populated in free_orbit).
  let dustMinX = Infinity, dustMaxX = -Infinity;
  for (const r of priors.rooms) { dustMinX = Math.min(dustMinX, r.bounds.min[0]); dustMaxX = Math.max(dustMaxX, r.bounds.max[0]); }
  vfxF32.set([dustMinX + DUST_BOX.inset, DUST_BOX.minY, DUST_BOX.minZ, DUST_MOTES], 16);
  vfxF32.set([dustMaxX - DUST_BOX.inset, DUST_BOX.maxY, DUST_BOX.maxZ, 0], 20);

  // Main-pass clear: the display-referred clear colour mapped back through the composite's tone curve.
  const exposure = LIGHTING.exposure;
  const clearLin = (c) => invAcesFilm(srgbToLinear(c)) / exposure;

  // Draw list: { vb, ib, firstIndex, indexCount, firstInstance, instanceCount, flags, bg }.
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
  function pushDraw(mesh, firstIndex, indexCount, firstInstance, instanceCountN, flags, bg) {
    if (drawCount === draws.length) draws.push({});
    const d = draws[drawCount++];
    d.vb = mesh.vb; d.ib = mesh.ib; d.firstIndex = firstIndex; d.indexCount = indexCount;
    d.firstInstance = firstInstance; d.instanceCount = instanceCountN; d.flags = flags; d.bg = bg;
  }

  let roomMeshes = [];
  let grayboxVisible = true;
  let character = null, characterSkinBG = defaultSkinBG;

  // Room plates: roomId → { bg, torchGain, proj, micro, depthB, texelAngle }. Textures are owned here.
  let plates = new Map(), plateTextures = [], plateGen = 0;
  let plateDepthTex = null, plateDepthRoomId = null;

  const hdrClear = { r: clearLin(clearColor[0]), g: clearLin(clearColor[1]), b: clearLin(clearColor[2]), a: 1 };
  const colorAttachment = { view: null, resolveTarget: undefined, loadOp: 'clear', storeOp: msaa > 1 ? 'discard' : 'store', clearValue: hdrClear };
  const mainPassDesc = {
    colorAttachments: [colorAttachment],
    depthStencilAttachment: { view: null, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  };
  const depthPass = (view) => ({
    colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  const shadowPassDesc = depthPass(shadowView);
  const dynShadowPassDesc = depthPass(dynShadowView);
  const plateDepthPassDesc = depthPass(null);
  const calibClear = (view) => ({ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } });
  const calibPassDesc = {
    colorAttachments: [calibClear(calibPlateView), calibClear(calibPbrView)],
    depthStencilAttachment: { view: calibDepthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  };
  const gainPassDesc = { colorAttachments: [calibClear(gainPlateView), calibClear(gainPbrView)] };
  const gainGlobalPassDesc = { colorAttachments: [calibClear(gainPlateAllView), calibClear(gainPbrAllView)] };
  const screenPass = () => ({ colorAttachments: [{ view: null, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
  const brightPassDesc = screenPass(), blurHPassDesc = screenPass(), blurVPassDesc = screenPass(), compositePassDesc = screenPass();

  // ── Screen-sized targets & post bind groups: created ONLY here (never in render()).
  let width = 0, height = 0, halfW = 1, halfH = 1;
  let depthTex = null, hdrMsaaTex = null, hdrTex = null, bloomTexA = null, bloomTexB = null;
  let brightBG = null, blurHBG = null, blurVBG = null, compositeBG = null;
  const postBG = (view) => device.createBindGroup({ layout: postBGL, entries: [
    { binding: 0, resource: { buffer: postUBO } }, { binding: 1, resource: view }, { binding: 2, resource: clampSampler },
  ] });

  function resize(w, h) {
    if (destroyed) return;
    const maxDim = device.limits.maxTextureDimension2D;
    w = Math.min(Math.max(1, Math.floor(w) || 1), maxDim);
    h = Math.min(Math.max(1, Math.floor(h) || 1), maxDim);
    if (canvas.width !== w) canvas.width = w;   // restore even when attachments are reused (e.g. width set to 0)
    if (canvas.height !== h) canvas.height = h;
    if (w === width && h === height && depthTex) return;
    width = w; height = h;
    halfW = Math.max(1, w >> 1); halfH = Math.max(1, h >> 1);
    for (const t of [depthTex, hdrMsaaTex, hdrTex, bloomTexA, bloomTexB]) t?.destroy();
    const target = (size, sampleCount = 1) => device.createTexture({
      size, format: HDR_FORMAT, sampleCount, usage: TU.RENDER_ATTACHMENT | (sampleCount > 1 ? 0 : TU.TEXTURE_BINDING),
    });
    depthTex = device.createTexture({ size: [w, h], format: 'depth24plus', sampleCount: msaa, usage: TU.RENDER_ATTACHMENT });
    hdrMsaaTex = msaa > 1 ? target([w, h], msaa) : null;
    hdrTex = target([w, h]);
    bloomTexA = target([halfW, halfH]);
    bloomTexB = target([halfW, halfH]);
    const hdrView = hdrTex.createView(), bloomA = bloomTexA.createView(), bloomB = bloomTexB.createView();
    mainPassDesc.depthStencilAttachment.view = depthTex.createView();
    colorAttachment.view = msaa > 1 ? hdrMsaaTex.createView() : hdrView;
    colorAttachment.resolveTarget = msaa > 1 ? hdrView : undefined;
    brightPassDesc.colorAttachments[0].view = bloomA;   // hdr → A (half res)
    blurHPassDesc.colorAttachments[0].view = bloomB;    // A → B
    blurVPassDesc.colorAttachments[0].view = bloomA;    // B → A
    brightBG = postBG(hdrView);
    blurHBG = postBG(bloomA);
    blurVBG = postBG(bloomB);
    compositeBG = device.createBindGroup({ layout: compositeBGL, entries: [
      { binding: 0, resource: { buffer: postUBO } }, { binding: 1, resource: hdrView },
      { binding: 2, resource: clampSampler }, { binding: 3, resource: bloomA },
    ] });
  }
  resize(canvas.width, canvas.height);

  // mask 0: every draw, else only draws carrying `mask`; `materials` binds each draw's material group
  // (main and calibration passes; depth-only passes skip it).
  function drawList(pass, mask, materials = !mask) {
    let vb = null, ib = null, bg = null;
    for (let i = 0; i < drawCount; i++) {
      const d = draws[i];
      if (mask && !(d.flags & mask)) continue;
      if (d.vb !== vb) { vb = d.vb; pass.setVertexBuffer(0, vb); }
      if (d.ib !== ib) { ib = d.ib; pass.setIndexBuffer(ib, 'uint32'); }
      if (materials && d.bg !== bg) { bg = d.bg; pass.setBindGroup(1, bg); }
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

  function fullscreen(enc, desc, pipe, bg) {
    const p = enc.beginRenderPass(desc);
    p.setPipeline(pipe);
    p.setBindGroup(0, bg);
    p.draw(3);
    p.end();
    drawCalls++;
  }

  function packFramePlate(plate, room, roomId, playerPose, simTime) {
    const pp = plateParams;
    if (plate) {
      pp.viewProj = plate.proj.viewProj; pp.eye = plate.proj.eye; pp.right = plate.proj.right; pp.up = plate.proj.up; pp.fwd = plate.proj.fwd;
      pp.enabled = 1;
      pp.torchGain = plate.torchGain * computeRoomFlicker(torches, roomId, simTime);
      pp.microNormal = plate.micro;
      pp.depthB = plate.depthB;
      pp.depthSlope = plate.texelAngle;
      pp.depthValid = 1;
    } else {
      pp.viewProj = IDENTITY; pp.eye = ZERO3; pp.right = ZERO3; pp.up = ZERO3; pp.fwd = ZERO3;
      pp.enabled = 0; pp.torchGain = 0; pp.microNormal = 0; pp.depthB = 0; pp.depthSlope = 0; pp.depthValid = 0;
    }
    const span = roomSpans.get(room.id);   // indexed, not destructured: no per-frame iterator garbage
    pp.roomMinX = span[0]; pp.roomMaxX = span[1];
    if (playerPose) {
      princePos[0] = playerPose.x; princePos[1] = playerPose.y ?? 0; princePos[2] = playerPose.z;
      pp.contact = PLATE.contact;
    } else {
      pp.contact = 0;
    }
    packPlateUBO(plateF32, pp);
  }

  function packFrameVfx(view, simTime) {
    const t = simTime % VFX_TIME_WRAP;
    if (view) {
      vfxF32[0] = view[0]; vfxF32[1] = view[4]; vfxF32[2] = view[8];     // camera right (view row 0)
      vfxF32[4] = view[1]; vfxF32[5] = view[5]; vfxF32[6] = view[9];     // camera up (view row 1)
    } else {
      vfxF32[0] = 1; vfxF32[1] = 0; vfxF32[2] = 0; vfxF32[4] = 0; vfxF32[5] = 0; vfxF32[6] = 1;
    }
    vfxF32[3] = lights.length; vfxF32[7] = t;
    for (let i = 0; i < MAX_LIGHTS; i++) vfxF32[8 + i] = i < lights.length ? torchFlicker(i, simTime) : 1;
  }

  function packFramePost() {
    postF32[0] = 1 / halfW; postF32[1] = 1 / halfH; postF32[2] = POST.bloomSpread * Math.max(1, height / 1080); postF32[3] = frameIndex;
    postF32[4] = exposure; postF32[5] = POST.bloomStrength;
    postF32[6] = cinemaFx ? POST.grainStrength : 0; postF32[7] = cinemaFx ? POST.vignetteStrength : 0;
    postF32[8] = 1 / width; postF32[9] = 1 / height; postF32[10] = POST.bloomThreshold; postF32[11] = POST.bloomKnee;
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
    const room = roomById.get(roomId) ?? priors.rooms[0];
    if (roomId !== shadowRoomId) {
      computeRoomShadowVP(room.bounds, KEY_DIR, shadowVP);
      shadowRoomId = roomId;
    }
    const plate = plates.get(roomId) ?? null;

    drawCount = 0; instanceCount = 0; drawCalls = 0;

    // Cinema foreground frame of the active room (tilt_3d only; room_2d and free_orbit stay unframed).
    // First in the main pass so it early-Z rejects the room behind it; flags 0: it never casts a shadow
    // and never enters the plate-depth or calibration passes.
    if (cinemaFx && cameraState.mode === 'tilt_3d' && hideCutaway) {
      const fg = fgRangeByRoom.get(room.id), slot = allocSlots(1);
      if (slot >= 0) {
        packInstance(instF32, slot, fgParams);
        pushDraw(fgMesh, fg.firstIndex, fg.indexCount, slot, 1, 0, defaultMatBG);
      }
    }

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
        pushDraw(grayMesh, s.firstIndex, s.indexCount, slot, 1, s.cutaway ? 0 : CAST, defaultMatBG);
      }
    }

    // Loaded .hmesh room meshes (optionally riding a dynamic solid's offset). Static entries may show the plate.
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
      meshParams.plateMix = e.plateReceiver ? 1 : 0;
      packInstance(instF32, slot, meshParams);
      pushDraw(e.mesh, 0, e.mesh.nIdx, slot, 1, e.cutaway ? 0 : e.plateReceiver ? CAST | PLATE_RX : CAST | DYN, e.materialBG ?? defaultMatBG);
    }
    meshParams.plateMix = 0;

    // Torches: flickering point lights; box sconces only for the graybox (Blender art ships its own).
    for (let i = 0; i < lights.length; i++) {
      const t = torches[i], L = lights[i];
      L.pos = t.pos; L.radius = t.radius; L.color = t.color; L.intensity = t.intensity * torchFlicker(i, simTime);
    }
    const nT = torches.length;
    const sconce0 = grayboxVisible && nT ? allocSlots(nT) : -1;
    if (sconce0 >= 0) {
      for (let i = 0; i < nT; i++) {
        const p = torches[i].pos;
        boxMatrix(torchParams.modelMat, p[0], p[1] + 0.13, p[2] - 0.16, 0.10, 0.36, 0.12);
        packInstance(instF32, sconce0 + i, torchParams);
      }
      pushDraw(boxMesh, 0, BOX_INDICES, sconce0, nT, CAST, defaultMatBG);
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
        meshParams.styleId = HERO_STYLE;
        packInstance(instF32, charSlot, meshParams);
        meshParams.styleId = 0;
      }
    } else if (playerPose) {
      const parts = buildDummyParts(playerPose, simTime, dummyParts);
      const p0 = allocSlots(parts.length);
      if (p0 >= 0) {
        for (let i = 0; i < parts.length; i++) packInstance(instF32, p0 + i, parts[i]);
        pushDraw(boxMesh, 0, BOX_INDICES, p0, DUMMY_BODY_PARTS, CAST | DYN, defaultMatBG);
        const nMarkers = parts.length - DUMMY_BODY_PARTS;
        if (nMarkers > 0) pushDraw(boxMesh, 0, BOX_INDICES, p0 + DUMMY_BODY_PARTS, nMarkers, 0, defaultMatBG);
      }
    }

    sceneParams.viewProj = cameraState.viewProj;
    sceneParams.camPos = cameraState.eye;
    sceneParams.simTime = simTime;
    const grounded = !!playerPose && playerPose.grounded !== false;   // no foot occlusion mid-air
    sceneParams.heroFootZ = grounded ? playerPose.z : 0;
    sceneParams.heroFootAO = grounded ? HERO.footAO : 0;
    packSceneUBO(uboF32, sceneParams);
    packFramePlate(plate, room, roomId, playerPose, simTime);
    packFrameVfx(cameraState.view, simTime);
    packFramePost();
    frameIndex = (frameIndex + 1) % 65536;
    device.queue.writeBuffer(sceneUBO, 0, uboF32);
    device.queue.writeBuffer(plateUBO, 0, plateF32);
    device.queue.writeBuffer(vfxUBO, 0, vfxF32);
    device.queue.writeBuffer(postUBO, 0, postF32);
    if (instanceCount > 0) device.queue.writeBuffer(instanceBuf, 0, instF32, 0, instanceCount * INSTANCE_FLOATS);

    const enc = device.createCommandEncoder();
    const sp = enc.beginRenderPass(shadowPassDesc);
    sp.setPipeline(staticShadowPipe);
    sp.setBindGroup(0, shadowSceneBG);
    drawList(sp, CAST);
    if (charSlot >= 0) drawCharacter(sp, skinShadowPipe, charSlot);
    sp.end();

    if (plate) {
      // Dynamic-only key shadow, so the plate's baked static shadows are never darkened twice.
      const dp = enc.beginRenderPass(dynShadowPassDesc);
      dp.setPipeline(staticShadowPipe);
      dp.setBindGroup(0, shadowSceneBG);
      drawList(dp, DYN);
      if (charSlot >= 0) drawCharacter(dp, skinShadowPipe, charSlot);
      dp.end();
      // Static depth from the plate camera and the plate ↔ PBR gain calibration: static geometry never
      // moves, so only on room / asset change.
      if (plateDepthRoomId !== roomId) {
        const pd = enc.beginRenderPass(plateDepthPassDesc);
        pd.setPipeline(plateDepthPipe);
        pd.setBindGroup(0, plateDepthBG);
        drawList(pd, PLATE_RX);
        pd.end();
        const cp = enc.beginRenderPass(calibPassDesc);
        cp.setPipeline(calibPipe);
        cp.setBindGroup(0, mainSceneBG);
        cp.setBindGroup(2, plate.bg);
        drawList(cp, PLATE_RX, true);
        cp.end();
        fullscreen(enc, gainPassDesc, gainReducePipe, gainBG);
        fullscreen(enc, gainGlobalPassDesc, gainGlobalPipe, gainGlobalBG);
        plateDepthRoomId = roomId;
      }
    }

    const mp = enc.beginRenderPass(mainPassDesc);
    mp.setPipeline(staticMainPipe);
    mp.setBindGroup(0, mainSceneBG);
    mp.setBindGroup(2, plate ? plate.bg : defaultPlateBG);
    drawList(mp, 0);
    if (charSlot >= 0) drawCharacter(mp, skinMainPipe, charSlot);
    mp.setBindGroup(0, vfxBG);
    if (cinemaFx && shaftCount > 0) {
      mp.setPipeline(shaftPipe); mp.draw(6, shaftCount);
      drawCalls++;
    }
    if (lights.length > 0) {
      mp.setPipeline(smokePipe); mp.draw(6, lights.length * SMOKE_PER_TORCH);
      mp.setPipeline(firePipe); mp.draw(6, lights.length * FIRE_PER_TORCH);
      drawCalls += 2;
    }
    mp.setPipeline(dustPipe); mp.draw(6, DUST_MOTES);
    drawCalls++;
    mp.end();

    fullscreen(enc, brightPassDesc, brightPipe, brightBG);
    fullscreen(enc, blurHPassDesc, blurHPipe, blurHBG);
    fullscreen(enc, blurVPassDesc, blurVPipe, blurVBG);
    compositePassDesc.colorAttachments[0].view = context.getCurrentTexture().createView();
    fullscreen(enc, compositePassDesc, compositePipe, compositeBG);
    submitList[0] = enc.finish();
    device.queue.submit(submitList);
    submitList[0] = null;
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

  // Plate images keep their exact encoded bytes (no colour-space conversion / premultiply).
  async function decodePlateImage(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return createImageBitmap(await res.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  }

  // Loads one room's (base, torch, nrm) bitmaps. A missing base skips the room; a missing torch or
  // normal layer falls back to black / flat. Returns { d, base, torch, nrm } bitmaps or null.
  async function decodeRoomPlate(d) {
    const [base, torch, nrm] = await Promise.allSettled([
      decodePlateImage(d.baseUrl),
      d.torchUrl ? decodePlateImage(d.torchUrl) : Promise.resolve(null),
      d.normalUrl ? decodePlateImage(d.normalUrl) : Promise.resolve(null),
    ]);
    const ok = (r, what) => {
      if (r.status === 'fulfilled') return r.value;
      console.warn(`[renderer_3d] plate ${d.roomId} ${what} unavailable (${r.reason?.message ?? r.reason})`);
      return null;
    };
    const out = { d, base: ok(base, 'base'), torch: ok(torch, 'torch'), nrm: ok(nrm, 'normal') };
    if (!out.base) { out.torch?.close?.(); out.nrm?.close?.(); return null; }
    return out;
  }

  function closeBitmaps(list) {
    for (const r of list) { r?.base?.close?.(); r?.torch?.close?.(); r?.nrm?.close?.(); }
  }

  function uploadBitmap(bmp, texFormat, owned) {
    const tex = device.createTexture({
      size: [bmp.width, bmp.height], format: texFormat, usage: TU.TEXTURE_BINDING | TU.COPY_DST | TU.RENDER_ATTACHMENT,
    });
    device.queue.copyExternalImageToTexture({ source: bmp }, { texture: tex }, [bmp.width, bmp.height]);
    bmp.close?.();
    owned.push(tex);
    return tex.createView();
  }

  function dropPlates() {
    for (const t of plateTextures) t.destroy();
    plateDepthTex?.destroy();
    plates = new Map(); plateTextures = []; plateDepthTex = null; plateDepthRoomId = null;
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

    // entries: [{ mesh, materialBG?, roomId?, cutaway?, dynamic?, solidId?, modelMat? }]; null reverts to graybox.
    // Static entries (not cutaway / dynamic / riding a solid) receive the active room's plate.
    setRoomMeshes(entries) {
      if (!entries) { roomMeshes = []; grayboxVisible = true; plateDepthRoomId = null; return; }
      for (const e of entries) {
        if (!e?.mesh?.vb || !e.mesh.ib) throw new Error('renderer_3d: setRoomMeshes entry needs a loaded mesh');
        // Static pipelines cull CCW back faces; a reflection would flip winding, so bake mirroring into the asset.
        if (e.modelMat && !(mat3Det(e.modelMat) >= 0)) throw new Error('renderer_3d: setRoomMeshes modelMat must not mirror (det < 0); bake reflections into the asset');
      }
      // Snapshot entries + matrices so later caller mutations (or a rejected resubmission) can't alter the draw.
      roomMeshes = entries.map((e) => ({
        ...e, modelMat: e.modelMat ? Float32Array.from(e.modelMat) : null,
        plateReceiver: !e.cutaway && !e.dynamic && !e.solidId,
      }));
      plateDepthRoomId = null;
    },

    /**
     * Uploads every room's camera-projected plate up front (V2): plates = null clears them, else an
     * array (or roomId-keyed object) of { roomId, baseUrl, torchUrl?, normalUrl?, torchGain = 1,
     * viewProj?, eye | pos, target, fovDeg, aspect = 16/9, near = 0.1, far = 120 } — see platesFromManifest().
     * All textures, the plate depth target and one bind group per room are created here, so a room
     * switch in render() is a bind-group swap. Resolves to the number of rooms with a plate (0 when a
     * newer call superseded this one); rejects if the renderer is destroyed meanwhile.
     */
    async setRoomPlates(list) {
      if (destroyed) throw new Error('renderer_3d: destroyed');
      const gen = ++plateGen;
      if (!list) { dropPlates(); return 0; }
      const descs = Array.isArray(list) ? list : Object.values(list);
      for (const d of descs) {
        if (!d || !roomById.has(d.roomId)) throw new Error(`renderer_3d: setRoomPlates unknown room '${d?.roomId}'`);
        if (!d.baseUrl) throw new Error(`renderer_3d: setRoomPlates room '${d.roomId}' needs baseUrl`);
      }
      // decodeRoomPlate never rejects, so `decoding` always settles with every bitmap it produced: if
      // teardown wins the race, the decode keeps ownership and closes its late results itself.
      const decoding = Promise.all(descs.map(decodeRoomPlate));
      const decoded = await untilTeardown(decoding).catch((err) => {
        if (!destroyed) throw err;
        decoding.then(closeBitmaps);
        throw new Error('renderer_3d: destroyed');
      });
      if (destroyed || gen !== plateGen) {
        closeBitmaps(decoded);
        if (destroyed) throw new Error('renderer_3d: destroyed');
        return 0;
      }
      const owned = [], next = new Map();
      const maxDim = device.limits.maxTextureDimension2D;
      let depthW = 1, depthH = 1;
      for (const r of decoded) if (r) { depthW = Math.max(depthW, r.base.width); depthH = Math.max(depthH, r.base.height); }
      const newDepthTex = depthTarget([Math.min(depthW, maxDim), Math.min(depthH, maxDim)]);
      const depthView = newDepthTex.createView();
      for (const r of decoded) {
        if (!r) continue;
        const { d } = r;
        const ref = roomById.get(d.roomId).camera2d;   // missing camera fields fall back to the priors camera
        const cam = { eye: d.eye ?? d.pos ?? ref.pos, target: d.target ?? ref.target, fovDeg: d.fovDeg ?? ref.fovDeg };
        const near = d.near ?? 0.1, far = d.far ?? 120.0;
        const proj = computePlateProjection(cam, d.aspect ?? PLATE_DEFAULT_ASPECT, near, far);
        if (d.viewProj) proj.viewProj = Float32Array.from(d.viewProj);   // V1's calibrated matrix, verbatim
        const bg = makePlateBG(
          uploadBitmap(r.base, 'rgba8unorm-srgb', owned),
          r.torch ? uploadBitmap(r.torch, 'rgba8unorm-srgb', owned) : fallback.black,
          r.nrm ? uploadBitmap(r.nrm, 'rgba8unorm', owned) : fallback.nrm,
          depthView,
        );
        next.set(d.roomId, {
          bg, proj,
          torchGain: Number.isFinite(d.torchGain) && d.torchGain >= 0 ? d.torchGain : 1.0,
          micro: r.nrm ? PLATE.microNormal : 0,
          depthB: (near * far) / (far - near),
          texelAngle: (2 * Math.tan((cam.fovDeg * DEG) / 2)) / Math.min(depthH, maxDim),
        });
      }
      dropPlates();
      plates = next; plateTextures = owned; plateDepthTex = newDepthTex;
      plateDepthPassDesc.depthStencilAttachment.view = depthView;
      return next.size;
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

    // Foreground frame, moonlight shafts, film grain and lens vignette on / off (A/B: pop_live ?fx=0).
    setCinemaFx(enabled) { cinemaFx = !!enabled; },

    getStats() {
      return {
        drawCalls, instanceCount, msaa, width, height, mode: roomMeshes.length > 0 ? 'hmesh' : 'graybox',
        platesLoaded: plates.size, plateActive: plates.has(shadowRoomId), cinemaFx,
      };
    },
  };
}

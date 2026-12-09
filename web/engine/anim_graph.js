// Skeletal animation for engine characters: clip sampling (lerp + shortest-path slerp), prevState → state
// cross-fade, forward kinematics, an analytical 2-bone IK post-pass, and the GPU skinning palette.
// Pure ES module (Node 20+ and browsers); no DOM, no WebGPU.
//
// Conventions (wiki/game_engine.md §3, §6):
//  • World: right-handed Z-up meters. Character frame: +X forward, +Y left, +Z up, feet at the origin.
//    It is placed at (pose.x, pose.y, pose.z) and yawed by π when pose.facing < 0.
//  • Quaternions are [x, y, z, w]. A bone's local transform is T(pos)·R(quat) relative to its parent
//    (root bones: relative to the character frame). Bones may be listed in any order; bone index =
//    palette slot.
//  • Clip tracks hold absolute local transforms (glTF-style); bones without a track stay at rest. Clips
//    are in place: root motion is pose.x / pose.z, owned by the game sim. Looping clips should repeat
//    their first key at t = duration (the procedural generator does).
//  • Output: per bone a column-major mat4 worldMat · invBindMat (WGSL array<mat4x4<f32>>). It already
//    includes the character placement, so the skinned mesh draws with an identity model matrix.
//  • ikTargets are world points. IK puts the chain's effector (a point in the end bone's frame, default
//    the end joint) exactly on the target when in reach.
//  • One graph per character: between calls evaluate() keeps the last pre-IK pose (the next cross-fade
//    source) and each active IK chain's bend direction.

const FLIP_YAW = new Float64Array([0, 0, 1, 0]);   // 180° about +Z
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

// ---------------------------------------------------------------- flat-array math (no allocations)
// Arguments come in (array, offset) pairs. Every helper reads all inputs before writing, so `out`
// may alias any input.

function quatMul(out, o, a, ai, b, bi) {
  const ax = a[ai], ay = a[ai + 1], az = a[ai + 2], aw = a[ai + 3];
  const bx = b[bi], by = b[bi + 1], bz = b[bi + 2], bw = b[bi + 3];
  out[o] = aw * bx + ax * bw + ay * bz - az * by;
  out[o + 1] = aw * by - ax * bz + ay * bw + az * bx;
  out[o + 2] = aw * bz + ax * by - ay * bx + az * bw;
  out[o + 3] = aw * bw - ax * bx - ay * by - az * bz;
}

function quatConj(out, o, q, qi) {
  out[o] = -q[qi]; out[o + 1] = -q[qi + 1]; out[o + 2] = -q[qi + 2]; out[o + 3] = q[qi + 3];
}

// out = q · v · q⁻¹ for a unit quaternion q.
function quatRotate(out, o, q, qi, v, vi) {
  const qx = q[qi], qy = q[qi + 1], qz = q[qi + 2], qw = q[qi + 3];
  const vx = v[vi], vy = v[vi + 1], vz = v[vi + 2];
  const tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
  out[o] = vx + qw * tx + (qy * tz - qz * ty);
  out[o + 1] = vy + qw * ty + (qz * tx - qx * tz);
  out[o + 2] = vz + qw * tz + (qx * ty - qy * tx);
}

// Shortest-path slerp: b is negated when a·b < 0, so q and −q (the same rotation) never spin the long
// way. Falls back to nlerp when nearly parallel; the result is always renormalized.
function quatSlerpAt(out, o, a, ai, b, bi, t) {
  const ax = a[ai], ay = a[ai + 1], az = a[ai + 2], aw = a[ai + 3];
  let bx = b[bi], by = b[bi + 1], bz = b[bi + 2], bw = b[bi + 3];
  let d = ax * bx + ay * by + az * bz + aw * bw;
  if (d < 0) { d = -d; bx = -bx; by = -by; bz = -bz; bw = -bw; }
  let s0 = 1 - t, s1 = t;
  if (d < 0.9995) {
    const th = Math.acos(d), inv = 1 / Math.sin(th);
    s0 = Math.sin(s0 * th) * inv;
    s1 = Math.sin(t * th) * inv;
  }
  const x = s0 * ax + s1 * bx, y = s0 * ay + s1 * by, z = s0 * az + s1 * bz, w = s0 * aw + s1 * bw;
  const len = Math.sqrt(x * x + y * y + z * z + w * w);
  if (len > 1e-12) { out[o] = x / len; out[o + 1] = y / len; out[o + 2] = z / len; out[o + 3] = w / len; }
  else { out[o] = 0; out[o + 1] = 0; out[o + 2] = 0; out[o + 3] = 1; }
}

// Minimal rotation taking direction a onto direction b (identity if either is ~zero).
function quatFromTo(out, ax, ay, az, bx, by, bz) {
  const la = Math.hypot(ax, ay, az), lb = Math.hypot(bx, by, bz);
  if (!(la > 1e-9 && lb > 1e-9)) { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 1; return; }
  ax /= la; ay /= la; az /= la; bx /= lb; by /= lb; bz /= lb;
  const d = ax * bx + ay * by + az * bz;
  if (d < -0.999999) {                                  // antiparallel: 180° about any axis ⊥ a
    const px = Math.abs(ax) < 0.8 ? 0 : -az, py = Math.abs(ax) < 0.8 ? az : 0, pz = Math.abs(ax) < 0.8 ? -ay : ax;
    const lp = Math.hypot(px, py, pz);
    out[0] = px / lp; out[1] = py / lp; out[2] = pz / lp; out[3] = 0;
    return;
  }
  const cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx, w = 1 + d;
  const l = Math.sqrt(cx * cx + cy * cy + cz * cz + w * w);
  out[0] = cx / l; out[1] = cy / l; out[2] = cz / l; out[3] = w / l;
}

// Column-major rigid transform T(p)·R(q).
function composeMat4(out, o, q, qi, p, pi) {
  const x = q[qi], y = q[qi + 1], z = q[qi + 2], w = q[qi + 3];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  out[o] = 1 - (yy + zz); out[o + 1] = xy + wz; out[o + 2] = xz - wy; out[o + 3] = 0;
  out[o + 4] = xy - wz; out[o + 5] = 1 - (xx + zz); out[o + 6] = yz + wx; out[o + 7] = 0;
  out[o + 8] = xz + wy; out[o + 9] = yz - wx; out[o + 10] = 1 - (xx + yy); out[o + 11] = 0;
  out[o + 12] = p[pi]; out[o + 13] = p[pi + 1]; out[o + 14] = p[pi + 2]; out[o + 15] = 1;
  return out;
}

// out = a · b, column-major. `out` must not alias a or b.
function mat4Mul(out, o, a, ai, b, bi) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[bi + c * 4], b1 = b[bi + c * 4 + 1], b2 = b[bi + c * 4 + 2], b3 = b[bi + c * 4 + 3];
    for (let r = 0; r < 4; r++) {
      out[o + c * 4 + r] = a[ai + r] * b0 + a[ai + 4 + r] * b1 + a[ai + 8 + r] * b2 + a[ai + 12 + r] * b3;
    }
  }
}

// out = unit(x, y, z); returns false (out untouched) when the vector is ~zero or not finite.
function setUnit(out, x, y, z) {
  const l = Math.hypot(x, y, z);
  if (!(l > 1e-9 && l < Infinity)) return false;
  out[0] = x / l; out[1] = y / l; out[2] = z / l;
  return true;
}

/** Shortest-path quaternion slerp on [x, y, z, w] arrays; returns a unit quaternion in `out`. */
export function quatSlerp(a, b, t, out = [0, 0, 0, 1]) {
  quatSlerpAt(out, 0, a, 0, b, 0, t);
  return out;
}

// ---------------------------------------------------------------- skeleton / clip validation

function writeVec3(out, o, v, what) {
  if (v?.length !== 3 || !v.every(Number.isFinite)) throw new Error(`anim_graph: ${what} must be 3 finite numbers`);
  out[o] = v[0]; out[o + 1] = v[1]; out[o + 2] = v[2];
}

function writeUnitQuat(out, o, q, what) {
  const len = q?.length === 4 ? Math.hypot(q[0], q[1], q[2], q[3]) : NaN;
  if (!(len > 1e-9 && len < Infinity)) throw new Error(`anim_graph: ${what} must be a non-zero quaternion [x, y, z, w]`);
  for (let k = 0; k < 4; k++) out[o + k] = q[k] / len;
}

// Validates bones and returns flat rest arrays. parentSlot[i] is the parent index, or n (the character
// root slot of the world arrays) for root bones; order lists bone indices parents-first.
function readSkeleton(skeleton) {
  const bones = skeleton?.bones;
  if (!Array.isArray(bones) || bones.length === 0) throw new Error('anim_graph: skeleton.bones must be a non-empty array');
  const n = bones.length, index = new Map(), parentSlot = new Int32Array(n);
  const restPos = new Float64Array(n * 3), restQuat = new Float64Array(n * 4);
  bones.forEach((b, i) => {
    if (typeof b?.name !== 'string' || index.has(b.name)) throw new Error(`anim_graph: bone ${i} needs a unique string name`);
    if (!Number.isInteger(b.parent) || b.parent < -1 || b.parent >= n) {
      throw new Error(`anim_graph: bone "${b.name}" parent must be -1 or a bone index`);
    }
    index.set(b.name, i);
    parentSlot[i] = b.parent < 0 ? n : b.parent;
    writeVec3(restPos, i * 3, b.restPos, `bone "${b.name}" restPos`);
    writeUnitQuat(restQuat, i * 4, b.restQuat, `bone "${b.name}" restQuat`);
  });
  const order = new Int32Array(n), mark = new Uint8Array(n);      // mark: 1 = on the DFS path, 2 = placed
  let placed = 0;
  const visit = (i) => {
    if (mark[i] === 2) return;
    if (mark[i] === 1) throw new Error(`anim_graph: bone "${bones[i].name}" is part of a parent cycle`);
    mark[i] = 1;
    if (parentSlot[i] !== n) visit(parentSlot[i]);
    mark[i] = 2;
    order[placed++] = i;
  };
  for (let i = 0; i < n; i++) visit(i);
  return { n, index, parentSlot, order, restPos, restQuat };
}

function compileClip(key, clip, index) {
  const { duration } = clip ?? {};
  if (!(duration >= 0 && duration < Infinity)) throw new Error(`anim_graph: clip "${key}" needs a finite duration >= 0`);
  const tracks = Object.entries(clip.tracks ?? {}).map(([boneName, tr]) => {
    const what = `clip "${key}" track "${boneName}"`;
    const bone = index.get(boneName);
    if (bone === undefined) throw new Error(`anim_graph: ${what} matches no skeleton bone`);
    const k = tr?.times?.length ?? 0;
    if (k === 0 || !tr.times.every((t, i) => Number.isFinite(t) && (i === 0 || t >= tr.times[i - 1]))) {
      throw new Error(`anim_graph: ${what} needs ascending finite times`);
    }
    if ((tr.pos && tr.pos.length !== k) || (tr.quat && tr.quat.length !== k)) {
      throw new Error(`anim_graph: ${what} needs one pos / quat key per time`);
    }
    const pos = tr.pos ? new Float64Array(k * 3) : null, quat = tr.quat ? new Float64Array(k * 4) : null;
    for (let i = 0; i < k; i++) {
      if (pos) writeVec3(pos, i * 3, tr.pos[i], `${what} pos[${i}]`);
      if (quat) writeUnitQuat(quat, i * 4, tr.quat[i], `${what} quat[${i}]`);
    }
    return { bone, times: Float64Array.from(tr.times), pos, quat };
  });
  return { duration, loop: clip.loop === true, tracks };
}

function compileChain(key, c, index, parentSlot) {
  const root = index.get(c?.root), mid = index.get(c?.mid), end = index.get(c?.end);
  if (root === undefined || mid === undefined || end === undefined || parentSlot[mid] !== root || parentSlot[end] !== mid) {
    throw new Error(`anim_graph: ikChain "${key}" needs root → mid → end bones linked parent → child`);
  }
  const axis = new Float64Array(3), effector = new Float64Array(3);
  writeVec3(axis, 0, c.axis, `ikChain "${key}" axis`);
  if (!(Math.hypot(axis[0], axis[1], axis[2]) > 1e-9)) throw new Error(`anim_graph: ikChain "${key}" axis must be non-zero`);
  if (c.effector) writeVec3(effector, 0, c.effector, `ikChain "${key}" effector`);
  return { key, root, mid, end, axis, effector, prevBend: new Float64Array(3), active: false };
}

// World transforms in parents-first `order`; slot n of wp / wq holds the character root.
function forwardKinematics(order, parentSlot, lp, lq, wp, wq) {
  for (let k = 0; k < order.length; k++) {
    const i = order[k], p = parentSlot[i], i3 = i * 3, p3 = p * 3;
    quatRotate(wp, i3, wq, p * 4, lp, i3);
    wp[i3] += wp[p3]; wp[i3 + 1] += wp[p3 + 1]; wp[i3 + 2] += wp[p3 + 2];
    quatMul(wq, i * 4, wq, p * 4, lq, i * 4);
  }
}

/**
 * Inverse bind matrices (column-major Float32Array(16) per bone) from the rest pose with the character
 * root at the world origin facing +X, so worldMat · invBindMat is identity at rest.
 */
export function computeInvBindMatrices(bones) {
  const { n, parentSlot, order, restPos, restQuat } = readSkeleton({ bones });
  const wp = new Float64Array(n * 3 + 3), wq = new Float64Array(n * 4 + 4);
  wq[n * 4 + 3] = 1;
  forwardKinematics(order, parentSlot, restPos, restQuat, wp, wq);
  const q = new Float64Array(4), t = new Float64Array(3);
  return bones.map((_, i) => {
    quatConj(q, 0, wq, i * 4);                          // inverse of rigid [R | p] is [Rᵀ | −Rᵀp]
    quatRotate(t, 0, q, 0, wp, i * 3);
    t[0] = -t[0]; t[1] = -t[1]; t[2] = -t[2];
    return composeMat4(new Float32Array(16), 0, q, 0, t, 0);
  });
}

// ---------------------------------------------------------------- anim graph

/**
 * @param {{ skeleton: { bones: object[] }, clips?: Object<string, object>, ikChains?: Object<string, object> }} opts
 *   clips are keyed by PlayerPose.state; ikChains by ikTargets key: { root, mid, end, axis, effector? }.
 *   axis (character frame) is the mid joint's hinge axis: the mid joint bends toward axis × (goal − root).
 *   effector (end-bone frame, default [0, 0, 0]) is the point IK places on the target.
 *   Bones without invBindMat get computeInvBindMatrices().
 */
export function createAnimGraph({ skeleton, clips = {}, ikChains = {} } = {}) {
  const { n, index, parentSlot, order, restPos, restQuat } = readSkeleton(skeleton);
  const ROOT = n;
  const invBind = new Float64Array(n * 16);
  const computed = skeleton.bones.some((b) => !b.invBindMat) ? computeInvBindMatrices(skeleton.bones) : null;
  skeleton.bones.forEach((b, i) => {
    const m = b.invBindMat ?? computed[i];
    if (m.length !== 16) throw new Error(`anim_graph: bone "${b.name}" invBindMat must hold 16 numbers`);
    invBind.set(m, i * 16);
  });
  const clipMap = new Map(Object.entries(clips).map(([key, clip]) => [key, compileClip(key, clip, index)]));
  const chains = Object.entries(ikChains).map(([key, c]) => compileChain(key, c, index, parentSlot));

  const lp = new Float64Array(n * 3), lq = new Float64Array(n * 4);              // local pose being built
  const sp = new Float64Array(n * 3), sq = new Float64Array(n * 4);              // last call's pre-IK pose
  const bp = new Float64Array(n * 3), bq = new Float64Array(n * 4);              // cross-fade source pose
  const wp = new Float64Array(n * 3 + 3), wq = new Float64Array(n * 4 + 4);      // world, slot n = root
  const m4 = new Float64Array(16), u = new Float64Array(3), bend = new Float64Array(3), v = new Float64Array(3);
  const eff = new Float64Array(3);
  const qa = new Float64Array(4), qb = new Float64Array(4), qc = new Float64Array(4), qd = new Float64Array(4);
  const palette = new Float32Array(n * 16), positions = new Float32Array(n * 3);

  // Cross-fade source: on every state change the previous call's blended pose (before IK, which is
  // re-applied on top) is snapshotted into bp / bq, so interrupted fades and facing flips continue from
  // what was on screen.
  let curState = null, curTime = 0, curFlip = false, evaluated = false, hasSnapshot = false;

  function sampleClip(clip, time, pos, quat) {
    pos.set(restPos);
    quat.set(restQuat);
    if (!clip) return;
    const { duration, tracks } = clip;
    const t = clip.loop && duration > 0 ? time - Math.floor(time / duration) * duration : clamp(time, 0, duration);
    for (let k = 0; k < tracks.length; k++) {
      const { bone, times, pos: tp, quat: tq } = tracks[k];
      const last = times.length - 1;
      let i = 0, f = 0;
      if (t >= times[last]) i = last;
      else if (t > times[0]) {
        let hi = last;                                  // invariant: times[i] <= t < times[hi]
        while (hi - i > 1) { const mid = (i + hi) >> 1; if (times[mid] <= t) i = mid; else hi = mid; }
        f = (t - times[i]) / (times[i + 1] - times[i]);
      }
      const j = i < last ? i + 1 : i;
      if (tp) for (let c = 0; c < 3; c++) pos[bone * 3 + c] = tp[i * 3 + c] + (tp[j * 3 + c] - tp[i * 3 + c]) * f;
      if (tq) quatSlerpAt(quat, bone * 4, tq, i * 4, tq, j * 4, f);
    }
  }

  function blendFrom(alpha) {
    for (let i = 0; i < n; i++) {
      for (let c = i * 3; c < i * 3 + 3; c++) lp[c] = bp[c] + (lp[c] - bp[c]) * alpha;
      quatSlerpAt(lq, i * 4, bq, i * 4, lq, i * 4, alpha);
    }
  }

  // Analytical 2-bone IK (generalized from scene03_driver_sim.js solveTwoBoneIK): solve the joint
  // positions in world space, swing the FK bones onto them, then slerp their local rotations by weight.
  // The effector is rigid in the mid bone's frame, so it is the lower link's tip.
  function solveChain(chain, target, w) {
    const { root: r, mid: m, end: e, axis, effector, prevBend: pb } = chain;
    const r3 = r * 3, m3 = m * 3;
    const ax = wp[r3], ay = wp[r3 + 1], az = wp[r3 + 2];
    quatRotate(eff, 0, wq, e * 4, effector, 0);
    eff[0] += wp[e * 3]; eff[1] += wp[e * 3 + 1]; eff[2] += wp[e * 3 + 2];
    const L1 = Math.hypot(wp[m3] - ax, wp[m3 + 1] - ay, wp[m3 + 2] - az);
    const L2 = Math.hypot(eff[0] - wp[m3], eff[1] - wp[m3 + 1], eff[2] - wp[m3 + 2]);
    const gx = target.x - ax, gy = target.y - ay, gz = target.z - az;
    if (!setUnit(u, gx, gy, gz) && !setUnit(u, eff[0] - ax, eff[1] - ay, eff[2] - az)) {
      u[0] = 0; u[1] = 0; u[2] = -1;                    // goal on the root joint and a folded limb
    }
    // Reach: geometric bounds |L1 − L2| … L1 + L2, with a C¹ soft cushion approaching full extension.
    const maxR = (L1 + L2) * 0.992, soft = maxR * 0.96, span = maxR - soft;
    let d = Math.hypot(gx, gy, gz);
    if (d > soft) d = soft + span * (1 - Math.exp(-(d - soft) / Math.max(span, 1e-9)));
    d = clamp(d, Math.min(Math.abs(L1 - L2), maxR), maxR);
    const cosA = clamp((L1 * L1 + d * d - L2 * L2) / Math.max(2 * L1 * d, 1e-12), -1, 1);
    const sinA = Math.sqrt(1 - cosA * cosA);
    // Bend direction: while the chain stays active, the previous one re-projected ⊥ u, which is continuous
    // along any goal path, across the hinge axis included. Activation seeds it from the hinge field
    // axis × u (any perpendicular for a goal on the axis itself).
    const pu = pb[0] * u[0] + pb[1] * u[1] + pb[2] * u[2];
    if (!chain.active || !setUnit(bend, pb[0] - pu * u[0], pb[1] - pu * u[1], pb[2] - pu * u[2])) {
      quatRotate(v, 0, wq, ROOT * 4, axis, 0);
      if (!setUnit(bend, v[1] * u[2] - v[2] * u[1], v[2] * u[0] - v[0] * u[2], v[0] * u[1] - v[1] * u[0])) {
        if (Math.abs(u[0]) < 0.8) setUnit(bend, 0, u[2], -u[1]); else setUnit(bend, -u[2], 0, u[0]);
      }
    }
    pb.set(bend);
    chain.active = true;
    // Solved joints relative to the root joint: mid = L1·(cosA·u + sinA·bend), effector = d·u.
    const mx = L1 * (cosA * u[0] + sinA * bend[0]), my = L1 * (cosA * u[1] + sinA * bend[1]);
    const mz = L1 * (cosA * u[2] + sinA * bend[2]);
    quatFromTo(qa, wp[m3] - ax, wp[m3 + 1] - ay, wp[m3 + 2] - az, mx, my, mz);       // upper swing
    v[0] = eff[0] - wp[m3]; v[1] = eff[1] - wp[m3 + 1]; v[2] = eff[2] - wp[m3 + 2];
    quatRotate(v, 0, qa, 0, v, 0);
    quatFromTo(qb, v[0], v[1], v[2], d * u[0] - mx, d * u[1] - my, d * u[2] - mz);   // lower swing
    quatMul(qc, 0, qa, 0, wq, r * 4);                   // solved root world rotation
    quatMul(qd, 0, qa, 0, wq, m * 4);
    quatMul(qd, 0, qb, 0, qd, 0);                       // solved mid world rotation
    quatConj(qa, 0, wq, parentSlot[r] * 4);
    quatMul(qa, 0, qa, 0, qc, 0);                       // → root local
    quatSlerpAt(lq, r * 4, lq, r * 4, qa, 0, w);
    quatConj(qa, 0, qc, 0);
    quatMul(qa, 0, qa, 0, qd, 0);                       // → mid local
    quatSlerpAt(lq, m * 4, lq, m * 4, qa, 0, w);
  }

  /**
   * Poses the skeleton from a PlayerPose and writes the skinning palette (worldMat · invBindMat,
   * column-major, 16 floats per bone) into outMatrices, which is returned. Allocation-free.
   */
  function evaluate(pose, outMatrices = palette) {
    if (outMatrices.length < n * 16) throw new Error(`anim_graph: outMatrices needs ${n * 16} floats`);
    const flip = pose.facing < 0;
    if (pose.state !== curState || pose.stateTime < curTime) {
      bp.set(sp); bq.set(sq);
      if (flip !== curFlip) {                           // re-express it in the flipped character frame
        for (let i = 0; i < n; i++) {
          if (parentSlot[i] !== ROOT) continue;
          bp[i * 3] = -bp[i * 3]; bp[i * 3 + 1] = -bp[i * 3 + 1];
          quatMul(bq, i * 4, FLIP_YAW, 0, bq, i * 4);
        }
      }
      hasSnapshot = evaluated;
      curState = pose.state;
    }
    if (flip !== curFlip) {                             // carried bend directions turn with the character
      for (let c = 0; c < chains.length; c++) { const pb = chains[c].prevBend; pb[0] = -pb[0]; pb[1] = -pb[1]; }
    }
    curTime = pose.stateTime;
    curFlip = flip;

    sampleClip(clipMap.get(pose.state), pose.stateTime, lp, lq);
    if (pose.blendAlpha < 1) {
      // Without a shown pose (first call) fall back to sampling the prevState clip.
      const prevClip = hasSnapshot ? null : clipMap.get(pose.prevState);
      if (prevClip) sampleClip(prevClip, pose.stateTime, bp, bq);
      if (hasSnapshot || prevClip) blendFrom(Math.max(0, pose.blendAlpha));
    }
    sp.set(lp); sq.set(lq);

    wp[ROOT * 3] = pose.x; wp[ROOT * 3 + 1] = pose.y; wp[ROOT * 3 + 2] = pose.z;
    wq[ROOT * 4 + 2] = flip ? 1 : 0; wq[ROOT * 4 + 3] = flip ? 0 : 1;
    forwardKinematics(order, parentSlot, lp, lq, wp, wq);

    const targets = pose.ikTargets;
    for (let c = 0; c < chains.length; c++) {
      const t = targets ? targets[chains[c].key] : undefined;
      if (!t || !(t.weight > 0) || !Number.isFinite(t.x + t.y + t.z)) { chains[c].active = false; continue; }
      solveChain(chains[c], t, Math.min(1, t.weight));
      forwardKinematics(order, parentSlot, lp, lq, wp, wq);
    }
    evaluated = true;

    for (let i = 0; i < n; i++) {
      composeMat4(m4, 0, wq, i * 4, wp, i * 3);
      mat4Mul(outMatrices, i * 16, m4, 0, invBind, i * 16);
      positions[i * 3] = wp[i * 3]; positions[i * 3 + 1] = wp[i * 3 + 1]; positions[i * 3 + 2] = wp[i * 3 + 2];
    }
    return outMatrices;
  }

  return {
    boneCount: n,
    evaluate,
    /** World joint positions from the last evaluate(), Float32Array(n * 3); reused, not copied. */
    getWorldBonePositions: () => positions,
  };
}

// ---------------------------------------------------------------- standard humanoid + procedural PoP clips

const ANKLE_HEIGHT = 0.08;
const SPINE_BONES = [          // [name, parent, restPos], character frame; 1.75 m tall, head top ≈ head + 0.16
  ['hips', null, [0, 0, 0.95]],
  ['spine', 'hips', [0, 0, 0.12]],
  ['chest', 'spine', [0, 0, 0.22]],
  ['neck', 'chest', [0, 0, 0.20]],
  ['head', 'neck', [0, 0, 0.10]],
];
const LIMB_BONES = [           // left side (+Y); the right side mirrors Y. Limb parents get the same suffix.
  ['shoulder', 'chest', [0, 0.04, 0.16]],
  ['upperarm', 'shoulder', [0, 0.15, 0]],
  ['forearm', 'upperarm', [0, 0, -0.30]],
  ['hand', 'forearm', [0, 0, -0.27]],
  ['thigh', 'hips', [0, 0.10, -0.05]],
  ['shin', 'thigh', [0, 0, -0.44]],
  ['foot', 'shin', [0, 0, -(0.95 - 0.05 - 0.44 - ANKLE_HEIGHT)]],
];
const SIDED = new Set(LIMB_BONES.map(([name]) => name));

/** 19-bone humanoid (rest = relaxed stand, identity rest rotations) with inverse bind matrices. */
export function createHumanoidSkeleton() {
  const defs = SPINE_BONES.map(([name, parent, pos]) => [name, parent, [...pos]]);
  for (const [suffix, s] of [['_l', 1], ['_r', -1]]) {
    for (const [name, parent, [x, y, z]] of LIMB_BONES) {
      defs.push([name + suffix, SIDED.has(parent) ? parent + suffix : parent, [x, y * s, z]]);
    }
  }
  const names = defs.map(([name]) => name);
  const bones = defs.map(([name, parent, restPos]) => ({
    name, parent: parent ? names.indexOf(parent) : -1, restPos, restQuat: [0, 0, 0, 1],
  }));
  computeInvBindMatrices(bones).forEach((m, i) => { bones[i].invBindMat = m; });
  return { bones };
}

const chain = (root, mid, end, axis, effector) => Object.freeze({ root, mid, end, axis: Object.freeze(axis), effector: Object.freeze(effector) });

/**
 * IK chains for createHumanoidSkeleton(), keyed like PlayerPose.ikTargets. Lateral hinge axes flex elbows
 * (forearm forward) and knees (shin back) in the sagittal plane. Hands put the wrist on the target; feet
 * put the sole (ANKLE_HEIGHT below the ankle in the foot frame) on it.
 */
export const HUMANOID_IK_CHAINS = Object.freeze({
  lHand: chain('upperarm_l', 'forearm_l', 'hand_l', [0, 1, 0], [0, 0, 0]),
  rHand: chain('upperarm_r', 'forearm_r', 'hand_r', [0, 1, 0], [0, 0, 0]),
  lFoot: chain('thigh_l', 'shin_l', 'foot_l', [0, -1, 0], [0, 0, -ANKLE_HEIGHT]),
  rFoot: chain('thigh_r', 'shin_r', 'foot_r', [0, -1, 0], [0, 0, -ANKLE_HEIGHT]),
});

// Poses: bone → [pitch about +Y, roll about +X, yaw about +Z] (radians, bone-local over restQuat; a number
// is pitch only). Unsuffixed limb names apply to both sides with roll / yaw mirrored on the right.
// pitch > 0 tilts an upward bone forward and swings a hanging limb back: spine / head + bend forward,
// thigh − hip flexion, shin + knee flexion, foot + toes down, upperarm − arm forward / up, forearm − elbow
// flexion. roll > 0 abducts a left limb. dx / dz offset the pelvis forward / up (meters).
const IDLE_A = { dz: -0.065, thigh: -0.4, shin: 0.8, foot: -0.4, upperarm: [0.04, 0.1], forearm: -0.2 };
const IDLE_B = { ...IDLE_A, dz: -0.07, spine: 0.02, chest: 0.04, head: -0.02, upperarm: [0.07, 0.12], forearm: -0.26 };
const STEP_MID = {
  dz: -0.01, spine: 0.06, thigh_l: -0.6, shin_l: 0.75, foot_l: -0.15, thigh_r: 0.15, shin_r: 0.35,
  upperarm_l: 0.2, upperarm_r: -0.2, forearm: -0.25,
};
const RUN_CONTACT = {
  dz: -0.07, spine: 0.22, chest: 0.05, head: -0.15, thigh_l: -0.5, shin_l: 0.15, foot_l: -0.1,
  thigh_r: 0.55, shin_r: 1.2, foot_r: 0.5, upperarm_l: 0.55, upperarm_r: -0.65, forearm: -1.35,
};
const RUN_PASS = {
  dz: -0.04, spine: 0.2, chest: 0.05, head: -0.12, thigh_l: 0.15, shin_l: 0.35, foot_l: 0.1,
  thigh_r: -0.7, shin_r: 1.7, foot_r: 0.3, upperarm_l: 0.1, upperarm_r: -0.15, forearm: -1.35,
};
const RUN_LEAN = { ...IDLE_A, dz: -0.05, spine: 0.15, thigh_l: -0.35, shin_l: 0.6, upperarm_l: 0.3, upperarm_r: -0.35, forearm: -0.8 };
const SKID = {
  dz: -0.14, spine: -0.18, head: 0.1, thigh_l: -0.8, shin_l: 0.3, foot_l: -0.3, thigh_r: 0.05, shin_r: 1.0,
  upperarm: [-0.7, 0.35], forearm: -0.6,
};
const CROUCH_POSE = {
  dz: -0.51, spine: 0.8, chest: 0.45, neck: -0.4, head: -0.4, thigh: -1.65, shin: 2.1, foot: -0.45,
  upperarm: [-1.7, 0.2], forearm: -0.5,
};
const CRAWL = { ...CROUCH_POSE, thigh_l: -1.8, shin_l: 2.2, thigh_r: -1.5, shin_r: 2.0 };
const JUMP_TAKEOFF = {
  spine: 0.1, head: -0.1, thigh_l: -0.35, shin_l: 0.3, thigh_r: 0.25, shin_r: 0.2, foot: 0.5,
  upperarm: [-2.3, 0.15], forearm: -0.3,
};
const JUMP_TUCK = {
  spine: 0.2, head: -0.15, thigh_l: -1.3, shin_l: 1.4, thigh_r: -0.6, shin_r: 1.6, foot: 0.2,
  upperarm: [-1.7, 0.3], forearm: -0.5,
};
const JUMP_REACH = { spine: 0.1, thigh: -0.7, shin: 0.9, foot: -0.1, upperarm: [-2.5, 0.2], forearm: -0.3 };
const LEAP = {
  dz: 0.03, spine: 0.25, head: -0.2, thigh_l: -1.3, shin_l: 0.35, foot_l: 0.1, thigh_r: 0.75, shin_r: 1.3,
  foot_r: 0.6, upperarm_l: [0.8, 0.2], upperarm_r: [-1.9, -0.2], forearm: -0.4,
};
const FALL_A = {
  spine: -0.1, head: -0.25, thigh_l: -0.45, shin_l: 0.7, thigh_r: -0.1, shin_r: 0.9, foot: 0.3,
  upperarm: [-2.3, 0.45], forearm: -0.4,
};
const LAND_A = { dz: -0.14, spine: 0.25, thigh: -0.75, shin: 1.1, foot: -0.35, upperarm: [-0.5, 0.3], forearm: -0.5 };
const LAND_B = { dz: -0.09, spine: 0.15, thigh: -0.6, shin: 0.9, foot: -0.3, upperarm: [-0.3, 0.25], forearm: -0.4 };
const LAND_DEEP = {
  dz: -0.56, spine: 0.9, chest: 0.4, neck: -0.4, head: -0.3, thigh: -1.75, shin: 2.25, foot: -0.5,
  upperarm: [-1.9, 0.25], forearm: -0.3,
};
const HANG = { dz: -0.1, spine: -0.05, head: -0.3, thigh: -0.15, shin: 0.3, foot: 0.4, upperarm: [-2.85, 0.15], forearm: -0.15 };
const PULL = { dz: -0.1, spine: 0.2, head: -0.1, thigh: -0.7, shin: 1.0, foot: 0.2, upperarm: [-1.2, 0.35], forearm: -1.9 };
const MANTLE = {
  dz: -0.45, spine: 0.7, chest: 0.35, neck: -0.3, head: -0.3, thigh_l: -1.7, shin_l: 2.1, foot_l: -0.4,
  thigh_r: -1.3, shin_r: 1.9, foot_r: -0.6, upperarm: [-1.0, 0.3], forearm: -0.4,
};
const SLUMP = {
  dz: -0.6, spine: 1.0, chest: 0.5, neck: 0.4, head: 0.5, thigh: -1.8, shin: 2.3, foot: -0.5,
  upperarm: [-0.1, 0.35], forearm: -0.1,
};

const toEuler = (v) => (typeof v === 'number' ? [v, 0, 0] : [v[0] ?? 0, v[1] ?? 0, v[2] ?? 0]);

// Pose → Map(boneName → [pitch, roll, yaw]); explicit _l / _r entries override shared limb entries.
function expandPose(pose) {
  const out = new Map();
  for (const [key, val] of Object.entries(pose)) {
    if (!SIDED.has(key)) continue;
    const [p, r, y] = toEuler(val);
    out.set(`${key}_l`, [p, r, y]);
    out.set(`${key}_r`, [p, -r, -y]);
  }
  for (const [key, val] of Object.entries(pose)) {
    if (key !== 'dx' && key !== 'dz' && !SIDED.has(key)) out.set(key, toEuler(val));
  }
  return out;
}

// Left ↔ right mirror (reflection across the XZ plane): swap _l / _r, negate roll and yaw.
function mirrorPose(pose) {
  const out = {};
  for (const [key, val] of Object.entries(pose)) {
    if (key === 'dx' || key === 'dz' || SIDED.has(key)) { out[key] = val; continue; }
    const [p, r, y] = toEuler(val);
    const side = key.endsWith('_l') ? '_r' : key.endsWith('_r') ? '_l' : '';
    out[side ? key.slice(0, -2) + side : key] = [p, -r, -y];
  }
  return out;
}

// R = Rz(yaw)·Ry(pitch)·Rx(roll) as a quaternion.
function eulerQuat([pitch, roll, yaw]) {
  const cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2), cr = Math.cos(roll / 2), sr = Math.sin(roll / 2);
  const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2);
  return [
    sr * cp * cy - cr * sp * sy,
    cr * sp * cy + sr * cp * sy,
    cr * cp * sy - sr * sp * cy,
    cr * cp * cy + sr * sp * sy,
  ];
}

// keys: [[time, pose], …]. loopDuration > 0 makes a looping clip closed by the first pose at loopDuration;
// otherwise the clip is clamped and lasts until the last key.
function buildClip(skeleton, name, keys, loopDuration = 0) {
  const loop = loopDuration > 0;
  const frames = loop ? [...keys, [loopDuration, keys[0][1]]] : keys;
  const times = frames.map(([t]) => t);
  const eulers = frames.map(([, pose]) => expandPose(pose));
  const rootBone = skeleton.bones.find((b) => b.parent === -1);
  const tracks = {};
  for (const bone of skeleton.bones) {
    const animated = eulers.some((m) => m.has(bone.name));
    if (!animated && bone !== rootBone) continue;
    const quat = eulers.map((m) => {
      const q = [0, 0, 0, 1];
      quatMul(q, 0, bone.restQuat, 0, eulerQuat(m.get(bone.name) ?? [0, 0, 0]), 0);
      return q;
    });
    tracks[bone.name] = { times, quat };
    if (bone === rootBone) {
      const [x, y, z] = bone.restPos;
      tracks[bone.name].pos = frames.map(([, pose]) => [x + (pose.dx ?? 0), y, z + (pose.dz ?? 0)]);
    }
  }
  return { name, duration: times[times.length - 1], loop, tracks };
}

/**
 * Keyframed fallback clips for the canonical PoP states (plus CLIMB_DOWN / DEAD emitted by
 * web/games/pop/player_sim.js), authored for createHumanoidSkeleton(); bones the skeleton lacks are
 * skipped. Durations follow the player_sim state timings. RUN_TURN pivots the hips 180° before the
 * sim flips `facing`; the graph's facing-flip handling keeps the hand-off seamless.
 */
export function createProceduralPopClips(skeleton) {
  const clip = (name, keys, loopDuration) => buildClip(skeleton, name, keys, loopDuration);
  return {
    IDLE: clip('IDLE', [[0, IDLE_A], [1.2, IDLE_B]], 2.4),
    STEP: clip('STEP', [[0, IDLE_A], [0.12, STEP_MID], [0.25, IDLE_A]]),
    RUN_START: clip('RUN_START', [[0, RUN_LEAN], [0.14, RUN_CONTACT]]),
    RUN_LOOP: clip('RUN_LOOP', [[0, RUN_CONTACT], [0.13, RUN_PASS], [0.26, mirrorPose(RUN_CONTACT)], [0.39, mirrorPose(RUN_PASS)]], 0.52),
    RUN_TURN: clip('RUN_TURN', [[0, SKID], [0.09, { ...SKID, hips: [0, 0, -1.3] }], [0.18, { ...LAND_B, hips: [0, 0, -Math.PI] }]]),
    RUN_STOP: clip('RUN_STOP', [[0, RUN_CONTACT], [0.14, SKID]]),
    CROUCH: clip('CROUCH', [[0, IDLE_A], [0.2, CROUCH_POSE]]),
    CROUCH_WALK: clip('CROUCH_WALK', [[0, CRAWL], [0.38, mirrorPose(CRAWL)]], 0.76),
    JUMP_STANDING: clip('JUMP_STANDING', [[0, JUMP_TAKEOFF], [0.3, JUMP_TUCK], [0.72, JUMP_REACH]]),
    JUMP_RUNNING: clip('JUMP_RUNNING', [[0, RUN_CONTACT], [0.2, LEAP], [0.5, { ...LEAP, dz: 0 }], [0.75, JUMP_REACH]]),
    FALL: clip('FALL', [[0, FALL_A], [0.4, { ...mirrorPose(FALL_A), upperarm: [-2.1, 0.55] }]], 0.8),
    LAND_SOFT: clip('LAND_SOFT', [[0, LAND_A], [0.1, LAND_B]]),
    LAND_HARD: clip('LAND_HARD', [[0, LAND_A], [0.1, LAND_DEEP], [0.25, LAND_DEEP], [0.35, LAND_A]]),
    LEDGE_GRAB: clip('LEDGE_GRAB', [[0, JUMP_REACH], [0.12, HANG]]),
    LEDGE_HANG: clip('LEDGE_HANG', [[0, HANG], [1.0, { ...HANG, spine: 0.03, thigh: -0.28, shin: 0.42 }]], 2.0),
    LEDGE_CLIMB_UP: clip('LEDGE_CLIMB_UP', [[0, HANG], [0.23, PULL], [0.42, MANTLE]]),
    LEDGE_DROP: clip('LEDGE_DROP', [[0, HANG], [0.08, { ...FALL_A, upperarm: [-2.5, 0.3] }]]),
    CLIMB_DOWN: clip('CLIMB_DOWN', [[0, MANTLE], [0.13, PULL], [0.3, HANG]]),
    DEAD: clip('DEAD', [[0, LAND_A], [0.5, SLUMP]]),
  };
}

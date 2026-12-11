// tests/engine/anim_graph.test.mjs — node --test tests/engine/anim_graph.test.mjs
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import {
  HUMANOID_IK_CHAINS, HUMANOID_SOLES, computeInvBindMatrices, createAnimGraph, createHumanoidSkeleton, createProceduralPopClips,
  quatSlerp,
} from '../../web/engine/anim_graph.js';

const POP_STATES = [
  'IDLE', 'STEP', 'RUN_START', 'RUN_LOOP', 'RUN_TURN', 'RUN_STOP', 'CROUCH', 'CROUCH_WALK', 'JUMP_STANDING',
  'JUMP_RUNNING', 'FALL', 'LAND_SOFT', 'LAND_HARD', 'LEDGE_GRAB', 'LEDGE_HANG', 'LEDGE_CLIMB_UP', 'LEDGE_DROP',
];

const skeleton = createHumanoidSkeleton();
const clips = createProceduralPopClips(skeleton);
const boneIndex = new Map(skeleton.bones.map((b, i) => [b.name, i]));
const newGraph = (opts = {}) => createAnimGraph({ skeleton, clips, ikChains: HUMANOID_IK_CHAINS, ...opts });

const close = (a, b, eps = 1e-6, msg = '') => assert.ok(Math.abs(a - b) <= eps, `${msg} expected ${a} ≈ ${b} (±${eps})`);
const closeArr = (a, b, eps = 1e-6) => { assert.equal(a.length, b.length); for (let i = 0; i < b.length; i++) close(a[i], b[i], eps, `[${i}]`); };
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const allFinite = (arr) => arr.every(Number.isFinite);
const axisAngle = ([x, y, z], a) => { const s = Math.sin(a / 2) / Math.hypot(x, y, z); return [x * s, y * s, z * s, Math.cos(a / 2)]; };
const qAngle = (q) => 2 * Math.acos(Math.min(1, Math.abs(q[3])));   // rotation angle of a unit quaternion

function pose(state, stateTime = 0, extra = {}) {
  return { x: 0, y: 0, z: 0, facing: 1, state, stateTime, prevState: state, blendAlpha: 1, ikTargets: {}, ...extra };
}
function jointOf(graph, name) {
  const p = graph.getWorldBonePositions(), i = boneIndex.get(name) * 3;
  return [p[i], p[i + 1], p[i + 2]];
}
// Column-major mat4 (at offset o) applied to point p.
function xform(m, o, [x, y, z]) {
  return [0, 1, 2].map((r) => m[o + r] * x + m[o + 4 + r] * y + m[o + 8 + r] * z + m[o + 12 + r]);
}
// Character frame → world direction for a facing (yaw π when facing < 0).
const toWorld = ([x, y, z], facing) => [facing * x, facing * y, z];
function snapshot(graph, p) {
  const m = Float32Array.from(graph.evaluate(p));
  return { m, pos: Float32Array.from(graph.getWorldBonePositions()) };
}
const target = ([x, y, z], weight = 1) => ({ x, y, z, weight });
const REST_JOINTS = (() => { const g = newGraph({ clips: {} }); g.evaluate(pose('REST')); return Float64Array.from(g.getWorldBonePositions()); })();
// World position of a humanoid chain's effector from a palette (humanoid bind frames are unrotated).
function effectorOf(m, key) {
  const { end, effector } = HUMANOID_IK_CHAINS[key], b = boneIndex.get(end);
  return xform(m, b * 16, [0, 1, 2].map((k) => REST_JOINTS[b * 3 + k] + effector[k]));
}

// player_sim FEET_PINNED soles (FOOT_FORWARD 0.08, FOOT_SPREAD 0.10) for a character at the origin facing +1.
const PINNED_SOLES = { lFoot: [0.08, 0.10, 0], rFoot: [-0.08, -0.10, 0] };
const pinnedSoles = (weight = 1, facing = 1) => ({
  lFoot: target(toWorld(PINNED_SOLES.lFoot, facing), weight), rFoot: target(toWorld(PINNED_SOLES.rFoot, facing), weight),
});
// Boot sole proxy rigid in the foot frame, fitted to the shipped prince.hskin boot: flat from heel to
// ball, toe tip sprung 2 cm. Its lowest point is the boot's floor clearance.
const BOOT_SOLE = [[-0.02, 0, -0.08], [0.11, 0, -0.08], [0.20, 0, -0.06]];
const [HEEL, , TOE] = BOOT_SOLE;
function solePoint(m, side, o) {
  const b = boneIndex.get(`foot_${side}`);
  return xform(m, b * 16, o.map((v, k) => REST_JOINTS[b * 3 + k] + v));
}
const soleClearance = (m) => Math.min(...['l', 'r'].flatMap((side) => BOOT_SOLE.map((o) => solePoint(m, side, o)[2])));
// The shipped boots (HUMANOID_SOLES, kept above pose.z by the grounded floor rule), height above floor z.
const bootClearance = (m, z = 0) => Math.min(...Object.entries(HUMANOID_SOLES).flatMap(([bone, pts]) => {
  const b = boneIndex.get(bone);
  return pts.map((o) => xform(m, b * 16, o.map((v, k) => REST_JOINTS[b * 3 + k] + v))[2]);
})) - z;
// World +X axis of a bone (humanoid bind frames are unrotated, so the palette carries the world rotation).
const axisOf = (m, name) => { const o = boneIndex.get(name) * 16; return [m[o], m[o + 1], m[o + 2]]; };
const maxJointDelta = (a, b) => { let d = 0; for (let i = 0; i < b.length; i += 3) d = Math.max(d, dist(a.subarray(i), b.subarray(i))); return d; };
// The primary clip and its variants; [clip] as a clips entry plays just that one.
const variantsOf = (state) => [clips[state], ...(clips[state].variants ?? [])];

describe('1. skeleton, FK and inverse bind matrices', () => {
  test('humanoid skeleton: 16–20 bones, parents-first, 1.75 m proportions, mirrored sides', () => {
    const { bones } = skeleton;
    assert.ok(bones.length >= 16 && bones.length <= 20, `${bones.length} bones`);
    assert.equal(new Set(bones.map((b) => b.name)).size, bones.length);
    bones.forEach((b, i) => assert.ok(b.parent >= -1 && b.parent < i, `${b.name} parent order`));
    const g = newGraph({ clips: {} });
    g.evaluate(pose('REST'));
    close(jointOf(g, 'hips')[2], 0.95, 1e-6);
    close(jointOf(g, 'upperarm_l')[2], 1.45, 1e-6);
    close(jointOf(g, 'foot_l')[2], 0.08, 1e-6);
    assert.ok(jointOf(g, 'head')[2] > 1.5 && jointOf(g, 'head')[2] < 1.75);
    for (const name of ['upperarm', 'hand', 'thigh', 'foot']) {
      const l = jointOf(g, `${name}_l`), r = jointOf(g, `${name}_r`);
      closeArr([l[0], l[1], l[2]], [r[0], -r[1], r[2]], 1e-6);
      assert.ok(l[1] > 0, `${name}_l on the +Y (left) side`);
    }
  });

  test('regression: a child-first palette order loads and keeps the supplied palette slots', () => {
    const bones = [
      { name: 'hand', parent: 1, restPos: [0, 0, -0.5], restQuat: [0, 0, 0, 1] },
      { name: 'root', parent: -1, restPos: [0, 0, 1], restQuat: [0, 0, 0, 1] },
    ];
    const inv = computeInvBindMatrices(bones);
    closeArr(Array.from(inv[0].subarray(12, 15)), [0, 0, -0.5]);
    closeArr(Array.from(inv[1].subarray(12, 15)), [0, 0, -1]);
    const LIFT = { name: 'LIFT', duration: 1, loop: false, tracks: { root: { times: [0, 1], pos: [[0, 0, 1], [0, 0, 2]] } } };
    const g = createAnimGraph({ skeleton: { bones }, clips: { LIFT } });
    const rest = Float32Array.from(g.evaluate(pose('REST')));
    closeArr(rest, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    closeArr(Array.from(g.getWorldBonePositions()), [0, 0, 0.5, 0, 0, 1]);
    const lifted = g.evaluate(pose('LIFT', 1));
    closeArr(Array.from(g.getWorldBonePositions()), [0, 0, 1.5, 0, 0, 2]);
    closeArr(xform(lifted, 0, [0, 0, 0.5]), [0, 0, 1.5], 1e-6);     // slot 0 still skins the hand
    // A deeper scramble poses exactly like the same rig listed parents-first.
    const b = (name, parent, z) => ({ name, parent, restPos: [0.1, 0, z], restQuat: axisAngle([0, 1, 0], 0.3) });
    const scrambled = [b('c', 2, -0.3), b('a', -1, 1), b('b', 1, -0.4)], ordered = [b('a', -1, 1), b('b', 0, -0.4), b('c', 1, -0.3)];
    const posOf = (bs) => { const gg = createAnimGraph({ skeleton: { bones: bs } }); gg.evaluate(pose('REST', 0, { x: 2, facing: -1 })); return gg.getWorldBonePositions(); };
    const ps = posOf(scrambled), po = posOf(ordered);
    [[0, 2], [1, 0], [2, 1]].forEach(([i, j]) => closeArr(Array.from(ps.subarray(i * 3, i * 3 + 3)), Array.from(po.subarray(j * 3, j * 3 + 3))));
  });

  test('rest pose: worldMat · invBindMat is identity for every bone (1e-5)', () => {
    const m = newGraph({ clips: {} }).evaluate(pose('REST'));
    const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    for (let b = 0; b < skeleton.bones.length; b++) closeArr(m.subarray(b * 16, b * 16 + 16), I, 1e-5);
  });

  test('rest identity also holds for rotated rest frames; missing invBindMat is computed', () => {
    const bones = [
      { name: 'a', parent: -1, restPos: [0.3, -0.2, 1.0], restQuat: axisAngle([0.2, 1, 0.4], 0.9) },
      { name: 'b', parent: 0, restPos: [0, 0.1, 0.5], restQuat: axisAngle([1, -0.3, 0.2], -1.3) },
      { name: 'c', parent: 1, restPos: [0.4, 0, -0.1], restQuat: axisAngle([0, 0.5, 1], 2.2) },
      { name: 'd', parent: 0, restPos: [-0.2, 0.3, 0], restQuat: axisAngle([1, 1, 1], 0.7) },
    ];
    const inv = computeInvBindMatrices(bones);
    assert.equal(inv.length, 4);
    assert.ok(inv.every((m) => m instanceof Float32Array && m.length === 16));
    for (const withInv of [true, false]) {
      const sk = { bones: bones.map((b, i) => (withInv ? { ...b, invBindMat: inv[i] } : b)) };
      const m = createAnimGraph({ skeleton: sk }).evaluate(pose('REST'));
      for (let b = 0; b < 4; b++) closeArr(m.subarray(b * 16, b * 16 + 16), [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 1e-5);
    }
  });

  test('FK applies parent rotation to child offsets (root yawed 90° → child +X lands on +Y)', () => {
    const sk = { bones: [
      { name: 'root', parent: -1, restPos: [0, 0, 1], restQuat: axisAngle([0, 0, 1], Math.PI / 2) },
      { name: 'tip', parent: 0, restPos: [1, 0, 0], restQuat: [0, 0, 0, 1] },
    ] };
    const g = createAnimGraph({ skeleton: sk });
    g.evaluate(pose('REST', 0, { x: 2, y: 3, z: 4 }));
    closeArr(g.getWorldBonePositions(), [2, 3, 5, 2, 4, 5], 1e-6);
  });

  test('palette is column-major with the character placement and facing yaw baked in', () => {
    const g = newGraph({ clips: {} });
    const m = g.evaluate(pose('REST', 0, { x: 5, y: 0.5, z: 1 }));
    for (let b = 0; b < skeleton.bones.length; b++) {
      closeArr(m.subarray(b * 16, b * 16 + 16), [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0.5, 1, 1], 1e-5);
    }
    const f = g.evaluate(pose('REST', 0, { x: 5, y: 0.5, z: 1, facing: -1 }));
    closeArr(f.subarray(0, 16), [-1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 5, 0.5, 1, 1], 1e-5);
    closeArr(xform(f, 0, [1, 2, 3]), [4, -1.5, 4], 1e-5);   // +X forward now points to −X
  });

  test('skinning palette maps every rest joint onto its animated world joint (incl. IK)', () => {
    const rest = newGraph({ clips: {} });
    rest.evaluate(pose('REST'));
    const restPos = Float32Array.from(rest.getWorldBonePositions());
    const g = newGraph();
    const m = g.evaluate(pose('RUN_LOOP', 0.21, {
      x: 7, z: 0.4, facing: -1,
      ikTargets: { lHand: { x: 6.7, y: -0.3, z: 1.6, weight: 1 }, rFoot: { x: 7.1, y: 0.1, z: 0.4, weight: 0.6 } },
    }));
    const world = g.getWorldBonePositions();
    for (let b = 0; b < skeleton.bones.length; b++) {
      closeArr(xform(m, b * 16, restPos.subarray(b * 3, b * 3 + 3)), world.subarray(b * 3, b * 3 + 3), 1e-4);
    }
  });
});

describe('2. clip sampling and shortest-path SLERP', () => {
  test('antipodal quaternions: q and −q interpolate as the same rotation, unit length', () => {
    for (let t = 0; t <= 1.0001; t += 0.1) {
      const q = quatSlerp([0, 0, 0, 1], [0, 0, 0, -1], t);
      close(Math.hypot(...q), 1, 1e-12);
      close(qAngle(q), 0, 1e-6, `t=${t}`);
    }
  });

  test('negated 90° target still takes the 90° short arc, never the 270° long way', () => {
    const a = [0, 0, 0, 1], b = axisAngle([0, 0, 1], Math.PI / 2).map((c) => -c);
    for (let t = 0; t <= 1.0001; t += 0.05) {
      const q = quatSlerp(a, b, t);
      close(Math.hypot(...q), 1, 1e-12);
      close(qAngle(q), t * Math.PI / 2, 1e-9, `t=${t}`);
    }
    const near179 = quatSlerp(a, axisAngle([0, 0, 1], Math.PI * 179 / 180), 0.5);
    close(qAngle(near179), Math.PI * 89.5 / 180, 1e-9);
    const tiny = quatSlerp(a, axisAngle([1, 0, 0], 1e-7), 0.5);
    assert.ok(allFinite(tiny));
    close(Math.hypot(...tiny), 1, 1e-12);
  });

  test('tracks: linear pos, slerped quat (short arc across sign flips), loop wraps, non-loop clamps', () => {
    const sk = { bones: [
      { name: 'root', parent: -1, restPos: [0, 0, 1], restQuat: [0, 0, 0, 1] },
      { name: 'tip', parent: 0, restPos: [1, 0, 0], restQuat: [0, 0, 0, 1] },
    ] };
    const track = { times: [0, 1], pos: [[0, 0, 1], [2, 0, 1]], quat: [[0, 0, 0, 1], axisAngle([0, 0, 1], Math.PI / 2).map((c) => -c)] };
    const g = createAnimGraph({ skeleton: sk, clips: {
      LOOP: { name: 'LOOP', duration: 1, loop: true, tracks: { root: track } },
      ONCE: { name: 'ONCE', duration: 1, loop: false, tracks: { root: track } },
    } });
    const tip = () => Array.from(g.getWorldBonePositions().subarray(3, 6));
    const c45 = Math.SQRT1_2;
    g.evaluate(pose('ONCE', 0.5)); closeArr(tip(), [1 + c45, c45, 1], 1e-6);
    g.evaluate(pose('LOOP', 1.5)); closeArr(tip(), [1 + c45, c45, 1], 1e-6);
    g.evaluate(pose('ONCE', 1.5)); closeArr(tip(), [2, 1, 1], 1e-6);
    g.evaluate(pose('ONCE', -1)); closeArr(tip(), [1, 0, 1], 1e-6);
    g.evaluate(pose('LOOP', 0.25)); closeArr(Array.from(g.getWorldBonePositions().subarray(0, 3)), [0.5, 0, 1], 1e-6);
  });
});

describe('3. cross-fade blending', () => {
  test('IDLE → CROUCH at blendAlpha 0 / 0.5 / 1 matches the endpoints and lies between them', () => {
    const idle = snapshot(newGraph(), pose('IDLE', 0.6));
    const crouch = snapshot(newGraph(), pose('CROUCH', 0.15));
    const g = newGraph();
    g.evaluate(pose('IDLE', 0.6));
    const fade = (alpha) => snapshot(g, pose('CROUCH', 0.15, { prevState: 'IDLE', blendAlpha: alpha }));
    // The fade source is the pose shown when the state changed (IDLE at 0.6 s).
    const a0 = fade(0), a5 = fade(0.5), a1 = fade(1);
    closeArr(a0.m, idle.m, 1e-6);
    closeArr(a1.m, crouch.m, 1e-6);
    assert.ok(allFinite(a5.m) && allFinite(a5.pos));
    const hz = (s) => s.pos[boneIndex.get('hips') * 3 + 2];
    assert.ok(hz(a5) < hz(a0) - 0.1 && hz(a5) > hz(a1) + 0.1, `hips z ${hz(a0)} > ${hz(a5)} > ${hz(a1)}`);
    assert.ok(hz(idle) > hz(crouch) + 0.3, `idle hips ${hz(idle)} vs crouch ${hz(crouch)}`);
  });

  test('sweeping blendAlpha 0 → 1 (IDLE → CROUCH and back) is smooth and NaN-free', () => {
    for (const [from, to] of [['IDLE', 'CROUCH'], ['CROUCH', 'IDLE']]) {
      const g = newGraph();
      g.evaluate(pose(from, 0.4));
      let prev = null, prevHz = null;
      for (let i = 0; i <= 20; i++) {
        const s = snapshot(g, pose(to, 0.05, { prevState: from, blendAlpha: i / 20 }));
        assert.ok(allFinite(s.m) && allFinite(s.pos));
        const hz = s.pos[boneIndex.get('hips') * 3 + 2];
        if (prev) {
          for (let b = 0; b < skeleton.bones.length; b++) {
            assert.ok(dist(s.pos.subarray(b * 3), prev.pos.subarray(b * 3)) < 0.08, `${to} α=${i / 20} bone ${b} jumped`);
          }
          assert.ok(from === 'IDLE' ? hz <= prevHz + 1e-9 : hz >= prevHz - 1e-9, 'hips height is monotonic');
        }
        prev = s; prevHz = hz;
      }
    }
  });

  test('fade starts from the displayed pose, not from the outgoing clip at t = 0', () => {
    const g = newGraph();
    g.evaluate(pose('RUN_LOOP', 1.37));
    const s = snapshot(g, pose('RUN_STOP', 0, { prevState: 'RUN_LOOP', blendAlpha: 0 }));
    closeArr(s.m, snapshot(newGraph(), pose('RUN_LOOP', 1.37)).m, 1e-6);
    assert.ok(dist(s.pos.subarray(boneIndex.get('foot_r') * 3), snapshot(newGraph(), pose('RUN_LOOP', 0)).pos.subarray(boneIndex.get('foot_r') * 3)) > 0.05);
  });

  test('regression: interrupting a fade (RUN_LOOP → RUN_STOP → JUMP_STANDING) starts from the shown blend', () => {
    // Without IK, and with an unchanged partial-weight hand target that must not be applied twice.
    for (const ikTargets of [{}, { lHand: target([0.30, 0.19, 1.45], 0.5) }]) {
      const g = newGraph();
      g.evaluate(pose('RUN_LOOP', 0.23, { ikTargets }));
      const shown = snapshot(g, pose('RUN_STOP', 1 / 120, { prevState: 'RUN_LOOP', blendAlpha: 1 / 12, ikTargets }));
      let prev = snapshot(g, pose('JUMP_STANDING', 0, { prevState: 'RUN_STOP', blendAlpha: 0, ikTargets }));
      closeArr(prev.pos, shown.pos, 1e-6);
      closeArr(prev.m, shown.m, 1e-6);
      for (let k = 1; k <= 12; k++) {                   // T6: blendAlpha = stateTime / 0.10 at 120 Hz
        const s = snapshot(g, pose('JUMP_STANDING', k / 120, { prevState: 'RUN_STOP', blendAlpha: k / 12, ikTargets }));
        for (let b = 0; b < skeleton.bones.length; b++) {
          assert.ok(dist(s.pos.subarray(b * 3), prev.pos.subarray(b * 3)) < 0.15, `tick ${k} bone ${b} jumped`);
        }
        prev = s;
      }
      closeArr(prev.m, snapshot(newGraph(), pose('JUMP_STANDING', 0.1, { ikTargets })).m, 1e-6);
    }
  });

  test('facing flip at a transition (RUN_TURN → RUN_START) keeps the world pose continuous', () => {
    const g = newGraph();
    const before = snapshot(g, pose('RUN_TURN', clips.RUN_TURN.duration, { x: 4 }));
    const after = snapshot(g, pose('RUN_START', 0, { x: 4, facing: -1, prevState: 'RUN_TURN', blendAlpha: 0 }));
    closeArr(after.pos, before.pos, 1e-5);
    closeArr(after.m, before.m, 1e-5);
  });

  test('state re-entry (stateTime resets) fades from the old phase of the same clip', () => {
    const g = newGraph();
    const before = snapshot(g, pose('RUN_START', 0.1));
    closeArr(snapshot(g, pose('RUN_START', 0, { blendAlpha: 0 })).m, before.m, 1e-6);
  });

  test('missing clips: unknown state rests; unknown prevState skips the fade', () => {
    const rest = snapshot(newGraph({ clips: {} }), pose('REST'));
    closeArr(snapshot(newGraph(), pose('NOT_A_STATE')).m, rest.m, 1e-7);
    const crouch = snapshot(newGraph(), pose('CROUCH', 0.1));
    closeArr(snapshot(newGraph(), pose('CROUCH', 0.1, { prevState: 'NOPE', blendAlpha: 0 })).m, crouch.m, 1e-7);
  });
});

describe('4. 2-bone IK post-pass', () => {
  const CHAINS = Object.entries(HUMANOID_IK_CHAINS);
  const DIRS = { lHand: [0.5, 0.2, 0.8], rHand: [0.7, -0.3, -0.1], lFoot: [0.3, 0.1, -1], rFoot: [-0.2, -0.1, -1] };
  // Root joint and link lengths (root → mid, mid → effector) of a chain in an FK pose.
  function chainSetup(state, facing, key) {
    const c = HUMANOID_IK_CHAINS[key];
    const g = newGraph();
    const m = g.evaluate(pose(state, 0.3, { x: 3, z: 0.5, facing }));
    const root = jointOf(g, c.root), mid = jointOf(g, c.mid);
    return { c, root, L1: dist(root, mid), L2: dist(mid, effectorOf(m, key)) };
  }
  const goalAt = (root, dir, d, facing) => {
    const w = toWorld(dir, facing), l = Math.hypot(...w);
    return root.map((r, k) => r + (w[k] / l) * d);
  };

  test('in reach: every chain lands its effector within 1e-3 m of the goal, bone lengths preserved', () => {
    for (const facing of [1, -1]) {
      for (const [key, c] of CHAINS) {
        const { root, L1, L2 } = chainSetup('IDLE', facing, key);
        for (const frac of [0.35, 0.6, 0.85]) {
          const goal = goalAt(root, DIRS[key], frac * (L1 + L2), facing);
          const g = newGraph();
          const end = effectorOf(g.evaluate(pose('IDLE', 0.3, { x: 3, z: 0.5, facing, ikTargets: { [key]: target(goal) } })), key);
          assert.ok(dist(end, goal) < 1e-3, `${key} facing ${facing} frac ${frac}: miss ${dist(end, goal)}`);
          closeArr(jointOf(g, c.root), root, 1e-5);
          close(dist(jointOf(g, c.root), jointOf(g, c.mid)), L1, 1e-5);
          close(dist(jointOf(g, c.mid), end), L2, 1e-5);
        }
      }
    }
  });

  test('weight blends smoothly: 0 equals no IK, ramping to 1 moves the hand continuously onto the goal', () => {
    const { root, L1, L2 } = chainSetup('IDLE', 1, 'lHand');
    const goal = goalAt(root, [0.6, 0.3, 0.6], 0.7 * (L1 + L2), 1);
    const noIk = snapshot(newGraph(), pose('IDLE', 0.3, { x: 3, z: 0.5 }));
    const zero = snapshot(newGraph(), pose('IDLE', 0.3, { x: 3, z: 0.5, ikTargets: { lHand: target(goal, 0) } }));
    assert.deepEqual(zero.m, noIk.m);
    let prev = null;
    for (let i = 0; i <= 20; i++) {
      const g = newGraph();
      g.evaluate(pose('IDLE', 0.3, { x: 3, z: 0.5, ikTargets: { lHand: target(goal, i / 20) } }));
      const hand = jointOf(g, 'hand_l');
      assert.ok(allFinite(hand));
      if (prev) assert.ok(dist(hand, prev) < 0.12, `weight ${i / 20} jumped ${dist(hand, prev)}`);
      prev = hand;
    }
    assert.ok(dist(prev, goal) < 1e-3);
  });

  test('out of reach: straightens toward the goal, never overextends, degrades continuously', () => {
    for (const [key] of CHAINS) {
      const { root, L1, L2 } = chainSetup('IDLE', -1, key);
      let prevEnd = null, prevGoal = null;
      for (let i = 0; i <= 120; i++) {
        const goal = goalAt(root, DIRS[key], (0.02 + i * 0.025) * (L1 + L2), -1);
        const g = newGraph();
        const end = effectorOf(g.evaluate(pose('IDLE', 0.3, { x: 3, z: 0.5, facing: -1, ikTargets: { [key]: target(goal) } })), key);
        assert.ok(allFinite(g.getWorldBonePositions()), `${key} NaN at step ${i}`);
        assert.ok(dist(end, root) <= L1 + L2 + 1e-6, `${key} overextended`);
        if (prevEnd) assert.ok(dist(end, prevEnd) <= dist(goal, prevGoal) + 1e-4, `${key} end jumped at step ${i}`);
        prevEnd = end; prevGoal = goal;
      }
      const far = goalAt(root, DIRS[key], 10, -1), dir = toWorld(DIRS[key], -1), l = Math.hypot(...dir);
      const along = prevEnd.map((e, k) => e - root[k]);
      close((along[0] * dir[0] + along[1] * dir[1] + along[2] * dir[2]) / (l * Math.hypot(...along)), 1, 1e-6, `${key} aims at goal`);
      assert.ok(dist(prevEnd, root) > 0.97 * (L1 + L2), `${key} nearly straight`);
      assert.ok(dist(far, root) > 9);
    }
  });

  test('goal coincident with the shoulder, zero-length bones and NaN targets stay NaN-free', () => {
    for (const facing of [1, -1]) {
      const { root, L1, L2 } = chainSetup('LEDGE_HANG', facing, 'lHand');
      const g = newGraph();
      const m = g.evaluate(pose('LEDGE_HANG', 0.3, { x: 3, z: 0.5, facing, ikTargets: { lHand: target(root) } }));
      assert.ok(allFinite(m) && allFinite(g.getWorldBonePositions()));
      const hand = jointOf(g, 'hand_l');
      close(dist(hand, root), Math.abs(L1 - L2), 1e-5, 'folds to the geometric minimum reach');
      close(dist(jointOf(g, 'forearm_l'), hand), L2, 1e-5);
    }
    const flat = { bones: ['a', 'b', 'c'].map((name, i) => ({ name, parent: i - 1, restPos: [0, 0, i === 0 ? 1 : 0], restQuat: [0, 0, 0, 1] })) };
    const g = createAnimGraph({ skeleton: flat, ikChains: { lHand: { root: 'a', mid: 'b', end: 'c', axis: [0, 1, 0] } } });
    for (const t of [{ x: 0, y: 0, z: 1 }, { x: 1, y: 2, z: 3 }]) {
      assert.ok(allFinite(g.evaluate(pose('REST', 0, { ikTargets: { lHand: { ...t, weight: 1 } } }))));
    }
    const noIk = snapshot(newGraph(), pose('IDLE', 0.3));
    const nan = snapshot(newGraph(), pose('IDLE', 0.3, { ikTargets: { lHand: { x: NaN, y: 0, z: 1, weight: 1 } } }));
    assert.deepEqual(nan.m, noIk.m);
  });

  test('regression: the elbow stays continuous across the old pole line and the hinge axis (no bend flip)', () => {
    for (const facing of [1, -1]) {
      const g = newGraph({ clips: {} });
      g.evaluate(pose('REST', 0, { facing }));
      const sh = jointOf(g, 'upperarm_l');
      const solve = (rel) => {
        const goal = sh.map((s, k) => s + toWorld(rel, facing)[k]);
        g.evaluate(pose('REST', 0, { facing, ikTargets: { lHand: target(goal) } }));
        assert.ok(dist(jointOf(g, 'hand_l'), goal) < 1e-4, `wrist on goal ${rel}`);
        return jointOf(g, 'forearm_l');
      };
      assert.ok(dist(solve([-0.2, -1e-6, -0.2]), solve([-0.2, 1e-6, -0.2])) < 1e-4, 'elbow stays put across the old pole line');
      // Reviewer case: goal (∓1e-6, 0.49, 1.45) m, i.e. straight out along the lateral hinge axis.
      assert.ok(dist(solve([-1e-6, 0.3, 0]), solve([1e-6, 0.3, 0])) < 1e-4, 'elbow stays put across the hinge axis');
      // Full goal circles in the sagittal plane (through the old pole direction at 225°) and the
      // transverse plane (through +Y and −Y, both along the hinge axis).
      for (const circle of [(a) => [0.4 * Math.cos(a), 0, 0.4 * Math.sin(a)], (a) => [0.4 * Math.cos(a), 0.4 * Math.sin(a), 0]]) {
        let prev = solve(circle(0));
        for (let deg = 1; deg <= 360; deg++) {
          const elbow = solve(circle((deg * Math.PI) / 180));
          assert.ok(dist(elbow, prev) < 0.02, `facing ${facing}: elbow jumped ${dist(elbow, prev)} at ${deg}°`);
          prev = elbow;
        }
      }
      // Deactivating the chain reseeds it: the next solve matches a fresh graph.
      g.evaluate(pose('REST', 0, { facing }));
      const goal = sh.map((s, k) => s + toWorld([0.3, 0.05, 0.2], facing)[k]);
      const fresh = newGraph({ clips: {} });
      fresh.evaluate(pose('REST', 0, { facing, ikTargets: { lHand: target(goal) } }));
      g.evaluate(pose('REST', 0, { facing, ikTargets: { lHand: target(goal) } }));
      closeArr(jointOf(g, 'forearm_l'), jointOf(fresh, 'forearm_l'), 1e-6);
    }
  });

  test('regression: targets at or next to the root joint are reached exactly (geometric minimum reach)', () => {
    const link = (name, parent, z) => ({ name, parent, restPos: [0, 0, z], restQuat: [0, 0, 0, 1] });
    for (const L2 of [0.3, 0.2]) {
      const bones = [link('a', -1, 1), link('b', 0, -0.3), link('c', 1, -L2)];
      const g = createAnimGraph({ skeleton: { bones }, ikChains: { lHand: { root: 'a', mid: 'b', end: 'c', axis: [0, 1, 0] } } });
      const hand = (x, y = 0, z = 1) => {
        g.evaluate(pose('REST', 0, { ikTargets: { lHand: target([x, y, z]) } }));
        return Array.from(g.getWorldBonePositions().subarray(6, 9));
      };
      const lo = 0.3 - L2;
      for (const d of [lo + 0.001, lo + 0.01, lo + 0.1]) closeArr(hand(d), [d, 0, 1], 1e-6);
      if (lo === 0) {
        closeArr(hand(0), [0, 0, 1], 1e-6);
        assert.ok(dist(hand(1e-6), hand(-1e-6)) <= 3e-6, 'crossing the root moves the hand continuously');
      } else {
        close(dist(hand(0.2 * lo), [0, 0, 1]), lo, 1e-6, 'unequal links fold to |L1 − L2|');
      }
    }
  });

  test('regression: default chains put the wrist / sole exactly on T6 gameplay targets', () => {
    const rest = newGraph({ clips: {} });
    rest.evaluate(pose('REST', 0, { ikTargets: { lHand: target([0.30, 0.19, 1.45]), rHand: target([0.30, -0.19, 1.45]) } }));
    assert.ok(dist(jointOf(rest, 'hand_l'), [0.30, 0.19, 1.45]) < 1e-3, 'lHand grip');
    assert.ok(dist(jointOf(rest, 'hand_r'), [0.30, -0.19, 1.45]) < 1e-3, 'rHand grip');
    for (const f of [1, -1]) {
      const lip = { lHand: [6, 0.18 * f, 2], rHand: [6, -0.18 * f, 2] };
      const hang = newGraph();
      hang.evaluate(pose('LEDGE_HANG', 0.5, { x: 6 - 0.27 * f, z: 0.25, facing: f, ikTargets: { lHand: target(lip.lHand), rHand: target(lip.rHand) } }));
      assert.ok(dist(jointOf(hang, 'hand_l'), lip.lHand) < 1e-3 && dist(jointOf(hang, 'hand_r'), lip.rHand) < 1e-3, `hang facing ${f}`);
      const soles = { lFoot: [3 + 0.08 * f, 0.1 * f, 0], rFoot: [3 - 0.08 * f, -0.1 * f, 0] };
      for (const [s, t] of [['IDLE', 0], ['IDLE', 1.2], ['CROUCH', 0.2], ['LAND_SOFT', 0.05], ['LAND_HARD', 0.2]]) {
        const m = newGraph().evaluate(pose(s, t, { x: 3, facing: f, ikTargets: { lFoot: target(soles.lFoot), rFoot: target(soles.rFoot) } }));
        for (const key of ['lFoot', 'rFoot']) assert.ok(dist(effectorOf(m, key), soles[key]) < 1e-3, `${s}@${t} ${key} facing ${f}`);
      }
    }
  });
});

describe('5. procedural PoP clips', () => {
  test('every canonical state has a valid clip with tracks; locomotion loops loop', () => {
    for (const s of POP_STATES) {
      const c = clips[s];
      assert.ok(c, `${s} missing`);
      assert.equal(c.name, s);
      assert.ok(c.duration > 0 && c.duration <= 3, `${s} duration ${c.duration}`);
      assert.ok(Object.keys(c.tracks).length >= 8, `${s} animates the body`);
    }
    for (const s of ['IDLE', 'RUN_LOOP', 'CROUCH', 'CROUCH_WALK', 'FALL', 'LEDGE_HANG']) assert.equal(clips[s].loop, true, s);
    for (const s of ['STEP', 'JUMP_STANDING', 'LAND_HARD', 'LEDGE_CLIMB_UP']) assert.equal(clips[s].loop, false, s);
  });

  test('all clips evaluate NaN-free across their duration; loops are seamless', () => {
    const g = newGraph();
    for (const [s, c] of Object.entries(clips)) {
      for (let i = 0; i <= 10; i++) assert.ok(allFinite(g.evaluate(pose(s, (i / 10) * c.duration))), `${s} @${i / 10}`);
      if (c.loop) {
        const a = snapshot(newGraph(), pose(s, 0)), b = snapshot(newGraph(), pose(s, c.duration - 1e-4));
        for (let k = 0; k < a.pos.length; k++) close(a.pos[k], b.pos[k], 2e-3, `${s} seam`);
      }
    }
  });

  test('clips are pairwise distinct poses', () => {
    const poses = Object.entries(clips).map(([s, c]) => [s, snapshot(newGraph(), pose(s, 0.6 * c.duration)).pos]);
    for (let i = 0; i < poses.length; i++) {
      for (let j = i + 1; j < poses.length; j++) {
        let maxD = 0;
        for (let b = 0; b < skeleton.bones.length; b++) maxD = Math.max(maxD, dist(poses[i][1].subarray(b * 3), poses[j][1].subarray(b * 3)));
        assert.ok(maxD > 0.02, `${poses[i][0]} vs ${poses[j][0]}: ${maxD}`);
      }
    }
  });

  test('poses read as PoP: crouch under 1 m, hands overhead when hanging, feet planted when grounded', () => {
    const at = (s, t) => { const g = newGraph(); g.evaluate(pose(s, t)); return g; };
    const idle = at('IDLE', 0), crouch = at('CROUCH', 1), hang = at('LEDGE_HANG', 0.5), land = at('LAND_HARD', 0.2);
    assert.ok(jointOf(crouch, 'head')[2] < 0.95 && jointOf(idle, 'head')[2] > 1.5);
    for (const side of ['l', 'r']) {
      assert.ok(jointOf(hang, `hand_${side}`)[2] > jointOf(hang, 'head')[2] + 0.25, 'hands above head');
      for (const g of [idle, crouch, land]) close(jointOf(g, `foot_${side}`)[2], 0.08, 0.03, 'ankle near floor');
    }
    const run = (t) => jointOf(at('RUN_LOOP', t), 'foot_l');
    assert.ok(dist(run(0), run(0.26)) > 0.3, 'run cycle swings the legs');
  });

  test('CROUCH is a grounded athletic squat: low hips, head down, knees forward, soles on the pinned marks', () => {
    for (const t of [0.12, 0.5, 1.0]) {               // planted from the end of the opening gather on
      const g = newGraph(), m = g.evaluate(pose('CROUCH', t));
      const hz = jointOf(g, 'hips')[2];
      assert.ok(hz >= 0.45 && hz <= 0.53, `CROUCH@${t} hips z ${hz}`);
      assert.ok(jointOf(g, 'head')[2] < 0.85, `CROUCH@${t} head z ${jointOf(g, 'head')[2]}`);
      for (const side of ['l', 'r']) {
        const hip = jointOf(g, `thigh_${side}`), knee = jointOf(g, `shin_${side}`);
        assert.ok(knee[0] > hip[0] + 0.25 && knee[2] >= 0.18 && knee[2] <= 0.45, `CROUCH@${t} knee_${side} ${knee}`);
        close(jointOf(g, `foot_${side}`)[2], 0.08, 0.005, `CROUCH@${t} ankle_${side}`);
      }
      for (const key of ['lFoot', 'rFoot']) {
        assert.ok(dist(effectorOf(m, key), PINNED_SOLES[key]) < 0.005, `CROUCH@${t} FK ${key} sole off the pinned mark`);
      }
    }
  });

  test('CROUCH opens on a gathered key: boots lifted and flat in FK, invisible once the soles are pinned', () => {
    const g = newGraph();
    let m = g.evaluate(pose('CROUCH', 0));
    for (const side of ['l', 'r']) assert.ok(jointOf(g, `foot_${side}`)[2] > 0.18, `FK gather lifts ankle_${side}`);
    assert.ok(soleClearance(m) > 0.08, `FK gather sole clearance ${soleClearance(m)}`);
    for (const t of [0, 0.03, 0.06, 0.09]) {
      m = g.evaluate(pose('CROUCH', t, { ikTargets: pinnedSoles() }));
      for (const key of ['lFoot', 'rFoot']) {
        assert.ok(dist(effectorOf(m, key), PINNED_SOLES[key]) < 0.002, `pinned CROUCH@${t} ${key} off its mark`);
      }
      close(soleClearance(m), 0, 0.002, `pinned CROUCH@${t} soles flat on the floor`);
    }
  });

  // Regression (V3R·a1): stopping a crouch-walk applied full foot IK on tick 1 of the fade, snapping the
  // ankles 24–34 cm and driving a boot 15.7 cm through the floor. player_sim now eases the pins in as
  // blendAlpha²; stop on every tick of a whole stride cycle (both halves) and follow the fade through.
  test('no pop: stopping a crouch-walk on either half of the stride keeps the ankles continuous and the boots on the floor', () => {
    const { duration } = clips.CROUCH_WALK, cycle = Math.round(duration * 120);
    for (let stop = cycle; stop < 2 * cycle; stop++) {  // after one warm cycle, stop at each tick of the next
      const g = newGraph();
      let m, floor = Infinity;
      for (let k = 0; k <= stop; k++) m = g.evaluate(pose('CROUCH_WALK', k / 120));
      floor = Math.min(floor, soleClearance(m));
      let ankles = [jointOf(g, 'foot_l'), jointOf(g, 'foot_r')];
      for (let k = 1; k <= 24; k++) {                  // 0.2 s at 120 Hz; blendAlpha = stateTime / blendDuration
        const t = k / 120, a = Math.min(1, t / 0.07);
        m = g.evaluate(pose('CROUCH', t, { prevState: 'CROUCH_WALK', blendAlpha: a, ikTargets: pinnedSoles(a * a) }));
        const at = `stop @${(stop / 120).toFixed(3)}s tick ${k}`;
        assert.ok(jointOf(g, 'hips')[2] < 0.55, `${at} hips z ${jointOf(g, 'hips')[2]}`);
        assert.ok(jointOf(g, 'head')[2] < 0.90, `${at} head z ${jointOf(g, 'head')[2]}`);
        const next = [jointOf(g, 'foot_l'), jointOf(g, 'foot_r')];
        for (const i of [0, 1]) assert.ok(dist(next[i], ankles[i]) < 0.08, `${at} ankle ${'lr'[i]} moved ${dist(next[i], ankles[i])} m`);
        assert.ok(soleClearance(m) > -0.005, `${at} boot ${soleClearance(m)} m below the floor`);
        ankles = next;
      }
      assert.ok(floor > -0.005, `crawl contact ${floor}`);
      for (const key of ['lFoot', 'rFoot']) assert.ok(dist(effectorOf(m, key), PINNED_SOLES[key]) < 0.002, `${key} settles on its mark`);
    }
  });

  test('CROUCH_WALK is a real grounded stride: long steps, hip bob, low head, counter-swinging arms', () => {
    const { duration } = clips.CROUCH_WALK, g = newGraph();
    const range = () => ({ lo: Infinity, hi: -Infinity });
    const footX = range(), hipsZ = range(), handX = range();
    let headMax = -Infinity, ankleMin = Infinity;
    const grow = (r, v) => { r.lo = Math.min(r.lo, v); r.hi = Math.max(r.hi, v); };
    for (let i = 0; i <= 208; i++) {
      g.evaluate(pose('CROUCH_WALK', (i / 208) * duration));
      grow(footX, jointOf(g, 'foot_l')[0]);
      grow(hipsZ, jointOf(g, 'hips')[2]);
      grow(handX, jointOf(g, 'hand_l')[0]);
      headMax = Math.max(headMax, jointOf(g, 'head')[2]);
      ankleMin = Math.min(ankleMin, jointOf(g, 'foot_l')[2], jointOf(g, 'foot_r')[2]);
    }
    assert.ok(footX.hi - footX.lo >= 0.25, `stride ${footX.hi - footX.lo}`);
    assert.ok(hipsZ.hi - hipsZ.lo >= 0.015 && hipsZ.hi < 0.54, `hips z ${hipsZ.lo}..${hipsZ.hi}`);
    assert.ok(headMax < 0.88, `head z ${headMax}`);
    assert.ok(handX.hi - handX.lo >= 0.08, `arm swing ${handX.hi - handX.lo}`);
    assert.ok(ankleMin >= 0.075, `ankle z ${ankleMin}`);
  });
});

describe('6. zero-allocation hot path', () => {
  test('a pre-allocated Float32Array is filled in place and identical across calls', () => {
    const g = newGraph();
    assert.equal(g.boneCount, skeleton.bones.length);
    const out = new Float32Array(g.boneCount * 16);
    const p = pose('LEDGE_HANG', 0.7, {
      x: 5.73, z: 0.25, prevState: 'LEDGE_GRAB', blendAlpha: 0.4,
      ikTargets: { lHand: { x: 6, y: 0.18, z: 2, weight: 1 }, rHand: { x: 6, y: -0.18, z: 2, weight: 1 } },
    });
    assert.equal(g.evaluate(p, out), out);
    const first = Float32Array.from(out);
    const positions = g.getWorldBonePositions();
    for (let i = 0; i < 5; i++) assert.deepEqual(g.evaluate(p, out), first);
    assert.equal(g.getWorldBonePositions(), positions, 'positions buffer is reused');
    assert.deepEqual(g.evaluate(p), first, 'internal palette matches');
    assert.throws(() => g.evaluate(p, new Float32Array(16)), /outMatrices/);
  });
});

describe('7. validation', () => {
  const bone = (name, parent, extra = {}) => ({ name, parent, restPos: [0, 0, 0], restQuat: [0, 0, 0, 1], ...extra });
  const sk = { bones: [bone('a', -1), bone('b', 0), bone('c', 1)] };
  test('rejects malformed skeletons, clips and IK chains', () => {
    assert.throws(() => createAnimGraph({ skeleton: { bones: [] } }), /non-empty/);
    assert.throws(() => createAnimGraph({ skeleton: { bones: [bone('a', 1), bone('b', 0)] } }), /cycle/);
    assert.throws(() => createAnimGraph({ skeleton: { bones: [bone('a', 0)] } }), /cycle/);
    assert.throws(() => computeInvBindMatrices([bone('a', -1), bone('b', 2), bone('c', 1)]), /cycle/);
    assert.throws(() => createAnimGraph({ skeleton: { bones: [bone('a', -1), bone('b', 2)] } }), /bone index/);
    assert.throws(() => createAnimGraph({ skeleton: { bones: [bone('a', -1), bone('a', 0)] } }), /unique/);
    assert.throws(() => createAnimGraph({ skeleton: { bones: [bone('a', -1, { restQuat: [0, 0, 0, 0] })] } }), /quaternion/);
    const clip = (tracks) => ({ X: { name: 'X', duration: 1, loop: false, tracks } });
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: clip({ zz: { times: [0], quat: [[0, 0, 0, 1]] } }) }), /matches no skeleton bone/);
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: clip({ a: { times: [0, 1], quat: [[0, 0, 0, 1]] } }) }), /one pos/);
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: clip({ a: { times: [1, 0], pos: [[0, 0, 0], [1, 0, 0]] } }) }), /ascending/);
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: { X: { duration: -1, tracks: {} } } }), /duration/);
    assert.throws(() => createAnimGraph({ skeleton: sk, ikChains: { lHand: { root: 'a', mid: 'c', end: 'b', axis: [0, 1, 0] } } }), /parent → child/);
    assert.throws(() => createAnimGraph({ skeleton: sk, ikChains: { lHand: { root: 'a', mid: 'b', end: 'c' } } }), /axis/);
    assert.throws(() => createAnimGraph({ skeleton: sk, ikChains: { lHand: { root: 'a', mid: 'b', end: 'c', axis: [0, 0, 0] } } }), /axis/);
  });

  test('variant lists: an array plays its clips in turn per entry; empty, non-array, mixed-loop and bad picks are rejected', () => {
    const turn = (name, angle, loop = false) => ({ name, duration: 1, loop, tracks: { b: { times: [0], quat: [axisAngle([0, 0, 1], angle)] } } });
    const g = createAnimGraph({ skeleton: sk, clips: { X: [turn('x0', 0), turn('x1', 1)] } });
    const angles = [];
    for (let i = 0; i < 3; i++) {
      g.evaluate(pose('X', 0.5));
      angles.push(g.getVariantIndex());
      g.evaluate(pose('X', 0));                          // stateTime went back: a new entry
    }
    assert.deepEqual(angles, [0, 1, 0]);
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: { X: [] } }), /empty/);
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: { X: { ...turn('X', 0), variants: {} } } }), /array/);
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: { X: [turn('a', 0, true), turn('b', 0)] } }), /loop/);
    assert.throws(() => createAnimGraph({ skeleton: sk, clips: { X: { ...turn('X', 0), variants: [], variantPick: 'random' } } }), /variantPick/);
  });
});

describe('8. RUN_TURN / RUN_STOP grounded brake-skid', () => {
  const ticks = (c) => Math.round(c.duration * 120);

  test('RUN_TURN on either lead boot: boots on the floor every tick, lean back on a dug-in heel, hips whip to −π via −Y', () => {
    for (const [v, c] of variantsOf('RUN_TURN').entries()) {
      const lead = v === 0 ? 'l' : 'r', g = newGraph({ clips: { ...clips, RUN_TURN: [c] } });
      for (let k = 0; k <= ticks(c); k++) {
        const t = k / 120, m = g.evaluate(pose('RUN_TURN', t)), at = `RUN_TURN#${v}@${t.toFixed(3)}`;
        assert.ok(soleClearance(m) > -0.005, `${at} boot ${soleClearance(m)} m below the floor`);
        assert.ok(axisOf(m, 'hips')[1] < 0.02, `${at} hips turn through −Y, toward the camera`);
        if (t > 0.05) continue;
        assert.ok(jointOf(g, 'neck')[0] < jointOf(g, 'hips')[0] - 0.08, `${at} torso leans back`);
        assert.ok(solePoint(m, lead, TOE)[2] > solePoint(m, lead, HEEL)[2] + 0.04, `${at} lead toe cocked over the heel`);
      }
      const end = snapshot(g, pose('RUN_TURN', c.duration, { x: 4 }));
      assert.ok(axisOf(end.m, 'hips')[0] < -0.95, `RUN_TURN#${v} hips end turned back (−π)`);
      const after = snapshot(g, pose('RUN_START', 0, { x: 4, facing: -1, prevState: 'RUN_TURN', blendAlpha: 0 }));
      closeArr(after.pos, end.pos, 1e-5);
      closeArr(after.m, end.m, 1e-5);
    }
  });

  test('RUN_STOP on either lead boot brakes onto the planted heel with the boots on the floor every tick', () => {
    for (const [v, c] of variantsOf('RUN_STOP').entries()) {
      const lead = v === 0 ? 'l' : 'r', g = newGraph({ clips: { ...clips, RUN_STOP: [c] } });
      let m;
      for (let k = 0; k <= 4 * ticks(c); k++) {      // 480 Hz
        m = g.evaluate(pose('RUN_STOP', k / 480));
        assert.ok(soleClearance(m) > -0.005, `RUN_STOP#${v}@${k / 480} boot ${soleClearance(m)} m below the floor`);
      }
      close(solePoint(m, lead, HEEL)[2], 0.005, 0.01, `RUN_STOP#${v} lead heel dug in`);
      assert.ok(solePoint(m, lead, TOE)[2] > solePoint(m, lead, HEEL)[2] + 0.04, `RUN_STOP#${v} lead toe cocked`);
    }
  });

  // Regression (P3_3): the skid cross-fade slerped a swinging leg through the floor (−12 cm on a back-kick
  // stride). The skid now leads with the boot nearest its first key; cut a run on every tick of a stride
  // cycle and follow the skid out (reverse sprint, or a stop to IDLE with the pins easing in).
  // Regression (P3_3R·a1): cross-fades between running and braking poses slerp a leg through the floor
  // (−4.3 cm on the shipped mesh in the RUN_TURN → RUN_START fade, −2.6 cm into IDLE after RUN_STOP), and
  // RUN_LOOP itself grazes it. Cut a run on every tick of a stride cycle and follow the skid out (reverse
  // sprint, or a stop into IDLE with the pins easing in): every grounded tick, run-up and both hand-offs
  // included, keeps the shipped boots above −5 mm.
  test('cutting a run at any stride phase: the skid leads with the forward boot; boots stay above −5 mm through both hand-offs', () => {
    const cycle = Math.round(clips.RUN_LOOP.duration * 120);
    const cases = [['RUN_TURN', 'RUN_START', -1], ['RUN_TURN', 'IDLE', -1], ['RUN_STOP', 'IDLE', 1]];
    for (const [into, exit, facing] of cases) {
      const shown = into === 'RUN_TURN' ? ticks(clips.RUN_TURN) - 1 : ticks(clips.RUN_STOP);   // the sim flips on the last tick
      for (let cut = cycle; cut < 2 * cycle; cut++) {
        const g = newGraph(), at = (k) => `${into} → ${exit} cut @${cut} ${k}`;
        let prev = null;
        const check = (m, k) => {
          const p = g.getWorldBonePositions();
          assert.ok(allFinite(p), `${at(k)} NaN`);
          assert.ok(bootClearance(m) > -0.005, `${at(k)}: boot ${(bootClearance(m) * 100).toFixed(2)} cm below the floor`);
          if (prev) assert.ok(maxJointDelta(p, prev) < 0.3, `${at(k)} joint jumped ${maxJointDelta(p, prev)} m`);
          prev = Float32Array.from(p);
        };
        for (let k = 0; k <= cut; k++) check(g.evaluate(pose('RUN_LOOP', k / 120, { grounded: true })), `RUN_LOOP ${k}`);
        const forward = jointOf(g, 'foot_l')[0] - jointOf(g, 'foot_r')[0];
        for (let k = 0; k <= shown; k++) {
          const t = k / 120;
          check(g.evaluate(pose(into, t, { prevState: 'RUN_LOOP', blendAlpha: Math.min(1, t / 0.07), grounded: true })), `${into} ${k}`);
          if (k === 0 && Math.abs(forward) > 0.25) assert.equal(g.getVariantIndex(), forward > 0 ? 0 : 1, `${at(k)} leads with the forward boot`);
        }
        for (let k = 0; k <= 12; k++) {
          const t = k / 120, a = Math.min(1, t / 0.07);
          const ikTargets = exit === 'IDLE' ? pinnedSoles(a * a, facing) : {};
          check(g.evaluate(pose(exit, t, { facing, prevState: into, blendAlpha: a, ikTargets, grounded: true })), `${exit} ${k}`);
        }
      }
    }
  });
});

describe('9. standing turn pivot (IDLE left ↔ right)', () => {
  const T0 = 0.5;
  const idle = (facing, t, extra = {}) => pose('IDLE', t, { facing, ikTargets: pinnedSoles(1, facing), ...extra });
  const yawOf = (m, name) => { const [x, y] = axisOf(m, name); return Math.atan2(y, x); };
  const wrap = (a) => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));

  test('IDLE ↔ IDLE: no snap on the flip tick, chest to the camera mid-turn with head and chest leading, boots planted, canonical after', () => {
    for (const from of [1, -1]) {
      const to = -from, g = newGraph(), before = snapshot(g, idle(from, T0));
      const flip = snapshot(g, idle(to, T0));          // u = 0: the shown pose, not the new marks 25 cm across
      closeArr(flip.pos, before.pos, 1e-5);
      closeArr(flip.m, before.m, 1e-5);
      let prev = flip.pos;
      for (let k = 1; k <= 24; k++) {
        const t = T0 + k / 120, m = g.evaluate(idle(to, t)), p = g.getWorldBonePositions();
        assert.ok(soleClearance(m) > -0.005, `${from}→${to} @${k} boot ${soleClearance(m)} m below the floor`);
        assert.ok(axisOf(m, 'hips')[1] < 0.15, `${from}→${to} @${k} turns through −Y, never its back to the camera`);
        assert.ok(maxJointDelta(p, prev) < 0.25, `${from}→${to} @${k} joint jumped ${maxJointDelta(p, prev)} m`);
        prev = Float32Array.from(p);
        if (k >= 15) closeArr(snapshot(g, idle(to, t)).m, snapshot(newGraph(), idle(to, t)).m, 1e-4);   // pivot over by 0.12 s
      }
      const mid = newGraph();
      mid.evaluate(idle(from, T0));
      mid.evaluate(idle(to, T0));
      const m = mid.evaluate(idle(to, T0 + 0.06));
      assert.ok(axisOf(m, 'hips')[1] < -0.95 && axisOf(m, 'chest')[1] < -0.8, `${from}→${to} faces the −Y camera mid-turn`);
      const ahead = (name) => to * wrap(yawOf(m, name) - yawOf(m, 'hips'));   // toward the new heading
      assert.ok(ahead('chest') > 0.3, `chest leads the hips by ${ahead('chest')}`);
      assert.ok(ahead('head') > ahead('chest') + 0.2, `head leads the chest: ${ahead('head')} vs ${ahead('chest')}`);
    }
  });

  test('IDLE (+1) → RUN_START (−1): continuous on tick 1, the canonical RUN_START (−1) once pivot and fade end', () => {
    const g = newGraph(), before = snapshot(g, idle(1, T0));
    const start = (t, a) => pose('RUN_START', t, { facing: -1, prevState: 'IDLE', blendAlpha: a, ikTargets: pinnedSoles((1 - a) ** 3, -1) });
    closeArr(snapshot(g, start(0, 0)).pos, before.pos, 1e-5);
    let prev = before.pos;
    for (let k = 1; k <= 24; k++) {
      const t = k / 120, s = snapshot(g, start(t, Math.min(1, t / 0.07)));
      assert.ok(allFinite(s.m) && maxJointDelta(s.pos, prev) < 0.25, `tick ${k} joint jumped ${maxJointDelta(s.pos, prev)} m`);
      prev = s.pos;
    }
    closeArr(snapshot(g, start(0.2, 1)).m, snapshot(newGraph(), start(0.2, 1)).m, 1e-4);
  });

  test('reversing mid-pivot turns back from the shown heading along the short arc with no jump', () => {
    for (const turned of [2, 4, 8, 12]) {
      const g = newGraph();
      g.evaluate(idle(1, T0));
      for (let k = 1; k <= turned; k++) g.evaluate(idle(-1, T0 + k / 120));
      let prev = Float32Array.from(g.getWorldBonePositions()), reached = Math.abs(yawOf(g.evaluate(idle(-1, T0 + turned / 120)), 'hips'));
      for (let k = turned + 1; k <= turned + 24; k++) {
        const t = T0 + k / 120, m = g.evaluate(idle(1, t)), p = g.getWorldBonePositions();
        const jump = maxJointDelta(p, prev);
        if (k === turned + 1) assert.ok(jump < 0.02, `reversal after ${turned} ticks jumped ${jump} m`);
        const yaw = Math.abs(yawOf(m, 'hips'));
        assert.ok(axisOf(m, 'hips')[1] < 0.15 && yaw <= reached + 1e-6, `after ${turned}: short arc back (yaw ${yaw} vs ${reached})`);
        reached = yaw;
        prev = Float32Array.from(p);
      }
      closeArr(snapshot(g, idle(1, T0 + (turned + 24) / 120)).m, snapshot(newGraph(), idle(1, T0 + (turned + 24) / 120)).m, 1e-4);
    }
  });

  // Regression (P3_3R·a1): turning toward a ledge kept the pivot through LEDGE_GRAB, turning the world-space
  // hand targets about the Prince (59 cm off the lip on the first grab tick).
  test('a ledge move or DEAD ends a pivot on its first call: ledge hands land exactly on their world targets', () => {
    for (const airborne of [1, 4, 8]) {
      const run = (g, from, ikTargets = {}) => {
        g.evaluate(idle(from, T0));
        for (let k = 0; k < airborne; k++) {
          g.evaluate(pose('JUMP_STANDING', k / 120, { prevState: 'IDLE', blendAlpha: Math.min(1, k / 120 / 0.07), z: 0.02 * k }));
        }
        return snapshot(g, pose('LEDGE_GRAB', 0, { prevState: 'JUMP_STANDING', blendAlpha: 0, z: 0.2, ikTargets }));
      };
      const probe = newGraph();
      run(probe, 1);
      const reach = (hand, arm) => {                        // a lip 10 % of the way in toward the shoulder
        const [x, y, z] = jointOf(probe, hand), u = jointOf(probe, arm);
        return { x: x + 0.1 * (u[0] - x), y: y + 0.1 * (u[1] - y), z: z + 0.1 * (u[2] - z), weight: 1 };
      };
      const hands = { lHand: reach('hand_l', 'upperarm_l'), rHand: reach('hand_r', 'upperarm_r') };
      const turned = newGraph(), straight = newGraph();
      const a = run(turned, -1, hands), b = run(straight, 1, hands);     // flip absorbed by a pivot vs. no flip
      for (const [key, bone] of [['lHand', 'hand_l'], ['rHand', 'hand_r']]) {
        const { x, y, z } = hands[key];
        assert.ok(dist(jointOf(turned, bone), [x, y, z]) < 1e-6, `${airborne} ticks: ${key} ${dist(jointOf(turned, bone), [x, y, z])} m off its target`);
      }
      closeArr(a.m, b.m, 1e-6);
    }
    const g = newGraph();
    g.evaluate(idle(-1, T0));
    g.evaluate(pose('JUMP_STANDING', 0, { prevState: 'IDLE', blendAlpha: 0 }));
    closeArr(snapshot(g, pose('DEAD', 0.2)).m, snapshot(newGraph(), pose('DEAD', 0.2)).m, 1e-6);
  });

  test('a skeleton without spine / chest / head pivots too; non-IDLE flips stay a cut', () => {
    const bone = (name, parent, restPos) => ({ name, parent, restPos, restQuat: [0, 0, 0, 1] });
    const sk = { bones: [bone('root', -1, [0, 0, 1]), bone('tip', 0, [1, 0, 0])] };
    const still = (name) => ({ name, duration: 1, loop: true, tracks: { tip: { times: [0, 1], quat: [[0, 0, 0, 1], [0, 0, 0, 1]] } } });
    const g = createAnimGraph({ skeleton: sk, clips: { IDLE: still('IDLE'), RUN: still('RUN') } });
    const tipAt = (facing, t, state = 'IDLE') => { g.evaluate(pose(state, t, { facing })); return Array.from(g.getWorldBonePositions().subarray(3, 6)); };
    closeArr(tipAt(1, 0), [1, 0, 1], 1e-6);
    closeArr(tipAt(-1, 0), [1, 0, 1], 1e-6);
    closeArr(tipAt(-1, 0.06), [0, -1, 1], 1e-6);       // mid-turn: facing the −Y camera
    closeArr(tipAt(-1, 0.2), [-1, 0, 1], 1e-6);
    closeArr(tipAt(-1, 0, 'RUN'), [-1, 0, 1], 1e-6);
    closeArr(tipAt(1, 0.1, 'RUN'), [1, 0, 1], 1e-6);   // a flip out of any other state cuts at once
  });
});

describe('10. deterministic clip variants and reset()', () => {
  const COUNTS = { IDLE: 3, JUMP_STANDING: 3, JUMP_RUNNING: 3, LAND_SOFT: 2, LAND_HARD: 2, RUN_TURN: 2, RUN_STOP: 2 };
  const solo = (state, c) => newGraph({ clips: { [state]: [c] } });

  test('variant counts: IDLE / JUMP_STANDING / JUMP_RUNNING 3, LAND_SOFT / LAND_HARD 2; the skids pick their lead boot', () => {
    for (const s of Object.keys(clips)) assert.equal(variantsOf(s).length, COUNTS[s] ?? 1, s);
    for (const s of ['RUN_TURN', 'RUN_STOP']) assert.equal(clips[s].variantPick, 'closest', s);
    for (const s of Object.keys(COUNTS)) {
      for (const c of variantsOf(s)) assert.equal(c.loop, clips[s].loop, `${c.name} loops like ${s}`);
    }
  });

  test('every variant evaluates finite; IDLE variants loop seamlessly and chain across 2.4 / 4.8 / 7.2 s', () => {
    for (const s of Object.keys(COUNTS)) {
      for (const c of variantsOf(s)) {
        const g = solo(s, c);
        for (let i = 0; i <= 20; i++) assert.ok(allFinite(g.evaluate(pose(s, (i / 20) * c.duration))), `${c.name} @${i / 20}`);
        if (c.loop) assert.ok(maxJointDelta(snapshot(solo(s, c), pose(s, 0)).pos, snapshot(solo(s, c), pose(s, c.duration - 1e-4)).pos) < 2e-3, `${c.name} seam`);
      }
    }
    const g = newGraph();
    for (const [T, v] of [[2.4, 1], [4.8, 2], [7.2, 0]]) {
      const a = snapshot(g, pose('IDLE', T - 1e-4)).pos;
      const b = snapshot(g, pose('IDLE', T)).pos;
      assert.equal(g.getVariantIndex(), v, `IDLE @${T}`);
      assert.ok(maxJointDelta(a, b) < 2e-3, `IDLE chains at ${T} s: ${maxJointDelta(a, b)} m`);
    }
  });

  test('variants of a state are visibly different: every pair > 5 cm apart mid-clip', () => {
    for (const s of Object.keys(COUNTS)) {
      const poses = variantsOf(s).map((c) => snapshot(solo(s, c), pose(s, 0.5 * c.duration)).pos);
      for (let i = 0; i < poses.length; i++) {
        for (let j = i + 1; j < poses.length; j++) assert.ok(maxJointDelta(poses[i], poses[j]) > 0.05, `${s} #${i} vs #${j}: ${maxJointDelta(poses[i], poses[j])}`);
      }
    }
  });

  test('grounded variants keep the boots on the floor in FK and with the soles pinned (IDLE, LAND_SOFT, LAND_HARD)', () => {
    for (const s of ['IDLE', 'LAND_SOFT', 'LAND_HARD']) {
      for (const c of variantsOf(s)) {
        const fk = solo(s, c), ik = solo(s, c);
        for (let k = 0; k <= Math.ceil(c.duration * 240); k++) {
          const t = Math.min(c.duration, k / 240);
          const a = soleClearance(fk.evaluate(pose(s, t))), b = soleClearance(ik.evaluate(pose(s, t, { ikTargets: pinnedSoles() })));
          assert.ok(a > -0.005 && b > -0.005, `${c.name}@${t.toFixed(3)} boot FK ${a} / pinned ${b} m below the floor`);
        }
      }
    }
  });

  test('variants cycle per entry, 0 first; reset() replays bit-for-bit like a fresh graph', () => {
    function play(g) {
      const frames = [], picks = {};
      let prev = 'IDLE';
      const run = (state, n, ikTargets = {}) => {
        for (let k = 0; k <= n; k++) {
          const t = k / 120;
          frames.push(Float32Array.from(g.evaluate(pose(state, t, { prevState: prev, blendAlpha: Math.min(1, t / 0.07), ikTargets }))));
          if (k === 0) (picks[state] ??= []).push(g.getVariantIndex());
        }
        prev = state;
      };
      for (let i = 0; i < 4; i++) { run('IDLE', 30, pinnedSoles()); run('JUMP_STANDING', 40); run('LAND_SOFT', 10, pinnedSoles()); }
      for (let i = 0; i < 4; i++) { run('JUMP_RUNNING', 40); run('LAND_HARD', 27, pinnedSoles()); }
      return { frames, picks };
    }
    const g = newGraph(), first = play(g);
    assert.deepEqual(first.picks, {
      IDLE: [0, 1, 2, 0], JUMP_STANDING: [0, 1, 2, 0], LAND_SOFT: [0, 1, 0, 1], JUMP_RUNNING: [0, 1, 2, 0], LAND_HARD: [0, 1, 0, 1],
    });
    g.reset();
    const replay = play(g);
    assert.deepEqual(replay.picks, first.picks);
    assert.deepEqual(replay.frames, first.frames);
    assert.deepEqual(play(newGraph()).frames, first.frames);
  });
});

describe('11. grounded floor (HUMANOID_SOLES)', () => {
  const free = (opts = {}) => newGraph({ soles: {}, ...opts });

  test('a grounded pose sinking a boot is lifted rigidly by exactly the deficit; clear, airborne and sole-less poses are untouched', () => {
    const g = free();
    let worst = { c: Infinity, t: 0 };
    for (let k = 0; k < 120; k++) {
      const t = (k / 120) * clips.RUN_LOOP.duration, c = bootClearance(g.evaluate(pose('RUN_LOOP', t)));
      if (c < worst.c) worst = { c, t };
    }
    assert.ok(worst.c < -0.01, `RUN_LOOP grazes the floor without the rule (${worst.c} m)`);
    for (const z of [0, 2]) {
      const at = pose('RUN_LOOP', worst.t, { z, grounded: true });
      const raw = snapshot(free(), at), lifted = snapshot(newGraph(), at);
      close(bootClearance(lifted.m, z), -0.001, 1e-6, `floor ${z}: lowest sole at the 1 mm slack`);
      const lift = -0.001 - bootClearance(raw.m, z);
      for (let i = 0; i < raw.pos.length; i += 3) {
        close(lifted.pos[i], raw.pos[i], 1e-9); close(lifted.pos[i + 1], raw.pos[i + 1], 1e-9);
        close(lifted.pos[i + 2] - raw.pos[i + 2], lift, 1e-6, 'rigid lift');
      }
    }
    for (const extra of [{}, { grounded: false }, { grounded: true, state: 'IDLE', ikTargets: pinnedSoles() }]) {
      const at = pose('RUN_LOOP', worst.t, extra);
      assert.deepEqual(snapshot(newGraph(), at).m, snapshot(free(), at).m, JSON.stringify(extra));
    }
  });

  test('soles must be point lists; sole bones the skeleton lacks are skipped', () => {
    assert.throws(() => newGraph({ soles: { foot_l: [] } }), /sole "foot_l"/);
    assert.throws(() => newGraph({ soles: { foot_l: [[0, 0]] } }), /sole "foot_l" point 0/);
    const g = newGraph({ soles: { toe_l: [[0, 0, -1]] } });
    const at = pose('RUN_LOOP', 0.2, { grounded: true });
    assert.deepEqual(snapshot(g, at).m, snapshot(free(), at).m);
  });
});

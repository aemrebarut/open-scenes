// tests/engine/camera_rig.test.mjs — node --test tests/engine/camera_rig.test.mjs
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createWorldPriors } from '../../web/engine/priors.js';
import {
  ORBIT_LIMITS, TILT_LIMITS, createCameraRig, mat4LookAt, mat4Mul, mat4OrthoZO, mat4PerspectiveZO,
} from '../../web/engine/camera_rig.js';

const PRIORS_PATH = fileURLToPath(new URL('../../scenes/04-pop-dungeon/scene_priors.json', import.meta.url));
const world = createWorldPriors(JSON.parse(readFileSync(PRIORS_PATH, 'utf8')));

const close = (a, b, eps = 1e-4) => assert.ok(Math.abs(a - b) <= eps, `expected ${a} ≈ ${b}`);
const closeVec = (a, b, eps = 1e-4) => { for (let i = 0; i < b.length; i++) close(a[i], b[i], eps); };
const pose = (x, z = 0) => ({ x, y: 0, z });
const cam = (id) => world.getRoomById(id).camera2d;
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const pitchOf = ({ eye, target }) => Math.asin((eye[2] - target[2]) / dist(eye, target));

// Column-major M * [x, y, z, 1] → [x, y, z, w].
function xform(m, [x, y, z]) {
  return [0, 1, 2, 3].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]);
}
function toNdc(m, p) {
  const [x, y, z, w] = xform(m, p);
  return [x / w, y / w, z / w];
}

describe('1. matrix math (column-major, WebGPU z ∈ [0, 1])', () => {
  test('mat4LookAt maps target to (0, 0, -dist), eye to origin, +X to camera right', () => {
    const v = mat4LookAt([0, -10, 2], [0, 0, 2]);
    assert.ok(v instanceof Float32Array && v.length === 16);
    closeVec(xform(v, [0, 0, 2]), [0, 0, -10, 1]);
    closeVec(xform(v, [0, -10, 2]), [0, 0, 0, 1]);
    closeVec(xform(v, [1, -10, 3]), [1, 1, 0, 1]);   // +X right, +Z up
  });

  test('mat4PerspectiveZO maps -near → 0 and -far → 1', () => {
    const p = mat4PerspectiveZO(Math.PI / 3, 16 / 9, 0.1, 120);
    close(toNdc(p, [0, 0, -0.1])[2], 0, 1e-6);
    close(toNdc(p, [0, 0, -120])[2], 1, 1e-6);
    const halfH = Math.tan(Math.PI / 6) * 5;                 // top edge of frustum at depth 5
    close(toNdc(p, [0, halfH, -5])[1], 1, 1e-5);
    close(toNdc(p, [halfH * 16 / 9, 0, -5])[0], 1, 1e-5);
  });

  test('mat4OrthoZO maps -near → 0, -far → 1, and box edges → ±1', () => {
    const o = mat4OrthoZO(-4, 6, -1, 3, 0.1, 120);
    close(toNdc(o, [0, 0, -0.1])[2], 0, 1e-6);
    close(toNdc(o, [0, 0, -120])[2], 1, 1e-6);
    closeVec(toNdc(o, [-4, -1, -1]).slice(0, 2), [-1, -1], 1e-6);
    closeVec(toNdc(o, [6, 3, -1]).slice(0, 2), [1, 1], 1e-6);
  });

  test('mat4Mul composes as a·b and is safe when out aliases an input', () => {
    const a = mat4PerspectiveZO(0.8, 1.5, 0.1, 50);
    const b = mat4LookAt([3, -7, 2], [1, 0, 1]);
    const ab = mat4Mul(a, b);
    const p = [0.5, 1.5, 0.7];
    closeVec(xform(ab, p), xform(a, xform(b, p).slice(0, 3)), 1e-4);  // b is affine (w = 1)
    const aliased = Float32Array.from(a);
    mat4Mul(aliased, b, aliased);
    closeVec(aliased, ab, 1e-6);
    const b2 = Float32Array.from(b);
    mat4Mul(a, b2, b2);
    closeVec(b2, ab, 1e-6);
  });
});

describe('2. room_2d framing & instant room cuts', () => {
  test('starts in room_2d at the spawn room anchor', () => {
    const s = createCameraRig({ priors: world }).getState();
    assert.equal(s.mode, 'room_2d');
    assert.equal(s.roomId, world.spawn.roomId);
    assert.equal(s.projection2d, 'perspective');
    assert.deepEqual(s.eye, cam(world.spawn.roomId).pos);
    assert.deepEqual(s.target, cam(world.spawn.roomId).target);
  });

  test('player x 2 → 14 → 28 cuts to room 0 → 1 → 2 anchors in a single update each', () => {
    const rig = createCameraRig({ priors: world });
    for (const [x, id] of [[2, 'room_01_entry'], [14, 'room_02_gate'], [28, 'room_03_chasm'], [2, 'room_01_entry']]) {
      const s = rig.update(1 / 60, pose(x));
      assert.equal(s.roomId, id);
      assert.deepEqual(s.eye, cam(id).pos);
      assert.deepEqual(s.target, cam(id).target);
      closeVec(toNdc(s.viewProj, cam(id).target).slice(0, 2), [0, 0], 1e-5);  // anchor target is screen center
    }
  });

  test('perspective 2D uses room fovDeg; ortho 2D frames exactly orthoHeight', () => {
    const rig = createCameraRig({ priors: world, aspect: 2 });
    const c = cam('room_01_entry');
    let s = rig.getState();
    close(s.proj[5], 1 / Math.tan((c.fovDeg * Math.PI / 180) / 2), 1e-5);
    close(s.proj[0], s.proj[5] / 2, 1e-5);

    s = rig.setProjection2D('ortho');
    assert.equal(s.projection2d, 'ortho');
    const top = [c.target[0], c.target[1], c.target[2] + c.orthoHeight / 2];
    const right = [c.target[0] + c.orthoHeight, c.target[1], c.target[2]];  // halfW = halfH * aspect(2)
    close(toNdc(s.viewProj, top)[1], 1, 1e-5);
    close(toNdc(s.viewProj, right)[0], 1, 1e-5);
    const ndcZ = toNdc(s.viewProj, c.target)[2];
    assert.ok(ndcZ > 0 && ndcZ < 1);
  });

  test('setAspect updates the projection', () => {
    const rig = createCameraRig({ priors: world });
    const p5 = rig.getState().proj[5];
    close(rig.setAspect(1).proj[0], p5, 1e-6);
  });

  test('invalid mode / projection / room throw', () => {
    assert.throws(() => createCameraRig({ priors: world, projection2d: 'iso' }), /projection2d/);
    const rig = createCameraRig({ priors: world });
    assert.throws(() => rig.setMode('bogus'), /mode/);
    assert.throws(() => rig.setProjection2D('iso'), /projection2d/);
    assert.throws(() => rig.resetToRoom('nope'), /room/);
  });
});

describe('3. seamless room_2d ↔ free_orbit toggle', () => {
  for (const x of [2, 14, 28]) {
    test(`toggle preserves eye/target within 1e-3 m (player x = ${x})`, () => {
      const rig = createCameraRig({ priors: world });
      const before = rig.update(1 / 60, pose(x));
      const eye = [...before.eye], target = [...before.target], view = Float32Array.from(before.view);
      const s = rig.toggleFreeOrbit();
      assert.equal(s.mode, 'free_orbit');
      assert.equal(rig.getMode(), 'free_orbit');
      assert.ok(dist(s.eye, eye) < 1e-3);
      assert.ok(dist(s.target, target) < 1e-3);
      closeVec(s.view, view, 1e-4);
      assert.equal(rig.toggleFreeOrbit().mode, 'room_2d');
      assert.deepEqual(rig.getState().eye, eye);
    });
  }

  test('setMode to the current mode is a no-op', () => {
    const rig = createCameraRig({ priors: world });
    rig.setMode('free_orbit');
    rig.orbitBy(0.4, 0.2);
    const eye = [...rig.getState().eye];
    rig.setMode('free_orbit');
    closeVec(rig.getState().eye, eye, 1e-9);
  });
});

describe('4. orbit, zoom, pan, clamps & reset', () => {
  test('orbitBy / zoomBy / panBy are no-ops in room_2d', () => {
    const rig = createCameraRig({ priors: world });
    const eye = [...rig.getState().eye];
    rig.orbitBy(1, 1); rig.zoomBy(3); rig.panBy(1, 1);
    assert.equal(rig.getMode(), 'room_2d');
    assert.deepEqual(rig.getState().eye, eye);
  });

  test('pitch clamps away from the poles; orbit keeps distance', () => {
    const rig = createCameraRig({ priors: world });
    rig.setMode('free_orbit');
    const d0 = dist(rig.getState().eye, rig.getState().target);
    close(pitchOf(rig.orbitBy(0, 10)), ORBIT_LIMITS.maxPitch, 1e-5);
    close(pitchOf(rig.orbitBy(0.7, -20)), ORBIT_LIMITS.minPitch, 1e-5);
    close(dist(rig.getState().eye, rig.getState().target), d0, 1e-5);
    for (const v of rig.getState().view) assert.ok(Number.isFinite(v));
  });

  test('zoomBy is multiplicative and clamped to [minDistance, maxDistance]', () => {
    const rig = createCameraRig({ priors: world });
    rig.setMode('free_orbit');
    const d0 = dist(rig.getState().eye, rig.getState().target);
    let s = rig.zoomBy(0.5);
    close(dist(s.eye, s.target), d0 * 0.5, 1e-5);
    s = rig.zoomBy(1000);
    close(dist(s.eye, s.target), ORBIT_LIMITS.maxDistance, 1e-5);
    s = rig.zoomBy(1e-6);
    close(dist(s.eye, s.target), ORBIT_LIMITS.minDistance, 1e-5);
  });

  test('panBy moves target and eye together along camera right/up', () => {
    const rig = createCameraRig({ priors: world });
    rig.setMode('free_orbit');
    const c = cam('room_01_entry');
    const d = dist(c.pos, c.target);
    const unit = 2 * d * Math.tan((c.fovDeg * Math.PI / 180) / 2);   // one viewport height
    let s = rig.panBy(1, 0);                                           // camera right = +X at yaw 0
    closeVec(s.target, [c.target[0] + unit, c.target[1], c.target[2]], 1e-4);
    closeVec(s.eye, [c.pos[0] + unit, c.pos[1], c.pos[2]], 1e-4);
    s = rig.panBy(0, 0.5);                                             // camera up = +Z at pitch 0
    closeVec(s.target, [c.target[0] + unit, c.target[1], c.target[2] + unit / 2], 1e-4);
  });

  test('resetToRoom() returns to room_2d at the current room; resetToRoom(id) jumps to that room', () => {
    const rig = createCameraRig({ priors: world });
    rig.update(1 / 60, pose(14));
    rig.setMode('free_orbit');
    rig.orbitBy(1.2, 0.5); rig.zoomBy(2); rig.panBy(0.3, 0.1);
    let s = rig.resetToRoom();
    assert.equal(s.mode, 'room_2d');
    assert.equal(s.roomId, 'room_02_gate');
    assert.deepEqual(s.eye, cam('room_02_gate').pos);

    s = rig.resetToRoom('room_03_chasm');
    assert.equal(s.roomId, 'room_03_chasm');
    assert.deepEqual(s.target, cam('room_03_chasm').target);
    assert.equal(rig.update(1 / 60, pose(15)).roomId, 'room_03_chasm');   // sticks until the player crosses
    assert.equal(rig.update(1 / 60, pose(4)).roomId, 'room_01_entry');
  });

  test('free_orbit tracks the player room without moving the orbit camera', () => {
    const rig = createCameraRig({ priors: world });
    rig.setMode('free_orbit');
    rig.orbitBy(0.5, 0.3);
    const eye = [...rig.getState().eye];
    const s = rig.update(1 / 60, pose(28));
    assert.equal(s.mode, 'free_orbit');
    assert.equal(s.roomId, 'room_03_chasm');
    closeVec(s.eye, eye, 1e-9);
    assert.deepEqual(rig.resetToRoom().eye, cam('room_03_chasm').pos);
  });
});

describe('5. cutawayFrontWall', () => {
  test('true in room_2d (camera on -Y) for every room and projection', () => {
    const rig = createCameraRig({ priors: world });
    for (const x of [2, 14, 28]) {
      assert.equal(rig.update(1 / 60, pose(x)).cutawayFrontWall, true);
      assert.equal(rig.setProjection2D('ortho').cutawayFrontWall, true);
      rig.setProjection2D('perspective');
    }
  });

  test('stays true while orbiting on the front side, false once behind the back wall', () => {
    const rig = createCameraRig({ priors: world });
    rig.setMode('free_orbit');
    assert.equal(rig.orbitBy(0.8, 0.6).cutawayFrontWall, true);
    const s = rig.orbitBy(Math.PI - 0.8, 0);       // yaw = π: eye at +Y looking toward -Y
    assert.ok(s.eye[1] > 2.9, `eye.y ${s.eye[1]} should be behind the back wall`);
    assert.equal(s.cutawayFrontWall, false);
    assert.equal(rig.resetToRoom().cutawayFrontWall, true);
  });
});

describe('6. tilt_3d parallax mode (V2 default interactive camera)', () => {
  const ROOMS = [['room_01_entry', 2], ['room_02_gate', 14], ['room_03_chasm', 28]];
  const yawOf = ({ eye, target }) => Math.atan2(eye[0] - target[0], target[1] - eye[1]);
  const settle = (rig, x, seconds = 1, dt = 1 / 60) => { for (let i = 0; i < Math.round(seconds / dt); i++) rig.update(dt, pose(x)); return rig.getState(); };
  const tiltRig = () => createCameraRig({ priors: world, initialMode: 'tilt_3d' });

  test('limits are ±25° yaw / ±15° pitch', () => {
    close(TILT_LIMITS.maxYaw, 25 * Math.PI / 180, 1e-12);
    close(TILT_LIMITS.maxPitch, 15 * Math.PI / 180, 1e-12);
    assert.ok(TILT_LIMITS.parallaxYaw < TILT_LIMITS.maxYaw && TILT_LIMITS.parallaxPitch < TILT_LIMITS.maxPitch);
  });

  test('untilted tilt_3d reproduces each room\'s camera2d perspective exactly', () => {
    const rig = tiltRig(), ref = createCameraRig({ priors: world });
    assert.equal(rig.getMode(), 'tilt_3d');
    for (const [id, x] of ROOMS) {
      const s = rig.update(1 / 60, pose(x)), r = ref.update(1 / 60, pose(x));
      assert.equal(s.roomId, id);
      closeVec(s.eye, cam(id).pos, 1e-9);
      closeVec(s.target, cam(id).target, 1e-9);
      closeVec(s.viewProj, r.viewProj, 1e-6);
      assert.equal(s.tiltYaw, 0);
      assert.equal(s.cutawayFrontWall, true);
    }
  });

  test('setTilt clamps to the limits, keeps the camera2d distance and target, and tilts the right way', () => {
    const rig = tiltRig();
    const d0 = dist(cam('room_01_entry').pos, cam('room_01_entry').target);
    let s = rig.setTilt(1, 1);
    close(s.tiltYaw, TILT_LIMITS.maxYaw, 1e-12);
    close(s.tiltPitch, TILT_LIMITS.maxPitch, 1e-12);
    close(dist(s.eye, s.target), d0, 1e-9);
    closeVec(s.target, cam('room_01_entry').target, 1e-12);
    close(yawOf(s), TILT_LIMITS.maxYaw, 1e-9);
    close(pitchOf(s), TILT_LIMITS.maxPitch, 1e-9);
    assert.ok(s.eye[0] > s.target[0] && s.eye[2] > s.target[2], 'positive yaw swings right, positive pitch rises');
    s = rig.setTilt(-1, -1);
    close(yawOf(s), -TILT_LIMITS.maxYaw, 1e-9);
    close(pitchOf(s), -TILT_LIMITS.maxPitch, 1e-9);
    assert.equal(s.cutawayFrontWall, true, 'tilted views still look toward +Y');
  });

  test('tiltBy accumulates and clamps; the projection stays perspective even with projection2d = ortho', () => {
    const rig = tiltRig();
    rig.setProjection2D('ortho');
    for (let i = 0; i < 20; i++) rig.tiltBy(0.05, -0.05);
    const s = rig.getState();
    close(s.tiltYaw, TILT_LIMITS.maxYaw, 1e-12);
    close(s.tiltPitch, -TILT_LIMITS.maxPitch, 1e-12);
    assert.equal(s.proj[15], 0, 'perspective (w = -z)');
    assert.equal(s.proj[11], -1);
  });

  test('resetTilt springs monotonically back to the exact camera2d pose within ~1 s', () => {
    const rig = tiltRig();
    rig.setTilt(0.4, 0.2);
    rig.resetTilt();
    let prev = rig.getState().tiltYaw;
    for (let i = 0; i < 60; i++) {
      const y = rig.update(1 / 60, pose(2)).tiltYaw;
      assert.ok(y <= prev && y >= 0, `tilt ${y} after ${prev}`);
      prev = y;
    }
    const s = rig.getState();
    assert.equal(s.tiltYaw, 0);
    assert.equal(s.tiltPitch, 0);
    closeVec(s.eye, cam('room_01_entry').pos, 1e-9);
    assert.equal(s.mode, 'tilt_3d');
  });

  test('a drag during resetTilt continues from the displayed angle and cancels the spring (no jump)', () => {
    const rig = tiltRig();
    rig.setTilt(TILT_LIMITS.maxYaw, 0);
    rig.resetTilt();
    const shown = rig.update(1 / 120, pose(2)).tiltYaw;           // one 120 Hz tick into the reset
    close(shown, TILT_LIMITS.maxYaw * Math.exp(-TILT_LIMITS.springRate / 120), 1e-12);
    close(shown * 180 / Math.PI, 23.0, 0.01);
    const px = TILT_LIMITS.dragRadPerPx;
    let s = rig.tiltBy(-px, 0);                                      // a one-pixel drag
    close(s.tiltYaw, shown - px, 1e-12);
    close(yawOf(s), shown - px, 1e-9);
    s = settle(rig, 2, 0.5, 1 / 120);
    close(s.tiltYaw, shown - px, 1e-12);                             // the spring target was synchronised
  });

  test('pointer takeover freezes the on-screen angle (spring + parallax) and drags relative to it', () => {
    const rig = tiltRig();
    const handlers = {};
    const el = {
      clientHeight: 100,
      addEventListener: (type, fn) => { handlers[type] = fn; },
      removeEventListener: (type) => { delete handlers[type]; },
      setPointerCapture() {},
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
    };
    const detach = rig.attachPointerControls(el);
    handlers.pointermove({ pointerId: 1, clientX: 100, clientY: 50 });   // hover at the right edge
    rig.setTilt(0.3, 0.1);
    rig.resetTilt();
    settle(rig, 2, 0.1, 1 / 120);                                      // mid-reset, parallax easing in
    const live = rig.getState();                                       // live object: snapshot it
    const before = { tiltYaw: live.tiltYaw, tiltPitch: live.tiltPitch, eye: [...live.eye] };
    assert.ok(before.tiltYaw > 0.05 && before.tiltYaw < 0.3, `mid-reset yaw ${before.tiltYaw}`);
    handlers.pointerdown({ pointerId: 1, clientX: 100, clientY: 50, button: 0 });
    let s = rig.getState();
    close(s.tiltYaw, before.tiltYaw, 1e-12);
    close(s.tiltPitch, before.tiltPitch, 1e-12);
    closeVec(s.eye, before.eye, 1e-9);
    s = settle(rig, 2, 0.5, 1 / 120);
    close(s.tiltYaw, before.tiltYaw, 1e-12);                          // holding still keeps the camera still
    handlers.pointermove({ pointerId: 1, clientX: 101, clientY: 51 });  // one pixel right and down
    s = rig.getState();
    close(s.tiltYaw, before.tiltYaw - TILT_LIMITS.dragRadPerPx, 1e-12);
    close(s.tiltPitch, before.tiltPitch + TILT_LIMITS.dragRadPerPx, 1e-12);
    handlers.pointerup({ pointerId: 1 });
    detach();
    assert.deepEqual(Object.keys(handlers), []);
  });

  test('pointer parallax eases in, stays bounded, combines with drag tilt under the clamp, and recentres', () => {
    const rig = tiltRig();
    rig.setPointerParallax(5, -5);                 // out of range → clamped to [-1, 1]
    assert.equal(rig.getState().tiltYaw, 0, 'parallax is eased by update(), never a jump');
    let s = settle(rig, 2);
    close(s.tiltYaw, TILT_LIMITS.parallaxYaw, 1e-6);
    close(s.tiltPitch, TILT_LIMITS.parallaxPitch, 1e-6);   // pointer up → camera rises
    s = rig.setTilt(TILT_LIMITS.maxYaw, 0);
    close(s.tiltYaw, TILT_LIMITS.maxYaw, 1e-12);
    rig.setTilt(0, 0);
    rig.setPointerParallax(0, 0);
    s = settle(rig, 2);
    assert.equal(s.tiltYaw, 0);
    assert.equal(s.tiltPitch, 0);
  });

  test('room cuts stay instant in tilt_3d and re-anchor the tilt on the new room\'s camera2d', () => {
    const rig = tiltRig();
    rig.setTilt(0.3, 0.1);
    for (const [id, x] of ROOMS) {
      const s = rig.update(1 / 60, pose(x));
      assert.equal(s.roomId, id);
      closeVec(s.target, cam(id).target, 1e-12);
      close(dist(s.eye, s.target), dist(cam(id).pos, cam(id).target), 1e-9);
      close(s.tiltYaw, 0.3, 1e-12);
    }
  });

  test('toggleTilt3D: room_2d ↔ tilt_3d (entering untilted); free_orbit → tilt_3d', () => {
    const rig = createCameraRig({ priors: world });
    assert.equal(rig.getMode(), 'room_2d');
    assert.equal(rig.toggleTilt3D().mode, 'tilt_3d');
    rig.setTilt(0.2, 0.1);
    assert.equal(rig.toggleTilt3D().mode, 'room_2d');
    const s = rig.toggleTilt3D();
    assert.equal(s.mode, 'tilt_3d');
    assert.equal(s.tiltYaw, 0, 're-entering starts from the camera2d pose');
    rig.toggleFreeOrbit();
    assert.equal(rig.toggleTilt3D().mode, 'tilt_3d');
  });

  test('tilt controls are no-ops outside tilt_3d', () => {
    const rig = createCameraRig({ priors: world });
    const eye = [...rig.getState().eye];
    rig.tiltBy(0.3, 0.1);
    rig.setTilt(0.3, 0.1);
    rig.setPointerParallax(1, 1);
    const s = settle(rig, 2);
    closeVec(s.eye, eye, 1e-12);
    assert.equal(s.tiltYaw, 0);
    assert.equal(rig.toggleTilt3D().tiltYaw, 0, 'parallax requested in room_2d does not leak into tilt_3d');
  });

  test('toggleFreeOrbit and resetToRoom return to the last framed mode', () => {
    const rig = tiltRig();
    rig.setTilt(0.2, 0.05);
    assert.equal(rig.toggleFreeOrbit().mode, 'free_orbit');
    rig.orbitBy(0.4, 0.2);
    assert.equal(rig.toggleFreeOrbit().mode, 'tilt_3d');
    rig.toggleFreeOrbit();
    let s = rig.resetToRoom('room_02_gate');
    assert.equal(s.mode, 'tilt_3d');
    assert.equal(s.tiltYaw, 0);
    closeVec(s.eye, cam('room_02_gate').pos, 1e-9);
    s = rig.resetToRoom('room_02_gate', 'room_2d');
    assert.equal(s.mode, 'room_2d');
    rig.toggleFreeOrbit();
    assert.equal(rig.toggleFreeOrbit().mode, 'room_2d');
    assert.equal(rig.resetToRoom(undefined, 'tilt_3d').mode, 'tilt_3d');
    assert.throws(() => rig.resetToRoom('room_01_entry', 'free_orbit'), /resetToRoom mode must be room_2d or tilt_3d/);
    assert.throws(() => createCameraRig({ priors: world, initialMode: 'tilt' }), /unknown mode 'tilt'/);
  });

  test('initialMode free_orbit starts orbiting from the camera2d pose and falls back to room_2d', () => {
    const rig = createCameraRig({ priors: world, initialMode: 'free_orbit' });
    const s = rig.getState();
    assert.equal(s.mode, 'free_orbit');
    closeVec(s.eye, cam('room_01_entry').pos, 1e-6);
    assert.equal(rig.toggleFreeOrbit().mode, 'room_2d');
  });
});

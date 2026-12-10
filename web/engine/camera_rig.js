// Camera rig: per-room 2D framing (instant PoP-style cuts), a ±25° / ±15° parallax tilt anchored to
// each room's camera2d (tilt_3d), and live free-orbit inspection.
// Right-handed Z-up world, meters. Matrices are column-major Float32Array(16) with
// WebGPU clip space (NDC z ∈ [0, 1]). Pure JS; only attachPointerControls touches the DOM.

export const ORBIT_LIMITS = Object.freeze({ minPitch: -1.35, maxPitch: 1.35, minDistance: 2.5, maxDistance: 42.0 });

// tilt_3d: orbit about the room's camera2d target at the camera2d distance. Drag tilt holds until
// resetTilt(); passive cursor parallax adds a small offset; both are clamped together to max*.
export const TILT_LIMITS = Object.freeze({
  maxYaw: 25 * Math.PI / 180,
  maxPitch: 15 * Math.PI / 180,
  parallaxYaw: 5.5 * Math.PI / 180,
  parallaxPitch: 3.0 * Math.PI / 180,
  springRate: 10.0,          // exponential approach rate (1/s)
  dragRadPerPx: 0.004,
});

const MODES = new Set(['room_2d', 'tilt_3d', 'free_orbit']);
const PROJECTIONS_2D = new Set(['perspective', 'ortho']);
const WORLD_UP = [0, 0, 1];
const DEG = Math.PI / 180;

// ---------------------------------------------------------------- matrix math

export function mat4LookAt(eye, target, up = WORLD_UP, out = new Float32Array(16)) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz);
  fx /= fl; fy /= fl; fz /= fl;
  let sx = fy * up[2] - fz * up[1], sy = fz * up[0] - fx * up[2], sz = fx * up[1] - fy * up[0];
  const sl = Math.hypot(sx, sy, sz);
  sx /= sl; sy /= sl; sz /= sl;
  const ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
  out[0] = sx; out[1] = ux; out[2] = -fx; out[3] = 0;
  out[4] = sy; out[5] = uy; out[6] = -fy; out[7] = 0;
  out[8] = sz; out[9] = uz; out[10] = -fz; out[11] = 0;
  out[12] = -(sx * eye[0] + sy * eye[1] + sz * eye[2]);
  out[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
  out[14] = fx * eye[0] + fy * eye[1] + fz * eye[2];
  out[15] = 1;
  return out;
}

export function mat4PerspectiveZO(fovYRad, aspect, near, far, out = new Float32Array(16)) {
  const f = 1 / Math.tan(fovYRad / 2), nf = 1 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = near * far * nf;
  return out;
}

export function mat4OrthoZO(left, right, bottom, top, near, far, out = new Float32Array(16)) {
  const rl = 1 / (right - left), tb = 1 / (top - bottom), nf = 1 / (near - far);
  out.fill(0);
  out[0] = 2 * rl;
  out[5] = 2 * tb;
  out[10] = nf;
  out[12] = -(right + left) * rl;
  out[13] = -(top + bottom) * tb;
  out[14] = near * nf;
  out[15] = 1;
  return out;
}

const mulScratch = new Float32Array(16);

// out = a * b (column-major). Safe when out aliases a or b.
export function mat4Mul(a, b, out = new Float32Array(16)) {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      mulScratch[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  out.set(mulScratch);
  return out;
}

// ---------------------------------------------------------------- camera rig

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const SNAP = 1e-4;   // rad: springs land exactly on their target below this gap

// Exponential approach of `cur` toward `goal` by fraction a ∈ (0, 1]; snaps when close.
const approach = (cur, goal, a) => (Math.abs(goal - cur) < SNAP ? goal : cur + (goal - cur) * a);

export function createCameraRig({
  priors, aspect = 16 / 9, near = 0.1, far = 120.0, projection2d = 'perspective', initialMode = 'room_2d',
}) {
  if (!priors) throw new Error('camera_rig: priors is required');
  checkProjection(projection2d);
  checkMode(initialMode);

  let mode = initialMode === 'free_orbit' ? 'room_2d' : initialMode;   // free_orbit seeds from a framed pose
  let framedMode = mode;              // last non-orbit mode; toggleFreeOrbit returns here
  let roomId = priors.spawn.roomId;
  let playerRoomId = roomId;          // last room the player was seen in; cuts happen on change
  const orbit = { yaw: 0, pitch: 0, distance: ORBIT_LIMITS.minDistance, target: [0, 0, 0] };
  // Drag tilt (yaw/pitch → target*) and passive cursor parallax (pYaw/pPitch → pTarget*), radians.
  const tilt = { yaw: 0, pitch: 0, targetYaw: 0, targetPitch: 0, pYaw: 0, pPitch: 0, pTargetYaw: 0, pTargetPitch: 0 };

  // Returned by getState()/update() and mutated in place (zero-GC per frame).
  const state = {
    mode, roomId, projection2d,
    eye: [0, 0, 0], target: [0, 0, 0],
    view: new Float32Array(16), proj: new Float32Array(16), viewProj: new Float32Array(16),
    cutawayFrontWall: true,
    tiltYaw: 0, tiltPitch: 0,
  };

  const camera2d = () => priors.getRoomById(roomId).camera2d;
  const fovRad = () => camera2d().fovDeg * DEG;

  function initOrbitFromState() {
    const { eye, target } = state;
    const ox = eye[0] - target[0], oy = eye[1] - target[1], oz = eye[2] - target[2];
    const d = Math.hypot(ox, oy, oz);
    orbit.yaw = Math.atan2(ox, -oy);  // yaw 0 = camera on -Y looking toward +Y
    orbit.pitch = clamp(Math.asin(oz / d), ORBIT_LIMITS.minPitch, ORBIT_LIMITS.maxPitch);
    orbit.distance = clamp(d, ORBIT_LIMITS.minDistance, ORBIT_LIMITS.maxDistance);
    orbit.target[0] = target[0]; orbit.target[1] = target[1]; orbit.target[2] = target[2];
  }

  function recompute() {
    const { eye, target } = state;
    let tYaw = 0, tPitch = 0;
    if (mode === 'room_2d') {
      const cam = camera2d();
      eye[0] = cam.pos[0]; eye[1] = cam.pos[1]; eye[2] = cam.pos[2];
      target[0] = cam.target[0]; target[1] = cam.target[1]; target[2] = cam.target[2];
    } else if (mode === 'tilt_3d') {
      // Orbit the camera2d target at the camera2d distance; (0, 0) reproduces camera2d exactly.
      const cam = camera2d(), t = cam.target;
      const ox = cam.pos[0] - t[0], oy = cam.pos[1] - t[1], oz = cam.pos[2] - t[2];
      const d = Math.hypot(ox, oy, oz);
      tYaw = clamp(tilt.yaw + tilt.pYaw, -TILT_LIMITS.maxYaw, TILT_LIMITS.maxYaw);
      tPitch = clamp(tilt.pitch + tilt.pPitch, -TILT_LIMITS.maxPitch, TILT_LIMITS.maxPitch);
      const yaw = Math.atan2(ox, -oy) + tYaw, pitch = Math.asin(oz / d) + tPitch, cp = Math.cos(pitch);
      target[0] = t[0]; target[1] = t[1]; target[2] = t[2];
      eye[0] = t[0] + d * cp * Math.sin(yaw);
      eye[1] = t[1] - d * cp * Math.cos(yaw);
      eye[2] = t[2] + d * Math.sin(pitch);
    } else {
      const cp = Math.cos(orbit.pitch), t = orbit.target, d = orbit.distance;
      target[0] = t[0]; target[1] = t[1]; target[2] = t[2];
      eye[0] = t[0] + d * cp * Math.sin(orbit.yaw);
      eye[1] = t[1] - d * cp * Math.cos(orbit.yaw);
      eye[2] = t[2] + d * Math.sin(orbit.pitch);
    }

    mat4LookAt(eye, target, WORLD_UP, state.view);
    if (mode === 'room_2d' && projection2d === 'ortho') {
      const halfH = camera2d().orthoHeight / 2, halfW = halfH * aspect;
      mat4OrthoZO(-halfW, halfW, -halfH, halfH, near, far, state.proj);
    } else {
      mat4PerspectiveZO(fovRad(), aspect, near, far, state.proj);
    }
    mat4Mul(state.proj, state.view, state.viewProj);

    // Looking toward +Y means the front (-Y) wall sits between camera and player.
    state.cutawayFrontWall = target[1] - eye[1] > 0;
    state.mode = mode;
    state.roomId = roomId;
    state.projection2d = projection2d;
    state.tiltYaw = tYaw;
    state.tiltPitch = tPitch;
    return state;
  }

  function zeroTilt() {
    tilt.yaw = tilt.pitch = tilt.targetYaw = tilt.targetPitch = 0;
    tilt.pYaw = tilt.pPitch = tilt.pTargetYaw = tilt.pTargetPitch = 0;
  }

  function setMode(next) {
    checkMode(next);
    if (next === mode) return state;
    if (next === 'free_orbit') initOrbitFromState();
    else framedMode = next;
    if (next === 'tilt_3d') zeroTilt();   // enter at the camera2d pose: no jump from room_2d
    mode = next;
    return recompute();
  }

  // Holds the drag tilt at (yaw, pitch), clamped: current and target move together, so a hold taking
  // over mid-spring (e.g. a drag during resetTilt) cancels the spring instead of jumping to its target.
  function holdTilt(yaw, pitch) {
    if (mode !== 'tilt_3d') return state;
    tilt.yaw = tilt.targetYaw = clamp(yaw, -TILT_LIMITS.maxYaw, TILT_LIMITS.maxYaw);
    tilt.pitch = tilt.targetPitch = clamp(pitch, -TILT_LIMITS.maxPitch, TILT_LIMITS.maxPitch);
    return recompute();
  }

  // Drag tilt: relative to the angle currently shown (not the spring target), applied immediately.
  const tiltBy = (dYaw, dPitch) => holdTilt(tilt.yaw + dYaw, tilt.pitch + dPitch);

  // Pointer takeover: freeze the angle on screen (drag spring + cursor parallax) and stop both springs,
  // so grabbing mid-reset or mid-parallax never moves the camera.
  function grabTilt() {
    const yaw = tilt.yaw + tilt.pYaw, pitch = tilt.pitch + tilt.pPitch;
    tilt.pYaw = tilt.pPitch = tilt.pTargetYaw = tilt.pTargetPitch = 0;
    return holdTilt(yaw, pitch);
  }

  // Passive cursor parallax target, nx/ny ∈ [-1, 1] (screen right / down); update() eases toward it.
  // Head-tracking feel: pointer right → camera swings right, pointer up → camera rises.
  function setPointerParallax(nx, ny) {
    if (mode !== 'tilt_3d') { tilt.pTargetYaw = tilt.pTargetPitch = 0; return state; }
    tilt.pTargetYaw = clamp(nx, -1, 1) * TILT_LIMITS.parallaxYaw;
    tilt.pTargetPitch = -clamp(ny, -1, 1) * TILT_LIMITS.parallaxPitch;
    return state;
  }

  // Camera basis for panning: right = forward × up, up' = right × forward.
  function panBy(dxScreen, dyScreen) {
    if (mode !== 'free_orbit') return state;
    const { eye, target } = state;
    const fx = (target[0] - eye[0]) / orbit.distance, fy = (target[1] - eye[1]) / orbit.distance, fz = (target[2] - eye[2]) / orbit.distance;
    const rl = Math.hypot(fx, fy);
    const rx = fy / rl, ry = -fx / rl;                              // rz = 0 since up = +Z
    const ux = ry * fz, uy = -rx * fz, uz = rx * fy - ry * fx;
    const metersPerUnit = 2 * orbit.distance * Math.tan(fovRad() / 2); // one viewport height at target depth
    const mx = dxScreen * metersPerUnit, my = dyScreen * metersPerUnit;
    orbit.target[0] += rx * mx + ux * my;
    orbit.target[1] += ry * mx + uy * my;
    orbit.target[2] += uz * my;
    return recompute();
  }

  function orbitBy(dYaw, dPitch) {
    if (mode !== 'free_orbit') return state;
    orbit.yaw += dYaw;
    orbit.pitch = clamp(orbit.pitch + dPitch, ORBIT_LIMITS.minPitch, ORBIT_LIMITS.maxPitch);
    return recompute();
  }

  function zoomBy(deltaFactor) {
    if (mode !== 'free_orbit') return state;
    orbit.distance = clamp(orbit.distance * deltaFactor, ORBIT_LIMITS.minDistance, ORBIT_LIMITS.maxDistance);
    return recompute();
  }

  recompute();
  if (initialMode === 'free_orbit') setMode('free_orbit');

  return {
    getState: () => state,
    getMode: () => mode,
    setMode,
    toggleFreeOrbit: () => setMode(mode === 'free_orbit' ? framedMode : 'free_orbit'),
    // room_2d ↔ tilt_3d; free_orbit returns to tilt_3d.
    toggleTilt3D: () => setMode(mode === 'tilt_3d' ? 'room_2d' : 'tilt_3d'),

    tiltBy,

    // Sets drag tilt immediately (deterministic captures / tests); clamped. No-op outside tilt_3d.
    setTilt: holdTilt,

    setPointerParallax,

    // Spring-damped return to the camera2d pose over the next update() calls (stays in tilt_3d).
    resetTilt() {
      tilt.targetYaw = tilt.targetPitch = 0;
      return state;
    },

    setProjection2D(p) {
      checkProjection(p);
      projection2d = p;
      return recompute();
    },

    setAspect(a) {
      aspect = a;
      return recompute();
    },

    // Back to a framed mode (default: the last one, room_2d or tilt_3d) at room `id`, tilt zeroed.
    resetToRoom(id = roomId, framed = framedMode) {
      if (!priors.getRoomById(id)) throw new Error(`camera_rig: unknown room '${id}'`);
      if (framed !== 'room_2d' && framed !== 'tilt_3d') throw new Error(`camera_rig: resetToRoom mode must be room_2d or tilt_3d, got '${framed}'`);
      roomId = id;
      mode = framedMode = framed;
      zeroTilt();
      return recompute();
    },

    orbitBy,
    zoomBy,
    panBy,

    // Instant room cuts in every mode (the camera anchor follows the player's room); tilt_3d springs
    // its tilt and parallax toward their targets with rate TILT_LIMITS.springRate.
    update(dt, playerPose) {
      const id = priors.getRoomAt(playerPose.x, playerPose.z).id;
      if (id !== playerRoomId) { playerRoomId = id; roomId = id; }   // instant screen cut
      if (mode === 'tilt_3d' && dt > 0) {
        const a = 1 - Math.exp(-TILT_LIMITS.springRate * dt);
        tilt.yaw = approach(tilt.yaw, tilt.targetYaw, a);
        tilt.pitch = approach(tilt.pitch, tilt.targetPitch, a);
        tilt.pYaw = approach(tilt.pYaw, tilt.pTargetYaw, a);
        tilt.pPitch = approach(tilt.pPitch, tilt.pTargetPitch, a);
      }
      return recompute();
    },

    // free_orbit: drag = orbit, right-drag / alt-drag = pan, wheel = zoom.
    // tilt_3d: drag = tilt, hover = subtle parallax (centred again when the pointer leaves).
    attachPointerControls(element) {
      const ORBIT_RAD_PER_PX = 0.005, ZOOM_PER_WHEEL = 0.001;
      let drag = null;
      const onDown = (e) => {
        if (mode !== 'free_orbit' && mode !== 'tilt_3d') return;
        drag = { id: e.pointerId, x: e.clientX, y: e.clientY, pan: mode === 'free_orbit' && (e.button === 2 || e.altKey) };
        if (mode === 'tilt_3d') grabTilt();
        element.setPointerCapture?.(e.pointerId);
      };
      const onMove = (e) => {
        if (!drag || e.pointerId !== drag.id) {
          if (!drag && mode === 'tilt_3d') {
            const r = element.getBoundingClientRect?.();
            if (r && r.width > 0 && r.height > 0) {
              setPointerParallax(((e.clientX - r.left) / r.width) * 2 - 1, ((e.clientY - r.top) / r.height) * 2 - 1);
            }
          }
          return;
        }
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        drag.x = e.clientX; drag.y = e.clientY;
        if (mode === 'tilt_3d') {
          tiltBy(-dx * TILT_LIMITS.dragRadPerPx, dy * TILT_LIMITS.dragRadPerPx);
        } else if (drag.pan) {
          const h = element.clientHeight || 1;
          panBy(-dx / h, dy / h);           // grab-the-world feel
        } else {
          orbitBy(-dx * ORBIT_RAD_PER_PX, dy * ORBIT_RAD_PER_PX);
        }
      };
      const onUp = (e) => { if (drag && e.pointerId === drag.id) drag = null; };
      const onLeave = () => { if (!drag) setPointerParallax(0, 0); };
      const onWheel = (e) => {
        if (mode !== 'free_orbit') return;
        e.preventDefault();
        zoomBy(Math.exp(e.deltaY * ZOOM_PER_WHEEL));
      };
      const onContextMenu = (e) => { if (mode === 'free_orbit') e.preventDefault(); };

      element.addEventListener('pointerdown', onDown);
      element.addEventListener('pointermove', onMove);
      element.addEventListener('pointerup', onUp);
      element.addEventListener('pointercancel', onUp);
      element.addEventListener('pointerleave', onLeave);
      element.addEventListener('wheel', onWheel, { passive: false });
      element.addEventListener('contextmenu', onContextMenu);
      return function detach() {
        element.removeEventListener('pointerdown', onDown);
        element.removeEventListener('pointermove', onMove);
        element.removeEventListener('pointerup', onUp);
        element.removeEventListener('pointercancel', onUp);
        element.removeEventListener('pointerleave', onLeave);
        element.removeEventListener('wheel', onWheel);
        element.removeEventListener('contextmenu', onContextMenu);
      };
    },
  };
}

function checkProjection(p) {
  if (!PROJECTIONS_2D.has(p)) throw new Error(`camera_rig: unknown projection2d '${p}'`);
}

function checkMode(m) {
  if (!MODES.has(m)) throw new Error(`camera_rig: unknown mode '${m}'`);
}

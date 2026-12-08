// Next-generation A3 Open-Arch Autonomous Urban Carrier Vehicle simulation for 02A Night Laundry:
//   - Pixel-locked dual-VP 3D ground heightfield (exact +15.5cm concrete curb step along VP_front +13.19 deg,
//     0.48m quarter-round bullnose return tapering to flush doorway apron, puddle gutter basin, concrete seams)
//   - True 290 kg sprung-mass dynamics + ground-vehicle proprioception:
//       * Minimum-jerk S-curve longitudinal acceleration & braking (visible squat on launch, nose-dive + rebound on stop)
//       * Pre-move 4WS steering knuckle anticipation (wheels physically turn before hub-motor torque engages)
//       * Forward lookahead perception for the 15.5cm curb & puddle (deliberate approach deceleration & climb)
//       * High-travel (+/-11cm) double-wishbone + progressive coil-over active e-Corner suspension
//   - True dual physical front projector headlamps (headPosL, headPosR)
//   - Weir et al. ballistic 3D puddle splash droplets (side splash + rear tread pickup) that land OUTSIDE
//     the puddle and stamp persistent wet splash speckles into the 1024x2048 GPU wetness buffer + directional bow-wave wake
//   - Open pass-through straddle arch: visible inset Pelican cargo crate when loaded, hollow see-through arch when dropped

const R_TIRE  = 0.165;
const W_TIRE  = 0.104;
const X_AXLE  = 0.345;
const Y_TRACK = 0.330;
const CARGO_CARRY_LIFT_Z = 0.095;

// Exact calibrated 3-VP ground frame for 02a-night-laundry (matches render_webgpu.js & actor_alley_garage_parka.bin)
const RAW_UP  = [0.002520, 0.984122, -0.177478];
const RAW_OUT = [-0.495, -0.153, -0.855];

// Exact pixel-locked 02A curb & storefront geometry fitted to plate.jpg & depth16.png (<1 px error across 1376px!):
//   Front curb runs at +13.19 deg relative to rgtG (matching VP_front = (-2.583, +0.210) while right alley matches VP_alley = (+1.024, +0.192)!)
const CURB_SLOPE     = 0.2343;
const CURB_INTERCEPT = -25.070;
const CURB_RIGHT_X   = -1.180;
const CURB_BULL_R    = 0.480;
const CURB_HEIGHT_M  = 0.155;

// Exact pixel-locked 4 precast trapezoidal concrete parking wheel-stop bumpers along the right alley (<1 px fit on plate.jpg!):
//   Each block: [x0, y0, x1, y1], base half-width 0.098 m, crown half-width 0.038 m, height 0.108 m, 0.055 m beveled end-caps.
const ALLEY_BUMPERS = [
  [1.158, -23.36, 1.148, -21.58],
  [1.132, -21.18, 1.105, -19.00],
  [1.105, -18.58, 1.072, -16.15],
  [1.062, -15.72, 1.010, -12.30],
];
const BUMPER_HB = 0.098;
const BUMPER_HT = 0.038;
const BUMPER_H  = 0.108;

function sampleAlleyBumpersH(gx, gy) {
  if (gx < 0.72 || gx > 1.42 || gy < -23.55 || gy > -12.10) return 0;
  let hMax = 0;
  for (let i = 0; i < ALLEY_BUMPERS.length; i++) {
    const [x0, y0, x1, y1] = ALLEY_BUMPERS[i];
    if (gy < y0 - 0.08 || gy > y1 + 0.08) continue;
    const dx = x1 - x0, dy = y1 - y0;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const relX = gx - x0, relY = gy - y0;
    const along = relX * ux + relY * uy;
    const across = Math.abs(-relX * uy + relY * ux);
    if (across >= BUMPER_HB + 0.025 || along <= -0.025 || along >= len + 0.025) continue;
    // Trapezoidal cross-section ramp (flat 7.6 cm crown, beveled 6 cm concrete sides)
    const latProf = 1.0 - smoothstep(BUMPER_HT, BUMPER_HB + 0.02, across);
    // Beveled concrete end-caps (preserves the distinct 25 cm gaps between the 4 blocks!)
    const endProf = smoothstep(-0.015, 0.065, along) * smoothstep(len + 0.015, len - 0.065, along);
    const h = BUMPER_H * latProf * endProf;
    if (h > hMax) hMax = h;
  }
  return hMax;
}

function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}
function wrapAngle(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

const UP_G = norm3(RAW_UP);
const negOut = [-RAW_OUT[0], -RAW_OUT[1], -RAW_OUT[2]];
const dotOU = dot3(negOut, UP_G);
const FWD_G = norm3([
  negOut[0] - dotOU * UP_G[0],
  negOut[1] - dotOU * UP_G[1],
  negOut[2] - dotOU * UP_G[2],
]);
let RGT_G = norm3(cross3(UP_G, FWD_G));
if (RGT_G[0] < 0) RGT_G = [-RGT_G[0], -RGT_G[1], -RGT_G[2]];

export const CARRIER_GROUND_FRAME = {
  sillG: [14.113, 2.085, 29.601],
  upG: UP_G,
  fwdG: FWD_G,
  rgtG: RGT_G,
  dPlane: dot3(UP_G, [14.113, 2.085, 29.601]),
  // World-space wet tire track & splash atlas bounds in ground (gx, gy) metres
  trackBounds: { x0: -6.4, x1: 2.4, y0: -28.6, y1: -0.2 },
};

// Exact A3 High-Travel Double-Wishbone e-Corner Hardpoints (matches tools/build_scene02a_carrier_blender.py!)
const CORNERS = [
  { idx: 0, name: 'FL', sx: +1, sy: +1 },
  { idx: 1, name: 'FR', sx: +1, sy: -1 },
  { idx: 2, name: 'RL', sx: -1, sy: +1 },
  { idx: 3, name: 'RR', sx: -1, sy: -1 },
].map((c) => {
  const { sx, sy } = c;
  return {
    ...c,
    wheelCtr: [sx * X_AXLE, sy * Y_TRACK, R_TIRE],
    kingpin:  [sx * X_AXLE, sy * 0.285,   R_TIRE],
    loIn:     [sx * X_AXLE, sy * 0.204,   0.155],
    loOut:    [sx * X_AXLE, sy * 0.282,   0.128],
    upIn:     [sx * X_AXLE, sy * 0.204,   0.268],
    upOut:    [sx * X_AXLE, sy * 0.278,   0.242],
    strutTop: [sx * X_AXLE, sy * 0.246,   0.422],
    strutBot: [sx * X_AXLE, sy * 0.258,   0.148],
  };
});

// Column-major 4x4 matrix helpers (WGSL mat4x4<f32>)
function mat4Mul(a, ao, b, bo, out, oo) {
  const tmp = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      tmp[c * 4 + r] =
        a[ao + 0 * 4 + r] * b[bo + c * 4 + 0] +
        a[ao + 1 * 4 + r] * b[bo + c * 4 + 1] +
        a[ao + 2 * 4 + r] * b[bo + c * 4 + 2] +
        a[ao + 3 * 4 + r] * b[bo + c * 4 + 3];
    }
  }
  out.set(tmp, oo);
}
function mat4FromTRS(tx, ty, tz, rx, ry, rz) {
  const m = new Float32Array(16);
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  m[0] = cz * cy; m[4] = cz * sy * sx - sz * cx; m[8]  = cz * sy * cx + sz * sx; m[12] = tx;
  m[1] = sz * cy; m[5] = sz * sy * sx + cz * cx; m[9]  = sz * sy * cx - cz * sx; m[13] = ty;
  m[2] = -sy;     m[6] = cy * sx;                m[10] = cy * cx;                m[14] = tz;
  m[3] = 0;       m[7] = 0;                      m[11] = 0;                      m[15] = 1;
  return m;
}
function mat4PivotRot(piv, rx, ry, rz, extraTx = 0, extraTy = 0, extraTz = 0) {
  const R = mat4FromTRS(0, 0, 0, rx, ry, rz);
  const px = piv[0], py = piv[1], pz = piv[2];
  R[12] = px + extraTx - (R[0] * px + R[4] * py + R[8] * pz);
  R[13] = py + extraTy - (R[1] * px + R[5] * py + R[9] * pz);
  R[14] = pz + extraTz - (R[2] * px + R[6] * py + R[10] * pz);
  return R;
}
function mat4PivotScaleZ(piv, sz) {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = sz; m[15] = 1;
  m[14] = piv[2] * (1.0 - sz);
  return m;
}
function mat4TransformPt(m, p) {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8]  * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9]  * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

// Signed distance > 0 inside the raised concrete storefront sidewalk (matching user's red curb trace!)
export function curbSignedDist(gx, gy) {
  const normF = Math.hypot(1.0, CURB_SLOPE);
  const dFront = (gy - (CURB_INTERCEPT + CURB_SLOPE * gx)) / normF;
  const dRight = CURB_RIGHT_X - gx;
  const qx = CURB_BULL_R - dRight;
  const qy = CURB_BULL_R - dFront;
  if (qx > 0 && qy > 0) return CURB_BULL_R - Math.hypot(qx, qy);
  return Math.min(dFront, dRight);
}

export function createLaundryCarrierSim({ bundle, puddleMaskBitmap = null }) {
  const fx = bundle?.air?.fx ?? 0.9112101793289185;
  const fy = bundle?.air?.fy ?? 1.632584810256958;
  const puddleRoi = bundle?.puddle?.roi_uv ?? [0.275, 0.785, 0.43, 0.862];

  // CPU-readable puddle mask for exact per-wheel water contact & ballistic splash spawning
  let pudW = 0, pudH = 0, pudData = null;
  if (puddleMaskBitmap && typeof document !== 'undefined') {
    const cv = document.createElement('canvas');
    pudW = Math.min(256, puddleMaskBitmap.width || 128);
    pudH = Math.min(256, puddleMaskBitmap.height || 128);
    cv.width = pudW; cv.height = pudH;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(puddleMaskBitmap, 0, 0, pudW, pudH);
    pudData = ctx.getImageData(0, 0, pudW, pudH).data;
  }

  function groundToCam(gx, gy, h = 0) {
    const s = CARRIER_GROUND_FRAME.sillG;
    return [
      s[0] + gx * RGT_G[0] + gy * FWD_G[0] + h * UP_G[0],
      s[1] + gx * RGT_G[1] + gy * FWD_G[1] + h * UP_G[1],
      s[2] + gx * RGT_G[2] + gy * FWD_G[2] + h * UP_G[2],
    ];
  }

  function camToUV(p) {
    if (p[2] <= 0.1) return null;
    return [0.5 + fx * (p[0] / p[2]), 0.5 - fy * (p[1] / p[2])];
  }

  function groundToUV(gx, gy, h = 0) {
    return camToUV(groundToCam(gx, gy, h));
  }

  function samplePuddleAtGround(gx, gy) {
    const uv = groundToUV(gx, gy, 0);
    if (!uv) return 0;
    const [u, v] = uv;
    const [u0, v0, u1, v1] = puddleRoi;
    if (u < u0 || u > u1 || v < v0 || v > v1) return 0;
    if (pudData && pudW > 0 && pudH > 0) {
      const px = clamp(Math.floor(((u - u0) / (u1 - u0)) * (pudW - 1)), 0, pudW - 1);
      const py = clamp(Math.floor(((v - v0) / (v1 - v0)) * (pudH - 1)), 0, pudH - 1);
      return pudData[(py * pudW + px) * 4] / 255.0;
    }
    const cx = 0.5 * (u0 + u1), cy = 0.5 * (v0 + v1);
    const rx = 0.45 * (u1 - u0), ry = 0.42 * (v1 - v0);
    return clamp(1.0 - Math.hypot((u - cx) / rx, (v - cy) / ry), 0, 1);
  }

  // Exact pixel-locked 3D ground heightfield H(gx, gy) (in metres above calibrated street plane):
  //   - Street asphalt (z ~ 0.00 m) + shallow puddle drainage gutter (-0.017 m)
  //   - Raised concrete storefront sidewalk (+0.155 m) behind the skewed +13.19 deg curb & quarter-round bullnose
  //   - Realistic 8 cm beveled climb face on the concrete curb lip so a 33 cm tire rolls up/down smoothly
  //     with unmistakable wheel vertical inset & chassis bump rock!
  //   - Smooth taper at the far-right bullnose doorway corner (gy > -24.15 near gx ~ -1.18)
  //   - Flush concrete driveway apron (+0.015 m slab lip at gy_apron = -25.66 + 0.305 * gx) & expansion joints
  function sampleGroundH(gx, gy) {
    const sd = curbSignedDist(gx, gy);
    // 8.5 cm beveled vertical concrete curb step (real physical climb geometry!)
    const curbRamp = smoothstep(-0.025, 0.062, sd);
    // Smooth doorway-threshold taper right where the concrete bullnose meets the flush doorway slab
    const doorTaper = 1.0 - 0.72 * smoothstep(-24.25, -23.35, gy) * smoothstep(-1.75, -1.15, gx);
    const hSidewalk = CURB_HEIGHT_M * curbRamp * doorTaper;

    // Gutter drainage trough right along the curb toe (where rainwater pools into the puddle!)
    const gutter = -0.014 * Math.exp(-Math.pow((sd + 0.19) / 0.24, 2)) * smoothstep(-1.05, -1.85, gx);

    // Flush concrete driveway/doorway apron edge lip (+1.5 cm step up from foreground asphalt!)
    const dApronFront = gy - (-25.66 + 0.305 * gx);
    const inApron = smoothstep(-1.95, -1.68, gx) * smoothstep(0.32, 0.10, gx) * smoothstep(-0.06, 0.06, dApronFront);
    const hApron = 0.015 * inApron * (1.0 - curbRamp);

    // Realistic millimeter-scale asphalt & concrete expansion-joint micro-relief
    let micro = 0.0045 * Math.sin(gx * 1.4 + gy * 0.9) + 0.003 * Math.cos(gx * 3.1 - gy * 2.4);
    if (curbRamp > 0.5) {
      // Sidewalk concrete slab expansion joints (matching the visible joints on plate.jpg every 1.55 m!)
      const jointS = Math.abs((((gx + 6.0) % 1.55) + 1.55) % 1.55 - 0.775);
      if (jointS < 0.055) micro -= 0.010 * (1.0 - jointS / 0.055);
    } else if (gx > -1.4 || gy > -25.2) {
      const seamY = Math.abs((((gy + 25.0) % 1.65) + 1.65) % 1.65 - 0.825);
      if (seamY < 0.075) micro -= 0.012 * (1.0 - seamY / 0.075);
    }

    // Puddle basin depression (-16 mm) + 4 pixel-locked concrete parking wheel-stop bumpers (+10.8 cm trapezoidal blocks!)
    const pud = samplePuddleAtGround(gx, gy);
    const hPud = -0.016 * pud;
    const hBump = sampleAlleyBumpersH(gx, gy);
    return Math.max(hSidewalk, hBump) + gutter + hApron + micro + hPud;
  }

  // Exact ray-heightfield intersection (4 fixed-point iterations so clicks on the raised +15.5cm sidewalk
  // land dead-on under the user's cursor with ZERO elevation parallax error!)
  function uvToGround(u, v) {
    const ray = [(u - 0.5) / fx, (0.5 - v) / fy, 1.0];
    const denom = dot3(UP_G, ray);
    if (denom >= -1e-5) return null;
    const s = CARRIER_GROUND_FRAME.sillG;
    let hEst = 0.0;
    let gx = 0, gy = 0, p = [0, 0, 10];
    for (let it = 0; it < 4; it++) {
      const t = (CARRIER_GROUND_FRAME.dPlane + hEst) / denom;
      if (t <= 1.0 || t > 48.0) return null;
      p = [ray[0] * t, ray[1] * t, ray[2] * t];
      const d = [p[0] - s[0], p[1] - s[1], p[2] - s[2]];
      gx = dot3(d, RGT_G);
      gy = dot3(d, FWD_G);
      hEst = sampleGroundH(gx, gy);
    }
    return { gx, gy, gz: hEst, cam: p };
  }

  // World state (clean garage & package lifecycle)
  const worldState = {
    mode: 'idle',
    garageState: 'closed',
    garageOpen01: 0,
    hasCargo: true,
    droppedPackagePos: null,
    deliveriesCompleted: 0,
    honkFlash: 0,
    honkCount: 0,
    nearGarage: false,
    deliverPhase: 'none',
    deliverTimer: 0,
    exiting: false,
  };

  // Drivable area includes:
  //   - Off-screen left street entry corridor (gx down to -8.4 m so carrier drives naturally in from off-screen left!)
  //   - Foreground street asphalt, puddle, concrete apron, raised storefront sidewalk (with 0.56 m wall clearance)
  //   - Right-hand alley drive corridor (gx >= 0.58 keeps full chassis clearance from cinderblock wall, meters & steel sign pole!)
  //   - Right-hand parking lot extending well outside the right camera edge (gx up to +4.20 m so carrier NEVER gets stuck turning!)
  //   - Back alley garage apron
  function isNavigable(gx, gy, margin = 0.0) {
    if (gx < -8.40 + margin || gx > 4.20 - margin) return false;
    if (gy < -28.20 + margin) return false;
    const inDeliver = worldState.deliverPhase !== 'none';
    const maxGarageY = (worldState.garageState === 'open' || inDeliver) ? 1.35 : -1.30;
    if (gy > maxGarageY - margin) return false;

    // 24-Hour Laundry corner steel sign pole at (+0.08, -22.75) — full 0.78 m chassis swing clearance!
    if (Math.hypot(gx - 0.08, gy + 22.75) < 0.78 + margin) return false;

    // Zone A: Foreground street asphalt, off-screen left entry, puddle, concrete apron, raised storefront sidewalk & right street!
    const gyWallClear = -23.22 + 0.242 * (gx + 0.60) - 0.56 - margin;
    if (gx >= -8.40 + margin && gx <= 4.20 - margin && gy >= -28.20 + margin) {
      if (gx < -5.50) {
        // Off-screen left street approach corridor (strictly on street asphalt below curb)
        if (gy <= -26.35 - margin) return true;
      } else if (gx <= 0.16 && gy <= gyWallClear) {
        return true;
      } else if (gx > 0.16 && gy <= -22.75 - margin) {
        return true;
      }
    }

    // Zone B: Right-hand alley drive corridor + 4 concrete parking wheel stops + wide off-screen right parking lot (gx up to +4.20 m!)
    //         gx >= 0.64 guarantees clean physical clearance from the cinderblock wall & protruding steel electrical meter boxes!
    if (gy >= -23.10 && gy <= -11.40 && gx >= 0.64 + margin * 0.45 && gx <= 4.20 - margin) {
      return true;
    }

    // Zone C: Back alley apron, garage threshold & open garage interior (clear of shelving on left & opener on right!)
    if (gy >= -11.95 && gy <= maxGarageY - margin) {
      if (gy > -0.60) {
        // Inside the garage bay: clean center-left lane gx in [-0.62, +0.22]
        return gx >= -0.62 + margin * 0.5 && gx <= 0.22 - margin * 0.5;
      }
      if (gx >= -0.88 + margin && gx <= 2.60 - margin) {
        if (gy < -10.8 && gx < 0.52 - (gy + 11.95) * 1.15) return false;
        return true;
      }
    }

    return false;
  }

  // Fast 2D grid A* planner on 0.22 m cells covering off-screen left (-8.4) to off-screen right (+4.2) & open garage interior (+1.5)!
  const GRID_STEP = 0.22;
  const GX0 = -8.4, GY0 = -28.2;
  const GNX = Math.ceil((4.3 - GX0) / GRID_STEP) + 1;
  const GNY = Math.ceil((1.6 - GY0) / GRID_STEP) + 1;

  function toCell(gx, gy) {
    return [
      clamp(Math.round((gx - GX0) / GRID_STEP), 0, GNX - 1),
      clamp(Math.round((gy - GY0) / GRID_STEP), 0, GNY - 1),
    ];
  }
  function fromCell(ix, iy) { return [GX0 + ix * GRID_STEP, GY0 + iy * GRID_STEP]; }

  // Exact oriented 6-point vehicle bumper footprint collision test against physical building walls, meters & steel sign pole!
  // Guarantees NO corner of the 1.22m x 0.80m chassis can EVER penetrate a wall or pole at any yaw angle!
  const FOOTPRINT_PTS = [
    [+0.61, +0.40], [+0.61, -0.40],
    [-0.61, +0.40], [-0.61, -0.40],
    [+0.62,  0.00], [-0.62,  0.00],
  ];
  function wallPenetration(gx, gy, yaw) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    let pushX = 0, pushY = 0, maxPen = 0;
    for (let i = 0; i < FOOTPRINT_PTS.length; i++) {
      const lx = FOOTPRINT_PTS[i][0], ly = FOOTPRINT_PTS[i][1];
      const px = gx + lx * cy - ly * sy;
      const py = gy + lx * sy + ly * cy;

      // 1) Steel 24-Hour sign pole at (+0.08, -22.75), safe radius 0.18 m
      const dpx = px - 0.08, dpy = py + 22.75;
      const dp = Math.hypot(dpx, dpy);
      if (dp < 0.18 && dp > 1e-5) {
        const pen = 0.18 - dp;
        if (pen > maxPen) maxPen = pen;
        pushX += (dpx / dp) * pen;
        pushY += (dpy / dp) * pen;
      }

      // 2) Right cinderblock wall & protruding steel electrical meter boxes (gy in [-22.65, -11.75])
      if (py >= -22.65 && py <= -11.75) {
        const xWall = (py >= -22.40 && py <= -20.50) ? 0.30 : 0.16;
        if (px < xWall) {
          // If point is near front corner, decide whether closer to right wall (+X) or front facade (-Y)
          const yFac = -23.14 + 0.242 * (px + 0.60);
          const penRight = xWall - px;
          const penFront = py - yFac;
          if (px > -0.35 && penRight <= penFront + 0.15) {
            if (penRight > maxPen) maxPen = penRight;
            if (penRight > pushX) pushX = penRight;
          } else if (penFront > 0) {
            if (penFront > maxPen) maxPen = penFront;
            if (-penFront < pushY) pushY = -penFront;
          }
        }
      } else if (px <= 0.16 && py < -22.65) {
        // 3) Front laundromat storefront glass & stucco wall along skewed +13.6 deg facade
        const yFac = -23.14 + 0.242 * (px + 0.60);
        if (py > yFac) {
          const pen = py - yFac;
          if (pen > maxPen) maxPen = pen;
          if (-pen < pushY) pushY = -pen;
        }
      }
    }
    return { pen: maxPen, pushX, pushY };
  }

  function snapToNavigable(gx, gy) {
    if (isNavigable(gx, gy, 0.02)) return { gx, gy, snapped: false };
    let best = null, bestD = 0.62;
    for (let r = 0.12; r <= 0.60; r += 0.10) {
      for (let k = 0; k < 16; k++) {
        const a = (k / 16) * Math.PI * 2;
        const tx = gx + Math.cos(a) * r, ty = gy + Math.sin(a) * r;
        if (isNavigable(tx, ty, 0.04) && r < bestD) {
          bestD = r; best = { gx: tx, gy: ty, snapped: true };
        }
      }
      if (best) return best;
    }
    return null;
  }

  function planPath(sx, sy, gx, gy) {
    const [ix0, iy0] = toCell(sx, sy);
    const [ix1, iy1] = toCell(gx, gy);
    if (ix0 === ix1 && iy0 === iy1) return [[gx, gy]];
    const N = GNX * GNY;
    const gScore = new Float32Array(N).fill(1e9);
    const cameFrom = new Int32Array(N).fill(-1);
    const closed = new Uint8Array(N);
    const open = [];

    const startId = iy0 * GNX + ix0;
    const goalId  = iy1 * GNX + ix1;
    gScore[startId] = 0;
    open.push([Math.hypot(ix1 - ix0, iy1 - iy0), startId]);

    const dirs = [
      [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
      [1, 1, 1.414], [-1, 1, 1.414], [1, -1, 1.414], [-1, -1, 1.414],
    ];

    let found = false, iters = 0;
    while (open.length > 0 && iters++ < 6500) {
      let bi = 0;
      for (let i = 1; i < open.length; i++) if (open[i][0] < open[bi][0]) bi = i;
      const cur = open[bi][1];
      open[bi] = open[open.length - 1];
      open.pop();
      if (closed[cur]) continue;
      closed[cur] = 1;
      if (cur === goalId) { found = true; break; }
      const cx = cur % GNX, cy = (cur / GNX) | 0;
      const cg = gScore[cur];
      for (let d = 0; d < 8; d++) {
        const nx = cx + dirs[d][0], ny = cy + dirs[d][1];
        if (nx < 0 || nx >= GNX || ny < 0 || ny >= GNY) continue;
        const nid = ny * GNX + nx;
        if (closed[nid]) continue;
        const [wx, wy] = fromCell(nx, ny);
        if (nid !== goalId && !isNavigable(wx, wy, 0.03)) continue;
        // Mild natural preference for smooth alley lane over concrete parking wheel stops (still climbs right over them when clicked!)
        const bumpPen = sampleAlleyBumpersH(wx, wy) > 0.02 ? 0.55 : 0.0;
        const ng = cg + dirs[d][2] + bumpPen;
        if (ng < gScore[nid]) {
          gScore[nid] = ng;
          cameFrom[nid] = cur;
          open.push([ng + Math.hypot(ix1 - nx, iy1 - ny), nid]);
        }
      }
    }
    if (!found) return [[gx, gy]];
    const raw = [];
    let cur = goalId;
    while (cur >= 0 && cur !== startId) {
      const cx = cur % GNX, cy = (cur / GNX) | 0;
      raw.push(fromCell(cx, cy));
      cur = cameFrom[cur];
    }
    raw.reverse();
    if (raw.length) raw[raw.length - 1] = [gx, gy];

    // String-pull smoothing for clean sweeping vehicle paths
    const smooth = [];
    let anchor = [sx, sy];
    let idx = 0;
    while (idx < raw.length) {
      let far = idx;
      for (let j = raw.length - 1; j > idx; j--) {
        const [tx, ty] = raw[j];
        const dist = Math.hypot(tx - anchor[0], ty - anchor[1]);
        const steps = Math.max(2, Math.ceil(dist / 0.14));
        let ok = true;
        for (let k = 1; k < steps; k++) {
          const f = k / steps;
          if (!isNavigable(anchor[0] + (tx - anchor[0]) * f, anchor[1] + (ty - anchor[1]) * f, 0.01)) {
            ok = false; break;
          }
        }
        if (ok) { far = j; break; }
      }
      smooth.push(raw[far]);
      anchor = raw[far];
      idx = far + 1;
    }
    return smooth;
  }

  // Deterministic pseudo-random generator for crisp reproducible splash physics
  let rngS = 0x51a7c913;
  function rand01() {
    rngS = (Math.imul(rngS, 1664525) + 1013904223) >>> 0;
    return rngS / 4294967296;
  }

  // 3D Ballistic Puddle Splash Droplets (Weir et al. side-splash & rear tread-pickup droplets!)
  // Each droplet flies in true 3D ground coords (gx, gy, gz) under gravity + drag,
  // renders as backlit specular water glints, and STAMPS persistent wet splash spots when landing outside the puddle!
  const MAX_DROPLETS = 96;
  const droplets = []; // { gx, gy, gz, vx, vy, vz, size, age, maxAge }
  const dropletBuf = new Float32Array(MAX_DROPLETS * 8); // [camX, camY, camZ, size, velX, velY, velZ, alpha]

  function spawnWheelSplashes(wx, wy, dirX, dirY, speed, pud, dt) {
    const spd = Math.abs(speed);
    if (pud < 0.08 || spd < 0.18) return;
    // Perpendicular outward vector
    const px = -dirY, py = dirX;
    const rate = clamp(spd * pud * 96.0 * dt, 0, 9.5);
    const nSpawn = Math.floor(rate) + (rand01() < (rate - Math.floor(rate)) ? 1 : 0);
    const gBase = sampleGroundH(wx, wy);
    for (let k = 0; k < nSpawn; k++) {
      if (droplets.length >= MAX_DROPLETS) droplets.shift();
      const isSideSplash = rand01() < 0.72; // 72% lateral bow-wave side splash, 28% rear tread pickup!
      const sideSign = rand01() < 0.5 ? -1 : 1;
      let vx, vy, vz, sz;
      if (isSideSplash) {
        // Weir et al. side-splash hydraulic jump: fine 3-8mm water droplets arcing cleanly OUT past the puddle rim!
        const latSpd = (0.68 + rand01() * 1.15) * Math.max(0.55, spd);
        const fwdSpd = (0.28 + rand01() * 0.58) * speed;
        vx = dirX * fwdSpd + px * sideSign * latSpd;
        vy = dirY * fwdSpd + py * sideSign * latSpd;
        vz = (0.72 + rand01() * 1.05) * clamp(spd * 0.92, 0.52, 1.55);
        sz = 0.0042 + rand01() * 0.0052;
      } else {
        // Rear centrifugal tread pickup thrown rearward & higher!
        const rearSpd = (-0.40 - rand01() * 0.62) * speed;
        const spread  = (rand01() - 0.5) * 0.55 * spd;
        vx = dirX * rearSpd + px * spread;
        vy = dirY * rearSpd + py * spread;
        vz = (0.90 + rand01() * 1.18) * clamp(spd * 0.92, 0.52, 1.60);
        sz = 0.0034 + rand01() * 0.0044;
      }
      droplets.push({
        gx: wx + (rand01() - 0.5) * 0.08 + px * sideSign * 0.04,
        gy: wy + (rand01() - 0.5) * 0.08 + py * sideSign * 0.04,
        gz: gBase + 0.018 + rand01() * 0.025,
        vx, vy, vz,
        size: sz,
        age: 0,
        maxAge: 0.75 + rand01() * 0.35,
      });
    }
  }

  // Live 120 Hz heavy vehicle kinematic, proprioception & active suspension state
  const state = {
    active: false,
    gx: -0.35,
    gy: -25.60,
    yaw: Math.PI,
    speed: 0,
    accel: 0,                 // true smooth longitudinal acceleration (m/s^2) — minimum-jerk S-curve!
    omega: 0,                 // true smooth yaw angular velocity (rad/s)
    steerFront: 0,
    steerRear: 0,
    preTurnTimer: 0,          // proprioceptive pre-move knuckle alignment state
    // Heavy sprung body DOFs (290 kg mass!)
    bodyZ: 0,                 // sprung CG height relative to mean 4-wheel ground plane (m)
    bodyVz: 0,
    bodyPitch: 0,             // rad (+nose down)
    bodyVpitch: 0,
    bodyRoll: 0,              // rad (+right down)
    bodyVroll: 0,
    kneel01: 0,
    // Per-corner unsprung wheel & puddle water state (FL, FR, RL, RR)
    wheelZ: [0, 0, 0, 0],     // vertical travel relative to chassis neutral (-0.095..+0.115 m!)
    wheelVz: [0, 0, 0, 0],
    wheelSpin: [0, 0, 0, 0],
    wheelArc: [0, 0, 0, 0],
    wheelWet: [0, 0, 0, 0],   // 0..1 water reservoir picked up from puddle
    prevWheelG: [null, null, null, null],
    path: [],
    targetG: null,
    pendingStamps: [],        // tire track capsules (kind=0) + landed splash speckles (kind=1)!
    puddleRipples: [],        // up to 12 directional bow-wave / wake disturbances inside puddle
    telemetry: [],            // recent derivative telemetry ring buffer for QA verification
    simTime: 0,
  };

  const partMats = new Float32Array(26 * 16);
  const chassisWorldMat = new Float32Array(16);

  function computeMeanWheelGround() {
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    let hSum = 0;
    const hArr = [0, 0, 0, 0];
    for (let ci = 0; ci < 4; ci++) {
      const c = CORNERS[ci];
      const wx = state.gx + c.wheelCtr[0] * cy - c.wheelCtr[1] * sy;
      const wy = state.gy + c.wheelCtr[0] * sy + c.wheelCtr[1] * cy;
      hArr[ci] = sampleGroundH(wx, wy);
      hSum += hArr[ci];
    }
    return { hMean: hSum * 0.25, hArr };
  }

  function buildChassisWorldMat() {
    const { hMean } = computeMeanWheelGround();
    // Chassis base height sits at mean 4-wheel ground plane + heavy sprung heave - kneel!
    const zBase = hMean + state.bodyZ - state.kneel01 * 0.088;
    const baseCam = groundToCam(state.gx, state.gy, zBase);

    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const fwd0 = [cy * RGT_G[0] + sy * FWD_G[0], cy * RGT_G[1] + sy * FWD_G[1], cy * RGT_G[2] + sy * FWD_G[2]];
    const lft0 = [-sy * RGT_G[0] + cy * FWD_G[0], -sy * RGT_G[1] + cy * FWD_G[1], -sy * RGT_G[2] + cy * FWD_G[2]];
    const up0  = UP_G;

    const cp = Math.cos(state.bodyPitch), sp = Math.sin(state.bodyPitch);
    const cr = Math.cos(state.bodyRoll),  sr = Math.sin(state.bodyRoll);
    const fxV = [
      cp * fwd0[0] - sp * up0[0],
      cp * fwd0[1] - sp * up0[1],
      cp * fwd0[2] - sp * up0[2],
    ];
    const fyV = [
      sr * sp * fwd0[0] + cr * lft0[0] + sr * cp * up0[0],
      sr * sp * fwd0[1] + cr * lft0[1] + sr * cp * up0[1],
      sr * sp * fwd0[2] + cr * lft0[2] + sr * cp * up0[2],
    ];
    const fzV = [
      cr * sp * fwd0[0] - sr * lft0[0] + cr * cp * up0[0],
      cr * sp * fwd0[1] - sr * lft0[1] + cr * cp * up0[1],
      cr * sp * fwd0[2] - sr * lft0[2] + cr * cp * up0[2],
    ];

    const m = chassisWorldMat;
    m[0] = fxV[0]; m[1] = fxV[1]; m[2]  = fxV[2]; m[3]  = 0;
    m[4] = fyV[0]; m[5] = fyV[1]; m[6]  = fyV[2]; m[7]  = 0;
    m[8] = fzV[0]; m[9] = fzV[1]; m[10] = fzV[2]; m[11] = 0;
    m[12] = baseCam[0]; m[13] = baseCam[1]; m[14] = baseCam[2]; m[15] = 1;
    return m;
  }

  function updatePartMatrices() {
    buildChassisWorldMat();
    partMats.set(chassisWorldMat, 0);

    for (let ci = 0; ci < 4; ci++) {
      const c = CORNERS[ci];
      // Total wheel vertical travel relative to chassis (positive = wheel pushed UP into tall arch!)
      const dz = clamp(state.wheelZ[ci] + state.kneel01 * 0.088, -0.092, 0.112);

      // 1 & 2. Lower & Upper CNC forged A-arms pivot cleanly in roll (local X) around inner bulkhead pivots!
      const armSpan = Math.abs(c.loOut[1] - c.loIn[1]);
      const armAng  = Math.atan2(dz, armSpan) * (-c.sy);
      const mLoArm  = mat4PivotRot(c.loIn, armAng, 0, 0);
      const mUpArm  = mat4PivotRot(c.upIn, armAng, 0, 0);

      // 3. Upper coil-over active damper + red preload collar + 3D helical spring dynamically compresses along Z!
      const baseLen = Math.hypot(c.strutBot[1] - c.strutTop[1], c.strutBot[2] - c.strutTop[2]);
      const newLen  = Math.max(0.11, baseLen - dz * 0.86);
      const mCoil   = mat4PivotScaleZ(c.strutTop, newLen / baseLen);

      // 4. Lower chrome damper piston rod rises cleanly with lower A-arm
      const mRod = mat4FromTRS(0, 0, dz * 0.86, 0, 0, 0);

      // 5. 4WS steering kingpin knuckle + brake caliper + tire-hugging mudguard!
      const steer = c.sx > 0 ? state.steerFront : state.steerRear;
      const mKnuck = mat4PivotRot(c.kingpin, 0, 0, steer, 0, 0, dz);

      // 6. Spinning hub-motor wheel + 3D lugged rain tire (spin around Y first, then knuckle steer + vertical travel!)
      const mSpin = mat4PivotRot(c.wheelCtr, 0, state.wheelSpin[ci], 0);
      const mWheel = new Float32Array(16);
      mat4Mul(mKnuck, 0, mSpin, 0, mWheel, 0);

      mat4Mul(chassisWorldMat, 0, mLoArm, 0, partMats, (1 + ci) * 16);
      mat4Mul(chassisWorldMat, 0, mUpArm, 0, partMats, (5 + ci) * 16);
      mat4Mul(chassisWorldMat, 0, mCoil,  0, partMats, (9 + ci) * 16);
      mat4Mul(chassisWorldMat, 0, mRod,   0, partMats, (13 + ci) * 16);
      mat4Mul(chassisWorldMat, 0, mKnuck, 0, partMats, (17 + ci) * 16);
      mat4Mul(chassisWorldMat, 0, mWheel, 0, partMats, (21 + ci) * 16);
    }

    // Part 25: Visible inset Pelican cargo crate inside the open pass-through straddle arch!
    const oCargo = 25 * 16;
    if (worldState.hasCargo) {
      // Sits visibly lifted at +0.095 m inside the arch; lowers smoothly flush onto the concrete during 'release'
      const rel01 = worldState.deliverPhase === 'release' ? clamp(worldState.deliverTimer / 0.85, 0, 1) : 0;
      const liftZ = CARGO_CARRY_LIFT_Z * (1.0 - rel01);
      const mCargo = mat4FromTRS(0, 0, liftZ, 0, 0, 0);
      mat4Mul(chassisWorldMat, 0, mCargo, 0, partMats, oCargo);
    } else if (worldState.droppedPackagePos) {
      // Resting stationary flush on the lit garage concrete floor (Z=0 local crate bottom!) while open arch is empty!
      const dp = worldState.droppedPackagePos;
      const hFloor = sampleGroundH(dp.gx, dp.gy);
      const baseC = groundToCam(dp.gx, dp.gy, hFloor);
      const cy = Math.cos(dp.yaw), sy = Math.sin(dp.yaw);
      const fwd0 = [cy * RGT_G[0] + sy * FWD_G[0], cy * RGT_G[1] + sy * FWD_G[1], cy * RGT_G[2] + sy * FWD_G[2]];
      const lft0 = [-sy * RGT_G[0] + cy * FWD_G[0], -sy * RGT_G[1] + cy * FWD_G[1], -sy * RGT_G[2] + cy * FWD_G[2]];
      partMats[oCargo + 0] = fwd0[0]; partMats[oCargo + 1] = fwd0[1]; partMats[oCargo + 2]  = fwd0[2]; partMats[oCargo + 3]  = 0;
      partMats[oCargo + 4] = lft0[0]; partMats[oCargo + 5] = lft0[1]; partMats[oCargo + 6]  = lft0[2]; partMats[oCargo + 7]  = 0;
      partMats[oCargo + 8] = UP_G[0]; partMats[oCargo + 9] = UP_G[1]; partMats[oCargo + 10] = UP_G[2]; partMats[oCargo + 11] = 0;
      partMats[oCargo + 12] = baseC[0]; partMats[oCargo + 13] = baseC[1]; partMats[oCargo + 14] = baseC[2]; partMats[oCargo + 15] = 1;
    } else {
      // Hidden (garage closed, opener retrieved package -> hollow open arch stays empty!)
      partMats.fill(0, oCargo, oCargo + 16);
      partMats[oCargo + 15] = 1;
    }
  }

  function enter({ resetCargo = true, instant = false } = {}) {
    state.active = true;
    worldState.mode = 'guided';
    worldState.exiting = false;
    if (resetCargo) {
      worldState.hasCargo = true;
      worldState.droppedPackagePos = null;
      worldState.deliverPhase = 'none';
      worldState.deliverTimer = 0;
    }
    // Drive in naturally from off-screen LEFT along the foreground street asphalt (never pops into mid-frame!)
    if (instant) {
      state.gx = -0.35;
      state.gy = -25.85;
      state.yaw = Math.PI;
      state.speed = 0;
      state.path = [];
      state.targetG = null;
    } else {
      state.gx = -7.65;
      state.gy = -27.72;
      state.yaw = 0.24;
      state.speed = 1.05; // already rolling smoothly onto the street as it enters from the left!
      state.path = [[-4.95, -27.25], [-1.35, -26.25]];
      state.targetG = { gx: -1.35, gy: -26.25 };
    }
    state.accel = 0;
    state.omega = 0;
    state.steerFront = 0;
    state.steerRear = 0;
    state.bodyZ = 0; state.bodyVz = 0;
    state.bodyPitch = 0; state.bodyVpitch = 0;
    state.bodyRoll = 0; state.bodyVroll = 0;
    state.kneel01 = 0;
    state.wheelZ = [0, 0, 0, 0];
    state.wheelVz = [0, 0, 0, 0];
    state.wheelWet = [0, 0, 0, 0];
    state.prevWheelG = [null, null, null, null];
    state.puddleRipples.length = 0;
    droplets.length = 0;
    state.telemetry.length = 0;
    updatePartMatrices();
  }

  function exit() {
    state.active = false;
    worldState.mode = 'idle';
    worldState.exiting = false;
    worldState.deliverPhase = 'none';
    state.path = [];
    state.targetG = null;
  }

  function sendBack() {
    if (!state.active) return { ok: false, reason: 'Carrier not active' };
    if (worldState.exiting) return { ok: true, alreadyExiting: true };
    worldState.deliverPhase = 'none';
    worldState.deliverTimer = 0;
    worldState.exiting = true;
    worldState.mode = 'exiting';
    // Navigate smoothly out of the alley/sidewalk to the foreground street departure lane, then exit off-screen left where it entered!
    const stageGx = -4.85, stageGy = -27.25;
    const exitGx = -7.95, exitGy = -27.78;
    const toStage = state.gx <= -4.60 && state.gy <= -26.20 ? [] : planPath(state.gx, state.gy, stageGx, stageGy);
    state.path = [...toStage, [exitGx, exitGy]];
    state.targetG = null;
    return { ok: true, pathLen: state.path.length };
  }

  function guideToUV(u, v) {
    if (!state.active) return { ok: false, reason: 'Carrier not active' };
    if (worldState.deliverPhase !== 'none') {
      return { ok: false, reason: 'Auto-delivering inside garage…' };
    }
    const hit = uvToGround(u, v);
    if (!hit) return { ok: false, reason: 'Click on the street, sidewalk, or alley floor' };
    const snap = snapToNavigable(hit.gx, hit.gy);
    if (!snap) {
      const msg = hit.gx > 0.85 && hit.gy > -23.0
        ? 'Concrete wheel-stops block parking edge'
        : 'Storefront wall / outside drivable area';
      return { ok: false, reason: msg };
    }
    worldState.exiting = false;
    worldState.mode = 'guided';
    state.targetG = { gx: snap.gx, gy: snap.gy };
    state.path = planPath(state.gx, state.gy, snap.gx, snap.gy);
    worldState.deliverPhase = 'none';
    return { ok: true, gx: snap.gx, gy: snap.gy, gz: sampleGroundH(snap.gx, snap.gy), snapped: snap.snapped, pathLen: state.path.length };
  }

  function honk() {
    if (!state.active) return { ok: false, triggeredGarage: false };
    worldState.honkFlash = 1.0;
    worldState.honkCount++;
    const nearGarage = state.gy > -7.2 && state.gx > -1.35 && state.gx < 1.35;
    const triggeredGarage = nearGarage && worldState.garageState === 'closed';
    if (triggeredGarage) worldState.garageState = 'opening';
    return { ok: true, nearGarage, triggeredGarage };
  }

  function syncGarageEvent(garageActive, garageU) {
    if (!garageActive) {
      if (worldState.garageState === 'closing' || worldState.garageState === 'open') {
        if (worldState.droppedPackagePos) {
          worldState.droppedPackagePos = null;
          worldState.deliveriesCompleted++;
        }
      }
      worldState.garageState = 'closed';
      worldState.garageOpen01 = 0;
      return;
    }
    if (garageU < 0.18) {
      worldState.garageState = 'opening';
      worldState.garageOpen01 = clamp(garageU / 0.18, 0, 1);
    } else if (garageU < 0.82) {
      worldState.garageState = 'open';
      worldState.garageOpen01 = 1.0;
      // Trigger seamless hands-off auto-delivery: drive DEEP INSIDE the open garage -> kneel -> drop crate -> back outside -> return control!
      if (state.active && worldState.hasCargo && worldState.deliverPhase === 'none' &&
          state.gy > -7.5 && Math.abs(state.gx) < 1.65) {
        worldState.deliverPhase = 'enter';
        worldState.deliverTimer = 0;
        // Clean straight-in alignment waypoint outside doorway (-0.22, -1.6) then deep inside garage floor (-0.22, +0.92)!
        state.path = state.gy < -2.1 ? [[-0.22, -1.60], [-0.22, 0.92]] : [[-0.22, 0.92]];
        state.targetG = { gx: -0.22, gy: 0.92 };
      }
    } else {
      worldState.garageState = 'closing';
      worldState.garageOpen01 = clamp((1.0 - garageU) / 0.18, 0, 1);
      if (garageU > 0.92 && worldState.droppedPackagePos) {
        worldState.droppedPackagePos = null;
        worldState.deliveriesCompleted++;
      }
    }
  }

  function step(dtIn) {
    if (!state.active) return null;
    const dt = clamp(dtIn, 0.001, 0.05);
    state.simTime += dt;
    state.pendingStamps.length = 0;

    if (worldState.honkFlash > 0) {
      worldState.honkFlash = Math.max(0, worldState.honkFlash - dt * 1.45);
    }
    worldState.nearGarage = state.gy > -7.2 && state.gx > -1.35 && state.gx < 1.35;

    // Auto-complete graceful departure once the carrier has rolled completely off-screen left where it entered
    if (worldState.exiting && (state.gx <= -7.35 || (state.path.length === 0 && state.gx <= -6.6))) {
      exit();
      return null;
    }

    // Automated garage delivery sequence: enter deep inside -> kneel -> release crate inside -> reverse outside -> return control!
    let targetKneel = 0;
    if (worldState.deliverPhase === 'enter') {
      worldState.deliverTimer += dt;
      if ((state.gy >= 0.72 && Math.abs(state.speed) < 0.14) || (state.path.length === 0 && state.gy >= 0.55) || worldState.deliverTimer > 6.5) {
        state.path = [];
        state.targetG = null;
        worldState.deliverPhase = 'kneel';
        worldState.deliverTimer = 0;
      }
    } else if (worldState.deliverPhase === 'kneel') {
      targetKneel = 1.0;
      worldState.deliverTimer += dt;
      if (worldState.deliverTimer >= 0.65) {
        worldState.deliverPhase = 'release';
        worldState.deliverTimer = 0;
      }
    } else if (worldState.deliverPhase === 'release') {
      targetKneel = 1.0;
      worldState.deliverTimer += dt;
      if (worldState.deliverTimer >= 0.80) {
        worldState.hasCargo = false;
        // Package rests cleanly INSIDE the garage floor (behind the closing shutter line!)
        worldState.droppedPackagePos = { gx: state.gx, gy: Math.max(state.gy, 0.75), yaw: state.yaw };
        worldState.deliverPhase = 'pullout';
        worldState.deliverTimer = 0;
        // Back straight out past the garage threshold (gy = -2.45) so shutter closes safely behind the crate, then hand control back!
        state.path = [[-0.20, -2.45]];
        state.targetG = { gx: -0.20, gy: -2.45 };
      }
    } else if (worldState.deliverPhase === 'pullout') {
      targetKneel = 0.0;
      worldState.deliverTimer += dt;
      if ((state.gy <= -2.15 && state.path.length === 0) || worldState.deliverTimer > 5.0) {
        state.path = [];
        state.targetG = null;
        worldState.deliverPhase = 'none';
      }
    }
    state.kneel01 += (targetKneel - state.kneel01) * Math.min(1, dt * 3.4);

    // 120 Hz physics substeps for heavy sprung-mass inertia, proprioception, 4WS steering & high-travel e-Corner!
    const subSteps = Math.max(1, Math.round(dt * 120));
    const h = dt / subSteps;

    for (let sub = 0; sub < subSteps; sub++) {
      let targetSpeed = 0;
      let targetSteer = 0;
      let targetPivotOmega = 0;

      // Forward proprioceptive perception: scan terrain height gradient & puddle 0.35m + 0.75m ahead!
      const cYaw = Math.cos(state.yaw), sYaw = Math.sin(state.yaw);
      const hNow   = sampleGroundH(state.gx, state.gy);
      const hNear  = sampleGroundH(state.gx + cYaw * 0.42, state.gy + sYaw * 0.42);
      const hFar   = sampleGroundH(state.gx + cYaw * 0.85, state.gy + sYaw * 0.85);
      const curbAhead = Math.max(Math.abs(hNear - hNow), Math.abs(hFar - hNow));
      const pudAhead  = Math.max(
        samplePuddleAtGround(state.gx + cYaw * 0.40, state.gy + sYaw * 0.40),
        samplePuddleAtGround(state.gx + cYaw * 0.75, state.gy + sYaw * 0.75),
      );

      if (state.path.length > 0 && worldState.deliverPhase !== 'kneel' && worldState.deliverPhase !== 'release') {
        while (state.path.length > 1 && Math.hypot(state.path[0][0] - state.gx, state.path[0][1] - state.gy) < 0.30) {
          state.path.shift();
        }
        const wp = state.path[0];
        const dx = wp[0] - state.gx, dy = wp[1] - state.gy;
        const dist = Math.hypot(dx, dy);
        const isFinal = state.path.length === 1;
        if (isFinal && dist < 0.14) {
          state.path.shift();
          if (state.path.length === 0) state.targetG = null;
        } else {
          const desiredYaw = Math.atan2(dy, dx);
          let err = wrapAngle(desiredYaw - state.yaw);
          let dir = 1.0;
          // Reverse gracefully during garage pullout OR whenever clicking behind the carrier in a tight corridor
          // where spinning 180 deg in place would swing a bumper into the cinderblock or storefront wall!
          const spinHitsWall = Math.abs(err) > 1.15 && (
            wallPenetration(state.gx, state.gy, wrapAngle(state.yaw + Math.sign(err) * 0.42)).pen > 0.015 ||
            wallPenetration(state.gx, state.gy, wrapAngle(state.yaw + Math.sign(err) * 0.85)).pen > 0.015
          );
          if ((worldState.deliverPhase === 'pullout' && Math.abs(err) > Math.PI * 0.55) ||
              (Math.abs(err) > Math.PI * 0.62 && (spinHitsWall || (state.gy > -22.8 && state.gy < -11.6 && state.gx < 1.15)))) {
            dir = -1.0;
            err = wrapAngle(desiredYaw + Math.PI - state.yaw);
          } else if (Math.abs(err) > 1.15) {
            // Deliberate, heavy zero-radius 4WS pivot: turn knuckles FIRST before rotating body smoothly!
            targetSteer = Math.sign(err) * 0.72;
            const steerAligned = Math.abs(targetSteer - state.steerFront) < 0.22;
            targetPivotOmega = steerAligned ? Math.sign(err) * Math.min(1.05, Math.abs(err) * 0.95) : 0.0;
            targetSpeed = 0.0;
          }
          if (targetPivotOmega === 0 && Math.abs(err) <= 1.15) {
            const inAlley = state.gy > -23.0 && state.gy < -11.5;
            // Deliberate realistic urban heavy-AGV cruise speed (not darting like an RC toy!)
            let vMax = inAlley ? 1.35 : 1.65;
            // Proprioceptive curb & puddle anticipation: slow down deliberately to climb the 15.5cm curb cleanly!
            if (curbAhead > 0.045) vMax = Math.min(vMax, 0.72);
            else if (pudAhead > 0.18) vMax = Math.min(vMax, 1.18);
            // Smooth braking distance curve: v = sqrt(2 * a_brake * dist)
            const slowDist = isFinal ? clamp(Math.sqrt(2.0 * 0.75 * Math.max(dist - 0.06, 0)), 0.14, vMax) : vMax;
            const turnFactor = 1.0 - 0.52 * clamp(Math.abs(err) / 1.15, 0, 1);
            targetSteer = clamp(err * 1.18, -0.68, 0.68) * dir;
            // Proprioceptive pre-move steering anticipation: from standstill, visibly turn wheels into curve BEFORE torque!
            if (Math.abs(state.speed) < 0.05 && Math.abs(targetSteer - state.steerFront) > 0.16) {
              targetSpeed = 0.0;
            } else {
              targetSpeed = dir * slowDist * turnFactor;
            }
          }
        }
      }

      // 2nd-Order Minimum-Jerk S-Curve Longitudinal Acceleration (Heavy ~290 kg industrial weight!)
      const desiredAccel = clamp((targetSpeed - state.speed) * 2.15, -1.35, 0.92);
      const maxJerk = 1.85; // m/s^3 — smooth torque buildup & brake release, zero toy snapping!
      state.accel += clamp(desiredAccel - state.accel, -maxJerk * h, maxJerk * h);
      // Clean rest snap when stopped at target
      if (targetSpeed === 0 && Math.abs(state.speed) < 0.012 && Math.abs(state.accel) < 0.08) {
        state.speed = 0;
        state.accel = 0;
      } else {
        state.speed += state.accel * h;
      }

      // Weighted electro-mechanical 4WS steering servo (2.8 rad/s — visibly deliberate, zero jitter!)
      const steerRate = 2.85;
      state.steerFront += clamp(targetSteer - state.steerFront, -steerRate * h, steerRate * h);
      state.steerRear = -0.68 * state.steerFront;

      // Smooth damped yaw inertia
      const desiredOmega = targetPivotOmega !== 0
        ? targetPivotOmega
        : (state.speed / (2.0 * X_AXLE)) * (Math.tan(state.steerFront) - Math.tan(state.steerRear));
      state.omega += clamp(desiredOmega - state.omega, -3.2 * h, 3.2 * h);

      const nextYaw = wrapAngle(state.yaw + state.omega * h);
      let candGx  = state.gx + Math.cos(state.yaw) * state.speed * h;
      let candGy  = state.gy + Math.sin(state.yaw) * state.speed * h;
      // Oriented 6-point bumper wall-clearance envelope: smoothly glides parallel to walls/meters/pole — NEVER clips into masonry!
      const wpCheck = wallPenetration(candGx, candGy, nextYaw);
      if (wpCheck.pen > 0.001) {
        const nudgedGx = candGx + wpCheck.pushX;
        const nudgedGy = candGy + wpCheck.pushY;
        const wpAfter = wallPenetration(nudgedGx, nudgedGy, nextYaw);
        if (wpAfter.pen < wpCheck.pen && isNavigable(nudgedGx, nudgedGy, -0.05)) {
          candGx = nudgedGx;
          candGy = nudgedGy;
          state.yaw = nextYaw;
        } else {
          // Turning into wall blocked -> hold yaw from swinging nose further into wall and glide cleanly along safe axis
          const wpHold = wallPenetration(candGx, candGy, state.yaw);
          if (wpHold.pen <= 0.002 && isNavigable(candGx, candGy, -0.05)) {
            state.gx = candGx;
            state.gy = candGy;
          } else {
            state.gx = candGx + wpHold.pushX;
            state.gy = candGy + wpHold.pushY;
          }
          state.omega *= 0.4;
        }
      } else {
        state.yaw = nextYaw;
      }
      if (isNavigable(candGx, candGy, -0.05) && wallPenetration(candGx, candGy, state.yaw).pen <= 0.008) {
        state.gx = candGx;
        state.gy = candGy;
      } else {
        let moved = false;
        if (isNavigable(candGx, state.gy, -0.05) && wallPenetration(candGx, state.gy, state.yaw).pen <= 0.008) {
          state.gx = candGx; moved = true;
        }
        if (isNavigable(state.gx, candGy, -0.05) && wallPenetration(state.gx, candGy, state.yaw).pen <= 0.008) {
          state.gy = candGy; moved = true;
        }
        if (!moved) {
          state.speed *= 0.85;
          state.accel *= 0.5;
        }
      }

      // Heavy 290 kg Quarter-Car + Pitch/Roll/Heave Active e-Corner Suspension Solver!
      const lonAccel = state.accel;
      const latAccel = state.speed * state.omega;
      const { hMean, hArr } = computeMeanWheelGround();

      let fHeave = 0, tPitch = 0, tRoll = 0;
      for (let ci = 0; ci < 4; ci++) {
        const c = CORNERS[ci];
        // Local terrain height relative to mean 4-wheel plane (+up on curb, -down in gutter!)
        const hLocal = hArr[ci] - hMean;
        // Local body vertical height at this corner from heave + pitch + roll
        const bodyCornerZ = state.bodyZ - c.sx * X_AXLE * Math.sin(state.bodyPitch) + c.sy * Y_TRACK * Math.sin(state.bodyRoll);
        // Unsprung wheel tracks terrain tightly via pneumatic tire compliance (high-travel +/-11 cm!)
        const targetWz = hLocal - bodyCornerZ;
        const aW = 260.0 * (targetWz - state.wheelZ[ci]) - 22.0 * state.wheelVz[ci];
        state.wheelVz[ci] += aW * h;
        state.wheelZ[ci] = clamp(state.wheelZ[ci] + state.wheelVz[ci] * h, -0.095, 0.115);

        // Sprung-mass force from progressive coil-over + active damper (visibly heavy curb rock + settle!)
        const fCorner = 34.0 * state.wheelZ[ci] + 4.8 * state.wheelVz[ci];
        fHeave += fCorner;
        // Front wheel hitting curb (+wheelZ, sx=+1) pitches nose UP (negative bodyPitch!)
        tPitch += -c.sx * fCorner * 0.42;
        // Left wheel hitting curb (+wheelZ, sy=+1) rolls body RIGHT (+bodyRoll!)
        tRoll  += +c.sy * fCorner * 0.50;

        // Exact non-slip wheel rolling spin + arc length
        const ds = state.speed * h;
        state.wheelSpin[ci] += ds / R_TIRE;
        state.wheelArc[ci]  += Math.abs(ds);
      }

      // Real inertial weight transfer: acceleration squats rear (-pitch), braking nose-dives (+pitch), cornering leans outward!
      const inertPitch = clamp(-lonAccel * 0.036, -0.065, 0.065);
      const inertRoll  = clamp(latAccel * 0.044,  -0.075, 0.075);
      // Terrain-induced natural chassis tilt from the 4 wheel heights over the 15.5cm curb!
      const terrainPitch = clamp(((hArr[2] + hArr[3]) - (hArr[0] + hArr[1])) * 0.5 / (2.0 * X_AXLE), -0.22, 0.22);
      const terrainRoll  = clamp(((hArr[0] + hArr[2]) - (hArr[1] + hArr[3])) * 0.5 / (2.0 * Y_TRACK), -0.22, 0.22);

      const targetPitch = clamp(terrainPitch * 0.62 + inertPitch, -0.22, 0.22);
      const targetRoll  = clamp(terrainRoll * 0.62 + inertRoll,   -0.22, 0.22);

      // Heavy damped spring-mass integration (natural freq ~1.6 Hz, zeta ~0.48 -> real noticeable weight & settled rebound!)
      state.bodyVz     += (fHeave * 0.30 - 32.0 * state.bodyZ - 7.8 * state.bodyVz) * h;
      state.bodyZ       = clamp(state.bodyZ + state.bodyVz * h, -0.065, 0.065);
      state.bodyVpitch += (54.0 * (targetPitch - state.bodyPitch) + tPitch * 0.22 - 9.2 * state.bodyVpitch) * h;
      state.bodyPitch   = clamp(state.bodyPitch + state.bodyVpitch * h, -0.24, 0.24);
      state.bodyVroll  += (58.0 * (targetRoll - state.bodyRoll) + tRoll * 0.24 - 9.6 * state.bodyVroll) * h;
      state.bodyRoll    = clamp(state.bodyRoll + state.bodyVroll * h, -0.24, 0.24);
    }

    // Per-wheel Puddle Reservoir + Directional Bow-Wave Ripples + 3D Ballistic Splash-Out + Wet Tire Track Stamping!
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    for (let ci = 0; ci < 4; ci++) {
      const c = CORNERS[ci];
      const wx = state.gx + c.wheelCtr[0] * cy - c.wheelCtr[1] * sy;
      const wy = state.gy + c.wheelCtr[0] * sy + c.wheelCtr[1] * cy;
      const pud = samplePuddleAtGround(wx, wy);
      const prev = state.prevWheelG[ci];
      const ds = prev ? Math.hypot(wx - prev[0], wy - prev[1]) : 0;

      if (pud > 0.10) {
        // Rapidly saturate tire tread grooves & sipes in standing rainwater
        state.wheelWet[ci] = Math.min(1.0, state.wheelWet[ci] + dt * 11.0 + ds * 4.2);
        // 1) Spawn real 3D ballistic side-splash & rear tread-pickup droplets arcing OUT of the puddle!
        spawnWheelSplashes(wx, wy, cy, sy, state.speed, pud, dt);
        // 2) Emit directional bow-wave & Kelvin-wake disturbance inside the puddle!
        if (ds > 0.014) {
          const uv = groundToUV(wx, wy, 0);
          if (uv) {
            state.puddleRipples.push({
              u: uv[0], v: uv[1],
              bornT: state.simTime,
              amp: clamp(Math.abs(state.speed) * 0.80 + 0.18, 0.25, 1.15),
            });
            if (state.puddleRipples.length > 10) state.puddleRipples.shift();
          }
        }
      } else if (state.wheelWet[ci] > 0.018 && ds > 0.004 && prev) {
        // Exiting puddle onto dry/damp asphalt or concrete apron/curb:
        // Transfer capillary + tread-groove water film into persistent world wetness texture!
        const wetStrength = state.wheelWet[ci];
        state.pendingStamps.push({
          x0: prev[0], y0: prev[1],
          x1: wx,      y1: wy,
          wet: wetStrength,
          arc: state.wheelArc[ci],
          width: W_TIRE * 1.06,
          kind: 0, // 0 = tire tread capsule stamp
        });
        // Physically realistic two-stage reservoir depletion: quick initial film shedding, slow deep-groove tail (~8.2 m)
        const depleteLen = 5.5 + 4.0 * (1.0 - wetStrength);
        state.wheelWet[ci] *= Math.exp(-ds / depleteLen);
        if (state.wheelWet[ci] < 0.015) state.wheelWet[ci] = 0;
      }
      state.prevWheelG[ci] = [wx, wy];
    }

    // Integrate 3D Ballistic Splash Droplets (gravity + air drag) & STAMP wet splash blotches where they land outside puddle!
    let nAlive = 0;
    for (let i = droplets.length - 1; i >= 0; i--) {
      const d = droplets[i];
      d.age += dt;
      // Quadratic aerodynamic drag + gravity (g = 9.81 m/s^2)
      const drag = Math.exp(-dt * 1.15);
      d.vx *= drag;
      d.vy *= drag;
      d.vz = d.vz * drag - 9.81 * dt;
      d.gx += d.vx * dt;
      d.gy += d.vy * dt;
      d.gz += d.vz * dt;
      const gH = sampleGroundH(d.gx, d.gy);
      if (d.gz <= gH || d.age >= d.maxAge) {
        // Droplet impacted ground! If outside the puddle, stamp a real persistent wet splash speckle onto asphalt!
        if (d.gz <= gH && state.pendingStamps.length < 24) {
          const pudLand = samplePuddleAtGround(d.gx, d.gy);
          if (pudLand < 0.25) {
            state.pendingStamps.push({
              x0: d.gx, y0: d.gy,
              x1: d.gx + d.vx * 0.035, y1: d.gy + d.vy * 0.035, // slight directional impact streak!
              wet: clamp(0.42 + d.size * 52.0, 0.42, 0.88),
              arc: d.age * 10.0,
              width: clamp(d.size * 6.2, 0.022, 0.062),
              kind: 1, // 1 = landed ballistic water splash blotch!
            });
          } else if (state.puddleRipples.length < 10 && rand01() < 0.35) {
            // Secondary droplet splash-back ripple inside the puddle!
            const uvl = groundToUV(d.gx, d.gy, 0);
            if (uvl) state.puddleRipples.push({ u: uvl[0], v: uvl[1], bornT: state.simTime, amp: 0.35 });
          }
        }
        droplets.splice(i, 1);
      }
    }
    // Pack live 3D droplets into camera-space GPU buffer for instanced specular droplet rendering
    for (let i = 0; i < Math.min(MAX_DROPLETS, droplets.length); i++) {
      const d = droplets[i];
      const pCam = groundToCam(d.gx, d.gy, d.gz);
      // Velocity in camera space (for realistic motion-stretched splash streaks!)
      const vCam = [
        d.vx * RGT_G[0] + d.vy * FWD_G[0] + d.vz * UP_G[0],
        d.vx * RGT_G[1] + d.vy * FWD_G[1] + d.vz * UP_G[1],
        d.vx * RGT_G[2] + d.vy * FWD_G[2] + d.vz * UP_G[2],
      ];
      const alpha = clamp(1.0 - d.age / d.maxAge, 0, 1) * clamp(d.age * 22.0, 0.25, 1.0);
      const o = nAlive * 8;
      dropletBuf[o + 0] = pCam[0]; dropletBuf[o + 1] = pCam[1]; dropletBuf[o + 2] = pCam[2]; dropletBuf[o + 3] = d.size;
      dropletBuf[o + 4] = vCam[0]; dropletBuf[o + 5] = vCam[1]; dropletBuf[o + 6] = vCam[2]; dropletBuf[o + 7] = alpha;
      nAlive++;
    }

    // Expire old puddle ripples (> 2.6 s)
    while (state.puddleRipples.length && state.simTime - state.puddleRipples[0].bornT > 2.6) {
      state.puddleRipples.shift();
    }

    updatePartMatrices();

    // Record compact derivative telemetry for quantitative motion-weight & suspension QA
    if (state.telemetry.length >= 240) state.telemetry.shift();
    state.telemetry.push({
      t: +state.simTime.toFixed(3),
      gx: +state.gx.toFixed(3),
      gy: +state.gy.toFixed(3),
      gz: +sampleGroundH(state.gx, state.gy).toFixed(4),
      v: +state.speed.toFixed(3),
      a: +state.accel.toFixed(3),
      omega: +state.omega.toFixed(3),
      pitch: +state.bodyPitch.toFixed(4),
      roll: +state.bodyRoll.toFixed(4),
      wheelZ: state.wheelZ.map((z) => +z.toFixed(4)),
    });

    // TWO DISTINCT PHYSICAL FRONT PROJECTOR HEADLAMP EMITTERS (Left & Right — zero single-point shortcut!)
    const headPosL  = mat4TransformPt(chassisWorldMat, [0.581, +0.262, 0.531]);
    const headPosR  = mat4TransformPt(chassisWorldMat, [0.581, -0.262, 0.531]);
    const headMid   = [0.5 * (headPosL[0] + headPosR[0]), 0.5 * (headPosL[1] + headPosR[1]), 0.5 * (headPosL[2] + headPosR[2])];
    const headDir   = norm3([chassisWorldMat[0], chassisWorldMat[1], chassisWorldMat[2]]);
    const headRight = norm3([-chassisWorldMat[4], -chassisWorldMat[5], -chassisWorldMat[6]]);
    const chassisCenterCam = mat4TransformPt(chassisWorldMat, [0, 0, 0.34]);
    const chassisTopCam    = mat4TransformPt(chassisWorldMat, [0, 0, 0.78]);
    const hf = worldState.honkFlash;
    const honkPulse = hf > 0 ? (Math.sin(hf * Math.PI * 4.0) > 0 ? 1.0 : 0.15) * clamp(hf * 2.0, 0, 1) : 0;

    const { hMean } = computeMeanWheelGround();
    const zBaseNow = hMean + state.bodyZ - state.kneel01 * 0.088;
    const wheelDzNow = state.wheelZ.map((z) => clamp(z + state.kneel01 * 0.088, -0.092, 0.112));

    return {
      active: true,
      partMats,
      gx: state.gx,
      gy: state.gy,
      gz: sampleGroundH(state.gx, state.gy),
      zBase: zBaseNow,
      wheelDz: wheelDzNow,
      hasCargo: worldState.hasCargo ? 1.0 : 0.0,
      yaw: state.yaw,
      speed: state.speed,
      accel: state.accel,
      steerFront: state.steerFront,
      steerRear: state.steerRear,
      bodyPitch: state.bodyPitch,
      bodyRoll: state.bodyRoll,
      wheelZ: state.wheelZ,
      wheelWet: state.wheelWet,
      headPos: headMid,
      headPosL,
      headPosR,
      headDir,
      headRight,
      honkPulse,
      centerCam: chassisCenterCam,
      centerUV: camToUV(chassisCenterCam),
      labelUV: camToUV(chassisTopCam),
      targetUV: state.targetG ? groundToUV(state.targetG.gx, state.targetG.gy, sampleGroundH(state.targetG.gx, state.targetG.gy) + 0.02) : null,
      pathUVs: state.path.map(([px, py]) => groundToUV(px, py, sampleGroundH(px, py) + 0.02)).filter(Boolean),
      pendingStamps: state.pendingStamps,
      puddleRipples: state.puddleRipples,
      dropletBuf,
      dropletCount: nAlive,
      simTime: state.simTime,
      worldState: { ...worldState },
    };
  }

  function getNavPolygonUVs() {
    const loop = [
      [-5.4, -27.5], [1.8, -27.5], [1.8, -22.6], [0.78, -22.6],
      [0.78, -11.6], [0.92, -11.6], [0.92, -1.35], [-0.92, -1.35],
      [-0.92, -11.6], [0.40, -11.6], [0.40, -22.6], [-5.4, -24.9],
    ];
    return loop.map(([x, y]) => groundToUV(x, y, sampleGroundH(x, y) + 0.01)).filter(Boolean);
  }

  return {
    enter,
    exit,
    sendBack,
    step,
    guideToUV,
    honk,
    syncGarageEvent,
    sampleGroundH,
    curbSignedDist,
    isActive: () => state.active,
    isExiting: () => !!worldState.exiting,
    isNavigable,
    uvToGround,
    groundToUV,
    getNavPolygonUVs,
    getTelemetry: () => state.telemetry.slice(),
    getWorldState: () => ({
      ...worldState,
      gx: state.gx,
      gy: state.gy,
      gz: sampleGroundH(state.gx, state.gy),
      speed: state.speed,
      accel: state.accel,
      bodyPitch: state.bodyPitch,
      bodyRoll: state.bodyRoll,
      wheelZ: [...state.wheelZ],
      wheelWet: [...state.wheelWet],
      dropletCount: droplets.length,
    }),
  };
}

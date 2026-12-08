// =============================================================================
// Scene 03 — 120 Hz Real-Time Coupled Biomechanical Driver Engine
//   - Spring-damped 3-DOF Pelvis + Spine Inertial Suspension (bumps, braking, roll)
//   - Vestibulo-Collic (VCR) + Vestibulo-Ocular (VOR) Eye-Leads-Head Gaze Physics
//   - Exact 2-Bone Analytical Arm IK Anchored to Live Rotating Steering Wheel
//     with Smooth Hand-Over-Hand Re-Grip + Finger Grip Flexion + Pedal Foot IK!
// =============================================================================

function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function mul3(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function len3(a) { return Math.hypot(a[0], a[1], a[2]); }
function norm3(a) { const l = len3(a); return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : [1, 0, 0]; }
function clamp(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }

function expSO3(w) {
  const th = len3(w);
  if (th < 1e-12) return [1, -w[2], w[1], w[2], 1, -w[0], -w[1], w[0], 1];
  const kx = w[0] / th, ky = w[1] / th, kz = w[2] / th;
  const s = Math.sin(th), c = 1 - Math.cos(th);
  return [
    1 - c * (ky * ky + kz * kz), -s * kz + c * kx * ky, s * ky + c * kx * kz,
    s * kz + c * kx * ky, 1 - c * (kx * kx + kz * kz), -s * kx + c * ky * kz,
    -s * ky + c * kx * kz, s * kx + c * ky * kz, 1 - c * (kx * kx + ky * ky),
  ];
}
function mulR3v(R, v) {
  return [
    R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
    R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
    R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
  ];
}
function mulR3Tv(R, v) {
  return [
    R[0] * v[0] + R[3] * v[1] + R[6] * v[2],
    R[1] * v[0] + R[4] * v[1] + R[7] * v[2],
    R[2] * v[0] + R[5] * v[1] + R[8] * v[2],
  ];
}
function mulR3(A, B) {
  const o = new Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      o[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
    }
  }
  return o;
}
function rotDiffR3(u0, u1) {
  const a = norm3(u0), b = norm3(u1);
  const d = clamp(dot3(a, b), -1, 1);
  if (d > 0.999999) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (d < -0.999999) {
    const ortho = Math.abs(a[0]) < 0.8 ? norm3(cross3(a, [1, 0, 0])) : norm3(cross3(a, [0, 1, 0]));
    return expSO3(mul3(ortho, Math.PI));
  }
  const ax = norm3(cross3(a, b));
  return expSO3(mul3(ax, Math.acos(d)));
}
function mat4FromR3t(R, t) {
  return new Float32Array([
    R[0], R[3], R[6], 0,
    R[1], R[4], R[7], 0,
    R[2], R[5], R[8], 0,
    t[0], t[1], t[2], 1,
  ]);
}
function mat4Mul(A, B, out) {
  const o = out || new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = B[c * 4], b1 = B[c * 4 + 1], b2 = B[c * 4 + 2], b3 = B[c * 4 + 3];
    o[c * 4 + 0] = A[0] * b0 + A[4] * b1 + A[8]  * b2 + A[12] * b3;
    o[c * 4 + 1] = A[1] * b0 + A[5] * b1 + A[9]  * b2 + A[13] * b3;
    o[c * 4 + 2] = A[2] * b0 + A[6] * b1 + A[10] * b2 + A[14] * b3;
    o[c * 4 + 3] = A[3] * b0 + A[7] * b1 + A[11] * b2 + A[15] * b3;
  }
  return o;
}
function rotEulerZYX(yaw, pitch, roll) {
  // +yaw around Z (left), +pitch around Y (nod down), +roll around X (lean right)
  return mulR3(expSO3([0, 0, yaw]), mulR3(expSO3([0, pitch, 0]), expSO3([roll, 0, 0])));
}

// Analytical 2-Bone IK with C-infinity soft extension cushion (exact Holden / human_physics.py recipe!)
function solveTwoBoneIK(root, tgt, poleDir, L1, L2) {
  const dVec = sub3(tgt, root);
  let dist = len3(dVec);
  const maxR = (L1 + L2) * 0.992;
  const minR = Math.abs(L1 - L2) + 0.04;
  const soft = maxR * 0.96;
  if (dist > soft) {
    const span = maxR - soft;
    dist = soft + span * (1 - Math.exp(-(dist - soft) / Math.max(span, 1e-4)));
  }
  dist = clamp(dist, minR, maxR);
  const u = norm3(dVec);
  const endOut = add3(root, mul3(u, dist));
  const cosA = clamp((L1 * L1 + dist * dist - L2 * L2) / Math.max(2 * L1 * dist, 1e-6), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  let bend = sub3(poleDir, mul3(u, dot3(poleDir, u)));
  if (len3(bend) < 1e-4) bend = sub3([0, 0, -1], mul3(u, -u[2]));
  bend = norm3(bend);
  const midOut = add3(add3(root, mul3(u, L1 * cosA)), mul3(bend, L1 * sinA));
  return { mid: midOut, end: endOut };
}

// Build exact twist-free limb segment rotation aligning bind bone vector `vBind` -> posed `vPose`,
// with secondary normal alignment to avoid forearm/upperarm candy-wrapper twist!
function alignLimbR3(vBind, refBind, vPose, refPose) {
  const R0 = rotDiffR3(vBind, vPose);
  const aPose = norm3(vPose);
  let r0 = mulR3v(R0, refBind);
  r0 = sub3(r0, mul3(aPose, dot3(r0, aPose)));
  let r1 = sub3(refPose, mul3(aPose, dot3(refPose, aPose)));
  if (len3(r0) < 1e-5 || len3(r1) < 1e-5) return R0;
  r0 = norm3(r0); r1 = norm3(r1);
  const ang = Math.atan2(dot3(aPose, cross3(r0, r1)), clamp(dot3(r0, r1), -1, 1));
  return mulR3(expSO3(mul3(aPose, ang)), R0);
}

// 2nd-order damped spring integrator
function stepSpring(st, tgt, fnHz, zeta, dt, lo, hi) {
  const wn = 2 * Math.PI * fnHz;
  const a = wn * wn * (tgt - st.x) - 2 * zeta * wn * st.v;
  st.v += a * dt;
  st.x += st.v * dt;
  if (st.x < lo) { st.x = lo; if (st.v < 0) st.v *= -0.15; }
  if (st.x > hi) { st.x = hi; if (st.v > 0) st.v *= -0.15; }
  return st.x;
}

export function createDriverController({ driverRig, jeepRig }) {
  const N_BONES = driverRig.bones.length; // 26
  const rp = driverRig.rest_pos;
  const lm = driverRig.landmarks;
  const p0 = driverRig.bones.map(bn => rp[bn]);

  // Exact RHD Micro-Jeep cabin steering wheel & driver seat geometry
  const swSpec = jeepRig.steering_wheel || { center: [0.17, -0.32, 1.17], axis: [-0.882, 0.0, 0.471], radius: 0.16 };
  const SW_C = swSpec.center;
  const SW_N = norm3(swSpec.axis);
  const SW_U = [0, 1, 0]; // 9 o'clock (+Y left)
  const SW_V = norm3(cross3(SW_N, SW_U)); // 6 o'clock (down-back)
  const SW_R = swSpec.radius || 0.16;

  // Seated pelvis base in RHD bucket seat (-0.14, -0.32, 0.70 -> eyes at z~1.40, top-of-head at z~1.525 < 1.59 roof!)
  const SEAT_PELVIS = [-0.145, -0.32, 0.705];

  // Bind-space limb vectors (pelvis-local, +X fwd, +Y left, +Z up)
  const vUpL0 = sub3(p0[10], p0[9]);   // left_shoulder -> left_elbow
  const vLoL0 = sub3(p0[11], p0[10]);  // left_elbow -> left_wrist
  const vHdL0 = sub3(p0[12], p0[11]);  // left_wrist -> left_fingers
  const vUpR0 = sub3(p0[15], p0[14]);
  const vLoR0 = sub3(p0[16], p0[15]);
  const vHdR0 = sub3(p0[17], p0[16]);
  const vThL0 = sub3(p0[19], p0[18]);
  const vShL0 = sub3(p0[20], p0[19]);
  const vThR0 = sub3(p0[23], p0[22]);
  const vShR0 = sub3(p0[24], p0[23]);

  const boneMatsF32 = new Float32Array(N_BONES * 16);
  const prevBoneMatsF32 = new Float32Array(N_BONES * 16);
  let initialized = false;

  // Live Biomechanical Spring States
  const spPelvZ   = { x: 0, v: 0 };
  const spTorP    = { x: -0.11, v: 0 }; // slight natural -6.3 deg seat backrest recline
  const spTorR    = { x: 0, v: 0 };
  const spTorY    = { x: 0, v: 0 };
  const spHeadY   = { x: 0, v: 0 };
  const spHeadP   = { x: 0.04, v: 0 };
  const spHeadR   = { x: 0, v: 0 };
  let eyeYaw = 0, eyePitch = 0;
  let simT = 0, saccadeTimer = 1.6, saccadeBiasY = 0, saccadeBiasP = 0;
  let prevComVel = null;
  let smoothedALoc = [0, 0, 0];
  let wheelAng = 0;
  let lastGazeState = "ROAD";

  function reset() {
    spPelvZ.x = 0; spPelvZ.v = 0;
    spTorP.x = -0.11; spTorP.v = 0;
    spTorR.x = 0; spTorR.v = 0;
    spTorY.x = 0; spTorY.v = 0;
    spHeadY.x = 0; spHeadY.v = 0;
    spHeadP.x = 0.04; spHeadP.v = 0;
    spHeadR.x = 0; spHeadR.v = 0;
    eyeYaw = 0; eyePitch = 0;
    prevComVel = null;
    smoothedALoc = [0, 0, 0];
    initialized = false;
  }

  // Computes rim point + hand-over-hand re-grip lift for left (+1) or right (-1) hand!
  function evalWheelGrip(sideSign, swAng) {
    // Classic 9:30 (L) / 2:30 (R) off-road grip: in (SW_U=9 o'clock, SW_V=6 o'clock), 12 o'clock is -SW_V (-pi/2)
    const baseA = sideSign > 0 ? -0.26 : (Math.PI + 0.26);
    const halfSpan = 0.95;
    const raw = swAng;
    const cyc = Math.round(raw / (2 * halfSpan));
    const localA = raw - cyc * (2 * halfSpan);
    const edgeProx = clamp((Math.abs(localA) - 0.80) / 0.15, 0, 1);
    const regripLift = Math.sin(edgeProx * Math.PI) * 0.020;
    const gripTight = 1.0 - 0.45 * Math.sin(edgeProx * Math.PI);
    const ang = baseA + clamp(localA, -0.88, 0.88);
    const radial = add3(mul3(SW_U, Math.cos(ang)), mul3(SW_V, Math.sin(ang)));
    const tangent = add3(mul3(SW_U, -Math.sin(ang)), mul3(SW_V, Math.cos(ang)));
    const rimP = add3(SW_C, mul3(radial, SW_R));
    return { rimP, radial, tangent, regripLift, gripTight };
  }

  function update(dtWall, vState) {
    const dt = clamp(dtWall, 1 / 240, 0.05);
    simT += dt;
    const { Mch, Rch, comVel, rackDy, brakeOn, reverseOn, jW, vjW, mode } = vState;

    // 1. Measure live chassis-local seat specific force & road-bump impulse
    let aLoc = [0, 0, 0];
    if (prevComVel) {
      const aW = [
        clamp((comVel[0] - prevComVel[0]) / dt, -14, 14),
        clamp((comVel[1] - prevComVel[1]) / dt, -14, 14),
        clamp((comVel[2] - prevComVel[2]) / dt, -16, 16),
      ];
      aLoc = mulR3Tv(Rch, aW);
    }
    prevComVel = [comVel[0], comVel[1], comVel[2]];
    const alphaF = 1 - Math.exp(-dt * 18);
    smoothedALoc[0] += (aLoc[0] - smoothedALoc[0]) * alphaF;
    smoothedALoc[1] += (aLoc[1] - smoothedALoc[1]) * alphaF;
    smoothedALoc[2] += (aLoc[2] - smoothedALoc[2]) * alphaF;

    // Gravity projected into chassis-local frame -> exact terrain pitch & roll felt by inner ear!
    const gLoc = mulR3Tv(Rch, [0, 0, -9.81]);
    const chPitch = Math.atan2(-gLoc[0], Math.max(0.5, -gLoc[2])); // + when nose pitched UP
    const chRoll  = Math.atan2(gLoc[1], Math.max(0.5, -gLoc[2]));  // + when rolled RIGHT (-Y down)
    const bumpShock = 0.45 * (vjW[1] || 0) + 0.25 * (vjW[0] || 0) + 0.20 * (vjW[3] || 0) + 0.10 * (vjW[2] || 0);
    const jBounce   = 0.42 * (jW[1]  || 0) + 0.22 * (jW[0]  || 0) + 0.24 * (jW[3]  || 0) + 0.12 * (jW[2]  || 0);

    // 2. Coupled 3-DOF Pelvis + Spine Inertial Suspension
    const tgtPelvZ = clamp(-smoothedALoc[2] * 0.0055 + bumpShock * 0.042 + jBounce * 0.22, -0.028, 0.028);
    const pelvDz = stepSpring(spPelvZ, tgtPelvZ, 4.1, 0.52, dt, -0.030, 0.030);

    // Braking pitches torso forward (+pitch), throttle presses into seat backrest (-pitch)
    const breath = Math.sin(simT * 1.52) * 0.012;
    const tgtTorP = -0.11 + clamp(-smoothedALoc[0] * 0.028 + brakeOn * 0.055 - chPitch * 0.25, -0.12, 0.18) + breath;
    const tgtTorR = clamp(smoothedALoc[1] * 0.032 - chRoll * 0.42, -0.22, 0.22);
    const tgtTorY = reverseOn > 0.5 ? -0.34 : clamp((rackDy / 0.058) * 0.10, -0.14, 0.14);

    const torP = stepSpring(spTorP, tgtTorP, 3.1, 0.55, dt, -0.24, 0.24);
    const torR = stepSpring(spTorR, tgtTorR, 3.0, 0.54, dt, -0.26, 0.26);
    const torY = stepSpring(spTorY, tgtTorY, 2.5, 0.64, dt, -0.42, 0.42);

    // 3. Hand-Eye Active Gaze + Vestibulo-Collic (VCR) & Vestibulo-Ocular (VOR) Stabilization!
    saccadeTimer -= dt;
    if (saccadeTimer <= 0) {
      saccadeTimer = 1.4 + 2.2 * (0.5 + 0.5 * Math.sin(simT * 3.71));
      const h = Math.sin(simT * 12.9898) * 43758.5453;
      const r1 = h - Math.floor(h);
      const r2 = (h * 1.37) - Math.floor(h * 1.37);
      saccadeBiasY = (r1 - 0.5) * 0.24;
      saccadeBiasP = (r2 - 0.5) * 0.09;
    }

    const spd = Math.hypot(comVel[0], comVel[1]);
    const steerNorm = clamp(rackDy / 0.058, -1, 1);
    let gazeTgtYaw = 0, gazeTgtPitch = 0.05;
    if (reverseOn > 0.5) {
      // Checking over right/left shoulder while reversing behind cottage!
      gazeTgtYaw = -0.82; // Glance sharply right/rearward through right-side & rear glass!
      gazeTgtPitch = 0.02;
      lastGazeState = "REV-CHECK";
    } else if (spd > 0.25 || mode === "flex") {
      // Active driving / flex gaze: eyes & head lead the steering wheel into the turn apex & wet ruts!
      gazeTgtYaw = clamp(steerNorm * 0.48 + saccadeBiasY * 0.55, -0.58, 0.58);
      gazeTgtPitch = 0.07 + saccadeBiasP * 0.45 - clamp(smoothedALoc[2] * 0.025, -0.14, 0.14);
      lastGazeState = Math.abs(steerNorm) > 0.22 ? (steerNorm > 0 ? "APEX-L" : "APEX-R") : "TRACK";
    } else {
      // Parked / idle: relaxed glance toward cottage porch/gable
      gazeTgtYaw = -0.22 + saccadeBiasY * 1.1;
      gazeTgtPitch = 0.03 + saccadeBiasP;
      lastGazeState = "IDLE";
    }

    // Head tracks ~82% of gaze target + 55% VCR horizon roll/pitch counter-stabilization + bump head-nod!
    const vcrPitch = -chPitch * 0.48 - clamp(bumpShock * 0.18 + smoothedALoc[2] * 0.020, -0.18, 0.18);
    const vcrRoll  = -chRoll * 0.58;
    const headY = stepSpring(spHeadY, gazeTgtYaw * 0.80 - torY * 0.65, 4.4, 0.58, dt, -0.78, 0.78);
    const headP = stepSpring(spHeadP, gazeTgtPitch * 0.75 + vcrPitch - torP * 0.45, 4.7, 0.54, dt, -0.34, 0.38);
    const headR = stepSpring(spHeadR, vcrRoll - torR * 0.55, 4.5, 0.56, dt, -0.32, 0.32);

    // Eyes lead head (40 ms human saccade!) AND execute exact VOR residual to stay locked on target during bumps!
    const eyeAlpha = 1 - Math.exp(-dt / 0.045);
    const desEyeY = clamp(gazeTgtYaw - (torY + headY), -0.40, 0.40);
    const desEyeP = clamp(gazeTgtPitch + vcrPitch * 0.6 - (torP + headP), -0.26, 0.26);
    eyeYaw   += (desEyeY - eyeYaw) * eyeAlpha;
    eyePitch += (desEyeP - eyePitch) * eyeAlpha;

    // 4. Forward Kinematics: Pelvis -> Spine1..3 -> Neck -> Head -> Eye L/R
    const p1 = new Array(N_BONES);
    const R1 = new Array(N_BONES);

    p1[0] = [SEAT_PELVIS[0], SEAT_PELVIS[1], SEAT_PELVIS[2] + pelvDz];
    R1[0] = rotEulerZYX(torY * 0.10, -0.04 + torP * 0.12, torR * 0.15);

    const setChild = (bi, pi, dR) => {
      R1[bi] = mulR3(R1[pi], dR);
      p1[bi] = add3(p1[pi], mulR3v(R1[pi], sub3(p0[bi], p0[pi])));
    };
    setChild(1, 0, rotEulerZYX(torY * 0.25, torP * 0.30, torR * 0.28));
    setChild(2, 1, rotEulerZYX(torY * 0.32, torP * 0.34, torR * 0.32));
    setChild(3, 2, rotEulerZYX(torY * 0.33, torP * 0.36 + breath * 0.8, torR * 0.25));
    setChild(4, 3, rotEulerZYX(headY * 0.42, headP * 0.42, headR * 0.42));
    setChild(5, 4, rotEulerZYX(headY * 0.58, headP * 0.58, headR * 0.58));
    // Real articulated 3D eyeballs (VOR + saccades!)
    setChild(6, 5, rotEulerZYX(eyeYaw, eyePitch, 0));
    setChild(7, 5, rotEulerZYX(eyeYaw, eyePitch, 0));

    // 5. Live Steering Wheel Angle + Analytical 2-Bone Arm IK (Locked to Rim -> Absorbs Every Bump!)
    wheelAng = steerNorm * 1.45 * Math.PI;
    const gL = evalWheelGrip(+1, wheelAng);
    const gR = evalWheelGrip(-1, wheelAng);

    // Subtle clavicle protraction/elevation inside spine3 ribcage frame
    const clvLiftL = clamp((gL.rimP[2] - 1.15) * 0.22, -0.06, 0.08) + breath * 0.4;
    const clvLiftR = clamp((gR.rimP[2] - 1.15) * 0.22, -0.06, 0.08) + breath * 0.4;
    setChild(8,  3, rotEulerZYX(0.08, -0.04, -clvLiftL));
    setChild(13, 3, rotEulerZYX(-0.08, -0.04, clvLiftR));

    // Shoulder socket world-chassis positions
    p1[9]  = add3(p1[8],  mulR3v(R1[8],  sub3(p0[9],  p0[8])));
    p1[14] = add3(p1[13], mulR3v(R1[13], sub3(p0[14], p0[13])));

    // Solve exact 2-bone Arm IK for Left & Right arms (relaxed pronated driving grip around 28mm rim!)
    const solveArm = (shIdx, elIdx, wrIdx, fgIdx, vUp0, vLo0, vHd0, L1, L2, grip, sideSign) => {
      const shP = p1[shIdx];
      // Place wrist 6.4 cm behind rim, 3.6 cm outward & 2.6 cm lower so forearm enters naturally from below-behind,
      // knuckles crest smoothly over the front-outer bevel of the 28mm rim, palm pronates ~35 deg downward/inward
      // so the thumb tucks neatly ALONG the inner rim tangent (never poking up above the rim!), and fingers curl
      // tightly around the front of the black steering rim!
      const wristTgt = add3(
        grip.rimP,
        add3(
          mul3(SW_N, 0.056 + grip.regripLift),
          add3(mul3(grip.radial, 0.022), mul3(SW_V, 0.036))
        )
      );
      const pole = norm3([-0.34, sideSign * 0.74, -0.86]);
      const ik = solveTwoBoneIK(shP, wristTgt, pole, L1, L2);
      p1[elIdx] = ik.mid;
      p1[wrIdx] = ik.end;
      const vUp1 = sub3(ik.mid, shP);
      const vLo1 = sub3(ik.end, ik.mid);
      // Knuckles reach cleanly over the front face of the 28mm rim so the 4 fingers wrap snugly around the front!
      const knuckleTgt = add3(
        grip.rimP,
        add3(mul3(grip.radial, 0.004), add3(mul3(SW_N, -0.022), mul3(SW_V, -0.008)))
      );
      const vHd1 = sub3(knuckleTgt, ik.end);

      // Exact PCA-measured bind-space palm normal for this Cartographer hand mesh!
      const palmBind = sideSign > 0 ? norm3([-0.19, -0.92, -0.35]) : norm3([-0.32, 0.92, -0.25]);
      // Snug anatomical grip: palm presses firmly inward & forward onto the 28mm rim, thumb rests flush along inner-top!
      const palmPose = norm3(
        add3(mul3(grip.radial, -0.72), add3(mul3(SW_N, -0.56), mul3(SW_V, 0.40)))
      );

      const refUp0 = [0, 0, -1];
      const refUp1 = sub3(ik.end, ik.mid);
      R1[shIdx] = alignLimbR3(vUp0, refUp0, vUp1, refUp1);
      R1[elIdx] = alignLimbR3(vLo0, palmBind, vLo1, palmPose);
      R1[wrIdx] = alignLimbR3(vHd0, palmBind, vHd1, palmPose);

      // Fingers wrap tightly around the front/inner face of the 28mm steering rim!
      p1[fgIdx] = add3(p1[wrIdx], mulR3v(R1[wrIdx], sub3(p0[fgIdx], p0[wrIdx])));
      const curlAxis = norm3(cross3(vHd1, palmPose));
      R1[fgIdx] = mulR3(expSO3(mul3(curlAxis, 1.65 * grip.gripTight)), R1[wrIdx]);
    };

    solveArm(9,  10, 11, 12, vUpL0, vLoL0, vHdL0, lm.L_upperarm_l, lm.L_forearm_l, gL, +1);
    solveArm(14, 15, 16, 17, vUpR0, vLoR0, vHdR0, lm.L_upperarm_r, lm.L_forearm_r, gR, -1);

    // 6. Seated Legs & Pedal Coupling (right foot shifts dynamically between throttle & brake pedal!)
    const solveLeg = (hIdx, kIdx, aIdx, fIdx, vTh0, vSh0, L1, L2, ankleTgt, sideSign, footPitch) => {
      p1[hIdx] = add3(p1[0], mulR3v(R1[0], sub3(p0[hIdx], p0[0])));
      const pole = norm3([0.85, sideSign * 0.22, 0.55]); // knees point forward & slightly out
      const ik = solveTwoBoneIK(p1[hIdx], ankleTgt, pole, L1, L2);
      p1[kIdx] = ik.mid;
      p1[aIdx] = ik.end;
      const vTh1 = sub3(ik.mid, p1[hIdx]);
      const vSh1 = sub3(ik.end, ik.mid);
      R1[hIdx] = alignLimbR3(vTh0, [1, 0, 0], vTh1, [0, 0, 1]);
      R1[kIdx] = alignLimbR3(vSh0, [1, 0, 0], vSh1, [1, 0, 0]);
      R1[aIdx] = mulR3(R1[kIdx], expSO3([0, footPitch, 0]));
      p1[fIdx] = add3(p1[aIdx], mulR3v(R1[aIdx], sub3(p0[fIdx], p0[aIdx])));
      R1[fIdx] = R1[aIdx];
    };
    const ankL = [0.28, -0.18, 0.56];
    const ankR = [0.31 - brakeOn * 0.04, -0.43 + brakeOn * 0.07, 0.55 + brakeOn * 0.03];
    solveLeg(18, 19, 20, 21, vThL0, vShL0, lm.L_thigh_l, lm.L_shin_l, ankL, +1, -0.20);
    solveLeg(22, 23, 24, 25, vThR0, vShR0, lm.L_thigh_r, lm.L_shin_r, ankR, -1, -0.25 + brakeOn * 0.18);

    // 7. Write Skinning Matrix Palette (`M_world[b] = Mch * T(p1[b]) * R1[b] * T(-p0[b])`)
    if (initialized) prevBoneMatsF32.set(boneMatsF32);
    for (let b = 0; b < N_BONES; b++) {
      const tLoc = sub3(p1[b], mulR3v(R1[b], p0[b]));
      const Mloc = mat4FromR3t(R1[b], tLoc);
      mat4Mul(Mch, Mloc, boneMatsF32.subarray(b * 16, b * 16 + 16));
    }
    if (!initialized) {
      prevBoneMatsF32.set(boneMatsF32);
      initialized = true;
    }
  }

  return {
    boneCount: N_BONES,
    boneMatsF32,
    prevBoneMatsF32,
    update,
    reset,
    getSteerWheelAngle: () => wheelAng,
    getTelemetry: () => `GAZE ${lastGazeState} | sw=${(wheelAng * 180 / Math.PI).toFixed(0)}° | bob=${(spPelvZ.x * 1000).toFixed(0)}mm`,
  };
}

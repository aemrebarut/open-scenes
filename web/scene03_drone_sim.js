// =============================================================================
// Scene 03 — Highland Orb-Recon Drone (W7 + D6/D2)
// 120 Hz 6-DOF Flight Physics + 3D-Prior-Aware Arc-Length Recon Flight Director
// =============================================================================
// Uses real Scene 03 3D priors (terrain DEM, stone cottage/workshop/chimney SDF,
// UK utility pole, 5 foreground Sitka trunks, 5 catenary cable spans, nearby
// opposite-ridge forest trees, and live Micro-Jeep volume) for fluid, stall-free
// autonomous recon flight with true AGL fern downwash skims & overhead cable pass.

export function createHighlandDroneSim({
  rig,
  scale = 1.48,
  sampleGroundZ = null,
  trunks = null,
  pole = null,
  cables = null,
  forestTrees = null,
}) {
  const S = scale;
  const ORB_LOCAL   = rig?.orb_center_local || [0.326, 0.0, -0.071];
  const PIV_ROTOR_T = rig?.parts?.[1]?.pivot || [0.165, 0.0,  0.0052];
  const PIV_ROTOR_B = rig?.parts?.[2]?.pivot || [0.165, 0.0, -0.0078];
  const PIV_OPTIC   = rig?.parts?.[3]?.pivot || [0.338, 0.0,  0.0005];
  const PIV_GIMBAL  = rig?.parts?.[4]?.pivot || [0.326, 0.0, -0.071];

  // Physical airframe constants (calibrated to 3.10 kg co-located heavy-pack coaxial recon UAV)
  // Heavy solid-state battery & coaxial EDF sit directly on the thrust centerline -> rock-solid inner pitch balance!
  const MASS    = 3.10;        // kg (authoritative cinema-grade inertia against Highland gust buffeting)
  const GRAV    = 9.81;        // m/s^2
  const RHO     = 1.225;       // kg/m^3 Highland cool moist air density
  const I_ROLL  = 0.068;       // kg*m^2 (balanced roll inertia for 11.5 rad/s critically damped gyro loop)
  const I_PITCH = 0.115;       // kg*m^2 (centralized fore-aft mass -> crisp pitch authority with zero lag seesaw!)
  const I_YAW   = 0.135;       // kg*m^2

  // Live 3D Scene Priors (populated at init or via setScenePriors)
  let groundSampler = typeof sampleGroundZ === "function" ? sampleGroundZ : null;
  let trunkCaps = [];
  let poleCap = { base: [-1.6453, 11.5974, -4.1908], top: [-1.6028, 11.5974, 1.255], r: 0.12 };
  let cableSegs = [];
  let forestCaps = [];
  let farForestCaps = [];

  function buildCableSegments(list) {
    const out = [];
    if (!Array.isArray(list)) return out;
    const SUBS = 8;
    for (const c of list) {
      if (!c?.p0 || !c?.p1) continue;
      const p0 = c.p0, p1 = c.p1, sag = c.sag_m || 0.0;
      let prev = [p0[0], p0[1], p0[2]];
      for (let i = 1; i <= SUBS; i++) {
        const s = i / SUBS;
        const cur = [
          p0[0] + (p1[0] - p0[0]) * s,
          p0[1] + (p1[1] - p0[1]) * s,
          p0[2] + (p1[2] - p0[2]) * s - 4.0 * sag * s * (1.0 - s),
        ];
        out.push({ a: prev, b: cur, r: (c.radius_m || 0.01) + 0.04, name: c.name || "" });
        prev = cur;
      }
    }
    return out;
  }

  function setScenePriors(priors = {}) {
    if (typeof priors.sampleGroundZ === "function") groundSampler = priors.sampleGroundZ;
    if (Array.isArray(priors.trunks)) {
      trunkCaps = priors.trunks
        .filter(t => t?.base && t?.top)
        .map(t => ({
          base: [t.base[0], t.base[1], t.base[2]],
          top:  [t.top[0],  t.top[1],  t.top[2]],
          r: Math.max(t.r_base || 0.25, t.r_top || 0.20),
        }));
    }
    if (priors.pole?.base && priors.pole?.top) {
      poleCap = {
        base: [priors.pole.base[0], priors.pole.base[1], priors.pole.base[2]],
        top:  [priors.pole.top[0],  priors.pole.top[1],  priors.pole.top[2]],
        r: Math.max(priors.pole.r_base || 0.10, 0.12),
      };
    }
    if (Array.isArray(priors.cables)) {
      cableSegs = buildCableSegments(priors.cables);
    }
    if (Array.isArray(priors.forestTrees)) {
      const toCap = (t) => {
        const h = t.height || 8.0;
        const ws = t.wScale || 1.0;
        const crownR = Math.min(2.6, Math.max(0.75, h * 0.14 * ws));
        return {
          x: t.pos[0], y: t.pos[1], z0: t.pos[2], z1: t.pos[2] + h,
          rTrunk: 0.35, rCrown: crownR,
        };
      };
      // Near trees for fast 120 Hz flight collision checks (x in [-15, 25], y in [3, 34])
      forestCaps = priors.forestTrees
        .filter(t => t?.pos && t.pos[0] >= -15 && t.pos[0] <= 25 && t.pos[1] >= 3 && t.pos[1] <= 34)
        .map(toCap);
      // Full valley & opposite-ridge forest for click raycasting OOB rejection (y up to 145m!)
      farForestCaps = priors.forestTrees
        .filter(t => t?.pos && t.pos[0] >= -75 && t.pos[0] <= 95 && t.pos[1] >= 3 && t.pos[1] <= 145)
        .map(toCap);
    }
  }
  setScenePriors({ sampleGroundZ, trunks, pole, cables, forestTrees });

  function getGroundZ(x, y) {
    if (groundSampler) {
      const z = groundSampler(x, y);
      if (Number.isFinite(z)) return z;
    }
    // Accurate fallback approximation of Scene 03 foreground/courtyard slope
    return -4.35 + clamp((11.5 - y) * 0.12, -0.5, 0.9) + clamp((x - 4.0) * 0.03, -0.4, 0.8);
  }

  // Cottage-native basis (exact match to cot_sdf_3d in scene03_live.html!)
  const COT_O  = [1.6984, 14.3507];
  const COT_U  = [0.92174, 0.38781];  // along-ridge axis (left gable s=0 -> right workshop s=7.06)
  const COT_V  = [-0.74991, 0.66154]; // front-to-back axis (front apron t<0 -> behind house t>4.15)
  function cotToWorld(s, t, z) {
    return [
      COT_O[0] + COT_U[0] * s + COT_V[0] * t,
      COT_O[1] + COT_U[1] * s + COT_V[1] * t,
      z,
    ];
  }
  function worldToCotST(x, y) {
    const dx = x - COT_O[0], dy = y - COT_O[1];
    return [
      ( 0.66154 * dx + 0.74991 * dy) * 1.11038,
      (-0.38781 * dx + 0.92174 * dy) * 1.11038,
    ];
  }

  function segDist3D(p, a, b) {
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const apx = p[0] - a[0], apy = p[1] - a[1], apz = p[2] - a[2];
    const denom = abx * abx + aby * aby + abz * abz;
    const u = denom > 1e-8 ? clamp((apx * abx + apy * aby + apz * abz) / denom, 0.0, 1.0) : 0.0;
    const cx = a[0] + abx * u, cy = a[1] + aby * u, cz = a[2] + abz * u;
    return Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz);
  }

  // Exact 1mm-calibrated 3D SDF of Main Stone Cottage + Lean-to Workshop + Chimney
  function cotSdf3D(p) {
    const [s, t] = worldToCotST(p[0], p[1]);
    const zEaveM = -3.235 + 0.0884 * s + 0.0880 * t;
    const zRoofM = zEaveM + 2.052 * Math.max(1.0 - Math.abs(t - 2.076) / 2.076, 0.0) + 0.18;
    const dMain = Math.max(
      Math.max(-0.22 - s, s - 7.30),
      Math.max(-0.22 - t, t - 4.40),
      Math.max(-5.4 - p[2], p[2] - zRoofM),
    );
    const zRoofW = -3.399 + 0.0901 * (s - 2.093) + 0.2580 * (t + 2.245) + 0.18;
    const dWs = Math.max(
      Math.max(1.88 - s, s - 7.30),
      Math.max(-2.50 - t, t - 0.35),
      Math.max(-5.4 - p[2], p[2] - zRoofW),
    );
    const dChim = Math.max(
      Math.max(-0.25 - s, s - 0.80),
      Math.abs(t - 1.88) - 0.58,
      -2.02 - p[2],
      p[2] - 0.10,
    );
    return Math.min(dMain, dWs, dChim);
  }

  // Unified signed clearance margin (meters ABOVE minimum safe clearance; <= 0 means inside safety shell!)
  // Every obstacle type carries its own physically calibrated safety radius (drone half-length ~0.78m):
  //   - Cottage/workshop/chimney: 1.85m from stone/slate
  //   - Utility pole:             1.15m from timber surface (allows clean overhead pass at z >= 2.40m!)
  //   - Hero Sitka trunks:        1.05m from bark surface
  //   - Catenary cables:          0.88m from wire (allows 1.05-1.35m overhead downwash pass cleanly!)
  //   - Nearby forest trees:      1.00m from crown envelope
  //   - Terrain DEM floor:        0.74m AGL minimum clearance
  //   - Live Micro-Jeep:          1.15m from vehicle envelope
  const SAFE_COT_R   = 1.85;
  const SAFE_POLE_R  = 1.05;
  const SAFE_TRUNK_R = 1.05;
  const SAFE_CABLE_R = 0.88;
  const SAFE_TREE_R  = 1.00;
  const MIN_AGL      = 0.74;

  function clearanceMargin(p, jeepPos = null, jeepPresent = false) {
    // 1. Stone cottage + workshop + chimney
    let m = cotSdf3D(p) - SAFE_COT_R;

    // 2. UK utility pole capsule (base -> top)
    const dPole = segDist3D(p, poleCap.base, poleCap.top) - poleCap.r - SAFE_POLE_R;
    if (dPole < m) m = dPole;

    // 3. Foreground hero Sitka trunks
    for (let i = 0; i < trunkCaps.length; i++) {
      const tr = trunkCaps[i];
      const dTr = segDist3D(p, tr.base, tr.top) - tr.r - SAFE_TRUNK_R;
      if (dTr < m) m = dTr;
    }

    // 4. Exact 5 catenary cables (overhead + service drops)
    for (let i = 0; i < cableSegs.length; i++) {
      const cs = cableSegs[i];
      const dC = segDist3D(p, cs.a, cs.b) - cs.r - SAFE_CABLE_R;
      if (dC < m) m = dC;
    }

    // 5. Nearby opposite-ridge / right-flank forest trees
    for (let i = 0; i < forestCaps.length; i++) {
      const ft = forestCaps[i];
      const zc = clamp(p[2], ft.z0, ft.z1);
      const hFrac = (zc - ft.z0) / Math.max(ft.z1 - ft.z0, 1.0);
      const rad = hFrac < 0.22 ? ft.rTrunk : ft.rCrown * (1.0 - 0.65 * clamp((hFrac - 0.22) / 0.78, 0.0, 1.0));
      const dF = Math.hypot(p[0] - ft.x, p[1] - ft.y, p[2] - zc) - rad - SAFE_TREE_R;
      if (dF < m) m = dF;
    }

    // 6. Real Terrain DEM AGL Floor (checked against MIN_AGL; soft terrain floor is handled cleanly in projectClearOfObstacles!)
    const dGround = p[2] - (getGroundZ(p[0], p[1]) + MIN_AGL);
    if (dGround < m) m = dGround;

    // 7. Live Micro-Jeep Bounding Cylinder (dynamic!)
    if (jeepPresent && jeepPos) {
      const dJxy = Math.hypot(p[0] - jeepPos[0], p[1] - jeepPos[1]) - 2.35;
      const dJz  = Math.max((jeepPos[2] - 0.3) - p[2], p[2] - (jeepPos[2] + 2.35));
      const dJeep = Math.max(dJxy, dJz);
      if (dJeep < m) m = dJeep;
    }
    return m;
  }

  function clearanceGrad(p, jeepPos = null, jeepPresent = false) {
    const e = 0.08;
    const gx = clearanceMargin([p[0] + e, p[1], p[2]], jeepPos, jeepPresent) - clearanceMargin([p[0] - e, p[1], p[2]], jeepPos, jeepPresent);
    const gy = clearanceMargin([p[0], p[1] + e, p[2]], jeepPos, jeepPresent) - clearanceMargin([p[0], p[1] - e, p[2]], jeepPos, jeepPresent);
    const gz = clearanceMargin([p[0], p[1], p[2] + e], jeepPos, jeepPresent) - clearanceMargin([p[0], p[1], p[2] - e], jeepPos, jeepPresent);
    const len = Math.hypot(gx, gy, gz);
    if (len < 1e-5) {
      const cc = cotToWorld(3.5, 1.5, -2.5);
      const rx = p[0] - cc[0], ry = p[1] - cc[1];
      const rl = Math.hypot(rx, ry) || 1.0;
      return [rx / rl, ry / rl, 0.30];
    }
    return [gx / len, gy / len, gz / len];
  }

  // Raw cottage+pole SDF exposed for diagnostic parity
  function obstacleSdf(p) {
    const dCot = cotSdf3D(p);
    const dPole = segDist3D(p, poleCap.base, poleCap.top) - poleCap.r;
    return Math.min(dCot, dPole);
  }

  // ---------------------------------------------------------------------------
  // Playable Highland Airspace Geofence & 7-Probe Airframe Proprioception
  // ---------------------------------------------------------------------------
  // Strictly bounds user-guided flight to the cottage clearing, front ferns,
  // overhead cable corridor, and rear ridge flank — explicitly blocking the
  // opposite hill / far valley forest (y > 22.0m), camera near-lens zone
  // (y < 6.2m), off-screen woods (x < -6.8m or x > 12.6m), and sky ceiling!
  const GEOFENCE = {
    xMin: -6.8,
    xMax: 12.6,
    yMin:  6.2,
    yMax: 22.0,
    zMax:  2.65,
    minAgl: 0.92,
  };

  function checkGeofence(p, pad = 0.0) {
    if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) {
      return { ok: false, reason: "INVALID TARGET" };
    }
    if (p[1] > GEOFENCE.yMax + pad) return { ok: false, reason: "OPPOSITE HILL · OUT OF BOUNDS" };
    if (p[1] < GEOFENCE.yMin - pad) return { ok: false, reason: "TOO CLOSE TO CAMERA" };
    if (p[0] < GEOFENCE.xMin - pad) return { ok: false, reason: "LEFT WOODS · OUT OF BOUNDS" };
    if (p[0] > GEOFENCE.xMax + pad) return { ok: false, reason: "RIGHT BOUNDARY · OUT OF BOUNDS" };
    if (p[2] > GEOFENCE.zMax + pad) return { ok: false, reason: "AIRSPACE CEILING · OUT OF BOUNDS" };
    const gz = getGroundZ(p[0], p[1]);
    if (p[2] < gz + GEOFENCE.minAgl - pad) return { ok: false, reason: "BELOW TERRAIN FLOOR" };
    return { ok: true, reason: "" };
  }

  function clampToGeofence(p) {
    const x = clamp(p[0], GEOFENCE.xMin, GEOFENCE.xMax);
    const y = clamp(p[1], GEOFENCE.yMin, GEOFENCE.yMax);
    const zMin = getGroundZ(x, y) + GEOFENCE.minAgl;
    const z = clamp(p[2], zMin, GEOFENCE.zMax);
    return [x, y, z];
  }

  // Exact physical airframe envelope probes in body-local unscaled coordinates
  // (multiplied by S = 1.48 -> full 1.11m length, 0.74m duct span, 0.49m height):
  // Guarantees true proprioception: the drone knows where its nose/orb, tail boom,
  // left/right coaxial rotor rims, mast, and skid are in 3D at ANY yaw/pitch/roll!
  const BODY_PROBES = [
    [ 0.00,  0.00,  0.00], // Airframe CG
    [ 0.39,  0.00, -0.08], // Nose / frosted orb forward tip (+0.58m)
    [-0.36,  0.00,  0.04], // Tail boom / vertical fin tip (-0.53m)
    [ 0.16,  0.25,  0.02], // Port coaxial rotor duct rim (+0.37m)
    [ 0.16, -0.25,  0.02], // Starboard coaxial rotor duct rim (-0.37m)
    [ 0.16,  0.00,  0.16], // Upper rotor hub mast (+0.24m)
    [ 0.33,  0.00, -0.17], // Lower orb gimbal bottom (-0.25m)
  ];
  // Minimum allowable distance from airframe SKIN to hard surfaces (meters)
  const SKIN_BUF_COT   = 0.72;
  const SKIN_BUF_OBS   = 0.52;
  const SKIN_BUF_CABLE = 0.46;
  const SKIN_BUF_GND   = 0.56;

  // Evaluates signed distance from a single skin probe point q to the nearest hard surface
  // minus that surface's physical skin safety buffer (<= 0 means too close to hard surface!).
  function probeClearanceMargin(q, jeepPos = null, jeepPresent = false) {
    let m = cotSdf3D(q) - SKIN_BUF_COT;
    const dPole = segDist3D(q, poleCap.base, poleCap.top) - poleCap.r - SKIN_BUF_OBS;
    if (dPole < m) m = dPole;
    for (let i = 0; i < trunkCaps.length; i++) {
      const tr = trunkCaps[i];
      const dTr = segDist3D(q, tr.base, tr.top) - tr.r - SKIN_BUF_OBS;
      if (dTr < m) m = dTr;
    }
    for (let i = 0; i < cableSegs.length; i++) {
      const cs = cableSegs[i];
      const dC = segDist3D(q, cs.a, cs.b) - cs.r - SKIN_BUF_CABLE;
      if (dC < m) m = dC;
    }
    for (let i = 0; i < forestCaps.length; i++) {
      const ft = forestCaps[i];
      const zc = clamp(q[2], ft.z0, ft.z1);
      const hFrac = (zc - ft.z0) / Math.max(ft.z1 - ft.z0, 1.0);
      const rad = hFrac < 0.22 ? ft.rTrunk : ft.rCrown * (1.0 - 0.65 * clamp((hFrac - 0.22) / 0.78, 0.0, 1.0));
      const dF = Math.hypot(q[0] - ft.x, q[1] - ft.y, q[2] - zc) - rad - SKIN_BUF_OBS;
      if (dF < m) m = dF;
    }
    const dG = q[2] - (getGroundZ(q[0], q[1]) + SKIN_BUF_GND);
    if (dG < m) m = dG;
    if (jeepPresent && jeepPos) {
      const dJxy = Math.hypot(q[0] - jeepPos[0], q[1] - jeepPos[1]) - (1.65 + SKIN_BUF_OBS);
      const dJz  = Math.max((jeepPos[2] - 0.2) - q[2], q[2] - (jeepPos[2] + 1.85 + SKIN_BUF_OBS));
      const dJeep = Math.max(dJxy, dJz);
      if (dJeep < m) m = dJeep;
    }
    return m;
  }

  // Raw physical skin-to-surface distance (no buffer subtracted) for telemetry & verification!
  function bodyRawSurfaceDist(cgPos, R, jeepPos = null, jeepPresent = false) {
    let minD = 1e9;
    const q = [0, 0, 0];
    for (let i = 0; i < BODY_PROBES.length; i++) {
      const bp = BODY_PROBES[i];
      const lx = bp[0] * S, ly = bp[1] * S, lz = bp[2] * S;
      q[0] = cgPos[0] + R[0]*lx + R[1]*ly + R[2]*lz;
      q[1] = cgPos[1] + R[3]*lx + R[4]*ly + R[5]*lz;
      q[2] = cgPos[2] + R[6]*lx + R[7]*ly + R[8]*lz;
      let d = cotSdf3D(q);
      const dP = segDist3D(q, poleCap.base, poleCap.top) - poleCap.r;
      if (dP < d) d = dP;
      for (let k = 0; k < trunkCaps.length; k++) {
        const tr = trunkCaps[k];
        const dT = segDist3D(q, tr.base, tr.top) - tr.r;
        if (dT < d) d = dT;
      }
      for (let k = 0; k < cableSegs.length; k++) {
        const cs = cableSegs[k];
        const dC = segDist3D(q, cs.a, cs.b) - cs.r;
        if (dC < d) d = dC;
      }
      const dG = q[2] - getGroundZ(q[0], q[1]);
      if (dG < d) d = dG;
      if (jeepPresent && jeepPos) {
        const dJxy = Math.hypot(q[0] - jeepPos[0], q[1] - jeepPos[1]) - 1.65;
        const dJz  = Math.max((jeepPos[2] - 0.2) - q[2], q[2] - (jeepPos[2] + 1.85));
        const dJ = Math.max(dJxy, dJz);
        if (dJ < d) d = dJ;
      }
      if (d < minD) minD = d;
    }
    return minD;
  }

  // Full orientation-aware proprioceptive clearance margin + worst-probe outward gradient
  function bodyClearanceInfo(cgPos, R, jeepPos = null, jeepPresent = false) {
    let minM = 1e9;
    let worstQ = [cgPos[0], cgPos[1], cgPos[2]];
    const q = [0, 0, 0];
    for (let i = 0; i < BODY_PROBES.length; i++) {
      const bp = BODY_PROBES[i];
      const lx = bp[0] * S, ly = bp[1] * S, lz = bp[2] * S;
      q[0] = cgPos[0] + R[0]*lx + R[1]*ly + R[2]*lz;
      q[1] = cgPos[1] + R[3]*lx + R[4]*ly + R[5]*lz;
      q[2] = cgPos[2] + R[6]*lx + R[7]*ly + R[8]*lz;
      const m = probeClearanceMargin(q, jeepPos, jeepPresent);
      if (m < minM) {
        minM = m;
        worstQ = [q[0], q[1], q[2]];
      }
    }
    return { margin: minM, worstQ };
  }

  function probeClearanceGrad(q, jeepPos = null, jeepPresent = false) {
    const e = 0.08;
    const gx = probeClearanceMargin([q[0] + e, q[1], q[2]], jeepPos, jeepPresent) - probeClearanceMargin([q[0] - e, q[1], q[2]], jeepPos, jeepPresent);
    const gy = probeClearanceMargin([q[0], q[1] + e, q[2]], jeepPos, jeepPresent) - probeClearanceMargin([q[0], q[1] - e, q[2]], jeepPos, jeepPresent);
    const gz = probeClearanceMargin([q[0], q[1], q[2] + e], jeepPos, jeepPresent) - probeClearanceMargin([q[0], q[1], q[2] - e], jeepPos, jeepPresent);
    const len = Math.hypot(gx, gy, gz);
    if (len < 1e-5) {
      const cc = cotToWorld(3.5, 1.5, -2.5);
      const rx = q[0] - cc[0], ry = q[1] - cc[1];
      const rl = Math.hypot(rx, ry) || 1.0;
      return [rx / rl, ry / rl, 0.30];
    }
    return [gx / len, gy / len, gz / len];
  }

  function projectClearOfObstacles(pt, extraMargin = 0.14, jeepPos = null, jeepPresent = false) {
    const out = [pt[0], pt[1], pt[2]];
    // First keep clear of solid 3D obstacles (cottage, pole, trunks, cables, forest trees, Jeep) with full extraMargin;
    // keep terrain floor cleanly at MIN_AGL + 0.18m (~0.92m) so intentional 1.05m AGL fern skims stay right in the downwash sweet spot!
    for (let it = 0; it < 6; it++) {
      const mAll = clearanceMargin(out, jeepPos, jeepPresent);
      const dGround = out[2] - (getGroundZ(out[0], out[1]) + MIN_AGL);
      const isGroundLim = Math.abs(mAll - dGround) < 1e-4;
      const tgtM = isGroundLim ? 0.18 : extraMargin;
      if (mAll >= tgtM) break;
      const g = clearanceGrad(out, jeepPos, jeepPresent);
      const push = (tgtM - mAll) + 0.03;
      const gz = g[2] < -0.15 ? 0.0 : g[2];
      const gl = Math.hypot(g[0], g[1], gz) || 1.0;
      out[0] += (g[0] / gl) * push;
      out[1] += (g[1] / gl) * push;
      out[2] += (gz / gl) * push;
    }
    const minZ = getGroundZ(out[0], out[1]) + MIN_AGL + 0.14;
    if (out[2] < minZ) out[2] = minZ;
    return out;
  }

  // Off-screen right standby / staging point (well outside Scene 03 right edge X_right ~ 12.6m at Y=12.2m)
  const STANDBY_POS = [20.5, 12.2, -2.35];

  // Rigid-body state (world frame: +X right, +Y deep, +Z up)
  let pos  = STANDBY_POS.slice();
  let vel  = [0.0,  0.0,  0.0];
  let acc  = [0.0,  0.0,  0.0];
  let yaw  = Math.PI, pitch = 0.0, roll = 0.0; // Z-Y-X Euler (rad); pitch > 0 = nose down (+X thrust)
  let wyaw = 0.0, wpitch = 0.0, wroll = 0.0;
  // Smoothed flight-computer attitude & yaw reference setpoints (eliminates nervous fore-aft pitching seesaw!)
  let pitchCmdF = 0.0, rollCmdF = 0.0, refYawF = Math.PI;

  // Coaxial front ducted lift fan state (first-order ESC/motor spool lag)
  let rpmTop = 52.0;
  let rpmBot = -58.0;
  let angTop = 0.0, angBot = 0.0;
  let thrustNorm = 1.0;

  // Damped polar-trunnion orb gimbal + black optic sensor state
  let orbPitchRel = 0.0, orbPitchVel = 0.0;
  let opticYawRel = 0.0;

  // Mission / mode state: "standby" | "survey" | "guided" | "manual"
  let flightMode = "standby";
  let missionPhase = "standby (off-screen right)";
  let missionSeed = 1;
  let arcSamples = [];      // Pre-baked collision-free true arc-length samples [{ s, p, spd, phase, turn, poi, cotExp, isFernSkim, slowPass }]
  let totalArcLen = 0.0;
  let missionArcS = 0.0;
  let missionElapsed = 0.0;
  let orbLightFactor = 0.0;  // Smoothly fades 0->1 entering from right, 1->0 leaving right
  let activeFactor = 0.0;    // Drives rotor downwash strength smoothly
  let activeTurnNum = 0;
  let recalling = false;

  // Interactive Point-and-Click Guided Flight State (A* 3D Planner + Hover Hold)
  let guidedGoal = null;         // [x, y, z] orb-target hover point
  let guidedLookPoi = null;      // [x, y, z] clicked surface/inspection target
  let guidedHitPt = null;        // [x, y, z] raw clicked hard-surface hit (for HUD lock)
  let guidedInTransit = false;
  let guidedLabel = "clearing hover";
  let guidedPathPreview = [];    // Downsampled 3D polyline for HUD trajectory overlay
  let guidedLastPlanMs = 0.0;
  let guidedMinBodyDist = 99.0;  // Tracks tightest skin-to-surface clearance during guided flight
  let guidedCommandCount = 0;

  let simT = 0.0;
  let initialized = false;

  // Output GPU matrices (5 parts x 16 floats: curr + prev for cinema shutter blur!)
  const currMats = new Float32Array(5 * 16);
  const prevMats = new Float32Array(5 * 16);
  let hasPrev = false;

  // Exact world position of under-chin frosted orb
  const orbWorldPos = STANDBY_POS.slice();

  function wrapAngle(a) {
    while (a >  Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;
    return a;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function smoothstep(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  function seededRand(seed) {
    let s = (seed * 1664525 + 1013904223) >>> 0;
    return () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function buildRotMat(y, p, r) {
    const cy = Math.cos(y), sy = Math.sin(y);
    const cp = Math.cos(p), sp = Math.sin(p);
    const cr = Math.cos(r), sr = Math.sin(r);
    return [
      cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
      sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
      -sp,     cp * sr,                cp * cr,
    ];
  }

  function mat4MulInto(out, a, b) {
    for (let c = 0; c < 4; c++) {
      const b0 = b[c*4], b1 = b[c*4+1], b2 = b[c*4+2], b3 = b[c*4+3];
      out[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
      out[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
      out[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
      out[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
    }
  }

  function mat4PivotRot(pivot, ax, ay, az, ang) {
    const c = Math.cos(ang), s = Math.sin(ang), t = 1 - c;
    const r00 = t*ax*ax + c,    r01 = t*ax*ay - s*az, r02 = t*ax*az + s*ay;
    const r10 = t*ax*ay + s*az, r11 = t*ay*ay + c,    r12 = t*ay*az - s*ax;
    const r20 = t*ax*az - s*ay, r21 = t*ay*az + s*ax, r22 = t*az*az + c;
    const px = pivot[0], py = pivot[1], pz = pivot[2];
    const tx = px - (r00*px + r01*py + r02*pz);
    const ty = py - (r10*px + r11*py + r12*pz);
    const tz = pz - (r20*px + r21*py + r22*pz);
    return new Float32Array([r00,r10,r20,0, r01,r11,r21,0, r02,r12,r22,0, tx,ty,tz,1]);
  }

  function writePartPalette(isStaticCapture) {
    const R = buildRotMat(yaw, pitch, roll);
    const M_ch = new Float32Array([
      R[0]*S, R[3]*S, R[6]*S, 0,
      R[1]*S, R[4]*S, R[7]*S, 0,
      R[2]*S, R[5]*S, R[8]*S, 0,
      pos[0], pos[1], pos[2], 1,
    ]);

    if (!isStaticCapture && hasPrev) prevMats.set(currMats);

    currMats.set(M_ch, 0);
    mat4MulInto(currMats.subarray(16, 32), M_ch, mat4PivotRot(PIV_ROTOR_T, 0, 0, 1, angTop));
    mat4MulInto(currMats.subarray(32, 48), M_ch, mat4PivotRot(PIV_ROTOR_B, 0, 0, 1, angBot));
    mat4MulInto(currMats.subarray(48, 64), M_ch, mat4PivotRot(PIV_OPTIC,   0, 0, 1, opticYawRel));
    mat4MulInto(currMats.subarray(64, 80), M_ch, mat4PivotRot(PIV_GIMBAL,  0, 1, 0, orbPitchRel));

    if (!hasPrev || isStaticCapture) {
      prevMats.set(currMats);
      hasPrev = true;
    }

    const ox = ORB_LOCAL[0] * S, oy = ORB_LOCAL[1] * S, oz = ORB_LOCAL[2] * S;
    orbWorldPos[0] = pos[0] + R[0]*ox + R[1]*oy + R[2]*oz;
    orbWorldPos[1] = pos[1] + R[3]*ox + R[4]*oy + R[5]*oz;
    orbWorldPos[2] = pos[2] + R[6]*ox + R[7]*oy + R[8]*oz;
  }

  function snapToOrbTarget(tgtOrbPos, tgtVel, headingYaw) {
    yaw = headingYaw;
    refYawF = headingYaw;
    const initSpd = Math.hypot(tgtVel[0] || 0, tgtVel[1] || 0);
    const trimPitch = clamp(0.015 + 0.006 * initSpd, 0.0, 0.08);
    pitch = trimPitch;
    roll = 0.0;
    pitchCmdF = trimPitch;
    rollCmdF = 0.0;
    wyaw = wpitch = wroll = 0.0;
    const R = buildRotMat(yaw, pitch, roll);
    const ox = ORB_LOCAL[0] * S, oy = ORB_LOCAL[1] * S, oz = ORB_LOCAL[2] * S;
    pos[0] = tgtOrbPos[0] - (R[0]*ox + R[1]*oy + R[2]*oz);
    pos[1] = tgtOrbPos[1] - (R[3]*ox + R[4]*oy + R[5]*oz);
    pos[2] = tgtOrbPos[2] - (R[6]*ox + R[7]*oy + R[8]*oz);
    vel[0] = tgtVel[0]; vel[1] = tgtVel[1]; vel[2] = tgtVel[2];
    acc[0] = acc[1] = acc[2] = 0.0;
    orbPitchRel = -pitch; orbPitchVel = 0.0;
    initialized = true;
    hasPrev = false;
    writePartPalette(true);
  }

  // Centripetal Catmull-Rom spline (prevents loops/overshoots on unevenly spaced waypoints!)
  function catmullRom(p0, p1, p2, p3, t) {
    const t2 = t * t, t3 = t2 * t;
    const out = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const a = 2 * p1[k];
      const b = -p0[k] + p2[k];
      const c = 2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k];
      const d = -p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k];
      out[k] = 0.5 * (a + b * t + c * t2 + d * t3);
    }
    return out;
  }

  // Pre-bake a smooth, collision-free, true arc-length parameterized trajectory from waypoints!
  // Every sample is projected outside all 3D scene priors + terrain AGL floor, lightly smoothed
  // for silky C2 curvature, and indexed by exact cumulative arc length (zero speed stalls!).
  function bakeArcPath(wps, jeepPos = null, jeepPresent = false) {
    if (!wps || wps.length < 2) return [];
    const n = wps.length;
    const raw = [];
    for (let i = 0; i < n - 1; i++) {
      const w0 = wps[Math.max(0, i - 1)];
      const w1 = wps[i];
      const w2 = wps[i + 1];
      const w3 = wps[Math.min(n - 1, i + 2)];
      const chord = Math.hypot(w2.p[0] - w1.p[0], w2.p[1] - w1.p[1], w2.p[2] - w1.p[2]);
      const steps = Math.max(4, Math.ceil(chord / 0.28));
      const startJ = i === 0 ? 0 : 1;
      for (let j = startJ; j <= steps; j++) {
        const u = j / steps;
        const p = catmullRom(w0.p, w1.p, w2.p, w3.p, u);
        // True terrain-following AGL on fern-skim legs!
        if (w1.agl != null || w2.agl != null) {
          const agl1 = w1.agl != null ? w1.agl : (w1.p[2] - getGroundZ(w1.p[0], w1.p[1]));
          const agl2 = w2.agl != null ? w2.agl : (w2.p[2] - getGroundZ(w2.p[0], w2.p[1]));
          const agl = agl1 + (agl2 - agl1) * u;
          const zTerrain = getGroundZ(p[0], p[1]) + agl;
          const blend = (w1.agl != null && w2.agl != null) ? 1.0 : (w1.agl != null ? (1.0 - u) : u);
          p[2] = p[2] * (1.0 - blend) + zTerrain * blend;
        }
        const safeP = projectClearOfObstacles(p, 1.38, jeepPos, jeepPresent);
        raw.push({
          s: 0.0,
          p: safeP,
          spd: w1.spd + (w2.spd - w1.spd) * u,
          phase: u < 0.72 ? w1.phase : w2.phase,
          turn: u < 0.72 ? w1.turn : w2.turn,
          poi: u < 0.5 ? (w1.poi || w2.poi) : (w2.poi || w1.poi),
          cotExp: w1.cotExp + (w2.cotExp - w1.cotExp) * u,
          slowPass: !!(u < 0.5 ? w1.slowPass : w2.slowPass),
        });
      }
    }

    // 10 gentle Laplacian smoothing passes + obstacle re-projection (1.35m clearance covers 0.48m orb-to-CG body + corner arc -> ZERO wall grazes!)
    for (let pass = 0; pass < 10; pass++) {
      const next = raw.map(r => r.p.slice());
      for (let i = 1; i < raw.length - 1; i++) {
        const a = raw[i - 1].p, b = raw[i].p, c = raw[i + 1].p;
        const sm = [
          b[0] * 0.50 + (a[0] + c[0]) * 0.25,
          b[1] * 0.50 + (a[1] + c[1]) * 0.25,
          b[2] * 0.50 + (a[2] + c[2]) * 0.25,
        ];
        next[i] = projectClearOfObstacles(sm, 1.35, jeepPos, jeepPresent);
      }
      for (let i = 1; i < raw.length - 1; i++) raw[i].p = next[i];
    }

    // Compute exact cumulative arc length & gentle curvature-adaptive speed ceiling (cinema-smooth banking, zero abrupt braking!)
    let cum = 0.0;
    raw[0].s = 0.0;
    for (let i = 1; i < raw.length; i++) {
      cum += Math.hypot(
        raw[i].p[0] - raw[i - 1].p[0],
        raw[i].p[1] - raw[i - 1].p[1],
        raw[i].p[2] - raw[i - 1].p[2],
      );
      raw[i].s = cum;
    }
    for (let i = 1; i < raw.length - 1; i++) {
      const a = raw[i - 1].p, b = raw[i].p, c = raw[i + 1].p;
      const v1x = b[0] - a[0], v1y = b[1] - a[1], v1z = b[2] - a[2];
      const v2x = c[0] - b[0], v2y = c[1] - b[1], v2z = c[2] - b[2];
      const l1 = Math.hypot(v1x, v1y, v1z) || 1e-4;
      const l2 = Math.hypot(v2x, v2y, v2z) || 1e-4;
      const cosT = clamp((v1x*v2x + v1y*v2y + v1z*v2z) / (l1 * l2), -1.0, 1.0);
      const dAng = Math.acos(cosT);
      const kappa = dAng / Math.max(0.5 * (l1 + l2), 0.15);
      // Max lateral accel a_lat <= 1.55 m/s^2 -> silky sweeping cinema arcs with tiny pitch/roll excursions!
      const vTurn = kappa > 0.05 ? Math.sqrt(1.55 / kappa) : 10.0;
      raw[i].spd = Math.max(1.25, Math.min(raw[i].spd, vTurn));
    }
    // 16-pass Gaussian speed profile smoothing -> ultra-gradual acceleration/deceleration ramps (ZERO sudden nose dips!)
    for (let pass = 0; pass < 16; pass++) {
      const nextSpd = raw.map(r => r.spd);
      for (let i = 1; i < raw.length - 1; i++) {
        nextSpd[i] = raw[i].spd * 0.50 + (raw[i - 1].spd + raw[i + 1].spd) * 0.25;
      }
      for (let i = 1; i < raw.length - 1; i++) raw[i].spd = nextSpd[i];
    }
    // Pre-compute C2-smoothed unit tangents & gentle path feedforward acceleration along the arc
    for (let i = 0; i < raw.length; i++) {
      const i0 = Math.max(0, i - 3), i1 = Math.min(raw.length - 1, i + 3);
      const tx = raw[i1].p[0] - raw[i0].p[0];
      const ty = raw[i1].p[1] - raw[i0].p[1];
      const tz = raw[i1].p[2] - raw[i0].p[2];
      const tl = Math.hypot(tx, ty, tz) || 1.0;
      raw[i].tan = [tx / tl, ty / tl, tz / tl];
    }
    for (let pass = 0; pass < 8; pass++) {
      const nextTan = raw.map(r => r.tan.slice());
      for (let i = 1; i < raw.length - 1; i++) {
        const a = raw[i - 1].tan, b = raw[i].tan, c = raw[i + 1].tan;
        const tx = b[0] * 0.50 + (a[0] + c[0]) * 0.25;
        const ty = b[1] * 0.50 + (a[1] + c[1]) * 0.25;
        const tz = b[2] * 0.50 + (a[2] + c[2]) * 0.25;
        const tl = Math.hypot(tx, ty, tz) || 1.0;
        nextTan[i] = [tx / tl, ty / tl, tz / tl];
      }
      for (let i = 1; i < raw.length - 1; i++) raw[i].tan = nextTan[i];
    }
    for (let i = 0; i < raw.length; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(raw.length - 1, i + 1);
      const ds = Math.max(raw[i1].s - raw[i0].s, 0.05);
      const v0 = raw[i0].spd, v1 = raw[i1].spd;
      const vMid = raw[i].spd;
      const dtEst = ds / Math.max(vMid, 0.6);
      raw[i].acc = [
        clamp((raw[i1].tan[0] * v1 - raw[i0].tan[0] * v0) / dtEst, -1.6, 1.6),
        clamp((raw[i1].tan[1] * v1 - raw[i0].tan[1] * v0) / dtEst, -1.6, 1.6),
        clamp((raw[i1].tan[2] * v1 - raw[i0].tan[2] * v0) / dtEst, -1.4, 1.4),
      ];
    }
    for (let pass = 0; pass < 10; pass++) {
      const nextAcc = raw.map(r => r.acc.slice());
      for (let i = 1; i < raw.length - 1; i++) {
        const a = raw[i - 1].acc, b = raw[i].acc, c = raw[i + 1].acc;
        nextAcc[i] = [
          b[0] * 0.50 + (a[0] + c[0]) * 0.25,
          b[1] * 0.50 + (a[1] + c[1]) * 0.25,
          b[2] * 0.50 + (a[2] + c[2]) * 0.25,
        ];
      }
      for (let i = 1; i < raw.length - 1; i++) raw[i].acc = nextAcc[i];
    }
    return raw;
  }

  // ---------------------------------------------------------------------------
  // Procedural 3-Turn Cinema-Grade Recon Mission Planner (3D-Prior-Aware)
  // ---------------------------------------------------------------------------
  // Total duration ~50-56s, ZERO dead-stop stalls, authentic real-UAV kinetics:
  //   - Entry: smooth right corridor -> true 1.05m AGL foreground fern downwash skim
  //   - Turn 1: low stone-gable & chimney perimeter -> slow recon pass across lit windows & porch ferns
  //   - Turn 2: intentional 1.25m overhead utility-cable downwash pass (visibly bows cables!) -> Jeep & mossy roof
  //   - Turn 3: high tactical overlook -> east apron descent -> farewell 1.10m AGL fern skim exit right
  function buildProceduralSurveyPlan({ seed = 1, windSpd = 3.4, squall = false, rainMmH = 6.0, jeepPos = null, jeepPresent = false }) {
    const rnd = seededRand(seed);
    const jv = (amp) => (rnd() - 0.5) * 2.0 * amp;

    const windExtra = clamp((windSpd - 3.5) * 0.12 + (squall ? 0.45 : 0.0), 0.0, 1.20);
    const rainCaution = clamp((rainMmH - 12.0) / 35.0, 0.0, 0.5);
    const zWindDrop = -0.18 * clamp(windExtra, 0.0, 1.0);
    const spdScale = clamp(1.0 - 0.08 * windExtra - 0.06 * rainCaution, 0.80, 1.06);

    const wps = [];
    const addWP = (p, spd, phase, turn, opts = {}) => {
      wps.push({
        p: [p[0], p[1], p[2]],
        spd: Math.max(1.05, spd * spdScale),
        phase,
        turn,
        agl: opts.agl ?? null,      // optional true terrain-following AGL height!
        poi: opts.poi || null,
        cotExp: opts.cotExp || 0.0,
        slowPass: !!opts.slowPass,
      });
    };

    // Cottage points of interest for natural optical sensor tracking
    const POI_WORKSHOP = [6.8, 15.2, -3.5];
    const POI_WINDOWS  = [4.6, 15.8, -3.5];
    const POI_GABLE    = [0.4, 15.6, -2.6];
    const POI_CHIMNEY  = [0.4, 15.2, -0.6];
    const POI_ROOF     = [4.4, 17.8, -1.5];
    const POI_CABLES   = [-1.3, 12.6, 0.3];

    // --- PHASE 0: Off-Screen Right Entry -> True 1.05m AGL Fern Downwash Skim ---
    const entryYOff = jv(0.50);
    addWP([19.8, 12.0 + entryYOff, -2.30], 4.2, "entering from right", 0);
    addWP([14.6, 11.2 + entryYOff, -2.90], 3.5, "approaching fern bank", 0, { agl: 1.25 });
    // Skims smoothly at true 1.05m AGL right over foreground fern colonies so coaxial wash visibly parts fronds!
    addWP([10.4 + jv(0.35), 10.6 + jv(0.35), -3.30], 2.55, "skimming right ferns (downwash)", 0, { agl: 1.02, poi: POI_WORKSHOP });
    addWP([ 6.0 + jv(0.35),  9.8 + jv(0.35), -3.25], 2.25, "skimming foreground ferns (downwash)", 0, { agl: 1.00, poi: POI_WINDOWS });
    addWP([ 2.2 + jv(0.30), 10.2 + jv(0.30), -3.15], 2.35, "clearing foreground ferns", 0, { agl: 1.08, poi: POI_WINDOWS });

    // --- TURN 1: Low Perimeter & Smooth Lit-Window Recon Pass ---
    const r1 = 0.25 + jv(0.20) + windExtra * 0.35;
    addWP(cotToWorld(-3.0 - r1, -3.4 - r1 * 0.3, -2.80 + jv(0.10)), 2.70, "turn 1/3 · left gable approach", 1, { poi: POI_GABLE, cotExp: 0.7 });
    addWP(cotToWorld(-3.2 - r1, +2.6 + r1 * 0.3, -2.15 + jv(0.10)), 2.95, "turn 1/3 · rounding stone gable", 1, { poi: POI_GABLE, cotExp: 0.7 });
    addWP(cotToWorld(+1.4,      +6.7 + r1 * 0.5, -1.45 + jv(0.10)), 3.25, "turn 1/3 · behind chimney & ridge", 1, { poi: POI_CHIMNEY, cotExp: 0.7 });
    addWP(cotToWorld(+8.8 + r1 * 0.4, +6.0 + r1 * 0.4, -1.75 + jv(0.10)), 3.20, "turn 1/3 · rear roof sweep", 1, { poi: POI_ROOF, cotExp: 0.7 });
    addWP(cotToWorld(+10.8 + r1, +0.5,           -2.45 + jv(0.10)), 2.85, "turn 1/3 · east workshop flank", 1, { poi: POI_WORKSHOP, cotExp: 0.7 });
    // Continuous smooth recon slow-pass along workshop windows & front ferns (zero dead stops!)
    addWP(cotToWorld(+7.4 + jv(0.25), -4.9 - r1 * 0.3, -3.05), 1.95, "turn 1/3 · surveying workshop windows", 1, { poi: POI_WORKSHOP, cotExp: 0.4, slowPass: true, agl: 1.15 });
    addWP(cotToWorld(+2.8 + jv(0.25), -5.0 - r1 * 0.3, -2.90), 2.05, "turn 1/3 · scanning front porch & ferns", 1, { poi: POI_WINDOWS, cotExp: 0.4, slowPass: true, agl: 1.12 });

    // --- TURN 2: Overhead Utility Cable Downwash Pass + Reactive Micro-Jeep & Roof Survey ---
    // Deliberately sweeps ~1.05-1.25m ABOVE BOTH service_drop_upper AND the hero 3-wire overhead span
    // (overhead_top/mid/bot between the utility pole at x=-2.0 and the left pine trunks at x=-6.5) so the
    // coaxial downwash jet visibly bows & swings all 3 main wires cleanly while staying >=0.90m clear of every wire!
    const r2 = 0.40 + jv(0.22) + windExtra * 0.45;
    addWP([-0.4 + jv(0.18), 11.4 + jv(0.18),  1.45 + jv(0.06)], 2.35, "turn 2/3 · climbing over service lines", 2, { poi: POI_CABLES });
    addWP([-2.2 + jv(0.16), 11.4 + jv(0.16),  2.30 + jv(0.06)], 1.75, "turn 2/3 · cable-span downwash pass", 2, { poi: POI_CABLES, slowPass: true });
    addWP([-4.8 + jv(0.18), 11.3 + jv(0.18),  2.65 + jv(0.06)], 1.85, "turn 2/3 · sweeping 3-wire span", 2, { poi: POI_CABLES, slowPass: true });
    addWP([-6.2 + jv(0.22), 13.8 + jv(0.22),  2.45 + jv(0.08)], 2.45, "turn 2/3 · clearing overhead lines", 2, { poi: POI_GABLE });
    if (jeepPresent && jeepPos) {
      const jx = clamp(jeepPos[0] + 1.6, -6.2, -1.8);
      const jy = clamp(jeepPos[1] - 2.6, 13.8, 21.8);
      addWP(projectClearOfObstacles([jx, jy, -1.45 + jv(0.10)], 0.35, jeepPos, jeepPresent), 2.15, "turn 2/3 · inspecting Micro-Jeep", 2, { poi: [jeepPos[0], jeepPos[1], jeepPos[2] + 0.9], slowPass: true });
    }
    addWP(cotToWorld(-2.8 - r2, +4.2 + r2 * 0.3, -1.05 + zWindDrop + jv(0.10)), 2.95, "turn 2/3 · mid-altitude gable arc", 2, { poi: POI_CHIMNEY, cotExp: 0.7 });
    addWP(cotToWorld(+2.8 + jv(0.30), +6.8 + r2 * 0.5, -0.70 + zWindDrop + jv(0.10)), 3.15, "turn 2/3 · chimney & slate ridge", 2, { poi: POI_CHIMNEY, cotExp: 0.7 });
    addWP(cotToWorld(+9.3 + r2 * 0.4, +5.8 + r2 * 0.4, -1.00 + zWindDrop + jv(0.10)), 3.20, "turn 2/3 · mossy roof inspection", 2, { poi: POI_ROOF, cotExp: 0.7 });
    addWP(cotToWorld(+11.0 + r2, +0.2,           -1.90 + zWindDrop + jv(0.10)), 3.00, "turn 2/3 · sweeping east apron", 2, { poi: POI_WORKSHOP, cotExp: 0.7 });
    addWP(cotToWorld(+10.4 + r2 * 0.4, -3.4 - r2 * 0.2, -2.10 + zWindDrop), 2.75, "turn 2/3 · rounding east corner", 2, { poi: POI_WORKSHOP, cotExp: 0.5 });
    addWP(cotToWorld(+5.6 + jv(0.25), -5.0 - r2 * 0.3, -2.10 + zWindDrop), 2.65, "turn 2/3 · front courtyard sweep", 2, { poi: POI_WINDOWS, cotExp: 0.5 });

    // --- TURN 3: High Tactical Overlook (cleanly ABOVE service_drop cables!) -> Farewell Fern Skim -> Exit Right ---
    const r3 = 0.55 + jv(0.22) + windExtra * 0.50;
    const z3 = -0.70 + zWindDrop + jv(0.10);
    // Climbs smoothly UP above the service-drop corridor (z=+1.65) so it NEVER brushes service_drop_upper!
    addWP([-0.4 + jv(0.20), 11.4 + jv(0.20),  1.65 + jv(0.08)], 2.95, "turn 3/3 · climbing to overlook", 3, { poi: POI_ROOF });
    addWP(cotToWorld(-2.4 - r3, +4.4 + r3 * 0.3, z3 + 0.85), 3.25, "turn 3/3 · high rear overlook", 3, { poi: POI_CHIMNEY, cotExp: 0.7 });
    addWP(cotToWorld(+4.0 + jv(0.30), +6.8 + r3 * 0.5, z3 + 0.75), 3.35, "turn 3/3 · ridge crest sweep", 3, { poi: POI_ROOF, cotExp: 0.7 });
    addWP(cotToWorld(+10.4 + r3 * 0.4, +4.4 + r3 * 0.4, z3 + 0.20), 3.25, "turn 3/3 · descending east flank", 3, { poi: POI_WORKSHOP, cotExp: 0.7 });
    addWP(cotToWorld(+10.3 + jv(0.25), -2.2 - r3 * 0.2, -2.50), 2.95, "turn 3/3 · clearing east corner", 3, { poi: POI_WORKSHOP, cotExp: 0.5 });

    // --- PHASE 5: Farewell Fern Skim & Departure Off-Screen Right ---
    const exitYOff = jv(0.50);
    addWP([ 7.6 + jv(0.30), 10.5 + exitYOff * 0.4, -3.15], 2.75, "departing over right ferns", 3, { agl: 1.08, poi: POI_WINDOWS });
    addWP([12.6 + jv(0.35), 11.4 + exitYOff * 0.6, -2.75], 3.55, "exiting right corridor", 3, { agl: 1.35 });
    addWP([16.8,            12.2 + exitYOff,       -2.25], 4.15, "leaving scene (right)", 3);
    addWP([21.6,            12.8 + exitYOff,       -1.90], 4.40, "clearing off-screen right", 3);

    return bakeArcPath(wps, jeepPos, jeepPresent);
  }

  function sampleArcAt(sQuery) {
    const n = arcSamples.length;
    if (n < 2) return null;
    const s = clamp(sQuery, 0.0, totalArcLen);
    // Binary search for exact arc segment
    let lo = 0, hi = n - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (arcSamples[mid].s <= s) lo = mid;
      else hi = mid;
    }
    const a = arcSamples[lo], b = arcSamples[hi];
    const span = Math.max(b.s - a.s, 1e-5);
    const u = clamp((s - a.s) / span, 0.0, 1.0);
    const p = [
      a.p[0] + (b.p[0] - a.p[0]) * u,
      a.p[1] + (b.p[1] - a.p[1]) * u,
      a.p[2] + (b.p[2] - a.p[2]) * u,
    ];
    // C1-interpolated pre-smoothed tangent & path feedforward acceleration (ZERO discrete segment-boundary kicks!)
    const tx = a.tan[0] + (b.tan[0] - a.tan[0]) * u;
    const ty = a.tan[1] + (b.tan[1] - a.tan[1]) * u;
    const tz = a.tan[2] + (b.tan[2] - a.tan[2]) * u;
    const tl = Math.hypot(tx, ty, tz) || 1.0;
    const acc = [
      a.acc[0] + (b.acc[0] - a.acc[0]) * u,
      a.acc[1] + (b.acc[1] - a.acc[1]) * u,
      a.acc[2] + (b.acc[2] - a.acc[2]) * u,
    ];
    return {
      pos: p,
      tan: [tx / tl, ty / tl, tz / tl],
      acc,
      spd: a.spd + (b.spd - a.spd) * u,
      phase: u < 0.5 ? a.phase : b.phase,
      turn: u < 0.5 ? a.turn : b.turn,
      poi: u < 0.5 ? a.poi : b.poi,
      cotExp: a.cotExp + (b.cotExp - a.cotExp) * u,
      slowPass: u < 0.5 ? a.slowPass : b.slowPass,
    };
  }

  function startSurvey(opts = {}) {
    missionSeed = opts.seed ?? (missionSeed + 1);
    flightMode = "survey";
    recalling = false;
    arcSamples = buildProceduralSurveyPlan({
      seed: missionSeed,
      windSpd: opts.windSpd ?? 3.4,
      squall: !!opts.squall,
      rainMmH: opts.rainMmH ?? 6.0,
      jeepPos: opts.jeepPos || null,
      jeepPresent: !!opts.jeepPresent,
    });
    totalArcLen = arcSamples.length ? arcSamples[arcSamples.length - 1].s : 0.0;
    missionArcS = 0.0;
    missionElapsed = 0.0;
    activeTurnNum = 0;

    const s0 = sampleArcAt(0.0);
    if (!s0) { setStandby(); return false; }
    missionPhase = s0.phase;
    const initYaw = Math.atan2(s0.tan[1], s0.tan[0]);
    // Exact matched entry cruise speed (zero startup velocity step -> eliminates initial pitch lunge/rebound!)
    const v0 = s0.spd;
    snapToOrbTarget(s0.pos, [s0.tan[0] * v0, s0.tan[1] * v0, s0.tan[2] * v0], initYaw);
    orbLightFactor = 0.0;
    activeFactor = 0.0;
    return true;
  }

  // ---------------------------------------------------------------------------
  // Fast 3D Lattice A* + String-Pulling + Momentum-Continuous Guided Planner
  // ---------------------------------------------------------------------------
  const ASTAR_NX = 21, ASTAR_NY = 17, ASTAR_NZ = 10;
  const ASTAR_N  = ASTAR_NX * ASTAR_NY * ASTAR_NZ; // 3,570 nodes -> < 1.2 ms
  const ASTAR_ZMIN = -4.25;
  const ASTAR_SX = (GEOFENCE.xMax - GEOFENCE.xMin) / (ASTAR_NX - 1);
  const ASTAR_SY = (GEOFENCE.yMax - GEOFENCE.yMin) / (ASTAR_NY - 1);
  const ASTAR_SZ = (GEOFENCE.zMax - ASTAR_ZMIN) / (ASTAR_NZ - 1);

  const astarG       = new Float32Array(ASTAR_N);
  const astarF       = new Float32Array(ASTAR_N);
  const astarParent  = new Int32Array(ASTAR_N);
  const astarState   = new Uint8Array(ASTAR_N); // 0=unvisited, 1=open, 2=closed
  const astarClear   = new Float32Array(ASTAR_N);
  const astarHeap    = new Int32Array(ASTAR_N);
  const astarHeapPos = new Int32Array(ASTAR_N);

  // Precomputed 26-connected neighbor offsets & Euclidean edge distances
  const ASTAR_NEIGH = [];
  for (let dz = -1; dz <= 1; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0 && dz === 0) continue;
        const dist = Math.hypot(dx * ASTAR_SX, dy * ASTAR_SY, dz * ASTAR_SZ);
        // Gentle preference for natural horizontal rounding over excessive vertical climbs
        const cost = dist + Math.abs(dz) * ASTAR_SZ * 0.14;
        ASTAR_NEIGH.push({ dx, dy, dz, cost });
      }
    }
  }

  function astarNodePos(ix, iy, iz) {
    return [
      GEOFENCE.xMin + ix * ASTAR_SX,
      GEOFENCE.yMin + iy * ASTAR_SY,
      ASTAR_ZMIN + iz * ASTAR_SZ,
    ];
  }

  function astarNearestIdx(p) {
    const ix = clamp(Math.round((p[0] - GEOFENCE.xMin) / ASTAR_SX), 0, ASTAR_NX - 1);
    const iy = clamp(Math.round((p[1] - GEOFENCE.yMin) / ASTAR_SY), 0, ASTAR_NY - 1);
    const iz = clamp(Math.round((p[2] - ASTAR_ZMIN) / ASTAR_SZ), 0, ASTAR_NZ - 1);
    return (iz * ASTAR_NY + iy) * ASTAR_NX + ix;
  }

  function cotSdfGrad(p) {
    const e = 0.06;
    const gx = cotSdf3D([p[0] + e, p[1], p[2]]) - cotSdf3D([p[0] - e, p[1], p[2]]);
    const gy = cotSdf3D([p[0], p[1] + e, p[2]]) - cotSdf3D([p[0], p[1] - e, p[2]]);
    const gz = cotSdf3D([p[0], p[1], p[2] + e]) - cotSdf3D([p[0], p[1], p[2] - e]);
    const l = Math.hypot(gx, gy, gz) || 1.0;
    return [gx / l, gy / l, gz / l];
  }

  // Checks straight 3D segment [a -> b] for obstacle clearance AND geofence compliance
  function isSegmentClear(a, b, minMargin = 0.24, checkFence = true, jeepPos = null, jeepPresent = false) {
    const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const steps = Math.max(2, Math.ceil(d / 0.28));
    const p = [0, 0, 0];
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      p[0] = a[0] + (b[0] - a[0]) * u;
      p[1] = a[1] + (b[1] - a[1]) * u;
      p[2] = a[2] + (b[2] - a[2]) * u;
      if (checkFence && !checkGeofence(p, 0.05).ok) return false;
      if (clearanceMargin(p, jeepPos, jeepPresent) < minMargin) return false;
    }
    return true;
  }

  function projectGuidedSafe(pt, extraMargin = 0.42, jeepPos = null, jeepPresent = false) {
    let out = clampToGeofence(pt);
    out = projectClearOfObstacles(out, extraMargin, jeepPos, jeepPresent);
    out = clampToGeofence(out);
    // One extra pass in case geofence clamp nudged near an obstacle
    if (clearanceMargin(out, jeepPos, jeepPresent) < 0.20) {
      out = projectClearOfObstacles(out, Math.min(extraMargin, 0.30), jeepPos, jeepPresent);
      out = clampToGeofence(out);
    }
    return out;
  }

  // Fast 3D 26-connected A* inside the playable geofence (< 1.5 ms)
  function runLatticeAStar(startP, goalP, jeepPos = null, jeepPresent = false) {
    astarState.fill(0);
    astarClear.fill(-999.0);
    astarParent.fill(-1);
    astarHeapPos.fill(-1);

    const getNodeMargin = (idx, ix, iy, iz) => {
      let m = astarClear[idx];
      if (m < -900.0) {
        const p = astarNodePos(ix, iy, iz);
        if (p[2] < getGroundZ(p[0], p[1]) + GEOFENCE.minAgl - 0.05) {
          m = -10.0;
        } else {
          m = clearanceMargin(p, jeepPos, jeepPresent);
        }
        astarClear[idx] = m;
      }
      return m;
    };

    // Snap start/goal to nearest valid clear lattice nodes
    const findClearAnchor = (pt) => {
      const baseIdx = astarNearestIdx(pt);
      const bix = baseIdx % ASTAR_NX;
      const biy = ((baseIdx / ASTAR_NX) | 0) % ASTAR_NY;
      const biz = (baseIdx / (ASTAR_NX * ASTAR_NY)) | 0;
      let bestIdx = -1, bestScore = 1e9;
      for (let rad = 0; rad <= 3 && bestIdx < 0; rad++) {
        for (let dz = -rad; dz <= rad; dz++) {
          const iz = biz + dz; if (iz < 0 || iz >= ASTAR_NZ) continue;
          for (let dy = -rad; dy <= rad; dy++) {
            const iy = biy + dy; if (iy < 0 || iy >= ASTAR_NY) continue;
            for (let dx = -rad; dx <= rad; dx++) {
              const ix = bix + dx; if (ix < 0 || ix >= ASTAR_NX) continue;
              const idx = (iz * ASTAR_NY + iy) * ASTAR_NX + ix;
              const m = getNodeMargin(idx, ix, iy, iz);
              if (m >= 0.16) {
                const np = astarNodePos(ix, iy, iz);
                const d = Math.hypot(np[0] - pt[0], np[1] - pt[1], np[2] - pt[2]);
                if (d < bestScore) { bestScore = d; bestIdx = idx; }
              }
            }
          }
        }
      }
      return bestIdx;
    };

    const startIdx = findClearAnchor(startP);
    const goalIdx  = findClearAnchor(goalP);
    if (startIdx < 0 || goalIdx < 0) return null;
    if (startIdx === goalIdx) return [startP.slice(), goalP.slice()];

    const gix = goalIdx % ASTAR_NX;
    const giy = ((goalIdx / ASTAR_NX) | 0) % ASTAR_NY;
    const giz = (goalIdx / (ASTAR_NX * ASTAR_NY)) | 0;
    const gPos = astarNodePos(gix, giy, giz);

    let heapSize = 0;
    const heapSwap = (a, b) => {
      const ia = astarHeap[a], ib = astarHeap[b];
      astarHeap[a] = ib; astarHeap[b] = ia;
      astarHeapPos[ib] = a; astarHeapPos[ia] = b;
    };
    const heapPushOrUpdate = (idx, fVal) => {
      let posH = astarHeapPos[idx];
      if (posH < 0) {
        posH = heapSize++;
        astarHeap[posH] = idx;
        astarHeapPos[idx] = posH;
      }
      astarF[idx] = fVal;
      while (posH > 0) {
        const par = (posH - 1) >> 1;
        if (astarF[astarHeap[par]] <= astarF[astarHeap[posH]]) break;
        heapSwap(posH, par);
        posH = par;
      }
    };
    const heapPop = () => {
      const top = astarHeap[0];
      heapSize--;
      astarHeapPos[top] = -1;
      if (heapSize > 0) {
        const last = astarHeap[heapSize];
        astarHeap[0] = last;
        astarHeapPos[last] = 0;
        let p = 0;
        while (true) {
          const l = (p << 1) + 1, r = l + 1;
          let sm = p;
          if (l < heapSize && astarF[astarHeap[l]] < astarF[astarHeap[sm]]) sm = l;
          if (r < heapSize && astarF[astarHeap[r]] < astarF[astarHeap[sm]]) sm = r;
          if (sm === p) break;
          heapSwap(p, sm);
          p = sm;
        }
      }
      return top;
    };

    const six = startIdx % ASTAR_NX;
    const siy = ((startIdx / ASTAR_NX) | 0) % ASTAR_NY;
    const siz = (startIdx / (ASTAR_NX * ASTAR_NY)) | 0;
    const sPos = astarNodePos(six, siy, siz);

    astarG[startIdx] = 0.0;
    astarState[startIdx] = 1;
    heapPushOrUpdate(startIdx, Math.hypot(gPos[0] - sPos[0], gPos[1] - sPos[1], gPos[2] - sPos[2]));

    let found = false;
    let iters = 0;
    while (heapSize > 0 && iters++ < 2800) {
      const cur = heapPop();
      if (cur === goalIdx) { found = true; break; }
      astarState[cur] = 2;

      const cx = cur % ASTAR_NX;
      const cy = ((cur / ASTAR_NX) | 0) % ASTAR_NY;
      const cz = (cur / (ASTAR_NX * ASTAR_NY)) | 0;
      const curG = astarG[cur];

      for (let k = 0; k < ASTAR_NEIGH.length; k++) {
        const nb = ASTAR_NEIGH[k];
        const nx = cx + nb.dx, ny = cy + nb.dy, nz = cz + nb.dz;
        if (nx < 0 || nx >= ASTAR_NX || ny < 0 || ny >= ASTAR_NY || nz < 0 || nz >= ASTAR_NZ) continue;
        const nIdx = (nz * ASTAR_NY + ny) * ASTAR_NX + nx;
        if (astarState[nIdx] === 2) continue;

        const m = getNodeMargin(nIdx, nx, ny, nz);
        if (m < 0.22) continue; // strict proprioceptive obstacle clearance!

        // Soft proximity cost encourages graceful wide corridors around stone walls, chimney, pole & cables
        const proxPen = m < 1.15 ? 1.55 * (1.15 - m) * (1.15 - m) : 0.0;
        const tentG = curG + nb.cost + proxPen;

        if (astarState[nIdx] === 0 || tentG < astarG[nIdx]) {
          astarG[nIdx] = tentG;
          astarParent[nIdx] = cur;
          astarState[nIdx] = 1;
          const np = astarNodePos(nx, ny, nz);
          const hVal = Math.hypot(gPos[0] - np[0], gPos[1] - np[1], gPos[2] - np[2]) * 1.04;
          heapPushOrUpdate(nIdx, tentG + hVal);
        }
      }
    }

    if (!found) return null;

    // Reconstruct raw lattice polyline
    const rawPts = [];
    let c = goalIdx;
    while (c >= 0) {
      const ix = c % ASTAR_NX;
      const iy = ((c / ASTAR_NX) | 0) % ASTAR_NY;
      const iz = (c / (ASTAR_NX * ASTAR_NY)) | 0;
      rawPts.push(astarNodePos(ix, iy, iz));
      c = astarParent[c];
    }
    rawPts.reverse();
    rawPts[0] = startP.slice();
    rawPts[rawPts.length - 1] = goalP.slice();

    // Greedy 3D string-pulling shortcutting (eliminates zig-zag lattice artifacts cleanly!)
    const pulled = [rawPts[0]];
    let anchor = 0;
    while (anchor < rawPts.length - 1) {
      let farthest = anchor + 1;
      for (let j = rawPts.length - 1; j > anchor + 1; j--) {
        if (isSegmentClear(rawPts[anchor], rawPts[j], 0.28, true, jeepPos, jeepPresent)) {
          farthest = j;
          break;
        }
      }
      pulled.push(rawPts[farthest]);
      anchor = farthest;
    }
    return pulled;
  }

  // Bake a momentum-continuous, obstacle-cleared, arrival-flaring 3D trajectory for guided mode
  function bakeGuidedArc(ctrlPts, {
    startVel = [0, 0, 0],
    cruiseSpd = 2.9,
    lookPoi = null,
    label = "guided transit",
    enforceFence = true,
    jeepPos = null,
    jeepPresent = false,
  }) {
    if (!ctrlPts || ctrlPts.length < 2) return [];
    const pts = ctrlPts.map(p => p.slice());

    // Momentum continuity when user clicks a new target mid-flight:
    // insert a gentle velocity-aligned tangent lead if currently moving fast & not sharply reversing!
    const vStartMag = Math.hypot(startVel[0], startVel[1], startVel[2]);
    if (vStartMag > 0.55) {
      const dx0 = pts[1][0] - pts[0][0], dy0 = pts[1][1] - pts[0][1], dz0 = pts[1][2] - pts[0][2];
      const leg0 = Math.hypot(dx0, dy0, dz0);
      if (leg0 > 2.4) {
        const dotV = (startVel[0] * dx0 + startVel[1] * dy0 + startVel[2] * dz0) / (vStartMag * leg0);
        if (dotV > -0.35) {
          const leadLen = clamp(vStartMag * 0.38, 0.45, Math.min(1.25, leg0 * 0.35));
          let leadPt = [
            pts[0][0] + (startVel[0] / vStartMag) * leadLen,
            pts[0][1] + (startVel[1] / vStartMag) * leadLen,
            pts[0][2] + (startVel[2] / vStartMag) * leadLen,
          ];
          if (enforceFence) leadPt = projectGuidedSafe(leadPt, 0.32, jeepPos, jeepPresent);
          else leadPt = projectClearOfObstacles(leadPt, 0.32, jeepPos, jeepPresent);
          if (isSegmentClear(pts[0], leadPt, 0.18, enforceFence, jeepPos, jeepPresent) &&
              isSegmentClear(leadPt, pts[1], 0.18, enforceFence, jeepPos, jeepPresent)) {
            pts.splice(1, 0, leadPt);
          }
        }
      }
    }

    const n = pts.length;
    const raw = [];
    for (let i = 0; i < n - 1; i++) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[i];
      const p2 = pts[i + 1];
      const p3 = pts[Math.min(n - 1, i + 2)];
      const chord = Math.hypot(p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]);
      const steps = Math.max(4, Math.ceil(chord / 0.24));
      const startJ = i === 0 ? 0 : 1;
      for (let j = startJ; j <= steps; j++) {
        const u = j / steps;
        let p = catmullRom(p0, p1, p2, p3, u);
        if (i === 0 && j === 0) {
          p = pts[0].slice();
        } else if (i === n - 2 && j === steps) {
          p = pts[n - 1].slice();
        } else {
          p = enforceFence
            ? projectGuidedSafe(p, 0.42, jeepPos, jeepPresent)
            : projectClearOfObstacles(p, 0.42, jeepPos, jeepPresent);
        }
        raw.push({
          s: 0.0,
          p,
          spd: cruiseSpd,
          phase: label,
          turn: 0,
          poi: lookPoi,
          cotExp: 0.0,
          slowPass: false,
        });
      }
    }

    // 8-pass Laplacian smoothing keeping exact start & clicked goal locked while preserving clearance
    for (let pass = 0; pass < 8; pass++) {
      const next = raw.map(r => r.p.slice());
      for (let i = 1; i < raw.length - 1; i++) {
        const a = raw[i - 1].p, b = raw[i].p, c = raw[i + 1].p;
        const sm = [
          b[0] * 0.50 + (a[0] + c[0]) * 0.25,
          b[1] * 0.50 + (a[1] + c[1]) * 0.25,
          b[2] * 0.50 + (a[2] + c[2]) * 0.25,
        ];
        next[i] = enforceFence
          ? projectGuidedSafe(sm, 0.42, jeepPos, jeepPresent)
          : projectClearOfObstacles(sm, 0.42, jeepPos, jeepPresent);
      }
      for (let i = 1; i < raw.length - 1; i++) raw[i].p = next[i];
    }

    // Exact cumulative arc length
    let cum = 0.0;
    raw[0].s = 0.0;
    for (let i = 1; i < raw.length; i++) {
      cum += Math.hypot(
        raw[i].p[0] - raw[i - 1].p[0],
        raw[i].p[1] - raw[i - 1].p[1],
        raw[i].p[2] - raw[i - 1].p[2],
      );
      raw[i].s = cum;
    }
    const totalS = Math.max(cum, 0.05);

    // Curvature speed ceiling + smooth kinematic departure & arrival deceleration flare!
    const aLatMax = 1.65; // m/s^2 natural coaxial banked turn limit
    const aAcc    = 1.45; // m/s^2 smooth departure ramp
    const aDec    = 1.15; // m/s^2 calm nose-up arrival flare into hover
    // Forward speed component along initial tangent
    const t0x = raw[Math.min(2, raw.length - 1)].p[0] - raw[0].p[0];
    const t0y = raw[Math.min(2, raw.length - 1)].p[1] - raw[0].p[1];
    const t0z = raw[Math.min(2, raw.length - 1)].p[2] - raw[0].p[2];
    const t0l = Math.hypot(t0x, t0y, t0z) || 1.0;
    const vInitProj = Math.max(0.45, (startVel[0] * t0x + startVel[1] * t0y + startVel[2] * t0z) / t0l);

    for (let i = 0; i < raw.length; i++) {
      const sHere = raw[i].s;
      const sRem  = Math.max(0.0, totalS - sHere);
      let vLim = cruiseSpd;
      if (i > 0 && i < raw.length - 1) {
        const a = raw[i - 1].p, b = raw[i].p, c = raw[i + 1].p;
        const v1x = b[0] - a[0], v1y = b[1] - a[1], v1z = b[2] - a[2];
        const v2x = c[0] - b[0], v2y = c[1] - b[1], v2z = c[2] - b[2];
        const l1 = Math.hypot(v1x, v1y, v1z) || 1e-4;
        const l2 = Math.hypot(v2x, v2y, v2z) || 1e-4;
        const cosT = clamp((v1x * v2x + v1y * v2y + v1z * v2z) / (l1 * l2), -1.0, 1.0);
        const kappa = Math.acos(cosT) / Math.max(0.5 * (l1 + l2), 0.14);
        if (kappa > 0.05) vLim = Math.min(vLim, Math.sqrt(aLatMax / kappa));
      }
      const vDepart = Math.sqrt(vInitProj * vInitProj + 2.0 * aAcc * sHere);
      const vArrive = Math.sqrt(2.0 * aDec * sRem);
      raw[i].spd = Math.min(vLim, vDepart, vArrive);
    }
    raw[raw.length - 1].spd = 0.0;

    // 8-pass gentle speed smoothing while preserving zero-speed arrival endpoint
    for (let pass = 0; pass < 8; pass++) {
      const nextSpd = raw.map(r => r.spd);
      for (let i = 1; i < raw.length - 1; i++) {
        nextSpd[i] = Math.min(raw[i].spd, raw[i].spd * 0.50 + (raw[i - 1].spd + raw[i + 1].spd) * 0.25);
      }
      for (let i = 1; i < raw.length - 1; i++) raw[i].spd = nextSpd[i];
    }

    // C2-smoothed unit tangents & feedforward accelerations
    for (let i = 0; i < raw.length; i++) {
      const i0 = Math.max(0, i - 2), i1 = Math.min(raw.length - 1, i + 2);
      const tx = raw[i1].p[0] - raw[i0].p[0];
      const ty = raw[i1].p[1] - raw[i0].p[1];
      const tz = raw[i1].p[2] - raw[i0].p[2];
      const tl = Math.hypot(tx, ty, tz) || 1.0;
      raw[i].tan = [tx / tl, ty / tl, tz / tl];
    }
    for (let pass = 0; pass < 6; pass++) {
      const nextTan = raw.map(r => r.tan.slice());
      for (let i = 1; i < raw.length - 1; i++) {
        const a = raw[i - 1].tan, b = raw[i].tan, c = raw[i + 1].tan;
        const tx = b[0] * 0.50 + (a[0] + c[0]) * 0.25;
        const ty = b[1] * 0.50 + (a[1] + c[1]) * 0.25;
        const tz = b[2] * 0.50 + (a[2] + c[2]) * 0.25;
        const tl = Math.hypot(tx, ty, tz) || 1.0;
        nextTan[i] = [tx / tl, ty / tl, tz / tl];
      }
      for (let i = 1; i < raw.length - 1; i++) raw[i].tan = nextTan[i];
    }
    for (let i = 0; i < raw.length; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(raw.length - 1, i + 1);
      const ds = Math.max(raw[i1].s - raw[i0].s, 0.05);
      const v0 = raw[i0].spd, v1 = raw[i1].spd;
      const vMid = Math.max(raw[i].spd, 0.55);
      const dtEst = ds / vMid;
      raw[i].acc = [
        clamp((raw[i1].tan[0] * v1 - raw[i0].tan[0] * v0) / dtEst, -1.7, 1.7),
        clamp((raw[i1].tan[1] * v1 - raw[i0].tan[1] * v0) / dtEst, -1.7, 1.7),
        clamp((raw[i1].tan[2] * v1 - raw[i0].tan[2] * v0) / dtEst, -1.4, 1.4),
      ];
    }
    raw[raw.length - 1].acc = [0, 0, 0];
    return raw;
  }

  // Surface-aware 3D camera-ray resolver for user point-and-click guidance
  function resolveGuidedRay(rayOrig, rayDir, { jeepPos = null, jeepPresent = false } = {}) {
    const dirL = Math.hypot(rayDir[0], rayDir[1], rayDir[2]) || 1.0;
    const dx = rayDir[0] / dirL, dy = rayDir[1] / dirL, dz = rayDir[2] / dirL;

    let hitKind = null;
    let hitPt = null;
    let hitNormal = [0, -1, 0.2];
    let hitLabel = "clearing hover";

    const sampleAt = (t) => [rayOrig[0] + dx * t, rayOrig[1] + dy * t, rayOrig[2] + dz * t];

    // March camera ray from 3.5m to 165m against all Scene 03 hard surfaces, opposite-ridge forest & terrain DEM
    let tPrev = 3.2;
    let t = 3.5;
    while (t <= 165.0) {
      const p = sampleAt(t);

      // 1. Stone cottage / workshop / roof / chimney SDF (within clearing depth)
      if (t < 32.0) {
        const dCot = cotSdf3D(p);
        if (dCot <= 0.05) {
          let lo = tPrev, hi = t;
          for (let b = 0; b < 6; b++) {
            const mid = 0.5 * (lo + hi);
            if (cotSdf3D(sampleAt(mid)) <= 0.02) hi = mid; else lo = mid;
          }
          hitPt = sampleAt(hi);
          hitNormal = cotSdfGrad(hitPt);
          hitKind = "cottage";
          const [hs, ht] = worldToCotST(hitPt[0], hitPt[1]);
          if (hitPt[2] > -1.35) hitLabel = "roof & chimney inspection";
          else if (hs > 2.0 && ht < 0.4) hitLabel = "workshop window inspection";
          else hitLabel = "cottage wall inspection";
          break;
        }

        // 2. Utility pole
        const dPole = segDist3D(p, poleCap.base, poleCap.top) - poleCap.r;
        if (dPole <= 0.10) {
          hitPt = p;
          const rx = p[0] - poleCap.base[0], ry = p[1] - poleCap.base[1];
          const rl = Math.hypot(rx, ry) || 1.0;
          hitNormal = [rx / rl, ry / rl, 0.15];
          hitKind = "pole";
          hitLabel = "utility pole inspection";
          break;
        }

        // 3. Foreground hero Sitka trunks
        let trunkHit = false;
        for (let i = 0; i < trunkCaps.length; i++) {
          const tr = trunkCaps[i];
          if (segDist3D(p, tr.base, tr.top) - tr.r <= 0.12) {
            hitPt = p;
            const rx = p[0] - tr.base[0], ry = p[1] - tr.base[1];
            const rl = Math.hypot(rx, ry) || 1.0;
            hitNormal = [rx / rl, ry / rl, 0.15];
            hitKind = "trunk";
            hitLabel = "sitka trunk standoff";
            trunkHit = true;
            break;
          }
        }
        if (trunkHit) break;

        // 4. Live Micro-Jeep
        if (jeepPresent && jeepPos) {
          const dJxy = Math.hypot(p[0] - jeepPos[0], p[1] - jeepPos[1]) - 1.45;
          const dJz  = Math.max((jeepPos[2] - 0.1) - p[2], p[2] - (jeepPos[2] + 1.75));
          if (Math.max(dJxy, dJz) <= 0.08) {
            hitPt = p;
            const rx = p[0] - jeepPos[0], ry = p[1] - jeepPos[1];
            const rl = Math.hypot(rx, ry) || 1.0;
            hitNormal = [rx / rl, ry / rl, 0.45];
            hitKind = "jeep";
            hitLabel = "micro-jeep inspection";
            break;
          }
        }
      }

      // 5. Full valley & opposite-ridge forest trees (catches opposite hillside treeline cleanly!)
      let treeHit = false;
      const treeList = farForestCaps.length ? farForestCaps : forestCaps;
      for (let i = 0; i < treeList.length; i++) {
        const ft = treeList[i];
        if (Math.abs(p[0] - ft.x) > ft.rCrown + 0.3 || Math.abs(p[1] - ft.y) > ft.rCrown + 0.3) continue;
        const zc = clamp(p[2], ft.z0, ft.z1);
        const hFrac = (zc - ft.z0) / Math.max(ft.z1 - ft.z0, 1.0);
        const rad = hFrac < 0.22 ? ft.rTrunk : ft.rCrown * (1.0 - 0.65 * clamp((hFrac - 0.22) / 0.78, 0.0, 1.0));
        if (Math.hypot(p[0] - ft.x, p[1] - ft.y, p[2] - zc) - rad <= 0.20) {
          hitPt = p;
          hitKind = "forest";
          treeHit = true;
          break;
        }
      }
      if (treeHit) break;

      // 6. Real Terrain DEM
      const gz = getGroundZ(p[0], p[1]);
      if (p[2] <= gz + 0.04) {
        let lo = tPrev, hi = t;
        for (let b = 0; b < 6; b++) {
          const mid = 0.5 * (lo + hi);
          const pm = sampleAt(mid);
          if (pm[2] <= getGroundZ(pm[0], pm[1]) + 0.01) hi = mid; else lo = mid;
        }
        hitPt = sampleAt(hi);
        hitKind = "terrain";
        hitLabel = hitPt[1] < 13.5 ? "fern clearing hover" : "highland track hover";
        break;
      }

      tPrev = t;
      t += t < 26.0 ? 0.14 : (t < 60.0 ? 0.42 : 1.05);
    }

    // Strict Out-of-Bounds Rejection (opposite hill, far valley forest, off-screen woods, near-camera, ceiling!)
    if (hitKind === "forest" || hitKind === "terrain") {
      if (hitPt[1] > GEOFENCE.yMax + 0.35) {
        return { accepted: false, reason: "OPPOSITE HILL · OUT OF BOUNDS", hitPt };
      }
      if (hitPt[1] < GEOFENCE.yMin - 0.45) {
        return { accepted: false, reason: "TOO CLOSE TO CAMERA", hitPt };
      }
      if (hitPt[0] < GEOFENCE.xMin - 0.55) {
        return { accepted: false, reason: "LEFT WOODS · OUT OF BOUNDS", hitPt };
      }
      if (hitPt[0] > GEOFENCE.xMax + 0.55) {
        return { accepted: false, reason: "RIGHT BOUNDARY · OUT OF BOUNDS", hitPt };
      }
    }

    let rawGoal = null;
    let lookPoi = null;

    if (hitKind === "cottage") {
      // Proprioceptive standoff along outward wall/roof normal: keeps full 1.1m body well clear of stone/glass!
      const nl = Math.hypot(hitNormal[0], hitNormal[1], hitNormal[2]) || 1.0;
      const nx = hitNormal[0] / nl, ny = hitNormal[1] / nl, nz = Math.max(hitNormal[2] / nl, 0.04);
      const nl2 = Math.hypot(nx, ny, nz) || 1.0;
      rawGoal = [
        hitPt[0] + (nx / nl2) * 2.35,
        hitPt[1] + (ny / nl2) * 2.35,
        hitPt[2] + (nz / nl2) * 2.35 + 0.15,
      ];
      lookPoi = hitPt.slice();
    } else if (hitKind === "pole" || hitKind === "trunk") {
      const nl = Math.hypot(hitNormal[0], hitNormal[1], hitNormal[2]) || 1.0;
      rawGoal = [
        hitPt[0] + (hitNormal[0] / nl) * 1.85,
        hitPt[1] + (hitNormal[1] / nl) * 1.85,
        hitPt[2] + 0.35,
      ];
      lookPoi = hitPt.slice();
    } else if (hitKind === "jeep") {
      const nl = Math.hypot(hitNormal[0], hitNormal[1], hitNormal[2]) || 1.0;
      rawGoal = [
        hitPt[0] + (hitNormal[0] / nl) * 2.55,
        hitPt[1] + (hitNormal[1] / nl) * 2.55,
        hitPt[2] + 1.15,
      ];
      lookPoi = [jeepPos[0], jeepPos[1], jeepPos[2] + 0.85];
    } else if (hitKind === "forest") {
      // Near-perimeter tree inside geofence -> pull slightly toward clearing center
      const rx = 3.5 - hitPt[0], ry = 13.0 - hitPt[1];
      const rl = Math.hypot(rx, ry) || 1.0;
      rawGoal = [hitPt[0] + (rx / rl) * 2.0, hitPt[1] + (ry / rl) * 2.0, clamp(hitPt[2], -2.5, 2.2)];
      lookPoi = hitPt.slice();
      hitLabel = "tree-edge standoff";
    } else if (hitKind === "terrain") {
      rawGoal = [hitPt[0], hitPt[1], hitPt[2] + 1.28];
      lookPoi = [hitPt[0], hitPt[1], hitPt[2] + 0.25];
    } else {
      // Ray missed all clearing & valley surfaces -> aiming at distant misty mountain ridge or high sky!
      if (Math.abs(dy) < 0.05) {
        return { accepted: false, reason: "AIRSPACE CEILING · OUT OF BOUNDS", hitPt: null };
      }
      const yPlane = 13.5;
      const tSky = (yPlane - rayOrig[1]) / dy;
      if (tSky < 4.5 || tSky > 32.0) {
        return { accepted: false, reason: "AIRSPACE CEILING · OUT OF BOUNDS", hitPt: null };
      }
      const pSky = sampleAt(tSky);
      // Above clearing corridor (z > 1.55m at y=13.5m) is the distant misty opposite mountain / sky backdrop!
      if (pSky[2] > 1.55 || dz > 0.08) {
        const msg = dz > 0.28 ? "AIRSPACE CEILING · OUT OF BOUNDS" : "OPPOSITE HILL · OUT OF BOUNDS";
        return { accepted: false, reason: msg, hitPt: pSky };
      }
      if (pSky[0] < GEOFENCE.xMin - 0.5 || pSky[0] > GEOFENCE.xMax + 0.5) {
        return { accepted: false, reason: "FLIGHT CORRIDOR · OUT OF BOUNDS", hitPt: pSky };
      }
      rawGoal = clampToGeofence(pSky);
      hitPt = rawGoal.slice();
      lookPoi = [4.4, 15.6, -2.5];
      hitLabel = "clearing air hover";
    }

    // Check geofence on resolved standoff goal (e.g. back of cottage right near yMax)
    const preFence = checkGeofence(rawGoal, 0.85);
    if (!preFence.ok) {
      return { accepted: false, reason: preFence.reason, hitPt };
    }
    const safeGoal = projectGuidedSafe(rawGoal, 0.42, jeepPos, jeepPresent);
    if (!checkGeofence(safeGoal, 0.05).ok || clearanceMargin(safeGoal, jeepPos, jeepPresent) < 0.14) {
      return { accepted: false, reason: "BLOCKED · NO SAFE CLEARANCE", hitPt };
    }

    return {
      accepted: true,
      reason: "",
      goalPos: safeGoal,
      lookPoi,
      hitPt,
      hitKind,
      label: hitLabel,
    };
  }

  function commandGuidedPoint(worldPt, lookPoi = null, opts = {}) {
    const t0 = performance.now();
    const jeepPos = opts.jeepPos || null;
    const jeepPresent = !!opts.jeepPresent;
    const enforceFence = opts.enforceFence !== false;
    const windSpd = opts.windSpd ?? 3.4;
    const squall = !!opts.squall;

    if (enforceFence) {
      const gf = checkGeofence(worldPt, 0.65);
      if (!gf.ok) return { accepted: false, reason: gf.reason };
    }
    const safeGoal = enforceFence
      ? projectGuidedSafe(worldPt, 0.42, jeepPos, jeepPresent)
      : projectClearOfObstacles(worldPt, 0.42, jeepPos, jeepPresent);

    if (enforceFence && clearanceMargin(safeGoal, jeepPos, jeepPresent) < 0.14) {
      return { accepted: false, reason: "BLOCKED · NO SAFE CLEARANCE" };
    }

    const curOrb = [orbWorldPos[0], orbWorldPos[1], orbWorldPos[2]];
    const directDist = Math.hypot(
      safeGoal[0] - curOrb[0],
      safeGoal[1] - curOrb[1],
      safeGoal[2] - curOrb[2],
    );

    let ctrlPts = null;
    const startOutsideRight = curOrb[0] > GEOFENCE.xMax;

    if (directDist < 0.45) {
      // Very close re-click: gently shift hover goal without full replan
      guidedGoal = safeGoal.slice();
      guidedLookPoi = lookPoi ? lookPoi.slice() : guidedLookPoi;
      guidedHitPt = opts.hitPt ? opts.hitPt.slice() : safeGoal.slice();
      guidedLabel = opts.label || "holding position";
      guidedInTransit = false;
      guidedPathPreview = [];
      arcSamples = [];
      totalArcLen = 0.0;
      missionArcS = 0.0;
      missionPhase = `guided · ${guidedLabel}`;
      guidedLastPlanMs = performance.now() - t0;
      return { accepted: true, reason: "", goalPos: safeGoal, lookPoi: guidedLookPoi, hitPt: guidedHitPt, pathLen: directDist, planMs: guidedLastPlanMs };
    }

    if (startOutsideRight) {
      // Smooth entry from off-screen right into the geofence, then A* to goal if needed
      const entryGate = projectGuidedSafe([11.8, clamp(curOrb[1], 9.8, 12.6), -2.45], 0.45, jeepPos, jeepPresent);
      if (isSegmentClear(entryGate, safeGoal, 0.28, true, jeepPos, jeepPresent)) {
        ctrlPts = [curOrb, entryGate, safeGoal];
      } else {
        const sub = runLatticeAStar(entryGate, safeGoal, jeepPos, jeepPresent);
        ctrlPts = sub ? [curOrb, ...sub] : [curOrb, entryGate, safeGoal];
      }
    } else if (isSegmentClear(curOrb, safeGoal, 0.28, enforceFence, jeepPos, jeepPresent)) {
      ctrlPts = [curOrb, safeGoal];
    } else {
      const startClamped = projectGuidedSafe(curOrb, 0.24, jeepPos, jeepPresent);
      const astarPts = runLatticeAStar(startClamped, safeGoal, jeepPos, jeepPresent);
      if (!astarPts) {
        return { accepted: false, reason: "PATH BLOCKED · OBSTACLE BARRIER" };
      }
      ctrlPts = astarPts;
      ctrlPts[0] = curOrb.slice();
    }

    const windExtra = clamp((windSpd - 3.5) * 0.10 + (squall ? 0.35 : 0.0), 0.0, 0.9);
    const cruiseSpd = clamp((2.35 + Math.min(directDist, 12.0) * 0.09) * (1.0 - 0.10 * windExtra), 2.15, 3.35);

    const baked = bakeGuidedArc(ctrlPts, {
      startVel: vel,
      cruiseSpd,
      lookPoi: lookPoi || opts.hitPt || safeGoal,
      label: opts.label || "guided transit",
      enforceFence: !startOutsideRight && enforceFence,
      jeepPos,
      jeepPresent,
    });
    if (baked.length < 2) {
      return { accepted: false, reason: "TRAJECTORY PLAN FAILED" };
    }

    flightMode = "guided";
    recalling = false;
    arcSamples = baked;
    totalArcLen = baked[baked.length - 1].s;
    missionArcS = 0.0;
    guidedGoal = baked[baked.length - 1].p.slice();
    guidedLookPoi = lookPoi ? lookPoi.slice() : (opts.hitPt ? opts.hitPt.slice() : [4.4, 15.6, -2.8]);
    guidedHitPt = opts.hitPt ? opts.hitPt.slice() : guidedGoal.slice();
    guidedLabel = opts.label || "guided transit";
    guidedInTransit = true;
    guidedCommandCount++;
    missionPhase = `guided · ${guidedLabel}`;

    // Build crisp downsampled 3D preview polyline (max ~28 points) for minimal HUD path visualization
    const stepIdx = Math.max(1, Math.floor((baked.length - 1) / 26));
    const prev = [];
    for (let i = 0; i < baked.length; i += stepIdx) prev.push(baked[i].p.slice());
    const lastP = baked[baked.length - 1].p;
    if (prev.length === 0 || Math.hypot(prev[prev.length - 1][0] - lastP[0], prev[prev.length - 1][1] - lastP[1], prev[prev.length - 1][2] - lastP[2]) > 0.05) {
      prev.push(lastP.slice());
    }
    guidedPathPreview = prev;
    guidedLastPlanMs = performance.now() - t0;

    return {
      accepted: true,
      reason: "",
      goalPos: guidedGoal.slice(),
      lookPoi: guidedLookPoi.slice(),
      hitPt: guidedHitPt.slice(),
      pathLen: totalArcLen,
      waypoints: ctrlPts.length,
      planMs: guidedLastPlanMs,
      label: guidedLabel,
    };
  }

  function commandGuidedRay(rayOrig, rayDir, opts = {}) {
    const res = resolveGuidedRay(rayOrig, rayDir, opts);
    if (!res.accepted) return res;
    return commandGuidedPoint(res.goalPos, res.lookPoi, {
      ...opts,
      hitPt: res.hitPt,
      label: res.label,
    });
  }

  function startGuidedMode(opts = {}) {
    const jeepPos = opts.jeepPos || null;
    const jeepPresent = !!opts.jeepPresent;
    recalling = false;
    activeTurnNum = 0;
    guidedMinBodyDist = 99.0;

    if (flightMode === "standby") {
      // Spawn smoothly off-screen right & glide into a welcoming ready hover in the front clearing
      const entryStart = [18.8, 11.4, -2.35];
      snapToOrbTarget(entryStart, [-2.2, -0.1, 0.0], Math.PI);
      orbLightFactor = 0.0;
      activeFactor = 0.0;
      flightMode = "guided";
      const readyHover = projectGuidedSafe([4.8, 10.6, -2.55], 0.45, jeepPos, jeepPresent);
      return commandGuidedPoint(readyHover, [4.6, 15.8, -3.4], {
        ...opts,
        hitPt: readyHover,
        label: "entering · click scene to lead",
      });
    }

    // Already airborne (survey or manual or guided): smoothly brake into hover right where we are!
    flightMode = "guided";
    const curSafe = projectGuidedSafe([
      orbWorldPos[0] + clamp(vel[0] * 0.42, -1.2, 1.2),
      orbWorldPos[1] + clamp(vel[1] * 0.42, -1.2, 1.2),
      orbWorldPos[2] + clamp(vel[2] * 0.25, -0.5, 0.5),
    ], 0.42, jeepPos, jeepPresent);
    return commandGuidedPoint(curSafe, [4.6, 15.8, -3.4], {
      ...opts,
      hitPt: curSafe,
      label: "ready · click scene to lead",
    });
  }

  function stepGuidedReference(dt, { windVecW, squall, jeepPos, jeepPresent }) {
    missionElapsed += dt;
    // Fade orb & downwash smoothly when entering from off-screen right
    const xVis = smoothstep(18.6, 13.4, orbWorldPos[0]);
    orbLightFactor += (xVis - orbLightFactor) * (1.0 - Math.exp(-dt * 4.0));
    activeFactor   += (smoothstep(18.0, 12.8, orbWorldPos[0]) - activeFactor) * (1.0 - Math.exp(-dt * 4.8));

    if (guidedInTransit && arcSamples.length >= 2 && totalArcLen > 0.05) {
      const curS = sampleArcAt(missionArcS);
      if (curS) {
        const windMag = Math.hypot(windVecW?.[0] || 0, windVecW?.[1] || 0);
        const weatherPace = clamp(1.0 - Math.max(0, windMag - 6.0) * 0.020, 0.84, 1.05);
        const lag = Math.hypot(
          curS.pos[0] - orbWorldPos[0],
          curS.pos[1] - orbWorldPos[1],
          curS.pos[2] - orbWorldPos[2],
        );
        const tetherPace = clamp(1.0 - Math.max(0.0, lag - 1.35) * 0.30, 0.45, 1.0);
        // Smooth arrival closure floor in the final 0.35m so asymptotic v->0 never stalls short
        const sRem = Math.max(0.0, totalArcLen - missionArcS);
        const advanceSpd = sRem < 0.40 ? Math.max(curS.spd, 0.32) : Math.max(curS.spd, 0.18);
        missionArcS += advanceSpd * weatherPace * tetherPace * dt;

        if (missionArcS < totalArcLen - 0.03) {
          const sNow = sampleArcAt(missionArcS);
          const tgtOrbPos = projectClearOfObstacles(sNow.pos, 0.24, jeepPos, jeepPresent);
          const vScale = weatherPace * tetherPace;
          const vMag = sNow.spd * vScale;
          const tgtVel = [sNow.tan[0] * vMag, sNow.tan[1] * vMag, sNow.tan[2] * vMag];
          const aScale = vScale * vScale;
          const tgtAcc = [sNow.acc[0] * aScale, sNow.acc[1] * aScale, sNow.acc[2] * aScale];

          // Blend heading naturally from velocity track during cruise -> inspection POI during final flare!
          let desiredYawRaw = Math.atan2(sNow.tan[1], sNow.tan[0]);
          if (guidedLookPoi) {
            const dxP = guidedLookPoi[0] - tgtOrbPos[0], dyP = guidedLookPoi[1] - tgtOrbPos[1];
            if (Math.hypot(dxP, dyP) > 0.35) {
              const poiYaw = Math.atan2(dyP, dxP);
              const flareBlend = smoothstep(2.6, 0.35, sRem);
              const diff = wrapAngle(poiYaw - desiredYawRaw);
              desiredYawRaw = wrapAngle(desiredYawRaw + diff * (0.28 + 0.72 * flareBlend));
            }
          }
          const yawStep = clamp(wrapAngle(desiredYawRaw - refYawF), -1.35 * dt, 1.35 * dt);
          refYawF = wrapAngle(refYawF + yawStep);

          missionPhase = `guided · ${guidedLabel}`;
          return {
            tgtOrbPos,
            tgtVel,
            tgtAcc,
            desiredYaw: refYawF,
            lookTargetW: guidedLookPoi,
          };
        }
      }
      // Arrived cleanly at clicked target -> hold hover!
      guidedInTransit = false;
      missionArcS = totalArcLen;
    }

    // Hover hold at guidedGoal with dynamic Jeep/obstacle yielding and subtle wind-alive poise
    const holdRaw = guidedGoal || clampToGeofence([orbWorldPos[0], orbWorldPos[1], orbWorldPos[2]]);
    const holdSafe = projectGuidedSafe(holdRaw, 0.34, jeepPos, jeepPresent);
    guidedGoal = holdSafe;

    if (guidedLookPoi) {
      const dxP = guidedLookPoi[0] - holdSafe[0], dyP = guidedLookPoi[1] - holdSafe[1];
      if (Math.hypot(dxP, dyP) > 0.35) {
        const poiYaw = Math.atan2(dyP, dxP);
        const yawStep = clamp(wrapAngle(poiYaw - refYawF), -1.15 * dt, 1.15 * dt);
        refYawF = wrapAngle(refYawF + yawStep);
      }
    }
    missionPhase = "guided · holding (click to lead)";
    return {
      tgtOrbPos: holdSafe,
      tgtVel: [0.0, 0.0, 0.0],
      tgtAcc: [0.0, 0.0, 0.0],
      desiredYaw: refYawF,
      lookTargetW: guidedLookPoi,
    };
  }

  function recallToRight() {
    if ((flightMode !== "survey" && flightMode !== "guided") || recalling) return false;
    flightMode = "survey";
    guidedInTransit = false;
    guidedPathPreview = [];
    recalling = true;
    const cur = projectClearOfObstacles([orbWorldPos[0], orbWorldPos[1], orbWorldPos[2]], 0.20);
    const [curS, curT] = worldToCotST(cur[0], cur[1]);
    const exitWps = [{ p: cur, spd: 2.5, phase: "recalling · breaking off", turn: activeTurnNum, poi: null, cotExp: 0 }];
    if (curT > -0.5) {
      if (curS < 1.2 && curT < 3.2) {
        exitWps.push({ p: cotToWorld(-2.8, -5.0, Math.max(cur[2], -2.4)), spd: 2.7, phase: "recalling · clearing front gable", turn: activeTurnNum, poi: null, cotExp: 0.4 });
        exitWps.push({ p: cotToWorld(+6.8, -5.2, -2.5), spd: 3.0, phase: "recalling · crossing front yard", turn: activeTurnNum, poi: null, cotExp: 0.3 });
      } else {
        if (curS < 7.5) {
          exitWps.push({ p: cotToWorld(+9.6, Math.max(curT, 6.4), Math.max(cur[2], -1.5)), spd: 2.8, phase: "recalling · clearing rear ridge", turn: activeTurnNum, poi: null, cotExp: 0.5 });
        }
        exitWps.push({ p: cotToWorld(+11.2, +0.4, Math.max(cur[2], -2.1)), spd: 3.0, phase: "recalling · clearing east flank", turn: activeTurnNum, poi: null, cotExp: 0.4 });
      }
    } else if (curS < 5.5) {
      exitWps.push({ p: cotToWorld(+6.8, -5.2, Math.max(cur[2], -2.7)), spd: 2.9, phase: "recalling · sweeping front apron", turn: activeTurnNum, poi: null, cotExp: 0.3 });
    }
    exitWps.push({ p: [12.8, 11.2, -2.70], spd: 3.4, phase: "recalling · departing right", turn: activeTurnNum, poi: null, cotExp: 0, agl: 1.30 });
    exitWps.push({ p: [17.2, 12.2, -2.20], spd: 3.8, phase: "recalling · exiting frame", turn: activeTurnNum, poi: null, cotExp: 0 });
    exitWps.push({ p: [21.8, 12.8, -1.90], spd: 4.1, phase: "clearing off-screen right", turn: activeTurnNum, poi: null, cotExp: 0 });
    arcSamples = bakeArcPath(exitWps);
    totalArcLen = arcSamples.length ? arcSamples[arcSamples.length - 1].s : 0.0;
    missionArcS = 0.0;
    return true;
  }

  function setStandby() {
    flightMode = "standby";
    recalling = false;
    guidedInTransit = false;
    guidedGoal = null;
    guidedLookPoi = null;
    guidedHitPt = null;
    guidedPathPreview = [];
    missionPhase = "standby (off-screen right)";
    activeTurnNum = 0;
    orbLightFactor = 0.0;
    activeFactor = 0.0;
    snapToOrbTarget(STANDBY_POS, [0, 0, 0], Math.PI);
  }

  function setManualMode(tgtOrbPos, tgtVel, headingYaw) {
    flightMode = "manual";
    recalling = false;
    guidedInTransit = false;
    guidedPathPreview = [];
    missionPhase = "manual orbit";
    activeTurnNum = 0;
    orbLightFactor = 1.0;
    activeFactor = 1.0;
    if (tgtOrbPos) snapToOrbTarget(tgtOrbPos, tgtVel || [0, 0, 0], headingYaw ?? 0.0);
  }

  // Evaluate live survey reference target + tangent velocity + yaw + inspection POI
  function stepSurveyReference(dt, { windVecW, squall, rainMmH, jeepPos, jeepPresent }) {
    if (arcSamples.length < 2 || totalArcLen <= 0.1) {
      setStandby();
      return null;
    }
    missionElapsed += dt;

    const curS = sampleArcAt(missionArcS);
    if (!curS) { setStandby(); return null; }

    const windMag = Math.hypot(windVecW?.[0] || 0, windVecW?.[1] || 0);
    const weatherPace = clamp(1.0 - Math.max(0, windMag - 6.0) * 0.020, 0.84, 1.05);
    // Elastic progress tether: gently waits if gale momentarily lags the drone, but NEVER stalls (< 0.42x)!
    const lag = Math.hypot(
      curS.pos[0] - orbWorldPos[0],
      curS.pos[1] - orbWorldPos[1],
      curS.pos[2] - orbWorldPos[2],
    );
    const tetherPace = clamp(1.0 - Math.max(0.0, lag - 1.45) * 0.28, 0.42, 1.0);

    const ds = curS.spd * weatherPace * tetherPace * dt;
    missionArcS += ds;
    if (missionArcS >= totalArcLen) {
      setStandby();
      return null;
    }

    const sNow = sampleArcAt(missionArcS);
    const liveWindPush = clamp((windMag - 4.5) * 0.08 + (squall ? 0.30 : 0.0), 0.0, 0.80);

    let pRef = [sNow.pos[0], sNow.pos[1], sNow.pos[2]];
    if (sNow.cotExp > 0.01 && liveWindPush > 0.01) {
      const cotCenter = cotToWorld(3.8, 0.8, -2.0);
      const rx = pRef[0] - cotCenter[0], ry = pRef[1] - cotCenter[1];
      const rL = Math.hypot(rx, ry) || 1.0;
      const infl = liveWindPush * sNow.cotExp;
      pRef[0] += (rx / rL) * infl;
      pRef[1] += (ry / rL) * infl;
      pRef[2] -= 0.10 * infl;
    }

    // Re-project dynamically against ALL 3D scene priors including moving Micro-Jeep!
    const tgtOrbPos = projectClearOfObstacles(pRef, 0.18, jeepPos, jeepPresent);

    const vScale = weatherPace * tetherPace;
    const vMag = sNow.spd * vScale;
    const tgtVel = [
      sNow.tan[0] * vMag,
      sNow.tan[1] * vMag,
      sNow.tan[2] * vMag,
    ];
    const aScale = vScale * vScale;
    const tgtAcc = [
      sNow.acc[0] * aScale,
      sNow.acc[1] * aScale,
      sNow.acc[2] * aScale,
    ];

    // Natural UAV heading: points along velocity track, with smooth slew-limited POI crab on slow passes!
    let desiredYawRaw = Math.atan2(sNow.tan[1], sNow.tan[0]);
    const activePoi = sNow.poi || (jeepPresent && jeepPos ? [jeepPos[0], jeepPos[1], jeepPos[2] + 0.8] : null);
    if (activePoi && sNow.slowPass) {
      const poiYaw = Math.atan2(activePoi[1] - tgtOrbPos[1], activePoi[0] - tgtOrbPos[0]);
      const diff = wrapAngle(poiYaw - desiredYawRaw);
      desiredYawRaw = wrapAngle(desiredYawRaw + clamp(diff * 0.42, -0.58, 0.58));
    }
    const yawStep = clamp(wrapAngle(desiredYawRaw - refYawF), -0.95 * dt, 0.95 * dt);
    refYawF = wrapAngle(refYawF + yawStep);
    const desiredYaw = refYawF;

    missionPhase = sNow.phase;
    activeTurnNum = sNow.turn;

    // Smoothly fade orb illumination & downwash as drone enters/exits right off-screen corridor (X in 14.5..19.5m)
    const xVis = smoothstep(19.2, 13.8, orbWorldPos[0]);
    orbLightFactor += (xVis - orbLightFactor) * (1.0 - Math.exp(-dt * 3.5));
    activeFactor   += (smoothstep(18.5, 13.2, orbWorldPos[0]) - activeFactor) * (1.0 - Math.exp(-dt * 4.5));

    return {
      tgtOrbPos,
      tgtVel,
      tgtAcc,
      desiredYaw,
      lookTargetW: activePoi,
    };
  }

  /**
   * 120 Hz Coupled 6-DOF Rigid-Body + Aerodynamics + Cascaded Flight Controller Step!
   */
  function update(dtWall, {
    tgtOrbPos,
    tgtVel,
    desiredYaw,
    windVecW,
    rainMmH = 6.0,
    squall = false,
    lookTargetW = null,
    jeepPos = null,
    jeepPresent = false,
    isStaticCapture = false,
  }) {
    if (flightMode === "standby") {
      orbLightFactor = 0.0;
      activeFactor = 0.0;
      if (!initialized) snapToOrbTarget(STANDBY_POS, [0, 0, 0], Math.PI);
      else writePartPalette(true);
      return;
    }

    let refPos = tgtOrbPos;
    let refVel = tgtVel;
    let refAcc = [0.0, 0.0, 0.0];
    let refYaw = desiredYaw;
    let refLook = lookTargetW;

    if (flightMode === "survey") {
      if (isStaticCapture || dtWall <= 0.0) {
        writePartPalette(true);
        return;
      }
      const ref = stepSurveyReference(Math.min(dtWall, 0.05), { windVecW, squall, rainMmH, jeepPos, jeepPresent });
      if (!ref) return;
      refPos = ref.tgtOrbPos;
      refVel = ref.tgtVel;
      refAcc = ref.tgtAcc;
      refYaw = ref.desiredYaw;
      refLook = ref.lookTargetW || lookTargetW;
    } else if (flightMode === "guided") {
      if (isStaticCapture || dtWall <= 0.0) {
        writePartPalette(true);
        return;
      }
      const ref = stepGuidedReference(Math.min(dtWall, 0.05), { windVecW, squall, jeepPos, jeepPresent });
      if (!ref) return;
      refPos = ref.tgtOrbPos;
      refVel = ref.tgtVel;
      refAcc = ref.tgtAcc;
      refYaw = ref.desiredYaw;
      refLook = ref.lookTargetW || lookTargetW;
    } else {
      orbLightFactor = 1.0;
      activeFactor = 1.0;
      if (!initialized) {
        snapToOrbTarget(refPos, refVel, refYaw);
        return;
      }
      if (isStaticCapture || dtWall <= 0.0) {
        writePartPalette(true);
        return;
      }
      const jumpD2 =
        (refPos[0] - orbWorldPos[0]) ** 2 +
        (refPos[1] - orbWorldPos[1]) ** 2 +
        (refPos[2] - orbWorldPos[2]) ** 2;
      if (jumpD2 > 42.0) {
        snapToOrbTarget(refPos, refVel, refYaw);
        return;
      }
    }

    const dtClamped = Math.min(dtWall, 0.05);
    const subN = Math.max(2, Math.ceil(dtClamped * 120.0)); // true >= 120 Hz integration!
    const h = dtClamped / subN;

    for (let step = 0; step < subN; step++) {
      simT += h;

      // 1. Current body rotation & yaw-only decoupled CG target!
      //    CRITICAL STABILITY FIX: compute the orb-to-CG offset in the horizontal yaw-only frame (NOT live pitch/roll R!)
      //    so pitching nose-down NEVER feeds back into tgtCGx/z (eliminates non-minimum-phase fore-aft swinging!).
      const R = buildRotMat(yaw, pitch, roll);
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const ox = ORB_LOCAL[0] * S, oy = ORB_LOCAL[1] * S, oz = ORB_LOCAL[2] * S;
      const tgtCGx = refPos[0] - (cy * ox - sy * oy);
      const tgtCGy = refPos[1] - (sy * ox + cy * oy);
      const tgtCGz = refPos[2] - oz;

      // 2. Live Highland Atmospheric Wind & Smooth Turbulent Eddies
      const wxBase = Number.isFinite(windVecW?.[0]) ? windVecW[0] : 0.0;
      const wyBase = Number.isFinite(windVecW?.[1]) ? windVecW[1] : 0.0;
      const wzBase = Number.isFinite(windVecW?.[2]) ? windVecW[2] : 0.0;
      const wMag = Math.hypot(wxBase, wyBase);
      const turbScale = 0.14 + 0.09 * wMag;
      const edX = turbScale * (Math.sin(simT * 1.63 + 0.4) * 0.62 + Math.sin(simT * 3.91 + 1.9) * 0.28 + Math.sin(simT * 7.8) * 0.10);
      const edY = turbScale * (Math.cos(simT * 1.47 + 1.1) * 0.62 + Math.sin(simT * 3.53 + 0.2) * 0.28 + Math.cos(simT * 7.1) * 0.10);
      const edZ = turbScale * 0.42 * (Math.sin(simT * 2.15 + 2.3) * 0.65 + Math.cos(simT * 5.23) * 0.35);
      const rainBuf = clamp(rainMmH / 24.0, 0.0, 1.4) * 0.10;
      const wx = wxBase + edX;
      const wy = wyBase + edY;
      const wz = wzBase + edZ;

      // 3. Relative Airspeed & Sleek Carbon-Monocoque Quadratic Drag
      const vRelX = vel[0] - wx;
      const vRelY = vel[1] - wy;
      const vRelZ = vel[2] - wz;
      const vBx = R[0]*vRelX + R[3]*vRelY + R[6]*vRelZ;
      const vBy = R[1]*vRelX + R[4]*vRelY + R[7]*vRelZ;
      const vBz = R[2]*vRelX + R[5]*vRelY + R[8]*vRelZ;

      const fDragBx = -0.5 * RHO * 0.024 * Math.abs(vBx) * vBx - 0.12 * vBx;
      const fDragBy = -0.5 * RHO * 0.052 * Math.abs(vBy) * vBy - 0.20 * vBy;
      const fDragBz = -0.5 * RHO * 0.095 * Math.abs(vBz) * vBz - 0.30 * vBz;
      const fAeroX = R[0]*fDragBx + R[1]*fDragBy + R[2]*fDragBz;
      const fAeroY = R[3]*fDragBx + R[4]*fDragBy + R[5]*fDragBz;
      const fAeroZ = R[6]*fDragBx + R[7]*fDragBy + R[8]*fDragBz;

      // 4. Critically-Damped Cascaded Outer-Loop Flight Controller + Wind Feedforward + Smooth Tangential Glide!
      const ex = tgtCGx - pos[0], ey = tgtCGy - pos[1], ez = tgtCGz - pos[2];
      const evx = refVel[0] - vel[0], evy = refVel[1] - vel[1], evz = refVel[2] - vel[2];

      let repX = 0.0, repY = 0.0, repZ = 0.0;
      const mObs = clearanceMargin(pos, jeepPos, jeepPresent);
      const bInfo = bodyClearanceInfo(pos, R, jeepPos, jeepPresent);
      if (mObs < 0.45 || bInfo.margin < 0.36) {
        const useBody = bInfo.margin < mObs;
        const gObs = useBody
          ? probeClearanceGrad(bInfo.worstQ, jeepPos, jeepPresent)
          : clearanceGrad(pos, jeepPos, jeepPresent);
        const effM = useBody ? bInfo.margin : mObs;
        const thresh = useBody ? 0.36 : 0.45;
        const pen = clamp((thresh - effM) / thresh, 0.0, 1.5);
        const repMag = (useBody ? 3.4 : 2.6) * pen * pen;
        const rvDotN = refVel[0] * gObs[0] + refVel[1] * gObs[1] + refVel[2] * gObs[2];
        const tanX = refVel[0] - rvDotN * gObs[0];
        const tanY = refVel[1] - rvDotN * gObs[1];
        const tanL = Math.hypot(tanX, tanY);
        const slideBoost = (tanL > 0.2 ? 0.65 * pen : 0.0) / Math.max(tanL, 0.2);
        repX = gObs[0] * repMag + tanX * slideBoost;
        repY = gObs[1] * repMag + tanY * slideBoost;
        repZ = Math.max(0.0, gObs[2]) * repMag;
      }

      // Bandwidth-separated overdamped outer trajectory loop (omega_n = 1.28 rad/s, zeta = 1.21 -> 9:1 inner/outer separation!)
      // ZERO slow rate-limiter or heavy lag inside the feedback loop -> mathematically eliminates PIO fore-aft limit cycles!
      const kpXY = 1.65, kdXY = 3.10;
      const kpZ  = 2.40, kdZ  = 3.45;
      // Smoothly shape horizontal acceleration authority (calm cruise <= 1.85 m/s^2 -> ~10.5 deg; scales smoothly up in storm gales!)
      const maxAccXY = clamp(1.85 + Math.max(0.0, wMag - 5.5) * 0.40, 1.85, 5.2);
      const axDes = clamp(refAcc[0] * 0.55 + kpXY * ex + kdXY * evx - (fAeroX / MASS) * 0.96 + repX, -maxAccXY, maxAccXY);
      const ayDes = clamp(refAcc[1] * 0.55 + kpXY * ey + kdXY * evy - (fAeroY / MASS) * 0.96 + repY, -maxAccXY, maxAccXY);
      const azDes = clamp(refAcc[2] * 0.55 + kpZ  * ez + kdZ  * evz - (fAeroZ / MASS) * 0.92 + repZ, -3.5, 5.5);

      const fxCmd = MASS * axDes;
      const fyCmd = MASS * ayDes;
      const fzCmd = MASS * (azDes + GRAV);
      const thrustMagCmd = Math.hypot(fxCmd, fyCmd, fzCmd);

      // Project desired thrust into yaw-aligned frame with ultra-low-lag inner command smoothing (tau = 0.020 s -> keeps massive phase margin!)
      const fFwd =  cy * fxCmd + sy * fyCmd;
      const fLat = -sy * fxCmd + cy * fyCmd;
      const maxTilt = clamp(0.19 + Math.max(0.0, wMag - 5.5) * 0.028, 0.19, 0.42);
      const pitchCmdRaw = clamp(Math.atan2(fFwd, Math.max(fzCmd, 2.0)), -maxTilt, maxTilt);
      const rollCmdRaw  = clamp(Math.atan2(-fLat, Math.max(fzCmd, 2.0)), -maxTilt * 1.08, maxTilt * 1.08);
      const cmdAlpha = 1.0 - Math.exp(-h / 0.020);
      pitchCmdF += (pitchCmdRaw - pitchCmdF) * cmdAlpha;
      rollCmdF  += (rollCmdRaw  - rollCmdF)  * cmdAlpha;

      // 5. Responsive Coaxial Brushless EDF Spool Dynamics (tau = 0.028 s -> crisp lift authority without phase lag!)
      const tNormCmd = clamp(thrustMagCmd / (MASS * GRAV), 0.60, 1.90);
      thrustNorm += (tNormCmd - thrustNorm) * (1.0 - Math.exp(-h / 0.028));
      const actualThrust = thrustNorm * MASS * GRAV;

      const targetRpmTop = 52.0 * Math.sqrt(thrustNorm);
      rpmTop += (targetRpmTop - rpmTop) * (1.0 - Math.exp(-h / 0.042));
      rpmBot = -rpmTop * 1.12;
      angTop = (angTop + rpmTop * h) % (Math.PI * 400);
      angBot = (angBot + rpmBot * h) % (Math.PI * 400);

      // 6. Fast Critically-Damped Gyro-Stabilized Inner Attitude Loop (omega_n = 11.5 rad/s, zeta = 1.08 -> 9.5:1 separation!)
      //    Enclosed coaxial stator vanes reject turbulent gust pitch/roll kicks cleanly!
      const tauGustRoll  = clamp( 0.0014 * vBy * Math.abs(vBy) + 0.0020 * edY, -0.09, 0.09) + rainBuf * 0.003 * Math.sin(simT * 17.3);
      const tauGustPitch = clamp(-0.0010 * vBx * Math.abs(vBx) + 0.0018 * edX, -0.09, 0.09) + rainBuf * 0.002 * Math.cos(simT * 14.9);
      const tauGustYaw   = clamp(-0.0025 * vBy * (0.4 + Math.abs(vBx)), -0.10, 0.10);

      const yawErr = wrapAngle(refYaw - yaw);
      const tauRoll  =  9.00 * (rollCmdF  - roll)  - 1.68 * wroll  + tauGustRoll;
      const tauPitch = 15.20 * (pitchCmdF - pitch) - 2.86 * wpitch + tauGustPitch;
      const tauYaw   =  4.60 * yawErr              - 1.55 * wyaw   + tauGustYaw;

      wroll  += (tauRoll  / I_ROLL)  * h;
      wpitch += (tauPitch / I_PITCH) * h;
      wyaw   += (tauYaw   / I_YAW)   * h;

      roll  = clamp(roll  + wroll  * h, -0.54, 0.54);
      pitch = clamp(pitch + wpitch * h, -0.50, 0.50);
      yaw   = wrapAngle(yaw + wyaw * h);

      // 7. Linear Rigid-Body Integration
      const Rnew = buildRotMat(yaw, pitch, roll);
      const fxTot = actualThrust * Rnew[2] + fAeroX;
      const fyTot = actualThrust * Rnew[5] + fAeroY;
      const fzTot = actualThrust * Rnew[8] + fAeroZ - MASS * GRAV;

      acc[0] = fxTot / MASS;
      acc[1] = fyTot / MASS;
      acc[2] = fzTot / MASS;
      vel[0] += acc[0] * h;
      vel[1] += acc[1] * h;
      vel[2] += acc[2] * h;
      pos[0] += vel[0] * h;
      pos[1] += vel[1] * h;
      pos[2] += vel[2] * h;

      // Hard physical 3D proprioceptive barrier across ALL 7 airframe body probes + ALL obstacles!
      const mHard = clearanceMargin(pos, jeepPos, jeepPresent);
      const bHard = bodyClearanceInfo(pos, Rnew, jeepPos, jeepPresent);
      if (mHard < -0.02 || bHard.margin < 0.0) {
        const useBody = bHard.margin < mHard;
        const gH = useBody
          ? probeClearanceGrad(bHard.worstQ, jeepPos, jeepPresent)
          : clearanceGrad(pos, jeepPos, jeepPresent);
        const pushH = useBody ? (-bHard.margin + 0.005) : (-mHard);
        const gzH = gH[2] < -0.15 ? 0.0 : gH[2];
        const glH = Math.hypot(gH[0], gH[1], gzH) || 1.0;
        const nx = gH[0] / glH, ny = gH[1] / glH, nz = gzH / glH;
        pos[0] += nx * pushH;
        pos[1] += ny * pushH;
        pos[2] += nz * pushH;
        const vn = vel[0] * nx + vel[1] * ny + vel[2] * nz;
        if (vn < 0.0) {
          vel[0] -= vn * nx;
          vel[1] -= vn * ny;
          vel[2] -= vn * nz;
        }
      }
      // Strict geofence containment in guided mode once inside the right entry gate
      if (flightMode === "guided" && pos[0] <= GEOFENCE.xMax + 0.35) {
        if (pos[0] < GEOFENCE.xMin) { pos[0] = GEOFENCE.xMin; if (vel[0] < 0) vel[0] = 0; }
        if (pos[1] < GEOFENCE.yMin) { pos[1] = GEOFENCE.yMin; if (vel[1] < 0) vel[1] = 0; }
        if (pos[1] > GEOFENCE.yMax) { pos[1] = GEOFENCE.yMax; if (vel[1] > 0) vel[1] = 0; }
        if (pos[2] > GEOFENCE.zMax) { pos[2] = GEOFENCE.zMax; if (vel[2] > 0) vel[2] = 0; }
        const minZ = getGroundZ(pos[0], pos[1]) + GEOFENCE.minAgl;
        if (pos[2] < minZ) { pos[2] = minZ; if (vel[2] < 0) vel[2] = 0; }
        const bDist = bodyRawSurfaceDist(pos, Rnew, jeepPos, jeepPresent);
        if (bDist < guidedMinBodyDist) guidedMinBodyDist = bDist;
      }

      // 8. Damped Physical Polar-Trunnion Orb Gimbal Stabilization
      const orbTgt = clamp(-pitch * 0.88 - 0.018 * (cy * acc[0] + sy * acc[1]), -0.42, 0.42);
      const orbAcc = 120.0 * (orbTgt - orbPitchRel) - 15.0 * orbPitchVel;
      orbPitchVel += orbAcc * h;
      orbPitchRel  = clamp(orbPitchRel + orbPitchVel * h, -0.48, 0.48);

      // 9. Pure Jet-Black Optical Sensor Ball Target-Tracking Slew
      let optTgt = 0.24 * Math.sin(simT * 0.72);
      if (refLook) {
        const dxL = refLook[0] - pos[0], dyL = refLook[1] - pos[1];
        const bearingErr = wrapAngle(Math.atan2(dyL, dxL) - yaw);
        if (Math.abs(bearingErr) < 1.25) {
          optTgt = clamp(bearingErr * 0.68, -0.62, 0.62);
        }
      }
      opticYawRel += (optTgt - opticYawRel) * (1.0 - Math.exp(-h * 4.5));
    }

    writePartPalette(false);
  }

  // Initialize calmly off-screen right in standby (ready for Event trigger!)
  setStandby();

  return {
    currMats,
    prevMats,
    orbWorldPos,
    setScenePriors,
    snapToOrbTarget,
    update,
    startSurvey,
    startGuidedMode,
    commandGuidedRay,
    commandGuidedPoint,
    resolveGuidedRay,
    checkGeofence,
    recallToRight,
    setStandby,
    setManualMode,
    getMode: () => flightMode,
    isActive: () => flightMode !== "standby",
    isGuided: () => flightMode === "guided",
    getOrbLightFactor: () => orbLightFactor,
    getActiveFactor: () => activeFactor,
    getDownwashStrength: () => activeFactor * clamp(thrustNorm, 0.6, 1.8),
    getCenterW: () => pos,
    getHeadingYaw: () => yaw,
    getThrustNorm: () => thrustNorm,
    getPhase: () => missionPhase,
    getTurnNum: () => activeTurnNum,
    isRecalling: () => recalling,
    getProgress: () => {
      if (flightMode === "survey" && totalArcLen > 0.1) return clamp(missionArcS / totalArcLen, 0.0, 1.0);
      if (flightMode === "guided" && guidedInTransit && totalArcLen > 0.1) return clamp(missionArcS / totalArcLen, 0.0, 1.0);
      return 0.0;
    },
    getGuidedState: () => ({
      active: flightMode === "guided",
      inTransit: flightMode === "guided" && guidedInTransit,
      goalPos: guidedGoal ? guidedGoal.slice() : null,
      lookPoi: guidedLookPoi ? guidedLookPoi.slice() : null,
      hitPt: guidedHitPt ? guidedHitPt.slice() : null,
      pathPts: guidedInTransit ? guidedPathPreview : [],
      progress: (flightMode === "guided" && guidedInTransit && totalArcLen > 0.1) ? clamp(missionArcS / totalArcLen, 0.0, 1.0) : 0.0,
      label: guidedLabel,
      lastPlanMs: +guidedLastPlanMs.toFixed(2),
      minBodyDist: guidedMinBodyDist < 90.0 ? +guidedMinBodyDist.toFixed(3) : null,
      commandCount: guidedCommandCount,
    }),
    getPos: () => pos,
    getVel: () => vel,
    getAttitude: () => ({ yaw, pitch, roll, rpmTop, rpmBot, thrustNorm, orbPitchRel, opticYawRel }),
    getHudSummary: () => {
      if (flightMode === "standby") return "STANDBY · OFF-SCREEN RIGHT";
      const spd = Math.hypot(vel[0], vel[1], vel[2]);
      return `${missionPhase.toUpperCase()} · ${spd.toFixed(1)}m/s · ${Math.round(rpmTop * 60 / (Math.PI * 2))} RPM`;
    },
    getTelemetry: () => {
      const Rcur = buildRotMat(yaw, pitch, roll);
      const bDist = bodyRawSurfaceDist(pos, Rcur);
      return {
        mode: flightMode,
        phase: missionPhase,
        turn: activeTurnNum,
        recalling,
        elapsed: missionElapsed,
        pos: [...pos],
        vel: [...vel],
        speed: Math.hypot(vel[0], vel[1], vel[2]),
        alt: pos[2],
        agl: pos[2] - getGroundZ(pos[0], pos[1]),
        yawDeg: yaw * 180 / Math.PI,
        pitchDeg: pitch * 180 / Math.PI,
        rollDeg: roll * 180 / Math.PI,
        rpmTop: Math.round(rpmTop * 60 / (Math.PI * 2)),
        thrustG: +thrustNorm.toFixed(2),
        orbLight: orbLightFactor,
        orbLightFactor: +orbLightFactor.toFixed(2),
        clearance: clearanceMargin(pos),
        obstacleClearance: obstacleSdf(pos),
        bodySkinDist: +bDist.toFixed(3),
        guided: {
          active: flightMode === "guided",
          inTransit: guidedInTransit,
          goalPos: guidedGoal ? guidedGoal.slice() : null,
          lookPoi: guidedLookPoi ? guidedLookPoi.slice() : null,
          lastPlanMs: +guidedLastPlanMs.toFixed(2),
          minBodyDist: guidedMinBodyDist < 90.0 ? +guidedMinBodyDist.toFixed(3) : null,
          commandCount: guidedCommandCount,
        },
      };
    },
  };
}

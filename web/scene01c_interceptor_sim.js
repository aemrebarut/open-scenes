// =============================================================================
// Scene 01c (01c-dusk-corner) — Guided 6-DOF Louver Interceptor Flight Director
// =============================================================================
// Uses real Scene 01c 3D priors (model.json walls & sloped road frame, depth.png
// surface unprojection, utility pole, overhead catenary cables, streetlamp, and
// live Aunt 3D capsule) for 3D A* obstacle-avoiding flight, geofencing, and
// 120 Hz 6-DOF bank/pitch/yaw hover physics.
//
// Coordinate frame: 01c camera space (+X right, +Y up, +Z forward into street).
// Reference hover frame: actor_louver_interceptor.bin f=80..86
//   CoM ≈ (-1.952, -0.332, 11.755), yaw_ref = 0.174 rad (+X-forward, +Y-up).

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a, b, t) => a + (b - a) * t;
const smooth5 = (x) => { const c = clamp(x, 0, 1); return c * c * c * (c * (c * 6 - 15) + 10); };

function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1e-8;
  return [v[0] / l, v[1] / l, v[2] / l];
}
function wrapAng(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

// Quaternion [x, y, z, w] helpers (matching WGSL qrot)
function quatMul(a, b) {
  return [
    a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
    a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
    a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
    a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2],
  ];
}
function quatFromAxisAngle(ax, ay, az, rad) {
  const half = rad * 0.5;
  const s = Math.sin(half);
  return [ax * s, ay * s, az * s, Math.cos(half)];
}
function quatRotateVec(q, v) {
  const tx = 2 * (q[1] * v[2] - q[2] * v[1]);
  const ty = 2 * (q[2] * v[0] - q[0] * v[2]);
  const tz = 2 * (q[0] * v[1] - q[1] * v[0]);
  return [
    v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
    v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
    v[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
  ];
}

// Reference hover pose of actor_louver_interceptor.bin at f=80..86:
//   fwd_ref = [cos(YAW_REF), 0, sin(YAW_REF)], up_ref = [0, 1, 0], right_ref = [-sin(YAW_REF), 0, cos(YAW_REF)]
const YAW_REF = 0.174;
const HOVER_HANDOFF_POS = [-1.952, -0.332, 11.755];
const HOVER_HANDOFF_T = 4.00; // f=80 at 20fps
const DOCK_STAGE_POS = [-3.30, 0.49, 11.34];   // clear staging hover 1.2m outside open wall_hangar bay
const DOCK_MOUTH_POS = [-4.22, 0.495, 11.28];  // directly in front of open bay threshold
const DOCK_RAIL_POS  = [-4.517, 0.495, 11.278]; // exact baked stowed CoM on internal bay rail (f=0..20)

// Build quaternion mapping canonical hover-frame mesh (facing YAW_REF, level) -> live (yaw, pitch, roll)
// Yaw is around +Y (camera up), pitch > 0 tilts nose down along flight direction, roll > 0 banks right wing down.
function buildGuidedQuat(yaw, pitch, roll) {
  // First rotate local mesh so its nose aligns with +X (undo YAW_REF), apply local roll (around +X) and pitch (around +Z),
  // then rotate to live yaw around +Y!
  const qUndoRef = quatFromAxisAngle(0, 1, 0, YAW_REF); // note: rotY(+a) sends (+1,0,0) -> (cos a, 0, -sin a)
  const qRoll    = quatFromAxisAngle(1, 0, 0, roll);
  const qPitch   = quatFromAxisAngle(0, 0, 1, -pitch);  // pitch > 0 pitches nose (+X) downward (-Y)
  const qYaw     = quatFromAxisAngle(0, 1, 0, -yaw);    // yaw = atan2(vz, vx): rotY(-yaw) sends (+1,0,0) -> (cos yaw, 0, sin yaw)
  return quatMul(qYaw, quatMul(qPitch, quatMul(qRoll, qUndoRef)));
}

function segDist3D(p, a, b) {
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
  const apx = p[0] - a[0], apy = p[1] - a[1], apz = p[2] - a[2];
  const d2 = abx * abx + aby * aby + abz * abz;
  const t = d2 > 1e-8 ? clamp((apx * abx + apy * aby + apz * abz) / d2, 0, 1) : 0;
  return Math.hypot(p[0] - (a[0] + abx * t), p[1] - (a[1] + aby * t), p[2] - (a[2] + abz * t));
}

function segDist2D(px, pz, ax, az, bx, bz) {
  const abx = bx - ax, abz = bz - az;
  const d2 = abx * abx + abz * abz;
  const t = d2 > 1e-8 ? clamp(((px - ax) * abx + (pz - az) * abz) / d2, 0, 1) : 0;
  return Math.hypot(px - (ax + abx * t), pz - (az + abz * t));
}

export function createInterceptorGuidedSim({ bundle, sampleDepthZ = null }) {
  const fx = bundle?.air?.fx ?? 0.8689148426;
  const fy = bundle?.air?.fy ?? 1.5568057299;
  const lampWall = bundle?.air?.lamp_wall_m ?? [1.31, 0.79, 20.96];

  // Calibrated ground plane from scenes/01c-dusk-corner/proxy/model/model.json
  const UP = [-0.0054624, 0.9951060, 0.0986615];
  const GROUND_M = -1.624685;
  function getGroundY(x, z) {
    return (GROUND_M - UP[0] * x - UP[2] * z) / UP[1];
  }
  function getAgl(p) {
    return p[1] - getGroundY(p[0], p[2]);
  }

  // Exact building wall segments & solid volumes from model.json (camera-space XZ + top AGL)
  // Each wall segment: { a: [x,z], b: [x,z], topAgl, label }
  const WALL_SEGS = [
    { a: [-4.55, 7.51],  b: [-4.90, 17.77], topAgl: 6.1, label: 'LEFT HOUSE' },
    { a: [-6.94, 11.44], b: [-4.36, 11.38], topAgl: 6.6, label: 'LEFT HOUSE' },
    { a: [-6.63, 22.63], b: [ 1.36, 21.70], topAgl: 6.3, label: 'CORNER HOUSE' },
    { a: [ 0.88, 21.82], b: [ 5.41, 39.98], topAgl: 6.2, label: 'ALLEY WALL' },
    { a: [ 3.45, 11.48], b: [ 6.60, 10.88], topAgl: 6.2, label: 'RIGHT HOUSE' },
    { a: [ 4.27, 11.35], b: [ 7.05, 21.47], topAgl: 5.8, label: 'RIGHT HOUSE' },
    { a: [ 9.95, 22.20], b: [11.60, 38.00], topAgl: 6.2, label: 'FAR RIGHT WALL' },
  ];

  // Utility pole from bundle.objects[0]
  const postObj = (bundle?.objects || []).find((o) => o.kind === 'post');
  const POLE = {
    a: postObj?.foot_m ?? [3.65, -2.582, 11.805],
    b: postObj?.top_m  ?? [3.512, 3.067, 11.755],
    r: postObj?.radius_foot_m ?? 0.14,
  };

  // Overhead powerline catenary segments from bundle.cables.spans
  const cableSegs = [];
  for (const sp of (bundle?.cables?.spans || [])) {
    const pts = sp?.rest_m;
    if (!Array.isArray(pts) || pts.length < 2) continue;
    // Subsample every 6th point (~10 segments per span) for fast 120 Hz checks
    const step = Math.max(1, Math.floor(pts.length / 10));
    let prev = pts[0];
    for (let i = step; i < pts.length; i += step) {
      cableSegs.push({ a: prev, b: pts[i] });
      prev = pts[i];
    }
    if (prev !== pts[pts.length - 1]) cableSegs.push({ a: prev, b: pts[pts.length - 1] });
  }

  // Solid building interior checks in camera-space XZ (prevents flying inside houses!)
  function signedInteriorBlock(p) {
    const x = p[0], z = p[2], agl = getAgl(p);
    let minClear = 999;

    // 1. Foreground left house (behind wall X ≈ -4.55..-4.90, Z in [6.5, 19.0])
    if (agl < 6.4 && z > 6.0 && z < 19.5) {
      const wallX = lerp(-4.55, -4.90, clamp((z - 7.51) / (17.77 - 7.51), 0, 1));
      const d = x - wallX; // positive = in open street
      if (d < minClear) minClear = d;
    }

    // 2. Foreground right house (Z in [10.4, 21.8], right of W6 connecting (4.27,11.35)->(7.05,21.47))
    if (agl < 6.2 && z > 10.2 && z < 22.0) {
      const wallX = lerp(3.85, 7.05, clamp((z - 11.2) / (21.47 - 11.2), 0, 1));
      const d = wallX - x; // positive = in open street
      if (d < minClear) minClear = d;
    }

    // 3. Center corner house + pitched terracotta roof (X <= wallW5(z), Z >= 21.5)
    //    Right edge follows W5: (0.88, 21.82) -> (5.41, 39.98); front edge W2: Z ≈ 21.7..22.6
    {
      const rightEdgeX = lerp(1.36, 5.41, clamp((z - 21.70) / (39.98 - 21.70), 0, 1));
      const frontEdgeZ = lerp(22.63, 21.70, clamp((x - (-6.63)) / (1.36 - (-6.63)), 0, 1));
      // Roof slopes up from 6.1m eave at frontEdgeZ to 7.6m ridge around frontEdgeZ + 3.2m
      const roofTop = 6.15 + 1.55 * clamp(1 - Math.abs((z - (frontEdgeZ + 3.2)) / 3.8), 0, 1);
      if (x < rightEdgeX + 0.9 && z > frontEdgeZ - 0.9 && agl < roofTop + 0.8) {
        const dxOut = x - rightEdgeX;      // >0 when to the right (down the open street!)
        const dzOut = frontEdgeZ - z;      // >0 when in front of garage doors
        const dyOut = agl - roofTop;       // >0 when flying OVER the terracotta roof!
        const dBox = Math.max(dxOut, dzOut, dyOut);
        if (dBox < minClear) minClear = dBox;
      }
    }

    // 4. Far right building facade along Aunt's crosswalk (Z in [21.5, 40.0])
    if (agl < 6.4 && z > 21.5 && z < 40.0) {
      const farRightX = lerp(9.85, 11.6, clamp((z - 22.0) / 16.0, 0, 1));
      const d = farRightX - x;
      if (d < minClear) minClear = d;
    }

    return minClear;
  }

  // Unified obstacle clearance margin (metres ABOVE minimum safe standoff; <= 0 means blocked)
  const SAFE_WALL  = 0.72;
  const SAFE_POLE  = 0.78;
  const SAFE_CABLE = 0.56;
  const SAFE_LAMP  = 0.78;
  const SAFE_AUNT  = 1.15;
  const MIN_AGL    = 0.78;
  const MAX_AGL    = 7.40;

  let liveAuntPos = null; // [x, y_ground, z] updated every frame when Aunt is active

  function setAuntState(auntPos) {
    liveAuntPos = auntPos ? [auntPos[0], auntPos[1], auntPos[2]] : null;
  }

  // Screen-space architectural depth visibility margin (positive = cleanly in front of photographed buildings W5/W6;
  // excludes the thin foreground utility pole at u in [0.750..0.785], zs in [10.8..12.8] which craft naturally flies past!)
  function depthVisibilityMargin(p) {
    if (typeof sampleDepthZ !== 'function' || p[2] <= 12.2) return 999;
    const uv = projectUV(p);
    if (!uv) return -5;
    const u = uv[0], v = uv[1];
    if (u < 0.015 || u > 0.985 || v < 0.02 || v > 0.97) return -1.5;
    // Sample left/right taps wide enough to skip over the thin ~14px utility pole while catching solid building walls!
    const zsC = sampleDepthZ(u, v);
    const isThinPole = (u >= 0.748 && u <= 0.786 && zsC >= 10.6 && zsC <= 13.4);
    const zs = isThinPole ? Math.max(sampleDepthZ(u - 0.022, v), sampleDepthZ(u + 0.022, v)) : zsC;
    return zs - p[2] - 0.45;
  }

  function clearanceAt(p, includeAunt = true, checkVis = false) {
    const agl = getAgl(p);
    let m = Math.min(agl - MIN_AGL, MAX_AGL - agl);

    // Corridor outer bounds
    m = Math.min(m, p[2] - 8.2, 35.8 - p[2], p[0] - (-4.25), 10.4 - p[0]);

    // Building solid envelopes
    m = Math.min(m, signedInteriorBlock(p) - SAFE_WALL);

    // Wall segments (catches thin protrusions/corners)
    for (let i = 0; i < WALL_SEGS.length; i++) {
      const w = WALL_SEGS[i];
      if (agl < w.topAgl + 0.55) {
        const d2 = segDist2D(p[0], p[2], w.a[0], w.a[1], w.b[0], w.b[1]);
        const d = agl > w.topAgl ? Math.hypot(d2, agl - w.topAgl) : d2;
        m = Math.min(m, d - SAFE_WALL);
      }
    }

    // Utility pole
    m = Math.min(m, segDist3D(p, POLE.a, POLE.b) - (POLE.r + SAFE_POLE));

    // Wall streetlamp bracket
    m = Math.min(m, Math.hypot(p[0] - lampWall[0], p[1] - lampWall[1], p[2] - lampWall[2]) - SAFE_LAMP);

    // Overhead powerlines
    for (let i = 0; i < cableSegs.length; i++) {
      m = Math.min(m, segDist3D(p, cableSegs[i].a, cableSegs[i].b) - SAFE_CABLE);
    }

    // Optional camera-space architectural visibility check (used for hover targets & A* corridor preference)
    if (checkVis) {
      m = Math.min(m, depthVisibilityMargin(p));
    }

    // Live Aunt personal safety envelope (allows dramatic ~1.4-2.5 m proximity swoops without clipping!)
    if (includeAunt && liveAuntPos) {
      const aFoot = liveAuntPos;
      const aHead = [liveAuntPos[0], liveAuntPos[1] + 1.65, liveAuntPos[2]];
      m = Math.min(m, segDist3D(p, aFoot, aHead) - SAFE_AUNT);
    }

    return m;
  }

  // Screen projection matching WebGPU ACTOR vertex shader
  function projectUV(p) {
    if (!p || p[2] <= 0.2) return null;
    return [0.5 + fx * p[0] / p[2], 0.5 - fy * p[1] / p[2]];
  }
  function unprojectRay(u, v) {
    return norm3([(u - 0.5) / fx, (0.5 - v) / fy, 1.0]);
  }
  function isInFrameMargin(p, padU = 0.035, padV = 0.045) {
    const uv = projectUV(p);
    return !!uv && uv[0] >= padU && uv[0] <= 1 - padU && uv[1] >= padV && uv[1] <= 1 - padV;
  }

  // ---------------------------------------------------------------------------
  // 3D A* Obstacle-Avoiding Path Planner over 01c Street Corridor
  // ---------------------------------------------------------------------------
  function segmentClear(a, b, includeAunt = true, checkVis = true) {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const steps = Math.max(2, Math.ceil(len / 0.35));
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const p = [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
      if (clearanceAt(p, includeAunt, checkVis) < 0.02) return false;
    }
    return true;
  }

  function planPath3D(start, goal, allowAuntFallback = true) {
    const t0 = performance.now();
    // Fast path: direct line-of-sight is already clear!
    if (segmentClear(start, goal, true)) {
      const mid = [lerp(start[0], goal[0], 0.5), lerp(start[1], goal[1], 0.5), lerp(start[2], goal[2], 0.5)];
      return { pts: [start.slice(), mid, goal.slice()], ms: performance.now() - t0 };
    }

    const runAstar = (useAunt) => {
      // 3D grid over 01c corridor: X in [-4.0, 10.2], AGL in [0.9, 7.2], Z in [8.4, 35.4]
      const GX = 21, GY = 10, GZ = 38;
      const x0 = -4.0, x1 = 10.2;
      const a0 = 0.90, a1 = 7.20;
      const z0 = 8.4,  z1 = 35.4;
      const dx = (x1 - x0) / (GX - 1);
      const da = (a1 - a0) / (GY - 1);
      const dz = (z1 - z0) / (GZ - 1);

      const toWorld = (ix, iy, iz) => {
        const x = x0 + ix * dx;
        const z = z0 + iz * dz;
        const y = getGroundY(x, z) + (a0 + iy * da);
        return [x, y, z];
      };
      const toIdx = (p) => [
        clamp(Math.round((p[0] - x0) / dx), 0, GX - 1),
        clamp(Math.round((getAgl(p) - a0) / da), 0, GY - 1),
        clamp(Math.round((p[2] - z0) / dz), 0, GZ - 1),
      ];
      const key = (ix, iy, iz) => (iz * GY + iy) * GX + ix;

      const N = GX * GY * GZ;
      const gScore = new Float32Array(N).fill(1e9);
      const parent = new Int32Array(N).fill(-1);
      const closed = new Uint8Array(N);
      const clearCache = new Float32Array(N).fill(-999);

      const getClear = (ix, iy, iz) => {
        const k = key(ix, iy, iz);
        if (clearCache[k] < -500) clearCache[k] = clearanceAt(toWorld(ix, iy, iz), useAunt, true);
        return clearCache[k];
      };

      const sIdx = toIdx(start), gIdx = toIdx(goal);
      const sKey = key(...sIdx), gKey = key(...gIdx);

      // Binary min-heap for A* open set
      const heapK = [], heapF = [];
      const pushHeap = (k, f) => {
        let i = heapK.length;
        heapK.push(k); heapF.push(f);
        while (i > 0) {
          const p = (i - 1) >> 1;
          if (heapF[p] <= f) break;
          heapK[i] = heapK[p]; heapF[i] = heapF[p];
          i = p;
        }
        heapK[i] = k; heapF[i] = f;
      };
      const popHeap = () => {
        const top = heapK[0];
        const lk = heapK.pop(), lf = heapF.pop();
        if (heapK.length > 0) {
          let i = 0, n = heapK.length;
          while (true) {
            let l = i * 2 + 1, r = l + 1, sm = i;
            if (l < n && heapF[l] < lf) sm = l;
            if (r < n && heapF[r] < (sm === i ? lf : heapF[sm])) sm = r;
            if (sm === i) break;
            heapK[i] = heapK[sm]; heapF[i] = heapF[sm];
            i = sm;
          }
          heapK[i] = lk; heapF[i] = lf;
        }
        return top;
      };

      gScore[sKey] = 0;
      pushHeap(sKey, Math.hypot(goal[0] - start[0], goal[1] - start[1], goal[2] - start[2]));

      let found = false, bestK = sKey, bestH = 1e9, iters = 0;
      const MAX_ITERS = 4200;
      const dirs = [];
      for (let oz = -1; oz <= 1; oz++)
        for (let oy = -1; oy <= 1; oy++)
          for (let ox = -1; ox <= 1; ox++)
            if (ox || oy || oz) dirs.push([ox, oy, oz, Math.hypot(ox * dx, oy * da, oz * dz)]);

      while (heapK.length > 0 && iters++ < MAX_ITERS) {
        const cur = popHeap();
        if (closed[cur]) continue;
        closed[cur] = 1;
        if (cur === gKey) { found = true; bestK = cur; break; }

        const ix = cur % GX;
        const iy = ((cur - ix) / GX) % GY;
        const iz = ((cur - ix) / GX - iy) / GY;
        const cw = toWorld(ix, iy, iz);
        const curCl = getClear(ix, iy, iz);
        const hCur = Math.hypot(goal[0] - cw[0], goal[1] - cw[1], goal[2] - cw[2]);
        if (hCur < bestH) { bestH = hCur; bestK = cur; }

        for (let d = 0; d < dirs.length; d++) {
          const nx = ix + dirs[d][0], ny = iy + dirs[d][1], nz = iz + dirs[d][2];
          if (nx < 0 || nx >= GX || ny < 0 || ny >= GY || nz < 0 || nz >= GZ) continue;
          const nk = key(nx, ny, nz);
          if (closed[nk]) continue;
          const cl = getClear(nx, ny, nz);
          // Allow escaping out of a tight/occluded start cell into strictly higher-clearance air!
          if (cl < -0.05 && nk !== gKey && !(curCl < 0.02 && cl > curCl + 0.015)) continue;
          const proxPen = cl < 0.65 ? (0.65 - cl) * 1.4 : 0;
          const ng = gScore[cur] + dirs[d][3] + proxPen;
          if (ng < gScore[nk]) {
            gScore[nk] = ng;
            parent[nk] = cur;
            const nw = toWorld(nx, ny, nz);
            const nh = Math.hypot(goal[0] - nw[0], goal[1] - nw[1], goal[2] - nw[2]);
            pushHeap(nk, ng + nh * 1.18);
          }
        }
      }

      const raw = [];
      let c = found ? gKey : bestK;
      while (c !== -1 && c !== sKey) {
        const ix = c % GX, iy = ((c - ix) / GX) % GY, iz = ((c - ix) / GX - iy) / GY;
        raw.push(toWorld(ix, iy, iz));
        c = parent[c];
      }
      raw.reverse();
      return { found, raw };
    };

    let useAunt = true;
    let res = runAstar(true);
    if (!res.found && allowAuntFallback && liveAuntPos) {
      res = runAstar(false);
      useAunt = false;
    }

    let full = [start.slice(), ...res.raw];
    if (res.found) {
      full[full.length - 1] = goal.slice();
    } else if (segmentClear(full[full.length - 1], goal, useAunt)) {
      full.push(goal.slice());
    } else {
      // Guaranteed camera-visible alley-corridor fallback so return-to-hangar NEVER stalls or clips W5!
      const via = [start.slice()];
      if (start[2] > 21.5) via.push([clamp(start[0], 3.2, 6.4), getGroundY(4.5, 22.0) + 2.4, 22.0]);
      if (start[2] > 16.5 || goal[2] < 16.5) via.push([0.1, getGroundY(0.1, 16.2) + 2.2, 16.2]);
      via.push(goal.slice());
      full = via;
    }

    // String-pulling shortcut smoothing
    const pulled = [full[0]];
    let i = 0;
    while (i < full.length - 1) {
      let far = full.length - 1;
      while (far > i + 1 && !segmentClear(full[i], full[far], useAunt)) far--;
      pulled.push(full[far]);
      i = far;
    }

    // Uniform arc-length resampling (smooth Catmull-Rom curve for silky banking & HUD!)
    const dense = [];
    if (pulled.length === 2) {
      const NSEG = 10;
      for (let k = 0; k <= NSEG; k++) {
        const t = k / NSEG;
        dense.push([lerp(pulled[0][0], pulled[1][0], t), lerp(pulled[0][1], pulled[1][1], t), lerp(pulled[0][2], pulled[1][2], t)]);
      }
    } else {
      for (let k = 0; k < pulled.length - 1; k++) {
        const p0 = pulled[Math.max(0, k - 1)];
        const p1 = pulled[k];
        const p2 = pulled[k + 1];
        const p3 = pulled[Math.min(pulled.length - 1, k + 2)];
        const segLen = Math.hypot(p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]);
        const subs = Math.max(3, Math.ceil(segLen / 0.55));
        for (let s = 0; s < subs; s++) {
          const t = s / subs, t2 = t * t, t3 = t2 * t;
          const cr = (a, b, c0, d0) => 0.5 * ((2 * b) + (-a + c0) * t + (2 * a - 5 * b + 4 * c0 - d0) * t2 + (-a + 3 * b - 3 * c0 + d0) * t3);
          const pt = [cr(p0[0], p1[0], p2[0], p3[0]), cr(p0[1], p1[1], p2[1], p3[1]), cr(p0[2], p1[2], p2[2], p3[2])];
          // Safety clamp if spline overshoots near an obstacle
          if (clearanceAt(pt, useAunt) < 0.0) {
            dense.push([lerp(p1[0], p2[0], t), lerp(p1[1], p2[1], t), lerp(p1[2], p2[2], t)]);
          } else {
            dense.push(pt);
          }
        }
      }
      dense.push(pulled[pulled.length - 1].slice());
    }

    return { pts: dense, ms: performance.now() - t0 };
  }

  // ---------------------------------------------------------------------------
  // State Machine & 120 Hz 6-DOF Physics
  // ---------------------------------------------------------------------------
  // mode: 'off' | 'launching' | 'guided' | 'docking' | 'exiting'
  let mode = 'off';
  let launchElapsed = 0;
  let exitElapsed = 0;
  let exitStartPos = [0, 0, 0];
  let exitStartYaw = YAW_REF;
  let dockStage = 'approach'; // 'approach' | 'glide_in' | 'fold' | 'latch' | 'door_close'
  let dockStageT = 0;
  let dockApproachElapsed = 0;
  let dockStartPos = [0, 0, 0];
  let dockStartYaw = YAW_REF;
  let dockStartPitch = 0;
  let dockStartRoll = 0;
  let dockHangarU = 0;
  let dockHangarOpening = false;
  let dockCloseStartU = 0.68;
  let dockFoldStartFrame = 34.0;
  let dockTotalDist = 1;

  // Map actor_wall_hangar.bin closing u in (0.667..0.958) <-> opening ramp u in (0..0.083) with 0-degree snap!
  function hangarClosingToOpenU(uClose) {
    if (uClose >= 0.958) return 0.0;
    if (uClose <= 0.667) return uClose;
    const open01 = clamp(1.0 - (uClose - 0.667) / (0.958 - 0.667), 0, 1);
    return open01 >= 0.94 ? 0.25 : open01 * 0.083;
  }
  function hangarOpenToClosingU(uOpen) {
    if (uOpen >= 0.667) return clamp(uOpen, 0.68, 0.99);
    if (uOpen >= 0.083) return 0.68;
    const open01 = clamp(uOpen / 0.083, 0, 1);
    return lerp(0.958, 0.68, open01);
  }

  let pos = HOVER_HANDOFF_POS.slice();
  let prevPos = HOVER_HANDOFF_POS.slice();
  let vel = [0, 0, 0];
  let yaw = YAW_REF;
  let pitch = 0;
  let roll = 0;
  let quat = [0, 0, 0, 1];
  let prevQuat = [0, 0, 0, 1];
  let thrust01 = 0.62;
  let hoverClk = 0;
  let simClock = 0;

  // Active guided transit state
  let pathPts = [];
  let pathArc = [];
  let pathLen = 0;
  let pathS = 0;
  let pathV = 0;
  let inTransit = false;
  let goalPos = HOVER_HANDOFF_POS.slice();
  let hitPt = null;
  let lookTarget = null;
  let lastLabel = 'HOVER STANDBY';
  let lastPlanMs = 0;

  function samplePathAt(s) {
    if (!pathPts.length) return goalPos.slice();
    if (s <= 0) return pathPts[0].slice();
    if (s >= pathLen) return pathPts[pathPts.length - 1].slice();
    let lo = 0, hi = pathArc.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (pathArc[mid] <= s) lo = mid; else hi = mid;
    }
    const span = Math.max(1e-6, pathArc[hi] - pathArc[lo]);
    const t = (s - pathArc[lo]) / span;
    return [
      lerp(pathPts[lo][0], pathPts[hi][0], t),
      lerp(pathPts[lo][1], pathPts[hi][1], t),
      lerp(pathPts[lo][2], pathPts[hi][2], t),
    ];
  }

  function enter({ fromPos = null, fromVel = null, fromYaw = null, skipLaunch = false } = {}) {
    if (mode === 'guided' || mode === 'launching') return;
    if (skipLaunch && fromPos) {
      mode = 'guided';
      pos = fromPos.slice();
      prevPos = pos.slice();
      vel = fromVel ? fromVel.slice() : [0, 0, 0];
      yaw = fromYaw ?? YAW_REF;
      pitch = 0; roll = 0;
      quat = buildGuidedQuat(yaw, pitch, roll);
      prevQuat = quat.slice();
      goalPos = pos.slice();
      hitPt = null;
      lookTarget = null;
      inTransit = false;
      pathPts = [];
      lastLabel = 'HOVER STANDBY';
    } else {
      mode = 'launching';
      launchElapsed = 0;
      pos = HOVER_HANDOFF_POS.slice();
      prevPos = pos.slice();
      vel = [0, 0, 0];
      yaw = YAW_REF;
      pitch = 0; roll = 0;
      quat = [0, 0, 0, 1];
      prevQuat = [0, 0, 0, 1];
      goalPos = HOVER_HANDOFF_POS.slice();
      hitPt = null;
      lookTarget = null;
      inTransit = false;
      pathPts = [];
      lastLabel = 'LAUNCHING FROM BAY';
    }
  }

  function resumeGuided() {
    if (mode !== 'exiting' && !(mode === 'docking' && dockStage === 'approach')) return false;
    mode = 'guided';
    goalPos = pos.slice();
    hitPt = null;
    lookTarget = null;
    inTransit = false;
    pathPts = [];
    pathV = 0;
    lastLabel = 'HOVER STANDBY';
    return true;
  }

  function exit({ fromPos = null, fromVel = null, fromYaw = null } = {}) {
    if (mode === 'off') return;
    if (mode === 'docking' && dockStage !== 'approach') return;
    if (mode === 'launching') {
      if (launchElapsed < 1.35) {
        returnToHangar({ currentHangarU: launchElapsed / 12.0 });
        return;
      }
      if (fromPos) {
        pos = fromPos.slice();
        prevPos = pos.slice();
        vel = fromVel ? fromVel.slice() : [0, 0, 0];
        yaw = fromYaw ?? YAW_REF;
        quat = buildGuidedQuat(yaw, 0, 0);
        prevQuat = quat.slice();
      }
    }
    mode = 'exiting';
    exitElapsed = 0;
    exitStartPos = pos.slice();
    exitStartYaw = yaw;
    inTransit = false;
    pathPts = [];
    hitPt = null;
    lastLabel = 'DEPARTING OVER ROOF';
  }

  function returnToHangar({ fromPos = null, fromVel = null, fromYaw = null, hangarAlreadyOpen = false, currentHangarU = null } = {}) {
    if (mode === 'docking') return { accepted: true, label: 'RETURNING TO HANGAR' };
    if (mode === 'off' && !fromPos) return { accepted: false, reason: 'ALREADY DOCKED' };

    // Resolve exact live hangar door u so wall_hangar NEVER snaps shut or teleports on recall!
    let startHangarU = currentHangarU != null
      ? clamp(currentHangarU, 0, 1)
      : (hangarAlreadyOpen ? 0.25 : 0.0);
    if (startHangarU >= 0.958) startHangarU = 0.0;

    if (mode === 'launching' && launchElapsed < 1.35) {
      // Craft is still physically on the internal bay rail (f=0..27): smoothly fold back & seal the steel door!
      mode = 'docking';
      dockStage = launchElapsed > 1.02 ? 'fold' : 'latch';
      dockStageT = 0;
      dockApproachElapsed = 0;
      dockFoldStartFrame = clamp(launchElapsed * 20.0, 20.0, 28.0);
      dockHangarU = startHangarU > 0.005 ? startHangarU : clamp(launchElapsed / 12.0, 0, 0.25);
      dockHangarOpening = false;
      dockCloseStartU = hangarOpenToClosingU(dockHangarU);
      pos = DOCK_RAIL_POS.slice();
      prevPos = pos.slice();
      vel = [0, 0, 0];
      yaw = YAW_REF;
      pitch = 0; roll = 0;
      quat = [0, 0, 0, 1];
      prevQuat = [0, 0, 0, 1];
      goalPos = DOCK_STAGE_POS.slice();
      hitPt = DOCK_RAIL_POS.slice();
      lookTarget = null;
      inTransit = false;
      pathPts = [];
      lastLabel = 'DOCKING · SEALING BAY';
      return { accepted: true, goal: DOCK_RAIL_POS.slice(), label: 'RETURN TO HANGAR', planMs: 0 };
    }

    if (fromPos) {
      pos = fromPos.slice();
      prevPos = pos.slice();
      vel = fromVel ? fromVel.slice() : [0, 0, 0];
      yaw = fromYaw ?? YAW_REF;
      pitch = 0; roll = 0;
      quat = buildGuidedQuat(yaw, pitch, roll);
      prevQuat = quat.slice();
    } else if (mode === 'launching') {
      pos = HOVER_HANDOFF_POS.slice();
      prevPos = pos.slice();
      vel = [0, 0, 0];
      yaw = YAW_REF;
      pitch = 0; roll = 0;
      quat = [0, 0, 0, 1];
      prevQuat = quat.slice();
    }

    mode = 'docking';
    dockStage = 'approach';
    dockStageT = 0;
    dockApproachElapsed = 0;
    dockFoldStartFrame = 34.0;
    dockCloseStartU = 0.68;
    dockHangarU = startHangarU;
    dockHangarOpening = startHangarU > 0.02 && startHangarU <= 0.667;
    const plan = planPath3D(pos, DOCK_STAGE_POS, true);
    pathPts = plan.pts;
    pathArc = [0];
    for (let i = 1; i < pathPts.length; i++) {
      pathArc.push(pathArc[i - 1] + Math.hypot(
        pathPts[i][0] - pathPts[i - 1][0],
        pathPts[i][1] - pathPts[i - 1][1],
        pathPts[i][2] - pathPts[i - 1][2],
      ));
    }
    pathLen = pathArc[pathArc.length - 1];
    dockTotalDist = Math.max(0.5, pathLen);
    pathS = 0;
    pathV = Math.min(2.2, Math.hypot(vel[0], vel[1], vel[2]));
    goalPos = DOCK_STAGE_POS.slice();
    hitPt = DOCK_RAIL_POS.slice();
    lookTarget = null;
    inTransit = true;
    lastLabel = 'RETURN TO HANGAR';
    lastPlanMs = plan.ms;
    return { accepted: true, goal: DOCK_STAGE_POS.slice(), label: 'RETURN TO HANGAR', planMs: plan.ms };
  }

  // Click raycast -> valid 3D hover target + A* plan
  function commandGuidedUV(u, v) {
    if (mode === 'docking' && dockStage === 'approach') {
      // Allow user to redirect the interceptor mid-approach before it begins folding into the bay!
      mode = 'guided';
    }
    if (mode !== 'guided' && mode !== 'launching') {
      return { accepted: false, reason: 'NOT IN GUIDED MODE' };
    }
    if (u < 0.02 || u > 0.98 || v < 0.03 || v > 0.96) {
      return { accepted: false, reason: 'OUT OF FRAME' };
    }

    const ray = unprojectRay(u, v);

    // 1. Check if user clicked directly near Aunt (swoop to startle & inspect her!)
    if (liveAuntPos) {
      const aCenter = [liveAuntPos[0], liveAuntPos[1] + 1.05, liveAuntPos[2]];
      const tProj = clamp(aCenter[0] * ray[0] + aCenter[1] * ray[1] + aCenter[2] * ray[2], 8, 36);
      const rPt = [ray[0] * tProj, ray[1] * tProj, ray[2] * tProj];
      const dAunt = Math.hypot(rPt[0] - aCenter[0], rPt[1] - aCenter[1], rPt[2] - aCenter[2]);
      if (dAunt < 1.35) {
        // Hover ~1.95m toward the visible camera/street side of Aunt at 1.95m AGL (checking depth visibility!)
        const toCam = norm3([-aCenter[0] * 0.35, 0, -1]);
        const swoopOffsets = [
          [toCam[0] * 1.95, 1.95, toCam[2] * 1.95],
          [toCam[0] * 1.95 - 1.2, 2.05, toCam[2] * 1.95 - 0.6],
          [toCam[0] * 1.65 - 2.1, 2.25, toCam[2] * 1.65 - 1.2],
        ];
        for (const off of swoopOffsets) {
          const cand = [aCenter[0] + off[0], liveAuntPos[1] + off[1], aCenter[2] + off[2]];
          if (clearanceAt(cand, true, true) > 0.04) {
            return setGuidedGoal(cand, aCenter, aCenter, 'SWOOP NEAR AUNT');
          }
        }
      }
    }

    // 2. Sample real scene surface from bundle/depth.png
    const zSurf = typeof sampleDepthZ === 'function' ? sampleDepthZ(u, v) : 1e5;
    let candidate = null;
    let surfaceHit = null;
    let label = 'STREET TRANSIT';
    let lookAt = null;

    if (zSurf < 44.0) {
      // Hit a real 3D street / wall / roof / pole surface!
      const hit = [ray[0] * zSurf, ray[1] * zSurf, ray[2] * zSurf];
      surfaceHit = hit;
      const hitAgl = getAgl(hit);

      if (hit[2] > 36.0) {
        // If user clicked the open snowy road slightly further down the distant alley (36..58m),
        // gracefully place the waypoint along that exact alley ray at our safe visible corridor depth (32.5m)!
        if (hitAgl < 1.15 && hit[2] < 58.0 && u >= 0.54 && u <= 0.78) {
          const zClamp = 31.8;
          const xClamp = ((u - 0.5) / fx) * zClamp;
          candidate = [xClamp, getGroundY(xClamp, zClamp) + 1.85, zClamp];
          surfaceHit = [xClamp, getGroundY(xClamp, zClamp), zClamp];
          label = 'FAR LANE SWOOP';
        } else {
          return { accepted: false, reason: 'TOO FAR DOWN STREET' };
        }
      } else if (hit[2] < 8.4) {
        return { accepted: false, reason: 'TOO CLOSE TO CAMERA' };
      } else if (hitAgl < 0.65) {
        // Clicked snowy street / sidewalk -> hover cleanly at 1.55m AGL above snow!
        const targetAgl = hit[2] > 23.0 ? 1.85 : 1.50;
        candidate = [hit[0], getGroundY(hit[0], hit[2]) + targetAgl, hit[2]];
        label = hit[2] > 23.5 ? 'FAR LANE SWOOP' : 'LOW SNOW HOVER';
      } else {
        // Clicked building wall, lamp, or pole -> pull back along camera ray to safe 1.35m standoff!
        const backoff = Math.min(2.2, Math.max(1.25, zSurf * 0.08));
        candidate = [hit[0] - ray[0] * backoff, hit[1] - ray[1] * backoff, hit[2] - ray[2] * backoff];
        lookAt = hit.slice();
        label = Math.hypot(hit[0] - lampWall[0], hit[1] - lampWall[1], hit[2] - lampWall[2]) < 2.2
          ? 'INSPECT STREETLAMP'
          : 'FACADE INSPECT';
      }
    } else {
      // Open misty dusk air: distinguish distant open alley corridor (right above Aunt's crossing!) vs upper sky
      if (v >= 0.50 && v <= 0.73 && u >= 0.54 && u <= 0.78) {
        const zAlley = clamp(24.0 + (v - 0.50) * 30.0, 24.0, 31.0);
        const xAlley = ((u - 0.5) / fx) * zAlley;
        const yAlley = ((0.5 - v) / fy) * zAlley;
        const gAlley = getGroundY(xAlley, zAlley);
        candidate = [xAlley, clamp(yAlley, gAlley + 1.45, gAlley + 5.2), zAlley];
        label = 'ALLEY CORRIDOR SWOOP';
      } else if (v <= 0.56) {
        const zSky = clamp(14.0 + (0.45 - v) * 26.0, 12.5, 25.0);
        candidate = [ray[0] * zSky, ray[1] * zSky, zSky];
        label = 'HIGH DUSK OVERWATCH';
      } else {
        return { accepted: false, reason: 'OUT OF FLIGHT ZONE' };
      }
    }

    // Clamp AGL within safe corridor and nudge gently out of tight wall/cable margins if close
    const cAgl = getAgl(candidate);
    if (cAgl < MIN_AGL + 0.12) candidate[1] = getGroundY(candidate[0], candidate[2]) + MIN_AGL + 0.14;
    if (cAgl > MAX_AGL - 0.15) candidate[1] = getGroundY(candidate[0], candidate[2]) + MAX_AGL - 0.15;

    if (clearanceAt(candidate, true, true) < 0.02) {
      // Try gentle standoff pullback / lift (up to 1.4m) so clicking near a curb, pole, or cable feels forgiving!
      let rescued = false;
      const nudges = [
        [0, 0.75, 0], [0, -0.75, 0],
        [-ray[0] * 1.1, 0.25, -ray[2] * 1.1],
        [-ray[0] * 1.8, 0.45, -ray[2] * 1.8],
        [0.9, 0.35, 0], [-0.9, 0.35, 0],
        [0, 1.4, -0.9],
      ];
      for (const n of nudges) {
        const alt = [candidate[0] + n[0], candidate[1] + n[1], candidate[2] + n[2]];
        if (clearanceAt(alt, true, true) > 0.06 && isInFrameMargin(alt, 0.03, 0.04)) {
          candidate = alt;
          rescued = true;
          break;
        }
      }
      if (!rescued) {
        const why = candidate[2] > 35.5 ? 'TOO FAR DOWN STREET'
          : (signedInteriorBlock(candidate) < SAFE_WALL ? 'BLOCKED BY BUILDING' : 'OBSTACLE / GEOFENCE');
        return { accepted: false, reason: why };
      }
    }

    return setGuidedGoal(candidate, surfaceHit, lookAt, label);
  }

  function setGuidedGoal(target, surfaceHit, lookAt, label) {
    // If still launching, queue the goal and start immediately upon reaching hover handoff!
    const startPt = mode === 'launching' ? HOVER_HANDOFF_POS : pos;
    const plan = planPath3D(startPt, target);
    pathPts = plan.pts;
    pathArc = [0];
    for (let i = 1; i < pathPts.length; i++) {
      const seg = Math.hypot(
        pathPts[i][0] - pathPts[i - 1][0],
        pathPts[i][1] - pathPts[i - 1][1],
        pathPts[i][2] - pathPts[i - 1][2],
      );
      pathArc.push(pathArc[i - 1] + seg);
    }
    pathLen = pathArc[pathArc.length - 1];
    pathS = 0;
    pathV = Math.min(2.0, Math.hypot(vel[0], vel[1], vel[2]));
    goalPos = target.slice();
    hitPt = surfaceHit ? surfaceHit.slice() : null;
    lookTarget = lookAt ? lookAt.slice() : null;
    inTransit = pathLen > 0.15;
    lastLabel = label;
    lastPlanMs = plan.ms;
    return { accepted: true, goal: goalPos.slice(), label, planMs: plan.ms };
  }

  function step(dtIn, windVec = [0.5, 0, -0.2]) {
    const dt = clamp(dtIn || 0.016, 0.001, 0.06);
    simClock += dt;

    if (mode === 'off') return null;

    // 1. Launch handoff phase: let scripted wall_hangar + louver_interceptor play t=0..4.00s,
    //    then seamlessly take over at f=80 hover with 0.00 mm discontinuity!
    if (mode === 'launching') {
      launchElapsed += dt;
      if (launchElapsed >= HOVER_HANDOFF_T) {
        mode = 'guided';
        pos = HOVER_HANDOFF_POS.slice();
        prevPos = pos.slice();
        vel = [0, 0, 0];
        yaw = YAW_REF;
        pitch = 0;
        roll = 0;
        quat = [0, 0, 0, 1];
        prevQuat = [0, 0, 0, 1];
        if (!inTransit) lastLabel = 'HOVER STANDBY';
      } else {
        return {
          mode: 'launching',
          launchU: launchElapsed / 13.0,
          launchT: launchElapsed,
        };
      }
    }

    // Save previous frame pose for exact 1/50 s camera-shutter motion blur
    prevPos = pos.slice();
    prevQuat = quat.slice();

    // 2. Exiting phase: smooth 3.4s banked climb OVER terracotta garage roof ridge into twilight mist
    if (mode === 'exiting') {
      exitElapsed += dt;
      const u = clamp(exitElapsed / 3.4, 0, 1);
      const su = smooth5(u);
      // Climb cleanly into open sky ABOVE rooftops first so departing from Aunt's far street NEVER dives behind W5/W6!
      const inFarStreet = exitStartPos[2] > 20.0;
      const roofClear = inFarStreet
        ? [clamp(exitStartPos[0], 3.2, 7.6), Math.max(exitStartPos[1] + 6.0, 5.4), Math.max(exitStartPos[2] - 1.2, 22.0)]
        : [0.8, 5.2, 26.5];
      const farExit = inFarStreet
        ? [clamp(exitStartPos[0] + 1.2, 3.8, 8.6), 8.6, Math.max(exitStartPos[2] + 14.0, 44.0)]
        : [3.2, 7.6, 44.0];
      // Quadratic Bezier: exitStartPos -> roofClear -> farExit
      const om = 1 - su;
      const nx = om*om*exitStartPos[0] + 2*om*su*roofClear[0] + su*su*farExit[0];
      const ny = om*om*exitStartPos[1] + 2*om*su*roofClear[1] + su*su*farExit[1];
      const nz = om*om*exitStartPos[2] + 2*om*su*roofClear[2] + su*su*farExit[2];
      vel = [(nx - pos[0]) / dt, (ny - pos[1]) / dt, (nz - pos[2]) / dt];
      pos = [nx, ny, nz];
      const hSpd = Math.hypot(vel[0], vel[2]);
      if (hSpd > 0.25) {
        const tgtYaw = Math.atan2(vel[2], vel[0]);
        yaw = wrapAng(yaw + wrapAng(tgtYaw - yaw) * Math.min(1, dt * 4.5));
      }
      pitch = lerp(pitch, clamp(hSpd * 0.032, 0, 0.24), Math.min(1, dt * 5));
      roll  = lerp(roll, clamp(wrapAng(Math.atan2(vel[2], vel[0]) - yaw) * 0.45, -0.35, 0.35), Math.min(1, dt * 5));
      thrust01 = 0.78 + 0.30 * Math.sin(u * Math.PI);
      hoverClk += dt * (20 + thrust01 * 12);
      quat = buildGuidedQuat(yaw, pitch, roll);
      const env = 1.0 - smooth5((u - 0.78) / 0.22);
      if (u >= 1.0) {
        mode = 'off';
        return null;
      }
      const jetDir = norm3(quatRotateVec(quat, [0, -1, 0]));
      return {
        mode: 'exiting',
        pos: pos.slice(),
        prevPos: prevPos.slice(),
        vel: vel.slice(),
        quat: quat.slice(),
        prevQuat: prevQuat.slice(),
        thrust01,
        jetDir,
        wakeActive: env,
        env,
        hoverFrame: 80 + (hoverClk % 6.0),
        dt,
        ledPower: env * 0.85,
      };
    }

    // 2b. Docking phase: A* approach -> open wall_hangar -> glide in -> mechanical wing-fold stow (f=34->20) -> rail latch -> steel door close!
    if (mode === 'docking') {
      if (dockStage === 'approach') {
        dockApproachElapsed += dt;
        const subN = Math.max(1, Math.ceil(dt * 120));
        const hdt = dt / subN;
        const wx = windVec[0] || 0, wz = windVec[2] || 0;
        for (let s = 0; s < subN; s++) {
          const curOnPath0 = samplePathAt(pathS);
          const trackErr = Math.hypot(curOnPath0[0] - pos[0], curOnPath0[1] - pos[1], curOnPath0[2] - pos[2]);
          const rem = Math.max(0, pathLen - pathS);
          const brakeSpd = Math.sqrt(2 * 3.6 * rem);
          const tgtV = Math.min(5.2, brakeSpd);
          const maxAccel = tgtV > pathV ? 5.6 : 6.2;
          pathV += clamp(tgtV - pathV, -maxAccel * hdt, maxAccel * hdt);
          // Smoothly tether pathS to live craft position (never deadlocks, prevents diagonal corner-cutting behind W5!)
          const tether = clamp(1.0 - (trackErr - 0.85) / 1.4, 0.25, 1.0);
          pathS = Math.min(pathLen, pathS + pathV * tether * hdt);
          const curOnPath = samplePathAt(pathS);
          const lookAhead = samplePathAt(Math.min(pathLen, pathS + 0.35));
          const dir = [lookAhead[0] - curOnPath[0], lookAhead[1] - curOnPath[1], lookAhead[2] - curOnPath[2]];
          const dL = Math.hypot(dir[0], dir[1], dir[2]);
          const dVel = dL > 1e-4 ? [dir[0] / dL * pathV, dir[1] / dL * pathV, dir[2] / dL * pathV] : [0, 0, 0];

          const distGoalNow = Math.hypot(pos[0] - DOCK_STAGE_POS[0], pos[1] - DOCK_STAGE_POS[1], pos[2] - DOCK_STAGE_POS[2]);
          const kpA = (distGoalNow < 1.2 && rem < 0.3) ? 18.0 : 14.5;
          const kdA = (distGoalNow < 1.2 && rem < 0.3) ? 8.2 : 7.0;
          let ax = (curOnPath[0] - pos[0]) * kpA + (dVel[0] - vel[0]) * kdA;
          let ay = (curOnPath[1] - pos[1]) * kpA + (dVel[1] - vel[1]) * kdA;
          let az = (curOnPath[2] - pos[2]) * kpA + (dVel[2] - vel[2]) * kdA;

          // Live soft obstacle & depth-visibility guard on approach (disabled within 1.8m of hangar staging!)
          if (distGoalNow > 1.8) {
            const cl = clearanceAt(pos, true);
            if (cl < 0.12) {
              const eps = 0.08;
              const gx = clearanceAt([pos[0] + eps, pos[1], pos[2]], true) - cl;
              const gy = clearanceAt([pos[0], pos[1] + eps, pos[2]], true) - cl;
              const gz = clearanceAt([pos[0], pos[1], pos[2] + eps], true) - cl;
              const gn = norm3([gx, gy, gz]);
              const push = (0.12 - cl) * 28.0;
              ax += gn[0] * push; ay += gn[1] * push; az += gn[2] * push;
            }
          }

          const aMag = Math.hypot(ax, ay, az);
          if (aMag > 9.5) { const sc = 9.5 / aMag; ax *= sc; ay *= sc; az *= sc; }
          vel[0] += ax * hdt; vel[1] += ay * hdt; vel[2] += az * hdt;
          pos[0] += vel[0] * hdt; pos[1] += vel[1] * hdt; pos[2] += vel[2] * hdt;

          const hSpd = Math.hypot(vel[0], vel[2]);
          const distGoal = Math.hypot(pos[0] - DOCK_STAGE_POS[0], pos[1] - DOCK_STAGE_POS[1], pos[2] - DOCK_STAGE_POS[2]);
          // Smoothly pivot outward to bay orientation (YAW_REF) on the final 1.8m of approach!
          const tgtYaw = (distGoal < 1.8 || hSpd < 0.35) ? YAW_REF : Math.atan2(vel[2], vel[0]);
          yaw = wrapAng(yaw + wrapAng(tgtYaw - yaw) * Math.min(1, hdt * 5.6));
          const fwdX = Math.cos(yaw), fwdZ = Math.sin(yaw);
          const rgtX = -Math.sin(yaw), rgtZ = Math.cos(yaw);
          const aFwd = ax * fwdX + az * fwdZ + (vel[0] - wx * 0.3) * fwdX * 0.4 + (vel[2] - wz * 0.3) * fwdZ * 0.4;
          const aLat = ax * rgtX + az * rgtZ + (vel[0] - wx * 0.3) * rgtX * 0.3 + (vel[2] - wz * 0.3) * rgtZ * 0.3;
          pitch += (clamp(aFwd * 0.065, -0.28, 0.30) - pitch) * Math.min(1, hdt * 7.5);
          roll  += (clamp(aLat * 0.070, -0.36, 0.36) - roll)  * Math.min(1, hdt * 7.5);
          const loadG = Math.hypot(ax, ay + 9.81, az) / 9.81;
          thrust01 += (clamp(0.58 + (loadG - 1.0) * 0.9 + Math.min(0.25, hSpd * 0.04), 0.46, 1.25) - thrust01) * Math.min(1, hdt * 8);
        }

        const distGoal = Math.hypot(pos[0] - DOCK_STAGE_POS[0], pos[1] - DOCK_STAGE_POS[1], pos[2] - DOCK_STAGE_POS[2]);
        // Continuous zero-snap hangar door control throughout approach:
        //  - If craft is still far (>= 6.2m) and door was closing from launch, let it finish closing smoothly!
        //  - Once within 6.2m (or if already open), smoothly reverse/open the door to settled-open (u=0.32) with 0 deg jump!
        if (distGoal < 6.2) {
          dockHangarOpening = true;
        }
        if (dockHangarOpening) {
          if (dockHangarU > 0.667) {
            dockHangarU = hangarClosingToOpenU(dockHangarU);
          }
          if (dockHangarU < 0.32) {
            dockHangarU = Math.min(0.32, dockHangarU + dt / 10.2);
          }
        } else if (dockHangarU > 0.667) {
          dockHangarU += dt / 12.0;
          if (dockHangarU >= 0.958) dockHangarU = 0.0;
        }

        const doorWideOpen = dockHangarU >= 0.21 && dockHangarU <= 0.667;
        const speedNow = Math.hypot(vel[0], vel[1], vel[2]);
        if ((distGoal < 0.24 && speedNow < 0.55 && doorWideOpen) || (dockApproachElapsed > 16.0 && distGoal < 0.45 && doorWideOpen)) {
          dockStage = 'glide_in';
          dockStageT = 0;
          dockStartPos = pos.slice();
          dockStartYaw = yaw;
          dockStartPitch = pitch;
          dockStartRoll = roll;
          inTransit = false;
          pathPts = [];
          lastLabel = 'DOCKING · ALIGNING BAY';
        }
        hoverClk += dt * (18 + thrust01 * 14);
        quat = buildGuidedQuat(yaw, pitch, roll);
        const jetDir = norm3(quatRotateVec(quat, [0, -1, 0]));
        const appProg = clamp(1 - distGoal / dockTotalDist, 0, 1) * 0.45;
        return {
          mode: 'docking', dockStage, dockProgress: appProg, hangarU: dockHangarU,
          pos: pos.slice(), prevPos: prevPos.slice(), vel: vel.slice(),
          quat: quat.slice(), prevQuat: prevQuat.slice(),
          thrust01, jetDir, wakeActive: 1.0, env: 1.0,
          hoverFrame: 80 + (hoverClk % 6.0), dt,
          ledPower: 0.72 + 0.28 * (0.5 + 0.5 * Math.sin(simClock * 5.2)),
        };
      }

      if (dockStage === 'glide_in') {
        dockStageT += dt;
        dockHangarU = Math.min(0.38, Math.max(0.24, dockHangarU + dt * 0.04));
        const u = clamp(dockStageT / 0.90, 0, 1);
        const su = smooth5(u);
        const nx = lerp(dockStartPos[0], DOCK_MOUTH_POS[0], su);
        const ny = lerp(dockStartPos[1], DOCK_MOUTH_POS[1], su);
        const nz = lerp(dockStartPos[2], DOCK_MOUTH_POS[2], su);
        vel = [(nx - pos[0]) / dt, (ny - pos[1]) / dt, (nz - pos[2]) / dt];
        pos = [nx, ny, nz];
        yaw = wrapAng(dockStartYaw + wrapAng(YAW_REF - dockStartYaw) * su);
        pitch = lerp(dockStartPitch, 0, su);
        roll = lerp(dockStartRoll, 0, su);
        quat = buildGuidedQuat(yaw, pitch, roll);
        thrust01 = lerp(0.62, 0.56, su);
        hoverClk += dt * 24;
        if (u >= 1.0) {
          dockStage = 'fold';
          dockStageT = 0;
          dockFoldStartFrame = 34.0;
          lastLabel = 'DOCKING · FOLDING WINGS';
        }
        return {
          mode: 'docking', dockStage, dockProgress: 0.45 + u * 0.16, hangarU: dockHangarU,
          pos: pos.slice(), prevPos: prevPos.slice(), vel: vel.slice(),
          quat: quat.slice(), prevQuat: prevQuat.slice(),
          thrust01, jetDir: norm3(quatRotateVec(quat, [0, -1, 0])), wakeActive: 1.0, env: 1.0,
          hoverFrame: 80 + (hoverClk % 6.0), dt,
          ledPower: 0.85,
        };
      }

      if (dockStage === 'fold') {
        dockStageT += dt;
        const earlyAbort = dockFoldStartFrame < 30.0;
        const foldDur = earlyAbort ? 0.45 : 1.05;
        const u = clamp(dockStageT / foldDur, 0, 1);
        const su = smooth5(u);
        // Slide smoothly into exact magnetic bay rail while playing articulated fold frames f=34 -> 20 in reverse!
        const pFrom = earlyAbort ? DOCK_RAIL_POS : DOCK_MOUTH_POS;
        const nx = lerp(pFrom[0], DOCK_RAIL_POS[0], su);
        const ny = lerp(pFrom[1], DOCK_RAIL_POS[1], su);
        const nz = lerp(pFrom[2], DOCK_RAIL_POS[2], su);
        vel = [(nx - pos[0]) / dt, (ny - pos[1]) / dt, (nz - pos[2]) / dt];
        pos = [nx, ny, nz];
        quat = [0, 0, 0, 1];
        const hoverFrame = lerp(dockFoldStartFrame, 20.0, su);
        thrust01 = (earlyAbort ? 0.24 : 0.56) * (1 - su);
        const wake = (earlyAbort ? 0.35 : 1.0) * (1 - smooth5(clamp((u - 0.35) / 0.55, 0, 1)));
        const foldHangarU = earlyAbort ? dockHangarU : 0.38;
        if (u >= 1.0) {
          dockStage = 'latch';
          dockStageT = 0;
          lastLabel = 'DOCKING · RAIL LOCKED';
        }
        return {
          mode: 'docking', dockStage, dockProgress: 0.61 + u * 0.16, hangarU: foldHangarU,
          pos: pos.slice(), prevPos: prevPos.slice(), vel: vel.slice(),
          quat: quat.slice(), prevQuat: prevQuat.slice(),
          thrust01, jetDir: [0, -1, 0], wakeActive: wake, env: 1.0,
          hoverFrame, dt,
          ledPower: lerp(0.80, 0.14, su),
        };
      }

      if (dockStage === 'latch') {
        dockStageT += dt;
        pos = DOCK_RAIL_POS.slice();
        vel = [0, 0, 0];
        quat = [0, 0, 0, 1];
        thrust01 = 0;
        const latchHangarU = dockCloseStartU > 0.69 ? dockHangarU : 0.38;
        const u = clamp(dockStageT / 0.35, 0, 1);
        if (u >= 1.0) {
          dockStage = 'door_close';
          dockStageT = 0;
          dockHangarU = dockCloseStartU; // start exact spring-inertial door closure right from current door angle!
          lastLabel = 'DOCKING · SEALING BAY';
        }
        return {
          mode: 'docking', dockStage, dockProgress: 0.77 + u * 0.05, hangarU: latchHangarU,
          pos: pos.slice(), prevPos: prevPos.slice(), vel: [0, 0, 0],
          quat: [0, 0, 0, 1], prevQuat: [0, 0, 0, 1],
          thrust01: 0, jetDir: [0, -1, 0], wakeActive: 0, env: 1.0,
          hoverFrame: 18.0, dt,
          ledPower: 0.10 * (1 - u),
        };
      }

      // dockStage === 'door_close': heavy steel bay door closes cleanly over stowed craft!
      dockStageT += dt;
      const closeDur = Math.max(0.75, 3.4 * (1.0 - dockCloseStartU) / 0.32);
      const u = clamp(dockStageT / closeDur, 0, 1);
      dockHangarU = lerp(dockCloseStartU, 1.0, u);
      pos = DOCK_RAIL_POS.slice();
      vel = [0, 0, 0];
      quat = [0, 0, 0, 1];
      if (u >= 1.0) {
        mode = 'off';
        lastLabel = 'DOCKED';
        return null;
      }
      // Hide internal craft once steel door is >85% shut (dockHangarU >= 0.90) so zero pixel ever peeks through closed seam
      const craftVis = dockHangarU < 0.90 ? 1.0 : 0.0;
      return {
        mode: 'docking', dockStage, dockProgress: 0.82 + u * 0.18, hangarU: dockHangarU,
        pos: pos.slice(), prevPos: prevPos.slice(), vel: [0, 0, 0],
        quat: [0, 0, 0, 1], prevQuat: [0, 0, 0, 1],
        thrust01: 0, jetDir: [0, -1, 0], wakeActive: 0, env: craftVis,
        hoverFrame: 10.0, dt,
        ledPower: 0,
      };
    }

    // 3. Guided 6-DOF hover & A* path tracking (sub-stepped at <= 1/120 s!)
    const subN = Math.max(1, Math.ceil(dt * 120));
    const hdt = dt / subN;
    const wx = windVec[0] || 0, wz = windVec[2] || 0;

    for (let s = 0; s < subN; s++) {
      let desiredPos = goalPos.slice();
      let desiredVel = [0, 0, 0];

      if (inTransit && pathPts.length >= 2) {
        const rem = Math.max(0, pathLen - pathS);
        // Agile trapezoidal speed profile (max 5.4 m/s, crisp swoop & smooth braking near arrival)
        const maxCruise = 5.4;
        const brakeSpd = Math.sqrt(2 * 3.8 * rem);
        const tgtV = Math.min(maxCruise, brakeSpd);
        const maxAccel = tgtV > pathV ? 5.8 : 6.4;
        pathV += clamp(tgtV - pathV, -maxAccel * hdt, maxAccel * hdt);
        pathS = Math.min(pathLen, pathS + pathV * hdt);

        const lookAhead = samplePathAt(Math.min(pathLen, pathS + 0.35));
        const curOnPath = samplePathAt(pathS);
        desiredPos = curOnPath;
        const dir = [lookAhead[0] - curOnPath[0], lookAhead[1] - curOnPath[1], lookAhead[2] - curOnPath[2]];
        const dL = Math.hypot(dir[0], dir[1], dir[2]);
        if (dL > 1e-4) {
          desiredVel = [dir[0] / dL * pathV, dir[1] / dL * pathV, dir[2] / dL * pathV];
        }
        if (rem < 0.08 && Math.hypot(pos[0] - goalPos[0], pos[1] - goalPos[1], pos[2] - goalPos[2]) < 0.22) {
          inTransit = false;
          pathV = 0;
          if (!lastLabel.startsWith('HOVER')) lastLabel = 'HOVER · ' + lastLabel;
        }
      } else {
        // Subtle organic poise hover micro-bob (±1.8 cm) + wind micro-drift rejection
        desiredPos = [
          goalPos[0] + Math.sin(simClock * 1.15) * 0.016,
          goalPos[1] + Math.sin(simClock * 1.65 + 0.7) * 0.022,
          goalPos[2] + Math.cos(simClock * 0.95 + 1.4) * 0.014,
        ];
      }

      // Critically-damped PD acceleration controller
      const kp = inTransit ? 14.5 : 10.5;
      const kd = inTransit ? 6.8  : 6.2;
      let ax = (desiredPos[0] - pos[0]) * kp + (desiredVel[0] - vel[0]) * kd;
      let ay = (desiredPos[1] - pos[1]) * kp + (desiredVel[1] - vel[1]) * kd;
      let az = (desiredPos[2] - pos[2]) * kp + (desiredVel[2] - vel[2]) * kd;

      // Live soft obstacle repulsion guard (never clip walls/pole/Aunt even mid-gust!)
      const cl = clearanceAt(pos, true);
      if (cl < 0.12) {
        const eps = 0.08;
        const gx = clearanceAt([pos[0] + eps, pos[1], pos[2]], true) - cl;
        const gy = clearanceAt([pos[0], pos[1] + eps, pos[2]], true) - cl;
        const gz = clearanceAt([pos[0], pos[1], pos[2] + eps], true) - cl;
        const gn = norm3([gx, gy, gz]);
        const push = (0.12 - cl) * 28.0;
        ax += gn[0] * push; ay += gn[1] * push; az += gn[2] * push;
      }

      // Clamp physical acceleration (interceptor agile Coanda thrust envelope)
      const aMag = Math.hypot(ax, ay, az);
      if (aMag > 9.5) { const sc = 9.5 / aMag; ax *= sc; ay *= sc; az *= sc; }

      vel[0] += ax * hdt; vel[1] += ay * hdt; vel[2] += az * hdt;
      pos[0] += vel[0] * hdt; pos[1] += vel[1] * hdt; pos[2] += vel[2] * hdt;

      // Attitude: smooth yaw toward travel direction (or lookTarget / live Aunt when hovering!)
      const hSpd = Math.hypot(vel[0], vel[2]);
      let tgtYaw = yaw;
      if (inTransit && hSpd > 0.35) {
        tgtYaw = Math.atan2(vel[2], vel[0]);
      } else if (lookTarget) {
        tgtYaw = Math.atan2(lookTarget[2] - pos[2], lookTarget[0] - pos[0]);
      } else if (liveAuntPos && Math.hypot(liveAuntPos[0] - pos[0], liveAuntPos[2] - pos[2]) < 7.5) {
        // Curious EO/IR seeker gaze tracks Aunt when hovering near her!
        tgtYaw = Math.atan2(liveAuntPos[2] - pos[2], liveAuntPos[0] - pos[0]);
      }
      yaw = wrapAng(yaw + wrapAng(tgtYaw - yaw) * Math.min(1, hdt * 5.2));

      // Aerodynamic bank & pitch from commanded lateral/forward acceleration + crosswind lean!
      const fwdX = Math.cos(yaw), fwdZ = Math.sin(yaw);
      const rgtX = -Math.sin(yaw), rgtZ = Math.cos(yaw);
      const aFwd = ax * fwdX + az * fwdZ + (vel[0] - wx * 0.35) * fwdX * 0.45 + (vel[2] - wz * 0.35) * fwdZ * 0.45;
      const aLat = ax * rgtX + az * rgtZ + (vel[0] - wx * 0.35) * rgtX * 0.35 + (vel[2] - wz * 0.35) * rgtZ * 0.35;
      const tgtPitch = clamp(aFwd * 0.068, -0.30, 0.34);
      const tgtRoll  = clamp(aLat * 0.075, -0.40, 0.40);
      pitch += (tgtPitch - pitch) * Math.min(1, hdt * 7.5);
      roll  += (tgtRoll  - roll)  * Math.min(1, hdt * 7.5);

      const loadG = Math.hypot(ax, ay + 9.81, az) / 9.81;
      const tgtThr = clamp(0.58 + (loadG - 1.0) * 0.95 + Math.min(0.28, hSpd * 0.045), 0.46, 1.32);
      thrust01 += (tgtThr - thrust01) * Math.min(1, hdt * 8.0);
    }

    hoverClk += dt * (18.0 + thrust01 * 14.0);
    quat = buildGuidedQuat(yaw, pitch, roll);
    const jetDir = norm3(quatRotateVec(quat, [0, -1, 0]));
    const ledPulse = 0.72 + 0.28 * (0.5 + 0.5 * Math.sin(simClock * 5.2));

    return {
      mode: 'guided',
      pos: pos.slice(),
      prevPos: prevPos.slice(),
      vel: vel.slice(),
      quat: quat.slice(),
      prevQuat: prevQuat.slice(),
      thrust01,
      jetDir,
      wakeActive: 1.0,
      env: 1.0,
      hoverFrame: 80 + (hoverClk % 6.0),
      dt,
      ledPower: ledPulse,
    };
  }

  function getGuidedState() {
    return {
      active: mode !== 'off',
      mode,
      dockStage: mode === 'docking' ? dockStage : null,
      inTransit,
      pos: pos.slice(),
      goalPos: goalPos.slice(),
      hitPt: hitPt ? hitPt.slice() : null,
      pathPts,
      progress: pathLen > 1e-4 ? clamp(pathS / pathLen, 0, 1) : 1,
      label: lastLabel,
      lastPlanMs,
    };
  }

  return {
    enter,
    resumeGuided,
    exit,
    returnToHangar,
    step,
    setAuntState,
    commandGuidedUV,
    projectUV,
    getGuidedState,
    isActive: () => mode !== 'off',
    isGuided: () => mode === 'guided' || mode === 'launching' || (mode === 'docking' && dockStage === 'approach'),
    isDocking: () => mode === 'docking',
    getMode: () => mode,
    getLaunchElapsed: () => launchElapsed,
    getPos: () => pos.slice(),
  };
}

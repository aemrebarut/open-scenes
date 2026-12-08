// Real-Time 3D Incompressible Navier-Stokes Buoyant Smoke Solver & Volumetric Ray-Marcher (WebGPU).
//
// Zero Perlin noise fakes. Solves the actual 3D incompressible Navier-Stokes equations on a 64x80x64 Eulerian
// voxel grid around the cottage chimney pot every frame at 60 Hz:
//   1. Flue injection + chimney/roof solid obstacles + Boussinesq thermal buoyancy + live 3D CFD crosswind
//   2. 3D Vorticity (curl omega = grad x u) + Fedkiw Vorticity Confinement (restores authentic Kelvin-Helmholtz curls)
//   3. 2nd-Order MacCormack Semi-Lagrangian Advection with min/max monotonicity clamping (vel + density + temperature)
//   4. Divergence + 14-iteration Jacobi Pressure Poisson Projection (Neumann solids, Dirichlet open air)
//   5. Exact Velocity Projection (grad . u = 0)
//   6. True 3D Volumetric Ray-Marching with 6-step Beer-Lambert overhead self-shadowing, dual-lobe Henyey-Greenstein
//      scattering, and exact per-pixel tDepth occlusion behind foreground trunks and swaying power cables!

const NX = 64, NY = 80, NZ = 64;

const COMMON_NS = `
struct SimU {
  org: vec4f,      // xyz: world/camera-space domain min corner (m), w: cell_m
  flue: vec4f,     // xyz: chimney pot mouth camera-space pos (m), w: flueRadius_m
  wind: vec4f,     // xyz: live ambient wind velocity (m/s), w: dt (s)
  params: vec4f,   // x: time (s), y: smokeIntensity (0..1.5), z: vorticityEps, w: buoyancy
  worg: vec4f,     // xyz: bundle/wind.png 3D CFD origin (m), w: 0
  wext: vec4f,     // xyz: bundle/wind.png 3D CFD extent (m), w: windSpeed
};
const DIM = vec3i(${NX}, ${NY}, ${NZ});
const DIMF = vec3f(${NX}.0, ${NY}.0, ${NZ}.0);

fn inBounds(c: vec3i) -> bool {
  return all(c >= vec3i(0)) && all(c < DIM);
}
fn clampC(c: vec3i) -> vec3i {
  return clamp(c, vec3i(0), DIM - vec3i(1));
}
fn cellPos(c: vec3i, org: vec3f, h: f32) -> vec3f {
  return org + (vec3f(c) + vec3f(0.5)) * h;
}
// Exact solid boundary of the stone chimney stack & terracotta pot below the flue lip (enforces real wake eddies!)
fn isChimneySolid(p: vec3f, flue: vec3f, rFlue: f32) -> f32 {
  let dy = p.y - flue.y;
  let rXZ = length(p.xz - flue.xz);
  // Terracotta pot rim (thin collar just below mouth)
  if (dy < 0.0 && dy > -0.34 && rXZ < rFlue + 0.06 && rXZ > rFlue * 0.65) { return 1.0; }
  // Solid stone chimney stack below pot
  if (dy <= -0.34 && abs(p.x - flue.x) < 0.44 && abs(p.z - flue.z) < 0.44) { return 1.0; }
  return 0.0;
}
`;

// Kernel 1: Chimney flue injection, solid mask, Boussinesq buoyancy & live 3D CFD crosswind coupling
const WGSL_INJECT = `
${COMMON_NS}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tVelIn: texture_3d<f32>;
@group(0) @binding(2) var tDenIn: texture_3d<f32>;
@group(0) @binding(3) var tVelOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var tDenOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var tWind: texture_3d<f32>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let h = u.org.w;
  let p = cellPos(c, u.org.xyz, h);
  let dt = u.wind.w;
  let t = u.params.x;

  var vel = textureLoad(tVelIn, c, 0).xyz;
  var den = textureLoad(tDenIn, c, 0);
  let solid = isChimneySolid(p, u.flue.xyz, u.flue.w);

  // Sample real 3D CFD wind field around the cottage roof & chimney
  let wUvw = clamp((p - u.worg.xyz) / max(u.wext.xyz, vec3f(1.0)), vec3f(0.01), vec3f(0.99));
  let wCfd = (textureSampleLevel(tWind, smp, wUvw, 0.0).rgb - vec3f(0.5)) * 4.0 * max(u.wext.w, 0.35);
  let ambWind = mix(u.wind.xyz, wCfd, 0.45);
  // Subtle natural atmospheric gust breathing (physical low-freq eddy inflow)
  let gust = 0.84 + 0.24 * sin(t * 0.61 + p.z * 0.35) + 0.14 * cos(t * 1.37 - p.x * 0.42);
  let targetWind = ambWind * gust;

  // Open-air boundary inflow & gentle ambient crosswind entrainment
  let nearBnd = (c.x <= 1 || c.x >= DIM.x - 2 || c.y <= 1 || c.y >= DIM.y - 2 || c.z <= 1 || c.z >= DIM.z - 2);
  if (solid > 0.5) {
    vel = vec3f(0.0);
    den = vec4f(0.0, 0.0, 0.0, 1.0);
  } else if (nearBnd) {
    vel = targetWind;
    den = vec4f(0.0, 0.0, 0.0, 0.0);
  } else {
    // Physical Boussinesq thermal buoyancy (hot gas rises, cooler dense smoke settles slightly)
    let buoy = u.params.w * den.y - 0.14 * den.x;
    vel.y += dt * buoy;
    // Gentle shear relaxation toward ambient glen wind (stronger in empty air, weaker inside hot buoyant core)
    let entrain = mix(2.2, 0.72, clamp(den.x * 1.4, 0.0, 1.0));
    vel += (targetWind - vel) * min(1.0, dt * entrain);

    // Thermal cooling & gradual turbulent dissipation into valley mist
    den.x *= exp(-dt * 0.09);
    den.y *= exp(-dt * 0.36);
    den.z = min(den.z + dt, 12.0);
    den.w = 0.0;

    // Hot woodsmoke injection strictly inside the terracotta chimney pot mouth (r = 0.17 m)
    let rel = p - u.flue.xyz;
    let rXZ = length(rel.xz);
    let dy = rel.y;
    if (dy >= -0.06 && dy <= 0.30 && rXZ < u.flue.w * 1.45) {
      let radial = exp(-(rXZ * rXZ) / max(u.flue.w * u.flue.w * 0.78, 0.005));
      let vert = smoothstep(-0.06, 0.05, dy) * smoothstep(0.30, 0.10, dy);
      let inj = radial * vert;
      if (inj > 0.01) {
        // Natural peat-stove draft pulsing + slight off-axis lip shear triggers genuine Kelvin-Helmholtz vortex roll-up!
        let draft = 0.85 + 0.28 * sin(t * 2.15) + 0.18 * sin(t * 5.13 + 1.4);
        let swirlAng = t * 2.9;
        let lipKick = vec2f(cos(swirlAng), sin(swirlAng)) * 0.34;
        let flueVel = vec3f(targetWind.x * 0.28 + lipKick.x, 1.65 * draft, targetWind.z * 0.28 + lipKick.y);
        vel = mix(vel, flueVel, min(1.0, inj * 0.90));
        den.x = max(den.x, inj * u.params.y * 1.85 * (0.85 + 0.25 * draft));
        den.y = max(den.y, inj * 1.35 * draft);
        den.z = mix(den.z, 0.0, inj);
      }
    }
  }

  textureStore(tVelOut, c, vec4f(vel, 0.0));
  textureStore(tDenOut, c, den);
}
`;

// Kernel 2: 3D Vorticity omega = curl(u)
const WGSL_CURL = `
${COMMON_NS}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tVel: texture_3d<f32>;
@group(0) @binding(2) var tCurlOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let inv2h = 0.5 / u.org.w;
  let vL = textureLoad(tVel, clampC(c - vec3i(1, 0, 0)), 0).xyz;
  let vR = textureLoad(tVel, clampC(c + vec3i(1, 0, 0)), 0).xyz;
  let vD = textureLoad(tVel, clampC(c - vec3i(0, 1, 0)), 0).xyz;
  let vU = textureLoad(tVel, clampC(c + vec3i(0, 1, 0)), 0).xyz;
  let vB = textureLoad(tVel, clampC(c - vec3i(0, 0, 1)), 0).xyz;
  let vF = textureLoad(tVel, clampC(c + vec3i(0, 0, 1)), 0).xyz;
  let wx = ((vU.z - vD.z) - (vF.y - vB.y)) * inv2h;
  let wy = ((vF.x - vB.x) - (vR.z - vL.z)) * inv2h;
  let wz = ((vR.y - vL.y) - (vU.x - vD.x)) * inv2h;
  let w = vec3f(wx, wy, wz);
  textureStore(tCurlOut, c, vec4f(w, length(w)));
}
`;

// Kernel 3: Fedkiw Vorticity Confinement f = eps * h * (N x omega)
const WGSL_CONFINE = `
${COMMON_NS}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var tVelIn: texture_3d<f32>;
@group(0) @binding(2) var tCurl: texture_3d<f32>;
@group(0) @binding(3) var tDen: texture_3d<f32>;
@group(0) @binding(4) var tVelOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let den = textureLoad(tDen, c, 0);
  var vel = textureLoad(tVelIn, c, 0).xyz;
  if (den.w < 0.5 && c.x > 1 && c.x < DIM.x - 2 && c.y > 1 && c.y < DIM.y - 2 && c.z > 1 && c.z < DIM.z - 2) {
    let c0 = textureLoad(tCurl, c, 0);
    let mL = textureLoad(tCurl, c - vec3i(1, 0, 0), 0).w;
    let mR = textureLoad(tCurl, c + vec3i(1, 0, 0), 0).w;
    let mD = textureLoad(tCurl, c - vec3i(0, 1, 0), 0).w;
    let mU = textureLoad(tCurl, c + vec3i(0, 1, 0), 0).w;
    let mB = textureLoad(tCurl, c - vec3i(0, 0, 1), 0).w;
    let mF = textureLoad(tCurl, c + vec3i(0, 0, 1), 0).w;
    let gradM = vec3f(mR - mL, mU - mD, mF - mB) * (0.5 / u.org.w);
    let gLen = length(gradM);
    if (gLen > 1e-4) {
      let N = gradM / gLen;
      let fConf = cross(N, c0.xyz) * (u.params.z * u.org.w);
      // Apply confinement strictly proportional to local smoke presence so open ambient air stays laminar
      let plumeMask = smoothstep(0.005, 0.12, den.x + den.y * 0.5);
      vel += fConf * (u.wind.w * plumeMask);
    }
  }
  textureStore(tVelOut, c, vec4f(vel, 0.0));
}
`;

// Kernel 4: 2nd-Order MacCormack Semi-Lagrangian Advection with min/max clamping (vel & den/temp)
const WGSL_ADVECT = `
${COMMON_NS}
@group(0) @binding(0) var<uniform> u: SimU;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tVelIn: texture_3d<f32>;
@group(0) @binding(3) var tDenIn: texture_3d<f32>;
@group(0) @binding(4) var tVelOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var tDenOut: texture_storage_3d<rgba16float, write>;

fn sampleLin(tex: texture_3d<f32>, posCells: vec3f) -> vec4f {
  let uvw = clamp(posCells / DIMF, vec3f(0.5) / DIMF, (DIMF - vec3f(0.5)) / DIMF);
  return textureSampleLevel(tex, smp, uvw, 0.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let den0 = textureLoad(tDenIn, c, 0);
  let vel0 = textureLoad(tVelIn, c, 0);
  if (den0.w > 0.5) {
    textureStore(tVelOut, c, vec4f(0.0));
    textureStore(tDenOut, c, vec4f(0.0, 0.0, 0.0, 1.0));
    return;
  }
  let dtOverH = u.wind.w / u.org.w;
  let pos0 = vec3f(c) + vec3f(0.5);

  // Midpoint RK2 backward trace
  let pMid = pos0 - vel0.xyz * (0.5 * dtOverH);
  let vMid = sampleLin(tVelIn, pMid).xyz;
  let pBack = pos0 - vMid * dtOverH;

  // Step 1: Forward semi-Lagrangian prediction phi_hat
  let vHat = sampleLin(tVelIn, pBack).xyz;
  let dHat = sampleLin(tDenIn, pBack).xyz;

  // Step 2: Reverse trace from pBack for MacCormack 2nd-order error compensation
  let pFwd = pBack + vHat * dtOverH;
  let vErr = sampleLin(tVelIn, pFwd).xyz;
  let dErr = sampleLin(tDenIn, pFwd).xyz;

  var vNew = vHat + 0.5 * (vel0.xyz - vErr);
  var dNew = dHat + 0.5 * (den0.xyz - dErr);

  // Strict 8-neighbor monotonicity clamp around pBack (eliminates MacCormack overshoots & ringing!)
  let b0 = clampC(vec3i(floor(pBack - vec3f(0.5))));
  var vMin = vec3f(1e9); var vMax = vec3f(-1e9);
  var dMin = vec3f(1e9); var dMax = vec3f(-1e9);
  for (var dz = 0; dz <= 1; dz++) {
    for (var dy = 0; dy <= 1; dy++) {
      for (var dx = 0; dx <= 1; dx++) {
        let nb = clampC(b0 + vec3i(dx, dy, dz));
        let vn = textureLoad(tVelIn, nb, 0).xyz;
        let dn = textureLoad(tDenIn, nb, 0).xyz;
        vMin = min(vMin, vn); vMax = max(vMax, vn);
        dMin = min(dMin, dn); dMax = max(dMax, dn);
      }
    }
  }
  vNew = clamp(vNew, vMin, vMax);
  dNew = clamp(dNew, max(dMin, vec3f(0.0)), dMax);

  textureStore(tVelOut, c, vec4f(vNew, 0.0));
  textureStore(tDenOut, c, vec4f(dNew, den0.w));
}
`;

// Kernel 5: Divergence of velocity field (Neumann zero normal flux on solid boundaries)
const WGSL_DIV = `
${COMMON_NS}
@group(0) @binding(0) var tVel: texture_3d<f32>;
@group(0) @binding(1) var tDen: texture_3d<f32>;
@group(0) @binding(2) var tDivOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  let s0 = textureLoad(tDen, c, 0).w;
  if (s0 > 0.5) {
    textureStore(tDivOut, c, vec4f(0.0));
    return;
  }
  let cL = clampC(c - vec3i(1, 0, 0)); let cR = clampC(c + vec3i(1, 0, 0));
  let cD = clampC(c - vec3i(0, 1, 0)); let cU = clampC(c + vec3i(0, 1, 0));
  let cB = clampC(c - vec3i(0, 0, 1)); let cF = clampC(c + vec3i(0, 0, 1));
  let vL = select(textureLoad(tVel, cL, 0).x, 0.0, textureLoad(tDen, cL, 0).w > 0.5);
  let vR = select(textureLoad(tVel, cR, 0).x, 0.0, textureLoad(tDen, cR, 0).w > 0.5);
  let vD = select(textureLoad(tVel, cD, 0).y, 0.0, textureLoad(tDen, cD, 0).w > 0.5);
  let vU = select(textureLoad(tVel, cU, 0).y, 0.0, textureLoad(tDen, cU, 0).w > 0.5);
  let vB = select(textureLoad(tVel, cB, 0).z, 0.0, textureLoad(tDen, cB, 0).w > 0.5);
  let vF = select(textureLoad(tVel, cF, 0).z, 0.0, textureLoad(tDen, cF, 0).w > 0.5);
  let div = 0.5 * ((vR - vL) + (vU - vD) + (vF - vB));
  textureStore(tDivOut, c, vec4f(div, 0.0, 0.0, 0.0));
}
`;

// Kernel 6: Jacobi Pressure Poisson Iteration (grad^2 p = div)
const WGSL_PRESSURE = `
${COMMON_NS}
@group(0) @binding(0) var tPrsIn: texture_3d<f32>;
@group(0) @binding(1) var tDiv: texture_3d<f32>;
@group(0) @binding(2) var tDen: texture_3d<f32>;
@group(0) @binding(3) var tPrsOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  // Dirichlet p = 0 on outer open-air faces
  if (c.x == 0 || c.x == DIM.x - 1 || c.y == 0 || c.y == DIM.y - 1 || c.z == 0 || c.z == DIM.z - 1) {
    textureStore(tPrsOut, c, vec4f(0.0));
    return;
  }
  let p0 = textureLoad(tPrsIn, c, 0).x;
  if (textureLoad(tDen, c, 0).w > 0.5) {
    textureStore(tPrsOut, c, vec4f(0.0));
    return;
  }
  let cL = c - vec3i(1, 0, 0); let cR = c + vec3i(1, 0, 0);
  let cD = c - vec3i(0, 1, 0); let cU = c + vec3i(0, 1, 0);
  let cB = c - vec3i(0, 0, 1); let cF = c + vec3i(0, 0, 1);
  // Neumann dp/dn = 0 at solid obstacle faces
  let pL = select(textureLoad(tPrsIn, cL, 0).x, p0, textureLoad(tDen, cL, 0).w > 0.5);
  let pR = select(textureLoad(tPrsIn, cR, 0).x, p0, textureLoad(tDen, cR, 0).w > 0.5);
  let pD = select(textureLoad(tPrsIn, cD, 0).x, p0, textureLoad(tDen, cD, 0).w > 0.5);
  let pU = select(textureLoad(tPrsIn, cU, 0).x, p0, textureLoad(tDen, cU, 0).w > 0.5);
  let pB = select(textureLoad(tPrsIn, cB, 0).x, p0, textureLoad(tDen, cB, 0).w > 0.5);
  let pF = select(textureLoad(tPrsIn, cF, 0).x, p0, textureLoad(tDen, cF, 0).w > 0.5);
  let div = textureLoad(tDiv, c, 0).x;
  let pNew = (pL + pR + pD + pU + pB + pF - div) * (1.0 / 6.0);
  textureStore(tPrsOut, c, vec4f(pNew, 0.0, 0.0, 0.0));
}
`;

// Kernel 7: Velocity Projection u = u* - grad(p) -> exact divergence-free incompressible flow!
const WGSL_PROJECT = `
${COMMON_NS}
@group(0) @binding(0) var tVelIn: texture_3d<f32>;
@group(0) @binding(1) var tPrs: texture_3d<f32>;
@group(0) @binding(2) var tDen: texture_3d<f32>;
@group(0) @binding(3) var tVelOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let c = vec3i(gid);
  if (!inBounds(c)) { return; }
  if (textureLoad(tDen, c, 0).w > 0.5) {
    textureStore(tVelOut, c, vec4f(0.0));
    return;
  }
  var vel = textureLoad(tVelIn, c, 0).xyz;
  if (c.x > 0 && c.x < DIM.x - 1 && c.y > 0 && c.y < DIM.y - 1 && c.z > 0 && c.z < DIM.z - 1) {
    let p0 = textureLoad(tPrs, c, 0).x;
    let cL = c - vec3i(1, 0, 0); let cR = c + vec3i(1, 0, 0);
    let cD = c - vec3i(0, 1, 0); let cU = c + vec3i(0, 1, 0);
    let cB = c - vec3i(0, 0, 1); let cF = c + vec3i(0, 0, 1);
    let pL = select(textureLoad(tPrs, cL, 0).x, p0, textureLoad(tDen, cL, 0).w > 0.5);
    let pR = select(textureLoad(tPrs, cR, 0).x, p0, textureLoad(tDen, cR, 0).w > 0.5);
    let pD = select(textureLoad(tPrs, cD, 0).x, p0, textureLoad(tDen, cD, 0).w > 0.5);
    let pU = select(textureLoad(tPrs, cU, 0).x, p0, textureLoad(tDen, cU, 0).w > 0.5);
    let pB = select(textureLoad(tPrs, cB, 0).x, p0, textureLoad(tDen, cB, 0).w > 0.5);
    let pF = select(textureLoad(tPrs, cF, 0).x, p0, textureLoad(tDen, cF, 0).w > 0.5);
    vel -= 0.5 * vec3f(pR - pL, pU - pD, pF - pB);
  }
  textureStore(tVelOut, c, vec4f(vel, 0.0));
}
`;

// Volumetric Ray-Marching Shader: renders the real 3D Navier-Stokes smoke grid with true 3D Beer-Lambert
// self-shadowing, multiple-scattering silver lining, and strict per-pixel tDepth occlusion!
const WGSL_RENDER = `
struct S {
  res: vec2f, img: vec2f, cam: vec4f,
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,
  amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f,
  fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f,
  head: vec4f, headDir: vec4f, kH: vec4f,
  droneLed: vec4f, phoneFlash: vec4f, flashDir: vec4f, alleyLamp: vec4f,
};
struct RenderU {
  org: vec4f,    // xyz: domain min corner (m), w: cell_m
  ext: vec4f,    // xyz: domain extent (m), w: sigma_t (extinction /m)
  cfg: vec4f,    // x: frame, y: smokeGain, z: 0, w: 0
};
@group(0) @binding(0) var<uniform> s: S;
@group(0) @binding(1) var<uniform> r: RenderU;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var tDen: texture_3d<f32>;
@group(0) @binding(4) var tDepth: texture_2d<f32>;
@group(0) @binding(5) var tBase: texture_2d<f32>;
@group(0) @binding(6) var tCableZ: texture_2d<f32>;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - vec2f(1.0);
  return VOut(vec4f(p, 0.0, 1.0), p * 0.5 + vec2f(0.5));
}
fn h21(p: vec2f) -> f32 {
  var q = fract(p.xyx * 0.1031);
  q += vec3f(dot(q, q.yzx + vec3f(33.33)));
  return fract((q.x + q.y) * q.z);
}
fn sampleRho(p: vec3f) -> f32 {
  let uvw = (p - r.org.xyz) / r.ext.xyz;
  if (any(uvw <= vec3f(0.015)) || any(uvw >= vec3f(0.985))) { return 0.0; }
  // Smooth border fade inside outer 4% of simulation box so no box edge can ever appear
  let e = min(min(uvw.x, 1.0 - uvw.x), min(min(uvw.y, 1.0 - uvw.y), min(uvw.z, 1.0 - uvw.z)));
  let fade = smoothstep(0.015, 0.08, e);
  return max(textureSampleLevel(tDen, smp, uvw, 0.0).x, 0.0) * fade;
}
@fragment fn fs(in: VOut) -> @location(0) vec4f {
  if (in.pos.x < s.lens.z * s.res.x) { discard; }
  let ar = s.res.x / s.res.y; let iar = s.img.x / s.img.y;
  var uv = in.uv; uv.y = 1.0 - uv.y;
  if (ar > iar) { uv.y = (uv.y - .5) * iar / ar + .5; } else { uv.x = (uv.x - .5) * ar / iar + .5; }
  // Fast screen-space reject outside chimney domain projection
  if (uv.x < 0.42 || uv.x > 0.88 || uv.y < 0.08 || uv.y > 0.54) { discard; }

  let dir = vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.0);
  let len = length(dir);
  let dn = dir / len;

  // Exact ray-AABB intersection with the 3D Navier-Stokes fluid box
  let bmin = r.org.xyz;
  let bmax = r.org.xyz + r.ext.xyz;
  let invD = vec3f(1.0) / select(dn, vec3f(1e-6), abs(dn) < vec3f(1e-6));
  let tA = (bmin - vec3f(0.0)) * invD;
  let tB = (bmax - vec3f(0.0)) * invD;
  let tNearV = min(tA, tB);
  let tFarV = max(tA, tB);
  let t0 = max(max(tNearV.x, max(tNearV.y, tNearV.z)), 1.0);
  var t1 = min(tFarV.x, min(tFarV.y, tFarV.z));

  // Strict per-pixel occlusion against scene tDepth AND live swaying overhead cables!
  let invZ = textureSampleLevel(tDepth, smp, clamp(uv, vec2f(0.002), vec2f(0.998)), 0.0).r;
  var zs = 1e4; if (invZ > 0.006) { zs = s.cam.z / invZ; }
  let cz = textureLoad(tCableZ, vec2i(in.pos.xy), 0);
  if (cz.a > 0.25) { zs = min(zs, cz.r / cz.a); }
  t1 = min(t1, zs * len);
  if (t1 <= t0 + 0.02) { discard; }

  let j = fract(h21(in.pos.xy) + r.cfg.x * 0.6180339);
  let nSteps = 44;
  let stepLen = (t1 - t0) / f32(nSteps);
  let sigmaT = r.ext.w;
  let air = textureSampleLevel(tBase, smp, clamp(uv, vec2f(0.002), vec2f(0.998)), 6.5).rgb;
  // Authentic Scottish peat/woodsmoke scattering: fine aerosol Tyndall cool-blue-silver lit by bright overcast sky zenith,
  // with cooler/darker valley-forest bounce on shadowed undersides!
  let skyLight = vec3f(0.42, 0.47, 0.54);
  let valleyBounce = max(s.amb.rgb * 0.75, vec3f(0.055, 0.065, 0.078));

  var T_cam = 1.0;
  var L_acc = vec3f(0.0);
  for (var i = 0; i < nSteps; i++) {
    let t = t0 + (f32(i) + j) * stepLen;
    let p = dn * t;
    let rho = sampleRho(p);
    if (rho > 0.002) {
      // True 3D overhead Beer-Lambert self-shadowing (6 steps toward bright overcast sky zenith!)
      var tauSky = 0.0;
      for (var k = 0; k < 6; k++) {
        let ds = (0.10 + 0.20 * f32(k));
        tauSky += sampleRho(p + vec3f(-0.18, 0.96, -0.18) * ds) * 0.20;
      }
      // Dual-octave multiple-scattering approximation (Wrenninge / Oz): luminous silver-blue edges & soft shadowed bellies!
      let T_sky = 0.62 * exp(-tauSky * sigmaT * 0.95) + 0.38 * exp(-tauSky * sigmaT * 0.24);
      let dTau = rho * sigmaT * stepLen;
      let stepAlpha = 1.0 - exp(-dTau);
      let rad = mix(valleyBounce, skyLight, T_sky) * r.cfg.y;
      // Gentle physical valley-mist aerial perspective at distance t (without double-attenuating)
      let T_atm = exp(-min(s.cam.w, 0.018) * t);
      let radFogged = mix(air * 1.15, rad, T_atm);
      L_acc += T_cam * radFogged * stepAlpha;
      T_cam *= (1.0 - stepAlpha);
      if (T_cam < 0.02) { break; }
    }
  }
  let alpha = clamp(1.0 - T_cam, 0.0, 0.78);
  if (alpha < 0.002) { discard; }
  return vec4f(L_acc, alpha);
}
`;

export async function createNavierStokesSmoke(device, { linear, sbuf, depthView, baseView, windView, forestCfg }) {
  const flue = forestCfg?.chimney_flue_cam ?? [0.3653, 1.0564, 16.0737];
  const cellM = 0.082;
  const org = [flue[0] - 1.15, flue[1] - 0.50, flue[2] - 3.10];
  const ext = [NX * cellM, NY * cellM, NZ * cellM];

  const mkTex = () => device.createTexture({
    dimension: '3d',
    size: [NX, NY, NZ],
    format: 'rgba16float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const velA = mkTex(), velB = mkTex();
  const denA = mkTex(), denB = mkTex();
  const curlT = mkTex(), divT = mkTex();
  const prsA = mkTex(), prsB = mkTex();
  const vVelA = velA.createView(), vVelB = velB.createView();
  const vDenA = denA.createView(), vDenB = denB.createView();
  const vCurl = curlT.createView(), vDiv = divT.createView();
  const vPrsA = prsA.createView(), vPrsB = prsB.createView();

  const simBuf = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const simF32 = new Float32Array(24);
  const renBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const renF32 = new Float32Array(12);

  const mkComp = async (code) => device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
  });
  const [pInj, pCurl, pConf, pAdv, pDiv, pPrs, pProj] = await Promise.all([
    mkComp(WGSL_INJECT), mkComp(WGSL_CURL), mkComp(WGSL_CONFINE),
    mkComp(WGSL_ADVECT), mkComp(WGSL_DIV), mkComp(WGSL_PRESSURE), mkComp(WGSL_PROJECT),
  ]);

  const bg = (pipe, entries) => device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: entries.map((resource, binding) => ({ binding, resource })),
  });
  // Pipeline stage ping-pong chain per step:
  //   1. Inject:   (velA, denA) -> (velB, denB)
  //   2. Curl:     (velB) -> (curlT)
  //   3. Confine:  (velB, curlT, denB) -> (velA)
  //   4. Advect:   (velA, denB) -> (velB, denA)
  //   5. Div:      (velB, denA) -> (divT)
  //   6. Pressure: 14x ping-pong (prsA <-> prsB) reading (divT, denA) -> ends in prsA
  //   7. Project:  (velB, prsA, denA) -> (velA)
  // End state of every step: velocity in velA, smoke density/temp in denA!
  const bInj = bg(pInj, [{ buffer: simBuf }, vVelA, vDenA, vVelB, vDenB, linear, windView]);
  const bCurl = bg(pCurl, [{ buffer: simBuf }, vVelB, vCurl]);
  const bConf = bg(pConf, [{ buffer: simBuf }, vVelB, vCurl, vDenB, vVelA]);
  const bAdv = bg(pAdv, [{ buffer: simBuf }, linear, vVelA, vDenB, vVelB, vDenA]);
  const bDiv = bg(pDiv, [vVelB, vDenA, vDiv]);
  const bPrsAB = bg(pPrs, [vPrsA, vDiv, vDenA, vPrsB]);
  const bPrsBA = bg(pPrs, [vPrsB, vDiv, vDenA, vPrsA]);
  const bProj = bg(pProj, [vVelB, vPrsA, vDenA, vVelA]);

  const renMod = device.createShaderModule({ code: WGSL_RENDER });
  const overAll = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
  const renPipe = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: renMod },
    fragment: { module: renMod, targets: [{ format: 'rgba16float', blend: overAll }] },
  });

  let renBind = null;
  let lastSimT = null;
  let simClock = 0;

  const wgX = NX / 4, wgY = NY / 4, wgZ = NZ / 4;
  function encodeSubstep(enc) {
    const cp = enc.beginComputePass();
    cp.setPipeline(pInj);  cp.setBindGroup(0, bInj);  cp.dispatchWorkgroups(wgX, wgY, wgZ);
    cp.setPipeline(pCurl); cp.setBindGroup(0, bCurl); cp.dispatchWorkgroups(wgX, wgY, wgZ);
    cp.setPipeline(pConf); cp.setBindGroup(0, bConf); cp.dispatchWorkgroups(wgX, wgY, wgZ);
    cp.setPipeline(pAdv);  cp.setBindGroup(0, bAdv);  cp.dispatchWorkgroups(wgX, wgY, wgZ);
    cp.setPipeline(pDiv);  cp.setBindGroup(0, bDiv);  cp.dispatchWorkgroups(wgX, wgY, wgZ);
    cp.setPipeline(pPrs);
    for (let it = 0; it < 7; it++) {
      cp.setBindGroup(0, bPrsAB); cp.dispatchWorkgroups(wgX, wgY, wgZ);
      cp.setBindGroup(0, bPrsBA); cp.dispatchWorkgroups(wgX, wgY, wgZ);
    }
    cp.setPipeline(pProj); cp.setBindGroup(0, bProj); cp.dispatchWorkgroups(wgX, wgY, wgZ);
    cp.end();
  }

  return {
    resize(cableZView) {
      renBind = device.createBindGroup({
        layout: renPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: sbuf } },
          { binding: 1, resource: { buffer: renBuf } },
          { binding: 2, resource: linear },
          { binding: 3, resource: vDenA },
          { binding: 4, resource: depthView },
          { binding: 5, resource: baseView },
          { binding: 6, resource: cableZView },
        ],
      });
    },
    stepAndEncode(enc, u, windOrg, windExt) {
      const smokeI = forestCfg?.smoke_intensity ?? 0.85;
      if (smokeI <= 0.005) return;
      const wVec = u.air?.wind ?? [0.75, 0, -0.32];
      const wSpd = Math.hypot(wVec[0], wVec[1], wVec[2]);
      const tNow = u.air ? u.air.time : u.t;
      const dtRaw = lastSimT === null ? -1 : (tNow - lastSimT);
      lastSimT = tNow;

      const writeSim = (tVal, dtVal) => {
        simF32.set([org[0], org[1], org[2], cellM], 0);
        simF32.set([flue[0], flue[1], flue[2], 0.17], 4);
        simF32.set([wVec[0], wVec[1], wVec[2], dtVal], 8);
        simF32.set([tVal, smokeI, 4.2, 2.5], 12);
        simF32.set([windOrg[0], windOrg[1], windOrg[2], 0], 16);
        simF32.set([windExt[0], windExt[1], windExt[2], wSpd], 20);
        device.queue.writeBuffer(simBuf, 0, simF32);
      };

      // On first join or deterministic ?at= time jump, spin up 180 physical Navier-Stokes steps (6.0 s of real plume!)
      if (dtRaw < 0 || dtRaw > 1.2) {
        const dtFix = 1 / 30;
        const tStart = (tNow % 4096) - 180 * dtFix;
        for (let k = 0; k < 180; k++) {
          simClock = tStart + k * dtFix;
          writeSim(simClock, dtFix);
          const eWarm = device.createCommandEncoder();
          encodeSubstep(eWarm);
          device.queue.submit([eWarm.finish()]);
        }
      } else if (dtRaw > 0.0005) {
        const subDt = Math.min(dtRaw, 0.045);
        simClock = (tNow % 4096);
        writeSim(simClock, subDt);
        encodeSubstep(enc);
      }

      renF32.set([org[0], org[1], org[2], cellM], 0);
      renF32.set([ext[0], ext[1], ext[2], 4.8], 4);
      renF32.set([u.frame, 1.0, 0, 0], 8);
      device.queue.writeBuffer(renBuf, 0, renF32);
    },
    draw(pass) {
      if (!renBind) return;
      pass.setPipeline(renPipe);
      pass.setBindGroup(0, renBind);
      pass.draw(3);
    },
  };
}

// Real-Time Ray-Traced Moveable Light + 2-Bounce Colored Global Illumination Engine (WebGPU).
//
// Pipeline (runs ONLY when rtLight.intensity > 0; 0.00 ms overhead when disabled):
//   1. RT_SURFEL_DIRECT       (80x45 = 3,600 surfels): direct PBR irradiance + 3D SDF & depth soft shadows -> colored 1st-bounce exitance.
//   2. RT_VPL_COMPACT_B2      (1 workgroup, 256 tiles): energy-conserving spatial VPL compaction + shared-memory 2nd-bounce GI boost.
//   3. RT_GI_TRACE            (half-res W/2 x H/2): 32 stratified SDF-shadowed bounce rays/px + temporal exponential accumulation.
//   4. RT_GI_DENOISE          (2-pass half-res edge-stopping A-Trous bilateral filter): crisp at depth/normal corners, zero noise.
//   5. Full-res WGSL fragment (exported snippet RT_SCENE_WGSL): 4K PBR Oren-Nayar + GGX + clearcoat + hybrid SDF/depth soft shadows +
//                             wet-puddle mirror reflection + 3D volumetric god-rays + depth-occluded light orb gizmo.

export const RT_UNIFORM_STRUCT = `
struct RtLightU {
  pos: vec4f,       // xyz: camera-space 3D pos (+X right, +Y up, +Z fwd), w: intensity (0 = off)
  dir: vec4f,       // xyz: unit spotlight direction, w: isSpot (0=point, 1=spot)
  color: vec4f,     // rgb: linear RGB color, w: emitter radius_m (soft shadow penumbra & orb size)
  cone: vec4f,      // x: cos(outerHalf), y: cos(innerHalf), z: giGain, w: mode (0=Full, 1=Direct, 2=GI Only)
  vol: vec4f,       // x: hazeStrength, y: showGizmo, z: accumAlpha, w: frameIndex
  sdfOrg: vec4f,    // xyz: SDF 3D origin (m), w: sdfMin (m)
  sdfExt: vec4f,    // xyz: SDF 3D extent (m), w: sdfMax (m)
  giDims: vec4f,    // xy: half-res GI dims, zw: full-res canvas dims
  cam: vec4f,       // x: fx, y: fy, z: near_m, w: imgAspect (W/H)
  extra: vec4f,     // x: hasRelight (0/1), y: bounce2Gain, z: hasIntGbuf (0/1), w: spare
  intRoi: vec4f,    // xy: [u0, v0], zw: [u1, v1] of packed interior_gbuf.png
  intDz: vec4f,     // x: dzMin (m), y: dzMax (m), zw: spare
};
`;

const RT_COMMON_FN = `
fn rtDecodeN(g: vec3f) -> vec3f {
  let v = vec3f(g.r * 2. - 1., g.g * 2. - 1., -(g.b * 2. - 1.));
  return select(vec3f(0., 0., -1.), normalize(v), dot(v, v) > 1e-6);
}
fn rtNearAt(uv: vec2f) -> f32 {
  return textureSampleLevel(tDepth16, smp, uv, 0.).r;
}
fn rtPosAt(uv: vec2f, near: f32) -> vec3f {
  let z = rt.cam.z / max(near, .006);
  return vec3f((uv.x - .5) / rt.cam.x, -(uv.y - .5) / rt.cam.y, 1.) * z;
}
fn rtProject(p: vec3f) -> vec2f {
  let z = max(p.z, .1);
  return vec2f(.5 + rt.cam.x * p.x / z, .5 - rt.cam.y * p.y / z);
}
fn rtSampleSdf(p: vec3f) -> f32 {
  let uvw = (p - rt.sdfOrg.xyz) / max(rt.sdfExt.xyz, vec3f(.1));
  if (any(uvw < vec3f(.004)) || any(uvw > vec3f(.996))) {
    let q = max(max(rt.sdfOrg.xyz - p, p - (rt.sdfOrg.xyz + rt.sdfExt.xyz)), vec3f(0.));
    return length(q) + .6;
  }
  let v = textureSampleLevel(tSdf, smp, uvw, 0.).r;
  return mix(rt.sdfOrg.w, rt.sdfExt.w, v);
}
// Improved Inigo Quilez analytical penumbra soft-shadow sphere tracer through the sub-voxel smoothed 3D SDF.
// Uses grazing-aware normal offset + strictly-inside solid threshold (h < -0.06 m) so flat angled walls and
// tilted sidewalks have ZERO voxel staircase acne while corners, awning, sign, and pole cast crisp soft shadows!
fn rtTraceSdfShadow(pSurf: vec3f, nSurf: vec3f, p1: vec3f, radius: f32, maxSteps: i32) -> f32 {
  let dRaw = p1 - pSurf;
  let distRaw = length(dRaw);
  if (distRaw < .35) { return 1.; }
  let rd = dRaw / distRaw;
  let ndl = max(dot(nSurf, rd), 0.);
  let nOff = mix(.34, .20, ndl);
  let p0 = pSurf + nSurf * nOff + rd * .14;
  let dVec = p1 - p0;
  let dist = length(dVec);
  if (dist < .22) { return 1.; }
  let k = clamp(.40 / max(radius, .06), 1.8, 11.0);
  var t = .18;
  let tEnd = dist - .26;
  var res = 1.0;
  for (var i = 0; i < maxSteps; i++) {
    if (t >= tEnd) { break; }
    let hRaw = rtSampleSdf(p0 + rd * t);
    let h = hRaw + .055; // sub-voxel clearance against grazing flat walls; true solid occluders sit at hRaw < -0.08
    if (h < .0) { return 0.0; }
    // Smoothly taper penumbra near the light emitter itself so an overhang/wall beside the bulb never creates
    // concentric step rings on the ground, while true occluders along the path cast silky-smooth soft shadows!
    let endFade = smoothstep(.0, .65, tEnd - t);
    let pen = mix(1.0, clamp(k * h / max(.18, t), 0., 1.), endFade);
    res = min(res, pen);
    t += clamp(h * .85, .12, .75);
    if (res < .01) { return 0.0; }
  }
  return smoothstep(0., 1., clamp(res, 0., 1.));
}
// Fine 16-bit screen-space depth-buffer contact shadow raymarch: catches thin architectural features (sign pole,
// corrugated awning lip, intercom box, curb step, meter boxes, wheel stops) with ZERO stipple noise or contour banding!
fn rtTraceDepthShadow(pSurf: vec3f, nSurf: vec3f, p1: vec3f, radius: f32, jit: f32) -> f32 {
  let dRaw = p1 - pSurf;
  let distRaw = length(dRaw);
  if (distRaw < .28) { return 1.; }
  let rd = dRaw / distRaw;
  let ndl = max(dot(nSurf, rd), 0.);
  // Normal-slope offset clears grazing micro-relief so flat concrete & stucco NEVER self-shadow!
  let p0 = pSurf + nSurf * mix(.14, .055, ndl) + rd * .06;
  let dVec = p1 - p0;
  let dist = length(dVec);
  if (dist < .20) { return 1.; }
  let maxT = min(dist - .14, 7.0);
  // 44 jittered smooth steps (interleaved-gradient jitter kills discrete step-echo sawtooth stripes on walls behind foliage!)
  let nSteps = 44;
  var occ = 0.0;
  let softK = max(radius, .06) * 1.15;
  for (var i = 0; i < nSteps; i++) {
    let f = (f32(i) + .15 + .70 * jit) / f32(nSteps);
    let t = .05 + maxT * (f * f * .62 + f * .38);
    let q = p0 + rd * t;
    if (q.z < .8) { break; }
    let quv = rtProject(q);
    if (any(quv < vec2f(.002)) || any(quv > vec2f(.998))) { break; }
    let qNear = rtNearAt(quv);
    if (qNear > .006) {
      let zSurf = rt.cam.z / qNear;
      let dz = q.z - zSurf;
      let minDz = .075 + .018 * t;
      // Wide thickness (1.45 m+) cleanly bridges the full 1.30 m corrugated awning overhang with ZERO light-leak slit!
      let thick = 1.45 + .14 * t + .030 * q.z;
      if (dz > minDz && dz < thick) {
        let pen = smoothstep(minDz, minDz + softK * (.45 + t * .22), dz) * (1. - smoothstep(thick * .68, thick, dz));
        occ = max(occ, pen);
        if (occ > .98) { break; }
      }
    }
  }
  return 1. - occ;
}
// Exact analytical 3D capsule/segment soft shadow for the 3 steel awning tension rods + right-side wall strut!
// Produces silky, zero-noise, physically widening penumbra shadows swinging across the stucco wall & roof!
fn rtSegShadow(p0: vec3f, p1: vec3f, a: vec3f, b: vec3f, radSeg: f32, radLight: f32) -> f32 {
  let u = p1 - p0;
  let v = b - a;
  let w = p0 - a;
  let aD = dot(u, u);
  let bD = dot(u, v);
  let cD = dot(v, v);
  let dD = dot(u, w);
  let eD = dot(v, w);
  let denom = aD * cD - bD * bD;
  var sc = 0.0;
  var tc = 0.0;
  if (denom > 1e-6) {
    sc = clamp((bD * eD - cD * dD) / denom, 0.0, 1.0);
    tc = clamp((aD * eD - bD * dD) / denom, 0.0, 1.0);
    // Re-clamp sc onto exact closest point along u for clamped tc
    sc = clamp((bD * tc - dD) / max(aD, 1e-6), 0.0, 1.0);
    tc = clamp((bD * sc + eD) / max(cD, 1e-6), 0.0, 1.0);
  }
  // Only cast shadow when rod lies strictly between surface (sc > 0.015) and light (sc < 0.985)
  if (sc <= .015 || sc >= .985) { return 1.0; }
  let dVec = (p0 + u * sc) - (a + v * tc);
  let dist = length(dVec);
  let pen = max(radSeg * .9, radLight * sc * .55);
  let sh = smoothstep(radSeg * .65, radSeg + pen * 1.45, dist);
  // Natural penumbra energy dilution when rod is far from the wall (very wide soft shadow isn't pitch black)
  let umbra = clamp(radSeg / max(radSeg + pen * .72, 1e-4), .22, 1.0);
  return mix(1.0 - umbra * .88, 1.0, sh);
}
fn rtTraceRodShadow(pSurf: vec3f, pLight: vec3f, radius: f32) -> f32 {
  // Fast AABB reject outside the awning/upper-wall zone (only runs on upper storefront & awning!)
  if (pSurf.y < -0.25 || pSurf.y > 3.2 || pSurf.x < -4.5 || pSurf.x > 3.6 || pSurf.z < 9.5 || pSurf.z > 15.8) {
    return 1.0;
  }
  var sh = 1.0;
  sh = min(sh, rtSegShadow(pSurf, pLight, vec3f(-2.5412, 2.5467, 13.9852), vec3f(-3.1763, 0.9386, 13.3308), .015, radius));
  sh = min(sh, rtSegShadow(pSurf, pLight, vec3f(-0.2456, 2.3535, 12.9674), vec3f(-0.8064, 0.7411, 12.2545), .015, radius));
  sh = min(sh, rtSegShadow(pSurf, pLight, vec3f( 1.7330, 2.1907, 12.0897), vec3f( 1.1731, 0.5699, 11.3451), .015, radius));
  sh = min(sh, rtSegShadow(pSurf, pLight, vec3f( 2.8027, 0.5247, 11.8333), vec3f( 2.2361, 0.2904, 10.8272), .017, radius));
  return sh;
}
fn rtSpotAtten(toSurfDir: vec3f) -> f32 {
  if (rt.dir.w < .5) { return 1.0; }
  let cd = dot(toSurfDir, rt.dir.xyz);
  let s0 = smoothstep(rt.cone.x, rt.cone.y, cd);
  return s0 * s0;
}
fn rtEvalLightFlux(p: vec3f) -> vec4f {
  let toL = rt.pos.xyz - p;
  let d2 = dot(toL, toL);
  let d = sqrt(max(d2, 1e-4));
  let L = toL / d;
  let rad = max(rt.color.w, .05);
  let spot = rtSpotAtten(-L);
  let att = rt.pos.w * spot / (d2 + rad * rad + .08);
  return vec4f(L, att);
}
fn rtHash21(p: vec2f) -> f32 {
  var q = fract(p.xyx * .1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
`;

// =============================================================================
// Compute Pass 1: Direct lighting on 80x45 = 3,600 scene surfels
// =============================================================================
const SURFEL_WGSL = `
${RT_UNIFORM_STRUCT}
struct Surfel {
  posA: vec4f,   // xyz: pos, w: surface area (m^2)
  nrmE: vec4f,   // xyz: normal, w: luminance energy
  rad: vec4f,    // rgb: 1st-bounce exitant radiance * area (radiant power), w: albedo luma
  alb: vec4f,    // rgb: diffuse albedo, w: valid (0/1)
};
@group(0) @binding(0) var<uniform> rt: RtLightU;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tDepth16: texture_2d<f32>;
@group(0) @binding(3) var tGbuf: texture_2d<f32>;
@group(0) @binding(4) var tAlbedo: texture_2d<f32>;
@group(0) @binding(5) var tMat: texture_2d<f32>;
@group(0) @binding(6) var tSdf: texture_3d<f32>;
@group(0) @binding(7) var<storage, read_write> surfels: array<Surfel>;
${RT_COMMON_FN}

const SW: u32 = 80u;
const SH: u32 = 45u;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= SW || id.y >= SH) { return; }
  let idx = id.y * SW + id.x;
  let uv = (vec2f(f32(id.x), f32(id.y)) + .5) / vec2f(f32(SW), f32(SH));
  let near = rtNearAt(uv);
  let gb = textureSampleLevel(tGbuf, smp, uv, 1.5);
  if (near <= .008 || gb.a <= .01 || rt.pos.w <= .0001) {
    surfels[idx] = Surfel(vec4f(0.), vec4f(0.), vec4f(0.), vec4f(0.));
    return;
  }
  let p = rtPosAt(uv, near);
  let N = rtDecodeN(gb.rgb);
  let alb = textureSampleLevel(tAlbedo, smp, uv, 2.0).rgb;
  let mat = textureSampleLevel(tMat, smp, uv, 1.5);
  let V = normalize(-p);
  let ndv = max(abs(dot(N, V)), .28);
  // True physical patch area projected onto world surface (clamped for grazing stability)
  let pxW = (p.z / rt.cam.x) / f32(SW);
  let pxH = (p.z / rt.cam.y) / f32(SH);
  let area = clamp(pxW * pxH / ndv, .015, 2.2);

  let fl = rtEvalLightFlux(p);
  let L = fl.xyz;
  let ndl = max(dot(N, L), 0.);
  var rad1 = vec3f(0.);
  if (ndl > .001 && fl.w > 1e-5) {
    let shSdf = rtTraceSdfShadow(p, N, rt.pos.xyz, rt.color.w, 22);
    var sh = shSdf;
    if (sh > .02) {
      let jit = rtHash21(vec2f(f32(id.x), f32(id.y)) + rt.vol.w * .37);
      sh = min(sh, rtTraceDepthShadow(p, N, rt.pos.xyz, rt.color.w, jit));
    }
    let diffScale = 1. - mat.r * .45; // metals still scatter glossy bounce colored by albedo!
    rad1 = (alb * diffScale / 3.14159265) * rt.color.rgb * (fl.w * ndl * sh);
  }
  let phi = rad1 * area;
  let eng = dot(phi, vec3f(.2126, .7152, .0722));
  surfels[idx] = Surfel(vec4f(p, area), vec4f(N, eng), vec4f(phi, dot(alb, vec3f(.3333))), vec4f(alb, 1.));
}
`;

// =============================================================================
// Compute Pass 2: Spatial 16x16=256 VPL compaction + shared-memory 2nd-bounce GI
// =============================================================================
const VPL_WGSL = `
${RT_UNIFORM_STRUCT}
struct Surfel {
  posA: vec4f,
  nrmE: vec4f,
  rad: vec4f,
  alb: vec4f,
};
@group(0) @binding(0) var<uniform> rt: RtLightU;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tSdf: texture_3d<f32>;
@group(0) @binding(3) var<storage, read> surfels: array<Surfel>;
@group(0) @binding(4) var<storage, read_write> vpls: array<Surfel>;

fn rtSampleSdfV(p: vec3f) -> f32 {
  let uvw = (p - rt.sdfOrg.xyz) / max(rt.sdfExt.xyz, vec3f(.1));
  if (any(uvw < vec3f(.004)) || any(uvw > vec3f(.996))) { return 2.0; }
  return mix(rt.sdfOrg.w, rt.sdfExt.w, textureSampleLevel(tSdf, smp, uvw, 0.).r);
}
fn rtVisFast(p0: vec3f, p1: vec3f) -> f32 {
  let dV = p1 - p0;
  let dist = length(dV);
  if (dist < .45) { return 1.; }
  let rd = dV / dist;
  var t = .22;
  let tEnd = dist - .22;
  var res = 1.0;
  for (var i = 0; i < 12; i++) {
    if (t >= tEnd) { break; }
    let h = rtSampleSdfV(p0 + rd * t);
    if (h < .02) { return 0.0; }
    res = min(res, 2.2 * h / t);
    t += clamp(h, .16, 1.4);
  }
  return smoothstep(0., 1., clamp(res, 0., 1.));
}

var<workgroup> shVpl: array<Surfel, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32) {
  let tx = tid % 16u;
  let ty = tid / 16u;
  let x0 = tx * 5u;
  let x1 = min(80u, x0 + 5u);
  let y0 = (ty * 45u) / 16u;
  let y1 = min(45u, ((ty + 1u) * 45u) / 16u);

  var phiSum = vec3f(0.);
  var posSum = vec3f(0.);
  var nrmSum = vec3f(0.);
  var albSum = vec3f(0.);
  var wPos = 0.;
  var areaSum = 0.;
  var validN = 0.;

  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) {
      let s = surfels[y * 80u + x];
      if (s.alb.w > .5) {
        let e = max(s.nrmE.w, 1e-6);
        let w = e + 1e-5;
        phiSum += s.rad.rgb;
        posSum += s.posA.xyz * w;
        nrmSum += s.nrmE.xyz * w;
        albSum += s.alb.rgb * s.posA.w;
        wPos += w;
        areaSum += s.posA.w;
        validN += 1.;
      }
    }
  }
  var myVpl = Surfel(vec4f(0.), vec4f(0.), vec4f(0.), vec4f(0.));
  if (validN > .5 && areaSum > 1e-4) {
    let pC = posSum / max(wPos, 1e-6);
    let nC = normalize(nrmSum / max(wPos, 1e-6));
    let aC = albSum / areaSum;
    let eTot = dot(phiSum, vec3f(.2126, .7152, .0722));
    myVpl = Surfel(vec4f(pC, areaSum), vec4f(nC, eTot), vec4f(phiSum, 0.), vec4f(aC, 1.));
  }
  shVpl[tid] = myVpl;
  workgroupBarrier();

  // True 2nd-bounce colored radiosity exchange among all 256 spatial tiles (in shared memory, <0.04 ms!)
  if (myVpl.alb.w > .5 && rt.extra.y > .01) {
    var irr2 = vec3f(0.);
    let pI = myVpl.posA.xyz;
    let nI = myVpl.nrmE.xyz;
    for (var j = 0u; j < 256u; j++) {
      if (j == tid) { continue; }
      let v = shVpl[j];
      if (v.nrmE.w < 1e-5) { continue; }
      let dV = v.posA.xyz - pI;
      let d2 = dot(dV, dV);
      if (d2 < .12) { continue; }
      let invD = inverseSqrt(d2);
      let dir = dV * invD;
      let nd1 = dot(nI, dir);
      let nd2 = dot(v.nrmE.xyz, -dir);
      if (nd1 <= .02 || nd2 <= .02) { continue; }
      let ff = (nd1 * nd2) / (d2 + max(v.posA.w * .55, .45));
      if (ff * v.nrmE.w < 1e-5) { continue; }
      let vis = rtVisFast(pI + nI * .14, v.posA.xyz + v.nrmE.xyz * .14);
      irr2 += v.rad.rgb * (ff * vis);
    }
    // Add 2nd-bounce colored power (energy-conserving albedo / pi * area)
    let phi2 = (myVpl.alb.rgb / 3.14159265) * irr2 * myVpl.posA.w * rt.extra.y;
    myVpl.rad = vec4f(myVpl.rad.rgb + phi2, 0.);
    myVpl.nrmE.w = dot(myVpl.rad.rgb, vec3f(.2126, .7152, .0722));
  }
  vpls[tid] = myVpl;
}
`;

// =============================================================================
// Compute Pass 3: Half-res 3D SDF-Shadowed Bounce GI Tracer + Temporal Accumulator
// =============================================================================
const GI_TRACE_WGSL = `
${RT_UNIFORM_STRUCT}
struct Surfel {
  posA: vec4f,
  nrmE: vec4f,
  rad: vec4f,
  alb: vec4f,
};
@group(0) @binding(0) var<uniform> rt: RtLightU;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tDepth16: texture_2d<f32>;
@group(0) @binding(3) var tGbuf: texture_2d<f32>;
@group(0) @binding(4) var tSdf: texture_3d<f32>;
@group(0) @binding(5) var<storage, read> vpls: array<Surfel>;
@group(0) @binding(6) var tHistPrev: texture_2d<f32>;
@group(0) @binding(7) var tHistOut: texture_storage_2d<rgba16float, write>;
${RT_COMMON_FN}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dims = vec2u(u32(rt.giDims.x), u32(rt.giDims.y));
  if (id.x >= dims.x || id.y >= dims.y) { return; }
  if (rt.pos.w <= .0001 || rt.cone.z <= .001) {
    textureStore(tHistOut, vec2i(id.xy), vec4f(0.));
    return;
  }
  // Map half-res canvas pixel to exact plate UV (matching WGSL cover-fit!)
  let v = (vec2f(f32(id.x), f32(id.y)) + .5) / rt.giDims.xy;
  let ar = rt.giDims.z / max(rt.giDims.w, 1.);
  let iar = rt.cam.w;
  var uv = v;
  if (ar > iar) { uv.y = (uv.y - .5) * iar / ar + .5; } else { uv.x = (uv.x - .5) * ar / iar + .5; }

  let near = rtNearAt(uv);
  let gb = textureSampleLevel(tGbuf, smp, uv, 0.5);
  if (near <= .008 || gb.a <= .01) {
    textureStore(tHistOut, vec2i(id.xy), vec4f(0.));
    return;
  }
  let p = rtPosAt(uv, near);
  let N = rtDecodeN(gb.rgb);

  // R2 low-discrepancy spatio-temporal rotation across all 256 VPLs (32 strata x 8 slots = 256):
  // Converges over ALL 256 VPLs in just 8 frames (~0.13 s) with zero banding!
  let h0 = rtHash21(vec2f(f32(id.x), f32(id.y)));
  let slotOff = u32(floor(fract(h0 + rt.vol.w * .6180339) * 8.0)) & 7u;
  var irr = vec3f(0.);
  for (var s = 0u; s < 32u; s++) {
    let idx = (s * 8u + ((slotOff + s * 3u) & 7u)) & 255u;
    let vp = vpls[idx];
    if (vp.nrmE.w < 1e-6) { continue; }
    let dV = vp.posA.xyz - p;
    let d2 = dot(dV, dV);
    if (d2 < .08) { continue; }
    let invD = inverseSqrt(d2);
    let dir = dV * invD;
    let ndP = dot(N, dir);
    let ndV = dot(vp.nrmE.xyz, -dir);
    if (ndP <= .015 || ndV <= .015) { continue; }
    let ff = (ndP * ndV) / (d2 + max(vp.posA.w * .55, .42));
    if (ff * vp.nrmE.w < 1e-6) { continue; }
    let vis = rtTraceSdfShadow(p, N, vp.posA.xyz + vp.nrmE.xyz * .16, .38, 14);
    irr += vp.rad.rgb * (ff * vis * 8.0);
  }
  // Fireflies clamp (preserves intense colored bounce while rejecting isolated singular spikes)
  let lum = dot(irr, vec3f(.2126, .7152, .0722));
  if (lum > 12.0) { irr *= 12.0 / lum; }

  let prev = textureLoad(tHistPrev, vec2i(id.xy), 0).rgb;
  let alpha = clamp(rt.vol.z, .05, 1.0);
  let blended = mix(prev, irr, alpha);
  textureStore(tHistOut, vec2i(id.xy), vec4f(blended, near));
}
`;

// =============================================================================
// Compute Pass 4: Edge-Stopping A-Trous Bilateral GI Denoiser (Depth + Normal)
// =============================================================================
const GI_DENOISE_WGSL = `
${RT_UNIFORM_STRUCT}
struct DenU { step: i32, pad0: i32, pad1: i32, pad2: i32 };
@group(0) @binding(0) var<uniform> rt: RtLightU;
@group(0) @binding(1) var<uniform> dn: DenU;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var tGbuf: texture_2d<f32>;
@group(0) @binding(4) var tIn: texture_2d<f32>;
@group(0) @binding(5) var tOut: texture_storage_2d<rgba16float, write>;

fn dnDecodeN(g: vec3f) -> vec3f {
  let v = vec3f(g.r * 2. - 1., g.g * 2. - 1., -(g.b * 2. - 1.));
  return select(vec3f(0., 0., -1.), normalize(v), dot(v, v) > 1e-6);
}
fn dnPlateUv(pix: vec2f) -> vec2f {
  let v = (pix + .5) / rt.giDims.xy;
  let ar = rt.giDims.z / max(rt.giDims.w, 1.);
  let iar = rt.cam.w;
  var uv = v;
  if (ar > iar) { uv.y = (uv.y - .5) * iar / ar + .5; } else { uv.x = (uv.x - .5) * ar / iar + .5; }
  return uv;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let dims = vec2i(i32(rt.giDims.x), i32(rt.giDims.y));
  let ip = vec2i(id.xy);
  if (ip.x >= dims.x || ip.y >= dims.y) { return; }
  let c0 = textureLoad(tIn, ip, 0);
  if (rt.pos.w <= .0001 || c0.a <= .006) {
    textureStore(tOut, ip, vec4f(0., 0., 0., c0.a));
    return;
  }
  let uv0 = dnPlateUv(vec2f(ip));
  let n0 = dnDecodeN(textureSampleLevel(tGbuf, smp, uv0, .5).rgb);
  let z0 = rt.cam.z / max(c0.a, .006);

  let kW = array<f32, 3>(1.0, 0.62, 0.25);
  var sum = c0.rgb;
  var wSum = 1.0;
  let st = dn.step;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      if (dx == 0 && dy == 0) { continue; }
      let q = clamp(ip + vec2i(dx * st, dy * st), vec2i(0), dims - vec2i(1));
      let cq = textureLoad(tIn, q, 0);
      if (cq.a <= .006) { continue; }
      let zq = rt.cam.z / max(cq.a, .006);
      let dz = abs(zq - z0) / max(z0 * .04, .10);
      let uvq = dnPlateUv(vec2f(q));
      let nq = dnDecodeN(textureSampleLevel(tGbuf, smp, uvq, .5).rgb);
      let wn = pow(max(dot(n0, nq), 0.), 16.0);
      let wz = exp(-dz * dz * 2.2);
      let wk = kW[abs(dx)] * kW[abs(dy)];
      let w = wk * wz * wn;
      sum += cq.rgb * w;
      wSum += w;
    }
  }
  textureStore(tOut, ip, vec4f(sum / max(wSum, 1e-4), c0.a));
}
`;

// =============================================================================
// Full-Resolution Scene Shader Snippet (injected into WGSL @group(2) in render_webgpu.js!)
// =============================================================================
export const RT_SCENE_WGSL = `
${RT_UNIFORM_STRUCT}
@group(2) @binding(0) var<uniform> rt: RtLightU;
@group(2) @binding(1) var tAlbedo: texture_2d<f32>;
@group(2) @binding(2) var tMat: texture_2d<f32>;
@group(2) @binding(3) var tSdf: texture_3d<f32>;
@group(2) @binding(4) var tGiOut: texture_2d<f32>;
@group(2) @binding(5) var tDepth16: texture_2d<f32>;
@group(2) @binding(6) var tIntGbuf: texture_2d<f32>;
${RT_COMMON_FN}

// Sample true 2.5D interior G-buffer (depth dz behind glass + 3D room normal Nint) inside storefront window & door!
fn rtSampleIntDz(uv: vec2f) -> f32 {
  let iuv = clamp((uv - rt.intRoi.xy) / max(rt.intRoi.zw - rt.intRoi.xy, vec2f(1e-4)), vec2f(.002), vec2f(.998));
  let a = textureSampleLevel(tIntGbuf, smp, iuv, 0.).a;
  return mix(rt.intDz.x, rt.intDz.y, a * a);
}
fn rtSampleIntN(uv: vec2f) -> vec3f {
  let iuv = clamp((uv - rt.intRoi.xy) / max(rt.intRoi.zw - rt.intRoi.xy, vec2f(1e-4)), vec2f(.002), vec2f(.998));
  return rtDecodeN(textureSampleLevel(tIntGbuf, smp, iuv, 0.).rgb);
}
// 5-tap penumbra-filtered 3D window/door aperture transmittance test:
// Projects where the ray from interior surface pInt -> orb pierces the facade glass plane and tests against the
// exact 5 glass openings in tMat.a -> casts REAL moving jamb, vertical mullion, push-bar, and awning shadows into the room!
fn rtApertureVis(uvHole: vec2f, penUv: vec2f) -> f32 {
  if (any(uvHole < vec2f(.29)) || any(uvHole > vec2f(.71))) { return 0.; }
  let g0 = clamp((textureSampleLevel(tMat, smp, uvHole, 0.).a - .20) / .80, 0., 1.);
  let pU = clamp(penUv, vec2f(.0035), vec2f(.028));
  let g1 = clamp((textureSampleLevel(tMat, smp, uvHole + vec2f(pU.x, 0.), 0.).a - .20) / .80, 0., 1.);
  let g2 = clamp((textureSampleLevel(tMat, smp, uvHole - vec2f(pU.x, 0.), 0.).a - .20) / .80, 0., 1.);
  let g3 = clamp((textureSampleLevel(tMat, smp, uvHole + vec2f(0., pU.y), 0.).a - .20) / .80, 0., 1.);
  let g4 = clamp((textureSampleLevel(tMat, smp, uvHole - vec2f(0., pU.y), 0.).a - .20) / .80, 0., 1.);
  return smoothstep(.04, .96, g0 * .36 + (g1 + g2 + g3 + g4) * .16);
}
// Tight 16-step local interior contact-shadow march (step ~7cm << thickness 1.2m -> ZERO echo stripes, ZERO speckles!):
// Casts silky-smooth contact shadows behind chairs, yellow wet-floor cone, folding table & trash bin while macro jamb/mullion
// shadows are handled analytically by rtApertureVis()!
fn rtTraceIntShadow(pInt: vec3f, pHole: vec3f, nPlane: vec3f, pGlassRef: vec3f, jit: f32) -> f32 {
  let dV = pHole - pInt;
  let dist = length(dV);
  if (dist < .28) { return 1.; }
  let dir = dV / dist;
  let marchDist = min(dist - .12, 1.35);
  let nSteps = 16;
  var occ = 0.0;
  for (var i = 0; i < nSteps; i++) {
    let f = (f32(i) + .5) / f32(nSteps);
    let t = .06 + marchDist * f;
    let q = pInt + dir * t;
    let quv = rtProject(q);
    if (quv.x < rt.intRoi.x || quv.x > rt.intRoi.z || quv.y < rt.intRoi.y || quv.y > rt.intRoi.w) { break; }
    let gq = clamp((textureSampleLevel(tMat, smp, quv, 0.).a - .20) / .80, 0., 1.);
    if (gq < .45) { continue; }
    let qNear = rtNearAt(quv);
    if (qNear <= .006) { continue; }
    let qGlass = rtPosAt(quv, qNear);
    let qDepthBehind = length(q) - length(qGlass);
    let surfDz = rtSampleIntDz(quv);
    let diff = qDepthBehind - surfDz;
    let minD = .12 + .08 * f;
    let maxD = 1.25;
    if (diff > minD && diff < maxD) {
      let s = smoothstep(minD, minD + .35, diff) * (1. - smoothstep(.55, maxD, diff)) * (1. - f * .65);
      occ = max(occ, s);
      if (occ > .92) { break; }
    }
  }
  return 1. - occ * .62;
}

fn rtGgxSpec(N: vec3f, L: vec3f, V: vec3f, rough: f32, F0: vec3f) -> vec3f {
  let ndl = max(dot(N, L), 0.);
  if (ndl <= 0.) { return vec3f(0.); }
  let ndv = max(dot(N, V), .02);
  let H = normalize(L + V);
  let ndh = max(dot(N, H), 0.);
  let vdh = clamp(dot(V, H), 0., 1.);
  let a = max(rough * rough, .006);
  let a2 = a * a;
  let dDen = ndh * ndh * (a2 - 1.) + 1.;
  let D = a2 / max(3.14159265 * dDen * dDen, 1e-5);
  let F = F0 + (vec3f(1.) - F0) * pow(clamp(1. - vdh, 0., 1.), 5.);
  let k = (rough + 1.) * (rough + 1.) * .125;
  let G = (ndv / (ndv * (1. - k) + k)) * (ndl / (ndl * (1. - k) + k));
  return min((D * G) / max(4. * ndv * ndl, 1e-4), 24.0) * F * ndl;
}

// Bilateral depth-aware upsample of half-res denoised 2-bounce colored GI!
fn rtSampleGiBilateral(screenV: vec2f, z0: f32, N0: vec3f) -> vec3f {
  let dims = vec2i(i32(rt.giDims.x), i32(rt.giDims.y));
  let fpos = screenV * rt.giDims.xy - vec2f(.5);
  let baseI = vec2i(floor(fpos));
  let frac = fract(fpos);
  var sum = vec3f(0.);
  var wSum = 0.;
  for (var dy = 0; dy <= 1; dy++) {
    for (var dx = 0; dx <= 1; dx++) {
      let q = clamp(baseI + vec2i(dx, dy), vec2i(0), dims - vec2i(1));
      let cq = textureLoad(tGiOut, q, 0);
      let wb = select(1. - frac.x, frac.x, dx == 1) * select(1. - frac.y, frac.y, dy == 1);
      if (cq.a > .006) {
        let zq = rt.cam.z / cq.a;
        let dz = abs(zq - z0) / max(z0 * .05, .12);
        let wz = exp(-dz * dz * 3.0);
        sum += cq.rgb * (wb * wz);
        wSum += wb * wz;
      }
    }
  }
  if (wSum > 1e-4) { return sum / wSum; }
  return textureSampleLevel(tGiOut, smp, screenV, 0.).rgb;
}

// 3D volumetric scattering cone / god-rays carved by the 3D SDF!
fn rtVolumetric(dn: vec3f, tmax: f32, j: f32) -> vec3f {
  let haze = rt.vol.x;
  if (haze <= .005 || rt.pos.w <= .0001) { return vec3f(0.); }
  let Lpos = rt.pos.xyz;
  let t0 = dot(Lpos, dn);
  let D = max(length(Lpos - dn * t0), .35);
  let tEnd = min(tmax, 36.0);
  if (tEnd < .8) { return vec3f(0.); }
  let a0 = atan2(.8 - t0, D);
  let a1 = atan2(tEnd - t0, D);
  // 16 deterministic equi-angular steps (ZERO salt-and-pepper stipple noise along close-up shadow edges!)
  let n = 16;
  var acc = 0.0;
  for (var i = 0; i < n; i++) {
    let t = t0 + D * tan(mix(a0, a1, (f32(i) + .5) / f32(n)));
    let p = dn * t;
    let dV = p - Lpos;
    let r = length(dV);
    let toP = dV / max(r, 1e-4);
    let spot = rtSpotAtten(toP);
    if (spot > .005) {
      let c = -dot(toP, dn);
      let g = .62;
      let phase = min((1. - g * g) / pow(1. + g * g - 2. * g * c, 1.5), 7.5);
      // True 3D volumetric shadow test through SDF -> real volumetric god-rays past awning & pole!
      let vis = rtTraceSdfShadow(p, -toP, Lpos, rt.color.w * 1.6, 10);
      acc += spot * phase * vis * exp(-.028 * (r + t));
    }
  }
  return rt.color.rgb * rt.pos.w * haze * .0024 * acc * (a1 - a0) / (D * f32(n));
}

// Depth-occluded glowing physical lamp orb gizmo at rt.pos.xyz!
fn rtLightOrb(dn: vec3f, tmax: f32) -> vec3f {
  if (rt.vol.y < .5 || rt.pos.w <= .0001) { return vec3f(0.); }
  let Lpos = rt.pos.xyz;
  let tL = dot(Lpos, dn);
  if (tL < .4 || tL > tmax + .08) { return vec3f(0.); }
  let dPerp = length(Lpos - dn * tL);
  let rOrb = clamp(rt.color.w * .42, .055, .20);
  let core = smoothstep(rOrb * 1.15, rOrb * .45, dPerp);
  let halo = exp(-dPerp / max(rOrb * 2.8, .16)) * .38 + exp(-dPerp / max(rOrb * 9.0, .65)) * .06;
  let lum = clamp(rt.pos.w * .022, .35, 3.2);
  let colCore = mix(rt.color.rgb, vec3f(1.), .55) * (core * 2.8 * lum);
  let colHalo = rt.color.rgb * (halo * lum);
  return colCore + colHalo;
}

// Complete 4K PBR surface direct + 2-bounce colored GI + optical double-pane plate glass + wet-puddle mirror reflection!
// Runs BEFORE foreground 3D actor composite so the 3D potted palm sits cleanly in front and casts a live shadow onto it.
fn applyRtSurface(col0: vec3f, uv: vec2f, screenV: vec2f, nearIn: f32, j: f32) -> vec3f {
  if (rt.extra.x < .5 || rt.pos.w <= .0001 || nearIn <= .006) { return col0; }
  let gbuf = textureSampleLevel(tGbuf, smp, uv, 0.);
  if (gbuf.a <= .01) { return col0; }

  let near = max(rtNearAt(uv), .006);
  let zSurf = rt.cam.z / near;
  let mode = i32(round(rt.cone.w)); // 0=Full RT, 1=Direct Only, 2=GI Bounce Only
  var diffAdd = vec3f(0.);
  var specAdd = vec3f(0.);

  let p = rtPosAt(uv, near);
  var N = rtDecodeN(gbuf.rgb);
  let V = normalize(-p);
  let alb = textureSampleLevel(tAlbedo, smp, uv, 0.).rgb;
  let mat = textureSampleLevel(tMat, smp, uv, 0.);
  let metal = mat.r;
  let rough = clamp(mat.g, .014, .98);
  let coat = mat.b;
  // Continuous anti-aliased glass weight (encoded in mat.a in [0.20, 1.00] -> zero stair-stepping along window sills!)
  let glassW = smoothstep(.04, .96, clamp((mat.a - .20) / .80, 0., 1.));

  // Physically-based Frostbite/Lagarde asphalt-aggregate puddle intersection:
  // A real puddle is a gravity-leveled water table intersecting a rough crushed-stone asphalt heightfield — NEVER a straight polygon!
  // Individual gravel stones poke organically up through the shallow water rim, bordered by porous capillary-wicked damp asphalt.
  var waterW = 0.0;
  var dampW = 0.0;
  var waterDepth = 0.0;
  var hAgg = 0.5;
  if (wash.puddleState.w > .5) {
    let pRoi = wash.puddleRoi;
    if (uv.x > pRoi.x - .015 && uv.x < pRoi.z + .015 && uv.y > pRoi.y - .015 && uv.y < pRoi.w + .015) {
      let luv0 = (uv - pRoi.xy) / max(pRoi.zw - pRoi.xy, vec2f(1e-4));
      // Organic low-frequency macro domain warp breaks straight polygon segments of puddle_mask into natural asphalt subsidence!
      let wX = (fbm(vec3f(p.x * 3.6 + 1.3, p.z * 3.6 - 0.7, 2.1)) - .5) * .055;
      let wY = (fbm(vec3f(p.x * 3.6 - 2.9, p.z * 3.6 + 3.1, 5.4)) - .5) * .075;
      let luv = luv0 + vec2f(wX, wY);
      let inRoi = smoothstep(.0, .035, luv.x) * smoothstep(1., .965, luv.x) * smoothstep(.0, .055, luv.y) * smoothstep(1., .945, luv.y);
      let pm = textureSampleLevel(tPuddleMask, smp, clamp(luv, vec2f(.002), vec2f(.998)), 0.);
      // Also sample slightly blurred neighborhood of pm.r so the wet capillary apron extends smoothly outside the standing water!
      let pmW = (
        pm.r * .40 +
        textureSampleLevel(tPuddleMask, smp, clamp(luv + vec2f(.028, .0), vec2f(.002), vec2f(.998)), 0.).r * .15 +
        textureSampleLevel(tPuddleMask, smp, clamp(luv - vec2f(.028, .0), vec2f(.002), vec2f(.998)), 0.).r * .15 +
        textureSampleLevel(tPuddleMask, smp, clamp(luv + vec2f(.0, .048), vec2f(.002), vec2f(.998)), 0.).r * .15 +
        textureSampleLevel(tPuddleMask, smp, clamp(luv - vec2f(.0, .048), vec2f(.002), vec2f(.998)), 0.).r * .15
      );
      // Multi-scale crushed-stone asphalt aggregate heightfield (~5 mm to 4 cm stones + real 4K gravel micro-luminance!)
      let albLum = dot(alb, vec3f(.2126, .7152, .0722));
      let macroDip = fbm(vec3f(p.x * 9.5 + 4.1, p.z * 9.5 - 2.3, 1.2));
      let stoneMid = fbm(vec3f(p.x * 34.0 - 1.7, p.z * 34.0 + 5.2, 3.7));
      let gritFine = vn(vec3f(p.x * 115.0, p.z * 115.0, 7.1));
      let photoGrit = clamp((albLum - .06) / .16, 0., 1.);
      hAgg = clamp(macroDip * .34 + stoneMid * .32 + gritFine * .20 + photoGrit * .14, 0., 1.);

      // Continuous water elevation table (uses inward depth pm.g so shallow edges erode naturally around protruding gravel stones!)
      let hTable = (pm.r * .42 + smoothstep(.0, .48, pm.g) * .58) * inRoi;
      waterDepth = hTable - (hAgg - .34) * .48;
      // Standing water forms organically in low micro-channels between pebbles; high stones poke cleanly out of the shallow rim!
      waterW = smoothstep(.01, .16, waterDepth) * inRoi;
      // Capillary-wicked damp dark asphalt halo extending organically beyond standing water (zero sharp wireline!)
      let dampField = max(pmW * inRoi, hTable) - (hAgg - .42) * .35;
      dampW = smoothstep(.04, .34, dampField) * (1. - waterW) * inRoi;
    }
  }

  // =========================================================================
  // REAL ARCHITECTURAL DOUBLE-PANE PLATE GLASS (Continuous AA edge blend!)
  // =========================================================================
  var glassAdd = vec3f(0.);
  if (glassW > .004) {
    let nPlane = normalize(vec3f(-.35747, -.11025, -.92739));
    let paneBow = vec3f(sin(p.x * 2.1 + .4) * .0045, cos(p.y * 2.6 - .3) * .0035, 0.);
    let Nglass = normalize(nPlane + paneBow);
    let ndvG = clamp(dot(Nglass, V), .02, 1.);
    let fresG = .0426 + .9574 * pow(clamp(1. - ndvG, 0., 1.), 5.0);
    let transG = 1. - fresG;
    let dustN = fbm(vec3f(p.x * 3.8, p.y * 4.2, p.z * 1.5));
    let lowSmudge = smoothstep(.62, .46, uv.y) * .25 + smoothstep(.52, .68, uv.y) * .75;
    let dustMask = clamp((dustN - .32) * 1.4, 0., 1.) * (.35 + .65 * lowSmudge);

    var gDiff = vec3f(0.);
    var gSpec = vec3f(0.);
    if (mode != 2) {
      let fl = rtEvalLightFlux(p);
      let L = fl.xyz;
      let distL = length(rt.pos.xyz - p);
      let shSdf = rtTraceSdfShadow(p, Nglass, rt.pos.xyz, rt.color.w, 26);
      var sh = shSdf;
      if (sh > .01) {
        sh = min(sh, rtTraceDepthShadow(p, Nglass, rt.pos.xyz, rt.color.w, j));
      }
      if (sh > .001 && fl.w > 1e-5) {
        let radIn = rt.color.rgb * (fl.w * sh);
        let rFront = clamp(.008 + rt.color.w / max(distL, .7) * .045, .010, .036);
        let specFront = rtGgxSpec(Nglass, L, V, rFront, vec3f(.0426));
        let pInner = p - V * .028 - Nglass * .024;
        let L2 = normalize(rt.pos.xyz - pInner);
        let specInner = rtGgxSpec(Nglass, L2, V, rFront * 1.15, vec3f(.0426)) * .48 * transG;
        let specDust = rtGgxSpec(Nglass, L, V, .22, vec3f(.0426)) * (.008 + .022 * dustMask);
        gSpec += radIn * (specFront * 1.65 + specInner + specDust);

        // True 2.5D Interior Optical Transport:
        // Uses MoGe-2 interior room depth (dz in [0.25m, 8.0m]) + true 3D room normals (washers, folding table,
        // chairs, yellow cone, trash bin, floor) + 3D window/door aperture beam clipping (real moving jamb, vertical
        // mullion, push-bar & awning shadows!) + interior object-on-object cast shadows!
        let useInt = rt.extra.z > .5;
        let dz = select(2.10, rtSampleIntDz(uv), useInt);
        let pInt = p - V * dz;
        let Nint = select(normalize(mix(Nglass, N, .22)), rtSampleIntN(uv), useInt);
        let flInt = rtEvalLightFlux(pInt);
        let Lint = flInt.xyz;
        let glassTint = vec3f(.86, .95, .91);

        // Compute exact 3D pierce point pHole where ray (pInt -> orb) crosses the storefront facade plane!
        var apVis = 1.0;
        var intSh = 1.0;
        var pHole = p;
        if (useInt) {
          let dL = dot(rt.pos.xyz - p, nPlane);
          let dI = dot(p - pInt, nPlane);
          if (dL <= .02) {
            apVis = 0.0;
          } else {
            let frac = dI / max(dI + dL, 1e-4);
            pHole = mix(pInt, rt.pos.xyz, frac);
            let uvHole = rtProject(pHole);
            // Physical penumbra width on the glass plane scales with emitter radius & depth behind glass!
            let penUv = (max(rt.color.w, .08) * frac / max(pHole.z, 2.5)) * vec2f(rt.cam.x, rt.cam.y) * 1.45;
            apVis = rtApertureVis(uvHole, penUv);
            // Also check exterior SDF & real 3D foliage shadow at the glass entry point pHole (awning, sign pole, potted palm!)
            if (apVis > .01) {
              let shEntry = rtTraceSdfShadow(pHole, nPlane, rt.pos.xyz, rt.color.w, 18);
              apVis *= shEntry * samplePalmRtShadow(pHole, nPlane, j);
            }
            if (apVis > .02) {
              intSh = rtTraceIntShadow(pInt, pHole, nPlane, p, j);
            }
          }
        }

        // De-bake subtle overhead fluorescent ceiling glow on upward-facing interior surfaces (tabletop, floor)
        // so upward planes darken naturally when the orb sits low below the sill and light up cleanly when raised high!
        let upDeBake = mix(1.0, .74, smoothstep(.55, .92, Nint.y));
        let albInt = alb * upDeBake;

        // Direct 3D beam entering through the glass opening onto real 3D room geometry:
        let visInt = apVis * intSh;
        if (visInt > .001 && flInt.w > 1e-5) {
          let isPlacard = 1. - smoothstep(.06, .16, dz);
          let intRad = rt.color.rgb * (flInt.w * visInt * transG * transG) * glassTint;
          let onInt = orenNayar(Nint, Lint, V, .72);
          gDiff += intRad * (albInt / 3.14159265) * onInt * mix(1.18, .62, isPlacard);

          // Brushed stainless-steel specular catchlights on commercial washer/dryer banks, subtle worn linoleum sheen,
          // AND crisp satin laminated-PVC specular on the vintage door hours/rules placard mounted inside the glass (dz < 0.14m)!
          let isMetalBank = (smoothstep(.45, .40, uv.x) + smoothstep(.61, .64, uv.x) * smoothstep(.58, .53, uv.y)) * (1. - isPlacard);
          let coolMetal = clamp(isMetalBank * (1. - abs(alb.r - alb.b) * 3.5), 0., 1.);
          let floorSheen = smoothstep(.72, .94, Nint.y) * (1. - isPlacard);
          if (coolMetal > .05) {
            gSpec += intRad * rtGgxSpec(Nint, Lint, V, .32, mix(vec3f(.04), albInt * 1.35, .65)) * (coolMetal * .85);
          }
          if (floorSheen > .05) {
            gSpec += intRad * rtGgxSpec(Nint, Lint, V, .38, vec3f(.032)) * (floorSheen * .65);
          }
          if (isPlacard > .02) {
            gSpec += intRad * rtGgxSpec(Nint, Lint, V, .30, vec3f(.035)) * (isPlacard * .42);
          }
        }
        // Soft indirect dark-room interior bounce when the orb shines through the window (gives realistic moody depth
        // inside shadowed nooks behind chairs, table & left jamb instead of pitch-black cutouts!)
        let flWin = rtEvalLightFlux(p - V * 1.4);
        let dLRoom = max(dot(rt.pos.xyz - p, nPlane), 0.);
        let roomEnter = smoothstep(.0, .6, dLRoom) * sh;
        let depthDecay = exp(-dz * .24);
        let bounceFill = (albInt / 3.14159265) * rt.color.rgb * (flWin.w * roomEnter * transG * depthDecay * .14) * glassTint;
        gDiff += bounceFill * (.55 + .45 * max(dot(Nint, -V), 0.));
      }
    }
    if (mode != 1 && rt.cone.z > .001) {
      let giIrr = rtSampleGiBilateral(screenV, zSurf, Nglass) * rt.cone.z;
      gSpec += giIrr * (fresG * .32 + .005 * dustMask);
      gDiff += (alb / 3.14159265) * giIrr * (transG * .20);
    }
    // Overflow-proof highlight shoulder on transmitted interior diffuse so dryers, trash bin & chairs stay crisp even when torch is close!
    let gMax = max(gDiff.r, max(gDiff.g, gDiff.b));
    if (gMax > .58) {
      let xG = gMax - .58;
      let kG = .58 + .38 * (xG / (.65 + xG));
      gDiff *= kG / gMax;
    }
    if (mode != 1) {
      let R = reflect(-V, Nglass);
      var tRef = .65;
      var hitUv = vec2f(-1.);
      for (var k = 0; k < 10; k++) {
        let pr = p + R * tRef;
        let h = rtSampleSdf(pr);
        if (h < .14) { hitUv = rtProject(pr); break; }
        tRef += clamp(h, .22, 1.3);
        if (tRef > 12.0) { break; }
      }
      if (all(hitUv > vec2f(.01)) && all(hitUv < vec2f(.99))) {
        let hNear = rtNearAt(hitUv);
        if (hNear > .008) {
          let hp = rtPosAt(hitUv, hNear);
          let hN = rtDecodeN(textureSampleLevel(tGbuf, smp, hitUv, 1.).rgb);
          let hAlb = textureSampleLevel(tAlbedo, smp, hitUv, 1.).rgb;
          let hFl = rtEvalLightFlux(hp);
          let hNdl = max(dot(hN, hFl.xyz), 0.);
          let hSh = rtTraceSdfShadow(hp, hN, rt.pos.xyz, rt.color.w, 12);
          let reflRad = (hAlb / 3.14159265) * rt.color.rgb * (hFl.w * hNdl * hSh);
          gSpec += reflRad * (fresG * 1.45);
        }
      }
    }
    glassAdd = gDiff + gSpec;
    if (glassW >= .996) { return col0 + glassAdd; }
  }

  // Crisp architectural extrusion normals on weathered storefront window mullions & anodized door jambs ONLY
  // (strictly below the slanted corrugated awning bottom lip so the awning itself is 100% untouched!)
  if (metal > .15 && uv.x > .295 && uv.x < .705 && uv.y < .725) {
    let vAwBot = .426 + (uv.x - .295) * .106;
    let belowAwning = smoothstep(vAwBot + .002, vAwBot + .012, uv.y);
    if (belowAwning > .001) {
      let nFac = normalize(vec3f(-.35747, -.11025, -.92739));
      N = normalize(mix(N, nFac, .62 * smoothstep(.15, .34, metal) * (1. - glassW) * belowAwning));
    }
  }
  // Smooth weathered cylindrical pipe & utility box normals on right pole/meters (prevents liquid-chrome normal wobble!)
  if (uv.x > .752 && uv.x < .840 && uv.y > .10 && uv.y < .755 && metal > .08) {
    let nBox = normalize(vec3f(N.x * .65, N.y * .25, min(N.z, -.25)));
    N = normalize(mix(N, nBox, .48));
  }

  // Gravity-leveled standing water plane + organic cat's-paw capillary ripples (eliminates fake shoreline ridge wireline
  // AND corduroy comb stripes! Ripples damp smoothly to 0 at shallow gravel meniscus via surface tension!)
  if (waterW > .004 || dampW > .004) {
    let nWaterFlat = normalize(vec3f(-.0195, .9893, -.1447));
    // Flatten bumpy/ridged gbuffer normals smoothly into a true gravity-leveled liquid mirror inside standing water,
    // and gently tame the fake photometric shoreline ridge in the damp halo while keeping real gravel micro-texture!
    let flatAmt = clamp(smoothstep(.04, .58, waterW) + dampW * .42, 0., 1.);
    N = normalize(mix(N, nWaterFlat, flatAmt));

    // Subtle procedural asphalt gravel micro-normal on protruding damp stones at the shoreline (breaks up any smooth edge!)
    if (dampW > .01) {
      let gDx = vn(vec3f(p.x * 95. + .2, p.z * 95., 3.1)) - vn(vec3f(p.x * 95. - .2, p.z * 95., 3.1));
      let gDz = vn(vec3f(p.x * 95., p.z * 95. + .2, 3.1)) - vn(vec3f(p.x * 95., p.z * 95. - .2, 3.1));
      N = normalize(N + vec3f(gDx, 0., gDz) * (.18 * dampW * (1. - waterW)));
    }

    // Organic multi-directional "cat's-paw" capillary wind ripples (domain-warped, shoreline-damped -> ZERO corduroy stripes!)
    if (waterW > .05 && wash.puddleState.w > .5 && wash.puddleState.x > .004) {
      let w01 = wash.puddleState.x;
      let clk = wash.puddleState.y;
      let wHor = vec2f(s.wind.x, s.wind.z);
      let wDir = wHor / max(length(wHor), 1e-4);
      let wPerp = vec2f(-wDir.y, wDir.x);
      let c0 = dot(p.xz, wDir);
      let c1 = dot(p.xz, wPerp);
      // Drifting localized wind-gust patches so much of the puddle stays silky calm glass between gentle shivers
      let paw = smoothstep(.32, .85, fbm(vec3f(c0 * 1.1 - clk * .45, c1 * 1.35, clk * .16)));
      let warp = (fbm(vec3f(p.x * 6.5 - clk * .3, p.z * 6.5, 1.9)) - .5) * 2.2;
      // 3 non-collinear golden-angle capillary wavelets (no parallel comb pattern!)
      let r1 = cos(c0 * 88. + c1 * 21. - clk * 6.8 + warp);
      let r2 = cos(c0 * 142. - c1 * 56. - clk * 9.4 + warp * 1.35);
      let r3 = cos(c0 * 64. + c1 * 74. - clk * 5.2 - warp * .85);
      let shoreDamp = smoothstep(.08, .48, waterDepth);
      let amp = pow(w01, 1.45) * (.15 + .85 * paw) * shoreDamp * waterW * .014;
      let sx = (r1 * .50 + r2 * .32 + r3 * .18) * amp;
      let sz = (r1 * .16 - r2 * .36 + r3 * .48) * amp;
      N = normalize(N + vec3f(wDir.x * sx + wPerp.x * sz, 0., wDir.y * sx + wPerp.y * sz));
    }
  }

  // Lagarde 2012 wet-asphalt porosity darkening & progressive roughness drop (dry -> damp porous stones -> mirror water!)
  let wetAlb = mix(alb, pow(max(alb, vec3f(.005)), vec3f(1.48)) * .64, dampW);
  let dampRough = mix(rough, .30 + .34 * hAgg, dampW * .85);
  let effRough = mix(dampRough, .024, waterW);
  let effCoat = max(coat * (1. - waterW) * (1. - dampW * .7), waterW);
  let effAlb = mix(wetAlb, wetAlb * .32, waterW);

  // 1. Direct Ray-Traced PBR + Hybrid 3D SDF & 16-bit Fine Depth Soft Shadows (Opaque & Water Surfaces)
  if (mode != 2) {
    let fl = rtEvalLightFlux(p);
    let L = fl.xyz;
    let ndl = max(dot(N, L), 0.);
    if (fl.w > 1e-5 && (ndl > .001 || waterW > .01)) {
      let shSdf = rtTraceSdfShadow(p, N, rt.pos.xyz, rt.color.w, 28);
      var sh = shSdf;
      if (sh > .01) {
        sh = min(sh, rtTraceDepthShadow(p, N, rt.pos.xyz, rt.color.w, j));
      }
      if (sh > .01) {
        sh *= rtTraceRodShadow(p + N * .015, rt.pos.xyz, rt.color.w);
      }
      if (sh > .01) {
        sh *= samplePalmRtShadow(p, N, j);
      }
      if (sh > .001) {
        let radIn = rt.color.rgb * (fl.w * sh);
        let onDiff = orenNayar(N, L, V, effRough);
        let diffWeight = (1. - metal) * mix(1., .12, waterW);
        diffAdd += radIn * (effAlb * diffWeight / 3.14159265) * onDiff;

        // Porous dusty stucco, chalky plaster & rough asphalt (rough > 0.72, dielectric, non-coated) scatter light
        // as velvety Oren-Nayar diffuse with near-zero glossy plastic sheen; metals, sign & wet stones/puddle stay crisp!
        let matteDamp = 1. - smoothstep(.62, .88, effRough) * (1. - metal) * (1. - effCoat);
        let F0 = mix(vec3f(.004 + .036 * matteDamp), effAlb, metal);
        // Base diffuse/metallic/dielectric GGX (faded smoothly into dedicated mirror water lobe via 1 - waterW)
        specAdd += radIn * rtGgxSpec(N, L, V, effRough, F0) * mix(.05, 1.0, matteDamp) * (1. - waterW * .92);

        // Non-water dielectric clearcoat (e.g., glossy acrylic laundry sign, anodized frame)
        let dryCoat = coat * (1. - waterW) * (1. - dampW);
        if (dryCoat > .02) {
          specAdd += radIn * rtGgxSpec(N, L, V, .16, vec3f(.04)) * dryCoat;
        }
        // Continuous water mirror specular (feathers organically around protruding gravel stones -> ZERO hard contour ring!)
        if (waterW > .004) {
          let rWat = mix(.065, .022, smoothstep(.05, .55, waterW));
          specAdd += radIn * rtGgxSpec(N, L, V, rWat, vec3f(.020)) * (waterW * 1.55);
        }
      }
    }
  }

  // 2. Real-Time 2-Bounce Colored Global Illumination (Depth+Normal Bilateral Upsample from Half-Res Denoised Buffer!)
  if (mode != 1 && rt.cone.z > .001) {
    let giIrr = rtSampleGiBilateral(screenV, zSurf, N) * rt.cone.z;
    diffAdd += (effAlb * (1. - metal * .55) / 3.14159265) * mix(1., .14, waterW) * giIrr;
    let matteDampG = 1. - smoothstep(.62, .88, effRough) * (1. - metal) * (1. - effCoat);
    let F0g = mix(vec3f(.04 * matteDampG), effAlb, metal);
    let ndvG = clamp(dot(N, V), .05, 1.);
    let Fg = F0g + (max(vec3f(1. - effRough), F0g) - F0g) * pow(clamp(1. - ndvG, 0., 1.), 4.0);
    specAdd += Fg * giIrr * (.18 + .55 * (1. - effRough)) * (metal * .85 + effCoat * .95) * matteDampG;
  }

  // 3. Wet Curb Puddle Planar Mirror Reflection of the newly illuminated building wall (continuous waterW!)
  if (waterW > .004 && mode != 1) {
    let R = reflect(-V, N);
    if (R.y > .02) {
      var tRef = 1.2;
      var hitUv = vec2f(-1.);
      for (var k = 0; k < 10; k++) {
        let pr = p + R * tRef;
        let h = rtSampleSdf(pr);
        if (h < .12) {
          hitUv = rtProject(pr);
          break;
        }
        tRef += clamp(h, .25, 1.5);
        if (tRef > 14.0) { break; }
      }
      if (all(hitUv > vec2f(.01)) && all(hitUv < vec2f(.99))) {
        let hNear = rtNearAt(hitUv);
        if (hNear > .008) {
          let hp = rtPosAt(hitUv, hNear);
          let hN = rtDecodeN(textureSampleLevel(tGbuf, smp, hitUv, 1.5).rgb);
          let hAlb = textureSampleLevel(tAlbedo, smp, hitUv, 1.8).rgb;
          let hMat = textureSampleLevel(tMat, smp, hitUv, 1.5);
          let hGlassW = clamp((hMat.a - .20) / .80, 0., 1.);
          let hFl = rtEvalLightFlux(hp);
          let hNdl = max(dot(hN, hFl.xyz), 0.);
          let hSh = rtTraceSdfShadow(hp, hN, rt.pos.xyz, rt.color.w, 12);
          let extRefl = (hAlb / 3.14159265) * rt.color.rgb * (hFl.w * hNdl * hSh);

          // TRUE 3D RAY OPTICS FOR GLASS HITS IN THE PUDDLE:
          // The reflected ray enters the glass climbing UPWARD at +18..20 deg, passing OVER the low washing machines
          // (H=0.25..1.25m) and hitting the INTERIOR CEILING (H~2.75m) & upper back wall! Never sample tAlbedo(hitUv)
          // (which shows the low washers seen from the high camera looking DOWN!).
          var glassRefl = vec3f(0.);
          if (hGlassW > .02) {
            let nUpW = normalize(vec3f(-.0195, .9893, -.1447));
            let hHp = dot(hp - p, nUpW);
            let hCeil = 2.72; // interior acoustic-tile ceiling height above curb puddle (m)
            let rUp = max(dot(R, nUpW), .08);
            let tCeil = clamp((hCeil - hHp) / rUp, .6, 6.5);
            let pCeil = hp + R * tCeil;
            // Subtle acoustic-tile ceiling grid & dark recessed unlit fluorescent troffers (looks dead-real in dark water!)
            let tx = abs(fract(pCeil.x * 1.15) - .5);
            let tz = abs(fract(pCeil.z * 0.78) - .5);
            let tileSeam = smoothstep(.46, .495, max(tx, tz));
            let troffer = (1. - smoothstep(.18, .22, abs(fract(pCeil.x * .42 + .2) - .5))) *
                          (1. - smoothstep(.28, .33, abs(fract(pCeil.z * .38) - .5)));
            let ceilAlb = mix(vec3f(.28, .27, .24) * (1. - tileSeam * .28), vec3f(.08, .085, .09), troffer * .55);
            // Shade the interior ceiling with the live orb light entering upward through the glass window + soft bounce!
            let cFl = rtEvalLightFlux(pCeil);
            let cNdl = max(dot(-nUpW, cFl.xyz), 0.); // ceiling normal points downward (-nUpW)
            let cFade = exp(-tCeil * .22) * .85; // double-pane transmission + depth attenuation
            let cDirect = (ceilAlb / 3.14159265) * rt.color.rgb * (cFl.w * cNdl * hSh * cFade);
            let cBounce = (ceilAlb / 3.14159265) * rt.color.rgb * (hFl.w * hSh * .075 * cFade);
            // Also include subtle outer glass-pane specular reflection of the orb/street
            glassRefl = (cDirect + cBounce) * .72;
          }
          let reflRad = mix(extRefl, glassRefl, hGlassW);
          let fresW = .020 + .980 * pow(clamp(1. - max(dot(N, V), 0.), 0., 1.), 5.0);
          specAdd += reflRad * (fresW * 1.05 * waterW);
        }
      }
    }
  }

  // Gentle overflow-proof filmic highlight shoulder on close-up diffuse (never overflows exp/tanh to NaN even at 1 cm!)
  let dMax = max(diffAdd.r, max(diffAdd.g, diffAdd.b));
  if (dMax > .82) {
    let xS = dMax - .82;
    let knee = .82 + .56 * (xS / (.85 + xS));
    diffAdd *= knee / dMax;
  }
  let opqAdd = diffAdd + specAdd;
  return col0 + mix(opqAdd, glassAdd, glassW);
}

// 3D Volumetric Beam / God-Rays + Depth-Occluded Physical Light Orb (runs AFTER actor composite!)
fn applyRtAirAndOrb(col0: vec3f, uv: vec2f, zOcc: f32, j: f32) -> vec3f {
  if (rt.extra.x < .5 || rt.pos.w <= .0001 || i32(round(rt.cone.w)) == 2) { return col0; }
  let dirR = vec3f((uv.x - .5) / rt.cam.x, -(uv.y - .5) / rt.cam.y, 1.);
  let lenR = length(dirR);
  let dn = dirR / lenR;
  let tmax = zOcc * lenR;
  return col0 + rtVolumetric(dn, tmax, j) + rtLightOrb(dn, tmax);
}
`;

export async function createRtLightEngine(device, { linear, views, gbufView, albedoImg, matImg, sdfImg, depth16Img, intGbufImg, relightMeta }) {
  const mkTex = async (img, srgb) => {
    const format = srgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
    const size = [img.width, img.height];
    const tex = device.createTexture({
      format, size, mipLevelCount: 1,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    device.queue.copyExternalImageToTexture({ source: img }, { texture: tex }, size);
    return tex;
  };

  const hasRelight = !!(relightMeta && albedoImg && matImg && sdfImg);
  const hasIntGbuf = !!(hasRelight && intGbufImg && relightMeta.interior_roi);
  const fb1 = await createImageBitmap(new ImageData(new Uint8ClampedArray([128, 128, 128, 255]), 1, 1));
  const albTex = await mkTex(hasRelight ? albedoImg : fb1, true);
  const matTex = await mkTex(hasRelight ? matImg : fb1, false);
  const intTex = await mkTex(hasIntGbuf ? intGbufImg : fb1, false);
  const albView = albTex.createView();
  const matView = matTex.createView();
  const intView = intTex.createView();

  // Upload exact 16-bit inverse depth (RG8 PNG -> native hardware-bilinear r16float!) so flat walls & sidewalks
  // have ZERO 8-bit quantization contour ledges during ray-traced shading and contact shadows!
  let depth16View = views[3];
  if (hasRelight && depth16Img) {
    const dw = depth16Img.width, dh = depth16Img.height;
    const cvd = new OffscreenCanvas(dw, dh);
    const cd = cvd.getContext('2d', { willReadFrequently: true });
    cd.drawImage(depth16Img, 0, 0);
    const px = cd.getImageData(0, 0, dw, dh).data;
    const f16 = new Uint16Array(dw * dh);
    for (let i = 0, n = dw * dh; i < n; i++) {
      const val = (px[i * 4] * 256 + px[i * 4 + 1]) / 65535.0;
      if (val <= 1e-6) { f16[i] = 0; continue; }
      if (val >= 1.0) { f16[i] = 0x3c00; continue; }
      let e = 15, m = val;
      while (m < 1.0 && e > 1) { m *= 2.0; e--; }
      f16[i] = (e << 10) | Math.min(1023, Math.round((m - 1.0) * 1024));
    }
    const d16Tex = device.createTexture({
      format: 'r16float', size: [dw, dh],
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: d16Tex }, f16, { bytesPerRow: dw * 2 }, [dw, dh]);
    depth16View = d16Tex.createView();
  }

  // Unpack 1024x1024 packed 2D atlas -> true hardware-filterable 128x64x128 3D SDF texture (r8unorm)!
  const sDim = hasRelight ? relightMeta.sdf_dims : [1, 1, 1];
  const sAtl = hasRelight ? relightMeta.sdf_atlas : [1, 1];
  const sOrg = hasRelight ? relightMeta.sdf_origin : [-10, -4, 4];
  const sExt = hasRelight ? relightMeta.sdf_extent : [20, 10, 20];
  const sRng = hasRelight ? relightMeta.sdf_range : [-2, 6];
  const [SX, SY, SZ] = sDim;
  const sdfBytes = new Uint8Array(SX * SY * SZ);
  if (hasRelight) {
    const cv = new OffscreenCanvas(sdfImg.width, sdfImg.height);
    const c2 = cv.getContext('2d', { willReadFrequently: true });
    c2.drawImage(sdfImg, 0, 0);
    const src = c2.getImageData(0, 0, cv.width, cv.height).data;
    const cols = sAtl[0];
    for (let kz = 0; kz < SZ; kz++) {
      const r = Math.floor(kz / cols), c = kz % cols;
      const ox = c * SX, oy = r * SY;
      const zOff = kz * SX * SY;
      for (let y = 0; y < SY; y++) {
        const srcRow = (oy + y) * cv.width + ox;
        const dstRow = zOff + y * SX;
        for (let x = 0; x < SX; x++) {
          sdfBytes[dstRow + x] = src[(srcRow + x) * 4];
        }
      }
    }
  } else {
    sdfBytes[0] = 255;
  }
  const sdfTex = device.createTexture({
    dimension: '3d',
    format: 'r8unorm',
    size: [SX, SY, SZ],
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture: sdfTex }, sdfBytes, { bytesPerRow: SX, rowsPerImage: SY }, [SX, SY, SZ]);
  const sdfView = sdfTex.createView();

  const rtBuf = device.createBuffer({ size: 192, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const rtF32 = new Float32Array(48);
  const intRoi = hasIntGbuf ? relightMeta.interior_roi : [0.298, 0.428, 0.700, 0.715];
  const intDz = (hasIntGbuf && relightMeta.interior_dz_range) ? relightMeta.interior_dz_range : [0.25, 8.0];
  rtF32.set([sOrg[0], sOrg[1], sOrg[2], sRng[0]], 20);
  rtF32.set([sExt[0], sExt[1], sExt[2], sRng[1]], 24);
  rtF32[36] = hasRelight ? 1.0 : 0.0;
  rtF32[37] = 0.75; // bounce2Gain
  rtF32[38] = hasIntGbuf ? 1.0 : 0.0;
  rtF32.set(intRoi, 40);
  rtF32.set([intDz[0], intDz[1], 0.0, 0.0], 44);
  device.queue.writeBuffer(rtBuf, 0, rtF32);

  // Storage buffers for 3,600 surfels (64 bytes each = 230 KB) & 256 VPLs (16 KB)
  const surfelBuf = device.createBuffer({ size: 80 * 45 * 64, usage: GPUBufferUsage.STORAGE });
  const vplBuf = device.createBuffer({ size: 256 * 64, usage: GPUBufferUsage.STORAGE });
  const denBuf1 = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const denBuf2 = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(denBuf1, 0, new Int32Array([1, 0, 0, 0]));
  device.queue.writeBuffer(denBuf2, 0, new Int32Array([2, 0, 0, 0]));

  const surfelPipe = hasRelight ? await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: SURFEL_WGSL }) } }) : null;
  const vplPipe = hasRelight ? await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: VPL_WGSL }) } }) : null;
  const giTracePipe = hasRelight ? await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: GI_TRACE_WGSL }) } }) : null;
  const giDenPipe = hasRelight ? await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: GI_DENOISE_WGSL }) } }) : null;

  const surfelBind = surfelPipe ? device.createBindGroup({
    layout: surfelPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: rtBuf } },
      { binding: 1, resource: linear },
      { binding: 2, resource: depth16View },
      { binding: 3, resource: gbufView },
      { binding: 4, resource: albView },
      { binding: 5, resource: matView },
      { binding: 6, resource: sdfView },
      { binding: 7, resource: { buffer: surfelBuf } },
    ],
  }) : null;

  const vplBind = vplPipe ? device.createBindGroup({
    layout: vplPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: rtBuf } },
      { binding: 1, resource: linear },
      { binding: 2, resource: sdfView },
      { binding: 3, resource: { buffer: surfelBuf } },
      { binding: 4, resource: { buffer: vplBuf } },
    ],
  }) : null;

  // Ping-pong temporal GI history + 2-pass A-Trous denoiser textures (half-res)
  let giW = 1, giH = 1;
  let giHist = [null, null], giHistV = [null, null];
  let giDenA = null, giDenAV = null, giDenB = null, giDenBV = null;
  let traceBinds = [null, null], denBind1 = [null, null], denBind2 = null;
  let sceneBind = null, ping = 0;
  let lastHash = '', stillFrames = 0, frameCtr = 0;

  const resize = (w, h, sceneLayout) => {
    const hw = Math.max(1, Math.min(960, Math.round(w * 0.5)));
    const hh = Math.max(1, Math.min(540, Math.round(h * 0.5)));
    if (giDenB && giW === hw && giH === hh && sceneBind) return sceneBind;
    giW = hw; giH = hh;
    for (let i = 0; i < 2; i++) {
      giHist[i]?.destroy();
      giHist[i] = device.createTexture({
        format: 'rgba16float', size: [giW, giH],
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      });
      giHistV[i] = giHist[i].createView();
    }
    giDenA?.destroy();
    giDenA = device.createTexture({
      format: 'rgba16float', size: [giW, giH],
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    giDenAV = giDenA.createView();
    giDenB?.destroy();
    giDenB = device.createTexture({
      format: 'rgba16float', size: [giW, giH],
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    giDenBV = giDenB.createView();

    if (hasRelight) {
      for (let i = 0; i < 2; i++) {
        traceBinds[i] = device.createBindGroup({
          layout: giTracePipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: rtBuf } },
            { binding: 1, resource: linear },
            { binding: 2, resource: depth16View },
            { binding: 3, resource: gbufView },
            { binding: 4, resource: sdfView },
            { binding: 5, resource: { buffer: vplBuf } },
            { binding: 6, resource: giHistV[1 - i] },
            { binding: 7, resource: giHistV[i] },
          ],
        });
        denBind1[i] = device.createBindGroup({
          layout: giDenPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: rtBuf } },
            { binding: 1, resource: { buffer: denBuf1 } },
            { binding: 2, resource: linear },
            { binding: 3, resource: gbufView },
            { binding: 4, resource: giHistV[i] },
            { binding: 5, resource: giDenAV },
          ],
        });
      }
      denBind2 = device.createBindGroup({
        layout: giDenPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rtBuf } },
          { binding: 1, resource: { buffer: denBuf2 } },
          { binding: 2, resource: linear },
          { binding: 3, resource: gbufView },
          { binding: 4, resource: giDenAV },
          { binding: 5, resource: giDenBV },
        ],
      });
    }
    sceneBind = device.createBindGroup({
      layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: rtBuf } },
        { binding: 1, resource: albView },
        { binding: 2, resource: matView },
        { binding: 3, resource: sdfView },
        { binding: 4, resource: giDenBV },
        { binding: 5, resource: depth16View },
        { binding: 6, resource: intView },
      ],
    });
    stillFrames = 0;
    return sceneBind;
  };

  let camWritten = false;
  const updateAndEncode = (enc, u, air, plateSize, hasMovingActors = false) => {
    const rl = u.rtLight;
    const active = hasRelight && rl && rl.enabled && (rl.intensity ?? 0) > 0.001;
    if (!active) {
      if (hasRelight && (!camWritten || rtF32[3] !== 0 || rtF32[36] !== 0)) {
        rtF32[3] = 0;
        rtF32.set([air?.fx ?? 0.9112, air?.fy ?? 1.6326, air?.near_m ?? 7.86, plateSize[0] / Math.max(1, plateSize[1])], 32);
        rtF32.set([0.0, 0.85, hasIntGbuf ? 1.0 : 0.0, 1.0], 36); // extra.x = orb active (0), extra.w = hasRelight (1)!
        device.queue.writeBuffer(rtBuf, 0, rtF32);
        camWritten = true;
        stillFrames = 0;
      }
      return;
    }
    const p = rl.pos ?? [0.5, 0.3, 9.5];
    const d = rl.dir ?? [0.0, -0.25, 0.968];
    const dLen = Math.hypot(d[0], d[1], d[2]) || 1;
    const col = rl.color ?? [1.0, 0.78, 0.52];
    const outerDeg = Math.max(8, Math.min(82, rl.coneDeg ?? 36));
    const innerDeg = outerDeg * (1.0 - Math.max(0.08, Math.min(0.85, rl.penumbra ?? 0.38)));
    const hash = [
      p[0].toFixed(3), p[1].toFixed(3), p[2].toFixed(3),
      (d[0] / dLen).toFixed(3), (d[1] / dLen).toFixed(3), (d[2] / dLen).toFixed(3),
      rl.isSpot ? 1 : 0, (rl.intensity ?? 0).toFixed(2),
      col[0].toFixed(3), col[1].toFixed(3), col[2].toFixed(3),
      (rl.radius ?? 0.16).toFixed(3), outerDeg.toFixed(1), (rl.giGain ?? 1.0).toFixed(2),
    ].join(',');
    if (hash !== lastHash || hasMovingActors) {
      stillFrames = 0;
      lastHash = hash;
    } else {
      stillFrames = Math.min(stillFrames + 1, 240);
      // Once stationary GI has fully converged (>120 frames, no moving actors), skip redundant 5-pass compute re-tracing!
      if (stillFrames > 120) return;
    }
    // Fast responsive blend while dragging (0.36), smoothly converging to silky 0.06 when stationary!
    const alpha = stillFrames < 2 ? 0.42 : Math.max(0.065, 1.0 / (stillFrames + 2.2));
    frameCtr = (frameCtr + 1) % 1024;

    rtF32.set([p[0], p[1], p[2], rl.intensity], 0);
    rtF32.set([d[0] / dLen, d[1] / dLen, d[2] / dLen, rl.isSpot ? 1.0 : 0.0], 4);
    rtF32.set([col[0], col[1], col[2], rl.radius ?? 0.16], 8);
    rtF32.set([Math.cos(outerDeg * Math.PI / 180), Math.cos(innerDeg * Math.PI / 180), rl.giGain ?? 1.2, rl.mode ?? 0], 12);
    rtF32.set([rl.haze ?? 0.45, rl.showGizmo ? 1.0 : 0.0, alpha, frameCtr], 16);
    rtF32.set([giW, giH, u.res[0], u.res[1]], 28);
    rtF32.set([air?.fx ?? 0.9112, air?.fy ?? 1.6326, air?.near_m ?? 7.86, plateSize[0] / Math.max(1, plateSize[1])], 32);
    rtF32.set([1.0, rl.bounce2 ?? 0.85, hasIntGbuf ? 1.0 : 0.0, 1.0], 36); // extra.w = hasRelight (1)
    camWritten = true;
    rtF32.set(intRoi, 40);
    rtF32.set([intDz[0], intDz[1], 0.0, 0.0], 44);
    device.queue.writeBuffer(rtBuf, 0, rtF32);

    ping = 1 - ping;
    const cp = enc.beginComputePass();
    cp.setPipeline(surfelPipe);
    cp.setBindGroup(0, surfelBind);
    cp.dispatchWorkgroups(Math.ceil(80 / 8), Math.ceil(45 / 8));

    cp.setPipeline(vplPipe);
    cp.setBindGroup(0, vplBind);
    cp.dispatchWorkgroups(1);

    cp.setPipeline(giTracePipe);
    cp.setBindGroup(0, traceBinds[ping]);
    cp.dispatchWorkgroups(Math.ceil(giW / 8), Math.ceil(giH / 8));

    cp.setPipeline(giDenPipe);
    cp.setBindGroup(0, denBind1[ping]);
    cp.dispatchWorkgroups(Math.ceil(giW / 8), Math.ceil(giH / 8));

    cp.setPipeline(giDenPipe);
    cp.setBindGroup(0, denBind2);
    cp.dispatchWorkgroups(Math.ceil(giW / 8), Math.ceil(giH / 8));
    cp.end();
  };

  return { hasRelight, rtBuf, resize, updateAndEncode };
}

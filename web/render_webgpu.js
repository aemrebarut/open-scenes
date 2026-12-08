import { createCables } from './cables.js';
import { createRtLightEngine, RT_SCENE_WGSL, RT_UNIFORM_STRUCT } from './rt_light.js?v=20261205a';
import { createNavierStokesSmoke } from './smoke_ns_webgpu.js?v=20261130m';
// The WebGPU renderer: the default. Three passes:
//   1. the scene (plate, lamps, fog) in linear light, into a float picture;       WGSL
//   2. the snow: every flake a particle in the street's real space, drawn over it;  SNOW
//   3. the camera: exposure, sensor noise, encoding, onto the canvas.               CAMERA
// Same interface as render_webgl2.js: init(canvas, images, bundle) -> { draw(u) }. Passes 1 and 3 together are the
// WebGL2 shader, kept line for line alike (change one, change the other); the WebGL2 fallback keeps its simple
// screen-space snow, so the two only match with snow off.

const WGSL = `
struct U {
  res: vec2f, img: vec2f,         // canvas and plate size in pixels
  t: f32,                         // seconds, wrapped (fog and snow motion)
  wallI: f32, farI: f32, path: f32, exposure: f32, frame: f32, split: f32, noise: f32, snow: f32, fog: f32,
  evI: f32, evK: f32, evCols: f32, evRows: f32,   // event light: strength, position along its keys, atlas columns and rows
  wallTint: vec4f,                // rgb: linear tint/scale on tWall, w: HDR lamp-bulb headroom (default 5.0 for point lamps, 0 for windows)
  farTint: vec4f,                 // rgb: linear tint/scale on tFar, w: HDR far-lamp headroom (default 3.0)
  camGrade: vec4f,                // x: saturation (1.0 default), y: CMOS noise ISO (1.0 default), z: night shadow-chroma mode (0..1), w: alleyI
  cmosDial: vec4f,                // x: shadow chroma, y: row banding, z: black pedestal, w: ISP edge sharpen
  streamDial: vec4f,              // x: RTSP/H.265 compression (0..1), y..w: neon spill & gain
  ipOptics: vec4f,                // x: optical MTF blur sigma_px, y: veiling glare gain, z: temporal noise lag-1 alpha, w: IP stream profile (0/1)
  ipTone: vec4f,                  // x: uniform optical veil floor, y: temporal history valid (0/1), z: radial CA gain, w: spare
  ipDyn: vec4f,                   // Wave 2: x: AE gain, y: mount shake X px, z: mount shake Y px, w: barrel k1
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tBase: texture_2d<f32>;
@group(0) @binding(3) var tWall: texture_2d<f32>;
@group(0) @binding(4) var tFar: texture_2d<f32>;
@group(0) @binding(5) var tDepth: texture_2d<f32>;
@group(0) @binding(6) var tPlate: texture_2d<f32>;
@group(0) @binding(7) var tEvent: texture_2d<f32>;
// The air (the same block the snow pass reads, see SNOW below), and where the wind has carried the fog's three scales.
struct S { res: vec2f, img: vec2f, cam: vec4f, lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f, amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f, fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f, head: vec4f, headDir: vec4f, kH: vec4f, droneLed: vec4f, phoneFlash: vec4f, flashDir: vec4f, alleyLamp: vec4f };
@group(0) @binding(8) var<uniform> s: S;
@group(0) @binding(9) var tWind: texture_3d<f32>;

struct V { @builtin(position) pos: vec4f, @location(0) v: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let p = vec2f(f32(i & 1u), f32(i >> 1u)) * 4. - 1.;             // (-1,-1) (3,-1) (-1,3)
  return V(vec4f(p, 0., 1.), p * .5 + .5);
}

fn h11(n: f32) -> f32 { return fract(sin(n) * 43758.5453123); }
fn h21(p: vec2f) -> f32 { var q = fract(p.xyx * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn h23(p: vec2f) -> vec3f { var q = fract(p.xyx * vec3f(.1031, .1030, .0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
fn vn(p: vec3f) -> f32 {
  let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f);
  let n = i.x + i.y * 57. + i.z * 113.;
  return mix(mix(mix(h11(n), h11(n + 1.), f.x), mix(h11(n + 57.), h11(n + 58.), f.x), f.y),
             mix(mix(h11(n + 113.), h11(n + 114.), f.x), mix(h11(n + 170.), h11(n + 171.), f.x), f.y), f.z);
}
fn fbm(p0: vec3f) -> f32 { var p = p0; var a = .5; var s = 0.; for (var i = 0; i < 4; i++) { s += a * vn(p); p = p * 2.03 + 7.1; a *= .5; } return s; }

@group(1) @binding(0) var tCable: texture_2d<f32>;
@group(1) @binding(1) var tFix: texture_2d<f32>;
@group(1) @binding(2) var tCableZ: texture_2d<f32>;
@group(1) @binding(3) var tGbuf: texture_2d<f32>;
@group(1) @binding(4) var tActor: texture_2d<f32>;
@group(1) @binding(5) var tActorZ: texture_2d<f32>;
struct ActSceneU {
  footL: vec4f,             // xyz: left boot pos (m), w: active (0..1)
  footR: vec4f,             // xyz: right boot pos (m), w: nSteps (0..64)
  root: vec4f,              // xyz: road plane anchor (persisted even after actor leaves!), w: breath intensity (0..1)
  mouth: vec4f,             // xyz: mouth pos (m), w: breath phase (0..1)
  trailBB: vec4f,           // x: minX, y: maxX, z: minZ, w: maxZ (tight 4K fast-reject AABB)
  machP0: vec4f,            // xyz: calibrated wall-mount anchor P0 in camera space, w: doorOpen (0..1)
  machTc: vec4f,            // xyz: shifted wall tangent T_c (along wall), w: active (0 or 1)
  machNp: vec4f,            // xyz: shifted wall plane normal N_plane, w: shift_y
  machDim: vec4f,           // x: W_box, y: D_box, z: H_box, w: snowAccum (0..1)
  steps: array<vec4f, 64>,  // xy: boot sole center (x, z), z: yaw (rad), w: snow fill (0=fresh .. 1=filled flush)
  stepMeta: array<vec4f, 64>, // x: side (-1=L, +1=R), y: seed (0..1), z: depthScale, w: press (0..1)
  dronePos: vec4f,          // xyz: flying interceptor CoM in camera space (m), w: Coanda thrust01 (0..1.4)
  droneVel: vec4f,          // xyz: interceptor 3D velocity (m/s), w: airborne wakeActive (0..1)
  droneJet: vec4f,          // xyz: unit Coanda downwash jet direction in camera space, w: effective wingSpan (m)
  garageSill: vec4f,        // xyz: back-alley garage threshold sill center in camera space (m), w: doorOpen (0..1)
  garageOut: vec4f,         // xyz: unit outward alley direction from garage bay, w: interiorLight * env (0..1)
  garageFig: vec4f,         // xyz: silhouetted figure torso center in camera space (m), w: shutterH_m
};
@group(1) @binding(6) var<uniform> actS: ActSceneU;
@group(1) @binding(7) var tAlley: texture_2d<f32>;
struct WashU {
  info: vec4f,              // x: activeCount (0..4), y: cols (24), z: rowsPerTrack (6), w: totalTracks (3)
  roi: array<vec4f, 4>,     // [u0, v0, u1, v1] per active washer
  state: array<vec4f, 4>,   // x: framePos [0..nFrames-1], y: spinBlur (0..1), z: vibU (UV x jitter), w: atlasTrackSlot (0..2, <0 inactive)
  led: array<vec4f, 4>,     // xy: led_uv, z: intensity (0..1.5), w: radius_u
  ledCol: array<vec4f, 4>,  // rgb: LED linear color, w: framesPerTrack (144)
  puddleRoi: vec4f,         // [u0, v0, u1, v1] curb/track water puddle ROI
  puddleState: vec4f,       // x: live wind01, y: waveClock, z: rain01 (forest) or gustStrength, w: active (0=off, 1=curb, 2=forest rain rut)
  forestState: vec4f,       // x: rain01 (0..1.5), y: swayAmp (0..1.5), z: smokeI (0..1.5), w: active (0 or 1)
  chimneyCam: vec4f,        // xyz: chimney flue camera-space pos (m), w: flueRadius_m
  eaveA0: vec4f,            // xyz: front slate eave start (cam m), w: wrapped clock t (s)
  eaveA1: vec4f,            // xyz: front slate eave end (cam m), w: live windSpeed (m/s)
  eaveB0: vec4f,            // xyz: workshop corrugated eave start (cam m), w: dripStrength
  eaveB1: vec4f,            // xyz: workshop corrugated eave end (cam m), w: 0
};
@group(1) @binding(8) var tWashAtlas: texture_2d<f32>;
@group(1) @binding(9) var tWashMask: texture_2d<f32>;
@group(1) @binding(10) var<uniform> wash: WashU;
@group(1) @binding(11) var tPuddleMask: texture_2d<f32>;
@group(1) @binding(12) var tGarSh: texture_depth_2d;
@group(1) @binding(13) var smpGarSh: sampler_comparison;
@group(1) @binding(14) var tPalmRtSh: texture_depth_2d;
@group(1) @binding(15) var tPalmHeadSh: texture_depth_2d;

struct WetTrackU {
  sillG: vec4f,              // xyz: calibrated 3-VP ground origin (garage sill), w: wetTracksActive (0 or 1)
  rgtG: vec4f,               // xyz: unit ground +X, w: trackBounds x0
  fwdG: vec4f,               // xyz: unit ground +Y, w: trackBounds y0
  upG: vec4f,                // xyz: unit ground +Z (normal), w: invSpanX
  info: vec4f,               // x: invSpanY, y: carrierActive, z: honkPulse (0..1), w: simTime
  headPosL: vec4f,           // xyz: live LEFT carrier projector headlamp (cam m), w: headlamp intensity
  headPosR: vec4f,           // xyz: live RIGHT carrier projector headlamp (cam m), w: 1.0
  headDir: vec4f,            // xyz: unit headlamp forward dir (cam), w: puddleRippleCount
  headRight: vec4f,          // xyz: unit vehicle right dir (cam), w: carrierGz (elevation m)
  carrierFoot: vec4f,        // x: gx, y: gy, z: yaw, w: kneel01
  ripples: array<vec4f, 10>, // xy: ripple UV, z: age_s, w: amp
  carrierPose: vec4f,        // x: zBase, y: bodyPitch, z: bodyRoll, w: hasCargo01
  carrierWheels: vec4f,      // x: dzFL, y: dzFR, z: dzRL, w: dzRR (relative to zBase)
  carrierSteer: vec4f,       // x: steerFront, y: steerRear, z: 0, w: 0
};
@group(3) @binding(0) var tWetTracks: texture_2d<f32>;
@group(3) @binding(1) var<uniform> wetU: WetTrackU;
@group(3) @binding(2) var tCarRefl: texture_2d<f32>;

// Exact 02A ground heightfield (matches scene02a_carrier_sim.js sampleGroundH bit-for-bit: +15.5cm curb, 0.72 doorway taper, 4 alley bumpers)
fn sampleCarrierGroundH(gx: f32, gy: f32) -> f32 {
  let dFrontW = (gy - (-25.070 + 0.2343 * gx)) / 1.0271;
  let dRightW = -1.180 - gx;
  var sdCurbW = min(dFrontW, dRightW);
  if (dFrontW < 0.48 && dRightW < 0.48) {
    sdCurbW = 0.48 - length(vec2f(0.48 - dFrontW, 0.48 - dRightW));
  }
  var h = 0.0;
  if (sdCurbW > -0.03) {
    let curbRamp = smoothstep(-0.025, 0.062, sdCurbW);
    let doorTaper = 1.0 - 0.72 * smoothstep(-24.25, -23.35, gy) * smoothstep(-1.75, -1.15, gx);
    h = 0.155 * curbRamp * doorTaper;
  } else if (gx > 0.72 && gx < 1.42 && gy > -23.55 && gy < -12.10) {
    var bSegs = array<vec4f, 4>(
      vec4f(1.158, -23.36, 1.148, -21.58),
      vec4f(1.132, -21.18, 1.105, -19.00),
      vec4f(1.105, -18.58, 1.072, -16.15),
      vec4f(1.062, -15.72, 1.010, -12.30)
    );
    for (var bi = 0; bi < 4; bi++) {
      let bs = bSegs[bi];
      let bd = bs.zw - bs.xy;
      let blen = max(length(bd), 1e-4);
      let bu = bd / blen;
      let br = vec2f(gx, gy) - bs.xy;
      let bal = dot(br, bu);
      let bac = abs(-br.x * bu.y + br.y * bu.x);
      if (bac < 0.12 && bal > -0.02 && bal < blen + 0.02) {
        let lp = 1.0 - smoothstep(0.038, 0.115, bac);
        let ep = smoothstep(-0.015, 0.065, bal) * smoothstep(blen + 0.015, blen - 0.065, bal);
        h = max(h, 0.108 * lp * ep);
      }
    }
  }
  return h;
}

fn toCarrierLocalPt(dxG: f32, dyG: f32, dzG: f32, cy: f32, sy: f32, cp: f32, sp: f32, cr: f32, sr: f32) -> vec3f {
  let tx =  dxG * cy + dyG * sy;
  let ty = -dxG * sy + dyG * cy;
  let tz =  dzG;
  return vec3f(
    cp * tx - sp * tz,
    sr * sp * tx + cr * ty + sr * cp * tz,
    cr * sp * tx - sr * ty + cr * cp * tz
  );
}

fn rayBoxSoftOcc(O: vec3f, D: vec3f, bMin: vec3f, bMax: vec3f, rArea: f32, distL: f32) -> f32 {
  let c = 0.5 * (bMin + bMax);
  let e = 0.5 * (bMax - bMin);
  let tC = dot(c - O, D);
  if (tC <= -0.15) { return 0.0; }
  let invD = vec3f(
    select(1e6, 1.0 / D.x, abs(D.x) > 1e-5),
    select(1e6, 1.0 / D.y, abs(D.y) > 1e-5),
    select(1e6, 1.0 / D.z, abs(D.z) > 1e-5)
  );
  let t0 = (bMin - O) * invD;
  let t1 = (bMax - O) * invD;
  let tMin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tMax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  let tEval = clamp(0.5 * (tMin + tMax), 0.0, distL);
  var sdSil = 0.0;
  if (tMax > tMin && tMax > 0.0) {
    let uRef = select(vec3f(1.0, 0.0, 0.0), normalize(vec3f(-D.y, D.x, 0.0)), abs(D.x) + abs(D.y) > 1e-4);
    let vRef = cross(D, uRef);
    let perp = (O + D * max(tC, 0.0)) - c;
    let rU = abs(uRef.x) * e.x + abs(uRef.y) * e.y + abs(uRef.z) * e.z;
    let rV = abs(vRef.x) * e.x + abs(vRef.y) * e.y + abs(vRef.z) * e.z;
    let q2 = abs(vec2f(dot(perp, uRef), dot(perp, vRef))) - vec2f(rU, rV);
    let sdPerp = length(max(q2, vec2f(0.0))) + min(max(q2.x, q2.y), 0.0);
    sdSil = min(sdPerp, 0.0) * smoothstep(0.0, 0.06, tMax - max(tMin, 0.0));
  } else {
    let pNear = O + D * tEval;
    sdSil = length(max(abs(pNear - c) - e, vec3f(0.0)));
  }
  let penR = rArea * (max(tC, 0.02) / max(distL, 0.25)) + 0.018;
  return (1.0 - smoothstep(-penR, penR, sdSil)) * smoothstep(-0.08, 0.08, tC);
}

fn rayTireSoftOcc(O: vec3f, D: vec3f, ctr: vec3f, steer: f32, rArea: f32, distL: f32) -> f32 {
  let dC = ctr - O;
  let tC = dot(dC, D);
  if (tC <= -0.10) { return 0.0; }
  let p = (O + D * max(tC, 0.0)) - ctr;
  let cs = cos(steer); let ss = sin(steer);
  let px =  p.x * cs + p.y * ss;
  let py = -p.x * ss + p.y * cs;
  let dXZ = length(vec2f(px, p.z)) - 0.165;
  let dY  = abs(py) - 0.052;
  let sdT = length(max(vec2f(dXZ, dY), vec2f(0.0))) + min(max(dXZ, dY), 0.0);
  let penR = rArea * (max(tC, 0.01) / max(distL, 0.25)) + 0.014;
  return (1.0 - smoothstep(-penR, penR, sdT)) * smoothstep(-0.06, 0.05, tC);
}

fn evalCarrierRayVis(O: vec3f, D: vec3f, rArea: f32, distL: f32, hasCargo: f32, wDz: vec4f, sF: f32, sR: f32) -> f32 {
  var occ = rayBoxSoftOcc(O, D, vec3f(-0.555, -0.305, 0.43), vec3f(0.555, 0.305, 0.70), rArea, distL);
  occ = max(occ, rayBoxSoftOcc(O, D, vec3f(-0.555,  0.200, 0.135), vec3f(0.555,  0.305, 0.43), rArea, distL));
  occ = max(occ, rayBoxSoftOcc(O, D, vec3f(-0.555, -0.305, 0.135), vec3f(0.555, -0.200, 0.43), rArea, distL));
  if (hasCargo > 0.5) {
    occ = max(occ, rayBoxSoftOcc(O, D, vec3f(-0.36, -0.18, 0.095), vec3f(0.36, 0.18, 0.43), rArea, distL) * hasCargo);
  }
  let wx = array<f32, 4>( 0.345,  0.345, -0.345, -0.345);
  let wy = array<f32, 4>( 0.330, -0.330,  0.330, -0.330);
  let wd = array<f32, 4>(wDz.x, wDz.y, wDz.z, wDz.w);
  let ws = array<f32, 4>(sF, sF, sR, sR);
  for (var i = 0; i < 4; i++) {
    occ = max(occ, rayTireSoftOcc(O, D, vec3f(wx[i], wy[i], wd[i] + 0.165), ws[i], rArea, distL));
  }
  return clamp(1.0 - occ, 0.0, 1.0);
}

fn boxHemiAO(p: vec2f, c: vec2f, halfE: vec2f, clearance: f32, maxOcc: f32) -> f32 {
  let h = max(clearance, 0.025);
  let q = abs(p - c) - halfE;
  let sd = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
  let dOut = max(sd, 0.0);
  let rEff = 0.14 + h * 1.35;
  let fall = 1.0 / (1.0 + (dOut * dOut) / (rEff * rEff));
  let hAtt = 1.0 / (1.0 + (h / 0.24) * (h / 0.24));
  return maxOcc * fall * hAtt;
}

fn palmLightProj(wp: vec3f, pLight: vec3f, palmCtr: vec3f) -> vec4f {
  let toCtr = palmCtr - pLight;
  let dCtr = max(length(toCtr), 0.35);
  let shFwd = toCtr / dCtr;
  let upRef = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(shFwd.y) > 0.92);
  let shRight = normalize(cross(upRef, shFwd));
  let shUp = cross(shFwd, shRight);
  let d = wp - pLight;
  let lx = dot(d, shRight);
  let ly = dot(d, shUp);
  let lz = dot(d, shFwd);
  // Tightly frame the 1.08m bounding sphere around the swaying 3D palm (~2mm texel resolution per leaflet!)
  let tanHalf = clamp(1.08 / max(dCtr, 0.45), 0.12, 2.20);
  let fScale = 1.0 / tanHalf;
  let zn = max(0.06, dCtr - 1.18);
  let zf = dCtr + 7.5;
  return vec4f(lx * fScale, ly * fScale, (lz - zn) * (zf / (zf - zn)), lz);
}

// Physically-based 16-tap rotated Vogel-disk contact-hardening PCF shadow from the real swaying 3D palm mesh!
fn samplePalmShadow(tSh: texture_depth_2d, wp: vec3f, N: vec3f, pLight: vec3f, palmCtr: vec3f, lightRad: f32, jit: f32) -> f32 {
  let dSurfP = wp - palmCtr;
  if (dot(dSurfP, dSurfP) > 25.0) { return 1.0; }
  let toCtr = palmCtr - pLight;
  let dCtr = max(length(toCtr), 0.35);
  let shFwd = toCtr / dCtr;
  let dRec = dot(dSurfP, shFwd);
  // Only surfaces behind the palm relative to the light (with small margin for base rim) can receive its shadow
  if (dRec < -0.52) { return 1.0; }
  let toL = pLight - wp;
  let L = normalize(toL + vec3f(0., 0., 1e-5));
  let ndl = max(dot(N, L), 0.0);
  let clip = palmLightProj(wp + N * mix(0.022, 0.008, ndl), pLight, palmCtr);
  if (clip.w <= 0.08) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let suv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inB = (suv.x > 0.006 && suv.x < 0.994 && suv.y > 0.006 && suv.y < 0.994 && ndc.z > 0.0005 && ndc.z < 0.9995);
  let uvC = clamp(suv, vec2f(0.004), vec2f(0.996));
  let zRef = clamp(ndc.z - mix(0.0014, 0.00045, ndl), 0.00005, 0.99995);
  // Physical penumbra radius widens linearly with receiver distance behind palm & emitter radius (contact-hardening!)
  let tanHalf = clamp(1.08 / max(dCtr, 0.45), 0.12, 2.20);
  let worldW = max(2.0 * clip.w * tanHalf, 0.30);
  let penM = lightRad * (max(dRec, 0.0) + 0.05) / max(dCtr, 0.45);
  let radUv = clamp(penM / worldW, 1.35 / 1024.0, 15.0 / 1024.0);
  let ang0 = jit * 6.2831853;
  var vis = 0.0;
  for (var i = 0; i < 24; i++) {
    let fi = f32(i);
    let r = sqrt((fi + 0.5) / 24.0) * radUv;
    let th = fi * 2.39996323 + ang0;
    let off = vec2f(cos(th), sin(th)) * r;
    vis += textureSampleCompareLevel(tSh, smpGarSh, clamp(uvC + off, vec2f(0.002), vec2f(0.998)), zRef);
  }
  vis *= (1.0 / 24.0);
  // Smoothly blend at the outer 2% shadow frustum border so zero box boundary ever appears
  let edgeF = smoothstep(0.006, 0.030, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
  return select(1.0, mix(1.0, vis, edgeF), inB);
}

fn samplePalmRtShadow(wp: vec3f, N: vec3f, jit: f32) -> f32 {
  if (actS.root.w >= -0.01 || rt.extra.x < 0.5 || rt.pos.w <= 0.001) { return 1.0; }
  let palmCtr = actS.root.xyz + vec3f(0.0, 0.56, 0.0);
  let vis = samplePalmShadow(tPalmRtSh, wp, N, rt.pos.xyz, palmCtr, max(rt.color.w, 0.05), jit);
  // Subtle ~4% chlorophyll diffuse transmission through thin palm fronds (solid pot core stays near-0, GI fills shadow!)
  return mix(1.0, vis, clamp(-actS.root.w, 0.0, 1.0));
}

fn samplePalmHeadShadow(wp: vec3f, N: vec3f, jit: f32) -> f32 {
  if (actS.root.w >= -0.01 || s.head.w <= 0.002) { return 1.0; }
  let palmCtr = actS.root.xyz + vec3f(0.0, 0.56, 0.0);
  // Real car has dual headlamps (~1.5m apart) -> ~0.85m effective emitter radius produces a natural ~3cm soft penumbra at 0.62m wall gap!
  let vis = samplePalmShadow(tPalmHeadSh, wp, N, s.head.xyz, palmCtr, 0.85, jit);
  // Preserve ~14% indirect warm headlight bounce off the lit concrete sidewalk & surrounding stucco wall inside the shadow umbra
  let visSoft = mix(0.14, 1.0, vis);
  return mix(1.0, visSoft, clamp(-actS.root.w, 0.0, 1.0));
}

fn garageProj(wp: vec3f, sillG: vec3f, outG: vec3f) -> vec4f {
  let upG = normalize(vec3f(0.002520, 0.984122, -0.177478));
  let pLight = sillG - outG * 2.65 + upG * 2.52;
  let shFwd = normalize(outG * 0.90 - upG * 0.44);
  let shRight = normalize(cross(upG, shFwd));
  let shUp = cross(shFwd, shRight);
  let d = wp - pLight;
  let lx = dot(d, shRight);
  let ly = dot(d, shUp);
  let lz = dot(d, shFwd);
  let fScale = 0.72;
  let zn = 0.35;
  let zf = 16.0;
  return vec4f(lx * fScale, ly * fScale, (lz - zn) * (zf / (zf - zn)), lz);
}

fn sampleGarageShadow(wp: vec3f, N: vec3f, sillG: vec3f, outG: vec3f) -> f32 {
  let clip = garageProj(wp + N * 0.022, sillG, outG);
  if (clip.w <= 0.36) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let suv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inB = (suv.x > 0.005 && suv.x < 0.995 && suv.y > 0.005 && suv.y < 0.995 && ndc.z > 0.001 && ndc.z < 0.999);
  let uvC = clamp(suv, vec2f(0.003), vec2f(0.997));
  let zRef = clamp(ndc.z - 0.00055, 0.0001, 0.9999);
  // Soft 9-tap fluorescent shop-tube PCF (crisp near boots/tires, softly widening penumbra down the wet apron!)
  let rad = 3.0 / 1024.0;
  var vis = textureSampleCompareLevel(tGarSh, smpGarSh, uvC, zRef) * 0.24;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f( rad,  0.0), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f(-rad,  0.0), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f( 0.0,  rad), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f( 0.0, -rad), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f( rad,  rad) * 0.78, zRef) * 0.08;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f(-rad,  rad) * 0.78, zRef) * 0.08;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f( rad, -rad) * 0.78, zRef) * 0.08;
  vis += textureSampleCompareLevel(tGarSh, smpGarSh, uvC + vec2f(-rad, -rad) * 0.78, zRef) * 0.08;
  return select(1.0, vis, inB);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
  let h = clamp(.5 + .5 * (b - a) / k, 0., 1.);
  return mix(b, a, h) - k * h * (1. - h);
}

// Physically-based 3D winter-boot snow depression heightfield (in metres) with compact true-to-life sole length
// (clean undisturbed snow gap between steps!), asymmetric wind-drift infill, diffusive rim rounding, and powdery snow collar.
// Returns vec2f(cavH, rimH) so overlapping footsteps union cavities cleanly while preserving displaced snow berms.
fn bootSnowLayers(lx: f32, lz: f32, side: f32, fill: f32, seed: f32, windLocal: vec2f, depthScale: f32) -> vec2f {
  let mx = lx * side; // +mx = outer lateral edge, -mx = medial inner arch
  // Compact true EU-39 winter boot sole SDF (~23 cm long x ~15 cm wide with snow-wall crumble):
  // Leaves ~22 cm of clean undisturbed bright snow between consecutive strides so every print reads individually!
  let rXFore = .074 * (1. - .16 * smoothstep(.035, .115, lz));
  let dFore = (length(vec2f((mx - .006) / rXFore, (lz - .044) / .068)) - 1.) * .066;
  let qh = abs(vec2f(mx + .002, lz + .072)) - vec2f(.030, .020);
  let dHeel = length(max(qh, vec2f(0.))) + min(max(qh.x, qh.y), 0.) - .026;
  let dMid = (length(vec2f((mx - .010) / .048, (lz + .014) / .042)) - 1.) * .044;
  var sd = smin(smin(dFore, dHeel, .022), dMid, .024);
  // Subtle organic snow-crumb edge irregularity so every footprint looks hand-stepped in fresh snow
  let crumb = vn(vec3f(lx * 18. + seed * 37.1, lz * 18. - seed * 19.4, seed * 11.3));
  sd += (crumb - .5) * .015;

  // Asymmetric wind-drifted snow infill: snow saltates over the upwind lip (windProj < 0) first,
  // forming a natural powdery wedge modulated by irregular drifting snow clumps.
  let windProj = dot(vec2f(lx, lz), windLocal);
  let clump = vn(vec3f(lx * 9.5 + seed * 23.7, lz * 9.5 - seed * 13.1, fill * 1.15));
  let driftBias = (-windProj * 3.4 + (clump - .5) * .56) * fill * (1. - fill * .38);
  let localFill = clamp(fill * 1.03 + driftBias, 0., 1.);

  // Diffusive curvature relaxation: soft natural winter snow wall (never a razor-sharp 1-px black hyphen at 29 m grazing angle!)
  let wallW = mix(.042, .086, pow(fill, .78));
  let sdSlump = sd + fill * .024;
  let cavMask = 1. - smoothstep(-wallW, wallW * .75, sdSlump);

  // Deeper heel strike & forefoot push-off with subtly raised arch bridge
  let archMod = 1. - .22 * exp(-pow((lz + .016) / .034, 2.));
  let cavAmp = pow(1. - localFill, 1.32) * depthScale;
  let cavH = -(0.042 * archMod * cavMask) * cavAmp;

  // Displaced powdery snow collar pushed just outside the sole perimeter, eroding faster under wind
  let rimBand = exp(-pow((sd - .034) / .036, 2.));
  let toePush = .74 + .52 * smoothstep(.00, .11, lz);
  let rimH = .014 * pow(1. - fill, 1.75) * rimBand * toePush * (.70 + .60 * clump) * depthScale;
  return vec2f(cavH, rimH);
}

// Evaluate combined 3D snow heightfield at world XZ across all stamped footsteps (fast AABB reject per step).
fn evalSnowField(xz: vec2f, nSt: u32, windDir: vec2f) -> vec2f {
  var hCav = 0.;
  var hRim = 0.;
  for (var si = 0u; si < nSt; si++) {
    let st = actS.steps[si];
    let dv = xz - st.xy;
    if (abs(dv.x) < .26 && abs(dv.y) < .26 && st.w < .995) {
      let mt = actS.stepMeta[si];
      if (mt.w > .002) {
        let cy = cos(st.z); let sy = sin(st.z);
        let lx = dv.x * cy - dv.y * sy;
        let lz = dv.x * sy + dv.y * cy;
        let wLoc = vec2f(windDir.x * cy - windDir.y * sy, windDir.x * sy + windDir.y * cy);
        let lr = bootSnowLayers(lx, lz, mt.x, st.w, mt.y, wLoc, mt.z * mt.w);
        hCav = min(hCav, lr.x);
        hRim = max(hRim, lr.y);
      }
    }
  }
  return vec2f(hCav + hRim, max(-hCav, 0.));
}
fn light(t: texture_2d<f32>, uv: vec2f, lod: f32) -> vec3f { let l = select(0., max(0., lod + log2(f32(textureDimensions(t).x) * 2. / u.img.x)), lod > 0.); let c = textureSampleLevel(t, smp, uv, l).rgb; return c * c; }   // stored as sqrt; blur levels are counted on a layer half the plate's width, whatever size the layer is

// The fog as a thing in the street's space. Its density is noise in metres (banks of 8 m, 4 m and 2 m, flattened as
// fog layers are), carried by the wind, each scale at its own pace so the pattern shears instead of sliding as one sheet.
// The noise repeats every 512 m, so the wind's travel can be wrapped there without a seam.
fn h31(p: vec3f) -> f32 { var q = fract(p * vec3f(.1031, .1030, .0973)); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn pvn(p: vec3f, per: f32) -> f32 {
  let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f);
  let a = i - per * floor(i / per); let b = (a + 1.) - per * floor((a + 1.) / per);
  return mix(mix(mix(h31(a), h31(vec3f(b.x, a.y, a.z)), f.x), mix(h31(vec3f(a.x, b.y, a.z)), h31(vec3f(b.x, b.y, a.z)), f.x), f.y),
             mix(mix(h31(vec3f(a.x, a.y, b.z)), h31(vec3f(b.x, a.y, b.z)), f.x), mix(h31(vec3f(a.x, b.y, b.z)), h31(b), f.x), f.y), f.z);
}
// How much thicker (+) or thinner (-) than its average the fog is at a point, about -0.7 .. 0.7.
// The wind's simulated flow bends the pattern: where the air is slowed or turned (walls, corners, wakes) the fog is
// looked up a few metres upstream of where the open-air wind would have brought it from.
fn thick(p0: vec3f) -> f32 {
  let w = textureSampleLevel(tWind, smp, (p0 - s.worg.xyz) / s.wext.xyz, 0.);
  var p = p0 - ((w.rgb - .5) * 4. - s.wind.xyz / max(length(s.wind.xyz), 1e-4)) * 5.;
  var dMod = 0.;
  if (actS.droneVel.w > .001) {
    let rel = p0 - actS.dronePos.xyz;
    let d2 = dot(rel, rel);
    if (d2 < 56.25) {
      let winS = smoothstep(7.4, 3.2, sqrt(d2));
      let jet = actS.droneJet.xyz;
      let ax = dot(rel, jet);
      let thr = actS.dronePos.w * actS.droneVel.w * winS;
      if (ax > -1.4 && ax < 6.8 && thr > .001) {
        let radV = rel - jet * ax;
        let r = length(radV);
        let rJet = .44 + max(ax, 0.) * .38;
        let envA = smoothstep(-1.3, .15, ax) * smoothstep(6.6, 3.8, ax) * exp(-max(ax, 0.) * .28);
        let envR = exp(-(r * r) / max(rJet * rJet * 1.8, .18));
        let radDir = radV / max(r, 1e-4);
        let swirlDir = cross(jet, radDir);
        p -= (jet * 2.10 + swirlDir * 1.45 + radDir * .75 * smoothstep(.2, 2.2, ax)) * thr * envA * envR;
        let coreW = exp(-(r * r) / max(rJet * rJet * .50, .09));
        let ringW = exp(-pow((r - rJet * 1.05) / max(rJet * .55, .16), 2.));
        dMod += thr * envA * (ringW * .95 - coreW * .48);
      }
      // Airframe slipstream displacement in fog (strictly zeroed at outer window boundary!)
      p -= actS.droneVel.xyz * (.45 * actS.droneVel.w * winS * exp(-d2 * .26));
    }
  }
  let q = p * vec3f(1., 2., 1.) / 8.;
  let n = .5 * pvn(q - s.fog0.xyz / 8., 64.) + .3 * pvn(q * 2. - s.fog1.xyz / 4., 128.) + .2 * pvn(q * 4. - s.fog2.xyz / 2., 256.);
  return (n - .5) * 2.6 + dMod;
}
// What the changing part of the fog between the lens and a surface zs metres deep does to that pixel. The plate holds
// the average fog; this adds only the difference: more or less of what is behind gets through, and the lamps' light
// scattered toward the lens along the way rises and falls as banks pass through it.
fn lampAir(dn: vec3f, tmax: f32, L: vec4f, K: vec4f, n: i32, j: f32) -> vec3f {
  let dry = u.camGrade.z;
  let t0 = dot(L.xyz, dn); let D = max(length(L.xyz - dn * t0), mix(.3, 1.35, dry));
  let a0 = atan2(.5 - t0, D); let a1 = atan2(tmax - t0, D);          // samples evenly spread in angle seen from the lamp: most fall near it
  var sum = 0.;
  for (var i = 0; i < n; i++) {
    let t = t0 + D * tan(mix(a0, a1, (f32(i) + j) / f32(n))); let p = dn * t; let d = L.xyz - p; let r = length(d);
    let c = dot(d, p) / max(r * t, 1e-4); let g = .75; let fwd = (1. - g * g) / pow(1. + g * g - 2. * g * c, 1.5);
    let tp = thick(p);
    // Dry night plates (dry=1) have no heavy baked fog halo to subtract: clamp negative deltas to 0 so
    // thin-air pockets can never subtract warm orange kW/kF from dry stucco or white signs (preventing blue/cyan burn).
    let th = mix(tp, max(tp, 0.) * .22, dry);
    sum += th * min(fwd, 9.) * exp(-s.cam.w * (r + t));
  }
  return K.rgb * L.w * s.lens.w * sum * (a1 - a0) / (D * f32(n));    // lens.w here: scattering strength per metre, fitted to the plate's own glow
}
// Mean (baseline) volumetric lamp-in-fog foreground airlight between lens and a 3D actor at depth tmax.
// The photographed street already holds this mean veil in light_wall.jpg/light_far.jpg; a 3D actor needs it explicitly
// so the intervening 27-33m of lantern-lit snowy fog sits IN FRONT of dark clothing and dims live when lamps flicker/drop.
fn lampAirMean(dn: vec3f, tmax: f32, L: vec4f, K: vec4f, n: i32, j: f32) -> vec3f {
  if (L.w <= .001) { return vec3f(0.); }
  let t0 = dot(L.xyz, dn); let D = max(length(L.xyz - dn * t0), .3);
  let a0 = atan2(.5 - t0, D); let a1 = atan2(tmax - t0, D);
  var sum = 0.;
  for (var i = 0; i < n; i++) {
    let t = t0 + D * tan(mix(a0, a1, (f32(i) + j) / f32(n))); let p = dn * t; let d = L.xyz - p; let r = length(d);
    let c = dot(d, p) / max(r * t, 1e-4); let g = .75; let fwd = (1. - g * g) / pow(1. + g * g - 2. * g * c, 1.5);
    sum += min(fwd, 9.) * exp(-s.cam.w * (r + t));
  }
  return K.rgb * L.w * s.lens.w * sum * (a1 - a0) / (D * f32(n));
}
// The large banks alone (32 m and 16 m): what changes how far one can see. The ray is sampled far more coarsely than the fine
// scales vary, and their sum along a long ray is nothing anyway.
fn bank(p0: vec3f) -> f32 { let q = p0 * vec3f(1., 2., 1.); return (.6 * pvn((q - s.fog0.xyz) / 32., 16.) + .4 * pvn((q - s.fog1.xyz) / 16., 32.) - .5) * 3.; }
fn hg(c: f32, g: f32) -> f32 { return (1. - g * g) / pow(1. + g * g - 2. * g * c, 1.5); }
// Exact dipped-beam angular profile shared with SNOW, stages/event_headlights.py, and stages/air.py.
// Optional multiple-scattering spread (0 in nominal/clear air, >0 in dense fog/snow) widens core & softens cutoff.
fn beamShapeEx(v: vec3f, spread: f32) -> f32 {
  let f = s.headDir.xyz; let fw = dot(v, f); if (fw <= .02) { return 0.; }
  let rgt = normalize(vec3f(f.z, 0., -f.x));
  let upB = cross(f, rgt);
  let az = degrees(atan2(dot(v, rgt), fw)); let el = degrees(atan2(dot(v, upB), fw));
  let wMul = 1. + spread * .85;
  let cutLo = -1.5 - spread * 3.5;
  let cutHi = .5 + spread * 4.5;
  let below = 1. - smoothstep(cutLo, cutHi, el + .6);
  let eH = (el + 2.5) / (4. * wMul); let aH = az / (18. * wMul);
  let eF = (el + 2.5) / (14. * wMul); let aF = az / (38. * wMul);
  let eS = el / (25. * wMul); let aS = az / (45. * wMul);
  let hot = exp(-(eH * eH + aH * aH));
  let fore = .22 * exp(-(eF * eF + aF * aF));
  let stray = (.05 + .07 * spread) * exp(-(eS * eS + aS * aS));
  return stray + below * (hot + fore);
}
fn beamShape(v: vec3f) -> f32 { return beamShapeEx(v, 0.); }

// Volumetric car headlights in 3D fog & falling snow:
//   - Dynamically couples to live air density (u.fog) AND snowfall rate (u.snow), staying active even in clear-air snow (fog=0, snow>0).
//   - Models two physical scattering media: fine fog droplets (strong Mie forward lobe) + unresolved snow crystals (broader side/back-scatter & gust shimmer).
//   - Broadens dipped-beam cutoff via multiple scattering as density rises, applies Beer-Lambert extinction, stops at wall depth tmax,
//     and carves a live volumetric shadow shaft behind any walking 3D actor (actS.root).
fn headAir(dn: vec3f, tmax: f32, j: f32) -> vec3f {
  if (s.head.w <= .001 || dn.y > .48) { return vec3f(0.); }
  let isWet = 1. - clamp(u.camGrade.z, 0., 1.);
  let fogLvl = clamp(u.fog, 0., 2.5);
  let snowLvl = clamp(u.snow / .4, 0., 4.0) * isWet;
  // Tiny residual aerosol floor (~0.06) in clear dry air; piecewise snowScat knee above particle-cap blizzard snow so resolved streaks stay crisp
  let fogScat = mix(.06 + .94 * fogLvl, 1.0, 1. - isWet);
  let snowScat = .72 * min(snowLvl, 1.) + .40 * max(snowLvl - 1., 0.);
  if (fogScat + snowScat <= .01) { return vec3f(0.); }

  let L = s.head.xyz;
  let tEnd = min(tmax, 52.);
  let t0 = dot(L, dn); let D = max(length(L - dn * t0), .5);
  let a0 = atan2(.8 - t0, D); let a1 = atan2(tEnd - t0, D);
  let densExcess = clamp(.45 * max(fogLvl - 1., 0.) + .30 * max(snowLvl - 1., 0.), 0., 1.2) * isWet;
  let spread = clamp(.28 * max(fogLvl - 1., 0.) + .22 * max(snowLvl - 1., 0.), 0., .72) * isWet;
  // Similarity-reduced multiple-scattering transport extinction: single-scatter extinction dims the wall highlight (evLight),
  // while multi-scattered volumetric glow in thick fog/blizzard decays more slowly so the bright near/mid-field beam reads!
  let sigBase = s.cam.w * mix(1., clamp(.48 + .52 * fogLvl + .18 * snowLvl, .30, 1.85), isWet);
  let sigEff = sigBase * mix(1., .56, clamp(densExcess, 0., 1.));
  let hasActorOcc = (actS.footL.w > .05) && (actS.root.w >= -.01);
  let actBase = actS.root.xyz;

  let n = 10;
  var sumFog = 0.;
  var sumSnow = 0.;
  for (var i = 0; i < n; i++) {
    let t = t0 + D * tan(mix(a0, a1, (f32(i) + j) / f32(n)));
    let p = dn * t;
    let toP = p - L;
    let r = length(toP);
    let v = toP / max(r, 1e-4);
    let sh = beamShapeEx(v, spread);
    if (sh > .006) {
      // Live 3D volumetric shadow wedge cast by walking actor through the bright beam cone
      var occ = 1.;
      if (hasActorOcc && r > 1.0) {
        let toAct = actBase - L;
        let along = dot(toAct, v);
        if (along > .5 && along < r - .25) {
          let qA = (L + v * along) - actBase;
          let dy = qA.y - .82;
          let dRad = length(vec2f(length(qA.xz), max(abs(dy) - .68, 0.)));
          occ = mix(.18, 1., smoothstep(.16, .42, dRad));
        }
      }
      let c = -dot(v, dn);
      let att = exp(-sigEff * (r + t)) * occ;
      if (fogScat > .01) {
        // Fog droplet phase: forward Mie peak + retro/glory backscatter + multiple-scattering isotropic lift in thick fog
        let phaseF = min(.66 * hg(c, .70) + .34 * hg(c, -.38), 9.) + .45 * densExcess;
        let q = p * vec3f(1., 2., 1.) / 8.;
        let fD = (pvn(q - s.fog0.xyz / 8., 64.) - .5) * 2.2;
        let densF = max(.10, 1. + .75 * fD);
        sumFog += sh * densF * phaseF * att;
      }
      if (snowScat > .01) {
        // Ice-crystal phase: strong backscatter ("whitewall" headlight glare in falling snow) + blowing gust wisps
        let phaseS = min(.42 * hg(c, .48) + .58 * hg(c, -.32), 7.5);
        let qS = p * vec3f(1., 1.4, 1.) / 4.;
        let sD = (pvn(qS - s.fog1.xyz / 4., 128.) - .5) * 1.9;
        let densS = max(.22, 1. + .65 * sD);
        sumSnow += sh * densS * phaseS * att;
      }
    }
  }
  // Smooth vertical horizon fade (no hard dn.y cutoff!) and dry-air coastal night calibration
  let topFade = smoothstep(.46, .18, dn.y);
  let hScale = mix(3.85, .42, u.camGrade.z);
  let normFactor = s.head.w * s.lens.w * hScale * topFade * (a1 - a0) / (D * f32(n));
  let snowTint = mix(s.kH.rgb, vec3f(1.00, 1.02, 1.08) * dot(s.kH.rgb, vec3f(.2126, .7152, .0722)), .36);
  return (s.kH.rgb * (sumFog * fogScat) + snowTint * (sumSnow * snowScat)) * normFactor;
}
// Real-time volumetric dusk fog disturbance around the flying interceptor: Coanda downwash clears a subtle fast core
// directly under the thrusters while rolling surrounding winter mist & ground-skimming snow-haze into backlit swirling
// vortex filaments and a trailing aerodynamic wake! Zero cost when drone is docked/inactive or outside the ray's cone.
fn droneFogAir(dn: vec3f, tmax: f32, air: vec3f, j: f32) -> vec4f {
  let wakeOn = actS.droneVel.w;
  let ledOn = s.droneLed.w;
  if (wakeOn <= .001 && ledOn <= .001) { return vec4f(0.); }
  let dp = select(s.droneLed.xyz, actS.dronePos.xyz, wakeOn > .001);
  let dv = actS.droneVel.xyz;
  let dj = actS.droneJet.xyz;
  let thr = actS.dronePos.w * wakeOn;
  let vSpd = length(dv);
  // Exact ray-sphere bounds with C2 window fading to strictly 0 well inside radius (ZERO hard boundary arc!)
  let R_BND = 6.5;
  let pCtr = dp + dj * (1.55 * wakeOn) - dv * .18;
  let tC = dot(pCtr, dn);
  if (tC < .5 || tC - R_BND > tmax) { return vec4f(0.); }
  let dPerp = length(pCtr - dn * max(tC, 0.));
  if (dPerp >= R_BND) { return vec4f(0.); }

  let halfChord = sqrt(max(0., R_BND * R_BND - dPerp * dPerp));
  let t0 = max(.5, tC - halfChord);
  let t1 = min(tmax, tC + halfChord);
  if (t1 <= t0 + .05) { return vec4f(0.); }
  let n = 10;
  let stepLen = (t1 - t0) / f32(n);
  var wispAcc = vec3f(0.);
  var clearAcc = 0.;
  let vDir = dv / max(vSpd, 1e-4);

  for (var i = 0; i < n; i++) {
    let t = t0 + (f32(i) + j) * stepLen;
    let p = dn * t;
    let sphWin = smoothstep(R_BND - .3, R_BND * .42, length(p - pCtr));
    if (sphWin <= .001) { continue; }
    let rel = p - dp;
    var densWisp = 0.;
    var densClear = 0.;

    // 1. Coanda thruster downwash plume: subtle central core clearing + swirling outer vortex shear collar!
    let ax = dot(rel, dj);
    if (wakeOn > .001 && ax > -.65 && ax < 6.0 && thr > .02) {
      let radV = rel - dj * ax;
      let r = length(radV);
      let rJet = .38 + max(ax, 0.) * .38;
      let envA = smoothstep(-.60, .18, ax) * smoothstep(5.9, 3.4, ax) * exp(-max(ax, 0.) * .28);
      let radDir = radV / max(r, 1e-4);
      let swirlDir = cross(dj, radDir);
      // Animated curled 3D mist filaments advected downward along the Coanda jet and spun tangentially!
      let qSwirl = (p - dj * (u.t * 3.4) - swirlDir * (u.t * 1.6)) * .92;
      let fN = .6 * pvn(qSwirl, 64.) + .4 * pvn(qSwirl * 2.1 + 3.7, 128.);
      let filament = smoothstep(.30, .78, fN);
      let ring = exp(-pow((r - rJet * 1.05) / max(rJet * .56, .16), 2.));
      let core = exp(-(r * r) / max(rJet * rJet * .46, .08));
      let gBoost = 1. + .95 * smoothstep(1.0, 2.6, ax);
      densWisp += thr * envA * (ring * 1.0 + core * .16) * filament * gBoost * .145 * sphWin;
      densClear += thr * envA * core * .068 * sphWin;
    }

    // 2. Trailing aerodynamic wingtip wake behind the moving airframe (visible during drop, glide & roof climb!)
    if (wakeOn > .001 && vSpd > .35) {
      let back = dot(-rel, vDir);
      if (back > -.35 && back < 4.8) {
        let wRadV = rel + vDir * back;
        let wr = length(wRadV);
        let rW = .32 + max(back, 0.) * .24;
        let wEnv = smoothstep(-.30, .25, back) * smoothstep(4.7, 2.6, back) * exp(-max(back, 0.) * .42) * exp(-(wr * wr) / max(rW * rW, .10));
        let qW = (p - dv * .28 + vec3f(0., -u.t * .6, 0.)) * 1.15;
        let wN = smoothstep(.34, .80, pvn(qW, 64.));
        densWisp += min(vSpd / 5.0, 1.3) * wakeOn * wEnv * wN * .105 * sphWin;
      }
    }

    let extT = exp(-s.cam.w * t);
    if (densWisp > 1e-5) {
      // Physically illuminate churned mist wisps by dusk sky air + live wall lantern + far lamps + headlights!
      var rad = air * 1.18;
      if (s.lampW.w > .001) {
        let dW = s.lampW.xyz - p; let rW = length(dW);
        let cW = dot(dW, p) / max(rW * t, 1e-4);
        rad += s.kW.rgb * s.lampW.w * min(hg(cW, .62), 5.) * exp(-s.cam.w * rW) / (rW * rW + 1.25) * 1.45;
      }
      if (s.lampF.w > .001) {
        let dF = s.lampF.xyz - p; let rF = length(dF);
        let cF = dot(dF, p) / max(rF * t, 1e-4);
        rad += s.kF.rgb * s.lampF.w * min(hg(cF, .62), 5.) * exp(-s.cam.w * rF) / (rF * rF + 1.25) * 1.15;
      }
      if (s.head.w > .001) {
        let dH = p - s.head.xyz; let rH = length(dH);
        let shH = beamShape(dH / max(rH, 1e-4));
        if (shH > .01) {
          rad += s.kH.rgb * s.head.w * shH * exp(-s.cam.w * rH) / (rH * rH + .8) * 1.9;
        }
      }
      wispAcc += rad * densWisp * stepLen * extT;
    }
    // 3. Subtle crimson tint only inside the drone's own churned Coanda downwash mist (smoothly weighted, zero noise!)
    if (ledOn > .001 && densWisp > 1e-5) {
      let dL = s.droneLed.xyz - p;
      let r2L = dot(dL, dL) + .12;
      if (r2L < 1.69) {
        let winL = smoothstep(1.3, .28, sqrt(r2L));
        wispAcc += vec3f(.12, .0035, .0010) * ledOn * densWisp * winL / r2L * stepLen * extT;
      }
    }
    clearAcc += densClear * stepLen;
  }
  // Exact closed-form analytical volumetric Mie fog halo around the 635 nm crimson micro-LED (ZERO ray-march grain!)
  // Gated by bayClear so ZERO fog glow ever leaks through the opaque sealed steel walls of wall_hangar while docked!
  let bayClear = smoothstep(-4.42, -4.16, s.droneLed.x);
  if (ledOn > .001 && bayClear > .001 && u.fog > .001) {
    let Lp = s.droneLed.xyz;
    let tL = dot(Lp, dn);
    if (tL > .5 && tL < tmax + 1.2) {
      let dPerp2 = max(0., dot(Lp, Lp) - tL * tL);
      if (dPerp2 < 1.44) {
        let dPerp = sqrt(dPerp2);
        let a2 = .018;
        let D = sqrt(dPerp2 + a2);
        let tMaxCl = min(tmax, tL + 1.2);
        let tMinCl = max(.5, tL - 1.2);
        if (tMaxCl > tMinCl) {
          let intR = (atan((tMaxCl - tL) / D) - atan((tMinCl - tL) / D)) / D;
          let winR = smoothstep(1.2, .16, dPerp);
          let pCl = dn * clamp(tL, .5, tmax);
          let hemiF = .28 + .72 * smoothstep(-.28, .28, (pCl.y - Lp.y) / max(dPerp, .06));
          let fLoc = max(.25, 1. + .60 * bank(pCl));
          let snowBoost = .65 + .35 * clamp(u.snow / .4, 0., 2.0);
          let extL = exp(-s.cam.w * clamp(tL, .5, tmax));
          wispAcc += vec3f(.020, .00060, .00018) * ledOn * bayClear * u.fog * fLoc * snowBoost * hemiF * s.cam.w * 28. * intR * winR * extL;
        }
      }
    }
  }
  return vec4f(wispAcc, clamp(clearAcc, 0., .28));
}
fn fogAir(col: vec3f, air: vec3f, uv: vec2f, zs: f32, j: f32) -> vec3f {
  let dir = vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.); let len = length(dir); let dn = dir / len;
  let tmax = min(zs, 90.) * len;
  let isWet = 1. - clamp(u.camGrade.z, 0., 1.);
  var tau = 0.; let n = 8;
  for (var i = 0; i < n; i++) { let t = mix(.5, tmax, (f32(i) + .5) / f32(n)); tau += bank(dn * t) * exp(-.012 * t); }   // far banks count less: more of them average out
  tau *= s.cam.w * (tmax - .5) / f32(n);
  // Excess optical depth when fog slider > 1.0 or heavy blizzard snow > 0.4 thickens air beyond the baked plate baseline
  let extraFog = max(u.fog - 1., 0.) * .85 + max(u.snow / .4 - 1., 0.) * .32;
  tau += extraFog * isWet * s.cam.w * (tmax - .5);
  let dFog = droneFogAir(dn, tmax, air, fract(j + .37));
  tau -= dFog.w;
  // Thicker air than the plate's own (g < 1) mixes the scene toward the air's light. Thinner air (g > 1) gives contrast
  // back; on the dark side that is done as a power of the ratio to the air's light, which agrees with the straight line
  // for small differences but can never go below black (the straight line turned bars and cables against the sky
  // pure black whenever the air cleared).
  let g = clamp(exp(-tau), .28, 1.6); let r = col / max(air, vec3f(1e-5));
  var o = air * select(1. + (r - 1.) * g, pow(max(r, vec3f(1e-4)), vec3f(g)), (r < vec3f(1.)) & vec3<bool>(g > 1.));
  o += lampAir(dn, tmax, s.lampW, s.kW, 12, j) + lampAir(dn, tmax, s.lampF, s.kF, 6, fract(j + .5)) + dFog.rgb;
  return max(o, vec3f(0.));
}
// One key of the event atlas. The frame is kept 1% inside its tile so neighbours do not bleed in.
fn evKey(k: f32, uv: vec2f) -> vec3f { let grid = vec2f(u.evCols, u.evRows); let cell = vec2f(k % u.evCols, floor(k / u.evCols)); let c = textureSampleLevel(tEvent, smp, (cell + clamp(uv, vec2f(.01), vec2f(.99))) / grid, 0.).rgb; return c * c; }
// Camera-space 3D position at uv from the inverse depth map (x right, y up, z forward).
fn posAt(uv: vec2f, near: f32) -> vec3f { let z = s.cam.z / max(near, .006); return vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.) * z; }
// Decode OpenGL-encoded normal from tGbuf into camera space (+x right, +y up, +z forward).
fn decodeN(g: vec3f) -> vec3f {
  let v = vec3f(g.r * 2. - 1., g.g * 2. - 1., -(g.b * 2. - 1.));
  return select(vec3f(0., 0., -1.), normalize(v), dot(v, v) > 1e-6);
}
// Fujii Oren-Nayar rough diffuse reflectance (normalized to 1 at flat normal incidence, strictly 0 at N·L <= 0).
// Physically models rough microfacet retro-reflection when L ≈ V (headlights behind camera) and accurate grazing limb roll-off.
fn orenNayar(N: vec3f, L: vec3f, V: vec3f, rough: f32) -> f32 {
  let ndl = max(dot(N, L), 0.);
  if (ndl <= 0.) { return 0.; }
  let ndv = max(dot(N, V), 1e-4);
  let r2 = rough * rough;
  let A = 1. / (1. + (.5 - 2. / (3. * 3.14159265)) * r2);
  let B = r2 * A;
  let s_on = dot(L, V) - ndl * ndv;
  let t_on = select(1., max(ndl, ndv), s_on > 0.);
  return ndl * (A + B * s_on / max(t_on, 1e-4));
}
// Unified G-buffer PBR relighting for dynamic event lights (headlights, torches, etc.):
//   1. Depth + normal-guided atlas lookup prevents the quarter-res event atlas from spilling halos across depth silhouettes
//      (poles, downpipes, gutters, wall corners) and restores full-resolution surface detail via a scalar luminance ratio.
//   2. Reads the unified 4K G-buffer (tGbuf: RGB = macro+micro normal, A = Toksvig-AA roughness) and modulates the proxy's
//      diffuse irradiance by physically-based Oren-Nayar(N, L, V, rough) / Oren-Nayar(N_proxy, L, V, rough) plus a tiny
//      4% indirect snow/sky bounce floor (so grazing 90° silhouettes roll off cleanly as in real ray tracing), plus a
//      physically scaled GGX microfacet specular lobe tinted by the headlight's chromaticity.
//   3. Returns 0 immediately when u.evI <= 0, leaving the plate 100% untouched at rest.
fn evLight(uv: vec2f, near: f32) -> vec3f {
  if (u.evI <= 0.) { return vec3f(0.); }
  let tile = vec2f(textureDimensions(tEvent)) / vec2f(u.evCols, u.evRows);
  let et = 1. / tile;
  let dt = 1. / vec2f(textureDimensions(tDepth));
  let gbuf = textureSampleLevel(tGbuf, smp, uv, 0.);
  // On scenes with a 4K G-buffer, empty night sky is marked alpha <= 0.01 -> exact zero headlight glare (no rooftop halos!)
  if (gbuf.a <= .01 && textureDimensions(tGbuf).x > 4u) { return vec3f(0.); }
  let hasGbuf = gbuf.a > .01 && near > .006;
  let N = select(vec3f(0., 0., -1.), decodeN(gbuf.rgb), hasGbuf);
  let k = floor(u.evK); let kf = u.evK - k;
  let lod = log2(u.img.x / tile.x) + .6;
  let lw = vec3f(.2126, .7152, .0722);
  let fine = textureSampleLevel(tBase, smp, uv, 0.).rgb;
  let fineL = dot(fine, lw);

  // Separate two distinct edge jobs using exact tDepth texel units (dt ~2.8 px at 4K) vs tEvent texel units (et ~11 px):
  //   1) Depth-ramp repair (ONLY the ~4 px MoGe skirt right on a silhouette): replaces smeared tEvent/tDepth taps
  //      with clean non-ramp neighbours matched strictly by the 4K G-buffer normal N (zero offset band on flat snow!).
  //   2) Depth-gated macro proxy normal Np near silhouettes (within ±31 px = ±11 dt): rejects cross-depth taps so
  //      poles never bleed onto flat snow while round poles average across their own same-depth limbs cleanly.
  let nL1 = textureSampleLevel(tDepth, smp, uv - vec2f(dt.x * 1.5, 0.), 0.).r;
  let nR1 = textureSampleLevel(tDepth, smp, uv + vec2f(dt.x * 1.5, 0.), 0.).r;
  let nU1 = textureSampleLevel(tDepth, smp, uv - vec2f(0., dt.y * 1.5), 0.).r;
  let nD1 = textureSampleLevel(tDepth, smp, uv + vec2f(0., dt.y * 1.5), 0.).r;
  let centerRamp = max(abs(nR1 - nL1), abs(nD1 - nU1));
  let edgeNear = max(max(abs(nL1 - near), abs(nR1 - near)), max(abs(nU1 - near), abs(nD1 - near)));

  let nL2 = textureSampleLevel(tDepth, smp, uv - vec2f(dt.x * 5.0, 0.), 0.).r;
  let nR2 = textureSampleLevel(tDepth, smp, uv + vec2f(dt.x * 5.0, 0.), 0.).r;
  let nL3 = textureSampleLevel(tDepth, smp, uv - vec2f(dt.x * 11.0, 0.), 0.).r;
  let nR3 = textureSampleLevel(tDepth, smp, uv + vec2f(dt.x * 11.0, 0.), 0.).r;
  let nU2 = textureSampleLevel(tDepth, smp, uv - vec2f(0., dt.y * 5.0), 0.).r;
  let nD2 = textureSampleLevel(tDepth, smp, uv + vec2f(0., dt.y * 5.0), 0.).r;
  let edgeWide = max(max(max(abs(nL2 - near), abs(nR2 - near)), max(abs(nL3 - near), abs(nR3 - near))),
                     max(abs(nU2 - near), abs(nD2 - near)));

  // Fast interior path (~94% of 4K pixels): mip 2.6/2.8 radius (~3.5 px) is strictly smaller than the edge guard.
  let lFast = mix(evKey(k, uv), evKey(k + 1., uv), kf) * u.evI;
  let cFast = dot(textureSampleLevel(tBase, smp, uv, min(lod, 2.8)).rgb, lw);
  let npFast = select(vec3f(0., 0., -1.), decodeN(textureSampleLevel(tGbuf, smp, uv, 3.0).rgb), hasGbuf);
  var l = lFast; var coarseL = cFast; var Np = npFast;

  // Job 1: On MoGe's blurry ~4 px depth skirt (where center depth & event_headlights are smeared across the silhouette),
  // step ~1 tEvent texel out to clean non-ramp neighbours matched strictly by 4K G-buffer normal similarity.
  let rampMix = smoothstep(.012, .040, max(centerRamp, edgeNear));
  if (rampMix > .001) {
    var lSum = vec3f(0.); var cSum = 0.; var wSum = 0.;
    let offs = array<vec2f, 7>(
      vec2f(0., 0.),
      vec2f(-et.x * 1.1, 0.), vec2f(et.x * 1.1, 0.),
      vec2f(-et.x * 2.0, 0.), vec2f(et.x * 2.0, 0.),
      vec2f(0., -et.y * 1.2), vec2f(0., et.y * 1.2)
    );
    let cOffs = array<vec2f, 7>(
      vec2f(0., 0.),
      vec2f(-dt.x * 2.5, 0.), vec2f(dt.x * 2.5, 0.),
      vec2f(-dt.x * 5.0, 0.), vec2f(dt.x * 5.0, 0.),
      vec2f(0., -dt.y * 2.5), vec2f(0., dt.y * 2.5)
    );
    for (var t = 0; t < 7; t++) {
      let uvt = clamp(uv + offs[t], vec2f(.002), vec2f(.998));
      let uvc = clamp(uv + cOffs[t], vec2f(.002), vec2f(.998));
      let ntl = textureSampleLevel(tDepth, smp, uvt - vec2f(dt.x * 1.5, 0.), 0.).r;
      let ntr = textureSampleLevel(tDepth, smp, uvt + vec2f(dt.x * 1.5, 0.), 0.).r;
      let ntu = textureSampleLevel(tDepth, smp, uvt - vec2f(0., dt.y * 1.5), 0.).r;
      let ntd = textureSampleLevel(tDepth, smp, uvt + vec2f(0., dt.y * 1.5), 0.).r;
      let tr = max(abs(ntr - ntl), abs(ntd - ntu));
      var w = exp(-tr * 24.) * select(.9, .35, t == 0);
      if (hasGbuf) {
        let gt = textureSampleLevel(tGbuf, smp, uvt, 0.);
        let Nt = decodeN(gt.rgb);
        let dn = max(0., 1. - dot(Nt, N));
        w *= exp(-dn * dn * 12.) * select(.01, 1., gt.a > .01);
      } else {
        let nt = textureSampleLevel(tDepth, smp, uvt, 0.).r;
        let dz = (nt - near) / .035;
        w *= exp(-dz * dz);
      }
      let lt = mix(evKey(k, uvt), evKey(k + 1., uvt), kf);
      let ct = dot(textureSampleLevel(tBase, smp, uvc, 1.8).rgb, lw);
      lSum += lt * w; cSum += ct * w; wSum += w;
    }
    let invW = 1. / max(wSum, 1e-5);
    l = mix(lFast, lSum * invW * u.evI, rampMix);
    coarseL = mix(cFast, cSum * invW, rampMix);
  }

  // Job 2: Depth-gated macro proxy normal Np near silhouettes (taps at ±14 px and ±31 px stay strictly inside
  // the 75-px pole so grazing limbs still average cleanly toward [0,0,-1], while snow outside rejects pole taps).
  let wideMix = smoothstep(.015, .050, max(edgeNear, edgeWide));
  if (hasGbuf && wideMix > .001) {
    var nSum = vec3f(0.);
    let nOffs = array<vec2f, 7>(
      vec2f(0., 0.),
      vec2f(-dt.x * 5.0, 0.), vec2f(dt.x * 5.0, 0.),
      vec2f(-dt.x * 11.0, 0.), vec2f(dt.x * 11.0, 0.),
      vec2f(0., -dt.y * 5.0), vec2f(0., dt.y * 5.0)
    );
    let nDepths = array<f32, 7>(near, nL2, nR2, nL3, nR3, nU2, nD2);
    for (var t = 0; t < 7; t++) {
      let uvt = clamp(uv + nOffs[t], vec2f(.002), vec2f(.998));
      let gt = textureSampleLevel(tGbuf, smp, uvt, 0.);
      let dz = (nDepths[t] - near) / .055;
      let wn = exp(-dz * dz * 1.5) * select(0., 1., gt.a > .01);
      nSum += decodeN(gt.rgb) * wn;
    }
    let npSafe = select(N, normalize(nSum), dot(nSum, nSum) > 1e-5);
    Np = normalize(mix(npFast, npSafe, wideMix));
  }
  let detailGain = clamp((fineL + .012) / (coarseL + .012), .38, 1.65);
  let lTex = l * detailGain;

  // Unified G-buffer diffuse raking-relief + subtle GGX specular (skipped on sky or when no G-buffer is loaded).
  if (!hasGbuf || s.head.w <= 0.) { return lTex; }
  let rough = clamp(gbuf.a, .08, 1.);
  let p = posAt(uv, near);
  let V = normalize(-p);
  let L = normalize(s.head.xyz - p);

  // Physically-based Fujii Oren-Nayar diffuse ratio (direct beam drops to 0 at 90° grazing limb; 4% indirect snow bounce floor).
  let onN = orenNayar(N, L, V, rough) * .96 + .04;
  let onP = orenNayar(Np, L, V, rough) * .96 + .04;
  let ndvRaw = max(dot(N, V), 0.);
  let maxBoost = mix(.95, 1.55, smoothstep(.20, .60, ndvRaw));
  let diffMod = clamp(onN / max(onP, .25), .04, maxBoost);
  let diff = lTex * diffMod;

  // Physically scaled GGX microfacet specular (F0 = 0.04 dielectric, tinted by headlight chromaticity).
  // For coaxial headlights (L ≈ V), H ≈ V so V·H ≈ 1 and N·H → 0 at limbs: physically zero rim glow at 90° edges.
  let H = normalize(L + V);
  let ndh = max(dot(N, H), 0.);
  let ndv = max(ndvRaw, .08);
  let ndls = max(dot(N, L), 0.);
  let vdh = max(dot(V, H), 0.);
  let a = max(rough * rough, .04); let a2 = a * a;
  let dDen = ndh * ndh * (a2 - 1.) + 1.;
  let D = a2 / (3.14159265 * dDen * dDen);
  let F = .04 + .96 * pow(1. - vdh, 5.);
  let kg = (rough + 1.) * (rough + 1.) * .125;
  let G = (ndv / (ndv * (1. - kg) + kg)) * (ndls / (ndls * (1. - kg) + kg));
  let specBrdf = (D * F * G) / max(4. * ndv * ndls, 1e-3);
  let alb = clamp(max(fineL, .025) / .18, .14, 1.);
  let eMag = dot(lTex, lw) / max(alb * max(onP, .25), .10);
  let hTint = s.kH.rgb / max(dot(s.kH.rgb, lw), 1e-4);
  let spec = hTint * eMag * ndls * min(3.14159265 * specBrdf, 2.2) * .48;
  // Real-time 1024x1024 hardware 3D shadow cast by the swaying potted palm onto the stucco wall, door & sidewalk during headlights!
  let jitH = fract(h21(uv * u.res) + u.frame * .61803);
  let palmShH = samplePalmHeadShadow(p, N, jitH);
  // Physical Beer-Lambert path attenuation on wall-reflected headlights as air/snow density deviates from nominal plate (fog=1, snow=0.4)
  let isWetEv = 1. - clamp(u.camGrade.z, 0., 1.);
  let dSigEv = s.cam.w * (.58 * (clamp(u.fog, 0., 2.5) - 1.) + .28 * (clamp(u.snow / .4, 0., 4.0) - 1.)) * isWetEv;
  let pathEv = length(p - s.head.xyz) + length(p);
  let airAttEv = clamp(exp(-dSigEv * pathEv * .65), .32, 1.38);
  return (diff + spec) * palmShH * airAttEv;
}
// Sample one 3D Cycles wet-cloth drum frame from tWashAtlas (gamma 2.0 encoded linear light).
fn sampleWashFrame(trackSlot: f32, fIdxRaw: f32, nF: f32, luv: vec2f) -> vec3f {
  let cols = max(wash.info.y, 1.);
  let rpt = max(wash.info.z, 1.);
  let totRows = max(wash.info.w * rpt, 1.);
  let fIdx = clamp(floor(fIdxRaw + .0001), 0., max(nF - 1., 0.));
  let c = fIdx % cols;
  let r = trackSlot * rpt + floor(fIdx / cols);
  let loc = clamp(luv, vec2f(.007, .0045), vec2f(.993, .9955));
  let auv = vec2f((c + loc.x) / cols, (r + loc.y) / totRows);
  let v = textureSampleLevel(tWashAtlas, smp, auv, 0.).rgb;
  return v * v;
}
// Composite live 3D Cycles XPBD wet-cloth laundry drums inside front-load glass doors + control-panel status LEDs.
fn applyWashers(col0: vec3f, uv: vec2f, ev: vec3f) -> vec3f {
  let cnt = wash.info.x;
  if (cnt < .5 || uv.x < .29 || uv.x > .46 || uv.y < .42 || uv.y > .59) { return col0; }
  var col = col0;
  let nW = min(u32(cnt + .5), 4u);
  let intL = max(u.wallI, 0.);
  let evBoost = dot(ev, vec3f(.2126, .7152, .0722)) * .35;
  for (var i = 0u; i < nW; i++) {
    let st = wash.state[i];
    if (st.w < -.5) { continue; }
    let trackSlot = floor(st.w + .5);
    let nF = max(wash.ledCol[i].w, 1.);
    let r = wash.roi[i];
    let uvSh = vec2f(uv.x - st.z, uv.y);
    if (uvSh.x >= r.x && uvSh.x <= r.z && uvSh.y >= r.y && uvSh.y <= r.w) {
      let luv = (uvSh - r.xy) / max(r.zw - r.xy, vec2f(1e-5));
      let muv = vec2f((f32(i) + clamp(luv.x, .006, .994)) / cnt, clamp(luv.y, .004, .996));
      let mask = textureSampleLevel(tWashMask, smp, muv, 0.);
      let a = mask.a;
      if (a > .003) {
        let fPos = clamp(st.x, 0., max(nF - 1., 0.));
        let f0 = floor(fPos);
        let f1 = min(f0 + 1., max(nF - 1., 0.));
        let frac = fPos - f0;
        var drum = mix(sampleWashFrame(trackSlot, f0, nF, luv), sampleWashFrame(trackSlot, f1, nF, luv), frac);
        if (st.y > .02) {
          let blur = st.y;
          // Shutter-matched 1/30 s drum blur (~1.0 atlas frame span instead of 197 ms multi-garment ghosting)
          let sp = blur * .45;
          let d1 = sampleWashFrame(trackSlot, fPos - sp, nF, luv);
          let d2 = sampleWashFrame(trackSlot, fPos + sp, nF, luv);
          let d3 = sampleWashFrame(trackSlot, fPos - sp * 1.85, nF, luv);
          let d4 = sampleWashFrame(trackSlot, fPos + sp * 1.85, nF, luv);
          let blurred = drum * .30 + (d1 + d2) * .23 + (d3 + d4) * .12;
          drum = mix(drum, blurred, blur);
        }
        let illum = (.035 + .965 * intL) * u.wallTint.rgb + vec3f(evBoost);
        let spec = mask.rgb * mask.rgb * (.055 + .945 * intL);
        let washCol = drum * illum + spec;
        col = mix(col, washCol, a);
      }
    }
    let ld = wash.led[i];
    if (ld.z > .01) {
      let d = (uv - ld.xy) * vec2f(1., u.img.y / u.img.x);
      let rad = max(ld.w, .0002);
      let d2 = dot(d, d) / (rad * rad);
      if (d2 < 14.) {
        let core = exp(-d2 * 1.45);
        let halo = exp(-d2 * .24) * .24;
        let ledVis = .42 + .58 * min(intL, 1.);
        col += wash.ledCol[i].rgb * ld.z * (core + halo) * ledVis;
      }
    }
  }
  return col;
}
// tFix: what the lamp-free picture is short of under the wall lamp (stages/split_lights.py), given back as that lamp dims.
fn lit(uv: vec2f, lod: f32, near: f32) -> vec3f {
  let ev = select(vec3f(0.), evLight(uv, near), lod <= 0.);
  let baseLit = textureSampleLevel(tBase, smp, uv, lod).rgb + light(tWall, uv, lod) * u.wallTint.rgb * u.wallI + light(tFar, uv, lod) * u.farTint.rgb * u.farI + light(tAlley, uv, lod) * u.camGrade.w + light(tFix, uv, lod) * clamp(1. - u.wallI, 0., 1.) + ev;
  return select(baseLit, applyWashers(baseLit, uv, ev), lod <= 0.);
}
// Physically-based wind-driven shallow curb puddle ripples & Scottish muddy forestry track raindrop capillary rings.
//   puddleState.w == 1.0 -> urban curb puddle (02a-night-laundry: calm mirror + subtle cat's-paw breeze shiver)
//   puddleState.w >= 1.5 -> forest track rain rut (03-forest-house: expanding circular capillary raindrop rings + sky facet catchlight)
fn applyPuddle(col0: vec3f, uv: vec2f, near: f32) -> vec3f {
  if (wash.puddleState.w < .5) { return col0; }
  let r = wash.puddleRoi;
  if (uv.x < r.x || uv.x > r.z || uv.y < r.y || uv.y > r.w) { return col0; }
  let luv = (uv - r.xy) / max(r.zw - r.xy, vec2f(1e-5));
  let pm = textureSampleLevel(tPuddleMask, smp, clamp(luv, vec2f(.002), vec2f(.998)), 0.);
  let cov = pm.r;
  let shore = pm.g;
  if (cov < .01) { return col0; }
  let w01 = wash.puddleState.x;
  let isRainRut = wash.puddleState.w >= 1.5;
  let rain01 = select(0., wash.puddleState.z, isRainRut);
  if (!isRainRut && w01 < .004 && wetU.info.y < .5) { return col0; }
  if (isRainRut && w01 < .004 && rain01 < .005) { return col0; }

  let p3 = posAt(uv, near);
  let xz = p3.xz;
  let wHor = vec2f(s.wind.x, s.wind.z);
  let wDir = wHor / max(length(wHor), 1e-4);
  let wPerp = vec2f(-wDir.y, wDir.x);

  // Strong shoreline meniscus damping (surface tension pins water skin to rough mud/asphalt pebbles)
  let dampShore = smoothstep(.08, .55, shore);

  if (isRainRut) {
    // Muddy forestry track standing-water wheel rut: subtle wind shiver + real expanding circular raindrop capillary rings!
    let tR = wash.eaveA0.w;
    var slp = vec2f(0.);
    var ringEnergy = 0.;
    var splashPin = 0.;
    if (rain01 > .005) {
      let rateMul = .55 + .95 * clamp(rain01, 0., 1.6);
      // Two spatial scales of deterministic raindrop impacts on the 3D track water plane (xz in metres)
      let cells = array<f32, 2>(.68, .41);
      let seeds = array<f32, 2>(17.3, 53.7);
      for (var oct = 0; oct < 2; oct++) {
        let cs = cells[oct];
        let baseC = floor(xz / cs);
        for (var dz = -1; dz <= 1; dz++) {
          for (var dx = -1; dx <= 1; dx++) {
            let cid = baseC + vec2f(f32(dx), f32(dz));
            let hA = h21(cid + vec2f(seeds[oct], 3.1));
            let hB = h21(cid * 1.37 + vec2f(9.7, seeds[oct]));
            let per = (.95 + .95 * hA) / rateMul;
            let tLoc = tR + hB * per;
            let cyc = floor(tLoc / per);
            let age = tLoc - cyc * per;
            if (age < .68) {
              // Fresh random drop position within cell per cycle so impacts never repeat in the same spot
              let jx = .16 + .68 * h21(cid + vec2f(cyc * 13.17, seeds[oct]));
              let jz = .16 + .68 * h21(cid + vec2f(seeds[oct], cyc * 29.43));
              let ctr = (cid + vec2f(jx, jz)) * cs;
              let dVec = xz - ctr;
              let distM = length(dVec);
              let rFront = .025 + .46 * age;
              let wBand = .042 + .062 * age;
              let diff = distM - rFront;
              if (abs(diff) < wBand * 2.5 && distM < .44) {
                let env = smoothstep(.0, .035, age) * exp(-age * 3.6) * exp(-(diff * diff) / (wBand * wBand));
                let dir2 = dVec / max(distM, 1e-4);
                let wave = cos(diff * 46.0) * env * select(1.0, .75, oct == 1);
                slp += dir2 * wave;
                ringEnergy += abs(wave);
              }
              // Tiny crisp crown-splash pinpoint at initial impact (age < 55 ms)
              if (age < .055 && distM < .036) {
                splashPin += (1. - age / .055) * exp(-(distM * distM) / .00045);
              }
            }
          }
        }
      }
    }
    // Add gentle wind micro-shiver across open rut water
    let clk = wash.puddleState.y;
    let c0 = dot(xz, wDir);
    let c1 = dot(xz, wPerp);
    let breeze = (cos(c0 * 185. - clk * 7.5) * .55 + cos(c0 * 290. + c1 * 22. - clk * 10.2) * .45) * pow(clamp(w01, 0., 1.), 1.3) * .35;
    let rainW = clamp(rain01, 0., 1.5) * dampShore;
    let duv = vec2f(slp.x * .0020 + breeze * .00025, slp.y * .0030 + breeze * .00055) * dampShore * (.38 + .62 * clamp(rain01, 0., 1.4));
    let uvRef = uv + duv;
    let luvRef = (uvRef - r.xy) / max(r.zw - r.xy, vec2f(1e-5));
    let covRef = select(0., textureSampleLevel(tPuddleMask, smp, clamp(luvRef, vec2f(.002), vec2f(.998)), 0.).r,
                        uvRef.x >= r.x && uvRef.x <= r.z && uvRef.y >= r.y && uvRef.y <= r.w);
    let uvSafe = mix(uv, uvRef, covRef);
    var col = lit(uvSafe, 0., near);
    // Physical Fresnel overcast-sky facet contrast: ring crests tilt toward pale grey sky (+bright), back-slopes toward dark pines (-dark)
    let tiltSky = clamp(slp.y * .78 + slp.x * .28, -1.25, 1.25) * rainW;
    let skyTint = max(s.amb.rgb, vec3f(.10, .11, .12)) * vec3f(1.85, 1.98, 2.10);
    col = max(col * (1. + tiltSky * .38) + skyTint * max(tiltSky, 0.) * .26 + skyTint * clamp(splashPin, 0., 1.) * .52 * rainW, vec3f(0.));
    return mix(col0, col, cov);
  }

  // Localized drifting "cat's-paw" breeze patches: puddle stays calm glass between subtle downwind puffs
  let clk = wash.puddleState.y;
  let c0 = dot(xz, wDir);
  let c1 = dot(xz, wPerp);
  let paw1 = vn(vec3f(c0 * .75 - clk * .42, c1 * .95, clk * .14));
  let paw2 = vn(vec3f(c0 * 1.65 - clk * .68 + 4.3, c1 * 1.85 - 2.1, clk * .24));
  let pawEnv = smoothstep(.34 - .16 * w01, .88 - .18 * w01, .65 * paw1 + .35 * paw2);

  // Single cohesive family of fine capillary ripples (wavelength ~1.6-2.4 cm, nearly perpendicular to wind,
  // gently bowed by local breeze eddies — NO crossing wave grid!)
  let warp = (paw2 - .5) * 1.35 + (paw1 - .5) * .90;
  let ph1 = c0 * 245. + c1 * 14. - clk * 9.5 + warp;
  let ph2 = c0 * 390. - c1 * 18. - clk * 13.8 + warp * 1.4;
  let dhAlong = cos(ph1) * .62 + cos(ph2) * .38;
  let dhCross = (sin(ph1 * .85 + 1.1) * .18 + sin(ph2 * .75) * .12);

  let amp = pow(w01, 1.55) * (.12 + .88 * pawEnv) * dampShore;

  // Live dispersive bow-wave & wheel-splash capillary wave packets when the guided carrier rolls through the puddle!
  var wheelRip = vec2f(0.);
  var wheelGlint = 0.;
  let nRip = i32(wetU.headDir.w + .5);
  if (nRip > 0) {
    for (var ri = 0; ri < 10; ri++) {
      if (ri >= nRip) { break; }
      let rp = wetU.ripples[ri];
      let age = rp.z;
      if (age > 0.01 && age < 2.55 && rp.w > 0.01) {
        let dR = (uv - rp.xy) * vec2f(1.0, 2.35);
        let dist = length(dR);
        let front1 = age * 0.036;
        let front2 = age * 0.024;
        let band1 = exp(-pow((dist - front1) / (0.0085 + age * 0.006), 2.0));
        let band2 = exp(-pow((dist - front2) / (0.0065 + age * 0.0045), 2.0)) * 0.58;
        let fade = exp(-age * 1.15) * rp.w * dampShore;
        let wv = (sin((dist - front1) * 480.0) * band1 + sin((dist - front2) * 680.0) * band2) * fade;
        let dirR = dR / max(dist, 1e-4);
        wheelRip += dirR * wv * 0.0018;
        wheelGlint += abs(wv) * 0.65;
      }
    }
  }

  // Ultra-subtle grazing reflection micro-quiver (~1-2.5 px max in normal breeze, never fracturing the reflection!)
  let duv = vec2f(dhCross * .00028, dhAlong * .00095) * amp + wheelRip;
  let uvRef = uv + duv;
  let luvRef = (uvRef - r.xy) / max(r.zw - r.xy, vec2f(1e-5));
  let covRef = select(0., textureSampleLevel(tPuddleMask, smp, clamp(luvRef, vec2f(.002), vec2f(.998)), 0.).r,
                      uvRef.x >= r.x && uvRef.x <= r.z && uvRef.y >= r.y && uvRef.y <= r.w);
  let uvSafe = mix(uv, uvRef, covRef);
  var col = lit(uvSafe, 0., near);

  // True 3D Planar Mirror Reflection of the 26-part Carrier (body, tires, headlamps, crimson taillights & amber markers)
  // + direct water-mirror GGX headlamp glints, perturbed by live breeze capillary waves & tire bow-wave ripples!
  if (wetU.info.y > .5) {
    let shoreRef = smoothstep(.03, .28, shore);
    let ripMag = length(wheelRip);
    let uvCar0 = uv + vec2f(dhCross * .00065, dhAlong * .0021) * amp + wheelRip * 2.4;
    // Vertically stretched capillary-wave reflection filter (real horizontal ripples elongate reflections vertically!)
    let vSpread = .0015 + .0024 * amp + ripMag * 1.45;
    let offs = array<f32, 5>(-2.0, -1.0, 0.0, 1.0, 2.0);
    let wBody = array<f32, 5>(0.08, 0.22, 0.40, 0.22, 0.08);
    let wGlow = array<f32, 5>(0.16, 0.22, 0.24, 0.22, 0.16);
    var bodyRgb = vec3f(0.0);
    var bodyA = 0.0;
    var emRgb = vec3f(0.0);
    var emPeak = vec3f(0.0);
    for (var ti = 0; ti < 5; ti++) {
      let spUv = clamp(uvCar0 + vec2f(0.0, offs[ti] * vSpread), vec2f(.001), vec2f(.999));
      let sRef = textureSampleLevel(tCarRefl, smp, spUv, 0.0);
      let aTap = clamp(sRef.a, 0.0, 1.0);
      // Separate base body radiance (<= 0.35) from bright HDR emissive lamps (> 0.35: headlamps, red taillights, amber markers)
      let bodyTap = min(sRef.rgb, vec3f(0.35));
      let glowTap = max(sRef.rgb - vec3f(0.24), vec3f(0.0));
      bodyRgb += bodyTap * wBody[ti];
      bodyA   += aTap * wBody[ti];
      emRgb   += glowTap * wGlow[ti];
      emPeak   = max(emPeak, glowTap);
    }
    // Preserve thin 3-px LED strips (taillights, amber markers, headlamps) cleanly under vertical capillary stretch
    let emFinal = emRgb * 0.68 + emPeak * 0.42;
    let Vp = normalize(-p3);
    let Np = normalize(wetU.upG.xyz + vec3f(dhCross * .09, 0.0, dhAlong * .15) * amp + vec3f(wheelRip.x * 18.0, 0.0, wheelRip.y * 18.0));
    let ndvW = max(dot(Np, Vp), .05);
    let Fw = .02 + .98 * pow(1.0 - ndvW, 5.0);
    if (bodyA > .003) {
      let bodyUnpre = bodyRgb / max(bodyA, 1e-4);
      // Dark tires & chassis physically block the underlying bright storefront window reflection in the puddle!
      let occMix = clamp(bodyA * shoreRef * (.78 + .20 * Fw), 0.0, .90);
      col = mix(col, bodyUnpre * (.72 + .38 * Fw), occMix);
    }
    // Shimmering vertically-stretched emissive light reflections (white bi-LED headlamps, crimson taillights, amber markers & honk pulse!)
    let emGain = shoreRef * (.85 + 1.25 * Fw);
    col += (emFinal * emGain) / (vec3f(1.0) + emFinal * emGain * 0.28);

    // Direct water-mirror GGX glints from BOTH front projector headlamps when approaching/aiming across the puddle
    if (wetU.headPosL.w > .01) {
      let flashB = 1.0 + 1.65 * wetU.info.z;
      let beamFwdP = normalize(wetU.headDir.xyz - wetU.upG.xyz * .20);
      let roughP = clamp(.065 + .065 * amp + ripMag * 6.5, .055, .24);
      let a2P = roughP * roughP;
      for (var hi = 0; hi < 2; hi++) {
        let hp = select(wetU.headPosL.xyz, wetU.headPosR.xyz, hi == 1);
        let dP = hp - p3;
        let d2P = dot(dP, dP);
        if (d2P > .06 && d2P < 42.0) {
          let lP = dP / sqrt(d2P);
          let coneP = smoothstep(.16, .58, dot(-lP, beamFwdP));
          if (coneP > .005) {
            let hP = normalize(lP + Vp);
            let ndhP = max(dot(Np, hP), 0.0);
            let denP = ndhP * ndhP * (a2P - 1.0) + 1.0;
            let ggxP = min(a2P / max(3.14159 * denP * denP, 1e-4), 14.0);
            let attP = (wetU.headPosL.w * flashB * coneP) / (d2P + .38);
            col += vec3f(1.0, .94, .82) * (ggxP * attP * Fw * shoreRef * .72);
          }
        }
      }
    }
  }

  // Delicate capillary-facet micro-glint catching live laundromat window & sweeping headlights
  let glint = (pow(max(0., dhAlong * amp), 1.8) + wheelGlint) * cov;
  let winZone = smoothstep(.30, .36, uv.x) * (1. - smoothstep(.395, .425, uv.x));
  let colLum = dot(col, vec3f(.2126, .7152, .0722));
  col += vec3f(1.0, .68, .30) * u.wallTint.rgb * u.wallI * glint * (.014 + .055 * winZone) * (.30 + 2.0 * colLum);
  if (s.head.w > .01) {
    col += s.kH.rgb * s.head.w * glint * .0008;
  }
  return mix(col0, col, cov);
}
${RT_SCENE_WGSL}
fn toSRGB(c0: vec3f) -> vec3f { let c = max(c0, vec3f(0.)); return mix(c * 12.92, 1.055 * pow(c, vec3f(1. / 2.4)) - .055, step(vec3f(.0031308), c)); }

@fragment fn fs(in: V) -> @location(0) vec4f {
  let v = in.v;
  let screenV = in.pos.xy / max(u.res, vec2f(1.));
  // Fit the plate to the window, cropping the longer side.
  let ar = u.res.x / u.res.y; let iar = u.img.x / u.img.y;
  var uv = v; uv.y = 1. - uv.y;
  if (ar > iar) { uv.y = (uv.y - .5) * iar / ar + .5; } else { uv.x = (uv.x - .5) * ar / iar + .5; }
  // WGSL only allows an implicit-lod sample before any per-pixel branch, so take the derivatives here and pass them along.
  let dx = dpdx(uv); let dy = dpdy(uv);

  if (u.split > 0. && v.x < u.split) {
    var o = textureSampleGrad(tPlate, smp, uv, dx, dy).rgb;
    if (abs(v.x - u.split) < 1. / u.res.x) { o = vec3f(1.); }
    return vec4f(o, 0.);
  }

  let near = textureSampleGrad(tDepth, smp, uv, dx, dy).r;   // 1 = nearest surface, 0 = sky
  let dist = 1. - near;                                      // 0 near .. 1 far
  let jRt = fract(h21(in.pos.xy) + u.frame * .61803);
  var col = applyPuddle(lit(uv, 0., near), uv, near);
  col = applyRtSurface(col, uv, screenV, near, jRt);
  // Live 3D Red + Electric-Blue OPEN Neon Sign area-light spill onto stucco wall, awning underside, sign pole & concrete!
  // Also cleanly suppress the baked blue/red wall halo behind/below the OPEN sign & purple pole fringe when dimmed/OFF!
  if (u.streamDial.y < .85 && u.farI > .02 && rt.extra.w > .5) {
    let neonOffW = clamp(1. - max(u.streamDial.y, u.streamDial.z), 0., 1.);
    let dp = (uv - vec2f(.758, .418)) / vec2f(.056, .112);
    let dEll = length(dp);
    if (dEll < 1.0 && neonOffW > .02) {
      let hKill = (1. - smoothstep(.28, 1.0, dEll)) * clamp(u.farI, 0., 1.) * neonOffW;
      let baseC = textureSampleLevel(tBase, smp, uv, 0.).rgb;
      let farAdd = max(col - baseC, vec3f(0.));
      // Strip ONLY excess cherry-red & cobalt-blue neon chromaticity above the true measured warm stucco
      // lightbox chromaticity (R:G:B = 2.02 : 1.00 : 1.02) so zero greenish box or seam appears!
      let cleanFar = vec3f(
        min(farAdd.r, farAdd.g * 2.02),
        farAdd.g,
        min(farAdd.b, farAdd.g * 1.02),
      );
      var cleaned = baseC + mix(farAdd, cleanFar, hKill);
      // Calm residual violet neon reflection on the vertical steel sign pole right of the sign
      let poleW = smoothstep(.762, .774, uv.x) * (1. - smoothstep(.796, .814, uv.x))
                * smoothstep(.350, .405, uv.y) * (1. - smoothstep(.535, .610, uv.y));
      if (poleW > .01) {
        let pG = cleaned.g;
        let pNeu = vec3f(min(cleaned.r, pG * .96), pG, min(cleaned.b, pG * 1.55));
        cleaned = mix(cleaned, pNeu, poleW * neonOffW * .88);
      }
      col = cleaned;
    }
  }
  // Double-sided 3D Red + Electric-Blue OPEN Neon Sign area-light spill (BOTH faces of the blade sign!):
  //   - Front/Right face (+nFront): lights right stucco pillar, sign pole, electrical meter boxes & alley brick
  //   - Back/Left  face (-nFront): shines straight leftward across the corrugated metal awning, upper-right stucco wall,
  //     flashing, stucco column & right-side diagonal steel support strut!
  if ((u.streamDial.w > .004 || u.streamDial.y + u.streamDial.z > .02) && near > .006 && rt.extra.w > .5) {
    let pN = rtPosAt(uv, max(rtNearAt(uv), .006));
    let nPos = vec3f(3.034, .908, 11.22);
    let d2Center = dot(nPos - pN, nPos - pN);
    if (d2Center < 36.0) {
      let gN = rtDecodeN(textureSampleLevel(tGbuf, smp, uv, 0.).rgb);
      let albN = textureSampleLevel(tAlbedo, smp, uv, 0.).rgb;
      let matN = textureSampleLevel(tMat, smp, uv, 0.);
      let rN = clamp(matN.g, .15, .96);
      let Vn = normalize(-pN);
      let nFront = normalize(vec3f(.805, -.150, -.574));
      let neonRgb = vec3f(1.0, .05, .025) * (u.streamDial.y * 1.65) + vec3f(.06, .34, 1.0) * (u.streamDial.z * 1.45);
      // Right-facing side already has baked spill in light_far.jpg when farI=1 (use streamDial.w);
      // Left-facing side (shining onto the corrugated awning & wall!) always adds crisp live double-sided neon glow!
      let gainRight = u.streamDial.w;
      let gainLeft = max(u.streamDial.w * 1.25, max(u.streamDial.y, u.streamDial.z) * .38);

      for (var side = 0; side < 2; side++) {
        let gSide = select(gainRight, gainLeft, side == 1);
        if (gSide > .004) {
          let faceDir = select(nFront, -nFront, side == 1);
          let ePos = nPos + faceDir * select(.12, .22, side == 1);
          let toE = ePos - pN;
          let d2E = dot(toE, toE);
          let dE = sqrt(max(d2E, .04));
          let Le = toE / dE;
          let emitDir = smoothstep(-.18, .48, dot(-Le, faceDir));
          if (emitDir > .005) {
            let ndlE = max(dot(gN, Le), 0.) * .76 + .24 * max(dot(gN, Le) + .34, 0.);
            let attE = gSide * emitDir / (d2E + .42);
            // Smooth analytical visibility for a wide 0.8m x 0.4m diffuse neon area emitter (ZERO coarse SDF voxel fingers!):
            //   - Keep front-right face from bleeding through the solid corner wall into the deep left facade
            //   - Softly shadow surfaces tucked behind/under the corrugated awning overhang when lit from above
            let cornerVis = select(smoothstep(-.35, .15, dot(-Le, nFront)), smoothstep(-.35, .15, dot(-Le, -nFront)), side == 1);
            let underAw = smoothstep(.18, .52, pN.y) * .65 + .35;
            let visE = cornerVis * select(1.0, underAw, side == 1);
            col += (albN / 3.14159265) * neonRgb * (attE * ndlE * visE);
            // Crisp grazing red/blue metallic specular catchlight across corrugated awning ribs, pole & window frame!
            let specE = rtGgxSpec(gN, Le, Vn, rN, mix(vec3f(.025), albN, matN.r)) * (1. - smoothstep(.66, .92, rN) * (1. - matN.r));
            col += neonRgb * specE * (attE * visE * select(.55, .95, side == 1));
          }
        }
      }
    }
  }
  // Live pale-cool muted 4400K interior fluorescent wedge spilling from the opening back-alley roll-up garage door
  // across the concrete threshold, oil-stained alley asphalt, concrete parking wheel stops, maroon bin & rear wall edge,
  // complete with a live soft silhouette cast shadow from the crouched/standing figure inside!
  if (actS.garageOut.w > .002 && actS.garageSill.w > .002 && near > .006 && uv.x > .76 && uv.y > .18 && uv.y < .78) {
    let dOpenG = actS.garageSill.w;
    let iLitG = actS.garageOut.w;
    let sillG = actS.garageSill.xyz;
    let outG = normalize(actS.garageOut.xyz);
    // Exact calibrated 3-VP concrete floor plane normal (matches event_alley_garage & event_alley_courier to 0.00 deg!)
    let upG = normalize(vec3f(0.002520, 0.984122, -0.177478));
    let rgtG = normalize(cross(upG, outG));
    let pMoGeG = posAt(uv, near);
    let gNgRaw = decodeN(textureSampleLevel(tGbuf, smp, uv, 0.).rgb);
    let zsG = s.cam.z / max(near, .006);
    // Exact analytical garage concrete floor plane intersection (dot(P - sillG, upG) = 0) across the alley apron!
    // Eliminates MoGe's dark-shadow depth drop right outside the doorway sill (v=0.385..0.415) so pale-cool shop light
    // pours 100% continuously across the concrete threshold with ZERO black gap while foreground bin/wall stay occluded!
    let rayG = normalize(vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.));
    let denFl = dot(rayG, upG);
    var pFloorG = pMoGeG;
    var hasFloorHit = false;
    if (denFl < -.02) {
      let tFl = dot(sillG, upG) / denFl;
      if (tFl > 10.0 && tFl < 35.0) {
        pFloorG = rayG * tFl;
        hasFloorHit = true;
      }
    }
    let isBinOrWall = zsG < 23.5 && gNgRaw.y < .45;
    let isApronZone = hasFloorHit && !isBinOrWall && (gNgRaw.y > .35 || (uv.x > .815 && uv.y > .378));
    let pA = select(pMoGeG, pFloorG, isApronZone);
    let gNg = select(gNgRaw, mix(gNgRaw, upG, .85), isApronZone && gNgRaw.y < .55);
    let relG = pA - sillG;
    let dOut = dot(relG, outG);
    let dLat = dot(relG, rgtG);
    let dUp = dot(relG, upG);
    if (dOut > -.25 && dOut < 19.0 && dUp > -1.2 && dUp < 4.5) {
      let Vg = normalize(-pA);
      let openH = max(actS.garageFig.w, .05);
      let dOutEff = max(dOut, 0.);
      let emitPos = sillG - outG * .65 + upG * min(.20 + openH * .58, 1.45);
      let toEmit = emitPos - pA;
      let d2G = dot(toEmit, toEmit);
      let dG = sqrt(max(d2G, .25));
      let Lg = toEmit / dG;
      // Aperture horizontal & vertical wedge framing (starts exact doorway width +-1.28m right at sill, widens down alley!)
      let halfW = 1.28 + dOutEff * (.36 + .20 * dOpenG);
      let latEnv = 1. - smoothstep(halfW * .78, halfW * 1.18, abs(dLat));
      let ceilCut = openH + .26 + dOutEff * (.08 + .24 * dOpenG);
      let topEnv = 1. - smoothstep(ceilCut * .72, ceilCut * 1.15, dUp);
      let fwdEnv = smoothstep(-.12, .10, dOut) * (1. - smoothstep(9.5 + 7.0 * dOpenG, 18.5, dOut));
      let openFlux = smoothstep(.0, .035, dOpenG) * (.22 + .78 * pow(dOpenG, .72));
      let wedge = latEnv * topEnv * fwdEnv * openFlux * iLitG;
      if (wedge > .001) {
        // Real-time 1024x1024 shadow map cast by the interior 4400K fluorescent light through the courier,
        // hand-truck frame, pneumatic tires, stacked 4U server cases, AND clothed door-opener!
        let garShMap = sampleGarageShadow(pA, gNg, sillG, outG);
        let figSh = mix(0.10, 1.0, garShMap);
        var courBootAO = 1.0;
        if (actS.footL.w > .002) {
          let cEnv = actS.footL.w;
          // Exact 3D sole positions & height above calibrated 3-VP concrete apron plane (0.00 deg tilt error!)
          let fL_raw = actS.footL.xyz;
          let fR_raw = actS.footR.xyz;
          let liftL = max(dot(fL_raw - sillG, upG), 0.);
          let liftR = max(dot(fR_raw - sillG, upG), 0.);
          // Project sole onto analytical apron plane for razor-locked contact shadow core
          let fL_fl = fL_raw - upG * liftL;
          let fR_fl = fR_raw - upG * liftR;
          let dL = length(pA - fL_fl);
          let dR = length(pA - fR_fl);
          // Crisp sole-contact AO strictly when planted on concrete (fades naturally as boot lifts into swing -> ZERO floating-bar illusion!)
          let aoL = exp(-pow(dL / (.165 + liftL * .90), 2.)) * exp(-liftL * 22.0) * .88
                  + exp(-pow(dL / (.38 + liftL * 1.35), 2.)) * exp(-liftL * 8.0) * .32;
          let aoR = exp(-pow(dR / (.165 + liftR * .90), 2.)) * exp(-liftR * 22.0) * .88
                  + exp(-pow(dR / (.38 + liftR * 1.35), 2.)) * exp(-liftR * 8.0) * .32;
          // Broad under-body & hand-truck ambient occlusion between both feet
          let midFl = .5 * (fL_fl + fR_fl);
          let aoBody = exp(-pow(length(pA - midFl) / .72, 2.)) * .30;
          courBootAO = 1. - clamp((max(aoL, aoR) + aoBody * .55) * cEnv, 0., .90);
        }
        let ndlG = max(dot(gNg, Lg), 0.) * .82 + .18 * max(dot(gNg, Lg) + .35, 0.);
        let attG = 1. / (1. + d2G * .072);
        let nearSill = exp(-dOutEff * .38);
        let garCol = vec3f(.56, .69, .68) * ((.36 + .28 * nearSill) * wedge * attG * figSh * courBootAO);
        let albRawG = select(max(textureSampleLevel(tBase, smp, uv, 0.).rgb * 1.8, vec3f(.08)),
                             textureSampleLevel(tAlbedo, smp, uv, 0.).rgb, rt.extra.w > .5);
        let albG = select(albRawG, max(albRawG, vec3f(.15, .16, .17)), isApronZone);
        let rG = select(.72, clamp(textureSampleLevel(tMat, smp, uv, 0.).g, .20, .96), rt.extra.w > .5);
        // Apply sole contact AO & backlit shadow to ambient concrete apron too so planted boots & tires sit with real grounded weight!
        let ambGndOcc = min(courBootAO, mix(0.58, 1.0, garShMap));
        col *= mix(1.0, ambGndOcc, select(.0, .82, isApronZone));
        col += (albG / 3.14159265) * garCol * (ndlG * 1.65);
        // Subtle wet-asphalt & concrete wheel-stop grazing specular reflection from the backlit doorway!
        let Hg = normalize(Lg + Vg);
        let ndhG = max(dot(gNg, Hg), 0.);
        let fresG = .035 + .965 * pow(clamp(1. - max(dot(gNg, Vg), 0.), 0., 1.), 4.5);
        let wetFloor = smoothstep(.42, .80, gNg.y);
        let specG = pow(ndhG, mix(14., 54., 1. - rG)) * fresG * max(dot(gNg, Lg), 0.) * (.22 + .78 * wetFloor);
        col += garCol * (specG * .65);
      }
    }
  }
  // Live 2-3 frame 6000K smartphone proof-of-delivery camera flash spill across the wet alley apron & garage threshold!
  // Strictly gated to the floor/apron plane (never leaks sideways through the solid exterior concrete jamb walls left/right of the doorway!).
  if (s.phoneFlash.w > .002 && near > .006 && uv.x > .78 && uv.y > .365 && uv.y < .78) {
    let fPos = s.phoneFlash.xyz;
    let fDir = normalize(s.flashDir.xyz + vec3f(0., 0., 1e-5));
    let upFl = normalize(vec3f(0.002520, 0.984122, -0.177478));
    let rayFl = normalize(vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.));
    var pF = posAt(uv, near);
    let gNfRaw = decodeN(textureSampleLevel(tGbuf, smp, uv, 0.).rgb);
    var gNf = gNfRaw;
    let denFl2 = dot(rayFl, upFl);
    let onApronFloor = (gNfRaw.y > .42 && uv.y > .380) || (uv.x > .892 && uv.x < .978 && uv.y > .378);
    if (onApronFloor) {
      if (denFl2 < -.02 && actS.garageSill.z > 10.0) {
        let tFl2 = dot(actS.garageSill.xyz, upFl) / denFl2;
        if (tFl2 > 14.0 && tFl2 < 35.0) { pF = rayFl * tFl2; gNf = mix(gNfRaw, upFl, .82); }
      }
      let dF = pF - fPos;
      let r2F = dot(dF, dF);
      if (r2F < 90.0 && pF.y < 3.65) {
        let rF = sqrt(max(r2F, .09));
        let vF = dF / rF;
        // Strict forward-hemisphere cone so front-mounted optical verification flash never leaks behind the rear bumper!
        let coneF = smoothstep(.08, .55, dot(vF, fDir));
        let ndlF = max(dot(gNf, -vF), 0.) * .75 + .25;
        let attF = (14.0 * s.phoneFlash.w * coneF) / (r2F + .75);
        let albF = select(max(textureSampleLevel(tBase, smp, uv, 0.).rgb * 1.8, vec3f(.14)),
                          max(textureSampleLevel(tAlbedo, smp, uv, 0.).rgb, vec3f(.14)), rt.extra.w > .5);
        let flashRgb = vec3f(.96, .98, 1.06);
        // Physically-based hard cast shadow of the courier's torso & legs blocking the inward-aimed phone flash from reaching the alley apron behind him!
        var flApronVis = 1.0;
        if (actS.footL.w > .01) {
          let midFt = .5 * (actS.footL.xyz + actS.footR.xyz);
          let toP = pF - fPos;
          let lenToP = length(toP);
          if (lenToP > .25) {
            let rayF = toP / lenToP;
            let cTorso = midFt + upFl * 1.12;
            let tT = clamp(dot(cTorso - fPos, rayF), .12, lenToP - .05);
            let qT = (fPos + rayF * tT) - cTorso;
            let dT = length(vec2f(length(qT - upFl * dot(qT, upFl)), max(abs(dot(qT, upFl)) - .42, 0.)));
            flApronVis *= smoothstep(.18, .27, dT);
            let legs = array<vec3f, 2>(actS.footL.xyz, actS.footR.xyz);
            for (var li = 0; li < 2; li++) {
              let cLeg = legs[li] + upFl * .36;
              let tL = clamp(dot(cLeg - fPos, rayF), .10, lenToP - .02);
              let qL = (fPos + rayF * tL) - cLeg;
              let dL = length(vec2f(length(qL - upFl * dot(qL, upFl)), max(abs(dot(qL, upFl)) - .38, 0.)));
              flApronVis *= smoothstep(.085, .145, dL);
            }
          }
        }
        flApronVis = mix(.06, 1.0, flApronVis);
        col += (albF / 3.14159265) * flashRgb * (attF * ndlF * 1.45 * flApronVis);
        let Vf = normalize(-pF);
        let Hf = normalize(-vF + Vf);
        let specF = pow(max(dot(gNf, Hf), 0.), 22.) * max(dot(gNf, -vF), 0.) * smoothstep(.35, .80, gNf.y);
        col += flashRgb * (attF * specF * .42 * flApronVis);
      }
    }
  }
  let cab = textureLoad(tCable, vec2i(in.pos.xy), 0);   // the cables, drawn this frame where the wind has them (pass 0)
  let act = textureLoad(tActor, vec2i(in.pos.xy), 0);   // active 3D actor pass (linear HDR, premultiplied alpha)
  let actZ = textureLoad(tActorZ, vec2i(in.pos.xy), 0); // r: linear camera z (m), g: coverage alpha

  // Physically-based Persistent Wet Tire Tracks + Carrier Underbody Contact AO & Multi-Bay Area Shadows + Twin LED Headlamps (02A Guided Carrier)
  if (wetU.sillG.w > .5 && near > .006) {
    let gbufW = textureSampleLevel(tGbuf, smp, uv, 0.);
    let gNfW = decodeN(gbufW.rgb);
    let notSkyW = select(1.0, smoothstep(0.01, 0.08, gbufW.a), textureDimensions(tGbuf).x > 4u);
    let nDotUpW = dot(gNfW, wetU.upG.xyz);
    let isGroundW = smoothstep(0.54, 0.78, nDotUpW);
    let notCurbFace = smoothstep(0.72, 0.88, nDotUpW);
    let rayW = vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.);
    let denW = dot(wetU.upG.xyz, rayW);
    let dPlaneW = dot(wetU.upG.xyz, wetU.sillG.xyz);
    let zDepthW = select(s.cam.z / max(near, .006), rt.cam.z / max(rtNearAt(uv), .006), rt.extra.w > .5);
    var pSurfW = select(posAt(uv, near), rtPosAt(uv, max(rtNearAt(uv), .006)), rt.extra.w > .5);
    var gxW = 1e4; var gyW = 1e4;
    var tireSeamKeep = 1.0;
    if (isGroundW > .01 && denW < -.03) {
      // 3 fixed-point iterations matching scene02a_carrier_sim.js uvToGround() for 0.00-px curb & doorway lock!
      var hLift = 0.0;
      var tPlUse = dPlaneW / denW;
      var pGnd = rayW * tPlUse;
      for (var it = 0; it < 3; it++) {
        tPlUse = (dPlaneW + hLift) / denW;
        pGnd = rayW * tPlUse;
        let dGndI = pGnd - wetU.sillG.xyz;
        gxW = dot(dGndI, wetU.rgtG.xyz);
        gyW = dot(dGndI, wetU.fwdG.xyz);
        hLift = sampleCarrierGroundH(gxW, gyW);
      }
      tPlUse = (dPlaneW + hLift) / denW;
      pGnd = rayW * tPlUse;
      let dGnd = pGnd - wetU.sillG.xyz;
      gxW = dot(dGnd, wetU.rgtG.xyz);
      gyW = dot(dGnd, wetU.fwdG.xyz);

      // Smoothly blend analytical ground position for carrier lighting (zero hard depth-threshold seam on far sidewalk!)
      let gndDepthBlend = smoothstep(max(3.6, zDepthW * 0.34), max(2.0, zDepthW * 0.18), abs(tPlUse - zDepthW))
                        * smoothstep(4.2, 5.0, tPlUse) * (1.0 - smoothstep(35.0, 39.0, tPlUse));
      pSurfW = mix(pSurfW, pGnd, isGroundW * gndDepthBlend);

      // Strict analytical facade & alley cinderblock wall clipping -> 0.00 px shadow/track bleed onto vertical walls!
      let inDoorThresh = smoothstep(-1.12, -0.98, gxW) * (1.0 - smoothstep(-0.42, -0.28, gxW));
      let gyMaxWall = -23.12 + 0.242 * (gxW + 0.60) + 0.42 * inDoorThresh;
      let notFrontWall = select(1.0, 1.0 - smoothstep(gyMaxWall - 0.03, gyMaxWall + 0.05, gyW), gxW < 0.16 && gyW < -22.2);
      let notAlleyWall = select(1.0, smoothstep(0.10, 0.24, gxW), gyW >= -22.75 && gyW <= -11.70);
      let gndMaskW = isGroundW * notFrontWall * notAlleyWall;

      if (gndMaskW > 0.005 && tPlUse > 4.5 && tPlUse < 38.0 && abs(tPlUse - zDepthW) < max(2.6, zDepthW * 0.24)) {

        // 1. Sample 1024x2048 persistent wet tire track & landed splash-speckle buffer
        //    R = glossy surface water film, G = slow-wicking capillary porous darkening, B = tread-rib / splash imprint
        let tu = (gxW - wetU.rgtG.w) * wetU.upG.w;
        let tv = (gyW - wetU.fwdG.w) * wetU.info.x;
        if (tu > .001 && tu < .999 && tv > .001 && tv < .999) {
          let wt = textureSampleLevel(tWetTracks, smp, vec2f(tu, tv), 0.);
          let wFilm = wt.r;
          let wDamp = wt.g;
          let wRib  = wt.b;
          if (wDamp > .003 || wFilm > .003) {
            var notPuddle = 1.0;
            if (wash.puddleState.w > .5) {
              let pr = wash.puddleRoi;
              if (uv.x >= pr.x && uv.x <= pr.z && uv.y >= pr.y && uv.y <= pr.w) {
                let pluv = (uv - pr.xy) / max(pr.zw - pr.xy, vec2f(1e-5));
                let pmv = textureSampleLevel(tPuddleMask, smp, clamp(pluv, vec2f(.002), vec2f(.998)), 0.).r;
                notPuddle = 1.0 - smoothstep(.18, .65, pmv);
              }
            }
            // Multi-scale porous asphalt & concrete aggregate relief: aggregate peaks dry matte first while valleys hold dark moisture!
            let agg1 = vn(vec3f(gxW * 34., gyW * 34., 1.3));
            let agg2 = vn(vec3f(gxW * 96., gyW * 96., 4.7));
            let agg  = .58 * agg1 + .42 * agg2;
            let poreDark = clamp(smoothstep(.03, .58, wDamp + (0.48 - agg) * 0.16) * (.74 + .26 * wRib), 0., 1.) * gndMaskW * notPuddle;
            // Jensen-Legakis-Dorsey Beer-Lambert multiple-internal-reflection darkening (strictly positive, zero yellow/olive shift on warm concrete!)
            let colSafe = max(col, vec3f(1e-4));
            let beerDark = pow(colSafe, vec3f(1.0 + 0.18 * poreDark));
            col = mix(col, beerDark * vec3f(.44, .45, .49), poreDark);

            // Thin-film dielectric air-water meniscus Fresnel specular on micro-porous concrete/asphalt
            // (area-broadened storefront lobes + soft highlight knee -> natural damp tire sheen, ZERO chalk-white glare!)
            let sheen = clamp(smoothstep(.06, .74, wFilm + (0.46 - agg) * 0.20) * (.68 + .32 * wRib), 0., 1.) * gndMaskW * notCurbFace * notPuddle;
            if (sheen > .004) {
              let Nw = normalize(wetU.upG.xyz + vec3f((agg - .5) * .065, 0., (agg2 - .5) * .065));
              let Vw = normalize(-pGnd);
              let ndv = max(dot(Nw, Vw), .04);
              let Fw = .02 + .98 * pow(1. - ndv, 5.);
              let roughW = clamp(mix(.38, .17, sheen) + (.5 - agg) * .07, .15, .48);
              let aW = roughW * roughW;
              // Toksvig area-broadened alpha for the 5.5m storefront window emitter
              let a2Area = (aW + 0.055) * (aW + 0.055);
              let a2Pt   = max(aW * aW, 0.0025);
              // (a) 2-lobe Warm 3100K laundromat storefront window reflection
              var specTrack = vec3f(0.);
              let pWinL = vec3f(-1.20, 0.30, 11.75);
              let dWL = pWinL - pGnd; let lWL = normalize(dWL); let hWL = normalize(lWL + Vw);
              let dnhL = max(dot(Nw, hWL), 0.); let denL = dnhL * dnhL * (a2Area - 1.) + 1.;
              let ggxL = min(a2Area / max(3.14159 * denL * denL, 1e-4), 8.0);
              let pWinR = vec3f(1.30, 0.22, 11.10);
              let dWR = pWinR - pGnd; let lWR = normalize(dWR); let hWR = normalize(lWR + Vw);
              let dnhR = max(dot(Nw, hWR), 0.); let denR = dnhR * dnhR * (a2Area - 1.) + 1.;
              let ggxR = min(a2Area / max(3.14159 * denR * denR, 1e-4), 8.0);
              let winSpec = (ggxL / (1.0 + dot(dWL, dWL) * 0.055) + ggxR / (1.0 + dot(dWR, dWR) * 0.055)) * 0.058;
              specTrack += vec3f(1.0, .74, .44) * u.wallI * winSpec;
              // (b) 3D OPEN neon sign red/blue specular tint on nearby wet tracks
              let dNeo = vec3f(3.034, 0.908, 11.22) - pGnd;
              let lNeo = normalize(dNeo); let hNeo = normalize(lNeo + Vw);
              let dnhN = max(dot(Nw, hNeo), 0.); let denN = dnhN * dnhN * (a2Pt - 1.) + 1.;
              let ggxN = min(a2Pt / max(3.14159 * denN * denN, 1e-4), 10.0);
              specTrack += vec3f(0.92, 0.28, 0.58) * u.farI * (ggxN / (1.0 + dot(dNeo, dNeo) * 0.14) * 0.045);
              // (c) Real right-alley wall-pack floodlight reflection (s.alleyLamp, corner-gated!)
              let dWallL = s.alleyLamp.xyz - pGnd;
              let lWallL = normalize(dWallL); let hWallL = normalize(lWallL + Vw);
              let dnh2 = max(dot(Nw, hWallL), 0.); let den2 = dnh2 * dnh2 * (a2Pt - 1.) + 1.;
              let ggx2 = min(a2Pt / max(3.14159 * den2 * den2, 1e-4), 10.0);
              let pastCTrack = smoothstep(-0.75, 0.18, gxW - 0.15 * max(-22.65 - gyW, 0.0));
              specTrack += vec3f(.94, .92, 1.0) * (u.camGrade.w * pastCTrack) * (ggx2 / (1.0 + dot(dWallL, dWallL) * 0.06) * 0.055);
              // (d) Cool night sky Fresnel reflection + soft filmic knee (preserves warm concrete color, never clips to white!)
              let skyEnvW = max(s.amb.rgb, vec3f(.012, .015, .022)) * vec3f(1.2, 1.35, 1.65);
              let rawWetSpec = (specTrack + skyEnvW * 0.45) * Fw * sheen * (0.95 + 0.45 * wRib);
              col += rawWetSpec / (vec3f(1.0) + rawWetSpec * 1.85);
            }
          }
        }

        // 2. Physically-Based Grounded Tire Contact, Elevated Underbody/Open-Arch AO & 5-Bay Storefront Area-Light Shadows
        //    (Evaluated OUTSIDE wet-track bounds with smooth 4.4 m radial fade -> ZERO 3m circle cliff, ZERO wall bleed!)
        if (wetU.info.y > .5) {
          let cgx = wetU.carrierFoot.x;
          let cgy = wetU.carrierFoot.y;
          let cyaw = wetU.carrierFoot.z;
          let dxC = gxW - cgx;
          let dyC = gyW - cgy;
          let d2C = dxC * dxC + dyC * dyC;
          if (d2C < 20.25) {
            let envR = 1.0 - smoothstep(3.2, 4.4, sqrt(d2C));
            let ca = cos(cyaw); let sa = sin(cyaw);
            let zBase = wetU.carrierPose.x;
            let cp = cos(wetU.carrierPose.y); let sp = sin(wetU.carrierPose.y);
            let cr = cos(wetU.carrierPose.z); let sr = sin(wetU.carrierPose.z);
            let hasCargo = wetU.carrierPose.w;
            let wDz = wetU.carrierWheels;
            let sF = wetU.carrierSteer.x;
            let sR = wetU.carrierSteer.y;

            let dzPix = hLift - zBase;
            let pLoc = toCarrierLocalPt(dxC, dyC, dzPix, ca, sa, cp, sp, cr, sr);

            // (a) 4 Steered Tire Contact Patches + Curved Lower-Tread Overhang Wedge (deep near-black contact wrapping 4-10 cm around bottom of each 33 cm tire!)
            var aoTires = 0.0;
            let wxA = array<f32, 4>( 0.345,  0.345, -0.345, -0.345);
            let wyA = array<f32, 4>( 0.330, -0.330,  0.330, -0.330);
            let wdA = array<f32, 4>(wDz.x, wDz.y, wDz.z, wDz.w);
            let wsA = array<f32, 4>(sF, sF, sR, sR);
            for (var wi = 0; wi < 4; wi++) {
              let dW = vec2f(pLoc.x - wxA[wi], pLoc.y - wyA[wi]);
              let cw = cos(wsA[wi]); let sw = sin(wsA[wi]);
              let lw = vec2f(dW.x * cw + dW.y * sw, -dW.x * sw + dW.y * cw);
              // Tire footprint + lower curved tread overhang (11.5cm fore/aft x 7.2cm wide)
              let qT = abs(lw) - vec2f(0.115, 0.072);
              let sdT = length(max(qT, vec2f(0.0))) + min(max(qT.x, qT.y), 0.0);
              let gapT = max((zBase + wdA[wi]) - hLift - 0.025, 0.0);
              let coreT = exp(-max(sdT, 0.0) / (0.048 + gapT * 0.45)) * exp(-gapT * 16.0) * 0.96;
              let rimT  = exp(-max(sdT, 0.0) / (0.140 + gapT * 0.85)) * exp(-gapT * 6.0) * 0.78;
              aoTires = max(aoTires, max(coreT, rimT));
            }

            // (b) True Elevated Underbody & Open-Arch Solid-Angle AO (deep dark under-chassis & cargo crate, smooth elliptical falloff -> ZERO boxy corners!)
            let hClearBody = max(-pLoc.z, 0.0);
            let aoSponL = boxHemiAO(pLoc.xy, vec2f(0.0,  0.252), vec2f(0.24, 0.075), hClearBody + 0.115, 0.86);
            let aoSponR = boxHemiAO(pLoc.xy, vec2f(0.0, -0.252), vec2f(0.24, 0.075), hClearBody + 0.115, 0.86);
            let aoRoof  = boxHemiAO(pLoc.xy, vec2f(0.0,  0.0),   vec2f(0.55, 0.310), hClearBody + 0.34,  0.74);
            let hArch   = select(0.46, 0.095, hasCargo > 0.5);
            let aoArch  = boxHemiAO(pLoc.xy, vec2f(0.0,  0.0),   vec2f(0.38, 0.21),  hClearBody + hArch, select(0.48, 0.88, hasCargo > 0.5));
            let aoUnder = clamp(max(max(aoSponL, aoSponR), max(aoRoof, aoArch)), 0.0, 0.92);

            // (c) 5-Bay Storefront Windows + Open Glass Doorway Area-Light Quadrature (u.wallI)
            //     True mullion-framed bay radii (0.34m) + cos^2 / r^2.4 local weighting so directly-behind window bays cast a crisp,
            //     rich dark umbra right beneath & forward of the tires/chassis while flanking bays create a natural soft outer penumbra!
            let frontVisS = 1.0 - smoothstep(-22.8, -20.8, gyW);
            var visStore = 1.0;
            if (frontVisS > 0.01 && u.wallI > 0.01) {
              let nWinOut = normalize(vec3f(0.20, -0.98, 0.0));
              let bayGx  = array<f32, 5>(-4.95, -3.85, -2.75, -1.70, -0.78);
              let bayGz  = array<f32, 5>( 1.38,  1.38,  1.38,  1.38,  1.15);
              let bayRad = array<f32, 5>( 0.34,  0.34,  0.34,  0.32,  0.28);
              let bayFlx = array<f32, 5>( 0.85,  1.10,  1.15,  1.00,  0.95);
              var wSum = 0.0;
              var visAcc = 0.0;
              for (var bi = 0; bi < 5; bi++) {
                let lgx = bayGx[bi];
                let lgy = -22.90 + 0.242 * (lgx + 0.60);
                let lgz = bayGz[bi];
                let dLg = vec3f(lgx - gxW, lgy - gyW, lgz - hLift);
                let d2L = dot(dLg, dLg) + 0.25;
                let dL  = sqrt(d2L);
                let dirG = dLg / dL;
                let cosG = max(dirG.z, 0.02);
                let cosW = max(dot(-dirG, nWinOut), 0.04);
                let wB = bayFlx[bi] * cosG * (cosW * cosW) / (d2L * pow(dL, 0.45));
                let rayD = toCarrierLocalPt(dirG.x, dirG.y, dirG.z, ca, sa, cp, sp, cr, sr);
                let visB = evalCarrierRayVis(pLoc, rayD, bayRad[bi], dL, hasCargo, wDz, sF, sR);
                visAcc += visB * wB;
                wSum += wB;
              }
              let rawVis = select(1.0, visAcc / max(wSum, 1e-5), wSum > 1e-5);
              // Deep umbra floor 0.06 (tBase + tFar already provide natural ~14% cool night-sky & lightbox fill!)
              visStore = mix(1.0, mix(0.06, 1.0, rawVis), frontVisS);
            }

            // (d) Overhead 24-HOUR Lightbox + OPEN Neon Sign (u.farI)
            var visFar = 1.0;
            if (u.farI > 0.01 && gyW < -18.5) {
              let dFarG = vec3f(-0.20 - gxW, -22.85 - gyW, 3.15 - hLift);
              let dFar  = length(dFarG);
              let dirF  = dFarG / max(dFar, 0.1);
              let rayDF = toCarrierLocalPt(dirF.x, dirF.y, dirF.z, ca, sa, cp, sp, cr, sr);
              let rawF  = evalCarrierRayVis(pLoc, rayDF, 0.45, dFar, hasCargo, wDz, sF, sR);
              let fEnv  = (1.0 - smoothstep(-21.2, -18.5, gyW)) * smoothstep(14.0, 3.0, dFar);
              visFar = mix(1.0, mix(0.22, 1.0, rawF), fEnv);
            }

            // (e) Real Right-Alley Wall-Pack Floodlight (s.alleyLamp.xyz, corner-occluded!)
            var visAlley = 1.0;
            if (u.camGrade.w > 0.01) {
              let dAlCam = s.alleyLamp.xyz - pGnd;
              let dAlG = vec3f(dot(dAlCam, wetU.rgtG.xyz), dot(dAlCam, wetU.fwdG.xyz), dot(dAlCam, wetU.upG.xyz));
              let aDist = length(dAlG);
              let pastCorner = smoothstep(-0.75, 0.18, gxW - 0.15 * max(-22.65 - gyW, 0.0));
              let aEnv = pastCorner * smoothstep(16.0, 2.5, aDist) * smoothstep(-10.5, -13.5, gyW);
              if (aEnv > 0.01) {
                let dirA = dAlG / max(aDist, 0.1);
                let rayDA = toCarrierLocalPt(dirA.x, dirA.y, dirA.z, ca, sa, cp, sp, cr, sr);
                let rawA = evalCarrierRayVis(pLoc, rayDA, 0.24, aDist, hasCargo, wDz, sF, sR);
                visAlley = mix(1.0, mix(0.16, 1.0, rawA), aEnv);
              }
            }

            // (f) Back-Alley Open Garage Fluorescent (when bay door is raised)
            if (actS.garageOut.w > 0.002 && actS.garageSill.w > 0.002 && gyW > -12.0) {
              let openH = max(actS.garageFig.w, 0.05);
              let gEmitCam = actS.garageSill.xyz - normalize(actS.garageOut.xyz) * 0.65 + wetU.upG.xyz * min(0.20 + openH * 0.58, 1.45);
              let dGarCam = gEmitCam - pGnd;
              let dGarG = vec3f(dot(dGarCam, wetU.rgtG.xyz), dot(dGarCam, wetU.fwdG.xyz), dot(dGarCam, wetU.upG.xyz));
              let gDist = length(dGarG);
              let dirG2 = dGarG / max(gDist, 0.1);
              let rayDG = toCarrierLocalPt(dirG2.x, dirG2.y, dirG2.z, ca, sa, cp, sp, cr, sr);
              let rawG = evalCarrierRayVis(pLoc, rayDG, 0.48, gDist, hasCargo, wDz, sF, sR);
              visAlley = min(visAlley, mix(0.20, 1.0, rawG));
            }

            // (g) Interactive RT Light Orb shadow (when enabled)
            var visRt = 1.0;
            let rtOn = rt.extra.x > 0.5 && rt.pos.w > 0.001;
            if (rtOn) {
              let dRtCam = rt.pos.xyz - pGnd;
              let dRtG = vec3f(dot(dRtCam, wetU.rgtG.xyz), dot(dRtCam, wetU.fwdG.xyz), dot(dRtCam, wetU.upG.xyz));
              let rDist = length(dRtG);
              if (rDist > 0.2) {
                let dirR = dRtG / rDist;
                let rayDR = toCarrierLocalPt(dirR.x, dirR.y, dirR.z, ca, sa, cp, sp, cr, sr);
                visRt = evalCarrierRayVis(pLoc, rayDR, max(rt.color.w, 0.12), rDist, hasCargo, wDz, sF, sR);
              }
            }

            // (h) Physically-exact per-layer light recombination (cool twilight & lightbox fill stays intact inside warm window shadow!)
            let cBase0 = textureSampleLevel(tBase, smp, uv, 0.).rgb;
            let cWall0 = light(tWall, uv, 0.) * u.wallTint.rgb * u.wallI;
            let cFar0  = light(tFar,  uv, 0.) * u.farTint.rgb  * u.farI;
            let cAlly0 = light(tAlley, uv, 0.) * u.camGrade.w;
            let cFix0  = light(tFix,  uv, 0.) * clamp(1.0 - u.wallI, 0.0, 1.0);
            let cSum   = max(cBase0 + cWall0 + cFar0 + cAlly0 + cFix0, vec3f(1e-5));
            let fWall  = cWall0 / cSum;
            let fFar   = cFar0  / cSum;
            let fAlly  = cAlly0 / cSum;
            let fBase  = max(vec3f(1.0) - fWall - fFar - fAlly, vec3f(0.0));

            let visTireSeam = 1.0 - aoTires * 0.96;
            tireSeamKeep    = 1.0 - aoTires * 0.90 * gndMaskW;
            let visHemi     = (1.0 - aoUnder * 0.90) * visTireSeam;
            let visBounce   = (1.0 - aoUnder * 0.84) * visTireSeam;
            let visComb     = fWall * (visStore * visBounce)
                            + fFar  * (visFar   * visBounce)
                            + fAlly * (visAlley * visBounce)
                            + fBase * visHemi;
            let visFinal  = mix(visComb, visComb * mix(0.22, 1.0, visRt), select(0.0, 0.65, rtOn));
            col *= mix(vec3f(1.0), visFinal, gndMaskW * envR);
          }
        }
      }
    }

    // 3. PHYSICAL CARRIER LIGHTING ON BOTH GROUND AND VERTICAL WALLS:
    //    (a) TWO DISTINCT PHYSICAL FRONT BI-LED PROJECTOR HEADLAMPS (Left headPosL & Right headPosR)
    //        with crisp ECE/SAE dipped-beam cutoff, subtle lens-diffuser spill on close vertical walls,
    //        Marigold IID albedo & GGX microfacet specular on stucco/cinderblock/doorway/meter boxes!
    //    (b) TWO REAR CRIMSON LED TAILLIGHTS (warm red spill onto close walls & wet asphalt when backing!)
    //    (c) AMBER CORNER MARKER & HONK-FLASH PROXIMITY GLOW on adjacent masonry & curb!
    if (wetU.info.y > .5 && wetU.headPosL.w > .01 && notSkyW > .01) {
      let flashBoost = 1.0 + 1.65 * wetU.info.z;
      let headFwd = normalize(wetU.headDir.xyz + vec3f(0., 0., 1e-5));
      let beamFwd = normalize(headFwd - wetU.upG.xyz * .20);
      let beamRgt = normalize(wetU.headRight.xyz);
      // Guaranteed skyward +upG orthogonal axis (prevents cross-product handedness sign flip!)
      let beamUp  = normalize(wetU.upG.xyz - beamFwd * dot(wetU.upG.xyz, beamFwd));
      let Vh = normalize(-pSurfW);

      // Compute calibrated surface (gxSurf, gySurf) continuously from pSurfW; classify walls purely by surface normal
      // so horizontal concrete sidewalk pixels can NEVER flip into vertical-wall albedo/gain across a depth/mask seam!
      let dSurfG = pSurfW - wetU.sillG.xyz;
      let gxSurf = dot(dSurfG, wetU.rgtG.xyz);
      let gySurf = dot(dSurfG, wetU.fwdG.xyz);
      let isWallW = 1.0 - isGroundW;

      // Scale dark-asphalt albedo floor cleanly in the pitch-black back alley & clip ONLY behind closed garage sill!
      let backDarkH = smoothstep(-9.0, -1.8, gySurf);
      let garClosedClip = 1.0 - smoothstep(-1.15, 0.20, gySurf) * (1.0 - actS.garageSill.w);
      // Prevent light leaking through the solid 90-deg laundromat corner masonry when carrier is inside the alley
      let alleyBehindCorner = smoothstep(-22.5, -21.5, wetU.carrierFoot.y) * smoothstep(0.05, 0.35, wetU.carrierFoot.x);
      let onFrontFacade = (1.0 - smoothstep(-0.25, 0.12, gxSurf)) * (1.0 - smoothstep(-22.9, -22.2, gySurf));
      let cornerWallVis = 1.0 - alleyBehindCorner * onFrontFacade;
      let surfVisH = garClosedClip * cornerWallVis * notSkyW * tireSeamKeep;

      // Ground keeps its tuned wet-asphalt reflectance; vertical walls use true Marigold IID linear albedo & roughness!
      let albGnd = max(col * 1.48, mix(vec3f(.044), vec3f(.014), backDarkH));
      let matW = select(vec4f(0.0, 0.72, 0.0, 1.0), textureSampleLevel(tMat, smp, uv, 0.), rt.extra.w > .5);
      let rWall = clamp(matW.g, .18, .95);
      let albRawW = select(max(col * 1.65, vec3f(.085)), max(textureSampleLevel(tAlbedo, smp, uv, 0.).rgb, vec3f(.055)), rt.extra.w > .5);
      let albWall = (albRawW / 3.14159265) * 3.10;
      let albH = mix(albGnd, albWall, isWallW);
      let f0Wall = mix(vec3f(.03), albRawW, matW.r);
      let specWallMask = 1.0 - smoothstep(.68, .92, rWall) * (1.0 - matW.r);

      let beamRgb = vec3f(1.00, .95, .86); // authentic 4600K automotive bi-LED projector warmth
      var wallAddH = vec3f(0.0);

      // (a) Front Left & Right Bi-LED Projector Headlamps
      for (var hi = 0; hi < 2; hi++) {
        let hPos = select(wetU.headPosL.xyz, wetU.headPosR.xyz, hi == 1);
        let dH = pSurfW - hPos;
        let dist2H = dot(dH, dH);
        if (dist2H > .03 && dist2H < 56.0) {
          let distH = sqrt(dist2H);
          let dirToP = dH / distH;
          let fwdProj = dot(dirToP, beamFwd);
          if (fwdProj > .20) {
            // Anisotropic ECE/SAE low-beam optical distribution: crisp dual-lamp separation near bumper, smooth overlap downrange!
            let latAng = dot(dirToP, beamRgt) / max(fwdProj, 0.22);
            let vrtAng = dot(dirToP, beamUp)  / max(fwdProj, 0.22);
            let horizFall = exp(-pow(latAng / mix(0.38, 0.46, isWallW), 2.0));
            // Sharp ECE horizontal glare cutoff (beamFwd is pitched -0.20 rad; vrtAng +0.20 rad = true level height on close walls!)
            let coreVertGnd  = (1.0 - smoothstep(0.08, 0.24, vrtAng)) * smoothstep(-0.78, -0.24, vrtAng);
            let coreVertWall = (1.0 - smoothstep(0.18, 0.38, vrtAng)) * smoothstep(-0.88, -0.20, vrtAng);
            let coreVert = mix(coreVertGnd, coreVertWall, isWallW);
            // Distinct crisp projector core per lamp (clearly shows TWO left/right beam cones!)
            let hotspot = exp(-pow(latAng / 0.16, 2.0) - pow((vrtAng + mix(0.06, -0.04, isWallW)) / 0.20, 2.0));
            let corePat = (horizFall * 0.60 + hotspot * 1.20) * coreVert * smoothstep(0.30, 0.56, fwdProj);
            // Realistic automotive projector lens-diffuser scatter above the ECE cutoff on nearby vertical walls
            let lensSpill = exp(-pow(latAng / 0.68, 2.0)) * (1.0 - smoothstep(0.24, 0.85, vrtAng)) * smoothstep(-0.92, -0.18, vrtAng)
                          * smoothstep(0.20, 0.46, fwdProj) * 0.38 * isWallW;
            let pattern = (corePat + lensSpill) * surfVisH;
            if (pattern > .003) {
              // Strict front-facing Lambert on vertical walls (zero back-face bleed through pillars/corners!); grazing wrap only on asphalt
              let ndlRaw = max(dot(gNfW, -dirToP), 0.);
              let ndlH = mix(ndlRaw * .76 + .24, ndlRaw * .88 + .12 * smoothstep(-.05, .25, dot(gNfW, -dirToP)), isWallW);
              let attH = (wetU.headPosL.w * 0.92 * flashBoost * pattern) / (dist2H + mix(.28, .26, isWallW));
              let diffTerm = albH * beamRgb * (attH * ndlH * 1.28);
              // Ground wet specular + wall PBR GGX specular (catches storefront frame, painted stucco & metal meter boxes!)
              let Hh = normalize(-dirToP + Vh);
              let spGnd = beamRgb * (attH * pow(max(dot(gNfW, Hh), 0.), 32.) * ndlRaw * .58);
              let spWall = beamRgb * rtGgxSpec(gNfW, -dirToP, Vh, rWall, f0Wall) * (attH * specWallMask * 1.15);
              let hitRgb = diffTerm + mix(spGnd, spWall, isWallW);
              col += hitRgb * isGroundW;
              wallAddH += hitRgb * isWallW;
            }
          }
        }
      }

      // (b) Rear Left & Right Crimson LED Taillights (warm automotive red spill onto close walls & wet street when backing!)
      let tailRgb = vec3f(1.00, .055, .032);
      for (var ti = 0; ti < 2; ti++) {
        let tPos = select(wetU.headPosL.xyz, wetU.headPosR.xyz, ti == 1) - headFwd * 1.162;
        let dT = pSurfW - tPos;
        let dist2T = dot(dT, dT);
        if (dist2T > .03 && dist2T < 16.0) {
          let distT = sqrt(dist2T);
          let dirToT = dT / distT;
          let rearProj = dot(dirToT, -headFwd);
          if (rearProj > -.12) {
            let coneT = smoothstep(-.12, .40, rearProj);
            let ndlRawT = max(dot(gNfW, -dirToT), 0.);
            let ndlT = mix(ndlRawT * .72 + .28, ndlRawT, isWallW);
            let attT = (mix(0.30, 0.58, isWallW) * coneT * surfVisH) / (dist2T + .22);
            let diffT = albH * tailRgb * (attT * ndlT * 1.35);
            let Ht = normalize(-dirToT + Vh);
            let spGndT = tailRgb * (attT * pow(max(dot(gNfW, Ht), 0.), 24.) * ndlRawT * .42);
            let spWallT = tailRgb * rtGgxSpec(gNfW, -dirToT, Vh, rWall, f0Wall) * (attT * specWallMask * .85);
            let hitT = diffT + mix(spGndT, spWallT, isWallW);
            col += hitT * isGroundW;
            wallAddH += hitT * isWallW;
          }
        }
      }

      // (c) Amber Corner Marker & Honk-Flash Lateral Spill (kisses adjacent wall & curb when close or flashing!)
      let ambGain = 0.085 + 0.68 * wetU.info.z;
      let ambRgb = vec3f(1.00, .44, .04);
      let midSideL = wetU.headPosL.xyz - headFwd * 0.581 - beamRgt * 0.06;
      let midSideR = wetU.headPosR.xyz - headFwd * 0.581 + beamRgt * 0.06;
      for (var si = 0; si < 2; si++) {
        let sPos = select(midSideL, midSideR, si == 1);
        let sOut = select(-beamRgt, beamRgt, si == 1);
        let dS = pSurfW - sPos;
        let dist2S = dot(dS, dS);
        if (dist2S > .03 && dist2S < 9.0) {
          let distS = sqrt(dist2S);
          let dirToS = dS / distS;
          let sideCone = smoothstep(-.35, .25, dot(dirToS, sOut));
          if (sideCone > .01) {
            let ndlRawS = max(dot(gNfW, -dirToS), 0.);
            let ndlS = mix(ndlRawS * .70 + .30, ndlRawS, isWallW);
            let attS = (ambGain * sideCone * surfVisH) / (dist2S + .24);
            let hitS = albH * ambRgb * (attS * ndlS * 1.25);
            col += hitS * isGroundW;
            wallAddH += hitS * isWallW;
          }
        }
      }

      // Gentle filmic shoulder on close-range vertical wall light pools so masonry/stucco grain stays crisp and never clips flat white!
      col += wallAddH / (vec3f(1.0) + wallAddH * 0.52);
    }
  }

  // Grounded base-rim contact AO + subtle static interior window shadow on concrete sidewalk for 3D potted foliage planters.
  // Directional cast shadows from passing car headlights & interactive RT light are rendered via real 1024x1024 3D hardware
  // depth shadow maps (tPalmHeadSh, tPalmRtSh) of the actual swaying 3D palm mesh and applied strictly to each light's direct term!
  if (near > .006 && actS.root.w < -.01) {
    let fEnv = -actS.root.w;
    let pMoGe = posAt(uv, near);
    let dpRough = pMoGe - actS.root.xyz;
    if (dot(dpRough, dpRough) < 4.5) {
      let gNf = decodeN(textureSampleLevel(tGbuf, smp, uv, 0.).rgb);
      let isFl = smoothstep(.38, .72, gNf.y);
      if (isFl > .005) {
        // Analytical sidewalk plane through actS.root.xyz using exact measured street/sidewalk up normal!
        let nSw = normalize(vec3f(-.0195, .9893, -.1447));
        let rayD = normalize(vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.));
        let denSw = dot(rayD, nSw);
        var pFloor = pMoGe;
        if (denSw < -.04) {
          let tSw = dot(actS.root.xyz, nSw) / denSw;
          if (tSw > 6.0 && tSw < 22.0) { pFloor = rayD * tSw; }
        }
        let dp = pFloor - actS.root.xyz;
        // 1. Razor-locked contact AO seam directly underneath pot base (r_base = 0.145m) + subtle canopy ambient occlusion on sidewalk
        let rXZ = length(dp.xz);
        let baseCore = 1. - smoothstep(.115, .185, rXZ);
        let aoBase = (baseCore * .94 + exp(-pow(rXZ / .25, 2.)) * .36 + exp(-pow(rXZ / .58, 2.)) * .14) * isFl;
        // 2. Soft static window-light ambient shadow extending left (-X) across concrete sidewalk when interior lights are on
        let toWin = normalize(vec2f(-1., .18));
        let alW = dot(dp.xz, toWin);
        let peW = length(dp.xz - toWin * alW);
        let shWin = smoothstep(-.05, .14, alW) * exp(-max(alW, 0.) * 1.15) * exp(-pow(peW / (.26 + max(alW, 0.) * .22), 2.)) * .30 * s.lampW.w * isFl;
        let shTot = clamp((aoBase + shWin) * fEnv, 0., .94);
        col *= (1. - shTot);
      }
    }
  }

  // Ground contact shadow under live boots/coat + persistent depressed snow footprints left behind in the snow (01c snow street only!).
  // CRITICAL: Evaluate contact shadows on the EXACT SAME analytical sloped snow-road plane as the actor's boots
  // (using ray-plane intersection through actS.root.y) so planted shadows lock to 0.00 px under boot treads with ZERO MoGe depth drift!
  if (near > .006 && actS.garageSill.z < 1.0 && (actS.footL.w > .001 || actS.footR.w > .5)) {
    let gN = decodeN(textureSampleLevel(tGbuf, smp, uv, 0.).rgb);
    let isSnow = smoothstep(.45, .75, gN.y);
    if (isSnow > .01) {
      let pMoGe = posAt(uv, near);
      // Ray direction per pixel from camera origin: ( (uv.x-0.5)/fx, (0.5-uv.y)/fy, 1 )
      let rDir = vec3f((uv.x - .5) / max(s.cam.x, 1e-4), (.5 - uv.y) / max(s.cam.y, 1e-4), 1.);
      // Intersect pixel ray with exact 3D street terrain (sloped road + 12.5cm raised left pavement + 11.5cm right pavement!)
      let gSlope = vec3f(-.0055, .9951, .0987);
      let planeD = dot(vec3f(actS.root.x, actS.root.y, actS.root.z), gSlope);
      let denom = dot(rDir, gSlope);
      let tPl0 = select(pMoGe.z, planeD / denom, abs(denom) > 1e-4 && (planeD / denom) > 1.5 && (planeD / denom) < 60.);
      let p0 = rDir * tPl0;
      let xCurbL = 4.09 + .280 * (p0.z - 30.0);
      let xCurbR = 7.85 + .328 * (p0.z - 27.3);
      let wPavL = 1. - smoothstep(xCurbL - .06, xCurbL + .08, p0.x);
      let wPavR = smoothstep(xCurbR - .06, xCurbR + .08, p0.x);
      let pavH = .125 * wPavL + .115 * wPavR;
      let planeD1 = planeD + pavH * gSlope.y;
      let tPl = select(pMoGe.z, planeD1 / denom, abs(denom) > 1e-4 && (planeD1 / denom) > 1.5 && (planeD1 / denom) < 60.);
      let pG = select(pMoGe, rDir * tPl, abs(tPl - pMoGe.z) < 3.5);
      var shMul = 1.;
      if (actS.footL.w > .001) {
        // Photographic soft dusk-fog snow contact occlusion:
        // - Tight, soft cool-indigo contact AO strictly under a PLANTED boot sole (fades cleanly as boot lifts so swinging feet NEVER hover over a dark bar!)
        // - Subtle, wide ambient body + wall-lantern shadow matching real foggy twilight snow shadows (max ~0.46 darkening, NEVER an 88% pitch-black streak!)
        let liftL = max(actS.footL.y, 0.); let liftR = max(actS.footR.y, 0.);
        let lastSi = u32(clamp(actS.footR.w - 1., 0., 63.));
        let fyaw = select(0., actS.steps[lastSi].z, actS.footR.w > .5);
        let cyY = cos(fyaw); let syY = sin(fyaw);
        let fwdOff = vec2f(syY, cyY) * .025;
        let toL = normalize(actS.root.xz - s.lampW.xz);
        // Tight sole-hugging contact AO directly beneath planted boot tread
        let dL = pG.xz - (actS.footL.xz + fwdOff);
        let dR = pG.xz - (actS.footR.xz + fwdOff);
        let lxL = dL.x * cyY - dL.y * syY; let lzL = dL.x * syY + dL.y * cyY;
        let lxR = dR.x * cyY - dR.y * syY; let lzR = dR.x * syY + dR.y * cyY;
        let wL = .072 + liftL * 1.4; let lenL = .125 + liftL * 1.4;
        let wR = .072 + liftR * 1.4; let lenR = .125 + liftR * 1.4;
        let rL = length(vec2f(lxL / wL, lzL / lenL));
        let rR = length(vec2f(lxR / wR, lzR / lenR));
        let dC = (pG.xz - actS.root.xz) / vec2f(.46, .52);
        let pCast = pG.xz - actS.root.xz;
        let along = dot(pCast, toL);
        let perp = length(pCast - toL * along);
        // Diffuse foggy-dusk lantern cast shadow (soft penumbra, low density — never a razor-sharp horizontal plank!)
        let sCast = smoothstep(-.08, .18, along) * exp(-max(along, 0.) * 1.15) * exp(-pow(perp / (.38 + max(along, 0.) * .24), 2.)) * .15 * s.lampW.w;
        // Grounded boot contact AO: crisp when sole touches snow (lift ~ 0), fades fast on lifted swinging foot (exp(-lift * 58))!
        let sL = (exp(-rL * rL * 3.8) * .46 + exp(-rL * rL * 1.1) * .14) * exp(-liftL * 58.);
        let sR = (exp(-rR * rR * 3.8) * .46 + exp(-rR * rR * 1.1) * .14) * exp(-liftR * 58.);
        let sC = exp(-dot(dC, dC) * 1.25) * .12;
        shMul *= 1. - clamp((sL + sR + sC + sCast) * actS.footL.w, 0., .52);
      }
      // Subtle cool-indigo twilight shadow tint matching the photographed street's snow shadows!
      if (shMul < .999) {
        let shC = clamp(shMul, .46, 1.);
        let shRgb = mix(vec3f(.86, .90, 1.08), vec3f(1.), shC) * shC;
        col *= mix(vec3f(1.), shRgb, isSnow);
      }

      // Physically-based 3D snow footprints with 4x stratified pixel-footprint supersampling along the grazing view ray!
      // Eliminates grazing-angle 1-px aliasing completely while preserving crisp 3D cavity depth, raised snow rims,
      // lantern self-shadowing, and live multi-light relief. Tight trail AABB reject keeps >98% of 4K pixels at zero cost!
      let nSt = min(u32(actS.footR.w + .5), 64u);
      let bb = actS.trailBB;
      if (nSt > 0u && denom < -.012 && pG.x >= bb.x - .20 && pG.x <= bb.y + .20 && pG.z >= bb.z - .45 && pG.z <= bb.w + .45) {
        let wLen = max(length(s.wind.xz), 1e-4);
        let windDir = s.wind.xz / wLen;
        // Exact analytical world-XZ span of 1 vertical pixel on the sloped snow road (~0.16 m in Z at 29 m distance)
        let pixStepY = 1. / max(u.res.y * s.cam.y, 1.);
        let dRayY = vec3f(0., -pixStepY, 0.);
        let dP_pix = (dRayY * tPl - rDir * (dot(dRayY * tPl, gSlope) / denom)).xz;
        let dZ_span = clamp(length(dP_pix), .02, .22);
        let dDir = dP_pix / max(length(dP_pix), 1e-5);
        // Also incorporate subtle 3D vertical pit-floor parallax shift (~3.5 cm vertical depth -> ~+3.5 px below rim)
        // by integrating across a slightly taller optical kernel centered on the depressed cavity!
        let offs = array<f32, 4>(-.58, -.19, .19, .58);
        var hAcc = 0.;
        var cavAcc = 0.;
        var dHdxAcc = 0.;
        var dHdzAcc = 0.;
        var anyHit = false;
        let eps = .026;
        for (var k = 0; k < 4; k++) {
          let xzS = pG.xz + dDir * (offs[k] * dZ_span);
          let sf = evalSnowField(xzS, nSt, windDir);
          if (abs(sf.x) > 3e-4 || sf.y > 3e-4) {
            anyHit = true;
            let hXp = evalSnowField(xzS + vec2f(eps, 0.), nSt, windDir).x;
            let hXm = evalSnowField(xzS - vec2f(eps, 0.), nSt, windDir).x;
            let hZp = evalSnowField(xzS + vec2f(0., eps), nSt, windDir).x;
            let hZm = evalSnowField(xzS - vec2f(0., eps), nSt, windDir).x;
            hAcc += sf.x * .25;
            cavAcc += sf.y * .25;
            dHdxAcc += ((hXp - hXm) / (2. * eps)) * .25;
            dHdzAcc += ((hZp - hZm) / (2. * eps)) * .25;
          }
        }
        if (anyHit) {
          let Nfp = normalize(gSlope + vec3f(-dHdxAcc * .92, 0., -dHdzAcc * .92));
          let baseLum = max(dot(col, vec3f(.2126, .7152, .0722)), .015);
          let rimPeak = max(hAcc, 0.);
          let pitDepth = max(cavAcc, max(-hAcc, 0.));

          // 1. Photographic twilight snow-pit hemisphere AO + cool slate-indigo subsurface cavity bounce
          //    (calibrated directly to match the real soft snow tire tracks & dimples in base.jpg — NEVER harsh dark ink dashes!)
          let cavAO = exp(-min(pitDepth, .048) * 9.5);
          let cavTint = mix(vec3f(.82, .88, 1.12), vec3f(1.), cavAO);
          let skyRatio = clamp(Nfp.y / max(gSlope.y, .2), .78, 1.04);
          var fpCol = col * mix(vec3f(1.), cavTint * cavAO * mix(1., skyRatio, .30), isSnow);

          // 2. Soft, physically-calibrated live multi-light snow micro-relief + 1-tap pit self-shadowing
          //    (creamy warm-ivory lantern catchlight on far rims — NEVER harsh pink/peach 1-px streaks!)
          var reliefAdd = vec3f(0.);
          if (s.lampW.w * u.wallI > .001) {
            let dW = s.lampW.xyz - pG;
            let Lw = dW / max(length(dW), .5);
            let hShad = evalSnowField(pG.xz + normalize(Lw.xz) * .08, nSt, windDir).x;
            let visW = 1. - smoothstep(.003, .024, hShad - hAcc);
            let ndW0 = max(dot(gSlope, Lw), .04);
            let ndW1 = max(dot(Nfp, Lw), 0.) * mix(.55, 1., visW);
            let diffW = clamp(ndW1 - ndW0, -.20, .20);
            let kWn = mix(vec3f(1.), s.kW.rgb / max(dot(s.kW.rgb, vec3f(.2126, .7152, .0722)), 1e-4), .40);
            reliefAdd += kWn * (diffW * baseLum * .58 * (1. + rimPeak * 22.));
          }
          if (s.lampF.w * u.farI > .001) {
            let dF = s.lampF.xyz - pG;
            let Lf = dF / max(length(dF), .5);
            let ndF0 = max(dot(gSlope, Lf), .04);
            let ndF1 = max(dot(Nfp, Lf), 0.);
            let diffF = clamp(ndF1 - ndF0, -.18, .18);
            let kFn = mix(vec3f(1.), s.kF.rgb / max(dot(s.kF.rgb, vec3f(.2126, .7152, .0722)), 1e-4), .38);
            reliefAdd += kFn * (diffF * baseLum * .40 * (1. + rimPeak * 18.));
          }
          if (s.head.w > .01) {
            let dH = s.head.xyz - pG;
            let Lh = dH / max(length(dH), .5);
            let shH = beamShape(-Lh);
            if (shH > .01) {
              let hShadH = evalSnowField(pG.xz + normalize(Lh.xz) * .08, nSt, windDir).x;
              let visH = 1. - smoothstep(.003, .024, hShadH - hAcc);
              let ndH0 = max(dot(gSlope, Lh), .03);
              let ndH1 = max(dot(Nfp, Lh), 0.) * mix(.45, 1., visH);
              let diffH = clamp(ndH1 - ndH0, -.22, .32);
              let kHn = mix(vec3f(1.), s.kH.rgb / max(dot(s.kH.rgb, vec3f(.2126, .7152, .0722)), 1e-4), .48);
              reliefAdd += kHn * (diffH * baseLum * shH * s.head.w * 1.25 * (1. + rimPeak * 32.));
            }
          }
          // Soft powdery overhead skylight glow on displaced snow collars
          let rimSky = rimPeak * 5.2 * baseLum * vec3f(.97, .98, 1.05);
          fpCol = clamp(fpCol + (reliefAdd + rimSky) * isSnow, col * .68, col * 1.16);
          col = mix(col, fpCol, isSnow);
        }
      }
    }
  }

  // Physically-based 3D ray-wall contact AO & live directional cast shadows onto the stucco wall for mounted machines!
  // Intersects each pixel's camera ray with the calibrated wall plane (P0, N_plane) to lock shadows to 0.00 px at the seam.
  if (actS.machTc.w > .5 && near > .006 && uv.x > .04 && uv.x < .26 && uv.y > .26 && uv.y < .66) {
    let rDirM = vec3f((uv.x - .5) / max(s.cam.x, 1e-4), (.5 - uv.y) / max(s.cam.y, 1e-4), 1.);
    let Np = actS.machNp.xyz;
    let denM = dot(rDirM, Np);
    if (abs(denM) > 1e-4) {
      let tWall = dot(actS.machP0.xyz, Np) / denM;
      let zWall = s.cam.z / near;
      // Only cast onto the stucco wall plane itself (never onto distant roofs/windows behind the building corner!)
      if (tWall > 2.0 && abs(tWall - zWall) < 2.2) {
        let dP = rDirM * tWall - actS.machP0.xyz;
        let twXZ = normalize(actS.machTc.xz);
        let tx = dot(dP.xz, twXZ);
        let tz = dP.y - tx * actS.machTc.y;
        let Wb = actS.machDim.x; let Db = actS.machDim.y; let Hb = actS.machDim.z;
        if (tx > -Wb - .52 && tx < Wb + .55 && tz > -.42 && tz < Hb + .22) {
          // Exact 2D signed distance to the box's back footprint on the plaster wall
          let qBox = abs(vec2f(tx, tz - Hb * .5)) - vec2f(Wb * .5, Hb * .5);
          let sdBox = length(max(qBox, vec2f(0.))) + min(max(qBox.x, qBox.y), 0.);
          // 1. Tight wall-contact crevice AO hugging the entire steel perimeter & rear mounting pads (2-8 cm soft fade)
          let shContact = exp(-max(sdBox, 0.) * 28.) * .56 + exp(-max(sdBox, 0.) * 10.5) * .20;
          // 2. Overhead dusk-sky soft penumbra cast downward beneath the protruding box & 3 galvanized conduit U-bends
          let qBot = abs(vec2f(tx, tz + .055)) - vec2f(Wb * .47, .070);
          let sdBot = length(max(qBot, vec2f(0.))) + min(max(qBot.x, qBot.y), 0.);
          let shUnder = exp(-max(sdBot, 0.) * 12.5) * .36 * smoothstep(Hb * .25, -.01, tz);
          // 3. Soft ambient drop-shadow right under the overhanging pitched rain hood lip
          let qHood = abs(vec2f(tx, tz - Hb + .015)) - vec2f(Wb * .54, .032);
          let sdHood = length(max(qHood, vec2f(0.))) + min(max(qHood.x, qHood.y), 0.);
          let shHood = exp(-max(sdHood, 0.) * 18.) * .26;
          // 4. Live wall-lantern directional cast shadow to the LEFT (-T_wall) of the protruding box!
          //    Lantern is down the street at (+T, +N), so box depth Db projects ~0.26 m leftward onto the stucco,
          //    modulating live with s.lampW.w (fades out cleanly when wall lantern turns off!).
          let shLenL = Db * 1.12;
          let qLan = abs(vec2f(tx + Wb * .5 + shLenL * .42, tz - Hb * .47)) - vec2f(shLenL * .46, Hb * .46);
          let sdLan = length(max(qLan, vec2f(0.))) + min(max(qLan.x, qLan.y), 0.);
          let shLantern = exp(-max(sdLan, 0.) * 10.0) * .28 * clamp(s.lampW.w * u.wallI, 0., 1.);
          // 5. Dynamic open-door wall shadow (extends softly down/right when the hangar door swings open!)
          var shDoor = 0.;
          let dOpen = actS.machP0.w;
          if (dOpen > .02) {
            let qDr = abs(vec2f(tx - Wb * .5 - .11 * dOpen, tz - Hb * .44)) - vec2f(.14 * dOpen, Hb * .44);
            let sdDr = length(max(qDr, vec2f(0.))) + min(max(qDr.x, qDr.y), 0.);
            shDoor = exp(-max(sdDr, 0.) * 9.0) * .26 * dOpen;
          }
          // 6. Subtle decades-old rainwater runoff / mineral drip stain on the stucco directly below the box & conduits
          //    (matches the real weathering wash beneath the window sills & eaves on the same facade!)
          let dripX = smoothstep(Wb * .62, Wb * .34, abs(tx));
          let dripY = smoothstep(.02, -.04, tz) * exp(-max(-tz, 0.) * 3.8);
          let dripTex = .55 + .45 * vn(vec3f(tx * 22. + 3.1, tz * 4.5, 1.7));
          let shStain = dripX * dripY * dripTex * .14;
          // Combine with realistic dusk shadow density & exact measured violet-indigo stucco shadow chromaticity (R>G, B>R)
          let occ = clamp(1. - (1. - shContact) * (1. - shUnder) * (1. - shHood) * (1. - shLantern) * (1. - shDoor) * (1. - shStain), 0., .76);
          let shMul = 1. - occ;
          let shTint = mix(vec3f(.86, .74, 1.05), vec3f(1.), shMul) * shMul;
          col *= shTint;
        }
      }
    }
  }

  // Subtle near-field 635 nm crimson LED bounce onto immediately adjacent stucco once drone clears the sealed steel bay!
  let bayClearLed = smoothstep(-4.40, -4.14, s.droneLed.x);
  if (s.cam.x > 0. && s.droneLed.w > .001 && bayClearLed > .001 && near > .006) {
    let pSurf = posAt(uv, near);
    let dLedS = s.droneLed.xyz - pSurf;
    let r2S = dot(dLedS, dLedS);
    if (r2S < 1.56) {
      let rS = sqrt(r2S + .10);
      let gS = textureSampleLevel(tGbuf, smp, uv, 0.);
      let nS = decodeN(gS.rgb);
      let ndlS = select(.5, max(dot(nS, dLedS / max(sqrt(r2S), 1e-4)), 0.), gS.a > .05);
      let winS = smoothstep(1.25, .35, sqrt(r2S));
      let baseRef = clamp(col * 1.3 + vec3f(.025), vec3f(.025), vec3f(.50));
      col += baseRef * vec3f(.032, .0010, .0003) * s.droneLed.w * bayClearLed * ndlS * winS * exp(-s.cam.w * rS) / (r2S + .16);
    }
  }

  var glow = vec3f(0.);
  var actMask = 0.;
  if (s.cam.x > 0.) {
    // The scene has been measured (bundle.air): the fog is three-dimensional.
    var zs = 1e4; if (near > .006) { zs = s.cam.z / near; }
    let air = lit(uv, 6.5, near) * 1.02;              // what the fog here is lit by: the scene, heavily blurred
    let j = fract(h21(in.pos.xy) + u.frame * .61803);  // each pixel samples the fog at its own depths, new every frame, so no bands
    let fogMix = clamp(u.fog, 0., 1.);
    col = mix(col, fogAir(col, air, uv, zs, j), fogMix);
    // Volumetric car headlights run independently of fogMix so snow-only clear air (fog=0, snow>0) still scatters the sweeping beam!
    let dirH = vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.);
    let lenH = length(dirH);
    col += headAir(dirH / lenH, min(zs, 90.) * lenH, fract(j + .25));
    // Composite the 4x-MSAA 3D actor at its exact per-pixel depth using:
    //   1. Exact 1/50 s camera-shutter directional motion blur driven by per-pixel ACT2 screen velocity (tActorZ.ba)
    //      so fast-moving door swings & drone drops/unfolds/climbs match the snowflakes' exact shutter window while
    //      stationary/hovering moments stay 100% tack-sharp for readability!
    //   2. Physical thin-lens Depth-of-Field (s.lens: 6mm f/2 focused at 20m) + subtle radial lateral chromatic aberration.
    //   3. Full physical Atmospheric Radiative Transfer Equation (RTE) + live 3D drifting fogAir(za).
    let pxy = vec2i(in.pos.xy);
    let maxP = vec2i(u.res) - vec2i(1);
    let resScale = max(1., u.res.x / 1920.);
    var actCov = actZ.g;
    var vSelf = select(vec2f(0.), actZ.ba / max(actCov, 1e-4), actCov > .01);
    let vSelfLen = length(vSelf);
    var vDom = vSelf;
    var vDomLen = vSelfLen;
    var hasAct = actCov > .002;
    // Check 1-px DoF fringe + sparse 4/8-px shutter-reach ring so fast-moving leading/trailing blur tails extend past silhouette!
    // Scale velocity thresholds by resScale (u.res.x / 1920) so 2x Retina displays match 1080p physical shutter onset.
    let vNeighMin = 1.75 * resScale;
    if (!hasAct || vDomLen < 1.25 * resScale) {
      let nCov = textureLoad(tActorZ, clamp(pxy + vec2i(-1, 0), vec2i(0), maxP), 0).g
               + textureLoad(tActorZ, clamp(pxy + vec2i( 1, 0), vec2i(0), maxP), 0).g
               + textureLoad(tActorZ, clamp(pxy + vec2i( 0,-1), vec2i(0), maxP), 0).g
               + textureLoad(tActorZ, clamp(pxy + vec2i( 0, 1), vec2i(0), maxP), 0).g;
      if (nCov > .02) { hasAct = true; }
      // Check sparse shutter neighborhood for nearby fast-moving actors whose 1/50 s motion tail reaches this pixel
      let mOffs = array<vec2i, 8>(
        vec2i(-4, 0), vec2i(4, 0), vec2i(0, -4), vec2i(0, 4),
        vec2i(-7, -7), vec2i(7, -7), vec2i(-7, 7), vec2i(7, 7)
      );
      for (var mk = 0; mk < 8; mk++) {
        let mz = textureLoad(tActorZ, clamp(pxy + mOffs[mk], vec2i(0), maxP), 0);
        if (mz.g > .02) {
          let mv = mz.ba / mz.g;
          let ml = length(mv);
          if (ml > max(vDomLen, vNeighMin)) {
            vDom = mv; vDomLen = ml;
          }
        }
      }
      if (vDomLen >= vNeighMin) { hasAct = true; }
    }
    actMask = clamp(actCov, 0., 1.);
    if (hasAct) {
      // Estimate local actor depth za
      var zNum = actZ.r;
      var zDen = actZ.g;
      if (zDen < .01) {
        let zL = textureLoad(tActorZ, clamp(pxy + vec2i(-1, 0), vec2i(0), maxP), 0);
        let zR = textureLoad(tActorZ, clamp(pxy + vec2i( 1, 0), vec2i(0), maxP), 0);
        let zU = textureLoad(tActorZ, clamp(pxy + vec2i( 0,-1), vec2i(0), maxP), 0);
        let zD = textureLoad(tActorZ, clamp(pxy + vec2i( 0, 1), vec2i(0), maxP), 0);
        zNum = zL.r + zR.r + zU.r + zD.r;
        zDen = zL.g + zR.g + zU.g + zD.g;
      }
      var za = select(12., zNum / max(zDen, 1e-4), zDen >= .01);
      // NEVER let a far occluded actor bleed DoF or 1/50 s motion-blur ghost streaks onto a closer foreground building wall!
      let fgOccluded = actCov < .01 && zs < za - 1.2;
      // Exact thin-lens Circle of Confusion (in display pixels) + subtle 1-inch sensor base MTF!
      let fPx = s.cam.x * u.res.x;
      let cocPx = fPx * max(s.lens.x, .004) * abs(1. / max(za, 1.) - 1. / max(s.lens.y, 2.));
      let baseMtf = .46 * (u.res.x / 3840.);
      let sigPxRaw = clamp(cocPx * .92 + baseMtf, .35, 1.85);
      // Keep thin foreground botanical leaflets crisp & opaque instead of spreading alpha across DoF halo
      let sigPx = select(sigPxRaw, min(sigPxRaw, .42), actS.root.w < -.01);

      // Smooth continuous blend weight between tack-sharp DoF PSF and 1/50 s directional shutter blur!
      // Interior pixels moving slowly (e.g. distant walker torso or stationary hangar box) NEVER get hijacked by a
      // faster adjacent limb/door, eliminating binary DoF<->MB popping and interior opacity holes.
      let selfSlow = actCov > .35 && vSelfLen < 1.25 * resScale;
      let vEffLen = select(vDomLen, vSelfLen, actCov > .55 && vSelfLen < 2.2 * resScale);
      let mbW = select(smoothstep(1.65 * resScale, 3.4 * resScale, vEffLen), 0., selfSlow);
      var blurred = vec4f(0.);
      var dofBlurred = vec4f(0.);
      if (fgOccluded) {
        blurred = vec4f(0.);
      } else if (mbW < .999) {
        // Stationary / slow-walking actor: crisp 9-tap thin-lens DoF PSF (100% tack-sharp, zero flicker!)
        let stepPx = max(1, i32(round(sigPx * 1.15)));
        let w0 = 1.0;
        let w1 = exp(-.5 * f32(stepPx * stepPx) / max(sigPx * sigPx, .08));
        let w2 = w1 * w1;
        var premSumD = act * w0;
        var wSumA = w0;
        let offs9 = array<vec2i, 8>(
          vec2i(-stepPx, 0), vec2i(stepPx, 0), vec2i(0, -stepPx), vec2i(0, stepPx),
          vec2i(-stepPx, -stepPx), vec2i(stepPx, -stepPx), vec2i(-stepPx, stepPx), vec2i(stepPx, stepPx)
        );
        let ws9 = array<f32, 8>(w1, w1, w1, w1, w2, w2, w2, w2);
        for (var k = 0; k < 8; k++) {
          let sTap = textureLoad(tActor, clamp(pxy + offs9[k], vec2i(0), maxP), 0);
          premSumD += sTap * ws9[k];
          wSumA += ws9[k];
        }
        dofBlurred = premSumD / wSumA;
      }
      if (!fgOccluded && mbW > .001) {
        // Centered 9-tap 1/50 s directional shutter convolution along [-0.5*vDom .. +0.5*vDom]
        // Only reject truly dead-static wall-carcass taps (< 0.12*resScale) on exterior pixels; on opaque interior
        // pixels, never drop alpha into wSumM so solid bodies can never punch gray background holes!
        let vUse = select(vDom, vSelf, actCov > .55 && vSelfLen > .01 && vSelfLen < 2.2 * resScale);
        let vUseLen = length(vUse);
        let vClamp = vUse * min(1., (18. * resScale) / max(vUseLen, 1e-4));
        let vDir = vClamp / max(length(vClamp), 1e-4);
        let vPerp = vec2f(-vDir.y, vDir.x) * (sigPx * .65);
        let jitAmp = .28 * smoothstep(2.4 * resScale, 6.0 * resScale, vUseLen);
        let isInterior = actCov > .55;
        var premSum = vec4f(0.);
        var wSumM = 0.;
        var zmNum = 0.;
        var zmDen = 0.;
        for (var m = -4; m <= 4; m++) {
          let sFrac = (f32(m) + (j - .5) * jitAmp) / 4.5;
          let offF = vClamp * (sFrac * .5) + vPerp * select(-.5, .5, (m & 1) == 0);
          let q = clamp(pxy + vec2i(round(offF)), vec2i(0), maxP);
          let sTap = textureLoad(tActor, q, 0);
          let zTap = textureLoad(tActorZ, q, 0);
          // Shutter window weight (slight optical shutter-blade bevel at extremes m=+-4 for smooth tails)
          let wt = select(1., .72, abs(m) == 4);
          if (zTap.g > .01) {
            let vTap = zTap.ba / zTap.g;
            let isMov = smoothstep(.10 * resScale, .45 * resScale, length(vTap));
            if (isInterior) {
              // Inside an opaque actor body: keep all moving body taps at full weight, and fall back to center tap
              // instead of zeroing alpha if a tap touches an adjacent dead-static box carcass!
              let tapCol = mix(act, sTap, isMov);
              let tapZ = mix(actZ, zTap, isMov);
              premSum += tapCol * wt;
              zmNum += tapZ.r * wt;
              zmDen += tapZ.g * wt;
            } else {
              let useTap = select(isMov, 1., m == 0 && actCov > .05);
              premSum += sTap * (wt * useTap);
              zmNum += zTap.r * (wt * useTap);
              zmDen += zTap.g * (wt * useTap);
            }
          }
          wSumM += wt;
        }
        let mbBlurred = premSum / max(wSumM, 1e-4);
        blurred = mix(dofBlurred, mbBlurred, mbW);
        if (zmDen > .01) { za = mix(za, zmNum / zmDen, mbW); }
      } else {
        blurred = dofBlurred;
      }
      actMask = clamp(blurred.a, 0., 1.);
      if (actMask > .003) {
        var ac = blurred.rgb / max(blurred.a, 1e-4);
        // True 2D radial lateral chromatic aberration (<=0.25 px R/B micro-shift toward corners, stays active on motion!)
        let radV = (uv - vec2f(.5)) * 2.;
        let radR = length(radV);
        if (radR > .28 && actMask > .15 && u.ipTone.z > .01) {
          let radDir = radV / max(radR, 1e-4);
          let caPx = clamp((radR - .28) * .28 * u.ipTone.z, 0., .25) * (u.res.y / 1080.);
          let caUv = (radDir * caPx) / u.res;
          let sUv = in.pos.xy / u.res;
          let sCaR = textureSampleLevel(tActor, smp, clamp(sUv + caUv, vec2f(.001), vec2f(.999)), 0.);
          let sCaB = textureSampleLevel(tActor, smp, clamp(sUv - caUv, vec2f(.001), vec2f(.999)), 0.);
          if (sCaR.a > .25) { ac.r = mix(ac.r, sCaR.r / sCaR.a, .55); }
          if (sCaB.a > .25) { ac.b = mix(ac.b, sCaB.b / sCaB.a, .65); }
        }
        // 1. Spectral Rayleigh+Mie extinction T_rgb(za):
        //    - Sheltered street canyon (near wall hangar & walker): matched to plate darks (~0.0076 /m).
        //    - Open upper air / above-roof snowfall curtain (uv.y < 0.42, za > 13.5m): smoothly transitions to the
        //      scene's true measured fog_sigma (~0.025..0.030 /m scaled by live snowfall & fog), so a dark flying craft
        //      soaring above the roof into falling snow & mist naturally softens into the twilight sky haze!
        let nightDry = u.camGrade.z;
        let snowCurtain = clamp(u.snow / .4, 0., 2.0);
        let skyOpen = smoothstep(.42, .22, uv.y) * smoothstep(13.5, 22.0, za);
        let farAir = smoothstep(16.0, 32.0, za);
        let openW = clamp(skyOpen * .94 + farAir * .40, 0., 1.) * u.fog;
        // Sheltered dark back-alley behind brick building corner (02a-night-laundry):
        // Prevent mip-6.5 blurred white brick wall (air) & open-street sky mist from veiling dark shadowed actors into glowing grey ghosts!
        let deepAlley = smoothstep(.83, .885, uv.x) * smoothstep(21.5, 25.0, za) * nightDry;
        let sigCanyon = mix(vec3f(.0076, .0062, .0076), vec3f(.0016, .0016, .0020), nightDry);
        let sigOpen = vec3f(.0245, .0225, .0275) * (.55 + .45 * snowCurtain);
        let sigRgb = mix(sigCanyon, sigOpen, openW * (1. - nightDry * .75));
        let T_rgb = exp(-sigRgb * za);
        let L_skyFar = s.amb.rgb * vec3f(1.52, 1.44, 1.16);
        let L_skyMist = mix(mix(mix(air * .88, L_skyFar, .34), air * 1.02, skyOpen), s.amb.rgb * .85 * (1. - deepAlley * .88), nightDry);
        // 2. Mean volumetric foreground airlight from outdoor streetlamps scattering across [0 -> za] in front of actor!
        //    (On clear dry nights where lampW is interior light behind storefront glass, do NOT dump yellow airlight veil onto dark actors!)
        let dirA = vec3f((uv.x - .5) / s.cam.x, -(uv.y - .5) / s.cam.y, 1.);
        let lenA = length(dirA);
        let dnA = dirA / lenA;
        let tmaxA = min(za, 90.) * lenA;
        let veilScale = mix(1., 0., nightDry);
        let L_lampVeil = (lampAirMean(dnA, tmaxA, s.lampW, s.kW, 8, j) * 1.15
                       + lampAirMean(dnA, tmaxA, s.lampF, s.kF, 6, fract(j + .5)) * 1.55) * veilScale;
        // Subtle lens veiling glare (0.9% local defocused surround scatter in winter dusk; 0 in clear dry night)
        let acBaseAtm = ac * T_rgb + (vec3f(1.) - T_rgb) * L_skyMist + L_lampVeil + air * mix(.009, 0., nightDry);
        // 3. Apply live time-varying 3D drifting fog banks + foreground volumetric headlight beam up to actor depth za
        let aFog = mix(acBaseAtm, fogAir(acBaseAtm, air, uv, za, j), fogMix * mix(1., .22 * (1. - deepAlley), nightDry))
                 + headAir(dnA, tmaxA, fract(j + .25));
        col = mix(col, aFog, actMask);
      }
    }
    // Restrained physical f/2 camera-lens optical halation PSF around blazing HDR 3D neon tubes (strictly scoped to
    // the OPEN sign screen ROI when neon is active -> 0.00 ms everywhere else, zero effect on 01c-dusk-corner or when OFF!).
    // Driven purely by linear HDR excess radiance (> 1.15) from tActor:
    //   - Automatically preserves warm cream-white tube centers with pure saturated cherry-crimson & cobalt-blue optical halos
    //   - Automatically vanishes per-letter when E flickers off or neon turns off, and softens the bottom-left vent pill naturally!
    // Fallback ROI neon halation ONLY when the whole-frame multi-scale optical glare pyramid is turned off (Clean 60fps 3D mode).
    if (u.ipOptics.y < .05 && (u.streamDial.y + u.streamDial.z) > .01 && uv.x > .706 && uv.x < .776 && uv.y > .316 && uv.y < .426) {
      let r1 = max(1.0, 1.70 * resScale);
      let r2 = max(2.0, 4.30 * resScale);
      let r3 = max(4.0, 8.20 * resScale);
      let dirs8 = array<vec2f, 8>(
        vec2f(1., 0.), vec2f(-1., 0.), vec2f(0., 1.), vec2f(0., -1.),
        vec2f(.7071, .7071), vec2f(-.7071, .7071), vec2f(.7071, -.7071), vec2f(-.7071, -.7071)
      );
      var h1 = vec3f(0.);
      var h2 = vec3f(0.);
      var h3 = vec3f(0.);
      for (var k = 0; k < 8; k++) {
        let t1 = textureLoad(tActor, clamp(pxy + vec2i(round(dirs8[k] * r1)), vec2i(0), maxP), 0);
        let t2 = textureLoad(tActor, clamp(pxy + vec2i(round(dirs8[k] * r2)), vec2i(0), maxP), 0);
        let t3 = textureLoad(tActor, clamp(pxy + vec2i(round(dirs8[k] * r3)), vec2i(0), maxP), 0);
        h1 += max(t1.rgb - vec3f(1.25) * t1.a, vec3f(0.));
        h2 += max(t2.rgb - vec3f(1.25) * t2.a, vec3f(0.));
        h3 += max(t3.rgb - vec3f(1.25) * t3.a, vec3f(0.));
      }
      // Average each ring and apply true spectral glass-neon halation chromaticity (640 nm cherry-red & 465 nm electric cobalt-blue)
      // Calibrated side-by-side against 5.5K plate.jpg (restrained physical f/2 lens PSF, zero exaggerated glow!).
      let halRaw = h1 * (.066 / 8.) + h2 * (.032 / 8.) + h3 * (.0070 / 8.);
      let halRed = vec3f(1.0, .012, .016) * halRaw.r;
      let halBlue = vec3f(.018, .165, 1.0) * (halRaw.b * 1.25);
      col += halRed + halBlue;
    }
    // Subtle cold-air breath wisp drifting downwind from the actor's mouth (backlit by lantern & headlights).
    if (actS.root.w > .005 && actS.footL.w > .01) {
      let bp = actS.mouth.w;
      let bPos = actS.mouth.xyz + s.wind.xyz * (bp * .45) + vec3f(0., bp * .16, 0.);
      let bUv = vec2f(.5 + s.cam.x * bPos.x / bPos.z, .5 - s.cam.y * bPos.y / bPos.z);
      let bRad = (.07 + bp * .20) / bPos.z;
      let bd = (uv - bUv) * vec2f(1., s.cam.x / s.cam.y);
      let bDist = length(bd) / max(bRad, 1e-4);
      if (bDist < 1.8 && bPos.z < zs) {
        let wNoise = .6 + .4 * vn(vec3f(uv * 32. + vec2f(u.t * .7, -u.t * .4), bp * 3.));
        let bAlpha = exp(-bDist * bDist * 1.8) * wNoise * actS.root.w * .14 * exp(-s.cam.w * bPos.z);
        let dW = s.lampW.xyz - bPos; let rW = length(dW);
        let bCol = s.amb.rgb * .55 + s.kW.rgb * s.lampW.w * exp(-s.cam.w * rW) / (rW * rW + .5) * .6;
        col = mix(col, bCol, clamp(bAlpha, 0., .35));
      }
    }
    // A cable hangs in the fog at its own distance, not at that of the sky behind it: fog it there, then lay it over.
    // (Fogged as part of the sky it lost or gained contrast as if it were 90 m away, and went black when the air cleared.)
    if (cab.a > .002) { let cc = cab.rgb / cab.a; let zc = textureLoad(tCableZ, vec2i(in.pos.xy), 0).r / cab.a; col = mix(col, mix(cc, fogAir(cc, air, uv, zc, j), u.fog), cab.a); }
  } else {
    col = col * (1. - actZ.g) + act.rgb;
    col = col * (1. - cab.a) + cab.rgb;
    let drift = u.t * .012 + .02 * u.path;       // path: how far the wind has carried the air (its speed, summed over time)
    let q = vec3f(uv.x * 2.4 * iar + drift, uv.y * 2.4 - drift * .15, u.t * .021);
    let bank = fbm(q + dist * 1.7) - .47;               // signed, about -0.25 .. 0.3
    let wisp = fbm(q * 3.1 + vec3f(drift * 2.3, 0., 4.)) - .47;
    let reach = smoothstep(.12, .75, dist);
    let air = lit(uv, 6.5, near) * 1.02;                // what the fog here is lit by: the scene, heavily blurred
    let a = u.fog * reach * (bank * .55 + wisp * .2);
    col = mix(col, air, clamp(a, -.35, .5));
    // Glow in the air around the lamps breathes with the banks passing through it.
    glow = light(tWall, uv, 5.) * u.wallI + light(tFar, uv, 4.) * u.farI;
    col += glow * u.fog * (.10 + .5 * (bank + wisp * .6)) * (.35 + reach);
  }
  // Halation (occluded cleanly by opaque foreground 3D actors so background lamp/snow glow never bleeds through!).
  col += (light(tWall, uv, 3.) * u.wallTint.rgb * u.wallI + light(tFar, uv, 3.) * u.farTint.rgb * u.farI + light(tAlley, uv, 3.) * u.camGrade.w) * .05 * (1. - actMask);
  // Real-time 3D volumetric god-rays + depth-occluded physical light orb for interactive RT light!
  let zOccRt = select(select(1e4, s.cam.z / near, near > .006), min(select(1e4, s.cam.z / near, near > .006), actZ.r / max(actZ.g, 1e-4)), actZ.g > .35);
  col = applyRtAirAndOrb(col, uv, zOccRt, jRt);
  // Subtle physical f/2 lens halation pinpoint around the flying drone's 635 nm crimson micro-LED
  // (occluded behind roof via tDepth AND gated by bayClearLed so it never bleeds over the opaque steel hangar walls!).
  if (s.cam.x > 0. && s.droneLed.w > .001 && bayClearLed > .001 && s.droneLed.z > .8) {
    let ledUv = vec2f(.5 + s.cam.x * s.droneLed.x / s.droneLed.z, .5 - s.cam.y * s.droneLed.y / s.droneLed.z);
    let ledInv = textureSampleLevel(tDepth, smp, ledUv, 0.).r;
    let ledZs = select(1e4, s.cam.z / ledInv, ledInv > .006);
    if (s.droneLed.z < ledZs + .18) {
      let dLedSc = (uv - ledUv) * vec2f(1., s.cam.x / s.cam.y);
      let dLedPx = length(dLedSc) * s.cam.x * u.res.x;
      let zScale = 12. / max(s.droneLed.z, 4.);
      let rCore = max(.95, 1.45 * zScale);
      let rAura = max(3.6, 7.0 * zScale) * (1. + .45 * u.fog);
      let hCore = exp(-(dLedPx * dLedPx) / (2. * rCore * rCore));
      let hAura = exp(-dLedPx / rAura) * (.10 + .18 * u.fog);
      let ledAtt = exp(-s.cam.w * s.droneLed.z * .85) * s.droneLed.w * bayClearLed;
      col += vec3f(.32, .009, .0028) * (hCore * .52 + hAura * .14) * ledAtt * clamp(zScale, .45, 1.0);
    }
  }
  // Crisp 6000K white smartphone LED camera flash pinpoint + tight CCTV optical lens halation
  // (3-frame burst during alley_courier proof-of-delivery photo at the garage threshold).
  if (s.cam.x > 0. && s.phoneFlash.w > .02 && s.phoneFlash.z > 2.0) {
    let flUv = vec2f(.5 + s.cam.x * s.phoneFlash.x / s.phoneFlash.z, .5 - s.cam.y * s.phoneFlash.y / s.phoneFlash.z);
    let flInv = textureSampleLevel(tDepth, smp, flUv, 0.).r;
    let flZs = select(1e4, s.cam.z / flInv, flInv > .006);
    // Check live actor depth at the flash pinpoint so the courier's head/hood naturally blocks direct LED line-of-sight when behind him!
    let flPx = vec2i(clamp(flUv * s.res, vec2f(0.), s.res - vec2f(1.)));
    let flActZ = textureLoad(tActorZ, flPx, 0);
    let actBlocksLed = (flActZ.g > .5 && flActZ.r > 1.0 && flActZ.r < s.phoneFlash.z - .14);
    if (s.phoneFlash.z < flZs + .55 && !actBlocksLed) {
      let dFlSc = (uv - flUv) * vec2f(1., s.cam.x / s.cam.y);
      let dFlRef = length(dFlSc) * s.cam.x * 1920.;
      let hCore  = exp(-(dFlRef * dFlRef) / (2. * 1.7 * 1.7));
      let hHalo  = exp(-dFlRef / (8.5 * (1. + .28 * u.fog)));
      let hBloom = exp(-dFlRef / (28.0 * (1. + .30 * u.fog)));
      let flAtt  = exp(-s.cam.w * s.phoneFlash.z * .42) * s.phoneFlash.w;
      col += vec3f(.95, .98, 1.06) * (hCore * 2.5 + hHalo * .30 + hBloom * .032) * flAtt;
    }
  }
  // The lamps themselves are far brighter than anything they light: a sensor exposed for this street clips them.
  let ew = light(tWall, uv, 0.) * u.wallTint.rgb; let ef = light(tFar, uv, 0.) * u.farTint.rgb;
  // The clipped glass was recorded as white, but that is the sensor, not the lamp: what is added above the clip has the
  // lamp's own colour (measured from the wall it lights), so a lamp that dims goes orange and dull, not grey.
  var hw = ew; var hf = ef;
  if (s.cam.x > 0.) {
    let kWMax = max(s.kW.r, max(s.kW.g, s.kW.b));
    let kFMax = max(s.kF.r, max(s.kF.g, s.kF.b));
    if (kWMax > 1e-6) { hw = s.kW.rgb / kWMax * dot(ew, vec3f(.3333)); }
    if (kFMax > 1e-6) { hf = s.kF.rgb / kFMax * dot(ef, vec3f(.3333)); }
  }
  col += (hw * u.wallI * u.wallTint.w * smoothstep(.22, .6, dot(ew, vec3f(.3333))) + hf * u.farI * u.farTint.w * smoothstep(.45, .8, dot(ef, vec3f(.3333)))) * (1. - actMask);
  return vec4f(col, 1.);      // linear light; alpha 1 marks the live picture (0: the untouched plate of the split view)
}`;

// Pass 2.5, multi-scale half-res optical veiling glare pyramid (5 downsample + 4 tent upsample passes).
const GLARE_DOWN = `
@group(0) @binding(0) var<uniform> p: vec4f;   // invSrcW, invSrcH, passIdx, knee
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tSrc: texture_2d<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let q = vec2f(f32(i & 1u), f32(i >> 1u)) * 4. - 1.;
  return V(vec4f(q, 0., 1.), vec2f(q.x * .5 + .5, .5 - q.y * .5));
}
fn extractGlare(s: vec4f, knee: f32) -> vec3f {
  if (s.a < .5) { return vec3f(0.); }
  let c = max(s.rgb, vec3f(0.));
  let lum = dot(c, vec3f(.2126, .7152, .0722));
  // Soft-knee excess scatter from HDR emitters + subtle broad optical veiling from bright regions (firefly-capped)
  let hi = min(max(c - vec3f(knee), vec3f(0.)) * .95, vec3f(7.5));
  let veil = min(c, vec3f(2.5)) * smoothstep(.16, .88, lum) * .13;
  return hi + veil;
}
@fragment fn fs(in: V) -> @location(0) vec4f {
  let d = p.xy;
  if (p.z < .5) {
    // Pass 0: 4-tap bilinear box extract from full-res linear HDR sceneTex
    let s0 = textureSampleLevel(tSrc, smp, in.uv + vec2f(-d.x, -d.y) * .5, 0.);
    let s1 = textureSampleLevel(tSrc, smp, in.uv + vec2f( d.x, -d.y) * .5, 0.);
    let s2 = textureSampleLevel(tSrc, smp, in.uv + vec2f(-d.x,  d.y) * .5, 0.);
    let s3 = textureSampleLevel(tSrc, smp, in.uv + vec2f( d.x,  d.y) * .5, 0.);
    let sum = (extractGlare(s0, p.w) + extractGlare(s1, p.w) + extractGlare(s2, p.w) + extractGlare(s3, p.w)) * .25;
    return vec4f(sum, 1.);
  }
  // Passes 1..4: anti-flicker Dual-Kawase 5-tap downsample
  let c = textureSampleLevel(tSrc, smp, in.uv, 0.).rgb * .5;
  let k0 = textureSampleLevel(tSrc, smp, in.uv + vec2f(-d.x, -d.y), 0.).rgb;
  let k1 = textureSampleLevel(tSrc, smp, in.uv + vec2f( d.x, -d.y), 0.).rgb;
  let k2 = textureSampleLevel(tSrc, smp, in.uv + vec2f(-d.x,  d.y), 0.).rgb;
  let k3 = textureSampleLevel(tSrc, smp, in.uv + vec2f( d.x,  d.y), 0.).rgb;
  return vec4f(c + (k0 + k1 + k2 + k3) * .125, 1.);
}`;

const GLARE_UP = `
@group(0) @binding(0) var<uniform> p: vec4f;   // invLowW, invLowH, blendW, 0
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tLow: texture_2d<f32>;
@group(0) @binding(3) var tHigh: texture_2d<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let q = vec2f(f32(i & 1u), f32(i >> 1u)) * 4. - 1.;
  return V(vec4f(q, 0., 1.), vec2f(q.x * .5 + .5, .5 - q.y * .5));
}
@fragment fn fs(in: V) -> @location(0) vec4f {
  let d = p.xy;
  let uv = in.uv;
  var acc = textureSampleLevel(tLow, smp, uv, 0.).rgb * 4.;
  acc += (textureSampleLevel(tLow, smp, uv + vec2f(-d.x, 0.), 0.).rgb
        + textureSampleLevel(tLow, smp, uv + vec2f( d.x, 0.), 0.).rgb
        + textureSampleLevel(tLow, smp, uv + vec2f(0., -d.y), 0.).rgb
        + textureSampleLevel(tLow, smp, uv + vec2f(0.,  d.y), 0.).rgb) * 2.;
  acc +=  textureSampleLevel(tLow, smp, uv + vec2f(-d.x, -d.y), 0.).rgb
        + textureSampleLevel(tLow, smp, uv + vec2f( d.x, -d.y), 0.).rgb
        + textureSampleLevel(tLow, smp, uv + vec2f(-d.x,  d.y), 0.).rgb
        + textureSampleLevel(tLow, smp, uv + vec2f( d.x,  d.y), 0.).rgb;
  let hi = textureSampleLevel(tHigh, smp, uv, 0.).rgb;
  return vec4f(hi * p.z + acc * (1. / 16.), 1.);
}`;

// Pass 3, the camera ISP: whole-frame optical MTF blur, multi-scale veiling glare, highlight desaturation shoulder,
// exposure, spatially + temporally correlated CMOS sensor noise (with ping-pong history buffer), and encoding into histTex.
const CAMERA = `
struct U {
  res: vec2f, img: vec2f, t: f32,
  wallI: f32, farI: f32, path: f32, exposure: f32, frame: f32, split: f32, noise: f32, snow: f32, fog: f32,
  evI: f32, evK: f32, evCols: f32, evRows: f32,
  wallTint: vec4f, farTint: vec4f, camGrade: vec4f, cmosDial: vec4f, streamDial: vec4f,
  ipOptics: vec4f, ipTone: vec4f, ipDyn: vec4f,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var tScene: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var tGlare: texture_2d<f32>;
@group(0) @binding(4) var tGlareWide: texture_2d<f32>;
@group(0) @binding(5) var tHist: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4. - 1., 0., 1.); }
fn h11(n: f32) -> f32 { return fract(sin(n) * 43758.5453123); }
fn h21(p: vec2f) -> f32 { var q = fract(p.xyx * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn h23(p: vec2f) -> vec3f { var q = fract(p.xyx * vec3f(.1031, .1030, .0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
fn vn23(p: vec2f) -> vec3f {
  let i = floor(p); var f = fract(p); f = f * f * (3. - 2. * f);
  let a = h23(i); let b = h23(i + vec2f(1., 0.));
  let c = h23(i + vec2f(0., 1.)); let d = h23(i + vec2f(1., 1.));
  return (mix(mix(a, b, f.x), mix(c, d, f.x), f.y) * 2. - 1.) * 1.95;
}
fn toSRGB(c0: vec3f) -> vec3f { let c = max(c0, vec3f(0.)); return mix(c * 12.92, 1.055 * pow(c, vec3f(1. / 2.4)) - .055, step(vec3f(.0031308), c)); }
fn warpCamUv(uv: vec2f) -> vec2f {
  // Unified optical resample: damped mount shudder (px) + subtle edge-safe barrel warp (<=1%), strictly BEFORE noise & OSD!
  var p = uv + vec2f(u.ipDyn.y, u.ipDyn.z) / u.res;
  let k = u.ipDyn.w;
  if (abs(k) > 1e-5) {
    let d = p - vec2f(.5);
    let r2 = dot(d, d);
    // Slight 1/(1+0.5*k) zoom ensures zero black border pixels at frame edges
    let sc = (1. + k * r2) / (1. + .55 * max(k, 0.));
    p = vec2f(.5) + d * sc;
  }
  return clamp(p, vec2f(.5) / u.res, vec2f(1.) - vec2f(.5) / u.res);
}
fn sampleOptics(uv: vec2f, sigPx: f32) -> vec3f {
  let c0 = textureSampleLevel(tScene, smp, uv, 0.).rgb;
  var col = c0;
  if (sigPx >= .02) {
    let ndc = (uv - vec2f(.5)) * 2.;
    let r2 = clamp(dot(ndc, ndc) * .5, 0., 1.);
    let sig = sigPx * (1. + .25 * r2) * (u.res.y / 1080.);
    let stepPx = max(1., sig * 1.15);
    let sEff = sig / stepPx;
    let w1 = exp(-.5 / max(sEff * sEff, .04));
    let w2 = w1 * w1;
    let invRes = vec2f(1.) / u.res;
    let radDir = select(vec2f(1., 0.), normalize(ndc), dot(ndc, ndc) > 1e-4);
    let tanDir = vec2f(-radDir.y, radDir.x);
    let ax = (vec2f(1., 0.) + tanDir * (.22 * r2 * abs(tanDir.x))) * (stepPx * invRes);
    let ay = (vec2f(0., 1.) + tanDir * (.22 * r2 * abs(tanDir.y))) * (stepPx * invRes);
    let c1 = textureSampleLevel(tScene, smp, uv + vec2f(ax.x, 0.), 0.).rgb
           + textureSampleLevel(tScene, smp, uv - vec2f(ax.x, 0.), 0.).rgb
           + textureSampleLevel(tScene, smp, uv + vec2f(0., ay.y), 0.).rgb
           + textureSampleLevel(tScene, smp, uv - vec2f(0., ay.y), 0.).rgb;
    let c2 = textureSampleLevel(tScene, smp, uv + vec2f( ax.x,  ay.y), 0.).rgb
           + textureSampleLevel(tScene, smp, uv + vec2f(-ax.x,  ay.y), 0.).rgb
           + textureSampleLevel(tScene, smp, uv + vec2f( ax.x, -ay.y), 0.).rgb
           + textureSampleLevel(tScene, smp, uv + vec2f(-ax.x, -ay.y), 0.).rgb;
    col = (c0 + c1 * w1 + c2 * w2) / (1. + 4. * w1 + 4. * w2);
  }
  // Barely perceptible whole-frame corner lateral CA (<=0.22 px R/B radial micro-shift when barrel optics active)
  if (abs(u.ipDyn.w) > 1e-5 && u.ipTone.z > .01) {
    let ndcC = (uv - vec2f(.5)) * 2.;
    let rr = length(ndcC);
    if (rr > .42) {
      let rDir = ndcC / max(rr, 1e-4);
      let caPx = clamp((rr - .42) * .26 * u.ipTone.z, 0., .22) * (u.res.y / 1080.);
      let caUv = (rDir * caPx) / u.res;
      let rS = textureSampleLevel(tScene, smp, clamp(uv + caUv * .45, vec2f(.001), vec2f(.999)), 0.).r;
      let bS = textureSampleLevel(tScene, smp, clamp(uv - caUv, vec2f(.001), vec2f(.999)), 0.).b;
      col.r = mix(col.r, rS, .45);
      col.b = mix(col.b, bS, .60);
    }
  }
  return col;
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let ip = vec2i(pos.xy);
  let mx = vec2i(u.res) - vec2i(1);
  let s = textureLoad(tScene, ip, 0);
  if (s.a < .5) { return vec4f(toSRGB(s.rgb), 0.); }
  let uvRaw = pos.xy / u.res;
  let uv = warpCamUv(uvRaw);
  let v = vec2f(pos.x, u.res.y - pos.y) / u.res;
  let mtfSig = max(u.ipOptics.x, 0.);
  let hasWarp = abs(u.ipDyn.y) + abs(u.ipDyn.z) + abs(u.ipDyn.w) > 1e-5;
  var col = select(s.rgb, sampleOptics(uv, mtfSig), mtfSig > .02 || hasWarp);
  // Multi-scale optical veiling glare + physical lens veil floor
  let glareStr = max(u.ipOptics.y, 0.);
  if (glareStr > .001) {
    let gLocal = textureSampleLevel(tGlare, smp, uv, 0.).rgb;
    let gWide = textureSampleLevel(tGlareWide, smp, uv, 0.).rgb;
    col += gLocal * (.042 * glareStr) + gWide * (.011 * glareStr);
    let meanLift = max(dot(gWide, vec3f(.2126, .7152, .0722)), .08);
    col += vec3f(u.ipTone.x * glareStr * (.42 + .58 * meanLift));
  }
  let aeGain = max(u.ipDyn.x, .5);
  col = max(col * (u.exposure * aeGain), vec3f(0.));
  // Subtle CMOS highlight white-desaturation shoulder strictly above linear 0.92 (leaves midtones & plate untouched)
  let hiMax = max(col.r, max(col.g, col.b));
  if (hiMax > .92 && glareStr > .001) {
    let over = hiMax - .92;
    let desat = 1. - exp(-over * .55 * min(glareStr, 1.5));
    let compHi = .92 + over / (1. + over * .85);
    let lumHi = dot(col, vec3f(.2126, .7152, .0722));
    col = mix(col, vec3f(lumHi), desat * .55) * (compHi / max(hiMax, 1e-4));
  }
  var srgb = toSRGB(col);
  let lumaW = vec3f(.299, .587, .114);
  if (u.noise > 0.) {
    // Real camera ISP chroma noise reduction: edge-preserving 3x3 (stride 2) bilateral filter on (Cb, Cr) only.
    let y0 = dot(srgb, lumaW);
    var cSum = srgb - vec3f(y0);
    var wSum = 1.;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        if (dx == 0 && dy == 0) { continue; }
        let q = clamp(ip + vec2i(dx * 2, dy * 2), vec2i(0), mx);
        let sq = toSRGB(max(textureLoad(tScene, q, 0).rgb * u.exposure, vec3f(0.)));
        let yq = dot(sq, lumaW);
        let dy2 = (yq - y0) * (yq - y0);
        let w = exp(-dy2 * 900.);
        cSum += (sq - vec3f(yq)) * w;
        wSum += w;
      }
    }
    srgb = clamp(vec3f(y0) + cSum / wSum, vec3f(0.), vec3f(1.));
  }
  let srgbClean = srgb;
  let yClean = dot(srgbClean, lumaW);
  if (u.noise > 0.) {
    let px = floor(v * u.res);
    let Y = max(dot(col, vec3f(.2126, .7152, .0722)), 0.);
    let iso = max(u.camGrade.y, .01);
    let nightMode = u.camGrade.z;
    let isIpMode = u.ipOptics.w > .5;
    if (isIpMode) {
      // Spatially correlated IP stream sensor + ISP 3DNR noise (3.0px + 8.5px luma correlation, 9.5px soft chroma blotches)
      let fSeed = u.frame * 19.37;
      let nMid = vn23(px / 3.0 + vec2f(fSeed * 1.13, fSeed * .71));
      let nLow = vn23(px / 8.5 + vec2f(fSeed * .53 + 41.7, fSeed * .97 + 19.3));
      let nFin = (h23(px + u.frame * 17.13) + h23(px + 91.7 + u.frame * 29.71) - 1.) * 1.10;
      let gCorr = (nMid * .46 + nLow * .52 + nFin * .08) * .82;
      let lumN = dot(gCorr, lumaW);
      let nChrRaw = vn23(px / 9.5 + vec2f(fSeed * .83 + 113.1, fSeed * .41 + 67.9));
      let chrBlotch = (nChrRaw - vec3f(dot(nChrRaw, lumaW))) * .85;
      let chrDial = max(u.cmosDial.x, 0.);
      let rowDial = max(u.cmosDial.y, 0.);
      let pedDial = max(u.cmosDial.z, 0.);
      if (nightMode > .01) {
        let rowH = (h11(px.y * 1.37 + u.frame * 53.19) + h11(px.y * 2.91 + u.frame * 19.73) - 1.) * .707;
        let darkW = exp(-Y * 45.);
        // Calibrated low-light STARVIS IP sensor: neutral luma shot+read grain (darkLumSD ~2.5) + soft 9.5px chroma blotches (darkChrSD ~0.45)
        let cLin = max(col, vec3f(0.));
        let sigL = sqrt(Y * .00014 + .0000048) * iso * u.noise;
        let lumAdd = vec3f(lumN + rowH * .08 * rowDial * darkW) * sigL;
        let chrAdd = chrBlotch * vec3f(1.10, .92, 1.18) * (sigL * mix(.12, .22, darkW) * chrDial);
        let ped = vec3f(.00018) * pedDial * darkW * u.noise;
        let sNoisy = toSRGB(max(cLin + ped + lumAdd + chrAdd, vec3f(0.)));
        let sCleanL = toSRGB(cLin);
        srgb = clamp(srgb + (sNoisy - sCleanL) * nightMode, vec3f(0.), vec3f(1.));
      } else {
        let sig = toSRGB(vec3f(Y + sqrt(Y * .00048 + .0000055) * iso)).x - toSRGB(vec3f(Y)).x;
        let chr = chrBlotch * vec3f(.065, .060, .085) * chrDial;
        srgb = clamp(srgb + (vec3f(lumN) + chr) * sig * u.noise, vec3f(0.), vec3f(1.));
      }
      // Variance-preserving temporal history carry-over (e_t = sqrt(1-a^2)*n_t + a*e_{t-1}) with clean-luma motion gate
      let tempA = clamp(u.ipOptics.z, 0., .85);
      if (tempA > .01 && u.ipTone.y > .5) {
        let prev = textureLoad(tHist, ip, 0);
        if (prev.a > .02) {
          let prevYClean = (prev.a - .05) / .95;
          let dyClean = abs(yClean - prevYClean);
          let prevResid = prev.rgb - srgbClean;
          let dRgb = length(prevResid);
          let staticW = exp(-dyClean * dyClean * 3600.) * (1. - smoothstep(.09, .22, dRgb));
          let hA = tempA * staticW;
          let curW = sqrt(max(1. - hA * hA, .08));
          let newResid = srgb - srgbClean;
          srgb = clamp(srgbClean + newResid * curW + prevResid * hA, vec3f(0.), vec3f(1.));
        }
      }
    } else {
      // Legacy Clean-60fps 3D noise profile (100% reversible A/B!)
      let n1 = h23(px + u.frame * 17.13); let n2 = h23(px + 91.7 + u.frame * 29.71);
      var g = (n1 + n2 + h23(px + 13.3 + u.frame * 7.9) - 1.5) * 2.;
      let q1 = px + vec2f(1., 0.); let q2 = px + vec2f(0., 1.); let q3 = px - vec2f(1., 0.); let q4 = px - vec2f(0., 1.);
      let nb = h23(q1 + u.frame * 17.13) + h23(q2 + u.frame * 17.13) + h23(q3 + u.frame * 17.13) + h23(q4 + u.frame * 17.13) - 2.;
      g = g * .93 + nb * 3.464 * .18;
      let lum = dot(g, vec3f(.3333));
      if (nightMode > .01) {
        let gN = g * .577;
        let rowH = (h11(px.y * 1.37 + u.frame * 53.19) + h11(px.y * 2.91 + u.frame * 19.73) - 1.) * .707;
        let lumN = dot(gN, lumaW);
        let chrN = gN - vec3f(lumN);
        let px2 = floor(px * .5);
        let cCoarse = (h23(px2 + u.frame * 23.17) + h23(px2 + 41.3 + u.frame * 11.41) - 1.) * .85;
        let cCoarseChr = cCoarse - vec3f(dot(cCoarse, vec3f(.3333)));
        let darkW = exp(-Y * 45.);
        let chrDial = max(u.cmosDial.x, 0.);
        let rowDial = max(u.cmosDial.y, 0.);
        let pedDial = max(u.cmosDial.z, 0.);
        let bayerN = vec3f(lumN + rowH * .15 * rowDial * darkW) + mix(chrN * .28, chrN * .58 + cCoarseChr * .46, darkW) * chrDial;
        let cLin = max(col, vec3f(0.));
        let wbGain = vec3f(1.22, .88, 1.42);
        let sigLin = sqrt(cLin * .00028 + vec3f(.000048)) * wbGain * iso * u.noise;
        let ped = vec3f(.00045) * pedDial * darkW * u.noise;
        let sNoisy = toSRGB(max(cLin + ped + bayerN * sigLin, vec3f(0.)));
        let sCleanL = toSRGB(cLin);
        srgb = clamp(srgb + (sNoisy - sCleanL) * nightMode, vec3f(0.), vec3f(1.));
      } else {
        let sig = toSRGB(vec3f(Y + sqrt(Y * .00072 + .000008) * iso)).x - toSRGB(vec3f(Y)).x;
        let chr = (g - vec3f(lum)) * vec3f(.035, .035, .055) * max(u.cmosDial.x, 0.);
        srgb = clamp(srgb + (vec3f(lum) + chr) * sig * u.noise, vec3f(0.), vec3f(1.));
      }
    }
  }
  // Optional CCTV ISP edge-sharpening (luma-only Laplacian from clean optical neighbors, never restores pre-NR chroma)
  let shp = u.cmosDial.w;
  if (shp > .005) {
    let invR = vec2f(1.) / u.res;
    let yL = dot(toSRGB(max(sampleOptics(uv - vec2f(invR.x, 0.), mtfSig * .5) * u.exposure, vec3f(0.))), lumaW);
    let yR = dot(toSRGB(max(sampleOptics(uv + vec2f(invR.x, 0.), mtfSig * .5) * u.exposure, vec3f(0.))), lumaW);
    let yU = dot(toSRGB(max(sampleOptics(uv - vec2f(0., invR.y), mtfSig * .5) * u.exposure, vec3f(0.))), lumaW);
    let yD = dot(toSRGB(max(sampleOptics(uv + vec2f(0., invR.y), mtfSig * .5) * u.exposure, vec3f(0.))), lumaW);
    let lapY = yClean - (yL + yR + yU + yD) * .25;
    let eGate = smoothstep(.018, .085, abs(lapY));
    srgb = clamp(srgb + vec3f(lapY * shp * 1.35 * eGate), vec3f(0.), vec3f(1.));
  }
  // Optional RTSP / H.264-H.265 low-bitrate compression simulation (u.streamDial.x in 0..1; reads post-NR srgbClean)
  let comp = clamp(u.streamDial.x, 0., 1.);
  if (comp > .005) {
    let yCur = dot(srgb, lumaW);
    let blkSz = select(8, 16, comp > .72);
    let bOrg = (ip / vec2i(blkSz)) * vec2i(blkSz);
    let bAvg = (
      toSRGB(max(textureLoad(tScene, clamp(bOrg + vec2i(2, 2), vec2i(0), mx), 0).rgb * u.exposure, vec3f(0.))) +
      toSRGB(max(textureLoad(tScene, clamp(bOrg + vec2i(blkSz - 2, 2), vec2i(0), mx), 0).rgb * u.exposure, vec3f(0.))) +
      toSRGB(max(textureLoad(tScene, clamp(bOrg + vec2i(2, blkSz - 2), vec2i(0), mx), 0).rgb * u.exposure, vec3f(0.))) +
      toSRGB(max(textureLoad(tScene, clamp(bOrg + vec2i(blkSz - 2, blkSz - 2), vec2i(0), mx), 0).rgb * u.exposure, vec3f(0.)))
    ) * .25;
    let bVar = length(srgbClean - bAvg);
    let gopPhase = fract(u.frame / 60.);
    let gopPump = .78 + .22 * smoothstep(0., .25, gopPhase);
    let flatMask = 1. - smoothstep(.015, .06 + comp * .14, bVar);
    let darkBoost = mix(1., 1.65, exp(-yCur * 6.));
    let blkW = clamp(comp * comp * .82 * flatMask * darkBoost * gopPump, 0., .88);
    let qSteps = mix(96., 18., comp * comp);
    let bQuant = floor(bAvg * qSteps + .5) / qSteps;
    let bNoise = (h21(vec2f(bOrg) + floor(u.frame / 8.) * 13.7) - .5) * .018 * comp * comp * darkBoost;
    srgb = clamp(mix(srgb, bQuant + vec3f(bNoise), blkW), vec3f(0.), vec3f(1.));
  }
  // Optional documentary surveillance-camera saturation grade (1.0 = untouched plate saturation).
  if (abs(u.camGrade.x - 1.) > .001) {
    let sy = dot(srgb, vec3f(.2126, .7152, .0722));
    srgb = clamp(mix(vec3f(sy), srgb, u.camGrade.x), vec3f(0.), vec3f(1.));
  }
  return vec4f(srgb, .05 + .95 * clamp(yClean, 0., 1.));
}`;

// Pass 4, present to swapchain: filtered 2x2 4:2:0 chroma subsampling + clean 1080p->display scaling + final 8-bit dither.
// Also reused alone by presentHeld() on intermediate display refreshes between 25/30 fps capture ticks!
const PRESENT = `
struct U {
  res: vec2f, img: vec2f, t: f32,
  wallI: f32, farI: f32, path: f32, exposure: f32, frame: f32, split: f32, noise: f32, snow: f32, fog: f32,
  evI: f32, evK: f32, evCols: f32, evRows: f32,
  wallTint: vec4f, farTint: vec4f, camGrade: vec4f, cmosDial: vec4f, streamDial: vec4f,
  ipOptics: vec4f, ipTone: vec4f, ipDyn: vec4f,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tPresent: texture_2d<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let q = vec2f(f32(i & 1u), f32(i >> 1u)) * 4. - 1.;
  return V(vec4f(q, 0., 1.), vec2f(q.x * .5 + .5, .5 - q.y * .5));
}
fn h21(p: vec2f) -> f32 { var q = fract(p.xyx * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
@fragment fn fs(in: V) -> @location(0) vec4f {
  let s = textureSampleLevel(tPresent, smp, in.uv, 0.);
  var outCol = s.rgb;
  if (u.ipOptics.w > .01 && s.a > .02) {
    // True filtered 2x2 4:2:0 chroma subsampling in sensor pixel space (exact 4-texel box average via 1 bilinear tap)
    let invR = vec2f(1.) / u.res;
    let cellCtr = clamp((floor(in.uv * u.res * .5) * 2. + vec2f(1.)) * invR, invR * .5, vec2f(1.) - invR * .5);
    let c420 = textureSampleLevel(tPresent, smp, cellCtr, 0.).rgb;
    let lw = vec3f(.299, .587, .114);
    let y0 = dot(outCol, lw);
    let y4 = dot(c420, lw);
    let subW = clamp(u.ipOptics.w, 0., 1.);
    outCol = clamp(vec3f(y0) + mix(outCol - vec3f(y0), c420 - vec3f(y4), subW), vec3f(0.), vec3f(1.));
  }
  return vec4f(outCol + (h21(vec2f(in.pos.x, u.res.y - in.pos.y) + u.frame) - .5) / 255., 1.);
}`;

// Pass 2, the snow. Each flake is a particle in camera space (x right, y up, z forward, metres), in a box of air in
// front of the lens. Its place is simulated (FLY, below): every frame it moves with the wind where it is.
//   place      from the simulation, plus its own flutter
//   light      the sky's light on it, plus each lamp's by distance (strength measured from the plate, stages/air.py)
//              with the forward peak of light scattered by ice; then the fog between it and the lens
//   lens       hidden when the street's depth says a wall is in front of it; drawn as the lens would record it: a
//              disc of blur that grows away from the focus distance, smeared along its motion over the exposure.
//              Its light is spread over that footprint, which is why near flakes are large, faint and translucent.
// Pass 0, the cables: each is a 3D curve (bundle.cables, stages/cables.py) that web/cables.js swings in the wind. Its
// look is the photograph's own: how much of each pixel the cable covered was lifted from the plate into a straightened
// strip (bundle cables.png), and the strip is laid along the curve where it is now, with the cable's measured core
// colour in the lamp-free base and in each lamp's layer (so it dims with the lamps as everything else does). At rest
// this gives the plate back. The result goes into its own picture, which the scene pass lays over the plate before the fog.
const CABLE = `
@group(0) @binding(0) var smp: sampler;
@group(0) @binding(1) var tStrip: texture_2d<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec3f, @location(1) c: vec4f };
struct O { @location(0) col: vec4f, @location(1) z: vec4f };
@vertex fn vs(@location(0) p: vec2f, @location(1) uv: vec3f, @location(2) c: vec4f) -> V { return V(vec4f(p, 0., 1.), uv, c); }
// Colour and distance (metres), both weighted by how much of the pixel the cable covers.
@fragment fn fs(in: V) -> O { let w = textureSampleLevel(tStrip, smp, in.uv.xy, in.c.a).r; return O(vec4f(in.c.rgb * w, w), vec4f(in.uv.z * w, 0., 0., w)); }`;

// Pass 0b, the 3D actor: real optical-mocap + Holden Foot-IK + full PBR (ACT2 UV-mapped albedo/normal/ORM + ACT1
// fallback) rendered directly in 4K WebGPU with live overlapping-event reactions, exact per-pixel tDepth occlusion
// behind walls & utility pole, tangent-space normal mapping, Oren-Nayar diffuse, GGX specular, Charlie cloth sheen, and skin SSS.
const ACTOR = `
struct S {
  res: vec2f, img: vec2f, cam: vec4f,
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,
  amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f,
  fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f,
  head: vec4f, headDir: vec4f, kH: vec4f,
  droneLed: vec4f,
  phoneFlash: vec4f,
  flashDir: vec4f,
  alleyLamp: vec4f,
};
struct ActDrawU {
  f0: u32, f1: u32, nv: u32, flags: u32, // flags: bit0=ACT2, bit1..3=PBR, bit4..10=types, bit11(2048)=guided6DOF, bit12(4096)=blendPair
  frac: f32, env: f32, time: f32, windSpd: f32,
  bmin0: vec4f, bspan0: vec4f,
  bmin1: vec4f, bspan1: vec4f,
  neck: vec4f,    // xyz: neck pivot (m), w: body yaw (rad)
  react: vec4f,   // x: live headYaw (rad), y: live headPitch (rad), z: windGust/hunch (0..1), w: snowAcc
  extra0: vec4u,  // blend: (bf0, bf1, 0, 0)
  extra1: vec4f,  // guided: refPivot.xyz | blend: (bFrac, blendW, 0, 0)
  extra2: vec4f,  // guided: gPos.xyz     | blend: bbmin0.xyz
  extra3: vec4f,  // guided: gPrevPos.xyz | blend: bbspan0.xyz
  extra4: vec4f,  // guided: gQuat        | blend: bbmin1.xyz
  extra5: vec4f,  // guided: gPrevQuat    | blend: bbspan1.xyz
  extra6: vec4f,  // blend: rootOff.xyz (decays smoothly to 0 for 0.00mm cross-fade seam!)
  extra7: vec4f,  // reserved
};
@group(0) @binding(0) var<uniform> s: S;
@group(0) @binding(1) var<uniform> a: ActDrawU;
@group(0) @binding(2) var<storage, read> aStat: array<u32>;
@group(0) @binding(3) var<storage, read> aFrm: array<u32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var tDepth: texture_2d<f32>;
@group(0) @binding(6) var tActAlb: texture_2d<f32>;
@group(0) @binding(7) var tActNrm: texture_2d<f32>;
@group(0) @binding(8) var tActOrm: texture_2d<f32>;
@group(0) @binding(9) var smpPbr: sampler;
@group(0) @binding(10) var tGbuf: texture_2d<f32>;
${RT_UNIFORM_STRUCT}
@group(0) @binding(11) var<uniform> rt: RtLightU;
@group(0) @binding(12) var tFlashSh: texture_depth_2d;
@group(0) @binding(13) var smpFlashSh: sampler_comparison;
@group(0) @binding(14) var tGarSh: texture_depth_2d;
struct ActSceneMiniU {
  footL: vec4f,
  footR: vec4f,
  pad0: array<vec4f, 138>,
  garageSill: vec4f,
  garageOut: vec4f,
  garageFig: vec4f,
};
@group(0) @binding(15) var<uniform> actS: ActSceneMiniU;
@group(0) @binding(16) var<storage, read> aFrmB: array<u32>;

fn garageProjA(wp: vec3f, sillG: vec3f, outG: vec3f) -> vec4f {
  let upG = normalize(vec3f(0.002520, 0.984122, -0.177478));
  let pLight = sillG - outG * 2.65 + upG * 2.52;
  let shFwd = normalize(outG * 0.90 - upG * 0.44);
  let shRight = normalize(cross(upG, shFwd));
  let shUp = cross(shFwd, shRight);
  let d = wp - pLight;
  let lx = dot(d, shRight);
  let ly = dot(d, shUp);
  let lz = dot(d, shFwd);
  let fScale = 0.72;
  let zn = 0.35;
  let zf = 16.0;
  return vec4f(lx * fScale, ly * fScale, (lz - zn) * (zf / (zf - zn)), lz);
}

fn sampleGarageShadowA(wp: vec3f, N: vec3f) -> f32 {
  if (actS.garageSill.w < 0.01) { return 1.0; }
  let sillG = actS.garageSill.xyz;
  let outG = normalize(actS.garageOut.xyz + vec3f(0., 0., 1e-5));
  let clip = garageProjA(wp + N * 0.022, sillG, outG);
  if (clip.w <= 0.36) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let suv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inB = (suv.x > 0.005 && suv.x < 0.995 && suv.y > 0.005 && suv.y < 0.995 && ndc.z > 0.001 && ndc.z < 0.999);
  let uvC = clamp(suv, vec2f(0.003), vec2f(0.997));
  let zRef = clamp(ndc.z - 0.00055, 0.0001, 0.9999);
  let rad = 3.0 / 1024.0;
  var vis = textureSampleCompareLevel(tGarSh, smpFlashSh, uvC, zRef) * 0.24;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f( rad,  0.0), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f(-rad,  0.0), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f( 0.0,  rad), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f( 0.0, -rad), zRef) * 0.11;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f( rad,  rad) * 0.78, zRef) * 0.08;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f(-rad,  rad) * 0.78, zRef) * 0.08;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f( rad, -rad) * 0.78, zRef) * 0.08;
  vis += textureSampleCompareLevel(tGarSh, smpFlashSh, uvC + vec2f(-rad, -rad) * 0.78, zRef) * 0.08;
  return select(1.0, vis, inB);
}

fn flashProj(wp: vec3f, fPos: vec3f, fDirIn: vec3f) -> vec4f {
  let fDir0 = normalize(fDirIn + vec3f(0., 0., 1e-5));
  let up0 = vec3f(0., 1., 0.);
  let r0 = normalize(cross(up0, fDir0));
  // Aim 150-deg shadow frustum slightly right toward doorway center & slightly down so BOTH door-opener, 4U cases & left shelving sit cleanly inside!
  let shFwd = normalize(fDir0 + r0 * .36 - vec3f(0., .12, 0.));
  let shRight = normalize(cross(up0, shFwd));
  let shUp = cross(shFwd, shRight);
  let d = wp - fPos;
  let lx = dot(d, shRight);
  let ly = dot(d, shUp);
  let lz = dot(d, shFwd);
  let fScale = .268; // 150-deg wide perspective frustum (covers +/-75 deg around shFwd)
  let zn = .16;
  let zf = 14.0;
  return vec4f(lx * fScale, ly * fScale, (lz - zn) * (zf / (zf - zn)), lz);
}

fn sampleFlashShadow(wp: vec3f, N: vec3f, ndl: f32) -> f32 {
  let bias = .016 + .016 * (1. - clamp(ndl, 0., 1.));
  let clip = flashProj(wp + N * bias, s.phoneFlash.xyz, s.flashDir.xyz);
  if (clip.w <= .17) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let suv = vec2f(ndc.x * .5 + .5, .5 - ndc.y * .5);
  let inB = (suv.x > .004 && suv.x < .996 && suv.y > .004 && suv.y < .996 && ndc.z > .001 && ndc.z < .999);
  let uvC = clamp(suv, vec2f(.002), vec2f(.998));
  let zRef = clamp(ndc.z - .00045, .0001, .9999);
  let tx = 1.0 / 1024.0;
  // Tight 5-tap micro-PCF (+/-1.1 texel) matches a real ~3 mm point smartphone LED flash: razor-crisp edge without jagged stairs!
  var vis = textureSampleCompareLevel(tFlashSh, smpFlashSh, uvC, zRef) * .36;
  vis += textureSampleCompareLevel(tFlashSh, smpFlashSh, uvC + vec2f( tx,  tx) * 1.1, zRef) * .16;
  vis += textureSampleCompareLevel(tFlashSh, smpFlashSh, uvC + vec2f(-tx,  tx) * 1.1, zRef) * .16;
  vis += textureSampleCompareLevel(tFlashSh, smpFlashSh, uvC + vec2f( tx, -tx) * 1.1, zRef) * .16;
  vis += textureSampleCompareLevel(tFlashSh, smpFlashSh, uvC + vec2f(-tx, -tx) * 1.1, zRef) * .16;
  return select(1.0, vis, inB);
}

fn decodeOct(w1: u32) -> vec3f {
  let ix = bitcast<i32>(w1 << 8u) >> 24;
  let iy = bitcast<i32>(w1) >> 24;
  let e = vec2f(f32(ix), f32(iy)) / 127.;
  var n = vec3f(e.x, e.y, 1. - abs(e.x) - abs(e.y));
  if (n.z < 0.) {
    let sx = select(-1., 1., n.x >= 0.);
    let sy = select(-1., 1., n.y >= 0.);
    n = vec3f((1. - abs(n.y)) * sx, (1. - abs(n.x)) * sy, n.z);
  }
  return normalize(n);
}
fn unpackPos(w0: u32, w1: u32, bmin: vec3f, bspan: vec3f) -> vec3f {
  let q = vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) / 65535.;
  return bmin + q * bspan;
}
fn rotY(v: vec3f, ang: f32) -> vec3f { let c = cos(ang); let sn = sin(ang); return vec3f(v.x * c + v.z * sn, v.y, -v.x * sn + v.z * c); }
fn rotX(v: vec3f, ang: f32) -> vec3f { let c = cos(ang); let sn = sin(ang); return vec3f(v.x, v.y * c - v.z * sn, v.y * sn + v.z * c); }
fn qrot(q: vec4f, v: vec3f) -> vec3f { let t = 2. * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }

struct V {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) wn: vec3f,
  @location(2) alb: vec3f,
  @location(3) mat: vec2f,   // x: rough, y: sheen
  @location(4) uv: vec2f,    // screen plate uv
  @location(5) tuv: vec2f,   // mesh PBR texture uv
  @location(6) velPx: vec2f, // exact 1/50 s camera-shutter displacement in display pixels
};
@vertex fn vs(@builtin(vertex_index) vi: u32) -> V {
  let o0 = (a.f0 * a.nv + vi) * 2u;
  let o1 = (a.f1 * a.nv + vi) * 2u;
  let w00 = aFrm[o0]; let w01 = aFrm[o0 + 1u];
  let w10 = aFrm[o1]; let w11 = aFrm[o1 + 1u];
  var p0 = unpackPos(w00, w01, a.bmin0.xyz, a.bspan0.xyz);
  var p1 = unpackPos(w10, w11, a.bmin1.xyz, a.bspan1.xyz);
  var p = mix(p0, p1, a.frac);
  var n = normalize(mix(decodeOct(w01), decodeOct(w11), a.frac));

  // Seamless same-topology GPU vertex+normal cross-fade (e.g. calm Aunt -> hasty Aunt on interceptor proximity!)
  let isBlend = (a.flags & 4096u) != 0u;
  if (isBlend && a.extra1.y > 0.0005) {
    let bo0 = (a.extra0.x * a.nv + vi) * 2u;
    let bo1 = (a.extra0.y * a.nv + vi) * 2u;
    let bw00 = aFrmB[bo0]; let bw01 = aFrmB[bo0 + 1u];
    let bw10 = aFrmB[bo1]; let bw11 = aFrmB[bo1 + 1u];
    let bp0 = unpackPos(bw00, bw01, a.extra2.xyz, a.extra3.xyz) + a.extra6.xyz;
    let bp1 = unpackPos(bw10, bw11, a.extra4.xyz, a.extra5.xyz) + a.extra6.xyz;
    let bp = mix(bp0, bp1, a.extra1.x);
    let bn = normalize(mix(decodeOct(bw01), decodeOct(bw11), a.extra1.x));
    let bw = a.extra1.y;
    p = mix(p, bp, bw);
    n = normalize(mix(n, bn, bw));
    p0 = mix(p0, bp0, bw);
    p1 = mix(p1, bp1, bw);
  }

  // Live 6-DOF guided interceptor rigid transform on spinning hover frames (zero extra binary!)
  let isGuided6 = (a.flags & 2048u) != 0u;
  if (isGuided6) {
    let pLoc = p - a.extra1.xyz;
    p0 = a.extra3.xyz + qrot(a.extra5, pLoc);
    p  = a.extra2.xyz + qrot(a.extra4, pLoc);
    p1 = p;
    n  = normalize(qrot(a.extra4, n));
  }

  var s0 = vec4f(0.); var s1 = vec4f(0.); var tuv = vec2f(0.);
  if ((a.flags & 1u) != 0u) {
    let uvW = aStat[3u * vi];
    tuv = vec2f(f32(uvW & 0xffffu), f32(uvW >> 16u)) / 65535.;
    s0 = unpack4x8unorm(aStat[3u * vi + 1u]);
    s1 = unpack4x8unorm(aStat[3u * vi + 2u]);
  } else {
    s0 = unpack4x8unorm(aStat[2u * vi]);
    s1 = unpack4x8unorm(aStat[2u * vi + 1u]);
  }
  let headW = s1.y; let upperW = s1.z; let hemW = s1.w;
  let isMachine = (a.flags & 16u) != 0u;
  let isFlying = (a.flags & 32u) != 0u;
  let isFoliage = (a.flags & 64u) != 0u;
  let isNeon = (a.flags & 128u) != 0u;
  let isAwning = (a.flags & 256u) != 0u;
  let isGarage = (a.flags & 512u) != 0u;
  let isCourier = (a.flags & 1024u) != 0u;

  if (isMachine) {
    // Dynamic real-time snow accumulation pillow on wall-mounted pitched rain hood (skipped on flying craft!)
    if (!isFlying && hemW > .004) {
      let sAcc = a.react.w;
      p.y += (sAcc - .045) * hemW * .042;
    }
  } else if (isNeon || isAwning || isGarage || isCourier) {
    // Rigid / self-contained actors (neon, awning, garage, gig courier): pass part_id cleanly via mExtra below
  } else if (isFoliage) {
    // Real-time wind-driven elastic cantilever palm sway (strictly 0 when wind=0; responsive tactile sway & leaflet flutter in night breeze!)
    let sAlong = s1.y;
    let leafT = s1.z;
    let fSeed = s1.w;
    let wEff = a.react.z;
    if (sAlong > .004 && (wEff > .001 || abs(a.react.x) > .0004)) {
      let ph = fSeed * 6.2831853;
      let stiff = .76 + .48 * fract(fSeed * 7.31);
      let bend = pow(sAlong, 1.75) * stiff;
      let wHor = vec3f(s.wind.x, 0., s.wind.z);
      let wDir = wHor / max(length(wHor), 1e-4);
      let wPerp = vec3f(-wDir.z, 0., wDir.x);
      let fClk = a.react.w;
      let fOsc = sin(fClk * (.78 + .38 * fract(fSeed * 3.7)) + ph);
      let fOsc2 = sin(fClk * (1.58 + .62 * fract(fSeed * 11.3)) + ph * 1.9);
      let wPow = pow(wEff, 1.25);
      let dDown = (a.react.x * .135 + a.react.y * .048 * (.5 + .5 * fOsc)) * bend;
      let dPerp = (a.react.y * .038 * fOsc + wPow * .028 * fOsc2) * bend;
      let dUp = -.38 * abs(dDown) + a.react.y * .018 * cos(fClk * .78 + ph) * bend;
      let flut = wPow * .016 * pow(leafT, 1.45) * (.22 + .78 * sAlong) * sin(fClk * 4.4 + ph * 5.3 + sAlong * 8.2);
      p += wDir * dDown + wPerp * (dPerp + flut * .48) + vec3f(0., dUp + flut, 0.);
      n = normalize(n + wDir * (dDown * 2.2) + wPerp * (dPerp * 1.8));
    }
  } else {
    // Live overlapping-event reactions in character-local frame (so pitch is true chin-up/down, never a sideways neck shear!).
    if (headW > .005 && (abs(a.react.x) > .001 || abs(a.react.y) > .001)) {
      let rel = p - a.neck.xyz;
      let cy = a.react.x * headW; let cp = a.react.y * headW;
      let by = a.neck.w;
      let rLoc = rotY(rel, -by);
      p = a.neck.xyz + rotY(rotY(rotX(rLoc, cp), cy), by);
      let nLoc = rotY(n, -by);
      n = normalize(rotY(rotY(rotX(nLoc, cp), cy), by));
    }
    if (upperW > .005 && a.react.z > .01) {
      let hunch = a.react.z * upperW * .018;
      p += vec3f(s.wind.x, -.6, s.wind.z) * hunch;
    }
    if (hemW > .005) {
      let ph = a.time * (3.2 + 2.4 * a.react.z) + p.x * 7.5 + p.z * 6.2;
      let flut = (.004 + .018 * a.react.z) * hemW * (sin(ph) * .65 + sin(ph * 1.9 + 1.3) * .35);
      p += vec3f(s.wind.x, 0., s.wind.z) * (flut + .014 * a.react.z * hemW);
    }
  }

  let uv = vec2f(.5 + s.cam.x * p.x / max(p.z, .1), .5 - s.cam.y * p.y / max(p.z, .1));
  let uv0 = vec2f(.5 + s.cam.x * p0.x / max(p0.z, .1), .5 - s.cam.y * p0.y / max(p0.z, .1));
  let uv1 = vec2f(.5 + s.cam.x * p1.x / max(p1.z, .1), .5 - s.cam.y * p1.y / max(p1.z, .1));
  let ar = s.res.x / s.res.y; let iar = s.img.x / s.img.y;
  var fit = vec2f(1.); if (ar > iar) { fit.y = ar / iar; } else { fit.x = iar / ar; }
  let sc = (uv - .5) * fit + .5;
  let ndc = vec2f(sc.x * 2. - 1., 1. - sc.y * 2.);
  let zNdc = clamp((p.z - .5) / 100., 0., .9999);
  // Exact 1/50 s shutter displacement in display pixels (a.bmin0.w = shutter_s * actor_fps)
  let velPx = clamp((uv1 - uv0) * fit * s.res * a.bmin0.w, vec2f(-22.), vec2f(22.));
  // Pass isLed / part_id (s1.y) into mat.y for machines, 3D neon signs, awning, garage & courier; pass vertex AO (s1.x) into mat.x for garage/courier!
  let mExtra = select(s1.x, s1.y, isMachine || isNeon || isAwning || isGarage || isCourier);
  let mRoughOrAo = select(s0.a, s1.x, isGarage || isCourier);
  return V(vec4f(ndc, zNdc, 1.), p, n, s0.rgb * s0.rgb, vec2f(mRoughOrAo, mExtra), uv, tuv, velPx);
}

fn orenNayar(N: vec3f, L: vec3f, Vv: vec3f, rough: f32) -> f32 {
  let ndl = max(dot(N, L), 0.);
  if (ndl <= 0.) { return 0.; }
  let ndv = max(dot(N, Vv), 1e-4);
  let r2 = rough * rough;
  let A = 1. / (1. + (.5 - 2. / (3. * 3.14159265)) * r2);
  let B = r2 * A;
  let s_on = dot(L, Vv) - ndl * ndv;
  let t_on = select(1., max(ndl, ndv), s_on > 0.);
  return ndl * (A + B * s_on / max(t_on, 1e-4));
}
fn beamShape(v: vec3f) -> f32 {
  let f = s.headDir.xyz; let fw = dot(v, f); if (fw <= .02) { return 0.; }
  let rgt = normalize(vec3f(f.z, 0., -f.x));
  let upB = cross(f, rgt);
  let az = degrees(atan2(dot(v, rgt), fw)); let el = degrees(atan2(dot(v, upB), fw));
  let below = 1. - smoothstep(-1.5, .5, el + .6);
  let hot = exp(-pow((el + 2.5) / 4., 2.) - pow(az / 18., 2.)); let fore = .22 * exp(-pow((el + 2.5) / 14., 2.) - pow(az / 38., 2.));
  return .05 * exp(-pow(el / 25., 2.) - pow(az / 45., 2.)) + below * (hot + fore);
}
fn perturbNormal(N: vec3f, wp: vec3f, tuv: vec2f, nSample: vec3f) -> vec3f {
  let dp1 = dpdx(wp); let dp2 = dpdy(wp);
  let duv1 = dpdx(tuv); let duv2 = dpdy(tuv);
  let dp2perp = cross(dp2, N);
  let dp1perp = cross(N, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x;
  let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  let mapN = nSample * 2. - 1.;
  return normalize(T * (invmax * mapN.x) + B * (invmax * mapN.y) + N * mapN.z);
}
fn shadePbr(N: vec3f, Vv: vec3f, alb: vec3f, rough: f32, metal: f32, sheen: f32, sss: f32, Ldir: vec3f, rad: vec3f) -> vec3f {
  let ndlRaw = dot(N, Ldir);
  let ndl = max(ndlRaw, 0.);
  let ndv = max(dot(N, Vv), .05);
  // Diffuse (Oren-Nayar on cloth/matte, plus soft wrapped reddish subsurface scatter on weathered skin)
  let diffCol = alb * (1. - metal);
  var diff = diffCol * orenNayar(N, Ldir, Vv, rough);
  if (sss > .01) {
    let wrap = max((ndlRaw + .38) / 1.38, 0.);
    let sssBand = max(wrap - ndl, 0.) * sss;
    diff += diffCol * vec3f(.95, .58, .50) * sssBand * .28;
  }
  if (ndl <= 0. && sss <= .01) { return vec3f(0.); }
  // Estevez-Kulla Charlie fabric sheen (soft wool & knitted shawl grazing fuzz)
  let H = normalize(Ldir + Vv);
  let ndh = max(dot(N, H), 0.);
  let vdh = max(dot(Vv, H), 0.);
  var clothSheen = vec3f(0.);
  if (sheen > .01 && ndl > 0.) {
    let sin2h = max(1. - ndh * ndh, 1e-4);
    let invR = 1. / max(rough, .28);
    let charlieD = (2. + invR) * pow(sin2h, invR * .5) / 6.2831853;
    clothSheen = mix(alb, vec3f(.72, .68, .66), .35) * sheen * min(charlieD * .12, .55) * pow(1. - ndv, 2.2) * ndl;
  }
  // GGX microfacet specular (dielectric F0=0.04 on cloth/skin/leather, metallic F0=alb on buttons/buckles)
  let a2 = max(rough * rough, .04); let a4 = a2 * a2;
  let dDen = ndh * ndh * (a4 - 1.) + 1.;
  let D = a4 / (3.14159265 * dDen * dDen);
  let kG = (rough + 1.) * (rough + 1.) / 8.;
  let G = (ndv / (ndv * (1. - kG) + kG)) * (ndl / (ndl * (1. - kG) + kG));
  let F0 = mix(vec3f(.04), alb, metal);
  let F = F0 + (1. - F0) * pow(1. - vdh, 5.);
  let spec = min(D * F * G / max(4. * ndv * ndl, .04), vec3f(2.5)) * ndl;
  return rad * (diff + clothSheen + spec);
}

struct O { @location(0) col: vec4f, @location(1) z: vec4f };
@fragment fn fs(in: V, @builtin(front_facing) frontFacing: bool) -> O {
  if (in.pos.x < s.lens.z * s.res.x) { discard; }
  // Exact per-pixel occlusion against photographed buildings and the foreground wooden utility pole!
  // 1. Sample 4K G-buffer normal to distinguish vertical architectural occluders (walls/pole: gN.y < 0.55) from horizontal
  //    snow/pavement (gN.y >= 0.55), preventing 8-bit depth.png's +-0.5m staircase from slicing off standing boots!
  // 2. Along the recessed left doorway (u < 0.608, z > 29.8m), use the razor-clean photographed vertical door jamb (u = 0.5965)
  //    instead of MoGe's blurry sloping wall depth ramp so her reveal from behind the wall is 100% crisp and straight!
  let inv = textureSampleLevel(tDepth, smp, in.uv, 0.).r;
  let gbuf = textureSampleLevel(tGbuf, smp, in.uv, 0.);
  let gNy = select(0., gbuf.g * 2. - 1., gbuf.a > .01);
  var zs = 1e5; if (inv > .006) { zs = s.cam.z / inv; }
  var doorVis = 1.;
  let isMachine = (a.flags & 16u) != 0u;
  let isFlying = (a.flags & 32u) != 0u;
  let isFoliage = (a.flags & 64u) != 0u;
  let isNeon = (a.flags & 128u) != 0u;
  let isAwning = (a.flags & 256u) != 0u;
  let isGarage = (a.flags & 512u) != 0u;
  let isCourier = (a.flags & 1024u) != 0u;
  let pidA = i32(round(in.mat.y * 255.0));
  if (isAwning) {
    // Awning mode dial packed in a.neck.w:
    //   0 = Full 3D corrugated roof + flashing + steel trusses
    //   1 = 3D steel trusses, turnbuckles, wall lugs, clevis saddles & right strut only (over 5.5K real photo roof!)
    //   2 = off
    if (a.neck.w > 1.5) { discard; }
    if (a.neck.w > .5 && (pidA == 0 || pidA == 1 || pidA == 4)) { discard; }
  }
  if (!isMachine && !isFoliage && !isNeon && !isAwning && !isGarage && !isCourier && in.wp.z > 29.8 && in.uv.x < .608) {
    doorVis = smoothstep(.5960, .5970, in.uv.x);
    if (doorVis < .004) { discard; }
  } else if (isCourier) {
    // Back-alley gig courier + heavy 4U hardware hand-truck:
    //  - Once the 2 stacked matte-black 4U server cases (pid==2) are left inside the garage bay (z > 29.65)
    //    and the shutter seals closed (s.flashDir.w < 0.004), keep them cleanly sealed behind the closed door!
    if (pidA == 2 && in.wp.z > 29.65 && s.flashDir.w < .004) { discard; }
    //  - Razor-sharp 5504px analytical masonry-corner edge (u_corner(v) = 0.8778 - 0.022*(v - 0.25)) so entering/exiting
    //    behind the laundromat brick building corner has a 1-pixel clean optical edge instead of 4x-coarse depth16 stair-stepping!
    if (in.wp.z > 22.0 && in.uv.y < .56) {
      let uCorner = .8778 - .022 * (in.uv.y - .25);
      doorVis = smoothstep(uCorner - .0002, uCorner + .0004, in.uv.x);
      if (doorVis < .004) { discard; }
    }
    //  - Razor-tight foreground occlusion behind the cinderblock corner, meters & maroon wheelie bin (zs < 25m)
    //  - Generous depth tolerance inside the recessed garage bay portal (zs > 26m, Z up to 33m) while hardware Z-buffer
    //    cleanly occludes left-behind 4U server cases behind the closing steel roll-up shutter!
    let zTolC = select(.08, 12.0, zs > 25.5);
    if (in.wp.z > zs + zTolC) { discard; }
  } else if (isFlying) {
    // Flying craft: clean wall-bay tolerance while docked inside wall_hangar, razor-tight occlusion behind garage roof ridge!
    let nearBay = in.wp.z < 12.2 && in.uv.x < .22;
    let zTolF = select(.08, .28, nearBay);
    if (in.wp.z > zs + zTolF) { discard; }
  } else if (isNeon) {
    // Hanging 3D OPEN neon sign replaces photographed box cleanly while staying occluded behind closer foreground poles!
    if (in.wp.z > zs + 1.15) { discard; }
  } else if (isAwning) {
    // Keep the closer 24 HOUR COIN LAUNDRY lightbox strictly in front of the right awning flashing while letting the
    // corrugated canopy, flashing bolts & 3 steel tension rods sit cleanly over the building facade!
    let zTolA = select(.65, .85, pidA >= 2);
    if (in.wp.z > zs + zTolA) { discard; }
  } else if (isGarage) {
    // 1. Exact 4-corner daylight doorway portal clip (TL=(0.8950,0.2485), TR=(0.9800,0.2495), BR=(0.9765,0.3865), BL=(0.8930,0.3835)):
    //    Lets a FULL-SCALE spacious 5.4m x 7.2m commercial workshop exist behind the doorway with ZERO exterior bleed onto plate.jpg!
    let tV = clamp((in.uv.y - .2485) / (.3850 - .2485), 0., 1.);
    let tU = clamp((in.uv.x - .8930) / (.9780 - .8930), 0., 1.);
    let uMinP = mix(.8950, .8930, tV);
    let uMaxP = mix(.9800, .9765, tV);
    let vMinP = mix(.2485, .2495, tU);
    let vMaxP = mix(.3835, .3865, tU);
    if (in.uv.x < uMinP - .0006 || in.uv.x > uMaxP + .0006 || in.uv.y < vMinP - .0006 || in.uv.y > vMaxP + .0008) { discard; }
    // 2. Foreground white cinderblock corner wall (~20.7 m) & maroon wheelie bin (~22.0 m) occlude with razor 0.08 m precision,
    //    while the dark recessed doorway (zs > 26 m) lets the deep 7.2m workshop (29.6..37.2 m) draw cleanly!
    let zTolG = select(.08, 14.0, zs > 26.0);
    if (in.wp.z > zs + zTolG) { discard; }
    // 3. Graceful photographic crossfade from plate.jpg's real closed garage door.
    //    CRITICAL: Keep solid steel shutter (pidA==1) & lintel/jambs (pidA==4) 100% opaque to the portal edge (ZERO edge feather holes!),
    //    and strictly discard interior bay walls/ceiling/tubes (pidA==0 or 3) whose SCREEN UV sits ABOVE the projected bottom bar of the
    //    steel shutter (vShutBot) or within 4px of the outer doorway frame -> full interior back-wall height AND literally ZERO light leak!
    if (pidA == 0 || pidA == 3) {
      let upGClip = normalize(vec3f(0.002520, 0.984122, -0.177478));
      let pBotClip = actS.garageSill.xyz + upGClip * a.react.y;
      let vShutBot = .5 - s.cam.y * pBotClip.y / max(pBotClip.z, 1.0);
      if (in.uv.y < vShutBot - .0012 || in.uv.x < uMinP + .0028 || in.uv.x > uMaxP - .0028 || in.uv.y < vMinP + .0038) {
        discard;
      }
    }
    doorVis = smoothstep(.002, .085, a.neck.w);
    if (doorVis < .004) { discard; }
  } else {
    // Wall-mounted machines replace/cover legacy wall boxes in depth.png cleanly (0.35 m wall tolerance) while still
    // occluding behind foreground roofs, eaves or utility poles! Foliage gets 0.22 m against 8-bit depth staircase.
    let zTol = select(select(select(.08, 2.4, gNy >= .55), .22, isFoliage && gNy < .55), .38, isMachine);
    if (in.wp.z > zs + zTol) { discard; }
  }

  // Sample UV-mapped PBR textures (all mipmapped + anisotropic; compute derivatives before any branching!)
  let texAlb = textureSample(tActAlb, smpPbr, in.tuv).rgb;
  let texNrm = textureSample(tActNrm, smpPbr, in.tuv).rgb;
  let texOrm = textureSample(tActOrm, smpPbr, in.tuv);

  var N = normalize(in.wn);
  // Flip back-face normal ONLY on single-sided thin botanical leaflets (texOrm.a > 0.05), never on the solid 3D pot/canes!
  if (isFoliage && texOrm.a > .05 && !frontFacing) { N = -N; }
  if ((a.flags & 4u) != 0u) {
    let nBoost = select(select(1.45, 1.0, texOrm.a > .55), 1.10, isMachine || isFoliage);
    let nAdj = clamp((texNrm - vec3f(.5, .5, 1.)) * vec3f(nBoost, nBoost, 1.) + vec3f(.5, .5, 1.), vec3f(0.), vec3f(1.));
    N = perturbNormal(N, in.wp, in.tuv, nAdj);
  }
  let Vv = normalize(-in.wp);

  // Calibrate physical albedo against s.amb (where 1.0 = snow brightness in base.jpg).
  let hasAlb = (a.flags & 2u) != 0u;
  let hasOrm = (a.flags & 8u) != 0u;
  var alb = select(min(in.alb * 2.6, vec3f(.82)), texAlb * 1.04, hasAlb);
  let texAo = select(1., texOrm.r, hasOrm);
  // Combine texture micro-AO (rim creases, cane sheaths, leaf rachis) with true 3D BVH raycast mesh + wall/sidewalk hemisphere AO!
  let vAo = select(select(1., clamp(in.mat.y, .20, 1.), isFoliage && in.mat.y > .02), clamp(in.mat.x, .35, 1.), isGarage || isCourier);
  let ao = texAo * vAo;
  var rough = clamp(select(in.mat.x, texOrm.g, hasOrm), .08, .98);
  var metal = select(0., texOrm.b, hasOrm);
  let mCls = select(in.mat.y * .45, texOrm.a, hasOrm);
  let sheen = select(select(0., clamp(mCls / .45, 0., 1.), mCls <= .50), 0., isMachine || isFoliage);
  let sss = select(select(select(0., clamp((mCls - .55) / .45, 0., 1.), mCls > .55), 0., isMachine), texOrm.a, isFoliage);

  // Dynamic subtle frost/snow dusting on upward-facing wall-mounted machine lips & conduits (never on warm flying craft!)
  if (isMachine && !isFlying && a.react.w > .05) {
    let frostMask = smoothstep(.62, .93, N.y) * clamp(a.react.w * .85, 0., .75) * smoothstep(.25, .65, ao);
    alb = mix(alb, vec3f(.62, .66, .74), frostMask);
    rough = mix(rough, .90, frostMask);
    metal *= (1. - frostMask);
  }

  // 1. 6-Direction Physically-Measured Street-Canyon Global Illumination (GI):
  //    Measured directly from plate.jpg surrounding surfaces (zenith open sky strip, warm lantern-lit left plaster facade,
  //    cool right stone building facade, and live multi-light snow ground bounce attenuated by height above terrain!).
  let duskSky = s.amb.rgb * 1.42;
  let upW = max(N.y, 0.);
  let dnW = max(-N.y, 0.);
  let leftWallW = max(-N.x, 0.);
  let rightWallW = max(N.x, 0.);
  let corridorW = abs(N.z);
  let diffAlb = alb * (1. - metal);
  var col = vec3f(0.);
  if (isFlying) {
    // Open winter street-space dusk PBR illumination for the flying obsidian/titanium interceptor!
    // Overhead twilight sky illuminates the faceted matte-graphite fuselage & recessed heatsink; crisp snowy-road
    // upward bounce lifts the underwing curved Coanda nozzles & spherical titanium sockets so the silhouette reads cleanly!
    let flySky = s.amb.rgb * vec3f(1.26, 1.12, 1.22);
    let bayOcc = mix(.68, 1.0, smoothstep(-4.45, -3.55, in.wp.x));
    let inBay = (1. - smoothstep(-4.35, -3.95, in.wp.x)) * smoothstep(12.0, 11.45, in.wp.z);
    let skyIrr = flySky * (upW * .92 + corridorW * .45 + leftWallW * .32 + rightWallW * .50 + .20) * bayOcc;
    let snowRef = s.amb.rgb * vec3f(1.08, 1.06, 1.15) * (dnW * .62 + .12) * bayOcc;
    let alleyWarm = vec3f(.022, .0095, .0040) * s.lampW.w * (max(N.z, 0.) * .65 + rightWallW * .55 + dnW * .25) * bayOcc;
    // Subtle warm amber reflection from wall_hangar's recessed interior telemetry LED onto the docked fuselage!
    let bayLedBounce = vec3f(.038, .013, .003) * inBay * (rightWallW * .7 + upW * .5 + .25);
    col = diffAlb * ao * (skyIrr + snowRef + alleyWarm + bayLedBounce);
    // Crisp metallic/dielectric dusk sky & snow-ground environment reflection (makes titanium sockets & copper leads gleam!)
    let Rref = reflect(-Vv, N);
    let envRef = mix(s.amb.rgb * vec3f(.86, .88, 1.00), flySky * 1.45, smoothstep(-.35, .55, Rref.y));
    let ndvF = max(dot(N, Vv), 0.);
    let F0f = mix(vec3f(.045), alb, metal);
    let Fenv = F0f + (max(vec3f(1. - rough), F0f) - F0f) * pow(1. - ndvF, 3.6);
    col += (ao * ao) * envRef * Fenv * (1. - rough * .52) * (1.25 + .75 * metal) * bayOcc + bayLedBounce * F0f * 1.4;
  } else if (isMachine) {
    // Physically-calibrated foreground left-wall under-eaves dusk GI!
    // Uses the exact neutral-grey dusk chromaticity measured from base.jpg's grey downspout & stucco right beside the box
    // (R/G = 1.33 linear violet-plum twilight — eliminates cold teal/green clash against the warm plum-violet wall!).
    let eavesSky = s.amb.rgb * vec3f(1.36, 1.00, 1.08);
    // Vertical under-eaves occlusion gradient: darker near the top tucked directly beneath the dark terracotta eaves beams,
    // gradually opening to street sky & snowy road bounce toward the bottom of the box!
    let hFrac = clamp((in.wp.y - a.bmin0.y) / max(a.bspan0.y, .25), 0., 1.);
    let eavesOcc = mix(1.06, .74, smoothstep(.28, .96, hFrac));
    // Directional 6-axis GI matching the exact Spanish street geometry around the left wall:
    //   +X (front door): faces open snowy street & twilight sky (brightest!)
    //   -Z (camera-facing left side): faces back along shadowed foreground wall under eaves (cooler & deeper!)
    //   +Z (hinge/downspout side): faces down alley toward warm wall lantern
    //   -Y (visible underside): catches cool blue-violet bounce from the snow-covered street below!
    //   +Y (rain hood & snow pillow): sheltered near rear wall by eaves overhang, catches cool sky at front lip
    let sideCamW = max(-N.z, 0.);
    let sideAlleyW = max(N.z, 0.);
    let frontW = max(N.x, 0.);
    let wallBackW = max(-N.x, 0.);
    let machIrr = eavesSky * (
      upW * .66 +
      frontW * .60 +
      sideAlleyW * .48 +
      sideCamW * .34 +
      wallBackW * .16 +
      .12
    ) * eavesOcc;
    // Cool violet-blue bounce from the snowy street below illuminating the visible underside (-Y) & lower fascia!
    let snowBounce = s.amb.rgb * vec3f(1.08, .96, 1.06) * (dnW * .44 + frontW * .08 + .05);
    // Subtle warm ambient wall-lantern bounce down the alley (+Z & +X faces) when wall lantern is on
    let alleyWarm = vec3f(.016, .0065, .0028) * s.lampW.w * (frontW * .55 + sideAlleyW * .85 + dnW * .25);
    col = diffAlb * ao * (machIrr + snowBounce + alleyWarm);
    // Subtle grazing Fresnel reflection on painted weathered steel & anodized CNC interior rails (cavity-occluded)
    let ambF = mix(vec3f(.04), alb, metal) * pow(1. - max(dot(N, Vv), 0.), 3.4) * (1. - rough * .72);
    col += (ao * ao) * eavesSky * (ambF * 1.05 * eavesOcc);
  } else if (isAwning) {
    // Hero 3D Corrugated Galvanized Steel Awning Canopy + Top Wall Flashing + 3 Angled Tension Rods & Brackets!
    //   pid=0: 91-rib corrugated galvanized sheet steel + bullnose roll + scalloped drip hem
    //   pid=1: wall-mounted galvanized flashing ledger + 12 hex masonry anchor bolts
    //   pid=2: 3 angled steel tension hanger rods + forged turnbuckles + right-side diagonal wall strut
    //   pid=3: stamped steel wall brackets, thru-pins & corrugated roof clevis saddles
    //   pid=4: dark painted underside structural steel purlin rail
    let nightSkyA = max(s.amb.rgb, vec3f(.0055, .0065, .0110)) * 1.45;
    let RenvA = reflect(-Vv, N);
    let envSkyA = mix(nightSkyA * vec3f(.62, .56, .52), nightSkyA * vec3f(1.25, 1.32, 1.65), smoothstep(-.30, .55, RenvA.y));
    let ndvA = clamp(dot(N, Vv), .02, 1.);
    let F0a = mix(vec3f(.04), alb, metal);
    let FenvA = F0a + (max(vec3f(1. - rough), F0a) - F0a) * pow(clamp(1. - ndvA, 0., 1.), 4.2);

    // Base nocturnal hemisphere diffuse + cool sky metallic reflection (recessed valleys & steep rib flanks occluded by adjacent ribs!)
    // On corrugated sheet steel (pidA==0), grazing rib flanks (ndvA -> 0) face the neighboring rib 3cm away, NOT open sky ->
    // without ribVis self-occlusion, grazing Fresnel creates glowing wireframe lines along every rib when the sign light cuts out!
    let ribVis = select(1.0, smoothstep(.06, .46, ndvA), pidA == 0);
    let skyIrrA = nightSkyA * (upW * .92 + corridorW * .38 + .14);
    let gndIrrA = nightSkyA * vec3f(.95, .78, .62) * (dnW * .42 + .04);
    col = diffAlb * ao * (skyIrrA + gndIrrA) + (ao * ao) * envSkyA * FenvA * (1. - rough * .62) * ribVis * (.72 + .48 * metal);

    // 1. Live 24 HOUR COIN LAUNDRY illuminated lightbox raking area light (2 emitter lobes along lightbox height!)
    //    Produces the signature warm-white corrugated highlight tapering smoothly from right to left across the 7 m span!
    if (s.lampF.w > .002) {
      let lbCol = vec3f(1.0, .93, .84) * s.lampF.w;
      let lbP1 = vec3f(2.96, 1.92, 11.12);
      let lbP2 = vec3f(2.86, 1.34, 11.42);
      for (var li = 0; li < 2; li++) {
        let lp = select(lbP1, lbP2, li == 1);
        let dL = lp - in.wp;
        let d2 = dot(dL, dL);
        let rL = sqrt(max(d2, .04));
        let Ldir = dL / rL;
        // Lightbox face shines leftward (-X) & forward (-Z) across the storefront awning & tension rods
        let lbBeam = smoothstep(-.18, .48, dot(-Ldir, normalize(vec3f(-.86, -.22, -.45)))) * .88 + .12;
        let attL = lbBeam * (select(2.45, 1.75, li == 1)) / (d2 + .65);
        let radL = lbCol * attL * mix(.48, 1.0, ao);
        // Oren-Nayar diffuse + Cook-Torrance GGX metallic specular across all 91 ribs & cylindrical steel rods!
        let ndlL = max(dot(N, Ldir), 0.);
        if (ndlL > .001) {
          let Hl = normalize(Ldir + Vv);
          let ndhL = max(dot(N, Hl), 0.);
          let vdhL = clamp(dot(Vv, Hl), 0., 1.);
          let aL = max(rough * rough, .012);
          let a2L = aL * aL;
          let dDenL = ndhL * ndhL * (a2L - 1.) + 1.;
          let DL = a2L / max(3.14159265 * dDenL * dDenL, 1e-5);
          let FL = F0a + (vec3f(1.) - F0a) * pow(clamp(1. - vdhL, 0., 1.), 5.);
          let kL = (rough + 1.) * (rough + 1.) * .125;
          let GL = (ndvA / (ndvA * (1. - kL) + kL)) * (ndlL / (ndlL * (1. - kL) + kL));
          let specL = min((DL * GL) / max(4. * ndvA * ndlL, 1e-4), 16.0) * FL * ndlL;
          col += radL * ((diffAlb / 3.14159265) * orenNayar(N, Ldir, Vv, rough) + specL);
        }
      }
    }

    // 2. Live DOUBLE-SIDED 3D OPEN neon sign red + electric-blue reflection grazing the right bullnose,
    //    right-side diagonal steel support strut & 3rd tension rod from the unseen left-facing neon face!
    let nRedA = a.react.x;
    let nBlueA = a.react.y;
    if (nRedA + nBlueA > .01) {
      let dNa = vec3f(2.85, .94, 11.35) - in.wp;
      let d2Na = dot(dNa, dNa);
      if (d2Na < 18.0) {
        let Lna = dNa / sqrt(max(d2Na, .04));
        let ndlNa = max(dot(N, Lna), 0.);
        let nRgbA = vec3f(1.0, .05, .025) * (nRedA * 1.15) + vec3f(.06, .34, 1.0) * (nBlueA * 1.05);
        let attNa = 1.0 / (d2Na + .32);
        let Hna = normalize(Lna + Vv);
        let specNa = pow(max(dot(N, Hna), 0.), mix(12., 48., 1. - rough)) * F0a * ndlNa * 1.25;
        col += nRgbA * attNa * (diffAlb * ndlNa * .42 + specNa) * ao;
      }
    }

    // 3. Interior laundromat golden up-glow warming ONLY the truly downward-facing underside curl of the bottom drip hem & underside rail!
    //    The corrugated steel canopy is 100% opaque -> upward-facing top ribs (N.y > 0.06) receive ZERO direct light from the interior below!
    if (s.lampW.w > .002) {
      let underFace = select(smoothstep(.04, -.30, N.y), 1.0, pidA == 4);
      let atBottomHem = smoothstep(.62, .28, in.wp.y);
      let underVis = underFace * select(atBottomHem, 1.0, pidA == 4);
      if (underVis > .001) {
        let winUp = vec3f(.24, .125, .042) * s.lampW.w * (dnW * .88 + .12) * underVis;
        col += (diffAlb + F0a * .22) * winUp * ao;
      }
    }
  } else if (isGarage) {
    // Back-alley recessed roll-up garage bay + 28-slat galvanized shutter + backlit Cartwheel Comic 4 silhouette!
    //   pid=0: weathered concrete/cinderblock garage interior walls, floor & ceiling
    //   pid=1: 28-slat ribbed galvanized steel roll-up shutter, bottom T-bar, handles & side rails
    //   pid=2: dark matte charcoal workwear human figure (unreadable backlit silhouette!)
    //   pid=3: overhead recessed 4400K pale-cool industrial shop fluorescent diffuser strip
    //   pid=4: dark shadowed exterior concrete lintel & jamb return surround
    let pidG = pidA;
    let lPosG = a.neck.xyz;
    let dOpenG = a.neck.w;
    let intLitG = a.react.x;
    let tubeRgb = vec3f(.58, .72, .70); // muted pale-cool 4400K slightly greenish-slate garage fluorescent
    // Calibrated warm-dark wall black-level matching live rendered 02a-night-laundry plate.jpg above the doorway
    // (sRGB [12, 8, 9] -> eliminates the cool-grey rectangular cutout mismatch between shutter and baked dark wall!)
    let darkBayBase = vec3f(.00148, .00084, .00094);
    // Shared nocturnal dark-clothed base calibrated strictly to the pitch-dark alley void (vanishes naturally when door closes!)
    let darkClothBase = vec3f(.00090, .00072, .00084);
    let dToL = lPosG - in.wp;
    let d2ToL = dot(dToL, dToL);
    let rToL = sqrt(max(d2ToL, .09));
    let Ltube = dToL / rToL;
    let ndvG = clamp(dot(N, Vv), 0., 1.);
    let fresG = pow(1. - ndvG, 3.2);

    if (pidG == 3) {
      // Recessed overhead shop fluorescent strip: restrained muted cool-white tube (never nuclear!)
      let tubeCore = .55 + .45 * ndvG;
      col = darkBayBase + tubeRgb * (1.15 * tubeCore * intLitG);
    } else if (pidG == 0) {
      // Spacious commercial workshop interior: lit by front suspended twin-tube shop light (lPosG) + softer rear bench light!
      let ndlT = max(dot(N, Ltube), 0.) * .74 + .26 * max(dot(N, Ltube) + .28, 0.);
      let coneDown = .48 + .52 * smoothstep(-.25, .68, -Ltube.y);
      let attT = 4.20 * coneDown / (d2ToL + 1.85);
      // Secondary softer rear workbench fluorescent tube (3.1m deeper inside workshop along -bayOut)
      let lRear = lPosG + vec3f(1.52, .46, 2.65);
      let dRear = lRear - in.wp;
      let d2R2 = dot(dRear, dRear);
      let Lr2 = dRear / sqrt(max(d2R2, .16));
      let ndlR2 = max(dot(N, Lr2), 0.) * .72 + .28 * max(dot(N, Lr2) + .25, 0.);
      let attR2 = 2.40 / (d2R2 + 2.20);
      // Real-time 1024x1024 backlit shadow map + grounded boot contact AO on the interior concrete floor slab
      // for BOTH the clothed door-opener AND the courier + hand-truck + 4U server cases!
      var flShadow = 1.0;
      if (upW > .55) {
        let garShIn = sampleGarageShadowA(in.wp, N);
        let shMapIn = mix(.16, 1.0, garShIn);
        let dxF = in.wp.x - a.bspan0.w;
        let dzF = in.wp.z - a.bspan1.w;
        let r2F = dxF * dxF + dzF * dzF;
        let bootAoOp = 1. - .76 * exp(-r2F / .15);
        var bootAoCour = 1.0;
        if (actS.footL.w > .002) {
          let upFlIn = normalize(vec3f(0.002520, 0.984122, -0.177478));
          let sillIn = actS.garageSill.xyz;
          let liftLi = max(dot(actS.footL.xyz - sillIn, upFlIn), 0.);
          let liftRi = max(dot(actS.footR.xyz - sillIn, upFlIn), 0.);
          let fLi = actS.footL.xyz - upFlIn * liftLi;
          let fRi = actS.footR.xyz - upFlIn * liftRi;
          let dLi = length(in.wp - fLi);
          let dRi = length(in.wp - fRi);
          let aoLi = exp(-pow(dLi / (.16 + liftLi * .90), 2.)) * exp(-liftLi * 22.0) * .86;
          let aoRi = exp(-pow(dRi / (.16 + liftRi * .90), 2.)) * exp(-liftRi * 22.0) * .86;
          let aoBi = exp(-pow(length(in.wp - .5 * (fLi + fRi)) / .68, 2.)) * .28;
          bootAoCour = 1. - clamp((max(aoLi, aoRi) + aoBi * .50) * actS.footL.w, 0., .90);
        }
        let sillSoft = mix(.88, 1.0, smoothstep(29.5, 30.8, in.wp.z));
        flShadow = shMapIn * bootAoOp * bootAoCour * sillSoft;
      }
      let ambIn = tubeRgb * (.038 * (.38 + .62 * ao));
      let radIn = (tubeRgb * ((attT * ndlT + attR2 * ndlR2) * (.32 + .68 * ao)) + ambIn) * flShadow;
      col = darkBayBase + diffAlb * radIn * intLitG;
      // Subtle grazing damp-concrete floor sheen toward camera
      let Ht = normalize(Ltube + Vv);
      let specIn = pow(max(dot(N, Ht), 0.), 22.) * max(dot(N, Ltube), 0.) * upW * .048 * flShadow;
      col += tubeRgb * (specIn * attT * intLitG);
    } else if (pidG == 1) {
      // Galvanized ribbed roll-up steel shutter:
      //  - At doorOpen=0: blends seamlessly into pitch-dark recessed bay of plate.jpg!
      //  - As door lifts: catches crisp pale-cool interior under-glow on bottom T-bar & lower slat bevels,
      //    plus subtle overhead alley floodlight metallic graze on horizontal corrugated ribs!
      let alleyDir = normalize(vec3f(-.45, .62, -.64));
      let alleyGraze = max(dot(N, alleyDir), 0.);
      let Halg = normalize(alleyDir + Vv);
      let alleySpec = pow(max(dot(N, Halg), 0.), mix(12., 34., 1. - rough)) * alleyGraze * (.04 + .28 * metal);
      let extLight = vec3f(.0042, .0036, .0042) * (alleyGraze * .38 + alleySpec * 1.15) * smoothstep(.08, .55, dOpenG);
      // Upward pale-cool bounce strictly near the bottom T-bar & lowest 40 cm of slats (upper shutter matches dark plate wall!)
      let botEdge = smoothstep(.42, .0, max(in.wp.y - (a.react.z + a.react.y), 0.));
      let underBounce = tubeRgb * (.095 * (dnW * 1.15 + max(-N.z, 0.) * .16 + .08 * botEdge) * botEdge * smoothstep(.02, .25, dOpenG) * intLitG);
      // Inner back-side of slats facing into lit garage
      let innerFace = max(dot(N, Ltube), 0.) * smoothstep(-.1, .35, N.z);
      let inLightS = tubeRgb * (.14 * innerFace * intLitG);
      col = darkBayBase * (.88 + .20 * ao) + diffAlb * (extLight + underBounce + inLightS) * ao + (extLight * .55 + underBounce * .38) * (.04 + .45 * metal) * (.35 + .65 * fresG);
    } else if (pidG == 2) {
      // Clothed Night Garage Technician (Real 3D Rodin v2 Dickies workwear bound directly to native Cartwheel Comic 4 armature!):
      //  - Matched 1:1 in black-level, floor-bounce, fabric shading & backlit 4400K rim to the courier standing beside him!
      //  - During the brief 6000K phone flash below, real 3D woven Dickies jacket, collar, trousers & boots read cleanly!
      let ndlBack = max(dot(N, Ltube), 0.);
      let attF = 2.45 / (d2ToL + 1.15);
      let backRim = pow(1. - ndvG, 3.5) * (ndlBack * .80 + max(upW * ndlBack, 0.) * .26);
      let silAlbG = diffAlb * .28;
      let frontFloorBounce = tubeRgb * (.0085 * (dnW * .65 + .35) * dOpenG * intLitG);
      let rimCol = tubeRgb * (backRim * attF * .072 * intLitG);
      let directBack = silAlbG * tubeRgb * (ndlBack * attF * .10 * intLitG);
      col = darkClothBase * (.88 + .12 * ao) + silAlbG * frontFloorBounce + directBack + rimCol;
    } else {
      // pid=4: Dark shadowed outer concrete lintel & jamb return surround (matches warm-dark plate.jpg wall 1:1!)
      let innerJamb = max(dot(N, Ltube), 0.) * smoothstep(-.2, .25, -abs(N.z) + .5);
      let jambSpill = diffAlb * tubeRgb * (.10 * innerJamb * intLitG * (.15 + .85 * dOpenG));
      col = darkBayBase * (.90 + .16 * ao) + jambSpill;
    }
    // Live 2-3 frame 6000K smartphone proof-of-delivery camera flash blasting INTO the open garage bay:
    // momentarily illuminates the interior concrete, left shelving rack, AND grazes the clothed door-holder's matte workwear
    // WITH physically-based 1024x1024 point-LED shadow mapping (door-opener, 4U cases & hand-truck cast razor-sharp shadows!).
    if (s.phoneFlash.w > .002 && pidG != 3 && dOpenG > .05) {
      let dFlG = in.wp - s.phoneFlash.xyz;
      let r2FlG = dot(dFlG, dFlG);
      if (r2FlG < 120.0) {
        let rFlG = sqrt(max(r2FlG, .09));
        let vFlG = dFlG / rFlG;
        let fDirG = normalize(s.flashDir.xyz + vec3f(0., 0., 1e-5));
        let coneG = smoothstep(-.05, .48, dot(vFlG, fDirG)) * .88 + .12;
        let ndlRawG = max(dot(N, -vFlG), 0.);
        let shVisG = sampleFlashShadow(in.wp, N, ndlRawG);
        if (pidG == 2) {
          // Pure directional side-grazing matte cloth flash on door-holder (ZERO flat ambient fill, ZERO clipped white face, ZERO plastic sheen!)
          let flShadowTech = mix(.06, 1.0, shVisG);
          let flashColTech = vec3f(1.00, .99, 1.02);
          let radTech = flashColTech * (10.5 * s.phoneFlash.w * coneG * (.35 + .65 * ao) * flShadowTech / (r2FlG + .65));
          let flRaw = shadePbr(N, Vv, alb * .88, max(rough, .90), 0., .06, 0., -vFlG, radTech * ndlRawG);
          // Soft filmic knee prevents skin/highlight clipping to nuclear white under close phone LED!
          col += flRaw / (vec3f(1.) + flRaw * .85);
        } else if (pidG == 1) {
          // SOLID OPAQUE STEEL SHUTTER: P_flash is ALREADY INSIDE the doorway (z_bay=-0.067 < z_curt=-0.025) & below bottom T-bar!
          // Upper exterior slats facing camera are 100% occluded by solid steel -> ZERO transparent glow-through!
          // ONLY the downward-facing bottom T-bar lip / lowest ~6.5 cm underside edge sees the indoor flash directly!
          let yBotG = a.react.z + a.react.y;
          let hAboveBot = max(in.wp.y - yBotG, 0.);
          let botLipVis = smoothstep(.068, .0, hAboveBot) * smoothstep(-.05, .38, dnW);
          if (botLipVis > .004) {
            let flashColS = vec3f(.96, .98, 1.06);
            let radFlS = flashColS * (14.0 * s.phoneFlash.w * coneG * botLipVis * (.45 + .55 * ao) / (r2FlG + .45));
            col += shadePbr(N, Vv, max(alb, vec3f(.050)), rough, metal, sheen, 0., -vFlG, radFlS * ndlRawG);
          }
        } else if (pidG == 4) {
          // Outer concrete lintel & jamb reveal: ONLY inner reveal faces strictly below the open shutter lip see the indoor flash!
          let yBotG = a.react.z + a.react.y;
          let inReveal = smoothstep(.30, -.15, dot(N, fDirG)) * smoothstep(yBotG + .05, yBotG - .04, in.wp.y);
          if (inReveal > .004) {
            let flShadowJ = mix(.04, 1.0, shVisG);
            let flashColJ = vec3f(.96, .98, 1.06);
            let radFlJ = flashColJ * (16.0 * s.phoneFlash.w * coneG * inReveal * flShadowJ * (.30 + .70 * ao) / (r2FlG + .55));
            col += shadePbr(N, Vv, max(alb, vec3f(.040)), rough, metal, sheen, 0., -vFlG, radFlJ * ndlRawG);
          }
        } else {
          // pidG == 0: Garage interior floor, walls & shelving — crisp 1024x1024 real cast shadows (2% indirect bay bounce in umbra!)
          let flShadowBay = mix(.02, 1.0, shVisG);
          let ndlFlG = ndlRawG * .96 + .04;
          let flashColG = vec3f(.96, .98, 1.06);
          let radFlG = flashColG * (21.0 * s.phoneFlash.w * coneG * (.28 + .72 * ao) * flShadowBay / (r2FlG + .55));
          col += shadePbr(N, Vv, max(alb, vec3f(.040)), rough, metal, sheen, 0., -vFlG, radFlG * ndlFlG);
        }
      }
    }
  } else if (isCourier) {
    // Back-alley zero-knowledge gig courier + heavy tubular steel hand-truck + 2 stacked matte-black 4U server/Pelican cases + phone!
    // Physically matched to isGarage pid==2 (clothed door-holder standing 0.94m beside him):
    //   - BOTH figures stand in the pitch-dark back alley with ONLY the 4400K garage tube BEHIND them ->
    //     camera-facing backs/fronts stay deep dark backlit silhouettes (ZERO fake gray floodlight from the front!).
    //   - Only the brief 2-3 frame 6000K white smartphone LED camera flash momentarily illuminates the 4U cases,
    //     bay interior, courier's forearm/hood edge, and the clothed door-holder before snapping back to darkness!
    let pidC = pidA;
    let ndvC = clamp(dot(N, Vv), 0., 1.);
    let oneMinusNdvC = clamp(1. - ndvC, 0., 1.);
    // Shared nocturnal dark-clothed base calibrated strictly to the pitch-dark alley void (vanishes naturally when door closes or out of doorway light!)
    let darkAlleyBase = vec3f(.00090, .00072, .00084) * (.90 + .10 * ao);
    col = darkAlleyBase;

    // 1. Warm light_alley wall-pack lamp mounted at [4.391, 2.211, 13.015]:
    //    Strictly gated to the actual front-alley spill zone (dies to 0.000 behind the far brick corner z > 23.0 m!).
    let alleyReach = smoothstep(23.2, 18.2, in.wp.z);
    if (s.alleyLamp.w > .001 && alleyReach > .001) {
      let dAl = s.alleyLamp.xyz - in.wp;
      let r2Al = dot(dAl, dAl);
      let rAl = sqrt(max(r2Al, .16));
      let La = dAl / rAl;
      let packCone = smoothstep(-.22, .45, -La.y) * .82 + .18;
      let wallPackRgb = vec3f(1.0, .70, .38);
      let radAl = wallPackRgb * (s.alleyLamp.w * alleyReach * packCone * 11.5 * exp(-s.cam.w * rAl * .70) / (r2Al + .65)) * mix(1., ao, .45);
      col += shadePbr(N, Vv, alb, rough, metal, sheen, sss, La, radAl);
    }

    // 2. Cool pale-greenish 4400K alley_garage fluorescent backlight pouring out from BEHIND both figures:
    //    Strictly gated to the lit doorway aperture & active open shutter (garLit -> 0 as shutter closes, and dies cleanly
    //    as courier walks left past x < 12.2m into the dark alley shadow -> ZERO unmotivated front light!).
    let garLit = s.flashDir.w;
    if (garLit > .002) {
      let pTubeC = vec3f(15.52, 5.36, 31.77);
      let dGc = pTubeC - in.wp;
      let r2Gc = dot(dGc, dGc);
      let rGc = sqrt(max(r2Gc, .25));
      let LgC = dGc / rGc;
      let tubeRgbC = vec3f(.58, .72, .70);
      let bayReach = smoothstep(25.5, 29.0, in.wp.z) * smoothstep(11.6, 13.4, in.wp.x);
      let ndlBackC = max(dot(N, LgC), 0.);
      let attGc = 2.45 * garLit * bayReach / (r2Gc + 1.15);
      let silAlbC = diffAlb * select(.22, .46, pidC != 0);
      let frontFloorBounceC = tubeRgbC * (.0065 * (dnW * .65 + .35) * garLit * bayReach);
      let backRimC = pow(oneMinusNdvC, 3.5) * (ndlBackC * .80 + max(upW * ndlBackC, 0.) * .26);
      col += silAlbC * frontFloorBounceC + silAlbC * tubeRgbC * (ndlBackC * attGc * .095) + tubeRgbC * (backRimC * attGc * .070);
    }

    // 3. Sharp 2-3 frame 6000K Proof-of-Delivery smartphone LED camera flash!
    //    Momentarily reveals the 2 stacked 4U server cases (rack ears, latches, ShockWatch barcode!) & courier's upper hood/arm
    //    with real point-LED shadow map self/cross-occlusion!
    if (s.phoneFlash.w > .002 && pidC != 3) {
      let dFlC = in.wp - s.phoneFlash.xyz;
      let r2FlC = dot(dFlC, dFlC);
      if (r2FlC < 72.0) {
        let rFlC = sqrt(max(r2FlC, .04));
        let vFlC = dFlC / rFlC;
        let fDirC = normalize(s.flashDir.xyz + vec3f(0., 0., 1e-5));
        let coneC = smoothstep(.08, .48, dot(vFlC, fDirC));
        let ndlC = max(dot(N, -vFlC), 0.);
        let shVisC = select(sampleFlashShadow(in.wp, N, ndlC), 1.0, rFlC < .22);
        let flashColC = vec3f(.96, .98, 1.06);
        let gainC = select(4.5, 48.0, pidC == 2); // crisp specular & ShockWatch pop on 4U cases, zero back-leak on AGV rear!
        let radFlC = flashColC * (gainC * s.phoneFlash.w * coneC * mix(.02, 1.0, shVisC) / (r2FlC + .36)) * mix(1., ao, .35);
        col += shadePbr(N, Vv, alb, rough, metal, sheen, sss, -vFlC, radFlC);
      }
    }

    // 4. Subtle emissive smartphone delivery-app screen glow (strictly while held up in active delivery use phGlow > 0.25!)
    let phGlow = a.react.x;
    if (pidC == 3 && phGlow > .25) {
      col = max(col, alb * (.55 + .95 * phGlow) + vec3f(.08, .11, .16) * phGlow);
    } else if (phGlow > .25) {
      let dPh = s.phoneFlash.xyz - in.wp;
      let r2Ph = dot(dPh, dPh);
      if (r2Ph < .26) {
        let Lph = dPh / sqrt(max(r2Ph, .01));
        let ndlPh = smoothstep(.35, .90, dot(N, Lph));
        col += diffAlb * vec3f(.12, .18, .28) * (phGlow * ndlPh * .08 / (r2Ph + .05));
      }
    }
    // Matte-black 4U server cases stay authentically dark (no fake internal floodlight);
    // the warm garage interior light slipping through the open pass-through arch above & below them
    // naturally silhouettes their 22cm -> 0cm vertical drop, and the front-only 6000K flash reveals them cleanly!
  } else if (isNeon) {
    // Physically-based 3D commercial OPEN neon sign:
    //   pid=0: deep matte charcoal-black folded steel cabinet & mounting brackets (matched to 24 HOUR COIN LAUNDRY frame!)
    //   pid=1: recessed pitch-black backplate (catches vivid crimson-red & cobalt-blue live internal neon glow!)
    //   pid=2..5: hand-bent cherry-red neon letters O, P, E, N (a.react.x/y/z/w = independent tube power!)
    //   pid=6: electric argon-blue outer border tube + bottom-left vent notch leak (a.neck.x = blue power!)
    let pid = pidA;
    let nightSkyN = max(s.amb.rgb, vec3f(.004, .005, .008)) * .95;
    let redAvg = a.neck.z;
    let blueAvg = a.neck.w;
    let ndvN = clamp(dot(N, Vv), 0., 1.);
    let fresGlass = .045 + .955 * pow(clamp(1. - ndvN, 0., 1.), 4.6);

    var tubePwr = 0.0;
    if (pid == 2) { tubePwr = a.react.x; }
    else if (pid == 3) { tubePwr = a.react.y; }
    else if (pid == 4) { tubePwr = a.react.z; }
    else if (pid == 5) { tubePwr = a.react.w; }
    else if (pid == 6) { tubePwr = a.neck.x; }

    // Overhead cool-white lightbox graze ONLY on upward-facing top bevels (never blasts the dark side wall into brown!)
    let topGraze = vec3f(.055, .052, .050) * s.lampF.w * (upW * .85 + max(N.x, 0.) * .16 + .05);

    // Exact measured nocturnal black-enamel housing baseline of the 24 HOUR COIN LAUNDRY lightbox directly above:
    //   far=0 (cutout): [0.0105, 0.0053, 0.0107] linear (base.jpg)
    //   far=1 (lit)   : +[0.0165, 0.0112, 0.0110] linear warm lightbox/neon bounce + optical glare (plate.jpg)!
    let farLift = clamp(s.lampF.w, 0., 1.2);
    let boxBaseBlack = vec3f(.0125, .0065, .0125) + vec3f(.0215, .0155, .0150) * farLift;
    // Exact view-independent cylindrical tube centerline factor (ndvCyl = 1.0 along the visual centerline of EVERY
    // vertical, horizontal, curved & diagonal neon tube even at 55-deg oblique yaw, 0.0 at its outer glass silhouette!).
    let dpxN = dpdx(in.wp); let dpyN = dpdy(in.wp);
    let dvxN = dpdx(in.tuv.y); let dvyN = dpdy(in.tuv.y);
    let tRawN = dpxN * dvxN + dpyN * dvyN;
    let tLenN = length(tRawN);
    let tAxisN = select(vec3f(0., 1., 0.), tRawN / max(tLenN, 1e-6), tLenN > 1e-6);
    let vPerpN = normalize(Vv - tAxisN * dot(Vv, tAxisN) + vec3f(1e-6));
    let ndvCyl = clamp(dot(N, vPerpN), 0., 1.);
    let isSideNotch = (pid == 6) && (in.wp.y < .735) && (in.wp.x < 2.84);
    if (pid >= 2) {
      // Unlit frosted glass tubes inside a recessed black box: dark smoky cool translucent glass (NOT bright beige plastic!)
      let unlitGlass = vec3f(.0105, .0053, .0107) * 1.15 + vec3f(.026, .024, .030) * (nightSkyN * 2.2 + topGraze * 1.10);
      let glassRim = (nightSkyN * 1.2 + topGraze * 1.4) * fresGlass * .85;
      // Hide bottom-left side vent glow pill completely into dark recessed cavity when blue border is OFF!
      col = select(unlitGlass + glassRim, boxBaseBlack * .75, isSideNotch && tubePwr < .02);
    } else if (pid == 1) {
      // Recessed matte-black metal backplate: stays DEEP DARK CHARCOAL when unlit, and catches localized per-letter
      // cherry-crimson glow directly behind active O/P/E/N letters + tight cobalt-blue perimeter glow near the border!
      let darkBack = mix(vec3f(.0105, .0053, .0107), boxBaseBlack, .40) * .70;
      let dSign = in.wp - vec3f(3.034, .908, 11.22);
      // Sign local horizontal axis r_right ~ normalize([0.574, 0.08, 0.815]) along the face from O -> N
      let uLocal = clamp(dot(dSign, normalize(vec3f(.574, .08, .815))) / .58 + .5, 0., 1.);
      let vLocal = clamp(dSign.y / .38 + .5, 0., 1.);
      let wO = exp(-pow((uLocal - .16) / .16, 2.));
      let wP = exp(-pow((uLocal - .38) / .16, 2.));
      let wE = exp(-pow((uLocal - .61) / .16, 2.));
      let wN = exp(-pow((uLocal - .84) / .16, 2.));
      let redLoc = clamp((wO * a.react.x + wP * a.react.y + wE * a.react.z + wN * a.react.w) / max(wO + wP + wE + wN, .25), 0., 1.);
      let inLetterBox = smoothstep(.04, .16, uLocal) * smoothstep(.04, .16, 1. - uLocal) * smoothstep(.08, .22, vLocal) * smoothstep(.08, .22, 1. - vLocal);
      let dEdge = min(min(uLocal, 1. - uLocal), min(vLocal, 1. - vLocal));
      let blueRim = exp(-dEdge * 13.0);
      let redBack = vec3f(.92, .005, .009) * (redLoc * (.22 + .78 * inLetterBox));
      let blueBack = vec3f(.004, .038, .36) * (blueAvg * blueRim);
      col = darkBack + (redBack + blueBack) * (.55 + .45 * ao);
    } else {
      // Folded matte-black sheet-steel transformer cabinet: exact hue & luminance match to 24 HOUR COIN LAUNDRY frame in BOTH lit & cutout!
      // CRITICAL: Outer left/top/bottom cabinet sides face AWAY from the neon face and stay pure charcoal-black (NEVER tinted purple!).
      // Only the front bezel lip (facing +nFront) or inner recessed bezel cheek catches subtle red/blue neon reflection!
      let albMod = clamp(dot(alb, vec3f(.333)) / .029, .78, 1.28);
      let sideLight = nightSkyN * (upW * .45 + .10) + topGraze * .18;
      let nFrontS = normalize(vec3f(.805, -.150, -.574));
      let dSignC = in.wp - vec3f(3.034, .908, 11.22);
      let zFrontC = dot(dSignC, nFrontS);
      // Strictly gate lipGlow to the front bezel face (zFrontC > -0.025 AND NOT the outer left side wall N.x < -0.15!)
      let isFrontRim = smoothstep(-.028, -.004, zFrontC) * smoothstep(.20, .75, dot(N, nFrontS));
      let isInnerCheek = smoothstep(-.028, -.002, zFrontC) * smoothstep(.35, .85, dot(N, normalize(vec3f(.574, .08, .815))));
      let lipGlow = vec3f(.42, .005, .008) * (a.react.x * .60 + redAvg * .40) + vec3f(.008, .055, .38) * blueAvg;
      col = boxBaseBlack * albMod * (.82 + .22 * ao) + boxBaseBlack * (sideLight * 8.0) + lipGlow * max(isFrontRim * .18, isInnerCheek * .32);
    }

    // Blazing physical gas-discharge neon plasma emission on lit glass tubes!
    // Uses true linear HDR spectral emission (warm ivory-cream centerline after sRGB clip, pure saturated 640 nm cherry-red
    // & 465 nm electric cobalt-blue glass edges + real optical lens halation in the scene composite pass!).
    if (tubePwr > .005) {
      if (pid == 6) {
        let coreB = smoothstep(.38, .82, ndvCyl);
        let blueEdge = vec3f(.012, .22, 9.2);
        let blueCore = vec3f(.74, 1.00, 16.5);
        let notchScale = select(1.0, 1.05, isSideNotch);
        col += mix(blueEdge, blueCore, coreB) * (tubePwr * notchScale);
      } else {
        let coreR = smoothstep(.38, .78, ndvCyl);
        let redEdge = vec3f(8.2, .010, .014);
        let redCore = vec3f(15.5, 1.05, .70);
        col += mix(redEdge, redCore, coreR) * tubePwr;
      }
    }
  } else if (isFoliage) {
    // Physically-based nocturnal botanical & weathered blow-molded black HDPE nursery pot PBR:
    //  - 2048x1024 atlas already encodes calibrated UV-faded charcoal HDPE (0.019 linear, satin rough 0.41 + scuffs/dust),
    //    damp bark/perlite potting soil, 5 ringed fibrous palm canes, and 3-age dark waxy botanical chlorophyll fronds!
    let isLeaf = smoothstep(.05, .20, sss);
    let folAlb = alb;
    let folDiff = folAlb * (1. - metal);
    let nightSky = max(s.amb.rgb, vec3f(.006, .008, .012)) * 1.45;
    let skyIrr = nightSky * (upW * .88 + corridorW * .38 + .20);
    let winDir = normalize(vec3f(.86, .18, -.46));
    let winDot = max(dot(N, winDir), 0.);
    let winWrap = mix(winDot, (dot(N, winDir) + .22) / 1.22, isLeaf * .45);
    let winBounce = vec3f(.125, .070, .025) * s.lampW.w * (max(winWrap, 0.) * .95 + dnW * .42 + .08);
    var headGround = vec3f(0.);
    if (s.head.w > .001) {
      let dHg = in.wp - s.head.xyz; let rHg = length(dHg);
      let shG = beamShape(dHg / max(rHg, 1e-4));
      headGround = s.kH.rgb * s.head.w * shG / (rHg * rHg + .5) * .12 * (dnW * .75 + .10);
    }
    col = folDiff * ao * (skyIrr + winBounce + headGround);
    // Crisp semi-matte blow-molded HDPE dielectric sheen on the black pot rim/ribs + waxy cuticle sheen on palm fronds!
    let fNdv = clamp(1. - max(dot(N, Vv), 0.), 0., 1.);
    let fresF = .042 + .958 * pow(fNdv, 4.2);
    let Hw = normalize(winDir + Vv);
    let ndhW = max(dot(N, Hw), 0.);
    let winSpec = pow(ndhW, mix(14., 42., 1. - rough)) * fresF * winDot * (1. - rough * .58) * .65;
    col += (ao * ao) * ((nightSky + winBounce * .45 + headGround * .35) * (fresF * (1. - rough * .62) * .42) + vec3f(.22, .13, .055) * s.lampW.w * winSpec);
  } else {
    // (a) Open street-canyon sky strip: brightest overhead (+Y) & along open misty corridor (+-Z), occluded inside recessed doorway!
    let doorSkyOcc = mix(.56, 1., smoothstep(3.45, 4.40, in.wp.x));
    let skyIrr = duskSky * (upW * .78 + corridorW * .30 + .14) * doorSkyOcc;
    // (b) Left corner plaster wall bounce GI (-X): brightly lit warm amber by the wall lantern, dimming live with s.lampW.w & distance!
    let leftProx = exp(-max(in.wp.x - 3.4, 0.) * .26);
    let leftWallRad = s.amb.rgb * vec3f(.82, .78, .66) + vec3f(.215, .078, .022) * s.lampW.w * leftProx;
    // (c) Right stone building wall bounce GI (+X): cool slate-violet fill strengthening as she nears the right sidewalk
    let rightProx = smoothstep(4.2, 8.6, in.wp.x);
    let rightWallRad = s.amb.rgb * vec3f(1.02, .88, .78) * (.55 + .45 * rightProx);
    let wallGI = (leftWallW * leftWallRad + rightWallW * rightWallRad) * .58;
    // (d) Live multi-light height-attenuated snow ground bounce GI (-Y): bounces sky + wall lantern + far lamps + headlights upward!
    let xCurbL = 3.87 + .280 * (in.wp.z - 30.0);
    let xCurbR = 7.85 + .328 * (in.wp.z - 27.3);
    let pavH = .125 * (1. - smoothstep(xCurbL - .06, xCurbL + .08, in.wp.x)) + .115 * smoothstep(xCurbR - .06, xCurbR + .08, in.wp.x);
    let gY = (-4.55 + (in.wp.z - 30.0) * (-.0987) + pavH);
    let hAboveG = max(in.wp.y - gY, 0.);
    let snowNear = mix(.44, 1., exp(-hAboveG * .92));
    let snowSky = s.amb.rgb * vec3f(.88, 1.04, 1.04);
    let snowWall = vec3f(.052, .021, .016) * s.lampW.w * exp(-max(in.wp.x - 3.4, 0.) * .14);
    let snowFar = vec3f(.024, .009, .006) * s.lampF.w;
    var snowHead = vec3f(0.);
    if (s.head.w > .001) {
      let shB = beamShape(normalize(vec3f(in.wp.x, gY, in.wp.z) - s.head.xyz));
      snowHead = s.kH.rgb * s.head.w * shB * .018;
    }
    let snowIrr = (snowSky + snowWall + snowFar + snowHead) * (dnW * .48 + .12) * snowNear;
    col = diffAlb * ao * (skyIrr + wallGI + snowIrr);
    // Crisp ambient grazing Fresnel, Charlie wool sheen & subtle damp-snow crown sky catchlight (cavity-occluded by ao*ao)
    let oneMinusNdv = clamp(1. - max(dot(N, Vv), 0.), 0., 1.);
    let ambF = mix(vec3f(.05), alb, metal) * pow(oneMinusNdv, 3.2) * (1. - rough * .68) * (1. - sss * .75);
    let crownFrost = smoothstep(.52, .94, N.y) * (1. - sss) * .16;
    col += (ao * ao) * duskSky * (ambF * 1.25 + mix(alb, vec3f(.52, .52, .60), .38) * sheen * .42 * (oneMinusNdv * oneMinusNdv) + vec3f(.45, .48, .58) * crownFrost);
  }

  // Soft cavity self-shadowing (headscarf overhangs forehead/cheeks; wool folds / machine crevices / 3D palm crown & pot throat!)
  let dirCav = mix(1., ao, select(.52, .72, isFoliage));
  // 2. Wall lantern (real physical warm golden-amber key; skipped on isNeon, isAwning, isGarage & isCourier!)
  if (s.lampW.w > .001 && !isNeon && !isAwning && !isGarage && !isCourier) {
    let dW = s.lampW.xyz - in.wp; let rW = length(dW); let Lw = dW / max(rW, 1e-4);
    let cornerVis = select(select(select(mix(.32, 1., smoothstep(3.55, 4.45, in.wp.x)), .65, isMachine), mix(.65, 1., smoothstep(-4.2, -2.5, in.wp.x)), isFlying), .24, isFoliage);
    let radW = s.kW.rgb * s.lampW.w * cornerVis * exp(-s.cam.w * rW) / (rW * rW + .25) * 6.00 * dirCav;
    col += shadePbr(N, Vv, alb, rough, metal, sheen, sss, Lw, radW);
    if (isFoliage && sss > .05) {
      let transW = pow(clamp(dot(Vv, -Lw), 0., 1.), 2.2) * .45 + max(dot(-N, Lw), 0.) * .35;
      col += radW * alb * vec3f(.65, 1.15, .38) * sss * transW * .55;
    }
  }
  // 3. Far misty alley streetlamps (skipped on isNeon, isAwning, isGarage & isCourier!)
  if (s.lampF.w > .001 && !isNeon && !isAwning && !isGarage && !isCourier) {
    let dF = s.lampF.xyz - in.wp; let rF = length(dF); let Lf = dF / max(rF, 1e-4);
    let farVis = select(1., .12, isFoliage);
    let radF = s.kF.rgb * s.lampF.w * farVis * exp(-s.cam.w * rF) / (rF * rF + .25) * 14.5 * dirCav;
    col += shadePbr(N, Vv, alb, rough, metal, sheen, sss, Lf, radF);
  }
  // 4. Sweeping Ackermann car headlights (live overlap! Dipped beam rakes across coat weave, shawl, steel,
  //    black HDPE pot satin sheen, translucent botanical palm fronds & warm cream-stucco wall bounce behind the plant!)
  if (s.head.w > .001) {
    let dH = in.wp - s.head.xyz; let rH = length(dH); let vH = dH / max(rH, 1e-4);
    let sh = beamShape(vH);
    if (sh > .001) {
      // Radiometrically matched to event_headlights.jpg stucco irradiance right behind the potted palm (wall_lin / 0.42 = 0.88 at u=0.45)!
      let hGain = select(select(2.65, 4.65, isFoliage), .45, isNeon);
      let radH = s.kH.rgb * s.head.w * sh * exp(-s.cam.w * rH) / (rH * rH + .25) * hGain * dirCav;
      // Use true calibrated albedo directly on our dark black-HDPE & 4-state botanical atlas!
      let albH = select(alb, alb * .95, isFoliage);
      col += shadePbr(N, Vv, albH, rough, metal, sheen, select(sss, 0., isFoliage), -vH, radH);
      if (isFoliage) {
        let Hh = normalize(-vH + Vv);
        let ndhH = max(dot(N, Hh), 0.);
        let ndlH = max(dot(N, -vH), 0.);
        let vdhH = clamp(dot(Vv, Hh), 0., 1.);
        let fresH = .042 + .958 * pow(clamp(1. - vdhH, 0., 1.), 5.0);
        // Crisp dielectric satin highlight sweeping across the black HDPE pot shoulder/rim & waxy palm cuticles!
        let specH = pow(ndhH, mix(14., 48., 1. - rough)) * fresH * ndlH * select(.86, .42, sss > .05) * (1. - rough * .48);
        col += radH * vec3f(specH);
        // Real headlight GI bounce off the light cream stucco wall directly behind the palm:
        // illuminates the back of the leaves (transmitting subtle warm-emerald SSS forward toward camera!) + subtle warm rim on pot!
        let wallNrmH = normalize(vec3f(-.35, -.11, -.93)); // cream stucco behind plant emits bounce along wallNrmH (toward camera)
        let wallBounceRad = radH * vec3f(.55, .48, .38) * .42;
        let backNdl = max(dot(N, -wallNrmH), 0.);
        col += wallBounceRad * albH * (max(dot(N, wallNrmH), 0.) * .42 + .22) * ao;
        if (sss > .05) {
          // Direct headlight translucency + warm cream-wall back-bounce SSS through healthy thin green leaflets!
          let transDir = max(dot(-N, -vH), 0.) * .52 + pow(clamp(dot(Vv, vH), 0., 1.), 2.4) * .38;
          let transWall = (.45 + .55 * backNdl) * mix(.45, 1.0, ao);
          col += (radH * transDir + wallBounceRad * transWall * 1.55) * albH * vec3f(.82, 1.42, .28) * (sss * .88);
        }
      }
    }
  }
  // 4b. Interactive moveable RT light on 3D actors (calibrated 1/PI physical match to wall/sidewalk, matte porous terracotta clay,
  //     deep waxy palm chlorophyll + crown/pot self-shadowing + warm wall/ground GI fill!)
  if (rt.extra.x > .5 && rt.pos.w > .001) {
    let dRt = rt.pos.xyz - in.wp;
    let d2R = dot(dRt, dRt);
    let rRt = sqrt(max(d2R, 1e-4));
    let Lr = dRt / rRt;
    let spotR = select(1.0, pow(smoothstep(rt.cone.x, rt.cone.y, dot(-Lr, rt.dir.xyz)), 2.0), rt.dir.w > .5);
    // Exact 1/PI Lambertian radiometric parity with applyRtSurface() on the stucco wall & concrete right next to the pot!
    let attR = rt.pos.w * spotR / (d2R + rt.color.w * rt.color.w + .08);
    let modeRt = i32(round(rt.cone.w));
    if (attR > 1e-4) {
      let isLeafR = select(0., smoothstep(.05, .20, sss), isFoliage);
      let hPot = in.wp.y - a.bmin0.y;
      let pCtrF = a.bmin0.xyz + vec3f(a.bspan0.x * .5, .44, a.bspan0.z * .5);
      // Respect calibrated 2048x1024 black HDPE nursery pot & 4-state semi-healthy palm atlas (neutral RGB scaling preserves
      // dead papery straw-brown fronds & yellowing chlorotic tips alongside deep dark hunter-emerald healthy inner fronds!)
      let leafVar = .90 + .20 * (sin(in.wp.x * 29. + in.wp.y * 23.) * cos(in.wp.z * 31. - in.wp.x * 17.) * .5 + .5);
      let leafAlb = alb * .64 * leafVar;
      var albR = select(alb, mix(alb, leafAlb, isLeafR), isFoliage);
      // Blow-molded black HDPE stays semi-matte satin (rough ~0.41..0.62, dusty base ~0.82); palm leaves stay waxy satin!
      var roughR = select(rough, clamp(rough, .26, .94), isFoliage);
      if (isNeon) {
        let pidN = pidA;
        // Baked matte-black steel housing stays true charcoal-black even under close-up orb light; frosted borosilicate tubes read smoky-glassy!
        albR = select(alb * .14, vec3f(.24, .26, .28), pidN >= 2);
        roughR = select(max(rough, .62), .12, pidN >= 2);
      }

      // Crown & pot self-shadowing on foliage; live 3D steel rod shadows + underside overhang occlusion on corrugated awning!
      var selfSh = dirCav;
      if (isFoliage) {
        let relP = in.wp - pCtrF;
        let towardL = dot(relP, Lr);
        let crownSh = mix(.24, 1.0, smoothstep(-.38, .26, towardL));
        // Deep botanical crown cavity occlusion around the 5 clumping canes & inner soil throat
        let throatOcc = mix(.36, 1.0, smoothstep(.26, .66, hPot));
        // Overhanging rolled HDPE lip shadows the ribbed shoulder right underneath when orb is high!
        let lipSh = 1. - .42 * smoothstep(.20, .62, Lr.y) * exp(-pow((hPot - .315) / .036, 2.));
        selfSh = mix(mix(.44, 1.0, ao) * lipSh, crownSh * throatOcc * mix(.26, 1.0, ao), isLeafR);
      } else if (isAwning) {
        // Real analytical 3D rod shadows onto the corrugated awning roof ribs (skip self-shadowing on the rods themselves!)
        var rodShA = 1.0;
        if (pidA == 0 || pidA == 1) {
          let p0a = in.wp + N * .018;
          let rL = rt.color.w;
          // Exact 3-rod segment shadow test onto the corrugated roof panels!
          let rA = array<vec3f, 3>(vec3f(-2.5412, 2.5467, 13.9852), vec3f(-0.2456, 2.3535, 12.9674), vec3f(1.7330, 2.1907, 12.0897));
          let rB = array<vec3f, 3>(vec3f(-3.1763, 0.9386, 13.3308), vec3f(-0.8064, 0.7411, 12.2545), vec3f(1.1731, 0.5699, 11.3451));
          let uSeg = rt.pos.xyz - p0a;
          let aD = dot(uSeg, uSeg);
          for (var rk = 0; rk < 3; rk++) {
            let vSeg = rB[rk] - rA[rk];
            let wSeg = p0a - rA[rk];
            let bD = dot(uSeg, vSeg); let cD = dot(vSeg, vSeg);
            let dD = dot(uSeg, wSeg); let eD = dot(vSeg, wSeg);
            let den = aD * cD - bD * bD;
            if (den > 1e-6) {
              var sc = clamp((bD * eD - cD * dD) / den, 0., 1.);
              var tc = clamp((aD * eD - bD * dD) / den, 0., 1.);
              sc = clamp((bD * tc - dD) / max(aD, 1e-6), 0., 1.);
              tc = clamp((bD * sc + eD) / max(cD, 1e-6), 0., 1.);
              if (sc > .015 && sc < .985) {
                let dR = length((p0a + uSeg * sc) - (rA[rk] + vSeg * tc));
                let pen = max(.014, rL * sc * .55);
                let umb = clamp(.015 / max(.015 + pen * .72, 1e-4), .22, 1.0);
                rodShA = min(rodShA, mix(1. - umb * .88, 1.0, smoothstep(.010, .015 + pen * 1.45, dR)));
              }
            }
          }
          // When orb drops below the corrugated roof plane, smoothly occlude upward-facing top ribs!
          let roofN = vec3f(-.286, .845, -.452);
          let aboveRoof = dot(rt.pos.xyz - in.wp, roofN);
          let underOcc = select(1.0, smoothstep(-.22, .12, aboveRoof), N.y > .25);
          rodShA *= underOcc;
        }
        selfSh = mix(.38, 1.0, ao) * rodShA;
      }

      var rtAdd = vec3f(0.);
      if (modeRt != 2) {
        let radR = (rt.color.rgb / 3.14159265) * (attR * selfSh);
        let ndlR = max(dot(N, Lr), 0.);
        // Velvety Oren-Nayar diffuse (matches stucco/concrete shading seamlessly!)
        let diffR = albR * (1. - metal) * orenNayar(N, Lr, Vv, roughR);
        // Controlled dielectric specular on foliage/clay; full Cook-Torrance GGX metallic PBR on corrugated awning & steel rods!
        let Hr = normalize(Lr + Vv);
        let ndhR = max(dot(N, Hr), 0.);
        let vdhR = clamp(dot(Vv, Hr), 0., 1.);
        let fresR = .042 + .958 * pow(clamp(1. - vdhR, 0., 1.), 5.0);
        // True GGX-shaped dielectric satin specular on blow-molded black HDPE nursery pot (catches smooth vertical plastic highlight
        // along rolled rim & ribbed shoulder, dropping to matte on scuffs/soil!) + crisp waxy cuticle specular on palm fronds!
        let ndvR0 = max(dot(N, Vv), .02);
        let aF = max(roughR * roughR, .025);
        let a2F = aF * aF;
        let dDenF = ndhR * ndhR * (a2F - 1.) + 1.;
        let DF = a2F / max(3.14159265 * dDenF * dDenF, 1e-5);
        let kF = (roughR + 1.) * (roughR + 1.) * .125;
        let GF = (ndvR0 / (ndvR0 * (1. - kF) + kF)) * (ndlR / (ndlR * (1. - kF) + kF));
        let ggxDie = min((DF * GF) / max(4. * ndvR0 * ndlR, 1e-4), 8.0) * fresR * ndlR * 2.0;
        let specLeaf = ggxDie * .26;
        let specPot = ggxDie * .75 * (1. - smoothstep(.70, .92, roughR));
        var specR = select(vec3f(specPot), vec3f(mix(specPot, specLeaf, isLeafR)), isFoliage);
        if (isNeon) {
          let pidR = pidA;
          let glassSpec = pow(ndhR, 92.) * fresR * ndlR * 1.35 + pow(ndhR, 24.) * fresR * ndlR * .22;
          let steelSpec = pow(ndhR, 34.) * fresR * ndlR * .14 * (1. - roughR * .45);
          specR = select(vec3f(steelSpec), vec3f(glassSpec), pidR >= 2);
        } else if (isAwning && ndlR > .001) {
          let ndvR = max(dot(N, Vv), .02);
          let aR = max(roughR * roughR, .012);
          let a2R = aR * aR;
          let dDenR = ndhR * ndhR * (a2R - 1.) + 1.;
          let DR = a2R / max(3.14159265 * dDenR * dDenR, 1e-5);
          let F0r = mix(vec3f(.04), albR, metal);
          let FR = F0r + (vec3f(1.) - F0r) * pow(clamp(1. - vdhR, 0., 1.), 5.);
          let kR = (roughR + 1.) * (roughR + 1.) * .125;
          let GR = (ndvR / (ndvR * (1. - kR) + kR)) * (ndlR / (ndlR * (1. - kR) + kR));
          // Match rt_light.js PI-normalized metallic radiance (gentle metallic shoulder keeps cylindrical rods crisp even right beside the orb!)
          let rawSp = min((DR * GR) / max(4. * ndvR * ndlR, 1e-4), 14.0) * FR * ndlR * 2.4;
          specR = rawSp / (vec3f(1.) + rawSp * .32);
        }
        rtAdd += radR * (diffR + specR);

        // Physically-driven Barré-Brisebois / Frostbite botanical subsurface scattering (SSS):
        // Healthy thin chlorophyll leaflets (sss=0.54..0.68) transmit warm-emerald light when backlit or side-lit,
        // while thick midribs, canes, dead papery brown fronds (sss=0.04) and black HDPE pot (sss=0) stay opaque!
        if (isFoliage && sss > .05) {
          let hSss = normalize(Lr + N * .38);
          let fwdScat = pow(clamp(dot(Vv, -hSss), 0., 1.), 2.4);
          let backWrap = max(dot(-N, Lr) * .72 + .28, 0.) * .52;
          let transR = (backWrap + fwdScat * 1.15) * mix(.45, 1.0, ao);
          rtAdd += radR * leafAlb * vec3f(.95, 1.55, .28) * (sss * transR * 1.45);
        }
      }

      // Soft warm GI bounce fill from the newly illuminated stucco wall & sidewalk onto the shadowed side of pot & fronds!
      if (modeRt != 1 && rt.cone.z > .01) {
        let wallDir = normalize(vec3f(-.36, -.08, -.93)); // stucco wall behind pot emits warm bounce toward +wallDir (into scene)
        let giW = (max(dot(N, wallDir), 0.) * .45 + max(-N.y, 0.) * .55 + .22) * mix(.35, 1.0, ao);
        let giCol = rt.color.rgb * vec3f(.44, .38, .34) * (attR / 3.14159265) * (.18 * rt.cone.z * giW);
        rtAdd += albR * giCol;
      }

      // Match stucco/sidewalk overflow-proof highlight shoulder so close-up terracotta & fronds keep rich photographic color!
      let rMax = max(rtAdd.r, max(rtAdd.g, rtAdd.b));
      if (rMax > .72) {
        let xR = rMax - .72;
        let kR = .72 + .52 * (xR / (.85 + xR));
        rtAdd *= kR / rMax;
      }
      col += rtAdd;
    }
  }
  if (isMachine && !isFlying && in.mat.y > .5) {
    // Recessed dim warm amber telemetry pinprick inside the precision hangar bay (only visible when door opens!)
    col += vec3f(.62, .20, .035);
  }
  if (isMachine && !isFlying && s.droneLed.w > .001) {
    // Physical normal-gated crimson interior bounce on the open bay walls & open inner door panel ONLY
    // (dot(N, L) <= 0 on all exterior left/top/back steel faces -> literal ZERO light leak outside the box!).
    let dBayL = s.droneLed.xyz - in.wp;
    let r2B = dot(dBayL, dBayL);
    if (r2B < .64) {
      let rB = sqrt(r2B + .012);
      let Lb = dBayL / max(sqrt(r2B), 1e-4);
      let ndlB = max(dot(N, Lb), 0.);
      // Also require point to be strictly inside or in front of the bay mouth (never outside left/top/bottom shell!)
      let winB = smoothstep(.80, .18, sqrt(r2B));
      if (ndlB > .01) {
        let radB = vec3f(.055, .0016, .0005) * s.droneLed.w * winB / (r2B + .025);
        col += shadePbr(N, Vv, alb, rough, metal, sheen, sss, Lb, radB);
      }
    }
  }
  if (isFlying && s.droneLed.w > .001) {
    // Physical recessed 635 nm crimson navigation/telemetry micro-LED on top of the dorsal hub cap + titanium bezel glint!
    let dLedA = length(in.wp - s.droneLed.xyz);
    if (dLedA < .055) {
      let ledCore = exp(-pow(dLedA / .0095, 2.)) * smoothstep(-.25, .45, N.y) * s.droneLed.w;
      let ledRim = exp(-pow(dLedA / .030, 2.)) * (.16 + .55 * metal) * s.droneLed.w;
      col += vec3f(3.8, .095, .024) * ledCore + vec3f(.16, .006, .002) * ledRim;
    }
  }
  let al = clamp(a.env * doorVis, 0., 1.);
  return O(vec4f(col * al, al), vec4f(in.wp.z * al, al, in.velPx.x * al, in.velPx.y * al));
}`;

const SNOW = `
struct S {
  res: vec2f, img: vec2f,
  cam: vec4f,      // fx, fy: focal lengths as fractions of the plate; depth map's near distance, m; fog per metre
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,   // lamp places (w: its level now) and strengths
  amb: vec4f,      // a flake under the sky alone
  air: vec4f,      // xyz: how far the wind and the fall have carried the air, m, wrapped to the box; w: seconds, wrapped at 512
  wind: vec4f,     // xyz: the air's velocity now, m/s; w: exposure time, s
  lens: vec4f,     // aperture diameter, m; focus distance, m; split; (the fog's scattering strength, used by the scene pass)
  fog0: vec4f, fog1: vec4f, fog2: vec4f,
  worg: vec4f, wext: vec4f,   // the wind field's corner and extent, m
  head: vec4f, headDir: vec4f, kH: vec4f,   // a passing car's headlights: place (w: level now), beam direction (w: cosine of the beam's edge), strength (w: cosine of its full-strength core)
  droneLed: vec4f, // flying interceptor dorsal 635 nm crimson micro-LED: xyz camera-space pos (m), w live intensity
  phoneFlash: vec4f,
  flashDir: vec4f,
  alleyLamp: vec4f,
};
@group(0) @binding(0) var<uniform> s: S;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tBase: texture_2d<f32>;
@group(0) @binding(3) var tWall: texture_2d<f32>;
@group(0) @binding(4) var tFar: texture_2d<f32>;
@group(0) @binding(5) var tDepth: texture_2d<f32>;

struct ActSceneMiniU { footL: vec4f, footR: vec4f, root: vec4f };
@group(0) @binding(6) var tWind: texture_3d<f32>;
@group(0) @binding(7) var<storage, read> P: array<vec4f>;            // two per flake: place and age; its own turbulent velocity
@group(0) @binding(8) var<storage, read> vis: array<u32>;            // compacted indices of visible flakes from CULL pass
@group(0) @binding(9) var tActorZ: texture_2d<f32>;                  // live 3D actor depth so flakes pass both in front & behind her
@group(0) @binding(10) var<uniform> actS: ActSceneMiniU;             // live 3D actor capsule for physical headlight shadow on flakes
const TAU = 6.2831853; const WRAP = 512.;
fn pcg(v: u32) -> u32 { let x = v * 747796405u + 2891336453u; let w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(i: u32, k: u32) -> f32 { return f32(pcg(i * 16u + k)) / 4294967296.; }
fn light(t: texture_2d<f32>, uv: vec2f, lod: f32) -> vec3f { let l = select(0., max(0., lod + log2(f32(textureDimensions(t).x) * 2. / s.img.x)), lod > 0.); let c = textureSampleLevel(t, smp, uv, l).rgb; return c * c; }
fn snowSigma() -> f32 { return select(s.cam.w, s.amb.w, s.amb.w > 0.); }
fn lamp(p: vec3f, L: vec4f, K: vec4f) -> vec3f {
  let d = L.xyz - p; let r2 = dot(d, d) + .04; let r = sqrt(r2);
  let c = dot(d, p) / (r * length(p));                                // 1: the lamp is straight behind the flake
  let g = .62; let fwd = (1. - g * g) / pow(1. + g * g - 2. * g * c, 1.5);
  return K.rgb * L.w * (.55 + .45 * min(fwd, 7.)) * exp(-snowSigma() * r) / r2;
}
// A dipped headlight's beam: nearly all its light below a line just under the horizontal, a hot patch under that
// line, a broad wash nearer the car, and above the line only stray light. v: direction from the lamp.
// Uses explicit x*x (never signed pow(x,2.)) for strict WGSL portability; supports live multiple-scattering spread.
fn beamShapeEx(v: vec3f, spread: f32) -> f32 {
  let f = s.headDir.xyz; let fw = dot(v, f); if (fw <= .02) { return 0.; }
  let rgt = normalize(vec3f(f.z, 0., -f.x));
  let upB = cross(f, rgt);
  let az = degrees(atan2(dot(v, rgt), fw)); let el = degrees(atan2(dot(v, upB), fw));
  let wMul = 1. + spread * .85;
  let cutLo = -1.5 - spread * 3.5;
  let cutHi = .5 + spread * 4.5;
  let below = 1. - smoothstep(cutLo, cutHi, el + .6);
  let eH = (el + 2.5) / (4. * wMul); let aH = az / (18. * wMul);
  let eF = (el + 2.5) / (14. * wMul); let aF = az / (38. * wMul);
  let eS = el / (25. * wMul); let aS = az / (45. * wMul);
  let hot = exp(-(eH * eH + aH * aH));
  let fore = .22 * exp(-(eF * eF + aF * aF));
  let stray = (.05 + .07 * spread) * exp(-(eS * eS + aS * aS));
  return stray + below * (hot + fore);
}
// Dual-headlamp (±0.70 m spacing, matching stages/event_headlights.py) front-lit / backscatter physical snow response:
//   - Authored halogen emitter chromaticity (1.0, 0.86, 0.68) at measured luminance Y(k_flake) for neutral white snow crystals
//   - Front-lit / retro-backscatter HG phase (g = -0.35) instead of forward-scatter streetlamp phase
//   - Live fog/snow direct extinction (s.amb.w) + subtle multiple-scattering beam softening (15% of spread in s.kW.w)
//   - Per-lamp 3D walking-actor capsule shadow occlusion so flakes behind the walker drop cleanly into shadow
fn headlight(p: vec3f) -> vec3f {
  if (s.head.w <= 0.) { return vec3f(0.); }
  let lw = vec3f(.2126, .7152, .0722);
  // Authored halogen emitter color on high-albedo white ice crystals (~3.2x stucco albedo -> 2.6x flake gain on measured k_flake)
  let emitCol = vec3f(1.0, .89, .74);
  let K = dot(s.kH.rgb, lw) * emitCol / dot(emitCol, lw) * 2.6;
  let f = s.headDir.xyz;
  let rgt = normalize(vec3f(f.z, 0., -f.x));
  let V = normalize(-p);
  let sig = snowSigma();
  let spread = max(s.kW.w, 0.);
  let hasActorOcc = (actS.footL.w > .05) && (actS.root.w >= -.01);
  let actBase = actS.root.xyz;
  var acc = vec3f(0.);
  for (var si = 0; si < 2; si++) {
    let side = select(-.70, .70, si == 1);
    let H = s.head.xyz + rgt * side;
    let toP = p - H;
    let r2 = dot(toP, toP) + .04;
    let r = sqrt(r2);
    let v = toP / max(r, 1e-4);
    let bSharp = beamShapeEx(v, 0.);
    let B = select(bSharp, mix(bSharp, beamShapeEx(v, spread), .15), spread > .001);
    if (B > .002) {
      var occ = 1.;
      if (hasActorOcc && r > 1.0) {
        let toAct = actBase - H;
        let along = dot(toAct, v);
        if (along > .5 && along < r - .20) {
          let qA = (H + v * along) - actBase;
          let dy = qA.y - .82;
          let dRad = length(vec2f(length(qA.xz), max(abs(dy) - .68, 0.)));
          occ = mix(.12, 1., smoothstep(.16, .42, dRad));
        }
      }
      let c = clamp(dot(v, V), -1., 1.);
      let g = -.35;
      let hgBack = (1. - g * g) / pow(1. + g * g - 2. * g * c, 1.5);
      let P = .65 + .35 * min(hgBack, 7.);
      acc += .5 * K * s.head.w * B * P * occ * exp(-sig * r) / r2;
    }
  }
  return acc;
}

fn r2(i: u32, k: u32) -> f32 { return f32(pcg(pcg(i) + k)) / 4294967296.; }
const LOBES = 5u;
struct V { @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) col: vec4f,      // the sky's light on it and the fog's own light in front of it; a: its opacity
  @location(1) @interpolate(flat) seg: vec4f,      // where it was at the start and the end of the exposure, px
  @location(2) @interpolate(flat) rad: vec4f,      // blur radius of the whole flake, px; split line, px; the flake's own radius, px; defocus radius, px
  @location(3) @interpolate(flat) lc: vec4f,       // streetlamps + drone light on it; a: how far it has turned, radians
  @location(4) @interpolate(flat) ld: vec4f,       // direction the streetlamps' light comes from; w: 1 when the flake is large enough on screen to show its shape
  @location(5) @interpolate(flat) id: u32,
  @location(6) @interpolate(flat) opt: vec4f,      // xy: radial unit dir from lens center, z: subtle mid-exposure flutter bend (px), w: normalized radius from lens center (0..1)
  @location(7) @interpolate(flat) hc: vec4f,       // car headlight linear radiance on flake (separate so HDR glare handles it cleanly without oversized hand-drawn skirt!)
  @location(8) @interpolate(flat) hd: vec4f,       // xyz: unit dir from flake toward headlights
  @location(9) @interpolate(flat) vDir: vec4f };   // xyz: exact per-flake unit view dir toward camera (-p / |p|)
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> V {
  let i = vis[inst];
  var o: V; o.pos = vec4f(2., 2., 2., 1.);                           // off screen unless the flake is worth drawing
  let size = .0008 + .0066 * pow(rnd(i, 3u), 2.7);                    // radius, m: many small, few large (wet snow near freezing clumps)
  let fall = .85 + (rnd(i, 4u) - .5) * .5 + size * 120.;              // m/s: large flakes fall faster
  let st = P[2u * i]; let tv = P[2u * i + 1u]; var p = st.xyz; let age = st.w;
  let big = size / .004; let ck = TAU * s.air.w / WRAP;              // flutter: large flakes swing more (whole turns per 512 s, so the clock wraps unseen)
  let fxF = round(130. + 240. * rnd(i, 6u)); let phX = TAU * rnd(i, 7u);
  let fzF = round(110. + 240. * rnd(i, 8u)); let phZ = TAU * rnd(i, 9u);
  p.x += (.006 + .03 * big) * sin(fxF * ck + phX);
  p.z += (.006 + .03 * big) * sin(fzF * ck + phZ);
  if (p.z < .75) { return o; }

  // Where it lands in the plate and on the canvas (the plate is fitted to the window, cropping the longer side).
  let uv = vec2f(.5 + s.cam.x * p.x / p.z, .5 - s.cam.y * p.y / p.z);
  if (uv.x < -.05 || uv.x > 1.05 || uv.y < -.05 || uv.y > 1.05) { return o; }
  let ar = s.res.x / s.res.y; let iar = s.img.x / s.img.y;
  var fit = vec2f(1.); if (ar > iar) { fit.y = ar / iar; } else { fit.x = iar / ar; }
  let sc = (uv - .5) * fit + .5;                                      // 0..1 across the canvas, y down
  let fpx = s.cam.x * s.res.x * fit.x;                                // focal length in canvas pixels
  let c = sc * s.res;

  // Wide-angle f/2 lens radial coordinates (for off-axis mechanical cat's-eye vignetting & subtle cos^4 falloff).
  let radVec = (sc - .5) * vec2f(ar, 1.) * 2.;
  let rEdge = min(length(radVec) / max(length(vec2f(ar, 1.)), 1.), 1.);
  let radDir = select(vec2f(1., 0.), normalize(radVec), length(radVec) > 1e-4);
  let optVig = 1. - .16 * rEdge * rEdge;                              // natural wide-angle f/2 corner light falloff

  // Hidden by what stands in front of it (photographed walls/pole AND active 3D actors!).
  let inv = textureSampleLevel(tDepth, smp, uv, 0.).r; var zs = 1e5; if (inv > .006) { zs = s.cam.z / inv; }
  let az = textureSampleLevel(tActorZ, smp, sc, 0.);
  if (az.g > .25) { zs = min(zs, az.r / az.g); }
  let vis = smoothstep(0., .35, zs - p.z) * smoothstep(.75, 1.4, p.z) * smoothstep(0., 1.5, age);
  if (vis <= 0.) { return o; }

  // Its light, then the fog between it and the lens.
  let turn = round(100. + 900. * rnd(i, 10u)) * ck + TAU * rnd(i, 11u);
  let cW = lamp(p, s.lampW, s.kW); let cF = lamp(p, s.lampF, s.kF); let cH = headlight(p); let lw = vec3f(.2126, .7152, .0722);
  // True 3D proximity crimson reflection on snowflakes within 0.95 m of the dorsal micro-LED:
  //   - Isotropic 3D inverse-square falloff (NO 5.5x camera-ray cone!) so flakes all around the LED light up symmetrically in 3D.
  //   - Dorsal upper-hemisphere self-occlusion so the drone's opaque carbon hull & wings block light from reaching flakes underneath!
  //   - Passes true 3D light direction into in.ld so each tumbling 5-lobe flake shades on the exact side facing the LED!
  var cD = vec3f(0.);
  let bayClearSn = smoothstep(-4.40, -4.14, s.droneLed.x);
  if (s.droneLed.w > .001 && bayClearSn > .001) {
    let dD = s.droneLed.xyz - p;
    let r2Raw = dot(dD, dD);
    if (r2Raw < .9025) {
      let rD = sqrt(r2Raw);
      let hemi = smoothstep(-.14, .24, (p.y - s.droneLed.y) / max(rD, .05));
      if (hemi > .001) {
        let winD = smoothstep(.95, .18, rD);
        let cAng = dot(dD, p) / max(rD * length(p), 1e-4);
        let isoPhase = .82 + .18 * max(cAng, 0.);
        cD = vec3f(.24, .007, .002) * s.droneLed.w * bayClearSn * hemi * isoPhase * winD * exp(-s.cam.w * rD) / (r2Raw + .022);
      }
    }
  }
  let ldir = normalize(normalize(s.lampW.xyz - p) * dot(cW, lw) + normalize(s.lampF.xyz - p) * dot(cF, lw) + normalize(s.droneLed.xyz - p) * dot(cD, vec3f(.55, .35, .10)) + vec3f(0., 1e-6, 0.));
  let hdir = normalize(s.head.xyz - p);
  let vdir = normalize(-p);
  let T = exp(-snowSigma() * length(p));
  let airC = textureSampleLevel(tBase, smp, uv, 6.5).rgb + light(tWall, uv, 6.5) * s.lampW.w + light(tFar, uv, 6.5) * s.lampF.w;
  let colA = (s.amb.rgb * T + airC * (1. - T)) * optVig;
  let colL = (cW + cF + cD) * T * optVig;
  let colH = cH * T * optVig;

  // What the lens makes of it (exact velocity projection + subtle mid-exposure flutter curvature).
  let w = textureSampleLevel(tWind, smp, (st.xyz - s.worg.xyz) / s.wext.xyz, 0.);
  let vel = (w.rgb - .5) * 4. * length(s.wind.xyz) + tv.xyz + vec3f(0., -fall, 0.);
  let half = vec2f(vel.x * p.z - p.x * vel.z, -(vel.y * p.z - p.y * vel.z)) / (p.z * p.z) * fpx * s.wind.w * .5;
  let rp = fpx * size / p.z;                                          // the flake itself, px
  let coc = .5 * fpx * s.lens.x * abs(1. / p.z - 1. / s.lens.y);      // blur radius away from focus, px
  let R = sqrt(rp * rp + coc * coc + .55 * .55);                      // .55 px: what lens and sensor do to a point
  let h = length(half);
  let alpha = min(1., 3.14159 * rp * rp / (3.14159 * R * R + 4. * h * R)) * .92 * vis;
  // Keep brightly lamp- or headlight-lit flakes even when fast motion-blur streak reduces base alpha slightly below 0.0014
  let estPeakLum = dot(colL + colH, lw) * 2.5;
  if (alpha < .0014 && alpha * estPeakLum < .0005) { return o; }

  // Subtle organic flutter bow along the 1/50 s exposure (derived from flake's real flutter acceleration!).
  let fluttAcc = -(.006 + .03 * big) * sin(fxF * ck + phX) * (fxF * TAU / WRAP) * (fxF * TAU / WRAP);
  let bendPx = clamp(fluttAcc * fpx / p.z * (s.wind.w * s.wind.w * 2.2) + (rnd(i, 12u) - .5) * min(h * .14, 1.8), -2.4, 2.4);

  let ax = select(vec2f(1., 0.), half / max(h, 1e-5), h > 1e-4); let pr = vec2f(-ax.y, ax.x);
  let k = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2. - 1.;
  let shaped = R > 1.25;
  // Extra pad when brightly streetlamp-lit so soft optical halation halo never clips on quad edges!
  let lampLum = dot(colL, lw);
  let haloPad = select(1., 1. + .65 * smoothstep(.18, 1.2, lampLum), shaped);
  let ext = select(R * 1.25 + 1.2, (rp + 1.75 * R) * haloPad + abs(bendPx) + 1.5, shaped);
  let px = c + ax * k.x * (h + ext) + pr * k.y * ext;
  o.pos = vec4f(px.x / s.res.x * 2. - 1., 1. - px.y / s.res.y * 2., 0., 1.);
  o.col = vec4f(colA, select(alpha, .92 * vis, shaped)); o.seg = vec4f(c - half, c + half); o.rad = vec4f(R, s.lens.z * s.res.x, rp, coc);
  o.lc = vec4f(colL, turn); o.ld = vec4f(ldir, f32(shaped)); o.id = i;
  o.opt = vec4f(radDir, bendPx, rEdge);
  o.hc = vec4f(colH, 0.);
  o.hd = vec4f(hdir, 0.);
  o.vDir = vec4f(vdir, 0.);
  return o;
}
// True optical spatiotemporal convolution of a tumbling ice-crystal clump through a wide-angle f/2 lens over 1/50 s:
//   - Exact analytical disc-along-segment exposure overlap -> naturally feathered, tapered ends & rounded ridge profile
//     (eliminates geometric capsule/hotdog end-caps completely!).
//   - Subtle mid-exposure flutter curvature + tumbling brightness & specular glint beads near bright streetlamps (Garg & Nayar).
//   - Wide-angle f/2 off-axis mechanical vignetting ("cat's-eye" tangential bokeh compression) + delicate radial CA toward corners.
//   - Lamp-proximity optical halation skirt (saturated warm glow around bright high-DR lamp-lit streaks).
fn turned(v: vec3f, ax: vec3f, cs: f32, sn: f32) -> vec3f { return v * cs + cross(ax, v) * sn + ax * dot(ax, v) * (1. - cs); }
fn convDiscSeg(u: f32, y: f32, h: f32, R: f32, softPow: f32) -> f32 {
  // Exact peak-normalized 1D shutter-exposure overlap of a soft bokeh disc (radius R) swept across [-h, +h]:
  //   - Peak at (u=0, y=0) is strictly 1.0 for ALL h in [0..inf) (no double-attenuation with areaRatio!).
  //   - At ends |u| -> h+R: overlap shrinks smoothly 1.0 -> 0.5 (at |u|=h) -> 0.0 (at |u|=h+R) -> true optical feathered tails!
  //   - Across width y: chord length sqrt(1 - y^2/R^2) * radial PSF roll-off -> rounded luminous spine, zero flat pillbox!
  let yn = y / max(R, 1e-4);
  if (yn >= 1.) { return 0.; }
  let rTerm = 1. - yn * yn;
  let w = R * sqrt(rTerm);                                            // chord half-width of disc at lateral offset y
  let span = max(0., min(h, u + w) - max(-h, u - w));                 // exact shutter exposure interval covering this pixel
  let peakSpan = max(2. * min(h, R), 1e-4);
  let longProf = select(1., span / peakSpan, h > 1e-4);               // smooth 1.0 in body -> 0.5 at end -> 0.0 past h+w
  return longProf * pow(rTerm, softPow);
}
@fragment fn fs(in: V) -> @location(0) vec4f {
  if (in.pos.x < in.rad.y) { discard; }
  let a = in.seg.xy; let b = in.seg.zw; let mid = .5 * (a + b);
  let ab = b - a; let len2 = max(dot(ab, ab), 1e-6); let len = sqrt(len2);
  let h = len * .5;
  let dir = select(vec2f(0., 1.), ab / len, len > 1e-3);
  let perp = vec2f(-dir.y, dir.x);
  let id = in.id;
  let radDir = in.opt.xy; let bendPx = in.opt.z; let rEdge = in.opt.w;
  let lampLum = dot(in.lc.rgb, vec3f(.2126, .7152, .0722));

  // Mid-exposure axial coordinate u in [-h..+h] and subtle flutter-curved perpendicular offset v
  let dp0 = in.pos.xy - mid;
  let u0 = dot(dp0, dir);
  let tExp = clamp((u0 + h) / max(len, 1e-3), 0., 1.);                // 0..1 progress along 1/50 s shutter window
  let bow = bendPx * (1. - (2. * tExp - 1.) * (2. * tExp - 1.));
  let dpC = dp0 - perp * bow;

  // Wide-angle f/2 cat's-eye bokeh compression toward frame edges (compresses radial component of defocused bokeh!)
  let Rtot = in.rad.x; let rp = in.rad.z; let coc = in.rad.w;
  let defocusFrac = (coc * coc) / max(Rtot * Rtot, 1e-4);
  let catComp = 1. - .34 * smoothstep(.18, .96, rEdge) * defocusFrac; // subtle almond squeeze at edges when defocused
  let catScale = (1. / max(catComp, .62)) - 1.;

  if (in.ld.w < .5) {
    // Small/far flake: exact analytical disc convolution (soft tapered ends, zero pill caps) + tumbling twinkle along streak!
    let dRad = dot(dpC, radDir);
    let dpOpt = dpC + radDir * (dRad * catScale);
    let u = dot(dpOpt, dir); let y = abs(dot(dpOpt, perp));
    let Reff = Rtot * 1.18;
    let cov = convDiscSeg(u, y, h, Reff, .85);
    if (cov <= 1e-4) { discard; }
    // Subtle tumbling brightness modulation along exposure + occasional crisp crystal glint near streetlamp/headlights
    let ph = r2(id, 41u) * 6.28318;
    let tumb = .82 + .18 * sin(tExp * 4.5 + ph);
    let gPos = .16 + .68 * r2(id, 42u);
    let dgS = (tExp - gPos) / .16;
    let glint = exp(-(dgS * dgS)) * smoothstep(.45, .95, r2(id, 43u));
    let w = clamp(in.col.a * cov * 1.15 * tumb, 0., 1.);
    let headTumb = .88 + .26 * abs(sin(in.lc.a + tExp * .8)) + .75 * glint * (1. - .60 * defocusFrac);
    let col = in.col.rgb + in.lc.rgb * (.75 + .48 * abs(sin(in.lc.a + tExp * .6)) + 1.55 * glint) + in.hc.rgb * headTumb;
    return vec4f(col * w, w);
  }

  // Shaped / foreground-to-midground snow clump: 5 tumbling lobes, each analytically convolved over the 1/50 s shutter!
  let ax = normalize(vec3f(r2(id, 1u), r2(id, 2u), r2(id, 3u)) - .5 + vec3f(1e-4, 0., 0.));
  // Real mid-exposure tumble rotation (~18°..45° across 1/50 s): flake visibly turns & shimmers along its streak!
  let turnRate = (.35 + .65 * r2(id, 44u)) * select(-1., 1., r2(id, 45u) > .5);
  let angNow = in.lc.a + (tExp - .5) * turnRate;
  let cs = cos(angNow); let sn = sin(angNow);
  let form = vec3f(1., .45 + .55 * r2(id, 4u), .3 + .5 * r2(id, 5u)) * .78;
  let hv = normalize(in.ld.xyz + in.vDir.xyz);
  let hvH = normalize(in.hd.xyz + in.vDir.xyz);
  // Soft PSF exponent: defocused lens bokeh has a cleaner optical disc curve (0.65), near-focus crystal lumps are fuzzier (1.10)
  let softPow = mix(1.12, .62, defocusFrac);
  // Subtle natural asymmetry along streak (projected cross-section varies slightly as flake tumbles over 1/50 s)
  let phT = r2(id, 46u) * 6.28318;
  let tumbEnv = .80 + .20 * sin(tExp * 3.8 + phT);
  // Localized crystal facet specular glint bead along the streak when near a bright streetlamp (Garg & Nayar)
  let gPos = .14 + .72 * r2(id, 47u);
  let gGate = smoothstep(.38, .92, r2(id, 48u));
  let dgB = (tExp - gPos) / .13;
  let glintBead = exp(-(dgB * dgB)) * gGate;
  let headSpecAtt = 1. - .75 * defocusFrac;

  var C = vec3f(0.); var A = 0.; var through = 1.;
  for (var j = 0u; j < LOBES; j++) {
    let k = 8u + j * 5u;
    let o = turned((vec3f(r2(id, k), r2(id, k + 1u), r2(id, k + 2u)) * 2. - 1.) * form, ax, cs, sn);
    let r = rp * (.32 + .30 * r2(id, k + 3u));
    let Rl = sqrt(r * r + coc * coc + .36);
    let Reff = Rl * 1.24;
    let dpL = dpC - vec2f(o.x, -o.y) * rp;
    let dRad = dot(dpL, radDir);
    let dpOpt = dpL + radDir * (dRad * catScale);
    let u = dot(dpOpt, dir); let y = abs(dot(dpOpt, perp));
    let cov = convDiscSeg(u, y, h, Reff, softPow);
    if (cov <= 1e-4) { continue; }
    // Energy-conserving optical opacity: crisp mid-distance flakes stay rich while heavily defocused close-lens flakes stay airy!
    let areaRatio = (3.14159 * r * r) / max(3.14159 * Rl * Rl + 4. * h * Rl, 1e-4);
    let nearAiry = mix(1., .72, smoothstep(3.0, 10.5, coc));
    let al = min(.92, .95 * areaRatio * cov * nearAiry * tumbEnv);
    let n = normalize(o + vec3f(0., 0., 1e-4)); let wrap = .5 + .5 * dot(n, in.ld.xyz);
    let wrapH = .5 + .5 * dot(n, in.hd.xyz);
    let face = turned(normalize(vec3f(r2(id, k + 4u), r2(id, k + 2u), r2(id, k + 1u)) - .5 + vec3f(0., 1e-4, 0.)), ax, cs, sn);
    let specFlash = 4.5 * pow(max(dot(face, hv), 0.), 64.) + 2.2 * glintBead * (.4 + .6 * wrap);
    // Single physically-attenuated specular ice-facet glint for headlights (no ID-based bead, defocus-attenuated for soft lens streaks!)
    let specHead = 2.0 * pow(max(dot(face, hvH), 0.), 48.) * headSpecAtt;
    let c = in.col.rgb * (.88 + .12 * n.y) + in.lc.rgb * (.48 + 1.45 * wrap * wrap + specFlash) + in.hc.rgb * (.65 + 1.25 * wrapH * wrapH + specHead);
    C += c * al; A += al; through *= 1. - al;
  }

  var w = in.col.a * (1. - through);
  var outRgb = C / max(A, 1e-5);

  // Subtle wide-angle f/2 lateral chromatic micro-fringe on bright off-axis streaks (real lens glass near corners!)
  let headLum = dot(in.hc.rgb, vec3f(.2126, .7152, .0722));
  if (rEdge > .30 && (lampLum + headLum > .08 || w > .04)) {
    let radSign = clamp(dot(dpC, radDir) / max(Rtot, 1.), -1., 1.);
    let ca = .065 * smoothstep(.30, .95, rEdge) * radSign;
    outRgb *= vec3f(1. + ca, 1., 1. - ca);
  }

  // Lamp-proximity optical halation skirt: bright lamp-lit flakes get a soft saturated warm bokeh halo around their core!
  if (lampLum > .15) {
    let uH = dot(dpC, dir); let yH = abs(dot(dpC, perp));
    let covH = convDiscSeg(uH, yH, h, Rtot * 2.05, 1.35);
    let hStr = smoothstep(.15, 1.35, lampLum) * covH * in.col.a * .18 * (1. + .6 * glintBead);
    let warmHalo = in.lc.rgb * (.65 + .35 * glintBead);
    // Additive premultiplied optical flare skirt (keeps bright core warm-white while feathered edges glow amber!)
    return vec4f(outRgb * w + warmHalo * hStr, clamp(w + hStr * .35, 0., 1.));
  }

  return vec4f(outRgb * w, w);
}`;

// The snow's flight, a compute pass run once per frame before drawing. Each flake moves with the air where it is:
//   the mean wind there (bundle wind.png: a flow simulated through this street's geometry, stages/wind.py) times the
//   wind's speed now; its own share of the turbulence, a random velocity that forgets itself over about 1.5 s and is
//   stronger where the simulation found the air gusty (wakes, corners); and its fall.
// A flake that leaves through a side comes back on the opposite side; one that lands on a surface or the ground, or
// rises out of the top, is put back somewhere in the air and fades in.
const FLY = `
struct C {
  org: vec4f, size: vec4f, worg: vec4f, wext: vec4f, misc: vec4f,
  dPos: vec4f, dVel: vec4f, dJet: vec4f,
};   // box corner (w: time step, s), box size (w: wind speed now, m/s), wind field corner (w: step number) and extent, flake count, plus live flying drone downwash/wake!
@group(0) @binding(0) var<uniform> c: C;
@group(0) @binding(1) var<storage, read_write> P: array<vec4f>;
@group(0) @binding(2) var smp: sampler;
@group(0) @binding(3) var tWind: texture_3d<f32>;
fn pcg(v: u32) -> u32 { let x = v * 747796405u + 2891336453u; let w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(i: u32, k: u32) -> f32 { return f32(pcg(i * 16u + k)) / 4294967296.; }
fn rs(i: u32, step: u32, k: u32) -> f32 { return f32(pcg(pcg(i) + step * 31u + k)) / 4294967296.; }
fn h3(p: vec3i, salt: u32) -> f32 {
  let k = u32(p.x * 73856093) ^ u32(p.y * 19349663) ^ u32(p.z * 83492791) ^ salt;
  return f32(pcg(k)) / 4294967296. - .5;
}
fn v3n(q: vec3f, salt: u32) -> f32 {
  let i = vec3i(floor(q)); let f = fract(q); let u = f * f * (3. - 2. * f);
  return mix(
    mix(mix(h3(i, salt), h3(i + vec3i(1, 0, 0), salt), u.x), mix(h3(i + vec3i(0, 1, 0), salt), h3(i + vec3i(1, 1, 0), salt), u.x), u.y),
    mix(mix(h3(i + vec3i(0, 0, 1), salt), h3(i + vec3i(1, 0, 1), salt), u.x), mix(h3(i + vec3i(0, 1, 1), salt), h3(i + vec3i(1, 1, 1), salt), u.x), u.y),
    u.z
  );
}
// Spatially-coherent 3D turbulent air eddies (~2.2 m & ~0.9 m scales) so adjacent snowflakes sweep gracefully together!
fn eddyVec(p: vec3f, tDrift: f32) -> vec3f {
  let q1 = p * .45 + vec3f(-tDrift * .35, tDrift * .08, tDrift * .12);
  let q2 = p * 1.15 + vec3f(-tDrift * .72, -tDrift * .15, tDrift * .25);
  let e1 = vec3f(v3n(q1, 11u), v3n(q1, 29u) * .55, v3n(q1, 47u));
  let e2 = vec3f(v3n(q2, 67u), v3n(q2, 83u) * .55, v3n(q2, 101u));
  return (e1 * 1.35 + e2 * .65);
}
@compute @workgroup_size(256) fn fly(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= u32(c.misc.x)) { return; }
  var a = P[2u * i]; var b = P[2u * i + 1u];
  let dt = c.org.w; let sp = c.size.w; let step = u32(c.worg.w);
  let w = textureSampleLevel(tWind, smp, (a.xyz - c.worg.xyz) / c.wext.xyz, 0.);
  let size = .0008 + .0066 * pow(rnd(i, 3u), 2.7); let fall = .85 + (rnd(i, 4u) - .5) * .5 + size * 120.;
  let TL = 1.5; let sig = (.10 + min(w.a, .6)) * sp + .04;            // even still air is never quite still
  let xi = (vec3f(rs(i, step, 0u), rs(i, step, 1u), rs(i, step, 2u)) + vec3f(rs(i, step, 3u), rs(i, step, 4u), rs(i, step, 5u)) - 1.) * 2.449;   // sd 1
  // 72% spatially-correlated 3D eddy velocity + 28% per-flake aerodynamic slip -> coherent natural snow streams!
  let edTarget = eddyVec(a.xyz, f32(step) * dt * .85) * (sig * 2.1);
  var bNext = b.xyz * (1. - dt / TL) + edTarget * (dt / TL) * 1.65 + sig * .34 * sqrt(2. * dt / TL) * xi * vec3f(1., .55, 1.);

  // Real-time Coanda thruster downwash cone + toroidal swirl + airframe slipstream wake on falling snow!
  if (c.dVel.w > .001) {
    let rel = a.xyz - c.dPos.xyz;
    let d2 = dot(rel, rel);
    if (d2 < 52.) {
      let wakeOn = c.dVel.w;
      let thr = c.dPos.w * wakeOn;
      let jet = c.dJet.xyz;
      let ax = dot(rel, jet);
      var wakeV = vec3f(0.);
      var shearTurb = 0.;
      if (ax > -1.5 && ax < 6.8 && thr > .02) {
        let radV = rel - jet * ax;
        let r = length(radV);
        let rJet = .44 + max(ax, 0.) * .48;
        if (r < rJet * 3.4) {
          let radDir = radV / max(r, 1e-4);
          let swirlDir = cross(jet, radDir);
          // 1. Upper intake suction (ax in [-1.5, +0.25]): pulls falling snowflakes inward & down toward the Coanda ducts!
          if (ax < .35) {
            let inEnv = smoothstep(-1.5, -.1, ax) * smoothstep(.35, -.15, ax) * exp(-(r * r) / 1.4);
            wakeV += (-radDir * 2.4 + jet * 3.2) * thr * inEnv;
          }
          // 2. Coanda downward jet blast + expanding toroidal outwash ring + swirling vortex curl!
          let envA = smoothstep(-.35, .15, ax) * exp(-max(ax, 0.) * .20);
          let envCore = exp(-(r * r) / max(rJet * rJet * 1.15, .16));
          let envRing = exp(-pow((r - rJet * 1.15) / max(rJet * .80, .20), 2.));
          let downBlast = jet * (11.5 * envCore);
          let outwash = radDir * ((1.8 + 5.2 * smoothstep(.15, 2.0, ax)) * (envRing + .55 * envCore));
          let swirl = swirlDir * (5.2 * (envRing + .45 * envCore));
          // Ground-skimming snow-cushion upward recirculation beneath low hover
          let groundRoll = vec3f(0., 1., 0.) * (2.8 * smoothstep(1.5, 3.2, ax) * envRing);
          wakeV += (downBlast + outwash + swirl + groundRoll) * thr * envA;
          shearTurb += thr * envA * (envRing + .6 * envCore) * 5.2;
        }
      }
      // Airframe bow-wave & trailing wingtip vortex wake (active even during silent drop & roof climb!)
      let vSpd = length(c.dVel.xyz);
      if (vSpd > .25) {
        let vDir = c.dVel.xyz / vSpd;
        let back = dot(-rel, vDir);
        if (back > -.8 && back < 5.2) {
          let wRadV = rel + vDir * back;
          let wr = length(wRadV);
          let rW = .40 + max(back, 0.) * .32;
          let wEnv = smoothstep(-.75, .20, back) * exp(-max(back, 0.) * .38) * exp(-(wr * wr) / max(rW * rW, .12));
          let wRadDir = wRadV / max(wr, 1e-4);
          let bowPush = wRadDir * (3.4 * smoothstep(.50, -.25, back));
          let trailCurl = cross(vDir, wRadDir) * 3.4 + c.dVel.xyz * .52;
          wakeV += (bowPush + trailCurl) * min(vSpd / 3.8, 1.5) * wakeOn * wEnv;
          shearTurb += min(vSpd / 3.8, 1.5) * wakeOn * wEnv * 3.2;
        }
      }
      let wakeGain = min(1., dt * 5.5);
      bNext += (wakeV + xi * shearTurb) * wakeGain;
      let bLen = length(bNext);
      if (bLen > 12.5) { bNext *= (12.5 / bLen); }
    }
  }
  b = vec4f(bNext, b.w);
  let v = (w.rgb - .5) * 4. * sp + b.xyz + vec3f(0., -fall, 0.);
  var p = a.xyz + v * dt; var age = a.w + dt;
  var q = (p - c.org.xyz) / c.size.xyz;
  let there = textureSampleLevel(tWind, smp, (p - c.worg.xyz) / c.wext.xyz, 0.).a;
  if (q.y < 0. || q.y > 1. || there > .9) {
    q = vec3f(rs(i, step, 6u), rs(i, step, 7u), rs(i, step, 8u)); age = 0.; b = vec4f(0.);
  }
  P[2u * i] = vec4f(c.org.xyz + fract(q) * c.size.xyz, age); P[2u * i + 1u] = b;
}`;

// Frustum + depth + visibility compaction compute pass for snow: emits only flakes inside the camera frustum and
// in front of solid surfaces into a compacted index buffer and indirect draw count (cuts ~80% of vertex work at 4K).
const CULL = `
struct S {
  res: vec2f, img: vec2f, cam: vec4f,
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,
  amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f,
  fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f,
  head: vec4f, headDir: vec4f, kH: vec4f,
  droneLed: vec4f,
  phoneFlash: vec4f,
  flashDir: vec4f,
  alleyLamp: vec4f,
};
struct C { org: vec4f, size: vec4f, worg: vec4f, wext: vec4f, misc: vec4f, dPos: vec4f, dVel: vec4f, dJet: vec4f };
@group(0) @binding(0) var<uniform> s: S;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tDepth: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> P: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> vis: array<u32>;
@group(0) @binding(5) var<storage, read_write> ind: array<atomic<u32>, 4>;
@group(0) @binding(6) var<uniform> c: C;
const TAU = 6.2831853; const WRAP = 512.;
fn pcg(v: u32) -> u32 { let x = v * 747796405u + 2891336453u; let w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(i: u32, k: u32) -> f32 { return f32(pcg(i * 16u + k)) / 4294967296.; }
var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;
var<workgroup> wgIds: array<u32, 256>;
@compute @workgroup_size(256) fn cull(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lidV: vec3u) {
  let lid = lidV.x;
  if (lid == 0u) { atomicStore(&wgCount, 0u); }
  workgroupBarrier();
  let i = gid.x;
  if (i < u32(c.misc.x)) {
    let st = P[2u * i]; var p = st.xyz; let age = st.w;
    if (age > 0. && p.z > .65) {
      let size = .0008 + .0066 * pow(rnd(i, 3u), 2.7);
      let big = size / .004; let ck = TAU * s.air.w / WRAP;
      p.x += (.006 + .03 * big) * sin(round(130. + 240. * rnd(i, 6u)) * ck + TAU * rnd(i, 7u));
      p.z += (.006 + .03 * big) * sin(round(110. + 240. * rnd(i, 8u)) * ck + TAU * rnd(i, 9u));
      if (p.z >= .75) {
        let uv = vec2f(.5 + s.cam.x * p.x / p.z, .5 - s.cam.y * p.y / p.z);
        if (uv.x >= -.05 && uv.x <= 1.05 && uv.y >= -.05 && uv.y <= 1.05) {
          let inv = textureSampleLevel(tDepth, smp, uv, 0.).r;
          var zs = 1e5; if (inv > .006) { zs = s.cam.z / inv; }
          if (zs - p.z > 0.) {
            let ar = s.res.x / s.res.y; let iar = s.img.x / s.img.y;
            let fitX = select(iar / ar, 1., ar > iar);
            let fpx = s.cam.x * s.res.x * fitX;
            let rp = fpx * size / p.z;
            let coc = .5 * fpx * s.lens.x * abs(1. / p.z - 1. / s.lens.y);
            let R2 = rp * rp + coc * coc + .55 * .55;
            let visF = smoothstep(0., .35, zs - p.z) * smoothstep(.75, 1.4, p.z) * smoothstep(0., 1.5, age);
            if (min(1., rp * rp / R2) * .92 * visF >= .0003) {
              let slot = atomicAdd(&wgCount, 1u);
              wgIds[slot] = i;
            }
          }
        }
      }
    }
  }
  workgroupBarrier();
  let cnt = atomicLoad(&wgCount);
  if (lid == 0u && cnt > 0u) { wgBase = atomicAdd(&ind[1], cnt); }
  workgroupBarrier();
  if (lid < cnt) { vis[wgBase + lid] = wgIds[lid]; }
}`;

// Physical 3D GPU Scottish Rain Streaks (Garg & Nayar 1/50 s shutter-integrated refractive streaks) +
// Real 3D Gravity-Accelerating Roof-Eave Water Drips (detaching off calibrated slate & mossy workshop eaves).
// Strictly gated on bundle.forest (0.00 ms & zero draw calls on 01c-dusk-corner and 02a-night-laundry!).
const RAIN = `
struct S {
  res: vec2f, img: vec2f, cam: vec4f,
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,
  amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f,
  fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f,
  head: vec4f, headDir: vec4f, kH: vec4f,
  droneLed: vec4f, phoneFlash: vec4f, flashDir: vec4f, alleyLamp: vec4f,
};
struct WashU {
  info: vec4f,
  roi: array<vec4f, 4>,
  state: array<vec4f, 4>,
  led: array<vec4f, 4>,
  ledCol: array<vec4f, 4>,
  puddleRoi: vec4f,
  puddleState: vec4f,
  forestState: vec4f,
  chimneyCam: vec4f,
  eaveA0: vec4f,
  eaveA1: vec4f,
  eaveB0: vec4f,
  eaveB1: vec4f,
};
@group(0) @binding(0) var<uniform> s: S;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var tDepth: texture_2d<f32>;
@group(0) @binding(3) var tBase: texture_2d<f32>;
@group(0) @binding(4) var tWind: texture_3d<f32>;
@group(0) @binding(5) var<uniform> wash: WashU;
const N_RAIN = 10000u;
fn pcg(v: u32) -> u32 { let x = v * 747796405u + 2891336453u; let w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(i: u32, k: u32) -> f32 { return f32(pcg(i * 16u + k)) / 4294967296.; }
struct V {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) col: vec4f,    // rgb: overcast refracted sky radiance, a: optical streak alpha
  @location(1) @interpolate(flat) seg: vec4f,    // xy: streak start px, zw: streak end px
  @location(2) @interpolate(flat) rad: vec4f,    // x: effective radius px, y: split line px, z: osc phase, w: isDrip (0 or 1)
};
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> V {
  var o: V; o.pos = vec4f(2., 2., 2., 1.);
  let rain01 = wash.forestState.x;
  if (wash.forestState.w < .5 || rain01 < .005) { return o; }
  let t = wash.eaveA0.w;
  let isDrip = inst >= N_RAIN;

  var p = vec3f(0.);
  var vel = vec3f(0.);
  var dropR_m = .0008;
  var depthBias = 0.;
  var alphaBoost = 1.0;
  var oscPh = 0.;

  if (!isDrip) {
    // Active drop fraction scales linearly with rain01 (0..1.5)
    let activeCap = u32(clamp(rain01, 0., 1.5) / 1.5 * f32(N_RAIN));
    if (inst >= activeCap) { return o; }
    // Depth-stratified 3D rain field [2.3 m .. 24.5 m]: weaves in front & behind foreground trunks T1..T4 and stone cottage!
    let z = mix(2.3, 24.5, pow(rnd(inst, 0u), 1.32));
    let halfW = (.56 / max(s.cam.x, .1)) * z;
    let halfH = (.60 / max(s.cam.y, .1)) * z;
    let d_mm = .65 + 1.85 * pow(rnd(inst, 1u), 2.2);
    dropR_m = d_mm * .0005;
    let vFall = 3.8 + 2.35 * d_mm;
    let wSpd = max(wash.eaveA1.w, .25);
    let vx = s.wind.x * (.52 + .22 * rnd(inst, 4u));
    let vz = s.wind.z * (.52 + .22 * rnd(inst, 4u));
    let x0 = (rnd(inst, 2u) - .5) * 2. * halfW;
    let y0 = (rnd(inst, 3u) - .5) * 2. * halfH;
    let x = -halfW + fract((x0 + vx * t + halfW) / (2. * halfW)) * (2. * halfW);
    let y = -halfH + fract((y0 - vFall * t + halfH) / (2. * halfH)) * (2. * halfH);
    // Sitka canopy rain shadow under dense left boughs (x < -1.8 m, z < 11.5 m)
    if (x < -1.8 && z < 11.5 && rnd(inst, 5u) < .46) { return o; }
    p = vec3f(x, y, z);
    // Modulate local slant gently with 3D CFD wind field
    let wSample = textureSampleLevel(tWind, smp, (p - s.worg.xyz) / max(s.wext.xyz, vec3f(1.)), 0.);
    let wLoc = (wSample.rgb - .5) * 4. * wSpd;
    vel = vec3f(mix(vx, wLoc.x * .62, .45), -vFall, mix(vz, wLoc.z * .62, .45));
    oscPh = rnd(inst, 6u) * 6.28318;
  } else {
    // Real 3D gravity-accelerating water drips detaching along calibrated slate & mossy corrugated workshop eaves!
    let di = inst - N_RAIN;
    let isB = di >= 32u;
    let e0 = select(wash.eaveA0.xyz, wash.eaveB0.xyz, isB);
    let e1 = select(wash.eaveA1.xyz, wash.eaveB1.xyz, isB);
    let uE = rnd(di + 40000u, 0u);
    let pE = mix(e0, e1, uE);
    let per = (.95 + 2.65 * rnd(di + 40000u, 1u)) / max(.35, rain01);
    let ph = rnd(di + 40000u, 2u) * per;
    let age = fract((t + ph) / per) * per;
    if (age > .74) { return o; }
    let tHang = .10;
    var dy = 0.;
    var vy = -.18;
    var tau = 0.;
    if (age < tHang) {
      dy = -.016 * (age / tHang);
      vy = -.22;
    } else {
      tau = age - tHang;
      dy = -.016 - .5 * 9.81 * tau * tau;
      vy = -9.81 * tau;
    }
    if (-dy > 2.05) { return o; }
    p = pE + vec3f(s.wind.x * .24 * tau, dy, s.wind.z * .24 * tau);
    vel = vec3f(s.wind.x * .24, vy, s.wind.z * .24);
    dropR_m = .0021 + .0008 * rnd(di + 40000u, 3u);
    depthBias = .55;
    alphaBoost = 3.2 * smoothstep(2.05, 1.72, -dy) * wash.eaveB0.w;
    oscPh = rnd(di + 40000u, 4u) * 6.28318;
  }

  if (p.z < 1.6) { return o; }
  let uv = vec2f(.5 + s.cam.x * p.x / p.z, .5 - s.cam.y * p.y / p.z);
  if (uv.x < -.03 || uv.x > 1.03 || uv.y < -.03 || uv.y > 1.03) { return o; }
  let ar = s.res.x / s.res.y; let iar = s.img.x / s.img.y;
  var fit = vec2f(1.); if (ar > iar) { fit.y = ar / iar; } else { fit.x = iar / ar; }
  let sc = (uv - .5) * fit + .5;
  let fpx = s.cam.x * s.res.x * fit.x;
  let c = sc * s.res;

  // Strict 3D depth occlusion against photographed trunks, ferns, utility pole & stone cottage!
  let inv = textureSampleLevel(tDepth, smp, clamp(uv, vec2f(.002), vec2f(.998)), 0.).r;
  var zs = 1e5; if (inv > .006) { zs = s.cam.z / inv; }
  let vis = smoothstep(0., .35, (zs + depthBias) - p.z) * smoothstep(1.8, 3.0, p.z);
  if (vis <= .001) { return o; }

  // 1/50 s shutter motion vector projected to display pixels
  let half = vec2f(vel.x * p.z - p.x * vel.z, -(vel.y * p.z - p.y * vel.z)) / (p.z * p.z) * fpx * s.wind.w * .5;
  let h = length(half);
  let rp = max(.34, fpx * dropR_m / p.z);
  let coc = .5 * fpx * s.lens.x * abs(1. / p.z - 1. / s.lens.y);
  let R = sqrt(rp * rp + coc * coc + .42 * .42);
  let areaRatio = (3.14159 * rp * rp) / max(3.14159 * R * R + 4. * h * R, 1e-4);

  // Garg & Nayar translucent refractive energy: delicate against bright misty sky, crisp hairlines over dark wet bark & conifers!
  let bgAir = textureSampleLevel(tBase, smp, clamp(uv, vec2f(.002), vec2f(.998)), 4.5).rgb;
  let bgLum = dot(bgAir, vec3f(.2126, .7152, .0722));
  let skyAtten = mix(1.0, .24, smoothstep(.14, .40, bgLum));
  let baseAlpha = clamp(areaRatio * 6.2 * alphaBoost * vis * skyAtten, 0., select(.18, .36, isDrip));
  if (baseAlpha < .003) { return o; }

  let T = exp(-s.cam.w * p.z);
  let skyRef = max(s.amb.rgb, vec3f(.12, .13, .14)) * vec3f(2.25, 2.38, 2.50);
  let colR = mix(bgAir * 1.05, skyRef, T * .88);

  let ax = select(vec2f(0., 1.), half / max(h, 1e-5), h > 1e-4);
  let pr = vec2f(-ax.y, ax.x);
  let k = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2. - 1.;
  let ext = R * 1.45 + 1.0;
  let px = c + ax * k.x * (h + ext) + pr * k.y * ext;
  o.pos = vec4f(px.x / s.res.x * 2. - 1., 1. - px.y / s.res.y * 2., 0., 1.);
  o.col = vec4f(colR, baseAlpha);
  o.seg = vec4f(c - half, c + half);
  o.rad = vec4f(R, s.lens.z * s.res.x, oscPh, select(0., 1., isDrip));
  return o;
}
@fragment fn fs(in: V) -> @location(0) vec4f {
  if (in.pos.x < in.rad.y) { discard; }
  let a = in.seg.xy; let b = in.seg.zw; let mid = .5 * (a + b);
  let ab = b - a; let len = length(ab); let h = len * .5;
  let dir = select(vec2f(0., 1.), ab / max(len, 1e-4), len > 1e-3);
  let perp = vec2f(-dir.y, dir.x);
  let dp = in.pos.xy - mid;
  let u = dot(dp, dir);
  let y = abs(dot(dp, perp));
  let R = in.rad.x * 1.15;
  let yn = y / max(R, 1e-4);
  if (yn >= 1.) { discard; }
  let rTerm = 1. - yn * yn;
  let wChord = R * sqrt(rTerm);
  let span = max(0., min(h, u + wChord) - max(-h, u - wChord));
  let longProf = select(1., span / max(2. * min(h, R), 1e-4), h > 1e-4);
  // Subtle Garg & Nayar oscillatory drop-shape refraction shimmer along the 1/50 s streak
  let tExp = clamp((u + h) / max(len, 1e-3), 0., 1.);
  let osc = select(.76 + .24 * sin(tExp * 9.5 + in.rad.z), .86 + .14 * sin(tExp * 5.0 + in.rad.z), in.rad.w > .5);
  let w = clamp(in.col.a * longProf * pow(rTerm, .92) * osc, 0., 1.);
  if (w < .001) { discard; }
  return vec4f(in.col.rgb * w, w);
}`;

// Articulated 26-part HMESH001 MARSO-PBR shader for the locked A3 Open-Arch Guided Carrier (02A Night Laundry)
// Shares the exact 4x MSAA actorMsaaView + actorZMsaaView + actorDepthView pass with ACT2 actors!
// Samples real 2048x2048 MARSO PBR textures (albedo, tangent-space normal, ORM) and physically reflects EVERY
// real light source in 02A by true 3D proximity, visibility & exposure (zero artificial value spikes).
const CARRIER_WGSL = `
struct Scene {
  res: vec2f, img: vec2f, cam: vec4f,
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,
  amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f,
  fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f,
  head: vec4f, headDir: vec4f, kH: vec4f,
  droneLed: vec4f,
  phoneFlash: vec4f,
  flashDir: vec4f,
  alleyLamp: vec4f,
};
struct CarrierCfg {
  wallI: f32,
  farI: f32,
  honkPulse: f32,
  simTime: f32,
  garageSill: vec4f,
  garageOut: vec4f,
  rtLightPos: vec4f,
  rtLightCol: vec4f,
  carMeta: vec4f,   // x: gx, y: gy, z: wheelWet, w: alleyI
  reflPlane: vec4f, // xyz: unit puddle normal upG, w: dot(upG, sillG)
  reflEye: vec4f,   // xyz: mirrored camera position across puddle plane, w: 0
};
struct PartMats {
  m: array<mat4x4<f32>, 26>,
};
@group(0) @binding(0) var<uniform> s: Scene;
@group(0) @binding(1) var<uniform> cfg: CarrierCfg;
@group(0) @binding(2) var<uniform> pm: PartMats;
@group(0) @binding(3) var smpCar: sampler;
@group(0) @binding(4) var tCarAlb: texture_2d_array<f32>;
@group(0) @binding(5) var tCarNrm: texture_2d_array<f32>;
@group(0) @binding(6) var tCarOrm: texture_2d_array<f32>;

struct CVIn {
  @location(0) pos: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) matAoExPart: vec4f,
};
struct CVOut {
  @builtin(position) pos: vec4f,
  @location(0) wPos: vec3f,
  @location(1) wNrm: vec3f,
  @location(2) matInfo: vec4f,
  @location(3) uv: vec2f,
  @location(4) lPos: vec3f,
};
struct CFrag {
  @location(0) col: vec4f,
  @location(1) zvel: vec4f,
};

@vertex fn vs(in: CVIn) -> CVOut {
  let pid = min(u32(max(in.matAoExPart.w + 0.5, 0.0)), 25u);
  let M = pm.m[pid];
  let wp = (M * vec4f(in.pos, 1.0)).xyz;
  let wn = normalize((M * vec4f(in.nrm, 0.0)).xyz + vec3f(0.0, 1e-5, 0.0));
  let uv = vec2f(0.5 + s.cam.x * wp.x / max(wp.z, 0.1), 0.5 - s.cam.y * wp.y / max(wp.z, 0.1));
  let ar = s.res.x / s.res.y;
  let iar = s.img.x / s.img.y;
  var fit = vec2f(1.0);
  if (ar > iar) { fit.y = ar / iar; } else { fit.x = iar / ar; }
  let sc = (uv - 0.5) * fit + 0.5;
  let ndc = vec2f(sc.x * 2.0 - 1.0, 1.0 - sc.y * 2.0);
  let zNdc = clamp((wp.z - 0.5) / 100.0, 0.0, 0.9999);
  var o: CVOut;
  let detCheck = length(M[0].xyz);
  o.pos = select(vec4f(2.0, 2.0, 2.0, 1.0), vec4f(ndc, zNdc, 1.0), detCheck > 0.01);
  o.wPos = wp;
  o.wNrm = wn;
  o.matInfo = in.matAoExPart;
  o.uv = in.uv;
  o.lPos = in.pos;
  return o;
}

@vertex fn vsRefl(in: CVIn) -> CVOut {
  let pid = min(u32(max(in.matAoExPart.w + 0.5, 0.0)), 25u);
  let M = pm.m[pid];
  let wp = (M * vec4f(in.pos, 1.0)).xyz;
  let wn = normalize((M * vec4f(in.nrm, 0.0)).xyz + vec3f(0.0, 1e-5, 0.0));
  // Exact 3D planar mirror reflection across street asphalt puddle plane (N_p = reflPlane.xyz, d_p = reflPlane.w)
  let h = dot(wp, cfg.reflPlane.xyz) - cfg.reflPlane.w;
  let wpRef = wp - 2.0 * h * cfg.reflPlane.xyz;
  // Project into exact plate UV space (1:1 with applyPuddle uv & tPuddleMask regardless of window aspect ratio!)
  let uv = vec2f(0.5 + s.cam.x * wpRef.x / max(wpRef.z, 0.1), 0.5 - s.cam.y * wpRef.y / max(wpRef.z, 0.1));
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let zNdc = clamp((wpRef.z - 0.5) / 100.0, 0.0, 0.9999);
  var o: CVOut;
  let detCheck = length(M[0].xyz);
  o.pos = select(vec4f(2.0, 2.0, 2.0, 1.0), vec4f(ndc, zNdc, 1.0), detCheck > 0.01 && wpRef.z > 0.5);
  o.wPos = wp;
  o.wNrm = wn;
  o.matInfo = in.matAoExPart;
  o.uv = in.uv;
  o.lPos = in.pos;
  return o;
}

fn cHash31(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
fn cNoise3(p: vec3f) -> f32 {
  let i = floor(p);
  var f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  let n000 = cHash31(i + vec3f(0.0, 0.0, 0.0));
  let n100 = cHash31(i + vec3f(1.0, 0.0, 0.0));
  let n010 = cHash31(i + vec3f(0.0, 1.0, 0.0));
  let n110 = cHash31(i + vec3f(1.0, 1.0, 0.0));
  let n001 = cHash31(i + vec3f(0.0, 0.0, 1.0));
  let n101 = cHash31(i + vec3f(1.0, 0.0, 1.0));
  let n011 = cHash31(i + vec3f(0.0, 1.0, 1.0));
  let n111 = cHash31(i + vec3f(1.0, 1.0, 1.0));
  return mix(
    mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
    mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
    f.z
  );
}

fn perturbNormal(N: vec3f, p: vec3f, uv: vec2f, mapN: vec3f) -> vec3f {
  let dp1 = dpdx(p);
  let dp2 = dpdy(p);
  let duv1 = dpdx(uv);
  let duv2 = dpdy(uv);
  let dp2perp = cross(dp2, N);
  let dp1perp = cross(N, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x;
  let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  let nOut = T * (invmax * mapN.x) + B * (invmax * mapN.y) + N * mapN.z;
  return normalize(nOut);
}

fn ggxSpec(N: vec3f, V: vec3f, L: vec3f, rough: f32, F0: vec3f) -> vec3f {
  let H = normalize(V + L);
  let ndl = max(dot(N, L), 0.0);
  let ndv = max(dot(N, V), 0.001);
  let ndh = max(dot(N, H), 0.0);
  let vdh = max(dot(V, H), 0.0);
  let a = max(rough * rough, 0.003);
  let a2 = a * a;
  let dDen = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / max(3.14159265 * dDen * dDen, 1e-4);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  let F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
  return (D * G * F) / max(4.0 * ndv * ndl, 0.001) * ndl;
}

fn evalPointLight(N: vec3f, V: vec3f, wPos: vec3f, lPos: vec3f, lRadiant: vec3f, softR2: f32, diffC: vec3f, rough: f32, F0: vec3f, ccW: f32, ccRough: f32) -> vec3f {
  let dL = lPos - wPos;
  let r2 = dot(dL, dL);
  let L = dL / max(sqrt(r2), 1e-4);
  let ndl = max(dot(N, L), 0.0);
  if (ndl <= 1e-4) { return vec3f(0.0); }
  let lCol = lRadiant / (r2 + softR2);
  var brdf = diffC * ndl + ggxSpec(N, V, L, rough, F0);
  if (ccW > 0.001) {
    let H = normalize(V + L);
    let vdh = max(dot(V, H), 0.0);
    let fcc = 0.04 + 0.96 * pow(1.0 - vdh, 5.0);
    let ccSpec = ggxSpec(N, V, L, ccRough, vec3f(0.04));
    brdf = brdf * (1.0 - fcc * ccW) + ccSpec * ccW;
  }
  return brdf * lCol;
}

@fragment fn fs(in: CVOut, @builtin(front_facing) ff: bool) -> CFrag {
  // Exact 3D Analytical Foreground Scene Occluder (02A Steel Sign Pole + Building Corner Wall + Electrical Meter Boxes):
  // Guarantees the carrier NEVER draws in front of the steel sign pole or bleeds through the building corner wall!
  {
    let tFrag = length(in.wPos);
    let rDir = in.wPos / max(tFrag, 1e-4);
    let sillC = vec3f(14.113, 2.085, 29.601);
    let upC   = normalize(vec3f(0.002520, 0.984122, -0.177478));
    let negO  = vec3f(0.495, 0.153, 0.855);
    let fwdC  = normalize(negO - upC * dot(negO, upC));
    var rgtC  = normalize(cross(upC, fwdC));
    if (rgtC.x < 0.0) { rgtC = -rgtC; }
    // Ray origin (camera at 0,0,0) & direction in calibrated ground (gx, gy, gz) coordinates
    let oG = vec3f(-dot(sillC, rgtC), -dot(sillC, fwdC), -dot(sillC, upC));
    let dG = vec3f(dot(rDir, rgtC), dot(rDir, fwdC), dot(rDir, upC));

    // (1) Steel 24-Hour Sign Pole vertical cylinder at (gx=0.08, gy=-22.75), radius=0.082 m, gz in [-0.15, 3.8]
    let px = oG.x - 0.08;
    let py = oG.y + 22.75;
    let aP = dG.x * dG.x + dG.y * dG.y;
    let bP = 2.0 * (px * dG.x + py * dG.y);
    let cP = px * px + py * py - 0.082 * 0.082;
    let discP = bP * bP - 4.0 * aP * cP;
    if (discP > 0.0 && aP > 1e-6) {
      let tP = (-bP - sqrt(discP)) / (2.0 * aP);
      if (tP > 1.0 && tP < tFrag - 0.02) {
        let zP = oG.z + dG.z * tP;
        if (zP > -0.15 && zP < 3.8) { discard; }
      }
    }

    // (2) Laundromat Building Corner & Right Cinderblock Wall slab (gx in [-9.0, +0.06], gy in [-22.65, -11.85], gz in [-0.1, 4.0])
    let invD = vec3f(
      select(1e6, 1.0 / dG.x, abs(dG.x) > 1e-6),
      select(1e6, 1.0 / dG.y, abs(dG.y) > 1e-6),
      select(1e6, 1.0 / dG.z, abs(dG.z) > 1e-6)
    );
    let t0B = (vec3f(-9.0, -22.65, -0.1) - oG) * invD;
    let t1B = (vec3f( 0.06, -11.85,  4.0) - oG) * invD;
    let tMinB = max(max(min(t0B.x, t1B.x), min(t0B.y, t1B.y)), min(t0B.z, t1B.z));
    let tMaxB = min(min(max(t0B.x, t1B.x), max(t0B.y, t1B.y)), max(t0B.z, t1B.z));
    if (tMaxB > max(tMinB, 1.0) && tMinB < tFrag - 0.02) {
      discard;
    }

    // (3) Protruding steel electrical meter boxes on the right cinderblock wall (gx in [0.02, 0.24], gy in [-22.35, -20.55], gz in [0.55, 2.25])
    let t0M = (vec3f(0.02, -22.35, 0.55) - oG) * invD;
    let t1M = (vec3f(0.24, -20.55, 2.25) - oG) * invD;
    let tMinM = max(max(min(t0M.x, t1M.x), min(t0M.y, t1M.y)), min(t0M.z, t1M.z));
    let tMaxM = min(min(max(t0M.x, t1M.x), max(t0M.y, t1M.y)), max(t0M.z, t1M.z));
    if (tMaxM > max(tMinM, 1.0) && tMinM < tFrag - 0.02) {
      discard;
    }
  }

  let col = shadeCarrier(in, ff, vec3f(0.0));
  var o: CFrag;
  o.col = vec4f(max(col, vec3f(0.0)), 1.0);
  o.zvel = vec4f(in.wPos.z, 1.0, 0.0, 0.0);
  return o;
}

@fragment fn fsRefl(in: CVOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  // Clip any geometry submerged below the puddle water plane
  let h = dot(in.wPos, cfg.reflPlane.xyz) - cfg.reflPlane.w;
  if (h < -0.008) { discard; }
  // Mirror reflection reverses triangle winding -> pass !ff so normals face outward cleanly!
  let col = shadeCarrier(in, !ff, cfg.reflEye.xyz);
  return vec4f(max(col, vec3f(0.0)), 1.0);
}

fn shadeCarrier(in: CVOut, ff: bool, eyePos: vec3f) -> vec3f {
  let mid = i32(in.matInfo.x * 16.0 + 0.5);
  let vAo = clamp(in.matInfo.y, 0.25, 1.0);
  let extra = in.matInfo.z;
  let pid = u32(max(in.matInfo.w + 0.5, 0.0));
  var Ng = normalize(in.wNrm);
  if (!ff) { Ng = -Ng; }
  let V = normalize(eyePos - in.wPos);

  // Select dedicated 1024x1024 layer in 8-layer Quixel Megascans texture_2d_array (0.000 cross-tile mip bleeding!)
  var layer = 0;
  if (mid == 1) { layer = 1; }
  else if (mid == 2) { layer = 2; }
  else if (mid == 3) { layer = 3; }
  else if (mid == 4) { layer = 4; }
  else if (mid == 5 || mid == 10) { layer = 5; }
  else if (mid == 6 || mid == 7 || mid == 8 || mid == 11 || mid == 12) { layer = 6; }
  else if (mid == 9 || mid == 13) { layer = 7; }

  let tAlb = textureSample(tCarAlb, smpCar, in.uv, layer).rgb;
  let tNrm = textureSample(tCarNrm, smpCar, in.uv, layer).rgb * 2.0 - 1.0;
  let tOrm = textureSample(tCarOrm, smpCar, in.uv, layer).rgb;

  // Negate tNrm.y to map OpenGL (+Y up) Quixel normals cleanly onto WebGPU's top-down (+v) bitangent B
  let N = perturbNormal(Ng, in.wPos, in.uv, vec3f(tNrm.x * 0.85, -tNrm.y * 0.85, max(tNrm.z, 0.35)));
  let ao = clamp(vAo * tOrm.r, 0.18, 1.0);
  var alb = tAlb;
  // Kaplanyan-Hill / Valve Geometric Specular Anti-Aliasing: filters sub-pixel bevel curvature into GGX roughness
  let dNdx = dpdx(Ng);
  let dNdy = dpdy(Ng);
  let geomVar = clamp(max(dot(dNdx, dNdx), dot(dNdy, dNdy)) * 0.42, 0.0, 0.22);
  var rough = clamp(sqrt(tOrm.g * tOrm.g + geomVar), 0.08, 0.96);
  var metal = clamp(tOrm.b, 0.0, 0.98);
  var ccW = 0.0;
  var ccRough = clamp(sqrt(0.21 * 0.21 + geomVar), 0.18, 0.44);
  var em = vec3f(0.0);

  let wheelWet = clamp(cfg.carMeta.z, 0.0, 1.0);

  // Restrained real-world surface micro-calibration on Main Cerakote Shell (mid == 0):
  //   1) World-height damp night-mist top bevels vs subtle matte road-spray film on bottom 18 cm skirt
  //   2) Distance-invariant 3D baked convex bevel wear (v_wear in extra) — subtle bare 6061-T6 aluminum rub on outer corners
  //   3) Energy-conserving satin clearcoat (ccW=0.20) for authentic chamfer catchlights under storefront/alley lights
  if (mid == 0) {
    let lp = in.lPos;
    let nMed  = cNoise3(lp * 18.0 + vec3f(7.3, 2.4, 5.1));
    let nFine = cNoise3(lp * 56.0 + vec3f(11.2, 6.8, 3.9));

    // Subtle damp night-mist sheen on upward-facing roof deck & upper shoulders
    let topDamp = smoothstep(0.50, 0.68, lp.z) * smoothstep(0.25, 0.85, Ng.y);
    rough = clamp(rough - topDamp * 0.055, 0.22, 0.56);

    // Distance-invariant baked 3D convex bevel rub (v_wear = extra from Blender bmesh dihedral curvature)
    if (extra > 0.18) {
      let chipEdge = smoothstep(0.46, 0.86, extra * 0.82 + nFine * 0.32) * smoothstep(0.18, 0.48, extra);
      let rawAlu = vec3f(0.42, 0.45, 0.49);
      alb   = mix(alb, rawAlu, chipEdge * 0.36);
      metal = mix(metal, 0.94, chipEdge * 0.42);
      rough = mix(rough, clamp(0.22 + geomVar * 0.5, 0.20, 0.38), chipEdge * 0.35);
    }

    // Fine matte urban road-spray film on bottom 18 cm rocker skirt (subtly dulls lower lip without washing upper hull)
    let lowFilm = smoothstep(0.18, 0.04, lp.z) * (0.35 + 0.65 * nMed);
    if (lowFilm > 0.01) {
      alb   = mix(alb, alb + vec3f(0.008, 0.007, 0.006), lowFilm * 0.45);
      rough = clamp(rough + lowFilm * 0.13, 0.22, 0.72);
    }
    // Dynamic puddle splash darkening strictly along bottom 12 cm rockers right after puddle transit
    if (wheelWet > 0.01 && lp.z < 0.14) {
      let splashZ = smoothstep(0.14, 0.04, lp.z) * wheelWet * 0.45;
      alb   *= mix(1.0, 0.68, splashZ);
      rough  = mix(rough, 0.24, splashZ * 0.65);
    }
    ccW = 0.13 * (1.0 - lowFilm * 0.75) * (1.0 - metal * 0.85);
  }

  // Dynamic Puddle-Wet Tire & Wheel Coupling (darkens vulcanized rubber via Beer-Lambert & tightens damp tread sheen)
  if (wheelWet > 0.01 && (mid == 3 || (pid >= 21u && mid == 9))) {
    let wFactor = select(wheelWet * 0.55, wheelWet * 0.85, mid == 3);
    alb   *= mix(1.0, 0.56, wFactor);
    rough  = mix(rough, max(0.32, rough * 0.58), wFactor);
  }

  // Emissive & optical glass material overrides (matching build_scene02a_carrier_blender.py MAT_* IDs)
  if (mid == 10) {
    // 4600K bi-LED automotive projector headlamp core (pulses crisply on honk!)
    alb = vec3f(1.0, 0.95, 0.86); rough = 0.06; metal = 0.05;
    em = vec3f(4.2, 3.85, 3.25) * (0.7 + 0.3 * extra) * (1.0 + 1.9 * cfg.honkPulse);
  } else if (mid == 11) {
    // Rear vertical red LED tail/brake optical assembly
    alb = vec3f(0.85, 0.05, 0.04); rough = 0.09; metal = 0.05;
    em = vec3f(2.6, 0.12, 0.08);
  } else if (mid == 8) {
    // Warm-amber corner roof beacons & recessed DOT side markers (double-flash on honk!)
    em = vec3f(1.85, 0.56, 0.06) * (0.45 + 0.55 * extra) * (1.0 + 2.8 * cfg.honkPulse);
  } else if (mid == 12) {
    // Subtle warm-amber recessed cargo bay ceiling strip illuminating the open straddle arch!
    em = vec3f(1.9, 0.95, 0.30) * extra;
  } else if (mid == 13) {
    // Smoked sapphire LiDAR & stereo camera optics
    alb = vec3f(0.012, 0.016, 0.022); rough = 0.05; metal = 0.15;
  }

  let F0 = mix(vec3f(0.04), alb, metal);
  let diffC = alb * (1.0 - metal) / 3.14159265;
  var col = vec3f(0.0);

  // Smooth building-facade visibility mask: storefront & doorway lights illuminate the street/sidewalk/apron (gy < -22.8)
  // and cleanly occlude behind the laundromat building everywhere in the right alley & back-alley garage (for ALL gx!).
  let frontVis = 1.0 - smoothstep(-22.8, -20.4, cfg.carMeta.y);

  // 1. 24-Hour Coin Laundry Storefront Window Area Light (EXACT 3D calibrated camera-space window bays + open glass doorway, 3100K amber!)
  if (frontVis > 0.01 && cfg.wallI > 0.01) {
    let wCol = vec3f(1.00, 0.68, 0.34) * (cfg.wallI * frontVis);
    // Far-left window, left-center window, right-center window, and open glass doorway (calibrated to lamp_wall_m!)
    col += evalPointLight(N, V, in.wPos, vec3f(-2.15, 0.34, 12.10), wCol * 2.4, 2.0, diffC, rough, F0, ccW, ccRough);
    col += evalPointLight(N, V, in.wPos, vec3f(-0.75, 0.30, 11.63), wCol * 3.2, 1.8, diffC, rough, F0, ccW, ccRough);
    col += evalPointLight(N, V, in.wPos, vec3f(1.15, 0.21, 11.13), wCol * 3.4, 1.8, diffC, rough, F0, ccW, ccRough);
    col += evalPointLight(N, V, in.wPos, vec3f(2.47, -0.29, 12.32), wCol * 2.6, 1.8, diffC, rough, F0, ccW, ccRough);
    // Physically self-shadowed warm concrete bounce: outer tire sidewalls & rocker bevels catch warm bounce while deep underside stays grounded!
    let edgeWrap = smoothstep(0.08, 0.34, abs(in.lPos.y)) + smoothstep(0.32, 0.56, abs(in.lPos.x)) * 0.5;
    let archHollow = (1.0 - cfg.rtLightCol.w) * smoothstep(0.30, 0.54, in.lPos.z);
    let bounceVis = clamp(0.28 + 0.72 * min(edgeWrap + archHollow, 1.0), 0.28, 1.0);
    let upBounce = max(-N.y * 0.85 + 0.15, 0.0) * (cfg.wallI * frontVis) * bounceVis;
    col += diffC * vec3f(0.95, 0.66, 0.38) * (0.14 * upBounce) * ao;
  }

  // 2. Overhead 24 HOUR COIN LAUNDRY Cool-White Lightbox Sign (calibrated corner pos: +2.96, +1.92, +11.12 — 5600K)
  if (cfg.farI > 0.01) {
    let boxVis = 1.0 - smoothstep(-19.0, -14.0, cfg.carMeta.y);
    col += evalPointLight(N, V, in.wPos, vec3f(2.96, 1.92, 11.12), vec3f(0.95, 0.98, 1.06) * (3.4 * cfg.farI * boxVis), 2.2, diffC, rough, F0, ccW, ccRough);
  }

  // 3. 3D Glass OPEN Neon Sign (calibrated corner pos: +3.034, +0.908, +11.22 — crimson letters + cobalt-blue glass tube!)
  if (cfg.farI > 0.01) {
    let neoVis = 1.0 - smoothstep(-20.5, -16.5, cfg.carMeta.y);
    col += evalPointLight(N, V, in.wPos, vec3f(3.00, 0.92, 11.20), vec3f(1.00, 0.14, 0.12) * (1.75 * cfg.farI * neoVis), 1.4, diffC, rough, F0, ccW, ccRough);
    col += evalPointLight(N, V, in.wPos, vec3f(3.07, 0.89, 11.24), vec3f(0.16, 0.44, 1.00) * (1.50 * cfg.farI * neoVis), 1.4, diffC, rough, F0, ccW, ccRough);
  }

  // Spatial enclosure masks for the right alley & back-alley garage bay:
  //   - Lit cinderblock wall spans gy in [-22.65, -11.85]; behind gy = -11.85 is dark trees & pitch-dark back alley!
  //   - Inside the roofed garage bay (gy > -1.2), exterior alley floodlights & open night sky are physically occluded!
  let backAlleyFade = 1.0 - smoothstep(-13.2, -6.2, cfg.carMeta.y);
  let inGarage = smoothstep(-2.4, 0.15, cfg.carMeta.y);
  let garLit = cfg.garageOut.w * cfg.garageSill.w;

  // 4. Right-Alley Wall Floodlight (s.alleyLamp, corner-occluded from front sidewalk!)
  let alleyI = cfg.carMeta.w;
  if (alleyI > 0.01) {
    let cornerVisA = smoothstep(-0.85, 0.15, cfg.carMeta.x - 0.15 * max(-22.65 - cfg.carMeta.y, 0.0));
    let extAlleyVis = cornerVisA * (1.0 - inGarage * 0.92) * (0.14 + 0.86 * backAlleyFade);
    if (extAlleyVis > 0.01) {
      col += evalPointLight(N, V, in.wPos, vec3f(4.15, 2.05, 11.45), vec3f(0.98, 0.90, 0.78) * (4.2 * alleyI * extAlleyVis), 1.6, diffC, rough, F0, ccW, ccRough);
      col += evalPointLight(N, V, in.wPos, s.alleyLamp.xyz, vec3f(0.96, 0.90, 0.80) * (3.6 * alleyI * extAlleyVis), 2.0, diffC, rough, F0, ccW, ccRough);
    }
  }

  // 5. Back-Alley Open Garage 4400K Interior Fluorescent Light (matched physically to ACT_WGSL ceiling tube depth, cool-mint hue & dim interior!)
  if (garLit > 0.01) {
    let pGar = cfg.garageSill.xyz - cfg.garageOut.xyz * 2.45 + vec3f(0.0, 2.35, 0.0);
    col += evalPointLight(N, V, in.wPos, pGar, vec3f(0.74, 0.88, 0.92) * (2.6 * garLit), 1.85, diffC, rough, F0, ccW, ccRough);
  }

  // 6. Dynamic Passing Car Headlight Sweep (s.head / s.kH / s.headDir — sweeps physically across carrier bodywork!)
  if (s.head.w > 0.01) {
    let dC = in.wPos - s.head.xyz;
    let dc2 = dot(dC, dC);
    let lDirC = dC / max(sqrt(dc2), 1e-4);
    let coneC = smoothstep(0.35, 0.85, dot(lDirC, normalize(s.headDir.xyz)));
    if (coneC > 0.01) {
      col += evalPointLight(N, V, in.wPos, s.head.xyz, s.kH.rgb * (0.048 * s.head.w * coneC), 3.0, diffC, rough, F0, ccW, ccRough);
    }
  }

  // 7. Interactive RT Light
  if (cfg.rtLightPos.w > 0.01) {
    col += evalPointLight(N, V, in.wPos, cfg.rtLightPos.xyz, cfg.rtLightCol.rgb * (cfg.rtLightPos.w * 0.18), 0.9, diffC, rough, F0, ccW, ccRough);
  }

  // 8. Subtle recessed bay ceiling-strip bounce strictly onto the inset Pelican cargo crate (mid == 4)
  if (mid == 4) {
    let bayBounce = vec3f(1.0, 0.65, 0.28) * 0.048 * max(0.0, N.y * 0.6 + 0.4);
    col += diffC * bayBounce * 3.14159 * ao;
  }

  // 9. Physically True Midnight Sky + Lit Cinderblock Wall-Bounce + Dim Cool Garage Interior IBL
  let skyOccl = (1.0 - smoothstep(-10.5, -3.5, cfg.carMeta.y) * 0.52) * (1.0 - inGarage * 0.72);
  let nightSky = max(s.amb.rgb, vec3f(0.008, 0.009, 0.014)) * skyOccl;
  let skyF = 0.5 + 0.5 * N.y;
  let litFloor = frontVis * cfg.wallI;
  // Lit cinderblock wall bounce is STRICTLY scoped to the lit wall span (gy in [-22.6, -11.85]); 0.0 in the dark back alley & garage!
  let alleyWallMask = alleyI * (1.0 - frontVis) * backAlleyFade * (1.0 - inGarage);
  let wallDir = max(-N.x, 0.0) * 0.65 + 0.25;
  let alleyWallAmb = vec3f(0.052, 0.042, 0.034) * alleyWallMask * wallDir;
  // Subtle dim cool-mint 4400K interior bounce strictly inside/at the open garage bay
  let garAmbMask = smoothstep(-3.6, -0.3, cfg.carMeta.y) * garLit;
  let garIntAmb = vec3f(0.011, 0.015, 0.017) * garAmbMask * (0.45 + 0.55 * skyF);
  let warmFloorAmb = nightSky * 0.35 + vec3f(0.022, 0.015, 0.008) * litFloor;
  let ambC = mix(warmFloorAmb, nightSky * 1.05, skyF) + alleyWallAmb + garIntAmb;
  let ndv = max(dot(N, V), 0.0);
  let fres = F0 + (1.0 - F0) * pow(1.0 - ndv, 5.0);
  let R = reflect(-V, N);
  let storeBand = smoothstep(0.15, 0.85, R.z) * exp(-pow((R.y - 0.10) / 0.32, 2.0)) * litFloor;
  let alleyWallRef = vec3f(0.068, 0.056, 0.044) * alleyWallMask * (max(-R.x, 0.0) * 0.70 + 0.20);
  let garIntRef = vec3f(0.020, 0.027, 0.030) * garAmbMask * (0.4 + 0.6 * smoothstep(-0.1, 0.6, R.y));
  let warmGroundRef = nightSky * 0.40 + vec3f(0.095, 0.062, 0.030) * litFloor;
  let skySpec = nightSky * 1.55;
  let envBase = mix(warmGroundRef, skySpec, smoothstep(-0.18, 0.55, R.y)) + vec3f(0.32, 0.20, 0.09) * storeBand + alleyWallRef + garIntRef;
  let envSpec = envBase * (1.0 - rough * 0.68);
  let fccIbl = (0.04 + 0.96 * pow(1.0 - ndv, 5.0)) * ccW;
  let ccEnv = envBase * (1.0 - ccRough * 0.55) * fccIbl * 0.85;
  col += (diffC * ambC * 3.14159 * (1.0 - fccIbl) + envSpec * fres * (0.48 + 0.92 * metal) * (1.0 - fccIbl) + ccEnv) * ao;
  col += em;
  return col;
}`;

// 3D Ballistic Puddle Splash Droplet instanced shader (Weir et al. side-splash & rear tread-pickup water droplets!)
// Stretches along camera-space velocity vector, reflects scene lights & carrier dual headlights with crisp Fresnel glint!
const SPLASH_WGSL = `
struct Scene {
  res: vec2f, img: vec2f, cam: vec4f,
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,
  amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f,
  fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f,
  head: vec4f, headDir: vec4f, kH: vec4f,
  droneLed: vec4f,
  phoneFlash: vec4f,
  flashDir: vec4f,
  alleyLamp: vec4f,
};
struct CarrierCfg {
  wallI: f32,
  farI: f32,
  honkPulse: f32,
  simTime: f32,
  garageSill: vec4f,
  garageOut: vec4f,
  rtLightPos: vec4f,
  rtLightCol: vec4f,
  carMeta: vec4f,
  reflPlane: vec4f,
  reflEye: vec4f,
};
struct SplashDrops {
  d: array<vec4f, 192>, // pairs: [2*i] = (camPos.xyz, size_m), [2*i+1] = (camVel.xyz, alpha)
};
@group(0) @binding(0) var<uniform> s: Scene;
@group(0) @binding(1) var<uniform> cfg: CarrierCfg;
@group(0) @binding(2) var<uniform> sd: SplashDrops;

struct SVOut {
  @builtin(position) pos: vec4f,
  @location(0) luv: vec2f,
  @location(1) col: vec4f,
  @location(2) zCam: f32,
};
struct SFrag {
  @location(0) col: vec4f,
  @location(1) zvel: vec4f,
};

@vertex fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> SVOut {
  let pInfo = sd.d[iid * 2u];
  let vInfo = sd.d[iid * 2u + 1u];
  var o: SVOut;
  if (vInfo.w <= 0.005 || pInfo.z <= 0.25) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    o.luv = vec2f(0.0);
    o.col = vec4f(0.0);
    o.zCam = 100.0;
    return o;
  }
  var qPts = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0),  vec2f(-1.0, 1.0)
  );
  let q = qPts[vid];
  // Project center and velocity tip into screen space for natural ballistic droplet motion streak!
  let ar = s.res.x / s.res.y;
  let iar = s.img.x / s.img.y;
  var fit = vec2f(1.0);
  if (ar > iar) { fit.y = ar / iar; } else { fit.x = iar / ar; }

  let wp0 = pInfo.xyz;
  let wp1 = pInfo.xyz + vInfo.xyz * 0.024;
  let uv0 = vec2f(0.5 + s.cam.x * wp0.x / wp0.z, 0.5 - s.cam.y * wp0.y / wp0.z);
  let uv1 = vec2f(0.5 + s.cam.x * wp1.x / max(wp1.z, 0.2), 0.5 - s.cam.y * wp1.y / max(wp1.z, 0.2));
  let sc0 = (uv0 - 0.5) * fit + 0.5;
  let sc1 = (uv1 - 0.5) * fit + 0.5;
  let ndc0 = vec2f(sc0.x * 2.0 - 1.0, 1.0 - sc0.y * 2.0);
  let ndc1 = vec2f(sc1.x * 2.0 - 1.0, 1.0 - sc1.y * 2.0);

  let pxR = max(1.15, (pInfo.w * s.cam.y / wp0.z) * s.res.y * 0.68);
  let radNdc = vec2f(pxR * 2.0 / s.res.x, pxR * 2.0 / s.res.y);
  let velNdc = ndc1 - ndc0;
  let vLen = length(velNdc * vec2f(ar, 1.0));
  let dirN = select(vec2f(0.0, 1.0), normalize(velNdc), vLen > 1e-4);
  let perpN = vec2f(-dirN.y / ar, dirN.x * ar);
  let streak = clamp(vLen * 0.68, radNdc.y, radNdc.y * 3.0);
  let ndc = ndc0 + dirN * (q.y * streak) + normalize(perpN) * (q.x * radNdc.x);
  let zNdc = clamp((wp0.z - 0.5) / 100.0, 0.0, 0.9999);

  // Delicate translucent dielectric water droplet glint (warm 3100K storefront refraction + cool sky rim — never opaque white slugs!)
  let dWin = vec3f(-0.75, 0.30, 11.63) - wp0;
  let warmGlint = vec3f(1.0, 0.74, 0.40) * (cfg.wallI * 4.5 / (dot(dWin, dWin) + 2.5));
  let headScatter = vec3f(0.96, 0.90, 0.78) * 0.24;
  let skyGlint = vec3f(0.42, 0.52, 0.68) * 0.18;
  let dCol = (warmGlint + headScatter + skyGlint) * 0.72;

  o.pos = vec4f(ndc, zNdc, 1.0);
  o.luv = q;
  o.col = vec4f(dCol, vInfo.w);
  o.zCam = wp0.z;
  return o;
}

@fragment fn fs(in: SVOut) -> SFrag {
  let r2 = dot(in.luv, in.luv);
  if (r2 > 1.0) { discard; }
  // Translucent refractive water bead: tiny crisp specular pinpoint + gossamer spray edge
  let core = exp(-r2 * 5.2);
  let rim  = smoothstep(0.25, 0.85, r2) * (1.0 - r2);
  let a = clamp((core * 0.44 + rim * 0.26) * in.col.a, 0.0, 0.52);
  if (a < 0.012) { discard; }
  var o: SFrag;
  o.col = vec4f(in.col.rgb * (0.72 + 0.85 * core) * a, a);
  // Write weighted (zCam * a, a) into actorZ so open-air ballistic droplets composite & depth-test cleanly outside the carrier silhouette!
  o.zvel = vec4f(in.zCam * a, a, 0.0, 0.0);
  return o;
}`;

// Persistent 1024x2048 world-space wet tire track & ballistic splash-landing compute shader
// Models: (1) 3-channel + chevron rain tire tread transfer with lateral squeezed meniscus beads,
//         (2) Landed ballistic water splash blotches & directional streaks outside the puddle,
//         (3) Subtle porous asphalt capillary lateral wicking,
//         (4) Two-stage heterogeneous aggregate-peak-first slow evaporation (~65s film / ~210s pore dampness)!
const WET_TRACK_CS_WGSL = `
struct Stamp {
  p0: vec2f,     // world ground (gx0, gy0)
  p1: vec2f,     // world ground (gx1, gy1)
  info: vec4f,   // x: wetStrength (0..1), y: arcLen_m, z: width_m, w: kind (0=tire tread, 1=landed splash blotch)
};
struct WetCsU {
  bounds: vec4f, // x: x0, y: y0, z: spanX, w: spanY
  params: vec4f, // x: dtEvap_s, y: nStamps, z: clearFlag, w: 0
  stamps: array<Stamp, 24>,
};
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> wu: WetCsU;

fn h21w(p: vec2f) -> f32 {
  var q = fract(p.xyx * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
fn vn2w(p: vec2f) -> f32 {
  let i = floor(p);
  var f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(h21w(i), h21w(i + vec2f(1.0, 0.0)), f.x),
    mix(h21w(i + vec2f(0.0, 1.0)), h21w(i + vec2f(1.0, 1.0)), f.x),
    f.y
  );
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }

  if (wu.params.z > 0.5) {
    textureStore(dstTex, vec2i(gid.xy), vec4f(0.0));
    return;
  }

  let ic = vec2i(gid.xy);
  var cur = textureLoad(srcTex, ic, 0);
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dims);
  let gp = vec2f(wu.bounds.x + uv.x * wu.bounds.z, wu.bounds.y + uv.y * wu.bounds.w);

  // Porous asphalt capillary wicking + two-stage heterogeneous slow evaporation!
  let dt = wu.params.x;
  if (dt > 0.0) {
    // Subtle lateral capillary absorption in porous asphalt (G channel wicks outward slightly while wet!)
    let nL = textureLoad(srcTex, vec2i(max(ic.x - 1, 0), ic.y), 0).g;
    let nR = textureLoad(srcTex, vec2i(min(ic.x + 1, i32(dims.x) - 1), ic.y), 0).g;
    let nD = textureLoad(srcTex, vec2i(ic.x, max(ic.y - 1, 0)), 0).g;
    let nU = textureLoad(srcTex, vec2i(ic.x, min(ic.y + 1, i32(dims.y) - 1)), 0).g;
    let nbrMax = max(max(nL, nR), max(nD, nU));
    if (nbrMax > cur.g + 0.06 && nbrMax > 0.25) {
      cur.g = min(nbrMax * 0.92, cur.g + dt * 0.08 * (nbrMax - cur.g));
    }
    if (cur.r > 0.001 || cur.g > 0.001) {
      let agg = 0.58 * vn2w(gp * 28.0) + 0.42 * vn2w(gp * 78.0 + 5.1);
      let peakBoost = 0.68 + 0.72 * agg;
      let edgeBoost = 1.0 + 0.60 * (1.0 - cur.r);
      // Stage 1: liquid water film evaporates (~65s half-life, mineral peaks dry first!)
      let rNext = max(0.0, cur.r * exp(-dt * (0.0108 * peakBoost * edgeBoost)) - dt * 0.0005 * peakBoost);
      // Stage 2: capillary pore dampness replenished by liquid film, otherwise dries very slowly (~210s!)
      var gNext = max(cur.g, rNext * 0.97);
      if (rNext < 0.10) {
        gNext = max(0.0, gNext * exp(-dt * (0.0034 * peakBoost)) - dt * 0.00022 * peakBoost);
      }
      cur = vec4f(rNext, gNext, cur.b * select(0.9985, 1.0, gNext > 0.02), 1.0);
    }
  }

  let nStamps = i32(wu.params.y + 0.5);
  if (nStamps > 0) {
    for (var si = 0; si < 24; si++) {
      if (si >= nStamps) { break; }
      let st = wu.stamps[si];
      let ab = st.p1 - st.p0;
      let segL = max(length(ab), 1e-4);
      let dir = ab / segL;
      let perp = vec2f(-dir.y, dir.x);
      let rel = gp - st.p0;
      let along = dot(rel, dir);
      let across = dot(rel, perp);
      let halfW = st.info.z * 0.52;
      if (along < -halfW * 1.4 || along > segL + halfW * 1.4 || abs(across) > halfW * 1.45) { continue; }
      let clAlong = clamp(along, 0.0, segL);
      let dEnd = along - clAlong;
      let uAcross = across / max(halfW, 1e-4);
      let radNorm = length(vec2f(uAcross, dEnd / max(halfW, 1e-4)));
      if (radNorm >= 1.25) { continue; }

      let wet = st.info.x;
      if (st.info.w > 0.5) {
        // KIND 1: Landed ballistic water splash blotch / directional splatter outside the puddle!
        let splNoise = vn2w(gp * 64.0 + vec2f(st.info.y, st.p0.x * 13.0));
        let blob = 1.0 - smoothstep(0.35, 1.15, radNorm + (splNoise - 0.5) * 0.45);
        if (blob > 0.02) {
          cur.r = max(cur.r, wet * blob * 0.92);
          cur.g = max(cur.g, clamp(wet * 1.15, 0.0, 1.0) * blob);
          cur.b = max(cur.b, blob * 0.85);
          cur.a = 1.0;
        }
      } else {
        // KIND 0: Physically modeled rain tire tread transfer (3 drainage ribs + shoulder chevron sipes + squeezed edge meniscus!)
        let groove3 = 0.5 + 0.5 * cos(uAcross * 9.4247);
        let sPhase = (st.info.y + along) * 44.0 + abs(uAcross) * 2.4;
        let chev = 0.5 + 0.5 * cos(sPhase);
        // Squeezed lateral water meniscus bead right along the outer tire shoulders (|uAcross| ~ 0.78..0.98)
        let meniscus = exp(-pow((abs(uAcross) - 0.86) / 0.16, 2.0)) * wet * 0.55;
        let edgeSoft = 1.0 - smoothstep(0.78, 1.12, radNorm);
        let treadPat = clamp(0.36 + 0.36 * groove3 + 0.24 * chev + meniscus, 0.12, 1.0);
        let depFilm = wet * edgeSoft * mix(treadPat, 1.0, wet * 0.38);
        let depDamp = clamp(wet * 1.22, 0.0, 1.0) * edgeSoft * (0.62 + 0.38 * treadPat);
        cur.r = max(cur.r, depFilm);
        cur.g = max(cur.g, depDamp);
        cur.b = max(cur.b, treadPat * edgeSoft);
        cur.a = 1.0;
      }
    }
  }

  textureStore(dstTex, ic, cur);
}`;

// Mip chains: WebGPU has no generateMipmap, so each level is drawn from the one above with a linear sampler (a 2x2 box
// for even sizes). Through an -srgb view the averaging happens in linear light, as WebGL2's does.
const MIP = `
@group(0) @binding(0) var smp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let p = vec2f(f32(i & 1u), f32(i >> 1u)) * 4. - 1.;
  return V(vec4f(p, 0., 1.), vec2f(p.x * .5 + .5, .5 - p.y * .5));
}
@fragment fn fs(in: V) -> @location(0) vec4f { return textureSample(src, smp, in.uv); }`;

// images: { base, wall, far, depth, plate } as ImageBitmaps. Throws when WebGPU is not available or does not come up.
export async function init(canvas, images, bundle) {
  if (!navigator.gpu) throw new Error('WebGPU is not available');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU: no adapter');
  // Ask for needed texture dimensions and storage buffer size headroom (high-res ACT2 streams up to 256 MiB).
  const need = Math.max(...[images.base, images.wall, images.far, images.depth, images.plate, images.event].flatMap((i) => [i.width, i.height])), cap = adapter.limits.maxTextureDimension2D;
  const reqLimits = {};
  if (need > 8192) reqLimits.maxTextureDimension2D = Math.min(need, cap);
  if (adapter.limits.maxSampledTexturesPerShaderStage >= 18) {
    reqLimits.maxSampledTexturesPerShaderStage = Math.min(32, adapter.limits.maxSampledTexturesPerShaderStage);
  }
  const hasActors = Object.values(bundle?.events ?? {}).some((ev) => ev?.kind === 'actor')
    || Object.keys(images.actors ?? {}).length > 0;
  if (hasActors) {
    // Actors may load JIT after device creation and exceed WebGPU's 128 MiB default storage binding cap.
    reqLimits.maxStorageBufferBindingSize = Math.min(512 * 1024 * 1024, adapter.limits.maxStorageBufferBindingSize);
    reqLimits.maxBufferSize = Math.min(512 * 1024 * 1024, adapter.limits.maxBufferSize);
  }
  const device = await adapter.requestDevice(Object.keys(reqLimits).length ? { requiredLimits: reqLimits } : {});
  const max = device.limits.maxTextureDimension2D;
  device.lost.then((info) => { if (info.reason !== 'destroyed') console.warn('WebGPU device lost: ' + info.message); });
  device.addEventListener('uncapturederror', (e) => console.error('WebGPU uncapturederror:', e.error?.message ?? e));
  // Validation errors arrive late and do not throw; collect them over the whole setup so a bad start can fall back.
  device.pushErrorScope('validation'); device.pushErrorScope('out-of-memory');

  const linear = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const mipModule = device.createShaderModule({ code: MIP }), mipPipes = {};
  const mipPipe = (format) => mipPipes[format] ??= device.createRenderPipeline({ layout: 'auto', vertex: { module: mipModule }, fragment: { module: mipModule, targets: [{ format }] } });

  // The base and the plate are sRGB pictures, decoded to linear by the sampler; the light layers and depth are data.
  const texture = async (img, srgb) => {
    // Larger than the device can hold: shrink to fit rather than fail. The picture softens a little; the framing does not change.
    if (Math.max(img.width, img.height) > max) {
      const k = max / Math.max(img.width, img.height);
      img = await createImageBitmap(img, { resizeWidth: Math.max(1, Math.floor(img.width * k)), resizeHeight: Math.max(1, Math.floor(img.height * k)), resizeQuality: 'high', colorSpaceConversion: 'none' });
    }
    const format = srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', size = [img.width, img.height];
    const tex = device.createTexture({ format, size, mipLevelCount: Math.floor(Math.log2(Math.max(...size))) + 1,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    device.queue.copyExternalImageToTexture({ source: img }, { texture: tex }, size);   // the file's bytes, unconverted, as texImage2D stores them
    const enc = device.createCommandEncoder(), pipe = mipPipe(format);
    for (let l = 1; l < tex.mipLevelCount; l++) {
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView({ baseMipLevel: l, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: linear }, { binding: 1, resource: tex.createView({ baseMipLevel: l - 1, mipLevelCount: 1 }) }] }));
      pass.draw(3); pass.end();
    }
    device.queue.submit([enc.finish()]);
    return tex.createView();
  };
  const views = [await texture(images.base, true), await texture(images.wall, false), await texture(images.far, false), await texture(images.depth, false), await texture(images.plate, true), await texture(images.event, false)];

  // The scene is drawn in linear light into a float picture the size of the canvas; the camera pass writes sRGB-encoded
  // values to a plain 8-bit canvas, exactly as the WebGL2 path does.
  const format = navigator.gpu.getPreferredCanvasFormat(), HDR = 'rgba16float';
  const module = device.createShaderModule({ code: WGSL });
  const pipeline = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: HDR }] } });
  const sbuf = device.createBuffer({ size: 352, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), sdata = new Float32Array(88);   // the air: shared by the scene, actor, and snow passes
  // The wind field: a 3D picture of the flow through the street (rgb: wind as a multiple of the open-air wind, -2..2;
  // a: gustiness, 1 = solid). Without one, the open-air wind everywhere.
  const wf = bundle?.wind && images.wind ? bundle.wind : null, wdim = wf ? wf.dims : [1, 1, 1], wdir = wf?.dir ?? [0.94, 0, -0.34];
  const wpix = new Uint8Array(wdim[0] * wdim[1] * wdim[2] * 4);
  if (wf) {
    const [X, Y, Z] = wdim, cv = new OffscreenCanvas(images.wind.width, images.wind.height), c2 = cv.getContext('2d', { willReadFrequently: true });
    c2.drawImage(images.wind, 0, 0); const src = c2.getImageData(0, 0, cv.width, cv.height).data, half = wf.cols * X;
    for (let z = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++) {
      const px = (y % wf.cols) * X + x, py = Math.floor(y / wf.cols) * Z + z, i = 4 * (py * cv.width + px), o = 4 * (x + X * (y + Y * z));
      wpix[o] = src[i]; wpix[o + 1] = src[i + 1]; wpix[o + 2] = src[i + 2]; wpix[o + 3] = src[4 * (py * cv.width + px + half)];
    }
  } else wpix.set([wdir[0] / 4 * 255 + 127.5, 127.5, wdir[2] / 4 * 255 + 127.5, 26]);
  const windTex = device.createTexture({ dimension: '3d', format: 'rgba8unorm', size: wdim, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture: windTex }, wpix, { bytesPerRow: wdim[0] * 4, rowsPerImage: wdim[1] }, wdim);
  const windView = windTex.createView(), worg = wf ? wf.origin_m : [-1e4, -1e4, -1e4], wext = wf ? wdim.map((n) => n * wf.cell_m) : [2e4, 2e4, 2e4];
  sdata.set(worg, 52); sdata.set(wext, 56);
  const ubuf = device.createBuffer({ size: 208, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), udata = new Float32Array(52);
  const camCfg = bundle?.stream?.camera ?? {};
  const wTint = camCfg.wall_tint ?? [1, 1, 1];
  const fTint = camCfg.far_tint ?? [1, 1, 1];
  udata.set([wTint[0], wTint[1], wTint[2], camCfg.wall_clip ?? 5.0], 20);
  udata.set([fTint[0], fTint[1], fTint[2], camCfg.far_clip ?? 3.0], 24);
  udata.set([camCfg.sat ?? 1.0, camCfg.iso ?? 1.0, camCfg.night_cmos ?? 0.0, 1.0], 28);
  udata.set([1.0, 1.0, 1.0, 0.0], 32);
  udata.set([0.0, 0.0, 0.0, 0.0], 36);
  udata.set([0.0, 0.0, 0.0, 0.0], 40);
  udata.set([0.0, 0.0, 1.0, 0.0], 44);
  udata.set([1.0, 0.0, 0.0, 0.0], 48);
  let bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: linear }, ...views.map((v, i) => ({ binding: 2 + i, resource: v })), { binding: 8, resource: { buffer: sbuf } }, { binding: 9, resource: windView }] });
  const setLightAtlas = async (img) => {
    if (!img) return;
    views[5] = await texture(img, false);
    bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: linear }, ...views.map((v, i) => ({ binding: 2 + i, resource: v })), { binding: 8, resource: { buffer: sbuf } }, { binding: 9, resource: windView }] });
  };
  const plateW = images.plate.width, plateH = images.plate.height;
  udata[2] = plateW; udata[3] = plateH;
  const glareDownMod = device.createShaderModule({ code: GLARE_DOWN });
  const glareDownPipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: glareDownMod }, fragment: { module: glareDownMod, targets: [{ format: HDR }] } });
  const glareUpMod = device.createShaderModule({ code: GLARE_UP });
  const glareUpPipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: glareUpMod }, fragment: { module: glareUpMod, targets: [{ format: HDR }] } });
  const glareDownUbufs = Array.from({ length: 5 }, () => device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  const glareUpUbufs = Array.from({ length: 4 }, () => device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  const camModule = device.createShaderModule({ code: CAMERA });
  const camPipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: camModule }, fragment: { module: camModule, targets: [{ format: 'rgba8unorm' }] } });
  const presentModule = device.createShaderModule({ code: PRESENT });
  const presentPipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: presentModule }, fragment: { module: presentModule, targets: [{ format }] } });

  // Snow needs the scene's measurements (bundle.air, from stages/air.py); without them there is none.
  // Scale down particle count & GPU buffers on phones so 01C stays smooth and well inside mobile VRAM limits.
  const isMobileGpu = typeof navigator !== 'undefined' && (/Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent || '')
    || (typeof window !== 'undefined' && window.matchMedia?.('(pointer: coarse)')?.matches && window.innerWidth <= 900));
  const air = bundle?.air ?? null, FLAKES = isMobileGpu ? 90000 : 700000, MOST = isMobileGpu ? 180000 : 1400000;   // flakes in the box at the scene's usual snowfall, and the most ever flown
  let snowPipe = null, snowBind = null, flyPipe = null, flyBind = null, cullPipe = null, cullBind = null, flown = 0, lastClock = null, stepNo = 0;
  // The box of air the flakes fly in: across the street, from the ground to above the roofs, from the lens 40 m out.
  const ground = wf ? wf.ground_m : -3, box = { org: [-18, ground, 0.7], size: [36, 17, 40] };
  const pbuf = device.createBuffer({ size: MOST * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), cbuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), cdata = new Float32Array(32);
  const visBuf = device.createBuffer({ size: MOST * 4, usage: GPUBufferUsage.STORAGE });
  const indBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }), indInit = new Uint32Array([4, 0, 0, 0]);
  // Where every flake starts: the same on every machine (a seeded generator), so a capture can be made again.
  const seedFlakes = (n) => {
    const d = new Float32Array(n * 8); let a = 0x2f6e2b1;
    const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    for (let i = 0; i < n; i++) { d[8 * i] = box.org[0] + r() * box.size[0]; d[8 * i + 1] = box.org[1] + r() * box.size[1]; d[8 * i + 2] = box.org[2] + r() * box.size[2]; d[8 * i + 3] = 10; }
    device.queue.writeBuffer(pbuf, 0, d);
  };
  if (air) {
    const snowModule = device.createShaderModule({ code: SNOW });
    const over = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } };
    snowPipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: snowModule }, fragment: { module: snowModule, targets: [{ format: HDR, blend: over }] }, primitive: { topology: 'triangle-strip' } });
    flyPipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: FLY }) } });
    flyBind = device.createBindGroup({ layout: flyPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: cbuf } }, { binding: 1, resource: { buffer: pbuf } }, { binding: 2, resource: linear }, { binding: 3, resource: windView }] });
    cullPipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: CULL }) } });
    cullBind = device.createBindGroup({ layout: cullPipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: sbuf } }, { binding: 1, resource: linear }, { binding: 2, resource: views[3] }, { binding: 3, resource: { buffer: pbuf } }, { binding: 4, resource: { buffer: visBuf } }, { binding: 5, resource: { buffer: indBuf } }, { binding: 6, resource: { buffer: cbuf } }] });
    cdata.set(box.org, 0); cdata.set(box.size, 4); cdata.set(worg, 8); cdata.set(wext, 12);
    sdata.set([plateW, plateH, air.fx, air.fy, air.near_m, air.fog_sigma], 2);
    sdata.set(air.lamp_wall_m, 8); sdata.set(air.k_wall, 12); sdata.set(air.lamp_far_m, 16); sdata.set(air.k_far, 20); sdata.set(air.ambient, 24);
  }
  // 4K G-buffer texture (created before actors so ACTOR fragment shader can distinguish walls/pole vs flat snow/pavement!)
  const gbufFallback = new ImageData(new Uint8ClampedArray([128, 128, 255, 0]), 1, 1);
  const gbufView = await texture(images.gbuffer ?? await createImageBitmap(gbufFallback), false);
  // Real-time ray-traced moveable light + 2-bounce colored GI compute engine (0.00 ms when disabled or absent)
  const rtEngine = await createRtLightEngine(device, {
    linear, views, gbufView,
    albedoImg: images.rtAlbedo ?? null,
    matImg: images.rtMat ?? null,
    sdfImg: images.rtSdf ?? null,
    depth16Img: images.rtDepth16 ?? null,
    intGbufImg: images.rtIntGbuf ?? null,
    relightMeta: bundle?.relight ?? null,
  });
  // 3D Actors (always initialize pipeline so JIT server-triggered actors can mount & unmount dynamically at runtime!).
  const actorMap = new Map();
  const actorDrawBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const actorDrawF32 = new Float32Array(64), actorDrawU32 = new Uint32Array(actorDrawF32.buffer);
  const actSceneBuf = device.createBuffer({ size: 2288, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const actSceneF32 = new Float32Array(572);
  // Real-time 1024x1024 depth32float point-LED shadow map rendered ONLY on active smartphone-flash frames (0.00 ms idle cost!)
  const FLASH_SHADOW = `
struct S { res: vec2f, img: vec2f, cam: vec4f, lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f, amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f, fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f, head: vec4f, headDir: vec4f, kH: vec4f, droneLed: vec4f, phoneFlash: vec4f, flashDir: vec4f, alleyLamp: vec4f };
struct ActDrawU { f0: u32, f1: u32, nv: u32, flags: u32, frac: f32, env: f32, time: f32, windSpd: f32, bmin0: vec4f, bspan0: vec4f, bmin1: vec4f, bspan1: vec4f, neck: vec4f, react: vec4f };
@group(0) @binding(0) var<uniform> s: S;
@group(0) @binding(1) var<uniform> a: ActDrawU;
@group(0) @binding(2) var<storage, read> aStat: array<u32>;
@group(0) @binding(3) var<storage, read> aFrm: array<u32>;
fn unpackPos(w0: u32, w1: u32, bmin: vec3f, bspan: vec3f) -> vec3f {
  let q = vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) / 65535.;
  return bmin + q * bspan;
}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let isGarage = (a.flags & 512u) != 0u;
  let isCourier = (a.flags & 1024u) != 0u;
  if (!isGarage && !isCourier) { return vec4f(0., 0., 2., 1.); }
  var pidA = 0u;
  if ((a.flags & 1u) != 0u) { pidA = (aStat[3u * vi + 2u] >> 8u) & 255u; }
  // Skip phone body (right on the LED), fluorescent tube diffuser, and closed shutter!
  if ((isCourier && pidA == 3u) || (isGarage && pidA == 3u) || (isGarage && pidA == 1u && a.neck.w < .05)) {
    return vec4f(0., 0., 2., 1.);
  }
  let o0 = (a.f0 * a.nv + vi) * 2u;
  let o1 = (a.f1 * a.nv + vi) * 2u;
  let p0 = unpackPos(aFrm[o0], aFrm[o0 + 1u], a.bmin0.xyz, a.bspan0.xyz);
  let p1 = unpackPos(aFrm[o1], aFrm[o1 + 1u], a.bmin1.xyz, a.bspan1.xyz);
  let wp = mix(p0, p1, a.frac);
  let fDir0 = normalize(s.flashDir.xyz + vec3f(0., 0., 1e-5));
  let up0 = vec3f(0., 1., 0.);
  let r0 = normalize(cross(up0, fDir0));
  let shFwd = normalize(fDir0 + r0 * .36 - vec3f(0., .12, 0.));
  let shRight = normalize(cross(up0, shFwd));
  let shUp = cross(shFwd, shRight);
  let d = wp - s.phoneFlash.xyz;
  let lx = dot(d, shRight);
  let ly = dot(d, shUp);
  let lz = dot(d, shFwd);
  let fScale = .268;
  let zn = .16;
  let zf = 14.0;
  return vec4f(lx * fScale, ly * fScale, (lz - zn) * (zf / (zf - zn)), lz);
}`;
  const flashShadowTex = device.createTexture({ size: [1024, 1024], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const flashShadowView = flashShadowTex.createView();
  const flashShadowCmp = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
  const flashShadowPipe = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: device.createShaderModule({ code: FLASH_SHADOW }) },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 1, depthBiasSlopeScale: 1.5 },
  });
  // Real-time 1024x1024 depth32float backlit interior garage-fluorescent shadow map (0.00 ms when garage door is closed!)
  // Casts physically exact shadows from the courier, hand-truck frame, tires, 4U server cases & clothed door-opener forward onto the concrete floor & apron!
  const GARAGE_SHADOW = `
struct ActDrawU { f0: u32, f1: u32, nv: u32, flags: u32, frac: f32, env: f32, time: f32, windSpd: f32, bmin0: vec4f, bspan0: vec4f, bmin1: vec4f, bspan1: vec4f, neck: vec4f, react: vec4f };
struct ActSceneMiniU { footL: vec4f, footR: vec4f, pad0: array<vec4f, 138>, garageSill: vec4f, garageOut: vec4f, garageFig: vec4f };
@group(0) @binding(0) var<uniform> a: ActDrawU;
@group(0) @binding(1) var<storage, read> aStat: array<u32>;
@group(0) @binding(2) var<storage, read> aFrm: array<u32>;
@group(0) @binding(3) var<uniform> actS: ActSceneMiniU;
fn unpackPos(w0: u32, w1: u32, bmin: vec3f, bspan: vec3f) -> vec3f {
  let q = vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) / 65535.;
  return bmin + q * bspan;
}
@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let isGarage = (a.flags & 512u) != 0u;
  let isCourier = (a.flags & 1024u) != 0u;
  if (!isGarage && !isCourier) { return vec4f(0., 0., 2., 1.); }
  var pidA = 0u;
  if ((a.flags & 1u) != 0u) { pidA = (aStat[3u * vi + 2u] >> 8u) & 255u; }
  // Cast shadows from ALL courier parts (body, hand-truck, tires, 4U cases) + door-opener (pid==2) + open shutter (pid==1); skip floor/walls/tube/lintel!
  if (isGarage && pidA != 2u && pidA != 1u) { return vec4f(0., 0., 2., 1.); }
  if (isCourier && pidA == 3u) { return vec4f(0., 0., 2., 1.); }
  let o0 = (a.f0 * a.nv + vi) * 2u;
  let o1 = (a.f1 * a.nv + vi) * 2u;
  let p0 = unpackPos(aFrm[o0], aFrm[o0 + 1u], a.bmin0.xyz, a.bspan0.xyz);
  let p1 = unpackPos(aFrm[o1], aFrm[o1 + 1u], a.bmin1.xyz, a.bspan1.xyz);
  let wp = mix(p0, p1, a.frac);
  let sillG = actS.garageSill.xyz;
  let outG = normalize(actS.garageOut.xyz + vec3f(0., 0., 1e-5));
  let upG = normalize(vec3f(0.002520, 0.984122, -0.177478));
  let pLight = sillG - outG * 2.65 + upG * 2.52;
  let shFwd = normalize(outG * 0.90 - upG * 0.44);
  let shRight = normalize(cross(upG, shFwd));
  let shUp = cross(shFwd, shRight);
  let d = wp - pLight;
  let lx = dot(d, shRight);
  let ly = dot(d, shUp);
  let lz = dot(d, shFwd);
  let fScale = 0.72;
  let zn = 0.35;
  let zf = 16.0;
  return vec4f(lx * fScale, ly * fScale, (lz - zn) * (zf / (zf - zn)), lz);
}`;
  const garageShadowTex = device.createTexture({ size: [1024, 1024], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const garageShadowView = garageShadowTex.createView();
  const garageShadowPipe = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: device.createShaderModule({ code: GARAGE_SHADOW }) },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 1, depthBiasSlopeScale: 1.5 },
  });
  // Real-time 1024x1024 depth32float hardware shadow maps for swaying 3D foliage planters (RT Light + Car Headlights).
  // Uses the EXACT same vertex wind-sway displacement as ACTOR so every frond & leaflet shadow sways in 1:1 lockstep!
  const PALM_SHADOW = `
struct S {
  res: vec2f, img: vec2f, cam: vec4f,
  lampW: vec4f, kW: vec4f, lampF: vec4f, kF: vec4f,
  amb: vec4f, air: vec4f, wind: vec4f, lens: vec4f,
  fog0: vec4f, fog1: vec4f, fog2: vec4f, worg: vec4f, wext: vec4f,
  head: vec4f, headDir: vec4f, kH: vec4f,
  droneLed: vec4f,
  phoneFlash: vec4f,
  flashDir: vec4f,
};
struct ActDrawU { f0: u32, f1: u32, nv: u32, flags: u32, frac: f32, env: f32, time: f32, windSpd: f32, bmin0: vec4f, bspan0: vec4f, bmin1: vec4f, bspan1: vec4f, neck: vec4f, react: vec4f };
struct ActSceneMiniU { footL: vec4f, footR: vec4f, root: vec4f };
${RT_UNIFORM_STRUCT}
@group(0) @binding(0) var<uniform> s: S;
@group(0) @binding(1) var<uniform> a: ActDrawU;
@group(0) @binding(2) var<storage, read> aStat: array<u32>;
@group(0) @binding(3) var<storage, read> aFrm: array<u32>;
@group(0) @binding(4) var<uniform> actS: ActSceneMiniU;
@group(0) @binding(5) var<uniform> rt: RtLightU;
fn unpackPos(w0: u32, w1: u32, bmin: vec3f, bspan: vec3f) -> vec3f {
  let q = vec3f(f32(w0 & 0xffffu), f32(w0 >> 16u), f32(w1 & 0xffffu)) / 65535.;
  return bmin + q * bspan;
}
fn palmSwayPos(vi: u32) -> vec3f {
  let o0 = (a.f0 * a.nv + vi) * 2u;
  let o1 = (a.f1 * a.nv + vi) * 2u;
  let p0 = unpackPos(aFrm[o0], aFrm[o0 + 1u], a.bmin0.xyz, a.bspan0.xyz);
  let p1 = unpackPos(aFrm[o1], aFrm[o1 + 1u], a.bmin1.xyz, a.bspan1.xyz);
  var p = mix(p0, p1, a.frac);
  var s1 = vec4f(0.);
  if ((a.flags & 1u) != 0u) {
    s1 = unpack4x8unorm(aStat[3u * vi + 2u]);
  } else {
    s1 = unpack4x8unorm(aStat[2u * vi + 1u]);
  }
  let sAlong = s1.y;
  let leafT = s1.z;
  let fSeed = s1.w;
  let wEff = a.react.z;
  if (sAlong > .004 && (wEff > .001 || abs(a.react.x) > .0004)) {
    let ph = fSeed * 6.2831853;
    let stiff = .76 + .48 * fract(fSeed * 7.31);
    let bend = pow(sAlong, 1.75) * stiff;
    let wHor = vec3f(s.wind.x, 0., s.wind.z);
    let wDir = wHor / max(length(wHor), 1e-4);
    let wPerp = vec3f(-wDir.z, 0., wDir.x);
    let fClk = a.react.w;
    let fOsc = sin(fClk * (.78 + .38 * fract(fSeed * 3.7)) + ph);
    let fOsc2 = sin(fClk * (1.58 + .62 * fract(fSeed * 11.3)) + ph * 1.9);
    let wPow = pow(wEff, 1.25);
    let dDown = (a.react.x * .135 + a.react.y * .048 * (.5 + .5 * fOsc)) * bend;
    let dPerp = (a.react.y * .038 * fOsc + wPow * .028 * fOsc2) * bend;
    let dUp = -.38 * abs(dDown) + a.react.y * .018 * cos(fClk * .78 + ph) * bend;
    let flut = wPow * .016 * pow(leafT, 1.45) * (.22 + .78 * sAlong) * sin(fClk * 4.4 + ph * 5.3 + sAlong * 8.2);
    p += wDir * dDown + wPerp * (dPerp + flut * .48) + vec3f(0., dUp + flut, 0.);
  }
  return p;
}
fn palmProj(wp: vec3f, pLight: vec3f, palmCtr: vec3f) -> vec4f {
  let toCtr = palmCtr - pLight;
  let dCtr = max(length(toCtr), 0.35);
  let shFwd = toCtr / dCtr;
  let upRef = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(shFwd.y) > 0.92);
  let shRight = normalize(cross(upRef, shFwd));
  let shUp = cross(shFwd, shRight);
  let d = wp - pLight;
  let lx = dot(d, shRight);
  let ly = dot(d, shUp);
  let lz = dot(d, shFwd);
  let tanHalf = clamp(1.08 / max(dCtr, 0.45), 0.12, 2.20);
  let fScale = 1.0 / tanHalf;
  let zn = max(0.06, dCtr - 1.18);
  let zf = dCtr + 7.5;
  return vec4f(lx * fScale, ly * fScale, (lz - zn) * (zf / (zf - zn)), lz);
}
@vertex fn vsRt(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  if ((a.flags & 64u) == 0u) { return vec4f(0., 0., 2., 1.); }
  let wp = palmSwayPos(vi);
  let palmCtr = actS.root.xyz + vec3f(0.0, 0.56, 0.0);
  return palmProj(wp, rt.pos.xyz, palmCtr);
}
@vertex fn vsHead(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  if ((a.flags & 64u) == 0u) { return vec4f(0., 0., 2., 1.); }
  let wp = palmSwayPos(vi);
  let palmCtr = actS.root.xyz + vec3f(0.0, 0.56, 0.0);
  return palmProj(wp, s.head.xyz, palmCtr);
}`;
  const palmShadowMod = device.createShaderModule({ code: PALM_SHADOW });
  const palmRtShadowTex = device.createTexture({ size: [1024, 1024], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const palmRtShadowView = palmRtShadowTex.createView();
  const palmHeadShadowTex = device.createTexture({ size: [1024, 1024], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const palmHeadShadowView = palmHeadShadowTex.createView();
  const palmRtShadowPipe = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: palmShadowMod, entryPoint: 'vsRt' },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 1, depthBiasSlopeScale: 1.5 },
  });
  const palmHeadShadowPipe = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: palmShadowMod, entryPoint: 'vsHead' },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 1, depthBiasSlopeScale: 1.5 },
  });
  {
    const initEnc = device.createCommandEncoder();
    const initPass = initEnc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: flashShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    initPass.end();
    const initPassG = initEnc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: garageShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    initPassG.end();
    const initPassPR = initEnc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: palmRtShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    initPassPR.end();
    const initPassPH = initEnc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: palmHeadShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    initPassPH.end();
    device.queue.submit([initEnc.finish()]);
  }
  const actorMod = device.createShaderModule({ code: ACTOR });
  const actorPipe = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: { module: actorMod },
    fragment: { module: actorMod, targets: [{ format: HDR }, { format: HDR }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    multisample: { count: 4 },
  });
  const pbrSmp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8 });
  const fbAlb = await texture(await createImageBitmap(new ImageData(new Uint8ClampedArray([180, 180, 180, 255]), 1, 1)), true);
  const fbNrm = await texture(await createImageBitmap(new ImageData(new Uint8ClampedArray([128, 128, 255, 255]), 1, 1)), false);
  const fbOrm = await texture(await createImageBitmap(new ImageData(new Uint8ClampedArray([255, 210, 0, 100]), 1, 1)), false);

  const unmountActor = (aid) => {
    const prev = actorMap.get(aid);
    if (!prev) return;
    actorMap.delete(aid);
    try { prev.idxBuf?.destroy(); prev.statBuf?.destroy(); prev.frmBuf?.destroy(); prev.drawBuf?.destroy(); } catch {}
  };

  const mountActor = async (aid, ab, tset = {}, specOverride = null) => {
    const dv = new DataView(ab);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== 'ACT1' && magic !== 'ACT2') { console.warn('Unknown actor bin:', aid, magic); return false; }
    unmountActor(aid);
    const isV2 = magic === 'ACT2';
    const nVerts = dv.getUint32(4, true), nTris = dv.getUint32(8, true), nFrames = dv.getUint32(12, true);
    const fps = dv.getFloat32(16, true), duration = dv.getFloat32(20, true);
    let off = 32;
    const idxBytes = nTris * 3 * 4, idxArr = new Uint32Array(ab, off, nTris * 3); off += idxBytes;
    const statWords = isV2 ? 3 : 2;
    const statBytes = nVerts * statWords * 4, statArr = new Uint32Array(ab, off, nVerts * statWords); off += statBytes;
    const bndArr = new Float32Array(ab, off, nFrames * 6); off += nFrames * 6 * 4;
    const ancArr = new Float32Array(ab, off, nFrames * 16); off += nFrames * 16 * 4;
    const frmArr = new Uint32Array(ab, off, nFrames * nVerts * 2);
    const mkBuf = (src, usage) => { const b = device.createBuffer({ size: src.byteLength, usage: usage | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, src); return b; };
    const idxBuf = mkBuf(idxArr, GPUBufferUsage.INDEX);
    const statBuf = mkBuf(statArr, GPUBufferUsage.STORAGE);
    const frmBuf = mkBuf(frmArr, GPUBufferUsage.STORAGE);
    const albV = tset.albedo ? await texture(tset.albedo, true) : fbAlb;
    const nrmV = tset.normal ? await texture(tset.normal, false) : fbNrm;
    const ormV = tset.orm ? await texture(tset.orm, false) : fbOrm;
    const spec = specOverride ?? bundle?.events?.[aid] ?? {};
    const flags = (isV2 ? 1 : 0) | (tset.albedo ? 2 : 0) | (tset.normal ? 4 : 0) | (tset.orm ? 8 : 0) | (spec.machine ? 16 : 0) | (spec.flying ? 32 : 0) | (spec.foliage ? 64 : 0) | (spec.neon ? 128 : 0) | (spec.awning ? 256 : 0) | (spec.garage ? 512 : 0) | (spec.courier ? 1024 : 0);
    const drawBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const makeActorBind = (frmBufB) => device.createBindGroup({
      layout: actorPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sbuf } },
        { binding: 1, resource: { buffer: drawBuf } },
        { binding: 2, resource: { buffer: statBuf } },
        { binding: 3, resource: { buffer: frmBuf } },
        { binding: 4, resource: linear },
        { binding: 5, resource: views[3] },
        { binding: 6, resource: albV },
        { binding: 7, resource: nrmV },
        { binding: 8, resource: ormV },
        { binding: 9, resource: pbrSmp },
        { binding: 10, resource: gbufView },
        { binding: 11, resource: { buffer: rtEngine.rtBuf } },
        { binding: 12, resource: flashShadowView },
        { binding: 13, resource: flashShadowCmp },
        { binding: 14, resource: garageShadowView },
        { binding: 15, resource: { buffer: actSceneBuf } },
        { binding: 16, resource: { buffer: frmBufB } },
      ],
    });
    const aBind = makeActorBind(frmBuf);
    const shBind = device.createBindGroup({
      layout: flashShadowPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sbuf } },
        { binding: 1, resource: { buffer: drawBuf } },
        { binding: 2, resource: { buffer: statBuf } },
        { binding: 3, resource: { buffer: frmBuf } },
      ],
    });
    const garShBind = device.createBindGroup({
      layout: garageShadowPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: drawBuf } },
        { binding: 1, resource: { buffer: statBuf } },
        { binding: 2, resource: { buffer: frmBuf } },
        { binding: 3, resource: { buffer: actSceneBuf } },
      ],
    });
    const palmRtShBind = (flags & 64) ? device.createBindGroup({
      layout: palmRtShadowPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sbuf } },
        { binding: 1, resource: { buffer: drawBuf } },
        { binding: 2, resource: { buffer: statBuf } },
        { binding: 3, resource: { buffer: frmBuf } },
        { binding: 4, resource: { buffer: actSceneBuf } },
        { binding: 5, resource: { buffer: rtEngine.rtBuf } },
      ],
    }) : null;
    const palmHeadShBind = (flags & 64) ? device.createBindGroup({
      layout: palmHeadShadowPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sbuf } },
        { binding: 1, resource: { buffer: drawBuf } },
        { binding: 2, resource: { buffer: statBuf } },
        { binding: 3, resource: { buffer: frmBuf } },
        { binding: 4, resource: { buffer: actSceneBuf } },
      ],
    }) : null;
    actorMap.set(aid, { nVerts, nTris, nFrames, fps, duration, flags, bounds: bndArr, anchors: ancArr, idxBuf, statBuf, frmBuf, drawBuf, bind: aBind, makeActorBind, blendTargetId: null, shBind, garShBind, palmRtShBind, palmHeadShBind, spec });
    rebindBlendPairs();
    return true;
  };

  // Wire same-topology calm <-> hasty Aunt GPU cross-fade pairs automatically once both actors are mounted!
  const BLEND_PAIRS = {
    aunt_seedance_hybrid: 'aunt_swing_brisk',
    aunt_seedance_return: 'aunt_swing_brisk_return',
  };
  function rebindBlendPairs() {
    for (const [srcId, dstId] of Object.entries(BLEND_PAIRS)) {
      const recA = actorMap.get(srcId);
      const recB = actorMap.get(dstId);
      if (recA && recB && recA.nVerts === recB.nVerts && recA.blendTargetId !== dstId) {
        recA.bind = recA.makeActorBind(recB.frmBuf);
        recA.blendTargetId = dstId;
      }
    }
  }

  if (images.actors && Object.keys(images.actors).length) {
    for (const [aid, ab] of Object.entries(images.actors)) {
      await mountActor(aid, ab, images.actorTex?.[aid] ?? {}, bundle?.events?.[aid] ?? {});
    }
  }
  // Critically-damped spring state for live overlapping-event reactions, live wind-coupled foliage & snow accumulation
  const actReact = { yaw: 0, yawV: 0, pitch: 0, pitchV: 0, wind: 0, lastT: null };
  const palmWind = { lean: 0, leanV: 0, eddy: 0, eddyV: 0, phase: 0, lastT: null };
  const puddleClk = { t: 0, lastT: null };
  const hoodSnowParam = new URLSearchParams(globalThis.location?.search ?? '').get('hoodsnow');
  const hoodSnowFixed = hoodSnowParam !== null && Number.isFinite(Number(hoodSnowParam)) ? Math.min(1, Math.max(0, Number(hoodSnowParam))) : null;
  let hoodSnowAccum = hoodSnowFixed ?? 0.58;  // realistic winter baseline on initial stream join; evolves dynamically with snowfall + wind!
  let lastSnowClock = null;
  // Persistent physically-infilled snow footprints (each print stamps under a boot and slowly fills via live snowfall + wind drift!)
  const snowPrints = []; // { key, x, z, yaw, side, seed, depthScale, press, fill }
  let lastPrintClock = null;
  let lastActorRoot = null;
  // Seed default road-plane anchor from the first actor's mid-street footstep so footprints lock to 0.00 px even before she walks!
  for (const rec of actorMap.values()) {
    const fsteps = rec.spec?.footsteps;
    if (fsteps?.length) {
      const m = fsteps[Math.floor(fsteps.length * 0.5)];
      lastActorRoot = [m.x, m.y ?? -4.45, m.z];
      break;
    }
  }
  const hash01 = (n) => {
    const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
    return x - Math.floor(x);
  };
  const smoothstep01 = (a, b, x) => {
    const t = Math.min(1, Math.max(0, (x - a) / Math.max(1e-5, b - a)));
    return t * t * (3 - 2 * t);
  };
  const makePrintFromStep = (key, st, idx, fill, press) => {
    const sy = Math.sin(st.yaw), cy = Math.cos(st.yaw);
    const seed = hash01(idx * 17.3 + st.x * 3.1 + st.z * 5.7);
    const side = st.side === 'L' ? -1 : 1;
    const depthScale = 0.88 + 0.24 * hash01(idx * 29.7 + 4.2);
    if (st.exact_sole) {
      // Boot anchor & optical turnout yaw already reflect true world sole tread — keep 1:1 registration with zero jitter.
      return {
        key,
        x: st.x + sy * 0.045,
        z: st.z + cy * 0.045,
        yaw: st.yaw,
        side, seed, depthScale, press, fill,
      };
    }
    // Exact bone-planted boot sole center (+0.055 m forward from ankle joint) with true alternating L/R gait separation!
    // Note: in right-handed camera XZ (+X right, +Z forward), left of walking dir (sy, cy) is (+cy, -sy) -> -side widens L/R naturally.
    const latSpread = -side * 0.032 + 0.016 * (hash01(idx * 41.9 + 1.3) - 0.5);
    const yawJitter = (hash01(idx * 53.1 + 7.4) - 0.5) * 0.16;
    return {
      key,
      x: st.x + sy * 0.055 + cy * latSpread,
      z: st.z + cy * 0.055 - sy * latSpread,
      yaw: st.yaw + yawJitter,
      side, seed, depthScale, press, fill,
    };
  };
  // The cables: swung on the processor (a few dozen points each), drawn as ribbons into their own picture.
  const windAt = (x, y, z) => {
    const [X, Y, Z] = wdim, i = Math.min(X - 1, Math.max(0, Math.floor((x - worg[0]) / wext[0] * X))), j = Math.min(Y - 1, Math.max(0, Math.floor((y - worg[1]) / wext[1] * Y))), k = Math.min(Z - 1, Math.max(0, Math.floor((z - worg[2]) / wext[2] * Z)));
    const o = 4 * (i + X * (j + Y * k)), g = wpix[o + 3] / 255;
    return g > 0.99 ? [wdir[0], 0, wdir[2], 0.1] : [(wpix[o] / 255 - 0.5) * 4, (wpix[o + 1] / 255 - 0.5) * 4, (wpix[o + 2] / 255 - 0.5) * 4, g];   // a point the depth read put inside a wall: the open-air wind
  };
  const cables = air && bundle?.cables?.spans?.length && images.cables ? createCables(bundle.cables, windAt) : null, CN = bundle?.cables?.points ?? 0;
  const cableModule = device.createShaderModule({ code: CABLE }), overAll = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
  const cablePipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: cableModule, buffers: [{ arrayStride: 36, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }, { shaderLocation: 1, offset: 8, format: 'float32x3' }, { shaderLocation: 2, offset: 20, format: 'float32x4' }] }] },
    fragment: { module: cableModule, targets: [{ format: HDR, blend: overAll }, { format: HDR, blend: overAll }] } });
  const stripBind = device.createBindGroup({ layout: cablePipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: linear }, { binding: 1, resource: await texture(images.cables ?? await createImageBitmap(new ImageData(1, 1)), false) }] });
  const cverts = new Float32Array((cables ? cables.spans.length * (CN - 1) * 6 : 1) * 9), cvbuf = device.createBuffer({ size: cverts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  // Ribbons for this frame: each point of each cable goes through the camera to the canvas, and the strip is stretched
  // along them, as wide on the canvas as it was in the plate. Where the canvas is smaller than the plate the strip is
  // read from a smaller copy (lod), so a thin cable is averaged, not skipped.
  const beamJS = (vx, vy, vz, fx, fz) => {
    const fw = vx * fx + vz * fz;
    if (fw <= 0.02) return 0;
    const az = Math.atan2(vx * fz - vz * fx, fw) * 57.2957795, el = Math.atan2(vy, fw) * 57.2957795;
    const t = Math.min(1, Math.max(0, (el + 0.6 + 1.5) / 2.0)), below = 1 - t * t * (3 - 2 * t);
    const hot = Math.exp(-(((el + 2.5) / 4) ** 2) - ((az / 18) ** 2));
    const fore = 0.22 * Math.exp(-(((el + 2.5) / 14) ** 2) - ((az / 38) ** 2));
    return 0.05 * Math.exp(-((el / 25) ** 2) - ((az / 45) ** 2)) + below * (hot + fore);
  };
  const ribbons = (u) => {
    const [w, h] = u.res, ar = w / h, iar = plateW / plateH, fit = ar > iar ? [1, ar / iar] : [iar / ar, 1], scale = w * fit[0] / bundle.cables.plate_width_px;
    const [AW, AH] = bundle.cables.strips.size, lod = Math.max(0, Math.log2((bundle.cables.strips.per_plate_px ?? 1) / scale));
    const hI = sdata[63], hx = sdata[60], hy = sdata[61], hz = sdata[62], fx = sdata[64], fz = sdata[66];
    const kHr = sdata[68], kHg = sdata[69], kHb = sdata[70], sig = air?.fog_sigma ?? 0.03;
    let o = 0; const px = new Float32Array(CN * 2), hAdd = new Float32Array(CN * 3);
    for (const s of cables.spans) {
      const sp = s.spec, st = sp.strip, half = st.half_width_px * scale;
      for (let i = 0; i < CN; i++) { const x = s.pos[3 * i], y = s.pos[3 * i + 1], z = Math.max(0.5, s.pos[3 * i + 2]); px[2 * i] = ((air.fx * x / z) * fit[0] + 0.5) * w; px[2 * i + 1] = ((-air.fy * y / z) * fit[1] + 0.5) * h; }
      if (hI > 0.001) {
        for (let i = 0; i < CN; i++) {
          const x = s.pos[3 * i], y = s.pos[3 * i + 1], z = s.pos[3 * i + 2];
          const a0 = Math.max(0, i - 1), b0 = Math.min(CN - 1, i + 1);
          let tx = s.pos[3 * b0] - s.pos[3 * a0], ty = s.pos[3 * b0 + 1] - s.pos[3 * a0 + 1], tz = s.pos[3 * b0 + 2] - s.pos[3 * a0 + 2];
          const tn = Math.hypot(tx, ty, tz) || 1; tx /= tn; ty /= tn; tz /= tn;
          const dx = x - hx, dy = y - hy, dz = z - hz, r = Math.hypot(dx, dy, dz) || 1;
          const vx = dx / r, vy = dy / r, vz = dz / r;
          const sh = beamJS(vx, vy, vz, fx, fz);
          const eDir = sh * Math.exp(-sig * r) / (r * r + 0.25);
          // Upward snow-road bounce from the dipped beam illuminating the snowy street below this cable point.
          const ry = ground - hy, rRoad = Math.hypot(dx, ry, dz) || 1;
          const shRoad = beamJS(dx / rRoad, ry / rRoad, dz / rRoad, fx, fz);
          const hAbove = Math.max(1.0, y - ground);
          const bounce = shRoad * Math.exp(-sig * (rRoad + hAbove)) / ((rRoad * rRoad + 0.25) * (1 + 0.18 * hAbove * hAbove));
          // Kajiya-Kay cylinder shading along the cable's live wind-swayed 3D tangent T.
          const lx = -vx, ly = -vy, lz = -vz;
          const pn = Math.hypot(x, y, z) || 1, vex = -x / pn, vey = -y / pn, vez = -z / pn;
          const tdl = tx * lx + ty * ly + tz * lz, sinTL = Math.sqrt(Math.max(0, 1 - tdl * tdl));
          let hvx = lx + vex, hvy = ly + vey, hvz = lz + vez; const hvn = Math.hypot(hvx, hvy, hvz) || 1; hvx /= hvn; hvy /= hvn; hvz /= hvn;
          const tdh = tx * hvx + ty * hvy + tz * hvz, sinTH = Math.sqrt(Math.max(0, 1 - tdh * tdh));
          const vdh = Math.max(0, vex * hvx + vey * hvy + vez * hvz), fres = 0.04 + 0.96 * ((1 - vdh) ** 5);
          const spec = eDir * sinTL * ((26.0 * (sinTH ** 22) * (0.45 + 3.5 * fres)) + 2.8 * (sinTH ** 5)) + 0.34 * bounce * (0.5 + 0.5 * sinTL);
          const diffBase = 0.85 * eDir * sinTL + 0.55 * bounce;
          hAdd[3 * i] = hI * kHr * (spec + diffBase * sp.base[i][0] / 0.14);
          hAdd[3 * i + 1] = hI * kHg * (spec + diffBase * sp.base[i][1] / 0.14);
          hAdd[3 * i + 2] = hI * kHb * (spec + diffBase * sp.base[i][2] / 0.14);
        }
      } else hAdd.fill(0);
      const side = (i) => { const a0 = Math.max(0, i - 1), b0 = Math.min(CN - 1, i + 1), tx = px[2 * b0] - px[2 * a0], ty = px[2 * b0 + 1] - px[2 * a0 + 1], n = Math.hypot(tx, ty) || 1; return [-ty / n, tx / n]; };
      const put = (i, sgn) => {
        const n = side(i), X = px[2 * i] + n[0] * half * sgn, Y = px[2 * i + 1] + n[1] * half * sgn;
        cverts[o++] = X / w * 2 - 1; cverts[o++] = 1 - Y / h * 2;
        cverts[o++] = (0.5 + i / (CN - 1) * (st.len - 1)) / AW; cverts[o++] = (st.y0 + 0.5 + (sgn * 0.5 + 0.5) * (st.rows - 1)) / AH; cverts[o++] = s.pos[3 * i + 2];
        for (let c = 0; c < 3; c++) cverts[o++] = sp.base[i][c] + sp.wall[i][c] * u.wallI + sp.far[i][c] * u.farI + hAdd[3 * i + c];
        cverts[o++] = lod;
      };
      for (let i = 0; i < CN - 1; i++) { put(i, -1); put(i, 1); put(i + 1, -1); put(i + 1, -1); put(i, 1); put(i + 1, 1); }
    }
    device.queue.writeBuffer(cvbuf, 0, cverts);
  };
  const fixView = await texture(images.fix ?? await createImageBitmap(new ImageData(1, 1)), false);
  const alleyView = await texture(images.alley ?? await createImageBitmap(new ImageData(1, 1)), false);
  const washAtlasView = await texture(images.washAtlas ?? await createImageBitmap(new ImageData(1, 1)), false);
  const washMaskView = await texture(images.washMask ?? await createImageBitmap(new ImageData(1, 1)), false);
  const puddleMaskView = await texture(images.puddleMask ?? await createImageBitmap(new ImageData(1, 1)), false);
  const washBuf = device.createBuffer({ size: 400, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const washF32 = new Float32Array(100);
  device.queue.writeBuffer(washBuf, 0, washF32);

  // Persistent world-space wet tire track compute system + 26-part articulated Guided Carrier Vehicle (02A Night Laundry)
  const hasWetCarrierScene = !!bundle?.events?.alley_courier;
  const WET_W = hasWetCarrierScene ? 1024 : 4;
  const WET_H = hasWetCarrierScene ? 2048 : 4;
  const wetTex = [0, 1].map(() => device.createTexture({
    size: [WET_W, WET_H],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
  }));
  const wetViews = wetTex.map((t) => t.createView());
  const wetUBuf = device.createBuffer({ size: 368, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const wetUF32 = new Float32Array(92);
  device.queue.writeBuffer(wetUBuf, 0, wetUF32);
  const wetCsBuf = device.createBuffer({ size: 800, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const wetCsF32 = new Float32Array(200);
  const wetTrackPipe = hasWetCarrierScene
    ? await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: WET_TRACK_CS_WGSL }) },
      })
    : null;
  const wetCsBinds = wetTrackPipe
    ? [0, 1].map((srcI) => device.createBindGroup({
        layout: wetTrackPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: wetViews[srcI] },
          { binding: 1, resource: wetViews[1 - srcI] },
          { binding: 2, resource: { buffer: wetCsBuf } },
        ],
      }))
    : [null, null];
  const REFL_W = hasWetCarrierScene ? 960 : 4;
  const REFL_H = hasWetCarrierScene ? 540 : 4;
  const carrierReflTex = device.createTexture({
    size: [REFL_W, REFL_H],
    format: HDR,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const carrierReflView = carrierReflTex.createView();
  const carrierReflDepth = hasWetCarrierScene
    ? device.createTexture({ size: [REFL_W, REFL_H], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT })
    : null;
  const carrierReflDepthView = carrierReflDepth ? carrierReflDepth.createView() : null;
  let carrierReflClean = false;
  const wetTrackBinds = [0, 1].map((i) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(3),
    entries: [
      { binding: 0, resource: wetViews[i] },
      { binding: 1, resource: { buffer: wetUBuf } },
      { binding: 2, resource: carrierReflView },
    ],
  }));
  let wetIdx = 0, wetEvapAccum = 0, wetNeedsClear = true, wetLastT = null;
  const clearWetTracks = () => { wetNeedsClear = true; };

  // Articulated 26-part HMESH001 MARSO-PBR Guided Carrier render pipeline + 3D planar puddle mirror reflection pipeline!
  const carrierMod = hasWetCarrierScene ? device.createShaderModule({ code: CARRIER_WGSL }) : null;
  const carrierVBufLayout = [{
    arrayStride: 48,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
      { shaderLocation: 3, offset: 32, format: 'float32x4' },
    ],
  }];
  const carrierPipe = hasWetCarrierScene
    ? await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: carrierMod, entryPoint: 'vs', buffers: carrierVBufLayout },
        fragment: { module: carrierMod, entryPoint: 'fs', targets: [{ format: HDR }, { format: HDR }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
        multisample: { count: 4 },
      })
    : null;
  const carrierReflPipe = hasWetCarrierScene
    ? await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: carrierMod, entryPoint: 'vsRefl', buffers: carrierVBufLayout },
        fragment: { module: carrierMod, entryPoint: 'fsRefl', targets: [{ format: HDR }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
      })
    : null;
  const carrierCfgBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const carrierCfgF32 = new Float32Array(32);
  const carrierPartBuf = device.createBuffer({ size: 26 * 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const carrierSmp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8, addressModeU: 'repeat', addressModeV: 'repeat' });
  const makeCarFallbackTex = (rgba, isSrgb = false) => {
    const t = device.createTexture({ size: [1, 1, 8], format: isSrgb ? 'rgba8unorm-srgb' : 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const buf = new Uint8Array(8 * 4);
    for (let i = 0; i < 8; i++) buf.set(rgba, i * 4);
    device.queue.writeTexture({ texture: t }, buf, { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 8]);
    return t;
  };
  let carrierAlbTex = makeCarFallbackTex([46, 48, 52, 255], true);
  let carrierNrmTex = makeCarFallbackTex([128, 128, 255, 255], false);
  let carrierOrmTex = makeCarFallbackTex([240, 96, 8, 255], false);
  const rebuildCarrierBind = () => (carrierPipe
    ? device.createBindGroup({
        layout: carrierPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: sbuf } },
          { binding: 1, resource: { buffer: carrierCfgBuf } },
          { binding: 2, resource: { buffer: carrierPartBuf } },
          { binding: 3, resource: carrierSmp },
          { binding: 4, resource: carrierAlbTex.createView({ dimension: '2d-array' }) },
          { binding: 5, resource: carrierNrmTex.createView({ dimension: '2d-array' }) },
          { binding: 6, resource: carrierOrmTex.createView({ dimension: '2d-array' }) },
        ],
      })
    : null);
  const rebuildCarrierReflBind = () => (carrierReflPipe
    ? device.createBindGroup({
        layout: carrierReflPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: sbuf } },
          { binding: 1, resource: { buffer: carrierCfgBuf } },
          { binding: 2, resource: { buffer: carrierPartBuf } },
          { binding: 3, resource: carrierSmp },
          { binding: 4, resource: carrierAlbTex.createView({ dimension: '2d-array' }) },
          { binding: 5, resource: carrierNrmTex.createView({ dimension: '2d-array' }) },
          { binding: 6, resource: carrierOrmTex.createView({ dimension: '2d-array' }) },
        ],
      })
    : null);
  let carrierBind = rebuildCarrierBind();
  let carrierReflBind = rebuildCarrierReflBind();
  const mountCarrierPbr = (albBmp, nrmBmp, ormBmp) => {
    if (!carrierPipe || !albBmp || !nrmBmp || !ormBmp) return false;
    // Slice 4x2 Quixel Megascans atlas into an 8-layer texture_2d_array with independent per-layer hardware mipmaps
    // (0.000 cross-tile mip bleeding at every distance, seamless repeat UVs, 8x anisotropy!)
    const uploadCarTexArray = (bmp, isSrgb) => {
      const fmt = isSrgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
      const tw = Math.max(1, Math.floor(bmp.width / 4));
      const th = Math.max(1, Math.floor(bmp.height / 2));
      const mips = Math.floor(Math.log2(Math.max(tw, th))) + 1;
      const t = device.createTexture({
        size: [tw, th, 8],
        format: fmt,
        mipLevelCount: mips,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      for (let row = 0; row < 2; row++) {
        for (let col = 0; col < 4; col++) {
          const layer = row * 4 + col;
          device.queue.copyExternalImageToTexture(
            { source: bmp, origin: [col * tw, row * th] },
            { texture: t, origin: [0, 0, layer] },
            [tw, th, 1]
          );
        }
      }
      const enc = device.createCommandEncoder(), pipe = mipPipe(fmt);
      for (let layer = 0; layer < 8; layer++) {
        for (let l = 1; l < mips; l++) {
          const dstView = t.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: l, mipLevelCount: 1 });
          const srcView = t.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: l - 1, mipLevelCount: 1 });
          const pass = enc.beginRenderPass({ colorAttachments: [{ view: dstView, loadOp: 'clear', storeOp: 'store' }] });
          pass.setPipeline(pipe);
          pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: linear }, { binding: 1, resource: srcView }] }));
          pass.draw(3); pass.end();
        }
      }
      device.queue.submit([enc.finish()]);
      return t;
    };
    const tA = uploadCarTexArray(albBmp, true), tN = uploadCarTexArray(nrmBmp, false), tO = uploadCarTexArray(ormBmp, false);
    try { carrierAlbTex.destroy(); carrierNrmTex.destroy(); carrierOrmTex.destroy(); } catch {}
    carrierAlbTex = tA; carrierNrmTex = tN; carrierOrmTex = tO;
    carrierBind = rebuildCarrierBind();
    carrierReflBind = rebuildCarrierReflBind();
    return true;
  };

  // 3D Ballistic Puddle Splash Droplet pipeline (shares 4x MSAA actor pass, depth-tested against carrier & scene!)
  const splashDropBuf = device.createBuffer({ size: 96 * 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const splashPipe = hasWetCarrierScene
    ? await device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module: device.createShaderModule({ code: SPLASH_WGSL }) },
        fragment: {
          module: device.createShaderModule({ code: SPLASH_WGSL }),
          targets: [
            { format: HDR, blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } },
            { format: HDR, blend: { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } } },
          ],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
        multisample: { count: 4 },
      })
    : null;
  const splashBind = splashPipe
    ? device.createBindGroup({
        layout: splashPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: sbuf } },
          { binding: 1, resource: { buffer: carrierCfgBuf } },
          { binding: 2, resource: { buffer: splashDropBuf } },
        ],
      })
    : null;
  let carrierMesh = null;
  const mountCarrierHmesh = (ab) => {
    if (!carrierPipe || !ab || ab.byteLength < 16) return false;
    const dv = new DataView(ab);
    let magic = '';
    for (let i = 0; i < 8; i++) magic += String.fromCharCode(dv.getUint8(i));
    if (magic !== 'HMESH001') { console.warn('Unknown carrier hmesh magic:', magic); return false; }
    const nv = dv.getUint32(8, true);
    const nt = dv.getUint32(12, true);
    const vBytes = nv * 48;
    const iBytes = nt * 12;
    const vb = device.createBuffer({ size: vBytes, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const ib = device.createBuffer({ size: iBytes, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(vb, 0, new Uint8Array(ab, 16, vBytes));
    device.queue.writeBuffer(ib, 0, new Uint8Array(ab, 16 + vBytes, iBytes));
    try { carrierMesh?.vb?.destroy(); carrierMesh?.ib?.destroy(); } catch {}
    carrierMesh = { vb, ib, nIdx: nt * 3, nVerts: nv, nTris: nt };
    return true;
  };
  let rainPipe = null, rainBind = null, nsSmoke = null;
  if (air && bundle?.forest) {
    const rainMod = device.createShaderModule({ code: RAIN });
    rainPipe = await device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: rainMod },
      fragment: { module: rainMod, targets: [{ format: HDR, blend: overAll }] },
      primitive: { topology: 'triangle-strip' },
    });
    rainBind = device.createBindGroup({
      layout: rainPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sbuf } },
        { binding: 1, resource: linear },
        { binding: 2, resource: views[3] },
        { binding: 3, resource: views[0] },
        { binding: 4, resource: windView },
        { binding: 5, resource: { buffer: washBuf } },
      ],
    });
    nsSmoke = await createNavierStokesSmoke(device, {
      linear, sbuf, depthView: views[3], baseView: views[0], windView, forestCfg: bundle.forest,
    });
  }
  let scene = null, sceneView = null, camBinds = [null, null], presentBinds = [null, null], cableTex = null, cableView = null, cableBind = null, cableZTex = null, cableZView = null, rtBind = null;
  let actorTex = null, actorView = null, actorZTex = null, actorZView = null, actorDepthTex = null, actorDepthView = null;
  let actorMsaaTex = null, actorMsaaView = null, actorZMsaaTex = null, actorZMsaaView = null;
  let cableTexClean = false, actorTexClean = false;
  let glareD = [], glareDV = [], glareU = [], glareUV = [], glareDownBinds = [], glareUpBinds = [];
  let histTex = [null, null], histView = [null, null], histIdx = 0, histReady = false, lastHistT = null;
  const target = (w, h) => {
    if (scene && scene.width === w && scene.height === h) return;
    cableTexClean = false; actorTexClean = false;
    scene?.destroy(); scene = device.createTexture({ format: HDR, size: [w, h], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    sceneView = scene.createView();
    cableTex?.destroy(); cableTex = device.createTexture({ format: HDR, size: [w, h], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    cableZTex?.destroy(); cableZTex = device.createTexture({ format: HDR, size: [w, h], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    actorTex?.destroy(); actorTex = device.createTexture({ format: HDR, size: [w, h], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    actorZTex?.destroy(); actorZTex = device.createTexture({ format: HDR, size: [w, h], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    actorMsaaTex?.destroy(); actorMsaaTex = device.createTexture({ format: HDR, size: [w, h], sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    actorZMsaaTex?.destroy(); actorZMsaaTex = device.createTexture({ format: HDR, size: [w, h], sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    actorDepthTex?.destroy(); actorDepthTex = device.createTexture({ format: 'depth24plus', size: [w, h], sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    cableView = cableTex.createView(); cableZView = cableZTex.createView();
    actorView = actorTex.createView(); actorZView = actorZTex.createView();
    actorMsaaView = actorMsaaTex.createView(); actorZMsaaView = actorZMsaaTex.createView(); actorDepthView = actorDepthTex.createView();
    // 5-level half-res multi-scale optical veiling glare pyramid (W/2..W/32)
    for (const t of glareD) t?.destroy();
    for (const t of glareU) t?.destroy();
    glareD = []; glareDV = []; glareU = []; glareUV = []; glareDownBinds = []; glareUpBinds = [];
    const dims = [];
    let mw = w, mh = h;
    for (let i = 0; i < 5; i++) {
      const sw = mw, sh = mh;
      mw = Math.max(2, mw >> 1); mh = Math.max(2, mh >> 1);
      dims.push([mw, mh, sw, sh]);
      const td = device.createTexture({ format: HDR, size: [mw, mh], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      glareD.push(td); glareDV.push(td.createView());
      if (i < 4) {
        const tu = device.createTexture({ format: HDR, size: [mw, mh], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
        glareU.push(tu); glareUV.push(tu.createView());
      }
    }
    const glareKnee = (camCfg.night_cmos ?? 0) > 0.1 ? 0.58 : 0.65;
    for (let i = 0; i < 5; i++) {
      const [, , sw, sh] = dims[i];
      device.queue.writeBuffer(glareDownUbufs[i], 0, new Float32Array([1 / sw, 1 / sh, i, glareKnee]));
      glareDownBinds.push(device.createBindGroup({
        layout: glareDownPipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: glareDownUbufs[i] } }, { binding: 1, resource: linear }, { binding: 2, resource: i === 0 ? sceneView : glareDV[i - 1] }],
      }));
    }
    const upWeights = [0.65, 0.72, 0.78, 0.85];
    for (let i = 3; i >= 0; i--) {
      const [lw, lh] = dims[i + 1];
      device.queue.writeBuffer(glareUpUbufs[i], 0, new Float32Array([1 / lw, 1 / lh, upWeights[i], 0]));
      glareUpBinds[i] = device.createBindGroup({
        layout: glareUpPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: glareUpUbufs[i] } },
          { binding: 1, resource: linear },
          { binding: 2, resource: i === 3 ? glareDV[4] : glareUV[i + 1] },
          { binding: 3, resource: glareDV[i] },
        ],
      });
    }
    // Ping-pong sensor history textures (rgba8unorm: RGB = sRGB sensor output, A = clean luma gate)
    for (let i = 0; i < 2; i++) {
      histTex[i]?.destroy();
      histTex[i] = device.createTexture({ format: 'rgba8unorm', size: [w, h], usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      histView[i] = histTex[i].createView();
    }
    histIdx = 0; histReady = false; lastHistT = null;
    cableBind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(1),
      entries: [
        { binding: 0, resource: cableView }, { binding: 1, resource: fixView },
        { binding: 2, resource: cableZView }, { binding: 3, resource: gbufView },
        { binding: 4, resource: actorView }, { binding: 5, resource: actorZView },
        { binding: 6, resource: { buffer: actSceneBuf } }, { binding: 7, resource: alleyView },
        { binding: 8, resource: washAtlasView }, { binding: 9, resource: washMaskView },
        { binding: 10, resource: { buffer: washBuf } }, { binding: 11, resource: puddleMaskView },
        { binding: 12, resource: garageShadowView }, { binding: 13, resource: flashShadowCmp },
        { binding: 14, resource: palmRtShadowView }, { binding: 15, resource: palmHeadShadowView },
      ],
    });
    if (snowPipe) {
      snowBind = device.createBindGroup({
        layout: snowPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: sbuf } }, { binding: 1, resource: linear },
          ...views.slice(0, 4).map((v, i) => ({ binding: 2 + i, resource: v })),
          { binding: 6, resource: windView }, { binding: 7, resource: { buffer: pbuf } },
          { binding: 8, resource: { buffer: visBuf } }, { binding: 9, resource: actorZView },
          { binding: 10, resource: { buffer: actSceneBuf } },
        ],
      });
    }
    for (let i = 0; i < 2; i++) {
      camBinds[i] = device.createBindGroup({
        layout: camPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: ubuf } },
          { binding: 1, resource: sceneView },
          { binding: 2, resource: linear },
          { binding: 3, resource: glareUV[0] },
          { binding: 4, resource: glareDV[4] },
          { binding: 5, resource: histView[1 - i] },
        ],
      });
      presentBinds[i] = device.createBindGroup({
        layout: presentPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: ubuf } },
          { binding: 1, resource: linear },
          { binding: 2, resource: histView[i] },
        ],
      });
    }
    rtBind = rtEngine.resize(w, h, pipeline.getBindGroupLayout(2));
    nsSmoke?.resize(cableZView);
  };
  target(Math.max(1, canvas.width), Math.max(1, canvas.height));

  const ctx = canvas.getContext('webgpu');
  if (!ctx) throw new Error('WebGPU: the canvas gave no context');
  ctx.configure({ device, format, alphaMode: 'opaque', colorSpace: 'srgb' });
  await device.queue.onSubmittedWorkDone();
  for (let i = 0; i < 2; i++) { const e = await device.popErrorScope(); if (e) throw new Error('WebGPU: ' + e.message); }

  return {
    // u: { res: [w, h], t, wallI, farI, path, exposure, frame, split, noise, snow, fog, evI, evK, evGrid, air: { offset, clock, wind, shutter } }
    draw(u) {
      udata.set([u.res[0], u.res[1]], 0);
      udata.set([u.t, u.wallI, u.farI, u.path, u.exposure, u.frame, u.split, u.noise, u.snow, u.fog, u.evI, u.evK, u.evGrid[0], u.evGrid[1]], 4);
      udata[28] = u.sat ?? (camCfg.sat ?? 1.0);
      udata[29] = u.iso ?? (camCfg.iso ?? 1.0);
      udata[31] = u.alleyI ?? 1.0;
      udata.set([u.chroma ?? 1.0, u.rowNoise ?? 1.0, u.pedestal ?? 1.0, u.sharp ?? 0.0], 32);
      const hasNeonActor = [...actorMap.values()].some((r) => !!r.spec?.neon);
      let neonRedSpill = 0, neonBlueSpill = 0, neonExtraGain = 0;
      if (hasNeonActor) {
        const nm = u.neonMode ?? 'auto';
        // Independent electrical fixture: dimming or turning off the 24HR lightbox (u.farI) never kills the OPEN neon sign!
        const baseOn = nm === 'off' ? 0 : 1.0;
        const tN = u.t;
        // Subtle aging neon ballast ripple (120 Hz mains integrates flat over 1/30 s shutter; no artificial 6 Hz wobble)
        const hum = 0.992 + 0.008 * Math.sin(tN * 23.1) * Math.sin(tN * 7.3);
        let pO = baseOn * hum, pP = baseOn * hum, pE = baseOn * hum, pN = baseOn * hum, pB = baseOn * hum;
        if (nm === 'flicker' || (nm === 'auto' && baseOn > 0.2)) {
          // Authentic aging neon 'E' tube occasionally stutters (dramatic in 'flicker', subtle & rare in 'auto')
          const w1 = Math.sin(tN * 17.3) * Math.sin(tN * 43.1 + 1.2);
          const w2 = Math.sin(tN * 3.1 + 0.7);
          if (nm === 'flicker') {
            pE = baseOn * (w2 > 0.15 ? (w1 > 0.1 ? 0.95 : 0.06) : (w1 > 0.45 ? 0.75 : 0.03));
            pN = baseOn * (0.90 + 0.10 * Math.sin(tN * 29.0));
          } else {
            // Very subtle organic ballast flutter during auto stream
            pE = baseOn * (w2 > 0.88 && w1 < -0.35 ? 0.28 : hum);
          }
        } else if (nm === 'buzz') {
          // Failing transformer buzz: 'E' dead/sparking, 'O' & blue border stuttering erratically
          const st1 = Math.sin(tN * 23.7) * Math.cos(tN * 53.3);
          const st2 = Math.sin(tN * 11.9 + 2.1);
          pO = baseOn * (st2 > -0.2 ? 0.92 : 0.18);
          pP = baseOn * (0.88 + 0.12 * Math.sin(tN * 31.1));
          pE = baseOn * (st1 > 0.55 ? 0.85 : 0.02);
          pN = baseOn * (st2 > 0.35 ? 0.95 : 0.32);
          pB = baseOn * (Math.sin(tN * 19.4) > -0.45 ? 0.94 : 0.22);
        }
        neonRedSpill = (pO + pP + pE + pN) * 0.25;
        neonBlueSpill = pB;
        // Drive live 3D red/blue area-light spill whenever neon power exceeds baked farI (e.g., Blackout + Neon ON/Flicker/Buzz!)
        neonExtraGain = Math.max(0, Math.max(neonRedSpill, neonBlueSpill) - (u.farI ?? 0) * 0.85) * 1.35 + (nm === 'flicker' || nm === 'buzz' ? 0.35 : 0);
        // Stash per-tube powers on draw closure for actor loop below
        u._neon = [pO, pP, pE, pN, pB, neonRedSpill, neonBlueSpill];
      }
      target(u.res[0], u.res[1]);
      const dtHist = lastHistT === null ? 99 : Math.abs(u.t - lastHistT);
      if (dtHist > 0.5) histReady = false;
      lastHistT = u.t;
      const glareGain = u.glare ?? 0.0;
      udata.set([u.comp ?? 0.0, neonRedSpill, neonBlueSpill, neonExtraGain], 36);
      udata.set([u.mtfBlur ?? 0.0, glareGain, u.tempNoise ?? 0.0, u.sub420 ?? 0.0], 40);
      udata.set([u.veilLift ?? 0.0, histReady ? 1.0 : 0.0, u.caStr ?? 1.0, 0.0], 44);
      udata.set([u.aeGain ?? 1.0, u.shakeX ?? 0.0, u.shakeY ?? 0.0, u.barrelK ?? 0.0], 48);
      device.queue.writeBuffer(ubuf, 0, udata);
      const hasWash = !!(u.washers && u.washers.items?.length);
      const hasPuddle = !!(u.puddle && u.puddle.roi_uv);
      const hasForest = !!bundle?.forest;
      const rainNow = hasForest ? Math.max(0, u.rain ?? (bundle.stream?.defaults?.rain ?? 0.72)) : 0;
      if (hasWash || hasPuddle || hasForest) {
        washF32.fill(0);
        if (hasWash) {
          const ws = u.washers, items = ws.items, cnt = Math.min(items.length, 4);
          washF32.set([cnt, ws.cols ?? 24, ws.rows_per_track ?? 6, ws.tracks ?? 3], 0);
          for (let i = 0; i < cnt; i++) {
            const w0 = items[i];
            washF32.set(w0.roi_uv, 4 + i * 4);
            washF32.set([w0.framePos, w0.spinBlur, w0.vibU, w0.trackSlot ?? i], 20 + i * 4);
            washF32.set([w0.led_uv[0], w0.led_uv[1], w0.ledI, w0.ledR ?? 0.00042], 36 + i * 4);
            washF32.set([w0.led_rgb[0], w0.led_rgb[1], w0.led_rgb[2], ws.frames ?? 144], 52 + i * 4);
          }
        }
        if (hasPuddle) {
          const dtPud = puddleClk.lastT === null ? 0.016 : Math.min(0.25, Math.max(0, u.t - puddleClk.lastT));
          puddleClk.lastT = u.t;
          const wPud = Math.max(0, u.windLevel ?? 0);
          if (wPud > 0.002) puddleClk.t = (puddleClk.t + dtPud * (0.45 + 1.45 * wPud)) % 10000;
          const isRainRut = u.puddle.mode === 'rain_rut';
          washF32.set(u.puddle.roi_uv, 68);
          washF32.set([wPud, puddleClk.t, isRainRut ? rainNow : wPud, isRainRut ? 2.0 : 1.0], 72);
        }
        if (hasForest) {
          const fc = bundle.forest;
          const wSpdF = u.air ? Math.hypot(...u.air.wind) : 0.65;
          const flue = fc.chimney_flue_cam ?? [0, 0, 0];
          const eA = fc.eaves_cam?.[0] ?? [[0, 0, 0], [0, 0, 0]];
          const eB = fc.eaves_cam?.[1] ?? [[0, 0, 0], [0, 0, 0]];
          washF32.set([rainNow, fc.sway_amp ?? 1.0, fc.smoke_intensity ?? 0.78, 1.0], 76);
          washF32.set([flue[0], flue[1], flue[2], 0.14], 80);
          washF32.set([eA[0][0], eA[0][1], eA[0][2], u.t % 4096], 84);
          washF32.set([eA[1][0], eA[1][1], eA[1][2], wSpdF], 88);
          washF32.set([eB[0][0], eB[0][1], eB[0][2], Math.min(1.4, rainNow)], 92);
          washF32.set([eB[1][0], eB[1][1], eB[1][2], 0.0], 96);
        }
        device.queue.writeBuffer(washBuf, 0, washF32);
      } else if (washF32[0] !== 0 || washF32[75] !== 0 || washF32[79] !== 0) {
        washF32.fill(0);
        device.queue.writeBuffer(washBuf, 0, washF32);
      }
      if (air && u.air) {
        sdata.set([u.res[0], u.res[1]], 0); sdata[11] = u.wallI; sdata[19] = u.farI;
        // Live fog/snow direct extinction (s.amb.w = sdata[27]) and multiple-scattering beam spread (s.kW.w = sdata[15])
        // initialized on every draw with air (even when car is off) so SNOW matches WGSL atmospheric calibration.
        const isWetAir = 1 - Math.min(1, Math.max(0, camCfg.night_cmos ?? 0));
        const fogNow = Math.min(2.5, Math.max(0, u.fog ?? 1.0));
        const snowNow = Math.min(4.0, Math.max(0, (u.snow ?? 0.4) / 0.4));
        const sigScale = Math.min(2.25, Math.max(0.15, 1.0 + 0.58 * (fogNow - 1.0) + 0.28 * (snowNow - 1.0)));
        sdata[27] = air.fog_sigma * (1.0 + isWetAir * (sigScale - 1.0));
        sdata[15] = isWetAir * Math.min(0.72, Math.max(0.0, 0.28 * Math.max(fogNow - 1.0, 0.0) + 0.22 * Math.max(snowNow - 1.0, 0.0)));
        sdata.set([...u.air.offset, u.air.clock, ...u.air.wind, u.air.shutter, 0.006, 20, u.split, air.fog_scatter ?? 0], 28);   // lens: aperture 6 mm (a 1-inch-sensor camera at f/2 for this field of view), focused at 20 m
        u.air.fog.forEach((f, i) => sdata.set(f, 40 + 4 * i));
        // The car's headlights for 3D actors, real-time shadow maps, G-buffer specular & flakes:
        // read from live JIT u.evSpec first (server-director mode), falling back to static bundle.events.headlights!
        const hl = u.evSpec ?? bundle.events?.headlights, car = hl?.car;
        if (car && hl.k_flake && u.evI > 0) {
          const a = u.evK / Math.max(1, hl.keys - 1), yaw = (car.yaw_deg[0] + (car.yaw_deg[1] - car.yaw_deg[0]) * a) * Math.PI / 180, dip = car.dip_deg * Math.PI / 180;
          const hx = car.mode === 'arc' ? car.xc - car.radius * Math.cos(yaw) : car.x[0] + (car.x[1] - car.x[0]) * a;
          const hz = car.mode === 'arc' ? -(car.zc - car.radius * Math.sin(yaw)) : -(car.z_behind - car.z_swing * Math.sin(Math.PI * a));
          const flakeFade = car.mode === 'arc' ? u.evI : u.evI * Math.sin(Math.PI * Math.min(1, Math.max(0, a))) ** 0.35;
          sdata.set([hx, car.y, hz, flakeFade], 60);
          sdata.set([Math.sin(yaw) * Math.cos(dip), -Math.sin(dip), Math.cos(yaw) * Math.cos(dip), Math.cos(car.edge_deg * Math.PI / 180)], 64); sdata.set([...hl.k_flake, Math.cos(car.core_deg * Math.PI / 180)], 68);
        } else sdata[63] = 0;
      }
      sdata.set([0, 0, 0, 0], 72);
      sdata.set([0, 0, 0, 0], 76);
      sdata.set([0.453, 0.146, 0.879, 0], 80);
      sdata.set([4.391, 2.211, 13.015, bundle?.has_alley ? (u.alleyI ?? 1.0) : 0.0], 84);
      const flakes = snowPipe && u.air ? Math.min(MOST, Math.round(FLAKES * u.snow / 0.4)) : 0;      // 0.4 is the scene's usual snowfall
      const groups = Math.ceil(flakes / 256);
      let flyInline = false;

      // Update ALL simultaneously active 3D actors FIRST (people + wall machines + flying interceptor) so BOTH
      // real-time snow dynamics (`FLY` compute shader) and 3D dusk fog wakes (`WGSL`) receive live drone telemetry!
      let activeAct = null, activeActRec = null;
      const drawActors = [];
      actSceneF32.fill(0);
      cdata.fill(0, 20, 32);
      const actList = u.actors ?? [];
      // Pre-resolve live airborne interceptor telemetry (guided OR scripted launch) so human actors react on the exact same frame!
      let liveDronePos = null, liveDroneWake = 0;
      for (const aEv of actList) {
        const recD = actorMap.get(aEv.id);
        if (!recD || !recD.spec?.flying || aEv.env <= 0.001) continue;
        if (aEv.guidedPose) {
          liveDronePos = aEv.guidedPose.pos;
          liveDroneWake = aEv.guidedPose.wakeActive ?? 1.0;
        } else {
          const fpD = Math.min(recD.nFrames - 1.0001, Math.max(0, aEv.u * (recD.nFrames - 1)));
          const df0 = Math.floor(fpD), df1 = Math.min(recD.nFrames - 1, df0 + 1), dfr = fpD - df0;
          const da0 = df0 * 16, da1 = df1 * 16;
          liveDroneWake = (recD.anchors[da0 + 11] * (1 - dfr) + recD.anchors[da1 + 11] * dfr) * aEv.env;
          if (liveDroneWake > 0.08) {
            liveDronePos = [
              recD.anchors[da0]     * (1 - dfr) + recD.anchors[da1]     * dfr,
              recD.anchors[da0 + 1] * (1 - dfr) + recD.anchors[da1 + 1] * dfr,
              recD.anchors[da0 + 2] * (1 - dfr) + recD.anchors[da1 + 2] * dfr,
            ];
          }
        }
      }
      const wSpd = u.air ? Math.hypot(...u.air.wind) : 0.5;
      const wGust = Math.min(1, Math.max(0, (wSpd - 0.5) / 1.8));
      const snowFluxNow = Math.max(0, (u.snow ?? 0.4) / 0.4);
      const dtSnow = lastSnowClock === null ? 0.016 : Math.min(0.25, Math.max(0, u.t - lastSnowClock));
      lastSnowClock = u.t;
      // Steady-state winter equilibrium on exterior surfaces (deposit from snowfall <-> wind scouring & slow sublimation; never over-accumulates!)
      if (hoodSnowFixed !== null) {
        hoodSnowAccum = hoodSnowFixed;
      } else {
        const dSnow = (0.0020 * snowFluxNow * (1 - hoodSnowAccum) - (0.00055 + 0.0019 * wGust) * hoodSnowAccum) * dtSnow;
        hoodSnowAccum = Math.min(1, Math.max(0, hoodSnowAccum + dSnow));
      }

      for (const aEv of actList) {
        const rec = actorMap.get(aEv.id);
        if (!rec || aEv.env <= 0.001) continue;
        const isLoop = !!rec.spec?.loop;
        const gp = (rec.spec?.flying && aEv.guidedPose) ? aEv.guidedPose : null;
        const fPos = gp
          ? Math.min(rec.nFrames - 1.0001, Math.max(0, gp.hoverFrame ?? 80))
          : (isLoop
              ? (((aEv.u % 1) + 1) % 1) * rec.nFrames
              : Math.min(rec.nFrames - 1.0001, Math.max(0, aEv.u * (rec.nFrames - 1))));
        const f0 = Math.floor(fPos) % rec.nFrames;
        const f1 = gp ? Math.min(rec.nFrames - 1, f0 + 1) : (isLoop ? (f0 + 1) % rec.nFrames : Math.min(rec.nFrames - 1, f0 + 1));
        const frac = fPos - Math.floor(fPos);
        const mix3 = (arr, o0, o1) => [arr[o0] * (1 - frac) + arr[o1] * frac, arr[o0 + 1] * (1 - frac) + arr[o1 + 1] * frac, arr[o0 + 2] * (1 - frac) + arr[o1 + 2] * frac];
        const a0 = f0 * 16, a1 = f1 * 16;
        let neck = mix3(rec.anchors, a0, a1);
        let bodyYaw = rec.anchors[a0 + 3] * (1 - frac) + rec.anchors[a1 + 3] * frac;
        let mouth = mix3(rec.anchors, a0 + 4, a1 + 4);
        let footL = mix3(rec.anchors, a0 + 8, a1 + 8);
        let footR = mix3(rec.anchors, a0 + 12, a1 + 12);
        let ancGy = rec.anchors[a0 + 7] * (1 - frac) + rec.anchors[a1 + 7] * frac;
        let extraFlags = 0;
        actorDrawF32.fill(0, 32, 64);

        const isMach = !!rec.spec?.machine;
        const isFly = !!rec.spec?.flying;
        const isFol = !!rec.spec?.foliage;
        const isNeonAct = !!rec.spec?.neon;
        const isAwningAct = !!rec.spec?.awning;
        const isGarageAct = !!rec.spec?.garage;
        const isCourierAct = !!rec.spec?.courier;
        let rx = 0, ry = 0, rz = wGust, rw = hoodSnowAccum;
        if (isNeonAct) {
          const np = u._neon ?? [0, 0, 0, 0, 0, 0, 0];
          rx = np[0]; ry = np[1]; rz = np[2]; rw = np[3];
          neck[0] = np[4]; neck[1] = np[4]; neck[2] = np[5];
          // Pack blueAvg into bodyYaw (a.neck.w!)
          actorDrawF32.set([np[4], np[4], np[5], np[6]], 24);
        } else if (isAwningAct) {
          rx = neonRedSpill; ry = neonBlueSpill; rz = 0; rw = 0;
          const am = u.awningMode === 'trusses' ? 1.0 : (u.awningMode === 'off' ? 2.0 : 0.0);
          actorDrawF32.set([0, 0, 0, am], 24);
        } else if (isGarageAct) {
          // Back-alley garage door + backlit Cartwheel Comic 4 silhouette telemetry from anchors[0..15]:
          //   neck=lightPos_cam, bodyYaw=doorOpen, mouth=figPos_cam, anc[7]=interiorLight,
          //   footL=sillPos_cam, anc[11]=shutterH_m, footR=bayOut_cam, anc[15]=bayW_m
          const intLight = rec.anchors[a0 + 7] * (1 - frac) + rec.anchors[a1 + 7] * frac;
          const shutterH = rec.anchors[a0 + 11] * (1 - frac) + rec.anchors[a1 + 11] * frac;
          const bayW = rec.anchors[a0 + 15] * (1 - frac) + rec.anchors[a1 + 15] * frac;
          actorDrawF32.set([neck[0], neck[1], neck[2], bodyYaw], 24);
          rx = intLight; ry = shutterH; rz = footL[1]; rw = bayW;
          actSceneF32.set([footL[0], footL[1], footL[2], bodyYaw], 560);
          actSceneF32.set([footR[0], footR[1], footR[2], intLight * aEv.env], 564);
          actSceneF32.set([mouth[0], mouth[1], mouth[2], shutterH], 568);
          // Share live garage interior light with alley_courier so courier gets live cool 4400K backlight!
          sdata[83] = intLight * bodyYaw * aEv.env;
        } else if (isCourierAct) {
          // Zero-knowledge gig courier + heavy 4U hardware hand-truck + proof-of-delivery smartphone flash:
          //   mouth=phoneFlashPos_cam, anc[7]=flashIntensity (2-3 frame white burst!), anc[11]=phoneGlow,
          //   footL=leftBoot_cam, footR=rightBoot_cam, anc[15]=dollyLoaded
          const flashI = (rec.anchors[a0 + 7] * (1 - frac) + rec.anchors[a1 + 7] * frac) * aEv.env;
          const phGlow = (rec.anchors[a0 + 11] * (1 - frac) + rec.anchors[a1 + 11] * frac) * aEv.env;
          const loaded = rec.anchors[a0 + 15] * (1 - frac) + rec.anchors[a1 + 15] * frac;
          rx = phGlow; ry = flashI; rz = loaded; rw = 0;
          // Broadcast live 6000K camera flash to alley_garage (interior + door-holder!), courier cases & alley apron!
          sdata.set([mouth[0], mouth[1], mouth[2], flashI], 76);
          // Flash points straight into the garage bay along -bayOut (approx [+0.453, +0.146, +0.879] in camera space!)
          sdata[80] = 0.453; sdata[81] = 0.146; sdata[82] = 0.879;
          // Grounded boot contact shadow in dark alley (zero winter snow footprints / breath wisp in 02a!)
          actSceneF32.set([footL[0], footL[1], footL[2], aEv.env], 0);
          actSceneF32.set([footR[0], footR[1], footR[2], 0], 4);
        } else if (isFol) {
          // Real-time wind-driven damped cantilever dynamics coupled to live s.wind + local 3D CFD wind field!
          const dtP = palmWind.lastT === null ? 0.016 : Math.min(0.1, Math.max(0.001, u.t - palmWind.lastT));
          palmWind.lastT = u.t;
          const wRaw = Math.max(0, u.windLevel ?? 0);
          const locW = windAt(neck[0], neck[1] + 0.5, neck[2]);
          const cfdMul = Math.min(1.20, Math.max(0.45, Math.hypot(locW[0], locW[2])));
          const wEff = wRaw * cfdMul;
          const puff = 0.50 + 0.28 * Math.sin(u.t * 0.47 + 0.7) + 0.14 * Math.sin(u.t * 1.13 - 1.2) + 0.08 * Math.sin(u.t * 2.31 + 0.4);
          const tgtLean = Math.pow(wEff, 1.25) * (0.56 + 0.44 * puff);
          const tgtEddy = Math.pow(wEff, 1.35) * (0.62 * Math.sin(u.t * 0.94 + 0.3) + 0.38 * Math.sin(u.t * 2.05 - 0.8));
          const omL = 2.9, zL = 0.62;
          const accL = (tgtLean - palmWind.lean) * omL * omL - 2 * zL * omL * palmWind.leanV;
          palmWind.leanV += accL * dtP; palmWind.lean += palmWind.leanV * dtP;
          const omE = 3.8, zE = 0.56;
          const accE = (tgtEddy - palmWind.eddy) * omE * omE - 2 * zE * omE * palmWind.eddyV;
          palmWind.eddyV += accE * dtP; palmWind.eddy += palmWind.eddyV * dtP;
          if (wRaw < 0.002 && Math.abs(palmWind.lean) < 1e-4 && Math.abs(palmWind.leanV) < 1e-4) {
            palmWind.lean = 0; palmWind.leanV = 0; palmWind.eddy = 0; palmWind.eddyV = 0;
          }
          if (wRaw > 0.002) {
            palmWind.phase = (palmWind.phase + dtP * (0.9 + 3.0 * wEff)) % 10000;
          }
          rx = palmWind.lean; ry = palmWind.eddy; rz = wEff; rw = palmWind.phase;
          // Export planter base contact point in actS.root (negative w flags grounded foliage AO & cast shadow in WGSL!)
          actSceneF32.set([neck[0], neck[1], neck[2], -aEv.env], 8);
        } else if (isFly) {
          if (gp) {
            // Live 6-DOF Guided Interceptor: transform spinning hover mesh (f=80..86) to live world pose!
            const refPivot = neck.slice();
            const gPos = gp.pos, gPrev = gp.prevPos ?? gp.pos, gVel = gp.vel ?? [0, 0, 0];
            const gQuat = gp.quat ?? [0, 0, 0, 1], gPrevQ = gp.prevQuat ?? gQuat;
            const thr = gp.thrust01 ?? 0.62;
            const wakeAct = (gp.wakeActive ?? 1.0) * aEv.env;
            const jd = gp.jetDir ?? [0, -1, 0];
            const jLen = Math.hypot(jd[0], jd[1], jd[2]) || 1;
            const jx = jd[0] / jLen, jy = jd[1] / jLen, jz = jd[2] / jLen;
            const span = 0.56;
            actSceneF32.set([gPos[0], gPos[1], gPos[2], thr], 548);
            actSceneF32.set([gVel[0], gVel[1], gVel[2], wakeAct], 552);
            actSceneF32.set([jx, jy, jz, span], 556);
            cdata.set([gPos[0], gPos[1], gPos[2], thr], 20);
            cdata.set([gVel[0], gVel[1], gVel[2], wakeAct], 24);
            cdata.set([jx, jy, jz, span], 28);
            const ledPower = (gp.ledPower ?? 0.85) * aEv.env;
            sdata.set([gPos[0], gPos[1] + 0.025, gPos[2], ledPower], 72);
            extraFlags |= 2048;
            actorDrawF32.set([refPivot[0], refPivot[1], refPivot[2], 0], 36);
            actorDrawF32.set([gPos[0], gPos[1], gPos[2], 0], 40);
            actorDrawF32.set([gPrev[0], gPrev[1], gPrev[2], 0], 44);
            actorDrawF32.set([gQuat[0], gQuat[1], gQuat[2], gQuat[3]], 48);
            actorDrawF32.set([gPrevQ[0], gPrevQ[1], gPrevQ[2], gPrevQ[3]], 52);
            rw = 0;
          } else {
            // Flying interceptor aerodynamic telemetry packed in anchors[0..11]:
            //   neck[0..2]=pos_cam, bodyYaw=thrust01, mouth[0..2]=vel_cam, anc[7]=u_fold, footL[0..2]=jetDir_cam, anc[11]=wakeActive!
            const uFold = rec.anchors[a0 + 7] * (1 - frac) + rec.anchors[a1 + 7] * frac;
            const wakeAct = (rec.anchors[a0 + 11] * (1 - frac) + rec.anchors[a1 + 11] * frac) * aEv.env;
            const jLen = Math.hypot(footL[0], footL[1], footL[2]) || 1;
            const jx = footL[0] / jLen, jy = footL[1] / jLen, jz = footL[2] / jLen;
            const span = 0.22 + 0.34 * uFold;
            // Feed BOTH volumetric dusk fog (`actSceneF32`) AND real-time snow compute (`cdata`)!
            actSceneF32.set([neck[0], neck[1], neck[2], bodyYaw], 548);
            actSceneF32.set([mouth[0], mouth[1], mouth[2], wakeAct], 552);
            actSceneF32.set([jx, jy, jz, span], 556);
            cdata.set([neck[0], neck[1], neck[2], bodyYaw], 20);
            cdata.set([mouth[0], mouth[1], mouth[2], wakeAct], 24);
            cdata.set([jx, jy, jz, span], 28);
            // 635 nm crimson dorsal hub micro-LED: wakes gently as hangar door swings open, breathes subtly in flight,
            // illuminating nearby 3D snowflakes, Coanda downwash mist, volumetric fog, and close stucco!
            const armFade = smoothstep01(0.032, 0.068, aEv.u) * (1 - smoothstep01(0.89, 0.96, aEv.u));
            const ledPulse = 0.72 + 0.28 * (0.5 + 0.5 * Math.sin(u.t * 5.2));
            const ledPower = armFade * (0.35 + 0.65 * wakeAct) * ledPulse * aEv.env;
            sdata.set([neck[0], neck[1] + 0.025, neck[2], ledPower], 72);
            rw = 0;
          }
        } else if (isMach && rec.spec?.mount) {
          const m = rec.spec.mount;
          actSceneF32.set([m.p0[0], m.p0[1], m.p0[2], bodyYaw], 20);
          actSceneF32.set([m.tc[0], m.tc[1], m.tc[2], aEv.env], 24);
          actSceneF32.set([m.np[0], m.np[1], m.np[2], m.shift_y ?? 0], 28);
          actSceneF32.set([m.dims[0], m.dims[1], m.dims[2], hoodSnowAccum], 32);
        } else if (!isMach) {
          activeAct = aEv; activeActRec = rec;
          // Seamless same-topology GPU cross-fade (calm Aunt -> hasty Aunt on interceptor proximity!)
          const bl = aEv.blend;
          const recB = (bl && bl.w > 0.0005 && rec.blendTargetId === bl.targetId) ? actorMap.get(bl.targetId) : null;
          if (recB) {
            const bfPos = Math.min(recB.nFrames - 1.0001, Math.max(0, bl.uB * (recB.nFrames - 1)));
            const bf0 = Math.floor(bfPos), bf1 = Math.min(recB.nFrames - 1, bf0 + 1), bFrac = bfPos - bf0;
            const ba0 = bf0 * 16, ba1 = bf1 * 16;
            const mix3B = (arr, o0, o1) => [arr[o0] * (1 - bFrac) + arr[o1] * bFrac, arr[o0 + 1] * (1 - bFrac) + arr[o1 + 1] * bFrac, arr[o0 + 2] * (1 - bFrac) + arr[o1 + 2] * bFrac];
            const ro = bl.rootOff ?? [0, 0, 0];
            const bw = Math.min(1, Math.max(0, bl.w));
            const bNeck = mix3B(recB.anchors, ba0, ba1);
            const bMouth = mix3B(recB.anchors, ba0 + 4, ba1 + 4);
            const bFootL = mix3B(recB.anchors, ba0 + 8, ba1 + 8);
            const bFootR = mix3B(recB.anchors, ba0 + 12, ba1 + 12);
            const bYaw = recB.anchors[ba0 + 3] * (1 - bFrac) + recB.anchors[ba1 + 3] * bFrac;
            const bGy = recB.anchors[ba0 + 7] * (1 - bFrac) + recB.anchors[ba1 + 7] * bFrac;
            const lerp3Off = (vA, vB) => [
              vA[0] * (1 - bw) + (vB[0] + ro[0]) * bw,
              vA[1] * (1 - bw) + (vB[1] + ro[1]) * bw,
              vA[2] * (1 - bw) + (vB[2] + ro[2]) * bw,
            ];
            neck = lerp3Off(neck, bNeck);
            mouth = lerp3Off(mouth, bMouth);
            footL = [footL[0] * (1 - bw) + (bFootL[0] + ro[0]) * bw, footL[1] * (1 - bw) + bFootL[1] * bw, footL[2] * (1 - bw) + (bFootL[2] + ro[2]) * bw];
            footR = [footR[0] * (1 - bw) + (bFootR[0] + ro[0]) * bw, footR[1] * (1 - bw) + bFootR[1] * bw, footR[2] * (1 - bw) + (bFootR[2] + ro[2]) * bw];
            let dYaw = Math.atan2(Math.sin(bYaw - bodyYaw), Math.cos(bYaw - bodyYaw));
            bodyYaw = bodyYaw + dYaw * bw;
            ancGy = ancGy * (1 - bw) + (bGy + ro[1]) * bw;

            extraFlags |= 4096;
            actorDrawU32[32] = bf0; actorDrawU32[33] = bf1; actorDrawU32[34] = 0; actorDrawU32[35] = 0;
            actorDrawF32.set([bFrac, bw, 0, 0], 36);
            actorDrawF32.set([recB.bounds[bf0 * 6], recB.bounds[bf0 * 6 + 1], recB.bounds[bf0 * 6 + 2], 0], 40);
            actorDrawF32.set([recB.bounds[bf0 * 6 + 3], recB.bounds[bf0 * 6 + 4], recB.bounds[bf0 * 6 + 5], 0], 44);
            actorDrawF32.set([recB.bounds[bf1 * 6], recB.bounds[bf1 * 6 + 1], recB.bounds[bf1 * 6 + 2], 0], 48);
            actorDrawF32.set([recB.bounds[bf1 * 6 + 3], recB.bounds[bf1 * 6 + 4], recB.bounds[bf1 * 6 + 5], 0], 52);
            actorDrawF32.set([ro[0], ro[1], ro[2], 0], 56);
          }

          // Critically-damped spring reactions to airborne interceptor, headlights & lantern dropout
          const dtA = actReact.lastT === null ? 0.016 : Math.min(0.1, Math.max(0.001, u.t - actReact.lastT));
          actReact.lastT = u.t;
          const openStreet = Math.min(1, Math.max(0, (aEv.u - 0.06) / 0.08));
          let tgtYaw = 0, tgtPitch = 0, extraHunch = 0, omega = 3.8;
          const hI = sdata[63];
          let lookedAtDrone = false;
          if (liveDronePos && liveDroneWake > 0.12 && openStreet > 0.01) {
            const dx = liveDronePos[0] - neck[0], dy = liveDronePos[1] - neck[1], dz = liveDronePos[2] - neck[2];
            const dist3 = Math.hypot(dx, dy, dz);
            if (dist3 < 13.5) {
              const prox = smoothstep01(13.5, 3.2, dist3);
              const toDrone = Math.atan2(dx, dz);
              let rel = Math.atan2(Math.sin(toDrone - bodyYaw), Math.cos(toDrone - bodyYaw));
              const lookW = Math.min(1, prox * 1.35 + (bl?.startled ?? 0) * 0.85) * openStreet;
              tgtYaw = Math.max(-0.58, Math.min(0.58, rel)) * lookW;
              const elev = Math.atan2(dy, Math.max(0.5, Math.hypot(dx, dz)));
              tgtPitch = Math.max(-0.18, Math.min(0.44, elev * 0.90)) * lookW;
              extraHunch = (bl?.startled ?? 0) * 0.65 + prox * 0.42;
              omega = 5.2 + 5.5 * Math.max(prox, bl?.startled ?? 0); // snappy startled glance!
              lookedAtDrone = true;
            }
          }
          if (!lookedAtDrone && hI > 0.05 && openStreet > 0.01) {
            const dx = neck[0] - sdata[60], dy = neck[1] - sdata[61], dz = neck[2] - sdata[62], r = Math.hypot(dx, dy, dz) || 1;
            const sh = beamJS(dx / r, dy / r, dz / r, sdata[64], sdata[66]);
            if (sh > 0.04) {
              const toHead = Math.atan2(-dx, -dz);
              let rel = Math.atan2(Math.sin(toHead - bodyYaw), Math.cos(toHead - bodyYaw));
              rel = Math.max(-0.32, Math.min(0.32, rel));
              const gW = Math.min(1, sh * 2.0) * hI * openStreet;
              tgtYaw = rel * gW;
              tgtPitch = -0.06 * gW;
            }
          } else if (!lookedAtDrone && u.wallI < 0.35 && air?.lamp_wall_m && openStreet > 0.01) {
            const lw = air.lamp_wall_m, dx = lw[0] - neck[0], dz = lw[2] - neck[2];
            if (Math.hypot(dx, dz) < 10.5) {
              const toLamp = Math.atan2(dx, dz);
              let rel = Math.atan2(Math.sin(toLamp - bodyYaw), Math.cos(toLamp - bodyYaw));
              const dW = (1 - u.wallI / 0.35) * openStreet;
              tgtYaw = Math.max(-0.26, Math.min(0.26, rel)) * dW;
              tgtPitch = 0.09 * dW;
            }
          }
          const stepSpring = (x, v, tgt) => {
            const acc = (tgt - x) * omega * omega - 2 * omega * v;
            const nv = v + acc * dtA;
            return [x + nv * dtA, nv];
          };
          if (aEv.held) { actReact.yaw = tgtYaw; actReact.yawV = 0; actReact.pitch = tgtPitch; actReact.pitchV = 0; }
          else { [actReact.yaw, actReact.yawV] = stepSpring(actReact.yaw, actReact.yawV, tgtYaw); [actReact.pitch, actReact.pitchV] = stepSpring(actReact.pitch, actReact.pitchV, tgtPitch); }
          actReact.wind += (Math.min(1, wGust + extraHunch) - actReact.wind) * Math.min(1, dtA * 5);
          rx = actReact.yaw; ry = actReact.pitch; rz = actReact.wind; rw = 0;

          // Cold-air breath wisp & ground contact shadow for human walker
          const bCycle = (u.t * 0.26) % 1.0;
          const bEnv = bCycle < 0.42 ? Math.sin((bCycle / 0.42) * Math.PI) : 0;
          const rootX = (footL[0] + footR[0]) * 0.5, rootZ = (footL[2] + footR[2]) * 0.5;
          const rootGroundY = Math.abs(ancGy) > 1e-4 ? ancGy : (rec.bounds[f0 * 6 + 1] * (1 - frac) + rec.bounds[f1 * 6 + 1] * frac);
          lastActorRoot = [rootX, rootGroundY, rootZ];
          actSceneF32.set([footL[0], footL[1], footL[2], aEv.env], 0);
          actSceneF32.set([footR[0], footR[1], footR[2], 0], 4);
          actSceneF32.set([rootX, rootGroundY, rootZ, bEnv], 8);
          actSceneF32.set([mouth[0], mouth[1], mouth[2], bCycle / 0.42], 12);
        }

        // Pack ActDrawU (256 bytes) into this actor's dedicated uniform buffer (bmin0.w = shutter_s * actor_fps, or shutter_s / dt when guided!)
        const shutterScale = gp ? ((u.air?.shutter ?? 0.02) / Math.max(0.004, gp.dt ?? 0.016)) : ((u.air?.shutter ?? 0.02) * (rec.fps || 20));
        actorDrawU32[0] = f0; actorDrawU32[1] = f1; actorDrawU32[2] = rec.nVerts; actorDrawU32[3] = (rec.flags ?? 0) | extraFlags;
        actorDrawF32[4] = frac; actorDrawF32[5] = aEv.env; actorDrawF32[6] = u.t; actorDrawF32[7] = wSpd;
        actorDrawF32.set([rec.bounds[f0 * 6], rec.bounds[f0 * 6 + 1], rec.bounds[f0 * 6 + 2], shutterScale], 8);
        actorDrawF32.set([rec.bounds[f0 * 6 + 3], rec.bounds[f0 * 6 + 4], rec.bounds[f0 * 6 + 5], isGarageAct ? mouth[0] : 0], 12);
        actorDrawF32.set([rec.bounds[f1 * 6], rec.bounds[f1 * 6 + 1], rec.bounds[f1 * 6 + 2], 0], 16);
        actorDrawF32.set([rec.bounds[f1 * 6 + 3], rec.bounds[f1 * 6 + 4], rec.bounds[f1 * 6 + 5], isGarageAct ? mouth[2] : 0], 20);
        if (!isNeonAct && !isAwningAct && !isGarageAct) actorDrawF32.set([neck[0], neck[1], neck[2], bodyYaw], 24);
        actorDrawF32.set([rx, ry, rz, rw], 28);
        device.queue.writeBuffer(rec.drawBuf, 0, actorDrawF32);
        drawActors.push(rec);
      }
      device.queue.writeBuffer(sbuf, 0, sdata);

      if (flakes > 0) {
        // Fly the flakes up to now (with live drone downwash & wake already packed into cdata[20..31]!).
        // After a jump in time (first frame or deterministic capture) the snowfall is flown for 15 s so downwash
        // streaks and toroidal outwash plumes are already fully developed even on a single-frame scrub!
        const dt = lastClock === null ? -1 : u.air.time - lastClock, jump = dt < 0 || dt > 0.5 || flakes !== flown, speed = Math.hypot(...u.air.wind);
        if (jump) {
          seedFlakes(flakes); flown = flakes; stepNo = 0;
          for (let k = 0; k < 150; k++) {
            cdata[3] = 0.1; cdata[7] = speed; cdata[11] = stepNo++; cdata[16] = flakes; device.queue.writeBuffer(cbuf, 0, cdata);
            const e = device.createCommandEncoder(), cp = e.beginComputePass(); cp.setPipeline(flyPipe); cp.setBindGroup(0, flyBind); cp.dispatchWorkgroups(groups); cp.end(); device.queue.submit([e.finish()]);
          }
        } else {
          cdata[3] = Math.max(0, dt); cdata[7] = speed; if (dt > 0) stepNo++; cdata[11] = stepNo; cdata[16] = flakes; device.queue.writeBuffer(cbuf, 0, cdata);
          flyInline = dt > 0;
        }
        device.queue.writeBuffer(indBuf, 0, indInit);
        lastClock = u.air.time;
      }
      if (!activeAct && lastActorRoot) {
        // Persist exact sloped road-plane anchor so stamped footprints stay locked to 0.00 px after actor exits!
        actSceneF32.set([lastActorRoot[0], lastActorRoot[1], lastActorRoot[2], 0], 8);
      }

      // Physical snow-footprint stamping & slow snowfall/wind-drift infill simulation
      const snowFlux = Math.max(0, (u.snow ?? 0.4) / 0.4);
      const wSpdNow = u.air ? Math.hypot(...u.air.wind) : 0.65;
      // Physical infill rate (1/s): slow, realistic vertical snowfall deposition + wind saltation snowdrift
      // (~520 s / ~8.7 min to completely erase deep winter bootprints under normal snowfall=0.4 & light breeze,
      //  ~2.2 min during heavy snow + blizzard gusts, 0 when snow=0 & calm)
      const fillRate = 0.00125 * snowFlux + 0.00145 * Math.pow(Math.max(0, wSpdNow - 0.25), 1.35) * (0.28 + 0.72 * snowFlux);
      const clockNow = u.air ? u.air.time : u.t;
      const dtPrint = lastPrintClock === null ? -1 : clockNow - lastPrintClock;
      lastPrintClock = clockNow;

      if (activeAct?.held || u.printAge != null) {
        // Deterministic scrub / time-lapse verification mode (?walker=0.74 and/or ?printage=180)
        snowPrints.length = 0;
        const extraAge = Math.max(0, u.printAge ?? 0);
        const rec = activeActRec ?? actorMap.values().next().value;
        if (rec?.spec?.footsteps?.length) {
          const dur = rec.spec.duration_s ?? rec.duration ?? 17.4;
          const fsteps = rec.spec.footsteps;
          const uCut = activeAct?.held ? activeAct.u + 0.002 : 1.01;
          for (let i = 0; i < fsteps.length && snowPrints.length < 64; i++) {
            const st = fsteps[i];
            if (st.u > uCut) continue;
            const press = activeAct?.held ? smoothstep01(0, 0.014, activeAct.u - st.u) : 1.0;
            const ageS = (activeAct?.held ? Math.max(0, activeAct.u - st.u) : Math.max(0, 1.0 - st.u)) * dur + extraAge;
            const fill = Math.min(1, ageS * Math.max(fillRate, 0.0018));
            if (fill < 0.998) snowPrints.push(makePrintFromStep(`hold:${i}`, st, i, fill, press));
          }
        }
      } else {
        // Live continuous streaming mode (handles both smooth real-time playback and UTC time jumps / fresh page join!)
        const jumped = dtPrint < 0 || dtPrint > 1.5;
        if (jumped) {
          snowPrints.length = 0;
          if (activeAct && activeActRec?.spec?.footsteps?.length) {
            const dur = activeAct.duration ?? activeActRec.duration ?? 17.4;
            const fsteps = activeActRec.spec.footsteps;
            for (let i = 0; i < fsteps.length && snowPrints.length < 64; i++) {
              const st = fsteps[i];
              if (st.u > activeAct.u + 0.002) continue;
              const press = smoothstep01(0, 0.014, activeAct.u - st.u);
              const ageS = Math.max(0, activeAct.u - st.u) * dur;
              const fill = Math.min(1, ageS * fillRate);
              if (fill < 0.998) snowPrints.push(makePrintFromStep(`${activeAct.id}:${activeAct.passId}:${i}`, st, i, fill, press));
            }
          } else if (u.recentActors?.length) {
            for (const ra of u.recentActors) {
              const fsteps = ra.spec?.footsteps ?? [];
              const dur = ra.duration ?? ra.spec?.duration_s ?? 17.4;
              for (let i = 0; i < fsteps.length && snowPrints.length < 64; i++) {
                const st = fsteps[i];
                const ageS = ra.endedAgoS + Math.max(0, 1.0 - st.u) * dur;
                const fill = Math.min(1, ageS * fillRate);
                if (fill < 0.998) snowPrints.push(makePrintFromStep(`${ra.id}:${ra.passId}:${i}`, st, i, fill, 1.0));
              }
            }
          }
        } else {
          // Advance physical snow infill on all existing footprints; retire completely filled ones
          const dFill = dtPrint * fillRate;
          let wIdx = 0;
          for (let i = 0; i < snowPrints.length; i++) {
            const p = snowPrints[i];
            p.fill = Math.min(1, p.fill + dFill);
            if (p.fill < 0.998) snowPrints[wIdx++] = p;
          }
          snowPrints.length = wIdx;
          // Stamp new footprints right as the walking actor's boots plant into the snow (seamless calm -> brisk handoff!)
          const blFp = activeAct?.blend;
          const useBriskFp = !!(blFp && blFp.w > 0.45 && actorMap.get(blFp.targetId)?.spec?.footsteps?.length);
          const fpRec = useBriskFp ? actorMap.get(blFp.targetId) : activeActRec;
          const fpU = useBriskFp ? blFp.uB : activeAct?.u;
          const fpMinU = useBriskFp ? (blFp.startU ?? 0) : 0;
          const fpOff = useBriskFp ? (blFp.rootOff ?? [0, 0, 0]) : [0, 0, 0];
          const fpTag = useBriskFp ? blFp.targetId : activeAct?.id;
          if (activeAct && fpRec?.spec?.footsteps?.length) {
            const fsteps = fpRec.spec.footsteps;
            for (let i = 0; i < fsteps.length; i++) {
              const st = fsteps[i];
              if (st.u < fpMinU || st.u > fpU + 0.002) continue;
              const key = `${fpTag}:${activeAct.passId}:${i}`;
              const press = smoothstep01(0, 0.014, fpU - st.u);
              let existing = null;
              for (let j = snowPrints.length - 1; j >= 0; j--) {
                if (snowPrints[j].key === key) { existing = snowPrints[j]; break; }
              }
              if (existing) {
                existing.press = Math.max(existing.press, press);
              } else {
                if (snowPrints.length >= 64) snowPrints.shift();
                const stAdj = (fpOff[0] || fpOff[2]) ? { ...st, x: st.x + fpOff[0], z: st.z + fpOff[2] } : st;
                snowPrints.push(makePrintFromStep(key, stAdj, i, 0, press));
              }
            }
          }
        }
      }

      // Pack active snow footprints + tight trail AABB into ActSceneU uniform buffer
      actSceneF32[7] = snowPrints.length;
      if (snowPrints.length > 0) {
        let minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9;
        for (let i = 0; i < snowPrints.length; i++) {
          const p = snowPrints[i];
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.z < minZ) minZ = p.z;
          if (p.z > maxZ) maxZ = p.z;
          actSceneF32.set([p.x, p.z, p.yaw, p.fill], 36 + i * 4);
          actSceneF32.set([p.side, p.seed, p.depthScale, p.press], 292 + i * 4);
        }
        actSceneF32.set([minX - 0.30, maxX + 0.30, minZ - 0.30, maxZ + 0.30], 16);
      } else {
        actSceneF32.set([1e9, -1e9, 1e9, -1e9], 16);
      }
      // Grounded carrier under-chassis contact shadow onto the 3D garage concrete floor slab (ACT_WGSL:3295)
      // when the guided carrier is active and the scripted alley courier is suppressed!
      const car = u.carrier;
      const carrierActiveNow = !!(carrierMesh && carrierPipe && car && car.active && car.partMats);
      if (carrierActiveNow && hasWetCarrierScene && actSceneF32[3] < 0.002 && (car.gy ?? -25) > -4.0) {
        const pm = car.partMats; // Part 0 (chassis) column-major 4x4: col0 = fwd, col3 = ground center
        const cx = pm[12], cy = pm[13], cz = pm[14];
        const fx = pm[0] * 0.34, fy = pm[1] * 0.34, fz = pm[2] * 0.34;
        actSceneF32.set([cx + fx, cy + fy, cz + fz, 0.88], 0);
        actSceneF32.set([cx - fx, cy - fy, cz - fz, 0.0], 4);
      }
      device.queue.writeBuffer(actSceneBuf, 0, actSceneF32);

      const enc = device.createCommandEncoder();
      // Persistent wet tire track stamping & slow two-stage physical evaporation (02A Guided Carrier)
      if (hasWetCarrierScene && wetTrackPipe) {
        const gf = car?.groundFrame;
        const tb = gf?.trackBounds ?? { x0: -6.4, x1: 2.4, y0: -28.6, y1: -0.2 };
        const spanX = tb.x1 - tb.x0, spanY = tb.y1 - tb.y0;
        const dtWet = wetLastT === null ? 0.016 : Math.min(0.25, Math.max(0, (u.t ?? 0) - wetLastT));
        wetLastT = u.t ?? 0;
        wetEvapAccum += dtWet;
        const stamps = car?.pendingStamps ?? [];
        const doClear = wetNeedsClear;
        const doStep = doClear || stamps.length > 0 || wetEvapAccum >= 0.09;
        if (doStep) {
          wetCsF32.fill(0);
          wetCsF32.set([tb.x0, tb.y0, spanX, spanY], 0);
          wetCsF32.set([doClear ? 0 : wetEvapAccum, Math.min(24, stamps.length), doClear ? 1 : 0, 0], 4);
          for (let si = 0; si < Math.min(24, stamps.length); si++) {
            const st = stamps[si];
            const o = 8 + si * 8;
            wetCsF32[o + 0] = st.x0; wetCsF32[o + 1] = st.y0;
            wetCsF32[o + 2] = st.x1; wetCsF32[o + 3] = st.y1;
            wetCsF32[o + 4] = st.wet; wetCsF32[o + 5] = st.arc; wetCsF32[o + 6] = st.width ?? 0.105; wetCsF32[o + 7] = st.kind ?? 0;
          }
          device.queue.writeBuffer(wetCsBuf, 0, wetCsF32);
          const cpW = enc.beginComputePass();
          cpW.setPipeline(wetTrackPipe);
          cpW.setBindGroup(0, wetCsBinds[wetIdx]);
          cpW.dispatchWorkgroups(Math.ceil(WET_W / 16), Math.ceil(WET_H / 16));
          cpW.end();
          wetIdx = 1 - wetIdx;
          wetEvapAccum = 0;
          wetNeedsClear = false;
        }
        // Upload WetTrackU uniform for main fragment shader (wet tracks + splash blotches + contact AO + TWO distinct physical headlights + 10 bow-wave ripples!)
        const sillG = gf?.sillG ?? [14.113, 2.085, 29.601];
        const rgtG = gf?.rgtG ?? [0.86881, -0.09003, -0.48689];
        const fwdG = gf?.fwdG ?? [0.49513, 0.15297, 0.85524];
        const upG = gf?.upG ?? [0.00252, 0.98412, -0.17748];
        wetUF32.fill(0);
        wetUF32.set([sillG[0], sillG[1], sillG[2], 1.0], 0);
        wetUF32.set([rgtG[0], rgtG[1], rgtG[2], tb.x0], 4);
        wetUF32.set([fwdG[0], fwdG[1], fwdG[2], tb.y0], 8);
        wetUF32.set([upG[0], upG[1], upG[2], 1.0 / spanX], 12);
        wetUF32.set([1.0 / spanY, carrierActiveNow ? 1.0 : 0.0, car?.honkPulse ?? 0.0, car?.simTime ?? 0.0], 16);
        if (carrierActiveNow) {
          const hL = car.headPosL ?? car.headPos;
          const hR = car.headPosR ?? car.headPos;
          const hRt = car.headRight ?? [1, 0, 0];
          const rips = car.puddleRipples ?? [];
          wetUF32.set([hL[0], hL[1], hL[2], 2.25], 20);
          wetUF32.set([hR[0], hR[1], hR[2], 1.0], 24);
          wetUF32.set([car.headDir[0], car.headDir[1], car.headDir[2], Math.min(10, rips.length)], 28);
          wetUF32.set([hRt[0], hRt[1], hRt[2], car.gz ?? 0.0], 32);
          wetUF32.set([car.gx, car.gy, car.yaw, car.worldState?.deliverPhase === 'kneel' || car.worldState?.deliverPhase === 'release' ? 1.0 : 0.0], 36);
          for (let ri = 0; ri < Math.min(10, rips.length); ri++) {
            const rp = rips[ri];
            wetUF32.set([rp.u, rp.v, Math.max(0.01, (car.simTime ?? 0) - rp.bornT), rp.amp], 40 + ri * 4);
          }
          const hasCargo01 = car.hasCargo ?? (car.worldState?.hasCargo === false ? 0.0 : 1.0);
          const wDzArr = car.wheelDz ?? [0, 0, 0, 0];
          wetUF32.set([car.zBase ?? car.gz ?? 0.0, car.bodyPitch ?? 0.0, car.bodyRoll ?? 0.0, hasCargo01], 80);
          wetUF32.set([wDzArr[0] ?? 0, wDzArr[1] ?? 0, wDzArr[2] ?? 0, wDzArr[3] ?? 0], 84);
          wetUF32.set([car.steerFront ?? 0.0, car.steerRear ?? 0.0, 0.0, 0.0], 88);
          // Upload carrier part matrices + lighting config + 3D ballistic splash droplets
          device.queue.writeBuffer(carrierPartBuf, 0, car.partMats);
          carrierCfgF32.fill(0);
          carrierCfgF32[0] = u.wallI ?? 1.0;
          carrierCfgF32[1] = u.farI ?? 1.0;
          carrierCfgF32[2] = car.honkPulse ?? 0.0;
          carrierCfgF32[3] = car.simTime ?? 0.0;
          carrierCfgF32.set([actSceneF32[556], actSceneF32[557], actSceneF32[558], actSceneF32[559]], 4);
          carrierCfgF32.set([actSceneF32[560], actSceneF32[561], actSceneF32[562], actSceneF32[563]], 8);
          if (u.rtLight?.enabled && (u.rtLight.intensity ?? 0) > 0.01) {
            const rpL = u.rtLight.pos ?? [0, 0, 10];
            const rcL = u.rtLight.color ?? [1, 0.8, 0.5];
            carrierCfgF32.set([rpL[0], rpL[1], rpL[2], u.rtLight.intensity], 12);
            carrierCfgF32.set([rcL[0], rcL[1], rcL[2], hasCargo01], 16);
          } else {
            carrierCfgF32[19] = hasCargo01;
          }
          const maxWheelWet = car.wheelWet ? Math.max(0, car.wheelWet[0] || 0, car.wheelWet[1] || 0, car.wheelWet[2] || 0, car.wheelWet[3] || 0) : 0.0;
          carrierCfgF32.set([car.gx, car.gy, maxWheelWet, u.alleyI ?? 1.0], 20);
          // Street asphalt puddle mirror plane (N_p = upG, d_p = dot(upG, sillG)) & mirrored camera eye 2*d_p*upG
          const dPlaneRefl = upG[0] * sillG[0] + upG[1] * sillG[1] + upG[2] * sillG[2];
          carrierCfgF32.set([upG[0], upG[1], upG[2], dPlaneRefl], 24);
          carrierCfgF32.set([2 * dPlaneRefl * upG[0], 2 * dPlaneRefl * upG[1], 2 * dPlaneRefl * upG[2], 0.0], 28);
          device.queue.writeBuffer(carrierCfgBuf, 0, carrierCfgF32);
          if (car.dropletCount > 0 && car.dropletBuf) {
            device.queue.writeBuffer(splashDropBuf, 0, car.dropletBuf, 0, car.dropletCount * 8);
          }
        }
        device.queue.writeBuffer(wetUBuf, 0, wetUF32);
      }
      rtEngine.updateAndEncode(enc, u, air, [plateW, plateH], drawActors.length > 0 || carrierActiveNow);
      nsSmoke?.stepAndEncode(enc, u, worg, wext);
      if (flakes > 0) {
        const cp = enc.beginComputePass();
        if (flyInline) { cp.setPipeline(flyPipe); cp.setBindGroup(0, flyBind); cp.dispatchWorkgroups(groups); }
        cp.setPipeline(cullPipe); cp.setBindGroup(0, cullBind); cp.dispatchWorkgroups(groups);
        cp.end();
      }
      let pass;
      if (cables && u.air) {
        cableTexClean = false;
        pass = enc.beginRenderPass({ colorAttachments: [{ view: cableView, loadOp: 'clear', storeOp: 'store' }, { view: cableZView, loadOp: 'clear', storeOp: 'store' }] });
        cables.step(u.air.time, u.air.wind); ribbons(u); pass.setPipeline(cablePipe); pass.setBindGroup(0, stripBind); pass.setVertexBuffer(0, cvbuf); pass.draw(cables.spans.length * (CN - 1) * 6);
        pass.end();
      } else if (!cableTexClean) {
        cableTexClean = true;
        pass = enc.beginRenderPass({ colorAttachments: [{ view: cableView, loadOp: 'clear', storeOp: 'store' }, { view: cableZView, loadOp: 'clear', storeOp: 'store' }] });
        pass.end();
      }
      // Real-time 1024x1024 point-LED shadow map pass ONLY on active flash frames (0.00 ms when flash is off!)
      if (sdata[79] > 0.002 && drawActors.length > 0) {
        const shPass = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: flashShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        shPass.setPipeline(flashShadowPipe);
        for (const rec of drawActors) {
          shPass.setBindGroup(0, rec.shBind);
          shPass.setIndexBuffer(rec.idxBuf, 'uint32');
          shPass.drawIndexed(rec.nTris * 3);
        }
        shPass.end();
      }
      // Real-time 1024x1024 backlit interior garage-fluorescent shadow map ONLY while garage door is open (0.00 ms when closed!)
      if (actSceneF32[563] > 0.01 && drawActors.length > 0) {
        const gShPass = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: garageShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        gShPass.setPipeline(garageShadowPipe);
        for (const rec of drawActors) {
          gShPass.setBindGroup(0, rec.garShBind);
          gShPass.setIndexBuffer(rec.idxBuf, 'uint32');
          gShPass.drawIndexed(rec.nTris * 3);
        }
        gShPass.end();
      }
      // Real-time 1024x1024 swaying 3D foliage shadow maps (0.00 ms when RT light or car headlights are inactive!)
      const hasFoliageDraw = drawActors.some((rec) => rec.palmRtShBind);
      if (hasFoliageDraw) {
        const rtActiveNow = rtEngine.hasRelight && u.rtLight && u.rtLight.enabled && (u.rtLight.intensity ?? 0) > 0.001;
        if (rtActiveNow) {
          const pRtPass = enc.beginRenderPass({
            colorAttachments: [],
            depthStencilAttachment: { view: palmRtShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
          });
          pRtPass.setPipeline(palmRtShadowPipe);
          for (const rec of drawActors) {
            if (!rec.palmRtShBind) continue;
            pRtPass.setBindGroup(0, rec.palmRtShBind);
            pRtPass.setIndexBuffer(rec.idxBuf, 'uint32');
            pRtPass.drawIndexed(rec.nTris * 3);
          }
          pRtPass.end();
        }
        if (sdata[63] > 0.002) {
          const pHdPass = enc.beginRenderPass({
            colorAttachments: [],
            depthStencilAttachment: { view: palmHeadShadowView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
          });
          pHdPass.setPipeline(palmHeadShadowPipe);
          for (const rec of drawActors) {
            if (!rec.palmHeadShBind) continue;
            pHdPass.setBindGroup(0, rec.palmHeadShBind);
            pHdPass.setIndexBuffer(rec.idxBuf, 'uint32');
            pHdPass.drawIndexed(rec.nTris * 3);
          }
          pHdPass.end();
        }
      }
      if ((actorPipe && drawActors.length > 0) || carrierActiveNow) {
        actorTexClean = false;
        pass = enc.beginRenderPass({
          colorAttachments: [
            { view: actorMsaaView, resolveTarget: actorView, loadOp: 'clear', storeOp: 'discard' },
            { view: actorZMsaaView, resolveTarget: actorZView, loadOp: 'clear', storeOp: 'discard' },
          ],
          depthStencilAttachment: { view: actorDepthView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        });
        if (actorPipe && drawActors.length > 0) {
          pass.setPipeline(actorPipe);
          for (const rec of drawActors) {
            pass.setBindGroup(0, rec.bind);
            pass.setIndexBuffer(rec.idxBuf, 'uint32');
            pass.drawIndexed(rec.nTris * 3);
          }
        }
        if (carrierActiveNow) {
          pass.setPipeline(carrierPipe);
          pass.setBindGroup(0, carrierBind);
          pass.setVertexBuffer(0, carrierMesh.vb);
          pass.setIndexBuffer(carrierMesh.ib, 'uint32');
          pass.drawIndexed(carrierMesh.nIdx);
          if (splashPipe && splashBind && car.dropletCount > 0) {
            pass.setPipeline(splashPipe);
            pass.setBindGroup(0, splashBind);
            pass.draw(6, car.dropletCount);
          }
        }
        pass.end();
      } else if (!actorTexClean) {
        // Clear resolved actor textures ONCE when transitioning to 0 active actors -> skips 4x MSAA HDR clear+resolve during idle!
        actorTexClean = true;
        pass = enc.beginRenderPass({
          colorAttachments: [
            { view: actorView, loadOp: 'clear', storeOp: 'store' },
            { view: actorZView, loadOp: 'clear', storeOp: 'store' },
          ],
        });
        pass.end();
      }
      if (carrierActiveNow && carrierReflPipe && carrierReflBind && carrierReflDepthView) {
        carrierReflClean = false;
        const rPass = enc.beginRenderPass({
          colorAttachments: [{ view: carrierReflView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
          depthStencilAttachment: { view: carrierReflDepthView, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        });
        rPass.setPipeline(carrierReflPipe);
        rPass.setBindGroup(0, carrierReflBind);
        rPass.setVertexBuffer(0, carrierMesh.vb);
        rPass.setIndexBuffer(carrierMesh.ib, 'uint32');
        rPass.drawIndexed(carrierMesh.nIdx);
        rPass.end();
      } else if (!carrierReflClean) {
        carrierReflClean = true;
        const rPass = enc.beginRenderPass({
          colorAttachments: [{ view: carrierReflView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
        });
        rPass.end();
      }
      pass = enc.beginRenderPass({ colorAttachments: [{ view: sceneView, loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.setBindGroup(1, cableBind); pass.setBindGroup(2, rtBind); pass.setBindGroup(3, wetTrackBinds[wetIdx]); pass.draw(3);
      nsSmoke?.draw(pass);
      if (flakes > 0) {
        pass.setPipeline(snowPipe); pass.setBindGroup(0, snowBind); pass.drawIndirect(indBuf, 0);
      }
      if (rainPipe && rainNow > 0.005) {
        pass.setPipeline(rainPipe); pass.setBindGroup(0, rainBind); pass.draw(4, 10088);
      }
      pass.end();
      // Multi-scale half-res optical veiling glare pyramid (0.00 ms when glareGain <= 0.001)
      if (glareGain > 0.001) {
        for (let i = 0; i < 5; i++) {
          pass = enc.beginRenderPass({ colorAttachments: [{ view: glareDV[i], loadOp: 'clear', storeOp: 'store' }] });
          pass.setPipeline(glareDownPipe); pass.setBindGroup(0, glareDownBinds[i]); pass.draw(3); pass.end();
        }
        for (let i = 3; i >= 0; i--) {
          pass = enc.beginRenderPass({ colorAttachments: [{ view: glareUV[i], loadOp: 'clear', storeOp: 'store' }] });
          pass.setPipeline(glareUpPipe); pass.setBindGroup(0, glareUpBinds[i]); pass.draw(3); pass.end();
        }
      }
      // Ping-pong camera ISP pass -> histTex[dst], then fast 4:2:0 present pass -> swapchain
      const dstHist = 1 - histIdx;
      pass = enc.beginRenderPass({ colorAttachments: [{ view: histView[dstHist], loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(camPipe); pass.setBindGroup(0, camBinds[dstHist]); pass.draw(3); pass.end();
      histIdx = dstHist;
      histReady = true;
      pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(presentPipe); pass.setBindGroup(0, presentBinds[histIdx]); pass.draw(3); pass.end();
      device.queue.submit([enc.finish()]);
    },
    presentHeld() {
      if (!histReady || !presentBinds[histIdx]) return false;
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
      pass.setPipeline(presentPipe); pass.setBindGroup(0, presentBinds[histIdx]); pass.draw(3); pass.end();
      device.queue.submit([enc.finish()]);
      return true;
    },
    mountActor,
    unmountActor,
    mountCarrierHmesh,
    mountCarrierPbr,
    clearWetTracks,
    hasActor: (id) => actorMap.has(id),
    getActorMeta: (id) => {
      const r = actorMap.get(id);
      return r ? { nVerts: r.nVerts, nFrames: r.nFrames, fps: r.fps, duration: r.duration, anchors: r.anchors, bounds: r.bounds, spec: r.spec } : null;
    },
    setLightAtlas,
    destroy() {
      try { ctx.unconfigure(); } catch {}
      try { device.destroy(); } catch {}
    },
  };
}

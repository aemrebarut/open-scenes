// Hybrid 3D botany for the locked camera at 60 Hz (WebGPU): triangle meshes and bone-anchored relightable Gaussian
// splats (GSPL / GSP2), moved by one bone palette and shadowed by two light-space sheets.
//
//   const botany = await createBotanyEngine(device, { baseUrl: 'scenes/03-forest-house/bundle/', camera: { fx, fy } });
//   botany.update({ time, wind, rain, lights, sky });   // once a frame, before encoding
//   botany.encodePre(enc);                               // compute + shadow passes (own passes)
//   botany.draw(pass);                                   // inside the host's actor pass (same formats / MSAA)
//
// Space: the camera's space, the same as render_webgpu.js and the scene bundles (x right, y up, z forward, metres,
// camera at the origin). Projection: ndc = (2 fx fit.x x / z, 2 fy fit.y y / z).
//
// Motion: one storage buffer of BonePose { q, t } (8 bones per branch, current frame then the shutter-open frame).
// It is computed on the GPU from a linear two-mode model of each branch, calibrated offline by NVIDIA Warp rod runs
// (bundle/botany_modes.json: f1, f2, zeta1, zeta2, mode-1 shape, tip deflection at a 6.5 m/s gust, tip kick of a
// 2.5 mm raindrop). The forcing is a Kaimal turbulence spectrum advected with the mean wind (Taylor frozen turbulence)
// and discrete raindrops drawn from a Marshall-Palmer size distribution with Atlas terminal velocities. Everything is a
// closed-form function of the clock (exact steady-state and impulse responses), so any moment renders again exactly,
// as the director requires. Meshes, splats (positions, normals and covariances R*Sigma*R^T) and both shadow passes all
// read the same palette: nothing can detach or lag.
//
// Shadows, per shadowed light (up to 2): a 1024^2 depth32float map of the meshes (alpha-tested cards included), read
// with blocker search + 24-tap Vogel PCSS; and a 1024^2 rgba16float map of the splats holding optical depth
// tau = -log(1 - alpha) in 4 depth bins over the canopy's light-space range (deep opacity maps, Yuksel & Keyser 2008).
// Optical depth adds exactly, so the estimate does not change when the same canopy is made of more, fainter splats,
// and the receiver only counts the bins in front of it (no tau-weighted-depth sum compared against a depth).
//
// Surface: Oren-Nayar diffuse + GGX cuticle (wax, F0 0.034) + water film coat (IOR 1.333, F0 0.020) with
// Lekner-Dorf wet darkening by porosity + thin-leaf transmission (Barre-Brisebois & Bouchard 2011) tinted by a
// chlorophyll transmittance + SDF cone AO when the host provides an SDF volume.

export const BOTANY_MAX_LIGHTS = 4;
export const BOTANY_MAX_SHADOWS = 2;
export const BOTANY_BONES_PER_BRANCH = 8;
export const BOTANY_BINS = 4;

const DEFAULT_ARCHETYPES = ['lady_fern_frond', 'sitka_sapling_bough', 'sitka_overhang_bough', 'molinia_tussock_blade'];
// Wind exposure (share of the open-air mean wind reaching the branch) and rain catchment width (m) per archetype.
const ARCH_SITE = {
  lady_fern_frond: { exposure: 0.55, catchW: 0.22 },
  sitka_sapling_bough: { exposure: 0.8, catchW: 0.12 },
  sitka_overhang_bough: { exposure: 1.0, catchW: 0.3 },
  molinia_tussock_blade: { exposure: 0.7, catchW: 0.01 },
};

// Material table (index = mesh mat_id; 4..7 = splat kind 0..3). Leaf transmittance values are visible-band
// averages for thin fronds / needles (green peak ~0.2, red and blue a few per cent).
//   tint.rgb, alphaCutoff | cuticleRough, orenSigma, translucency, thickness | porosity, beading, cuticleF0, wetRough | trans.rgb, 0
const DEFAULT_MATS = [
  [[1.0, 1.0, 1.0, 0.42], [0.42, 0.35, 0.85, 0.25], [0.08, 0.6, 0.034, 0.06], [0.1, 0.24, 0.035, 0]], // 0 lady fern
  [[1.18, 0.9, 0.62, 0.42], [0.5, 0.4, 0.55, 0.4], [0.12, 0.45, 0.034, 0.07], [0.12, 0.16, 0.03, 0]], // 1 bracken
  [[1.0, 1.0, 1.0, 0.45], [0.38, 0.3, 0.45, 0.55], [0.05, 0.8, 0.034, 0.05], [0.06, 0.14, 0.025, 0]], // 2 sitka twig
  [[1.0, 1.0, 1.0, 0.0], [0.78, 0.55, 0.0, 1.0], [0.55, 0.1, 0.03, 0.12], [0.0, 0.0, 0.0, 0]],        // 3 bark
  [[1.0, 1.0, 1.0, 0.0], [0.85, 0.6, 0.3, 0.8], [0.9, 0.1, 0.03, 0.2], [0.05, 0.12, 0.03, 0]],        // 4 moss (matte, porous)
  [[1.0, 1.0, 1.0, 0.0], [0.55, 0.45, 0.4, 0.6], [0.2, 0.5, 0.034, 0.08], [0.1, 0.06, 0.08, 0]],      // 5 heather
  [[1.0, 1.0, 1.0, 0.0], [0.38, 0.3, 0.45, 0.55], [0.05, 0.8, 0.034, 0.05], [0.06, 0.14, 0.025, 0]],  // 6 needles
  [[1.0, 1.0, 1.0, 0.0], [0.5, 0.4, 0.6, 0.4], [0.15, 0.5, 0.034, 0.07], [0.08, 0.18, 0.03, 0]],      // 7 generic leaf
];

// ---------------------------------------------------------------------------------------------------------------
// WGSL
// ---------------------------------------------------------------------------------------------------------------
const COMMON = /* wgsl */ `
const PI = 3.14159265;
const K_BONES = 8u;
struct Light { pos: vec4f, col: vec4f, dir: vec4f, prm: vec4f };
// pos.xyz position (point/spot) or unit direction towards the light (directional); pos.w type: 0 point, 1 spot, 2 dir
// col.rgb radiant intensity (point/spot, W/sr-like host units) or irradiance (dir); col.w emitter radius m (dir: tan of
// angular radius); dir.xyz spot axis, dir.w cos outer; prm: shadow slot (-1 none), cos inner, range m (0 = none), on
struct Slot { vp: mat4x4f, eye: vec4f, fwd: vec4f, edges: vec4f, ext: vec4f, misc: vec4f };
// eye.xyz, near | fwd.xyz, far | edges: bin edges e0..e3 (linear light-ray metres) |
// ext: tan(half fov) or ortho half width, enabled, e4, emitter radius m (directional: tan of angular radius) |
// misc: ortho flag, receiver self-bias m, 0, 0
struct U {
  vp: mat4x4f,        // camera space -> clip
  res: vec4f,         // width, height, time s (wrapped), shutter s
  sky: vec4f,         // zenith radiance rgb, wetness 0..1
  gnd: vec4f,         // ground-bounce radiance rgb, raindrop flux (drops m^-2 s^-1 with D > Dmin)
  horizon: vec4f,     // horizon radiance rgb, n lights
  wind: vec4f,        // mean wind direction (camera space, unit), mean speed m/s
  up: vec4f,          // up (camera space), 0
  sdfMin: vec4f,      // xyz, sdf enabled
  sdfMax: vec4f,      // xyz, ao strength
  rain: vec4f,        // slot dt s, n slots, Dmin mm, Marshall-Palmer Lambda 1/mm
  flags: vec4f,       // mode (0 hybrid, 1 mesh only, 2 splats only), debug view, n bones, n splats
  gust: array<vec4f, 8>,   // f Hz, u' amplitude m/s, v' amplitude m/s, phase seed
  lights: array<Light, 4>,
  slots: array<Slot, 2>,
};
fn phi(x: f32) -> f32 { return 0.5 * (1. + tanh(0.7978846 * (x + 0.044715 * x * x * x))); }   // normal CDF
fn binIndex(sl: Slot, z: f32) -> i32 {
  return select(select(select(3, 2, z < sl.edges.w), 1, z < sl.edges.z), 0, z < sl.edges.y);
}
// Per-texel bin edges. A bounds prepass stores, per light texel, the nearest and farthest thin tissue along the ray
// (relative to the slot's global e0, so half floats keep millimetres): r = zmin - e0, g = -(zmax - e0) (min blend).
// The four bins then split [zmin - pad, zmax + pad] evenly for that texel. Global quantile edges put 30 cm and 5 cm
// bins on a single plant; measured against sorted Cycles hits on 8 specimens the leaf-receiver error fell from
// 0.30-0.50 to 0.01-0.12 (harness/judges/botany.py, shadow block).
const BOUNDS_PAD = 0.005;
const BOUNDS_EMPTY = 60000.;
struct TexelBins { e0: vec4f, w: f32, ok: bool };
fn texelBins(sl: Slot, bnd: vec4f) -> TexelBins {
  var t: TexelBins;
  t.ok = bnd.x < BOUNDS_EMPTY;
  let a = sl.edges.x + bnd.x - BOUNDS_PAD;
  let b = sl.edges.x - bnd.y + BOUNDS_PAD;
  t.w = max((b - a) * 0.25, 1e-3);
  t.e0 = vec4f(a) + vec4f(0., 1., 2., 3.) * t.w;
  return t;
}
struct Branch { anchor: vec4f, dir: vec4f, e1: vec4f, prm: vec4f };
// anchor.xyz, length m | dir.xyz (rest chord), phase | e1.xyz (rest transverse), archetype | prm: wind exposure,
// catchment m^2, static-load scale, 0
struct Arch { f: vec4f, amp: vec4f, p0: vec4f, p1: vec4f, p2: vec4f, x: vec4f };
// f: f1 Hz, f2 Hz, zeta1, zeta2 | amp: tip deflection at 6.5 m/s (m), tip kick of the 2.5 mm reference drop (m),
// recoil tau s, reference drop momentum N s | p0..p2: mode-1 shape at 12 stations (tip = 1) |
// x: mode-2 load participation, peak of mode-1 unit impulse response, same for mode 2, mode-1 share of a tip kick
struct Mat { tint: vec4f, bsdf: vec4f, wet: vec4f, trans: vec4f };
struct BonePose { q: vec4f, t: vec4f };     // rotation, posed joint position xyz, w: raindrop recoil envelope
struct Splat { s0: vec4f, s1: vec4f, s2: vec4f, s3: vec4f, s4: vec4f, s5: vec4f };
// pos, opacity | scale xyz (1 sigma, m), wetness affinity | quat xyzw | albedo, translucency | normal, roughness |
// branch (-1 static), arc 0..1, kind, cuticle spec
struct Skinned { p: vec4f, c0: vec4f, c1: vec4f, pp: vec4f, n: vec4f };
// posed pos, opacity | Sigma xx xy xz yy | Sigma yz zz, recoil env, kind | shutter-open pos, 0 | normal, roughness

fn qmul(a: vec4f, b: vec4f) -> vec4f { return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
fn qrot(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn quatToMat(q: vec4f) -> mat3x3f {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  return mat3x3f(
    vec3f(1. - 2. * (y * y + z * z), 2. * (x * y + w * z), 2. * (x * z - w * y)),
    vec3f(2. * (x * y - w * z), 1. - 2. * (x * x + z * z), 2. * (y * z + w * x)),
    vec3f(2. * (x * z + w * y), 2. * (y * z - w * x), 1. - 2. * (x * x + y * y)));
}
fn hash1(a: u32, b: u32) -> f32 {
  var h = a * 747796405u + b * 2891336453u + 1442695041u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  return f32(h) * (1.0 / 4294967296.0);
}
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
`;

// Bone palette lookups and skinning, shared by every pass that draws or shades botany.
const SKIN = /* wgsl */ `
struct SkinOut { p: vec3f, q: vec4f, env: f32 };
fn skinPoint(p: vec3f, bid: f32, s: f32, prev: bool) -> SkinOut {
  var o: SkinOut;
  o.p = p; o.q = vec4f(0., 0., 0., 1.); o.env = 0.;
  if (bid < -0.5) { return o; }
  let nB = u32(u.flags.z);
  let bi = u32(bid + 0.5);
  let b = branches[bi];
  let c = clamp(s, 0., 1.) * f32(K_BONES) - 0.5;
  let k0 = u32(clamp(floor(c), 0., f32(K_BONES - 1u)));
  let k1 = min(k0 + 1u, K_BONES - 1u);
  let w = clamp(c - f32(k0), 0., 1.);
  let d = normalize(b.dir.xyz);
  let segL = b.anchor.w / f32(K_BONES);
  let base = select(0u, nB, prev) + bi * K_BONES;
  let P0 = palette[base + k0];
  let P1 = palette[base + k1];
  let x0 = P0.t.xyz + qrot(P0.q, p - (b.anchor.xyz + d * segL * f32(k0)));
  let x1 = P1.t.xyz + qrot(P1.q, p - (b.anchor.xyz + d * segL * f32(k1)));
  o.p = mix(x0, x1, w);
  let q1 = select(-P1.q, P1.q, dot(P0.q, P1.q) >= 0.);
  o.q = normalize(mix(P0.q, q1, w));
  o.env = mix(P0.t.w, P1.t.w, w);
  return o;
}
`;

// The modal model of one branch and the forward kinematics of its 8 bones.
const PALETTE_CS = /* wgsl */ `
${COMMON}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> branches: array<Branch>;
@group(0) @binding(2) var<storage, read> archs: array<Arch>;
@group(0) @binding(3) var<storage, read_write> palette: array<BonePose>;

fn prof1At(a: Arch, i: u32) -> f32 {
  var v = a.p2;
  if (i < 4u) { v = a.p0; } else if (i < 8u) { v = a.p1; }
  return v[i % 4u];
}
fn prof1(a: Arch, s: f32) -> f32 {          // Warp-measured mode-1 shape, tip = 1
  let x = clamp(s, 0., 1.) * 11.;
  let i = u32(min(floor(x), 10.));
  return mix(prof1At(a, i), prof1At(a, i + 1u), x - f32(i));
}
fn prof2(s: f32) -> f32 {                     // Euler-Bernoulli cantilever mode 2 (beta L = 4.6941), tip = 1
  let b = 4.6940911 * clamp(s, 0., 1.);
  return (cosh(b) - cos(b) - 1.0184668 * (sinh(b) - sin(b))) / -1.9999711;
}
struct Modal { d1: vec2f, d2: vec2f, env: f32 };
fn steady(r: f32, z: f32) -> vec2f {         // |H|, phase lag of a damped oscillator at frequency ratio r
  let a = 1. - r * r; let b = 2. * z * r;
  return vec2f(inverseSqrt(a * a + b * b), atan2(b, a));
}
fn evalModal(bi: u32, b: Branch, a: Arch, t: f32, e1: vec3f, e2: vec3f, axis: vec3f) -> Modal {
  var m: Modal; m.d1 = vec2f(0.); m.d2 = vec2f(0.); m.env = 0.;
  let w1 = 2. * PI * a.f.x; let w2 = 2. * PI * a.f.y;
  // Wind: drag ~ U^2. Mean load gives a static deflection scaled from the 6.5 m/s Warp run; the turbulent part is
  // linearised (2 U u' along, U v' across) and filtered by each mode's steady-state response.
  let U0 = u.wind.w;
  let Ub = max(U0 * b.prm.x, 0.02);
  let Ast = a.amp.x * (Ub / 6.5) * (Ub / 6.5) * b.prm.z;
  let P2 = a.x.x;
  var al = vec2f(0.); var cr = vec2f(0.);
  let xAlong = dot(b.anchor.xyz, u.wind.xyz);
  for (var k = 0u; k < 8u; k++) {
    let g = u.gust[k];
    if (g.x <= 0.) { continue; }
    // spatial coherence decays with frequency: random per-branch phase share 1 - exp(-7 f dx / U), dx ~ 1 m
    let dec = 1. - exp(-7. * g.x / max(U0, 0.3));
    let ph = g.w + dec * 6.2831853 * hash1(bi, k);
    let th = 6.2831853 * g.x * (t - xAlong / max(U0, 0.3)) + ph;
    let h1 = steady(g.x / a.f.x, a.f.z);
    let h2 = steady(g.x / a.f.y, a.f.w);
    let gu = 2. * g.y / Ub * b.prm.x;
    let gv = g.z / Ub * b.prm.x;
    al += vec2f(h1.x * sin(th - h1.y), h2.x * sin(th - h2.y)) * gu;
    cr += vec2f(h1.x * sin(th + 1.9 - h1.y), h2.x * sin(th + 1.9 - h2.y)) * gv;
  }
  m.d1 = vec2f(Ast * (1. + al.x), Ast * cr.x);
  m.d2 = vec2f(P2 * Ast * (1. + al.y), P2 * Ast * cr.y);
  // Raindrops: Poisson arrivals in slots of dt (deterministic hash of branch and slot), sizes from the Marshall-Palmer
  // tail above Dmin, momentum m v_t(D) (Atlas 1973), tip impulse response of both modes scaled from Warp's 2.5 mm kick.
  let flux = u.gnd.w;
  let lam = flux * b.prm.y;
  if (lam > 0. && u.rain.y > 0.5) {
    let dt = u.rain.x;
    let pSlot = 1. - exp(-lam * dt);
    let g = -u.up.xyz;
    let gp = g - dot(g, axis) * axis;
    let kv = vec2f(dot(gp, e1), dot(gp, e2));
    let wd1 = w1 * sqrt(max(1. - a.f.z * a.f.z, 0.02));
    let wd2 = w2 * sqrt(max(1. - a.f.w * a.f.w, 0.02));
    let jNow = i32(floor(t / dt));
    let n = i32(u.rain.y);
    for (var i = 0; i < n; i++) {
      let j = jNow - i;
      let ju = u32(j + 1048576);
      if (hash1(bi * 7919u + 17u, ju) >= pSlot) { continue; }
      let tj = (f32(j) + hash1(bi * 104729u + 3u, ju)) * dt;
      let age = t - tj;
      if (age < 0.) { continue; }
      let D = min(u.rain.z - log(max(hash1(bi * 31u + 5u, ju), 1e-6)) / u.rain.w, 6.0);
      let vt = max(9.65 - 10.3 * exp(-0.6 * D), 0.5);
      let mom = 1000. * PI * pow(D * 1e-3, 3.) / 6. * vt;
      let r = mom / a.amp.w;
      let k1 = a.amp.y * r * a.x.w / max(a.x.y, 1e-3) * exp(-a.f.z * w1 * age) * sin(wd1 * age);
      let k2 = a.amp.y * r * (1. - a.x.w) / max(a.x.z, 1e-3) * exp(-a.f.w * w2 * age) * sin(wd2 * age);
      m.d1 += kv * k1;
      m.d2 += kv * k2;
      m.env += r * exp(-age / max(a.amp.z, 0.05));
    }
  }
  return m;
}
@compute @workgroup_size(64) fn csPalette(@builtin(global_invocation_id) gid: vec3u) {
  let nBr = arrayLength(&branches);
  let bi = gid.x;
  if (bi >= nBr) { return; }
  let b = branches[bi];
  let a = archs[u32(b.e1.w + 0.5)];
  let d = normalize(b.dir.xyz);
  let wPerp = u.wind.xyz - dot(u.wind.xyz, d) * d;
  var e1 = normalize(b.e1.xyz);
  if (length(wPerp) > 0.05) { e1 = normalize(wPerp); }
  let e2 = normalize(cross(d, e1));
  e1 = normalize(cross(e2, d));
  let nB = nBr * K_BONES;
  let L = b.anchor.w;
  let segL = L / f32(K_BONES);
  for (var ip = 0u; ip < 2u; ip++) {
    let t = u.res.z - f32(ip) * u.res.w;
    let m = evalModal(bi, b, a, t, e1, e2, d);
    var joint = b.anchor.xyz;
    for (var k = 0u; k < K_BONES; k++) {
      let s0 = f32(k) / f32(K_BONES);
      let s1 = f32(k + 1u) / f32(K_BONES);
      let dy1 = (prof1(a, s1) - prof1(a, s0)) / segL;   // slope per unit tip amplitude
      let dy2 = (prof2(s1) - prof2(s0)) / segL;
      let sl = m.d1 * dy1 + m.d2 * dy2;
      let dn = normalize(d + e1 * sl.x + e2 * sl.y);
      let q = normalize(vec4f(cross(d, dn), 1. + dot(d, dn)));
      palette[ip * nB + bi * K_BONES + k] = BonePose(q, vec4f(joint, m.env));
      joint += dn * segL;                                // inextensible chain
    }
  }
}
`;

// Splat skinning: posed centre (now and at shutter open), rotated normal, rotated covariance R Sigma R^T.
const SKIN_CS = /* wgsl */ `
${COMMON}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> branches: array<Branch>;
@group(0) @binding(3) var<storage, read_write> palette: array<BonePose>;
@group(0) @binding(4) var<storage, read_write> skinned: array<Skinned>;
@group(0) @binding(18) var<storage, read> splats: array<Splat>;
${SKIN}
@compute @workgroup_size(64) fn csSkin(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u32(u.flags.w)) { return; }
  let sp = splats[i];
  let a = skinPoint(sp.s0.xyz, sp.s5.x, sp.s5.y, false);
  let b = skinPoint(sp.s0.xyz, sp.s5.x, sp.s5.y, true);
  let R = quatToMat(qmul(a.q, sp.s2));
  let S = mat3x3f(R[0] * sp.s1.x, R[1] * sp.s1.y, R[2] * sp.s1.z);
  let Sg = S * transpose(S);
  var o: Skinned;
  o.p = vec4f(a.p, sp.s0.w);
  o.c0 = vec4f(Sg[0][0], Sg[0][1], Sg[0][2], Sg[1][1]);
  o.c1 = vec4f(Sg[1][2], Sg[2][2], a.env, sp.s5.z);
  o.pp = vec4f(b.p, 0.);
  o.n = vec4f(normalize(qrot(a.q, sp.s4.xyz)), sp.s4.w);
  skinned[i] = o;
}
`;

// Shadow lookups and the botanical BSDF. Used by the mesh fragment shader and the splat shading compute pass.
const SHADE = /* wgsl */ `
fn linDepth(si: u32, d: f32) -> f32 {
  let sl = u.slots[si];
  let n = sl.eye.w; let f = sl.fwd.w;
  if (sl.misc.x > 0.5) { return n + d * (f - n); }
  return n * f / max(f - d * (f - n), 1e-6);
}
// Share of each bin in front of a receiver at light-ray depth z: complete foreground bins count 1, the receiver's own
// bin counts f = (z - e_i) / (e_i+1 - e_i) (uniform density inside a bin), bins behind count 0.
fn binCov(t: TexelBins, z: f32) -> vec4f {
  return clamp((vec4f(z) - t.e0) / t.w, vec4f(0.), vec4f(1.));
}
// optical depth in front of a receiver at light-ray depth z, from the texel holding q (edges are per texel, so the
// bins are fetched unfiltered; the 24 PCSS taps do the filtering)
fn binTau(si: u32, q: vec2f, z: f32) -> vec3f {
  let dim = vec2f(textureDimensions(tBounds));
  let tx = vec2i(clamp(q * dim, vec2f(0.), dim - 1.));
  let t = texelBins(u.slots[si], textureLoad(tBounds, tx, i32(si), 0));
  if (!t.ok) { return vec3f(0.); }
  let cov = binCov(t, z);
  let r = textureLoad(tBinsR, tx, i32(si), 0);
  let g = textureLoad(tBinsG, tx, i32(si), 0);
  let b = textureLoad(tBinsB, tx, i32(si), 0);
  return vec3f(dot(r, cov), dot(g, cov), dot(b, cov));
}
// RGB visibility of one light at p: opaque blockers from the depth map (PCSS) times exp(-tau) of the thin-tissue and
// splat optical depth in front of the receiver, evaluated per area-light tap and averaged.
fn shadowAt(si: u32, p: vec3f, Ng: vec3f, L: vec3f, jit: f32) -> vec3f {
  let sl = u.slots[si];
  if (sl.ext.y < 0.5) { return vec3f(1.); }
  let ndl = abs(dot(Ng, L));
  let pb = p + Ng * sign(dot(Ng, L)) * mix(0.02, 0.006, ndl) + L * 0.006;
  let clip = sl.vp * vec4f(pb, 1.);
  if (clip.w <= 1e-4) { return vec3f(1.); }
  let ndc = clip.xyz / clip.w;
  let uv = vec2f(ndc.x * .5 + .5, .5 - ndc.y * .5);
  if (any(uv < vec2f(0.002)) || any(uv > vec2f(0.998)) || ndc.z <= 0. || ndc.z >= 1.) { return vec3f(1.); }
  let lin = dot(pb - sl.eye.xyz, sl.fwd.xyz);
  let zr = lin - sl.misc.y;
  let dim = vec2f(textureDimensions(tShadow));
  let texel = 1. / dim.x;
  var uvWorld = 2. * sl.ext.x;                       // world metres per unit uv at the receiver
  if (sl.misc.x < 0.5) { uvWorld = 2. * sl.ext.x * lin; }
  let rot = jit * 6.2831853;
  let ortho = sl.misc.x > 0.5;
  // blocker depth: opaque blockers from the depth map, translucent ones from the tau-weighted bin centres
  var searchUv = clamp(sl.ext.w * 1.5 / uvWorld, 2. * texel, 0.04);
  if (ortho) { searchUv = clamp(1.2 * sl.ext.w * (lin - sl.eye.w) / uvWorld, 2. * texel, 0.04); }
  var bSum = 0.; var bN = 0.;
  for (var i = 0; i < 12; i++) {
    let ang = f32(i) * 2.3999632 + rot;
    let q = uv + vec2f(cos(ang), sin(ang)) * sqrt((f32(i) + .5) / 12.) * searchUv;
    let zb = textureLoad(tShadow, vec2i(clamp(q * dim, vec2f(0.), dim - 1.)), i32(si), 0);
    if (zb < ndc.z - 1e-5) { bSum += linDepth(si, zb); bN += 1.; }
  }
  var blk = -1.;
  if (bN > 0.) { blk = bSum / bN; }
  let tx0 = vec2i(clamp(uv * dim, vec2f(0.), dim - 1.));
  let tb0 = texelBins(sl, textureLoad(tBounds, tx0, i32(si), 0));
  if (tb0.ok) {
    let tg = textureLoad(tBinsG, tx0, i32(si), 0) * binCov(tb0, zr);
    let tw = tg.x + tg.y + tg.z + tg.w;
    if (tw > 0.02) {
      let bb = dot(tg, tb0.e0 + 0.5 * tb0.w) / tw;
      blk = select(bb, min(blk, bb), blk > 0.);
    }
  }
  if (blk < 0.) { return vec3f(1.); }               // nothing between the light and the receiver
  var penW = sl.ext.w * max(lin - blk, 0.) / max(blk, 0.05);
  if (ortho) { penW = sl.ext.w * max(lin - blk, 0.); }
  let penUv = clamp(penW / uvWorld, texel, 0.05);
  var vis = vec3f(0.);
  for (var i = 0; i < 24; i++) {
    let ang = f32(i) * 2.3999632 + rot;
    let q = uv + vec2f(cos(ang), sin(ang)) * sqrt((f32(i) + .5) / 24.) * penUv;
    var vm = 1.;
    if (bN > 0.) { vm = textureSampleCompareLevel(tShadow, smpCmp, q, i32(si), ndc.z - 2e-5); }
    vis += vm * exp(-binTau(si, q, zr));
  }
  return vis / 24.;
}
fn sampleSdfAo(p: vec3f, N: vec3f) -> f32 {
  if (u.sdfMin.w < 0.5) { return 1.; }
  var occ = 0.; var w = 0.5;
  var steps = array<f32, 5>(0.03, 0.08, 0.17, 0.33, 0.6);
  for (var i = 0; i < 5; i++) {
    let h = steps[i];
    let q = p + N * h;
    let uvw = (q - u.sdfMin.xyz) / max(u.sdfMax.xyz - u.sdfMin.xyz, vec3f(1e-4));
    var d = 9.;
    if (all(uvw > vec3f(0.)) && all(uvw < vec3f(1.))) { d = textureSampleLevel(tSdf, smpLin, uvw, 0.).r; }
    occ += clamp((h - d) / h, 0., 1.) * w;
    w *= 0.55;
  }
  return clamp(1. - occ * u.sdfMax.w, 0.1, 1.);
}
fn ggxD(ndh: f32, a: f32) -> f32 { let a2 = a * a; let d = ndh * ndh * (a2 - 1.) + 1.; return a2 / max(PI * d * d, 1e-7); }
fn smithV(ndl: f32, ndv: f32, a: f32) -> f32 {
  let a2 = a * a;
  return 0.5 / max(ndl * sqrt(ndv * ndv * (1. - a2) + a2) + ndv * sqrt(ndl * ndl * (1. - a2) + a2), 1e-5);
}
fn schlick(f0: f32, c: f32) -> f32 { return f0 + (1. - f0) * pow(clamp(1. - c, 0., 1.), 5.); }
struct Surf { p: vec3f, N: vec3f, Ng: vec3f, V: vec3f, alb: vec3f, rough: f32, transl: f32, wetAff: f32, env: f32, ao: f32 };
// Returns linear radiance towards V. mi = material index.
fn shadeBotany(s: Surf, mi: u32, jit: f32) -> vec3f {
  let m = mats[mi];
  let wet = clamp(u.sky.w * s.wetAff, 0., 1.);
  // water film: drops bead on waxy cuticles (beading) and soak into porous moss/bark (porosity)
  let film = wet * mix(m.wet.y, 1., m.wet.x);
  // Lekner-Dorf darkening of the wetted base (internal reflectance of the water layer ~0.6)
  let aw = s.alb * 0.4 / (vec3f(1.) - 0.6 * s.alb);
  let alb = mix(s.alb, aw, wet * m.wet.x);
  let rough = clamp(mix(s.rough, s.rough * 0.7, wet * 0.5), 0.08, 1.);
  let ac = max(rough * rough, 0.004);
  let coatA = max(m.wet.w * m.wet.w, 0.002);
  let sig = m.bsdf.y;
  let onA = 1. - 0.5 * sig * sig / (sig * sig + 0.33);
  let onB = 0.45 * sig * sig / (sig * sig + 0.09);
  let ndv = max(dot(s.N, s.V), 0.02);
  let leafT = m.trans.rgb * pow(alb / max(luma(alb), 0.02), vec3f(0.5));
  let fcV = schlick(0.0204, ndv) * film;
  var col = vec3f(0.);
  let nL = u32(u.horizon.w);
  for (var i = 0u; i < nL; i++) {
    let Lt = u.lights[i];
    if (Lt.prm.w < 0.5) { continue; }
    var L = vec3f(0.); var E = vec3f(0.);
    if (Lt.pos.w > 1.5) {
      L = normalize(Lt.pos.xyz); E = Lt.col.rgb;
    } else {
      let toL = Lt.pos.xyz - s.p;
      let d2 = max(dot(toL, toL), 1e-4);
      L = toL * inverseSqrt(d2);
      E = Lt.col.rgb / d2;
      if (Lt.prm.z > 0.) { let x = sqrt(d2) / Lt.prm.z; E *= clamp(1. - x * x * x * x, 0., 1.); }
      if (Lt.pos.w > 0.5) { E *= smoothstep(Lt.dir.w, Lt.prm.y, dot(-L, normalize(Lt.dir.xyz))); }
    }
    if (max(E.r, max(E.g, E.b)) < 1e-6) { continue; }
    var sh = vec3f(1.);
    if (Lt.prm.x > -0.5) { sh = shadowAt(u32(Lt.prm.x), s.p, s.Ng, L, jit); }
    let ndl = dot(s.N, L);
    let H = normalize(L + s.V);
    let ndh = max(dot(s.N, H), 0.);
    let vdh = max(dot(s.V, H), 0.);
    var front = vec3f(0.);
    if (ndl > 0.) {
      // Oren-Nayar rough diffuse
      let sv = dot(L, s.V) - ndl * ndv;
      let tv = select(1., max(ndl, ndv), sv > 0.);
      let fd = alb / PI * (onA + onB * max(sv, 0.) / tv);
      // GGX cuticle wax and the water-film coat (energy taken from the layers under it)
      let fc = schlick(0.0204, vdh) * film;
      let spec = ggxD(ndh, ac) * smithV(ndl, ndv, ac) * schlick(m.wet.z, vdh);
      let coat = ggxD(ndh, coatA) * smithV(ndl, ndv, coatA) * fc;
      front = (fd * (1. - m.wet.z) + vec3f(spec)) * (1. - fc) * (1. - fcV) + vec3f(coat);
      front *= ndl;
    }
    // thin-leaf transmission: light entering the far side, diffused through the blade (wrap) plus the forward lobe
    let lt = normalize(L + s.N * 0.25);
    let fwd = pow(clamp(dot(s.V, -lt), 0., 1.), 6.) * 1.5;
    let diffT = max(-ndl, 0.) / PI;
    let trans = leafT * (diffT + fwd * max(-ndl, 0.15)) * m.bsdf.z * s.transl;
    col += E * (front + trans) * sh;
  }
  // overcast sky (zenith/horizon/ground hemisphere), its transmission through the blade, and its coat reflection
  let up = dot(s.N, u.up.xyz);
  let skyN = mix(u.horizon.rgb, u.sky.rgb, clamp(up, 0., 1.));
  let irr = mix(u.gnd.rgb, skyN, clamp(up * 0.5 + 0.5, 0., 1.));
  let irrBack = mix(u.gnd.rgb, mix(u.horizon.rgb, u.sky.rgb, clamp(-up, 0., 1.)), clamp(-up * 0.5 + 0.5, 0., 1.));
  let R = reflect(-s.V, s.N);
  let skyR = mix(u.horizon.rgb, u.sky.rgb, clamp(dot(R, u.up.xyz), 0., 1.));
  let amb = alb * irr * (1. - m.wet.z) * (1. - fcV) + leafT * irrBack * m.bsdf.z * s.transl * 0.5
          + skyR * (fcV + schlick(m.wet.z, ndv) * (1. - rough) * 0.3) * (1. - rough * 0.82);
  // raindrop recoil: shaken water catches more of the sky for a moment (film renewed at the tip)
  let shake = clamp(s.env * 0.15, 0., 0.3) * film;
  return col + amb * s.ao + skyR * shake * 0.05;
}
`;

const SCENE_BINDINGS = /* wgsl */ `
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> branches: array<Branch>;
@group(0) @binding(3) var<storage, read> palette: array<BonePose>;
@group(0) @binding(5) var<storage, read> mats: array<Mat>;
@group(0) @binding(11) var tShadow: texture_depth_2d_array;
@group(0) @binding(12) var tBinsR: texture_2d_array<f32>;
@group(0) @binding(19) var tBinsG: texture_2d_array<f32>;
@group(0) @binding(20) var tBinsB: texture_2d_array<f32>;
@group(0) @binding(13) var smpCmp: sampler_comparison;
@group(0) @binding(14) var smpLin: sampler;
@group(0) @binding(15) var tSdf: texture_3d<f32>;
@group(0) @binding(21) var tBounds: texture_2d_array<f32>;
`;

// Splat lighting, once per splat per frame (after the shadow passes).
const SHADE_CS = /* wgsl */ `
${COMMON}
${SCENE_BINDINGS}
@group(0) @binding(4) var<storage, read> skinned: array<Skinned>;
@group(0) @binding(16) var<storage, read_write> rad: array<vec4f>;
@group(0) @binding(18) var<storage, read> splats: array<Splat>;
${SHADE}
@compute @workgroup_size(64) fn csShade(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u32(u.flags.w)) { return; }
  let k = skinned[i];
  let sp = splats[i];
  var s: Surf;
  s.p = k.p.xyz;
  s.V = normalize(-k.p.xyz);
  var N = k.n.xyz;
  if (dot(N, s.V) < 0.) { N = -N; }
  s.N = N; s.Ng = N;
  s.alb = sp.s3.rgb; s.rough = k.n.w; s.transl = sp.s3.w; s.wetAff = sp.s1.w; s.env = k.c1.z;
  s.ao = sampleSdfAo(s.p, N);
  let mi = 4u + u32(clamp(k.c1.w, 0., 3.));
  let dbg = u32(u.flags.y);
  var c = shadeBotany(s, mi, hash1(i, 7u));
  if (dbg == 1u) { c = s.alb; } else if (dbg == 2u) { c = N * .5 + .5; }
  else if (dbg == 3u && u.lights[0].prm.x > -0.5) { c = shadowAt(0u, s.p, N, normalize(u.lights[0].pos.xyz - s.p), 0.5); }
  rad[i] = vec4f(c, k.p.w);
}
`;

// Elliptical splat footprint: the 2x3 Jacobian of ndc from the full projection matrix (works for the camera,
// perspective lights and orthographic lights alike), Sigma projected to pixels, 3-sigma quad.
const EWA = /* wgsl */ `
struct Quad { pos: vec4f, ok: bool, q: vec2f };
fn ewaQuad(M: mat4x4f, p: vec3f, c0: vec4f, c1: vec4f, res: vec2f, corner: vec2f, maxPx: f32) -> Quad {
  var o: Quad; o.ok = false; o.q = corner;
  let clip = M * vec4f(p, 1.);
  if (clip.w <= 0.05) { return o; }
  let ndc = clip.xyz / clip.w;
  if (ndc.z <= 0. || ndc.z >= 1. || any(abs(ndc.xy) > vec2f(1.3))) { return o; }
  let r0 = vec3f(M[0].x, M[1].x, M[2].x);
  let r1 = vec3f(M[0].y, M[1].y, M[2].y);
  let r3 = vec3f(M[0].w, M[1].w, M[2].w);
  let jx = (r0 - ndc.x * r3) / clip.w * (0.5 * res.x);
  let jy = (r1 - ndc.y * r3) / clip.w * (0.5 * res.y);
  let Sx = vec3f(c0.x * jx.x + c0.y * jx.y + c0.z * jx.z, c0.y * jx.x + c0.w * jx.y + c1.x * jx.z, c0.z * jx.x + c1.x * jx.y + c1.y * jx.z);
  let Sy = vec3f(c0.x * jy.x + c0.y * jy.y + c0.z * jy.z, c0.y * jy.x + c0.w * jy.y + c1.x * jy.z, c0.z * jy.x + c1.x * jy.y + c1.y * jy.z);
  let a = dot(jx, Sx) + 0.3; let b = dot(jx, Sy); let c = dot(jy, Sy) + 0.3;   // + 0.3 px^2 low-pass
  let mid = 0.5 * (a + c);
  let det = max(a * c - b * b, 1e-6);
  let disc = sqrt(max(mid * mid - det, 0.));
  let l1 = mid + disc; let l2 = max(mid - disc, 0.1);
  var ev1 = vec2f(1., 0.);
  if (abs(b) > 1e-6) { ev1 = normalize(vec2f(b, l1 - a)); } else if (c > a) { ev1 = vec2f(0., 1.); }
  let ev2 = vec2f(-ev1.y, ev1.x);
  let rr1 = min(3. * sqrt(l1), maxPx);
  let rr2 = min(3. * sqrt(l2), maxPx);
  let px = ev1 * corner.x * rr1 + ev2 * corner.y * rr2;
  o.pos = vec4f(ndc.xy + px * 2. / res, ndc.z, 1.);
  // gaussian coordinates in sigma units (accounting for a clamped radius)
  o.q = corner * vec2f(rr1 / max(sqrt(l1), 1e-4), rr2 / max(sqrt(l2), 1e-4));
  o.ok = true;
  return o;
}
fn corner(i: u32) -> vec2f {
  var c = array<vec2f, 6>(vec2f(-1., -1.), vec2f(1., -1.), vec2f(1., 1.), vec2f(-1., -1.), vec2f(1., 1.), vec2f(-1., 1.));
  return c[i];
}
`;

const MESH_VIN = /* wgsl */ `
struct VIn { @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) uv: vec2f, @location(3) at: vec4f, @location(4) vc: vec4f };
// vc: per-vertex albedo (sRGB, a = 1) for real-geometry organs; a = 0 -> albedo/alpha from the organ's texture
`;

// Mesh into the light's depth map (alpha-tested, so frond cut-outs cast leaflet shadows).
const MESH_SHADOW = /* wgsl */ `
${COMMON}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> branches: array<Branch>;
@group(0) @binding(3) var<storage, read> palette: array<BonePose>;
@group(0) @binding(5) var<storage, read> mats: array<Mat>;
@group(0) @binding(6) var smpTex: sampler;
@group(0) @binding(7) var tFernA: texture_2d<f32>;
@group(0) @binding(8) var tSitkaA: texture_2d<f32>;
@group(1) @binding(0) var<uniform> slotIx: vec4u;
@group(1) @binding(1) var tBoundsIn: texture_2d_array<f32>;
${SKIN}
${MESH_VIN}
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) mat: u32, @location(2) lin: f32, @location(3) @interpolate(flat) vca: f32 };
@vertex fn vs(v: VIn) -> VO {
  var o: VO;
  let sk = skinPoint(v.pos, v.at.x, v.at.y, false);
  let sl = u.slots[slotIx.x];
  o.pos = sl.vp * vec4f(sk.p, 1.);
  o.lin = dot(sk.p - sl.eye.xyz, sl.fwd.xyz);
  o.uv = v.uv;
  o.mat = u32(v.at.w + 0.5);
  o.vca = v.vc.a;
  if (u32(u.flags.x) == 2u) { o.pos = vec4f(2., 2., 2., 1.); }
  return o;
}
fn isThin(mi: u32) -> bool { let t = mats[mi].trans.rgb; return t.r + t.g + t.b > 0.; }
// opaque organs (wood) -> depth map
@fragment fn fs(i: VO) {
  let a0 = textureSample(tFernA, smpTex, i.uv).a;
  let a1 = textureSample(tSitkaA, smpTex, i.uv).a;
  let cut = mats[i.mat].tint.w;
  let a = select(select(a0, a1, i.mat == 2u), 1., i.vca > 0.5);
  if (isThin(i.mat) || (cut > 0. && a < cut)) { discard; }
}
fn thinCoverage(i: VO) -> f32 {
  let a0 = textureSample(tFernA, smpTex, i.uv).a;
  let a1 = textureSample(tSitkaA, smpTex, i.uv).a;
  return select(select(a0, a1, i.mat == 2u), 1., mats[i.mat].tint.w <= 0. || i.vca > 0.5);
}
// thin tissue -> per-texel depth bounds (min blend: r = zmin - e0, g = -(zmax - e0))
@fragment fn fsBounds(i: VO) -> @location(0) vec4f {
  let c = thinCoverage(i);
  if (!isThin(i.mat) || c < 0.004) { discard; }
  let z = i.lin - u.slots[slotIx.x].edges.x;
  return vec4f(z, -z, 0., 0.);
}
// thin tissue -> the bin of this texel holding its light-ray depth, tau = -ln(max(eps, 1 - c (1 - t))) per channel
struct BO { @location(0) r: vec4f, @location(1) g: vec4f, @location(2) b: vec4f };
@fragment fn fsBins(i: VO) -> BO {
  var o: BO;
  let c = thinCoverage(i);
  if (!isThin(i.mat) || c < 0.004) { discard; }
  let tau = -log(max(vec3f(1e-4), vec3f(1.) - c * (vec3f(1.) - mats[i.mat].trans.rgb)));
  let sl = u.slots[slotIx.x];
  let t = texelBins(sl, textureLoad(tBoundsIn, vec2i(i.pos.xy), i32(slotIx.x), 0));
  var oh = vec4f(0.);
  oh[clamp(i32(floor((i.lin - t.e0.x) / t.w)), 0, 3)] = 1.;
  o.r = oh * tau.r; o.g = oh * tau.g; o.b = oh * tau.b;
  return o;
}
`;

// Splats into the light's 4-bin optical-depth maps (additive): the Gaussian's extent along the light ray is split
// over the bins with normal-CDF differences; tau = -ln(max(eps, 1 - alpha (1 - t))) per channel.
const SPLAT_SHADOW = /* wgsl */ `
${COMMON}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(4) var<storage, read> skinned: array<Skinned>;
@group(0) @binding(5) var<storage, read> mats: array<Mat>;
@group(1) @binding(0) var<uniform> slotIx: vec4u;
@group(1) @binding(1) var tBoundsIn: texture_2d_array<f32>;
${EWA}
struct VO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) w: vec4f, @location(2) @interpolate(flat) tr: vec4f };
@vertex fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VO {
  var o: VO;
  o.pos = vec4f(2., 2., 2., 1.);
  if (u32(u.flags.x) == 1u) { return o; }
  let k = skinned[iid];
  let sl = u.slots[slotIx.x];
  let qd = ewaQuad(sl.vp, k.p.xyz, k.c0, k.c1, vec2f(f32(slotIx.y)), corner(vid), 48.);
  if (!qd.ok) { return o; }
  o.pos = qd.pos; o.q = qd.q;
  let f = sl.fwd.xyz;
  let Sf = vec3f(k.c0.x * f.x + k.c0.y * f.y + k.c0.z * f.z, k.c0.y * f.x + k.c0.w * f.y + k.c1.x * f.z, k.c0.z * f.x + k.c1.x * f.y + k.c1.y * f.z);
  let sz = sqrt(max(dot(f, Sf), 1e-8));
  let mu = dot(k.p.xyz - sl.eye.xyz, f);
  o.w = vec4f(mu, sz, 0., 0.);              // the bin split is per texel, done in the fragment shader
  o.tr = vec4f(mats[4u + u32(clamp(k.c1.w, 0., 3.))].trans.rgb, k.p.w);
  return o;
}
struct BO { @location(0) r: vec4f, @location(1) g: vec4f, @location(2) b: vec4f };
@fragment fn fsBounds(i: VO) -> @location(0) vec4f {
  let r2 = dot(i.q, i.q);
  if (r2 > 9.) { discard; }
  if (min(i.tr.w * exp(-0.5 * r2), 0.995) < 0.004) { discard; }
  let e = u.slots[slotIx.x].edges.x;
  return vec4f(i.w.x - 2. * i.w.y - e, -(i.w.x + 2. * i.w.y - e), 0., 0.);
}
@fragment fn fs(i: VO) -> BO {
  let r2 = dot(i.q, i.q);
  if (r2 > 9.) { discard; }
  let al = min(i.tr.w * exp(-0.5 * r2), 0.995);
  if (al < 0.004) { discard; }
  let tau = -log(max(vec3f(1e-4), vec3f(1.) - al * (vec3f(1.) - i.tr.rgb)));
  let t = texelBins(u.slots[slotIx.x], textureLoad(tBoundsIn, vec2i(i.pos.xy), i32(slotIx.x), 0));
  let mu = i.w.x; let sz = i.w.y;
  let c = vec3f(phi((t.e0.y - mu) / sz), phi((t.e0.z - mu) / sz), phi((t.e0.w - mu) / sz));
  // first and last bins take the tails (nothing is lost outside the texel's range)
  let w = vec4f(c.x, c.y - c.x, c.z - c.y, 1. - c.z);
  var o: BO;
  o.r = w * tau.r; o.g = w * tau.g; o.b = w * tau.b;
  return o;
}
`;

const MAIN_BINDINGS = /* wgsl */ `
${SCENE_BINDINGS}
@group(0) @binding(4) var<storage, read> skinned: array<Skinned>;
@group(0) @binding(6) var smpTex: sampler;
@group(0) @binding(7) var tFernA: texture_2d<f32>;
@group(0) @binding(8) var tSitkaA: texture_2d<f32>;
@group(0) @binding(9) var tFernN: texture_2d<f32>;
@group(0) @binding(10) var tSitkaN: texture_2d<f32>;
@group(0) @binding(16) var<storage, read> rad: array<vec4f>;
@group(0) @binding(17) var<storage, read> order: array<u32>;
`;

function meshMainWgsl(msaa) {
  return /* wgsl */ `
${COMMON}
${MAIN_BINDINGS}
${SKIN}
${SHADE}
${MESH_VIN}
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) mat: u32,
  @location(4) vel: vec2f,
  @location(5) env: f32,
  @location(6) @interpolate(flat) bone: u32,
  @location(7) vc: vec4f,
};
@vertex fn vs(v: VIn) -> VO {
  var o: VO;
  let a = skinPoint(v.pos, v.at.x, v.at.y, false);
  let b = skinPoint(v.pos, v.at.x, v.at.y, true);
  let c = u.vp * vec4f(a.p, 1.);
  let cp = u.vp * vec4f(b.p, 1.);
  o.pos = c;
  o.wp = a.p;
  o.n = qrot(a.q, v.nrm);
  o.uv = v.uv;
  o.mat = u32(v.at.w + 0.5);
  o.vel = (c.xy / c.w - cp.xy / cp.w) * vec2f(0.5 * u.res.x, -0.5 * u.res.y);
  o.env = a.env;
  o.vc = v.vc;
  o.bone = u32(max(v.at.x, 0.)) * K_BONES + u32(clamp(v.at.y, 0., 0.999) * f32(K_BONES));
  if (u32(u.flags.x) == 2u) { o.pos = vec4f(2., 2., 2., 1.); }
  return o;
}
struct FO {
  @location(0) col: vec4f,
  @location(1) z: vec4f,        // linear camera z, coverage, shutter velocity px (host actor Z target layout)
  ${msaa ? '@builtin(sample_mask) mask: u32,' : ''}
};
fn cotangentFrame(N: vec3f, p: vec3f, uv: vec2f) -> mat3x3f {
  let dp1 = dpdx(p); let dp2 = dpdy(p); let du1 = dpdx(uv); let du2 = dpdy(uv);
  let dp2p = cross(dp2, N); let dp1p = cross(N, dp1);
  let T = dp2p * du1.x + dp1p * du2.x;
  let B = dp2p * du1.y + dp1p * du2.y;
  let im = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
  return mat3x3f(T * im, B * im, N);
}
@fragment fn fs(i: VO, @builtin(front_facing) ff: bool) -> FO {
  // all implicit-derivative work first (uniform control flow)
  let fa = textureSample(tFernA, smpTex, i.uv);
  let sa = textureSample(tSitkaA, smpTex, i.uv);
  let fnm = textureSample(tFernN, smpTex, i.uv).xyz;
  let snm = textureSample(tSitkaN, smpTex, i.uv).xyz;
  let isS = i.mat == 2u;
  let isBark = i.mat == 3u;
  var tex = select(fa, sa, isS);
  if (isBark) { tex = vec4f(0.16, 0.12, 0.09, 1.); }
  let useVc = i.vc.a > 0.5;
  if (useVc) { tex = vec4f(pow(i.vc.rgb, vec3f(2.2)), 1.); }
  let cut = select(mats[i.mat].tint.w, 0., useVc);
  let fw = max(fwidth(tex.a), 1e-4);
  var Ng = normalize(i.n);
  if (!ff) { Ng = -Ng; }
  let TBN = cotangentFrame(Ng, i.wp, i.uv);
  var o: FO;
  // alpha cut-out with coverage sharpening (no halo: textures are premultiplied, so edge colour is the leaf's own)
  var cov = 1.;
  if (cut > 0.) { cov = clamp((tex.a - cut) / fw + 0.5, 0., 1.); }
  ${msaa ? `
  let nS = u32(round(cov * 4.));
  if (nS == 0u) { discard; }
  let r = u32(hash1(u32(i.pos.x), u32(i.pos.y)) * 4.) & 3u;
  let m = (1u << nS) - 1u;
  o.mask = ((m << r) | (m >> (4u - r))) & 15u;` : `if (cov < 0.5) { discard; }`}
  let alb = select(tex.rgb / max(tex.a, 1e-3), tex.rgb, isBark || useVc) * select(mats[i.mat].tint.rgb, vec3f(1.), useVc);
  var nt = select(fnm, snm, isS) * 2. - 1.;
  if (isBark || useVc) { nt = vec3f(0., 0., 1.); }
  let N = normalize(TBN * vec3f(nt.xy * 0.8, max(nt.z, 0.2)));
  var s: Surf;
  s.p = i.wp; s.N = N; s.Ng = Ng; s.V = normalize(-i.wp); s.alb = alb;
  s.rough = mats[i.mat].bsdf.x; s.transl = 1.; s.wetAff = 1.; s.env = i.env;
  s.ao = sampleSdfAo(i.wp, Ng);
  var c = shadeBotany(s, i.mat, hash1(u32(i.pos.x) * 3u, u32(i.pos.y)));
  let dbg = u32(u.flags.y);
  if (dbg == 1u) { c = alb; } else if (dbg == 2u) { c = N * .5 + .5; }
  else if (dbg == 3u && u.lights[0].prm.x > -0.5) { c = shadowAt(0u, i.wp, Ng, normalize(u.lights[0].pos.xyz - i.wp), 0.5); }
  else if (dbg == 4u) { c = vec3f(hash1(i.bone, 1u), hash1(i.bone, 2u), hash1(i.bone, 3u)); }
  o.col = vec4f(c, 1.);
  o.z = vec4f(i.wp.z, 1., i.vel);
  return o;
}
`;
}

const SPLAT_MAIN = /* wgsl */ `
${COMMON}
${MAIN_BINDINGS}
${EWA}
struct VO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) col: vec4f, @location(2) @interpolate(flat) zv: vec4f };
@vertex fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VO {
  var o: VO;
  o.pos = vec4f(2., 2., 2., 1.);
  if (u32(u.flags.x) == 1u) { return o; }
  let id = order[iid];
  let k = skinned[id];
  let qd = ewaQuad(u.vp, k.p.xyz, k.c0, k.c1, u.res.xy, corner(vid), 96.);
  if (!qd.ok) { return o; }
  o.pos = qd.pos; o.q = qd.q;
  o.col = rad[id];
  let c = u.vp * vec4f(k.p.xyz, 1.); let cp = u.vp * vec4f(k.pp.xyz, 1.);
  o.zv = vec4f(k.p.z, 1., (c.xy / c.w - cp.xy / cp.w) * vec2f(0.5 * u.res.x, -0.5 * u.res.y));
  return o;
}
struct FO { @location(0) col: vec4f, @location(1) z: vec4f };
@fragment fn fs(i: VO) -> FO {
  let r2 = dot(i.q, i.q);
  if (r2 > 9.) { discard; }
  let a = min(i.col.a * exp(-0.5 * r2), 0.995);
  if (a < 0.004) { discard; }
  var o: FO;
  o.col = vec4f(i.col.rgb * a, a);       // premultiplied over
  o.z = i.zv * a;                         // host divides z.r and z.ba by z.g where z.g < 1
  return o;
}
`;

// Premultiply level 0 and box-filter premultiplied mips (keeps cut-out edges free of the background colour).
const MIP = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> cfg: vec4u;   // x: 1 = level 0 copy (y: 1 = premultiply), 0 = 2x2 average
struct V { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let p = vec2f(f32(i & 1u), f32(i >> 1u)) * 4. - 1.;
  return V(vec4f(p, 0., 1.));
}
@fragment fn fs(v: V) -> @location(0) vec4f {
  let d = vec2i(textureDimensions(src)) - 1;
  let p = vec2i(v.pos.xy);
  if (cfg.x == 1u) { let c = textureLoad(src, p, 0); return vec4f(c.rgb * select(1., c.a, cfg.y == 1u), c.a); }
  let q = p * 2;
  return 0.25 * (textureLoad(src, min(q, d), 0) + textureLoad(src, min(q + vec2i(1, 0), d), 0)
               + textureLoad(src, min(q + vec2i(0, 1), d), 0) + textureLoad(src, min(q + vec2i(1, 1), d), 0));
}
`;

/** WGSL a host can include to receive botany shadows (needs COMMON's Slot/U layout and the shadow bindings). */
export const BOTANY_SHADOW_WGSL = SHADE;
export const BOTANY_COMMON_WGSL = COMMON;
export const BOTANY_MESH_MAIN_WGSL = meshMainWgsl;
export const BOTANY_SOURCES = { COMMON, SKIN, PALETTE_CS, SKIN_CS, SHADE, SHADE_CS, EWA, MESH_SHADOW, SPLAT_SHADOW, SPLAT_MAIN, MIP };

// ---------------------------------------------------------------------------------------------------------------
// CPU side
// ---------------------------------------------------------------------------------------------------------------
const norm3 = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];

/** Column-major view matrix with basis rows (right, up, forward) - "z forward" like the camera space. */
function viewMat(eye, fwd, upRef) {
  const f = norm3(fwd);
  let r = cross3(upRef, f);
  if (Math.hypot(...r) < 1e-4) r = cross3([1, 0, 0], f);
  r = norm3(r);
  const up = cross3(f, r);
  const m = new Float32Array(16);
  m[0] = r[0]; m[4] = r[1]; m[8] = r[2]; m[12] = -dot3(r, eye);
  m[1] = up[0]; m[5] = up[1]; m[9] = up[2]; m[13] = -dot3(up, eye);
  m[2] = f[0]; m[6] = f[1]; m[10] = f[2]; m[14] = -dot3(f, eye);
  m[15] = 1;
  return m;
}
function mul4(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s;
  }
  return o;
}
function perspZ(tanHalf, near, far) {           // z-forward, depth 0..1
  const m = new Float32Array(16), c = 1 / tanHalf;
  m[0] = c; m[5] = c; m[10] = far / (far - near); m[14] = -far * near / (far - near); m[11] = 1;
  return m;
}
function orthoZ(halfW, near, far) {
  const m = new Float32Array(16);
  m[0] = 1 / halfW; m[5] = 1 / halfW; m[10] = 1 / (far - near); m[14] = -near / (far - near); m[15] = 1;
  return m;
}
/** Camera clip matrix for the plate camera: ndc = 2 f fit xy / z, depth 0..1 over [near, far]. */
export function cameraClipMatrix(cam) {
  const m = new Float32Array(16), fit = cam.fit ?? [1, 1], n = cam.near ?? 0.1, f = cam.far ?? 400;
  m[0] = 2 * cam.fx * fit[0]; m[5] = 2 * cam.fy * fit[1];
  m[10] = f / (f - n); m[14] = -f * n / (f - n); m[11] = 1;
  return m;
}

/** Kaimal along-wind spectrum discretised into 8 log-spaced components (amplitudes in m/s), v' at 0.8 sigma_u. */
export function gustSpectrum(U, { z = 2.0, intensity = 0.32, fMin = 0.03, fMax = 3.2, seed = 9 } = {}) {
  const out = new Float32Array(32);
  if (U < 0.05) return out;
  const sig2 = (intensity * U) ** 2;
  let s = seed >>> 0;
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  const lr = Math.log(fMax / fMin) / 8;
  for (let k = 0; k < 8; k++) {
    const f = fMin * Math.exp(lr * (k + 0.5));
    const df = fMin * (Math.exp(lr * (k + 1)) - Math.exp(lr * k));
    const S = (sig2 / 6) * 102 * (z / U) / Math.pow(1 + 33 * f * z / U, 5 / 3);
    const a = Math.sqrt(2 * S * df);
    out.set([f, a, 0.8 * a, rnd() * 6.2831853], k * 4);
  }
  return out;
}

/** Marshall-Palmer raindrop flux above Dmin (drops m^-2 s^-1) and slope Lambda (1/mm) for rain rate R (mm/h). */
export function raindropFlux(R, Dmin = 1.8) {
  if (!(R > 0)) return { flux: 0, Lambda: 4 };
  const Lambda = 4.1 * Math.pow(R, -0.21), N0 = 8000;   // m^-3 mm^-1
  let flux = 0; const dD = 0.02;
  for (let D = Dmin; D < 6; D += dD) flux += N0 * Math.exp(-Lambda * D) * Math.max(9.65 - 10.3 * Math.exp(-0.6 * D), 0) * dD;
  return { flux, Lambda };
}

function impulsePeak(f, zeta) {                    // peak of e^{-zeta w t} sin(w_d t)
  const w = 2 * Math.PI * f, wd = w * Math.sqrt(Math.max(1 - zeta * zeta, 0.02));
  const t = Math.atan2(wd, zeta * w) / wd;
  return Math.exp(-zeta * w * t) * Math.sin(wd * t);
}

async function fetchBuf(url) { const r = await fetch(url); if (!r.ok) throw new Error(`botany: ${url} ${r.status}`); return r.arrayBuffer(); }
async function fetchJson(url) { const r = await fetch(url); if (!r.ok) throw new Error(`botany: ${url} ${r.status}`); return r.json(); }
async function fetchBitmap(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(`botany: ${url} ${r.status}`);
  return createImageBitmap(await r.blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
}

/** Parse BOT2 (12 floats / vertex: pos3 nrm3 uv2 branch arc archetype mat) or BOTM (14 floats, legacy). */
export function parseBotanyMesh(ab) {
  const dv = new DataView(ab);
  const tag = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const nv = dv.getUint32(4, true), nt = dv.getUint32(8, true);
  if (tag !== 'BOT2' && tag !== 'BOT3') throw new Error(`botany: mesh tag ${tag} (expected BOT2/BOT3)`);
  const fl = tag === 'BOT3' ? 13 : 12;
  const src = new Float32Array(ab, 12, nv * fl);
  // runtime layout: 13 floats (BOT2 + packed RGBA8 albedo; 0 = use the organ texture)
  const verts = new Float32Array(nv * 13);
  if (fl === 13) verts.set(src); else for (let i = 0; i < nv; i++) verts.set(src.subarray(i * 12, i * 12 + 12), i * 13);
  const idx = new Uint32Array(ab.slice(12 + nv * fl * 4, 12 + nv * fl * 4 + nt * 12));
  return { verts, idx, nv, nt };
}

/** Parse GSP2 (96 B, s5 = branch, arc, kind, cuticle) or legacy GSPL (s5 = anchor xyz, kind; bound to the nearest branch). */
export function parseSplats(ab, branches) {
  const dv = new DataView(ab);
  const tag = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const n = dv.getUint32(4, true);
  const f = new Float32Array(ab.slice(8, 8 + n * 96));
  if (tag === 'GSP2') return { data: f, n };
  if (tag !== 'GSPL') throw new Error(`botany: splat tag ${tag}`);
  for (let i = 0; i < n; i++) {
    const o = i * 24 + 20, a = [f[o], f[o + 1], f[o + 2]], kind = f[o + 3];
    let best = -1, bestD = 0.5, bestS = 0;
    for (const b of branches) {
      const rel = sub3(a, b.anchor_cam), L = b.length_m, t = Math.min(Math.max(dot3(rel, b.dir_cam), 0), L);
      const d = Math.hypot(...sub3(rel, b.dir_cam.map((x) => x * t)));
      if (d < bestD) { bestD = d; best = b.id; bestS = t / L; }
    }
    f[o] = best; f[o + 1] = bestS; f[o + 2] = kind; f[o + 3] = 0.3;
  }
  return { data: f, n };
}

/**
 * createBotanyEngine(device, opts)
 *   opts.baseUrl      bundle folder ('scenes/03-forest-house/bundle/'); botany_meta.json is read from it
 *   opts.meta/mesh/modes/splats/textures   pre-loaded data instead of fetching (ArrayBuffers / ImageBitmaps / objects)
 *   opts.splatFile    optional splat binary relative to baseUrl (GSP2 or GSPL)
 *   opts.camera       { fx, fy, fit:[x,y], near, far }; opts.up camera-space up vector
 *   opts.colorFormats ['rgba16float','rgba16float'] (colour, actor Z), opts.depthFormat 'depth24plus', opts.sampleCount 4
 *   opts.shadowRes    1024; opts.sdf { view, min:[x,y,z], max:[x,y,z], strength } optional SDF volume (filterable .r = metres)
 *   opts.materials    override of DEFAULT_MATS rows
 */
export async function createBotanyEngine(device, opts = {}) {
  const base = opts.baseUrl ?? '';
  const colorFormats = opts.colorFormats ?? ['rgba16float', 'rgba16float'];
  const depthFormat = opts.depthFormat ?? 'depth24plus';
  const sampleCount = opts.sampleCount ?? 4;
  const SHR = opts.shadowRes ?? 1024;
  const up = norm3(opts.up ?? [0.006898, 0.99726, -0.07366]);
  let camera = { fx: 0.484, fy: 0.867, fit: [1, 1], near: 0.1, far: 400, width: 1920, height: 1080, ...(opts.camera ?? {}) };

  const meta = opts.meta ?? await fetchJson(base + 'botany_meta.json');
  const modes = opts.modes ?? await fetchJson(base + (meta.modes_file ?? 'botany_modes.json'));
  const mesh = parseBotanyMesh(opts.mesh ?? await fetchBuf(base + (meta.mesh_file ?? 'botany_v2_mesh.bin')));
  const splatFile = opts.splatFile ?? meta.splat_file ?? null;
  const splatAb = opts.splats ?? (splatFile ? await fetchBuf(base + splatFile) : null);
  const tx = Object.fromEntries(Object.entries(meta.textures ?? {}).map(([k, v]) => [k, (meta.texture_base ?? '') + v]));
  const bm = opts.textures ?? {};
  const [fernA, fernN, sitkaA, sitkaN] = await Promise.all([
    bm.fern_rgba ?? fetchBitmap(base + tx.fern_rgba), bm.fern_nrm ?? fetchBitmap(base + tx.fern_nrm),
    bm.sitka_rgba ?? fetchBitmap(base + tx.sitka_rgba), bm.sitka_nrm ?? fetchBitmap(base + tx.sitka_nrm)]);

  // ---- branches and archetypes ----
  const archNames = opts.archetypeNames ?? meta.archetype_names?.slice(0, 4) ?? DEFAULT_ARCHETYPES;
  const archRows = new Float32Array(archNames.length * 24);
  archNames.forEach((name, i) => {
    const a = modes.archetypes[name] ?? modes.archetypes[DEFAULT_ARCHETYPES[0]];
    const prof = a.mode1_profile_12 ?? Array.from({ length: 12 }, (_, k) => (k / 11) ** 2);
    const w1 = a.f1_hz, w2 = a.f2_hz, mode1Share = 1 / (1 + w1 / w2);
    const refMom = 1000 * Math.PI * (2.5e-3) ** 3 / 6 * (modes.raindrop_v_ms ?? 7.4);
    archRows.set([a.f1_hz, a.f2_hz, a.zeta1, a.zeta2,
      a.gust_6p5ms_tip_m, (a.raindrop_2p5mm_kick_mm ?? 0) * 1e-3, a.raindrop_recoil_tau_s ?? 0.3, refMom,
      ...prof.slice(0, 12),
      0.03, impulsePeak(a.f1_hz, a.zeta1), impulsePeak(a.f2_hz, a.zeta2), mode1Share], i * 24);
  });
  const branches = meta.branches;
  const nBr = Math.max(branches.length, 1);
  const brRows = new Float32Array(nBr * 16);
  branches.forEach((b, i) => {
    const d = norm3(b.dir_cam), name = archNames[b.archetype] ?? archNames[0], site = ARCH_SITE[name] ?? { exposure: 0.7, catchW: 0.1 };
    let e1 = cross3(d, up); if (Math.hypot(...e1) < 1e-3) e1 = cross3(d, [1, 0, 0]); e1 = norm3(cross3(e1, d));
    const horiz = Math.sqrt(Math.max(1 - dot3(d, up) ** 2, 0.05));
    brRows.set([...b.anchor_cam, b.length_m, ...d, b.phase ?? 0, ...e1, b.archetype,
      b.exposure ?? site.exposure, b.catchment_m2 ?? b.length_m * site.catchW * horiz, b.load_scale ?? 1, 0], i * 16);
  });
  const nBones = nBr * BOTANY_BONES_PER_BRANCH;

  // ---- splats ----
  const sp = splatAb ? parseSplats(splatAb, branches) : null;
  const nSplats = sp?.n ?? 0;
  let order = new Uint32Array(Math.max(nSplats, 1));
  if (nSplats) {     // locked camera at the origin: back-to-front once
    const dist = new Float32Array(nSplats);
    for (let i = 0; i < nSplats; i++) { const o = i * 24; dist[i] = Math.hypot(sp.data[o], sp.data[o + 1], sp.data[o + 2]); }
    order = Uint32Array.from({ length: nSplats }, (_, i) => i).sort((a, b) => dist[b] - dist[a]);
  }

  // ---- bounds (for light frusta) ----
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  const grow = (x, y, z) => { lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z); hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); hi[2] = Math.max(hi[2], z); };
  for (let i = 0; i < mesh.nv; i++) grow(mesh.verts[i * 13], mesh.verts[i * 13 + 1], mesh.verts[i * 13 + 2]);
  for (let i = 0; i < nSplats; i++) grow(sp.data[i * 24], sp.data[i * 24 + 1], sp.data[i * 24 + 2]);
  const canopyPts = [];
  for (let i = 0; i < mesh.nv; i += 7) canopyPts.push([mesh.verts[i * 13], mesh.verts[i * 13 + 1], mesh.verts[i * 13 + 2]]);
  for (let i = 0; i < nSplats; i += 5) canopyPts.push([sp.data[i * 24], sp.data[i * 24 + 1], sp.data[i * 24 + 2]]);
  const center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 + 0.6;

  // ---- GPU buffers ----
  const S = GPUBufferUsage;
  const mk = (data, usage) => { const b = device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 16) * 16), usage: usage | S.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
  const vbuf = mk(mesh.verts, S.VERTEX);
  const ibuf = mk(mesh.idx, S.INDEX);
  const brBuf = mk(brRows, S.STORAGE);
  const archBuf = mk(archRows, S.STORAGE);
  const matRows = new Float32Array((opts.materials ?? DEFAULT_MATS).flat(2));
  const matBuf = mk(matRows, S.STORAGE);
  const palBuf = device.createBuffer({ size: nBones * 2 * 32, usage: S.STORAGE });
  const splatBuf = mk(sp ? sp.data : new Float32Array(24), S.STORAGE);
  const skinBuf = device.createBuffer({ size: Math.max(nSplats, 1) * 80, usage: S.STORAGE });
  const radBuf = device.createBuffer({ size: Math.max(nSplats, 1) * 16, usage: S.STORAGE });
  const orderBuf = mk(order, S.STORAGE);
  const UB = 896;
  const uData = new Float32Array(UB / 4);
  const uBuf = device.createBuffer({ size: UB, usage: S.UNIFORM | S.COPY_DST });
  const slotBufs = [0, 1].map((i) => mk(new Uint32Array([i, SHR, 0, 0]), S.UNIFORM));

  // ---- textures ----
  const mipModule = device.createShaderModule({ code: MIP });
  const mipPipes = {};
  const mipPipe = (format) => mipPipes[format] ??= device.createRenderPipeline({ layout: 'auto', vertex: { module: mipModule }, fragment: { module: mipModule, targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
  const uploadTex = (bmp, srgb, premul) => {
    const format = srgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
    const levels = Math.floor(Math.log2(Math.max(bmp.width, bmp.height))) + 1;
    const stage = device.createTexture({ size: [bmp.width, bmp.height], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    device.queue.copyExternalImageToTexture({ source: bmp }, { texture: stage }, [bmp.width, bmp.height]);
    const tex = device.createTexture({ size: [bmp.width, bmp.height], format, mipLevelCount: levels, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    const enc = device.createCommandEncoder();
    const pipe = mipPipe(format);
    const temp = [];
    for (let l = 0; l < levels; l++) {
      const src = l === 0 ? stage.createView() : tex.createView({ baseMipLevel: l - 1, mipLevelCount: 1 });
      const mode = mk(new Uint32Array([l === 0 ? 1 : 0, premul ? 1 : 0, 0, 0]), S.UNIFORM); temp.push(mode);
      const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: src }, { binding: 1, resource: { buffer: mode } }] });
      const p = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView({ baseMipLevel: l, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(pipe); p.setBindGroup(0, bg); p.draw(3); p.end();
    }
    device.queue.submit([enc.finish()]);
    for (const b of temp) b.destroy();
    stage.destroy();
    return { tex };
  };
  const tFernA = uploadTex(fernA, true, true), tSitkaA = uploadTex(sitkaA, true, true);
  const tFernN = uploadTex(fernN, false, false), tSitkaN = uploadTex(sitkaN, false, false);
  const smpTex = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', maxAnisotropy: 8 });
  const smpLin = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const smpCmp = device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });
  const shadowTex = device.createTexture({ size: [SHR, SHR, BOTANY_MAX_SHADOWS], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  // three RGBA16F arrays: interval optical depth per bin for R, G and B (a single RGBA holds four scalar depths only)
  const binsTex = [0, 1, 2].map(() => device.createTexture({ size: [SHR, SHR, BOTANY_MAX_SHADOWS], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }));
  // per-texel depth bounds of thin tissue (r = zmin - e0, g = -(zmax - e0)), min-blended; sets each texel's bin edges
  const boundsTex = device.createTexture({ size: [SHR, SHR, BOTANY_MAX_SHADOWS], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  const boundsLayer = [0, 1].map((l) => boundsTex.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }));
  const boundsTarget = (l) => [{ view: boundsLayer[l], clearValue: [65000, 65000, 0, 0], loadOp: 'clear', storeOp: 'store' }];
  const shadowLayer = [0, 1].map((l) => shadowTex.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 }));
  const binsLayer = [0, 1].map((l) => binsTex.map((t) => t.createView({ dimension: '2d', baseArrayLayer: l, arrayLayerCount: 1 })));
  const binTargets = (l, loadOp = 'clear') => binsLayer[l].map((view) => ({ view, clearValue: [0, 0, 0, 0], loadOp, storeOp: 'store' }));
  const sdfDummy = device.createTexture({ size: [1, 1, 1], dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  const sdfView = opts.sdf?.view ?? sdfDummy.createView({ dimension: '3d' });
  {
    const enc = device.createCommandEncoder();
    for (let l = 0; l < 2; l++) {
      enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: shadowLayer[l], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } }).end();
      enc.beginRenderPass({ colorAttachments: binTargets(l) }).end();
      enc.beginRenderPass({ colorAttachments: boundsTarget(l) }).end();
    }
    device.queue.submit([enc.finish()]);
  }

  // ---- layouts ----
  const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT, C = GPUShaderStage.COMPUTE;
  const buf = (binding, visibility, type) => ({ binding, visibility, buffer: { type } });
  const csLayout = device.createBindGroupLayout({ entries: [
    buf(0, C, 'uniform'), buf(1, C, 'read-only-storage'), buf(2, C, 'read-only-storage'), buf(3, C, 'storage'),
    buf(4, C, 'storage'), buf(5, C, 'read-only-storage'), buf(16, C, 'storage'), buf(18, C, 'read-only-storage'),
    { binding: 11, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
    { binding: 12, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 19, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 20, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 13, visibility: C, sampler: { type: 'comparison' } },
    { binding: 14, visibility: C, sampler: { type: 'filtering' } },
    { binding: 15, visibility: C, texture: { sampleType: 'float', viewDimension: '3d' } },
    { binding: 21, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } }] });
  // shading pass reads skinned splats; the skin pass writes them: two compute groups differing in access
  const csShadeLayout = device.createBindGroupLayout({ entries: [
    buf(0, C, 'uniform'), buf(1, C, 'read-only-storage'), buf(3, C, 'read-only-storage'),
    buf(4, C, 'read-only-storage'), buf(5, C, 'read-only-storage'), buf(16, C, 'storage'), buf(18, C, 'read-only-storage'),
    { binding: 11, visibility: C, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
    { binding: 12, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 19, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 20, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 13, visibility: C, sampler: { type: 'comparison' } },
    { binding: 14, visibility: C, sampler: { type: 'filtering' } },
    { binding: 15, visibility: C, texture: { sampleType: 'float', viewDimension: '3d' } },
    { binding: 21, visibility: C, texture: { sampleType: 'float', viewDimension: '2d-array' } }] });
  const VF = V | F;
  const shLayout = device.createBindGroupLayout({ entries: [
    buf(0, VF, 'uniform'), buf(1, VF, 'read-only-storage'), buf(3, VF, 'read-only-storage'), buf(4, VF, 'read-only-storage'),
    buf(5, VF, 'read-only-storage'),
    { binding: 6, visibility: F, sampler: { type: 'filtering' } },
    { binding: 7, visibility: F, texture: { sampleType: 'float' } },
    { binding: 8, visibility: F, texture: { sampleType: 'float' } }] });
  const slotLayout = device.createBindGroupLayout({ entries: [buf(0, VF, 'uniform')] });
  // the bins pass also reads the bounds texture (written by the previous pass, so it cannot sit in shBG)
  const slotBinsLayout = device.createBindGroupLayout({ entries: [buf(0, VF, 'uniform'), { binding: 1, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } }] });
  const mainLayout = device.createBindGroupLayout({ entries: [
    buf(0, VF, 'uniform'), buf(1, VF, 'read-only-storage'), buf(3, VF, 'read-only-storage'), buf(4, VF, 'read-only-storage'),
    buf(5, VF, 'read-only-storage'), buf(16, VF, 'read-only-storage'), buf(17, VF, 'read-only-storage'),
    { binding: 6, visibility: F, sampler: { type: 'filtering' } },
    { binding: 7, visibility: F, texture: { sampleType: 'float' } },
    { binding: 8, visibility: F, texture: { sampleType: 'float' } },
    { binding: 9, visibility: F, texture: { sampleType: 'float' } },
    { binding: 10, visibility: F, texture: { sampleType: 'float' } },
    { binding: 11, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
    { binding: 12, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 19, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 20, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } },
    { binding: 13, visibility: F, sampler: { type: 'comparison' } },
    { binding: 14, visibility: F, sampler: { type: 'filtering' } },
    { binding: 15, visibility: F, texture: { sampleType: 'float', viewDimension: '3d' } },
    { binding: 21, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } }] });

  const B = (binding, buffer) => ({ binding, resource: { buffer } });
  const shadowArr = shadowTex.createView({ dimension: '2d-array' }), binsArr = binsTex.map((t) => t.createView({ dimension: '2d-array' }));
  const texEntries = [{ binding: 11, resource: shadowArr }, { binding: 12, resource: binsArr[0] }, { binding: 19, resource: binsArr[1] }, { binding: 20, resource: binsArr[2] }, { binding: 13, resource: smpCmp }, { binding: 14, resource: smpLin }, { binding: 15, resource: sdfView }, { binding: 21, resource: boundsTex.createView({ dimension: '2d-array' }) }];
  const csBG = device.createBindGroup({ layout: csLayout, entries: [B(0, uBuf), B(1, brBuf), B(2, archBuf), B(3, palBuf), B(4, skinBuf), B(5, matBuf), B(16, radBuf), B(18, splatBuf), ...texEntries] });
  const csShadeBG = device.createBindGroup({ layout: csShadeLayout, entries: [B(0, uBuf), B(1, brBuf), B(3, palBuf), B(4, skinBuf), B(5, matBuf), B(16, radBuf), B(18, splatBuf), ...texEntries] });
  const shBG = device.createBindGroup({ layout: shLayout, entries: [B(0, uBuf), B(1, brBuf), B(3, palBuf), B(4, skinBuf), B(5, matBuf), { binding: 6, resource: smpTex }, { binding: 7, resource: tFernA.tex.createView() }, { binding: 8, resource: tSitkaA.tex.createView() }] });
  const slotBGs = slotBufs.map((b) => device.createBindGroup({ layout: slotLayout, entries: [B(0, b)] }));
  const boundsArr = boundsTex.createView({ dimension: '2d-array' });
  const slotBinsBGs = slotBufs.map((b) => device.createBindGroup({ layout: slotBinsLayout, entries: [B(0, b), { binding: 1, resource: boundsArr }] }));
  const mainBG = device.createBindGroup({ layout: mainLayout, entries: [B(0, uBuf), B(1, brBuf), B(3, palBuf), B(4, skinBuf), B(5, matBuf), B(16, radBuf), B(17, orderBuf),
    { binding: 6, resource: smpTex }, { binding: 7, resource: tFernA.tex.createView() }, { binding: 8, resource: tSitkaA.tex.createView() },
    { binding: 9, resource: tFernN.tex.createView() }, { binding: 10, resource: tSitkaN.tex.createView() }, ...texEntries] });

  // ---- pipelines ----
  const errors = [];
  const module = async (code, label) => {
    const m = device.createShaderModule({ code, label });
    const info = await m.getCompilationInfo();
    for (const msg of info.messages) if (msg.type === 'error') errors.push(`${label}:${msg.lineNum}:${msg.linePos} ${msg.message}`);
    return m;
  };
  const mPal = await module(PALETTE_CS, 'botany-palette');
  const mSkin = await module(SKIN_CS, 'botany-skin');
  const mShade = await module(SHADE_CS, 'botany-shade');
  const mMeshSh = await module(MESH_SHADOW, 'botany-mesh-shadow');
  const mSplatSh = await module(SPLAT_SHADOW, 'botany-splat-shadow');
  const mMesh = await module(meshMainWgsl(sampleCount > 1), 'botany-mesh');
  const mSplat = await module(SPLAT_MAIN, 'botany-splat');
  if (errors.length) throw new Error('botany WGSL:\n' + errors.join('\n'));
  const PL = (...g) => device.createPipelineLayout({ bindGroupLayouts: g });
  const vLayout = [{ arrayStride: 52, attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' },
    { shaderLocation: 4, offset: 48, format: 'unorm8x4' }] }];
  const [palPipe, skinPipe, shadePipe] = await Promise.all([
    device.createComputePipelineAsync({ layout: PL(csLayout), compute: { module: mPal, entryPoint: 'csPalette' } }),
    device.createComputePipelineAsync({ layout: PL(csLayout), compute: { module: mSkin, entryPoint: 'csSkin' } }),
    device.createComputePipelineAsync({ layout: PL(csShadeLayout), compute: { module: mShade, entryPoint: 'csShade' } })]);
  const meshShPipe = await device.createRenderPipelineAsync({
    layout: PL(shLayout, slotLayout), vertex: { module: mMeshSh, entryPoint: 'vs', buffers: vLayout }, fragment: { module: mMeshSh, entryPoint: 'fs', targets: [] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 1.5 } });
  const add = { srcFactor: 'one', dstFactor: 'one', operation: 'add' };
  const binT = [0, 1, 2].map(() => ({ format: 'rgba16float', blend: { color: add, alpha: add } }));
  const minB = { srcFactor: 'one', dstFactor: 'one', operation: 'min' };
  const boundT = [{ format: 'rgba16float', blend: { color: minB, alpha: minB } }];
  const meshBoundsPipe = await device.createRenderPipelineAsync({
    layout: PL(shLayout, slotLayout), vertex: { module: mMeshSh, entryPoint: 'vs', buffers: vLayout }, fragment: { module: mMeshSh, entryPoint: 'fsBounds', targets: boundT },
    primitive: { topology: 'triangle-list', cullMode: 'none' } });
  const splatBoundsPipe = await device.createRenderPipelineAsync({
    layout: PL(shLayout, slotLayout), vertex: { module: mSplatSh, entryPoint: 'vs' }, fragment: { module: mSplatSh, entryPoint: 'fsBounds', targets: boundT },
    primitive: { topology: 'triangle-list' } });
  const meshBinPipe = await device.createRenderPipelineAsync({
    layout: PL(shLayout, slotBinsLayout), vertex: { module: mMeshSh, entryPoint: 'vs', buffers: vLayout }, fragment: { module: mMeshSh, entryPoint: 'fsBins', targets: binT },
    primitive: { topology: 'triangle-list', cullMode: 'none' } });
  const splatShPipe = await device.createRenderPipelineAsync({
    layout: PL(shLayout, slotBinsLayout), vertex: { module: mSplatSh, entryPoint: 'vs' }, fragment: { module: mSplatSh, entryPoint: 'fs', targets: binT },
    primitive: { topology: 'triangle-list' } });
  const ds = { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' };
  const meshPipe = await device.createRenderPipelineAsync({
    layout: PL(mainLayout), vertex: { module: mMesh, entryPoint: 'vs', buffers: vLayout },
    fragment: { module: mMesh, entryPoint: 'fs', targets: colorFormats.map((format) => ({ format })) },
    primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: ds, multisample: { count: sampleCount } });
  const over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
  const splatPipe = await device.createRenderPipelineAsync({
    layout: PL(mainLayout), vertex: { module: mSplat, entryPoint: 'vs' },
    fragment: { module: mSplat, entryPoint: 'fs', targets: colorFormats.map((format) => ({ format, blend: { color: over, alpha: over } })) },
    primitive: { topology: 'triangle-list' }, depthStencil: { ...ds, depthWriteEnabled: false }, multisample: { count: sampleCount } });

  // ---- per-frame state ----
  let gustKey = '', rainKey = '';
  let gust = new Float32Array(32), rainP = { flux: 0, Lambda: 4 };
  let mode = 0, debug = 0;
  const activeSlots = [false, false];
  const slotInfo = [null, null];
  const maxTau = Math.max(...archNames.map((n) => modes.archetypes[n]?.raindrop_recoil_tau_s ?? 0.3));

  // Bin edges e0..e4 in light-ray metres from canopy depth quantiles (1, 25, 50, 75, 99 %), padded for sway and
  // quantised to 5 cm; reused while the light moves less than 2 cm (hysteresis), so edges do not shimmer.
  const edgeCache = [null, null];
  function canopyEdges(si, eye, fwd, near, far) {
    const c = edgeCache[si];
    if (c && Math.hypot(...sub3(c.eye, eye)) < 0.02 && dot3(c.fwd, fwd) > 0.99995) return c.edges;
    const z = canopyPts.map((p) => dot3(sub3(p, eye), fwd)).sort((a, b) => a - b);
    const qz = (f) => z[Math.min(z.length - 1, Math.max(0, Math.round(f * (z.length - 1))))];
    const pad = 0.15, qt = (x) => Math.round(x / 0.05) * 0.05;
    let e = [qz(0.01) - pad, qz(0.25), qz(0.5), qz(0.75), qz(0.99) + pad].map(qt);
    e[0] = Math.max(e[0], near); e[4] = Math.min(Math.max(e[4], e[0] + 0.2), far);
    for (let i = 1; i < 5; i++) e[i] = Math.max(e[i], e[i - 1] + 0.05);
    if (opts.binEdges) e = opts.binEdges.slice(0, 5);       // fixed edges for controlled tests, e.g. [0, 2, 4, 6, 8]
    edgeCache[si] = { eye: [...eye], fwd: [...fwd], edges: e };
    return e;
  }
  function fitSlot(L, si) {
    let view, proj, near, far, ext, ortho = 0, eye;
    if (L.type === 'directional') {
      const d = norm3(L.dir ?? L.pos);       // towards the light
      eye = add3(center, d, radius + 1);
      near = 0.5; far = 2 * radius + 1.5; ext = radius; ortho = 1;
      view = viewMat(eye, d.map((x) => -x), up); proj = orthoZ(radius, near, far);
    } else {
      eye = L.pos;
      const toC = sub3(center, eye), dist = Math.hypot(...toC);
      const half = dist > radius * 1.05 ? Math.asin(Math.min(radius / dist, 0.99)) : Math.PI / 3;
      near = Math.max(dist - radius, 0.05); far = dist + radius; ext = Math.tan(half);
      view = viewMat(eye, dist > 1e-3 ? toC : [0, -1, 0], up); proj = perspZ(ext, near, far);
    }
    const fwd = [view[2], view[6], view[10]];
    const emitter = L.type === 'directional' ? Math.tan(L.angularRadius ?? 0.0047) : (L.radius ?? 0.1);
    const edges = canopyEdges(si, eye, fwd, near, far);
    // receivers are already offset 0.6-2 cm toward the light (shadowAt); with per-texel bins no extra bias is needed
    const selfBias = Math.min(0.25 * (edges[4] - edges[0]) / 4, opts.selfBias ?? 0.0);
    return { vp: mul4(proj, view), eye, near, fwd, far, edges, emitter, ortho, ext, selfBias };
  }

  function update(fr = {}) {
    if (fr.camera) camera = { ...camera, ...fr.camera };
    mode = fr.mode ?? mode; debug = fr.debug ?? debug;
    const t = ((fr.time ?? performance.now() / 1000) % 3600 + 3600) % 3600;
    const wind = fr.wind ?? { dir: [0.921, 0, -0.39], speed: 1.2 };
    const wdir = norm3(wind.dir ?? [1, 0, 0]);
    const gk = `${wind.speed}|${wind.intensity ?? ''}`;
    if (gk !== gustKey) { gust = gustSpectrum(wind.speed ?? 0, { intensity: wind.intensity ?? 0.32 }); gustKey = gk; }
    const rain = fr.rain ?? { mmh: 0, wetness: 0 };
    const rk = `${rain.mmh}`;
    if (rk !== rainKey) { rainP = raindropFlux(rain.mmh ?? 0, 1.8); rainKey = rk; }
    const slotDt = 0.04, nSlots = rainP.flux > 0 ? Math.min(Math.ceil(5 * maxTau / slotDt), 96) : 0;
    const sky = fr.sky ?? {};
    const zen = sky.zenith ?? [0.5, 0.55, 0.62], hor = sky.horizon ?? [0.42, 0.45, 0.48], gnd = sky.ground ?? [0.06, 0.07, 0.05];
    const lights = (fr.lights ?? []).slice(0, BOTANY_MAX_LIGHTS);

    const f = uData; f.fill(0);
    f.set(cameraClipMatrix(camera), 0);
    f.set([camera.width, camera.height, t, fr.shutter ?? 1 / 50], 16);
    f.set([...zen, rain.wetness ?? 0], 20);
    f.set([...gnd, rainP.flux], 24);
    f.set([...hor, lights.length], 28);
    f.set([...wdir, wind.speed ?? 0], 32);
    f.set([...up, 0], 36);
    const sdf = opts.sdf;
    f.set([...(sdf?.min ?? [0, 0, 0]), sdf ? 1 : 0], 40);
    f.set([...(sdf?.max ?? [1, 1, 1]), sdf?.strength ?? 0.85], 44);
    f.set([slotDt, nSlots, 1.8, rainP.Lambda], 48);
    f.set([mode, debug, nBones, nSplats], 52);
    f.set(gust, 56);
    let slot = 0;
    activeSlots[0] = activeSlots[1] = false;
    lights.forEach((L, i) => {
      const o = 88 + i * 16;
      const type = L.type === 'directional' ? 2 : L.type === 'spot' ? 1 : 0;
      const col = (L.color ?? [1, 1, 1]).map((c) => c * (L.intensity ?? 1));
      const pos = type === 2 ? norm3(L.dir ?? L.pos) : L.pos;
      let si = -1;
      if (L.shadow !== false && slot < BOTANY_MAX_SHADOWS && (L.intensity ?? 1) > 0) { si = slot++; }
      f.set([...pos, type], o);
      f.set([...col, type === 2 ? Math.tan(L.angularRadius ?? 0.0047) : (L.radius ?? 0.1)], o + 4);
      f.set([...norm3(L.spotDir ?? [0, 0, 1]), L.cosOuter ?? 0.5], o + 8);
      f.set([si, L.cosInner ?? 0.8, L.range ?? 0, L.enabled === false ? 0 : 1], o + 12);
      if (si >= 0) {
        const s = fitSlot(L, si); slotInfo[si] = s; activeSlots[si] = true;
        const so = 152 + si * 36;
        f.set(s.vp, so);
        f.set([...s.eye, s.near], so + 16);
        f.set([...s.fwd, s.far], so + 20);
        f.set(s.edges.slice(0, 4), so + 24);
        f.set([s.ext, 1, s.edges[4], s.emitter], so + 28);
        f.set([s.ortho, s.selfBias, 0, 0], so + 32);
      }
    });
    device.queue.writeBuffer(uBuf, 0, uData);
  }

  function encodePre(enc) {
    let cp = enc.beginComputePass({ label: 'botany palette+skin' });
    cp.setBindGroup(0, csBG);
    cp.setPipeline(palPipe); cp.dispatchWorkgroups(Math.ceil(nBr / 64));
    if (nSplats) { cp.setPipeline(skinPipe); cp.dispatchWorkgroups(Math.ceil(nSplats / 64)); }
    cp.end();
    for (let s = 0; s < BOTANY_MAX_SHADOWS; s++) {
      if (!activeSlots[s]) continue;
      const p = enc.beginRenderPass({ label: `botany mesh shadow ${s}`, colorAttachments: [], depthStencilAttachment: { view: shadowLayer[s], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      p.setPipeline(meshShPipe); p.setBindGroup(0, shBG); p.setBindGroup(1, slotBGs[s]);
      p.setVertexBuffer(0, vbuf); p.setIndexBuffer(ibuf, 'uint32'); p.drawIndexed(mesh.nt * 3);
      p.end();
      const bp = enc.beginRenderPass({ label: `botany thin-tissue bounds ${s}`, colorAttachments: boundsTarget(s) });
      bp.setPipeline(meshBoundsPipe); bp.setBindGroup(0, shBG); bp.setBindGroup(1, slotBGs[s]);
      bp.setVertexBuffer(0, vbuf); bp.setIndexBuffer(ibuf, 'uint32'); bp.drawIndexed(mesh.nt * 3);
      if (nSplats) { bp.setPipeline(splatBoundsPipe); bp.setBindGroup(0, shBG); bp.setBindGroup(1, slotBGs[s]); bp.draw(6, nSplats); }
      bp.end();
      const q = enc.beginRenderPass({ label: `botany optical-depth bins ${s}`, colorAttachments: binTargets(s) });
      q.setPipeline(meshBinPipe); q.setBindGroup(0, shBG); q.setBindGroup(1, slotBinsBGs[s]);
      q.setVertexBuffer(0, vbuf); q.setIndexBuffer(ibuf, 'uint32'); q.drawIndexed(mesh.nt * 3);
      if (nSplats) { q.setPipeline(splatShPipe); q.setBindGroup(0, shBG); q.setBindGroup(1, slotBinsBGs[s]); q.draw(6, nSplats); }
      q.end();
    }
    if (nSplats) {
      cp = enc.beginComputePass({ label: 'botany splat shading' });
      cp.setPipeline(shadePipe); cp.setBindGroup(0, csShadeBG); cp.dispatchWorkgroups(Math.ceil(nSplats / 64));
      cp.end();
    }
  }

  function draw(pass) {
    pass.setPipeline(meshPipe); pass.setBindGroup(0, mainBG);
    pass.setVertexBuffer(0, vbuf); pass.setIndexBuffer(ibuf, 'uint32'); pass.drawIndexed(mesh.nt * 3);
    if (nSplats) { pass.setPipeline(splatPipe); pass.setBindGroup(0, mainBG); pass.draw(6, nSplats); }
  }

  const texBytes = (b, mips = 4 / 3) => Math.round(b.width * b.height * 4 * mips);
  function stats() {
    const bytes = {
      mesh: mesh.verts.byteLength + mesh.idx.byteLength,
      splats: nSplats * (96 + 80 + 16 + 4),
      palette: nBones * 64,
      textures: texBytes(fernA) * 2 + texBytes(fernN) + texBytes(sitkaA) * 2 + texBytes(sitkaN),
      shadows: SHR * SHR * BOTANY_MAX_SHADOWS * (4 + 3 * 8),
    };
    return { tris: mesh.nt, verts: mesh.nv, splats: nSplats, branches: branches.length, bones: nBones, bytes, totalBytes: Object.values(bytes).reduce((a, b) => a + b, 0), bounds: { center, radius } };
  }

  const api = {
    update, encodePre, draw, stats,
    // names used in BOTANY_MASTER_PLAN.md: step(forcing) = update (the model is a closed-form function of the clock,
    // so it takes the time, not a dt), encodeShadows = encodePre, encodeScene draws into the host's attachments.
    step: (forcing) => update(forcing),
    encodeShadows: (enc) => encodePre(enc),
    encodeScene(enc, targets) {
      const p = enc.beginRenderPass({ colorAttachments: targets.color, depthStencilAttachment: targets.depth });
      draw(p); p.end();
    },
    dispose: () => api.destroy(),
    setMode: (m) => { mode = m; }, setDebug: (d) => { debug = d; },
    shadowResources: () => ({ shadowView: shadowArr, binsViews: binsArr, uniformBuffer: uBuf, slots: slotInfo }),
    destroy() {
      for (const b of [vbuf, ibuf, brBuf, archBuf, matBuf, palBuf, splatBuf, skinBuf, radBuf, orderBuf, uBuf, ...slotBufs]) b.destroy();
      for (const t of [tFernA, tFernN, tSitkaA, tSitkaN]) t.tex.destroy();
      shadowTex.destroy(); binsTex.forEach((t) => t.destroy()); boundsTex.destroy(); sdfDummy.destroy();
    },
  };
  return api;
}
export const createBotany = (device, manifest) => createBotanyEngine(device, manifest);

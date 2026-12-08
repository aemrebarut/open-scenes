// The stream: one locked-off frame, composited in linear light from a scene bundle, driven by the real clock.
//   picture = (base + wall * I_wall + far * I_far), through moving fog, then through a camera.
// Everything that changes is a function of (seed, UTC time), so every viewer sees the same moment.
// WebGL2 for now: it is one fullscreen pass, and ports to WebGPU unchanged when the proxy passes arrive.

const SCENE = new URLSearchParams(location.search).get('scene') ?? '01c-dusk-corner';
const DIR = `scenes/${SCENE}/bundle/`;
const SEED = 1301;

// ---------------------------------------------------------------- deterministic noise (same on every machine)
const hash = (n) => { let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b); x ^= x >>> 13; x = Math.imul(x, 0xc2b2ae35); x ^= x >>> 16; return (x >>> 0) / 4294967296; };
const h2 = (a, b) => hash(Math.imul(a | 0, 73856093) ^ Math.imul(b | 0, 19349663) ^ SEED);
const smooth = (x) => x * x * (3 - 2 * x);
// Value noise over time: channel c, in [0, 1].
const vnoise = (t, c) => { const i = Math.floor(t), f = smooth(t - i); return h2(i, c) * (1 - f) + h2(i + 1, c) * f; };
const fbm = (t, c) => 0.5 * vnoise(t, c) + 0.3 * vnoise(t * 2.13, c + 1) + 0.2 * vnoise(t * 4.71, c + 2);

// ---------------------------------------------------------------- the director: what the place is doing at time t
// t is UTC seconds. Returns the lamp levels, the wind, and what the sound needs.
export function director(t) {
  const wind = fbm(t / 23, 10);                                   // gusts, tens of seconds
  // The wall lantern: an old discharge lamp. Mostly steady, never perfectly; now and then it stutters; rarely it drops out and restrikes.
  let wall = 0.97 + 0.05 * fbm(t / 3.1, 20), crackle = 0;
  const slot = Math.floor(t / 14), r = h2(slot, 30);
  if (r < 0.3) {                                                   // a stutter somewhere in about a third of 14-second slots
    const start = slot * 14 + 1 + h2(slot, 31) * 9, len = 0.3 + h2(slot, 32) * 1.8, u = (t - start) / len;
    if (u > 0 && u < 1) {
      const k = Math.floor((t - start) * 23), dip = h2(k, 33 + slot) < 0.45 ? 0.25 + 0.6 * h2(k, 34 + slot) : 1;
      wall *= dip; crackle = dip < 1 ? 1 : 0.2;
    }
  }
  const big = Math.floor(t / 400), bs = big * 400 + 30 + h2(big, 40) * 330, bu = t - bs; // one dropout about every 7 minutes
  if (bu > 0 && bu < 9) {
    const dark = 2.5 + h2(big, 41) * 3;
    if (bu < dark) wall *= 0.015; else { const w = Math.min(1, (bu - dark) / (9 - dark)); wall *= 0.25 + 0.75 * smooth(w) + (h2(Math.floor(t * 30), 42) < 0.15 * (1 - w) ? -0.2 : 0); crackle = 1 - w; }
  }
  const far = 0.96 + 0.07 * fbm(t / 5.3, 50);                      // far lamps: steady, the fog between does the rest
  const exposure = 1 + 0.018 * (fbm(t / 11, 60) - 0.5);            // the camera's metering drifting, under 1%
  return { wall: Math.max(0, wall), far, wind, crackle, exposure };
}

// ---------------------------------------------------------------- shaders
const VERT = `#version 300 es
in vec2 p; out vec2 v; void main() { v = p * 0.5 + 0.5; gl_Position = vec4(p, 0., 1.); }`;

const FRAG = `#version 300 es
precision highp float;
in vec2 v; out vec4 o;
uniform sampler2D uBase, uWall, uFar, uDepth, uPlate;
uniform vec2 uRes, uImg;          // canvas and plate size in pixels
uniform float uT;                 // seconds, wrapped (fog and snow motion)
uniform float uWallI, uFarI, uWind, uExposure, uFrame, uSplit, uNoise, uSnow, uFog;

float h11(float n) { return fract(sin(n) * 43758.5453123); }
float h21(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 h23(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }
float vn(vec3 p) {
  vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  float n = i.x + i.y * 57. + i.z * 113.;
  return mix(mix(mix(h11(n), h11(n + 1.), f.x), mix(h11(n + 57.), h11(n + 58.), f.x), f.y),
             mix(mix(h11(n + 113.), h11(n + 114.), f.x), mix(h11(n + 170.), h11(n + 171.), f.x), f.y), f.z);
}
float fbm(vec3 p) { float a = .5, s = 0.; for (int i = 0; i < 4; i++) { s += a * vn(p); p = p * 2.03 + 7.1; a *= .5; } return s; }

vec3 light(sampler2D s, vec2 uv, float lod) { vec3 c = textureLod(s, uv, lod).rgb; return c * c; }   // stored as sqrt
vec3 lit(vec2 uv, float lod) { return textureLod(uBase, uv, lod).rgb + light(uWall, uv, lod) * uWallI + light(uFar, uv, lod) * uFarI; }
vec3 toSRGB(vec3 c) { c = max(c, 0.); return mix(c * 12.92, 1.055 * pow(c, vec3(1. / 2.4)) - .055, step(.0031308, c)); }

void main() {
  // Fit the plate to the window, cropping the longer side.
  float ar = uRes.x / uRes.y, iar = uImg.x / uImg.y;
  vec2 uv = v; uv.y = 1. - uv.y;
  if (ar > iar) uv.y = (uv.y - .5) * iar / ar + .5; else uv.x = (uv.x - .5) * ar / iar + .5;

  if (uSplit > 0. && v.x < uSplit) { o = vec4(toSRGB(texture(uPlate, uv).rgb), 1.); if (abs(v.x - uSplit) < 1. / uRes.x) o.rgb = vec3(1.); return; }

  float near = texture(uDepth, uv).r;                 // 1 = nearest surface, 0 = sky
  float dist = 1. - near;                             // 0 near .. 1 far
  vec3 col = lit(uv, 0.);

  // Fog. The plate already holds the fog's average; this is only its movement: slow banks drifting with the wind,
  // thickening and thinning what is far away, and carrying the lamps' glow with them.
  float drift = uT * (.012 + .02 * uWind);
  vec3 q = vec3(uv.x * 2.4 * iar + drift, uv.y * 2.4 - drift * .15, uT * .021);
  float bank = fbm(q + dist * 1.7) - .47;             // signed, about -0.25 .. 0.3
  float wisp = fbm(q * 3.1 + vec3(drift * 2.3, 0., 4.)) - .47;
  float reach = smoothstep(.12, .75, dist);
  vec3 air = lit(uv, 6.5) * 1.02;                     // what the fog here is lit by: the scene, heavily blurred
  float a = uFog * reach * (bank * .55 + wisp * .2);
  col = mix(col, air, clamp(a, -.35, .5));
  // Glow in the air around the lamps breathes with the banks passing through it.
  vec3 glow = light(uWall, uv, 5.) * uWallI + light(uFar, uv, 4.) * uFarI;
  col += glow * uFog * (.10 + .5 * (bank + wisp * .6)) * (.35 + reach);

  // A little snow in the air: only visible where light catches it.
  if (uSnow > 0.) {
    float s = 0.;
    for (int L = 0; L < 3; L++) {
      float fl = float(L), sc = 26. + fl * 22., sp = .055 + fl * .02;
      vec2 g = vec2(uv.x * iar, uv.y) * sc + vec2(uT * (.5 + uWind) * sp * 3. + fl * 3.7, -uT * sp * sc * .35);
      vec2 id = floor(g), f = fract(g) - .5; vec3 r = h23(id + fl * 17.);
      if (r.z < .10) { vec2 c = (r.xy - .5) * .7 + .08 * vec2(sin(uT * 1.3 + r.x * 40.), 0.); float d = length(f - c); s += smoothstep(.05 - fl * .01, 0., d) * (.9 - fl * .22); }
    }
    col += s * uSnow * (lit(uv, 4.) * 1.6 + glow * 3.);
  }

  // The camera. Halation, exposure, then sensor noise in linear light: shot noise grows with the signal, read noise
  // does not, and both are new every frame.
  col += (light(uWall, uv, 3.) * uWallI + light(uFar, uv, 3.) * uFarI) * .05;
  // The lamps themselves are far brighter than anything they light: a sensor exposed for this street clips them.
  vec3 ew = light(uWall, uv, 0.), ef = light(uFar, uv, 0.);
  col += ew * uWallI * 5. * smoothstep(.22, .6, dot(ew, vec3(.3333))) + ef * uFarI * 3. * smoothstep(.45, .8, dot(ef, vec3(.3333)));
  col *= uExposure;
  if (uNoise > 0.) {
    vec2 px = floor(v * uRes);                        // one grain per display pixel
    vec3 n1 = h23(px + uFrame * 17.13), n2 = h23(px + 91.7 + uFrame * 29.71);
    vec3 g = (n1 + n2 + h23(px + 13.3 + uFrame * 7.9) - 1.5) * 2.;       // roughly gaussian, sd 1
    // Neighbouring pixels share a little: real frames are demosaiced and resampled, so their noise is never pixel-white.
    vec2 q1 = px + vec2(1., 0.), q2 = px + vec2(0., 1.), q3 = px - vec2(1., 0.), q4 = px - vec2(0., 1.);
    vec3 nb = h23(q1 + uFrame * 17.13) + h23(q2 + uFrame * 17.13) + h23(q3 + uFrame * 17.13) + h23(q4 + uFrame * 17.13) - 2.;
    g = g * .93 + nb * 3.464 * .18;
    float lum = dot(g, vec3(.3333));
    g = mix(vec3(lum), g, .035);                       // almost all luminance: cameras filter colour noise hard
    col += g * sqrt(col * .0005 + .000006) * uNoise;
  }
  o = vec4(toSRGB(col) + (h21(gl_FragCoord.xy + uFrame) - .5) / 255., 1.);
}`;

// ---------------------------------------------------------------- setup
const canvas = document.getElementById('stream');
const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
if (!gl) { document.body.dataset.state = 'unsupported'; throw new Error('WebGL2 is not available'); }

function program(vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

async function texture(unit, file, srgb) {
  const img = await createImageBitmap(await (await fetch(DIR + file)).blob(), { colorSpaceConversion: 'none' });
  const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return img;
}

const prog = program(VERT, FRAG); gl.useProgram(prog);
const U = new Proxy({}, { get: (c, n) => c[n] ??= gl.getUniformLocation(prog, n) });
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.bindAttribLocation(prog, 0, 'p'); gl.vertexAttribPointer(gl.getAttribLocation(prog, 'p'), 2, gl.FLOAT, false, 0, 0);

const view = { split: 0, noise: 1, snow: 0.4, fog: 1, at: null, wall: null, freeze: 0 };  // tests: ?at= a fixed time, ?wall= a fixed lamp level, ?freeze=1 holds the scene still while the sensor runs
const params = new URLSearchParams(location.search);
for (const k of ['split', 'noise', 'snow', 'fog', 'at', 'wall', 'freeze']) if (params.has(k)) view[k] = parseFloat(params.get(k));

const [plate] = await Promise.all([texture(0, 'base.jpg', true), texture(1, 'light_wall.jpg', false), texture(2, 'light_far.jpg', false), texture(3, 'depth.png', false), texture(4, 'plate.jpg', true)]);
['uBase', 'uWall', 'uFar', 'uDepth', 'uPlate'].forEach((n, i) => gl.uniform1i(U[n], i));
gl.uniform2f(U.uImg, plate.width, plate.height);
document.body.dataset.state = 'live';
if (params.has('bare')) document.body.classList.add('bare');
document.getElementById('name').textContent = 'scene ' + SCENE.replace(/-/g, ' ');

// ---------------------------------------------------------------- sound: made, not played back, so it never loops
let audio = null;
function startAudio() {
  const ac = new AudioContext(), out = ac.createGain(); out.gain.value = 0; out.connect(ac.destination);
  const buf = ac.createBuffer(1, ac.sampleRate * 7, ac.sampleRate), d = buf.getChannelData(0);
  for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  const noise = (rate) => { const s = ac.createBufferSource(); s.buffer = buf; s.loop = true; s.playbackRate.value = rate; s.start(0, Math.random() * 7); return s; };
  const chain = (src, type, f, q, g) => { const b = ac.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; const gn = ac.createGain(); gn.gain.value = g; src.connect(b).connect(gn).connect(out); return { filter: b, gain: gn }; };
  const air = chain(noise(1), 'lowpass', 180, 0.3, 0.5);            // the open air: a low, steady bed
  const wind = chain(noise(0.83), 'bandpass', 420, 0.7, 0.0);       // wind in the street, rises with the gusts
  const whistle = chain(noise(1.21), 'bandpass', 1500, 6, 0.0);     // wind across the cables
  // The lantern's ballast: mains hum with harmonics, and a crackle when it stutters.
  const hum = ac.createGain(); hum.gain.value = 0; hum.connect(out);
  for (const [f, g] of [[100, 1], [200, 0.45], [300, 0.3], [500, 0.12]]) { const o = ac.createOscillator(); o.frequency.value = f; const gn = ac.createGain(); gn.gain.value = g; o.connect(gn).connect(hum); o.start(); }
  const crack = chain(noise(1.7), 'highpass', 2600, 0.5, 0.0);
  out.gain.linearRampToValueAtTime(0.9, ac.currentTime + 3);
  audio = { ac, out, air, wind, whistle, hum, crack };
}
function driveAudio(s) {
  if (!audio) return; const now = audio.ac.currentTime, to = (p, val, tc) => p.setTargetAtTime(val, now, tc);
  to(audio.wind.gain.gain, 0.05 + 0.5 * s.wind * s.wind, 0.6); to(audio.wind.filter.frequency, 300 + 500 * s.wind, 0.8);
  to(audio.whistle.gain.gain, 0.02 * Math.max(0, s.wind - 0.45) * 4, 0.5); to(audio.whistle.filter.frequency, 1200 + 900 * s.wind, 1.2);
  to(audio.hum.gain, 0.012 * Math.min(1, s.wall), 0.02);
  to(audio.crack.gain.gain, 0.05 * s.crackle * (Math.random() < 0.5 ? 1 : 0.1), 0.004);
}

// ---------------------------------------------------------------- the loop
const clock = document.getElementById('clock');
function frame() {
  const dpr = Math.min(devicePixelRatio || 1, 2), w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  const t = view.at ?? Date.now() / 1000, ts = view.freeze ? Math.floor(t / 60) * 60 : t, s = director(ts);
  if (view.wall !== null) s.wall = view.wall;
  gl.uniform2f(U.uRes, w, h);
  gl.uniform1f(U.uT, ts % 86400);                       // wraps at UTC midnight; precise enough in a float until then
  gl.uniform1f(U.uWallI, s.wall); gl.uniform1f(U.uFarI, s.far); gl.uniform1f(U.uWind, s.wind); gl.uniform1f(U.uExposure, s.exposure);
  gl.uniform1f(U.uFrame, Math.floor(t * 30) % 4096);   // the sensor reads out 30 times a second
  gl.uniform1f(U.uSplit, view.split); gl.uniform1f(U.uNoise, view.noise); gl.uniform1f(U.uSnow, view.snow); gl.uniform1f(U.uFog, view.fog);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  driveAudio(s);
  clock.textContent = new Date(t * 1000).toISOString().slice(11, 19) + ' UTC';
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
// For captures and tests: draw a given UTC time, and resolve once it has been presented.
window.sceneFrame = (t) => new Promise((done) => { view.at = t; requestAnimationFrame(() => requestAnimationFrame(() => done(t))); });

document.getElementById('sound').addEventListener('click', (e) => {
  if (!audio) { startAudio(); e.currentTarget.textContent = 'sound on'; }
  else if (audio.ac.state === 'running') { audio.ac.suspend(); e.currentTarget.textContent = 'sound off'; }
  else { audio.ac.resume(); e.currentTarget.textContent = 'sound on'; }
});
addEventListener('keydown', (e) => {
  if (e.key === 'c') view.split = view.split ? 0 : 0.5;          // compare with the untouched plate on the left
  if (e.key === 'n') view.noise = view.noise ? 0 : 1;
  if (e.key === 's') view.snow = view.snow ? 0 : 0.4;
  if (e.key === 'f') view.fog = view.fog ? 0 : 1;
  if (e.key === 'h') document.body.classList.toggle('bare');
});

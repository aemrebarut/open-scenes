// The WebGL2 renderer: the fallback when WebGPU is not there. One fullscreen pass.
// Same interface as render_webgpu.js: init(canvas, images, bundle) -> { draw(u) }. This shader and the WebGPU renderer's
// scene and camera passes are kept line for line alike; change one, change the other. The snow here is the simple
// screen-space kind: the particle snowfall is WebGPU only.

const VERT = `#version 300 es
in vec2 p; out vec2 v; void main() { v = p * 0.5 + 0.5; gl_Position = vec4(p, 0., 1.); }`;

const FRAG = `#version 300 es
precision highp float;
in vec2 v; out vec4 o;
uniform sampler2D uBase, uWall, uFar, uDepth, uPlate, uEvent;
uniform float uEvI, uEvK; uniform vec2 uEvGrid;   // event light: strength, position along its keys, atlas columns and rows
uniform vec2 uRes, uImg;          // canvas and plate size in pixels
uniform float uT;                 // seconds, wrapped (fog and snow motion)
uniform float uWallI, uFarI, uPath, uExposure, uFrame, uSplit, uNoise, uSnow, uFog;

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

vec3 light(sampler2D s, vec2 uv, float lod) { float l = lod > 0. ? max(0., lod + log2(float(textureSize(s, 0).x) * 2. / float(textureSize(uBase, 0).x))) : 0.; vec3 c = textureLod(s, uv, l).rgb; return c * c; }   // stored as sqrt
// One key of the event atlas. The frame is kept 1% inside its tile so neighbours do not bleed in.
vec3 evKey(float k, vec2 uv) { vec2 cell = vec2(mod(k, uEvGrid.x), floor(k / uEvGrid.x)); vec3 c = textureLod(uEvent, (cell + clamp(uv, .01, .99)) / uEvGrid, 0.).rgb; return c * c; }
vec3 evLight(vec2 uv) { if (uEvI <= 0.) return vec3(0.); float k = floor(uEvK); return mix(evKey(k, uv), evKey(k + 1., uv), uEvK - k) * uEvI; }
vec3 lit(vec2 uv, float lod) { return textureLod(uBase, uv, lod).rgb + light(uWall, uv, lod) * uWallI + light(uFar, uv, lod) * uFarI + evLight(uv); }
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
  float drift = uT * .012 + .02 * uPath;       // uPath: how far the wind has carried the air (its speed, summed over time)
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
      vec2 g = vec2(uv.x * iar, uv.y) * sc + vec2((uT * .5 + uPath) * sp * 3. + fl * 3.7, -uT * sp * sc * .35);
      vec2 id = floor(g), f = fract(g) - .5; vec3 r = h23(id + fl * 17.);
      if (r.z < .10) { vec2 c = (r.xy - .5) * .7 + .08 * vec2(sin(uT * 1.3 + r.x * 40.), 0.); float d = length(f - c); s += smoothstep(.036 - fl * .007, 0., d) * (.9 - fl * .22); }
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

// images: { base, wall, far, depth, plate } as ImageBitmaps. Throws when WebGL2 is not available.
export async function init(canvas, images) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) throw new Error('WebGL2 is not available');

  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog, s);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const U = new Proxy({}, { get: (c, n) => c[n] ??= gl.getUniformLocation(prog, n) });
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.bindAttribLocation(prog, 0, 'p'); gl.vertexAttribPointer(gl.getAttribLocation(prog, 'p'), 2, gl.FLOAT, false, 0, 0);

  // The base and the plate are sRGB pictures, decoded to linear by the sampler; the light layers and depth are data.
  const texture = (unit, img, srgb) => {
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  };
  texture(0, images.base, true); texture(1, images.wall, false); texture(2, images.far, false); texture(3, images.depth, false); texture(4, images.plate, true); texture(5, images.event, false);
  ['uBase', 'uWall', 'uFar', 'uDepth', 'uPlate', 'uEvent'].forEach((n, i) => gl.uniform1i(U[n], i));
  gl.uniform2f(U.uImg, images.plate.width, images.plate.height);

  return {
    // u: { res: [w, h], t, wallI, farI, path, exposure, frame, split, noise, snow, fog }
    draw(u) {
      const gw = gl.drawingBufferWidth || canvas.width || u.res[0];
      const gh = gl.drawingBufferHeight || canvas.height || u.res[1];
      gl.viewport(0, 0, gw, gh);
      gl.uniform2f(U.uRes, gw, gh);
      gl.uniform1f(U.uT, u.t);
      gl.uniform1f(U.uWallI, u.wallI); gl.uniform1f(U.uFarI, u.farI); gl.uniform1f(U.uPath, u.path); gl.uniform1f(U.uExposure, u.exposure);
      gl.uniform1f(U.uFrame, u.frame);
      gl.uniform1f(U.uSplit, u.split); gl.uniform1f(U.uNoise, u.noise); gl.uniform1f(U.uSnow, u.snow); gl.uniform1f(U.uFog, u.fog);
      gl.uniform1f(U.uEvI, u.evI); gl.uniform1f(U.uEvK, u.evK); gl.uniform2f(U.uEvGrid, u.evGrid[0], u.evGrid[1]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
  };
}

// Overhead cables, swung by the wind. Each cable was found in the plate and lifted into the street's space by
// stages/cables.py (bundle.cables): its rest shape in metres, its sag, length, diameter and weight per metre.
//
// The motion is the standard small-motion model of a sagging cable: its shape is the rest shape plus a few vibration
// modes, each a damped oscillator.
//   sideways swing (out of the cable's own vertical plane), 1, 2 and 3 half-waves: the cable swings about the line
//     between its fixings like a row of pendulums as long as its sag. Frequency n * sqrt(g / (8 * sag)) / 2, in Hz:
//     about 1 Hz for 0.3 m of sag, whatever the span.
//   up and down, 2 half-waves (the same frequency as the 2-half-wave swing) and 1 half-wave (stiffer, because it has
//     to stretch the cable: about 2.86 times the first swing for these shallow sags).
// What drives them is the air's drag on a cylinder, 1/2 * rho * Cd * diameter * |U| * U per metre, with U the wind
// relative to the moving cable across its axis (so the air also damps the swing, as it does in fact). The wind at six
// places along each cable is the street's simulated flow there (bundle wind.png) times the wind's speed now, plus that
// place's share of the gusts: the same strength the snowflakes get there, as a smooth random signal with energy from
// 0.25 to 4 Hz, so gusts that happen to match a cable's own frequency build its swing up over a few seconds.
//
// For scale: 1.5 m/s on a 12 mm cable of 0.2 kg/m is 0.02 N per metre against 2 N of weight, a swing of about half a
// centimetre; a 4 m/s gust gives about four. A cable in a light wind hardly moves, and this one does not either.
//
// A cable that leaves the frame is assumed to run on to a fixing 0.6 of its seen length further, with a sag of 2% of
// its span: a guess. The state is not a function of the clock, so after a jump in time the cables are set to rest and
// run for 20 s before they are shown, as the snow is.
const G = 9.81, RHO = 1.3, CD = 1.2, ZETA = 0.008;

const hash = (n) => { let x = Math.imul(n | 0, 0x9e3779b1) ^ 0x85ebca6b; x = Math.imul(x ^ (x >>> 15), 0x2c1b3c6d); x = Math.imul(x ^ (x >>> 12), 0x297a2d39); return ((x ^ (x >>> 15)) >>> 0) / 4294967296; };
// Smooth random signal of mean 0 and spread about 1: value noise at 0.25, 0.5, 1, 2 and 4 Hz.
function gust(t, seed) {
  let v = 0, f = 0.25, a = 1, norm = 0;
  for (let o = 0; o < 5; o++, f *= 2, a *= 0.75) {
    const x = t * f + hash(seed * 31 + o) * 64, i = Math.floor(x), u = x - i, s = u * u * (3 - 2 * u);
    v += a * ((hash(i * 131 + seed * 7919 + o * 17) * (1 - s) + hash((i + 1) * 131 + seed * 7919 + o * 17) * s) * 2 - 1); norm += a * a;
  }
  return v / Math.sqrt(norm / 3) * 0.82;   // each octave is spread 1/sqrt(3) before smoothing takes a little more
}

// spec: bundle.cables. windAt(x, y, z) -> [mx, my, mz, gustiness]: the flow there as a multiple of the open-air wind.
export function createCables(spec, windAt) {
  const N = spec.points, PTS = 6;
  const spans = spec.spans.map((sp, si) => {
    const rest = Float32Array.from(sp.rest_m.flat()), pos = Float32Array.from(rest);
    const a = sp.rest_m[0], b = sp.rest_m[N - 1], seen = b.map((v, i) => v - a[i]);
    // The whole span, of which the seen part may be a piece: t runs 0..1 between the fixings.
    const t0 = sp.fixed[0] ? 0 : 0.6, t1 = t0 + 1, whole = t1 + (sp.fixed[1] ? 0 : 0.6);
    const A = a.map((v, i) => v - seen[i] * t0), L = Math.hypot(...seen) * whole, e1 = seen.map((v) => v / Math.hypot(...seen));
    const sag = sp.fixed[0] && sp.fixed[1] ? Math.max(sp.sag_m, 0.05) : 0.02 * L;
    const up = [0, 1, 0], d = e1[1], e2r = up.map((v, i) => v - d * e1[i]), n2 = Math.hypot(...e2r), e2 = e2r.map((v) => v / n2);
    const e3 = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const w1 = Math.PI * Math.sqrt(G / (8 * sag));
    const modes = [[1, e3, w1], [2, e3, 2 * w1], [3, e3, 3 * w1], [2, e2, 2 * w1], [1, e2, 2.86 * w1]].map(([n, dir, w]) => ({ n, dir, w, q: 0, v: 0 }));
    const at = Array.from({ length: PTS }, (_, j) => { const t = (j + 0.5) / PTS, p = A.map((v, i) => v + e1[i] * L * t); p[1] -= sag * 4 * t * (1 - t); const f = windAt(...p); return { t, flow: f.slice(0, 3), gusty: f[3] }; });
    const tOf = (i) => (t0 + i / (N - 1)) / whole;
    return { rest, pos, modes, at, e1, tOf, m: sp.kg_per_m, dia: sp.diameter_m, seed: si + 1, sag, hz: w1 / 2 / Math.PI, spec: sp };
  });
  let last = null;
  const advance = (time, h, wind) => {
    const speed = Math.hypot(...wind);
    for (const s of spans) {
      const acc = s.modes.map(() => 0);
      for (let j = 0; j < s.at.length; j++) {
        const p = s.at[j], sig = (0.10 + Math.min(p.gusty, 0.6)) * speed + 0.04, u = [0, 0, 0];
        for (let c = 0; c < 3; c++) u[c] = p.flow[c] * speed + sig * (c === 1 ? 0.6 : 1) * gust(time, s.seed * 100 + j * 3 + c) * 0.7 + sig * gust(time, s.seed * 100 + 90 + c) * 0.7;   // part its own, part shared along the cable
        for (const m of s.modes) { const ph = Math.sin(m.n * Math.PI * p.t) * m.v; u[0] -= m.dir[0] * ph; u[1] -= m.dir[1] * ph; u[2] -= m.dir[2] * ph; }
        const al = u[0] * s.e1[0] + u[1] * s.e1[1] + u[2] * s.e1[2]; for (let c = 0; c < 3; c++) u[c] -= al * s.e1[c];   // only the wind across the cable pushes it
        const k = 0.5 * RHO * CD * s.dia * Math.hypot(...u);
        s.modes.forEach((m, i) => { acc[i] += k * (u[0] * m.dir[0] + u[1] * m.dir[1] + u[2] * m.dir[2]) * Math.sin(m.n * Math.PI * p.t); });
      }
      s.modes.forEach((m, i) => { m.v += (2 / s.m * acc[i] / s.at.length - 2 * ZETA * m.w * m.v - m.w * m.w * m.q) * h; m.q += m.v * h; });
    }
  };
  return {
    spans,
    // Bring the cables to this moment. wind: the open-air wind now, m/s.
    step(time, wind) {
      const dt = last === null ? -1 : time - last; last = time;
      if (dt < 0 || dt > 0.5) { for (const s of spans) for (const m of s.modes) { m.q = 0; m.v = 0; } for (let k = 1200; k > 0; k--) advance(time - k / 60, 1 / 60, wind); }
      else for (let n = Math.max(1, Math.ceil(dt * 120)), k = 0; k < n && dt > 0; k++) advance(time - dt + (k + 1) * dt / n, dt / n, wind);
      for (const s of spans) {
        for (let i = 0; i < N; i++) {
          const t = s.tOf(i); let x = s.rest[3 * i], y = s.rest[3 * i + 1], z = s.rest[3 * i + 2];
          for (const m of s.modes) { const a = m.q * Math.sin(m.n * Math.PI * t); x += m.dir[0] * a; y += m.dir[1] * a; z += m.dir[2] * a; }
          s.pos[3 * i] = x; s.pos[3 * i + 1] = y; s.pos[3 * i + 2] = z;
        }
      }
    },
  };
}

// =============================================================================
// Scene 03 — 2046 Highland Micro-Jeep (Car A: 3a6467c2)
// Exact 120 Hz COM-Integrated 6-DOF VPP Suspension + Astra SI Bekker-Wong
// Deformable-Mud Terramechanics Engine (Fable-Approved Pass 6 Calibration!)
// =============================================================================

function v3(x = 0, y = 0, z = 0) { return [x, y, z]; }
function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function mul3(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function len3(a) { return Math.hypot(a[0], a[1], a[2]); }
function norm3(a) { const l = len3(a); return l > 1e-9 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 1]; }
function clamp(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }

// 3x3 row-major helpers
function expSO3(w) {
  const th = len3(w);
  if (th < 1e-12) {
    return [1, -w[2], w[1], w[2], 1, -w[0], -w[1], w[0], 1];
  }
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
  const out = new Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
    }
  }
  return out;
}
function transR3(R) {
  return [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]];
}
function mirrorR3(R) {
  // S * R * S with S = diag(1, -1, 1)
  return [R[0], -R[1], R[2], -R[3], R[4], -R[5], R[6], -R[7], R[8]];
}
function rotAxisPt(pt, orig, axisU, ang) {
  const R = expSO3(mul3(axisU, ang));
  return add3(orig, mulR3v(R, sub3(pt, orig)));
}
function quatToR3(q) {
  // q = [x, y, z, w]
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  return [
    1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
    2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
    2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
  ];
}
function quatMul(a, b) {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
function quatNorm(q) {
  const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}
function quatFromAxisAngle(ax, ang) {
  const s = Math.sin(0.5 * ang), c = Math.cos(0.5 * ang);
  return [ax[0] * s, ax[1] * s, ax[2] * s, c];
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

// Column-major 4x4 helpers (for WGSL mat4x4<f32>)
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
function mat4Ident() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function rigidMat(R0, t0, R1, t1) {
  // M = T(t1) * R1 * R0^T * T(-t0)
  const R = mulR3(R1, transR3(R0));
  const t = sub3(t1, mulR3v(R, t0));
  return mat4FromR3t(R, t);
}
function wishboneMat(pivF, pivR, out0, out1) {
  const ax = norm3(sub3(pivF, pivR));
  const mid = mul3(add3(pivF, pivR), 0.5);
  let r0 = sub3(out0, mid); r0 = sub3(r0, mul3(ax, dot3(r0, ax)));
  let r1 = sub3(out1, mid); r1 = sub3(r1, mul3(ax, dot3(r1, ax)));
  if (len3(r0) < 1e-6 || len3(r1) < 1e-6) return mat4Ident();
  const u0 = norm3(r0), u1 = norm3(r1);
  const ang = Math.atan2(dot3(ax, cross3(u0, u1)), clamp(dot3(u0, u1), -1, 1));
  const R = expSO3(mul3(ax, ang));
  const t = sub3(mid, mulR3v(R, mid));
  return mat4FromR3t(R, t);
}
function linkMat(ba, bb, ca, cb, scaleAxial = false) {
  const v0 = sub3(bb, ba), v1 = sub3(cb, ca);
  const L0 = len3(v0), L1 = len3(v1);
  if (L0 < 1e-6 || L1 < 1e-6) return mat4Ident();
  const R = rotDiffR3(v0, v1);
  let A = R;
  if (scaleAxial) {
    const d1 = mul3(v1, 1 / L1);
    const s = L1 / L0 - 1.0;
    const S = [
      1 + s * d1[0] * d1[0], s * d1[0] * d1[1], s * d1[0] * d1[2],
      s * d1[1] * d1[0], 1 + s * d1[1] * d1[1], s * d1[1] * d1[2],
      s * d1[2] * d1[0], s * d1[2] * d1[1], 1 + s * d1[2] * d1[2],
    ];
    A = mulR3(S, R);
  }
  const t = sub3(ca, mulR3v(A, ba));
  return mat4FromR3t(A, t);
}

// =============================================================================
// Main Controller Factory
// =============================================================================
export function createJeepController({ kin, rig, terrain, wetCanvasData, spline }) {
  const hpFL = kin.hardpoints.front_left;
  const hpR  = kin.hardpoints.rear;
  const fMeta = kin.front, rMeta = kin.rear;
  const fTab = fMeta.table, rTab = rMeta.table;
  const R_TIRE = hpFL.hub[2];
  const COM_LOCAL = rig.com_local_m || [0.04, 0.0, 0.72];

  const lcaAx = norm3(sub3(hpFL.lca_f, hpFL.lca_r));
  const ucaAx = norm3(sub3(hpFL.uca_f, hpFL.uca_r));

  function bilerpRow(tab, nCols, nV, iu, iv, tu, tv) {
    const i00 = (iu * nV + iv) * nCols;
    const i10 = ((iu + 1) * nV + iv) * nCols;
    const i01 = (iu * nV + iv + 1) * nCols;
    const i11 = ((iu + 1) * nV + iv + 1) * nCols;
    const w00 = (1 - tu) * (1 - tv), w10 = tu * (1 - tv), w01 = (1 - tu) * tv, w11 = tu * tv;
    const out = new Array(nCols);
    for (let k = 0; k < nCols; k++) {
      out[k] = tab[i00 + k] * w00 + tab[i10 + k] * w10 + tab[i01 + k] * w01 + tab[i11 + k] * w11;
    }
    return out;
  }

  function sampleFrontKin(jounce, rackDy, side) {
    const rUse = side > 0 ? rackDy : -rackDy;
    const fu = clamp((jounce - fMeta.jMin) / (fMeta.jMax - fMeta.jMin) * (fMeta.nj - 1), 0, fMeta.nj - 1.0001);
    const fv = clamp((rUse   - fMeta.sMin) / (fMeta.sMax - fMeta.sMin) * (fMeta.ns - 1), 0, fMeta.ns - 1.0001);
    const iu = fu | 0, iv = fv | 0;
    const row = bilerpRow(fTab, 8, fMeta.ns, iu, iv, fu - iu, fv - iv);
    const aLca = row[0], bUca = row[1];
    const tUp = [row[2], row[3], row[4]];
    const RUp = expSO3([row[5], row[6], row[7]]);
    const hub0 = hpFL.hub;
    const xUp = p => add3(add3(hub0, tUp), mulR3v(RUp, sub3(p, hub0)));

    const wc = xUp(hub0);
    const spinAx = [RUp[1], RUp[4], RUp[7]];
    const radDn = norm3([0 - spinAx[0] * (-spinAx[2]), 0 - spinAx[1] * (-spinAx[2]), -1 - spinAx[2] * (-spinAx[2])]);
    const cp = add3(wc, mul3(radDn, R_TIRE));

    // Exact contact-patch Jacobian d(cp)/d(jounce)
    const j2 = clamp(jounce + 0.004, fMeta.jMin, fMeta.jMax);
    const fu2 = clamp((j2 - fMeta.jMin) / (fMeta.jMax - fMeta.jMin) * (fMeta.nj - 1), 0, fMeta.nj - 1.0001);
    const row2 = bilerpRow(fTab, 8, fMeta.ns, fu2 | 0, iv, fu2 - (fu2 | 0), fv - iv);
    const R2 = expSO3([row2[5], row2[6], row2[7]]);
    const wc2 = add3(hub0, [row2[2], row2[3], row2[4]]);
    const s2 = [R2[1], R2[4], R2[7]];
    const rd2 = norm3([s2[0] * s2[2], s2[1] * s2[2], -1 + s2[2] * s2[2]]);
    const cp2 = add3(wc2, mul3(rd2, R_TIRE));
    const jc = mul3(sub3(cp2, cp), 1 / Math.max(j2 - jounce, 1e-4));

    const res = {
      wc, cp, R: RUp, jc,
      lca_out: rotAxisPt(hpFL.lca_bj, hpFL.lca_r, lcaAx, aLca),
      uca_out: rotAxisPt(hpFL.uca_bj, hpFL.uca_r, ucaAx, bUca),
      tie_out: xUp(hpFL.tie_out),
      cv_out:  xUp(hpFL.cv_out),
      shk_low: rotAxisPt(hpFL.shock_lo, hpFL.lca_r, lcaAx, aLca),
      rack_in: [hpFL.rack_in[0], hpFL.rack_in[1] + rUse, hpFL.rack_in[2]],
      shk_up:  hpFL.shock_hi.slice(),
      cv_in:   hpFL.cv_in.slice(),
      lca_f:   hpFL.lca_f.slice(), lca_r: hpFL.lca_r.slice(),
      uca_f:   hpFL.uca_f.slice(), uca_r: hpFL.uca_r.slice(),
    };
    if (side < 0) {
      for (const k of ["wc", "cp", "jc", "lca_out", "uca_out", "tie_out", "cv_out", "shk_low",
                       "rack_in", "shk_up", "cv_in", "lca_f", "lca_r", "uca_f", "uca_r"]) {
        res[k] = [res[k][0], -res[k][1], res[k][2]];
      }
      res.R = mirrorR3(RUp);
    }
    return res;
  }

  function sampleRearKin(heave, artic) {
    const fu = clamp((heave - rMeta.hMin) / (rMeta.hMax - rMeta.hMin) * (rMeta.nh - 1), 0, rMeta.nh - 1.0001);
    const fv = clamp((artic - rMeta.aMin) / (rMeta.aMax - rMeta.aMin) * (rMeta.na - 1), 0, rMeta.na - 1.0001);
    const iu = fu | 0, iv = fv | 0;
    const row = bilerpRow(rTab, 6, rMeta.na, iu, iv, fu - iu, fv - iv);
    const tAx = [row[0], row[1], row[2]];
    const RAx = expSO3([row[3], row[4], row[5]]);
    const ctr0 = hpR.axle_ctr;
    const xAx = p => add3(add3(ctr0, tAx), mulR3v(RAx, sub3(p, ctr0)));

    const wcl = xAx(hpR.hub_L), wcr = xAx(hpR.hub_R);
    const spinAx = [RAx[1], RAx[4], RAx[7]];
    const radDn = norm3([spinAx[0] * spinAx[2], spinAx[1] * spinAx[2], -1 + spinAx[2] * spinAx[2]]);
    const cpl = add3(wcl, mul3(radDn, R_TIRE));
    const cpr = add3(wcr, mul3(radDn, R_TIRE));

    const h2 = clamp(heave + 0.004, rMeta.hMin, rMeta.hMax);
    const fu2 = clamp((h2 - rMeta.hMin) / (rMeta.hMax - rMeta.hMin) * (rMeta.nh - 1), 0, rMeta.nh - 1.0001);
    const rowH = bilerpRow(rTab, 6, rMeta.na, fu2 | 0, iv, fu2 - (fu2 | 0), fv - iv);
    const Rh = expSO3([rowH[3], rowH[4], rowH[5]]);
    const wclH = add3(add3(ctr0, [rowH[0], rowH[1], rowH[2]]), mulR3v(Rh, sub3(hpR.hub_L, ctr0)));
    const wcrH = add3(add3(ctr0, [rowH[0], rowH[1], rowH[2]]), mulR3v(Rh, sub3(hpR.hub_R, ctr0)));
    const invDh = 1 / Math.max(h2 - heave, 1e-4);

    return {
      ac: xAx(ctr0), R: RAx, wcl, wcr, cpl, cpr,
      jc_l: mul3(sub3(wclH, wcl), invDh),
      jc_r: mul3(sub3(wcrH, wcr), invDh),
      shk_l: xAx(hpR.shock_lo_L), shk_r: xAx(hpR.shock_lo_R),
      rl_ax: xAx(hpR.ll_ax_L), rr_ax: xAx(hpR.ll_ax_R),
      up_ax: xAx(hpR.ul_ax), pan_ax: xAx(hpR.pan_ax),
      pin_ax: xAx([ctr0[0] + 0.15, ctr0[1], ctr0[2]]),
      shk_up_l: hpR.shock_hi_L.slice(), shk_up_r: hpR.shock_hi_R.slice(),
      ll_fr: hpR.ll_ch_L.slice(), lr_fr: hpR.ll_ch_R.slice(),
      up_fr: hpR.ul_ch.slice(), pan_fr: hpR.pan_ch.slice(),
      tcase: [0.02, 0.0, 0.41],
    };
  }

  const fl0 = sampleFrontKin(0, 0, +1);
  const fr0 = sampleFrontKin(0, 0, -1);
  const rr0 = sampleRearKin(0, 0);

  // ===========================================================================
  // Fine 40mm Local Deformable-Mud Corridor (Astra SI Bekker-Wong Calibration!)
  // Bounds: x in [-15.8, -1.8], y in [14.8, 21.6] -> 351 x 171 cells (dx=0.04m)
  // ===========================================================================
  const gx0 = -15.8, gx1 = -1.8, gy0 = 14.8, gy1 = 21.6, dx = 0.04;
  const gnx = Math.round((gx1 - gx0) / dx) + 1;
  const gny = Math.round((gy1 - gy0) / dx) + 1;
  const nCells = gnx * gny;

  const Z0 = new Float32Array(nCells);
  const qSoil = new Float32Array(nCells);
  const p50Arr = new Float32Array(nCells);
  const nExpArr = new Float32Array(nCells);
  const zLimArr = new Float32Array(nCells);
  const dzMud = new Float32Array(nCells);
  const zYield = new Float32Array(nCells);
  // GPU upload packing: rgba32float or rgba16float -> we use Float32Array (4 floats/cell) packed into rgba16float!
  // Let's use r = dzMud, g = rutWetPool, b = bermH, a = qSoil
  const mudTexData = new Float32Array(nCells * 4);

  function sampleTerrainBilinear(x, y) {
    const fx = clamp((x - terrain.ox) / terrain.ex * (terrain.nx - 1), 0, terrain.nx - 1.0001);
    const fy = clamp((y - terrain.oy) / terrain.ey * (terrain.ny - 1), 0, terrain.ny - 1.0001);
    const ix = fx | 0, iy = fy | 0, tx = fx - ix, ty = fy - iy;
    const vf = terrain.vf32, nx = terrain.nx;
    const z00 = vf[(iy * nx + ix) * 8 + 2];
    const z10 = vf[(iy * nx + ix + 1) * 8 + 2];
    const z01 = vf[((iy + 1) * nx + ix) * 8 + 2];
    const z11 = vf[((iy + 1) * nx + ix + 1) * 8 + 2];
    return z00 * (1 - tx) * (1 - ty) + z10 * tx * (1 - ty) + z01 * (1 - tx) * ty + z11 * tx * ty;
  }

  // Initialize corridor from exact Scene 03 DEM + wet_ao_rgba + natural wet bog pockets along track!
  const wData = wetCanvasData ? wetCanvasData.data : null;
  const wW = wetCanvasData ? wetCanvasData.width : 1;
  const wH = wetCanvasData ? wetCanvasData.height : 1;

  for (let j = 0; j < gny; j++) {
    const y = gy0 + j * dx;
    const sv = clamp(((y - terrain.oy) / terrain.ey * (wH - 1)) | 0, 0, wH - 1);
    for (let i = 0; i < gnx; i++) {
      const x = gx0 + i * dx;
      const idx = j * gnx + i;
      const zDem = sampleTerrainBilinear(x, y);
      let wetR = 0.45, pudG = 0.25;
      if (wData) {
        const su = clamp(((x - terrain.ox) / terrain.ex * (wW - 1)) | 0, 0, wW - 1);
        const o = (sv * wW + su) * 4;
        wetR = wData[o] / 255;
        pudG = wData[o + 1] / 255;
      }
      // Subtle asymmetric wet bog pocket on track mid-section (leaves DEM elevation untouched at edges -> 0 seam!)
      const dx1 = x + 10.6, dy1 = y - 18.0;
      const u1 = dx1 * 0.94 + dy1 * 0.34, v1 = -dx1 * 0.34 + dy1 * 0.94;
      const bog1 = Math.exp(-((u1 / 0.72) ** 2) - ((v1 / 0.48) ** 2));
      const dx2 = x + 7.9, dy2 = y - 18.25;
      const u2 = dx2 * 0.94 + dy2 * 0.34, v2 = -dx2 * 0.34 + dy2 * 0.94;
      const bog2 = Math.exp(-((u2 / 0.65) ** 2) - ((v2 / 0.44) ** 2));

      Z0[idx] = zDem - 0.042 * bog1 - 0.032 * bog2;
      const q = clamp(0.90 * pudG + 0.10 * wetR + 0.52 * bog1 + 0.42 * bog2, 0.14, 0.88);
      qSoil[idx] = q;
      let logP50, nE;
      if (q <= 0.40) {
        const t = clamp((q - 0.12) / 0.28, 0, 1);
        logP50 = Math.log(270180) * (1 - t) + Math.log(74176) * t;
        nE = 0.90 * (1 - t) + 1.00 * t;
      } else {
        const t = clamp((q - 0.40) / 0.45, 0, 1);
        logP50 = Math.log(74176) * (1 - t) + Math.log(34822) * t;
        nE = 1.00 * (1 - t) + 0.85 * t;
      }
      p50Arr[idx] = Math.exp(logP50);
      nExpArr[idx] = nE;
      zLimArr[idx] = 0.045 + 0.088 * clamp((q - 0.12) / 0.73, 0, 1);
      mudTexData[idx * 4 + 3] = q;
    }
  }

  let dirtyMinX = 0, dirtyMaxX = gnx - 1, dirtyMinY = 0, dirtyMaxY = gny - 1, hasDirty = true;
  function markDirty(i0, i1, j0, j1) {
    if (!hasDirty) {
      dirtyMinX = i0; dirtyMaxX = i1; dirtyMinY = j0; dirtyMaxY = j1;
      hasDirty = true;
    } else {
      if (i0 < dirtyMinX) dirtyMinX = i0;
      if (i1 > dirtyMaxX) dirtyMaxX = i1;
      if (j0 < dirtyMinY) dirtyMinY = j0;
      if (j1 > dirtyMaxY) dirtyMaxY = j1;
    }
  }

  function resetMud() {
    dzMud.fill(0);
    zYield.fill(0);
    for (let idx = 0; idx < nCells; idx++) {
      mudTexData[idx * 4 + 0] = 0;
      mudTexData[idx * 4 + 1] = 0;
      mudTexData[idx * 4 + 2] = 0;
    }
    markDirty(0, gnx - 1, 0, gny - 1);
  }

  function sampleCell(x, y) {
    if (x < gx0 || x > gx1 || y < gy0 || y > gy1) {
      const z = sampleTerrainBilinear(x, y);
      const eps = 0.16;
      const dzdx = (sampleTerrainBilinear(x + eps, y) - sampleTerrainBilinear(x - eps, y)) / (2 * eps);
      const dzdy = (sampleTerrainBilinear(x, y + eps) - sampleTerrainBilinear(x, y - eps)) / (2 * eps);
      return { z, n: norm3([-dzdx, -dzdy, 1.0]), p50: 145000, nE: 0.92, zY: 0, zLim: 0.055, q: 0.28, inCorr: false };
    }
    const fx = clamp((x - gx0) / dx, 0, gnx - 1.0001);
    const fy = clamp((y - gy0) / dx, 0, gny - 1.0001);
    const ix = fx | 0, iy = fy | 0, tx = fx - ix, ty = fy - iy;
    const i00 = iy * gnx + ix, i10 = i00 + 1, i01 = i00 + gnx, i11 = i01 + 1;
    const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
    const z = (Z0[i00] + dzMud[i00]) * w00 + (Z0[i10] + dzMud[i10]) * w10 +
              (Z0[i01] + dzMud[i01]) * w01 + (Z0[i11] + dzMud[i11]) * w11;
    const p50  = p50Arr[i00]  * w00 + p50Arr[i10]  * w10 + p50Arr[i01]  * w01 + p50Arr[i11]  * w11;
    const nE   = nExpArr[i00] * w00 + nExpArr[i10] * w10 + nExpArr[i01] * w01 + nExpArr[i11] * w11;
    const zY   = zYield[i00]  * w00 + zYield[i10]  * w10 + zYield[i01]  * w01 + zYield[i11]  * w11;
    const zLim = zLimArr[i00] * w00 + zLimArr[i10] * w10 + zLimArr[i01] * w01 + zLimArr[i11] * w11;
    const q    = qSoil[i00]   * w00 + qSoil[i10]   * w10 + qSoil[i01]   * w01 + qSoil[i11]   * w11;

    const xl = Math.max(0, ix - 1), xr = Math.min(gnx - 1, ix + 1);
    const yd = Math.max(0, iy - 1), yu = Math.min(gny - 1, iy + 1);
    const dzdx = ((Z0[iy * gnx + xr] + dzMud[iy * gnx + xr]) - (Z0[iy * gnx + xl] + dzMud[iy * gnx + xl])) / Math.max((xr - xl) * dx, 1e-4);
    const dzdy = ((Z0[yu * gnx + ix] + dzMud[yu * gnx + ix]) - (Z0[yd * gnx + ix] + dzMud[yd * gnx + ix])) / Math.max((yu - yd) * dx, 1e-4);
    const n = norm3([-dzdx, -dzdy, 1.0]);
    return { z, n, p50, nE, zY, zLim, q, inCorr: true };
  }

  function solveSeriesContactAndImprint(cpW, fwdXY, latXY, approachD, vn, kTire, cTire, wheelSpin, dt, imprint) {
    const bW = 0.252, lP = 0.260, Ap = bW * lP;
    const sc = sampleCell(cpW[0], cpW[1]);
    const sl = sampleCell(cpW[0] + latXY[0] * 0.11, cpW[1] + latXY[1] * 0.11);
    const sr = sampleCell(cpW[0] - latXY[0] * 0.11, cpW[1] - latXY[1] * 0.11);
    const nEff = norm3([
      0.5 * sc.n[0] + 0.25 * sl.n[0] + 0.25 * sr.n[0],
      0.5 * sc.n[1] + 0.25 * sl.n[1] + 0.25 * sr.n[1],
      0.5 * sc.n[2] + 0.25 * sl.n[2] + 0.25 * sr.n[2],
    ]);
    if (approachD <= 0) return { fn: 0, nEff, fComp: 0, zSink: sc.zY, q: sc.q };

    const p50 = sc.p50, nE = sc.nE, zY0 = sc.zY, zLim = sc.zLim, q = sc.q;
    let lo = 0, hi = approachD;
    for (let it = 0; it < 12; it++) {
      const mid = 0.5 * (lo + hi);
      const fT = Math.max(0, kTire * (approachD - mid));
      const zTot = zY0 + mid;
      let fS = 0;
      if (zTot > 1e-6) {
        const pSoft = p50 * Math.pow(zTot / 0.05, nE);
        fS = Ap * (zTot > zLim ? (pSoft + 2.8e6 * (zTot - zLim)) : pSoft);
      }
      if (fS < fT) lo = mid; else hi = mid;
    }
    const zExtra = 0.5 * (lo + hi);
    const fnStatic = Math.max(0, kTire * (approachD - zExtra));
    const cMud = 350 + 1450 * q;
    const fn = Math.max(0, fnStatic - (cTire + cMud * 0.35) * vn);
    const zNew = Math.min(zLim + 0.02, zY0 + zExtra);
    const dzY = Math.max(0, zNew - zY0);
    let fComp = 0;
    if (dzY > 1e-5) {
      const Keff = p50 / Math.pow(0.05, nE);
      fComp = bW * Keff / (nE + 1) * (Math.pow(Math.max(zNew, 0), nE + 1) - Math.pow(Math.max(zY0, 0), nE + 1));
    }

    if (imprint && sc.inCorr && dzY > 1e-5) {
      const fx = (cpW[0] - gx0) / dx, fy = (cpW[1] - gy0) / dx;
      const rad = 8;
      const i0 = Math.max(2, (fx | 0) - rad), i1 = Math.min(gnx - 3, (fx | 0) + rad);
      const j0 = Math.max(2, (fy | 0) - rad), j1 = Math.min(gny - 3, (fy | 0) + rad);
      const fl = Math.hypot(fwdXY[0], fwdXY[1]) || 1;
      const fwd0 = fwdXY[0] / fl, fwd1 = fwdXY[1] / fl;
      const lat0 = -fwd1, lat1 = fwd0;
      const lugPh = wheelSpin * 26.0;
      let carvedVol = 0, bermWSum = 0;
      const bermCells = [];

      for (let j = j0; j <= j1; j++) {
        const dy = (gy0 + j * dx) - cpW[1];
        for (let i = i0; i <= i1; i++) {
          const dxp = (gx0 + i * dx) - cpW[0];
          const uf = dxp * fwd0 + dy * fwd1;
          const ul = dxp * lat0 + dy * lat1;
          if (Math.abs(uf) > 0.17 || Math.abs(ul) > 0.26) continue;
          const wf = Math.exp(-((uf / 0.12) ** 2));
          const al = Math.abs(ul);
          const idx = j * gnx + i;
          if (al <= 0.152) {
            const wallW = al < 0.096 ? 1.0 : 0.5 * (1 + Math.cos((al - 0.096) / 0.056 * Math.PI));
            const lugR = 0.004 * Math.sin(uf * 42 + lugPh + (ul > 0 ? 1.4 : 0));
            const zTgt = Math.max(0, (zNew + lugR) * wf * wallW);
            if (zTgt > zYield[idx]) {
              const dAdd = (zTgt - zYield[idx]) * Math.min(1.0, dt * 18.0);
              zYield[idx] += dAdd;
              dzMud[idx] = Math.min(dzMud[idx], -zYield[idx]);
              carvedVol += dAdd;
              const rd = clamp(-dzMud[idx] / 0.045, 0, 1);
              mudTexData[idx * 4 + 0] = dzMud[idx];
              mudTexData[idx * 4 + 1] = clamp(rd * (0.72 + 0.38 * qSoil[idx]), 0, 1);
            }
          } else if (al <= 0.250 && zYield[idx] < 0.004) {
            const tb = (al - 0.152) / 0.098;
            const wb = wf * Math.pow(Math.sin(tb * Math.PI), 1.3);
            if (wb > 1e-4) { bermCells.push(idx, wb); bermWSum += wb; }
          }
        }
      }
      if (carvedVol > 1e-7 && bermWSum > 1e-6) {
        const volB = carvedVol * 0.42;
        for (let k = 0; k < bermCells.length; k += 2) {
          const idx = bermCells[k], wb = bermCells[k + 1];
          dzMud[idx] = Math.min(0.040, dzMud[idx] + volB * (wb / bermWSum));
          mudTexData[idx * 4 + 0] = dzMud[idx];
          mudTexData[idx * 4 + 2] = clamp(dzMud[idx] / 0.024, 0, 1);
        }
      }
      if (carvedVol > 1e-7) markDirty(i0, i1, j0, j1);
    }
    return { fn, nEff, fComp, zSink: Math.max(sc.zY, zNew), q };
  }

  // ===========================================================================
  // 120 Hz COM-Integrated 6-DOF + 4-Wheel VPP Vehicle State
  // ===========================================================================
  const M_SPRUNG = 960.0, M_UNSPR = 36.0;
  const I_BODY = [290.0, 880.0, 940.0];
  const K_SPR = [19000, 19000, 21000, 21000];
  const C_COMP = 1350, C_REB = 2250, K_ARB_F = 2000, K_ARB_R = 1200;
  const K_TIRE = 150000, C_TIRE = 1000;
  const F_PRELOAD = [2420, 2420, 2290, 2290];

  // Parked hero placement on west cottage apron & hidden behind-house courtyard bay
  const PARK_XY = [-4.85, 19.15];
  const PARK_YAW = -0.36; // Nose angled slightly right & toward camera -> iconic M-gullwing front 3/4!
  const BEHIND_XY = [4.10, 24.80]; // 100% hidden behind stone cottage on dead-flat shelf (z=-4.54m, d_wall=+2.87m!)
  const BEHIND_YAW = 0.56; // Facing ENE along the flat back courtyard bay

  function buildDensePath(waypoints, stepM = 0.35) {
    const pts = [];
    for (let i = 0; i < waypoints.length - 1; i++) {
      const a = waypoints[i], b = waypoints[i + 1];
      const segL = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const n = Math.max(1, Math.ceil(segL / stepM));
      for (let k = 0; k < n; k++) {
        const f = k / n;
        pts.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
      }
    }
    pts.push(waypoints[waypoints.length - 1].slice());
    return pts;
  }

  // Event 1 ("jeep_arrive"): Deep off-frame left forest track (lights creep through pines first!) -> clears trunks -> parks behind cottage!
  const ARRIVE_PATH = buildDensePath([
    [-25.8,  9.60],
    [-23.2, 11.15],
    [-20.5, 12.60],
    [-18.2, 14.15],
    [-16.4, 15.65],
    [-14.2, 16.45],
    [-11.4, 17.48],
    [ -8.2, 18.38],
    [ -4.8, 19.22],
    [ -2.2, 20.15],
    [ -0.3, 21.25],
    [  1.4, 22.55],
    [  3.0, 23.95],
    [  4.4, 24.95],
    [  5.4, 25.55],
  ], 0.35);

  // Event 2 ("jeep_turn_depart") Leg 5 exit path: From behind-house K-turn -> emerges around left gable -> returns down muddy track off-frame left!
  const DEPART_PATH = buildDensePath([
    [  4.4, 24.75],
    [  2.7, 23.75],
    [  1.2, 22.45],
    [ -0.4, 21.20],
    [ -2.2, 20.15],
    [ -4.8, 19.22],
    [ -8.2, 18.38],
    [-11.4, 17.48],
    [-14.2, 16.45],
    [-16.8, 15.45],
    [-20.5, 12.60],
    [-24.8, 10.10],
  ], 0.35);

  // Scene 03 Persistent World State (matches Dusk 01c & Laundry 02a world_state.json schema!)
  const worldState = {
    scene: "03-forest-house",
    patches: {
      jeep_location: "away",     // "away" | "arriving" | "behind_house" | "departing" | "apron"
      jeep_lights: "off",        // "off" | "on" | "turning_off" | "turning_on"
      jeep_maneuver: "idle",     // "idle" | "track_in" | "behind_park" | "kturn_fwd" | "kturn_rev" | "track_out"
      mud_ruts_carved: false,
    },
    recent_actors: [],
    history: [],
    quiet: false,
  };
  function pushWorldHistory(eventId, detail) {
    worldState.history.push({ event: eventId, detail, t_sim: Number(simTime.toFixed(2)) });
    if (worldState.history.length > 64) worldState.history.shift();
  }

  let mode = "away"; // "away" | "arrive" | "depart" | "behind" | "parked" | "flex"
  let comPos = [0, 0, 0], comVel = [0, 0, 0], quat = [0, 0, 0, 1], omega = [0, 0, 0];
  let jW = [0, 0, 0, 0], vjW = [0, 0, 0, 0], rackDy = 0, spins = [0, 0, 0, 0];
  let sinksNow = [0, 0, 0, 0];
  let simTime = 0, accum = 0, wiperAng = 0, brakeOn = 0, reverseOn = 0, headlightOn = 0.0;
  let eventDone = false;
  let eventPhase = "idle";
  let stopClock = 0;

  const partMatsF32 = new Float32Array(35 * 16);
  const prevPartMatsF32 = new Float32Array(35 * 16);
  const coilF32 = new Float32Array(8 * 4); // 4 coils x (p0.xyz, rCoil) + (p1.xyz, nTurns)

  function setInitialPose(x, y, yaw) {
    const sc = sampleCell(x, y);
    quat = quatFromAxisAngle([0, 0, 1], yaw);
    const R0 = quatToR3(quat);
    const orig0 = [x, y, sc.z + 0.01];
    comPos = add3(orig0, mulR3v(R0, COM_LOCAL));
    comVel = [0, 0, 0];
    omega = [0, 0, 0];
    jW = [0, 0, 0, 0];
    vjW = [0, 0, 0, 0];
    rackDy = 0;
    sinksNow = [0, 0, 0, 0];
  }

  function stepPhysics(dt, isSettle, cmdIn, steerOverrideArg = null, imprint = true) {
    const cmd = (typeof cmdIn === "object" && cmdIn !== null)
      ? cmdIn
      : { vTgt: cmdIn, brake: cmdIn < 0, steerOverride: steerOverrideArg, pathPts: spline };
    const R = quatToR3(quat);
    const origW = sub3(comPos, mulR3v(R, COM_LOCAL));
    const fwdW = [R[0], R[3], R[6]], latW = [R[1], R[4], R[7]], upW = [R[2], R[5], R[8]];

    // Pure-pursuit lookahead steering along active polyline (or explicit lock during K-turn!)
    let rackTgt = 0;
    const steerOv = cmd.steerOverride !== undefined ? cmd.steerOverride : steerOverrideArg;
    const pathPts = cmd.pathPts || spline;
    if (steerOv !== null && steerOv !== undefined) {
      rackTgt = steerOv;
    } else if (!isSettle && pathPts && pathPts.length > 4) {
      let bestI = 0, bestD = 1e9;
      for (let i = 0; i < pathPts.length; i++) {
        const d = Math.hypot(pathPts[i][0] - origW[0], pathPts[i][1] - origW[1]);
        if (d < bestD) { bestD = d; bestI = i; }
      }
      const tgt = pathPts[Math.min(pathPts.length - 1, bestI + 7)];
      const dy = tgt[1] - origW[1], dxp = tgt[0] - origW[0];
      const angErr = Math.atan2(
        Math.sin(Math.atan2(dy, dxp) - Math.atan2(fwdW[1], fwdW[0])),
        Math.cos(Math.atan2(dy, dxp) - Math.atan2(fwdW[1], fwdW[0]))
      );
      rackTgt = clamp(angErr * 0.145, -0.055, 0.055);
    }
    rackDy += (rackTgt - rackDy) * Math.min(1, dt * 8.5);

    const vFwd = dot3(comVel, fwdW);
    const rH = 0.5 * (jW[2] + jW[3]), rA = 0.5 * (jW[2] - jW[3]);
    const fl = sampleFrontKin(jW[0], rackDy, +1);
    const fr = sampleFrontKin(jW[1], rackDy, -1);
    const rr = sampleRearKin(rH, rA);

    const Fb = [0, 0, -9.81 * M_SPRUNG];
    const Tb = [0, 0, 0];
    const wSpecs = [
      [0, fl.cp, fl.jc, K_ARB_F * (jW[0] - jW[1]), true],
      [1, fr.cp, fr.jc, K_ARB_F * (jW[1] - jW[0]), true],
      [2, rr.cpl, rr.jc_l, K_ARB_R * (jW[2] - jW[3]), false],
      [3, rr.cpr, rr.jc_r, K_ARB_R * (jW[3] - jW[2]), false],
    ];
    const newJ = jW.slice(), newVj = vjW.slice();
    const omegaW = mulR3v(R, omega);

    for (const [wi, cpB, jcB, fArb, isFront] of wSpecs) {
      const cpW = add3(origW, mulR3v(R, cpB));
      const rArmW = mulR3v(R, sub3(cpB, COM_LOCAL));
      const vCpW = add3(add3(comVel, cross3(omegaW, rArmW)), mulR3v(R, mul3(jcB, vjW[wi])));
      const sc0 = sampleCell(cpW[0], cpW[1]);
      const approachD = sc0.z - cpW[2];
      const steerA = isFront ? (rackDy / 0.058 * 0.64) : 0;
      const wf = add3(mul3(fwdW, Math.cos(steerA)), mul3(latW, Math.sin(steerA)));
      const wl = norm3(cross3(upW, wf));

      const ct = solveSeriesContactAndImprint(cpW, [wf[0], wf[1]], [wl[0], wl[1]], approachD, vCpW[2], K_TIRE, C_TIRE, spins[wi], dt, imprint && !isSettle);
      sinksNow[wi] = ct.zSink;

      let FtW = [0, 0, 0];
      if (ct.fn > 1.0) {
        const nE = ct.nEff;
        const wfT = norm3(sub3(wf, mul3(nE, dot3(wf, nE))));
        const wlT = cross3(nE, wfT);
        const vLon = dot3(vCpW, wfT);
        const vLat = dot3(vCpW, wlT);
        let fLon, fLat;
        if (isSettle || cmd.brake) {
          // Braking / static hold (wet-peat mu <= 0.44 on track; firm compacted gravel mu = 0.72 behind house!)
          const bias = isFront ? 1.24 : 0.76;
          const bGain = sc0.inCorr ? 1250 : 2100;
          const bMax  = sc0.inCorr ? 780 : 1450;
          const fDrv = isSettle
            ? clamp(-vLon * 3500, -0.6 * ct.fn, 0.6 * ct.fn)
            : -clamp(vLon * bGain * bias, -bMax * bias, bMax * bias);
          const fLonR = fDrv - (isSettle ? 0 : ct.fComp * Math.tanh(vLon / 0.15));
          const fLatR = -vLat * 5400;
          const muCap = isSettle ? 0.78 : (sc0.inCorr ? Math.min(0.45, 0.50 - 0.14 * ct.q) : 0.72);
          const fTan = Math.hypot(fLonR, fLatR);
          const scT = Math.min(1, (muCap * ct.fn) / Math.max(fTan, 1e-4));
          fLon = fLonR * scT; fLat = fLatR * scT;
          if (!isSettle) spins[wi] += (vLon / R_TIRE) * dt;
        } else {
          // True forward OR reverse 4WD throttle!
          const fDrv = clamp((cmd.vTgt - vFwd) * 1550, -1850, 1850);
          const fLonR = fDrv - ct.fComp * Math.tanh(vLon / 0.15);
          const fLatR = -vLat * (sc0.inCorr ? 6200 : 10500);
          const muCap = sc0.inCorr ? (0.68 - 0.24 * ct.q) : 0.85;
          const fTan = Math.hypot(fLonR, fLatR);
          const scT = Math.min(1, (muCap * ct.fn) / Math.max(fTan, 1e-4));
          fLon = fLonR * scT; fLat = fLatR * scT;
          spins[wi] += (vLon / R_TIRE) * dt;
        }
        FtW = add3(add3(mul3(nE, ct.fn), mul3(wfT, fLon)), mul3(wlT, fLat));
      }

      const cD = vjW[wi] > 0 ? C_COMP : C_REB;
      let fStop = 0;
      if (jW[wi] > 0.095) fStop = 120000 * Math.pow(jW[wi] - 0.095, 1.5);
      else if (jW[wi] < -0.085) fStop = -100000 * Math.pow(-0.085 - jW[wi], 1.5);
      const fSusp = F_PRELOAD[wi] + K_SPR[wi] * jW[wi] + cD * vjW[wi] + fArb + fStop;

      const fNetB = mulR3Tv(R, add3(FtW, [0, 0, -9.81 * M_UNSPR]));
      const qU = dot3(jcB, fNetB);
      let vjN = vjW[wi] + ((qU - fSusp) / M_UNSPR) * dt;
      const jN = clamp(jW[wi] + vjN * dt, -0.105, 0.125);
      if (jN === -0.105 || jN === 0.125) vjN *= 0.15;
      newJ[wi] = jN; newVj[wi] = vjN;

      const fToBodyW = mulR3v(R, [fNetB[0], fNetB[1], fSusp]);
      Fb[0] += fToBodyW[0]; Fb[1] += fToBodyW[1]; Fb[2] += fToBodyW[2];
      const tW = cross3(rArmW, fToBodyW);
      Tb[0] += tW[0]; Tb[1] += tW[1]; Tb[2] += tW[2];
    }
    jW = newJ; vjW = newVj;

    comVel[0] += (Fb[0] / M_SPRUNG) * dt;
    comVel[1] += (Fb[1] / M_SPRUNG) * dt;
    comVel[2] += (Fb[2] / M_SPRUNG) * dt;
    if (isSettle) {
      const damp = Math.exp(-3.5 * dt);
      comVel[0] *= damp; comVel[1] *= damp; comVel[2] *= damp;
      omega[0] *= damp; omega[1] *= damp; omega[2] *= damp;
    }
    comPos[0] += comVel[0] * dt;
    comPos[1] += comVel[1] * dt;
    comPos[2] += comVel[2] * dt;

    const TbLoc = mulR3Tv(R, Tb);
    const Iw = [I_BODY[0] * omega[0], I_BODY[1] * omega[1], I_BODY[2] * omega[2]];
    const wCrossIw = cross3(omega, Iw);
    omega[0] += ((TbLoc[0] - wCrossIw[0]) / I_BODY[0]) * dt;
    omega[1] += ((TbLoc[1] - wCrossIw[1]) / I_BODY[1]) * dt;
    omega[2] += ((TbLoc[2] - wCrossIw[2]) / I_BODY[2]) * dt;

    const dq = [0.5 * omega[0] * dt, 0.5 * omega[1] * dt, 0.5 * omega[2] * dt, 1.0];
    quat = quatNorm(quatMul(quat, dq));
  }

  function writePartPalette() {
    prevPartMatsF32.set(partMatsF32);
    const Rch = quatToR3(quat);
    const origW = sub3(comPos, mulR3v(Rch, COM_LOCAL));
    const Mch = mat4FromR3t(Rch, origW);

    const rH = 0.5 * (jW[2] + jW[3]), rA = 0.5 * (jW[2] - jW[3]);
    const fl = sampleFrontKin(jW[0], rackDy, +1);
    const fr = sampleFrontKin(jW[1], rackDy, -1);
    const rr = sampleRearKin(rH, rA);

    const localMats = new Array(35);
    localMats[0] = mat4Ident();

    // Front Left (1..9) & Front Right (10..18)
    for (const [s0, s1, bId, spin, ci] of [[fl0, fl, 1, spins[0], 0], [fr0, fr, 10, spins[1], 1]]) {
      localMats[bId + 0] = wishboneMat(s0.lca_f, s0.lca_r, s0.lca_out, s1.lca_out);
      localMats[bId + 1] = wishboneMat(s0.uca_f, s0.uca_r, s0.uca_out, s1.uca_out);
      localMats[bId + 2] = rigidMat(s0.R, s0.wc, s1.R, s1.wc);
      const Rspin = mulR3(s1.R, expSO3([0, spin, 0]));
      localMats[bId + 3] = rigidMat(s0.R, s0.wc, Rspin, s1.wc);
      localMats[bId + 4] = linkMat(s0.rack_in, s0.tie_out, s1.rack_in, s1.tie_out, false);
      localMats[bId + 5] = linkMat(s0.cv_in, s0.cv_out, s1.cv_in, s1.cv_out, true);
      localMats[bId + 6] = linkMat(s0.shk_up, s0.shk_low, s1.shk_up, s1.shk_low, false);
      localMats[bId + 7] = linkMat(s0.shk_low, s0.shk_up, s1.shk_low, s1.shk_up, false);
      // Coil spring stretches cleanly between shock_hi and shock_lo!
      localMats[bId + 8] = linkMat(s0.shk_up, s0.shk_low, s1.shk_up, s1.shk_low, true);
      const p0W = add3(origW, mulR3v(Rch, s1.shk_up));
      const p1W = add3(origW, mulR3v(Rch, s1.shk_low));
      coilF32.set([p0W[0], p0W[1], p0W[2], 0.044, p1W[0], p1W[1], p1W[2], 7.0], ci * 8);
    }

    // Rear Rigid Portal Axle (19..32)
    localMats[19] = rigidMat(rr0.R, rr0.ac, rr.R, rr.ac);
    localMats[20] = rigidMat(rr0.R, rr0.wcl, mulR3(rr.R, expSO3([0, spins[2], 0])), rr.wcl);
    localMats[21] = rigidMat(rr0.R, rr0.wcr, mulR3(rr.R, expSO3([0, spins[3], 0])), rr.wcr);
    localMats[22] = linkMat(rr0.ll_fr, rr0.rl_ax, rr.ll_fr, rr.rl_ax, false);
    localMats[23] = linkMat(rr0.lr_fr, rr0.rr_ax, rr.lr_fr, rr.rr_ax, false);
    localMats[24] = linkMat(rr0.up_fr, rr0.up_ax, rr.up_fr, rr.up_ax, false);
    localMats[25] = linkMat(rr0.pan_fr, rr0.pan_ax, rr.pan_fr, rr.pan_ax, false);
    localMats[26] = linkMat(rr0.tcase, rr0.pin_ax, rr.tcase, rr.pin_ax, true);
    for (const [bId, su0, sl0, su1, sl1, ci] of [
      [27, rr0.shk_up_l, rr0.shk_l, rr.shk_up_l, rr.shk_l, 2],
      [30, rr0.shk_up_r, rr0.shk_r, rr.shk_up_r, rr.shk_r, 3],
    ]) {
      localMats[bId + 0] = linkMat(su0, sl0, su1, sl1, false);
      localMats[bId + 1] = linkMat(sl0, su0, sl1, su1, false);
      localMats[bId + 2] = linkMat(su0, sl0, su1, sl1, true);
      const p0W = add3(origW, mulR3v(Rch, su1));
      const p1W = add3(origW, mulR3v(Rch, sl1));
      coilF32.set([p0W[0], p0W[1], p0W[2], 0.046, p1W[0], p1W[1], p1W[2], 7.0], ci * 8);
    }

    // Bottom-cowl mounted windshield wiper (Part 33):
    // Re-anchors the wiper mesh from its bind-space top pivot (0.29, -0.22, 1.55) down onto the lower
    // windshield cowl spindle (0.525, -0.30, 1.175), rotated +0.80 rad in the exact windshield plane so
    // it parks neatly along the bottom gasket and sweeps smoothly UP across the driver's glass!
    const wpBind = rig.wiper_pivot || [0.29, -0.22, 1.55];
    const wpCowl = [0.525, -0.30, 1.175];
    const wAx = norm3([0.889, 0.0, 0.458]);
    const Rw = expSO3(mul3(wAx, 0.80 + wiperAng * 2.15));
    localMats[33] = mat4FromR3t(Rw, sub3(wpCowl, mulR3v(Rw, wpBind)));

    // Articulated RHD Steering Wheel (Part 34) coupled 1:1 with steering rack + driver Arm IK!
    const sw = rig.steering_wheel || { center: [0.17, -0.32, 1.17], axis: [-0.882, 0.0, 0.471] };
    const swC = sw.center, swAx = norm3(sw.axis);
    const swAng = clamp(rackDy / 0.058, -1, 1) * 1.45 * Math.PI;
    const Rsw = expSO3(mul3(swAx, swAng));
    localMats[34] = mat4FromR3t(Rsw, sub3(swC, mulR3v(Rsw, swC)));

    for (let pid = 0; pid < 35; pid++) {
      mat4Mul(Mch, localMats[pid] || mat4Ident(), partMatsF32.subarray(pid * 16, pid * 16 + 16));
    }
  }

  // Pre-imprint realistic approaching wet mud tracks along the muddy corridor
  function preCarveApproachTracks(maxX = PARK_XY[0] + 0.5) {
    resetMud();
    for (let k = 0; k < ARRIVE_PATH.length - 1; k++) {
      const p0 = ARRIVE_PATH[k], p1 = ARRIVE_PATH[k + 1];
      if (p0[0] > maxX) break;
      const fwd = norm3([p1[0] - p0[0], p1[1] - p0[1], 0]);
      const lat = [-fwd[1], fwd[0], 0];
      for (let s = 0; s < 3; s++) {
        const f = s / 3;
        const cx = p0[0] + (p1[0] - p0[0]) * f;
        const cy = p0[1] + (p1[1] - p0[1]) * f;
        if (cx > maxX) break;
        for (const side of [-0.71, +0.71]) {
          const wx = cx + lat[0] * side, wy = cy + lat[1] * side;
          solveSeriesContactAndImprint([wx, wy, 0], [fwd[0], fwd[1]], [lat[0], lat[1]], 0.068, 0, K_TIRE, C_TIRE, k * 1.4, 0.04, true);
        }
      }
    }
    worldState.patches.mud_ruts_carved = true;
  }

  function getYawRad() {
    const R = quatToR3(quat);
    return Math.atan2(R[3], R[0]);
  }
  function getCottageBackWallDist(xy) {
    // Signed outward distance from cottage back wall plane (-1.053, 18.229)->(6.396, 22.849), n=(-0.527, +0.850)
    return (xy[0] + 1.053) * (-0.527) + (xy[1] - 18.229) * 0.850;
  }

  let kStage = "idle";
  let kStageT = 0;
  let kNextStage = "kturn_rev";
  let kLegs = 0;

  function setMode(newMode, opts = {}) {
    mode = newMode;
    simTime = 0;
    accum = 0;
    eventDone = false;
    stopClock = 0;
    kStage = "idle";
    kStageT = 0;
    reverseOn = 0;

    if (mode === "away") {
      if (!opts.preserveMud) resetMud();
      const p0 = ARRIVE_PATH[0], p1 = ARRIVE_PATH[3];
      const yaw0 = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
      setInitialPose(p0[0], p0[1], yaw0);
      for (let s = 0; s < 100; s++) stepPhysics(1 / 120, true, 0, 0, false);
      comVel = [0, 0, 0]; omega = [0, 0, 0];
      wiperAng = 0.0;
      brakeOn = 0.0;
      headlightOn = 0.0;
      eventDone = true;
      eventPhase = "standby (off-screen left)";
      worldState.patches.jeep_location = "away";
      worldState.patches.jeep_lights = "off";
      worldState.patches.jeep_maneuver = "idle";
      writePartPalette();
      prevPartMatsF32.set(partMatsF32);
    } else if (mode === "parked" || mode === "flex") {
      preCarveApproachTracks(PARK_XY[0] + 0.5);
      setInitialPose(PARK_XY[0], PARK_XY[1], PARK_YAW);
      for (let s = 0; s < 140; s++) stepPhysics(1 / 120, true, 0, 0.022, false);
      for (let s = 0; s < 25; s++) stepPhysics(1 / 120, false, { vTgt: 0, brake: true, steerOverride: 0.022 }, null, true);
      comVel = [0, 0, 0]; omega = [0, 0, 0];
      wiperAng = 0.0;
      brakeOn = 0.0;
      headlightOn = mode === "flex" ? 1.0 : 0.28;
      eventPhase = mode === "flex" ? "4-post flex" : "apron parked";
      worldState.patches.jeep_location = "apron";
      worldState.patches.jeep_lights = headlightOn > 0.5 ? "on" : "off";
      worldState.patches.jeep_maneuver = "idle";
      writePartPalette();
      prevPartMatsF32.set(partMatsF32);
    } else if (mode === "behind") {
      if (!opts.preserveMud) preCarveApproachTracks(-1.4);
      setInitialPose(BEHIND_XY[0], BEHIND_XY[1], BEHIND_YAW);
      for (let s = 0; s < 140; s++) stepPhysics(1 / 120, true, 0, 0, false);
      comVel = [0, 0, 0]; omega = [0, 0, 0];
      wiperAng = 0.0;
      brakeOn = 0.0;
      headlightOn = 0.0;
      eventDone = true;
      eventPhase = "behind house (lights off)";
      worldState.patches.jeep_location = "behind_house";
      worldState.patches.jeep_lights = "off";
      worldState.patches.jeep_maneuver = "behind_park";
      writePartPalette();
      prevPartMatsF32.set(partMatsF32);
    } else if (mode === "arrive" || mode === "drive") {
      mode = "arrive";
      if (!opts.preserveMud) resetMud();
      const p0 = ARRIVE_PATH[0], p1 = ARRIVE_PATH[3];
      const yaw0 = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
      setInitialPose(p0[0], p0[1], yaw0);
      for (let s = 0; s < 140; s++) stepPhysics(1 / 120, true, 0, 0, false);
      headlightOn = 0.0;
      brakeOn = 0.0;
      kStage = "track_in";
      eventPhase = "distant headlights approaching";
      worldState.patches.jeep_location = "arriving";
      worldState.patches.jeep_lights = "turning_on";
      worldState.patches.jeep_maneuver = "track_in";
      pushWorldHistory("jeep_arrive", "started");
      writePartPalette();
      prevPartMatsF32.set(partMatsF32);
    } else if (mode === "depart") {
      // Preserve existing behind-house pose & mud ruts if already parked behind cottage!
      const curOrig = getWorldOrigin();
      const alreadyBehind = !opts.forceReset && worldState.patches.jeep_location === "behind_house" && curOrig[0] > 1.2 && curOrig[1] > 22.0;
      if (!alreadyBehind) {
        if (!opts.preserveMud) preCarveApproachTracks(-1.4);
        setInitialPose(BEHIND_XY[0], BEHIND_XY[1], BEHIND_YAW);
        for (let s = 0; s < 140; s++) stepPhysics(1 / 120, true, 0, 0, false);
      }
      comVel = [0, 0, 0]; omega = [0, 0, 0];
      headlightOn = 0.0;
      brakeOn = 1.0;
      reverseOn = 0.0;
      kStage = "ignition";
      kStageT = 0;
      eventPhase = "behind house: lights on";
      worldState.patches.jeep_location = "departing";
      worldState.patches.jeep_lights = "turning_on";
      worldState.patches.jeep_maneuver = "kturn_fwd";
      pushWorldHistory("jeep_turn_depart", "started");
      writePartPalette();
      prevPartMatsF32.set(partMatsF32);
    }
  }

  function fireEvent(eventId, opts = {}) {
    if (eventId === "jeep_arrive") {
      setMode("arrive", opts);
      return true;
    }
    if (eventId === "jeep_turn_depart") {
      setMode("depart", opts);
      return true;
    }
    return false;
  }

  function update(dtWall, rainMmH) {
    const dtClamped = Math.min(dtWall, 0.05);
    simTime += dtClamped;

    if (mode === "away") {
      wiperAng = 0.0;
      headlightOn = 0.0;
      brakeOn = 0.0;
      reverseOn = 0.0;
      writePartPalette();
      return;
    }
    if (mode === "parked") {
      wiperAng = rainMmH > 12 ? 0.36 * (0.5 - 0.5 * Math.cos(simTime * 2.4)) : 0.0;
      headlightOn = 0.28;
      brakeOn = 0.0;
      reverseOn = 0.0;
      writePartPalette();
      return;
    }
    if (mode === "behind") {
      wiperAng = 0.0;
      headlightOn = 0.0;
      brakeOn = 0.0;
      reverseOn = 0.0;
      writePartPalette();
      return;
    }
    if (mode === "flex") {
      const ph = simTime * 1.15;
      jW = [
        0.085 * Math.sin(ph),
        -0.085 * Math.sin(ph),
        -0.075 * Math.sin(ph + 0.35),
        0.075 * Math.sin(ph + 0.35),
      ];
      rackDy = 0.050 * Math.sin(ph * 0.65);
      wiperAng = 0.38 * (0.5 - 0.5 * Math.cos(simTime * 2.1));
      headlightOn = 1.0;
      brakeOn = 0.0;
      reverseOn = 0.0;
      writePartPalette();
      return;
    }

    accum += dtClamped;
    const h = 1 / 120;
    let nSteps = 0;

    if (mode === "arrive") {
      while (accum >= h && nSteps < 8) {
        const orig = getWorldOrigin();
        const spd = Math.hypot(comVel[0], comVel[1]);
        if (kStage === "track_in") {
          // Smooth off-screen light-first forest approach: headlights creep in through pines for ~6s before Jeep enters frame!
          headlightOn = clamp(simTime / 2.2, 0.0, 1.0);
          if (headlightOn > 0.85) worldState.patches.jeep_lights = "on";
          const ramp = clamp(simTime / 1.4, 0.12, 1.0);
          let baseSpd = 2.25;
          if (orig[0] < -15.4) baseSpd = 1.55;      // steady off-screen forest crawl -> lights appear gradually first!
          else if (orig[0] > -2.4) baseSpd = 1.78;  // gentle turn behind left stone gable
          const vTgt = baseSpd * ramp;
          const Rcur = quatToR3(quat);
          const vFwdNow = comVel[0] * Rcur[0] + comVel[1] * Rcur[3] + comVel[2] * Rcur[6];
          stepPhysics(h, false, { vTgt, brake: false, pathPts: ARRIVE_PATH }, null, orig[0] > -16.2);
          // Realistic driver brake-tap whenever checking speed into the muddy corner behind the stone gable!
          brakeOn = (orig[0] > -6.5 && vFwdNow > vTgt + 0.08) ? 1.0 : 0.0;
          if (orig[0] > -13.0) worldState.patches.mud_ruts_carved = true;
          eventPhase = orig[0] < -15.4
            ? "distant headlights approaching"
            : (orig[0] > -1.0 ? "pulling behind house" : "arriving along track");
          if (orig[0] >= 3.85) {
            kStage = "braking";
            kStageT = 0;
          }
        } else if (kStage === "braking") {
          kStageT += h;
          stepPhysics(h, false, { vTgt: 0, brake: true, pathPts: ARRIVE_PATH }, null, true);
          brakeOn = 1.0;
          headlightOn = 1.0;
          eventPhase = "stopping behind house";
          if (spd < 0.08 || kStageT > 1.8) {
            kStage = "shutdown";
            kStageT = 0;
            comVel = [0, 0, 0]; omega = [0, 0, 0];
            worldState.patches.jeep_lights = "turning_off";
          }
        } else if (kStage === "shutdown") {
          kStageT += h;
          stepPhysics(h, true, { vTgt: 0, brake: true, steerOverride: 0 }, null, false);
          brakeOn = kStageT < 0.55 ? 1.0 : 0.0;
          headlightOn = clamp(1.0 - Math.max(0, kStageT - 0.65) / 0.45, 0.0, 1.0);
          eventPhase = headlightOn > 0.01 ? "behind house: lights off" : "behind house (parked)";
          if (kStageT >= 1.25 && !eventDone) {
            eventDone = true;
            kStage = "done";
            comVel = [0, 0, 0]; omega = [0, 0, 0];
            worldState.patches.jeep_location = "behind_house";
            worldState.patches.jeep_lights = "off";
            worldState.patches.jeep_maneuver = "behind_park";
            pushWorldHistory("jeep_arrive", "parked_behind_house");
          }
        } else {
          brakeOn = 0.0;
          headlightOn = 0.0;
        }
        accum -= h;
        nSteps++;
      }
      wiperAng = (kStage === "track_in" || kStage === "braking")
        ? 0.40 * (0.5 - 0.5 * Math.cos(simTime * 3.1))
        : wiperAng * Math.exp(-dtClamped * 6.0);
      writePartPalette();
    } else if (mode === "depart") {
      while (accum >= h && nSteps < 8) {
        const orig = getWorldOrigin();
        const yaw = getYawRad();
        // Wrap yaw smoothly into [0, 2*PI) during CCW turn behind cottage
        const yawPos = yaw < -0.5 ? yaw + Math.PI * 2 : yaw;
        const dWall = getCottageBackWallDist(orig);
        const spd = Math.hypot(comVel[0], comVel[1]);

        if (kStage === "ignition") {
          kStageT += h;
          stepPhysics(h, true, { vTgt: 0, brake: true, steerOverride: +0.058 }, null, false);
          brakeOn = 1.0;
          reverseOn = 0.0;
          headlightOn = clamp((kStageT - 0.18) / 0.28, 0.0, 1.0);
          if (headlightOn > 0.5) worldState.patches.jeep_lights = "on";
          eventPhase = "behind house: headlamps ON";
          if (kStageT >= 1.10) {
            kLegs = 1;
            kStage = "kturn_fwd";
            kStageT = 0;
            worldState.patches.jeep_maneuver = "kturn_fwd";
          }
        } else if (kStage === "kturn_fwd") {
          // Forward + full LEFT lock strictly on flat courtyard shelf (dWall <= 3.25m!)
          kStageT += h;
          const ramp = clamp(kStageT / 0.28, 0.25, 1.0);
          stepPhysics(h, false, { vTgt: 1.05 * ramp, brake: false, steerOverride: +0.058 }, null, false);
          brakeOn = 0.0; reverseOn = 0.0; headlightOn = 1.0;
          eventPhase = `behind house: K-turn fwd (#${kLegs})`;
          if (yawPos >= 3.16 || dWall >= 3.25 || orig[1] >= 25.30 || kStageT >= 1.75) {
            kNextStage = yawPos >= 3.16 ? "track_out" : "kturn_rev";
            kStage = "kturn_shift"; kStageT = 0;
          }
        } else if (kStage === "kturn_rev") {
          // Reverse + full RIGHT lock strictly on flat courtyard shelf (dWall >= 2.22m!) -> swings beams CCW across valley!
          kStageT += h;
          const ramp = clamp(kStageT / 0.28, 0.25, 1.0);
          stepPhysics(h, false, { vTgt: -1.15 * ramp, brake: false, steerOverride: -0.058 }, null, false);
          brakeOn = 0.0; reverseOn = 1.0; headlightOn = 1.0;
          eventPhase = `behind house: K-turn rev (#${kLegs})`;
          if (yawPos >= 3.22 || dWall <= 2.22 || kStageT >= 2.75) {
            kNextStage = yawPos >= 3.22 ? "track_out" : "kturn_fwd";
            kStage = "kturn_shift"; kStageT = 0;
          }
        } else if (kStage === "kturn_shift") {
          // Smooth stop & pre-wind steering rack for next leg
          kStageT += h;
          const nextSteer = kNextStage === "kturn_rev" ? -0.058 : (kNextStage === "kturn_fwd" ? +0.058 : 0.0);
          stepPhysics(h, false, { vTgt: 0, brake: true, steerOverride: nextSteer }, null, false);
          brakeOn = 1.0; reverseOn = 0.0; headlightOn = 1.0;
          eventPhase = kNextStage === "kturn_rev" ? "behind house: shift reverse" : (kNextStage === "kturn_fwd" ? "behind house: shift forward" : "behind house: shift drive");
          if (kStageT >= 0.45 && spd < 0.12) {
            kStage = kNextStage; kStageT = 0;
            if (kStage === "kturn_fwd" || kStage === "kturn_rev") {
              kLegs++;
              worldState.patches.jeep_maneuver = kStage;
            } else {
              worldState.patches.jeep_maneuver = "track_out";
            }
          }
        } else if (kStage === "track_out") {
          // Leg 3: Emerge from behind left stone gable wall & return down muddy Highland track!
          kStageT += h;
          const ramp = clamp(kStageT / 0.60, 0.25, 1.0);
          const vTgt = (orig[0] > -2.5 ? 1.65 : 2.35) * ramp;
          stepPhysics(h, false, { vTgt, brake: false, pathPts: DEPART_PATH }, null, true);
          brakeOn = 0.0;
          reverseOn = 0.0;
          headlightOn = 1.0;
          eventPhase = orig[0] > -1.2 ? "emerging behind gable" : "returning down track";
          if (orig[0] <= -17.6 || kStageT > 14.5) {
            kStage = "depart_fade";
            kStageT = 0;
            worldState.patches.jeep_lights = "turning_off";
          }
        } else if (kStage === "depart_fade") {
          kStageT += h;
          stepPhysics(h, true, { vTgt: 0, brake: true, steerOverride: 0 }, null, false);
          brakeOn = 0.0;
          reverseOn = 0.0;
          headlightOn = clamp(1.0 - kStageT / 0.45, 0.0, 1.0);
          eventPhase = "departed (off-frame)";
          if (kStageT >= 0.55 && !eventDone) {
            eventDone = true;
            kStage = "done";
            comVel = [0, 0, 0]; omega = [0, 0, 0];
            worldState.patches.jeep_location = "away";
            worldState.patches.jeep_lights = "off";
            worldState.patches.jeep_maneuver = "idle";
            pushWorldHistory("jeep_turn_depart", "departed_off_frame");
          }
        } else {
          brakeOn = 0.0;
          reverseOn = 0.0;
          headlightOn = 0.0;
        }
        accum -= h;
        nSteps++;
      }
      wiperAng = (kStage !== "done" && kStage !== "depart_fade")
        ? 0.40 * (0.5 - 0.5 * Math.cos(simTime * 3.1))
        : wiperAng * Math.exp(-dtClamped * 6.0);
      writePartPalette();
    }
  }

  function seekSeconds(seconds, rainMmH = 6.0, onStep = null) {
    const nFrames = Math.max(0, Math.round(seconds * 60));
    for (let i = 0; i < nFrames; i++) {
      update(1 / 60, rainMmH);
      if (onStep) onStep(1 / 60);
    }
  }

  function getDriverVehicleState() {
    const Rch = quatToR3(quat);
    const origW = sub3(comPos, mulR3v(Rch, COM_LOCAL));
    const Mch = mat4FromR3t(Rch, origW);
    return {
      Mch,
      Rch,
      origW,
      comVel: [comVel[0], comVel[1], comVel[2]],
      omega: [omega[0], omega[1], omega[2]],
      rackDy,
      brakeOn,
      reverseOn,
      jW: [jW[0], jW[1], jW[2], jW[3]],
      vjW: [vjW[0], vjW[1], vjW[2], vjW[3]],
      mode,
      stage: kStage,
      stageT: kStageT,
      eventDone,
    };
  }

  function consumeDirtyMudRect() {
    if (!hasDirty) return null;
    const rect = { x0: dirtyMinX, x1: dirtyMaxX, y0: dirtyMinY, y1: dirtyMaxY };
    hasDirty = false;
    return rect;
  }

  function getWorldOrigin() {
    const Rch = quatToR3(quat);
    return sub3(comPos, mulR3v(Rch, COM_LOCAL));
  }

  function getHeadlampWorldPosDir() {
    const Rch = quatToR3(quat);
    const origW = sub3(comPos, mulR3v(Rch, COM_LOCAL));
    const fwdW = [Rch[0], Rch[3], Rch[6]];
    const upW  = [Rch[2], Rch[5], Rch[8]];
    // Slight -1.2 deg low-beam aim below chassis forward so beams graze track mud AND pierce valley mist past cottage roof!
    const beamDirW = norm3(add3(fwdW, mul3(upW, -0.020)));
    const hlL = add3(origW, mulR3v(Rch, [1.41, +0.535, 0.772]));
    const hlR = add3(origW, mulR3v(Rch, [1.41, -0.535, 0.772]));
    return { hlL, hlR, fwdW, beamDirW, intensity: headlightOn, brake: brakeOn, reverse: reverseOn };
  }

  function getWorldState() {
    return {
      scene: worldState.scene,
      patches: { ...worldState.patches },
      recent_actors: worldState.recent_actors.slice(),
      history: worldState.history.slice(),
      quiet: worldState.quiet,
    };
  }

  function applyWorldState(ws) {
    if (!ws || !ws.patches) return;
    Object.assign(worldState.patches, ws.patches);
    const loc = worldState.patches.jeep_location;
    if (loc === "away") setMode("away", { preserveMud: false });
    else if (loc === "behind_house") setMode("behind", { preserveMud: false });
    else if (loc === "apron") setMode("parked", { preserveMud: false });
    else if (loc === "arriving") setMode("arrive", { preserveMud: false });
    else if (loc === "departing") setMode("depart", { preserveMud: false });
  }

  function getHudTelemetry() {
    const spd = Math.hypot(comVel[0], comVel[1]);
    return `${eventPhase} | v=${spd.toFixed(1)}m/s | jFL=${(jW[0] * 1000).toFixed(0)}mm`;
  }

  function getWorldStateBadge() {
    const loc = worldState.patches.jeep_location.toUpperCase().replace(/_/g, " ");
    const lgt = worldState.patches.jeep_lights.toUpperCase();
    const ruts = worldState.patches.mud_ruts_carved ? "RUTS" : "CLEAN";
    return `${loc} · LIGHTS ${lgt} · ${ruts}`;
  }

  // Start calmly off-screen ("away") on page load — trigger arrival on demand from Scene 03 Events!
  setMode("away");

  return {
    corridor: { gx0, gx1, gy0, gy1, dx, gnx, gny },
    mudTexData,
    partMatsF32,
    prevPartMatsF32,
    coilF32,
    setMode,
    fireEvent,
    seekSeconds,
    getMode: () => mode,
    getEventProgress: () => {
      if (eventDone || kStage === "done") return 0.0;
      const orig = getWorldOrigin();
      if (mode === "arrive") {
        if (kStage === "track_in") return clamp((orig[0] - (-25.8)) / (3.85 - (-25.8)), 0.0, 1.0) * 0.85;
        if (kStage === "braking")  return 0.85 + clamp(kStageT / 1.8, 0.0, 1.0) * 0.08;
        if (kStage === "shutdown") return 0.93 + clamp(kStageT / 1.25, 0.0, 1.0) * 0.07;
      } else if (mode === "depart") {
        if (kStage === "ignition") return clamp(kStageT / 1.10, 0.0, 1.0) * 0.08;
        if (kStage === "kturn_fwd" || kStage === "kturn_rev" || kStage === "kturn_shift") {
          const y = getYawRad();
          const yPos = y < -0.5 ? y + Math.PI * 2 : y;
          return 0.08 + clamp(yPos / 3.16, 0.0, 1.0) * 0.37;
        }
        if (kStage === "track_out") return 0.45 + clamp((3.85 - orig[0]) / (3.85 - (-17.6)), 0.0, 1.0) * 0.51;
        if (kStage === "depart_fade") return 0.96 + clamp(kStageT / 0.55, 0.0, 1.0) * 0.04;
      }
      return 0.0;
    },
    getWorldState,
    applyWorldState,
    getWorldStateBadge,
    resetMud,
    update,
    consumeDirtyMudRect,
    getWorldOrigin,
    getDriverVehicleState,
    getHeadlampWorldPosDir,
    getHudTelemetry,
    sampleTerrainBilinear,
  };
}

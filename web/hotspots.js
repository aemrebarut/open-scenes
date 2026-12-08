// Open Scenes — Monochrome Quarter-Arc Optical Dial & Architectural Action Menu
// Shared across 01C Dusk, 02A Night Laundry (web/stream.js), and 03H Highland (web/scene03_live.html).
// Engineering principles:
//   - Strict 90° outward radial-normal exits from every arc tap onto a concentric elbow radius R_elbow,
//     then pixel-snapped (.5px) horizontal leaders welded flush to 21px odd-height monospace pills.
//   - Zero chord/arc re-crossings (mathematically impossible with outward normal stems).
//   - Single-pass <g opacity="0.84"> opaque-#fff SVG compositing so T-junctions never double-alpha bloom.
//   - Zero dark halos, zero red dots/lines, pointer-awake micro-arcs, 100% hidden at rest and on ?bare=1.

const STYLE_ID = 'os-hotspots-css';
const CSS = `
:root {
  --hs-line:       rgba(255, 255, 255, 0.84);
  --hs-line-hi:    rgba(255, 255, 255, 0.98);
  --hs-bg:         rgba(6, 8, 12, 0.60);
  --hs-bg-hover:   rgba(255, 255, 255, 0.94);
  --hs-ink:        rgba(255, 255, 255, 0.92);
  --hs-ink-dim:    rgba(255, 255, 255, 0.54);
  --hs-ink-inv:    #06070a;
  --hs-blur:       blur(8px);
  --hs-mono:       500 10px/1 "SF Mono", "Geist Mono", ui-monospace, Menlo, monospace;
}

.hs-layer {
  position: fixed; inset: 0; pointer-events: none; z-index: 3;
  overflow: hidden; user-select: none;
}
.hs-svg {
  position: absolute; inset: 0; width: 100%; height: 100%;
  overflow: visible; pointer-events: none;
}

.hs-dial-hit {
  position: fixed; pointer-events: auto; border-radius: 50%;
  transform: translate(-50%, -50%); background: transparent;
  cursor: pointer; touch-action: none;
}
.hs-dial-hit.dragging { cursor: ns-resize !important; }

/* 21px odd height so vertical center lands on exact .5px row matching 1px horizontal SVG leaders */
.hs-pill {
  all: unset; box-sizing: border-box;
  position: fixed; pointer-events: auto; cursor: pointer; user-select: none;
  display: inline-flex; align-items: center; gap: 6px;
  height: 21px; padding: 0 8px; border-radius: 1.5px;
  background: var(--hs-bg);
  border: 1px solid var(--hs-line);
  backdrop-filter: var(--hs-blur); -webkit-backdrop-filter: var(--hs-blur);
  font: var(--hs-mono); letter-spacing: .08em; text-transform: uppercase;
  font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--hs-ink);
  opacity: 0;
  transition: opacity .14s cubic-bezier(.22,1,.36,1),
              background .11s ease, color .11s ease, border-color .11s ease;
}
.hs-pill.open  { opacity: 1; }
.hs-pill:hover,
.hs-pill.on    { background: var(--hs-bg-hover); color: var(--hs-ink-inv); border-color: var(--hs-line-hi); }
.hs-pill.readout { pointer-events: auto; cursor: pointer; }
.hs-pill.readout small { font: inherit; font-weight: 400; color: var(--hs-ink-dim); margin-left: 4px; }
.hs-pill.readout:hover small,
.hs-pill.readout.on small { color: rgba(6, 7, 10, 0.62); }

.hs-subhint {
  position: fixed; pointer-events: none; user-select: none;
  font: 500 8.5px/1 "SF Mono", "Geist Mono", ui-monospace, Menlo, monospace;
  letter-spacing: .09em; text-transform: uppercase; white-space: nowrap;
  color: rgba(255, 255, 255, 0.50);
  text-shadow: 0 1px 4px rgba(0, 0, 0, 0.85);
  opacity: 0; transition: opacity .18s ease;
}
.hs-subhint.open { opacity: 1; }

/* Proper crisp desktop pointing-hand cursor for first-visit onboarding tour */
.hs-guide-hand {
  position: fixed; left: 0; top: 0; width: 34px; height: 34px;
  pointer-events: none; user-select: none; z-index: 6;
  transform: translate(-13px, -3px);
  filter: drop-shadow(0 3px 6px rgba(0, 0, 0, 0.52));
  opacity: 0; transition: opacity .26s ease;
}
.hs-guide-hand.show { opacity: 1; }

@media (hover: none) {
  .hs-pill { height: 27px; padding: 0 10px; }
}

/* Strict ?bare=1 & HUD-hide compliance */
body.bare .hs-layer { display: none !important; }
`;

const SVG_NS = 'http://www.w3.org/2000/svg';
const DEG = Math.PI / 180;
const PILL_H = 21;
const PILL_GAP = 6;
const PILL_STEP = PILL_H + PILL_GAP; // 27px center-to-center

// Quadrant definitions: (sx, sy) reflect the canonical bottom-right quarter-arc cleanly across X and/or Y.
// For dials: a0 is low/0% end (bottom-most), a1 is high/MAX end (top-most), so dragging UP always brightens.
const QUADS = {
  br: { sx:  1, sy:  1, a0: 96,  a1: -10, flipX: false, flipY: false },
  bl: { sx: -1, sy:  1, a0: 84,  a1: 190, flipX: true,  flipY: false },
  tr: { sx:  1, sy: -1, a0: 10,  a1: -96, flipX: false, flipY: true  },
  tl: { sx: -1, sy: -1, a0: 170, a1: 276, flipX: true,  flipY: true  },
};

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function polar(cx, cy, r, deg) {
  const a = deg * DEG;
  return [cx + Math.cos(a) * r, cy + Math.sin(a) * r];
}

// Draw circular arc from aStartDeg to aEndDeg along shortest signed delta
function arcPath(cx, cy, r, aStartDeg, aEndDeg) {
  const span = aEndDeg - aStartDeg;
  if (Math.abs(span) < 0.35) return '';
  const [x0, y0] = polar(cx, cy, r, aStartDeg);
  const [x1, y1] = polar(cx, cy, r, aEndDeg);
  const large = Math.abs(span) > 180 ? 1 : 0;
  const sweep = span >= 0 ? 1 : 0;
  return `M${x0.toFixed(2)},${y0.toFixed(2)} A${r.toFixed(2)},${r.toFixed(2)} 0 ${large} ${sweep} ${x1.toFixed(2)},${y1.toFixed(2)}`;
}

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

// Geometric radii & vertical dy layout for N stacked pills (guarantees 90° outward radial exits & equal spacing)
function actionLayoutSpec(n, baseR) {
  if (n <= 1) return { r: clamp(baseR, 30, 36), rElbow: clamp(baseR, 30, 36) + 14, dys: [22] };
  if (n === 2) return { r: clamp(baseR, 32, 38), rElbow: clamp(baseR, 32, 38) + 14, dys: [11, 38] };
  if (n === 3) return { r: clamp(baseR, 34, 40), rElbow: Math.max(64, clamp(baseR, 34, 40) + 24), dys: [4, 31, 58] };
  return { r: clamp(baseR, 36, 40), rElbow: Math.max(82, clamp(baseR, 36, 40) + 42), dys: [-4, 23, 50, 77] };
}

export function createHotspotSystem({
  canvas,
  getPlateSize = null,
  hotspots = [],
  tourIds = null,
  tourAction = null,
  tourKey = null,
  isSuppressed = () => false,
  isDebugOpen = () => false,
  onInteract = null,
} = {}) {
  if (!canvas || !hotspots.length) {
    return { update: () => {}, destroy: () => {}, triggerDiscoverySweep: () => {}, isActive: () => false };
  }

  if (!document.getElementById(STYLE_ID)) {
    const st = document.createElement('style');
    st.id = STYLE_ID;
    st.textContent = CSS;
    document.head.appendChild(st);
  }

  const layer = document.createElement('div');
  layer.className = 'hs-layer';
  const svg = svgEl('svg', { class: 'hs-svg', 'shape-rendering': 'geometricPrecision' });
  layer.appendChild(svg);

  const dialHit = document.createElement('div');
  dialHit.className = 'hs-dial-hit';
  dialHit.style.display = 'none';
  layer.appendChild(dialHit);

  const subHint = document.createElement('div');
  subHint.className = 'hs-subhint';
  subHint.textContent = 'DRAG OR SCROLL ARC · CLICK TO TOGGLE';
  layer.appendChild(subHint);

  // Proper crisp pointing-hand cursor (white fill, sharp dark outline, iconic finger creases; tip aligned at (13, 3))
  const guideHand = document.createElement('div');
  guideHand.className = 'hs-guide-hand';
  guideHand.innerHTML = `<svg viewBox="0 0 32 32" width="34" height="34" fill="none" xmlns="http://www.w3.org/2000/svg" shape-rendering="geometricPrecision">
    <path d="M12.2 2.6C13.3 2.6 14.1 3.4 14.1 4.5V12.2C14.6 11.6 15.3 11.3 16.1 11.3C17.0 11.3 17.7 11.8 18.0 12.6C18.5 12.1 19.2 11.8 19.9 11.8C20.9 11.8 21.6 12.4 21.9 13.3C22.3 12.9 22.9 12.7 23.5 12.7C24.7 12.7 25.6 13.6 25.6 14.8V19.6C25.6 23.4 23.5 26.8 21.6 28.4H11.8C10.5 26.5 8.5 23.4 6.5 20.4L4.7 17.7C4.0 16.7 4.2 15.3 5.2 14.6C6.1 14.0 7.4 14.2 8.2 15.1L10.3 17.5V4.5C10.3 3.4 11.1 2.6 12.2 2.6Z"
      fill="#ffffff" stroke="#0a0c10" stroke-width="1.45" stroke-linejoin="round" stroke-linecap="round"/>
    <path d="M14.1 12.2V16.8M18.0 12.6V17.1M21.9 13.3V17.4"
      stroke="#0a0c10" stroke-width="1.25" stroke-linecap="round"/>
  </svg>`;
  layer.appendChild(guideHand);

  document.body.appendChild(layer);

  // Runtime state
  let activeId = null;
  let hoveredPillIdx = -1;
  let readoutHovered = false;
  let closeTimer = 0;
  let pointerX = -9999, pointerY = -9999;
  let lastPointerMoveMs = -1e9;
  let idleFadeRaf = 0;
  let draggingDial = false;
  let dragStartX = 0, dragStartY = 0, dragMoved = false, dragStartVal = 0;
  let activeR = 36;
  let activeArcBounds = null; // [degMin, degMax] tightly tailored to action menu taps
  let activeCenter = [0, 0];
  let activeQuad = 'br';
  let activeCorridor = null;
  let orbPills = [];          // { el, item, leaderPath, rect }
  let readoutPill = null;
  let readoutLeaderPath = '';
  let sweepActive = false;
  let sweepStartMs = 0;
  let sweepRaf = 0;
  let tourActive = false;
  let tourRaf = 0;
  let tourOpenedId = null;
  let tourRipple = null; // { x, y, t0 }
  let userEngaged = false;
  let hasDialedOnce = false;
  try { hasDialedOnce = sessionStorage.getItem('os_dialed') === '1'; } catch {}

  function uvToClient(u, v) {
    const rect = canvas.getBoundingClientRect();
    const w = rect.width, h = rect.height;
    if (w <= 0 || h <= 0) return [0, 0];
    const ps = getPlateSize ? getPlateSize() : null;
    let sx = u, sy = v;
    if (ps && ps[0] > 0 && ps[1] > 0) {
      const ar = w / h, iar = ps[0] / ps[1];
      if (ar > iar) sy = (v - 0.5) * ar / iar + 0.5;
      else sx = (u - 0.5) * iar / ar + 0.5;
    }
    return [rect.left + sx * w, rect.top + sy * h];
  }

  function getHotspotGeom(h) {
    if (typeof h.getScreen === 'function') return h.getScreen();
    const uv = typeof h.getUV === 'function' ? h.getUV() : [h.u, h.v];
    const roi = typeof h.getROI === 'function' ? h.getROI() : h.roi;
    const [hx, hy] = uvToClient(uv[0], uv[1]);
    const arcUv = typeof h.getArcUV === 'function' ? h.getArcUV() : h.arcUV;
    const [acx, acy] = arcUv ? uvToClient(arcUv[0], arcUv[1]) : [hx, hy];
    let rx = 28, ry = 28;
    if (roi) {
      const [x0, y0] = uvToClient(roi[0], roi[1]);
      const [x1, y1] = uvToClient(roi[2], roi[3]);
      rx = Math.max(24, Math.abs(x1 - x0) * 0.5);
      ry = Math.max(24, Math.abs(y1 - y0) * 0.5);
    }
    const [ox, oy] = h.arcOffset || [0, 0];
    return {
      cx: Math.round(acx + ox),
      cy: Math.round(acy + oy),
      hitX: Math.round(hx),
      hitY: Math.round(hy),
      rx,
      ry,
    };
  }

  function getSafeBounds() {
    const W = window.innerWidth, H = window.innerHeight;
    const isEmb = document.body.classList.contains('embedded');
    return {
      left: 16,
      right: W - (isDebugOpen() ? 338 : 16),
      top: 44,
      bottom: H - (isEmb ? 16 : 44),
      W,
      H,
    };
  }

  function pickQuadrant(cx, cy, rElbow, maxPillW, maxDy, sb, preferredQuad = null) {
    const horizTail = 14;
    if (preferredQuad && QUADS[preferredQuad]) {
      const q = QUADS[preferredQuad];
      const fitsX = q.flipX
        ? (cx - rElbow - horizTail - maxPillW >= sb.left)
        : (cx + rElbow + horizTail + maxPillW <= sb.right);
      const fitsY = q.flipY
        ? (cy - maxDy - PILL_H * 0.5 - 8 >= sb.top)
        : (cy + maxDy + PILL_H * 0.5 + 8 <= sb.bottom);
      if (fitsX && fitsY) return preferredQuad;
    }
    const needRight = cx + rElbow + horizTail + maxPillW > sb.right;
    const needBottom = cy + maxDy + PILL_H * 0.5 + 8 > sb.bottom;
    if (needRight && needBottom) return 'tl';
    if (needRight) return 'bl';
    if (needBottom) return 'tr';
    return 'br';
  }

  function isHotspotAllowed(h) {
    if (document.body.classList.contains('bare')) return false;
    if (h.visible && !h.visible()) return false;
    if (isSuppressed(h)) return false;
    return true;
  }

  function clearPills() {
    for (const p of orbPills) p.el.remove();
    orbPills = [];
    if (readoutPill) { readoutPill.remove(); readoutPill = null; }
    readoutLeaderPath = '';
    readoutHovered = false;
    activeArcBounds = null;
    activeCorridor = null;
    subHint.classList.remove('open');
    dialHit.style.display = 'none';
    dialHit.classList.remove('dragging');
  }

  function scheduleClose(delayMs) {
    if (closeTimer) clearTimeout(closeTimer);
    closeTimer = setTimeout(() => {
      closeTimer = 0;
      if (draggingDial) return;
      if (!isPointerInKeepEnvelope(pointerX, pointerY)) closeActive();
    }, delayMs);
  }

  function cancelClose() {
    if (closeTimer) { clearTimeout(closeTimer); closeTimer = 0; }
  }

  function closeActive() {
    cancelClose();
    if (!activeId) return;
    activeId = null;
    hoveredPillIdx = -1;
    readoutHovered = false;
    draggingDial = false;
    clearPills();
    renderSvg();
  }

  function valToArcDeg(h, v, quadKey = activeQuad) {
    const q = QUADS[quadKey] || QUADS.br;
    const lo = h.min ?? 0, hi = h.max ?? 1.2;
    const t = clamp((v - lo) / Math.max(1e-5, hi - lo), 0, 1);
    return q.a0 + t * (q.a1 - q.a0);
  }

  function pointerToDialVal(h, x, y) {
    const [cx, cy] = activeCenter;
    const q = QUADS[activeQuad] || QUADS.br;
    let deg = Math.atan2(y - cy, x - cx) / DEG;
    const mid = (q.a0 + q.a1) * 0.5;
    while (deg - mid > 180) deg -= 360;
    while (deg - mid < -180) deg += 360;
    const t = clamp((deg - q.a0) / (q.a1 - q.a0), 0, 1);
    const lo = h.min ?? 0, hi = h.max ?? 1.2;
    let v = lo + t * (hi - lo);
    const def = h.defaultVal ?? 1.0;
    const defT = (def - lo) / Math.max(1e-5, hi - lo);
    if (t < 0.03) v = lo;
    else if (Math.abs(t - defT) < 0.03) v = def;
    const step = h.step ?? 0.01;
    return clamp(Math.round(v / step) * step, lo, hi);
  }

  function formatDialReadout(h) {
    const v = h.getVal();
    const isAuto = h.isAuto ? h.isAuto() : false;
    const pct = Math.round(v * 100);
    if (v <= 0.005) return `${h.label}<small>OFF</small>`;
    if (isAuto) return `${h.label}<small>AUTO ${pct}%</small>`;
    return `${h.label}<small>${pct}%</small>`;
  }

  function applyDialVal(h, nextVal, { fromAuto = false } = {}) {
    onInteract?.();
    if (!hasDialedOnce) {
      hasDialedOnce = true;
      subHint.classList.remove('open');
      try { sessionStorage.setItem('os_dialed', '1'); } catch {}
    }
    if (fromAuto && h.setAuto) h.setAuto();
    else h.setVal(nextVal);
    if (readoutPill) {
      readoutPill.innerHTML = formatDialReadout(h);
      positionDialReadout(h);
    }
    renderSvg();
  }

  // Dial readout pill: strict 90° radial stem from arc midpoint (R -> R_elbow), then exact .5px horizontal to pill edge
  function positionDialReadout(h) {
    if (!readoutPill) return;
    const [cx, cy] = activeCenter;
    const q = QUADS[activeQuad] || QUADS.br;
    const sb = getSafeBounds();
    const pw = readoutPill.offsetWidth || 104;
    const R = activeR;
    const rElbow = R + 12;
    const midDeg = (q.a0 + q.a1) * 0.5;

    // Snap pill top to integer so pill center (top + 10.5) lands on exact .5px row!
    const rawElbowY = cy + Math.sin(midDeg * DEG) * rElbow;
    const top = Math.round(clamp(rawElbowY - PILL_H * 0.5, sb.top, sb.bottom - PILL_H));
    const midY = top + PILL_H * 0.5; // exact integer + 0.5!

    // Solve exact normal angle so P1.y === midY (strictly 90° radial exit from arc!)
    const sinA = clamp((midY - cy) / (q.sy * rElbow), -0.94, 0.94);
    const cosA = Math.sqrt(Math.max(0, 1 - sinA * sinA));
    const p0x = cx + q.sx * R * cosA;
    const p0y = cy + q.sy * R * sinA;
    const p1x = cx + q.sx * rElbow * cosA;

    const edgeX = q.flipX
      ? Math.round(clamp(cx - rElbow - 12, sb.left + pw, sb.right))
      : Math.round(clamp(cx + rElbow + 12, sb.left, sb.right - pw));
    const left = q.flipX ? (edgeX - pw) : edgeX;

    readoutPill.style.left = `${left}px`;
    readoutPill.style.top = `${top}px`;
    readoutPill.style.transform = 'none';
    readoutLeaderPath = `M${p0x.toFixed(2)},${p0y.toFixed(2)} L${p1x.toFixed(2)},${midY.toFixed(1)} L${edgeX.toFixed(1)},${midY.toFixed(1)}`;

    subHint.style.left = `${left}px`;
    subHint.style.top = `${q.flipY ? top - 14 : top + PILL_H + 6}px`;

    activeCorridor = {
      left: Math.min(cx - R - 14, left - 14),
      right: Math.max(cx + R + 14, left + pw + 14),
      top: Math.min(cy - R - 14, top - 14),
      bottom: Math.max(cy + R + 14, top + PILL_H + 14),
    };
  }

  // Action menu pills: EVERY leader exits strictly 90° radially outward (P0 -> P1 on concentric R_elbow),
  // then runs 100% horizontal on exact .5px row directly into the pill's 21px center. Zero re-crossings!
  function positionActionPills(cx, cy, sb, baseR) {
    const n = orbPills.length;
    if (!n) return;
    const q = QUADS[activeQuad] || QUADS.br;
    const spec = actionLayoutSpec(n, baseR);
    activeR = spec.r;
    const R = spec.r;
    const rElbow = spec.rElbow;
    const maxW = Math.max(84, ...orbPills.map((p) => p.el.offsetWidth || 96));

    // Order dys top-to-bottom on screen (for flipY top-mirror, largest dy sits highest above cy)
    const orderedDys = q.flipY ? [...spec.dys].reverse() : spec.dys;

    // Integer-snapped vertical spine so every pill top is integer and every center is integer + 0.5
    const rawTops = orderedDys.map((dy) => Math.round(cy + q.sy * dy - PILL_H * 0.5));
    // Clamp entire stack as a rigid group so spacing stays strictly PILL_STEP (27px)
    let shiftY = 0;
    const stackTop = rawTops[0];
    const stackBot = rawTops[n - 1] + PILL_H;
    if (stackTop < sb.top) shiftY = sb.top - stackTop;
    else if (stackBot > sb.bottom) shiftY = sb.bottom - stackBot;

    const horizTail = 14;
    const edgeX = q.flipX
      ? Math.round(clamp(cx - rElbow - horizTail, sb.left + maxW, sb.right))
      : Math.round(clamp(cx + rElbow + horizTail, sb.left, sb.right - maxW));

    let minL = cx - R - 14, maxR = cx + R + 14;
    let minT = cy - R - 14, maxB = cy + R + 14;
    const tapDegs = [];

    orbPills.forEach((p, idx) => {
      const top = Math.round(rawTops[idx] + shiftY);
      const midY = top + PILL_H * 0.5; // exact integer + 0.5!
      const pw = p.el.offsetWidth || 92;
      const left = q.flipX ? (edgeX - pw) : edgeX;

      // Exact outward normal angle from cy so P1.y === midY (strictly 90° perpendicular to the arc!)
      const sinA = clamp((midY - cy) / (q.sy * rElbow), -0.95, 0.95);
      const cosA = Math.sqrt(Math.max(0, 1 - sinA * sinA));
      const p0x = cx + q.sx * R * cosA;
      const p0y = cy + q.sy * R * sinA;
      const p1x = cx + q.sx * rElbow * cosA;

      const deg = Math.atan2(p0y - cy, p0x - cx) / DEG;
      tapDegs.push(deg);

      p.el.style.left = `${left}px`;
      p.el.style.top = `${top}px`;
      p.el.style.transform = 'none';
      // Flush join: arc centerline P0 -> concentric elbow P1 -> horizontal exact .5px to pill border edgeX
      p.leaderPath = `M${p0x.toFixed(2)},${p0y.toFixed(2)} L${p1x.toFixed(2)},${midY.toFixed(1)} L${edgeX.toFixed(1)},${midY.toFixed(1)}`;
      p.rect = { left, top, right: left + pw, bottom: top + PILL_H };

      minL = Math.min(minL, left - 14);
      maxR = Math.max(maxR, left + pw + 14);
      minT = Math.min(minT, top - 12);
      maxB = Math.max(maxB, top + PILL_H + 12);
    });

    // Proportionally tailor the quarter-arc span to tightly & symmetrically embrace its leader taps (+14° overhang)
    const midRef = (q.a0 + q.a1) * 0.5;
    const normDegs = tapDegs.map((d) => {
      let x = d;
      while (x - midRef > 180) x -= 360;
      while (x - midRef < -180) x += 360;
      return x;
    });
    const dMin = Math.min(...normDegs);
    const dMax = Math.max(...normDegs);
    const pad = n === 1 ? 30 : 16;
    const loLim = Math.min(q.a0, q.a1);
    const hiLim = Math.max(q.a0, q.a1);
    activeArcBounds = [
      clamp(dMin - pad, loLim, hiLim),
      clamp(dMax + pad, loLim, hiLim),
    ];

    activeCorridor = { left: minL, right: maxR, top: minT, bottom: maxB };
  }

  function openHotspot(h) {
    cancelClose();
    if (activeId === h.id) {
      positionActiveUI();
      renderSvg();
      return;
    }
    clearPills();
    activeId = h.id;
    hoveredPillIdx = -1;
    const g = getHotspotGeom(h);
    const sb = getSafeBounds();
    const baseR = clamp(Math.hypot(g.rx, g.ry) * 0.48, 32, 38);
    activeCenter = [g.cx, g.cy];

    if (h.kind === 'dial') {
      activeR = clamp(Math.hypot(g.rx, g.ry) * 0.44, 30, 36);
      activeQuad = pickQuadrant(g.cx, g.cy, activeR + 12, 128, activeR + 12, sb, h.quad);

      const hitD = (activeR + 18) * 2;
      dialHit.style.display = 'block';
      dialHit.style.left = `${g.cx}px`;
      dialHit.style.top = `${g.cy}px`;
      dialHit.style.width = `${hitD}px`;
      dialHit.style.height = `${hitD}px`;

      const rp = document.createElement('button');
      rp.type = 'button';
      rp.className = 'hs-pill readout';
      rp.innerHTML = formatDialReadout(h);
      rp.title = 'Click to toggle ON/OFF · Double-click for AUTO · Scroll or drag arc to dim';
      rp.addEventListener('click', (e) => { e.stopPropagation(); toggleDial(h); });
      rp.addEventListener('dblclick', (e) => {
        e.stopPropagation();
        if (h.setAuto) applyDialVal(h, h.defaultVal ?? 1.0, { fromAuto: true });
      });
      rp.addEventListener('pointerenter', () => { cancelClose(); readoutHovered = true; renderSvg(); });
      rp.addEventListener('pointerleave', () => { readoutHovered = false; renderSvg(); scheduleClose(220); });
      rp.addEventListener('wheel', (e) => onDialWheel(e, h), { passive: false });
      layer.appendChild(rp);
      readoutPill = rp;
      positionDialReadout(h);
      requestAnimationFrame(() => {
        if (readoutPill) readoutPill.classList.add('open');
        if (!hasDialedOnce && activeId === h.id) subHint.classList.add('open');
      });
    } else if (h.kind === 'radial') {
      const items = (typeof h.getItems === 'function' ? h.getItems() : h.items) || [];
      const spec = actionLayoutSpec(items.length, baseR);
      const maxDy = Math.max(...spec.dys, spec.r);
      activeR = spec.r;
      activeQuad = pickQuadrant(g.cx, g.cy, spec.rElbow, 142, maxDy, sb, h.quad);

      const hitD = (activeR + 10) * 2;
      dialHit.style.display = 'block';
      dialHit.style.left = `${g.cx}px`;
      dialHit.style.top = `${g.cy}px`;
      dialHit.style.width = `${hitD}px`;
      dialHit.style.height = `${hitD}px`;

      items.forEach((item, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'hs-pill';
        if (item.active) btn.classList.add('on');
        btn.textContent = item.label;
        btn.addEventListener('pointerenter', () => {
          cancelClose();
          hoveredPillIdx = idx;
          renderSvg();
        });
        btn.addEventListener('pointerleave', () => {
          if (hoveredPillIdx === idx) hoveredPillIdx = -1;
          renderSvg();
          scheduleClose(230);
        });
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          onInteract?.();
          item.onClick?.();
          if (item.closeOnClick) {
            closeActive();
          } else {
            refreshActionLabels(h);
            renderSvg();
          }
        });
        layer.appendChild(btn);
        orbPills.push({ el: btn, item, leaderPath: '', rect: null });
      });

      positionActionPills(g.cx, g.cy, sb, baseR);
      orbPills.forEach((p, idx) => {
        setTimeout(() => {
          if (activeId === h.id && p.el.isConnected) p.el.classList.add('open');
        }, idx * 20);
      });
    }

    renderSvg();
  }

  function refreshActionLabels(h) {
    if (!h || h.kind !== 'radial') return;
    const items = (typeof h.getItems === 'function' ? h.getItems() : h.items) || [];
    if (items.length !== orbPills.length) {
      activeId = null;
      openHotspot(h);
      return;
    }
    items.forEach((item, i) => {
      const p = orbPills[i];
      p.item = item;
      p.el.classList.toggle('on', !!item.active);
      p.el.textContent = item.label;
    });
    const g = getHotspotGeom(h);
    const baseR = clamp(Math.hypot(g.rx, g.ry) * 0.48, 32, 38);
    positionActionPills(g.cx, g.cy, getSafeBounds(), baseR);
  }

  function positionActiveUI() {
    if (!activeId) return;
    const h = hotspots.find((x) => x.id === activeId);
    if (!h || !isHotspotAllowed(h)) { closeActive(); return; }
    const g = getHotspotGeom(h);
    const sb = getSafeBounds();
    const baseR = clamp(Math.hypot(g.rx, g.ry) * 0.48, 32, 38);
    activeCenter = [g.cx, g.cy];
    dialHit.style.left = `${g.cx}px`;
    dialHit.style.top = `${g.cy}px`;
    if (h.kind === 'dial') {
      activeQuad = pickQuadrant(g.cx, g.cy, activeR + 12, 128, activeR + 12, sb);
      positionDialReadout(h);
    } else {
      const spec = actionLayoutSpec(orbPills.length, baseR);
      activeQuad = pickQuadrant(g.cx, g.cy, spec.rElbow, 142, Math.max(...spec.dys, spec.r), sb);
      positionActionPills(g.cx, g.cy, sb, baseR);
    }
  }

  function toggleDial(h) {
    const cur = h.getVal();
    if (cur > 0.04) {
      h._savedVal = cur;
      applyDialVal(h, 0);
    } else {
      const restore = (h._savedVal && h._savedVal > 0.08) ? h._savedVal : (h.defaultVal ?? 1.0);
      applyDialVal(h, restore);
    }
  }

  function onDialWheel(e, h) {
    if (!h || h.kind !== 'dial') return;
    e.preventDefault();
    e.stopPropagation();
    cancelClose();
    const step = e.shiftKey ? 0.01 : 0.05;
    const dir = e.deltaY < 0 ? 1 : -1;
    const lo = h.min ?? 0, hi = h.max ?? 1.2;
    const next = clamp(Math.round((h.getVal() + dir * step) / 0.01) * 0.01, lo, hi);
    applyDialVal(h, next);
  }

  dialHit.addEventListener('pointerenter', () => cancelClose());
  dialHit.addEventListener('pointerleave', () => { if (!draggingDial) scheduleClose(220); });
  dialHit.addEventListener('wheel', (e) => {
    const h = hotspots.find((x) => x.id === activeId);
    if (h?.kind === 'dial') onDialWheel(e, h);
  }, { passive: false });

  dialHit.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const h = hotspots.find((x) => x.id === activeId);
    if (!h) return;
    e.stopPropagation();
    e.preventDefault();
    cancelClose();
    const [cx, cy] = activeCenter;
    const dist = Math.hypot(e.clientX - cx, e.clientY - cy);

    if (h.kind === 'radial') {
      onInteract?.();
      const items = (typeof h.getItems === 'function' ? h.getItems() : h.items) || [];
      if (h.onCenterClick) h.onCenterClick();
      else if (items[0]?.onClick) items[0].onClick();
      if (items[0]?.closeOnClick) closeActive();
      else { refreshActionLabels(h); renderSvg(); }
      return;
    }

    draggingDial = true;
    dragMoved = false;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    dragStartVal = h.getVal();
    dialHit.setPointerCapture(e.pointerId);
    if (dist > 18) {
      dialHit.classList.add('dragging');
      applyDialVal(h, pointerToDialVal(h, e.clientX, e.clientY));
      dragMoved = true;
    }
  });

  dialHit.addEventListener('pointermove', (e) => {
    if (!draggingDial) return;
    const h = hotspots.find((x) => x.id === activeId);
    if (!h || h.kind !== 'dial') return;
    e.stopPropagation();
    const moveDist = Math.hypot(e.clientX - dragStartX, e.clientY - dragStartY);
    if (!dragMoved && moveDist > 5) {
      dragMoved = true;
      dialHit.classList.add('dragging');
    }
    if (dragMoved) {
      const [cx, cy] = activeCenter;
      const dist = Math.hypot(e.clientX - cx, e.clientY - cy);
      if (e.shiftKey || dist < 16) {
        const lo = h.min ?? 0, hi = h.max ?? 1.2;
        const sens = e.shiftKey ? 0.0022 : 0.008;
        const dv = (dragStartY - e.clientY) * sens;
        applyDialVal(h, clamp(Math.round((dragStartVal + dv) / 0.01) * 0.01, lo, hi));
      } else {
        applyDialVal(h, pointerToDialVal(h, e.clientX, e.clientY));
      }
    }
  });

  dialHit.addEventListener('pointerup', (e) => {
    if (!draggingDial) return;
    const h = hotspots.find((x) => x.id === activeId);
    draggingDial = false;
    dialHit.classList.remove('dragging');
    try { dialHit.releasePointerCapture(e.pointerId); } catch {}
    if (h && h.kind === 'dial' && !dragMoved) toggleDial(h);
    if (!isPointerInKeepEnvelope(e.clientX, e.clientY)) scheduleClose(230);
  });

  dialHit.addEventListener('dblclick', (e) => {
    const h = hotspots.find((x) => x.id === activeId);
    if (h && h.kind === 'dial' && h.setAuto) {
      e.stopPropagation();
      applyDialVal(h, h.defaultVal ?? 1.0, { fromAuto: true });
    }
  });

  function isPointerInKeepEnvelope(x, y) {
    if (!activeId) return false;
    const h = hotspots.find((k) => k.id === activeId);
    if (!h) return false;
    const [cx, cy] = activeCenter;
    if (Math.hypot(x - cx, y - cy) <= activeR + 22) return true;
    const g = getHotspotGeom(h);
    const hx = g.hitX ?? g.cx, hy = g.hitY ?? g.cy;
    if (Math.abs(x - hx) <= g.rx + 12 && Math.abs(y - hy) <= g.ry + 12) return true;
    if (activeCorridor) {
      if (x >= activeCorridor.left && x <= activeCorridor.right && y >= activeCorridor.top && y <= activeCorridor.bottom) {
        return true;
      }
    }
    return false;
  }

  function findHitHotspot(x, y) {
    const elUnder = document.elementFromPoint(x, y);
    if (elUnder && elUnder !== canvas && !layer.contains(elUnder)) return null;
    let best = null, bestScore = Infinity;
    for (const h of hotspots) {
      if (!isHotspotAllowed(h)) continue;
      const g = getHotspotGeom(h);
      const hx = g.hitX ?? g.cx, hy = g.hitY ?? g.cy;
      const nx = (x - hx) / g.rx;
      const ny = (y - hy) / g.ry;
      if (Math.abs(nx) <= 1.0 && Math.abs(ny) <= 1.0) {
        const score = nx * nx + ny * ny;
        if (score < bestScore) { best = h; bestScore = score; }
      }
    }
    return best;
  }

  // Render SVG layer with single-pass group opacity so junctions NEVER double-alpha bloom
  function renderSvg() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    if (document.body.classList.contains('bare')) return;

    const now = performance.now();

    // 1. Expanding subtle 1px ripple under the animated onboarding hand cursor
    if (tourActive && tourRipple) {
      const rt = (now - tourRipple.t0) / 720;
      if (rt >= 0 && rt <= 1) {
        const ease = 1 - Math.pow(1 - rt, 3);
        const alpha = (1 - rt) * 0.72;
        svg.appendChild(svgEl('circle', {
          cx: tourRipple.x.toFixed(1), cy: tourRipple.y.toFixed(1), r: (5 + ease * 19).toFixed(1),
          fill: 'none', stroke: `rgba(255,255,255,${alpha.toFixed(3)})`, 'stroke-width': 1,
        }));
      }
    }

    // 2. Crisp High-Contrast Monochrome Breathing Anchors (readable on both bright snow/signs & dark night alleys)
    const idleMs = now - lastPointerMoveMs;
    const awakeBoost = pointerX > -999 && idleMs < 4500
      ? (idleMs > 3400 ? clamp(1 - (idleMs - 3400) / 1100, 0, 1) : 1)
      : 0;
    hotspots.forEach((h, idx) => {
      if (h.id === activeId || !isHotspotAllowed(h)) return;
      if (typeof h.showIdleMicroArc === 'function' && !h.showIdleMicroArc()) return;
      const g = getHotspotGeom(h);
      const hx = g.hitX ?? g.cx, hy = g.hitY ?? g.cy;
      const d = pointerX > -999 ? Math.hypot(pointerX - hx, pointerY - hy) : 9999;
      const prox = d < 140 ? clamp(1 - (d - 24) / 116, 0, 1) : 0;
      // Calm 3.2s organic staggered breath so every interactive anchor reads effortlessly at a glance
      const phase = (now * 0.001) * (Math.PI * 2 / 3.2) - idx * 0.85;
      const breath = 0.5 + 0.5 * Math.sin(phase);
      const baseAlpha = 0.42 + 0.30 * breath + 0.14 * awakeBoost;
      const alpha = clamp(baseAlpha + (0.94 - baseAlpha) * prox, 0, 0.96);
      const r = 10.5 + 2.4 * breath + 4.2 * prox;

      // Dark obsidian hairline halo behind the dot + quarter-arc so white stays razor-crisp on bright snow/signs!
      const haloGrp = svgEl('g', { opacity: (alpha * 0.72).toFixed(3) });
      haloGrp.appendChild(svgEl('circle', {
        cx: g.cx.toFixed(1), cy: g.cy.toFixed(1), r: '3.6',
        fill: 'rgba(6,8,12,0.82)',
      }));
      const ap = arcPath(g.cx, g.cy, r, 14, 76);
      if (ap) {
        haloGrp.appendChild(svgEl('path', {
          d: ap, fill: 'none', stroke: 'rgba(6,8,12,0.72)', 'stroke-width': 2.6, 'stroke-linecap': 'butt',
        }));
      }
      svg.appendChild(haloGrp);

      // Pure monochrome white core pip + breathing quarter-arc (single-pass group -> zero double-alpha)
      const grp = svgEl('g', { opacity: alpha.toFixed(3) });
      grp.appendChild(svgEl('circle', {
        cx: g.cx.toFixed(1), cy: g.cy.toFixed(1), r: (2.1 + 0.4 * breath).toFixed(2),
        fill: '#ffffff',
      }));
      if (ap) {
        grp.appendChild(svgEl('path', {
          d: ap, fill: 'none', stroke: '#ffffff', 'stroke-width': 1, 'stroke-linecap': 'butt',
        }));
      }
      if (h.kind === 'dial') {
        const [t0x, t0y] = polar(g.cx, g.cy, r + 0.5, 45);
        const [t1x, t1y] = polar(g.cx, g.cy, r + 3.4, 45);
        grp.appendChild(svgEl('line', {
          x1: t0x.toFixed(2), y1: t0y.toFixed(2), x2: t1x.toFixed(2), y2: t1y.toFixed(2),
          stroke: '#ffffff', 'stroke-width': 1,
        }));
      }
      svg.appendChild(grp);
    });

    // 3. Active Quarter-Arc (Dial or Action Menu) — single-pass <g> compositing, ZERO double-alpha blobs!
    if (!activeId) return;
    const h = hotspots.find((x) => x.id === activeId);
    if (!h || !isHotspotAllowed(h)) return;
    const [cx, cy] = activeCenter;
    const q = QUADS[activeQuad] || QUADS.br;

    if (h.kind === 'dial') {
      const R = activeR;
      const val = h.getVal();
      const lo = h.min ?? 0;
      const def = h.defaultVal ?? 1.0;
      const valDeg = valToArcDeg(h, val, activeQuad);
      const defDeg = valToArcDeg(h, def, activeQuad);

      // Subtle gray-white unfilled extension (drawn first, non-overlapping with filled arc)
      const restPath = arcPath(cx, cy, R, valDeg, q.a1);
      if (restPath) {
        svg.appendChild(svgEl('path', {
          d: restPath, fill: 'none', stroke: 'rgba(255,255,255,0.26)',
          'stroke-width': 1, 'stroke-linecap': 'butt',
        }));
      }

      // Quiet AUTO reference tick (3px outer tick, separated by 2px gap from arc so zero knot!)
      const [dx0, dy0] = polar(cx, cy, R + 2.5, defDeg);
      const [dx1, dy1] = polar(cx, cy, R + 5.5, defDeg);
      svg.appendChild(svgEl('line', {
        x1: dx0.toFixed(2), y1: dy0.toFixed(2), x2: dx1.toFixed(2), y2: dy1.toFixed(2),
        stroke: 'rgba(255,255,255,0.44)', 'stroke-width': 1,
      }));

      // Single-pass opaque-#fff group at uniform 0.86 opacity (or 0.96 while dragging/hovering):
      // Filled arc + radial needle + 90° radial-to-horizontal leader weld with ZERO double-alpha hotspots!
      const grp = svgEl('g', { opacity: (draggingDial || readoutHovered) ? '0.96' : '0.84' });
      if (val > lo + 0.004) {
        const actPath = arcPath(cx, cy, R, q.a0, valDeg);
        if (actPath) {
          grp.appendChild(svgEl('path', {
            d: actPath, fill: 'none', stroke: '#ffffff',
            'stroke-width': 1, 'stroke-linecap': 'butt',
          }));
        }
      }
      const [nx0, ny0] = polar(cx, cy, R - 3.5, valDeg);
      const [nx1, ny1] = polar(cx, cy, R + 3.5, valDeg);
      grp.appendChild(svgEl('line', {
        x1: nx0.toFixed(2), y1: ny0.toFixed(2), x2: nx1.toFixed(2), y2: ny1.toFixed(2),
        stroke: '#ffffff', 'stroke-width': 1, 'stroke-linecap': 'butt',
      }));
      if (readoutLeaderPath) {
        grp.appendChild(svgEl('path', {
          d: readoutLeaderPath, fill: 'none', stroke: '#ffffff',
          'stroke-width': 1, 'stroke-linecap': 'butt', 'stroke-linejoin': 'round',
        }));
      }
      svg.appendChild(grp);
    } else if (h.kind === 'radial') {
      const R = activeR;
      const [b0, b1] = activeArcBounds || [q.a0, q.a1];
      const mainArc = arcPath(cx, cy, R, b0, b1);

      // Single-pass opaque-#fff group at 0.84 opacity: arc + ALL 90° radial-to-horizontal leaders weld
      // cleanly with identical 1px stroke weight and ZERO alpha double-compositing at T-junctions!
      const grp = svgEl('g', { opacity: '0.84' });
      if (mainArc) {
        grp.appendChild(svgEl('path', {
          d: mainArc, fill: 'none', stroke: '#ffffff',
          'stroke-width': 1, 'stroke-linecap': 'butt',
        }));
      }
      orbPills.forEach((p, idx) => {
        if (!p.leaderPath || idx === hoveredPillIdx) return;
        grp.appendChild(svgEl('path', {
          d: p.leaderPath, fill: 'none', stroke: '#ffffff',
          'stroke-width': 1, 'stroke-linecap': 'butt', 'stroke-linejoin': 'round',
        }));
      });
      svg.appendChild(grp);

      // If one pill is hovered, draw its single leader crisp at 0.98 above the base group
      if (hoveredPillIdx >= 0 && orbPills[hoveredPillIdx]?.leaderPath) {
        svg.appendChild(svgEl('path', {
          d: orbPills[hoveredPillIdx].leaderPath, fill: 'none',
          stroke: 'rgba(255,255,255,0.98)', 'stroke-width': 1,
          'stroke-linecap': 'butt', 'stroke-linejoin': 'round',
        }));
      }
    }
  }

  // Lightweight ~20fps breathing loop for subtle idle micro-arc pulse (pauses when hidden or ?bare=1)
  let destroyed = false;
  let lastPulseDraw = 0;
  function pulseLoop(now) {
    if (destroyed) return;
    idleFadeRaf = requestAnimationFrame(pulseLoop);
    if (document.hidden || document.body.classList.contains('bare') || sweepActive) return;
    if (now - lastPulseDraw < 48) return;
    lastPulseDraw = now;
    renderSvg();
  }
  idleFadeRaf = requestAnimationFrame(pulseLoop);

  function markEngaged() {
    userEngaged = true;
  }

  function cancelTour({ closePreview = true } = {}) {
    if (!tourActive) return;
    tourActive = false;
    if (tourRaf) { cancelAnimationFrame(tourRaf); tourRaf = 0; }
    tourRipple = null;
    guideHand.classList.remove('show');
    if (closePreview && tourOpenedId && activeId === tourOpenedId) {
      closeActive();
    }
    tourOpenedId = null;
    renderSvg();
  }

  function onPointerMove(e) {
    if (e.pointerType === 'touch') return;
    pointerX = e.clientX;
    pointerY = e.clientY;
    lastPointerMoveMs = performance.now();
    if (draggingDial) return;

    const hit = findHitHotspot(pointerX, pointerY);
    if (hit) {
      // Passive mouse movement over empty space lets the onboarding hand finish;
      // the instant the user actually hovers a hotspot, hand control over cleanly!
      if (tourActive) {
        markEngaged();
        cancelTour({ closePreview: hit.id !== tourOpenedId });
      }
      if (hit.id !== activeId) openHotspot(hit);
      else cancelClose();
      return;
    }

    if (tourActive) {
      renderSvg();
      return;
    }

    if (activeId) {
      if (isPointerInKeepEnvelope(pointerX, pointerY)) {
        cancelClose();
      } else {
        scheduleClose(220);
      }
    } else {
      renderSvg();
    }
  }

  function onPointerLeaveWindow() {
    pointerX = -9999; pointerY = -9999;
    lastPointerMoveMs = -1e9;
    if (!draggingDial) scheduleClose(160);
    renderSvg();
  }

  function onResize() {
    if (activeId) positionActiveUI();
    renderSvg();
  }

  function onKeyDown(e) {
    if (e.key === 'Escape') {
      if (tourActive) cancelTour({ closePreview: true });
      if (activeId) closeActive();
    }
  }

  // Touch tap-to-open / tap-outside-to-close (never conflicts with horizontal finger-pan drags!)
  let touchStart = null;
  function findTouchHit(x, y) {
    const direct = findHitHotspot(x, y);
    if (direct) return direct;
    let best = null, bestD = 46;
    for (const h of hotspots) {
      if (!isHotspotAllowed(h)) continue;
      const g = getHotspotGeom(h);
      if (!g) continue;
      const d = Math.hypot(x - g.cx, y - g.cy);
      if (d < bestD) { bestD = d; best = h; }
    }
    return best;
  }
  function onTouchDown(e) {
    // Any intentional user click/tap anywhere immediately yields control from the onboarding hand cursor
    if (tourActive) {
      markEngaged();
      cancelTour({ closePreview: true });
    }
    if (e.pointerType !== 'touch') return;
    if (e.target.closest?.('.hs-layer, .dbg, .bar, button, a, input')) { touchStart = null; return; }
    touchStart = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now() };
  }
  function onTouchUp(e) {
    if (e.pointerType !== 'touch' || !touchStart || e.pointerId !== touchStart.id) return;
    const dist = Math.hypot(e.clientX - touchStart.x, e.clientY - touchStart.y);
    const dt = performance.now() - touchStart.t;
    touchStart = null;
    if (dist > 10 || dt > 550 || draggingDial) return;
    const hit = findTouchHit(e.clientX, e.clientY);
    if (hit) {
      if (tourActive) { markEngaged(); cancelTour({ closePreview: hit.id !== tourOpenedId }); }
      if (hit.id !== activeId) openHotspot(hit);
      else cancelClose();
    } else if (activeId) {
      closeActive();
    }
  }

  window.addEventListener('pointermove', onPointerMove, { passive: true });
  window.addEventListener('pointerdown', onTouchDown, { passive: true });
  window.addEventListener('pointerup', onTouchUp, { passive: true });
  document.addEventListener('pointerleave', onPointerLeaveWindow);
  window.addEventListener('resize', onResize);
  window.addEventListener('keydown', onKeyDown);

  // First-visit choreographed animated hand cursor:
  // If tourAction is active (vehicle already live on load), Beat 1 clicks/steers one gentle live waypoint
  // so the user watches the vehicle respond, then Beat 2 glides to one signature light dial preview.
  function triggerDiscoverySweep(force = false) {
    if (document.body.classList.contains('bare')) return;
    if (!force && (userEngaged || activeId)) return;
    // Resolve showcase hotspot targets (prefer explicit tourIds, fallback to first dial + first action menu)
    let targets = [];
    if (Array.isArray(tourIds) && tourIds.length) {
      targets = tourIds.map((id) => hotspots.find((h) => h.id === id && isHotspotAllowed(h))).filter(Boolean);
    }
    if (!targets.length) {
      const d = hotspots.find((h) => h.kind === 'dial' && isHotspotAllowed(h));
      const r = hotspots.find((h) => h.kind === 'radial' && isHotspotAllowed(h));
      targets = [d, r].filter(Boolean);
    }
    const useAction = !!(tourAction && Array.isArray(tourAction.uv) && (!tourAction.canRun || tourAction.canRun()));
    if (!useAction && !targets.length) return;

    cancelTour({ closePreview: true });
    tourActive = true;
    const tStart = performance.now();
    const W = window.innerWidth, H = window.innerHeight;
    const startPt = [W * 0.50, H * 0.64];
    const smoothstep01 = (t) => { const c = clamp(t, 0, 1); return c * c * (3 - 2 * c); };
    let stage = 0;

    guideHand.style.left = `${startPt[0].toFixed(1)}px`;
    guideHand.style.top = `${startPt[1].toFixed(1)}px`;
    guideHand.classList.add('show');

    const stepTour = (now) => {
      if (!tourActive || destroyed || document.body.classList.contains('bare')) {
        cancelTour({ closePreview: true });
        return;
      }
      if (activeId && activeId !== tourOpenedId) {
        cancelTour({ closePreview: false });
        return;
      }
      const el = (now - tStart) * 0.001; // seconds

      if (useAction) {
        const pAct = uvToClient(tourAction.uv[0], tourAction.uv[1]);
        const pDrag = Array.isArray(tourAction.dragUv) ? uvToClient(tourAction.dragUv[0], tourAction.dragUv[1]) : pAct;
        const hDial = targets[0] || null;
        const gDial = hDial ? getHotspotGeom(hDial) : null;
        const pDial = gDial ? [gDial.cx, gDial.cy] : pDrag;

        if (el < 0.80) {
          // Glide from center to open scene waypoint
          const u = smoothstep01(el / 0.80);
          const x = startPt[0] + (pAct[0] - startPt[0]) * u;
          const y = startPt[1] + (pAct[1] - startPt[1]) * u - Math.sin(u * Math.PI) * 20;
          guideHand.style.left = `${x.toFixed(1)}px`;
          guideHand.style.top = `${y.toFixed(1)}px`;
        } else if (el < 1.95) {
          // Click ripple + dispatch one real gentle waypoint (optional subtle drag sweep)
          if (stage < 1) {
            stage = 1;
            tourRipple = { x: pAct[0], y: pAct[1], t0: now };
            tourAction.onClick?.();
          }
          const u = smoothstep01((el - 0.80) / 1.15);
          const x = pAct[0] + (pDrag[0] - pAct[0]) * u;
          const y = pAct[1] + (pDrag[1] - pAct[1]) * u;
          guideHand.style.left = `${x.toFixed(1)}px`;
          guideHand.style.top = `${y.toFixed(1)}px`;
          if (stage < 2 && tourAction.onDrag && el > 1.45) {
            stage = 2;
            tourAction.onDrag();
          }
        } else if (hDial && el < 2.85) {
          // Glide smoothly to the signature light dial
          tourRipple = null;
          const u = smoothstep01((el - 1.95) / 0.90);
          const x = pDrag[0] + (pDial[0] - pDrag[0]) * u;
          const y = pDrag[1] + (pDial[1] - pDrag[1]) * u - Math.sin(u * Math.PI) * 24;
          guideHand.style.left = `${x.toFixed(1)}px`;
          guideHand.style.top = `${y.toFixed(1)}px`;
        } else if (hDial && el < 4.55) {
          // Preview light dial quarter-arc open
          if (stage < 3) {
            stage = 3;
            tourOpenedId = hDial.id;
            tourRipple = { x: pDial[0], y: pDial[1], t0: now };
            openHotspot(hDial);
          }
          const sway = Math.sin((el - 2.85) * 3.0) * 3.5;
          guideHand.style.left = `${(pDial[0] + 10 + sway * 0.4).toFixed(1)}px`;
          guideHand.style.top = `${(pDial[1] + 10 - sway).toFixed(1)}px`;
        } else {
          cancelTour({ closePreview: true });
          return;
        }

        renderSvg();
        tourRaf = requestAnimationFrame(stepTour);
        return;
      }

      const g0 = getHotspotGeom(targets[0]);
      const p0 = [g0.cx, g0.cy];
      const hasSecond = targets.length >= 2;
      const g1 = hasSecond ? getHotspotGeom(targets[1]) : null;
      const p1 = g1 ? [g1.cx, g1.cy] : p0;

      if (el < 0.85) {
        // Glide smoothly from center to target 0 (signature light dial)
        const u = smoothstep01(el / 0.85);
        const x = startPt[0] + (p0[0] - startPt[0]) * u;
        const y = startPt[1] + (p0[1] - startPt[1]) * u - Math.sin(u * Math.PI) * 22;
        guideHand.style.left = `${x.toFixed(1)}px`;
        guideHand.style.top = `${y.toFixed(1)}px`;
      } else if (el < 2.35) {
        // Arrive & preview target 0 quarter-arc dial open!
        if (stage < 1) {
          stage = 1;
          tourOpenedId = targets[0].id;
          tourRipple = { x: p0[0], y: p0[1], t0: now };
          openHotspot(targets[0]);
        }
        // Subtle gentle nudge along arc radius while hovering
        const sway = Math.sin((el - 0.85) * 3.0) * 4;
        guideHand.style.left = `${(p0[0] + 10 + sway * 0.4).toFixed(1)}px`;
        guideHand.style.top = `${(p0[1] + 10 - sway).toFixed(1)}px`;
      } else if (hasSecond && el < 3.30) {
        // Close target 0 preview & glide smoothly to target 1 (signature vehicle / action hub)
        if (stage < 2) {
          stage = 2;
          if (activeId === tourOpenedId) closeActive();
          tourOpenedId = null;
          tourRipple = null;
        }
        const u = smoothstep01((el - 2.35) / 0.95);
        const x = p0[0] + (p1[0] - p0[0]) * u;
        const y = p0[1] + (p1[1] - p0[1]) * u - Math.sin(u * Math.PI) * 28;
        guideHand.style.left = `${x.toFixed(1)}px`;
        guideHand.style.top = `${y.toFixed(1)}px`;
      } else if (hasSecond && el < 5.10) {
        // Arrive & preview target 1 quarter-arc action menu open!
        if (stage < 3) {
          stage = 3;
          tourOpenedId = targets[1].id;
          tourRipple = { x: p1[0], y: p1[1], t0: now };
          openHotspot(targets[1]);
        }
        guideHand.style.left = `${(p1[0] + 8).toFixed(1)}px`;
        guideHand.style.top = `${(p1[1] + 8).toFixed(1)}px`;
      } else {
        cancelTour({ closePreview: true });
        return;
      }

      renderSvg();
      tourRaf = requestAnimationFrame(stepTour);
    };

    tourRaf = requestAnimationFrame(stepTour);
  }

  function update() {
    if (activeId) {
      const h = hotspots.find((x) => x.id === activeId);
      if (!h || !isHotspotAllowed(h)) {
        closeActive();
      } else if (h.kind === 'dial' && readoutPill) {
        readoutPill.innerHTML = formatDialReadout(h);
        positionDialReadout(h);
        renderSvg();
      } else if (h.kind === 'radial') {
        refreshActionLabels(h);
        renderSvg();
      }
    } else {
      renderSvg();
    }
  }

  function destroy() {
    destroyed = true;
    cancelTour({ closePreview: true });
    cancelClose();
    if (idleFadeRaf) cancelAnimationFrame(idleFadeRaf);
    if (sweepRaf) cancelAnimationFrame(sweepRaf);
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerdown', onTouchDown);
    window.removeEventListener('pointerup', onTouchUp);
    document.removeEventListener('pointerleave', onPointerLeaveWindow);
    window.removeEventListener('resize', onResize);
    window.removeEventListener('keydown', onKeyDown);
    layer.remove();
  }

  return {
    update,
    reposition: () => { if (activeId) positionActiveUI(); renderSvg(); },
    cancelTour: () => { markEngaged(); cancelTour({ closePreview: true }); },
    destroy,
    triggerDiscoverySweep,
    openById: (id) => {
      const h = hotspots.find((x) => x.id === id);
      if (h) {
        cancelTour({ closePreview: false });
        markEngaged();
        openHotspot(h);
      }
    },
    close: closeActive,
    isActive: () => !!activeId,
    isDragging: () => !!draggingDial,
    getActiveId: () => activeId,
  };
}

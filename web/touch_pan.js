// Graceful horizontal touch/drag pan for portrait & narrow viewports across Open Scenes.
// Activates ONLY when viewport aspect ratio is narrower than the 16:9 world (zero effect on desktop!).
// Sizes the scene stage to the full aspect-preserving width and translates with GPU-composited momentum
// so every WebGPU/WebGL2 pass, SVG overlay, hotspot, and 3D click unprojection aligns to 0.00 px.

const CSS = `
.tp-track {
  position: fixed; left: 50%; bottom: calc(var(--bar-h, 28px) + 8px); transform: translateX(-50%);
  width: 96px; height: 2px; border-radius: 1px; z-index: 6; pointer-events: none;
  background: rgba(255, 255, 255, .18); opacity: 0; transition: opacity .28s ease;
}
body.embedded .tp-track { bottom: 10px; }
.tp-track.show { opacity: 1; }
.tp-thumb {
  position: absolute; top: 0; left: 0; height: 2px; border-radius: 1px;
  background: rgba(246, 248, 252, .82); will-change: transform, width;
}
.tp-hint {
  position: fixed; left: 50%; bottom: calc(var(--bar-h, 28px) + 18px); transform: translateX(-50%);
  z-index: 6; pointer-events: none; padding: 5px 10px; border-radius: 3px;
  background: rgba(8, 10, 14, .76); border: 1px solid rgba(255, 255, 255, .15);
  backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  font: 500 10px/1 "SF Mono", "Geist Mono", ui-monospace, Menlo, monospace; letter-spacing: .09em;
  color: rgba(242, 246, 252, .88); white-space: nowrap;
  opacity: 0; transition: opacity .35s ease;
}
body.embedded .tp-hint { bottom: 20px; }
.tp-hint.show { opacity: 1; }
body.bare .tp-track, body.bare .tp-hint { display: none !important; }
`;

export function createTouchPan({
  viewportEl,
  stageEl,
  getAspect = () => 16 / 9,
  isBlocked = () => false,
  onPan = null,
  onResize = null,
}) {
  if (!viewportEl || !stageEl) {
    return { isActive: () => false, updateLayout: () => {}, destroy: () => {} };
  }

  if (!document.getElementById('tp-style')) {
    const st = document.createElement('style');
    st.id = 'tp-style';
    st.textContent = CSS;
    document.head.appendChild(st);
  }

  const track = document.createElement('div');
  track.className = 'tp-track';
  const thumb = document.createElement('div');
  thumb.className = 'tp-thumb';
  track.appendChild(thumb);
  document.body.appendChild(track);

  const hint = document.createElement('div');
  hint.className = 'tp-hint';
  hint.textContent = '← DRAG TO PAN SCENE →';
  document.body.appendChild(hint);

  let active = false;
  let panX = 0;
  let panMax = 0;
  let viewW = 0;
  let fullW = 0;
  let dragging = false;
  let dragId = -1;
  let startX = 0;
  let startY = 0;
  let lastX = 0;
  let lastT = 0;
  let vx = 0;
  let moved = false;
  let swallowClickUntil = 0;
  let rafId = 0;
  let trackHideTimer = 0;
  let hintDismissed = false;
  let hintTimer = 0;

  const clampPan = (x) => Math.max(0, Math.min(panMax, x));

  function syncTransform() {
    if (!active) {
      stageEl.style.transform = '';
      track.classList.remove('show');
      return;
    }
    stageEl.style.transform = `translate3d(${(-panX).toFixed(1)}px, 0, 0)`;
    const ratio = fullW > 0 ? Math.max(0.16, Math.min(1, viewW / fullW)) : 1;
    const tw = Math.round(96 * ratio);
    const tx = panMax > 0 ? (panX / panMax) * (96 - tw) : 0;
    thumb.style.width = `${tw}px`;
    thumb.style.transform = `translate3d(${tx.toFixed(1)}px, 0, 0)`;
    onPan?.(panX, panMax);
  }

  function flashTrack(ms = 1400) {
    if (!active) return;
    track.classList.add('show');
    if (trackHideTimer) clearTimeout(trackHideTimer);
    trackHideTimer = setTimeout(() => { if (!dragging) track.classList.remove('show'); }, ms);
  }

  function dismissHint() {
    if (hintDismissed) return;
    hintDismissed = true;
    hint.classList.remove('show');
    if (hintTimer) { clearTimeout(hintTimer); hintTimer = 0; }
  }

  function updateLayout() {
    const r = viewportEl.getBoundingClientRect();
    const vw = Math.max(1, Math.round(r.width));
    const vh = Math.max(1, Math.round(r.height));
    const ar = Math.max(1.0, getAspect() || (16 / 9));
    const wantActive = !document.body.classList.contains('bare') && (vw / vh) < (ar * 0.88);

    const prevNorm = panMax > 0 ? panX / panMax : 0.5;
    const wasActive = active;
    active = wantActive;
    viewW = vw;

    if (active) {
      fullW = Math.max(vw, Math.round(vh * ar));
      panMax = Math.max(0, fullW - vw);
      stageEl.style.width = `${fullW}px`;
      stageEl.style.height = `${vh}px`;
      stageEl.style.left = '0px';
      stageEl.style.top = '0px';
      viewportEl.classList.add('tp-panning');
      panX = clampPan(wasActive ? prevNorm * panMax : panMax * 0.5);
      syncTransform();
      if (!wasActive && !hintDismissed) {
        hint.classList.add('show');
        flashTrack(4200);
        if (hintTimer) clearTimeout(hintTimer);
        hintTimer = setTimeout(dismissHint, 4200);
      }
    } else {
      fullW = vw;
      panMax = 0;
      panX = 0;
      vx = 0;
      stageEl.style.width = '';
      stageEl.style.height = '';
      stageEl.style.left = '';
      stageEl.style.top = '';
      stageEl.style.transform = '';
      viewportEl.classList.remove('tp-panning');
      track.classList.remove('show');
      hint.classList.remove('show');
    }
    onResize?.(active, fullW, vh);
  }

  function startGlide() {
    if (rafId) cancelAnimationFrame(rafId);
    let prev = performance.now();
    const step = (now) => {
      rafId = 0;
      if (!active || dragging) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - prev) / 1000));
      prev = now;
      panX = clampPan(panX + vx * dt);
      vx *= Math.exp(-dt * 7.2);
      if (panX <= 0.5 || panX >= panMax - 0.5) vx *= 0.4;
      syncTransform();
      if (Math.abs(vx) > 14) {
        rafId = requestAnimationFrame(step);
      } else {
        vx = 0;
        flashTrack(900);
      }
    };
    rafId = requestAnimationFrame(step);
  }

  const onPointerDown = (e) => {
    if (!active || (e.pointerType === 'mouse' && e.button !== 0)) return;
    if (isBlocked()) return;
    if (e.target.closest?.('.hs-layer, .dbg, .bar, button, a, input, select, summary')) return;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    dragging = true;
    dragId = e.pointerId;
    startX = lastX = e.clientX;
    startY = e.clientY;
    lastT = performance.now();
    vx = 0;
    moved = false;
  };

  const onPointerMove = (e) => {
    if (!dragging || e.pointerId !== dragId) return;
    if (isBlocked()) { dragging = false; dragId = -1; return; }
    const dxTotal = e.clientX - startX;
    const dyTotal = e.clientY - startY;
    if (!moved) {
      if (Math.hypot(dxTotal, dyTotal) < 8) return;
      if (Math.abs(dyTotal) > Math.abs(dxTotal) * 1.45) {
        dragging = false;
        dragId = -1;
        return;
      }
      moved = true;
      dismissHint();
      flashTrack(2000);
    }
    const now = performance.now();
    const dt = Math.max(0.004, (now - lastT) / 1000);
    const dx = e.clientX - lastX;
    lastX = e.clientX;
    lastT = now;
    panX = clampPan(panX - dx);
    const instV = -dx / dt;
    vx = vx * 0.45 + instV * 0.55;
    syncTransform();
  };

  const endDrag = (e) => {
    if (!dragging || e.pointerId !== dragId) return;
    dragging = false;
    dragId = -1;
    if (moved) {
      swallowClickUntil = performance.now() + 320;
      if (Math.abs(vx) > 40) startGlide();
      else flashTrack(900);
    }
  };

  // Capture-phase swallow prevents a finger-pan release from firing waypoint clicks underneath
  const onClickCapture = (e) => {
    if (performance.now() < swallowClickUntil) {
      e.stopImmediatePropagation();
      e.preventDefault();
    }
  };

  viewportEl.addEventListener('pointerdown', onPointerDown, { passive: true });
  window.addEventListener('pointermove', onPointerMove, { passive: true });
  window.addEventListener('pointerup', endDrag, { passive: true });
  window.addEventListener('pointercancel', endDrag, { passive: true });
  viewportEl.addEventListener('click', onClickCapture, true);
  window.addEventListener('resize', updateLayout);

  const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(updateLayout) : null;
  ro?.observe(viewportEl);
  updateLayout();

  return {
    isActive: () => active,
    isDragging: () => dragging && moved,
    getPan: () => ({ panX, panMax, fullW, viewW }),
    updateLayout,
    destroy() {
      if (rafId) cancelAnimationFrame(rafId);
      if (trackHideTimer) clearTimeout(trackHideTimer);
      if (hintTimer) clearTimeout(hintTimer);
      ro?.disconnect();
      viewportEl.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', endDrag);
      window.removeEventListener('pointercancel', endDrag);
      viewportEl.removeEventListener('click', onClickCapture, true);
      window.removeEventListener('resize', updateLayout);
      track.remove();
      hint.remove();
    },
  };
}

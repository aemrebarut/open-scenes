// Action-mapped input with per-tick edges, press buffering and coyote time.
// Works headless (target = null, driven via setAction/setKey) or attached to a
// DOM EventTarget such as window.

export const DEFAULT_BINDINGS = Object.freeze({
  left: Object.freeze(['ArrowLeft', 'KeyA']),
  right: Object.freeze(['ArrowRight', 'KeyD']),
  up: Object.freeze(['ArrowUp', 'KeyW']),
  down: Object.freeze(['ArrowDown', 'KeyS']),
  careful: Object.freeze(['ShiftLeft', 'ShiftRight']),
  jump: Object.freeze(['Space']),
  cameraToggle: Object.freeze(['KeyC', 'Tab']),
  cameraReset: Object.freeze(['KeyR']),
  pause: Object.freeze(['KeyP']),
});

// Only keys whose browser default (scrolling, focus change) would fight gameplay.
const PREVENT_DEFAULT_CODES = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Space', 'Tab']);

export function createInputManager({ bindings = DEFAULT_BINDINGS, target = null } = {}) {
  const actions = Object.keys(bindings);
  const heldCodes = new Set();      // physical keys currently down
  const virtualHeld = new Set();    // actions held via setAction (touch UI, tests, replay)
  const state = new Map(actions.map((a) => [a, {
    down: false,
    justPressed: false,
    justReleased: false,
    lastPressedAt: -Infinity, // reset to -Infinity when consumed by consumeBuffered
  }]));

  function get(action) {
    const s = state.get(action);
    if (!s) throw new Error(`input: unknown action "${action}"`);
    return s;
  }

  function isHeldNow(action) {
    return virtualHeld.has(action) || bindings[action].some((code) => heldCodes.has(code));
  }

  function setAction(action, pressed) {
    get(action);
    if (pressed) virtualHeld.add(action);
    else virtualHeld.delete(action);
  }

  function setKey(code, pressed) {
    if (pressed) heldCodes.add(code);
    else heldCodes.delete(code);
  }

  function releaseAll() {
    heldCodes.clear();
    virtualHeld.clear();
  }

  // Latch raw state into this tick's view; queries below are stable within a tick.
  function beginTick(simTime) {
    for (const [action, s] of state) {
      const down = isHeldNow(action);
      s.justPressed = down && !s.down;
      s.justReleased = !down && s.down;
      s.down = down;
      if (s.justPressed) s.lastPressedAt = simTime;
    }
  }

  function consumeBuffered(action, windowSeconds, simTime) {
    const s = get(action);
    if (simTime - s.lastPressedAt > windowSeconds) return false;
    s.lastPressedAt = -Infinity;
    return true;
  }

  function snapshot() {
    return Object.fromEntries(actions.map((a) => [a, state.get(a).down]));
  }

  const codeIsBound = (code) => actions.some((a) => bindings[a].includes(code));

  function onKeyDown(e) {
    if (!codeIsBound(e.code)) return;
    if (PREVENT_DEFAULT_CODES.has(e.code)) e.preventDefault();
    if (!e.repeat) setKey(e.code, true);
  }

  function onKeyUp(e) {
    if (codeIsBound(e.code)) setKey(e.code, false);
  }

  if (target) {
    target.addEventListener('keydown', onKeyDown);
    target.addEventListener('keyup', onKeyUp);
    target.addEventListener('blur', releaseAll);
  }

  function destroy() {
    if (!target) return;
    target.removeEventListener('keydown', onKeyDown);
    target.removeEventListener('keyup', onKeyUp);
    target.removeEventListener('blur', releaseAll);
  }

  return {
    setAction,
    setKey,
    releaseAll,
    beginTick,
    isDown: (action) => get(action).down,
    wasJustPressed: (action) => get(action).justPressed,
    wasJustReleased: (action) => get(action).justReleased,
    consumeBuffered,
    snapshot,
    destroy,
  };
}

export function createCoyoteTimer(durationSeconds = 0.10) {
  let remaining = 0;
  return {
    update(grounded, dt) {
      remaining = grounded ? durationSeconds : Math.max(0, remaining - dt);
    },
    isAvailable: () => remaining > 0,
    consume() { remaining = 0; },
  };
}

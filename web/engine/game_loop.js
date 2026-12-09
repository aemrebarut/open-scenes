// Fixed-timestep game loop + deterministic input record/replay.
// Pure ES module: browser drives it via requestAnimationFrame (start/stop),
// Node/tests/replays drive it manually via advance()/stepOnce().

// Absorbs float drift so e.g. advance(0.025) at 120 Hz yields exactly 3 steps.
const EPSILON = 1e-9;

export function createGameLoop({
  fixedDt = 1 / 120,
  maxSubSteps = 8,
  onStep = () => {},
  onRender = () => {},
} = {}) {
  let tick = 0;
  let accumulator = 0;
  let paused = false;
  let rafId = null;
  let lastFrameMs = null;

  function stepOnce() {
    onStep(fixedDt, tick);
    tick += 1;
  }

  function advance(dtSeconds) {
    if (!paused && dtSeconds > 0) {
      accumulator += dtSeconds;
      let steps = 0;
      while (accumulator + EPSILON >= fixedDt && steps < maxSubSteps) {
        stepOnce();
        accumulator -= fixedDt;
        steps += 1;
      }
      // Spiral-of-death guard: drop whole steps we could not afford, keep the phase.
      accumulator = Math.max(0, accumulator % fixedDt);
    }
    onRender(Math.min(accumulator / fixedDt, 1 - Number.EPSILON), tick);
  }

  function frame(nowMs) {
    const dt = lastFrameMs === null ? 0 : (nowMs - lastFrameMs) / 1000;
    lastFrameMs = nowMs;
    advance(dt);
    // stop() may have been called from inside onStep/onRender.
    if (rafId !== null) rafId = requestAnimationFrame(frame);
  }

  function start() {
    if (typeof requestAnimationFrame !== 'function') {
      throw new Error('game_loop.start() needs requestAnimationFrame; use advance()/stepOnce() headlessly.');
    }
    if (rafId !== null) return;
    lastFrameMs = null;
    rafId = requestAnimationFrame(frame);
  }

  function stop() {
    if (rafId === null) return;
    cancelAnimationFrame(rafId);
    rafId = null;
  }

  function reset() {
    tick = 0;
    accumulator = 0;
    paused = false;
  }

  return {
    start,
    stop,
    isRunning: () => rafId !== null,
    advance,
    stepOnce,
    reset,
    setPaused: (value) => { paused = Boolean(value); },
    isPaused: () => paused,
    getTick: () => tick,
    getSimTime: () => tick * fixedDt,
  };
}

const RECORDING_VERSION = 1;

// Records only action transitions: { tick, action, pressed }.
// Call record(tick, input.snapshot()) once per tick after input.beginTick().
export function createInputRecorder({ fixedDt = 1 / 120 } = {}) {
  const events = [];
  let last = {};

  function record(tick, snapshot) {
    for (const action of new Set([...Object.keys(last), ...Object.keys(snapshot)])) {
      const pressed = Boolean(snapshot[action]);
      if (pressed !== Boolean(last[action])) events.push({ tick, action, pressed });
    }
    last = { ...snapshot };
  }

  return {
    record,
    toJSON: () => ({ version: RECORDING_VERSION, fixedDt, events: events.map((e) => ({ ...e })) }),
  };
}

// Feeds a recording back into an input manager. Call applyTick(tick, input)
// once per tick, before input.beginTick(), with monotonically increasing ticks.
export function createInputReplayer(recording) {
  if (!recording || recording.version !== RECORDING_VERSION || !Array.isArray(recording.events)) {
    throw new Error(`createInputReplayer: expected a version ${RECORDING_VERSION} recording.`);
  }
  const events = [...recording.events].sort((a, b) => a.tick - b.tick);
  let cursor = 0;

  function applyTick(tick, input) {
    while (cursor < events.length && events[cursor].tick <= tick) {
      const { action, pressed } = events[cursor];
      input.setAction(action, pressed);
      cursor += 1;
    }
  }

  return {
    applyTick,
    isDone: () => cursor >= events.length,
    reset: () => { cursor = 0; },
  };
}

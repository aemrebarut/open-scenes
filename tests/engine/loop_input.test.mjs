import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createGameLoop, createInputRecorder, createInputReplayer } from '../../web/engine/game_loop.js';
import { DEFAULT_BINDINGS, createInputManager, createCoyoteTimer } from '../../web/engine/input.js';

const DT = 1 / 120;

function keyEvent(type, code, { repeat = false } = {}) {
  return Object.assign(new Event(type, { cancelable: true }), { code, repeat });
}

test('advance(0.025) at 120 Hz runs exactly 3 steps and renders once with accurate alpha', () => {
  const steps = [];
  const renders = [];
  const loop = createGameLoop({
    fixedDt: DT,
    onStep: (dt, tick) => steps.push([dt, tick]),
    onRender: (alpha, tick) => renders.push([alpha, tick]),
  });

  loop.advance(0.025);
  assert.deepEqual(steps, [[DT, 0], [DT, 1], [DT, 2]]);
  assert.equal(renders.length, 1);
  assert.ok(renders[0][0] >= 0 && renders[0][0] < 1e-6);
  assert.equal(renders[0][1], 3);

  loop.advance(DT / 2);
  assert.equal(steps.length, 3);
  assert.ok(Math.abs(renders[1][0] - 0.5) < 1e-9);

  loop.advance(DT * 0.75); // 0.5 + 0.75 = 1.25 steps -> one step, alpha 0.25
  assert.equal(steps.length, 4);
  assert.ok(Math.abs(renders[2][0] - 0.25) < 1e-9);
  assert.equal(loop.getTick(), 4);
  assert.equal(loop.getSimTime(), 4 * DT);
});

test('maxSubSteps clamps a huge frame (spiral of death) and keeps alpha in [0, 1)', () => {
  let steps = 0;
  let alpha = -1;
  const loop = createGameLoop({ fixedDt: DT, maxSubSteps: 8, onStep: () => { steps += 1; }, onRender: (a) => { alpha = a; } });
  loop.advance(5);
  assert.equal(steps, 8);
  assert.ok(alpha >= 0 && alpha < 1);
  loop.advance(0); // backlog was dropped, not carried over
  assert.equal(steps, 8);
});

test('setPaused stops onStep but keeps onRender; stepOnce, reset and RAF guard behave', () => {
  let steps = 0;
  let renders = 0;
  const loop = createGameLoop({ fixedDt: DT, onStep: () => { steps += 1; }, onRender: () => { renders += 1; } });

  loop.setPaused(true);
  assert.equal(loop.isPaused(), true);
  loop.advance(0.1);
  loop.advance(0.1);
  assert.equal(steps, 0);
  assert.equal(renders, 2);

  loop.stepOnce();
  assert.equal(steps, 1);
  assert.equal(loop.getTick(), 1);

  loop.setPaused(false);
  loop.advance(DT);
  assert.equal(steps, 2);

  loop.reset();
  assert.equal(loop.getTick(), 0);
  assert.equal(loop.getSimTime(), 0);
  assert.equal(loop.isPaused(), false);

  assert.equal(typeof globalThis.requestAnimationFrame, 'undefined');
  assert.throws(() => loop.start(), /requestAnimationFrame/);
  assert.equal(loop.isRunning(), false);
});

test('start/stop drive the loop through requestAnimationFrame', () => {
  const queue = [];
  globalThis.requestAnimationFrame = (cb) => queue.push(cb);
  globalThis.cancelAnimationFrame = () => { queue.length = 0; };
  try {
    let steps = 0;
    const loop = createGameLoop({ fixedDt: DT, onStep: () => { steps += 1; } });
    loop.start();
    assert.equal(loop.isRunning(), true);
    queue.shift()(1000);         // first frame: dt = 0
    queue.shift()(1000 + 25);    // 25 ms -> 3 steps
    assert.equal(steps, 3);
    loop.stop();
    assert.equal(loop.isRunning(), false);
    assert.equal(queue.length, 0);
  } finally {
    delete globalThis.requestAnimationFrame;
    delete globalThis.cancelAnimationFrame;
  }
});

test('justPressed/justReleased fire on exactly one tick', () => {
  const input = createInputManager();
  let t = 0;
  input.setAction('up', true);
  input.beginTick(t);
  assert.equal(input.wasJustPressed('up'), true);
  assert.equal(input.isDown('up'), true);

  input.beginTick((t += DT));
  assert.equal(input.wasJustPressed('up'), false);
  assert.equal(input.isDown('up'), true);

  input.setAction('up', false);
  input.beginTick((t += DT));
  assert.equal(input.wasJustReleased('up'), true);
  assert.equal(input.isDown('up'), false);

  input.beginTick((t += DT));
  assert.equal(input.wasJustReleased('up'), false);

  assert.throws(() => input.isDown('jmup'), /unknown action/);
});

test('keys map to actions; any bound key holds the action', () => {
  const input = createInputManager();
  input.setKey('KeyA', true);
  input.setKey('ArrowLeft', true);
  input.setKey('KeyA', false);
  input.beginTick(0);
  assert.equal(input.isDown('left'), true);
  input.setKey('ArrowLeft', false);
  input.beginTick(DT);
  assert.equal(input.isDown('left'), false);
  assert.deepEqual(Object.keys(input.snapshot()), Object.keys(DEFAULT_BINDINGS));
});

test('consumeBuffered succeeds inside window, fails after it, and cannot double-fire', () => {
  const input = createInputManager();
  input.setAction('up', true);
  input.beginTick(1.0);
  input.setAction('up', false);
  input.beginTick(1.0 + DT);

  assert.equal(input.consumeBuffered('up', 0.12, 1.1), true);
  assert.equal(input.consumeBuffered('up', 0.12, 1.1), false);

  input.setAction('up', true);
  input.beginTick(2.0);
  assert.equal(input.consumeBuffered('up', 0.12, 2.2), false);

  assert.equal(input.consumeBuffered('down', 0.12, 2.0), false);
});

test('DOM target: repeat ignored, preventDefault on gameplay keys only, blur clears held keys, destroy detaches', () => {
  const target = new EventTarget();
  const input = createInputManager({ target });

  const right = keyEvent('keydown', 'ArrowRight');
  target.dispatchEvent(right);
  assert.equal(right.defaultPrevented, true);
  const reset = keyEvent('keydown', 'KeyR');
  target.dispatchEvent(reset); // must not block Ctrl+R etc.
  assert.equal(reset.defaultPrevented, false);
  target.dispatchEvent(keyEvent('keydown', 'KeyW'));
  input.setAction('careful', true);
  input.beginTick(0);
  assert.equal(input.isDown('right'), true);
  assert.equal(input.isDown('up'), true);
  assert.equal(input.isDown('careful'), true);

  target.dispatchEvent(new Event('blur'));
  input.beginTick(DT);
  assert.deepEqual(Object.values(input.snapshot()).filter(Boolean), []);

  target.dispatchEvent(keyEvent('keydown', 'Space'));
  input.beginTick(2 * DT);
  target.dispatchEvent(keyEvent('keydown', 'Space', { repeat: true }));
  input.beginTick(3 * DT);
  assert.equal(input.wasJustPressed('jump'), false);
  target.dispatchEvent(keyEvent('keyup', 'Space'));
  input.beginTick(4 * DT);
  assert.equal(input.isDown('jump'), false);

  input.destroy();
  target.dispatchEvent(keyEvent('keydown', 'KeyD'));
  input.beginTick(5 * DT);
  assert.equal(input.isDown('right'), false);
});

test('coyote timer: available after leaving ground, expires, consume clears', () => {
  const coyote = createCoyoteTimer(0.10);
  assert.equal(coyote.isAvailable(), false);

  coyote.update(true, DT);
  coyote.update(false, DT);
  assert.equal(coyote.isAvailable(), true);
  for (let i = 0; i < 12; i++) coyote.update(false, DT);
  assert.equal(coyote.isAvailable(), false);

  coyote.update(true, DT);
  coyote.update(false, DT);
  coyote.consume();
  assert.equal(coyote.isAvailable(), false);
});

// Toy sim that depends on held state, edges and buffering so replay divergence would show.
function runSession({ drive, recorder, ticks = 50 }) {
  const input = createInputManager();
  const coyote = createCoyoteTimer();
  const sim = { x: 0, z: 0, vz: 0, jumps: 0 };
  const trace = [];
  const loop = createGameLoop({
    fixedDt: DT,
    onStep: (dt, tick) => {
      drive(tick, input);
      input.beginTick(tick * dt);
      recorder?.record(tick, input.snapshot());

      const grounded = sim.z <= 0;
      coyote.update(grounded, dt);
      sim.x += ((input.isDown('right') ? 1 : 0) - (input.isDown('left') ? 1 : 0)) * 2.5 * dt;
      if (coyote.isAvailable() && input.consumeBuffered('up', 0.12, tick * dt)) {
        coyote.consume();
        sim.vz = 4;
        sim.jumps += 1;
      }
      sim.vz -= 18 * dt;
      sim.z = Math.max(0, sim.z + sim.vz * dt);
      if (sim.z === 0) sim.vz = 0;
      trace.push({ tick, ...input.snapshot(), jp: input.wasJustPressed('up'), ...sim });
    },
  });
  while (loop.getTick() < ticks) loop.advance(1 / 60);
  return trace;
}

test('record 50 ticks -> JSON -> replay inside createGameLoop is bit-identical', () => {
  const script = (tick, input) => {
    input.setAction('right', tick >= 3 && tick < 30);
    input.setAction('up', (tick >= 5 && tick < 8) || (tick >= 40 && tick < 42));
    input.setAction('careful', tick % 7 === 0);
    input.setAction('left', tick >= 33 && tick < 45);
  };

  const recorder = createInputRecorder({ fixedDt: DT });
  const live = runSession({ drive: script, recorder });
  const recording = JSON.parse(JSON.stringify(recorder.toJSON()));

  assert.equal(recording.version, 1);
  assert.equal(recording.fixedDt, DT);
  assert.ok(recording.events.length < 30, `recording should be compact, got ${recording.events.length} events`);

  const replayer = createInputReplayer(recording);
  const replayed = runSession({ drive: (tick, input) => replayer.applyTick(tick, input) });

  assert.equal(live.length, 50);
  assert.ok(live.some((s) => s.jumps > 0));
  assert.deepEqual(replayed, live);
  assert.equal(replayer.isDone(), true);

  assert.throws(() => createInputReplayer({ version: 2, events: [] }), /version 1/);
});

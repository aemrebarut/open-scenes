// tests/pop/gameplay.test.mjs — node --test tests/pop/gameplay.test.mjs
//
// Headless playtests of the 3-room 04-pop-dungeon using the real engine stack (priors, 120 Hz game
// loop, input manager, record/replay) plus room_sim.js and player_sim.js. Every published tick of
// every test (after room_sim.step, i.e. what the renderer sees) checks the PlayerPose contract, that
// the Prince never overlaps a collidable solid, and that scripted ledge moves report v = Δp / dt.
// Geometry thresholds are read from scene_priors.json, never re-typed.
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createWorldPriors } from '../../web/engine/priors.js';
import { createGameLoop, createInputRecorder, createInputReplayer } from '../../web/engine/game_loop.js';
import { createInputManager } from '../../web/engine/input.js';
import { createRoomSim } from '../../web/games/pop/room_sim.js';
import { createPlayerSim, PLAYER_STATES, PLAYER_CONFIG } from '../../web/games/pop/player_sim.js';
import { createAnimGraph, createHumanoidSkeleton, createProceduralPopClips, HUMANOID_IK_CHAINS } from '../../web/engine/anim_graph.js';
import { parseHSkinBuffer, HSKIN_STRIDE } from '../../web/engine/renderer_3d.js';

const PRIORS_PATH = fileURLToPath(new URL('../../scenes/04-pop-dungeon/scene_priors.json', import.meta.url));
const PRIORS_JSON = readFileSync(PRIORS_PATH, 'utf8');
const priors = createWorldPriors(JSON.parse(PRIORS_JSON));

const DT = 1 / 120;
const W = PLAYER_CONFIG.width;
const HW = W / 2;
const STAND = PLAYER_CONFIG.standHeight;
const CROUCH = PLAYER_CONFIG.crouchHeight;
const ACTIONS = ['left', 'right', 'up', 'down', 'careful', 'jump'];

const solid = (id) => priors.getSolidById(id);
const ledge = (id) => priors.ledges.find((l) => l.id === id);
const interactable = (id) => priors.getInteractableById(id);
const close = (a, b, eps = 1e-9, msg = '') => assert.ok(Math.abs(a - b) <= eps, `${msg} expected ${a} ≈ ${b} (±${eps})`);
const fmt = (p) => `${p.state} x=${p.x.toFixed(4)} z=${p.z.toFixed(4)} vx=${p.vx.toFixed(3)} vz=${p.vz.toFixed(3)} room=${p.roomId}`;

// ───────────────────────────── PlayerPose contract ─────────────────────────────

const POSE_KEYS = ['x', 'y', 'z', 'facing', 'vx', 'vz', 'state', 'stateTime', 'prevState', 'blendAlpha',
  'grounded', 'crouching', 'ledgeId', 'roomId', 'ikTargets', 'events'].sort();
const IK_KEYS = ['lFoot', 'lHand', 'rFoot', 'rHand'];
const STATES = new Set(Object.values(PLAYER_STATES));
const ROOM_IDS = new Set(priors.rooms.map((r) => r.id));
const LEDGE_IDS = new Set(priors.ledges.map((l) => l.id));
const LEDGE_STATES = new Set(['LEDGE_GRAB', 'LEDGE_HANG', 'LEDGE_CLIMB_UP', 'CLIMB_DOWN']);
const EVENT_NAMES = new Set(['footstep', 'jump', 'land_soft', 'land_hard', 'ledge_grab', 'ledge_climb', 'crouch',
  'turn_skid', 'plate_press', 'gate_open', 'gate_close', 'gate_slam', 'tile_rattle', 'tile_fall', 'tile_break',
  'player_died', 'level_complete']);
const scratchBox = {};

function checkPose(p, player, dyn, world = priors) {
  assert.deepEqual(Object.keys(p).sort(), POSE_KEYS);
  for (const k of ['x', 'z', 'vx', 'vz', 'stateTime', 'blendAlpha']) assert.ok(Number.isFinite(p[k]), `${k} finite`);
  assert.equal(p.y, priors.gameplayPlaneY);
  assert.ok(p.facing === 1 || p.facing === -1, 'facing ±1');
  assert.ok(STATES.has(p.state) && STATES.has(p.prevState), `known states ${p.prevState} -> ${p.state}`);
  assert.ok(p.stateTime >= 0 && p.blendAlpha >= 0 && p.blendAlpha <= 1, 'stateTime / blendAlpha range');
  assert.equal(typeof p.grounded, 'boolean');
  assert.equal(typeof p.crouching, 'boolean');
  assert.ok(p.ledgeId === null || LEDGE_IDS.has(p.ledgeId), `ledgeId ${p.ledgeId}`);
  assert.ok(ROOM_IDS.has(p.roomId), `roomId ${p.roomId}`);
  assert.deepEqual(Object.keys(p.ikTargets).sort(), IK_KEYS);
  for (const t of Object.values(p.ikTargets)) {
    assert.ok([t.x, t.y, t.z].every(Number.isFinite) && t.weight >= 0 && t.weight <= 1, 'ik target');
  }
  assert.ok(Array.isArray(p.events));
  const b = player.getBox(scratchBox);
  assert.ok(world.hasHeadroom(b.x, b.z, b.width, b.height, dyn), `Prince overlaps a solid: ${fmt(p)}`);
}

// ───────────────────────────── world harness ─────────────────────────────

// Canonical 120 Hz tick order (T6 plan §0), driven through the real fixed-timestep loop.
function createWorld({ spawn, recorder, replayer, world = priors } = {}) {
  const input = createInputManager({ target: null });
  const room = createRoomSim(world);
  const player = createPlayerSim(world);
  if (spawn) player.reset(spawn);
  const box = {};
  const events = [];
  const trace = [];
  const w = { input, room, player, events, trace, pose: player.getPose(), roomTick: null, ticks: 0 };

  w.loop = createGameLoop({
    fixedDt: DT,
    onStep(dt, tick) {
      const simTime = tick * dt;
      if (replayer) replayer.applyTick(tick, input);
      input.beginTick(simTime);
      if (recorder) recorder.record(tick, input.snapshot());
      const prevX = w.pose.x, prevZ = w.pose.z, prevState = w.pose.state;
      const dyn = room.getDynamicSolidOverrides();
      const pose = player.step(dt, input, dyn, simTime);
      const roomTick = room.step(dt, player.getBox(box));
      player.resolveContacts(dyn);
      if (roomTick.events.length) pose.events.push(...roomTick.events);
      if (roomTick.dead && pose.state !== 'DEAD') player.kill();
      checkPose(pose, player, dyn, world);
      if (LEDGE_STATES.has(prevState) && LEDGE_STATES.has(pose.state)) {
        close(pose.vx, (pose.x - prevX) / dt, 1e-9, `ledge vx = Δx/dt: ${fmt(pose)}`);
        close(pose.vz, (pose.z - prevZ) / dt, 1e-9, `ledge vz = Δz/dt: ${fmt(pose)}`);
      }
      for (const name of pose.events) {
        assert.ok(EVENT_NAMES.has(name), `unknown event ${name}`);
        events.push({ tick, name });
      }
      trace.push([pose.x, pose.z, pose.vx, pose.vz, pose.state, pose.roomId]);
      w.pose = pose; w.roomTick = roomTick; w.ticks = tick + 1;
    },
  });

  w.dyn = room.getDynamicSolidOverrides();
  w.it = (id) => room.getInteractableStates().get(id);
  w.hold = (...held) => { for (const a of ACTIONS) input.setAction(a, held.includes(a)); return w; };
  w.tick = (n = 1) => { for (let i = 0; i < n; i++) w.loop.stepOnce(); return w.pose; };
  w.until = (pred, maxTicks, what) => {
    for (let i = 0; i <= maxTicks; i++) {
      if (pred(w.pose)) return w.pose;
      w.loop.stepOnce();
    }
    return assert.fail(`timed out after ${maxTicks} ticks waiting for ${what}: ${fmt(w.pose)}`);
  };
  // Press `action` for exactly one tick (on top of `alsoHeld`), then keep holding only `alsoHeld`.
  w.tap = (action, ...alsoHeld) => { w.hold(action, ...alsoHeld); w.tick(); w.hold(...alsoHeld); return w.pose; };
  w.mark = () => events.length;
  w.eventsSince = (mark) => events.slice(mark).map((e) => e.name);
  return w;
}

// Drops both loose tiles via room_sim alone (a synthetic box over both triggers), opening the full chasm.
function dropBothTiles(w) {
  const a = interactable('loose_tile_01').triggerBounds;
  const b = interactable('loose_tile_02').triggerBounds;
  const box = { x: 0.5 * (a.min[0] + b.max[0]), z: a.min[2], width: b.max[0] - a.min[0], height: a.max[2] - a.min[2] };
  for (let i = 0; i < 240; i++) w.room.step(DT, box);
  assert.equal(w.it('loose_tile_01').state, 'BROKEN');
  assert.equal(w.it('loose_tile_02').state, 'BROKEN');
}

// From spawn: run into the r0_terrace wall, then a standing jump into LEDGE_HANG.
function hangOnTerrace(w) {
  const terrace = solid('r0_terrace');
  w.hold('right');
  w.until((p) => p.state === 'IDLE' && p.x > terrace.min[0] - 1, 600, 'bump into the terrace wall');
  close(w.pose.x, terrace.min[0] - HW, 1e-9, 'stopped flush against the terrace');
  w.hold();
  w.tap('jump');
  assert.equal(w.pose.state, 'JUMP_STANDING');
  assert.equal(w.pose.vx, 0, 'vertical standing jump');
  w.until((p) => p.state === 'LEDGE_HANG', 120, 'LEDGE_HANG on the terrace');
}

// Short running jump from r2_floor_left that falls short of the far floor and catches its lip.
function hangOnChasmFar(w) {
  dropBothTiles(w);
  w.hold('right');
  w.until((p) => p.x >= solid('r2_floor_left').max[0] - 1.0, 300, 'early take-off point');
  assert.equal(w.pose.state, 'RUN_LOOP');
  w.tap('jump');
  assert.equal(w.pose.state, 'JUMP_RUNNING');
  w.until((p) => p.state === 'LEDGE_HANG', 200, 'LEDGE_HANG on ledge_r2_chasm_far');
}

// ───────────────────────────── room_sim API ─────────────────────────────

describe('room_sim API', () => {
  test('dynamic overrides cover every interactable solid, mirror authored collidable, and are reused', () => {
    const room = createRoomSim(priors);
    const dyn = room.getDynamicSolidOverrides();
    const ids = priors.interactables.filter((i) => i.solidId).map((i) => i.solidId).sort();
    assert.deepEqual(Object.keys(dyn).sort(), ids);
    for (const id of ids) assert.deepEqual(dyn[id], { dx: 0, dz: 0, collidable: solid(id).collidable }, id);
    assert.equal(room.getDynamicSolidOverrides(), dyn, 'same object every call');
    const r1 = room.step(DT, null);
    assert.equal(room.step(DT, null), r1, 'step result object reused');
    assert.deepEqual(r1, { events: [], dead: false, levelComplete: false });
    assert.equal(room.getInteractableStates().get('gate_01').state, 'CLOSED');
    const pit = room.getInteractableStates().get('loose_tile_01').pitFloorZ;
    assert.equal(pit, solid('r2_pit_floor').max[2], 'loose tile lands on r2_pit_floor');
  });
});

// ───────────────────────────── Room 0 ─────────────────────────────

describe('Room 0 — room_01_entry', () => {
  const terrace = solid('r0_terrace');
  const lipL = ledge('ledge_r0_terrace_left');
  const lipR = ledge('ledge_r0_terrace_right');
  const top = terrace.max[2];

  test('spawn pose honours the PlayerPose contract', () => {
    const w = createWorld();
    const p = w.pose;
    checkPose(p, w.player, w.dyn);
    assert.deepEqual([p.x, p.z, p.facing, p.state, p.roomId], [priors.spawn.x, priors.spawn.z, priors.spawn.facing, 'IDLE', priors.spawn.roomId]);
    assert.deepEqual(w.player.getBox(), { x: p.x, z: p.z, width: W, height: STAND });
  });

  test('careful steps advance 0.45 m each and stop at the r0_terrace right edge without falling', () => {
    const w = createWorld({ spawn: { x: terrace.min[0] + 2.0, z: top, facing: 1 } });
    const x0 = w.pose.x;
    const m = w.mark();
    w.hold('careful', 'right');
    w.until((p) => p.state === 'STEP', 2, 'STEP');
    w.until((p) => p.state !== 'STEP', 40, 'first step to finish');
    close(w.pose.x - x0, PLAYER_CONFIG.stepDistance, 1e-9, 'one careful step');
    for (let i = 0; i < 480; i++) {
      w.tick();
      assert.ok(w.pose.grounded && w.pose.z === top && w.pose.state !== 'FALL', `stays on the terrace: ${fmt(w.pose)}`);
    }
    assert.equal(w.pose.state, 'IDLE');
    const edgeX = terrace.max[0] - HW;
    assert.ok(w.pose.x <= edgeX + 1e-9 && w.pose.x >= edgeX - 0.02, `toes at the edge: x=${w.pose.x}`);
    assert.ok(w.eventsSince(m).filter((e) => e === 'footstep').length >= 3, 'a footstep per step');
  });

  test('standing jump grabs ledge_r0_terrace_left with both IK hands on the stone lip', () => {
    const w = createWorld();
    const m = w.mark();
    hangOnTerrace(w);
    const p = w.pose;
    assert.equal(p.ledgeId, 'ledge_r0_terrace_left');
    assert.equal(p.facing, -lipL.normalX);
    const { lHand, rHand, lFoot } = p.ikTargets;
    assert.deepEqual([lHand.x, lHand.y, lHand.z, lHand.weight], [lipL.x, 0.18, lipL.z, 1]);
    assert.deepEqual([rHand.x, rHand.y, rHand.z, rHand.weight], [lipL.x, -0.18, lipL.z, 1]);
    assert.equal(lFoot.weight, 0);
    close(p.x, lipL.x + lipL.normalX * PLAYER_CONFIG.hangWallOffset, 1e-9, 'hang x');
    close(p.z, lipL.z - PLAYER_CONFIG.hangFeetOffset, 1e-9, 'hang z');
    const ev = w.eventsSince(m);
    assert.ok(ev.includes('jump') && ev.includes('ledge_grab'), ev.join());
  });

  test('a hang is released into FALL when the ledge solid stops being collidable', () => {
    const w = createWorld();
    hangOnTerrace(w);
    const gone = { ...w.dyn, r0_terrace: { dx: 0, dz: 0, collidable: false } };
    w.input.beginTick(w.ticks * DT);
    const p = w.player.step(DT, w.input, gone, w.ticks * DT);
    assert.equal(p.state, 'FALL');
    assert.equal(p.ledgeId, null);
    assert.equal(p.ikTargets.lHand.weight, 0);
  });

  test('down drops off the ledge (LEDGE_DROP → FALL → LAND_SOFT) without re-grabbing', () => {
    const w = createWorld();
    hangOnTerrace(w);
    const m = w.mark();
    w.tap('down');
    assert.equal(w.pose.state, 'LEDGE_DROP');
    assert.equal(w.pose.ledgeId, null);
    w.until((p) => p.state === 'FALL', 30, 'FALL');
    w.until((p) => p.grounded, 120, 'landing');
    assert.equal(w.pose.state, 'LAND_SOFT');
    assert.equal(w.pose.z, 0);
    w.until((p) => p.state === 'IDLE', 30, 'IDLE');
    const ev = w.eventsSince(m);
    assert.ok(ev.includes('land_soft') && !ev.includes('ledge_grab'), ev.join());
  });

  test('re-grab and up climbs onto r0_terrace (LEDGE_CLIMB_UP), up held afterwards never jumps', () => {
    const w = createWorld();
    hangOnTerrace(w);
    w.tap('down');
    w.until((p) => p.state === 'IDLE', 120, 'IDLE after drop');
    w.tap('jump');
    w.until((p) => p.state === 'LEDGE_HANG', 120, 're-grab');
    const m = w.mark();
    w.hold('up');
    w.tick();
    assert.equal(w.pose.state, 'LEDGE_CLIMB_UP');
    assert.ok(w.eventsSince(m).includes('ledge_climb'));
    let minHand = 1;
    w.until((p) => { minHand = Math.min(minHand, p.ikTargets.lHand.weight); return p.state !== 'LEDGE_CLIMB_UP'; }, 80, 'climb end');
    assert.equal(w.pose.state, 'IDLE');
    assert.equal(w.pose.z, top);
    assert.equal(w.pose.grounded, true);
    assert.equal(w.pose.ledgeId, null);
    close(w.pose.x, lipL.x - lipL.normalX * PLAYER_CONFIG.mantleInset, 1e-9, 'mantled onto the terrace');
    assert.ok(minHand < 0.2, 'hand IK fades out during the mantle');
    w.tick(30);
    assert.equal(w.pose.state, 'IDLE', 'held up does not trigger a jump');
  });

  test('climb up and down: both wrists stay on the lip while hand IK is at full weight (live pose through the anim graph)', () => {
    const skeleton = createHumanoidSkeleton();
    const clips = createProceduralPopClips(skeleton);
    const wrists = [['lHand', 'hand_l'], ['rHand', 'hand_r']].map(([k, b]) => [k, skeleton.bones.findIndex((x) => x.name === b) * 3]);
    // Settles `w` (and a fresh graph's cross-fade) for 30 ticks, then holds `held` until `state` is over,
    // checking every full-weight hand-IK tick; returns how many were checked.
    function wristsOnLip(w, state, ...held) {
      const graph = createAnimGraph({ skeleton, clips, ikChains: HUMANOID_IK_CHAINS });
      const joints = graph.getWorldBonePositions();
      for (let i = 0; i < 30; i++) graph.evaluate(w.tick());
      w.hold(...held);
      let fullWeight = 0;
      for (let i = 0; i < 80 && (i === 0 || w.pose.state === state); i++) {
        const p = w.tick();
        graph.evaluate(p);
        if (p.state !== state || p.ikTargets.lHand.weight < 1) continue;
        for (const [k, j] of wrists) {
          const t = p.ikTargets[k];
          const gap = Math.hypot(joints[j] - t.x, joints[j + 1] - t.y, joints[j + 2] - t.z);
          assert.ok(gap < 0.01, `${state} ${k} wrist ${(gap * 100).toFixed(1)} cm off the lip at t=${p.stateTime.toFixed(3)} s with hand IK at 1`);
        }
        fullWeight++;
      }
      return fullWeight;
    }

    const up = createWorld();
    hangOnTerrace(up);
    const upTicks = wristsOnLip(up, 'LEDGE_CLIMB_UP', 'up', 'right');
    assert.ok(upTicks >= 20, `${upTicks} full-weight climb-up ticks checked`);
    assert.equal(up.pose.z, top, 'mantled onto the terrace');

    const down = createWorld({ spawn: { x: terrace.max[0] - 0.4, z: top, facing: 1 } });
    const downTicks = wristsOnLip(down, 'CLIMB_DOWN', 'down', 'careful');
    assert.ok(downTicks >= 12, `${downTicks} full-weight climb-down ticks checked`);
    assert.equal(down.pose.state, 'LEDGE_HANG', 'lowered into the hang');
    assert.equal(down.pose.ledgeId, lipR.id);
  });

  test('running off r0_terrace drops 2.0 m into LAND_SOFT and carries on into room_02_gate', () => {
    const w = createWorld({ spawn: { x: lipL.x - lipL.normalX * PLAYER_CONFIG.mantleInset, z: top, facing: 1 } });
    const m = w.mark();
    w.hold('right');
    w.until((p) => p.state === 'FALL', 300, 'walk off the right edge');
    assert.ok(w.pose.x - HW > terrace.max[0] - 1e-9);
    w.until((p) => p.grounded, 120, 'landing');
    assert.equal(w.pose.state, 'LAND_SOFT');
    assert.equal(w.pose.z, 0);
    w.until((p) => p.roomId === 'room_02_gate', 300, 'cross X = 12');
    assert.ok(w.pose.x >= priors.getRoomById('room_02_gate').bounds.min[0]);
    const ev = w.eventsSince(m);
    assert.ok(ev.includes('land_soft') && !ev.includes('land_hard'), ev.join());
  });

  test('coyote jump just after running off an edge becomes a running jump', () => {
    const w = createWorld({ spawn: { x: lipL.x + 1.0, z: top, facing: 1 } });
    w.hold('right');
    w.until((p) => p.state === 'FALL', 300, 'walk off');
    w.tap('jump', 'right');
    assert.equal(w.pose.state, 'JUMP_RUNNING');
  });

  test('standing jump off the terrace top lands hard (> 2.5 m) with a non-cancellable recovery', () => {
    const w = createWorld({ spawn: { x: terrace.max[0] - 0.6, z: top, facing: 1 } });
    const m = w.mark();
    w.tap('jump', 'right');
    assert.equal(w.pose.state, 'JUMP_STANDING');
    close(w.pose.vx, PLAYER_CONFIG.jumpStandVx, 1e-12, 'forward standing jump');
    w.hold();
    w.until((p) => p.grounded, 200, 'landing');
    assert.equal(w.pose.state, 'LAND_HARD');
    assert.equal(w.pose.vx, 0);
    w.tap('jump');
    assert.equal(w.pose.state, 'LAND_HARD', 'jump cannot cancel a hard landing');
    w.until((p) => p.state === 'IDLE', 60, 'recovery');
    assert.ok(w.eventsSince(m).includes('land_hard'));
  });

  test('down + careful at the terrace edge climbs down into LEDGE_HANG; a held down does not let go', () => {
    const w = createWorld({ spawn: { x: terrace.max[0] - HW, z: top, facing: 1 } });
    w.hold('down', 'careful');
    w.tick();
    assert.equal(w.pose.state, 'CLIMB_DOWN');
    assert.equal(w.pose.ledgeId, 'ledge_r0_terrace_right');
    w.until((p) => p.state === 'LEDGE_HANG', 60, 'LEDGE_HANG');
    assert.equal(w.pose.facing, -lipR.normalX);
    close(w.pose.x, lipR.x + lipR.normalX * PLAYER_CONFIG.hangWallOffset, 1e-9, 'hang x');
    w.tick(30);
    assert.equal(w.pose.state, 'LEDGE_HANG', 'still hanging with down held');
    w.hold();
    w.tick();
    w.tap('down');
    assert.equal(w.pose.state, 'LEDGE_DROP');
    w.until((p) => p.state === 'IDLE', 120, 'landed below');
    assert.equal(w.pose.z, 0);
  });

  // Every ledge→ledge tick is also checked against Δp / dt by the world harness.
  test('scripted ledge moves publish their real velocity: climb-up rises, climb-down lowers', () => {
    const w = createWorld();
    hangOnTerrace(w);
    const extremes = (state, maxTicks) => {
      const e = { minVx: 0, maxVx: 0, minVz: 0, maxVz: 0 };
      w.until((p) => {
        if (p.state !== state) return true;
        e.minVx = Math.min(e.minVx, p.vx); e.maxVx = Math.max(e.maxVx, p.vx);
        e.minVz = Math.min(e.minVz, p.vz); e.maxVz = Math.max(e.maxVz, p.vz);
        return false;
      }, maxTicks, `${state} to finish`);
      return e;
    };
    w.hold('up');
    w.tick();
    assert.equal(w.pose.state, 'LEDGE_CLIMB_UP');
    assert.equal(w.pose.crouching, false, 'nothing overhead: climbs standing');
    const up = extremes('LEDGE_CLIMB_UP', 80);
    assert.ok(up.maxVz > 3 && up.minVz >= 0, `climb-up rises: vz in [${up.minVz}, ${up.maxVz}]`);
    assert.ok(up.maxVx > 1 && up.minVx >= 0, `mantle moves onto the terrace: vx in [${up.minVx}, ${up.maxVx}]`);
    assert.equal(w.pose.state, 'IDLE');
    assert.deepEqual([w.pose.vx, w.pose.vz], [0, 0], 'at rest on the terrace');

    w.hold('down', 'careful');
    w.tick();
    assert.equal(w.pose.state, 'CLIMB_DOWN');
    const down = extremes('CLIMB_DOWN', 60);
    assert.ok(down.minVz < -3 && down.maxVz <= 0, `climb-down lowers: vz in [${down.minVz}, ${down.maxVz}]`);
    assert.ok(down.minVx < -1 && down.maxVx <= 0, `slides back over the lip: vx in [${down.minVx}, ${down.maxVx}]`);
    assert.equal(w.pose.state, 'LEDGE_HANG');
    w.tick();
    assert.deepEqual([w.pose.vx, w.pose.vz], [0, 0], 'hanging still');

    // Killed mid-climb, the body drops instead of carrying the scripted rise into DEAD.
    const k = createWorld();
    hangOnTerrace(k);
    k.hold('up');
    k.tick(10);
    assert.ok(k.pose.state === 'LEDGE_CLIMB_UP' && k.pose.vz > 0);
    k.player.kill();
    const z0 = k.pose.z;
    k.tick();
    assert.ok(k.pose.z <= z0, `dead body does not rise: ${fmt(k.pose)}`);
  });

  test('a crouch-only mantle under a low soffit climbs crouched, with headroom on every tick', () => {
    // Fixture: a soffit from the terrace lip inwards, 1.25 m above the platform (crouch fits, standing does not).
    const json = JSON.parse(PRIORS_JSON);
    json.solids.push({ id: 'fx_soffit', roomId: lipL.roomId, min: [lipL.x, -2.5, top + 1.25],
      max: [lipL.x + 1.5, 2.5, top + 1.5], material: 'stone_wall', collidable: true, cutaway: false });
    const world = createWorldPriors(json);
    const w = createWorld({ world });
    hangOnTerrace(w);
    w.hold('up');
    w.tick();
    assert.equal(w.pose.state, 'LEDGE_CLIMB_UP');
    let climbTicks = 0;
    w.until((p) => {
      if (p.state !== 'LEDGE_CLIMB_UP') return true;
      const b = w.player.getBox();
      assert.ok(p.crouching && b.height === CROUCH, `crouch height chosen before moving under the soffit: ${fmt(p)}`);
      assert.ok(world.hasHeadroom(b.x, b.z, b.width, b.height, w.dyn), `climb clips the soffit: ${fmt(p)}`);
      climbTicks++;
      return false;
    }, 80, 'climb end');
    assert.ok(climbTicks > 40, `${climbTicks} climb ticks checked`);
    assert.equal(w.pose.state, 'CROUCH');
    assert.equal(w.pose.z, top);
    close(w.pose.x, lipL.x - lipL.normalX * PLAYER_CONFIG.mantleInset, 1e-9, 'mantled under the soffit');
  });
});

// ───────────────────────────── Room 1 ─────────────────────────────

describe('Room 1 — room_02_gate', () => {
  const plate = interactable('plate_01');
  const gate = interactable('gate_01');
  const lintel = solid('r1_crouch_lintel');
  const door = solid('r1_gate_door');
  const roomStart = priors.getRoomById('room_02_gate').bounds.min[0];
  const plateX = 0.5 * (plate.triggerBounds.min[0] + plate.triggerBounds.max[0]);

  test('stepping on plate_01 emits plate_press once and lifts r1_gate_door to liftHeight', () => {
    const w = createWorld({ spawn: { x: roomStart + 1.0, z: 0, facing: 1 } });
    const m = w.mark();
    w.hold('right');
    w.until(() => w.it('plate_01').pressed, 300, 'plate press');
    w.hold();
    w.until(() => w.it('gate_01').state === 'OPEN_HOLD', 300, 'gate fully open');
    assert.equal(w.it('plate_01').pressed, true, 'stopped on the plate');
    assert.equal(w.dyn.r1_gate_door.dz, gate.liftHeight);
    assert.equal(w.dyn.r1_plate_slab.dz, -0.035);
    w.tick(120);
    const ev = w.eventsSince(m);
    assert.equal(ev.filter((e) => e === 'plate_press').length, 1);
    assert.equal(ev.filter((e) => e === 'gate_open').length, 1);
    close(w.it('gate_01').holdTimer, gate.holdDuration, DT + 1e-9, 'held plate keeps the hold timer topped up');
  });

  test('lintel blocks standing, forces a crouch-walk, then a sprint through the open gate into room_03_chasm', () => {
    const w = createWorld({ spawn: { x: roomStart + 1.0, z: 0, facing: 1 } });
    const m = w.mark();
    w.hold('right');
    w.until((p) => p.state === 'IDLE' && p.x > lintel.min[0] - 1, 600, 'bump into the lintel');
    assert.ok(w.pose.x <= lintel.min[0] - HW + 1e-9, `standing stops at the lintel: ${w.pose.x}`);
    assert.ok(w.eventsSince(m).includes('plate_press'));
    w.tick(10);
    assert.equal(w.pose.state, 'IDLE', 'no run/idle flicker against the lintel');

    w.hold('down');
    w.tick();
    assert.equal(w.pose.state, 'CROUCH');
    assert.equal(w.player.getBox().height, CROUCH);
    w.hold('down', 'right');
    w.until((p) => p.x > 0.5 * (lintel.min[0] + lintel.max[0]), 200, 'crawl under the lintel');
    assert.equal(w.pose.state, 'CROUCH_WALK');
    w.hold('right');                         // release down under the lintel
    w.tick(5);
    assert.equal(w.pose.crouching, true, 'no headroom: stays crouched');
    assert.equal(w.pose.state, 'CROUCH_WALK');
    assert.equal(priors.hasHeadroom(w.pose.x, w.pose.z, W, STAND, w.dyn), false);

    w.until((p) => !p.crouching, 300, 'stand up past the lintel');
    assert.ok(w.pose.x >= lintel.max[0] + HW - 1e-3, `stood up only once clear: ${w.pose.x}`);
    w.until((p) => p.roomId === 'room_03_chasm', 600, 'sprint through the gate');
    const ev = w.eventsSince(m);
    assert.ok(!ev.includes('gate_close'), 'reached room 3 before the hold timer expired');
    assert.ok(w.it('gate_01').holdTimer > 0);
    assert.ok(w.pose.x > door.max[0] + HW);
  });

  test('waiting out the hold emits gate_close then gate_slam with the door back at dz = 0', () => {
    const w = createWorld({ spawn: { x: plateX, z: 0, facing: 1 } });
    w.until(() => w.it('gate_01').state === 'OPEN_HOLD', 300, 'gate open');
    w.player.reset({ x: roomStart + 0.5, z: 0, facing: 1 }); // step off the plate
    const m = w.mark();
    w.until(() => w.it('gate_01').state === 'CLOSED', 1500, 'gate closed');
    const ev = w.eventsSince(m).filter((e) => e.startsWith('gate_'));
    assert.deepEqual(ev, ['gate_close', 'gate_slam']);
    assert.equal(w.dyn.r1_gate_door.dz, 0);
    assert.equal(w.dyn.r1_gate_door.collidable, true);
  });

  test('a closing gate forces a crouch, then ejects the Prince sideways with zero overlap', () => {
    const w = createWorld({ spawn: { x: plateX, z: 0, facing: 1 } });
    w.until(() => w.it('gate_01').state === 'OPEN_HOLD', 300, 'gate open');
    const underX = door.min[0] + 0.1;
    w.player.reset({ x: underX, z: 0, facing: 1 });
    w.until(() => w.it('gate_01').state === 'CLOSING', 1000, 'gate closing');
    w.until((p) => p.crouching, 300, 'forced crouch');
    assert.equal(w.pose.state, 'CROUCH');
    assert.equal(w.pose.x, underX, 'crouch first, before any ejection');
    w.until((p) => p.x !== underX, 300, 'ejection');
    close(w.pose.x, door.min[0] - HW - 1e-3, 1e-9, 'ejected to the nearer (left) face');
    assert.equal(w.pose.vx, 0);
    w.until(() => w.it('gate_01').state === 'CLOSED', 300, 'slam');
    const b = w.player.getBox();
    const hits = priors.querySolids(b.x - HW + 1e-4, b.z + 1e-4, b.x + HW - 1e-4, b.z + b.height - 1e-4, w.dyn);
    assert.equal(hits.length, 0);
    assert.equal(w.pose.grounded, true);
  });

  test('a gate closing on a waiting Prince is resolved before the tick is published', () => {
    const w = createWorld({ spawn: { x: plateX, z: 0, facing: 1 } });
    w.until(() => w.it('gate_01').state === 'OPEN_HOLD', 300, 'gate open');
    w.player.reset({ x: door.min[0] + 0.1, z: 0, facing: 1 });   // waiting under the door
    const doorBottom = () => door.min[2] + w.dyn.r1_gate_door.dz;
    w.until(() => doorBottom() < STAND, 1500, 'door below standing head height');
    assert.ok(w.pose.crouching && w.pose.state === 'CROUCH', `crouched in the tick the door passed ${STAND} m: ${fmt(w.pose)}`);
    w.until(() => doorBottom() < CROUCH, 300, 'door below crouching head height');
    close(w.pose.x, door.min[0] - HW - 1e-3, 1e-9, `ejected in the tick the door passed ${CROUCH} m`);
  });

  test('reversing in RUN_LOOP enters RUN_TURN with turn_skid, skids, then runs the other way', () => {
    const w = createWorld();
    w.hold('right');
    w.until((p) => p.state === 'RUN_LOOP', 60, 'RUN_LOOP');
    w.tick(10);
    const x0 = w.pose.x;
    const m = w.mark();
    w.hold('left');
    w.tick();
    assert.equal(w.pose.state, 'RUN_TURN');
    assert.equal(w.pose.facing, 1, 'still facing forward during the skid');
    assert.ok(w.eventsSince(m).includes('turn_skid'));
    w.until((p) => p.state !== 'RUN_TURN', 60, 'turn end');
    assert.equal(w.pose.facing, -1);
    assert.equal(w.pose.state, 'RUN_START');
    const skid = w.pose.x - x0;
    assert.ok(skid > 0.15 && skid < 0.32, `snappy skid ${skid}`);
    w.until((p) => p.state === 'RUN_LOOP', 60, 'running back');
    assert.equal(w.pose.vx, -PLAYER_CONFIG.runSpeed);
  });
});

// ───────────────────────────── Room 2 ─────────────────────────────

describe('Room 2 — room_03_chasm', () => {
  const floorL = solid('r2_floor_left');
  const floorR = solid('r2_floor_right');
  const tile1 = solid('r2_loose_tile_1');
  const farLip = ledge('ledge_r2_chasm_far');
  const spikes = interactable('spikes_01');

  test('loose_tile_01 rattles (still solid) for rattleDuration, then falls and breaks on r2_pit_floor', () => {
    const it = interactable('loose_tile_01');
    const w = createWorld({ spawn: { x: tile1.min[0] - 0.6, z: 0, facing: 1 } });
    const m = w.mark();
    w.hold('careful', 'right');
    w.until(() => w.it('loose_tile_01').state === 'RATTLING', 60, 'rattle');
    w.hold();
    assert.ok(w.eventsSince(m).includes('tile_rattle'));
    let rattleTicks = 0, shook = false;
    while (w.it('loose_tile_01').state === 'RATTLING') {
      assert.equal(w.dyn.r2_loose_tile_1.collidable, true);
      assert.equal(w.dyn.r2_loose_tile_1.dz, 0);
      shook ||= w.it('loose_tile_01').shakeZ < 0;
      w.tick();
      rattleTicks++;
    }
    close(rattleTicks * DT, it.rattleDuration, 2 * DT, 'rattle duration');
    assert.ok(shook, 'visual shake');
    assert.equal(w.it('loose_tile_01').state, 'FALLING');
    assert.equal(w.dyn.r2_loose_tile_1.collidable, false);
    assert.ok(w.eventsSince(m).includes('tile_fall'));
    let lastDz = 0, lastSpeed = 0, fallTicks = 0;
    for (;;) {
      w.tick();
      if (w.it('loose_tile_01').state !== 'FALLING') break; // final tick clamps onto the pit floor
      const dz = w.dyn.r2_loose_tile_1.dz;
      assert.ok(dz < lastDz && lastDz - dz > lastSpeed, 'accelerating fall');
      lastSpeed = lastDz - dz; lastDz = dz; fallTicks++;
    }
    assert.ok(fallTicks > 30, `fell over ${fallTicks} ticks`);
    assert.equal(w.it('loose_tile_01').state, 'BROKEN');
    assert.ok(w.eventsSince(m).includes('tile_break'));
    close(tile1.min[2] + w.dyn.r2_loose_tile_1.dz, solid('r2_pit_floor').max[2], 1e-12, 'rests on the pit floor');
    assert.equal(w.it('loose_tile_02').state, 'INTACT');

    assert.equal(w.pose.grounded, true, 'Prince still stands on r2_floor_left');
    const x0 = w.pose.x;
    w.hold('careful', 'right');
    w.tick(60);
    assert.equal(w.pose.x, x0, 'careful step refuses to walk onto the fallen tile');
    assert.equal(w.pose.state, 'IDLE');
  });

  test('running jump clears the full 3.8 m chasm once both loose tiles have fallen', () => {
    const w = createWorld({ spawn: { x: floorL.min[0] + 0.3, z: 0, facing: 1 } });
    dropBothTiles(w);
    close(floorR.min[0] - floorL.max[0], 3.8, 1e-9, 'chasm width');
    const m = w.mark();
    w.hold('right');
    w.until((p) => p.x >= floorL.max[0] - 0.2, 300, 'take-off point');
    w.tap('jump', 'right');
    assert.equal(w.pose.state, 'JUMP_RUNNING');
    w.until((p) => p.grounded, 200, 'landing');
    assert.ok(w.pose.x >= floorR.min[0], `landed on r2_floor_right: ${w.pose.x}`);
    assert.equal(w.pose.z, 0);
    assert.equal(w.pose.state, 'LAND_SOFT');
    assert.ok(!w.eventsSince(m).includes('ledge_grab'), 'clean landing, no ledge catch');
  });

  test('a short running jump catches ledge_r2_chasm_far above the spikes and climbs out', () => {
    const w = createWorld({ spawn: { x: floorL.min[0] + 0.3, z: 0, facing: 1 } });
    hangOnChasmFar(w);
    const p = w.pose;
    assert.equal(p.ledgeId, 'ledge_r2_chasm_far');
    const { lHand, rHand } = p.ikTargets;
    assert.deepEqual([lHand.x, lHand.y, lHand.z, lHand.weight], [farLip.x, 0.18, farLip.z, 1]);
    assert.deepEqual([rHand.x, rHand.y, rHand.z, rHand.weight], [farLip.x, -0.18, farLip.z, 1]);
    assert.ok(p.z > spikes.triggerBounds.max[2], `feet clear of spikes: z=${p.z}`);
    w.hold('up');
    w.until((q) => q.state === 'IDLE', 120, 'climb out');
    w.hold();
    assert.equal(w.pose.z, 0);
    assert.equal(w.pose.grounded, true);
    close(w.pose.x, farLip.x - farLip.normalX * PLAYER_CONFIG.mantleInset, 1e-9, 'on r2_floor_right');
  });

  test('reaching exit_01 emits level_complete exactly once', () => {
    const w = createWorld({ spawn: { x: floorR.min[0] + 0.5, z: 0, facing: 1 } });
    const m = w.mark();
    w.hold('right');
    w.until(() => w.roomTick?.levelComplete, 300, 'level_complete');
    w.tick(60);
    assert.equal(w.eventsSince(m).filter((e) => e === 'level_complete').length, 1);
  });

  test('dropping into the pit spikes kills the Prince and reset() restores both sims', () => {
    const w = createWorld({ spawn: { x: floorL.min[0] + 0.3, z: 0, facing: 1 } });
    hangOnChasmFar(w);
    const m = w.mark();
    w.tap('down');
    w.until((p) => p.state === 'DEAD', 120, 'death');
    assert.ok(w.eventsSince(m).includes('player_died'));
    assert.equal(w.roomTick.dead, true);
    w.until((p) => p.grounded, 120, 'body settles');
    assert.equal(w.pose.z, solid('r2_pit_floor').max[2]);
    w.tick(30);
    assert.equal(w.pose.state, 'DEAD');
    assert.equal(w.eventsSince(m).filter((e) => e === 'player_died').length, 1);

    w.player.reset();
    w.room.reset();
    const p = w.pose;
    assert.deepEqual([p.x, p.z, p.state, p.roomId, p.ledgeId], [priors.spawn.x, priors.spawn.z, 'IDLE', priors.spawn.roomId, null]);
    for (const id of ['r2_loose_tile_1', 'r2_loose_tile_2', 'r1_gate_door']) {
      assert.deepEqual(w.dyn[id], { dx: 0, dz: 0, collidable: true }, id);
    }
    assert.equal(w.it('loose_tile_01').state, 'INTACT');
    assert.equal(w.it('gate_01').state, 'CLOSED');
    w.tick();
    assert.equal(w.roomTick.dead, false);
    assert.equal(w.pose.state, 'IDLE');
  });
});

// ───────────────────────────── Responsive controls (V3) ─────────────────────────────

describe('Responsive modern controls', () => {
  const terrace = solid('r0_terrace');
  const top = terrace.max[2];
  const lipL = ledge('ledge_r0_terrace_left');
  const lintel = solid('r1_crouch_lintel');
  const tile1 = solid('r2_loose_tile_1');
  const nearLip = ledge('ledge_r2_chasm_near');
  const C = PLAYER_CONFIG;
  const maxZ = (w) => Math.max(...w.trace.map((t) => t[1]));

  test('a run moves on its very first tick and reaches full speed within 0.10 s', () => {
    const w = createWorld();
    const x0 = w.pose.x;
    w.hold('right');
    w.tick();
    assert.equal(w.pose.state, 'RUN_START');
    close(w.pose.vx, C.runStartMinVx, 1e-12, 'tick-1 speed');
    assert.ok(w.pose.x > x0, `moved on tick 1: ${fmt(w.pose)}`);
    w.until((p) => p.state === 'RUN_LOOP', 11, 'RUN_LOOP');
    assert.ok(w.ticks <= 12, `${w.ticks} ticks to RUN_LOOP`);
    assert.equal(w.pose.vx, C.runSpeed);
  });

  test('RUN_TURN cancels into a turnaround jump; RUN_STOP takes run / jump input on the next tick', () => {
    const toRunLoop = () => { const w = createWorld(); w.hold('right'); w.until((p) => p.state === 'RUN_LOOP', 60, 'RUN_LOOP'); return w; };
    const t = toRunLoop();
    t.hold('left');
    t.tick(3);
    assert.equal(t.pose.state, 'RUN_TURN');
    assert.ok(t.pose.vx > 0, 'still skidding forward');
    t.tap('jump', 'left');
    assert.equal(t.pose.state, 'JUMP_STANDING', 'skid cancelled by jump');
    assert.equal(t.pose.facing, -1, 'jumps the new way');
    close(t.pose.vx, -C.jumpStandVx, 1e-12);

    const s = toRunLoop();
    s.hold();
    s.tick();
    assert.equal(s.pose.state, 'RUN_STOP');
    s.hold('right');
    s.tick();
    assert.equal(s.pose.state, 'RUN_LOOP', 'forward resumes the run at once');
    assert.equal(s.pose.vx, C.runSpeed);
    s.hold();
    s.tick();
    assert.equal(s.pose.state, 'RUN_STOP');
    s.tap('jump');
    assert.equal(s.pose.state, 'JUMP_RUNNING', 'a jump out of a fast stop keeps the run');
    const r = toRunLoop();
    r.hold();
    r.tick();
    r.hold('left');
    r.tick();
    assert.equal(r.pose.state, 'RUN_TURN', 'reversing out of a fast stop skids');
  });

  test('RUN_TURN is a 0.10–0.14 s brake-skid that a jump, a crouch or a crouch-walk cancels on its first tick', () => {
    const toRunLoop = () => { const w = createWorld(); w.hold('right'); w.until((p) => p.state === 'RUN_LOOP', 60, 'RUN_LOOP'); return w; };
    const w = toRunLoop();
    const m = w.mark();
    w.hold('left');
    w.tick();
    assert.equal(w.pose.state, 'RUN_TURN');
    assert.ok(w.eventsSince(m).includes('turn_skid'));
    let ticks = 0;
    while (w.pose.state === 'RUN_TURN') { ticks++; w.tick(); }
    assert.ok(ticks * DT >= 0.10 && ticks * DT <= 0.14, `skid shown for ${ticks * DT} s`);
    assert.deepEqual([w.pose.state, w.pose.facing], ['RUN_START', -1]);
    for (const [held, state, facing] of [[['jump', 'left'], 'JUMP_STANDING', -1], [['down'], 'CROUCH', 1], [['down', 'left'], 'CROUCH_WALK', -1]]) {
      const c = toRunLoop();
      c.hold('left');
      c.tick();
      assert.equal(c.pose.state, 'RUN_TURN');
      c.hold(...held);
      c.tick();
      assert.deepEqual([c.pose.state, c.pose.facing], [state, facing], `${held.join(' + ')} cancels the skid on its first tick`);
    }
  });

  test('standing turns have no input lag: left runs, left + jump jumps, a tap toward a wall turns in place, all on tick 1', () => {
    const w = createWorld();
    const x0 = w.pose.x;
    assert.deepEqual([w.pose.state, w.pose.facing], ['IDLE', 1]);
    w.hold('left');
    w.tick();
    assert.deepEqual([w.pose.state, w.pose.facing], ['RUN_START', -1]);
    assert.ok(w.pose.x < x0, `moved left on tick 1: ${fmt(w.pose)}`);
    const j = createWorld();
    j.hold('left', 'jump');
    j.tick();
    assert.deepEqual([j.pose.state, j.pose.facing], ['JUMP_STANDING', -1]);

    // Flush against r0_terrace's left face, facing away: right is blocked, so the Prince turns in place,
    // and the anim graph shows the flip as a pivot that starts from the pose on screen (no 180° snap).
    const flush = terrace.min[0] - HW;
    const b = createWorld({ spawn: { x: flush, z: 0, facing: -1 } });
    const skeleton = createHumanoidSkeleton();
    const graph = createAnimGraph({ skeleton, clips: createProceduralPopClips(skeleton), ikChains: HUMANOID_IK_CHAINS });
    b.tick();
    graph.evaluate(b.pose);
    const before = Float32Array.from(graph.getWorldBonePositions());
    b.tap('right');
    assert.deepEqual([b.pose.state, b.pose.facing], ['IDLE', 1]);
    close(b.pose.x, flush, 1e-12, 'no step into the wall');
    graph.evaluate(b.pose);
    const after = graph.getWorldBonePositions();
    let jump = 0;
    for (let i = 0; i < after.length; i += 3) jump = Math.max(jump, Math.hypot(after[i] - before[i], after[i + 1] - before[i + 1], after[i + 2] - before[i + 2]));
    assert.ok(jump < 0.02, `pivot starts from the shown pose (moved ${jump} m)`);
  });

  // Regression (P3_3R·a1): a standing jump that turns toward the terrace starts a pivot; it must end on the
  // grab, or it turns the world-space hand targets about the Prince (59 cm off the lip on tick 1).
  test('a turning standing jump grabs the terrace lip with both hands exactly on their targets from the first LEDGE_GRAB tick', () => {
    const skeleton = createHumanoidSkeleton();
    const clips = createProceduralPopClips(skeleton);
    const hands = [['lHand', 'hand_l'], ['rHand', 'hand_r']].map(([k, b]) => [k, skeleton.bones.findIndex((x) => x.name === b) * 3]);
    const grab = (facing) => {
      const w = createWorld({ spawn: { x: terrace.min[0] - 0.3, z: 0, facing } });
      const graph = createAnimGraph({ skeleton, clips, ikChains: HUMANOID_IK_CHAINS });
      const joints = graph.getWorldBonePositions();
      for (let i = 0; i < 30; i++) graph.evaluate(w.tick());
      w.hold('right', 'jump');
      for (let i = 0; i < 120 && w.pose.state !== 'LEDGE_GRAB'; i++) graph.evaluate(w.tick());
      const p = w.pose;
      assert.equal(p.state, 'LEDGE_GRAB', `facing ${facing}: grabbed the terrace`);
      assert.equal(p.stateTime, 0, 'first grab tick');
      return hands.map(([k, j]) => {
        const t = p.ikTargets[k];
        assert.equal(t.weight, 1, `${k} at full weight`);
        return Math.hypot(joints[j] - t.x, joints[j + 1] - t.y, joints[j + 2] - t.z);
      });
    };
    const turned = grab(-1), straight = grab(1);
    for (const [i, [k]] of hands.entries()) {
      assert.ok(turned[i] < 1e-5, `${k} ${(turned[i] * 100).toFixed(1)} cm off the lip after turning toward it`);
      assert.ok(straight[i] < 1e-5, `${k} ${(straight[i] * 100).toFixed(1)} cm off the lip from a straight jump`);
    }
  });

  test('variable jump height: a tapped standing jump is a short hop; running jumps are never trimmed', () => {
    const standing = (holdTicks) => {
      const w = createWorld();
      w.hold('jump');
      w.tick(holdTicks);
      w.hold();
      w.until((p) => p.grounded, 200, 'landing');
      assert.equal(w.pose.state, 'LAND_SOFT');
      return maxZ(w);
    };
    const tap = standing(1), full = standing(60);
    assert.ok(tap > 0.55 && tap < 0.65, `short hop apex ${tap}`);
    assert.ok(full > 1.10 && full < 1.18, `full jump apex ${full}`);
    assert.ok(top + tap > C.hardLandDrop, 'a hop off the terrace still lands hard');

    const w = createWorld({ spawn: { x: 0.5, z: 0, facing: 1 } });
    w.hold('right');
    w.until((p) => p.state === 'RUN_LOOP', 30, 'RUN_LOOP');
    w.tap('jump', 'right');
    assert.equal(w.pose.state, 'JUMP_RUNNING');
    w.until((p) => p.grounded, 200, 'landing');
    close(maxZ(w), (C.jumpRunVz * C.jumpRunVz) / (2 * C.gravity), 0.01, 'tapped running jump keeps its full arc');
  });

  test('mid-air steering nudges a vertical jump either way without turning the Prince', () => {
    const x0 = 3.0;
    const landX = (dir) => {
      const w = createWorld({ spawn: { x: x0, z: 0, facing: 1 } });
      w.hold('jump');
      w.tick();
      assert.equal(w.pose.state, 'JUMP_STANDING');
      assert.equal(w.pose.vx, 0, 'vertical take-off');
      w.hold('jump', ...(dir ? [dir] : []));
      w.until((p) => { assert.equal(p.facing, 1, 'facing unchanged mid-air'); return p.grounded; }, 200, 'landing');
      return w.pose.x;
    };
    const xR = landX('right'), xL = landX('left');
    assert.ok(xR > x0 + 0.25 && xL < x0 - 0.25 && xR - xL > 0.5, `steered landings ${xL} .. ${xR}`);
    assert.equal(landX(null), x0, 'no input: no drift');
  });

  test('LAND_SOFT cancels on the tick after touchdown: a held run keeps full speed, a buffered jump fires', () => {
    const spawn = { x: terrace.max[0] - 1.5, z: top, facing: 1 };
    const w = createWorld({ spawn });
    w.hold('right');
    w.until((p) => p.state === 'FALL', 300, 'run off the terrace');
    w.until((p) => p.grounded, 120, 'landing');
    assert.equal(w.pose.state, 'LAND_SOFT');
    w.tick();
    assert.equal(w.pose.state, 'RUN_LOOP', 'no landing stop');
    assert.equal(w.pose.vx, C.runSpeed);

    const b = createWorld({ spawn });
    b.hold('right');
    b.until((p) => p.state === 'FALL', 300, 'run off the terrace');
    b.until((p) => p.z < 0.5, 120, 'near the floor');
    b.tap('jump', 'right');
    assert.equal(b.pose.state, 'FALL', 'too late for coyote: buffered');
    b.until((p) => p.grounded, 60, 'landing');
    assert.equal(b.pose.state, 'LAND_SOFT');
    b.tick();
    assert.equal(b.pose.state, 'JUMP_RUNNING', 'buffered jump fires on the next tick');
  });

  // Regression (V3R·a1): LAND_SOFT launched a buffered jump along the stale facing, so a running jump
  // air-steered back to the left (vx < 0, facing still +1) bounced off the floor to the right.
  test('a buffered landing jump after air-steering back launches along the held direction, never the stale facing', () => {
    const landingJump = (...held) => {
      const w = createWorld();
      w.hold('right');
      w.until((p) => p.state === 'RUN_LOOP', 120, 'full run');
      w.tap('jump', 'right');
      assert.equal(w.pose.state, 'JUMP_RUNNING');
      w.hold('left');
      w.until((p) => p.vz < 0 && p.z < 0.25, 200, 'descending near the floor');
      assert.ok(w.pose.vx < -C.runJumpMinSpeedFrac * C.runSpeed && w.pose.facing === 1, `air-steered back, facing kept: ${fmt(w.pose)}`);
      w.tap('jump', ...held);
      w.until((p) => p.grounded, 60, 'landing');
      assert.equal(w.pose.state, 'LAND_SOFT');
      w.tick();
      return w.pose;
    };
    for (const held of [['left'], []]) {
      const p = landingJump(...held);
      assert.equal(p.state, 'JUMP_RUNNING', `holding [${held}]`);
      assert.equal(p.facing, -1, `holding [${held}]: turned to the signed velocity`);
      assert.equal(p.vx, -C.jumpRunVx, `holding [${held}]: launched left`);
    }
    const against = landingJump('right');
    assert.equal(against.state, 'JUMP_STANDING', 'input against the momentum: a standing jump');
    assert.ok(against.facing === 1 && against.vx === C.jumpStandVx, `toward the held direction: ${fmt(against)}`);
  });

  // Regression (V3R·a1): a crouch-walk stop pinned the feet at full weight on tick 1 of the pose fade.
  test('a crouch-walk stop eases the foot pins in with the pose fade; a landing pins at once', () => {
    const w = createWorld({ spawn: { x: lintel.min[0] - 0.6, z: 0, facing: 1 } });
    w.hold('down', 'right');
    w.until((p) => p.state === 'CROUCH_WALK' && p.blendAlpha === 1, 120, 'steady crouch-walk');
    w.tick(20);
    assert.equal(w.pose.ikTargets.lFoot.weight, 0, 'a stride is free FK');
    w.hold('down');
    let prev = 0;
    do {
      const { state, blendAlpha, ikTargets: { lFoot, rFoot } } = w.tick();
      assert.equal(state, 'CROUCH');
      close(lFoot.weight, blendAlpha * blendAlpha, 1e-12, 'pins ease in as blendAlpha²');
      assert.equal(rFoot.weight, lFoot.weight);
      assert.ok(lFoot.weight >= prev && lFoot.weight - prev < 0.25, `weight step ${prev} → ${lFoot.weight}`);
      prev = lFoot.weight;
    } while (w.pose.blendAlpha < 1);
    assert.equal(prev, 1);

    const h = createWorld({ spawn: { x: 3.0, z: 0, facing: 1 } });
    h.tap('jump');
    h.until((p) => p.grounded, 200, 'landing');
    assert.equal(h.pose.state, 'LAND_SOFT');
    assert.equal(h.pose.ikTargets.lFoot.weight, 1, 'soles pin on touchdown');
  });

  test('crouch: emerging from under the lintel runs straight on; jump stands up only where it fits', () => {
    const w = createWorld({ spawn: { x: lintel.min[0] - 0.6, z: 0, facing: 1 } });
    w.hold('down', 'right');
    w.until((p) => p.x > 0.5 * (lintel.min[0] + lintel.max[0]), 200, 'crawl under the lintel');
    assert.equal(w.pose.state, 'CROUCH_WALK');
    w.tap('jump', 'right');                  // down released and jump pressed with no headroom
    assert.ok(w.pose.crouching && w.pose.state === 'CROUCH_WALK' && w.pose.z === 0, `stays crouched: ${fmt(w.pose)}`);
    const seen = new Set();
    w.until((p) => { seen.add(p.state); return !p.crouching; }, 300, 'stand up past the lintel');
    assert.equal(w.pose.state, 'RUN_START', 'stands straight into a run');
    assert.ok(w.pose.vx >= C.crouchWalkSpeed, `carries the crouch-walk speed: ${fmt(w.pose)}`);
    assert.ok(!seen.has('IDLE') && !seen.has('JUMP_STANDING'), [...seen].join());

    const o = createWorld({ spawn: { x: 3.0, z: 0, facing: 1 } });
    o.hold('down');
    o.tick();
    assert.equal(o.pose.state, 'CROUCH');
    o.tap('jump', 'down');
    assert.equal(o.pose.state, 'JUMP_STANDING', 'open space: stands and jumps at once');
    assert.equal(o.pose.crouching, false);
    assert.equal(o.player.getBox().height, STAND);
  });

  test('holding forward through LEDGE_CLIMB_UP flows straight into a full-speed RUN_LOOP', () => {
    const w = createWorld();
    hangOnTerrace(w);
    w.hold('up', 'right');
    w.tick();
    assert.equal(w.pose.state, 'LEDGE_CLIMB_UP');
    w.until((p) => p.state !== 'LEDGE_CLIMB_UP', 80, 'climb end');
    assert.equal(w.pose.state, 'RUN_LOOP');
    assert.equal(w.pose.vx, C.runSpeed);
    assert.equal(w.pose.z, top);
    assert.equal(w.pose.grounded, true);
    close(w.pose.x, lipL.x - lipL.normalX * C.mantleInset + C.runSpeed * DT, 1e-9, 'runs on from the mantle spot');
  });

  test('coyote time: a jump 0.11 s after running off an edge is a running jump, 0.13 s is too late', () => {
    const jumpAfter = (seconds) => {
      const w = createWorld({ spawn: { x: lipL.x + 1.0, z: top, facing: 1 } });
      w.hold('right');
      w.until((p) => p.state === 'FALL', 300, 'walk off');
      w.until((p) => p.stateTime + DT >= seconds - 1e-9, 30, `${seconds} s of falling`);
      w.tap('jump', 'right');
      return w.pose.state;
    };
    assert.equal(jumpAfter(0.11), 'JUMP_RUNNING');
    assert.equal(jumpAfter(0.13), 'FALL');
  });

  test('holding back toward the lip while a loose tile drops away catches ledge_r2_chasm_near', () => {
    const fallFromTile = (...held) => {
      const w = createWorld({ spawn: { x: tile1.min[0] + 0.4, z: 0, facing: 1 } });
      w.until((p) => p.state === 'FALL', 120, 'tile drops away');
      w.hold(...held);
      w.until((p) => p.state === 'LEDGE_HANG' || p.state === 'DEAD', 240, 'catch or death');
      return w.pose;
    };
    const caught = fallFromTile('left');
    assert.equal(caught.state, 'LEDGE_HANG');
    assert.equal(caught.ledgeId, nearLip.id);
    assert.equal(caught.facing, -nearLip.normalX, 'turned to face the lip');
    assert.equal(fallFromTile().state, 'DEAD', 'without input the Prince falls onto the spikes');
  });
});

// ───────────────────────────── Full playthrough & determinism ─────────────────────────────

// Closed-loop scripted player: returns the actions to hold this tick, or null when done.
function playthroughPolicy() {
  const terrace = solid('r0_terrace');
  const lintel = solid('r1_crouch_lintel');
  const takeoffX = solid('r2_floor_left').max[0] - 0.2;
  let phase = 'run_to_terrace';
  return (p, w) => {
    switch (phase) {
      case 'run_to_terrace':
        if (p.state === 'IDLE' && p.x > terrace.min[0] - 1) { phase = 'grab'; return ['jump']; }
        return ['right'];
      case 'grab':
        if (p.state === 'LEDGE_HANG') { phase = 'climb'; return ['up']; }
        return [];
      case 'climb':
        if (p.state === 'IDLE') { phase = 'run_east'; return ['right']; }
        return ['up'];
      case 'run_east':
        if (p.x >= lintel.min[0] - 1.0) { phase = 'crawl'; return ['right', 'down']; }
        return ['right'];
      case 'crawl':
        if (p.x >= 0.5 * (lintel.min[0] + lintel.max[0])) { phase = 'forced_crawl'; return ['right']; }
        return ['right', 'down'];
      case 'forced_crawl':
        if (p.x >= takeoffX) { phase = 'leap'; return ['right', 'jump']; }
        return ['right'];
      case 'leap':
        return w.roomTick.levelComplete ? null : ['right'];
      default:
        return null;
    }
  };
}

describe('Full 3-room playthrough & determinism', () => {
  test('one uninterrupted input sequence solves all 3 rooms; replay is bit-for-bit identical', () => {
    const recorder = createInputRecorder({ fixedDt: DT });
    const w = createWorld({ recorder });
    const policy = playthroughPolicy();
    const rooms = [w.pose.roomId];
    let room3Tick = -1;
    // The anim graph follows the PlayerPose stream; its skinning palettes must replay bit-for-bit too.
    const skeleton = createHumanoidSkeleton();
    const graph = createAnimGraph({ skeleton, clips: createProceduralPopClips(skeleton), ikChains: HUMANOID_IK_CHAINS });
    const size = graph.boneCount * 16, MAX_TICKS = 4000;
    const palettes = new Float32Array(MAX_TICKS * size), variants = new Set();
    for (let i = 0; i < MAX_TICKS; i++) {
      const held = policy(w.pose, w);
      if (!held) break;
      w.hold(...held);
      w.tick();
      graph.evaluate(w.pose, palettes.subarray(i * size, (i + 1) * size));
      variants.add(`${w.pose.state}#${graph.getVariantIndex()}`);
      assert.notEqual(w.pose.state, 'DEAD', `died: ${fmt(w.pose)}`);
      if (rooms[rooms.length - 1] !== w.pose.roomId) rooms.push(w.pose.roomId);
      if (room3Tick < 0 && w.pose.roomId === 'room_03_chasm') room3Tick = w.ticks;
    }
    assert.equal(w.roomTick.levelComplete, true, `level not completed: ${fmt(w.pose)}`);
    assert.deepEqual(rooms, ['room_01_entry', 'room_02_gate', 'room_03_chasm']);
    const names = new Set(w.events.map((e) => e.name));
    for (const e of ['jump', 'ledge_grab', 'ledge_climb', 'land_soft', 'plate_press', 'gate_open', 'crouch', 'footstep', 'level_complete']) {
      assert.ok(names.has(e), `missing event ${e}`);
    }
    assert.ok(!w.events.some((e) => e.name === 'gate_close' && e.tick < room3Tick), 'gate stayed open until the Prince was through');

    const replay = createWorld({ replayer: createInputReplayer(recorder.toJSON()) });
    graph.reset();
    const replayed = new Float32Array(palettes.length);
    for (let i = 0; i < w.ticks; i++) {
      replay.tick();
      graph.evaluate(replay.pose, replayed.subarray(i * size, (i + 1) * size));
    }
    assert.equal(replay.ticks, w.ticks);
    assert.ok(palettes.subarray(0, w.ticks * size).every(Number.isFinite), 'finite palettes');
    assert.deepEqual(replayed, palettes, 'reset() + replay: bit-for-bit identical skinning palettes');
    const played = [...variants].filter((v) => !v.endsWith('#0'));
    assert.ok(played.length > 0, `the run plays more than the primary clips: ${[...variants].sort().join(' ')}`);
    assert.deepEqual(replay.trace, w.trace, 'per-tick (x, z, vx, vz, state, roomId) identical');
    assert.deepEqual(replay.events, w.events, 'identical event stream');
    const pick = (p) => [p.x, p.z, p.vx, p.vz, p.state, p.roomId];
    assert.deepEqual(pick(replay.pose), pick(w.pose));
    assert.equal(replay.roomTick.levelComplete, true);
  });
});

// ───────────────────────────── Shipped Prince mesh on the floor ─────────────────────────────

const HSKIN_PATH = fileURLToPath(new URL('../../scenes/04-pop-dungeon/bundle/prince.hskin', import.meta.url));
const skipMesh = existsSync(HSKIN_PATH) ? false : 'prince.hskin not built — run tools/build_pop_prince_blender.py';

describe('Shipped Prince mesh through the live sim', { skip: skipMesh }, () => {
  // Regression (P3_3R·a1): cross-fades into and out of the brake-skid and the stop put a boot 2–4 cm
  // through the floor on the skinned mesh. Run right from spawn and, on every tick of the run-up and one
  // full stride, reverse, release, or release and reverse mid-brake; every grounded tick keeps every
  // skinned boot vertex above −5 mm.
  test('every grounded tick of run / reverse / stop / brake-and-reverse keeps the skinned boots above −5 mm', () => {
    const bytes = readFileSync(HSKIN_PATH);
    const { nv, vertices } = parseHSkinBuffer(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    const dv = new DataView(vertices.buffer, vertices.byteOffset, vertices.byteLength);
    const boots = [];                                    // bind-pose vertices below the knee: x, y, z, then (joint, weight) pairs
    for (let v = 0; v < nv; v++) {
      const o = v * HSKIN_STRIDE, z = dv.getFloat32(o + 8, true);
      if (z >= 0.35) continue;
      const jw = [];
      for (let k = 0; k < 4; k++) if (vertices[o + 36 + k]) jw.push(vertices[o + 32 + k] * 16, vertices[o + 36 + k] / 255);
      boots.push([dv.getFloat32(o, true), dv.getFloat32(o + 4, true), z, jw]);
    }
    const lowest = (m) => {
      let min = Infinity;
      for (const [x, y, z, jw] of boots) {
        let h = 0;
        for (let k = 0; k < jw.length; k += 2) { const M = jw[k]; h += jw[k + 1] * (m[M + 2] * x + m[M + 6] * y + m[M + 10] * z + m[M + 14]); }
        min = Math.min(min, h);
      }
      return min;
    };

    const skeleton = createHumanoidSkeleton();
    const clips = createProceduralPopClips(skeleton);
    const cycle = Math.round(clips.RUN_LOOP.duration / DT);
    const probe = createWorld().hold('right');
    probe.until((p) => p.state === 'RUN_LOOP', 120, 'RUN_LOOP');
    const plans = [[['left', 80]], [[null, 80]], [[null, 4], ['left', 80]]];
    let checked = 0;
    const worst = { clear: Infinity };
    for (let held = 1; held <= probe.ticks + cycle; held++) {
      for (const plan of plans) {
        const w = createWorld();
        const graph = createAnimGraph({ skeleton, clips, ikChains: HUMANOID_IK_CHAINS });
        const m = new Float32Array(graph.boneCount * 16);
        const go = (action, n) => {
          w.hold(...(action ? [action] : []));
          for (let i = 0; i < n; i++) {
            const p = w.tick();
            graph.evaluate(p, m);
            if (!p.grounded) continue;
            const clear = lowest(m) - p.z;
            if (clear < worst.clear) Object.assign(worst, { clear, at: `held ${held} then ${JSON.stringify(plan)}: ${p.prevState} → ${p.state} a=${p.blendAlpha.toFixed(2)}` });
            checked++;
          }
        };
        go('right', held);
        for (const [action, n] of plan) go(action, n);
      }
    }
    assert.ok(checked > 20000, `${checked} grounded ticks checked`);
    assert.ok(worst.clear > -0.005, `boot ${(worst.clear * 100).toFixed(2)} cm below the floor at ${worst.at}`);
  });
});
